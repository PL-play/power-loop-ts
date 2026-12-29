# Architecture, Schema 18 & Execution Guarantees

`@power-loop/sdk` implements the **Power-Loop Session-Core** specification (**Schema 18** + **Protocol 43**, defined in [`PL-play/power-loop-spec`](https://github.com/PL-play/power-loop-spec)). All runtime state—root sessions, async subagent trees, background tasks, durable timers, notes/todos/blackboards, YAML workflows, and context folds—persists in **6 relational tables**.

---

## 1. The 6-Table Schema (`pl_*`)

Tables are provisioned under a configurable `tablePrefix` (default `"pl_"`, validated against `^[A-Za-z_][A-Za-z0-9_]*$` and length `<= 24`, or empty string `""`).

| Table | Primary Key | Responsibilities |
|---|---|---|
| `{p}schema_migrations` | `id` (`CHECK id = 1`) | Stores `version = 18`, `protocol_version = 43`, and `store_id` (`store_<32 hex>`). Prevents silent upgrades or mismatched dialect schemas. |
| `{p}sessions` | `session_id` | Session tree (`parent_session_id`, `root_session_id`, `depth`), `session_kind` (`agent` \| `workflow_driver` \| `background`), `lifecycle` (`open` \| `suspended` \| `closing` \| `closed`), `execution_state` (`idle` \| `queued` \| `running`), `owner_epoch` + owner triad, canonical descriptor hashes, wake/cancel counters, and inline `fold_stats_json`. |
| `{p}follow_up_queue` | `id` (auto) | Idempotent inbox/outbox (`UNIQUE(session_id, item_id)`), status machine (`pending` → `delivered` \| `waiting_continuation` \| `void`), `priority` (`normal` \| `urgent`), `request_hash`, terminal status, and continuation links. |
| `{p}messages` | `id` (auto) | Strictly ordered conversation & tool-call log (`UNIQUE(session_id, seq)`), tagged with `send_index`, `round_index`, and `state` (`active` \| `compacted`). |
| `{p}session_runtime_state` | `(session_id, state_key)` | Key-value state scoped to a session: durable timers (`timer:*`), notes, todos, shared blackboards (`shared:*`), workflow journals (`workflow:*`), and subtree event subscriptions. |
| `{p}project_messages` | `id` (auto) | Send-level projected context representations and compaction folds (`UNIQUE(session_id, send_index, kind)`), supporting lossless on-demand recall (`recall_send`, `recall_compacted`). |

### Startup Verification & Provisioning Locks

Every `openStore()` call runs `verifyTaskSchema()` after provisioning:

- Verifies all 6 tables exist and `{p}schema_migrations` matches `(version=18, protocol_version=43)`.
- Verifies all **4 unique indexes** and **15 secondary indexes** exist with exact column ordering.
- On PostgreSQL 16, verifies `{p}idx_runtime_state_key` uses `text_pattern_ops` so prefix scans (`LIKE 'timer:%'`) stay indexed under UTF-8 locales.
- Concurrent bootstraps serialize via an RFC 7693 BLAKE2b-64 advisory lock derived from `power_loop:provision:<prefix>` (`pg_advisory_xact_lock` on Postgres, `GET_LOCK` / `RELEASE_LOCK` on MySQL, transaction lock on SQLite).

---

## 2. Ownership Leasing & `owner_epoch` Fencing

Database-level `CHECK` constraints enforce strict coupling between execution state and lease ownership on `{p}sessions`:

1. `(owner_node_id, owner_boot_id, owner_lease_until_ms)` are either **all `NULL`** or **all non-`NULL`**.
2. `execution_state = 'running'` **iff** `owner_node_id IS NOT NULL`; `idle` and `queued` sessions always have a `NULL` owner triad.

### Takeover Flow

```text
Worker A claims session  -> execution_state='running', owner_epoch=1, lease=now+ttl
Worker A hangs / crashes -> lease expires (owner_lease_until_ms <= db_now)
Worker B calls reclaimRunning() -> owner_epoch=2, owner_node_id='worker-b', lease=now+ttl
Worker A wakes up & calls final(batchA) -> WHERE owner_epoch=1 matches 0 rows -> throws SessionLeaseLost
```

- Heartbeat renewals (`batchRenew`) extend `owner_lease_until_ms` in bulk for a worker's `(node_id, boot_id)`.
- Stale owners are fenced across **turn commits, tool writes, timer transitions, managed side-effect commits, and workflow journal updates**.

### Honest Failure Semantics

- **Acceptance is not completion**: `client.send()` returns an idempotent `Receipt` once persisted to `{p}follow_up_queue`. Callers observe terminal completion by awaiting `client.wait(receipt.input_ref, { actor })` or polling `client.getResult()`.
- **No blind replay of unknown side effects**: If a worker dies mid-tool-execution and the external side effect's outcome cannot be proved, the runtime records `interrupted` / `unknown` instead of silently re-running non-idempotent tools. Use `ManagedTool` / `executeManagedEffect` to bind external calls to an ownership epoch.

---

## 3. Frozen Per-Round SQL Budgets

Hot-path SQL budgets are enforced in tests using `SqlCountingDatabase`:

| Operation | SQLite | PostgreSQL 16 | MySQL 8.4 |
|---|---:|---:|---:|
| Fused single-round `send` (`acceptAndClaim` + `final`, 2 tx) | `<= 7` | `<= 7` | `<= 8` |
| Standard single-round `send` (`accept` + `claim` + `final`, 3 tx) | `<= 10` | `<= 10` | `<= 11` |
| Extra tool-loop round (`session_control` SQL delta) | `+0` | `+0` | `+0` |
| `RuntimeWorker.periodicTick()` (steady-state) | `<= 3` | `<= 3` | `<= 4` |

Design choices that keep SQL counts flat:
- **Local send fusion**: When a local worker is running and has free capacity (`fuseLocalSend: true`), `RuntimeClient.send()` calls `acceptAndClaim()` in a single transaction.
- **Inline fold statistics**: `fold_stats_json` is stored directly on `{p}sessions` instead of round-tripping `{p}session_runtime_state`.
- **Zero per-round control queries**: Tool execution inside `AgentPipeline` appends messages directly without polling session control rows on each tool round.

---

## 4. Context Projection, Folding & Session Repair

Long-running agents can outgrow model context windows without losing historical fidelity:

- **Context budgeting**: `ContextBudget` and `trimHistory()` bound prompt tokens while preserving tool-call / tool-result pairing (`alignToolCalls`, `sanitizeHistory`).
- **Send-level projection & folding**: `DefaultCompactor`, `LLMSummaryFold`, and `AgenticFold` write compact representations into `{p}project_messages` and mark superseded rows in `{p}messages` as `compacted`.
- **Lossless on-demand recall**: The built-in `recall_send` and `recall_compacted` tools let the model inspect original messages or compacted windows whenever exact details matter again.
- **Explicit repair API**: `runtime.client.repair(target, { mode, actor })` supports four deterministic maintenance modes:
  - `"compact"` — summarize/compact active history
  - `"heal_broken"` — repair dangling tool calls or broken message sequences
  - `"fold_tools_to_text"` — collapse verbose tool turns into concise text
  - `"transform"` — apply a custom caller-supplied message transform function

---

## 5. Cross-Language Protocol 43 Invariants

To guarantee byte-identical hashes and live interoperability between TypeScript (`@power-loop/sdk`) and Python (`power-loop`):

- **Unicode code-point key sorting**: `canonicalJson()` sorts object keys by Unicode code point (not JavaScript UTF-16 code units), matching Python's `json.dumps(..., sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)`.
- **Deterministic IDs**: Child session IDs (`ses_...`), start input IDs (`inp_...`), result message IDs (`res_...`), and subtree event IDs (`sub_evt:...`) are derived deterministically via `sha256Canonical()`.
- **Strict JSON**: `NaN`, `Infinity`, and `-Infinity` are rejected before touching the database.
- **Descriptor validation**: `RuntimeDescriptor` (`schema_version: 2`) validates `kind`, strict JSON `config` / `host_context`, and versioned `*@215` profile refs per Protocol 43.
