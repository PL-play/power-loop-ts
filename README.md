# power-loop (`@power-loop/sdk`)

**Embeddable, SQL-backed durable execution kernel for AI agents.**

[![npm version](https://img.shields.io/npm/v/@power-loop/sdk?color=cb3837&label=npm)](https://www.npmjs.com/package/@power-loop/sdk)
[![PyPI version](https://img.shields.io/pypi/v/power-loop?color=3775a9&label=PyPI)](https://pypi.org/project/power-loop/)
[![CI](https://github.com/PL-play/power-loop-ts/actions/workflows/ci.yml/badge.svg)](https://github.com/PL-play/power-loop-ts/actions/workflows/ci.yml)
[![Node.js >= 22](https://img.shields.io/badge/node-%3E%3D22-339933?logo=node.js&logoColor=white)](https://nodejs.org/)
[![Zero Native Addons](https://img.shields.io/badge/SQLite-node%3Asqlite%20(zero%20native%20addons)-003b57)](https://nodejs.org/api/sqlite.html)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[中文文档 (Chinese)](README.zh.md) · [Examples](examples/) · [Docs](docs/) · [Specification (`power-loop-spec`)](https://github.com/PL-play/power-loop-spec) · [Python SDK (`power-loop`)](https://github.com/PL-play/power-loop)

---

**One kernel, two scales.** Embed it as a single SQLite file per workspace (`node:sqlite`, zero native addons) or run multi-worker services on PostgreSQL 16 / MySQL 8.4 with atomic `owner_epoch` lease fencing — using the exact same **6 SQL tables**, zero external orchestration cluster, and zero Redis.

| Metric / Invariant | Guarantee |
|---|---|
| **Schema footprint** | **6 tables** (`pl_*`, Schema 18) for sessions, subagents, timers, workflows, projections, notes/todos |
| **Control-plane SQL per tool round** | **`+0`** — frozen per-round SQL budgets enforced across SQLite, PostgreSQL 16, and MySQL 8.4 |
| **Split-brain protection** | **`owner_epoch` lease fencing** — crashed workers are atomically fenced out on takeover (`SessionLeaseLost`) |
| **Polyglot interoperability** | **Live TypeScript ↔ Python interop** — workers in both languages share the exact same database tables |
| **Runtime dependencies** | **3 packages** (`pg`, `mysql2`, `yaml`) — built-in `node:sqlite`, zero external LLM SDKs (native `fetch` + SSE) |

```mermaid
flowchart LR
  Host["Your Node.js Process<br/>(API · CLI · Embedded Sidecar)"] --> Kernel["@power-loop/sdk<br/>Client · Worker · Timers · YAML DAG"]
  Kernel -->|"Native fetch + SSE<br/>(Zero LLM SDKs)"| LLM["OpenAI-Compatible<br/>/ Anthropic APIs"]
  Kernel -->|"16 Built-in Tools<br/>+ Stdio MCP"| Tools["Shell · FS · Notes<br/>Subagents · Board"]
  Kernel <-->|"6 Tables (pl_*)<br/>owner_epoch Fencing"| DB[("SQLite (node:sqlite)<br/>PostgreSQL 16<br/>MySQL 8.4")]
  Py["Python Worker<br/>(power-loop)"] <-->|"Live Same-DB Interop<br/>(Schema 18 · Protocol 43)"| DB
```

---

## Why `power-loop`?

Agent infrastructure today splits into two disconnected halves:

1. **Prompt & tool-glue libraries** (`Vercel AI SDK`, `OpenAI Agents SDK`, `LangChain`) are great at wiring models to tools, but default to in-memory or loosely persisted state. The moment your agents need crash recovery across restarts, concurrent worker lease fencing, cascading cancellation of async subagent trees, durable multi-day timers, or automatic send-level context compaction, your application has to hand-roll a state machine.
2. **Distributed workflow clusters** (`Temporal`, `Restate`, `Inngest`) provide strong durability, but require running and operating an external orchestration server from day one — and know nothing about native agent primitives like multi-round tool loops, send-level context projection/folding, vision degradation, or agent notes/todos/blackboards.

**`power-loop` occupies the exact middle ground:** an embedded durable execution kernel that lives inside your process and talks directly to the relational database you already run.

| Dimension | `@power-loop/sdk` | Vercel AI SDK / OpenAI Agents SDK | LangGraph | Temporal / Restate |
|---|---|---|---|---|
| **Deployment** | Embedded library inside your process | Embedded library | Library or LangGraph Server | Dedicated external server cluster |
| **State backend** | SQLite (`node:sqlite`) / PostgreSQL 16 / MySQL 8.4 | Mostly in-memory / custom callbacks | Checkpointers (SQLite / Postgres) | Engine-managed persistence |
| **Split-brain lease fencing** | Built-in `owner_epoch` atomic fencing | Manual | Manual / Server-managed | Built-in |
| **Native agent primitives** | Tool loop, send-level fold/recall, timers, subagent tree, notes/todos/board | Tool loop, streaming | Graph state, tool loop | Generic workflows (no agent primitives) |
| **Selective DAG `resume()`** | Post-completion downstream-only rerun | No | Time-travel / checkpoint fork | Replay-based |
| **Live TS ↔ Python same-DB interop** | Yes (Schema 18 + Protocol 43 conformance suite) | No | No | Via gRPC/HTTP worker clusters |
| **External infra required** | None (SQLite file) or existing SQL DB | None | Optional server | Required cluster |

### What `power-loop` deliberately does NOT do

- **No blind replay of uncertain side effects.** When a process crashes mid-tool-call, `power-loop` never silently re-executes non-idempotent external actions. It surfaces `interrupted` / `unknown` honestly to the caller and fences managed side effects behind ownership tokens (`ManagedTool`).
- **No silent schema migrations.** Opening a database with a mismatched schema or protocol version fails fast (`StoreSchemaError`) instead of mutating production tables behind your back.
- **No hosted control plane or bundled UI.** It is a disciplined library meant to embed cleanly into your backend, worker fleet, or local runtime.

---

## 30-Second Quickstart

Requires **Node.js `>= 22.0.0`** (uses built-in `node:sqlite`, zero C++ compilation).

```bash
npm install @power-loop/sdk
# or
pnpm add @power-loop/sdk
```

### Option A: 15-Line Durable Agent (`StatefulAgentLoop`)

Persists full multi-turn history and tool execution to a local SQLite file (or PostgreSQL / MySQL DSN) using the exact same 6-table schema:

```ts
import {
  createDefaultToolRegistry,
  createLlmServiceFromEnv,
  StatefulAgentLoop,
} from "@power-loop/sdk";

// Set POWER_LOOP_BASE_URL, POWER_LOOP_API_KEY, POWER_LOOP_MODEL
// — or set POWER_LOOP_PROVIDER=echo to run offline with zero API keys.
const agent = new StatefulAgentLoop({
  dsn: "sqlite:///./agent.db",
  llm: createLlmServiceFromEnv(),
  toolRegistry: createDefaultToolRegistry({ preset: "core", workspaceDir: process.cwd() }),
  config: { systemPrompt: "You are a concise, durable coding agent." },
});

const turn1 = await agent.send("List the files in this workspace.");
const turn2 = await agent.send("Summarize README.md in 3 bullets.", { sessionId: turn1.sessionId });
console.log(turn2.finalText);

await agent.close();
```

### Option B: Full Durable Runtime (`Runtime` + `RegistryRuntimeFactory`)

Use `Runtime` when you need multi-worker lease fencing (`owner_epoch`), crash takeover, async subagent trees, durable `schedule_wakeup` timers, YAML 1.2 workflows, or live TS ↔ Python interop:

```ts
import {
  createDefaultToolRegistry,
  createLlmServiceFromEnv,
  createTrustedActor,
  openStore,
  RegistryRuntimeFactory,
  Runtime,
  validateRuntimeDescriptor,
} from "@power-loop/sdk";

const store = await openStore("sqlite:///./runtime.db", { tablePrefix: "pl_" });
const llm = createLlmServiceFromEnv();

const factory = new RegistryRuntimeFactory();
// Protocol 43 requires versioned '@215' profile refs for cross-language descriptor identity
factory.register("assistant/default@215", () => ({
  llm,
  toolRegistry: createDefaultToolRegistry({ preset: "full", workspaceDir: process.cwd() }),
  config: { systemPrompt: "You are a concise, durable engineering agent." },
}));

const runtime = new Runtime({ store, factory, nodeId: "node-1", timersEnabled: true });
await runtime.start();

const actor = createTrustedActor("tenant-1", "user-1", null);
const target = await runtime.openSession(
  validateRuntimeDescriptor({
    schema_version: 2,
    kind: "agent",
    definition_ref: "assistant/default@215",
    model_profile_ref: null,
    tool_profile_ref: "tools/default@215",
    hook_profile_ref: "hooks/default@215",
    resource_profile_ref: "resources/default@215",
    config: {},
    host_context: {},
  }),
  { actor },
);

const receipt = await runtime.client.send(target, "Check the workspace and report status.", {
  messageId: "msg-1",
  actor,
});
const result = await runtime.client.wait(receipt.input_ref!, { actor });
console.log(result.final_text);

await runtime.aclose();
```

---

## Core Capabilities in Action

Every scenario below has a complete, offline-runnable script in [`examples/`](examples/).

### 1. Crash Recovery & `owner_epoch` Lease Fencing

Each active session is owned by a single `(owner_node_id, owner_boot_id, owner_lease_until_ms)` triad paired with a monotonically increasing `owner_epoch`. When a worker dies mid-turn, any surviving worker atomically reclaims the session at `owner_epoch + 1`. If the stalled worker wakes up later, every conditional write is rejected with `SessionLeaseLost`.

```ts
import { RuntimeInputStore, SessionLeaseLost } from "@power-loop/sdk";

const port = new RuntimeInputStore(store);

// Worker A claims the session at owner_epoch = 1 with a short lease
const batchA = await port.claim(target, { nodeId: "worker-a", bootId: "boot-1", ttlS: 0.05 });

// Worker A hangs / crashes; after lease expiry, Worker B atomically reclaims at owner_epoch = 2
await new Promise((r) => setTimeout(r, 80));
const batchB = await port.reclaimRunning(target, { nodeId: "worker-b", bootId: "boot-2", ttlS: 30 });

// Stale Worker A tries to commit — atomically fenced out by owner_epoch
try {
  await port.final(batchA!, { status: "completed", finalText: "stale write" });
} catch (err) {
  console.log(err instanceof SessionLeaseLost); // true
}

// Worker B commits cleanly
await port.final(batchB!, { status: "completed", finalText: "recovered by worker-b" });
```

Run it: [`examples/02-crash-and-lease-takeover.ts`](examples/02-crash-and-lease-takeover.ts)

### 2. Async Subagent Trees, Subtree Event Subscriptions & Durable Timers

Parent agents can spawn asynchronous child sessions (`spawn_agent`), message running descendants (`message_agent`), auto-close leaf workers (`auto_close: true`), cancel entire linked subtrees in one call, and subscribe to descendant lifecycle/tool events (`coalesced`, `immediate`, or `passive` wakeup modes). Durable timers (`schedule_wakeup`) persist in SQL and fire automatically even after process restarts.

```ts
import {
  createDefaultToolRegistry,
  createMessageAgentTool,
  createSpawnAgentTool,
} from "@power-loop/sdk";

const registry = createDefaultToolRegistry({ preset: "full", workspaceDir: process.cwd() });
const spawnTool = createSpawnAgentTool({ runtime });
const msgTool = createMessageAgentTool({ runtime });
registry.register(spawnTool.definition, spawnTool.handler);
registry.register(msgTool.definition, msgTool.handler);

// Inside a session, the model can invoke:
// - spawn_agent({ task: "...", auto_close: true, subscribe: "descendants" })
// - schedule_wakeup({ delay_seconds: 3600, note: "follow up on build" })
// Cascading cancellation across all linked descendants:
await runtime.client.cancel(target, { actor, scope: "subtree", onlyLinked: true });
```

Run it: [`examples/03-subagents-and-timers.ts`](examples/03-subagents-and-timers.ts)

### 3. YAML 1.2 DAG Workflows & Selective Post-Completion `resume()`

Compile strict YAML 1.2 DAGs (`agent`, `sequence`, `parallel`, `foreach`, `branch`, `loop`) with zero-LLM-slot orchestration (`workflow_driver`) and an `owner_epoch`-fenced journal. After a workflow finishes, you can resume from any node — **only that node and its invalidated downstream closure re-execute; untouched sibling branches keep their persisted outputs**.

```ts
import { WorkflowSpec } from "@power-loop/sdk";

const spec = WorkflowSpec.fromYaml(
  `
name: fanout_review
jobs:
  left:
    prompt: Draft API design notes.
  right:
    prompt: Audit database schema constraints.
  merge:
    needs: [left, right]
    with:
      api: \${{ needs.left.output }}
      db: \${{ needs.right.output }}
    prompt: Combine both tracks into a final engineering summary.
`,
  { outputMode: "file" },
);

const handle = await runtime.client.workflow(target, spec, { messageId: "wf-1", actor });
const first = await handle.wait();

// Revise only 'left': 'right' is NOT re-run; only 'left' and 'merge' execute again
const resumed = await handle.resume({
  nodeId: "left",
  message: "Tighten the API notes to 3 bullets.",
  messageId: "wf-1-resume",
});
const second = await resumed.wait();
```

Run it: [`examples/04-yaml-workflow-resume.ts`](examples/04-yaml-workflow-resume.ts) · Deep dive: [`docs/workflows.md`](docs/workflows.md)

### 4. Live TypeScript ↔ Python Same-Database Interop

TypeScript and Python SDKs implement the exact same Schema 18 DDL, Protocol 43 Unicode-code-point canonical JSON hashing, deterministic SHA-256 IDs, and RFC 7693 BLAKE2b-64 provisioning locks. A TypeScript API process can enqueue work into SQLite, PostgreSQL 16, or MySQL 8.4 while a Python ML/data worker claims, executes, and writes results back to the **same `pl_*` tables** — or vice versa — with zero RPC glue.

```ts
// TypeScript side: submit work into a shared SQLite / PostgreSQL / MySQL database
const store = await openStore("sqlite:///./shared.db", { tablePrefix: "pl_" });
// ... openSession() & runtime.client.send(target, "Analyze dataset", { messageId: "job-1", actor })

// Python side (PL-play/power-loop): connects to the exact same DSN & table_prefix="pl_",
// claims the session, executes tools/LLM, commits at owner_epoch + 1.

// TypeScript side: reads the completed result & persisted messages directly from the same store
const result = await runtime.client.wait(receipt.input_ref!, { actor });
```

Run it: [`examples/05-ts-python-shared-sqlite.ts`](examples/05-ts-python-shared-sqlite.ts)

### 5. Zero-SDK LLM Transport, Reasoning Control & Exact-Decimal Billing

No `openai` or `@anthropic-ai/sdk` runtime dependencies. Built on native `fetch` + SSE with provider-aware `reasoningEffort` (`none | minimal | low | medium | high | xhigh`), LRU-cached HTTP 400/422 parameter fallback, Anthropic signed `thinking_blocks` preservation across tool rounds, SSE stall/fake-200 error detection, capability probes, and exact-decimal `Money` / `PricingSpec` billing receipts.

```ts
import {
  LLMProviderConfig,
  createLlmServiceFromConfig,
  probeCapabilities,
} from "@power-loop/sdk";

const cfg = new LLMProviderConfig({
  provider: "openai", // or "anthropic" / "echo"
  baseUrl: process.env.POWER_LOOP_BASE_URL!,
  apiKey: process.env.POWER_LOOP_API_KEY!,
  model: process.env.POWER_LOOP_MODEL!,
  reasoningEffort: "medium", // auto-adapts per vendor & falls back on 400/422
});

const llm = createLlmServiceFromConfig(cfg);
const report = await probeCapabilities(cfg); // tests image_input, json_schema, tools, thinking
```

Deep dive: [`docs/llm-and-reasoning.md`](docs/llm-and-reasoning.md)

---

## Frozen Per-Round SQL Budgets

Every hot-path operation has a hard upper bound on SQL statements verified automatically via `SqlCountingDatabase` across SQLite, PostgreSQL 16, and MySQL 8.4:

| Operation | SQLite | PostgreSQL 16 | MySQL 8.4 |
|---|---:|---:|---:|
| Fused single-round `send` (2 transactions) | `<= 7` | `<= 7` | `<= 8` |
| Standard single-round `send` (3 transactions) | `<= 10` | `<= 10` | `<= 11` |
| Extra tool-loop round (`session_control` SQL delta) | **`+0`** | **`+0`** | **`+0`** |
| `RuntimeWorker.periodicTick()` (steady-state) | `<= 3` | `<= 3` | `<= 4` |

How it stays bounded:
- **Fused local fast path**: `acceptAndClaim` collapses enqueue + lease claim into a single transaction when a local worker has capacity.
- **Zero control-plane chatter inside tool loops**: multi-round tool calls append directly to `pl_messages` without polling or mutating control rows per round.
- **Inline fold statistics**: `fold_stats_json` lives on `pl_sessions` instead of triggering extra KV reads/writes.

---

## 6-Table Architecture (Schema 18)

Everything — conversations, async subagent trees, background processes, durable timers, notes/todos/blackboards, YAML workflows, and compacted projections — runs on exactly **6 tables** (`pl_*` by default), guarded by **4 unique indexes**, **15 secondary indexes** (including PostgreSQL `text_pattern_ops`), and **24 DDL `CHECK` constraints** verified on startup by `verifyTaskSchema`:

| Table | Role |
|---|---|
| `pl_schema_migrations` | Single-row guard (`id = 1`) enforcing Schema `18`, Protocol `43`, and `store_id` identity |
| `pl_sessions` | Session tree (`parent_session_id`, `root_session_id`, `depth`), lifecycle, descriptor hash, `owner_epoch` lease triad, inline `fold_stats_json` |
| `pl_follow_up_queue` | Idempotent inbox/outbox state machine (`pending` → `delivered` / `waiting_continuation` / `void`), priority, continuation links |
| `pl_messages` | Ordered append-only conversation and tool-call history (`active` / `compacted`) |
| `pl_session_runtime_state` | Scoped KV store for durable timers (`timer:*`), notes, todos, shared blackboards (`shared:*`), workflow journals, and subtree subscriptions |
| `pl_project_messages` | Send-level projected context representations and compaction folds (supports `recall_send` / `recall_compacted`) |

Full schema, lock keys, state machine transitions, and recovery guarantees: [`docs/architecture.md`](docs/architecture.md)

---

## Built-in Tools, Context Folding & Production Ops

- **16 Built-in Tools + Opt-in & Stdio MCP**: `explore` (5), `core` (8), and `full` (16) presets via `createDefaultToolRegistry` — persistent `bash` with `command_policy`/`command_rules` guards, `read_file`, `write_file`, `edit_file`, `apply_patch`, `glob`, `grep`, `load_skill`, `view_image`, `current_time`, `schedule_wakeup`, `note`, `todo`, `recall_compacted`, `recall_send`, `background_run`, plus opt-in `board`, `workflow`, `spawn_agent`, `message_agent`, automatic `pass_turn`, and a zero-dependency JSON-RPC 2.0 `StdioMCPClient` (`registerMcpTools`). → [`docs/tools-and-mcp.md`](docs/tools-and-mcp.md)
- **Context Projection, Compaction & Repair**: `ContextBudget`, `DefaultCompactor`, `LLMSummaryFold`, `AgenticFold`, non-vision multimodal degradation, and `RuntimeClient.repair()` (`compact` / `heal_broken` / `fold_tools_to_text` / `transform`). → [`docs/architecture.md`](docs/architecture.md)
- **Observability & Retention**: secret-redacting `sanitize` (scrubs secrets before truncating), size-rotated `JsonlSink` + `replay()`, `attachLoggingSink`, `attachMetricsSink` (`InMemoryMetricsBackend`, `PrometheusBackend`, `StatsDBackend`), `attachOtelSink` (`OtelSpanBridge`), and cursor-paginated `purgeExpired` retention cleanup. → [`docs/observability-and-production.md`](docs/observability-and-production.md)

---

## Multi-Language Ecosystem

| Repository | Version | Status & Role |
|---|---|---|
| **[`PL-play/power-loop-ts`](https://github.com/PL-play/power-loop-ts)** (`@power-loop/sdk`) | **`2.1.x`** | **Flagship SDK** — Active TypeScript native kernel (Node.js `>= 22.13.0`, zero native addons) |
| [`PL-play/power-loop`](https://github.com/PL-play/power-loop) (`power-loop`) | `14.17.x` | Python reference SDK — Production SDK with 100% live same-DB interop |
| [`PL-play/power-loop-spec`](https://github.com/PL-play/power-loop-spec) | `Schema 18 · Protocol 43` | Language-neutral Schema 18 + Protocol 43 spec, 3-dialect DDLs, conformance vectors & interop harness |

---

## Benchmarks & SQL Budget Baseline

Measured locally on 16 vCPU Linux (`SQLite` WAL, Schema 18 / Protocol 43, zero-latency stub LLM) via [`bench/sql_budget_and_throughput.ts`](bench/sql_budget_and_throughput.ts) and Python `bench/sql_budget.py`:

| Metric | TypeScript (`@power-loop/sdk`) | Python (`power-loop`) | Enforced Budget |
|---|---:|---:|---|
| Standard send (`accept` + `claim` + `final`) | **9 SQL** / 3 tx | **8 SQL** / 3 tx | `<= 10 SQL, 3 tx, 0 legacy` |
| Fused send (`acceptAndClaim` + `final`) | **5 SQL** / 2 tx | **6 SQL** / 2 tx | `<= 7 SQL, 2 tx, 0 legacy` |
| Control-plane SQL delta across 3 tool rounds | **`+0`** (3 → 3) | **`+0`** (4 → 4) | Strict **`+0`** per tool round |
| Sequential durable turns (SQLite WAL, 200 turns) | `365.2 turns/sec` | `72.3 turns/sec` | — |
| 8-session concurrent fan-out (SQLite WAL, 200 turns) | `781.7 turns/sec` | `118.8 turns/sec` | — |

Reproduce the full table or watch real OS `SIGKILL` cross-language takeover in one command:

```bash
pnpm run bench                                        # Markdown table (or --json)
pnpm exec tsx examples/06-python-crash-ts-takeover.ts # Python SIGKILL -> TS owner_epoch takeover + inspect
```

---

## Read-Only Store Inspection CLI

Inspect any SQLite, PostgreSQL 16, or MySQL 8.4 `power-loop` store directly from the terminal — opens strictly in `schema: "verify"` mode and never creates or mutates tables/rows:

```bash
# Overview: session tree, owner_epoch leases, armed timers, pending inbox
npx power-loop inspect ./agent.db

# Single-session detail: active subscriptions, timers, recent messages, usage/fold stats
npx power-loop inspect ./agent.db --session sess_abc123 --messages 20

# Machine-readable JSON against PostgreSQL / MySQL
npx power-loop inspect postgresql://user:pass@127.0.0.1:5432/app --prefix pl_ --json
```

---

## Verification & Development

```bash
pnpm install
pnpm run lint
pnpm run typecheck
pnpm run build

# Offline SQLite unit, conformance, SQL budget, and workflow suite
pnpm test

# Full 3-dialect suite (SQLite + PostgreSQL 16 + MySQL 8.4 + TS <-> Python interop)
# Non-SQLite test database names MUST end with '_test' (enforced by assertTestDsn()).
POWER_LOOP_TEST_PG_DSN="postgresql://user:pass@127.0.0.1:5432/power_loop_spec_test" \
POWER_LOOP_TEST_MYSQL_DSN="mysql://root:pass@127.0.0.1:33306/power_loop_spec_test" \
pnpm test

# Live LLM smoke test (requires POWER_LOOP_BASE_URL / POWER_LOOP_API_KEY / POWER_LOOP_MODEL)
pnpm run test:real
```

Run any example or the reproducible SQL budget & durable throughput benchmark directly:

```bash
pnpm exec tsx examples/01-hello-durable-agent.ts

# Real OS SIGKILL of a Python worker -> TypeScript owner_epoch takeover + read-only inspect
pnpm exec tsx examples/06-python-crash-ts-takeover.ts

# Reproducible SQL statement budget & SQLite WAL throughput benchmark (Markdown or --json)
pnpm run bench
```

---

## Documentation & Community

- [Architecture & 6-Table Schema](docs/architecture.md)
- [YAML 1.2 Workflows & Selective `resume()`](docs/workflows.md)
- [LLM Clients, Reasoning Control & Pricing](docs/llm-and-reasoning.md)
- [Built-in Tools, Command Policy & Stdio MCP](docs/tools-and-mcp.md)
- [Observability, Redaction & Production Deployment](docs/observability-and-production.md)
- [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security Policy](SECURITY.md)

## License

[MIT](LICENSE)
