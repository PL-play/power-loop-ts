# Changelog

All notable public releases of `@power-loop/sdk` (`PL-play/power-loop-ts`) are documented in this file.
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) and implements **Schema 18 + Protocol 43** (`PL-play/power-loop-spec`).

## [Unreleased]

### Added
- Read-only operational CLI `power-loop inspect` (`bin/power-loop`) for inspecting SQLite / PostgreSQL 16 / MySQL 8.4 session trees, leases, timers, pending inbox items, and per-session details (`--json`, strictly `schema: "verify"`).
- Real PostgreSQL 16 & MySQL 8.4 CI job (`db-conformance`) in GitHub Actions with live TS ↔ Python interop.
- Tag-triggered release workflow (`.github/workflows/release.yml`) with npm OIDC Trusted Publishing / provenance, clean tarball SDK+CLI smoke tests, SHA256 checksums, and automated GitHub Releases (see `RELEASING.md`).
- Real OS `SIGKILL` cross-language crash takeover demo (`examples/06-python-crash-ts-takeover.ts`) and reproducible SQL budget & durable throughput benchmark (`pnpm run bench`).

### Changed
- Read `VERSION` directly from `package.json` as single source of truth to prevent version constant drift.
- Repository hygiene cleanup: removed internal design numbering from public tool descriptions, docs, and changelog.

## [2.2.0] - 2026-12-29

### Changed
- **Strictly Non-Blocking `message_agent` & Unified `auto_close` Rewake Quota (`0 / 1 / ∞`)** (synced with `power-loop-spec` and Python `power-loop@14.18.0`):
  - Removed blocking Condition 4 (`awaiting_reply_send_index` / `awaiting_reply: true`) suspension so `message_agent` is strictly non-blocking and never withholds `agent_result`.
  - Accepted both `target_session_id` (primary) and `target` (backward-compatible alias) with strict conflict validation (`invalid_options`) and aligned parent lifecycle/kind validation (`session_suspended` / `session_closed` / `forbidden`).
  - Tracked unclosed child-to-parent `message_agent` turns across `acceptAndClaim`, `claim`, `reclaimRunning`, and queued parent replies (`+0` hot-path SQL, zero Schema 18 DDL), delivering structured `unclosed_message_agent`, `rewake_remaining`, and normative `notice` fields in `agent_result`.
  - Granted a 1-shot automatic `rewake_quota` (`1 -> 0`) when an `auto_close=true` child finishes with an unclosed parent message, enabling atomic direct-parent reopen (`child -> parent` deep-first lock order with deadlock retries and idempotency-before-lifecycle), while `close()`, `cancel()`, `closeIfIdle()`, and descendant sweeps clear remaining quotas and subtree event subscriptions stay synchronized across revivable closed children.
  - Surfaced `rewake_remaining` in `RuntimeClient.inspect`, `message_agent(action="inspect")`, and `power-loop inspect` CLI.

## [2.1.1] - 2026-12-29

### Fixed
- **Subtree Event Subscriptions & Lifecycle Hardening** (synced with `power-loop-spec` and Python `power-loop@14.17.1`):
  - Enforced cross-subtree/sibling/self authorization and `subscriber_session_id` anti-spoofing in `RuntimeInputStore` (`updateSubtreeSubscriptions` / `createChild`), fail-closed `maxActiveChildren` / `defaultCoalesceSeconds` validation, closed-caller rejection, `LIKE ... ESCAPE '!'` matching, and target close/rebind/caller-depth-shift TOCTOU retries via `addFactory`.
  - Reclaimed expired TTL rules before quota checks, penetrated closed historical children with fast `CapacityError` above 256 active nodes, isolated `passive` + `steer` aggregation, closed cross-turn shared `AgentEventBus` listener leaks, aligned concurrent cancel (normal + `catch`) and `messagedTargets` dedup, preserved earlier coalesce deadlines with unified `nowMs`, added deadlock retry and accurate `future:off` `activeCount`, and added 11th tool-event truncation notice + dict `workflow_node` role detection.
  - Skipped `host_managed_wake: true` rows by default, enforced `depth <= 64` / safe-int / 8-clause / 16-identifier / 128-char / non-empty `tools` bounds, unified `cancel_by='removed'` / `error_code='unsubscribed'` / `corrupt_sub_evt` (including non-dict `meta_json`), and stripped empty `event_subscriptions: []` on `createChild`.

## [2.1.0] - 2026-12-29

### Added
- **Query-Based Subtree Event Subscriptions (`sub.v2`)**: compact Query DSL (`L0`, `L2+`, `L2..3`, `def:`, `name:`, `on:`, `tools:`, `passive:`, `wake:`, `delivery:`, `ttl:`, `future:on|off`, semicolon/newline multi-rule) plus JSON fallback, cross-language Unicode code-point hashing, TTL expiration, `future:on|off`, cascading `unsubscribe` penetrating closed intermediate nodes, unclaimed wake/timer voiding, `ownerEpoch` lease fencing, `rebindChildren` relative-depth shifting, and live `RuntimeWorker` mid-turn refresh.
- **Fidelity-Split Anti-Imitation Projection (`ProjectedRepresentation` v2)** & **13-Rule Pre-LLM History Sanitizer**: eliminates synthetic argument placeholders from `assistant.tool_calls`, renders oversized/condensed sends as read-only `[History digest · send #N]` user blocks with `recall_send` coordinates, protects KV prompt caches, and enforces strict 3-dialect SQL budgets (`+0` control-plane SQL per tool round).
- **Durable Execution Core**: 6-table Schema 18 (`pl_*`) on Node.js `node:sqlite` (zero native addons), PostgreSQL 16, and MySQL 8.4; atomic `owner_epoch` lease fencing; durable `schedule_wakeup` timers; async subagent trees with cascading cancel; YAML 1.2 DAG workflows with selective downstream `resume()`; Stdio/HTTP MCP tools; and live TypeScript ↔ Python same-DB interoperability.
