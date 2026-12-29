# Examples

All examples run offline out of the box with zero external services or API keys using Node.js `>= 22` (`node:sqlite`).

```bash
# From the repository root:
pnpm exec tsx examples/01-hello-durable-agent.ts
pnpm exec tsx examples/02-crash-and-lease-takeover.ts
pnpm exec tsx examples/03-subagents-and-timers.ts
pnpm exec tsx examples/04-yaml-workflow-resume.ts
pnpm exec tsx examples/05-ts-python-shared-sqlite.ts
pnpm exec tsx examples/06-python-crash-ts-takeover.ts
```

| File | What it demonstrates |
|---|---|
| [`01-hello-durable-agent.ts`](01-hello-durable-agent.ts) | 15-line `StatefulAgentLoop` persisted to SQLite + reopening the same session across restarts (auto-switches to real LLM when `POWER_LOOP_API_KEY` is set) |
| [`02-crash-and-lease-takeover.ts`](02-crash-and-lease-takeover.ts) | Worker A crashes mid-lease, Worker B reclaims at `owner_epoch + 1`, stale Worker A is fenced out with `SessionLeaseLost` |
| [`03-subagents-and-timers.ts`](03-subagents-and-timers.ts) | Async child agent spawning (`spawn_agent` + `auto_close` + subtree subscriptions) and persistent `schedule_wakeup` timer firing |
| [`04-yaml-workflow-resume.ts`](04-yaml-workflow-resume.ts) | YAML 1.2 fan-out/fan-in DAG execution + post-completion selective `resume()` (untouched sibling branch is not re-executed) |
| [`05-ts-python-shared-sqlite.ts`](05-ts-python-shared-sqlite.ts) | TypeScript client enqueues into a shared SQLite DB, Python `power-loop` worker claims & executes (auto-detects local Python `power-loop` installation) |
| [`06-python-crash-ts-takeover.ts`](06-python-crash-ts-takeover.ts) | Real OS `SIGKILL` of a Python worker mid-turn (`owner_epoch=1`), read-only `power-loop inspect`, TypeScript worker reclaims at `owner_epoch=2`, stale epoch fenced with `SessionLeaseLost` |
