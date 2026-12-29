# Observability, Secret Redaction & Production Deployment

`@power-loop/sdk` is designed to scale from a single local SQLite file to a multi-node PostgreSQL 16 or MySQL 8.4 deployment with structured telemetry and bounded database growth.

---

## 1. Database Backends

### SQLite (Embedded Single-Node / Per-Workspace)

- Uses Node.js 22+ built-in **`node:sqlite`** (`DatabaseSync`) — zero native C++ addon builds.
- Automatically configures `PRAGMA busy_timeout = 5000`, `PRAGMA foreign_keys = ON`, `PRAGMA journal_mode = WAL`, `PRAGMA synchronous = NORMAL`, and `PRAGMA auto_vacuum = INCREMENTAL` on new file databases.
- Ideal for CLI tools, local desktop/agent sidecars, and per-instance isolated databases.

```ts
const store = await openStore("sqlite:///./data/agent.db", { tablePrefix: "pl_" });
```

### PostgreSQL 16 & MySQL 8.4 (Multi-Worker Production)

```ts
// PostgreSQL 16 (uses pg pool, text_pattern_ops index verification, pg_advisory_xact_lock)
const pgStore = await openStore("postgresql://user:pass@db.internal:5432/agents", {
  tablePrefix: "pl_",
});

// MySQL 8.4 (uses mysql2 pool, InnoDB utf8mb4_bin, GET_LOCK/RELEASE_LOCK)
const mysqlStore = await openStore("mysql://user:pass@db.internal:3306/agents", {
  tablePrefix: "pl_",
});
```

For multi-process / multi-container deployments sharing PostgreSQL or MySQL, pair `Runtime` with `DatabasePollingWakeTransport` so workers discover queued sessions and expired leases without requiring Redis:

```ts
import { DatabasePollingWakeTransport, Runtime, RuntimeInputStore } from "@power-loop/sdk";

const port = new RuntimeInputStore(pgStore);
const runtime = new Runtime({
  store: pgStore,
  factory,
  nodeId: process.env.HOSTNAME ?? "worker-1",
  wakeTransport: new DatabasePollingWakeTransport(port, { intervalMs: 500, pageSize: 64 }),
  sessionLeaseTtlS: 90,
  recoveryIntervalS: 30,
  capacity: 16,
});
```

---

## 2. Secret Redaction & Audit-Safe Logs

All contrib sinks pass event payloads through `sanitize()` (`src/contrib/redact.ts`), which **scrubs secrets before truncating** so partial keys/tokens never leak at truncation boundaries:

- Redacts sensitive keys (`api_key`, `authorization`, `token`, `secret`, `password`, `cookie`, etc.).
- Redacts value patterns (Bearer tokens, JWTs, `sk-*` keys, PEM private keys, DSN credentials).

### Rotating JSONL Audit Trail + Replay

```ts
import { AgentEventBus, attachJsonlSink, replay } from "@power-loop/sdk";

const bus = new AgentEventBus();
const sink = attachJsonlSink(bus, "./logs/agent-events.jsonl", {
  maxBytes: 10 * 1024 * 1024,
  backupCount: 5,
  redactValueSecrets: true,
});

// Later, replay persisted events (including rotated backups) for post-mortem analysis:
for (const event of replay("./logs/agent-events.jsonl")) {
  // inspect structured redacted events
}
```

### Structured Logging, Metrics & OpenTelemetry

- **Logging**: `attachLoggingSink(bus, logger)` emits redacted structured logs.
- **Metrics**: `attachMetricsSink(bus, backend)` supports:
  - `InMemoryMetricsBackend` (tests & diagnostics)
  - `PrometheusBackend` (dependency-free Prometheus text exposition via `backend.renderText()`)
  - `StatsDBackend` (UDP StatsD emitter)
- **OpenTelemetry**: `attachOtelSink(bus, tracer)` bridges session, round, LLM call, and tool execution lifecycle events into nested spans via `OtelSpanBridge` with bounded open-span protection (`MAX_OPEN_SPANS = 1024`).

---

## 3. Lifecycle Cleanup & Retention (`purgeExpired`)

Use cursor-paginated retention pruning (`purgeExpired`) to bound table growth safely without long table locks:

```ts
import { purgeExpired } from "@power-loop/sdk";

let afterSessionId: string | null = null;
do {
  const page = await purgeExpired(store, Date.now(), {
    limit: 200,
    afterSessionId,
    retentionDays: {
      sessions: 30,
      messages: 30,
      inbox: 7,
      runtime: 30,
      projections: 30,
    },
  });
  afterSessionId = page.next_after;
} while (afterSessionId !== null);
```

Active/busy sessions are automatically skipped during retention sweeps (`isSessionBusy`), and graceful shutdown (`await runtime.aclose({ timeoutS: 30, cancelRunning: false })`) stops timers, drains in-flight turns, releases leases cleanly, and closes database pools.
