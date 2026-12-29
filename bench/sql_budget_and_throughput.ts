/**
 * Reproducible SQL statement budget & durable throughput benchmark for `@power-loop/sdk`.
 *
 * Measures:
 *  1. Control-plane SQL budgets on SQLite (`node:sqlite`):
 *     - Standard 3-tx path (`accept` + `claim` + `final`): budget <= 10 SQL, 3 tx, 0 legacy
 *     - Fused 2-tx path (`acceptAndClaim` + `final`): budget <= 7 SQL, 2 tx, 0 legacy
 *     - End-to-end `StatefulAgentLoop` 0 tool rounds vs 3 tool rounds:
 *       verifies +0 control-plane SQL (`sessions`/`follow_up_queue`/`timers`) per tool round.
 *  2. Durable end-to-end throughput & latency on on-disk SQLite WAL:
 *     - Sequential turns (1 session x N turns)
 *     - Concurrent fan-out (K sessions x M turns each)
 *
 * Run:
 *   pnpm run bench            # full benchmark (Markdown table)
 *   pnpm run bench:smoke      # fast CI check
 *   pnpm exec tsx bench/sql_budget_and_throughput.ts --json
 */
import { mkdtempSync, rmSync } from "node:fs";
import { cpus, platform, release, tmpdir } from "node:os";
import { join } from "node:path";
import { performance } from "node:perf_hooks";
import { parseArgs } from "node:util";
import {
  createTrustedActor,
  EchoLLMService,
  ensureTaskSchema,
  type LLMRequest,
  LLMResponse,
  type LLMService,
  type LLMStreamChunk,
  RuntimeInputStore,
  SessionStore,
  SqlCountingDatabase,
  SqliteDatabase,
  StatefulAgentLoop,
  ToolRegistry,
  VERSION,
  validateRuntimeDescriptor,
} from "../src/index.js";

interface SqlBudgetRow {
  scenario: string;
  totalSql: number;
  controlSql: number;
  transactions: number;
  legacySql: number;
  budget: string;
  pass: boolean;
}

interface ThroughputRow {
  scenario: string;
  sessions: number;
  totalTurns: number;
  elapsedMs: number;
  turnsPerSec: number;
  p50Ms: number;
  p95Ms: number;
  p99Ms: number;
}

const TARGET_TABLE_RE =
  /^\s*(?:insert\s+(?:or\s+\w+\s+|ignore\s+)?into|update|delete\s+from)\s+([a-z0-9_]+)/i;
const SELECT_TABLE_RE = /^\s*select\b[\s\S]*?\bfrom\s+([a-z0-9_]+)/i;

function isControlPlaneSql(sql: string): boolean {
  const m = TARGET_TABLE_RE.exec(sql) ?? SELECT_TABLE_RE.exec(sql);
  const tbl = m?.[1]?.toLowerCase() ?? "";
  return tbl === "pl_sessions" || tbl === "pl_follow_up_queue" || tbl === "pl_timers";
}

function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[idx] ?? 0;
}

function round(n: number, digits = 2): number {
  const factor = 10 ** digits;
  return Math.round(n * factor) / factor;
}

class ToolRoundsLLM implements LLMService {
  private calls = 0;
  constructor(private readonly toolRounds: number) {}

  reset(): void {
    this.calls = 0;
  }

  async complete(_request: LLMRequest): Promise<LLMResponse> {
    this.calls += 1;
    if (this.calls <= this.toolRounds) {
      return new LLMResponse({
        rawText: "",
        finishReason: "tool_calls",
        toolCalls: [
          {
            id: `tc_${this.calls}`,
            type: "function",
            function: {
              name: "ping_tool",
              arguments: JSON.stringify({ step: this.calls }),
            },
          },
        ],
      });
    }
    return new LLMResponse({
      rawText: `done-after-${this.toolRounds}-tool-rounds`,
      finishReason: "stop",
    });
  }

  async *stream(request: LLMRequest): AsyncIterable<LLMStreamChunk> {
    const resp = await this.complete(request);
    yield {
      deltaText: resp.rawText,
      think: "",
      toolCalls: resp.toolCalls,
      tokenUsage: resp.tokenUsage,
      finishReason: resp.finishReason,
      isFinal: true,
    };
  }

  async close(): Promise<void> {}
}

async function measureSqlBudgets(): Promise<SqlBudgetRow[]> {
  const rawDb = SqliteDatabase.connect(":memory:");
  const counted = new SqlCountingDatabase(rawDb);
  const { storeId } = await ensureTaskSchema(counted, "pl_", { create: true });
  const store = new SessionStore(counted, { storeId, tablePrefix: "pl_" });
  const port = new RuntimeInputStore(store);
  const actor = createTrustedActor("bench-tenant", "bench-user", null);
  const desc = validateRuntimeDescriptor({
    schema_version: 2,
    kind: "agent",
    definition_ref: "bench/sql@215",
    model_profile_ref: null,
    tool_profile_ref: "tools/default@215",
    hook_profile_ref: "hooks/default@215",
    resource_profile_ref: "resources/default@215",
    config: {},
    host_context: {},
  });
  const target = await port.createSession(desc, { actor });

  const rows: SqlBudgetRow[] = [];

  try {
    // 1. Standard 3-tx path: accept + claim + final
    counted.reset();
    await port.accept(target, "standard hello", { messageId: "m_std", actor });
    const stdBatch = await port.claim(target, { nodeId: "bench-n1", bootId: "b1", ttlS: 30 });
    if (!stdBatch) throw new Error("expected claim batch");
    await port.final(stdBatch, { status: "completed", finalText: "standard reply" });
    const stdTotal = counted.records.length;
    const stdCtrl = counted.records.filter((r) => isControlPlaneSql(r.sql)).length;
    const stdLegacy = counted.counts().legacy_job_control;
    rows.push({
      scenario: "Standard send (accept + claim + final)",
      totalSql: stdTotal,
      controlSql: stdCtrl,
      transactions: counted.transactionCount,
      legacySql: stdLegacy,
      budget: "<= 10 SQL, 3 tx, 0 legacy",
      pass: stdTotal <= 10 && counted.transactionCount === 3 && stdLegacy === 0,
    });

    // 2. Fused 2-tx path: acceptAndClaim + final
    counted.reset();
    const { batch: fusedBatch } = await port.acceptAndClaim(target, "fused hello", {
      messageId: "m_fused",
      actor,
      nodeId: "bench-n1",
      bootId: "b1",
      ttlS: 30,
    });
    if (!fusedBatch) throw new Error("expected fused batch");
    await port.final(fusedBatch, { status: "completed", finalText: "fused reply" });
    const fusedTotal = counted.records.length;
    const fusedCtrl = counted.records.filter((r) => isControlPlaneSql(r.sql)).length;
    const fusedLegacy = counted.counts().legacy_job_control;
    rows.push({
      scenario: "Fused send (acceptAndClaim + final)",
      totalSql: fusedTotal,
      controlSql: fusedCtrl,
      transactions: counted.transactionCount,
      legacySql: fusedLegacy,
      budget: "<= 7 SQL, 2 tx, 0 legacy",
      pass: fusedTotal <= 7 && counted.transactionCount === 2 && fusedLegacy === 0,
    });

    // 3. End-to-end StatefulAgentLoop: 0 tool rounds vs 3 tool rounds -> +0 control SQL/round
    const registry = new ToolRegistry();
    registry.register(
      {
        name: "ping_tool",
        description: "Minimal benchmark tool",
        inputSchema: { type: "object", properties: { step: { type: "number" } } },
      },
      async (args) => ({ ok: true, step: args.step ?? 0 }),
    );

    const llm0 = new ToolRoundsLLM(0);
    const loop0 = new StatefulAgentLoop({ llm: llm0, store, toolRegistry: registry });
    // Warm up session creation outside the per-turn measurement
    await loop0.send("warmup", { sessionId: "bench_loop_0" });
    llm0.reset();
    counted.reset();
    const turn0 = await loop0.send("zero-tool turn", { sessionId: "bench_loop_0" });
    if (turn0.status !== "completed") throw new Error(`0-tool turn failed: ${turn0.status}`);
    const loop0Total = counted.records.length;
    const loop0Ctrl = counted.records.filter((r) => isControlPlaneSql(r.sql)).length;
    const loop0Tx = counted.transactionCount;
    const loop0Legacy = counted.counts().legacy_job_control;

    const llm3 = new ToolRoundsLLM(3);
    const loop3 = new StatefulAgentLoop({ llm: llm3, store, toolRegistry: registry });
    await loop3.send("warmup", { sessionId: "bench_loop_3" });
    llm3.reset();
    counted.reset();
    const turn3 = await loop3.send("three-tool turn", { sessionId: "bench_loop_3" });
    if (turn3.status !== "completed") throw new Error(`3-tool turn failed: ${turn3.status}`);
    const loop3Total = counted.records.length;
    const loop3Ctrl = counted.records.filter((r) => isControlPlaneSql(r.sql)).length;
    const loop3Tx = counted.transactionCount;
    const loop3Legacy = counted.counts().legacy_job_control;
    const ctrlDelta = loop3Ctrl - loop0Ctrl;

    rows.push({
      scenario: "StatefulAgentLoop (0 tool rounds)",
      totalSql: loop0Total,
      controlSql: loop0Ctrl,
      transactions: loop0Tx,
      legacySql: loop0Legacy,
      budget: "baseline (0 legacy)",
      pass: loop0Legacy === 0,
    });
    rows.push({
      scenario: "StatefulAgentLoop (3 tool rounds)",
      totalSql: loop3Total,
      controlSql: loop3Ctrl,
      transactions: loop3Tx,
      legacySql: loop3Legacy,
      budget: `control delta ${ctrlDelta >= 0 ? `+${ctrlDelta}` : ctrlDelta} (must be +0)`,
      pass: ctrlDelta === 0 && loop3Legacy === 0,
    });
  } finally {
    await store.close();
  }

  return rows;
}

async function measureThroughput(seqTurns: number, fanoutSessions: number, fanoutTurnsPerSession: number): Promise<ThroughputRow[]> {
  const dir = mkdtempSync(join(tmpdir(), "power-loop-bench-"));
  const dsn = `sqlite:///${join(dir, "bench.db")}`;
  const llm = new EchoLLMService({ reply: "ok" });
  const loop = new StatefulAgentLoop({ dsn, llm });

  try {
    // Warm up schema & WAL initialization
    await loop.send("warmup", { sessionId: "seq-session" });

    // 1. Sequential durable turns on 1 session
    const seqLatencies: number[] = [];
    const seqStart = performance.now();
    for (let i = 0; i < seqTurns; i++) {
      const t0 = performance.now();
      const res = await loop.send(`turn-${i}`, { sessionId: "seq-session" });
      if (res.status !== "completed") throw new Error(`seq turn ${i} failed: ${res.status}`);
      seqLatencies.push(performance.now() - t0);
    }
    const seqElapsed = performance.now() - seqStart;
    seqLatencies.sort((a, b) => a - b);

    // 2. Concurrent multi-session fan-out on the same SQLite WAL database
    const fanLatencies: number[] = [];
    const fanStart = performance.now();
    await Promise.all(
      Array.from({ length: fanoutSessions }, async (_, sIdx) => {
        const sid = `fanout-session-${sIdx}`;
        for (let t = 0; t < fanoutTurnsPerSession; t++) {
          const t0 = performance.now();
          const res = await loop.send(`s${sIdx}-t${t}`, { sessionId: sid });
          if (res.status !== "completed") throw new Error(`fanout ${sid} turn ${t} failed: ${res.status}`);
          fanLatencies.push(performance.now() - t0);
        }
      }),
    );
    const fanElapsed = performance.now() - fanStart;
    fanLatencies.sort((a, b) => a - b);
    const fanTotal = fanoutSessions * fanoutTurnsPerSession;

    return [
      {
        scenario: "Sequential durable turns (SQLite WAL)",
        sessions: 1,
        totalTurns: seqTurns,
        elapsedMs: round(seqElapsed, 1),
        turnsPerSec: round((seqTurns / seqElapsed) * 1000, 1),
        p50Ms: round(percentile(seqLatencies, 50), 2),
        p95Ms: round(percentile(seqLatencies, 95), 2),
        p99Ms: round(percentile(seqLatencies, 99), 2),
      },
      {
        scenario: `Concurrent fan-out (${fanoutSessions} sessions, SQLite WAL)`,
        sessions: fanoutSessions,
        totalTurns: fanTotal,
        elapsedMs: round(fanElapsed, 1),
        turnsPerSec: round((fanTotal / fanElapsed) * 1000, 1),
        p50Ms: round(percentile(fanLatencies, 50), 2),
        p95Ms: round(percentile(fanLatencies, 95), 2),
        p99Ms: round(percentile(fanLatencies, 99), 2),
      },
    ];
  } finally {
    await loop.close();
    rmSync(dir, { recursive: true, force: true });
  }
}

function formatMarkdown(
  env: Record<string, string | number>,
  sqlRows: SqlBudgetRow[],
  tpRows: ThroughputRow[],
): string {
  const lines: string[] = [
    `# @power-loop/sdk Benchmark (${env.sdkVersion})`,
    "",
    `- Runtime: Node.js ${env.nodeVersion} on ${env.os} (${env.cpuCount} vCPU)`,
    `- Storage: SQLite (\`node:sqlite\`, Schema 18 / Protocol 43, zero-latency stub LLM)`,
    "",
    "## 1. Control-Plane SQL Budgets",
    "",
    "| Scenario | Total SQL | Control SQL | Tx | Legacy SQL | Budget | Pass |",
    "|---|---:|---:|---:|---:|---|---|",
  ];
  for (const r of sqlRows) {
    lines.push(
      `| ${r.scenario} | ${r.totalSql} | ${r.controlSql} | ${r.transactions} | ${r.legacySql} | ${r.budget} | ${r.pass ? "PASS" : "FAIL"} |`,
    );
  }
  lines.push(
    "",
    "## 2. Durable End-to-End Throughput & Latency",
    "",
    "| Scenario | Sessions | Turns | Elapsed (ms) | Turns/sec | p50 (ms) | p95 (ms) | p99 (ms) |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
  );
  for (const r of tpRows) {
    lines.push(
      `| ${r.scenario} | ${r.sessions} | ${r.totalTurns} | ${r.elapsedMs} | ${r.turnsPerSec} | ${r.p50Ms} | ${r.p95Ms} | ${r.p99Ms} |`,
    );
  }
  return lines.join("\n");
}

const { values } = parseArgs({
  options: {
    smoke: { type: "boolean", default: false },
    json: { type: "boolean", default: false },
    turns: { type: "string" },
  },
});

const smoke = Boolean(values.smoke);
const seqTurns = values.turns ? Number.parseInt(values.turns, 10) : smoke ? 25 : 200;
const fanoutSessions = smoke ? 4 : 8;
const fanoutTurnsPerSession = smoke ? 6 : 25;

const env = {
  sdkVersion: VERSION,
  nodeVersion: process.version,
  os: `${platform()} ${release()}`,
  cpuCount: cpus().length,
  mode: smoke ? "smoke" : "full",
};

const sqlBudgets = await measureSqlBudgets();
const throughput = await measureThroughput(seqTurns, fanoutSessions, fanoutTurnsPerSession);
const allPassed = sqlBudgets.every((r) => r.pass);

if (values.json) {
  console.log(JSON.stringify({ env, sqlBudgets, throughput, allPassed }, null, 2));
} else {
  console.log(formatMarkdown(env, sqlBudgets, throughput));
}

if (!allPassed) {
  process.exitCode = 1;
}
