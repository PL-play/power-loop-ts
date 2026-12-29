import { spawn, spawnSync } from "node:child_process";
import { randomBytes } from "node:crypto";
import { existsSync } from "node:fs";
import { resolve } from "node:path";
import * as readline from "node:readline";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import {
  AgentEventBus,
  assertTestDsn,
  CONTRACT_TABLES,
  connectDatabase,
  createInputRef,
  createTrustedActor,
  ensureTaskSchema,
  InMemoryWakeTransport,
  type LLMRequest,
  LLMResponse,
  type LLMService,
  type LLMStreamChunk,
  RegistryRuntimeFactory,
  Runtime,
  RuntimeClient,
  RuntimeInputStore,
  SessionLeaseLost,
  SessionStore,
  ToolRegistry,
  validateRuntimeDescriptor,
} from "../../src/index.js";

const REPO_ROOT = resolve(import.meta.dirname, "../..");
const SIBLING_PY_ROOT = resolve(REPO_ROOT, "../power-loop");
const POWER_LOOP_PY_ROOT =
  process.env.POWER_LOOP_PY_ROOT ?? (existsSync(SIBLING_PY_ROOT) ? SIBLING_PY_ROOT : "");

function resolvePythonWithPowerLoop(): string | null {
  const candidates = [
    process.env.POWER_LOOP_PY_BIN,
    resolve(SIBLING_PY_ROOT, ".venv/bin/python"),
    "python3",
  ].filter((x): x is string => Boolean(x));

  const checkCode = POWER_LOOP_PY_ROOT
    ? `import sys; sys.path.insert(0, ${JSON.stringify(POWER_LOOP_PY_ROOT)}); import power_loop`
    : "import power_loop";

  for (const bin of candidates) {
    const res = spawnSync(bin, ["-c", checkCode], { stdio: "ignore" });
    if (res.status === 0) return bin;
  }
  return null;
}

const PY_BIN = resolvePythonWithPowerLoop();

const PYTHON_BRIDGE_SCRIPT = `
import asyncio, json, sys, time
py_root = ${JSON.stringify(POWER_LOOP_PY_ROOT)}
if py_root:
    sys.path.insert(0, py_root)
from dataclasses import dataclass
from power_loop import (
    AgentHooks, AgentLoopConfig, ExecutionEnvironment,
    LLMResponse, LLMService, LLMStreamChunk,
    RegistryRuntimeFactory, Runtime, RuntimeDescriptor,
    TargetRef, TrustedActor,
)
from power_loop.agent.runtime_store import RuntimeInputStore, now_ms
from power_loop.agent.runtime_types import InputRef
from power_loop.contracts.errors import SessionLeaseLost
from power_loop.runtime.store.factory import open_store

@dataclass
class FixedLLM(LLMService):
    reply: str = "PY_OK"
    async def complete(self, request, **kwargs):
        return LLMResponse(raw_text=self.reply)
    def stream(self, request):
        async def _empty():
            if False:
                yield LLMStreamChunk()
        return _empty()
    async def close(self):
        return None

def make_desc():
    return RuntimeDescriptor(
        schema_version=2,
        kind="agent",
        definition_ref="xlang.agent@215",
        model_profile_ref=None,
        tool_profile_ref="spec.tools@215",
        hook_profile_ref="spec.hooks@215",
        resource_profile_ref="spec.resources@215",
        config={},
        host_context={},
    )

def make_rt(store, reply="PY_OK", node_id="py_node", boot_id="py_boot", register_def=True):
    factory = RegistryRuntimeFactory()
    if register_def:
        cfg = AgentLoopConfig(context_budget_tokens=10**9)
        model = FixedLLM(reply=reply)
        async def build(descriptor, context):
            return ExecutionEnvironment(model, None, cfg, hooks=AgentHooks())
        factory.register("xlang.agent@215", build)
    return Runtime(
        store=store,
        factory=factory,
        node_id=node_id,
        boot_id=boot_id,
        capacity=4,
        recovery_interval_s=None,
        timers_enabled=False,
        fuse_local_send=False,
    )

abandoned = {}

async def handle(op, params):
    dsn = params["dsn"]
    prefix = params["table_prefix"]
    actor = TrustedActor(params.get("tenant_id", "t1"), params.get("principal_id", "u1"), None)

    if op == "py_client_submit":
        store = await open_store(dsn, table_prefix=prefix, schema="auto_create")
        rt = make_rt(store, register_def=False)
        try:
            await rt.worker.start()
            target = await rt.client.create_session(make_desc(), actor=actor)
            rcpt = await rt.client.send(target, params["body"], message_id=params["message_id"], actor=actor)
            return {"store_id": store.store_id, "session_id": target.session_id, "message_id": rcpt.message_id}
        finally:
            await rt.worker.shutdown(timeout_s=3.0, cancel_running=False)
            await rt.client.aclose()
            await rt.transport.aclose()
            await store.close()

    if op == "py_client_wait":
        store = await open_store(dsn, table_prefix=prefix, schema="verify")
        rt = make_rt(store)
        try:
            ref = InputRef(store.store_id, params["session_id"], params["message_id"])
            res = await rt.client.wait(ref, actor=actor, deadline_ms=now_ms() + 15000)
            rows = await store._db.fetchall(
                f"SELECT role, content FROM {store.t.messages} WHERE session_id=? ORDER BY seq ASC",
                (params["session_id"],),
            )
            return {
                "status": res.status,
                "final_text": res.final_text,
                "send_index": res.send_index,
                "roles": [str(r["role"]) for r in rows],
            }
        finally:
            await rt.client.aclose()
            await rt.transport.aclose()
            await store.close()

    if op == "py_worker_execute":
        store = await open_store(dsn, table_prefix=prefix, schema="verify")
        rt = make_rt(store, reply=params["reply_text"], node_id=params.get("node_id", "py_w1"), boot_id=params.get("boot_id", "b_py1"))
        try:
            await rt.worker.start()
            await rt.worker.periodic_tick(limit=32)
            ref = InputRef(store.store_id, params["session_id"], params["message_id"])
            res = await rt.client.wait(ref, actor=actor, deadline_ms=now_ms() + 15000)
            srow = await store._db.fetchone(
                f"SELECT owner_epoch, execution_state FROM {store.t.sessions} WHERE session_id=?",
                (params["session_id"],),
            )
            return {
                "status": res.status,
                "final_text": res.final_text,
                "owner_epoch": int(srow["owner_epoch"]) if srow else None,
                "execution_state": str(srow["execution_state"]) if srow else None,
            }
        finally:
            await rt.worker.shutdown(timeout_s=5.0, cancel_running=True)
            await rt.client.aclose()
            await rt.transport.aclose()
            await store.close()

    if op == "py_submit_and_crash_mid_lease":
        store = await open_store(dsn, table_prefix=prefix, schema="auto_create")
        rt = make_rt(store, register_def=False)
        try:
            await rt.worker.start()
            target = await rt.client.create_session(make_desc(), actor=actor)
            rcpt = await rt.client.send(target, params["body"], message_id=params["message_id"], actor=actor)
            port = RuntimeInputStore(store)
            batch = await port.claim(target, node_id="py_crash_node", boot_id="py_crash_boot", ttl_s=float(params.get("ttl_s", 0.4)))
            assert batch is not None, "expected python claim to succeed"
            tok = f"ab_{target.session_id}_{batch.owner_epoch}"
            abandoned[tok] = batch
            return {
                "store_id": store.store_id,
                "session_id": target.session_id,
                "message_id": rcpt.message_id,
                "owner_epoch": batch.owner_epoch,
                "token": tok,
            }
        finally:
            await rt.worker.shutdown(timeout_s=3.0, cancel_running=False, release_leases=False)
            await rt.client.aclose()
            await rt.transport.aclose()
            await store.close()

    if op == "py_stale_final":
        batch = abandoned.pop(params["token"])
        store = await open_store(dsn, table_prefix=prefix, schema="verify")
        try:
            port = RuntimeInputStore(store)
            try:
                await port.final(batch, status="completed", final_text="stale_py_should_fail")
                return {"fenced": False, "error_type": None}
            except SessionLeaseLost as exc:
                return {"fenced": True, "error_type": type(exc).__name__}
        finally:
            await store.close()

    raise ValueError(f"unknown op: {op}")

async def main():
    loop = asyncio.get_running_loop()
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        req = json.loads(line)
        try:
            res = await handle(req["op"], req["params"])
            out = {"id": req["id"], "ok": True, "result": res}
        except Exception as exc:
            out = {"id": req["id"], "ok": False, "error": f"{type(exc).__name__}: {exc}"}
        sys.stdout.write(json.dumps(out) + "\\n")
        sys.stdout.flush()

asyncio.run(main())
`;

class PythonBridge {
  private proc: ReturnType<typeof spawn>;
  private rl: readline.Interface;
  private pending = new Map<
    string,
    { resolve: (resp: Record<string, unknown>) => void; reject: (err: Error) => void }
  >();
  private seq = 0;
  private stderrBuf = "";
  private closedErr: Error | null = null;

  constructor() {
    this.proc = spawn(PY_BIN!, ["-B", "-c", PYTHON_BRIDGE_SCRIPT], {
      stdio: ["pipe", "pipe", "pipe"],
      env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" },
    });
    this.proc.stderr?.on("data", (d) => {
      this.stderrBuf += String(d);
    });
    const failAll = (err: Error): void => {
      this.closedErr = err;
      for (const [id, entry] of this.pending.entries()) {
        this.pending.delete(id);
        entry.reject(err);
      }
    };
    this.proc.on("error", (err) => failAll(new Error(`PythonBridge spawn error: ${err.message}`)));
    this.proc.on("close", (code, sig) =>
      failAll(
        new Error(`PythonBridge exited prematurely (code=${code}, sig=${sig}); stderr=${this.stderrBuf}`),
      ),
    );
    this.rl = readline.createInterface({ input: this.proc.stdout! });
    this.rl.on("line", (line) => {
      if (!line.trim()) return;
      const resp = JSON.parse(line) as Record<string, unknown>;
      const entry = this.pending.get(String(resp.id));
      if (entry) {
        this.pending.delete(String(resp.id));
        entry.resolve(resp);
      }
    });
  }

  async call(op: string, params: Record<string, unknown>): Promise<Record<string, unknown>> {
    if (this.closedErr) throw this.closedErr;
    const id = `xl_${++this.seq}`;
    const resp = await new Promise<Record<string, unknown>>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`PythonBridge timeout on ${op}; stderr=${this.stderrBuf}`));
      }, 25_000);
      this.pending.set(id, {
        resolve: (r) => {
          clearTimeout(timer);
          resolve(r);
        },
        reject: (err) => {
          clearTimeout(timer);
          reject(err);
        },
      });
      this.proc.stdin!.write(`${JSON.stringify({ id, op, params })}\n`);
    });
    if (!resp.ok) {
      throw new Error(`PythonBridge ${op} failed: ${String(resp.error)}\nstderr=${this.stderrBuf}`);
    }
    return resp.result as Record<string, unknown>;
  }

  async close(): Promise<void> {
    this.proc.stdin?.end();
    this.rl.close();
    await new Promise<void>((r) => this.proc.once("close", () => r()));
  }
}

async function dropPrefixed(dsn: string, prefix: string): Promise<void> {
  const db = await connectDatabase(dsn);
  try {
    for (const table of [...CONTRACT_TABLES, "schema_migrations"]) {
      await db.execute(`DROP TABLE IF EXISTS ${prefix}${table}`);
    }
  } finally {
    await db.close();
  }
}

function makeDescriptor() {
  return validateRuntimeDescriptor({
    schema_version: 2,
    kind: "agent",
    definition_ref: "xlang.agent@215",
    model_profile_ref: null,
    tool_profile_ref: "spec.tools@215",
    hook_profile_ref: "spec.hooks@215",
    resource_profile_ref: "spec.resources@215",
    config: {},
    host_context: {},
  });
}

const dbs: { dialect: "postgres" | "mysql"; dsn: string }[] = [];
if (process.env.POWER_LOOP_TEST_PG_DSN) {
  assertTestDsn(process.env.POWER_LOOP_TEST_PG_DSN);
  dbs.push({ dialect: "postgres", dsn: process.env.POWER_LOOP_TEST_PG_DSN });
}
if (process.env.POWER_LOOP_TEST_MYSQL_DSN) {
  assertTestDsn(process.env.POWER_LOOP_TEST_MYSQL_DSN);
  dbs.push({ dialect: "mysql", dsn: process.env.POWER_LOOP_TEST_MYSQL_DSN });
}

describe.skipIf(dbs.length === 0 || !PY_BIN)(
  "Phase 5 Cross-Language RuntimeClient <-> RuntimeWorker Interop",
  () => {
    let py: PythonBridge;

    beforeAll(() => {
      py = new PythonBridge();
    });

    afterAll(async () => {
      await py.close();
    });

    for (const targetDb of dbs) {
      describe(`dialect: ${targetDb.dialect}`, () => {
        it("1. Python RuntimeClient submit -> TS RuntimeWorker (tool round) -> Python RuntimeClient.wait()", async () => {
          const prefix = `pl_xl_${randomBytes(4).toString("hex")}_`;
          const actor = createTrustedActor("t1", "u1", null);
          try {
            const submitted = await py.call("py_client_submit", {
              dsn: targetDb.dsn,
              table_prefix: prefix,
              body: "compute cross-lang badge",
              message_id: "m_py_to_ts_1",
            });

            const rawDb = await connectDatabase(targetDb.dsn);
            const { storeId } = await ensureTaskSchema(rawDb, prefix, { create: false });
            const store = new SessionStore(rawDb, { storeId, tablePrefix: prefix });

            let toolCalled = false;
            const tools = new ToolRegistry();
            tools.register(
              {
                name: "make_badge",
                description: "Creates cross-language verification badge",
                inputSchema: { type: "object", properties: { tag: { type: "string" } }, required: ["tag"] },
              },
              async (args: Record<string, unknown>) => {
                toolCalled = true;
                return JSON.stringify({ badge: `TS_WORKER_BADGE_${String(args.tag)}` });
              },
            );

            let round = 0;
            const llm: LLMService = {
              async complete(_req: LLMRequest): Promise<LLMResponse> {
                round += 1;
                if (round === 1) {
                  return new LLMResponse({
                    rawText: "",
                    toolCalls: [
                      {
                        id: "tc_xl_1",
                        type: "function",
                        function: { name: "make_badge", arguments: JSON.stringify({ tag: "OK" }) },
                      },
                    ],
                    finishReason: "tool_calls",
                  });
                }
                return new LLMResponse({ rawText: "TS_WORKER_BADGE_OK", finishReason: "stop" });
              },
              async *stream(): AsyncIterable<LLMStreamChunk> {},
              async close(): Promise<void> {},
            };

            const factory = new RegistryRuntimeFactory();
            factory.register("xlang.agent@215", () => ({
              llm,
              toolRegistry: tools,
              bus: new AgentEventBus(),
            }));
            const tsRt = new Runtime({
              store,
              factory,
              nodeId: "ts_w1",
              bootId: "b_ts1",
              recoveryIntervalS: null,
              fuseLocalSend: false,
            });
            try {
              await tsRt.start();
              const tick = await tsRt.worker.periodicTick();
              expect(tick.claimed).toBe(1);
              const tsRes = await tsRt.client.wait(
                createInputRef(storeId, String(submitted.session_id), "m_py_to_ts_1"),
                { actor, deadlineMs: Date.now() + 15_000 },
              );
              expect(tsRes.status).toBe("completed");
              expect(toolCalled).toBe(true);
              await tsRt.aclose({ closeStore: false });
            } finally {
              await store.close();
            }

            const pyRes = await py.call("py_client_wait", {
              dsn: targetDb.dsn,
              table_prefix: prefix,
              session_id: submitted.session_id,
              message_id: "m_py_to_ts_1",
            });
            expect(pyRes.status).toBe("completed");
            expect(pyRes.final_text).toBe("TS_WORKER_BADGE_OK");
            expect(pyRes.roles).toEqual(["user", "assistant", "tool", "assistant"]);
          } finally {
            await dropPrefixed(targetDb.dsn, prefix);
          }
        });

        it("2. TS RuntimeClient submit -> Python RuntimeWorker execute -> TS RuntimeClient.wait()", async () => {
          const prefix = `pl_xl_${randomBytes(4).toString("hex")}_`;
          const actor = createTrustedActor("t1", "u1", null);
          try {
            const rawDb = await connectDatabase(targetDb.dsn);
            const { storeId } = await ensureTaskSchema(rawDb, prefix, { create: true });
            const store = new SessionStore(rawDb, { storeId, tablePrefix: prefix });
            const port = new RuntimeInputStore(store);
            const client = new RuntimeClient({
              store,
              port,
              wakeTransport: new InMemoryWakeTransport(),
              fuseLocalSend: false,
            });
            try {
              const target = await port.createSession(makeDescriptor(), { actor });
              const rcpt = await client.send(target, "hello python worker", {
                messageId: "m_ts_to_py_1",
                actor,
              });
              expect(rcpt.newly_accepted).toBe(true);

              const pyExec = await py.call("py_worker_execute", {
                dsn: targetDb.dsn,
                table_prefix: prefix,
                session_id: target.session_id,
                message_id: "m_ts_to_py_1",
                reply_text: "PY_WORKER_REPLY_OK",
              });
              expect(pyExec.status).toBe("completed");

              const tsRes = await client.wait(rcpt.input_ref!, {
                actor,
                deadlineMs: Date.now() + 15_000,
              });
              expect(tsRes.status).toBe("completed");
              expect(tsRes.final_text).toBe("PY_WORKER_REPLY_OK");

              const msgs = await store.listMessages(target.session_id, { limit: 10 });
              expect(msgs.items.map((m) => m.role)).toEqual(["user", "assistant"]);
              expect(msgs.items[1]?.content).toBe("PY_WORKER_REPLY_OK");
            } finally {
              await store.close();
            }
          } finally {
            await dropPrefixed(targetDb.dsn, prefix);
          }
        });

        it("3. Python Worker mid-lease crash -> TS RuntimeWorker owner_epoch+1 takeover & stale fence", async () => {
          const prefix = `pl_xl_${randomBytes(4).toString("hex")}_`;
          const actor = createTrustedActor("t1", "u1", null);
          try {
            const crashed = await py.call("py_submit_and_crash_mid_lease", {
              dsn: targetDb.dsn,
              table_prefix: prefix,
              body: "recover me in ts",
              message_id: "m_crash_py_1",
              ttl_s: 0.4,
            });
            expect(crashed.owner_epoch).toBe(1);

            // Wait for Python's 400ms lease to expire
            await new Promise((r) => setTimeout(r, 600));

            const rawDb = await connectDatabase(targetDb.dsn);
            const { storeId } = await ensureTaskSchema(rawDb, prefix, { create: false });
            const store = new SessionStore(rawDb, { storeId, tablePrefix: prefix });
            const llm: LLMService = {
              async complete(): Promise<LLMResponse> {
                return new LLMResponse({ rawText: "RECOVERED_BY_TS_EPOCH_2", finishReason: "stop" });
              },
              async *stream(): AsyncIterable<LLMStreamChunk> {},
              async close(): Promise<void> {},
            };
            const factory = new RegistryRuntimeFactory();
            factory.register("xlang.agent@215", () => ({ llm }));
            const tsRt = new Runtime({
              store,
              factory,
              nodeId: "ts_takeover",
              bootId: "b_ts_takeover",
              recoveryIntervalS: null,
              fuseLocalSend: false,
            });
            try {
              await tsRt.start();
              const tick = await tsRt.worker.periodicTick();
              expect(tick.reclaimed).toBe(1);
              const res = await tsRt.client.wait(
                createInputRef(storeId, String(crashed.session_id), "m_crash_py_1"),
                { actor, deadlineMs: Date.now() + 15_000 },
              );
              expect(res.status).toBe("completed");
              expect(res.final_text).toBe("RECOVERED_BY_TS_EPOCH_2");
              const srow = await store.getSession(String(crashed.session_id));
              expect(Number(srow?.owner_epoch)).toBe(2);
              await tsRt.aclose({ closeStore: false });
            } finally {
              await store.close();
            }

            // Stale Python worker commit MUST be fenced with SessionLeaseLost
            const fence = await py.call("py_stale_final", {
              dsn: targetDb.dsn,
              table_prefix: prefix,
              token: crashed.token,
            });
            expect(fence).toEqual({ fenced: true, error_type: "SessionLeaseLost" });
          } finally {
            await dropPrefixed(targetDb.dsn, prefix);
          }
        });

        it("4. TS Worker mid-lease crash -> Python RuntimeWorker owner_epoch+1 takeover & stale fence", async () => {
          const prefix = `pl_xl_${randomBytes(4).toString("hex")}_`;
          const actor = createTrustedActor("t1", "u1", null);
          try {
            const rawDb = await connectDatabase(targetDb.dsn);
            const { storeId } = await ensureTaskSchema(rawDb, prefix, { create: true });
            const store = new SessionStore(rawDb, { storeId, tablePrefix: prefix });
            const port = new RuntimeInputStore(store);
            const client = new RuntimeClient({
              store,
              port,
              wakeTransport: new InMemoryWakeTransport(),
              fuseLocalSend: false,
            });
            try {
              const target = await port.createSession(makeDescriptor(), { actor });
              const rcpt = await client.send(target, "recover me in py", {
                messageId: "m_crash_ts_1",
                actor,
              });
              const staleBatch = await port.claim(target, {
                nodeId: "ts_crash_node",
                bootId: "b_ts_crash",
                ttlS: 0.4,
              });
              expect(staleBatch).not.toBeNull();
              expect(staleBatch!.ownerEpoch).toBe(1);

              // Wait for TS's 400ms lease to expire
              await new Promise((r) => setTimeout(r, 600));

              const pyTakeover = await py.call("py_worker_execute", {
                dsn: targetDb.dsn,
                table_prefix: prefix,
                session_id: target.session_id,
                message_id: "m_crash_ts_1",
                reply_text: "RECOVERED_BY_PY_EPOCH_2",
                node_id: "py_takeover",
                boot_id: "b_py_takeover",
              });
              expect(pyTakeover.status).toBe("completed");
              expect(pyTakeover.final_text).toBe("RECOVERED_BY_PY_EPOCH_2");
              expect(pyTakeover.owner_epoch).toBe(2);

              // Stale TS worker commit MUST be fenced with SessionLeaseLost
              await expect(
                port.final(staleBatch!, { status: "completed", finalText: "stale_ts_should_fail" }),
              ).rejects.toThrow(SessionLeaseLost);

              const tsRes = await client.wait(rcpt.input_ref!, {
                actor,
                deadlineMs: Date.now() + 15_000,
              });
              expect(tsRes.status).toBe("completed");
              expect(tsRes.final_text).toBe("RECOVERED_BY_PY_EPOCH_2");
            } finally {
              await store.close();
            }
          } finally {
            await dropPrefixed(targetDb.dsn, prefix);
          }
        });
      });
    }
  },
);
