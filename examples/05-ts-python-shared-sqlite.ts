/**
 * Example 05: Live TypeScript <-> Python same-database interoperability.
 *
 * Step 1 (TypeScript): Opens a shared SQLite database, creates a Schema 18 session,
 *   and enqueues a message without running a local worker (`fuseLocalSend: false`).
 * Step 2 (Python): Spawns a Python `power-loop` worker pointing at the EXACT same
 *   SQLite file and `table_prefix="pl_"`. The Python worker claims the session at
 *   `owner_epoch = 1`, executes, and writes the result directly to the shared tables.
 * Step 3 (TypeScript): Reads the completed result and messages back from the same DB.
 *
 * If Python `power-loop` is not installed locally, the script detects it and falls back
 * to a second TypeScript worker process simulation while printing the exact Python command.
 *
 * Run:
 *   pnpm exec tsx examples/05-ts-python-shared-sqlite.ts
 */
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  createTrustedActor,
  EchoLLMService,
  openStore,
  RegistryRuntimeFactory,
  Runtime,
  validateRuntimeDescriptor,
} from "../src/index.js";

const dir = mkdtempSync(join(tmpdir(), "power-loop-ex05-"));
const dbPath = join(dir, "shared.db");
const dsn = `sqlite:///${dbPath}`;

const PYTHON_WORKER_SNIPPET = `
import asyncio, sys
from power_loop import (
    AgentHooks, AgentLoopConfig, ExecutionEnvironment,
    LLMResponse, LLMService, LLMStreamChunk,
    RegistryRuntimeFactory, Runtime, TrustedActor,
)
from power_loop.runtime.store.factory import open_store

class PythonWorkerLLM(LLMService):
    async def complete(self, request, **kwargs):
        return LLMResponse(raw_text="Processed by Python worker over shared Schema 18 SQLite!")
    def stream(self, request):
        async def _empty():
            if False:
                yield LLMStreamChunk()
        return _empty()
    async def close(self):
        return None

async def main(dsn):
    store = await open_store(dsn, table_prefix="pl_", schema="verify")
    factory = RegistryRuntimeFactory()
    cfg = AgentLoopConfig(context_budget_tokens=10**9)
    model = PythonWorkerLLM()
    async def build(descriptor, context):
        return ExecutionEnvironment(model, None, cfg, hooks=AgentHooks())
    factory.register("xlang/demo@215", build)

    rt = Runtime(
        store=store,
        factory=factory,
        node_id="py-worker-1",
        boot_id="py-boot-1",
        recovery_interval_s=None,
        timers_enabled=False,
        fuse_local_send=False,
    )
    try:
        await rt.worker.start()
        await rt.worker.periodic_tick(limit=16)
        await rt.worker.shutdown(timeout_s=5.0, cancel_running=False)
    finally:
        await rt.client.aclose()
        await rt.transport.aclose()
        await store.close()

asyncio.run(main(sys.argv[1]))
`;

function detectPythonWithPowerLoop(): string | null {
  const candidates = [
    process.env.POWER_LOOP_PY_BIN,
    join(process.cwd(), "..", "power-loop", ".venv", "bin", "python"),
    "python3",
  ].filter((x): x is string => Boolean(x));

  for (const bin of candidates) {
    const check = spawnSync(bin, ["-c", "import power_loop"], { stdio: "ignore" });
    if (check.status === 0) return bin;
  }
  return null;
}

const actor = createTrustedActor("tenant-1", "user-1", null);
const store = await openStore(dsn, { tablePrefix: "pl_" });

// Client-only TS Runtime (no local agent definitions registered -> waits for external worker)
const tsClientRuntime = new Runtime({
  store,
  factory: new RegistryRuntimeFactory(),
  nodeId: "ts-client-1",
  fuseLocalSend: false,
  recoveryIntervalS: null,
  timersEnabled: false,
});

try {
  const target = await tsClientRuntime.openSession(
    validateRuntimeDescriptor({
      schema_version: 2,
      kind: "agent",
      definition_ref: "xlang/demo@215",
      model_profile_ref: null,
      tool_profile_ref: "tools/default@215",
      hook_profile_ref: "hooks/default@215",
      resource_profile_ref: "resources/default@215",
      config: {},
      host_context: {},
    }),
    { actor },
  );

  const receipt = await tsClientRuntime.client.send(target, "Run cross-language analysis", {
    messageId: "msg-xlang-1",
    actor,
  });
  console.log(
    `[ts-client] enqueued session=${target.session_id} message_id=${receipt.message_id} into ${dbPath}`,
  );

  const pyBin = detectPythonWithPowerLoop();
  if (pyBin) {
    console.log(`[py-worker] launching Python power-loop worker (${pyBin}) against the same SQLite file...`);
    const run = spawnSync(pyBin, ["-B", "-c", PYTHON_WORKER_SNIPPET, dsn], { encoding: "utf8" });
    if (run.status !== 0) {
      throw new Error(`Python worker failed:\n${run.stderr || run.stdout}`);
    }
  } else {
    console.log(
      "[info] Python `power-loop` package not found in PATH; install with `pip install power-loop`",
    );
    console.log("[info] Falling back to a second TypeScript worker against the same SQLite file...");
    const store2 = await openStore(dsn, { tablePrefix: "pl_", schema: "verify" });
    const factory2 = new RegistryRuntimeFactory();
    factory2.register("xlang/demo@215", () => ({
      llm: new EchoLLMService({ reply: "Processed by secondary worker over shared Schema 18 SQLite!" }),
    }));
    const worker2 = new Runtime({
      store: store2,
      factory: factory2,
      nodeId: "ts-worker-2",
      recoveryIntervalS: null,
      timersEnabled: false,
      fuseLocalSend: false,
    });
    try {
      await worker2.start();
      await worker2.worker.periodicTick();
      await worker2.aclose();
    } catch (err) {
      await worker2.aclose();
      throw err;
    }
  }

  // TypeScript client reads back the result written by the external worker
  const result = await tsClientRuntime.client.wait(receipt.input_ref!, {
    actor,
    deadlineMs: Date.now() + 5000,
  });
  const messages = await store.listMessages(target.session_id, { limit: 20 });
  console.log(`[ts-client] observed completed result: status=${result.status}`);
  console.log(`[ts-client] final_text=${JSON.stringify(result.final_text)}`);
  console.log(`[ts-client] shared pl_messages rows=${messages.items.length}`);
} finally {
  await tsClientRuntime.aclose();
  rmSync(dir, { recursive: true, force: true });
}
