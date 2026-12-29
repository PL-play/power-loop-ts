/**
 * Example 06: Real OS-level cross-language SIGKILL crash & owner_epoch takeover.
 *
 * Demonstrates durable crash recovery across languages on a shared Schema 18 SQLite DB:
 *  1. Spawns a real Python `power-loop` worker OS process (falls back to a child Node
 *     worker if Python `power-loop` is not installed locally).
 *  2. The child worker opens the shared SQLite DB, creates a session, accepts a user
 *     turn, claims the session at `owner_epoch = 1` with a 250ms lease, and stalls.
 *  3. The parent process sends `SIGKILL` to the child PID (hard crash, zero cleanup).
 *  4. Read-only `power-loop inspect` prints the orphaned `running` session (`owner_epoch=1`).
 *  5. Once the 250ms lease expires, a TypeScript `@power-loop/sdk` worker opens the EXACT
 *     same SQLite DB (`schema: "verify"`), discovers the expired lease, atomically reclaims
 *     at `owner_epoch = 2`, proves a stale `owner_epoch = 1` write is rejected with
 *     `SessionLeaseLost`, and finishes the turn cleanly.
 *
 * Run:
 *   pnpm exec tsx examples/06-python-crash-ts-takeover.ts
 */
import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { formatInspection, inspectStore } from "../src/cli.js";
import {
  type ClaimedBatch,
  createTrustedActor,
  openStore,
  RuntimeInputStore,
  SessionLeaseLost,
  type TargetRef,
} from "../src/index.js";

interface ReadyPayload {
  ready: true;
  lang: "python" | "typescript";
  pid: number;
  store_id: string;
  session_id: string;
  message_id: string;
  owner_epoch: number;
}

const PYTHON_CRASHING_WORKER = `
import asyncio, json, os, sys
from power_loop import RuntimeDescriptor, TrustedActor
from power_loop.agent.runtime_store import RuntimeInputStore
from power_loop.runtime.store.factory import open_store

async def main(dsn: str) -> None:
    store = await open_store(dsn, table_prefix="pl_")
    port = RuntimeInputStore(store)
    actor = TrustedActor(tenant_id="tenant-1", principal_id="user-1", session_id=None)
    descriptor = RuntimeDescriptor(
        schema_version=2,
        kind="agent",
        definition_ref="demo/crash-takeover@215",
        model_profile_ref=None,
        tool_profile_ref="tools/default@215",
        hook_profile_ref="hooks/default@215",
        resource_profile_ref="resources/default@215",
        config={},
        host_context={},
    )
    target = await port.create_session(descriptor, actor=actor)
    receipt = await port.accept(
        target,
        "Analyze Q4 risk exposure",
        message_id="msg-sigkill-demo",
        actor=actor,
    )
    batch = await port.claim(target, node_id="py-worker-crash", boot_id="py-boot-1", ttl_s=0.25)
    if batch is None:
        raise RuntimeError("expected Python worker to claim session")
    print(json.dumps({
        "ready": True,
        "lang": "python",
        "pid": os.getpid(),
        "store_id": target.store_id,
        "session_id": target.session_id,
        "message_id": receipt.message_id,
        "owner_epoch": batch.owner_epoch,
    }), flush=True)
    # Simulate a hung turn until the parent delivers SIGKILL.
    await asyncio.sleep(60)

asyncio.run(main(sys.argv[1]))
`;

const TS_FALLBACK_CRASHING_WORKER = `
import {
  createTrustedActor,
  openStore,
  RuntimeInputStore,
  validateRuntimeDescriptor,
} from "./src/index.js";

const dsn = process.argv[1];
const store = await openStore(dsn, { tablePrefix: "pl_" });
const port = new RuntimeInputStore(store);
const actor = createTrustedActor("tenant-1", "user-1", null);
const target = await port.createSession(
  validateRuntimeDescriptor({
    schema_version: 2,
    kind: "agent",
    definition_ref: "demo/crash-takeover@215",
    model_profile_ref: null,
    tool_profile_ref: "tools/default@215",
    hook_profile_ref: "hooks/default@215",
    resource_profile_ref: "resources/default@215",
    config: {},
    host_context: {},
  }),
  { actor },
);
const receipt = await port.accept(target, "Analyze Q4 risk exposure", {
  messageId: "msg-sigkill-demo",
  actor,
});
const batch = await port.claim(target, { nodeId: "ts-worker-crash", bootId: "ts-boot-crash", ttlS: 0.25 });
if (!batch) throw new Error("expected fallback worker to claim session");
console.log(JSON.stringify({
  ready: true,
  lang: "typescript",
  pid: process.pid,
  store_id: target.store_id,
  session_id: target.session_id,
  message_id: receipt.message_id,
  owner_epoch: batch.ownerEpoch,
}));
setInterval(() => {}, 60_000);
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

async function spawnAndKillWorker(dsn: string): Promise<ReadyPayload> {
  const pyBin = detectPythonWithPowerLoop();
  const child = pyBin
    ? spawn(pyBin, ["-B", "-u", "-c", PYTHON_CRASHING_WORKER, dsn], {
        stdio: ["ignore", "pipe", "pipe"],
      })
    : spawn(
        process.execPath,
        ["--import", "tsx", "--input-type=module", "-e", TS_FALLBACK_CRASHING_WORKER, "--", dsn],
        {
          cwd: process.cwd(),
          stdio: ["ignore", "pipe", "pipe"],
        },
      );

  if (!pyBin) {
    console.log(
      "[info] Python `power-loop` not detected in PATH; using a child Node worker process for SIGKILL simulation.",
    );
  }

  let stderr = "";
  child.stderr.on("data", (chunk: Buffer) => {
    stderr += chunk.toString("utf8");
  });

  const ready = await new Promise<ReadyPayload>((resolve, reject) => {
    let buf = "";
    const timer = setTimeout(() => {
      child.kill("SIGKILL");
      reject(new Error(`Timed out waiting for worker readiness.\nstderr:\n${stderr}`));
    }, 10_000);

    child.stdout.on("data", (chunk: Buffer) => {
      buf += chunk.toString("utf8");
      const lines = buf.split("\n");
      buf = lines.pop() ?? "";
      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed.startsWith("{")) continue;
        try {
          const parsed = JSON.parse(trimmed) as ReadyPayload;
          if (parsed.ready) {
            clearTimeout(timer);
            resolve(parsed);
            return;
          }
        } catch {
          // ignore non-JSON log lines
        }
      }
    });

    child.once("exit", (code, signal) => {
      clearTimeout(timer);
      reject(
        new Error(
          `Worker exited before ready (code=${String(code)}, signal=${String(signal)}).\nstderr:\n${stderr}`,
        ),
      );
    });
  });

  console.log(
    `[step 1] ${ready.lang} worker (pid=${ready.pid}) claimed session=${ready.session_id} at owner_epoch=${ready.owner_epoch}`,
  );

  // Deliver a hard OS crash (SIGKILL) — zero graceful shutdown or cleanup
  const exitPromise = new Promise<{ code: number | null; signal: NodeJS.Signals | null }>((resolve) => {
    child.once("exit", (code, signal) => resolve({ code, signal }));
  });
  child.kill("SIGKILL");
  const died = await exitPromise;
  console.log(
    `[step 2] sent SIGKILL to pid=${ready.pid} -> process terminated (signal=${String(died.signal)})`,
  );
  return ready;
}

const dir = mkdtempSync(join(tmpdir(), "power-loop-ex06-"));
const dbPath = join(dir, "crash-takeover.db");
const dsn = `sqlite:///${dbPath}`;

try {
  const crashed = await spawnAndKillWorker(dsn);

  // Step 3: Inspect the shared SQLite DB right after the crash (strictly read-only)
  const midCrash = await inspectStore(dsn, { tablePrefix: "pl_" });
  console.log("\n[step 3] Read-only `power-loop inspect` immediately after SIGKILL:");
  console.log(formatInspection(midCrash));

  // Step 4: Wait for the 250ms lease to expire, then let TypeScript reclaim at owner_epoch = 2
  await new Promise((r) => setTimeout(r, 340));

  const store = await openStore(dsn, { tablePrefix: "pl_", schema: "verify" });
  const port = new RuntimeInputStore(store);
  const actor = createTrustedActor("tenant-1", "user-1", null);
  const target: TargetRef = { store_id: crashed.store_id, session_id: crashed.session_id };

  try {
    const expired = await port.discoverExpiredLeases({ limit: 16 });
    console.log(
      `\n[step 4] TypeScript rescue worker discovered ${expired.length} expired lease(s) in shared SQLite DB`,
    );
    if (expired.length < 1) {
      throw new Error("Expected at least 1 expired lease after SIGKILL + TTL");
    }

    const rescued = await port.reclaimRunning(target, {
      nodeId: "ts-rescue-worker",
      bootId: "ts-rescue-boot-1",
      ttlS: 30,
    });
    if (!rescued) {
      throw new Error("Expected TypeScript rescue worker to reclaim the crashed session");
    }
    if (rescued.ownerEpoch !== crashed.owner_epoch + 1) {
      throw new Error(`Expected owner_epoch=${crashed.owner_epoch + 1}, got ${rescued.ownerEpoch}`);
    }
    console.log(
      `[step 4] TypeScript worker reclaimed session=${target.session_id} at owner_epoch=${rescued.ownerEpoch}`,
    );

    // Step 5: Verify a stale owner_epoch=1 write (simulating a zombie worker) is atomically fenced out
    const staleHandle: ClaimedBatch = {
      ...rescued,
      ownerEpoch: crashed.owner_epoch,
    };
    let fenced = false;
    try {
      await port.final(staleHandle, {
        status: "completed",
        finalText: "stale result from dead epoch 1",
      });
    } catch (err) {
      if (err instanceof SessionLeaseLost) {
        fenced = true;
        console.log(
          `[step 5] stale owner_epoch=${crashed.owner_epoch} commit fenced out: ${err.name} (${err.message})`,
        );
      } else {
        throw err;
      }
    }
    if (!fenced) throw new Error("Expected SessionLeaseLost for stale owner_epoch=1 write");

    // Step 6: Commit the recovered turn cleanly at owner_epoch = 2
    await port.final(rescued, {
      status: "completed",
      finalText: `Recovered by TypeScript worker at owner_epoch=${rescued.ownerEpoch} after ${crashed.lang} SIGKILL.`,
    });

    const result = await port.getResult(
      { store_id: crashed.store_id, session_id: crashed.session_id, message_id: crashed.message_id },
      { actor },
    );
    if (result?.status !== "completed") {
      throw new Error(`Unexpected final result: ${JSON.stringify(result)}`);
    }
    console.log(`[step 6] final status=${result.status} text=${JSON.stringify(result.final_text)}`);
  } finally {
    await store.close();
  }

  // Step 7: Final read-only `power-loop inspect --session` view
  const afterRecovery = await inspectStore(dsn, {
    tablePrefix: "pl_",
    sessionId: crashed.session_id,
    messagesLimit: 10,
  });
  console.log("\n[step 7] Read-only `power-loop inspect --session` after recovery:");
  console.log(formatInspection(afterRecovery));
} finally {
  rmSync(dir, { recursive: true, force: true });
}
