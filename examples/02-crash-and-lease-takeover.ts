/**
 * Example 02: Crash recovery & atomic owner_epoch lease fencing.
 *
 * Demonstrates:
 *  1. Worker A claims a session at owner_epoch = 1 with a short lease.
 *  2. Worker A hangs past lease expiry; Worker B reclaims at owner_epoch = 2.
 *  3. Stale Worker A wakes up and attempts to commit — rejected with SessionLeaseLost.
 *  4. Worker B commits cleanly and the client receives the final result.
 *
 * Run:
 *   pnpm exec tsx examples/02-crash-and-lease-takeover.ts
 */
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  createTrustedActor,
  openStore,
  RuntimeInputStore,
  SessionLeaseLost,
  validateRuntimeDescriptor,
} from "../src/index.js";

const dir = mkdtempSync(join(tmpdir(), "power-loop-ex02-"));
const dsn = `sqlite:///${join(dir, "leases.db")}`;

const store = await openStore(dsn, { tablePrefix: "pl_" });
const port = new RuntimeInputStore(store);
const actor = createTrustedActor("tenant-1", "user-1", null);

try {
  const target = await port.createSession(
    validateRuntimeDescriptor({
      schema_version: 2,
      kind: "agent",
      definition_ref: "demo/fencing@215",
      model_profile_ref: null,
      tool_profile_ref: "tools/default@215",
      hook_profile_ref: "hooks/default@215",
      resource_profile_ref: "resources/default@215",
      config: {},
      host_context: {},
    }),
    { actor },
  );

  const receipt = await port.accept(target, "Generate nightly report", {
    messageId: "msg-crash-demo",
    actor,
  });

  // Worker A claims the session with a 60ms lease
  const batchA = await port.claim(target, { nodeId: "worker-a", bootId: "boot-a1", ttlS: 0.06 });
  if (!batchA) throw new Error("expected Worker A to claim the session");
  console.log(`[worker-a] claimed session=${target.session_id} owner_epoch=${batchA.ownerEpoch}`);

  // Simulate Worker A freezing / crashing past its lease deadline
  await new Promise((r) => setTimeout(r, 90));
  const expired = await port.discoverExpiredLeases({ limit: 16 });
  console.log(`[recovery] discovered expired running sessions: ${expired.length}`);

  // Worker B atomically reclaims the running session at owner_epoch + 1
  const batchB = await port.reclaimRunning(target, { nodeId: "worker-b", bootId: "boot-b1", ttlS: 30 });
  if (!batchB) throw new Error("expected Worker B to reclaim the expired session");
  console.log(`[worker-b] took over session=${target.session_id} owner_epoch=${batchB.ownerEpoch}`);

  // Stale Worker A wakes up and attempts a late write — fenced out atomically
  let fenced = false;
  try {
    await port.final(batchA, { status: "completed", finalText: "stale result from worker-a" });
  } catch (err) {
    if (err instanceof SessionLeaseLost) {
      fenced = true;
      console.log(`[worker-a] stale commit rejected as expected: ${err.name} (${err.message})`);
    } else {
      throw err;
    }
  }
  if (!fenced) throw new Error("expected SessionLeaseLost for stale Worker A");

  // Worker B commits cleanly
  await port.final(batchB, { status: "completed", finalText: "report completed by worker-b" });
  const result = await port.getResult(receipt.input_ref!, { actor });
  console.log(`[client] final status=${result?.status} text=${JSON.stringify(result?.final_text)}`);
} finally {
  await store.close();
  rmSync(dir, { recursive: true, force: true });
}
