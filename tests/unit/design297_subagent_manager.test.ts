import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import {
  AGENT_CTL_DEFINITION,
  AgentHooks,
  createMessageAgentTool,
  createSpawnAgentTool,
  createSubagentCliTool,
  createSubagentManager,
  createSubagentTools,
  createTargetRef,
  createTrustedActor,
  executeSubagentCli,
  HookDirective,
  HookPoint,
  LEAF_AGENT_CTL_DEFINITION,
  LLMResponse,
  type LLMService,
  type LLMToolCall,
  openStore,
  parseSubcommandFlags,
  RegistryRuntimeFactory,
  ResolvedAgentDefinition,
  Runtime,
  type RuntimeDescriptor,
  RuntimeEnv,
  RuntimeRequestError,
  SessionBusy,
  type SubagentSettledCtx,
  type SubagentSignaledCtx,
  type SubagentSpawnedCtx,
  ToolRegistry,
  tokenizeVirtualCli,
  VirtualCliError,
  validateRuntimeDescriptor,
  WaitTimeout,
} from "../../src/index.js";

const tmpDirs: string[] = [];

function makeTempDir(prefix: string): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tmpDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tmpDirs.length > 0) {
    const d = tmpDirs.pop();
    if (d) fs.rmSync(d, { recursive: true, force: true });
  }
});

function tc(id: string, name: string, args: Record<string, unknown>): LLMToolCall {
  return {
    id,
    type: "function",
    function: { name, arguments: JSON.stringify(args) },
  };
}

function baseDescriptor(
  defRef: string,
  config: Record<string, unknown> = {},
  hostContext: Record<string, unknown> = {},
): RuntimeDescriptor {
  return {
    schema_version: 2,
    kind: "agent",
    definition_ref: defRef,
    model_profile_ref: "mock-model@215",
    tool_profile_ref: "mock-tools@215",
    hook_profile_ref: "mock-hooks@215",
    resource_profile_ref: "mock-res@215",
    config,
    host_context: hostContext,
  };
}

function makeMockLlm(
  handler: (
    req: Parameters<LLMService["complete"]>[0],
    callIdx: number,
  ) => Promise<LLMResponse> | LLMResponse,
): LLMService {
  let idx = 0;
  return {
    async complete(req) {
      return await handler(req, ++idx);
    },
    async *stream() {},
    async close() {},
  };
}

const HOST_ACTOR = createTrustedActor("t1", "u1", null);

describe("Design 297 Wave 1: SubagentManager, sync_wait, cli_kit & dual shells", () => {
  // ── Scenario 1: Concurrent 3x sync run with capacity=1, refcount slot suspension, hooks isolation ──
  it("1. runs 3 concurrent sync subagents in one turn without deadlock even at capacity=1 and fires SUBAGENT_* hooks", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    const spawnedEvents: SubagentSpawnedCtx[] = [];
    const settledEvents: SubagentSettledCtx[] = [];
    const beforeSpawnRoles: Array<string | null> = [];
    let runtime!: Runtime;
    let manager!: ReturnType<typeof createSubagentManager>;

    const processHooks = new AgentHooks();
    processHooks.register(HookPoint.SUBAGENT_BEFORE_SPAWN, (ctx) => {
      beforeSpawnRoles.push(ctx.role);
      ctx.descriptor = {
        ...ctx.descriptor,
        host_context: { ...ctx.descriptor.host_context, stamped_by_hook: true },
      };
    });
    processHooks.register(HookPoint.SUBAGENT_SPAWNED, (ctx) => {
      spawnedEvents.push(ctx);
    });
    processHooks.register(HookPoint.SUBAGENT_SETTLED, (ctx) => {
      settledEvents.push(ctx);
    });

    factory.register("agent.main@215", (desc) => {
      const reg = new ToolRegistry();
      createSubagentTools(manager).register(reg);
      const isChild = (desc.config.agent_depth as number | undefined) === 1;
      const perTurnHooks = new AgentHooks();
      let perTurnSpawned = 0;
      perTurnHooks.register(HookPoint.SUBAGENT_SPAWNED, () => {
        perTurnSpawned += 1;
      });
      const llm = makeMockLlm(async (req, callIdx) => {
        if (!isChild) {
          if (callIdx === 1) {
            return new LLMResponse({
              rawText: "",
              toolCalls: [
                tc("tc_1", "spawn_agent", { name: "w1", task: "job-1" }),
                tc("tc_2", "spawn_agent", { name: "w2", task: "job-2" }),
                tc("tc_3", "spawn_agent", { name: "w3", task: "job-3" }),
              ],
            });
          }
          const toolMsgs = req.messages.filter((m) => m.role === "tool").map((m) => String(m.content));
          return new LLMResponse({
            rawText: `ALL_DONE:${toolMsgs.length}:perTurn=${perTurnSpawned}`,
          });
        }
        await new Promise((r) => setTimeout(r, 40));
        return new LLMResponse({
          rawText: `result_from_${String(desc.config.name ?? "anon")}_stamped=${String(desc.host_context.stamped_by_hook)}`,
        });
      });
      return { llm, toolRegistry: reg, hooks: perTurnHooks };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 1,
      recoveryIntervalS: null,
      timersEnabled: false,
      hooks: processHooks,
    });
    manager = createSubagentManager({ runtime });
    await runtime.start();

    try {
      const root = await runtime.openSession(baseDescriptor("agent.main@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      const receipt = await runtime.client.send(root, "run 3 workers", {
        messageId: "m-root-1",
        actor: HOST_ACTOR,
      });
      const finalRes = await runtime.client.wait(receipt.input_ref!, {
        actor: HOST_ACTOR,
        deadlineMs: Date.now() + 10_000,
      });
      expect(finalRes.status).toBe("completed");
      expect(finalRes.final_text).toBe("ALL_DONE:3:perTurn=3");
      expect(beforeSpawnRoles).toHaveLength(3);
      expect(spawnedEvents).toHaveLength(3);
      expect(settledEvents).toHaveLength(3);
      expect(settledEvents.every((e) => e.degradedToBg === false && e.status === "completed")).toBe(true);

      const parentQueue = await store.db.fetchall(
        `SELECT kind FROM pl_follow_up_queue WHERE session_id=? AND kind='agent_result'`,
        [root.session_id],
      );
      expect(parentQueue).toHaveLength(0);
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 1b: True parallel execution with capacity=4 & agent_ctl CLI shell ──
  it("1b. executes 3 concurrent agent_ctl run calls truly in parallel under capacity=4", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;
    let manager!: ReturnType<typeof createSubagentManager>;
    let inFlight = 0;
    let maxParallel = 0;

    factory.register("agent.cli@215", (desc) => {
      const reg = new ToolRegistry();
      const cli = createSubagentCliTool(manager);
      reg.register(cli.definition, cli.handler);
      const isChild = (desc.config.agent_depth as number | undefined) === 1;
      const llm = makeMockLlm(async (req, callIdx) => {
        if (!isChild) {
          if (callIdx === 1) {
            return new LLMResponse({
              rawText: "",
              toolCalls: [
                tc("c1", "agent_ctl", { command: 'run --name a "task a"' }),
                tc("c2", "agent_ctl", { command: 'run --name b "task b"' }),
                tc("c3", "agent_ctl", { command: 'run --name c "task c"' }),
              ],
            });
          }
          return new LLMResponse({ rawText: `DONE:${req.messages.filter((m) => m.role === "tool").length}` });
        }
        inFlight += 1;
        maxParallel = Math.max(maxParallel, inFlight);
        await new Promise((r) => setTimeout(r, 120));
        inFlight -= 1;
        return new LLMResponse({ rawText: `ok:${String(desc.config.name)}` });
      });
      return { llm, toolRegistry: reg };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 4,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    manager = createSubagentManager({ runtime });
    await runtime.start();

    try {
      const root = await runtime.openSession(baseDescriptor("agent.cli@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      const r = await runtime.client.send(root, "go", { messageId: "m-par", actor: HOST_ACTOR });
      const res = await runtime.client.wait(r.input_ref!, {
        actor: HOST_ACTOR,
        deadlineMs: Date.now() + 10_000,
      });
      expect(res.status).toBe("completed");
      expect(res.final_text).toBe("DONE:3");
      expect(maxParallel).toBeGreaterThanOrEqual(2);
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 2 & 3: send(sync) Send #2+ suppresses duplicate parent wake, preserves queued Send #3 sync_wait,
  //    and acceptAndClaim preserves sibling route keys without overwrite ──
  it("2 & 3. send(sync) suppresses duplicate parent wake, preserves queued Send #3 sync_wait & sibling route flags", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;
    let manager!: ReturnType<typeof createSubagentManager>;
    const signaled: SubagentSignaledCtx[] = [];
    const hooks = new AgentHooks();
    hooks.register(HookPoint.SUBAGENT_SIGNALED, (ctx) => {
      signaled.push(ctx);
    });

    let rootSid = "";
    let childSidCaptured = "";
    let childTurnCount = 0;

    factory.register("agent.send@215", (desc) => {
      const reg = new ToolRegistry();
      createSubagentTools(manager).register(reg);
      const isChild = (desc.config.agent_depth as number | undefined) === 1;
      const llm = makeMockLlm(async (_req, callIdx) => {
        if (!isChild) {
          if (callIdx === 1) {
            return new LLMResponse({
              rawText: "",
              toolCalls: [tc("sp1", "spawn_agent", { name: "helper", task: "round1" })],
            });
          }
          if (callIdx === 2) {
            const children = await store.listChildren(rootSid);
            childSidCaptured = String(children[0]!.session_id);
            const crow = await store.getSession(childSidCaptured);
            const rObj = JSON.parse(String(crow!.result_route_json)) as Record<string, unknown>;
            rObj.has_timers = true;
            rObj.has_async_waits = false;
            await store.db.execute(`UPDATE pl_sessions SET result_route_json=? WHERE session_id=?`, [
              JSON.stringify(rObj),
              childSidCaptured,
            ]);
            return new LLMResponse({
              rawText: "",
              toolCalls: [tc("ms2", "message_agent", { to: "helper", message: "round2 follow-up" })],
            });
          }
          return new LLMResponse({ rawText: "PARENT_FINISHED_SYNC_CONVO" });
        }
        childTurnCount += 1;
        return new LLMResponse({ rawText: `child_reply_${childTurnCount}` });
      });
      return { llm, toolRegistry: reg, hooks };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 4,
      fuseLocalSend: true,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    manager = createSubagentManager({ runtime });
    await runtime.start();

    try {
      const root = await runtime.openSession(baseDescriptor("agent.send@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      rootSid = root.session_id;
      const r = await runtime.client.send(root, "start", { messageId: "m-s2", actor: HOST_ACTOR });
      const res = await runtime.client.wait(r.input_ref!, {
        actor: HOST_ACTOR,
        deadlineMs: Date.now() + 10_000,
      });
      expect(res.status).toBe("completed");
      expect(res.final_text).toBe("PARENT_FINISHED_SYNC_CONVO");
      expect(childTurnCount).toBe(2);
      expect(signaled.some((s) => s.action === "send" && s.toSessionId === childSidCaptured)).toBe(true);

      const parentResults = await store.db.fetchall(
        `SELECT item_id FROM pl_follow_up_queue WHERE session_id=? AND kind='agent_result'`,
        [rootSid],
      );
      expect(parentResults).toHaveLength(0);

      // Sibling runtime flag `has_timers` preserved across acceptAndClaim(syncWaitPatch) merge!
      const crowAfter = await store.getSession(childSidCaptured);
      const routeAfter = JSON.parse(String(crowAfter!.result_route_json)) as Record<string, unknown>;
      expect(routeAfter.has_timers).toBe(true);
      expect(routeAfter.sync_wait).toBeUndefined();

      // Queued Send #3 sync_wait preservation while Send #2 (async) settles + single active waiter conflict!
      const childTarget = createTargetRef(store.storeId, childSidCaptured);
      const parentActor = createTrustedActor("t1", "u1", rootSid);
      const rA = await runtime.port.accept(childTarget, "async-A", {
        messageId: "msg-a",
        actor: parentActor,
      });
      const batchA = await runtime.port.claim(childTarget, { nodeId: "n1", bootId: "b1", ttlS: 60 });
      expect(batchA).not.toBeNull();
      await runtime.port.accept(childTarget, "sync-B", {
        messageId: "msg-b",
        actor: parentActor,
        syncWaitPatch: { message_id: "msg-b", parent_owner_epoch: 99, parent_cancel_seq: 0 },
      });
      await expect(
        runtime.port.accept(childTarget, "sync-C", {
          messageId: "msg-c",
          actor: parentActor,
          syncWaitPatch: { message_id: "msg-c", parent_owner_epoch: 99, parent_cancel_seq: 0 },
        }),
      ).rejects.toMatchObject({ code: "request_conflict" });

      await runtime.port.final(batchA!, { status: "completed", finalText: "done-A", deliverToParent: true });
      const rowMid = await store.getSession(childSidCaptured);
      const routeMid = JSON.parse(String(rowMid!.result_route_json)) as {
        sync_wait?: { message_id?: string };
      };
      expect(routeMid.sync_wait?.message_id).toBe("msg-b");
      expect(rA.newly_accepted).toBe(true);
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 4: awaitingContinuation === true preserves route.sync_wait until truly settled ──
  it("4. awaitingContinuation=true skips sync_wait cleanup and preserves sync_wait until L1 finishes after L2", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;
    let manager!: ReturnType<typeof createSubagentManager>;

    factory.register("agent.l012@215", (desc) => {
      const reg = new ToolRegistry();
      createSubagentTools(manager).register(reg);
      const depth = Number(desc.config.agent_depth ?? 0);
      const llm = makeMockLlm(async (req, callIdx) => {
        if (depth === 0) {
          if (callIdx === 1) {
            return new LLMResponse({
              rawText: "",
              toolCalls: [tc("tc-l1", "spawn_agent", { name: "l1", task: "coordinate l2" })],
            });
          }
          const toolOut = req.messages.find((m) => m.role === "tool")?.content;
          return new LLMResponse({ rawText: `L0_GOT:${String(toolOut)}` });
        }
        if (depth === 1) {
          const userTexts = req.messages.filter((m) => m.role === "user").map((m) => String(m.content));
          const hasL2Result = userTexts.some((t) => t.includes("L2_DONE"));
          if (!hasL2Result && callIdx === 1) {
            return new LLMResponse({
              rawText: "",
              toolCalls: [tc("tc-l2", "spawn_agent", { name: "l2", background: true, task: "do leaf work" })],
            });
          }
          if (!hasL2Result && callIdx === 2) {
            return new LLMResponse({
              rawText: "",
              toolCalls: [tc("tc-pt", "pass_turn", { reason: "waiting for l2" })],
            });
          }
          return new LLMResponse({ rawText: "L1_FINAL_WITH_L2" });
        }
        await new Promise((r) => setTimeout(r, 60));
        return new LLMResponse({ rawText: "L2_DONE" });
      });
      return { llm, toolRegistry: reg };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 4,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    manager = createSubagentManager({ runtime });
    await runtime.start();

    try {
      const root = await runtime.openSession(baseDescriptor("agent.l012@215", { max_agent_depth: 2 }), {
        actor: HOST_ACTOR,
      });
      const r = await runtime.client.send(root, "go", { messageId: "m-l012", actor: HOST_ACTOR });
      const res = await runtime.client.wait(r.input_ref!, {
        actor: HOST_ACTOR,
        deadlineMs: Date.now() + 10_000,
      });
      expect(res.status).toBe("completed");
      expect(res.final_text).toContain("L1_FINAL_WITH_L2");

      const l0Inbox = await store.db.fetchall(
        `SELECT item_id FROM pl_follow_up_queue WHERE session_id=? AND kind='agent_result'`,
        [root.session_id],
      );
      expect(l0Inbox).toHaveLength(0);
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 5 & 6: wait(mode="any") also_completed zero loss, promoteSyncWaitToAsync dual branches
  //    (incl. 'interrupted' terminal status), and 6-part parent liveness fallback ──
  it("5 & 6. wait(mode=any) captures concurrent sibling completion in also_completed, and promoteSyncWaitToAsync / 6-part guard behave atomically", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;
    let manager!: ReturnType<typeof createSubagentManager>;

    let releaseA!: () => void;
    let releaseB!: () => void;
    let releaseC!: () => void;
    const gateA = new Promise<void>((r) => {
      releaseA = r;
    });
    const gateB = new Promise<void>((r) => {
      releaseB = r;
    });
    const gateC = new Promise<void>((r) => {
      releaseC = r;
    });

    let waitAnyResult: Record<string, unknown> | null = null;
    const sidByName = new Map<string, string>();
    let startedCount = 0;
    let allStartedResolve!: () => void;
    const allStarted = new Promise<void>((r) => {
      allStartedResolve = r;
    });

    factory.register("agent.wait@215", (desc) => {
      const reg = new ToolRegistry();
      createSubagentTools(manager).register(reg);
      const isChild = (desc.config.agent_depth as number | undefined) === 1;
      const llm = makeMockLlm(async (req, callIdx) => {
        if (!isChild) {
          if (callIdx === 1) {
            return new LLMResponse({
              rawText: "",
              toolCalls: [
                tc("bgA", "spawn_agent", { name: "a", background: true, task: "a" }),
                tc("bgB", "spawn_agent", { name: "b", background: true, task: "b" }),
                tc("bgC", "spawn_agent", { name: "c", background: true, task: "c" }),
              ],
            });
          }
          if (callIdx === 2) {
            await allStarted;
            const children = await store.listChildren(rootSidWait);
            for (const ch of children) {
              const cfg = JSON.parse(String(ch.descriptor_json)).config as { name?: string };
              if (cfg.name) sidByName.set(cfg.name, String(ch.session_id));
            }
            // Wait until attachSyncWait has attached all 3, then release BOTH a and b before
            // promoteSyncWaitToAsync runs on the loser, deterministically exercising Branch A also_completed.
            const origPromote = runtime.port.promoteSyncWaitToAsync.bind(runtime.port);
            runtime.port.promoteSyncWaitToAsync = async (target, opts) => {
              const sidA = sidByName.get("a");
              const sidB = sidByName.get("b");
              if (target.session_id === sidA || target.session_id === sidB) {
                const waitDone = Date.now() + 3000;
                while (Date.now() < waitDone) {
                  const row = await store.db.fetchone(
                    `SELECT terminal_status FROM pl_follow_up_queue WHERE session_id=? AND item_id=?`,
                    [target.session_id, opts.expectedMessageId],
                  );
                  if (row?.terminal_status != null) break;
                  await new Promise((res2) => setTimeout(res2, 10));
                }
              }
              return origPromote(target, opts);
            };
            const origClientWait = runtime.client.wait.bind(runtime.client);
            let waitCalls = 0;
            runtime.client.wait = async (ref, opts) => {
              if (ref.session_id !== rootSidWait) {
                waitCalls += 1;
                if (waitCalls === 3) {
                  setTimeout(() => {
                    releaseA();
                    releaseB();
                  }, 15);
                }
              }
              return origClientWait(ref, opts);
            };
            return new LLMResponse({
              rawText: "",
              toolCalls: [
                tc("wt1", "manage_agents", {
                  action: "wait",
                  target: ["a", "b", "c"],
                  mode: "any",
                  timeout_s: 10,
                }),
              ],
            });
          }
          const wtMsg = req.messages.filter((m) => m.role === "tool").at(-1)?.content;
          waitAnyResult = JSON.parse(String(wtMsg)) as Record<string, unknown>;
          releaseC();
          return new LLMResponse({ rawText: "WAIT_ANY_OK" });
        }
        const nm = String(desc.config.name);
        startedCount += 1;
        if (startedCount === 3) allStartedResolve();
        if (nm === "a") await gateA;
        if (nm === "b") await gateB;
        if (nm === "c") await gateC;
        return new LLMResponse({ rawText: `done_${nm}` });
      });
      return { llm, toolRegistry: reg };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 6,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    manager = createSubagentManager({ runtime });
    await runtime.start();
    let rootSidWait = "";

    try {
      const root = await runtime.openSession(baseDescriptor("agent.wait@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      rootSidWait = root.session_id;
      const r = await runtime.client.send(root, "start", { messageId: "m-wany", actor: HOST_ACTOR });
      const res = await runtime.client.wait(r.input_ref!, {
        actor: HOST_ACTOR,
        deadlineMs: Date.now() + 10_000,
      });
      expect(res.status).toBe("completed");
      expect(waitAnyResult).not.toBeNull();
      const comp = (waitAnyResult!.completed as Array<{ name?: string }>) ?? [];
      const also = (waitAnyResult!.also_completed as Array<{ name?: string }>) ?? [];
      const running = (waitAnyResult!.still_running as Array<{ name?: string }>) ?? [];
      expect(comp).toHaveLength(1);
      expect(also).toHaveLength(1);
      expect(new Set([comp[0]!.name, also[0]!.name])).toEqual(new Set(["a", "b"]));
      expect(running.map((x) => x.name)).toEqual(["c"]);

      // Direct verification of promoteSyncWaitToAsync Branch A on 'interrupted' terminal status
      // + 6-part parent liveness fallback on cancel_seq mismatch & expired lease & owner_epoch mismatch.
      const pTarget = await runtime.port.createSession(
        baseDescriptor("agent.wait@215", { max_agent_depth: 1 }),
        {
          actor: HOST_ACTOR,
        },
      );
      await runtime.port.accept(pTarget, "p-run", { messageId: "pm1", actor: HOST_ACTOR });
      const pBatch = await runtime.port.claim(pTarget, { nodeId: "n1", bootId: "b1", ttlS: 60 });
      expect(pBatch).not.toBeNull();

      const pActor = createTrustedActor("t1", "u1", pTarget.session_id);
      const child1 = await runtime.port.createChild(baseDescriptor("agent.wait@215", { agent_depth: 1 }), {
        parent: pTarget,
        actor: pActor,
        callRef: {
          store_id: store.storeId,
          session_id: pTarget.session_id,
          id: 1,
          seq: 1,
          role: "assistant",
          tool_call_id: "tc-int",
          send_index: 1,
          round_index: 0,
        },
        toolCallId: "tc-int",
        body: "hi",
        syncWait: { parent_owner_epoch: pBatch!.ownerEpoch, parent_cancel_seq: pBatch!.cancelSeq },
      });
      const cBatch = await runtime.port.claim(child1.target, { nodeId: "n1", bootId: "b1", ttlS: 60 });
      await runtime.port.final(cBatch!, {
        status: "interrupted",
        finalText: "",
        errorCode: "lease_expired_mid_turn",
        errorDetail: "worker crashed",
      });
      const promoInt = await runtime.port.promoteSyncWaitToAsync(child1.target, {
        actor: pActor,
        expectedMessageId: child1.startRef.message_id,
        parentTarget: pTarget,
      });
      expect(promoInt.promoted).toBe(false);
      expect(promoInt.settledResult?.status).toBe("interrupted");

      // 6-part fallback: wrong parent_cancel_seq -> final() MUST deliver agent_result to parent!
      const child2 = await runtime.port.createChild(baseDescriptor("agent.wait@215", { agent_depth: 1 }), {
        parent: pTarget,
        actor: pActor,
        callRef: {
          store_id: store.storeId,
          session_id: pTarget.session_id,
          id: 2,
          seq: 2,
          role: "assistant",
          tool_call_id: "tc-fb",
          send_index: 1,
          round_index: 0,
        },
        toolCallId: "tc-fb",
        body: "fallback-test",
        syncWait: { parent_owner_epoch: pBatch!.ownerEpoch, parent_cancel_seq: pBatch!.cancelSeq + 1 },
      });
      const c2Batch = await runtime.port.claim(child2.target, { nodeId: "n1", bootId: "b1", ttlS: 60 });
      const fb = await runtime.port.final(c2Batch!, { status: "completed", finalText: "fallback_payload" });
      expect(fb.resultRef).not.toBeNull();
      expect(fb.resultRef!.session_id).toBe(pTarget.session_id);

      // 6-part fallback: expired parent lease -> final() MUST deliver agent_result to parent!
      const child3 = await runtime.port.createChild(baseDescriptor("agent.wait@215", { agent_depth: 1 }), {
        parent: pTarget,
        actor: pActor,
        callRef: {
          store_id: store.storeId,
          session_id: pTarget.session_id,
          id: 3,
          seq: 3,
          role: "assistant",
          tool_call_id: "tc-exp",
          send_index: 1,
          round_index: 0,
        },
        toolCallId: "tc-exp",
        body: "lease-expired-fallback",
        syncWait: { parent_owner_epoch: pBatch!.ownerEpoch, parent_cancel_seq: pBatch!.cancelSeq },
      });
      await store.db.execute(`UPDATE pl_sessions SET owner_lease_until_ms=1 WHERE session_id=?`, [
        pTarget.session_id,
      ]);
      const c3Batch = await runtime.port.claim(child3.target, { nodeId: "n1", bootId: "b1", ttlS: 60 });
      const fb3 = await runtime.port.final(c3Batch!, { status: "completed", finalText: "expired_lease_fb" });
      expect(fb3.resultRef).not.toBeNull();
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 7: Concurrent duplicate --name mutex (0 TOCTOU) & reserved words rejection ──
  it("7. prevents TOCTOU duplicate open names across parallel run calls and rejects reserved names", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;
    let manager!: ReturnType<typeof createSubagentManager>;
    let toolOutputs: string[] = [];

    factory.register("agent.dup@215", (desc) => {
      const reg = new ToolRegistry();
      createSubagentTools(manager).register(reg);
      const isChild = (desc.config.agent_depth as number | undefined) === 1;
      const llm = makeMockLlm(async (req, callIdx) => {
        if (!isChild) {
          if (callIdx === 1) {
            return new LLMResponse({
              rawText: "",
              toolCalls: [
                tc("d1", "spawn_agent", { name: "dup", background: true, task: "t1" }),
                tc("d2", "spawn_agent", { name: "dup", background: true, task: "t2" }),
                tc("r1", "spawn_agent", { name: "PARENT", background: true, task: "bad" }),
                tc("r2", "spawn_agent", { name: "all", background: true, task: "bad" }),
              ],
            });
          }
          toolOutputs = req.messages.filter((m) => m.role === "tool").map((m) => String(m.content));
          return new LLMResponse({ rawText: "DUP_CHECK_DONE" });
        }
        return new LLMResponse({ rawText: "child_ok" });
      });
      return { llm, toolRegistry: reg };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 4,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    manager = createSubagentManager({ runtime });
    await runtime.start();

    try {
      const root = await runtime.openSession(baseDescriptor("agent.dup@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      const r = await runtime.client.send(root, "check", { messageId: "m-dup", actor: HOST_ACTOR });
      await runtime.client.wait(r.input_ref!, { actor: HOST_ACTOR, deadlineMs: Date.now() + 10_000 });

      const children = await store.listChildren(root.session_id);
      expect(children).toHaveLength(1);
      expect(toolOutputs.some((o) => o.includes("already in use"))).toBe(true);
      expect(toolOutputs.filter((o) => o.includes("reserved")).length).toBe(2);
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 8: maxOpenChildren post-commit LRU skips timers & touched children without deadlock ──
  it("8. maxOpenChildren post-commit LRU closes oldest idle leaf while skipping armed timers and current-turn children", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;
    let manager!: ReturnType<typeof createSubagentManager>;
    let turnNum = 0;

    factory.register("agent.lru@215", (desc) => {
      const reg = new ToolRegistry();
      createSubagentTools(manager).register(reg);
      const isChild = (desc.config.agent_depth as number | undefined) === 1;
      const llm = makeMockLlm(async (_req, callIdx) => {
        if (!isChild) {
          if (turnNum === 1) {
            if (callIdx === 1) {
              return new LLMResponse({
                rawText: "",
                toolCalls: [tc("l1", "spawn_agent", { name: "c1", task: "t1" })],
              });
            }
            if (callIdx === 2) {
              return new LLMResponse({
                rawText: "",
                toolCalls: [tc("l2", "spawn_agent", { name: "c2", task: "t2" })],
              });
            }
            return new LLMResponse({ rawText: "T1_OK" });
          }
          if (callIdx === 1) {
            return new LLMResponse({
              rawText: "",
              toolCalls: [tc("l3", "spawn_agent", { name: "c3", task: "t3" })],
            });
          }
          return new LLMResponse({ rawText: "T2_OK" });
        }
        return new LLMResponse({ rawText: `ok_${String(desc.config.name)}` });
      });
      return { llm, toolRegistry: reg };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 4,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    manager = createSubagentManager({ runtime, maxOpenChildren: 2 });
    await runtime.start();

    try {
      const root = await runtime.openSession(baseDescriptor("agent.lru@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      turnNum = 1;
      const r1 = await runtime.client.send(root, "turn1", { messageId: "m-lru-1", actor: HOST_ACTOR });
      await runtime.client.wait(r1.input_ref!, { actor: HOST_ACTOR, deadlineMs: Date.now() + 10_000 });

      const ch1 = await store.listChildren(root.session_id);
      expect(ch1).toHaveLength(2);
      const c1Sid = String(ch1[0]!.session_id);
      const c2Sid = String(ch1[1]!.session_id);

      // Arm a timer on c1 (oldest) so post-commit LRU MUST skip c1 and close c2 instead!
      await store.createTimer(c1Sid, Date.now() + 60_000, { note: "keep-alive" });

      turnNum = 2;
      const r2 = await runtime.client.send(root, "turn2", { messageId: "m-lru-2", actor: HOST_ACTOR });
      await runtime.client.wait(r2.input_ref!, { actor: HOST_ACTOR, deadlineMs: Date.now() + 10_000 });

      const c1Row = await store.getSession(c1Sid);
      const c2Row = await store.getSession(c2Sid);
      expect(String(c1Row!.lifecycle)).toBe("open");
      expect(String(c2Row!.lifecycle)).toBe("closed");
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 9: Monotonic read-only inheritance & 3-state allowedDefinitions & definition_not_found ──
  it("9. enforces monotonic read_only inheritance even with independentTools=true, 3-state allowedDefinitions, and explicit definition_not_found", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;
    let manager!: ReturnType<typeof createSubagentManager>;
    let capturedChildDesc: RuntimeDescriptor | null = null;
    let ghostErr = "";

    const coderDef = new ResolvedAgentDefinition({
      name: "coder",
      systemPrompt: "You write code.",
      tools: ["read_file", "write_file", "bash"],
      independentTools: true,
      readOnly: false,
    });

    factory.register("agent.ro@215", (desc) => {
      const reg = new ToolRegistry();
      createSubagentTools(manager).register(reg);
      const isChild = Number(desc.config.agent_depth ?? 0) === 1;
      if (isChild) capturedChildDesc = desc;
      const llm = makeMockLlm(async (req, callIdx) => {
        if (!isChild) {
          if (callIdx === 1) {
            return new LLMResponse({
              rawText: "",
              toolCalls: [
                tc("ro1", "spawn_agent", { role: "coder", task: "audit" }),
                tc("ro2", "spawn_agent", { role: "ghost", task: "missing" }),
              ],
            });
          }
          const tms = req.messages.filter((m) => m.role === "tool").map((m) => String(m.content));
          ghostErr = tms.find((t) => t.includes("definition_not_found")) ?? "";
          return new LLMResponse({ rawText: "RO_CHECK_OK" });
        }
        return new LLMResponse({ rawText: "child_ro_ok" });
      });
      return { llm, toolRegistry: reg };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 4,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    manager = createSubagentManager({
      runtime,
      definitionCatalog: {
        resolve: ({ definition }) => {
          if (definition === "coder") return coderDef;
          throw new RuntimeRequestError("not_found", definition);
        },
        list: () => [{ name: "coder", description: "Code writer", readOnly: false }],
        allowedDefinitions: null,
      },
      readOnlyPolicy: {
        deniedTools: new Set(["write_file", "edit_file", "bash", "agent_ctl", "manage_agents"]),
        defaultTools: new Set(["read_file", "grep"]),
        promptNotice: "[STRICT READ-ONLY MODE]",
      },
    });
    await runtime.start();

    try {
      const root = await runtime.openSession(
        baseDescriptor("agent.ro@215", { max_agent_depth: 1, read_only: true }),
        { actor: HOST_ACTOR },
      );
      const r = await runtime.client.send(root, "spawn coder", { messageId: "m-ro", actor: HOST_ACTOR });
      await runtime.client.wait(r.input_ref!, { actor: HOST_ACTOR, deadlineMs: Date.now() + 10_000 });

      expect(capturedChildDesc).not.toBeNull();
      expect(capturedChildDesc!.config.read_only).toBe(true);
      expect(capturedChildDesc!.config.tools).toEqual(["read_file"]);
      expect(String(capturedChildDesc!.config.system_prompt_prefix)).toContain("[STRICT READ-ONLY MODE]");
      expect(ghostErr).toContain("definition_not_found");
      expect(ghostErr).toContain("coder");

      // Empty allowedDefinitions Set MUST forbid all --role calls and return empty roles()
      let rolesWhenEmpty: unknown = null;
      let emptyAllowedErr = "";
      const storeE = await openStore(":memory:", { tablePrefix: "pl_" });
      const factoryE = new RegistryRuntimeFactory();
      let rtE!: Runtime;
      let mE!: ReturnType<typeof createSubagentManager>;
      factoryE.register("agent.empty@215", () => {
        const reg = new ToolRegistry();
        createSubagentTools(mE).register(reg);
        return {
          llm: makeMockLlm(async (req, callIdx) => {
            if (callIdx === 1) {
              return new LLMResponse({
                rawText: "",
                toolCalls: [
                  tc("e1", "manage_agents", { action: "roles" }),
                  tc("e2", "spawn_agent", { role: "coder", task: "blocked" }),
                ],
              });
            }
            const tms = req.messages.filter((m) => m.role === "tool").map((m) => String(m.content));
            rolesWhenEmpty = JSON.parse(tms[0]!);
            emptyAllowedErr = tms[1]!;
            return new LLMResponse({ rawText: "EMPTY_OK" });
          }),
          toolRegistry: reg,
        };
      });
      rtE = new Runtime({
        store: storeE,
        factory: factoryE,
        nodeId: "n3",
        recoveryIntervalS: null,
        timersEnabled: false,
      });
      mE = createSubagentManager({
        runtime: rtE,
        definitionCatalog: {
          resolve: () => coderDef,
          list: () => [{ name: "coder" }],
          allowedDefinitions: new Set<string>(),
        },
      });
      await rtE.start();
      try {
        const rE = await rtE.openSession(baseDescriptor("agent.empty@215", { max_agent_depth: 1 }), {
          actor: HOST_ACTOR,
        });
        const recE = await rtE.client.send(rE, "test", { messageId: "m-empty", actor: HOST_ACTOR });
        await rtE.client.wait(recE.input_ref!, { actor: HOST_ACTOR, deadlineMs: Date.now() + 5000 });
        expect((rolesWhenEmpty as { roles: unknown[] }).roles).toEqual([]);
        expect(emptyAllowedErr).toContain("allowedDefinitions is empty");
      } finally {
        await rtE.aclose({ closeStore: true });
      }
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 10: --task-file guard (traversal / .git / dir / symlink / binary NUL / > maxTaskFileBytes) ──
  it("10. enforces --task-file path, .git/, directory, symlink, binary NUL, and maxTaskFileBytes guards via RuntimeEnv.fileBackend", async () => {
    const tmp = makeTempDir("pl-tf-");
    const ws = path.join(tmp, "ws");
    const outside = path.join(tmp, "secret.txt");
    fs.mkdirSync(path.join(ws, ".git"), { recursive: true });
    fs.mkdirSync(path.join(ws, "subdir"), { recursive: true });
    fs.writeFileSync(path.join(ws, "good.md"), "Valid task prompt from file", "utf8");
    fs.writeFileSync(path.join(ws, ".git", "config"), "[core]\n", "utf8");
    fs.writeFileSync(path.join(ws, "bin.dat"), Buffer.from([0x68, 0x69, 0x00, 0x21]));
    fs.writeFileSync(path.join(ws, "huge.txt"), "A".repeat(200), "utf8");
    fs.writeFileSync(outside, "OUTSIDE_SECRET", "utf8");
    fs.symlinkSync(outside, path.join(ws, "escape.link"));

    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;
    let manager!: ReturnType<typeof createSubagentManager>;
    const env = new RuntimeEnv({ workspaceDir: ws });
    let outputs: string[] = [];

    factory.register("agent.tf@215", (desc) => {
      const reg = new ToolRegistry();
      const cli = createSubagentCliTool(manager);
      reg.register(cli.definition, cli.handler);
      const isChild = Number(desc.config.agent_depth ?? 0) === 1;
      const llm = makeMockLlm(async (req, callIdx) => {
        if (!isChild) {
          if (callIdx === 1) {
            return new LLMResponse({
              rawText: "",
              toolCalls: [
                tc("tf1", "agent_ctl", { command: "run --task-file good.md" }),
                tc("tf2", "agent_ctl", { command: "run --task-file ../secret.txt" }),
                tc("tf3", "agent_ctl", { command: "run --task-file .git/config" }),
                tc("tf4", "agent_ctl", { command: "run --task-file subdir" }),
                tc("tf5", "agent_ctl", { command: "run --task-file escape.link" }),
                tc("tf6", "agent_ctl", { command: "run --task-file bin.dat" }),
                tc("tf7", "agent_ctl", { command: "run --task-file huge.txt" }),
              ],
            });
          }
          outputs = req.messages.filter((m) => m.role === "tool").map((m) => String(m.content));
          return new LLMResponse({ rawText: "TF_DONE" });
        }
        const userText = String(req.messages.find((m) => m.role === "user")?.content ?? "");
        return new LLMResponse({ rawText: `CHILD_READ:${userText}` });
      });
      return { llm, toolRegistry: reg, runtimeEnv: env };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 4,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    manager = createSubagentManager({ runtime, maxTaskFileBytes: 100 });
    await runtime.start();

    try {
      const root = await runtime.openSession(baseDescriptor("agent.tf@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      const r = await runtime.client.send(root, "check task files", { messageId: "m-tf", actor: HOST_ACTOR });
      await runtime.client.wait(r.input_ref!, { actor: HOST_ACTOR, deadlineMs: Date.now() + 10_000 });

      expect(outputs).toHaveLength(7);
      expect(outputs[0]).toContain("CHILD_READ:Valid task prompt from file");
      expect(outputs[1]).toMatch(/rejected|outside|forbidden/i);
      expect(outputs[2]).toContain(".git/");
      expect(outputs[3]).toContain("regular file");
      expect(outputs[4]).toMatch(/symbolic link|rejected|forbidden/i);
      expect(outputs[5]).toContain("binary");
      expect(outputs[6]).toContain("exceeds maximum size");
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 11: Immutable leaf depth trimming, REAL WaitTimeout demotion (Branch B & Branch A), & sync-vs-bg send parent ──
  it("11. trims leaf tools immutably (LEAF_AGENT_CTL_DEFINITION), exercises real WaitTimeout demotion (Branch B & A), and switches send parent from sync guard to bg delivery", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;
    let manager!: ReturnType<typeof createSubagentManager>;
    const settledEvents: SubagentSettledCtx[] = [];
    const hooks = new AgentHooks();
    hooks.register(HookPoint.SUBAGENT_SETTLED, (ctx) => {
      settledEvents.push(ctx);
    });

    let rootSidLeaf = "";
    let leafToolNames: string[] = [];
    let leafCliDesc = "";
    let leafRunRejected = "";
    let leafTypoHint = "";
    let syncSendParentResp = "";
    let bgSendParentResp = "";
    let parentRunToolOutput: Record<string, unknown> | null = null;
    let releaseChildAfterParentTimeout!: () => void;
    const waitForParentTimeout = new Promise<void>((r) => {
      releaseChildAfterParentTimeout = r;
    });
    let syncObservedResolve!: () => void;
    const syncObserved = new Promise<void>((r) => {
      syncObservedResolve = r;
    });
    let parentGotBgMessage = false;

    factory.register("agent.leaf@215", (desc) => {
      const reg = new ToolRegistry();
      const cli = createSubagentCliTool(manager);
      reg.register(cli.definition, cli.handler);
      const isChild = Number(desc.config.agent_depth ?? 0) === 1;
      const llm = makeMockLlm(async (req, callIdx) => {
        if (!isChild) {
          const allUsers = req.messages.filter((m) => m.role === "user").map((m) => String(m.content));
          if (allUsers.some((t) => t.includes("HELLO_FROM_BG_LEAF"))) {
            parentGotBgMessage = true;
            return new LLMResponse({ rawText: "PARENT_RECEIVED_BG_MSG" });
          }
          if (callIdx === 1) {
            return new LLMResponse({
              rawText: "",
              toolCalls: [tc("lf1", "agent_ctl", { command: 'run --name leaf1 --timeout 10 "work"' })],
            });
          }
          const tOut = req.messages.filter((m) => m.role === "tool").at(-1)?.content;
          if (tOut && !parentRunToolOutput) {
            parentRunToolOutput = JSON.parse(String(tOut)) as Record<string, unknown>;
          }
          return new LLMResponse({ rawText: "PARENT_DONE_AFTER_DEMOTION" });
        }

        if (callIdx === 1) {
          leafToolNames = (req.tools ?? []).map((t) => t.function.name);
          leafCliDesc = req.tools?.find((t) => t.function.name === "agent_ctl")?.function.description ?? "";
          return new LLMResponse({
            rawText: "",
            toolCalls: [
              tc("c-bad", "agent_ctl", { command: 'run "nope"' }),
              tc("c-typo", "agent_ctl", { command: 'sned parent "oops"' }),
              tc("c-sync", "agent_ctl", { command: 'send parent "sync question"' }),
            ],
          });
        }
        if (callIdx === 2) {
          const tms = req.messages.filter((m) => m.role === "tool").map((m) => String(m.content));
          leafRunRejected = tms[0] ?? "";
          leafTypoHint = tms[1] ?? "";
          syncSendParentResp = tms[2] ?? "";
          syncObservedResolve();
          await waitForParentTimeout;
          return new LLMResponse({
            rawText: "",
            toolCalls: [tc("c-bg", "agent_ctl", { command: 'send --bg parent "HELLO_FROM_BG_LEAF"' })],
          });
        }
        const tms = req.messages.filter((m) => m.role === "tool").map((m) => String(m.content));
        bgSendParentResp = tms.at(-1) ?? "";
        return new LLMResponse({ rawText: "LEAF_DONE" });
      });
      return { llm, toolRegistry: reg };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 4,
      recoveryIntervalS: null,
      timersEnabled: false,
      hooks,
    });
    manager = createSubagentManager({ runtime });
    await runtime.start();

    try {
      const root = await runtime.openSession(baseDescriptor("agent.leaf@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      rootSidLeaf = root.session_id;

      // Force a REAL WaitTimeout on the child's awaitSyncChildInput wait() right after syncSendParentResp is observed!
      const origWait = runtime.client.wait.bind(runtime.client);
      let injectedTimeout = false;
      runtime.client.wait = async (ref, opts) => {
        if (!injectedTimeout && ref.session_id !== rootSidLeaf) {
          injectedTimeout = true;
          await syncObserved;
          throw new WaitTimeout(ref.message_id);
        }
        return origWait(ref, opts);
      };

      const r = await runtime.client.send(root, "spawn leaf", { messageId: "m-leaf", actor: HOST_ACTOR });
      const res = await runtime.client.wait(r.input_ref!, {
        actor: HOST_ACTOR,
        deadlineMs: Date.now() + 10_000,
      });
      expect(res.status).toBe("completed");
      expect(res.final_text).toBe("PARENT_DONE_AFTER_DEMOTION");

      // Verify awaitSyncChildInput WaitTimeout Branch B actually ran end-to-end!
      expect(parentRunToolOutput).not.toBeNull();
      expect(parentRunToolOutput!.status).toBe("running_in_background");
      expect(settledEvents.some((e) => e.degradedToBg === true && e.status === "running_in_background")).toBe(
        true,
      );
      expect(syncSendParentResp).toContain("parent_waiting_sync");
      expect(leafRunRejected).toContain("disabled at maximum agent depth");
      expect(leafTypoHint).toContain("Did you mean 'send'?");
      expect(leafToolNames).toContain("agent_ctl");
      expect(leafCliDesc).toBe(LEAF_AGENT_CTL_DEFINITION.description);
      expect(AGENT_CTL_DEFINITION.description).not.toBe(LEAF_AGENT_CTL_DEFINITION.description);

      // Now release child -> child's `send --bg parent` succeeds and wakes parent asynchronously!
      releaseChildAfterParentTimeout();
      const bgDeadline = Date.now() + 5000;
      while ((!parentGotBgMessage || !bgSendParentResp) && Date.now() < bgDeadline) {
        await new Promise((res2) => setTimeout(res2, 25));
      }
      expect(bgSendParentResp).toContain("sent_to_parent");
      expect(parentGotBgMessage).toBe(true);

      // Also verify awaitSyncChildInput WaitTimeout Branch A (child already settled in DB when WaitTimeout fires)
      const storeA = await openStore(":memory:", { tablePrefix: "pl_" });
      const factoryA = new RegistryRuntimeFactory();
      let rtA!: Runtime;
      let mgrA!: ReturnType<typeof createSubagentManager>;
      const settledA: SubagentSettledCtx[] = [];
      let branchAToolOut: Record<string, unknown> | null = null;
      let rootSidA = "";
      factoryA.register("agent.brA@215", (desc) => {
        const reg = new ToolRegistry();
        createSubagentTools(mgrA).register(reg);
        const isChild = Number(desc.config.agent_depth ?? 0) === 1;
        return {
          llm: makeMockLlm(async (req, callIdx) => {
            if (!isChild) {
              if (callIdx === 1) {
                return new LLMResponse({
                  rawText: "",
                  toolCalls: [tc("ba1", "spawn_agent", { name: "fast", task: "go" })],
                });
              }
              branchAToolOut = JSON.parse(
                String(req.messages.filter((m) => m.role === "tool").at(-1)?.content),
              ) as Record<string, unknown>;
              return new LLMResponse({ rawText: "BRANCH_A_OK" });
            }
            return new LLMResponse({ rawText: "FAST_SETTLED" });
          }),
          toolRegistry: reg,
        };
      });
      const hooksA = new AgentHooks();
      hooksA.register(HookPoint.SUBAGENT_SETTLED, (ctx) => settledA.push(ctx));
      rtA = new Runtime({
        store: storeA,
        factory: factoryA,
        nodeId: "n-a",
        capacity: 4,
        recoveryIntervalS: null,
        timersEnabled: false,
        hooks: hooksA,
      });
      mgrA = createSubagentManager({ runtime: rtA });
      await rtA.start();
      try {
        const rA = await rtA.openSession(baseDescriptor("agent.brA@215", { max_agent_depth: 1 }), {
          actor: HOST_ACTOR,
        });
        rootSidA = rA.session_id;
        const origWaitA = rtA.client.wait.bind(rtA.client);
        rtA.client.wait = async (ref, opts) => {
          if (ref.session_id !== rootSidA) {
            // Let child finish completely first, then simulate microsecond WaitTimeout race!
            await origWaitA(ref, opts);
            throw new WaitTimeout(ref.message_id);
          }
          return origWaitA(ref, opts);
        };
        const recA = await rtA.client.send(rA, "go", { messageId: "m-bra", actor: HOST_ACTOR });
        await rtA.client.wait(recA.input_ref!, { actor: HOST_ACTOR, deadlineMs: Date.now() + 5000 });
        const outA = branchAToolOut as Record<string, unknown> | null;
        expect(outA?.status).toBe("completed");
        expect(outA?.result).toBe("FAST_SETTLED");
        expect(settledA).toHaveLength(1);
        expect(settledA[0]!.degradedToBg).toBe(false);
      } finally {
        await rtA.aclose({ closeStore: true });
      }
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 12: cli_kit parser hygiene, L2+ defaultSubscriptions, kill cascade & legacy createSpawnAgentTool compat ──
  it("12. enforces cli_kit shell-op guard (without false positives on quoted text/input), aliases, typo hints, kill cascade, L2+ defaultSubscriptions, and legacy createSpawnAgentTool compatibility", async () => {
    for (const bad of [
      "run a && run b",
      "ps || roles",
      "ps; roles",
      "ps | grep foo",
      "run `whoami`",
      "run $(id)",
    ]) {
      expect(() => tokenizeVirtualCli(bad), `expected reject for ${bad}`).toThrow(VirtualCliError);
    }
    expect(() => tokenizeVirtualCli('run "unclosed quote')).toThrow(/unclosed/i);
    expect(() => tokenizeVirtualCli("a".repeat(8200))).toThrow(/exceeds 8192 bytes/i);
    expect(() => tokenizeVirtualCli(Array.from({ length: 130 }, (_, i) => `t${i}`).join(" "))).toThrow(
      /128 tokens/i,
    );

    const quotedTokens = tokenizeVirtualCli(
      'run --role research --tools read_file,grep --tools glob "Check `foo && bar` | $(not_exec); ok"',
    );
    expect(quotedTokens).toEqual([
      "run",
      "--role",
      "research",
      "--tools",
      "read_file,grep",
      "--tools",
      "glob",
      "Check `foo && bar` | $(not_exec); ok",
    ]);

    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;
    let manager!: ReturnType<typeof createSubagentManager>;
    const observedCli: Record<string, string> = {};
    let l0GotL2SubEvt = false;

    factory.register("agent.cli12@215", (desc) => {
      const reg = new ToolRegistry();
      const cli = createSubagentCliTool(manager);
      reg.register(cli.definition, cli.handler);
      const depth = Number(desc.config.agent_depth ?? 0);
      const llm = makeMockLlm(async (req, callIdx) => {
        if (depth === 0) {
          const uAll = req.messages.filter((m) => m.role === "user").map((m) => String(m.content));
          if (uAll.some((t) => t.includes("SUBTREE_EVENT") && t.includes("l2_worker"))) {
            l0GotL2SubEvt = true;
            return new LLMResponse({ rawText: "GOT_L2_SUB_EVENT" });
          }
          if (callIdx === 1) {
            return new LLMResponse({
              rawText: "",
              toolCalls: [
                tc("h1", "agent_ctl", { command: "run --help" }),
                tc("t1", "agent_ctl", { command: "rnu foo" }),
                tc("f1", "agent_ctl", { command: "run --rloe x foo" }),
                tc("al1", "agent_ctl", {
                  command: "agent_ctl run --def research --ro --background --name r1",
                  input: "Review `a && b` with $(safe) markdown",
                }),
              ],
            });
          }
          if (callIdx === 2) {
            const tms = req.messages.filter((m) => m.role === "tool").map((m) => String(m.content));
            observedCli.help = tms[0]!;
            observedCli.subTypo = tms[1]!;
            observedCli.flagTypo = tms[2]!;
            observedCli.aliasRun = tms[3]!;
            return new LLMResponse({
              rawText: "",
              toolCalls: [
                tc("p1", "agent_ctl", { command: "list --tree" }),
                tc("lg1", "agent_ctl", { command: "status r1" }),
              ],
            });
          }
          if (callIdx === 3) {
            const tms = req.messages.filter((m) => m.role === "tool").map((m) => String(m.content));
            observedCli.listAlias = tms.at(-2)!;
            observedCli.statusAlias = tms.at(-1)!;
            return new LLMResponse({
              rawText: "",
              toolCalls: [
                tc("k1", "agent_ctl", { command: "cancel r1" }),
                tc("l1s", "agent_ctl", { command: 'run --name l1_coord --bg "spawn l2"' }),
              ],
            });
          }
          const tms = req.messages.filter((m) => m.role === "tool").map((m) => String(m.content));
          observedCli.cancelAlias = tms.at(-2)!;
          return new LLMResponse({ rawText: "CLI12_DONE" });
        }
        if (depth === 1) {
          if (desc.config.name === "l1_coord" && callIdx === 1) {
            return new LLMResponse({
              rawText: "",
              toolCalls: [tc("l2s", "agent_ctl", { command: 'run --name l2_worker "leaf"' })],
            });
          }
          await new Promise((r) => setTimeout(r, 80));
          return new LLMResponse({ rawText: `d1_done:${String(desc.config.name)}` });
        }
        return new LLMResponse({ rawText: "d2_leaf_done" });
      });
      return { llm, toolRegistry: reg };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 6,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    manager = createSubagentManager({
      runtime,
      defaultSubscriptions: "L2+ on:completed wake:0s",
      definitionCatalog: {
        resolve: ({ definition }) =>
          new ResolvedAgentDefinition({
            name: definition,
            systemPrompt: "Researcher",
            readOnly: true,
          }),
        list: () => [{ name: "research", readOnly: true }],
      },
    });
    await runtime.start();

    try {
      const root = await runtime.openSession(baseDescriptor("agent.cli12@215", { max_agent_depth: 2 }), {
        actor: HOST_ACTOR,
      });
      const r = await runtime.client.send(root, "run cli checks", {
        messageId: "m-cli12",
        actor: HOST_ACTOR,
      });
      const res = await runtime.client.wait(r.input_ref!, {
        actor: HOST_ACTOR,
        deadlineMs: Date.now() + 10_000,
      });
      expect(res.status).toBe("completed");
      expect(observedCli.help).toContain("agent_ctl run");
      expect(observedCli.help).toContain("--task-file");
      expect(observedCli.subTypo).toContain("Did you mean 'run'?");
      expect(observedCli.flagTypo).toContain("Did you mean '--role'?");
      expect(observedCli.aliasRun).toContain("'--def' is an alias for '--role'");
      expect(observedCli.aliasRun).toContain("'--ro' is an alias for '--read-only'");
      expect(observedCli.aliasRun).toContain("'--background' is an alias for '--bg'");
      expect(observedCli.listAlias).toContain("'list' is an alias for 'ps'");
      expect(observedCli.statusAlias).toContain("'status' is an alias for 'logs'");
      expect(observedCli.cancelAlias).toContain("'cancel' is an alias for 'kill'");

      const waitL2 = Date.now() + 5000;
      while (!l0GotL2SubEvt && Date.now() < waitL2) {
        await new Promise((r2) => setTimeout(r2, 25));
      }
      expect(l0GotL2SubEvt).toBe(true);

      // C. Legacy createSpawnAgentTool / createMessageAgentTool backward compatibility (liveapp-runtime-v3)
      const legacyStore = await openStore(":memory:", { tablePrefix: "pl_" });
      const legacyFactory = new RegistryRuntimeFactory();
      let legacyRt!: Runtime;
      let legacySpawnPayload: Record<string, unknown> | null = null;
      legacyFactory.register("agent.legacy@215", (desc) => {
        const reg = new ToolRegistry();
        const sp = createSpawnAgentTool({ runtime: legacyRt });
        const ma = createMessageAgentTool({ runtime: legacyRt });
        reg.register(sp.definition, sp.handler);
        reg.register(ma.definition, ma.handler);
        const isChild = Number(desc.config.agent_depth ?? 0) === 1;
        return {
          llm: makeMockLlm(async (req, callIdx) => {
            if (!isChild) {
              if (callIdx === 1) {
                return new LLMResponse({
                  rawText: "",
                  toolCalls: [tc("leg1", "spawn_agent", { task: "async legacy" })],
                });
              }
              const tOut = req.messages.find((m) => m.role === "tool")?.content;
              legacySpawnPayload = JSON.parse(String(tOut)) as Record<string, unknown>;
              return new LLMResponse({ rawText: "LEGACY_OK" });
            }
            return new LLMResponse({ rawText: "legacy child done" });
          }),
          toolRegistry: reg,
        };
      });
      legacyRt = new Runtime({
        store: legacyStore,
        factory: legacyFactory,
        nodeId: "n-leg",
        recoveryIntervalS: null,
        timersEnabled: false,
      });
      await legacyRt.start();
      try {
        const lRoot = await legacyRt.openSession(baseDescriptor("agent.legacy@215", { max_agent_depth: 1 }), {
          actor: HOST_ACTOR,
        });
        const lr = await legacyRt.client.send(lRoot, "hi", { messageId: "m-leg", actor: HOST_ACTOR });
        await legacyRt.client.wait(lr.input_ref!, { actor: HOST_ACTOR, deadlineMs: Date.now() + 5000 });
        expect(legacySpawnPayload).not.toBeNull();
        expect(typeof legacySpawnPayload!.session_id).toBe("string");
        expect(typeof legacySpawnPayload!.start_message_id).toBe("string");
        expect(legacySpawnPayload!.newly_created).toBe(true);
      } finally {
        await legacyRt.aclose({ closeStore: true });
      }
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 13 (P0-1 regression): attachSyncWait ignores passive wake=0 rows & accept rejects wake=false + syncWaitPatch ──
  it("13. ignores passive wake=0 rows in attachSyncWait (idle & running) and rejects wake=false with syncWaitPatch", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    const runtime = new Runtime({
      store,
      factory,
      nodeId: "n13",
      recoveryIntervalS: null,
      timersEnabled: false,
    });

    try {
      const pTarget = await runtime.port.createSession(
        baseDescriptor("agent.p13@215", { max_agent_depth: 2 }),
        {
          actor: HOST_ACTOR,
        },
      );
      await runtime.port.accept(pTarget, "p-run", { messageId: "p13-m1", actor: HOST_ACTOR });
      const pBatch = await runtime.port.claim(pTarget, { nodeId: "n13", bootId: "b13", ttlS: 60 });
      const pActor = createTrustedActor("t1", "u1", pTarget.session_id);

      const child = await runtime.port.createChild(baseDescriptor("agent.p13@215", { agent_depth: 1 }), {
        parent: pTarget,
        actor: pActor,
        callRef: {
          store_id: store.storeId,
          session_id: pTarget.session_id,
          id: 1,
          seq: 1,
          role: "assistant",
          tool_call_id: "tc-p01",
          send_index: 1,
          round_index: 0,
        },
        toolCallId: "tc-p01",
        body: "work-1",
      });

      // Reject wake=false with syncWaitPatch in accept()
      await expect(
        runtime.port.accept(child.target, "passive-bad", {
          messageId: "m-bad-wake",
          actor: pActor,
          wake: false,
          syncWaitPatch: {
            message_id: "m-bad-wake",
            parent_owner_epoch: pBatch!.ownerEpoch,
            parent_cancel_seq: 0,
          },
        }),
      ).rejects.toMatchObject({ code: "invalid_options" });

      // Path B (running child): claim startRef (delivered), then enqueue a newer passive wake=0 notice
      const cBatch = await runtime.port.claim(child.target, { nodeId: "n13", bootId: "b13", ttlS: 60 });
      await runtime.port.accept(child.target, "[SUBTREE_EVENT passive]", {
        messageId: "passive-evt-1",
        actor: HOST_ACTOR,
        kind: "system_notice",
        wake: false,
      });
      const attRunning = await runtime.port.attachSyncWait(child.target, {
        actor: pActor,
        parentTarget: pTarget,
        parentOwnerEpoch: pBatch!.ownerEpoch,
        parentCancelSeq: pBatch!.cancelSeq,
      });
      expect(attRunning.alreadySettled).toBe(false);
      // Must attach to the running delivered input, NOT the newer passive wake=0 row!
      expect(attRunning.inputRef?.message_id).toBe(child.startRef.message_id);

      // Complete cBatch -> sync_wait suppresses parent delivery cleanly and clears sync_wait
      const fin = await runtime.port.final(cBatch!, { status: "completed", finalText: "DONE_ROUND_1" });
      expect(fin.resultRef).toBeNull();

      // Path A & C (idle child with lingering passive wake=0 row): attachSyncWait must return alreadySettled=true
      // AND return the real latestResult from round 1 (not null polluted by passive-evt-1)!
      const attIdle = await runtime.port.attachSyncWait(child.target, {
        actor: pActor,
        parentTarget: pTarget,
        parentOwnerEpoch: pBatch!.ownerEpoch,
        parentCancelSeq: pBatch!.cancelSeq,
      });
      expect(attIdle.alreadySettled).toBe(true);
      expect(attIdle.latestResult?.status).toBe("completed");
      expect(attIdle.latestResult?.final_text).toBe("DONE_ROUND_1");
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 14 (P0-2 regression): 3-layer wait("all") catches L1 in waiting_continuation & skips idle wake=0 sibling ──
  it("14. wait('all') finds L1 in waiting_continuation (3-layer) and ignores idle sibling with passive wake=0 row", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;
    let manager!: ReturnType<typeof createSubagentManager>;
    let releaseL2!: () => void;
    const gateL2 = new Promise<void>((r) => {
      releaseL2 = r;
    });
    let waitAllOut: Record<string, unknown> | null = null;
    let rootSid14 = "";

    factory.register("agent.p02@215", (desc) => {
      const reg = new ToolRegistry();
      createSubagentTools(manager).register(reg);
      const depth = Number(desc.config.agent_depth ?? 0);
      return {
        llm: makeMockLlm(async (req, callIdx) => {
          if (depth === 0) {
            if (callIdx === 1) {
              return new LLMResponse({
                rawText: "",
                toolCalls: [
                  tc("s-idle", "spawn_agent", { name: "done_sib", task: "quick" }),
                  tc("s-l1", "spawn_agent", { name: "l1_wait", background: true, task: "spawn l2 and pass" }),
                ],
              });
            }
            if (callIdx === 2) {
              // Wait until l1_wait has entered waiting_continuation (execution_state='idle', wake_pending_count=0)
              const kids = await store.listChildren(rootSid14);
              const l1Row = kids.find(
                (k) => JSON.parse(String(k.descriptor_json)).config.name === "l1_wait",
              )!;
              const doneRow = kids.find(
                (k) => JSON.parse(String(k.descriptor_json)).config.name === "done_sib",
              )!;
              // Put a passive wake=0 notice into done_sib to prove wait("all") does NOT treat it as active
              await runtime.port.accept(
                createTargetRef(store.storeId, String(doneRow.session_id)),
                "passive",
                {
                  messageId: "pass-sib-1",
                  actor: HOST_ACTOR,
                  kind: "system_notice",
                  wake: false,
                },
              );
              const dl = Date.now() + 5000;
              while (Date.now() < dl) {
                const wc = await store.db.fetchone(
                  `SELECT 1 AS ok FROM pl_follow_up_queue WHERE session_id=? AND status='waiting_continuation' AND terminal_status IS NULL`,
                  [String(l1Row.session_id)],
                );
                const fresh = await store.getSession(String(l1Row.session_id));
                if (wc && String(fresh?.execution_state) === "idle") break;
                await new Promise((r) => setTimeout(r, 15));
              }
              setTimeout(() => releaseL2(), 50);
              return new LLMResponse({
                rawText: "",
                toolCalls: [
                  tc("w-all", "manage_agents", { action: "wait", target: "all", mode: "all", timeout_s: 10 }),
                ],
              });
            }
            waitAllOut = JSON.parse(
              String(req.messages.filter((m) => m.role === "tool").at(-1)?.content),
            ) as Record<string, unknown>;
            return new LLMResponse({ rawText: "P02_DONE" });
          }
          if (depth === 1) {
            if (desc.config.name === "done_sib") return new LLMResponse({ rawText: "QUICK_OK" });
            const users = req.messages.filter((m) => m.role === "user").map((m) => String(m.content));
            if (!users.some((u) => u.includes("L2_RESULT_P02"))) {
              if (callIdx === 1) {
                return new LLMResponse({
                  rawText: "",
                  toolCalls: [tc("l2-bg", "spawn_agent", { name: "l2", background: true, task: "leaf" })],
                });
              }
              return new LLMResponse({
                rawText: "",
                toolCalls: [tc("pt", "pass_turn", { reason: "wait l2" })],
              });
            }
            return new LLMResponse({ rawText: "L1_FINISHED_AFTER_L2" });
          }
          await gateL2;
          return new LLMResponse({ rawText: "L2_RESULT_P02" });
        }),
        toolRegistry: reg,
      };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n14",
      capacity: 6,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    manager = createSubagentManager({ runtime });
    await runtime.start();
    try {
      const root = await runtime.openSession(baseDescriptor("agent.p02@215", { max_agent_depth: 2 }), {
        actor: HOST_ACTOR,
      });
      rootSid14 = root.session_id;
      const r = await runtime.client.send(root, "go", { messageId: "m-p02", actor: HOST_ACTOR });
      const res = await runtime.client.wait(r.input_ref!, {
        actor: HOST_ACTOR,
        deadlineMs: Date.now() + 10_000,
      });
      expect(res.status).toBe("completed");
      expect(waitAllOut).not.toBeNull();
      expect(waitAllOut!.status).not.toBe("no_active_children");
      const completed = waitAllOut!.completed as Array<{ name?: string; result?: string }>;
      expect(completed).toHaveLength(1);
      expect(completed[0]!.name).toBe("l1_wait");
      expect(completed[0]!.result).toBe("L1_FINISHED_AFTER_L2");
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 15 (P0-3, P1-2, P2-5, P2-6 & non-empty allowedDefinitions): defaultTools convergence & roles() filtering ──
  it("15. converges readOnly defaultTools when --tools omitted, supports null catalog.resolve, non-empty allowedDefinitions, descriptor read_only, and read_only roles() filtering", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;
    let manager!: ReturnType<typeof createSubagentManager>;
    const childDescs = new Map<string, RuntimeDescriptor>();
    const toolOuts: string[] = [];
    let resolveCalledForBlocked = false;

    const dummyTool = (name: string) => ({
      definition: { name, description: name, parameters: { type: "object", properties: {} } },
      handler: async () => "ok",
    });

    factory.register("agent.p03@215", (desc) => {
      const reg = new ToolRegistry();
      createSubagentTools(manager).register(reg);
      for (const n of ["read_file", "grep", "write_file", "tts"]) {
        const dt = dummyTool(n);
        reg.register(dt.definition, dt.handler);
      }
      const isChild = Number(desc.config.agent_depth ?? 0) === 1;
      if (isChild && typeof desc.config.name === "string") {
        childDescs.set(desc.config.name, desc);
      }
      return {
        llm: makeMockLlm(async (req, callIdx) => {
          if (!isChild) {
            if (callIdx === 1) {
              return new LLMResponse({
                rawText: "",
                toolCalls: [
                  tc("ad1", "spawn_agent", { name: "ro_adhoc", read_only: true, task: "inspect" }),
                  tc("rl1", "spawn_agent", { name: "ro_role", role: "research", task: "read" }),
                  tc("bl1", "spawn_agent", { role: "coder", task: "blocked by allowlist" }),
                  tc("ms1", "spawn_agent", { role: "missing_allowed", task: "catalog returns null" }),
                  tc("rls", "manage_agents", { action: "roles" }),
                ],
              });
            }
            for (const m of req.messages.filter((x) => x.role === "tool")) {
              toolOuts.push(String(m.content));
            }
            return new LLMResponse({ rawText: "P03_OK" });
          }
          return new LLMResponse({ rawText: `done_${String(desc.config.name)}` });
        }),
        toolRegistry: reg,
      };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n15",
      capacity: 6,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    manager = createSubagentManager({
      runtime,
      definitionCatalog: {
        // P1-2: return null directly without type cast!
        resolve: ({ definition }) => {
          if (definition === "coder") resolveCalledForBlocked = true;
          if (definition === "research") {
            return new ResolvedAgentDefinition({
              name: "research",
              systemPrompt: "Research",
              // P2-5: read_only declared only inside descriptor.config!
              descriptor: baseDescriptor("agent.p03@215", { read_only: true }),
            });
          }
          return null;
        },
        list: () => [
          { name: "research", readOnly: true },
          { name: "coder", readOnly: false },
        ],
        allowedDefinitions: new Set(["research", "missing_allowed"]),
      },
      readOnlyPolicy: {
        deniedTools: new Set(["write_file", "spawn_agent", "manage_agents"]),
        defaultTools: new Set(["read_file", "grep", "glob"]),
        promptNotice: "[RO]",
      },
    });
    await runtime.start();
    try {
      const root = await runtime.openSession(baseDescriptor("agent.p03@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      const r = await runtime.client.send(root, "go", { messageId: "m-p03", actor: HOST_ACTOR });
      await runtime.client.wait(r.input_ref!, { actor: HOST_ACTOR, deadlineMs: Date.now() + 10_000 });

      // P0-3: ad-hoc read_only omitting tools strictly converges to defaultTools ∩ parentTools (NO tts, NO write_file, NO glob escalation!)
      expect(childDescs.get("ro_adhoc")?.config.read_only).toBe(true);
      expect(childDescs.get("ro_adhoc")?.config.tools).toEqual(["read_file", "grep"]);
      // P2-5 + P0-3: role with descriptor.config.read_only & tools=null also inherits read_only and converges to defaultTools!
      expect(childDescs.get("ro_role")?.config.read_only).toBe(true);
      expect(childDescs.get("ro_role")?.config.tools).toEqual(["read_file", "grep"]);
      // Non-empty allowedDefinitions blocks "coder" BEFORE resolve() is invoked
      expect(resolveCalledForBlocked).toBe(false);
      expect(toolOuts[2]).toContain("not in allowedDefinitions");
      // P1-2: catalog.resolve returning null raises definition_not_found listing valid roles
      expect(toolOuts[3]).toContain("definition_not_found");
      expect(toolOuts[3]).toContain("research");
      const rolesObj = JSON.parse(toolOuts[4]!) as { roles: Array<{ name: string }> };
      expect(rolesObj.roles.map((x) => x.name)).toEqual(["research"]);

      // P2-6: read_only parent's roles() filters deniedTools out of adhoc_ceiling.tools
      let roParentRoles: { adhoc_ceiling?: { tools?: string[] } } | null = null;
      const rootRo = await runtime.openSession(
        baseDescriptor("agent.p03@215", { max_agent_depth: 1, read_only: true }),
        { actor: HOST_ACTOR },
      );
      // Reuse same factory but intercept tool output from roles() on turn 1
      const prevLen = toolOuts.length;
      const rRo = await runtime.client.send(rootRo, "ro-roles", {
        messageId: "m-ro-roles",
        actor: HOST_ACTOR,
      });
      await runtime.client.wait(rRo.input_ref!, { actor: HOST_ACTOR, deadlineMs: Date.now() + 10_000 });
      roParentRoles = JSON.parse(toolOuts[prevLen + 4]!) as { adhoc_ceiling?: { tools?: string[] } };
      expect(roParentRoles.adhoc_ceiling?.tools).not.toContain("write_file");
      expect(roParentRoles.adhoc_ceiling?.tools).not.toContain("spawn_agent");
      expect(roParentRoles.adhoc_ceiling?.tools).toContain("read_file");
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 16 (P0-4, Invariant 4 & 6-part owner_epoch mismatch): rollback on partial wait error & no demote on abort ──
  it("16. rolls back attached sync_wait on partial wait() error, never calls promoteSyncWaitToAsync on parent abort (Invariant 4), and handles owner_epoch mismatch", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;
    let manager!: ReturnType<typeof createSubagentManager>;
    let releaseA!: () => void;
    let releaseB!: () => void;
    const gateA = new Promise<void>((r) => {
      releaseA = r;
    });
    const gateB = new Promise<void>((r) => {
      releaseB = r;
    });
    let rootSid16 = "";
    let waitErrStr = "";
    let parentGotAsyncA = false;
    let p04Turn1Done = false;

    factory.register("agent.p04@215", (desc) => {
      const reg = new ToolRegistry();
      createSubagentTools(manager).register(reg);
      const isChild = Number(desc.config.agent_depth ?? 0) === 1;
      return {
        llm: makeMockLlm(async (req, callIdx) => {
          if (!isChild) {
            const users = req.messages.filter((m) => m.role === "user").map((m) => String(m.content));
            if (users.some((u) => u.includes("ASYNC_A_DELIVERED"))) {
              parentGotAsyncA = true;
              return new LLMResponse({ rawText: "GOT_ROLLBACK_RESULT" });
            }
            if (p04Turn1Done) {
              return new LLMResponse({ rawText: "IGNORED_LATER_WAKE" });
            }
            if (callIdx === 1) {
              return new LLMResponse({
                rawText: "",
                toolCalls: [
                  tc("spA", "spawn_agent", { name: "a", background: true, task: "a" }),
                  tc("spB", "spawn_agent", { name: "b", background: true, task: "b" }),
                ],
              });
            }
            if (callIdx === 2) {
              // Plant an active sync_wait on b's running start input AND queue a newer waking input on b
              // so attachSyncWait(b) hits Single Active Sync Waiter request_conflict AFTER attachSyncWait(a) succeeds!
              const kids = await store.listChildren(rootSid16);
              const bRow = kids.find((k) => JSON.parse(String(k.descriptor_json)).config.name === "b")!;
              const bSid = String(bRow.session_id);
              const bRoute = JSON.parse(String(bRow.result_route_json)) as Record<string, unknown>;
              const bQueue = await store.db.fetchone(
                `SELECT item_id FROM pl_follow_up_queue WHERE session_id=? ORDER BY id ASC LIMIT 1`,
                [bSid],
              );
              bRoute.sync_wait = {
                message_id: String(bQueue!.item_id),
                parent_owner_epoch: 99999,
                parent_cancel_seq: 0,
              };
              await store.db.execute(`UPDATE pl_sessions SET result_route_json=? WHERE session_id=?`, [
                JSON.stringify(bRoute),
                bSid,
              ]);
              await runtime.port.accept(createTargetRef(store.storeId, bSid), "second-waking-input", {
                messageId: "b-second-waking",
                actor: createTrustedActor("t1", "u1", rootSid16),
                wake: true,
              });
              return new LLMResponse({
                rawText: "",
                toolCalls: [
                  tc("wt-fail", "manage_agents", {
                    action: "wait",
                    target: ["a", "b"],
                    mode: "all",
                    timeout_s: 10,
                  }),
                ],
              });
            }
            waitErrStr = String(req.messages.filter((m) => m.role === "tool").at(-1)?.content ?? "");
            p04Turn1Done = true;
            return new LLMResponse({ rawText: "WAIT_FAILED_CLEANLY" });
          }
          if (desc.config.name === "a") {
            await gateA;
            return new LLMResponse({ rawText: "ASYNC_A_DELIVERED" });
          }
          await gateB;
          return new LLMResponse({ rawText: "B_DONE" });
        }),
        toolRegistry: reg,
      };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n16",
      capacity: 6,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    manager = createSubagentManager({ runtime });
    await runtime.start();
    try {
      const root = await runtime.openSession(baseDescriptor("agent.p04@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      rootSid16 = root.session_id;
      const r = await runtime.client.send(root, "go", { messageId: "m-p04", actor: HOST_ACTOR });
      const res = await runtime.client.wait(r.input_ref!, {
        actor: HOST_ACTOR,
        deadlineMs: Date.now() + 10_000,
      });
      expect(res.status).toBe("completed");
      expect(waitErrStr).toContain("active synchronous waiter");

      // Child a's sync_wait MUST have been rolled back!
      const kids = await store.listChildren(rootSid16);
      const aRow = kids.find((k) => JSON.parse(String(k.descriptor_json)).config.name === "a")!;
      const aRoute = JSON.parse(String(aRow.result_route_json)) as Record<string, unknown>;
      expect(aRoute.sync_wait).toBeUndefined();

      // Releasing a MUST deliver ASYNC_A_DELIVERED asynchronously to parent (zero silent loss!)
      releaseA();
      releaseB();
      const dl = Date.now() + 5000;
      while (!parentGotAsyncA && Date.now() < dl) {
        await new Promise((x) => setTimeout(x, 20));
      }
      expect(parentGotAsyncA).toBe(true);

      // Invariant 4: parent cancellation MUST NOT invoke promoteSyncWaitToAsync!
      let promoteCallsOnAbort = 0;
      const origPromote = runtime.port.promoteSyncWaitToAsync.bind(runtime.port);
      runtime.port.promoteSyncWaitToAsync = async (target, opts) => {
        promoteCallsOnAbort += 1;
        return origPromote(target, opts);
      };
      let releaseSlow!: () => void;
      const slowGate = new Promise<void>((resolve) => {
        releaseSlow = resolve;
      });
      let slowStartedResolve!: () => void;
      const slowStarted = new Promise<void>((resolve) => {
        slowStartedResolve = resolve;
      });
      factory.register("agent.inv4@215", (desc) => {
        const reg = new ToolRegistry();
        createSubagentTools(manager).register(reg);
        const isChild = Number(desc.config.agent_depth ?? 0) === 1;
        return {
          llm: makeMockLlm(async (_req, callIdx) => {
            if (!isChild && callIdx === 1) {
              return new LLMResponse({
                rawText: "",
                toolCalls: [tc("inv4", "spawn_agent", { name: "slow", task: "hang" })],
              });
            }
            if (isChild) {
              slowStartedResolve();
              await slowGate;
            }
            return new LLMResponse({ rawText: "done" });
          }),
          toolRegistry: reg,
        };
      });
      const invRoot = await runtime.openSession(baseDescriptor("agent.inv4@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      const invRec = await runtime.client.send(invRoot, "go", { messageId: "m-inv4", actor: HOST_ACTOR });
      await slowStarted;
      await runtime.client.cancel(invRoot, { actor: HOST_ACTOR, scope: "subtree", reason: "user abort" });
      releaseSlow();
      const invRes = await runtime.client.wait(invRec.input_ref!, {
        actor: HOST_ACTOR,
        deadlineMs: Date.now() + 5000,
      });
      expect(invRes.status).toBe("cancelled");
      expect(promoteCallsOnAbort).toBe(0);

      // 6-part guard: owner_epoch mismatch falls back to async parent delivery
      const pT = await runtime.port.createSession(baseDescriptor("agent.p04@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      await runtime.port.accept(pT, "p-run", { messageId: "ep-m1", actor: HOST_ACTOR });
      const pB = await runtime.port.claim(pT, { nodeId: "n16", bootId: "b16", ttlS: 60 });
      const pAct = createTrustedActor("t1", "u1", pT.session_id);
      const chEp = await runtime.port.createChild(baseDescriptor("agent.p04@215", { agent_depth: 1 }), {
        parent: pT,
        actor: pAct,
        callRef: {
          store_id: store.storeId,
          session_id: pT.session_id,
          id: 1,
          seq: 1,
          role: "assistant",
          tool_call_id: "tc-ep",
          send_index: 1,
          round_index: 0,
        },
        toolCallId: "tc-ep",
        body: "epoch-mismatch",
        syncWait: { parent_owner_epoch: pB!.ownerEpoch + 99, parent_cancel_seq: pB!.cancelSeq },
      });
      const chEpB = await runtime.port.claim(chEp.target, { nodeId: "n16", bootId: "b16", ttlS: 60 });
      const epFin = await runtime.port.final(chEpB!, { status: "completed", finalText: "epoch_fb" });
      expect(epFin.resultRef).not.toBeNull();
      expect(epFin.resultRef!.session_id).toBe(pT.session_id);
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 17 (P1-1, P1-3, P2-3): kill() non-agent linked descendants, BEFORE_SPAWN SKIP + hook order,
  //    JSON 2+1 leaf trimming, LRU touchedByTurn & SessionBusy, --task-file readonly/skills/intra-symlink & multi-value parseSubcommandFlags ──
  it("17. closes non-agent descendants in kill(), enforces BEFORE_SPAWN SKIP & hook order, JSON 2+1 leaf trimming, LRU touchedByTurn/SessionBusy, task-file root/symlink guards, and multi-value CLI flags", async () => {
    // Multi-value parseSubcommandFlags check
    const parsedMulti = parseSubcommandFlags(
      ["--tools", "read_file,grep", "--tools", "glob", "--name", "m1", "the task"],
      {
        name: "run",
        summary: "run",
        usage: "run [flags] <task>",
        flags: [
          { name: "--tools", type: "string", multi: true },
          { name: "--name", type: "string" },
        ],
      },
      "agent_ctl",
    );
    expect(parsedMulti.flags["--tools"]).toEqual(["read_file", "grep", "glob"]);
    expect(parsedMulti.flags["--name"]).toBe("m1");
    expect(parsedMulti.positionals).toEqual(["the task"]);

    // --task-file: readonly root allowed, skills root rejected, intra-workspace symlink rejected (P2-3)
    const tmp = makeTempDir("pl-tf17-");
    const ws = path.join(tmp, "ws");
    const roDir = path.join(tmp, "ro");
    const skDir = path.join(tmp, "skills");
    fs.mkdirSync(ws, { recursive: true });
    fs.mkdirSync(roDir, { recursive: true });
    fs.mkdirSync(skDir, { recursive: true });
    fs.writeFileSync(path.join(ws, "real.md"), "inner real", "utf8");
    fs.symlinkSync(path.join(ws, "real.md"), path.join(ws, "inner.link"));
    fs.writeFileSync(path.join(roDir, "spec.md"), "FROM_RO_ROOT", "utf8");
    fs.writeFileSync(path.join(skDir, "skill.md"), "SKILL_SECRET", "utf8");
    const env17 = new RuntimeEnv({ workspaceDir: ws, skillsDir: skDir, readOnlyRoots: [roDir] });

    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;
    let manager!: ReturnType<typeof createSubagentManager>;
    const hookOrderByName = new Map<string, string[]>();
    const recordHook = (name: string | null, stage: string): void => {
      const k = name ?? "anon";
      const arr = hookOrderByName.get(k) ?? [];
      arr.push(stage);
      hookOrderByName.set(k, arr);
    };
    let jsonLeafTools: string[] = [];
    let jsonLeafSendOk = false;
    let skipRejectMsg = "";
    let tfOutputs: string[] = [];
    let killOut: Record<string, unknown> | null = null;
    let bgChildSid = "";
    let rootSid17 = "";
    let lruTurn = 0;
    let s17Turn1Done = false;

    const procHooks = new AgentHooks();
    procHooks.register(HookPoint.SUBAGENT_BEFORE_SPAWN, (ctx) => {
      recordHook(ctx.name, "runtime");
      if (ctx.name === "forbidden_by_hook") {
        ctx.directive = HookDirective.SKIP;
        ctx.rejectReason = "blocked_by_policy_hook";
      }
    });
    const mgrHooks = new AgentHooks();
    mgrHooks.register(HookPoint.SUBAGENT_BEFORE_SPAWN, (ctx) => {
      recordHook(ctx.name, "manager");
    });

    factory.register("agent.s17@215", (desc) => {
      const reg = new ToolRegistry();
      createSubagentTools(manager).register(reg);
      const isChild = Number(desc.config.agent_depth ?? 0) === 1;
      const perTurnHooks = new AgentHooks();
      perTurnHooks.register(HookPoint.SUBAGENT_BEFORE_SPAWN, (ctx) => {
        recordHook(ctx.name, "per_turn");
      });
      return {
        llm: makeMockLlm(async (req, callIdx) => {
          if (!isChild) {
            if (lruTurn === 1) {
              if (s17Turn1Done) {
                return new LLMResponse({ rawText: "ACK_LEAF_MSG" });
              }
              if (callIdx === 1) {
                return new LLMResponse({
                  rawText: "",
                  toolCalls: [
                    tc("j1", "spawn_agent", { name: "leaf_json", background: true, task: "check json leaf" }),
                    tc("j2", "spawn_agent", { name: "forbidden_by_hook", task: "nope" }),
                    tc("tf-ro", "spawn_agent", { task_file: path.join(roDir, "spec.md") }),
                    tc("tf-sk", "spawn_agent", { task_file: path.join(skDir, "skill.md") }),
                    tc("tf-in", "spawn_agent", { task_file: "inner.link" }),
                  ],
                });
              }
              if (callIdx === 2) {
                const tms = req.messages.filter((m) => m.role === "tool").map((m) => String(m.content));
                skipRejectMsg = tms[1] ?? "";
                tfOutputs = tms.slice(2, 5);
                // Wait briefly until leaf_json finishes its message_agent(parent) call before killing it
                const dl = Date.now() + 2000;
                while (!jsonLeafSendOk && Date.now() < dl) {
                  await new Promise((r) => setTimeout(r, 15));
                }
                // Attach a linked non-agent `session_kind='background'` child under leaf_json to test P1-1 kill()!
                const kids = await store.listChildren(rootSid17);
                const leafRow = kids.find(
                  (k) => JSON.parse(String(k.descriptor_json)).config.name === "leaf_json",
                )!;
                const leafTarget = createTargetRef(store.storeId, String(leafRow.session_id));
                const leafActor = createTrustedActor("t1", "u1", String(leafRow.session_id));
                const bgChild = await runtime.port.createChild(
                  { ...baseDescriptor("agent.s17@215"), kind: "background" },
                  {
                    parent: leafTarget,
                    actor: leafActor,
                    callRef: {
                      store_id: store.storeId,
                      session_id: leafTarget.session_id,
                      id: 1,
                      seq: 1,
                      role: "assistant",
                      tool_call_id: "bg-k",
                      send_index: 1,
                      round_index: 0,
                    },
                    toolCallId: "bg-k",
                    body: "bg work",
                    cancelPropagation: "linked",
                    resultKind: "background_result",
                  },
                );
                bgChildSid = bgChild.target.session_id;
                return new LLMResponse({
                  rawText: "",
                  toolCalls: [tc("k-leaf", "manage_agents", { action: "kill", target: "leaf_json" })],
                });
              }
              killOut = JSON.parse(
                String(req.messages.filter((m) => m.role === "tool").at(-1)?.content),
              ) as Record<string, unknown>;
              s17Turn1Done = true;
              return new LLMResponse({ rawText: "TURN1_OK" });
            }
            if (lruTurn === 3) {
              if (callIdx === 1) {
                return new LLMResponse({
                  rawText: "",
                  toolCalls: [tc("u4", "spawn_agent", { name: "lru_d", task: "d" })],
                });
              }
              return new LLMResponse({ rawText: "TURN3_OK" });
            }
            // Turn 2: test LRU touchedByTurn & SessionBusy tolerance (maxOpenChildren = 2)
            if (callIdx === 1) {
              return new LLMResponse({
                rawText: "",
                toolCalls: [
                  tc("u1", "spawn_agent", { name: "lru_a", task: "a" }),
                  tc("u2", "spawn_agent", { name: "lru_b", task: "b" }),
                ],
              });
            }
            if (callIdx === 2) {
              return new LLMResponse({
                rawText: "",
                toolCalls: [tc("u3", "spawn_agent", { name: "lru_c", task: "c" })],
              });
            }
            return new LLMResponse({ rawText: "TURN2_OK" });
          }

          // Child logic
          if (desc.config.name === "leaf_json") {
            if (callIdx === 1) {
              jsonLeafTools = (req.tools ?? []).map((t) => t.function.name);
              return new LLMResponse({
                rawText: "",
                toolCalls: [tc("lp", "message_agent", { to: "parent", message: "hi from json leaf" })],
              });
            }
            const tOut = String(req.messages.filter((m) => m.role === "tool").at(-1)?.content ?? "");
            jsonLeafSendOk = tOut.includes("sent_to_parent");
            await new Promise((r) => setTimeout(r, 150));
            return new LLMResponse({ rawText: "LEAF_JSON_DONE" });
          }
          const userMsg = String(req.messages.find((m) => m.role === "user")?.content ?? "");
          return new LLMResponse({ rawText: `ECHO:${userMsg}` });
        }),
        toolRegistry: reg,
        hooks: perTurnHooks,
        runtimeEnv: env17,
      };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n17",
      capacity: 6,
      recoveryIntervalS: null,
      timersEnabled: false,
      hooks: procHooks,
    });
    manager = createSubagentManager({ runtime, hooks: mgrHooks, maxOpenChildren: 2 });
    await runtime.start();
    try {
      const root = await runtime.openSession(baseDescriptor("agent.s17@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      rootSid17 = root.session_id;
      lruTurn = 1;
      const r1 = await runtime.client.send(root, "turn1", { messageId: "m-17-1", actor: HOST_ACTOR });
      await runtime.client.wait(r1.input_ref!, { actor: HOST_ACTOR, deadlineMs: Date.now() + 10_000 });

      // Hook order per spawn: per_turn -> manager -> runtime
      expect(hookOrderByName.get("leaf_json")).toEqual(["per_turn", "manager", "runtime"]);
      expect(hookOrderByName.get("forbidden_by_hook")).toEqual(["per_turn", "manager", "runtime"]);
      // SUBAGENT_BEFORE_SPAWN SKIP rejected spawn
      expect(skipRejectMsg).toContain("blocked_by_policy_hook");
      // JSON 2+1 leaf trimming: unregistered spawn_agent & manage_agents, kept message_agent
      expect(jsonLeafTools).not.toContain("spawn_agent");
      expect(jsonLeafTools).not.toContain("manage_agents");
      expect(jsonLeafTools).toContain("message_agent");
      expect(jsonLeafSendOk).toBe(true);
      // --task-file guards: readonly allowed, skills rejected, intra-workspace symlink rejected (P2-3)
      expect(tfOutputs[0]).toContain("ECHO:FROM_RO_ROOT");
      expect(tfOutputs[1]).toContain("workspace or a read-only root");
      expect(tfOutputs[2]).toContain("symbolic link");
      // P1-1: kill() closed BOTH the linked background descendant AND leaf_json cleanly!
      expect(killOut).not.toBeNull();
      const kItem = (killOut!.killed as Array<{ status: string; closed_session_ids: string[] }>)[0]!;
      expect(kItem.status).toBe("closed");
      expect(kItem.closed_session_ids).toContain(bgChildSid);
      expect(String((await store.getSession(bgChildSid))?.lifecycle)).toBe("closed");

      // Wait for root to finish any queued ACK turn from leaf_json's message_agent(parent)
      const idleDl = Date.now() + 3000;
      while (Date.now() < idleDl) {
        const rRow = await store.getSession(rootSid17);
        if (rRow && String(rRow.execution_state) === "idle" && Number(rRow.wake_pending_count) === 0) break;
        await new Promise((x) => setTimeout(x, 15));
      }

      // Turn 2: touchedByTurn skips children spawned in same turn; Turn 3: SessionBusy on oldest falls through to next candidate!
      lruTurn = 2;
      const r2 = await runtime.client.send(root, "turn2", { messageId: "m-17-2", actor: HOST_ACTOR });
      await runtime.client.wait(r2.input_ref!, { actor: HOST_ACTOR, deadlineMs: Date.now() + 10_000 });
      const openAfterT2 = (await store.listChildren(rootSid17)).filter((k) => String(k.lifecycle) === "open");
      const openNamesT2 = openAfterT2.map((k) => JSON.parse(String(k.descriptor_json)).config.name);
      // lru_a, lru_b, lru_c were ALL touched in turn 2 so NONE of them were evicted by LRU!
      expect(openNamesT2).toContain("lru_a");
      expect(openNamesT2).toContain("lru_b");
      expect(openNamesT2).toContain("lru_c");

      // Now in a fresh turn, make client.close throw SessionBusy for the first candidate and verify LRU falls through to close another!
      const origClose = runtime.client.close.bind(runtime.client);
      let threwBusyOnce = false;
      runtime.client.close = async (target, opts) => {
        if (!threwBusyOnce) {
          threwBusyOnce = true;
          throw new SessionBusy(target.session_id);
        }
        return origClose(target, opts);
      };
      // Spawn one more child in turn 3
      lruTurn = 3;
      const r3 = await runtime.client.send(root, "turn3", { messageId: "m-17-3", actor: HOST_ACTOR });
      await runtime.client.wait(r3.input_ref!, { actor: HOST_ACTOR, deadlineMs: Date.now() + 10_000 });
      expect(threwBusyOnce).toBe(true);
      const closedCountAfterT3 = (await store.listChildren(rootSid17)).filter(
        (k) => String(k.lifecycle) === "closed",
      ).length;
      expect(closedCountAfterT3).toBeGreaterThanOrEqual(2);
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── GATE-297-POST regressions: P1-6, P1-7, P1-8, P1-9, and Core P2s ──
  it("18. GATE-297-POST: >205 closed children blindness (P1-6), Schema 18 0-UPDATE delivered fast-path (P1-7), read-only trim & stale tools cleanup (P1-8), stale sync_wait send(parent) (P1-9), cli_kit/manage_agents/kill P2s", async () => {
    // Core P2: cli_kit rejects empty numeric flags (--timeout="")
    await expect(
      executeSubagentCli(
        tokenizeVirtualCli('run --timeout="" "hello"'),
        null,
        {} as unknown as ReturnType<typeof createSubagentManager>,
      ),
    ).rejects.toThrow(/expects a number/i);

    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;
    let manager!: ReturnType<typeof createSubagentManager>;
    let slowExitResolve!: () => void;
    const slowExitGate = new Promise<void>((r) => {
      slowExitResolve = r;
    });
    const box: {
      capturedRoleConfig: Record<string, unknown> | null;
      sendParentResultAfterStaleSw: Record<string, unknown> | null;
      psResultAfter205: Record<string, unknown> | null;
      psAllResultAfter205: Record<string, unknown> | null;
      killSlowResult: Record<string, unknown> | null;
      trimErrorMsg: string;
      unknownActionErr: string;
      omittedWaitResult: Record<string, unknown> | null;
    } = {
      capturedRoleConfig: null,
      sendParentResultAfterStaleSw: null,
      psResultAfter205: null,
      psAllResultAfter205: null,
      killSlowResult: null,
      trimErrorMsg: "",
      unknownActionErr: "",
      omittedWaitResult: null,
    };
    let rootSid = "";
    let child206Sid = "";
    let allowMainScript = false;

    factory.register("agent.post18@215", (desc) => {
      const reg = new ToolRegistry();
      createSubagentTools(manager).register(reg);
      reg.register(
        {
          name: "write_file",
          description: "dummy write_file",
          inputSchema: { type: "object", properties: {} },
        },
        async () => "ok",
      );
      const depth = Number(desc.config.agent_depth ?? 0);
      const nm = String(desc.config.name ?? "");
      return {
        llm: makeMockLlm(async (req, callIdx) => {
          if (depth === 0) {
            if (!allowMainScript) return new LLMResponse({ rawText: "ROOT_ACK" });
            if (callIdx === 1) {
              // Exercise P1-8 trim reject + manage_agents unknown action + wait default 'all' (no active children yet)
              return new LLMResponse({
                rawText: "",
                toolCalls: [
                  tc("trim_bad", "spawn_agent", { task: "x", read_only: true, tools: [" write_file "] }),
                  tc("bad_act", "manage_agents", { action: "bogus" }),
                  tc("wait_omit", "manage_agents", { action: "wait" }),
                ],
              });
            }
            if (callIdx === 2) {
              const tms = req.messages.filter((m) => m.role === "tool").slice(-3);
              box.trimErrorMsg = String(tms[0]?.content ?? "");
              box.unknownActionErr = String(tms[1]?.content ?? "");
              box.omittedWaitResult = JSON.parse(String(tms[2]?.content ?? "{}")) as Record<string, unknown>;
              return new LLMResponse({
                rawText: "",
                toolCalls: [
                  tc("role_ro_clean", "spawn_agent", {
                    task: "check ro",
                    role: "ro_no_tools",
                    name: "ro_clean",
                  }),
                  tc("ps_open", "manage_agents", { action: "ps" }),
                  tc("ps_all", "manage_agents", { action: "ps", all: true }),
                  tc("spawn_slow", "spawn_agent", { task: "slow", name: "slow_killer", background: true }),
                ],
              });
            }
            if (callIdx === 3) {
              const tms = req.messages.filter((m) => m.role === "tool").slice(-4);
              box.psResultAfter205 = JSON.parse(String(tms[1]?.content ?? "{}")) as Record<string, unknown>;
              box.psAllResultAfter205 = JSON.parse(String(tms[2]?.content ?? "{}")) as Record<
                string,
                unknown
              >;
              return new LLMResponse({
                rawText: "",
                toolCalls: [tc("kill_slow", "manage_agents", { action: "kill", target: "slow_killer" })],
              });
            }
            const lastTool = req.messages.filter((m) => m.role === "tool").at(-1);
            box.killSlowResult = JSON.parse(String(lastTool?.content ?? "{}")) as Record<string, unknown>;
            return new LLMResponse({ rawText: "POST18_ROOT_DONE" });
          }
          if (nm === "ro_clean") {
            box.capturedRoleConfig = desc.config as Record<string, unknown>;
            return new LLMResponse({ rawText: "RO_CLEAN_OK" });
          }
          if (nm === "slow_killer") {
            // Simulate a slow-exiting worker (>500ms) so kill() MUST use setLifecycle("closed", { inflight: "abort" })
            await Promise.race([slowExitGate, new Promise((r) => setTimeout(r, 700))]);
            return new LLMResponse({ rawText: "SLOW_DONE" });
          }
          if (nm === "stale_sw_child") {
            const isWakeAsync = req.messages.some((m) => String(m.content ?? "").includes("wake async"));
            if (!isWakeAsync) return new LLMResponse({ rawText: "STALE_INIT_OK" });
            if (callIdx === 1) {
              return new LLMResponse({
                rawText: "",
                toolCalls: [
                  tc("ask_p", "message_agent", { to: "parent", message: "hello despite stale sw" }),
                ],
              });
            }
            box.sendParentResultAfterStaleSw = JSON.parse(
              String(req.messages.filter((m) => m.role === "tool").at(-1)?.content ?? "{}"),
            ) as Record<string, unknown>;
            return new LLMResponse({ rawText: "STALE_SW_CHILD_DONE" });
          }
          return new LLMResponse({ rawText: "OK" });
        }),
        toolRegistry: reg,
        config: { maxRounds: 8, toolResultMaxChars: 200_000 },
      };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n18",
      capacity: 6,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    manager = createSubagentManager({
      runtime,
      readOnlyPolicy: {
        defaultTools: new Set(),
        deniedTools: new Set(["write_file", "bash"]),
        promptNotice: "[RO]",
      },
      definitionCatalog: {
        allowedDefinitions: new Set(["ro_no_tools"]),
        resolve: async ({ definition, parentDescriptor }) => {
          if (definition !== "ro_no_tools" || !parentDescriptor) return null;
          // Simulate baseDesc carrying stale write_file in config.tools while resolved.tools === null
          return new ResolvedAgentDefinition({
            name: "ro_no_tools",
            readOnly: true,
            tools: null,
            independentTools: true,
            descriptor: validateRuntimeDescriptor({
              ...parentDescriptor,
              config: { ...parentDescriptor.config, tools: ["read_file", "write_file"] },
            }),
          });
        },
      },
    });
    await runtime.start();
    try {
      const root = await runtime.openSession(baseDescriptor("agent.post18@215", { max_agent_depth: 2 }), {
        actor: HOST_ACTOR,
      });
      rootSid = root.session_id;

      // P1-6: Seed 205 CLOSED children directly into sessions table, then 1 OPEN child #206!
      const now = Date.now() - 100_000;
      for (let i = 0; i < 205; i++) {
        const sid = `ses_closed_${String(i).padStart(3, "0")}`;
        const descJson = JSON.stringify(
          baseDescriptor("agent.post18@215", { name: `old_${i}`, agent_depth: 1 }),
        );
        await store.db.execute(
          `INSERT INTO ${store.t.sessions} (session_id, tenant_id, principal_id, session_kind, lifecycle, execution_state, ` +
            "parent_session_id, root_session_id, depth, send_index, next_seq, pending_count, pending_bytes, wake_pending_count, " +
            "owner_epoch, cancel_seq, cancel_propagation, descriptor_json, descriptor_hash, creation_identity_hash, created_at, updated_at) " +
            "VALUES (?, ?, ?, 'agent', 'closed', 'idle', ?, ?, 1, 1, 1, 0, 0, 0, 1, 0, 'linked', ?, ?, ?, ?, ?)",
          [
            sid,
            HOST_ACTOR.tenant_id,
            HOST_ACTOR.principal_id,
            rootSid,
            rootSid,
            descJson,
            "a".repeat(64),
            i.toString(16).padStart(64, "0"),
            now + i,
            now + i,
          ],
        );
      }
      const parentActor = createTrustedActor(HOST_ACTOR.tenant_id, HOST_ACTOR.principal_id, rootSid);
      const open206 = await runtime.port.createChild(
        baseDescriptor("agent.post18@215", { name: "alive_206", agent_depth: 1, max_agent_depth: 2 }),
        {
          parent: root,
          actor: parentActor,
          callRef: {
            store_id: store.storeId,
            session_id: rootSid,
            id: 1,
            seq: 1,
            role: "assistant",
            tool_call_id: "c206",
            send_index: 1,
            round_index: 0,
          },
          toolCallId: "c206",
          body: "hi",
        },
      );
      child206Sid = open206.target.session_id;
      await runtime.wakeTransport.publishWake(child206Sid, { reason: "test_post18" });
      await runtime.client.wait(open206.startRef, { actor: HOST_ACTOR, deadlineMs: Date.now() + 5000 });

      // P1-7: Simulate Python Schema 18 0-UPDATE completed delivered row (status='delivered', terminal_status=NULL, execution_state='idle')
      await store.db.execute(
        `UPDATE ${store.t.follow_up_queue} SET terminal_status = NULL, result_send_index = NULL, result_seq = NULL, completed_at = NULL WHERE session_id = ? AND item_id = ?`,
        [child206Sid, open206.startRef.message_id],
      );
      const att0Upd = await runtime.port.attachSyncWait(open206.target, {
        actor: HOST_ACTOR,
        parentTarget: root,
        parentOwnerEpoch: 1,
        parentCancelSeq: 0,
      });
      expect(att0Upd.alreadySettled).toBe(true);
      expect(att0Upd.latestResult?.status).toBe("completed");
      expect(att0Upd.latestResult?.final_text).toBe("OK");

      // Run root turn exercising P1-6 (`ps` sees alive_206 past 205 closed siblings), P1-8, P2s!
      allowMainScript = true;
      const r1 = await runtime.client.send(root, "run post18", { messageId: "m-p18-1", actor: HOST_ACTOR });
      await runtime.client.wait(r1.input_ref!, { actor: HOST_ACTOR, deadlineMs: Date.now() + 10_000 });
      allowMainScript = false;
      slowExitResolve();

      // Assert P1-8: trimmed whitespace denied tool rejected & stale baseDesc.config.tools wiped (never leaks write_file/read_file)
      expect(box.trimErrorMsg).toContain("cannot request denied tools: write_file");
      expect(box.capturedRoleConfig).not.toBeNull();
      expect(box.capturedRoleConfig!.read_only).toBe(true);
      const roTools = (box.capturedRoleConfig!.tools ?? []) as string[];
      expect(roTools).not.toContain("write_file");
      expect(roTools).not.toContain("read_file");

      // Assert P1-6: ps (default open) found alive_206 + ro_clean despite 205 earlier closed rows; ps --all returned DESC (newest first)
      const openAgents = (box.psResultAfter205?.agents ?? []) as Array<{ name?: string; session_id: string }>;
      expect(openAgents.some((a) => a.name === "alive_206" && a.session_id === child206Sid)).toBe(true);
      const allAgents = (box.psAllResultAfter205?.agents ?? []) as Array<{ name?: string }>;
      expect(allAgents[0]?.name).not.toBe("old_0"); // DESC puts newest first!

      // Assert Core P2: omitted wait target defaulted to 'all' (returning no_active_children) & slow_killer closed cleanly
      expect(box.omittedWaitResult?.status).toBe("no_active_children");
      expect(box.unknownActionErr).toContain("invalid_options");
      const kItem = ((box.killSlowResult?.killed ?? []) as Array<{ status: string }>)[0]!;
      expect(kItem.status).toBe("closed");

      // Assert P1-9: stale sync_wait whose message_id is terminal does NOT block child send("parent") even while parent is running!
      const staleChild = await runtime.port.createChild(
        baseDescriptor("agent.post18@215", { name: "stale_sw_child", agent_depth: 1, max_agent_depth: 2 }),
        {
          parent: root,
          actor: parentActor,
          callRef: {
            store_id: store.storeId,
            session_id: rootSid,
            id: 2,
            seq: 2,
            role: "assistant",
            tool_call_id: "c_stale",
            send_index: 2,
            round_index: 0,
          },
          toolCallId: "c_stale",
          body: "init",
        },
      );
      await runtime.wakeTransport.publishWake(staleChild.target.session_id, { reason: "test_post18_stale" });
      await runtime.client.wait(staleChild.startRef, { actor: HOST_ACTOR, deadlineMs: Date.now() + 5000 });
      // Manually stamp a stale sync_wait pointing to already-terminal startRef.message_id while parent looks running
      const rootRowNow = await store.getSession(rootSid);
      await store.db.execute(
        `UPDATE ${store.t.sessions} SET execution_state='running', owner_node_id='n18', owner_boot_id='b18', owner_lease_until_ms=? WHERE session_id=?`,
        [Date.now() + 60_000, rootSid],
      );
      const staleRoute = JSON.stringify({
        target: root,
        result_kind: "agent_result",
        input_ref: staleChild.startRef,
        sync_wait: {
          message_id: staleChild.startRef.message_id,
          parent_owner_epoch: Number(rootRowNow!.owner_epoch),
          parent_cancel_seq: Number(rootRowNow!.cancel_seq),
        },
      });
      await store.db.execute(`UPDATE ${store.t.sessions} SET result_route_json=? WHERE session_id=?`, [
        staleRoute,
        staleChild.target.session_id,
      ]);
      const rStale = await runtime.client.send(staleChild.target, "wake async", {
        messageId: "m-p18-stale-2",
        actor: HOST_ACTOR,
      });
      await runtime.client.wait(rStale.input_ref!, { actor: HOST_ACTOR, deadlineMs: Date.now() + 5000 });
      // Reset root back to idle
      await store.db.execute(
        `UPDATE ${store.t.sessions} SET execution_state='idle', owner_node_id=NULL, owner_boot_id=NULL, owner_lease_until_ms=NULL WHERE session_id=?`,
        [rootSid],
      );
      expect(box.sendParentResultAfterStaleSw?.status).toBe("sent_to_parent");
    } finally {
      slowExitResolve();
      await runtime.aclose({ closeStore: true });
    }
  });

  it("19. GATE-297-POST follow-up: releaseFuseReservation drains pendingRewakes (NEW-P1-3), task_file schema matches runtime mutual exclusion (NEW-P1-2), and SUBAGENT_SPAWNED precedes child start (OBS-P2-2)", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    const orderLog: string[] = [];
    let runtime!: Runtime;
    let manager!: ReturnType<typeof createSubagentManager>;

    const hooks = new AgentHooks();
    hooks.register(HookPoint.SUBAGENT_SPAWNED, () => {
      orderLog.push("hook:SUBAGENT_SPAWNED");
    });

    factory.register("agent.post19@215", (desc) => {
      const reg = new ToolRegistry();
      createSubagentTools(manager).register(reg);
      const depth = Number(desc.config.agent_depth ?? 0);
      return {
        llm: makeMockLlm(async (req, callIdx) => {
          if (depth === 0) {
            if (req.messages.some((m) => String(m.content ?? "").includes("spawn order"))) {
              if (callIdx === 1) {
                return new LLMResponse({
                  rawText: "",
                  toolCalls: [tc("sp_ord", "spawn_agent", { name: "ord_child", task: "go" })],
                });
              }
              return new LLMResponse({ rawText: "ORDER_OK" });
            }
            return new LLMResponse({ rawText: "FUSE_DRAIN_OK" });
          }
          orderLog.push("child:LLM_START");
          return new LLMResponse({ rawText: "CHILD_OK" });
        }),
        toolRegistry: reg,
        hooks: depth === 0 ? hooks : undefined,
      };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n19",
      capacity: 4,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    manager = createSubagentManager({ runtime });
    // NEW-P1-2: Schema description accurately reflects mutual exclusion matching runtime
    const toolset = createSubagentTools(manager);
    const props = (
      toolset.spawn_agent.definition.inputSchema as { properties: Record<string, { description: string }> }
    ).properties;
    expect(props.task!.description).toContain("mutually exclusive");
    expect(props.task_file!.description).toContain("mutually exclusive");

    await runtime.start();
    try {
      const root = await runtime.openSession(baseDescriptor("agent.post19@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });

      // NEW-P1-3: Simulate fuse reservation active while a queued accept + publishWake arrives,
      // then releaseFuseReservation(sid, false) MUST immediately drain pendingRewakes and run the send!
      expect(runtime.worker.tryReserveFuse(root.session_id)).toBe(true);
      const acceptRes = await runtime.port.accept(root, "wake during fuse", {
        messageId: "m-fuse-drain-1",
        actor: HOST_ACTOR,
      });
      await runtime.wakeTransport.publishWake(root.session_id, { reason: "accept" });
      runtime.worker.releaseFuseReservation(root.session_id, false);
      const drainedRes = await runtime.client.wait(acceptRes.input_ref!, {
        actor: HOST_ACTOR,
        deadlineMs: Date.now() + 5000,
      });
      expect(drainedRes.status).toBe("completed");
      expect(drainedRes.final_text).toBe("FUSE_DRAIN_OK");

      // OBS-P2-2: Turn 1 SUBAGENT_SPAWNED fires strictly BEFORE child LLM starts
      const rOrd = await runtime.client.send(root, "spawn order", {
        messageId: "m-ord-1",
        actor: HOST_ACTOR,
      });
      const ordRes = await runtime.client.wait(rOrd.input_ref!, {
        actor: HOST_ACTOR,
        deadlineMs: Date.now() + 5000,
      });
      expect(ordRes.status).toBe("completed");
      expect(orderLog.indexOf("hook:SUBAGENT_SPAWNED")).toBeGreaterThanOrEqual(0);
      expect(orderLog.indexOf("child:LLM_START")).toBeGreaterThan(orderLog.indexOf("hook:SUBAGENT_SPAWNED"));
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });
});
