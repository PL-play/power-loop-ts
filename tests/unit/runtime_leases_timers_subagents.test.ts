import { describe, expect, it } from "vitest";
import {
  createDefaultToolRegistry,
  createMessageAgentTool,
  createSpawnAgentTool,
  createTargetRef,
  createTrustedActor,
  ensureTaskSchema,
  executeManagedEffect,
  FunctionManagedTool,
  type LLMRequest,
  LLMResponse,
  type LLMService,
  type LLMStreamChunk,
  RegistryRuntimeFactory,
  ResolvedAgentDefinition,
  Runtime,
  RuntimeInputStore,
  SessionStore,
  SqliteDatabase,
  ToolRegistry,
  validateRuntimeDescriptor,
} from "../../src/index.js";

function makeDesc(defRef = "agent@215", config: Record<string, unknown> = {}) {
  return validateRuntimeDescriptor({
    schema_version: 2,
    kind: "agent",
    definition_ref: defRef,
    model_profile_ref: null,
    tool_profile_ref: "tools@215",
    hook_profile_ref: "hooks@215",
    resource_profile_ref: "res@215",
    config,
    host_context: {},
  });
}

function scriptedLlm(
  fn: (req: LLMRequest, callIdx: number) => LLMResponse | Promise<LLMResponse>,
): LLMService {
  let n = 0;
  return {
    async complete(req: LLMRequest): Promise<LLMResponse> {
      n += 1;
      return fn(req, n);
    },
    async *stream(): AsyncIterable<LLMStreamChunk> {},
    async close(): Promise<void> {},
  };
}

async function openMemoryStore() {
  const db = SqliteDatabase.connect(":memory:");
  const { storeId } = await ensureTaskSchema(db, "pl_", { create: true });
  return new SessionStore(db, { storeId, tablePrefix: "pl_" });
}

describe("Runtime leases, timers, waiting_continuation memory, subagents, managed effects & D277 regressions", () => {
  it("Runtime defaults timersEnabled=true and fires schedule_wakeup automatically; timersEnabled=false rejects schedule_wakeup", async () => {
    const store1 = await openMemoryStore();
    const actor = createTrustedActor("t1", "u1", null);
    let calls = 0;
    const factory1 = new RegistryRuntimeFactory();
    factory1.register("agent@215", () => ({
      llm: scriptedLlm(() => {
        calls += 1;
        if (calls === 1) {
          return new LLMResponse({
            rawText: "",
            toolCalls: [
              {
                id: "tc_w",
                type: "function",
                function: {
                  name: "schedule_wakeup",
                  arguments: JSON.stringify({ delay_seconds: 5, note: "ping_me" }),
                },
              },
            ],
            finishReason: "tool_calls",
          });
        }
        return new LLMResponse({ rawText: `reply_${calls}`, finishReason: "stop" });
      }),
      toolRegistry: createDefaultToolRegistry({ preset: "full" }),
    }));

    // Omitting timersEnabled MUST default to true!
    const rt1 = new Runtime({
      store: store1,
      factory: factory1,
      nodeId: "n_timers_default",
      timerScanIntervalS: 0.05,
      recoveryIntervalS: null,
    });
    await rt1.start();
    try {
      expect(rt1.timers).not.toBeNull();
      expect(rt1.timerBackend).not.toBeNull();
      const target = await rt1.openSession(makeDesc(), { actor });
      const rcpt = await rt1.client.send(target, "arm timer", { messageId: "m1", actor });
      await rt1.client.wait(rcpt.input_ref!, { actor, deadlineMs: Date.now() + 3000 });

      // Fast-forward timer due_at and verify internal rt1.timers fires it WITHOUT manual TimerRunner!
      const timers = await store1.listTimers(target.session_id);
      expect(timers).toHaveLength(1);
      await store1.transitionTimer(target.session_id, timers[0]!.timer_id, {
        fromStatus: "armed",
        toStatus: "armed",
        dueAt: Date.now() - 50,
      });

      for (let i = 0; i < 40; i++) {
        if (calls >= 3) break;
        await new Promise((r) => setTimeout(r, 30));
      }
      expect(calls).toBeGreaterThanOrEqual(3);
    } finally {
      await rt1.aclose();
    }

    // timersEnabled: false disables timerBackend and rejects schedule_wakeup
    const store2 = await openMemoryStore();
    let toolErrText = "";
    const factory2 = new RegistryRuntimeFactory();
    factory2.register("agent@215", () => ({
      llm: scriptedLlm((req, c) => {
        if (c === 1) {
          return new LLMResponse({
            rawText: "",
            toolCalls: [
              {
                id: "tc_w2",
                type: "function",
                function: {
                  name: "schedule_wakeup",
                  arguments: JSON.stringify({ delay_seconds: 5, note: "should_fail" }),
                },
              },
            ],
            finishReason: "tool_calls",
          });
        }
        toolErrText = String(req.messages.find((m) => m.role === "tool")?.content ?? "");
        return new LLMResponse({ rawText: "saw disabled", finishReason: "stop" });
      }),
      toolRegistry: createDefaultToolRegistry({ preset: "full" }),
    }));
    const rt2 = new Runtime({
      store: store2,
      factory: factory2,
      nodeId: "n_timers_off",
      timersEnabled: false,
      recoveryIntervalS: null,
    });
    await rt2.start();
    try {
      expect(rt2.timers).toBeNull();
      expect(rt2.timerBackend).toBeNull();
      const target = await rt2.openSession(makeDesc(), { actor });
      const rcpt = await rt2.client.send(target, "try timer", { messageId: "m2", actor });
      await rt2.client.wait(rcpt.input_ref!, { actor, deadlineMs: Date.now() + 3000 });
      expect(toolErrText).toContain("timers are disabled");
    } finally {
      await rt2.aclose();
    }
  });

  it("resumed waiting_continuation child retains Send #1 context on Send #2 (no amnesia!)", async () => {
    const store = await openMemoryStore();
    const hostActor = createTrustedActor("t1", "u1", null);
    let send2SawSecret = false;
    let calls = 0;

    const factory = new RegistryRuntimeFactory();
    factory.register("agent@215", () => ({
      llm: scriptedLlm((req) => {
        calls += 1;
        if (calls === 1) {
          return new LLMResponse({
            rawText: "Working on TOKEN_777",
            toolCalls: [
              {
                id: "tc_t",
                type: "function",
                function: {
                  name: "schedule_wakeup",
                  arguments: JSON.stringify({ delay_seconds: 5, note: "check_back" }),
                },
              },
            ],
            finishReason: "tool_calls",
          });
        }
        if (calls === 2) {
          return new LLMResponse({
            rawText: "",
            toolCalls: [
              {
                id: "tc_p",
                type: "function",
                function: { name: "pass_turn", arguments: '{"reason":"wait"}' },
              },
            ],
            finishReason: "tool_calls",
          });
        }
        send2SawSecret = req.messages.some((m) => String(m.content).includes("TOKEN_777"));
        return new LLMResponse({
          rawText: send2SawSecret ? "REMEMBERED_TOKEN_777" : "AMNESIA",
          finishReason: "stop",
        });
      }),
      toolRegistry: createDefaultToolRegistry({ preset: "full" }),
    }));

    const rt = new Runtime({
      store,
      factory,
      nodeId: "n_amnesia",
      timerScanIntervalS: 0.05,
      recoveryIntervalS: null,
    });
    await rt.start();
    try {
      const parent = await rt.openSession(makeDesc(), { actor: hostActor });
      const parentActor = createTrustedActor("t1", "u1", parent.session_id);
      const child = await rt.port.createChild(makeDesc("agent@215", { agent_depth: 1 }), {
        parent,
        actor: parentActor,
        callRef: {
          store_id: store.storeId,
          session_id: parent.session_id,
          id: 1,
          seq: 1,
          role: "assistant",
          tool_call_id: "tc_s",
          send_index: 1,
          round_index: 0,
        },
        toolCallId: "tc_s",
        body: "Please remember secret TOKEN_777 and wake up later",
      });
      await rt.wakeTransport.publishWake(child.target.session_id, { reason: "spawn" });

      for (let i = 0; i < 40; i++) {
        const q = await store.db.fetchone(
          `SELECT status FROM ${store.t.follow_up_queue} WHERE session_id=? AND item_id=?`,
          [child.target.session_id, child.startRef.message_id],
        );
        if (q?.status === "waiting_continuation") break;
        await new Promise((r) => setTimeout(r, 25));
      }
      // Still null in getResult while suspended!
      expect(await rt.client.getResult(child.startRef, { actor: parentActor })).toBeNull();

      const timers = await store.listTimers(child.target.session_id);
      await store.transitionTimer(child.target.session_id, timers[0]!.timer_id, {
        fromStatus: "armed",
        toStatus: "armed",
        dueAt: Date.now() - 50,
      });

      const finalRes = await rt.client.wait(child.startRef, {
        actor: parentActor,
        deadlineMs: Date.now() + 4000,
      });
      expect(finalRes.status).toBe("completed");
      expect(send2SawSecret).toBe(true);
      expect(finalRes.final_text).toBe("REMEMBERED_TOKEN_777");
    } finally {
      await rt.aclose();
    }
  });

  it("after_delivery timer defers firing until armed turn delivers, and auto_close defers closing until after_delivery timer completes", async () => {
    const store = await openMemoryStore();
    const hostActor = createTrustedActor("t1", "u1", null);
    let releaseRound2!: () => void;
    const round2Gate = new Promise<void>((r) => {
      releaseRound2 = r;
    });
    let armedReady!: () => void;
    const armedSignal = new Promise<void>((r) => {
      armedReady = r;
    });
    let calls = 0;
    const factory = new RegistryRuntimeFactory();
    factory.register("agent@215", () => ({
      llm: scriptedLlm(async () => {
        calls += 1;
        if (calls === 1) {
          return new LLMResponse({
            rawText: "",
            toolCalls: [
              {
                id: "tc_ad",
                type: "function",
                function: {
                  name: "schedule_wakeup",
                  arguments: JSON.stringify({ delay_seconds: 5, after_delivery: true, note: "post_check" }),
                },
              },
            ],
            finishReason: "tool_calls",
          });
        }
        if (calls === 2) {
          armedReady();
          await round2Gate;
          return new LLMResponse({ rawText: "delivered first!", finishReason: "stop" });
        }
        return new LLMResponse({ rawText: "post check done", finishReason: "stop" });
      }),
      toolRegistry: createDefaultToolRegistry({ preset: "full" }),
    }));

    const rt = new Runtime({
      store,
      factory,
      nodeId: "n_after_delivery",
      timersEnabled: true,
      timerScanIntervalS: 60, // manual scanOnce control
      recoveryIntervalS: null,
    });
    await rt.start();
    try {
      const parent = await rt.openSession(makeDesc(), { actor: hostActor });
      const parentActor = createTrustedActor("t1", "u1", parent.session_id);
      const child = await rt.port.createChild(makeDesc("agent@215", { agent_depth: 1, auto_close: true }), {
        parent,
        actor: parentActor,
        callRef: {
          store_id: store.storeId,
          session_id: parent.session_id,
          id: 1,
          seq: 1,
          role: "assistant",
          tool_call_id: "tc_ad_spawn",
          send_index: 1,
          round_index: 0,
        },
        toolCallId: "tc_ad_spawn",
        body: "deploy and verify",
      });
      await rt.wakeTransport.publishWake(child.target.session_id, { reason: "spawn" });
      await armedSignal;

      // Force timer due while Send #1 is STILL RUNNING
      const timers = await store.listTimers(child.target.session_id);
      expect(timers[0]?.after_delivery).toBe(true);
      await store.transitionTimer(child.target.session_id, timers[0]!.timer_id, {
        fromStatus: "armed",
        toStatus: "armed",
        dueAt: Date.now() - 100,
      });
      await rt.timers!.scanOnce();
      // Timer must be postponed (still armed, NOT fired into follow_up_queue before delivery!)
      const tAfterScan = await store.getTimer(child.target.session_id, timers[0]!.timer_id);
      expect(tAfterScan?.status).toBe("armed");

      // Now finish Send #1 -> delivers to parent AND stays open because after_delivery timer is armed!
      releaseRound2();
      const firstRes = await rt.client.wait(child.startRef, {
        actor: parentActor,
        deadlineMs: Date.now() + 3000,
      });
      expect(firstRes.status).toBe("completed");
      expect(firstRes.final_text).toBe("delivered first!");
      const childRowAfterDelivery = await store.getSession(child.target.session_id);
      expect(childRowAfterDelivery?.lifecycle).toBe("open");
      expect((await store.getTimer(child.target.session_id, timers[0]!.timer_id))?.status).toBe("armed");
    } finally {
      await rt.aclose();
    }
  });

  it("lease heartbeat keeps renewing when recoveryIntervalS=null, and lost lease aborts active turn with SessionLeaseLost", async () => {
    const store = await openMemoryStore();
    const actor = createTrustedActor("t1", "u1", null);
    let sawSignalAbortedWithLeaseLost = false;
    let leaseRenewedMidTurn = false;
    let inTool!: () => void;
    const inToolReady = new Promise<void>((r) => {
      inTool = r;
    });
    let releaseTool!: () => void;
    const toolGate = new Promise<void>((r) => {
      releaseTool = r;
    });

    const reg = new ToolRegistry();
    reg.register({ name: "slow_work", description: "slow" }, async () => {
      inTool();
      await toolGate;
      return "done";
    });
    const factory = new RegistryRuntimeFactory();
    factory.register("agent@215", () => ({
      llm: scriptedLlm((_req, c) => {
        if (c === 1) {
          return new LLMResponse({
            rawText: "",
            toolCalls: [{ id: "tc_sw", type: "function", function: { name: "slow_work", arguments: "{}" } }],
            finishReason: "tool_calls",
          });
        }
        return new LLMResponse({ rawText: "done", finishReason: "stop" });
      }),
      toolRegistry: reg,
    }));

    const rt = new Runtime({
      store,
      factory,
      nodeId: "n_lease",
      sessionLeaseTtlS: 0.24,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    await rt.start();
    try {
      const target = await rt.openSession(makeDesc(), { actor });
      const rcpt = await rt.client.send(target, "work", { messageId: "m_lease", actor });
      await inToolReady;
      const before = await store.getSession(target.session_id);
      await new Promise((r) => setTimeout(r, 180));
      const after = await store.getSession(target.session_id);
      leaseRenewedMidTurn = Number(after?.owner_lease_until_ms) > Number(before?.owner_lease_until_ms);
      expect(leaseRenewedMidTurn).toBe(true);

      // Simulate lease stolen by another worker (bump owner_epoch in DB) -> renewActiveLeases MUST abort controller!
      await store.db.execute(`UPDATE ${store.t.sessions} SET owner_epoch=owner_epoch+1 WHERE session_id=?`, [
        target.session_id,
      ]);
      await rt.worker.renewActiveLeases();
      releaseTool();
      await new Promise((r) => setTimeout(r, 100));
      // Original turn aborted silently with SessionLeaseLost without overwriting stolen session
      expect(rt.worker.activeCount).toBe(0);
      sawSignalAbortedWithLeaseLost =
        (await store.getSession(target.session_id))?.execution_state === "running";
      expect(sawSignalAbortedWithLeaseLost).toBe(true);
      expect(rcpt.message_id).toBe("m_lease");
    } finally {
      await rt.aclose();
    }
  });

  it("mid-turn crash reclaimRunning heals dangling tool_calls and settles as interrupted without UNIQUE(session_id, seq) crash", async () => {
    const store = await openMemoryStore();
    const actor = createTrustedActor("t1", "u1", null);
    const factory = new RegistryRuntimeFactory();
    factory.register("agent@215", () => ({
      llm: scriptedLlm(() => new LLMResponse({ rawText: "turn2 ok", finishReason: "stop" })),
    }));
    const rt = new Runtime({
      store,
      factory,
      nodeId: "n_reclaim",
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    await rt.start();
    try {
      const target = await rt.openSession(makeDesc(), { actor });
      // Worker 1 claims turn 1, writes intermediate assistant(tool_calls) at seq=2, then crashes (expired lease)
      const b1 = await rt.port.acceptAndClaim(target, "turn 1", {
        messageId: "m_c1",
        actor,
        nodeId: "dead_node",
        bootId: "dead_boot",
        ttlS: 0.05,
      });
      await store.appendMessage(target.session_id, {
        seq: 2,
        role: "assistant",
        content: "running tool",
        toolCalls: [{ id: "tc_crashed", type: "function", function: { name: "bash", arguments: "{}" } }],
        sendIndex: 1,
      });
      await store.db.execute(`UPDATE ${store.t.sessions} SET owner_lease_until_ms=1 WHERE session_id=?`, [
        target.session_id,
      ]);

      // Worker 2 runs periodicTick -> reclaims & heals dangling tc_crashed without colliding on seq=2
      await rt.worker.periodicTick();
      const res1 = await rt.client.wait(b1.receipt.input_ref!, { actor, deadlineMs: Date.now() + 3000 });
      expect(res1.status).toBe("interrupted");
      expect(res1.error_code).toBe("lease_expired_mid_turn");

      // Turn 2 succeeds cleanly at seq=4!
      const r2 = await rt.client.send(target, "turn 2", { messageId: "m_c2", actor });
      const res2 = await rt.client.wait(r2.input_ref!, { actor, deadlineMs: Date.now() + 3000 });
      expect(res2.status).toBe("completed");
      expect(res2.final_text).toBe("turn2 ok");
    } finally {
      await rt.aclose();
    }
  });

  it("subagent spawn_agent enforces parent tool ceiling when tools omitted, applies specialist definition overrides, and supports child->parent message_agent", async () => {
    const store = await openMemoryStore();
    const hostActor = createTrustedActor("t1", "u1", null);
    let l2ToolsSeen: string[] = [];
    let specialistSysPrompt = "";
    let specialistModel = "";
    let parentReplied = false;
    let l1Spawned = false;
    let specSpawned = false;

    const baseReg = new ToolRegistry();
    baseReg.register({ name: "bash", description: "dangerous bash" }, () => "bash_ran");
    baseReg.register({ name: "read_file", description: "safe read" }, () => "ok");

    const factory = new RegistryRuntimeFactory();
    const rt = new Runtime({
      store,
      factory,
      nodeId: "n_sub",
      recoveryIntervalS: null,
      timersEnabled: false,
      definitionLookup: async (req) => {
        if (req.definition === "reviewer") {
          return new ResolvedAgentDefinition({
            systemPrompt: "SPECIALIST_ROLE",
            systemPromptPrefix: "SPEC_PREFIX",
            maxRounds: 4,
            model: "custom-reviewer-model",
            tools: ["read_file"],
          });
        }
        throw new Error("unknown def");
      },
    });
    const spawnTool = createSpawnAgentTool({ runtime: rt, allowConfigOverride: true });
    const msgTool = createMessageAgentTool({ runtime: rt });
    baseReg.register(spawnTool.definition, spawnTool.handler);
    baseReg.register(msgTool.definition, msgTool.handler);

    factory.register("agent@215", (desc) => {
      const roleTag = String(desc.config.role_tag ?? "");
      return {
        llm: scriptedLlm((req, c) => {
          if (roleTag === "l1_restricted") {
            if (c === 1 && !l1Spawned) {
              l1Spawned = true;
              // Restricted L1 omits `tools` trying to escalate privileges to bash!
              return new LLMResponse({
                rawText: "",
                toolCalls: [
                  {
                    id: "tc_esc",
                    type: "function",
                    function: {
                      name: "spawn_agent",
                      arguments: JSON.stringify({ task: "child work", config: { role_tag: "l2_check" } }),
                    },
                  },
                ],
                finishReason: "tool_calls",
              });
            }
            return new LLMResponse({ rawText: "l1 done", finishReason: "stop" });
          }
          if (roleTag === "l2_check") {
            l2ToolsSeen = (req.tools ?? []).map((t) => t.function.name);
            return new LLMResponse({ rawText: "l2 ok", finishReason: "stop" });
          }
          if (desc.config.specialist_definition === "reviewer") {
            specialistSysPrompt = req.systemPrompt ?? "";
            specialistModel = req.model ?? "";
            return new LLMResponse({ rawText: "reviewed", finishReason: "stop" });
          }
          if (roleTag === "child_asker") {
            const gotReply = req.messages.some((m) => String(m.content).includes("Port 8080"));
            if (gotReply) {
              return new LLMResponse({ rawText: "USED_8080", finishReason: "stop" });
            }
            if (c === 1) {
              return new LLMResponse({
                rawText: "",
                toolCalls: [
                  {
                    id: "tc_ask",
                    type: "function",
                    function: {
                      name: "message_agent",
                      arguments: JSON.stringify({ target_session_id: "parent", message: "Which port?" }),
                    },
                  },
                ],
                finishReason: "tool_calls",
              });
            }
            return new LLMResponse({
              rawText: "",
              toolCalls: [
                {
                  id: "tc_wp",
                  type: "function",
                  function: { name: "pass_turn", arguments: '{"reason":"wait"}' },
                },
              ],
              finishReason: "tool_calls",
            });
          }
          if (roleTag === "root_spawner") {
            if (c === 1 && !specSpawned) {
              specSpawned = true;
              return new LLMResponse({
                rawText: "",
                toolCalls: [
                  {
                    id: "tc_spec",
                    type: "function",
                    function: {
                      name: "spawn_agent",
                      arguments: JSON.stringify({ definition: "reviewer", task: "audit" }),
                    },
                  },
                ],
                finishReason: "tool_calls",
              });
            }
            return new LLMResponse({ rawText: "spawned reviewer", finishReason: "stop" });
          }
          // Parent answering child_asker (once)
          const askMsg = req.messages.find((m) => String(m.content).includes("Which port?"));
          if (askMsg && c === 1 && !parentReplied) {
            const match = /from=([^\]]+)/.exec(String(askMsg.content));
            if (match?.[1]) {
              parentReplied = true;
              return new LLMResponse({
                rawText: "",
                toolCalls: [
                  {
                    id: "tc_reply_c",
                    type: "function",
                    function: {
                      name: "message_agent",
                      arguments: JSON.stringify({ target_session_id: match[1], message: "Port 8080" }),
                    },
                  },
                ],
                finishReason: "tool_calls",
              });
            }
          }
          return new LLMResponse({ rawText: "parent ok", finishReason: "stop" });
        }),
        toolRegistry: baseReg,
      };
    });

    await rt.start();
    try {
      // 1. Restricted L1 (tools=["read_file","spawn_agent"], max_agent_depth=2) spawns L2 without `tools`:
      //    L2 must NOT receive "bash"!
      const l1 = await rt.openSession(
        makeDesc("agent@215", {
          role_tag: "l1_restricted",
          tools: ["read_file", "spawn_agent"],
          max_agent_depth: 2,
        }),
        { actor: hostActor },
      );
      const r1 = await rt.client.send(l1, "spawn child", { messageId: "m_esc", actor: hostActor });
      await rt.client.wait(r1.input_ref!, { actor: hostActor, deadlineMs: Date.now() + 4000 });
      for (let i = 0; i < 40 && l2ToolsSeen.length === 0; i++) {
        await new Promise((r) => setTimeout(r, 25));
      }
      expect(l2ToolsSeen).toContain("read_file");
      expect(l2ToolsSeen).not.toContain("bash");

      // 2. Specialist definition applies system_prompt_prefix + system_prompt + model
      const rootSpec = await rt.openSession(
        makeDesc("agent@215", { role_tag: "root_spawner", max_agent_depth: 2 }),
        { actor: hostActor },
      );
      const rSpec = await rt.client.send(rootSpec, "launch reviewer", {
        messageId: "m_spec",
        actor: hostActor,
      });
      await rt.client.wait(rSpec.input_ref!, { actor: hostActor, deadlineMs: Date.now() + 4000 });
      for (let i = 0; i < 40 && !specialistSysPrompt; i++) {
        await new Promise((r) => setTimeout(r, 25));
      }
      expect(specialistSysPrompt).toBe("SPEC_PREFIX\n\nSPECIALIST_ROLE");
      expect(specialistModel).toBe("custom-reviewer-model");

      // 3. Design 291: Child -> "parent" message_agent is non-blocking; auto_close=true child closes
      //    after send #1 with rewake_quota=1, parent replies to reopen (1->0) for send #2 ("USED_8080"),
      //    then child closes permanently (rewake_quota=0)!
      const parent = await rt.openSession(makeDesc("agent@215", { max_agent_depth: 2 }), {
        actor: hostActor,
      });
      const parentActor = createTrustedActor("t1", "u1", parent.session_id);
      const asker = await rt.port.createChild(
        makeDesc("agent@215", { role_tag: "child_asker", agent_depth: 1, auto_close: true }),
        {
          parent,
          actor: parentActor,
          callRef: {
            store_id: store.storeId,
            session_id: parent.session_id,
            id: 1,
            seq: 1,
            role: "assistant",
            tool_call_id: "tc_ask_c",
            send_index: 1,
            round_index: 0,
          },
          toolCallId: "tc_ask_c",
          body: "ask parent",
        },
      );
      await rt.wakeTransport.publishWake(asker.target.session_id, { reason: "spawn" });
      const askerRes = await rt.client.wait(asker.startRef, {
        actor: parentActor,
        deadlineMs: Date.now() + 5000,
      });
      expect(askerRes.status).toBe("completed");
      // Wait for parent to reply, reopen child (rewake_quota 1 -> 0), run send #2 ("USED_8080"), and re-close!
      const deadline2 = Date.now() + 5000;
      let finalChildRow = await store.getSession(asker.target.session_id);
      while (
        Date.now() < deadline2 &&
        !(Number(finalChildRow?.send_index) === 2 && String(finalChildRow?.lifecycle) === "closed")
      ) {
        await new Promise((r) => setTimeout(r, 25));
        finalChildRow = await store.getSession(asker.target.session_id);
      }
      expect(Number(finalChildRow?.send_index)).toBe(2);
      expect(String(finalChildRow?.lifecycle)).toBe("closed");
      const childMsgs = await store.listMessages(asker.target.session_id, { limit: 20 });
      expect(childMsgs.items.some((m) => m.role === "assistant" && m.content === "USED_8080")).toBe(true);
    } finally {
      await rt.aclose();
    }
  });

  it("ManagedTool writes 'unknown' on uncertain execute() timeout so retry calls recover() instead of permanent failure", async () => {
    const store = await openMemoryStore();
    const port = new RuntimeInputStore(store);
    const actor = createTrustedActor("t1", "u1", null);
    try {
      const target = await port.createSession(makeDesc(), { actor });
      const { batch } = await port.acceptAndClaim(target, "charge", {
        messageId: "m_me",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      let execCalls = 0;
      let recoverCalls = 0;
      const committedRemote = new Map<string, string>();
      const adapter = new FunctionManagedTool({
        contract: { key: "pay.charge", implementationHash: "a".repeat(64) },
        prepare: async () => ({ reference: { order_id: "ord_99" } }),
        execute: async (_ctx, ref) => {
          execCalls += 1;
          committedRemote.set(String(ref.order_id), "receipt_99");
          throw new Error("ETIMEDOUT after remote commit");
        },
        recover: async (_ctx, ref) => {
          recoverCalls += 1;
          const rec = committedRemote.get(String(ref.order_id));
          return rec ? { display: `recovered ${rec}`, reference: ref } : null;
        },
      });
      const callRef = {
        store_id: store.storeId,
        session_id: target.session_id,
        seq: 1,
        role: "assistant",
        tool_call_id: "tc_pay",
        send_index: 1,
      };

      await expect(
        executeManagedEffect({
          store,
          sessionId: target.session_id,
          sendIndex: 1,
          ownerEpoch: batch!.ownerEpoch,
          callRef,
          toolCallId: "tc_pay",
          adapter,
          args: {},
        }),
      ).rejects.toThrow("ETIMEDOUT");

      // Retry MUST call recover() and NOT call execute() a second time!
      const recovered = await executeManagedEffect({
        store,
        sessionId: target.session_id,
        sendIndex: 1,
        ownerEpoch: batch!.ownerEpoch,
        callRef,
        toolCallId: "tc_pay",
        adapter,
        args: {},
      });
      expect(recovered.display).toBe("recovered receipt_99");
      expect(execCalls).toBe(1);
      expect(recoverCalls).toBe(1);
    } finally {
      await store.close();
    }
  });

  it("Design 277 recoverCoalescedSubEvts handles 260 passive rows + future vs due rows, and unsubscribe on Child A preserves Child B events", async () => {
    const store = await openMemoryStore();
    const actor = createTrustedActor("t1", "u1", null);
    const factory = new RegistryRuntimeFactory();
    const rt = new Runtime({
      store,
      factory,
      nodeId: "n_d277",
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    try {
      const sPassive = await rt.openSession(makeDesc(), { actor });
      const sFuture = await rt.openSession(makeDesc(), { actor });
      const sDue = await rt.openSession(makeDesc(), { actor });

      // Insert 260 passive sub_evt rows (no coalesce_due_ms)
      for (let i = 0; i < 260; i++) {
        await rt.port.accept(sPassive, `passive ${i}`, {
          messageId: `sub_evt:${String(i).padStart(48, "0")}`,
          actor,
          kind: "system_notice",
          wake: false,
          public: false,
          meta: { sub_evt: { event_type: "completed" } },
        });
      }
      await rt.port.accept(sFuture, "future", {
        messageId: `sub_evt:${"f".repeat(48)}`,
        actor,
        kind: "system_notice",
        wake: false,
        public: false,
        meta: { coalesce_due_ms: Date.now() + 60_000 },
      });
      await rt.port.accept(sDue, "due", {
        messageId: `sub_evt:${"d".repeat(48)}`,
        actor,
        kind: "system_notice",
        wake: false,
        public: false,
        meta: { coalesce_due_ms: Date.now() - 2_000 },
      });

      const promoted = await rt.worker.recoverCoalescedSubEvts();
      expect(promoted).toBe(1);
      expect((await store.getSession(sDue.session_id))?.wake_pending_count).toBe(1);
      expect((await store.getSession(sFuture.session_id))?.wake_pending_count).toBe(0);

      // Unsubscribe Child A must NOT void pending sub_evt rows from Child B
      const root = await rt.openSession(makeDesc(), { actor });
      const rootActor = createTrustedActor("t1", "u1", root.session_id);
      const childA = await rt.port.createChild(makeDesc("agent@215", { agent_depth: 1 }), {
        parent: root,
        actor: rootActor,
        callRef: {
          store_id: store.storeId,
          session_id: root.session_id,
          id: 1,
          seq: 1,
          role: "assistant",
          tool_call_id: "tc_a",
          send_index: 1,
          round_index: 0,
        },
        toolCallId: "tc_a",
        body: "a",
      });
      const childB = await rt.port.createChild(makeDesc("agent@215", { agent_depth: 1 }), {
        parent: root,
        actor: rootActor,
        callRef: {
          store_id: store.storeId,
          session_id: root.session_id,
          id: 2,
          seq: 2,
          role: "assistant",
          tool_call_id: "tc_b",
          send_index: 1,
          round_index: 0,
        },
        toolCallId: "tc_b",
        body: "b",
      });
      await rt.port.accept(root, "from A", {
        messageId: `sub_evt:${"1".repeat(48)}`,
        actor,
        kind: "system_notice",
        wake: false,
        public: false,
        meta: { sub_evt: { source_session_id: childA.target.session_id, sub_ids: ["sub_a"] } },
      });
      await rt.port.accept(root, "from B", {
        messageId: `sub_evt:${"2".repeat(48)}`,
        actor,
        kind: "system_notice",
        wake: false,
        public: false,
        meta: { sub_evt: { source_session_id: childB.target.session_id, sub_ids: ["sub_b"] } },
      });

      await rt.port.updateSubtreeSubscriptions(createTargetRef(store.storeId, childA.target.session_id), {
        actor: rootActor,
        subscriberSid: root.session_id,
        removeSubIds: "*",
      });
      const rows = await store.db.fetchall(
        `SELECT item_id,status FROM ${store.t.follow_up_queue} WHERE session_id=? AND item_id LIKE 'sub_evt:%' ORDER BY item_id ASC`,
        [root.session_id],
      );
      expect(rows.find((r) => String(r.item_id).endsWith("1".repeat(8)))?.status).toBe("void");
      expect(rows.find((r) => String(r.item_id).endsWith("2".repeat(8)))?.status).toBe("pending");
    } finally {
      await rt.aclose();
    }
  });
});
