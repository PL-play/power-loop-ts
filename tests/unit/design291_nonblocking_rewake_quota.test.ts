import { describe, expect, it } from "vitest";
import { inspectStoreInstance } from "../../src/cli.js";
import {
  createMessageAgentTool,
  createSpawnAgentTool,
  createTrustedActor,
  ensureTaskSchema,
  type LLMRequest,
  LLMResponse,
  type LLMService,
  type LLMStreamChunk,
  parseSubscribeInput,
  RegistryRuntimeFactory,
  Runtime,
  RuntimeInputStore,
  SessionStore,
  SqliteDatabase,
  ToolRegistry,
  validateRuntimeDescriptor,
} from "../../src/index.js";
import { closeIfIdle } from "../../src/store/closing.js";
import { NOTICE_UNCLOSED_AUTO_CLOSED, NOTICE_UNCLOSED_OPEN } from "../../src/store/runtime_input_store.js";

function makeDesc(definitionRef = "d291.agent@215", config: Record<string, unknown> = {}) {
  return validateRuntimeDescriptor({
    schema_version: 2,
    kind: "agent",
    definition_ref: definitionRef,
    model_profile_ref: null,
    tool_profile_ref: "d291.tools@215",
    hook_profile_ref: "d291.hooks@215",
    resource_profile_ref: "d291.resources@215",
    config,
    host_context: { tenant_id: "t1" },
  });
}

function fixedLlm(fn: (req: LLMRequest) => Promise<LLMResponse> | LLMResponse): LLMService {
  return {
    async complete(req: LLMRequest): Promise<LLMResponse> {
      return fn(req);
    },
    async *stream(): AsyncIterable<LLMStreamChunk> {},
    async close(): Promise<void> {},
  };
}

async function openMemoryStore(): Promise<SessionStore> {
  const db = SqliteDatabase.connect(":memory:");
  const { storeId } = await ensureTaskSchema(db, "pl_", { create: true });
  return new SessionStore(db, { storeId, tablePrefix: "pl_" });
}

async function stampOutbound(store: SessionStore, sid: string, msgSeq: number, msgId: string): Promise<void> {
  const row = await store.getSession(sid);
  const route = JSON.parse(String(row?.result_route_json ?? "{}")) as Record<string, unknown>;
  route.last_outbound_msg_seq = msgSeq;
  route.last_outbound_msg_id = msgId;
  await store.db.execute(`UPDATE ${store.t.sessions} SET result_route_json=? WHERE session_id=?`, [
    JSON.stringify(route),
    sid,
  ]);
}

describe("Design 291: non-blocking message_agent & unified auto_close rewake quota (TS)", () => {
  it("Scenarios 1-5: persistent unclosed notice, auto_close=true 0 quota, 1->0 reopen, multi-round relay, and parent ignore", async () => {
    const store = await openMemoryStore();
    const port = new RuntimeInputStore(store);
    const hostActor = createTrustedActor("t1", "u1", null);
    try {
      const parent = await port.createSession(makeDesc("d291@215", { max_agent_depth: 2 }), {
        actor: hostActor,
      });
      const parentActor = createTrustedActor("t1", "u1", parent.session_id);
      const makeCall = (tc: string, seq: number) => ({
        store_id: store.storeId,
        session_id: parent.session_id,
        id: seq,
        seq,
        role: "assistant",
        tool_call_id: tc,
        send_index: 1,
        round_index: 0,
      });

      // Scenario 1: auto_close=false child with unclosed outbound message
      const pChild = await port.createChild(makeDesc("d291@215", { agent_depth: 1 }), {
        parent,
        actor: parentActor,
        callRef: makeCall("tc_p1", 1),
        toolCallId: "tc_p1",
        body: "go",
      });
      const bp = await port.claim(pChild.target, { nodeId: "n1", bootId: "b1", ttlS: 30 });
      await stampOutbound(store, pChild.target.session_id, bp!.messageSeq, "ma_p1");
      const finP = await port.final(bp!, { status: "completed", finalText: "p-done", deliverToParent: true });
      expect(finP.autoClosed).toBe(false);
      expect(finP.unclosedMessageAgent).toBe(true);
      expect(finP.rewakeRemaining).toBe("unlimited");
      const qP = await store.db.fetchone(
        `SELECT content_json FROM ${store.t.follow_up_queue} WHERE session_id=? ORDER BY id DESC LIMIT 1`,
        [parent.session_id],
      );
      const payP = JSON.parse(String(qP!.content_json)) as Record<string, unknown>;
      expect(payP.unclosed_message_agent).toBe(true);
      expect(payP.rewake_remaining).toBe("unlimited");
      expect(payP.notice).toBe(NOTICE_UNCLOSED_OPEN);

      // Scenario 5: normal auto_close=true child with NO message_agent -> 0 quota, no unclosed key
      const ac0 = await port.createChild(makeDesc("d291@215", { agent_depth: 1, auto_close: true }), {
        parent,
        actor: parentActor,
        callRef: makeCall("tc_ac0", 2),
        toolCallId: "tc_ac0",
        body: "go",
      });
      const b0 = await port.claim(ac0.target, { nodeId: "n1", bootId: "b1", ttlS: 30 });
      const fin0 = await port.final(b0!, {
        status: "completed",
        finalText: "ac0-done",
        deliverToParent: true,
      });
      expect(fin0.autoClosed).toBe(true);
      expect(fin0.unclosedMessageAgent).toBe(false);
      expect(fin0.rewakeRemaining).toBeNull();
      const q0 = await store.db.fetchone(
        `SELECT content_json FROM ${store.t.follow_up_queue} WHERE session_id=? ORDER BY id DESC LIMIT 1`,
        [parent.session_id],
      );
      expect("unclosed_message_agent" in JSON.parse(String(q0!.content_json))).toBe(false);
      await expect(
        port.accept(ac0.target, "late", { messageId: "ma_late", actor: parentActor }),
      ).rejects.toMatchObject({ code: "session_closed" });

      // Scenarios 3 & 4: multi-round relay (send #1 unclosed -> quota 1 -> reopen send #2 unclosed ->
      // refreshed quota 1 -> reopen send #3 clean -> quota 0 -> session_closed) + CLI inspect!
      const relay = await port.createChild(makeDesc("d291@215", { agent_depth: 1, auto_close: true }), {
        parent,
        actor: parentActor,
        callRef: makeCall("tc_relay", 3),
        toolCallId: "tc_relay",
        body: "relay start",
      });
      // Send #1
      const br1 = await port.claim(relay.target, { nodeId: "n1", bootId: "b1", ttlS: 30 });
      await stampOutbound(store, relay.target.session_id, br1!.messageSeq, "ma_r1");
      const fr1 = await port.final(br1!, { status: "completed", finalText: "r1", deliverToParent: true });
      expect(fr1.autoClosed).toBe(true);
      expect(fr1.unclosedMessageAgent).toBe(true);
      expect(fr1.rewakeRemaining).toBe(1);
      const qR1 = await store.db.fetchone(
        `SELECT content_json FROM ${store.t.follow_up_queue} WHERE session_id=? ORDER BY id DESC LIMIT 1`,
        [parent.session_id],
      );
      expect((JSON.parse(String(qR1!.content_json)) as Record<string, unknown>).notice).toBe(
        NOTICE_UNCLOSED_AUTO_CLOSED,
      );
      // CLI observability exposes rewake_remaining=1!
      const cliDetail = (await inspectStoreInstance(store, {
        sessionId: relay.target.session_id,
      })) as { session: { rewake_remaining: number | null } };
      expect(cliDetail.session.rewake_remaining).toBe(1);

      // Send #2: reopen (1 -> 0) and send ANOTHER unclosed message -> refreshes quota back to 1!
      await port.accept(relay.target, "reply 1", { messageId: "ma_rep1", actor: parentActor });
      const br2 = await port.claim(relay.target, { nodeId: "n1", bootId: "b1", ttlS: 30 });
      await stampOutbound(store, relay.target.session_id, br2!.messageSeq + 1, "ma_r2");
      const fr2 = await port.final(br2!, { status: "completed", finalText: "r2", deliverToParent: true });
      expect(fr2.autoClosed).toBe(true);
      expect(fr2.unclosedMessageAgent).toBe(true);
      expect(fr2.rewakeRemaining).toBe(1);

      // Send #3: reopen (1 -> 0) and finish cleanly -> permanently closed (quota=0)
      await port.accept(relay.target, "reply 2", { messageId: "ma_rep2", actor: parentActor });
      const br3 = await port.claim(relay.target, { nodeId: "n1", bootId: "b1", ttlS: 30 });
      const fr3 = await port.final(br3!, { status: "completed", finalText: "r3", deliverToParent: true });
      expect(fr3.autoClosed).toBe(true);
      expect(fr3.unclosedMessageAgent).toBe(false);
      await expect(
        port.accept(relay.target, "reply 3", { messageId: "ma_rep3", actor: parentActor }),
      ).rejects.toMatchObject({ code: "session_closed" });
    } finally {
      await store.close();
    }
  });

  it("Scenarios 6 & 8: queued reply, fused acceptAndClaim, idempotency after re-close, concurrent double-message, and wake=false", async () => {
    const store = await openMemoryStore();
    const port = new RuntimeInputStore(store);
    const hostActor = createTrustedActor("t1", "u1", null);
    try {
      const parent = await port.createSession(makeDesc("d291@215", { max_agent_depth: 2 }), {
        actor: hostActor,
      });
      const parentActor = createTrustedActor("t1", "u1", parent.session_id);
      const makeRevivable = async (tc: string, seq: number) => {
        const ch = await port.createChild(makeDesc("d291@215", { agent_depth: 1, auto_close: true }), {
          parent,
          actor: parentActor,
          callRef: {
            store_id: store.storeId,
            session_id: parent.session_id,
            id: seq,
            seq,
            role: "assistant",
            tool_call_id: tc,
            send_index: 1,
            round_index: 0,
          },
          toolCallId: tc,
          body: "work",
        });
        const b = await port.claim(ch.target, { nodeId: "n1", bootId: "b1", ttlS: 30 });
        await stampOutbound(store, ch.target.session_id, b!.messageSeq, `ma_out_${tc}`);
        const fin = await port.final(b!, { status: "completed", finalText: "d1", deliverToParent: true });
        expect(fin.autoClosed).toBe(true);
        expect(fin.rewakeRemaining).toBe(1);
        return ch.target;
      };

      // Scenario 6b: fused acceptAndClaim records absorbedParentMsgSeq and closes unclosed_message_agent
      const cFused = await port.createChild(makeDesc("d291@215", { agent_depth: 1 }), {
        parent,
        actor: parentActor,
        callRef: {
          store_id: store.storeId,
          session_id: parent.session_id,
          id: 1,
          seq: 1,
          role: "assistant",
          tool_call_id: "tc_f",
          send_index: 1,
          round_index: 0,
        },
        toolCallId: "tc_f",
        body: "work",
      });
      const bf1 = await port.claim(cFused.target, { nodeId: "n1", bootId: "b1", ttlS: 30 });
      await stampOutbound(store, cFused.target.session_id, bf1!.messageSeq, "ma_out_f");
      await store.createTimer(cFused.target.session_id, Date.now() + 60_000, { note: "hold" });
      await store.db.execute(`UPDATE ${store.t.sessions} SET result_route_json=? WHERE session_id=?`, [
        JSON.stringify({
          ...JSON.parse(String((await store.getSession(cFused.target.session_id))!.result_route_json)),
          has_async_waits: true,
          has_timers: true,
        }),
        cFused.target.session_id,
      ]);
      const fw = await port.final(bf1!, { status: "completed", finalText: "", turnPassed: true });
      expect(fw.awaitingContinuation).toBe(true);
      const { batch: bFused } = await port.acceptAndClaim(cFused.target, "fused reply", {
        messageId: "ma_fused_rep",
        actor: parentActor,
        nodeId: "n1",
        bootId: "b1",
        kind: "user",
      });
      expect(bFused).not.toBeNull();
      expect(bFused!.absorbedParentMsgSeq).not.toBeNull();
      await store.db.transaction(async (tx) => {
        await store.cancelSessionTimersTx(tx, [cFused.target.session_id], { keepAfterDelivery: false });
      });
      const ff = await port.final(bFused!, { status: "completed", finalText: "done" });
      expect(ff.unclosedMessageAgent).toBe(false);

      // Scenario 8a: wake=false rejected without burning quota; idempotent retry succeeds after re-close!
      const c1 = await makeRevivable("tc_8a", 2);
      await expect(
        port.accept(c1, "silent", { messageId: "ma_w0", actor: parentActor, wake: false }),
      ).rejects.toMatchObject({ code: "session_closed" });
      const rOpen = await port.accept(c1, "wake now", { messageId: "ma_retry", actor: parentActor });
      expect(rOpen.newly_accepted).toBe(true);
      const b2 = await port.claim(c1, { nodeId: "n1", bootId: "b1", ttlS: 30 });
      await port.final(b2!, { status: "completed", finalText: "d2", deliverToParent: true });
      const rDup = await port.accept(c1, "wake now", { messageId: "ma_retry", actor: parentActor });
      expect(rDup.newly_accepted).toBe(false);
      expect(rDup.input_ref).toEqual(rOpen.input_ref);

      // Scenario 8b: concurrent double message to closed(quota=1)
      const c2 = await makeRevivable("tc_8b", 3);
      const [ra, rb] = await Promise.all([
        port.accept(c2, "A", { messageId: "ma_conc_a", actor: parentActor }),
        port.accept(c2, "B", { messageId: "ma_conc_b", actor: parentActor }),
      ]);
      expect(ra.newly_accepted).toBe(true);
      expect(rb.newly_accepted).toBe(true);
      const rowC2 = await store.getSession(c2.session_id);
      expect(String(rowC2?.lifecycle)).toBe("open");
      expect(Number(rowC2?.pending_count)).toBe(2);
      expect("rewake_quota" in JSON.parse(String(rowC2!.result_route_json))).toBe(false);
    } finally {
      await store.close();
    }
  });

  it("Scenario 9: Design 290 subscribe/unsubscribe on closed(quota=1) + close/cancel/closeIfIdle quota clearing", async () => {
    const store = await openMemoryStore();
    const port = new RuntimeInputStore(store);
    const hostActor = createTrustedActor("t1", "u1", null);
    try {
      const parent = await port.createSession(makeDesc("d291@215", { agent_depth: 0, max_agent_depth: 2 }), {
        actor: hostActor,
      });
      const parentActor = createTrustedActor("t1", "u1", parent.session_id);
      const makeRevivable = async (tc: string, seq: number) => {
        const ch = await port.createChild(makeDesc("d291@215", { agent_depth: 1, auto_close: true }), {
          parent,
          actor: parentActor,
          callRef: {
            store_id: store.storeId,
            session_id: parent.session_id,
            id: seq,
            seq,
            role: "assistant",
            tool_call_id: tc,
            send_index: 1,
            round_index: 0,
          },
          toolCallId: tc,
          body: "work",
        });
        const b = await port.claim(ch.target, { nodeId: "n1", bootId: "b1", ttlS: 30 });
        await stampOutbound(store, ch.target.session_id, b!.messageSeq, `ma_out_${tc}`);
        await port.final(b!, { status: "completed", finalText: "d1", deliverToParent: true });
        return ch.target;
      };

      // Design 290 subscribe(all, future:on) + single-child unsubscribe on closed revivable child
      const cSub = await makeRevivable("tc_9sub", 1);
      const [rule1] = parseSubscribeInput("L1+ on:completed future:on", {
        callerSid: parent.session_id,
        callerIsRoot: true,
        callerDepth: 0,
        targetDepth: null,
        action: "subscribe",
        subSessionIsAll: true,
      });
      const [rule2] = parseSubscribeInput("L1+ on:failed future:on", {
        callerSid: parent.session_id,
        callerIsRoot: true,
        callerDepth: 0,
        targetDepth: null,
        action: "subscribe",
        subSessionIsAll: true,
      });
      const addRes1 = await port.updateSubtreeSubscriptions(null, {
        actor: parentActor,
        subscriberSid: parent.session_id,
        add: [rule1!, rule2!],
      });
      expect(addRes1.updatedSessions).toBeGreaterThanOrEqual(2);
      // Single-child unsubscribe on closed revivable child removes rule2!
      const unsubRes = await port.updateSubtreeSubscriptions(cSub, {
        actor: parentActor,
        subscriberSid: parent.session_id,
        removeSubIds: new Set([rule2!.sub_id]),
      });
      expect(unsubRes.updatedSessions).toBe(1);
      // Direct subscribe to closed child still fails with session_closed!
      await expect(
        port.updateSubtreeSubscriptions(cSub, {
          actor: parentActor,
          subscriberSid: parent.session_id,
          add: [rule1!],
        }),
      ).rejects.toMatchObject({ code: "session_closed" });

      // Reopen child: rule1 active, unsubscribed rule2 MUST NOT resurrect!
      await port.accept(cSub, "reopen", { messageId: "ma_reopen_sub", actor: parentActor });
      const rowSub = await store.getSession(cSub.session_id);
      const descSub = JSON.parse(String(rowSub!.descriptor_json)) as {
        config?: { event_subscriptions?: Array<{ sub_id: string }> };
      };
      const subIds = (descSub.config?.event_subscriptions ?? []).map((s) => s.sub_id);
      expect(subIds).toContain(rule1!.sub_id);
      expect(subIds).not.toContain(rule2!.sub_id);

      // Explicit close(), cancel(self), cancel(subtree), closeIfIdle() all clear rewake_quota
      const cClose = await makeRevivable("tc_9cl", 2);
      await port.close(cClose, { actor: hostActor });
      await expect(
        port.accept(cClose, "x", { messageId: "ma_x1", actor: parentActor }),
      ).rejects.toMatchObject({ code: "session_closed" });

      const cCancelSelf = await makeRevivable("tc_9cs", 3);
      await port.cancel(cCancelSelf, { actor: hostActor, scope: "self" });
      await expect(
        port.accept(cCancelSelf, "x", { messageId: "ma_x2", actor: parentActor }),
      ).rejects.toMatchObject({ code: "session_closed" });

      const cCloseIdle = await makeRevivable("tc_9ci", 4);
      await closeIfIdle(store, [cCloseIdle.session_id]);
      await expect(
        port.accept(cCloseIdle, "x", { messageId: "ma_x3", actor: parentActor }),
      ).rejects.toMatchObject({ code: "session_closed" });

      const cSubCancel = await makeRevivable("tc_9sc", 5);
      await port.cancel(parent, { actor: hostActor, scope: "subtree" });
      await expect(
        port.accept(cSubCancel, "x", { messageId: "ma_x4", actor: parentActor }),
      ).rejects.toMatchObject({ code: "session_closed" });
    } finally {
      await store.close();
    }
  });

  it("Scenario 7 & tool validation: E2E L1->L0 + L2->L1 non-closure, inspect rewake_remaining, target alias & conflict", async () => {
    const store = await openMemoryStore();
    const factory = new RegistryRuntimeFactory();
    const hostActor = createTrustedActor("t1", "u1", null);
    let rt!: Runtime;
    let l1Sid = "";
    let l2Sid = "";
    let inspectRewake: number | undefined;
    let conflictErr: string | null = null;
    let l1ReopenedDone = false;

    factory.register("d291.e2e@215", async (desc) => {
      const reg = new ToolRegistry();
      const sp = createSpawnAgentTool({ runtime: rt, allowConfigOverride: true });
      const ma = createMessageAgentTool({ runtime: rt });
      reg.register(sp.definition, sp.handler);
      reg.register(ma.definition, ma.handler);
      const role = String(desc.config?.role ?? "l0");
      return {
        llm: fixedLlm(async (req) => {
          const msgs = req.messages;
          const userTexts = msgs
            .filter((m) => m.role === "user")
            .map((m) => String(m.content ?? ""))
            .join("\n");
          const toolById = new Map<string, string>();
          for (const m of msgs) {
            if (m.role === "tool" && m.tool_call_id) {
              toolById.set(m.tool_call_id, String(m.content ?? ""));
            }
          }

          if (role === "l0") {
            if (userTexts.includes("L1_REOPENED_OK")) {
              l1ReopenedDone = true;
              return new LLMResponse({ rawText: "L0_ALL_DONE", finishReason: "stop" });
            }
            if (userTexts.includes("L1_DONE_AFTER_L2")) {
              if (!toolById.has("l0_insp") && inspectRewake === undefined) {
                return new LLMResponse({
                  rawText: "",
                  finishReason: "tool_calls",
                  toolCalls: [
                    {
                      id: "l0_insp",
                      type: "function",
                      function: {
                        name: "message_agent",
                        arguments: JSON.stringify({ action: "inspect", target_session_id: l1Sid }),
                      },
                    },
                    {
                      id: "l0_conf",
                      type: "function",
                      function: {
                        name: "message_agent",
                        arguments: JSON.stringify({
                          action: "send",
                          target_session_id: l1Sid,
                          target: "other_sid",
                          message: "conflict",
                        }),
                      },
                    },
                  ],
                });
              }
              if (toolById.has("l0_insp") && inspectRewake === undefined) {
                inspectRewake = (JSON.parse(toolById.get("l0_insp")!) as { rewake_remaining?: number })
                  .rewake_remaining;
                conflictErr = toolById.get("l0_conf") ?? null;
                return new LLMResponse({
                  rawText: "",
                  finishReason: "tool_calls",
                  toolCalls: [
                    {
                      id: "l0_rep",
                      type: "function",
                      function: {
                        name: "message_agent",
                        arguments: JSON.stringify({
                          action: "send",
                          target: l1Sid,
                          message: "L0_REOPEN_NOW",
                        }),
                      },
                    },
                  ],
                });
              }
              return new LLMResponse({ rawText: "L0_REPLIED", finishReason: "stop" });
            }
            if (!l1Sid && !toolById.has("sp_l1")) {
              return new LLMResponse({
                rawText: "",
                finishReason: "tool_calls",
                toolCalls: [
                  {
                    id: "sp_l1",
                    type: "function",
                    function: {
                      name: "spawn_agent",
                      arguments: JSON.stringify({
                        task: "run l1",
                        auto_close: true,
                        config: { role: "l1" },
                      }),
                    },
                  },
                ],
              });
            }
            if (!l1Sid && toolById.has("sp_l1")) {
              l1Sid = (JSON.parse(toolById.get("sp_l1")!) as { session_id: string }).session_id;
            }
            return new LLMResponse({ rawText: "L0_WAIT", finishReason: "stop" });
          }

          if (role === "l1") {
            if (userTexts.includes("L0_REOPEN_NOW")) {
              return new LLMResponse({ rawText: "L1_REOPENED_OK", finishReason: "stop" });
            }
            if (userTexts.includes("L2_DONE")) {
              return new LLMResponse({ rawText: "L1_DONE_AFTER_L2", finishReason: "stop" });
            }
            if (!l2Sid && !toolById.has("l1_ask")) {
              return new LLMResponse({
                rawText: "",
                finishReason: "tool_calls",
                toolCalls: [
                  {
                    id: "l1_ask",
                    type: "function",
                    function: {
                      name: "message_agent",
                      arguments: JSON.stringify({
                        action: "send",
                        target_session_id: "parent",
                        message: "L1_Q_TO_L0",
                      }),
                    },
                  },
                  {
                    id: "sp_l2",
                    type: "function",
                    function: {
                      name: "spawn_agent",
                      arguments: JSON.stringify({
                        task: "run l2",
                        auto_close: false,
                        config: { role: "l2" },
                      }),
                    },
                  },
                ],
              });
            }
            if (!l2Sid && toolById.has("sp_l2")) {
              l2Sid = (JSON.parse(toolById.get("sp_l2")!) as { session_id: string }).session_id;
            }
            return new LLMResponse({
              rawText: "",
              finishReason: "tool_calls",
              toolCalls: [
                {
                  id: "l1_pt",
                  type: "function",
                  function: { name: "pass_turn", arguments: '{"reason":"wait l2"}' },
                },
              ],
            });
          }

          // role === "l2"
          if (!toolById.has("l2_msg")) {
            return new LLMResponse({
              rawText: "",
              finishReason: "tool_calls",
              toolCalls: [
                {
                  id: "l2_msg",
                  type: "function",
                  function: {
                    name: "message_agent",
                    arguments: JSON.stringify({
                      action: "send",
                      target_session_id: "parent",
                      message: "L2_PING_L1",
                    }),
                  },
                },
              ],
            });
          }
          return new LLMResponse({ rawText: "L2_DONE", finishReason: "stop" });
        }),
        toolRegistry: reg,
      };
    });

    rt = new Runtime({
      store,
      factory,
      nodeId: "d291-n",
      bootId: "d291-b",
      recoveryIntervalS: null,
    });
    await rt.start();
    try {
      const l0 = await rt.openSession(
        makeDesc("d291.e2e@215", { role: "l0", agent_depth: 0, max_agent_depth: 2 }),
        { actor: hostActor },
      );
      const r0 = await rt.client.send(l0, "go", { messageId: "m0", actor: hostActor });
      await rt.client.wait(r0.input_ref!, { actor: hostActor, deadlineMs: Date.now() + 8000 });
      const deadline = Date.now() + 8000;
      while (Date.now() < deadline && !l1ReopenedDone) {
        await new Promise((r) => setTimeout(r, 30));
      }
      expect(l1ReopenedDone).toBe(true);
      expect(inspectRewake).toBe(1);
      expect(conflictErr).toContain("conflict");
      const l2Row = await store.getSession(l2Sid);
      expect(String(l2Row?.lifecycle)).toBe("closed");
      const l1Row = await store.getSession(l1Sid);
      expect(String(l1Row?.lifecycle)).toBe("closed");
    } finally {
      await rt.aclose();
    }
  });
});
