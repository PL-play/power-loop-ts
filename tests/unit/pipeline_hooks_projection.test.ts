import { describe, expect, it } from "vitest";
import {
  AgentEventBus,
  AgentHooks,
  AgentPipeline,
  asyncCapableFor,
  BlackboardRuntimeProjector,
  createTrustedActor,
  ensureTaskSchema,
  getToolRuntimeContext,
  HookDirective,
  HookPoint,
  type LLMRequest,
  LLMResponse,
  type LLMService,
  type LLMStreamChunk,
  ModelCapabilities,
  ProjectedRepresentation,
  parseUserContent,
  RAW_IMAGE_PLACEHOLDER,
  RuntimeInputStore,
  RuntimeRequestError,
  resolveSendProjections,
  SessionBusy,
  SessionStore,
  SqlCountingDatabase,
  SqliteDatabase,
  StoreBlackboard,
  TodoRuntimeProjector,
  ToolRegistry,
  validateRuntimeDescriptor,
} from "../../src/index.js";

function scriptedLlm(handler: (req: LLMRequest, callIdx: number) => LLMResponse): LLMService {
  let idx = 0;
  return {
    async complete(req: LLMRequest): Promise<LLMResponse> {
      return handler(req, idx++);
    },
    async *stream(req: LLMRequest): AsyncIterable<LLMStreamChunk> {
      const resp = handler(req, idx++);
      yield {
        deltaText: resp.rawText,
        think: resp.think,
        toolCalls: resp.getToolCalls(),
        tokenUsage: resp.tokenUsage,
        finishReason: resp.finishReason,
        isFinal: true,
      };
    },
    async close(): Promise<void> {},
  };
}

function testDescriptor() {
  return validateRuntimeDescriptor({
    schema_version: 2,
    kind: "agent",
    definition_ref: "spec.agent@215",
    model_profile_ref: null,
    tool_profile_ref: "spec.tools@215",
    hook_profile_ref: "spec.hooks@215",
    resource_profile_ref: "spec.resources@215",
    config: {},
    host_context: {},
  });
}

describe("Phase 2 AgentPipeline, Hooks, Tools, RuntimeProjectors, Repair & +0 Control SQL", () => {
  it("multi-round tool calls incur +0 session_control SQL per extra round and populate ToolRuntimeContext", async () => {
    const rawDb = SqliteDatabase.connect(":memory:");
    const counted = new SqlCountingDatabase(rawDb);
    const { storeId } = await ensureTaskSchema(counted, "pl_", { create: true });
    const store = new SessionStore(counted, { storeId, tablePrefix: "pl_" });
    const port = new RuntimeInputStore(store);
    const actor = createTrustedActor("t1", "u1", null);
    const target1 = await port.createSession(testDescriptor(), { actor });
    const target2 = await port.createSession(testDescriptor(), { actor });

    const seenContexts: { sessionId: string | null; sendIndex: number | null; toolCallId: string | null }[] =
      [];
    const registry = new ToolRegistry();
    registry.register(
      {
        name: "read_item",
        description: "Read an item",
        inputSchema: { type: "object", properties: { id: { type: "string" } }, required: ["id"] },
        asyncCapable: true,
        project: (args, res) => ({ id: args.id, k: `item:${args.id}`, preview: res }),
      },
      async (args) => {
        const ctx = getToolRuntimeContext({ required: true });
        seenContexts.push({
          sessionId: ctx.sessionId,
          sendIndex: ctx.sendIndex,
          toolCallId: ctx.toolCallId,
        });
        return `val:${args.id}`;
      },
    );

    try {
      // Baseline: 1-round send (0 tool rounds)
      counted.reset();
      const singlePipeline = new AgentPipeline({
        llm: scriptedLlm(() => new LLMResponse({ rawText: "done immediately", finishReason: "stop" })),
        toolRegistry: registry,
      });
      const { batch: b1 } = await port.acceptAndClaim(target1, "no tools", {
        messageId: "m_1r",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      const r1 = await singlePipeline.runTurn(b1!, port);
      expect(r1.status).toBe("completed");
      expect(r1.rounds).toBe(1);
      const counts1 = counted.counts();

      // Multi-round: 3 rounds (2 tool rounds with 2 parallel tool calls each + 1 final round)
      counted.reset();
      const multiPipeline = new AgentPipeline({
        llm: scriptedLlm((_req, callIdx) => {
          if (callIdx < 2) {
            return new LLMResponse({
              rawText: "",
              finishReason: "tool_calls",
              toolCalls: [
                {
                  id: `tc_${callIdx}_a`,
                  type: "function",
                  function: { name: "read_item", arguments: JSON.stringify({ id: `a${callIdx}` }) },
                },
                {
                  id: `tc_${callIdx}_b`,
                  type: "function",
                  function: { name: "read_item", arguments: JSON.stringify({ id: `b${callIdx}` }) },
                },
              ],
            });
          }
          return new LLMResponse({ rawText: "all 4 items read", finishReason: "stop" });
        }),
        toolRegistry: registry,
      });

      const { batch: b2 } = await port.acceptAndClaim(target2, "read 4 items", {
        messageId: "m_3r",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      const r2 = await multiPipeline.runTurn(b2!, port);
      expect(r2.status).toBe("completed");
      expect(r2.rounds).toBe(3);
      expect(r2.finalText).toBe("all 4 items read");

      const counts2 = counted.counts();
      // CRITICAL Design 217 invariant: +0 session_control SQL per extra tool round!
      expect(counts2.session_control).toBe(counts1.session_control);
      expect(counts2.legacy_job_control).toBe(0);
      expect(counts2.billing).toBe(0);
      expect(counted.records.some((r) => r.sql.includes("session_runtime_state"))).toBe(false);
      // 2 extra rounds * (1 assistant + 2 tool rows) = +6 message SQL
      expect(counts2.message - counts1.message).toBe(6);

      // Verify sequential message seqs in DB without collision
      const { items } = await store.listMessages(target2.session_id, { limit: 20 });
      expect(items.map((m) => [m.seq, m.role])).toEqual([
        [1, "user"],
        [2, "assistant"],
        [3, "tool"],
        [4, "tool"],
        [5, "assistant"],
        [6, "tool"],
        [7, "tool"],
        [8, "assistant"],
      ]);
      expect(seenContexts.length).toBe(4);
      expect(seenContexts.every((c) => c.sessionId === target2.session_id && c.sendIndex === 1)).toBe(true);

      // Verify dedup keys made it into inline fold_stats_json
      const srow = await store.getSession(target2.session_id);
      const foldStats = JSON.parse(String(srow!.fold_stats_json)) as { dedup: Record<string, number> };
      expect(Object.keys(foldStats.dedup).length).toBe(4);
    } finally {
      await store.close();
    }
  });

  it("supports AgentHooks builtin.* replace/remove, directives (SHORT_CIRCUIT/SKIP/BREAK), and truncation/thinking notices", async () => {
    const hooks = new AgentHooks();
    const order: string[] = [];

    hooks.register(
      HookPoint.LLM_BEFORE,
      () => {
        order.push("old_builtin");
      },
      { name: "builtin.memory", order: 1 },
    );
    expect(hooks.has("builtin.memory")).toBe(true);
    hooks.replace(
      HookPoint.LLM_BEFORE,
      (ctx) => {
        order.push("replaced_builtin");
        ctx.response = new LLMResponse({ rawText: "short-circuited reply", finishReason: "stop" });
        return HookDirective.SHORT_CIRCUIT;
      },
      { name: "builtin.memory", order: 1 },
    );

    const bus = new AgentEventBus();
    const events: string[] = [];
    bus.subscribe((e) => events.push(e.type));

    const p1 = new AgentPipeline({
      llm: scriptedLlm(() => {
        throw new Error("should not be called on SHORT_CIRCUIT");
      }),
      hooks,
      bus,
    });
    const r1 = await p1.run([{ role: "user", content: "hi" }]);
    expect(r1.finalText).toBe("short-circuited reply");
    expect(order).toEqual(["replaced_builtin"]);
    expect(events).toContain("session.started");
    expect(events).toContain("session.ended");

    // Remove builtin hook and test TOOL_ERROR retry (SHORT_CIRCUIT), TOOL_BEFORE SKIP, COMPLETE_DECIDE inject
    expect(hooks.remove("builtin.memory")).toBe(1);
    expect(hooks.has("builtin.memory")).toBe(false);

    let flakyAttempts = 0;
    const reg = new ToolRegistry();
    reg.register({ name: "flaky", description: "fails once" }, () => {
      flakyAttempts += 1;
      if (flakyAttempts === 1) throw new Error("boom once");
      return "recovered";
    });
    reg.register({ name: "skip_me", description: "skipped by hook" }, () => {
      throw new Error("should be skipped");
    });

    const hooks2 = new AgentHooks();
    hooks2.register(HookPoint.TOOL_ERROR, () => HookDirective.SHORT_CIRCUIT);
    hooks2.register(HookPoint.TOOL_BEFORE, (ctx) => {
      if (ctx.toolName === "skip_me") {
        ctx.toolOutput = "hook_override_result";
        return HookDirective.SKIP;
      }
      return HookDirective.CONTINUE;
    });
    let injectedOnce = false;
    hooks2.register(HookPoint.COMPLETE_DECIDE, (ctx) => {
      if (!injectedOnce) {
        injectedOnce = true;
        ctx.inject = "Please double-check!";
        ctx.extraRounds = 2;
        return HookDirective.SHORT_CIRCUIT;
      }
      return HookDirective.CONTINUE;
    });

    const seenPrompts: LLMRequest[] = [];
    const p2 = new AgentPipeline({
      llm: scriptedLlm((req, i) => {
        seenPrompts.push(req);
        if (i === 0) {
          // Truncated unparseable tool call -> triggers TRUNCATION_NOTICE
          return new LLMResponse({
            rawText: "",
            finishReason: "length",
            toolCalls: [
              { id: "tc_bad", type: "function", function: { name: "flaky", arguments: '{"broken' } },
            ],
          });
        }
        if (i === 1) {
          // Think-only -> triggers THINK_ONLY_NOTICE
          return new LLMResponse({ rawText: "", think: "only thoughts...", finishReason: "stop" });
        }
        if (i === 2) {
          return new LLMResponse({
            rawText: "",
            finishReason: "tool_calls",
            toolCalls: [
              { id: "tc1", type: "function", function: { name: "flaky", arguments: "{}" } },
              { id: "tc2", type: "function", function: { name: "skip_me", arguments: "{}" } },
            ],
          });
        }
        if (i === 3) {
          return new LLMResponse({ rawText: "draft answer", finishReason: "stop" });
        }
        return new LLMResponse({ rawText: "verified final answer", finishReason: "stop" });
      }),
      toolRegistry: reg,
      hooks: hooks2,
    });

    const r2 = await p2.run([{ role: "user", content: "start" }]);
    expect(r2.status).toBe("completed");
    expect(r2.finalText).toBe("verified final answer");
    expect(flakyAttempts).toBe(2);
    expect(seenPrompts[1]!.messages.some((m) => String(m.content).includes("超过了单轮长度上限"))).toBe(true);
    expect(seenPrompts[2]!.messages.some((m) => String(m.content).includes("只产出了思考"))).toBe(true);
    expect(seenPrompts[3]!.messages.some((m) => m.content === "recovered")).toBe(true);
    expect(seenPrompts[3]!.messages.some((m) => m.content === "hook_override_result")).toBe(true);
  });

  it("asyncCapableFor supports action-level whitelists conservatively", () => {
    const def = { name: "fs", description: "fs", asyncCapable: ["read", "list"] as const };
    expect(asyncCapableFor(def, { action: "read" })).toBe(true);
    expect(asyncCapableFor(def, { action: "write" })).toBe(false);
    expect(asyncCapableFor(def, undefined)).toBe(false);
  });

  it("TodoRuntimeProjector and BlackboardRuntimeProjector inject state transiently when opted in", async () => {
    const rawDb = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(rawDb, "pl_", { create: true });
    const store = new SessionStore(rawDb, { storeId, tablePrefix: "pl_" });
    const port = new RuntimeInputStore(store);
    const actor = createTrustedActor("t1", "u1", null);
    const target = await port.createSession(testDescriptor(), { actor });

    try {
      await store.putRuntimeState(target.session_id, "todo", { rendered: "- [ ] write tests" });
      const board = new StoreBlackboard(store);
      const e1 = await board.post("run-42", { text: "API schema frozen", kind: "fact", author: "lead" });
      await board.update("run-42", e1.id, { status: "confirmed" });

      let seenMsgs: Record<string, unknown>[] = [];
      const pipeline = new AgentPipeline({
        llm: scriptedLlm((req) => {
          seenMsgs = req.messages;
          return new LLMResponse({ rawText: "saw both projectors", finishReason: "stop" });
        }),
        config: {
          runtimeProjectors: [new TodoRuntimeProjector(), new BlackboardRuntimeProjector("run-42")],
        },
      });

      const { batch } = await port.acceptAndClaim(target, "status?", {
        messageId: "m_proj",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      const res = await pipeline.runTurn(batch!, port);
      expect(res.status).toBe("completed");
      expect(seenMsgs.some((m) => String(m.content).includes("<current_todos>\n- [ ] write tests"))).toBe(
        true,
      );
      expect(
        seenMsgs.some((m) =>
          String(m.content).includes("<shared_blackboard>\n- #1 [fact·confirmed] (lead) API schema frozen"),
        ),
      ).toBe(true);

      // Projected messages are transient — NOT persisted in pl_messages
      const { items } = await store.listMessages(target.session_id, { limit: 20 });
      expect(items.length).toBe(2);
    } finally {
      await store.close();
    }
  });

  it("repair() supports heal_broken, fold_tools_to_text, compact, SessionBusy, and request_conflict", async () => {
    const rawDb = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(rawDb, "pl_", { create: true });
    const store = new SessionStore(rawDb, { storeId, tablePrefix: "pl_" });
    const port = new RuntimeInputStore(store);
    const actor = createTrustedActor("t1", "u1", null);
    const target = await port.createSession(testDescriptor(), { actor });

    try {
      // Simulate an interrupted turn with a dangling tool_call
      const { batch: b1 } = await port.acceptAndClaim(target, "run tool", {
        messageId: "m_r1",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      await store.appendMessage(target.session_id, {
        seq: 2,
        role: "assistant",
        content: "calling tool...",
        toolCalls: [
          { id: "tc_orphan", type: "function", function: { name: "bash", arguments: '{"cmd":"ls"}' } },
        ],
        sendIndex: 1,
      });

      // Running session refuses repair with SessionBusy
      await expect(port.repair(target, { mode: "heal_broken", actor })).rejects.toBeInstanceOf(SessionBusy);

      // Finalize turn 1 as failed (without tool result)
      await port.final(b1!, { status: "failed", finalText: "", errorCode: "interrupted", nextSeq: 3 });

      // heal_broken stitches the dangling tool call and writes kind='repaired'
      const heal = await port.repair(target, { mode: "heal_broken", actor });
      expect(heal.repairedMessages).toBe(1);
      expect(heal.repairedProjections).toBe(1);

      // Verify resolveSendProjections picks the repaired row
      const projAfterHeal = await store.loadContextProjections(target.session_id, { beforeSendIndex: 5 });
      const { bySend: healedMap } = resolveSendProjections(projAfterHeal);
      expect(healedMap.get(1)?.some((r) => r.kind === "repaired")).toBe(true);

      // fold_tools_to_text folds tool messages into plain text
      const folded = await port.repair(target, { mode: "fold_tools_to_text", actor });
      expect(folded.repairedProjections).toBe(1);

      // Add a clean turn 2 via pipeline, then compact
      const p = new AgentPipeline({
        llm: scriptedLlm(() => new LLMResponse({ rawText: "turn 2 ok", finishReason: "stop" })),
      });
      const { batch: b2 } = await port.acceptAndClaim(target, "second turn", {
        messageId: "m_r2",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      await p.runTurn(b2!, port);

      // Simulate concurrent mutation during compact summarizer -> request_conflict
      await expect(
        port.repair(target, {
          mode: "compact",
          actor,
          summarizer: async (lines) => {
            await port.accept(target, "concurrent arrival", { messageId: "m_conc", actor, wake: false });
            return lines.join("\n");
          },
        }),
      ).rejects.toMatchObject({ code: "request_conflict" });
      await expect(
        port.repair(target, {
          mode: "compact",
          actor,
          summarizer: async () => {
            throw new RuntimeRequestError("request_conflict");
          },
        }),
      ).rejects.toBeInstanceOf(RuntimeRequestError);

      // Clean compact succeeds and renders compact recall hint on next send
      const comp = await port.repair(target, { mode: "compact", actor });
      expect(comp.repairedProjections).toBe(1);
      expect(comp.summary).toContain("turn 2 ok");

      const projRows = await store.loadContextProjections(target.session_id, { beforeSendIndex: 10 });
      const { compactRow, bySend } = resolveSendProjections(projRows);
      expect(compactRow).not.toBeNull();
      expect(compactRow!.compact_to_send).toBe(2);
      expect(bySend.size).toBe(0);

      const rep = new ProjectedRepresentation();
      const rendered = rep.render([compactRow!]);
      expect(String(rendered[0]!.content)).toContain(
        "[older sends #1–#2 folded — recall_send(send_index=N) to expand]",
      );
    } finally {
      await store.close();
    }
  });

  it("Phase 2 audit regressions: heal_broken lagging next_seq, compact gap isolation, and mid-flight AbortSignal", async () => {
    const rawDb = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(rawDb, "pl_", { create: true });
    const store = new SessionStore(rawDb, { storeId, tablePrefix: "pl_" });
    const port = new RuntimeInputStore(store);
    const actor = createTrustedActor("t1", "u1", null);
    const target = await port.createSession(testDescriptor(), { actor });

    try {
      // B1 regression: dangling tool call written without bumping sessions.next_seq (simulates crash before final)
      const { batch: b1 } = await port.acceptAndClaim(target, "crash turn", {
        messageId: "m_crash",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      await store.appendMessage(target.session_id, {
        seq: 2,
        role: "assistant",
        content: "",
        toolCalls: [{ id: "tc_lag", type: "function", function: { name: "bash", arguments: "{}" } }],
        sendIndex: 1,
      });
      // Finalize WITHOUT passing nextSeq -> sessions.next_seq stays 2 while max(messages.seq) is 2!
      await port.final(b1!, { status: "failed", finalText: "", errorCode: "crashed" });

      const healed = await port.repair(target, { mode: "heal_broken", actor });
      expect(healed.repairedMessages).toBe(1);
      expect(healed.nextSeq).toBe(4);

      // B2 regression: compact with a projection gap at send 2 must NOT leak send 3 into summary or reset valid fold_stats
      const p = new AgentPipeline({
        llm: scriptedLlm((_req, i) => new LLMResponse({ rawText: `reply_${i}`, finishReason: "stop" })),
      });
      // Send 2: messages exist, NO project_messages (gap!)
      const { batch: b2 } = await port.acceptAndClaim(target, "gap turn 2", {
        messageId: "m_gap2",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      await port.final(b2!, { status: "completed", finalText: "unprojected turn 2" });
      // Send 3: projected turn after the gap
      const { batch: b3 } = await port.acceptAndClaim(target, "post-gap turn 3", {
        messageId: "m_post3",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      await p.runTurn(b3!, port);

      const comp = await port.repair(target, { mode: "compact", actor });
      expect(comp.repairedProjections).toBe(1);
      expect(comp.summary).not.toContain("post-gap turn 3");
      const srow = await store.getSession(target.session_id);
      const foldAfterGap = JSON.parse(String(srow!.fold_stats_json)) as Record<string, unknown>;
      expect(foldAfterGap.invalid).toBe(true);
      expect(foldAfterGap.compact_to_send).toBe(1);

      // B3 regression: mid-flight AbortSignal during LLM call classifies as cancelled (not failed/agent_error)
      const ac = new AbortController();
      const bus = new AgentEventBus();
      const seenEvents: string[] = [];
      bus.subscribe((ev) => seenEvents.push(ev.type));
      const abortPipeline = new AgentPipeline({
        llm: {
          async complete(req: LLMRequest): Promise<LLMResponse> {
            ac.abort("user_abort");
            const err = new Error("This operation was aborted");
            err.name = "AbortError";
            if (req.signal?.aborted) throw err;
            return new LLMResponse({ rawText: "never" });
          },
          async *stream(): AsyncIterable<LLMStreamChunk> {},
          async close(): Promise<void> {},
        },
        bus,
      });
      const cancelledRes = await abortPipeline.run([{ role: "user", content: "abort me" }], {
        signal: ac.signal,
      });
      expect(cancelledRes.status).toBe("cancelled");
      expect(cancelledRes.errorCode).toBe("cancelled");
      expect(seenEvents).toContain("loop.cancelled");
      expect(seenEvents).not.toContain("agent.error");
    } finally {
      await store.close();
    }
  });

  it("parseUserContent strictly separates multimodal blocks from domain JSON arrays and supports merged multi-item inbox batches", async () => {
    // (a) Non-block JSON arrays with { type: string } stay plain string (no false positive!)
    const domainJson = '[{"type":"bug","title":"login broken"},{"type":"feature","id":2}]';
    expect(parseUserContent(domainJson)).toBe(domainJson);
    expect(parseUserContent('[{"type":"text","wrong_field":123}]')).toBe(
      '[{"type":"text","wrong_field":123}]',
    );
    expect(parseUserContent('[{"type":"image_url","image_url":42}]')).toBe(
      '[{"type":"image_url","image_url":42}]',
    );

    // (b) Plain text starting with '[' stays plain string
    expect(parseUserContent("[note] hello world")).toBe("[note] hello world");
    expect(parseUserContent("[]")).toBe("[]");

    // (c) Standalone valid multimodal block array parses cleanly
    const imgBlock = { type: "image_url", image_url: { url: "https://example.invalid/a.png" } };
    const singleArr = JSON.stringify([{ type: "text", text: "look" }, imgBlock]);
    expect(parseUserContent(singleArr)).toEqual([{ type: "text", text: "look" }, imgBlock]);

    // (d) Multi-item merged inbox batches: array+text, text+array, array+array
    const arrPlusText = `${JSON.stringify([imgBlock])}\nfollow up line`;
    expect(parseUserContent(arrPlusText)).toEqual([imgBlock, { type: "text", text: "follow up line" }]);

    const textPlusArr = `context header\n${JSON.stringify([imgBlock])}`;
    expect(parseUserContent(textPlusArr)).toEqual([{ type: "text", text: "context header" }, imgBlock]);

    const arrPlusArr = `${JSON.stringify([{ type: "text", text: "first" }])}\n${JSON.stringify([imgBlock])}`;
    expect(parseUserContent(arrPlusArr)).toEqual([{ type: "text", text: "first" }, imgBlock]);

    // (e) End-to-end multi-item merged inbox + non-vision degradation + multi-turn domain JSON projection
    const rawDb = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(rawDb, "pl_", { create: true });
    const store = new SessionStore(rawDb, { storeId, tablePrefix: "pl_" });
    const port = new RuntimeInputStore(store);
    const actor = createTrustedActor("t1", "u1", null);
    try {
      const target = await port.createSession(testDescriptor(), { actor });

      // Turn 1: domain JSON array with { type: "bug" } MUST remain verbatim in both turn 1 & turn 2 projected history!
      const seenMessages: Record<string, unknown>[][] = [];
      const caps = new ModelCapabilities({ supportsImageInput: false });
      const llm: LLMService = {
        capabilities: caps,
        async complete(req: LLMRequest): Promise<LLMResponse> {
          seenMessages.push(req.toMessages(caps));
          return new LLMResponse({ rawText: "ack", finishReason: "stop" });
        },
        async *stream(): AsyncIterable<LLMStreamChunk> {},
        async close(): Promise<void> {},
      };
      const pipeline = new AgentPipeline({ llm });

      const { batch: b1 } = await port.acceptAndClaim(target, domainJson, {
        messageId: "m_dom_1",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      await pipeline.runTurn(b1!, port);
      // Turn 1 sent domainJson verbatim as a string (NOT collapsed or passed as unknown block type)
      const turn1User = seenMessages[0]!.find((m) => m.role === "user");
      expect(turn1User).toEqual({ role: "user", content: domainJson });

      // Turn 2: two queued items merged together (plain text + image_url multimodal array)
      await port.accept(target, "please inspect", { messageId: "m_mm_a", actor, wake: true });
      await port.accept(target, [imgBlock], { messageId: "m_mm_b", actor, wake: true });
      const b2 = await port.claim(target, { nodeId: "n1", bootId: "b1" });
      expect(b2).not.toBeNull();
      await pipeline.runTurn(b2!, port);

      const turn2Msgs = seenMessages[1]!;
      const turn2Users = turn2Msgs.filter((m) => m.role === "user");
      // Prior turn 1 projection preserved domainJson verbatim (NOT collapsed to "[bug]")
      expect(turn2Users.length).toBe(2);
      expect(String(turn2Users[0]?.content)).toContain("login broken");
      // Turn 2 user message degraded image_url to RAW_IMAGE_PLACEHOLDER and preserved "please inspect"
      const turn2User = turn2Users[1]!;
      const renderedContent = JSON.stringify(turn2User.content);
      expect(renderedContent).toContain("please inspect");
      expect(renderedContent).toContain(RAW_IMAGE_PLACEHOLDER);
      expect(renderedContent).not.toContain("https://example.invalid/a.png");
    } finally {
      await store.close();
    }
  });
});
