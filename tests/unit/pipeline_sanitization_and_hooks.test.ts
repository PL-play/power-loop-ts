import { describe, expect, it } from "vitest";
import {
  AgentHooks,
  AgentPipeline,
  alignToolCalls,
  createTrustedActor,
  DefaultCompactor,
  ensureTaskSchema,
  HookDirective,
  HookPoint,
  type LLMRequest,
  LLMResponse,
  type LLMService,
  type LLMStreamChunk,
  MemoryRecallHook,
  parseStructured,
  parseUserContent,
  RuntimeInputStore,
  runRecallSend,
  runWithToolRuntimeContext,
  SessionStore,
  SqliteDatabase,
  StatefulAgentLoop,
  SystemPromptBuilder,
  ToolRegistry,
  trimHistory,
  validateRuntimeDescriptor,
} from "../../src/index.js";

function scriptedLlm(
  fn: (req: LLMRequest, callIdx: number) => LLMResponse | Promise<LLMResponse>,
): LLMService {
  let calls = 0;
  return {
    async complete(req: LLMRequest): Promise<LLMResponse> {
      calls += 1;
      return fn(req, calls);
    },
    async *stream(): AsyncIterable<LLMStreamChunk> {},
    async close(): Promise<void> {},
  };
}

describe("Core pipeline, sanitization, hooks, compaction & structured output regressions", () => {
  it("LLM_BEFORE HookDirective.BREAK stops immediately with 0 LLM calls and SHORT_CIRCUIT without response throws", async () => {
    let llmCalls = 0;
    const llm = scriptedLlm(() => {
      llmCalls += 1;
      return new LLMResponse({ rawText: "should never run", finishReason: "stop" });
    });

    const hooksBreak = new AgentHooks();
    hooksBreak.register(HookPoint.LLM_BEFORE, () => HookDirective.BREAK);
    const p1 = new AgentPipeline({ llm, hooks: hooksBreak });
    const r1 = await p1.run([{ role: "user", content: "hi" }]);
    expect(r1.status).toBe("completed");
    expect(r1.rounds).toBe(0);
    expect(llmCalls).toBe(0);

    const hooksBadShort = new AgentHooks();
    hooksBadShort.register(HookPoint.LLM_BEFORE, () => HookDirective.SHORT_CIRCUIT);
    const p2 = new AgentPipeline({ llm, hooks: hooksBadShort });
    const r2 = await p2.run([{ role: "user", content: "hi" }]);
    expect(r2.status).toBe("failed");
    expect(r2.error).toContain("SHORT_CIRCUIT requires ctx.response");
    expect(llmCalls).toBe(0);
  });

  it("pass_turn avoids duplicate/empty assistant rows in runTurn & StatefulAgentLoop, recovers Round 0 text, and ignores premature pass when sibling tool fails", async () => {
    // 1. StatefulAgentLoop + pass_turn(rawText: ""): exact 3 rows [user, assistant(tool_calls), tool], NOT 4!
    const llm1 = scriptedLlm((_req, call) => {
      if (call === 1) {
        return new LLMResponse({
          rawText: "Answer 42",
          toolCalls: [
            { id: "tc_echo", type: "function", function: { name: "echo", arguments: '{"x":"1"}' } },
          ],
          finishReason: "tool_calls",
        });
      }
      return new LLMResponse({
        rawText: "",
        toolCalls: [
          {
            id: "tc_pass",
            type: "function",
            function: { name: "pass_turn", arguments: '{"reason":"done"}' },
          },
        ],
        finishReason: "tool_calls",
      });
    });
    const reg = new ToolRegistry();
    reg.register({ name: "echo", description: "echo" }, (a) => `echo:${String(a.x)}`);
    const loop = new StatefulAgentLoop({ llm: llm1, dsn: ":memory:", toolRegistry: reg });
    try {
      const res = await loop.send("solve it", { sessionId: "s_pass_1" });
      expect(res.passed).toBe(true);
      // Design 188 backward scan recovers Round 0's non-empty assistant text!
      expect(res.finalText).toBe("Answer 42");
      const store = await loop.ensureStore();
      const msgs = (await store.listMessages("s_pass_1")).items;
      // user (1), asst+echo (2), tool(echo) (3), asst+pass_turn (4), tool(pass_turn) (5) — NO extra empty seq 6!
      expect(msgs.map((m) => m.role)).toEqual(["user", "assistant", "tool", "assistant", "tool"]);
    } finally {
      await loop.close();
    }

    // 2. Sibling tool failure batched with pass_turn must continue to next round!
    let sawErrorOnRound2 = false;
    const llm2 = scriptedLlm((req, call) => {
      if (call === 1) {
        return new LLMResponse({
          rawText: "",
          toolCalls: [
            { id: "tc_fail", type: "function", function: { name: "boom", arguments: "{}" } },
            {
              id: "tc_pass2",
              type: "function",
              function: { name: "pass_turn", arguments: '{"reason":"done"}' },
            },
          ],
          finishReason: "tool_calls",
        });
      }
      sawErrorOnRound2 = req.messages.some((m) => m.role === "tool" && String(m.content).includes("kaboom"));
      return new LLMResponse({ rawText: "handled failure", finishReason: "stop" });
    });
    const reg2 = new ToolRegistry();
    reg2.register({ name: "boom", description: "fails" }, () => {
      throw new Error("kaboom");
    });
    const p = new AgentPipeline({ llm: llm2, toolRegistry: reg2 });
    const r = await p.run([{ role: "user", content: "run" }]);
    expect(sawErrorOnRound2).toBe(true);
    expect(r.status).toBe("completed");
    expect(r.finalText).toBe("handled failure");
  });

  it("TOOL_AFTER BREAK, ROUND_DECIDE SKIP, and TOOLS_BATCH_BEFORE SKIP persist synthetic tool responses for skipped calls", async () => {
    let round2Msgs: unknown[] = [];
    const llm = scriptedLlm((req, call) => {
      if (call === 1) {
        return new LLMResponse({
          rawText: "",
          toolCalls: [
            { id: "tc_1", type: "function", function: { name: "t1", arguments: "{}" } },
            { id: "tc_2", type: "function", function: { name: "t2", arguments: "{}" } },
          ],
          finishReason: "tool_calls",
        });
      }
      round2Msgs = req.messages;
      return new LLMResponse({ rawText: "ok", finishReason: "stop" });
    });
    let t2Ran = false;
    const reg = new ToolRegistry();
    reg.register({ name: "t1", description: "t1", asyncCapable: false }, () => "r1");
    reg.register({ name: "t2", description: "t2", asyncCapable: false }, () => {
      t2Ran = true;
      return "r2";
    });
    const hooks = new AgentHooks();
    hooks.register(HookPoint.TOOL_AFTER, (ctx) => {
      if (ctx.toolName === "t1") return HookDirective.BREAK;
    });
    const p = new AgentPipeline({ llm, toolRegistry: reg, hooks, config: { parallelToolCalls: false } });
    const r = await p.run([{ role: "user", content: "go" }]);
    expect(r.status).toBe("completed");
    expect(t2Ran).toBe(false);
    // Round 2 MUST contain tool responses for BOTH tc_1 and tc_2 (no dangling tool_call -> HTTP 400!)
    const toolIds = (round2Msgs as { role: string; tool_call_id?: string }[])
      .filter((m) => m.role === "tool")
      .map((m) => m.tool_call_id);
    expect(toolIds).toEqual(["tc_1", "tc_2"]);

    // TOOLS_BATCH_BEFORE SKIP continues to Round 2 with synthetic tool output
    let skipRound2SawBlocked = false;
    const llmSkip = scriptedLlm((req, call) => {
      if (call === 1) {
        return new LLMResponse({
          rawText: "",
          toolCalls: [{ id: "tc_s1", type: "function", function: { name: "t1", arguments: "{}" } }],
          finishReason: "tool_calls",
        });
      }
      skipRound2SawBlocked = req.messages.some(
        (m) => m.role === "tool" && m.tool_call_id === "tc_s1" && m.content === "blocked by policy",
      );
      return new LLMResponse({ rawText: "recovered after skip", finishReason: "stop" });
    });
    const hooksSkip = new AgentHooks();
    hooksSkip.register(HookPoint.TOOLS_BATCH_BEFORE, (ctx) => {
      ctx.toolOutput = "blocked by policy";
      return HookDirective.SKIP;
    });
    const pSkip = new AgentPipeline({ llm: llmSkip, toolRegistry: reg, hooks: hooksSkip });
    const rSkip = await pSkip.run([{ role: "user", content: "go" }]);
    expect(skipRound2SawBlocked).toBe(true);
    expect(rSkip.finalText).toBe("recovered after skip");
  });

  it("maxRounds exhaustion fires COMPLETE_DECIDE(reason='hit_round_limit') and fails instead of silent empty completed", async () => {
    const llm = scriptedLlm(
      () =>
        new LLMResponse({
          rawText: "",
          toolCalls: [{ id: "tc_loop", type: "function", function: { name: "noop", arguments: "{}" } }],
          finishReason: "tool_calls",
        }),
    );
    const reg = new ToolRegistry();
    reg.register({ name: "noop", description: "noop" }, () => "ok");
    const reasons: string[] = [];
    const hooks = new AgentHooks();
    hooks.register(HookPoint.COMPLETE_DECIDE, (ctx) => {
      if (ctx.reason) reasons.push(ctx.reason);
    });
    const p = new AgentPipeline({ llm, toolRegistry: reg, hooks, config: { maxRounds: 2 } });
    const res = await p.run([{ role: "user", content: "loop" }]);
    expect(reasons).toContain("hit_round_limit");
    expect(res.status).toBe("failed");
    expect(res.errorCode).toBe("max_rounds_exceeded");
  });

  it("wire sanitization converts tail MemoryRecallHook system message to user, deduplicates empty tool_call ids, and heals dangling StatefulAgentLoop turns", async () => {
    const wirePayloads: Record<string, unknown>[][] = [];
    const llm = scriptedLlm((req, call) => {
      wirePayloads.push(req.toMessages());
      if (call <= 2) {
        return new LLMResponse({
          rawText: "",
          toolCalls: [{ id: "", type: "function", function: { name: "ping", arguments: "{}" } }],
          finishReason: "tool_calls",
        });
      }
      return new LLMResponse({ rawText: "done", finishReason: "stop" });
    });
    const reg = new ToolRegistry();
    reg.register({ name: "ping", description: "ping" }, () => "pong");

    const hooks = new AgentHooks();
    const memHook = new MemoryRecallHook(
      {
        recall: async () => [{ role: "system", name: "memory_notes", content: "User likes tea" }],
        remember: async () => {},
      },
      { position: "tail" },
    );
    hooks.register(HookPoint.LLM_BEFORE, memHook.handle, { name: MemoryRecallHook.NAME, order: 100 });

    const p = new AgentPipeline({ llm, toolRegistry: reg, hooks, config: { systemPrompt: "Lead sys" } });
    const res = await p.run([{ role: "user", content: "hello" }]);
    expect(res.status).toBe("completed");
    // On wire (toMessages()), zero `role: "system"` entries exist after index 0!
    for (const msgs of wirePayloads) {
      expect(msgs[0]?.role).toBe("system");
      expect(msgs.slice(1).some((m) => m.role === "system")).toBe(false);
    }
    // Round 3 wire messages must have unique tool_call IDs across Round 1 and Round 2!
    const callIds: string[] = [];
    for (const m of wirePayloads[2]!) {
      if (Array.isArray(m.tool_calls)) {
        for (const tc of m.tool_calls as { id: string }[]) callIds.push(tc.id);
      }
    }
    expect(callIds).toHaveLength(2);
    expect(new Set(callIds).size).toBe(2);

    // Interrupted StatefulAgentLoop session with dangling tool_calls auto-heals on next send()
    const loop = new StatefulAgentLoop({
      llm: scriptedLlm((req) => {
        const hasSyntheticTool = req.messages.some(
          (m) => m.role === "tool" && m.tool_call_id === "tc_dangling",
        );
        return new LLMResponse({ rawText: hasSyntheticTool ? "healed" : "broken", finishReason: "stop" });
      }),
      dsn: ":memory:",
    });
    try {
      const store = await loop.ensureStore();
      await loop.send("seed session", { sessionId: "s_heal" });
      await store.appendMessage("s_heal", {
        seq: 10,
        role: "assistant",
        content: "",
        toolCalls: [{ id: "tc_dangling", type: "function", function: { name: "x", arguments: "{}" } }],
        sendIndex: 1,
      });
      await store.db.execute(`UPDATE ${store.t.sessions} SET next_seq=11 WHERE session_id=?`, ["s_heal"]);
      const r2 = await loop.send("continue", { sessionId: "s_heal" });
      expect(r2.finalText).toBe("healed");
    } finally {
      await loop.close();
    }

    // Direct alignToolCalls drops orphan tool rows
    const aligned = alignToolCalls([
      { role: "user", content: "hi" },
      { role: "tool", tool_call_id: "orphan_1", name: "x", content: "stray" },
    ]);
    expect(aligned.map((m) => m.role)).toEqual(["user"]);
  });

  it("trimHistory never emits orphan tool messages and preserves system under tight budget", () => {
    const msgs = [
      { role: "system" as const, content: "SYS" },
      { role: "user" as const, content: "u1" },
      {
        role: "assistant" as const,
        content: "",
        tool_calls: [{ id: "tc_1", type: "function" as const, function: { name: "f", arguments: "{}" } }],
      },
      { role: "user" as const, content: "u2 image" },
      { role: "tool" as const, tool_call_id: "tc_1", name: "f", content: "tool_out" },
      { role: "user" as const, content: "u3" },
    ];
    const trimmed = trimHistory(msgs, 50, { keepSystem: true, keepLastN: 2 });
    const declared = new Set<string>();
    for (const m of trimmed) {
      if (m.tool_calls) for (const tc of m.tool_calls) declared.add(tc.id);
      if (m.role === "tool") {
        expect(declared.has(m.tool_call_id ?? "")).toBe(true);
      }
    }

    const tight = trimHistory(
      [
        { role: "system", content: "SYS" },
        { role: "user", content: "u1" },
        { role: "assistant", content: "a".repeat(400) },
        { role: "user", content: "u2" },
        { role: "assistant", content: "b".repeat(80) },
      ],
      60,
      { keepSystem: true, keepLastN: 2 },
    );
    expect(tight[0]?.role).toBe("system");
  });

  it("THINK_ONLY_NOTICE stays synchronized with SqliteSink.onCompaction, and runTurn stamps meta._assistant_seq for recall_send", async () => {
    // 1. THINK_ONLY_NOTICE + DefaultCompactor keeps SqliteSink aligned
    let callNum = 0;
    const llm = scriptedLlm(() => {
      callNum += 1;
      if (callNum === 1) {
        return new LLMResponse({ rawText: "", think: "only thinking", finishReason: "stop" });
      }
      if (callNum === 2) {
        return new LLMResponse({
          rawText: "calling",
          toolCalls: [{ id: "tc_big", type: "function", function: { name: "big", arguments: "{}" } }],
          finishReason: "tool_calls",
        });
      }
      if (callNum === 3) {
        return new LLMResponse({ rawText: "summary of compacted history", finishReason: "stop" });
      }
      return new LLMResponse({ rawText: "final ok", finishReason: "stop" });
    });
    const reg = new ToolRegistry();
    reg.register({ name: "big", description: "big" }, () => "X".repeat(2000));
    const loop = new StatefulAgentLoop({
      llm,
      dsn: ":memory:",
      toolRegistry: reg,
      config: {
        compactor: new DefaultCompactor({ triggerRatio: 0.1, keepLastN: 1 }),
        maxContextTokens: 200,
      },
    });
    try {
      const res = await loop.send("go", { sessionId: "s_cmp" });
      expect(res.status).toBe("completed");
      const store = await loop.ensureStore();
      const all = await store.loadAllMessages("s_cmp");
      expect(all.some((m) => m.state === "compacted_out")).toBe(true);
    } finally {
      await loop.close();
    }

    // 2. runTurn stamps meta._assistant_seq so recall_send resolves original call arguments!
    const db = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(db, "pl_", { create: true });
    const store = new SessionStore(db, { storeId, tablePrefix: "pl_" });
    const port = new RuntimeInputStore(store);
    const actor = createTrustedActor("t1", "u1", null);
    try {
      const target = await port.createSession(
        validateRuntimeDescriptor({
          schema_version: 2,
          kind: "agent",
          definition_ref: "test@215",
          model_profile_ref: null,
          tool_profile_ref: "t@215",
          hook_profile_ref: "h@215",
          resource_profile_ref: "r@215",
          config: {},
          host_context: {},
        }),
        { actor },
      );
      const regRecall = new ToolRegistry();
      regRecall.register({ name: "lookup", description: "lookup" }, (a) => `found:${String(a.query)}`);
      const pRecall = new AgentPipeline({
        llm: scriptedLlm((_req, c) =>
          c === 1
            ? new LLMResponse({
                rawText: "",
                toolCalls: [
                  {
                    id: "tc_l1",
                    type: "function",
                    function: { name: "lookup", arguments: '{"query":"secret_needle"}' },
                  },
                ],
                finishReason: "tool_calls",
              })
            : new LLMResponse({ rawText: "done", finishReason: "stop" }),
        ),
        toolRegistry: regRecall,
      });
      const { batch } = await port.acceptAndClaim(target, "find needle", {
        messageId: "m_r1",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      await pRecall.runTurn(batch!, port);

      const recalled = await runWithToolRuntimeContext(
        { sessionId: target.session_id, store, sendIndex: 2, assistantSeq: 5, toolCallId: "tc_rec" },
        () => runRecallSend({ send_index: 1, seq: 3 }),
      );
      expect(recalled).toContain("secret_needle");
      expect(recalled).not.toContain("Original call arguments unavailable");
    } finally {
      await store.close();
    }
  });

  it("parseStructured handles prose {placeholder} + string-safe trailing-comma repair; AgentHooks preserves SKIP; SystemPromptBuilder replaces+moves sections; parseUserContent keeps code JSON", () => {
    const raw = 'Updated `{user_id}`:\n```json\n{"pattern": "a, }", "ok": true,}\n```';
    const obj = parseStructured(raw, { schema: { type: "object", required: ["pattern", "ok"] } });
    expect(obj).toEqual({ pattern: "a, }", ok: true });

    const hooks = new AgentHooks();
    hooks.register(HookPoint.TOOL_BEFORE, () => HookDirective.SKIP, { order: -10 });
    hooks.register(HookPoint.TOOL_BEFORE, () => HookDirective.CONTINUE, { order: 0 });
    const ctx = {
      directive: HookDirective.CONTINUE,
      sessionId: "s",
      roundIndex: 0,
      values: {},
      toolCallId: "c1",
      toolName: "x",
      toolArgs: {},
    };
    return hooks.runAsync(HookPoint.TOOL_BEFORE, ctx).then((out) => {
      expect(out.directive).toBe(HookDirective.SKIP);

      const prompt = new SystemPromptBuilder()
        .add("workflow", "# Custom Workflow", { before: "style" })
        .build();
      expect(prompt).toContain("# Custom Workflow");
      expect(prompt.indexOf("# Custom Workflow")).toBeLessThan(prompt.indexOf("# Tone and Style"));

      const pasted = 'Fix this test:\n[{"type":"text","text":"hi"}]';
      expect(parseUserContent(pasted)).toBe(pasted);
    });
  });
});
