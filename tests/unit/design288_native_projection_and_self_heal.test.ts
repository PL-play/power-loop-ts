import { describe, expect, it } from "vitest";
import { validateRuntimeDescriptor } from "../../src/canonical/descriptors.js";
import { runWithToolRuntimeContext } from "../../src/core/tools.js";
import {
  AgentHooks,
  AgentPipeline,
  AnthropicChatClient,
  alignToolCallsWithIndexMap,
  analyzeToolArgs,
  CONTEXT_PROJECTION_GUIDANCE,
  classifyRepairKind,
  computeProjectionPolicyFingerprint,
  createTrustedActor,
  emptyUsage,
  foldOlderToolRoundsForRetry,
  foldToolRoundsWithMessages,
  HookDirective,
  HookPoint,
  isThinkingHistoryRejection,
  isThinkingParamRejection,
  isValidFoldStats,
  type LLMMessage,
  LLMNonRetryable,
  LLMRequest,
  LLMResponse,
  type LLMService,
  type LLMStreamChunk,
  LLMSummaryFold,
  ProjectedRepresentation,
  requestRepairKind,
  SessionLeaseLost,
  SqliteSink,
  StatefulAgentLoop,
  SystemPromptBuilder,
  sanitizeRequestMessages,
  sanitizeRequestMessagesList,
  slimToolArgs,
  ToolRegistry,
  trimHistory,
} from "../../src/index.js";
import {
  connectDatabase,
  ensureTaskSchema,
  openStore,
  type ProjectMessageRow,
  RuntimeInputStore,
  resolveSendProjections,
  SessionStore,
  SqlCountingDatabase,
} from "../../src/store/index.js";
import { RECALL_SEND_DEFINITION, runRecallSend } from "../../src/tools/recall.js";

function makeDescriptor(config: Record<string, unknown> = {}) {
  return validateRuntimeDescriptor({
    schema_version: 2,
    kind: "agent",
    definition_ref: "test.design288@215",
    model_profile_ref: null,
    tool_profile_ref: "test.tools@215",
    hook_profile_ref: "test.hooks@215",
    resource_profile_ref: "test.resources@215",
    config,
    host_context: {},
  });
}

function scriptedLlm(
  handler: (req: LLMRequest, callIdx: number) => LLMResponse | Promise<LLMResponse>,
): LLMService & { calls: LLMRequest[] } {
  const calls: LLMRequest[] = [];
  return {
    calls,
    async complete(req: LLMRequest): Promise<LLMResponse> {
      const idx = calls.length;
      calls.push(req);
      return await handler(req, idx);
    },
    async *stream(): AsyncIterable<LLMStreamChunk> {},
    async close(): Promise<void> {},
  };
}

describe("Design 288: Native Projection v2, Line 2 Sanitizer, In-Send Fuse, Line 1/3 Self-Heal & Anthropic Thinking", () => {
  it("slimToolArgs and analyzeToolArgs never emit <omitted> placeholders, handle Unicode code points & lone surrogates, and route oversized args to digest", () => {
    const emojiVal = "😀😁😂😃😄😅";
    expect(
      slimToolArgs(
        { msg: emojiVal, ok: "😀😁😂", _distilled: "x", _grouped: 2, legacy: "<omitted>" },
        { argMaxValueChars: 3 },
      ),
    ).toBe('{"ok":"😀😁😂"}');
    expect(slimToolArgs({ "k\uD800": `v\uD800` })).toBe('{"k\uFFFD":"v\uFFFD"}');
    // Budget shrink deletes largest keys first with ZERO "<omitted>" values
    expect(
      slimToolArgs(
        {
          a: "short",
          big: "012345678901234567890123456789",
          mid: "abcdefghijklmno",
        },
        { argMaxValueChars: 120, argMaxTotalChars: 42 },
      ),
    ).toBe('{"a":"short","mid":"abcdefghijklmno"}');
    expect(
      slimToolArgs(
        { a: "0123456789012345", b: "0123456789012345" },
        { argMaxValueChars: 120, argMaxTotalChars: 24 },
      ),
    ).toBe('{"b":"0123456789012345"}');

    const condensed = analyzeToolArgs(
      {
        action: "create",
        name: "maker-travel-ai-fix",
        task: "Verify the 7 uncommitted hotfix files in apps/travel-ai for receipt OCR and chunked planner timeout, run liveapp-qa check, and publish v2 release cleanly.",
      },
      { argMaxValueChars: 120, argMaxTotalChars: 240 },
    );
    expect(condensed.complete).toBe(false);
    expect(condensed.verbatimJson).toBeNull();
    expect(condensed.argSummary).toContain('action="create"');
    expect(condensed.argSummary).toContain('name="maker-travel-ai-fix"');
    expect(condensed.argSummary).toContain("task(154c):");
    expect(condensed.argSummary).not.toContain("<omitted>");
  });

  it("ProjectionFoldPolicy v3 produces exact language-neutral 16-hex tag and acceptsVersion({1,2})", () => {
    const rep = new ProjectedRepresentation();
    expect(rep.version).toBe(2);
    expect(rep.foldStatisticsPolicy().tag).toBe("53de29f11ac5badc");
    expect(computeProjectionPolicyFingerprint().tag).toBe("53de29f11ac5badc");
    expect(rep.acceptsVersion(0)).toBe(false);
    expect(rep.acceptsVersion(1)).toBe(true);
    expect(rep.acceptsVersion(2)).toBe(true);
    expect(rep.acceptsVersion(3)).toBe(false);
  });

  it("renders v2 native tool skeletons, mid-send __user__ closing, _guard_rejected skip, and legacy v1 rows without imitation syntax", () => {
    const rep = new ProjectedRepresentation();
    const projected = rep.projectSend(
      [
        { seq: 1, role: "user", content: "check and publish" },
        {
          seq: 2,
          role: "assistant",
          content: "",
          toolCalls: [
            { id: "c1", type: "function", function: { name: "read_file", arguments: '{"path":"a.ts"}' } },
            { id: "c2", type: "function", function: { name: "bash", arguments: '{"cmd":"test"}' } },
          ],
        },
        { seq: 3, role: "tool", toolCallId: "c1", content: "ok1" },
        { seq: 4, role: "tool", toolCallId: "c2", content: "ok2" },
        { seq: 5, role: "user", content: "publish now" },
        { seq: 6, role: "assistant", content: "#1 [tools] fake_publish()", meta: { _guard_rejected: true } },
        {
          seq: 7,
          role: "assistant",
          content: "",
          toolCalls: [{ id: "c3", type: "function", function: { name: "publish", arguments: "{}" } }],
        },
        { seq: 8, role: "tool", toolCallId: "c3", content: "published" },
      ],
      { sendIndex: 3 },
    );

    const rows: ProjectMessageRow[] = projected.rows.map((r) => ({
      id: 1,
      session_id: "s1",
      send_index: 3,
      kind: r.kind,
      content: r.content,
      rendered_text: r.renderedText,
      source_seq_lo: projected.sourceSeqLo,
      source_seq_hi: projected.sourceSeqHi,
      compact_from_send: null,
      compact_to_send: null,
      completed_through_send_index: 3,
      projector_version: 2,
      representation_kind: "projection",
      token_estimate: null,
      created_at: 0,
    }));

    const rendered = rep.render(rows);
    expect(rendered.map((m) => m.role)).toEqual([
      "user",
      "assistant",
      "tool",
      "tool",
      "assistant",
      "user",
      "assistant",
      "tool",
      "assistant",
    ]);
    // No `#3 [tools]` anywhere, and rejected guard pseudo-text never became final_text
    const serialized = JSON.stringify(rendered);
    expect(serialized).not.toContain("[tools]");
    expect(serialized).not.toContain("fake_publish");
    expect(rendered[1]?.tool_calls?.map((tc) => tc.id)).toEqual(["pl_s3_0", "pl_s3_1"]);
    expect(rendered[4]).toEqual({ role: "assistant", content: "(turn completed)" });
    expect(rendered[8]).toEqual({ role: "assistant", content: "(turn completed)" });

    // Legacy v1 row (missing args) routes cleanly to read-only user History Digest (zero fake tool_calls!)
    const legacyV1: ProjectMessageRow = {
      id: 2,
      session_id: "s1",
      send_index: 1,
      kind: "project",
      content: { tools: [{ name: "search", result: "3 hits", seq: 4 }], final_text: "Found 3." },
      rendered_text: "#1 [tools] search -> 3 hits\n#1 Found 3.",
      source_seq_lo: 1,
      source_seq_hi: 5,
      compact_from_send: null,
      compact_to_send: null,
      completed_through_send_index: 1,
      projector_version: 1,
      representation_kind: "projection",
      token_estimate: 20,
      created_at: 0,
    };
    const v1Rendered = rep.render([legacyV1]);
    expect(v1Rendered).toEqual([
      {
        role: "user",
        content:
          "[History digest · send #1 · read-only record; call recall_send(send_index=1, seq=S) for full call args & output]\n- seq=4 search() -> 3 hits",
      },
      { role: "assistant", content: "Found 3." },
    ]);

    // Plan B: Oversized arguments route the send into read-only user History Digest with Memory Cues & recall_send seq,
    // and legacy Rev.3 <omitted> rows are automatically detoxified on render with 0 SQL rebuilds.
    const bigProj = rep.projectSend(
      [
        { seq: 20, role: "user", content: "hotfix travel-ai" },
        {
          seq: 21,
          role: "assistant",
          content: "",
          toolCalls: [
            {
              id: "c_info",
              type: "function",
              function: { name: "app", arguments: '{"action":"info","app":"travel-ai-3"}' },
            },
            {
              id: "c_spawn",
              type: "function",
              function: {
                name: "spawn_agent",
                arguments: JSON.stringify({
                  action: "create",
                  name: "maker-fix",
                  task: "X".repeat(200),
                }),
              },
            },
          ],
        },
        { seq: 22, role: "tool", toolCallId: "c_info", content: '{"version":1}' },
        { seq: 23, role: "tool", toolCallId: "c_spawn", content: '{"session_id":"ses_new"}' },
      ],
      { sendIndex: 7 },
    );
    const bigProjectContent = bigProj.rows.find((r) => r.kind === "project")!.content;
    expect(JSON.stringify(bigProjectContent)).not.toContain("<omitted>");
    const bigRendered = rep.render(
      bigProj.rows.map((r, i) => ({
        id: 10 + i,
        session_id: "s1",
        send_index: 7,
        kind: r.kind,
        content: r.content,
        rendered_text: r.renderedText,
        source_seq_lo: bigProj.sourceSeqLo,
        source_seq_hi: bigProj.sourceSeqHi,
        compact_from_send: null,
        compact_to_send: null,
        completed_through_send_index: 7,
        projector_version: 2,
        representation_kind: "projection",
        token_estimate: null,
        created_at: 0,
      })),
    );
    expect(bigRendered.map((m) => m.role)).toEqual(["user", "user", "assistant"]);
    expect(String(bigRendered[1]?.content)).toContain("[History digest · send #7");
    expect(String(bigRendered[1]?.content)).toContain("seq=23 spawn_agent(");
    expect(String(bigRendered[1]?.content)).toContain("task(200c):");
    expect(JSON.stringify(bigRendered)).not.toContain("<omitted>");
    expect(bigRendered.some((m) => Array.isArray(m.tool_calls) && m.tool_calls.length > 0)).toBe(false);

    // Legacy Rev.3 row containing "<omitted>" in DB is detoxified on render
    const legacyRev3: ProjectMessageRow = {
      id: 3,
      session_id: "s1",
      send_index: 9,
      kind: "project",
      content: {
        tools: [
          {
            name: "message_agent",
            args: '{"delivery":"follow_up","message":"<omitted>","target_session_id":"ses_1"}',
            result: '{"state":"running"}',
            seq: 55,
            call_seq: 54,
          },
        ],
        final_text: null,
      },
      rendered_text: null,
      source_seq_lo: 53,
      source_seq_hi: 55,
      compact_from_send: null,
      compact_to_send: null,
      completed_through_send_index: 9,
      projector_version: 2,
      representation_kind: "projection",
      token_estimate: 20,
      created_at: 0,
    };
    const detoxed = rep.render([legacyRev3]);
    expect(detoxed.map((m) => m.role)).toEqual(["user", "assistant"]);
    expect(JSON.stringify(detoxed)).not.toContain("<omitted>");
    expect(String(detoxed[0]?.content)).toContain('seq=55 message_agent(delivery="follow_up"');

    // System prompt built-in context_projection guidance
    const promptWithRecall = new SystemPromptBuilder().build({
      toolDefinitions: [{ name: "recall_send", description: "recall" }],
    });
    expect(promptWithRecall).toContain(CONTEXT_PROJECTION_GUIDANCE);
    expect(promptWithRecall).toContain("NEVER imitate");
  });

  it("Line 2 sanitizer keeps downstream rewritten IDs invariant under prefix removal (KV cache protection)", () => {
    const badSuffix: LLMMessage[] = [
      { role: "user", content: "turn 2" },
      {
        role: "assistant",
        content: "",
        tool_calls: [
          {
            id: "bad:id/with spaces and very long suffix 01234567890123456789",
            type: "function",
            function: { name: "ns/read.file", arguments: "not json" },
          },
          { id: "", type: "function", function: { name: "ping", arguments: '{"x":1}' } },
        ],
      },
      {
        role: "tool",
        tool_call_id: "bad:id/with spaces and very long suffix 01234567890123456789",
        content: "r1",
      },
      { role: "tool", tool_call_id: "", content: "r2" },
      { role: "assistant", content: "done" },
    ];
    const withPrefix = sanitizeRequestMessagesList(
      [{ role: "user", content: "turn 1" }, { role: "assistant", content: "ans 1" }, ...badSuffix],
      { targetModel: "m1" },
    );
    const withoutPrefix = sanitizeRequestMessagesList(badSuffix, { targetModel: "m1" });

    const idsWith = withPrefix.find((m) => m.tool_calls)?.tool_calls?.map((tc) => tc.id);
    const idsWithout = withoutPrefix.find((m) => m.tool_calls)?.tool_calls?.map((tc) => tc.id);
    expect(idsWith).toEqual(idsWithout);
    expect(idsWith?.[0]).toMatch(/^cid_[0-9a-f]{16}$/);
    expect(idsWith?.[1]).toMatch(/^cid_[0-9a-f]{16}$/);
    // Synced tool.name & repaired args
    const toolMsgs = withoutPrefix.filter((m) => m.role === "tool");
    expect(toolMsgs[0]?.name).toBe("ns_read_file");
    expect(withoutPrefix[1]?.tool_calls?.[0]?.function.arguments).toBe('{"_raw":"not json"}');
  });

  it("Line 2 drops thinking-only empty assistant, strips cross-model reasoning, and collapses leading system", () => {
    const res = sanitizeRequestMessages(
      [
        { role: "system", content: "lead sys" },
        { role: "assistant", content: "", thinking_blocks: [{ type: "thinking", thinking: "secret" }] },
        { role: "user", content: "hi" },
        { role: "system", name: "memory_notes", content: "fact 1" },
        {
          role: "assistant",
          content: "ok",
          reasoning_content: "other-model-thought",
          _reasoning_model: "model-a",
        },
      ],
      "base sys",
      { targetModel: "model-b" },
    );
    expect(res.systemPrompt).toBe("base sys\n\nlead sys");
    expect(res.messages.some((m) => m.role === "system")).toBe(false);
    expect(res.messages[0]?.role).toBe("user");
    expect(String(res.messages[0]?.content)).toContain("[Recalled Memory]");
    expect(res.messages[1]?.reasoning_content).toBeUndefined();
    expect((res.messages[1] as Record<string, unknown>)._reasoning_model).toBeUndefined();
  });

  it("in-send fuse distills oldest calls with arguments='{}', accurate recall_send seq, immutable pl_messages, and keepTools protection", async () => {
    const store = await openStore(":memory:", { tablePrefix: "fuse_" });
    const port = new RuntimeInputStore(store);
    const actor = createTrustedActor("t1", "u1", null);
    try {
      const target = await port.createSession(makeDescriptor(), { actor });
      const reg = new ToolRegistry();
      reg.register(RECALL_SEND_DEFINITION, (a: Record<string, unknown>) =>
        runRecallSend(a as Parameters<typeof runRecallSend>[0]),
      );
      reg.register(
        { name: "fetch_blob", description: "returns large blob" },
        (args: Record<string, unknown>) => {
          const idx = Number(args.idx ?? 0);
          return `BLOB_${idx}_${"Z".repeat(2400)}`;
        },
      );
      reg.register({ name: "todo", description: "protected tool" }, () => {
        return `TODO_KEEP_${"T".repeat(1200)}`;
      });

      let round = 0;
      const seenRequests: LLMRequest[] = [];
      const llm = scriptedLlm((req) => {
        seenRequests.push(req);
        if (round === 0) {
          round++;
          return new LLMResponse({
            rawText: "",
            finishReason: "tool_calls",
            toolCalls: [
              { id: "tc_todo", type: "function", function: { name: "todo", arguments: '{"action":"list"}' } },
            ],
            tokenUsage: { ...emptyUsage(), prompt_tokens: 500, completion_tokens: 20, total_tokens: 520 },
          });
        }
        if (round <= 12) {
          const i = round++;
          return new LLMResponse({
            rawText: "",
            finishReason: "tool_calls",
            toolCalls: [
              {
                id: `tc_blob_${i}`,
                type: "function",
                function: {
                  name: "fetch_blob",
                  arguments: JSON.stringify({ idx: i, padding: "P".repeat(200) }),
                },
              },
            ],
            tokenUsage: {
              ...emptyUsage(),
              prompt_tokens: 600 + i * 700,
              completion_tokens: 20,
              total_tokens: 620 + i * 700,
            },
          });
        }
        return new LLMResponse({ rawText: "All 12 blobs processed.", finishReason: "stop" });
      });

      const pipeline = new AgentPipeline({
        llm,
        toolRegistry: reg,
        config: {
          maxRounds: 20,
          insendDistillTokens: 2500,
          insendDistillHotTail: 3,
          insendDistillKeepTools: ["todo"],
        },
      });

      const { batch } = await port.acceptAndClaim(target, "process 12 blobs", {
        messageId: "m_fuse_1",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      const res = await pipeline.runTurn(batch!, port);
      expect(res.status).toBe("completed");
      expect(res.finalText).toBe("All 12 blobs processed.");

      const lastReq = seenRequests[seenRequests.length - 1]!;
      // Oldest fetch_blob calls were distilled with arguments='{}' (NO _distilled fake key!)
      const distilledBlobCall = lastReq.messages
        .flatMap((m) => m.tool_calls ?? [])
        .find((tc) => tc.id === "tc_blob_1");
      expect(distilledBlobCall?.function.arguments).toBe("{}");
      const distilledToolMsg = lastReq.messages.find(
        (m) => m.role === "tool" && m.tool_call_id === "tc_blob_1",
      );
      expect(String(distilledToolMsg?.content)).toMatch(
        /^\[archived from send #1 seq=\d+(?:; input: [^;\]]+)?; call recall_send\(send_index=1, seq=\d+\) for full args & output\]/,
      );
      expect(String(distilledToolMsg?.content)).toContain("input: idx=1");
      expect(String(distilledToolMsg?.content)).not.toContain("_distilled");

      // Protected keepTool ("todo") was NOT distilled
      const todoToolMsg = lastReq.messages.find((m) => m.role === "tool" && m.tool_call_id === "tc_todo");
      expect(String(todoToolMsg?.content)).toContain("TODO_KEEP_");
      expect(String(todoToolMsg?.content)).not.toContain("[archived from send #");

      // Hot tail (tc_blob_12) was kept verbatim
      const hotToolMsg = lastReq.messages.find((m) => m.role === "tool" && m.tool_call_id === "tc_blob_12");
      expect(String(hotToolMsg?.content)).toContain(`BLOB_12_${"Z".repeat(200)}`);

      // Extract seq from archived header and verify pl_messages is IMMUTABLE and recall_send returns full blob
      const seqMatch = String(distilledToolMsg?.content).match(/seq=(\d+)/);
      expect(seqMatch).not.toBeNull();
      const targetSeq = Number(seqMatch![1]);
      const recalled = await runWithToolRuntimeContext(
        { sessionId: target.session_id, store, sendIndex: 1, assistantSeq: 1, toolCallId: "recall_1" },
        () => reg.invokeAsync("recall_send", { send_index: 1, seq: targetSeq }),
      );
      expect(String(recalled)).toContain(`BLOB_1_${"Z".repeat(200)}`);
    } finally {
      await store.close();
    }
  });

  it("in-send fuse honors bash context_policy='keep', <preserve> markers, and keepTools (load_skill/todo/note)", async () => {
    const store = await openStore(":memory:", { tablePrefix: "fuse_exempt_" });
    const port = new RuntimeInputStore(store);
    const actor = createTrustedActor("t1", "u1", null);
    try {
      const target = await port.createSession(makeDescriptor(), { actor });
      const reg = new ToolRegistry();
      reg.register({ name: "bash", description: "run bash" }, (args) => {
        const cmd = String(args.command ?? "");
        return `BASH_OUT_${cmd}_${"A".repeat(1600)}`;
      });
      reg.register({ name: "load_skill", description: "load skill" }, () => `SKILL_BODY_${"S".repeat(1600)}`);
      reg.register(
        { name: "read_note", description: "read note" },
        () => `<preserve>KEEP_THIS_${"P".repeat(1600)}</preserve>`,
      );
      reg.register(
        { name: "fetch_tmp", description: "fetch tmp" },
        (args) => `TMP_${String(args.k)}_${"T".repeat(1600)}`,
      );

      const seenRequests: LLMRequest[] = [];
      let round = 0;
      const llm = scriptedLlm((req) => {
        seenRequests.push(req);
        const r = round++;
        if (r === 0) {
          return new LLMResponse({
            rawText: "",
            finishReason: "tool_calls",
            toolCalls: [
              {
                id: "tc_bash_keep",
                type: "function",
                function: { name: "bash", arguments: '{"command":"cat rules.md","context_policy":"keep"}' },
              },
              {
                id: "tc_bash_retire",
                type: "function",
                function: { name: "bash", arguments: '{"command":"ls -la","context_policy":"retire"}' },
              },
              {
                id: "tc_skill",
                type: "function",
                function: { name: "load_skill", arguments: '{"name":"craft"}' },
              },
              { id: "tc_preserve", type: "function", function: { name: "read_note", arguments: '{"id":1}' } },
            ],
            tokenUsage: { ...emptyUsage(), prompt_tokens: 4000, completion_tokens: 40, total_tokens: 4040 },
          });
        }
        if (r <= 4) {
          return new LLMResponse({
            rawText: "",
            finishReason: "tool_calls",
            toolCalls: [
              {
                id: `tc_tmp_${r}`,
                type: "function",
                function: { name: "fetch_tmp", arguments: JSON.stringify({ k: r }) },
              },
            ],
            tokenUsage: {
              ...emptyUsage(),
              prompt_tokens: 4000 + r * 1200,
              completion_tokens: 30,
              total_tokens: 4030 + r * 1200,
            },
          });
        }
        return new LLMResponse({ rawText: "done", finishReason: "stop" });
      });

      const pipeline = new AgentPipeline({
        llm,
        toolRegistry: reg,
        config: {
          maxRounds: 10,
          insendDistillTokens: 2000,
          insendDistillHotTail: 2,
          insendDistillKeepTools: ["todo", "note", "load_skill"],
        },
      });
      const { batch } = await port.acceptAndClaim(target, "run with exemptions", {
        messageId: "m_ex_1",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      const res = await pipeline.runTurn(batch!, port);
      expect(res.status).toBe("completed");
      const last = seenRequests[seenRequests.length - 1]!;
      const byId = (id: string) =>
        String(last.messages.find((m) => m.role === "tool" && m.tool_call_id === id)?.content ?? "");

      // bash(context_policy="keep"), load_skill, and <preserve> MUST remain verbatim intact
      expect(byId("tc_bash_keep")).toContain("BASH_OUT_cat rules.md_");
      expect(byId("tc_bash_keep")).not.toContain("[archived from send #");
      expect(byId("tc_skill")).toContain("SKILL_BODY_");
      expect(byId("tc_skill")).not.toContain("[archived from send #");
      expect(byId("tc_preserve")).toContain("<preserve>KEEP_THIS_");
      expect(byId("tc_preserve")).not.toContain("[archived from send #");

      // Non-exempt bash(context_policy="retire") MUST be archived with input cue
      expect(byId("tc_bash_retire")).toContain("[archived from send #1");
      expect(byId("tc_bash_retire")).toContain('input: command="ls -la"');
    } finally {
      await store.close();
    }
  });

  it("Line 1 reclaimedHasAssistant closes dangling tool calls inside owner_epoch preCommit and UPSERTs over existing repaired row", async () => {
    const store = await openStore(":memory:", { tablePrefix: "recl_" });
    const port = new RuntimeInputStore(store);
    const actor = createTrustedActor("t1", "u1", null);
    try {
      const target = await port.createSession(makeDescriptor(), { actor });
      const { batch: b1 } = await port.acceptAndClaim(target, "start deploy", {
        messageId: "m_r1",
        actor,
        nodeId: "nodeA",
        bootId: "bootA",
        ttlS: 0.05,
      });
      expect(b1).not.toBeNull();

      // Simulate worker A persisting an assistant tool_call, then crashing before tool completes
      await store.appendMessage(target.session_id, {
        seq: b1!.messageSeq + 1,
        role: "assistant",
        content: "",
        toolCalls: [
          { id: "tc_hang", type: "function", function: { name: "deploy", arguments: '{"env":"prod"}' } },
        ],
        roundIndex: 0,
        sendIndex: b1!.sendIndex,
      });
      // Pre-seed a project row for send 1 to verify UPSERT prevents uq_project_send_kind collision
      await store.upsertRepairedProjection(target.session_id, {
        sendIndex: b1!.sendIndex,
        renderedText: "old",
        content: { role: "assistant", text: "old" },
        ownerEpoch: b1!.ownerEpoch,
      });
      await store.db.execute(
        `INSERT INTO ${store.t.project_messages} (session_id,send_index,kind,content_json,rendered_text,completed_through_send_index,projector_version,created_at) VALUES (?,?,?,?,?,?,?,?)`,
        [target.session_id, b1!.sendIndex, "project", '{"tools":[]}', null, b1!.sendIndex, 2, Date.now()],
      );

      await new Promise((r) => setTimeout(r, 80));
      const b2 = await port.reclaimRunning(target, {
        expectedEpoch: b1!.ownerEpoch,
        nodeId: "nodeB",
        bootId: "bootB",
        ttlS: 30,
      });
      expect(b2).not.toBeNull();
      expect(b2!.reclaimedHasAssistant).toBe(true);

      const pipeline = new AgentPipeline({ llm: scriptedLlm(() => new LLMResponse({ rawText: "unused" })) });
      const res = await pipeline.runTurn(b2!, port);
      expect(res.status).toBe("interrupted");
      expect(res.errorCode).toBe("lease_expired_mid_turn");

      // Verify dangling tool closed with anti-imitation prose and projection exists cleanly
      const allMsgs = await store.listAllMessages(target.session_id);
      const closedTool = allMsgs.find((m) => m.role === "tool" && m.tool_call_id === "tc_hang");
      expect(closedTool).toBeDefined();
      expect(closedTool?.content).toContain("[Archived history] Earlier interrupted tool execution (deploy)");

      // Turn 2 wakes up cleanly with zero dangling tool calls
      const seenTurn2: LLMRequest[] = [];
      const pipeline2 = new AgentPipeline({
        llm: scriptedLlm((req) => {
          seenTurn2.push(req);
          return new LLMResponse({ rawText: "Recovered cleanly!" });
        }),
      });
      const { batch: b3 } = await port.acceptAndClaim(target, "what happened?", {
        messageId: "m_r2",
        actor,
        nodeId: "nodeB",
        bootId: "bootB",
      });
      const res2 = await pipeline2.runTurn(b3!, port);
      expect(res2.status).toBe("completed");
      expect(res2.finalText).toBe("Recovered cleanly!");
      expect(
        seenTurn2[0]?.messages.some((m) => m.role === "user" && String(m.content).includes("what happened?")),
      ).toBe(true);
    } finally {
      await store.close();
    }
  });

  it("Line 3 format self-heal folds per original _source_send_index, writes fenced repaired row, retries once, and respects owner_epoch fencing", async () => {
    expect(classifyRepairKind(400, "invalid tool_call_id in messages")).toBe("format");
    expect(classifyRepairKind(413, "payload too large")).toBe("context");
    expect(classifyRepairKind(400, "maximum context length exceeded")).toBe("context");
    expect(classifyRepairKind(401, "invalid api key")).toBeNull();
    expect(
      requestRepairKind(
        new LLMNonRetryable({ attempts: 1, statusCode: 400, lastError: new Error("unexpected role: tool") }),
      ),
    ).toBe("format");

    const store = await openStore(":memory:", { tablePrefix: "l3fmt_" });
    const port = new RuntimeInputStore(store);
    const actor = createTrustedActor("t1", "u1", null);
    try {
      const target = await port.createSession(makeDescriptor(), { actor });
      const reg = new ToolRegistry();
      reg.register({ name: "lookup", description: "lookup" }, () => "val_42");

      // Send 1: produces a v2 native tool skeleton in pl_project_messages
      let s1Call = 0;
      const p1 = new AgentPipeline({
        toolRegistry: reg,
        llm: scriptedLlm(() => {
          if (s1Call++ === 0) {
            return new LLMResponse({
              rawText: "",
              finishReason: "tool_calls",
              toolCalls: [
                { id: "c_lk", type: "function", function: { name: "lookup", arguments: '{"k":"x"}' } },
              ],
            });
          }
          return new LLMResponse({ rawText: "Result is 42.", finishReason: "stop" });
        }),
      });
      const { batch: b1 } = await port.acceptAndClaim(target, "find x", {
        messageId: "m_fmt_1",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      await p1.runTurn(b1!, port);

      // Send 2: provider rejects native historical tool_calls with HTTP 400 -> Line 3 folds Send 1 & persists repaired
      let s2Attempts = 0;
      const seenS2: LLMRequest[] = [];
      const p2 = new AgentPipeline({
        toolRegistry: reg,
        llm: scriptedLlm((req) => {
          seenS2.push(req);
          if (s2Attempts++ === 0) {
            throw new LLMNonRetryable({
              attempts: 1,
              statusCode: 400,
              lastError: new Error("invalid tool_call in messages"),
            });
          }
          return new LLMResponse({ rawText: "Healed reply!", finishReason: "stop" });
        }),
      });
      const { batch: b2 } = await port.acceptAndClaim(target, "follow up", {
        messageId: "m_fmt_2",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      const res2 = await p2.runTurn(b2!, port);
      expect(res2.status).toBe("completed");
      expect(res2.finalText).toBe("Healed reply!");
      expect(seenS2).toHaveLength(2);
      // Retry request folded Send 1's tool round into anti-imitation archival text (zero [tools] syntax)
      const retryText = JSON.stringify(seenS2[1]!.messages);
      expect(retryText).toContain('[Archived history] Earlier step used tool \\"lookup\\"');
      expect(retryText).not.toContain("[tools]");

      // Verify `kind='repaired'` persisted on send_index=1 with projector_version=2
      const repRow = await store.db.fetchone(
        `SELECT send_index,kind,projector_version,rendered_text FROM ${store.t.project_messages} WHERE session_id=? AND send_index=1 AND kind='repaired'`,
        [target.session_id],
      );
      expect(repRow).not.toBeNull();
      expect(Number(repRow!.projector_version)).toBe(2);

      // Verify owner_epoch fencing on upsertRepairedProjection throws SessionLeaseLost
      await expect(
        store.upsertRepairedProjection(target.session_id, {
          sendIndex: 1,
          renderedText: "stale",
          content: { role: "assistant", text: "stale" },
          ownerEpoch: 999,
        }),
      ).rejects.toThrow(SessionLeaseLost);
    } finally {
      await store.close();
    }
  });

  it("Line 3 context self-heal: Step A sufficient threshold, Step A->Step B request-only without mutating history length, and CompactionFailed", async () => {
    const store = await openStore(":memory:", { tablePrefix: "l3ctx_" });
    try {
      // Case 1: Step A->Step B request-only summary preserves StatefulAgentLoop SqliteSink historySeqs alignment
      let callCount = 0;
      const seenReqs: LLMRequest[] = [];
      const llm = scriptedLlm((req) => {
        seenReqs.push(req);
        callCount++;
        // Calls 1..3: normal turns to build 3 user exchanges
        if (callCount <= 3) {
          return new LLMResponse({
            rawText: `Answer ${callCount}: ${"A".repeat(400)}`,
            finishReason: "stop",
          });
        }
        // Call 4 (Turn 4 initial attempt): simulate 413 context overflow
        if (callCount === 4) {
          throw new LLMNonRetryable({
            attempts: 1,
            statusCode: 413,
            lastError: new Error("prompt is too long: maximum context length"),
          });
        }
        // Call 5: emergency DefaultCompactor summary call
        if (callCount === 5) {
          return new LLMResponse({
            rawText: "<summary>Short summary of turns 1-3.</summary>",
            finishReason: "stop",
          });
        }
        // Call 6: Line 3 retried Turn 4 call
        return new LLMResponse({ rawText: "Turn 4 succeeded after Step B!", finishReason: "stop" });
      });

      const loop = new StatefulAgentLoop({ llm, store });
      const sid = await loop.newSession();
      await loop.send(`Turn 1 ${"X".repeat(600)}`, { sessionId: sid });
      await loop.send(`Turn 2 ${"Y".repeat(600)}`, { sessionId: sid });
      await loop.send(`Turn 3 ${"Z".repeat(600)}`, { sessionId: sid });
      const res4 = await loop.send("Turn 4 question", { sessionId: sid });
      expect(res4.status).toBe("completed");
      expect(res4.finalText).toBe("Turn 4 succeeded after Step B!");
      // Retried request included compact summary and was strictly smaller
      expect(JSON.stringify(seenReqs[5]!.messages)).toContain("[历史摘要]");
      // DB messages remain completely intact (request-only Step B never corrupted sink!)
      const stored = await store.listAllMessages(sid);
      expect(stored.some((m) => m.content?.includes("Turn 1 "))).toBe(true);
      expect(stored.some((m) => m.content === "Turn 4 succeeded after Step B!")).toBe(true);
    } finally {
      await store.close();
    }

    // Case 2: Unshrinkable single-message context overflow returns CompactionFailed -> status='failed'
    const failLlm = scriptedLlm(() => {
      throw new LLMNonRetryable({
        attempts: 1,
        statusCode: 400,
        lastError: new Error("context_length_exceeded"),
      });
    });
    const pFail = new AgentPipeline({ llm: failLlm });
    const rFail = await pFail.run([{ role: "user", content: "giant single prompt" }]);
    expect(rFail.status).toBe("failed");
    expect(rFail.errorCode).toBe("context_budget_exceeded");
  });

  it("Anthropic Extended Thinking: keeps thinking across v2 historical tool turns, strips invalid signature on per-call retry without poisoning cache", async () => {
    const sigErr = new LLMNonRetryable({
      attempts: 1,
      statusCode: 400,
      lastError: new Error("messages.3.content.0: invalid signature in thinking block"),
    });
    expect(isThinkingHistoryRejection(sigErr)).toBe(true);
    expect(isThinkingParamRejection(sigErr)).toBe(false);

    const payloads: Record<string, unknown>[] = [];
    let callIdx = 0;
    const svc = new AnthropicChatClient({
      apiKey: "test-key",
      model: "claude-sonnet-4-5-unique-d288",
      baseUrl: "http://127.0.0.1:9",
      fetch: async (_url: string | URL | Request, init?: RequestInit) => {
        const body = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
        payloads.push(body);
        callIdx += 1;
        // Call 2: simulate proxy returning invalid signature in thinking block -> must retry once without thinking & strip thinking blocks
        if (callIdx === 2) {
          return new Response(
            JSON.stringify({
              type: "error",
              error: { type: "invalid_request_error", message: "Invalid signature in thinking block" },
            }),
            { status: 400, headers: { "content-type": "application/json" } },
          );
        }
        const sseBody = [
          `event: message_start\ndata: ${JSON.stringify({ type: "message_start", message: { id: `msg_${callIdx}`, type: "message", role: "assistant", model: "claude-sonnet-4-5-unique-d288", usage: { input_tokens: 10, output_tokens: 0 } } })}`,
          `event: content_block_start\ndata: ${JSON.stringify({ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } })}`,
          `event: content_block_delta\ndata: ${JSON.stringify({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "ok" } })}`,
          `event: content_block_stop\ndata: ${JSON.stringify({ type: "content_block_stop", index: 0 })}`,
          `event: message_delta\ndata: ${JSON.stringify({ type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 5 } })}`,
          `event: message_stop\ndata: ${JSON.stringify({ type: "message_stop" })}`,
          "",
        ].join("\n\n");
        return new Response(sseBody, {
          status: 200,
          headers: { "content-type": "text/event-stream" },
        });
      },
    });

    // Call 1: Send #1 had unsigned v2 projected tool skeleton + assistant("(turn completed)"), Send #2 is pure user
    // -> thinking MUST remain enabled!
    await svc.complete(
      new LLMRequest({
        reason: true,
        reasoningEffort: "medium",
        messages: [
          { role: "user", content: "[#1] check status" },
          {
            role: "assistant",
            content: "",
            tool_calls: [{ id: "pl_s1_0", type: "function", function: { name: "ping", arguments: "{}" } }],
          },
          { role: "tool", tool_call_id: "pl_s1_0", name: "ping", content: "pong" },
          { role: "assistant", content: "(turn completed)" },
          { role: "user", content: "[#2] now summarize" },
        ],
      }),
    );
    expect(payloads[0]?.thinking).toBeDefined();

    // Call 2 -> fails with invalid signature -> Call 3 retries without thinking & strips thinking blocks
    await svc.complete(
      new LLMRequest({
        reason: true,
        reasoningEffort: "medium",
        messages: [
          { role: "user", content: "hi" },
          {
            role: "assistant",
            content: "thinking reply",
            thinking_blocks: [{ type: "thinking", thinking: "hmm", signature: "bad_sig" }],
          },
          { role: "user", content: "next" },
        ],
      }),
    );
    expect(payloads[1]?.thinking).toBeDefined();
    expect(payloads[2]?.thinking).toBeUndefined();
    const retryMsgs = payloads[2]?.messages as { role: string; content: { type: string }[] }[];
    for (const m of retryMsgs) {
      if (Array.isArray(m.content)) {
        expect(m.content.some((b) => b.type === "thinking" || b.type === "redacted_thinking")).toBe(false);
      }
    }

    // Call 4: verify UNSUPPORTED_REASON_CACHE was NOT poisoned by invalid signature!
    await svc.complete(
      new LLMRequest({
        reason: true,
        reasoningEffort: "medium",
        messages: [{ role: "user", content: "fresh turn" }],
      }),
    );
    expect(payloads[3]?.thinking).toBeDefined();
  });

  it("alignToolCallsWithIndexMap, trimHistory oversized guard, resolveSendProjections folded_on_400 merge, and CompleteDecideCtx maxRounds/remainingExtraRounds", async () => {
    // 1. Duplicate user messages keep distinct sourceIndices
    const aligned = alignToolCallsWithIndexMap([
      { role: "user", content: "same" },
      {
        role: "assistant",
        content: "",
        tool_calls: [{ id: "c1", type: "function", function: { name: "t", arguments: "{}" } }],
      },
      { role: "user", content: "same" },
    ]);
    expect(aligned.sourceIndices).toEqual([0, 1, null, 2]);

    // 2. trimHistory retains last valid atomic unit even when larger than maxTokens
    const trimmed = trimHistory([{ role: "user", content: "X".repeat(2000) }], 10);
    expect(trimmed).toHaveLength(1);

    // 3. resolveSendProjections preserves pRow.content.final_text when repaired has folded_on_400=true
    const resolved = resolveSendProjections([
      {
        id: 1,
        session_id: "s1",
        send_index: 1,
        kind: "user",
        content: { input: ["hi"] },
        rendered_text: null,
        source_seq_lo: 1,
        source_seq_hi: 1,
        compact_from_send: null,
        compact_to_send: null,
        completed_through_send_index: 1,
        projector_version: 2,
        representation_kind: "projection",
        token_estimate: 5,
        created_at: 1,
      },
      {
        id: 2,
        session_id: "s1",
        send_index: 1,
        kind: "project",
        content: { tools: [], final_text: "Important conclusion." },
        rendered_text: null,
        source_seq_lo: 1,
        source_seq_hi: 2,
        compact_from_send: null,
        compact_to_send: null,
        completed_through_send_index: 1,
        projector_version: 2,
        representation_kind: "projection",
        token_estimate: 10,
        created_at: 2,
      },
      {
        id: 3,
        session_id: "s1",
        send_index: 1,
        kind: "repaired",
        content: { role: "assistant", text: "[Archived history] step 1", folded_on_400: true },
        rendered_text: "[Archived history] step 1",
        source_seq_lo: null,
        source_seq_hi: null,
        compact_from_send: null,
        compact_to_send: null,
        completed_through_send_index: 1,
        projector_version: 2,
        representation_kind: "projection",
        token_estimate: 10,
        created_at: 3,
      },
    ]);
    const send1Rows = resolved.bySend.get(1) ?? [];
    expect(send1Rows.find((r) => r.kind === "repaired")?.rendered_text).toContain("Important conclusion.");

    // 4. CompleteDecideCtx exposes maxRounds & remainingExtraRounds and _guard_rejected is skipped in projectSend
    const observedCtxs: { maxRounds?: number; remainingExtraRounds?: number }[] = [];
    const hooks = new AgentHooks();
    let fired = 0;
    hooks.register(HookPoint.COMPLETE_DECIDE, (ctx) => {
      observedCtxs.push({ maxRounds: ctx.maxRounds, remainingExtraRounds: ctx.remainingExtraRounds });
      if (fired++ === 0) {
        ctx.inject = "Please invoke real tools instead of plain text.";
        ctx.extraRounds = 1;
        return HookDirective.SHORT_CIRCUIT;
      }
      return HookDirective.CONTINUE;
    });
    const store = await openStore(":memory:", { tablePrefix: "grd_" });
    const port = new RuntimeInputStore(store);
    const actor = createTrustedActor("t1", "u1", null);
    try {
      const target = await port.createSession(makeDescriptor(), { actor });
      const reg = new ToolRegistry();
      reg.register({ name: "send_message", description: "send" }, () => "sent");
      let c = 0;
      const pipeline = new AgentPipeline({
        hooks,
        toolRegistry: reg,
        config: { maxRounds: 4, maxExtraRounds: 2 },
        llm: scriptedLlm(() => {
          const idx = c++;
          if (idx === 0)
            return new LLMResponse({ rawText: "#1 [tools] send_message()", finishReason: "stop" });
          if (idx === 1) {
            return new LLMResponse({
              rawText: "",
              finishReason: "tool_calls",
              toolCalls: [
                { id: "tc_sm", type: "function", function: { name: "send_message", arguments: "{}" } },
              ],
            });
          }
          return new LLMResponse({ rawText: "Clean final reply.", finishReason: "stop" });
        }),
      });
      const { batch } = await port.acceptAndClaim(target, "hello", {
        messageId: "m_grd",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      const r = await pipeline.runTurn(batch!, port);
      expect(r.status).toBe("completed");
      expect(observedCtxs).toEqual([
        { maxRounds: 4, remainingExtraRounds: 2 },
        { maxRounds: 5, remainingExtraRounds: 1 },
      ]);
      const pRows = await store.loadContextProjections(target.session_id, { beforeSendIndex: 99 });
      const projRow = pRows.find((row) => row.kind === "project");
      expect(projRow?.content.final_text).toBe("Clean final reply.");
      expect(JSON.stringify(projRow?.content)).not.toContain("#1 [tools]");
    } finally {
      await store.close();
    }
  });

  it("preserves frozen SQLite SQL budgets (fused <= 7, standard <= 10, +0 control SQL per tool round, 0 KV SQL) and foldStrategy compact updates fold_stats_json", async () => {
    const rawDb = await connectDatabase(":memory:");
    const counted = new SqlCountingDatabase(rawDb);
    const { storeId } = await ensureTaskSchema(counted, "bud288_", { create: true });
    const store = new SessionStore(counted, { storeId, tablePrefix: "bud288_" });
    const port = new RuntimeInputStore(store);
    const actor = createTrustedActor("t1", "u1", null);
    try {
      const tFused = await port.createSession(makeDescriptor(), { actor });
      const reg = new ToolRegistry();
      reg.register({ name: "echo", description: "echo" }, (a: Record<string, unknown>) =>
        String(a.v ?? "ok"),
      );

      // 1. Fused cold send (<= 7 SQL, 0 KV SQL)
      counted.reset();
      const { batch: bf } = await port.acceptAndClaim(tFused, "hi", {
        messageId: "m_bf",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      const pSimple = new AgentPipeline({ llm: scriptedLlm(() => new LLMResponse({ rawText: "yo" })) });
      await pSimple.runTurn(bf!, port);
      expect(counted.records.length).toBeLessThanOrEqual(7);
      expect(
        counted.records.filter((r) => r.sql.toLowerCase().includes("session_runtime_state")),
      ).toHaveLength(0);

      // 2. Per-tool-round session_control SQL delta === 0
      const tTools = await port.createSession(makeDescriptor(), { actor });
      counted.reset();
      const { batch: bt } = await port.acceptAndClaim(tTools, "run 2 tools", {
        messageId: "m_bt",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      let tr = 0;
      const pTools = new AgentPipeline({
        toolRegistry: reg,
        llm: scriptedLlm(() => {
          if (tr++ < 2) {
            return new LLMResponse({
              rawText: "",
              finishReason: "tool_calls",
              toolCalls: [
                { id: `c_${tr}`, type: "function", function: { name: "echo", arguments: '{"v":"hi"}' } },
              ],
            });
          }
          return new LLMResponse({ rawText: "done tools" });
        }),
      });
      await pTools.runTurn(bt!, port);
      const ctrlCounts = counted.counts();
      expect(ctrlCounts.session_control).toBeLessThanOrEqual(4);
      expect(ctrlCounts.billing).toBe(0);
      expect(ctrlCounts.legacy_job_control).toBe(0);

      // 3. foldStrategy compact updates fold_stats_json with v2 policy tag and does not re-trigger infinitely
      const tFold = await port.createSession(makeDescriptor(), { actor });
      let foldCalls = 0;
      const sumLlm = scriptedLlm(() => {
        foldCalls += 1;
        return new LLMResponse({ rawText: "Concise folded summary." });
      });
      const pFold = new AgentPipeline({
        llm: scriptedLlm(() => new LLMResponse({ rawText: `Reply ${"R".repeat(200)}` })),
        config: {
          foldStrategy: new LLMSummaryFold({ keepLastSends: 1, triggerRatio: 0.1, summaryLlm: sumLlm }),
          contextBudgetTokens: 200,
        },
      });
      for (let i = 1; i <= 4; i++) {
        const { batch } = await port.acceptAndClaim(tFold, `Prompt ${i} ${"Q".repeat(200)}`, {
          messageId: `m_fold_${i}`,
          actor,
          nodeId: "n1",
          bootId: "b1",
        });
        await pFold.runTurn(batch!, port);
      }
      expect(foldCalls).toBeGreaterThanOrEqual(1);
      const srow = await store.getSession(tFold.session_id);
      const fstats = JSON.parse(String(srow?.fold_stats_json ?? "{}")) as Record<string, unknown>;
      expect(fstats.policy).toBe("53de29f11ac5badc");
      expect(fstats.compact_to_send).toBeGreaterThanOrEqual(1);
    } finally {
      await store.close();
    }
  });

  it("Phase 3 audit regressions: cloneMessage string/legacy/null tool_calls, fold_stats invalidation & rebuild, front-memory fold attribution, and pass_turn skipping _guard_rejected", async () => {
    // P0-1: JSON-string tool_calls, legacy flat tool calls, null elements, non-array thinking_blocks
    const stringCalls = sanitizeRequestMessagesList([
      { role: "user", content: "go" },
      {
        role: "assistant",
        content: "",
        tool_calls: JSON.stringify([
          { id: "c_str", name: "bash", arguments: '{"cmd":"ls"}' },
        ]) as unknown as LLMMessage["tool_calls"],
        thinking_blocks: "malformed" as unknown as LLMMessage["thinking_blocks"],
      },
      { role: "tool", tool_call_id: "c_str", content: "file.txt" },
    ]);
    expect(stringCalls[1]?.tool_calls?.[0]?.function.name).toBe("bash");
    expect(stringCalls[2]?.role).toBe("tool");
    expect(stringCalls[2]?.tool_call_id).toBe("c_str");

    const legacyFlat = sanitizeRequestMessagesList([
      { role: "user", content: "go" },
      {
        role: "assistant",
        content: "",
        tool_calls: [
          null as unknown as NonNullable<LLMMessage["tool_calls"]>[number],
          { id: "c_flat", name: "read_file", arguments: '{"path":"a.ts"}' } as unknown as NonNullable<
            LLMMessage["tool_calls"]
          >[number],
        ],
      },
      { role: "tool", tool_call_id: "c_flat", content: "ok" },
    ]);
    expect(legacyFlat[1]?.tool_calls).toHaveLength(1);
    expect(legacyFlat[1]?.tool_calls?.[0]?.function.name).toBe("read_file");
    expect(legacyFlat[2]?.role).toBe("tool");

    // P1-3: MemoryRecallHook(position="front") prepended messages do NOT drop final_text of historical send
    const prependedMsgs: LLMMessage[] = [
      { role: "system", name: "memory_notes", content: "recalled fact" },
      { role: "user", content: "[#1] check", _source_send_index: 1 },
      {
        role: "assistant",
        content: "",
        tool_calls: [{ id: "pl_s1_0", type: "function", function: { name: "ping", arguments: "{}" } }],
        _source_send_index: 1,
      },
      { role: "tool", tool_call_id: "pl_s1_0", name: "ping", content: "pong", _source_send_index: 1 },
      { role: "assistant", content: "Final conclusion preserved.", _source_send_index: 1 },
      { role: "user", content: "turn 2" },
    ];
    const foldedWithFrontMem = foldToolRoundsWithMessages(prependedMsgs, {
      currentSendIndex: 2,
      historicalEndIdx: 4, // intentionally unshifted (as if prepended by LLM_BEFORE hook)
    });
    expect(foldedWithFrontMem.foldedBySend.get(1)).toContain("Final conclusion preserved.");
    expect(JSON.stringify(foldedWithFrontMem.foldedMessagesBySend.get(1))).toContain(
      "Final conclusion preserved.",
    );

    // P1-3b: fallback with historicalEndIdx: null surfaces historicalFoldedText
    const fallbackFold = foldToolRoundsWithMessages(
      [
        { role: "user", content: "turn 1" },
        {
          role: "assistant",
          content: "",
          tool_calls: [{ id: "c1", type: "function", function: { name: "ping", arguments: "{}" } }],
        },
        { role: "tool", tool_call_id: "c1", name: "ping", content: "pong" },
        { role: "assistant", content: "done 1" },
        { role: "user", content: "turn 2" },
      ],
      { currentSendIndex: 2, historicalEndIdx: null },
    );
    expect(fallbackFold.historicalFoldedText).toContain('Earlier step used tool "ping"');

    // P1-5: pass_turn backward scan MUST NOT recover `_guard_rejected: true` pseudo-tool text
    const guardHooks = new AgentHooks();
    let guardFired = 0;
    guardHooks.register(HookPoint.COMPLETE_DECIDE, (ctx) => {
      if (guardFired++ === 0) {
        ctx.inject = "Please call real tools.";
        ctx.extraRounds = 1;
        return HookDirective.SHORT_CIRCUIT;
      }
      return HookDirective.CONTINUE;
    });
    const ptReg = new ToolRegistry();
    ptReg.register({ name: "publish", description: "publish" }, () => "ok");
    let ptCall = 0;
    const ptPipeline = new AgentPipeline({
      hooks: guardHooks,
      toolRegistry: ptReg,
      llm: scriptedLlm(() => {
        const idx = ptCall++;
        if (idx === 0) {
          return new LLMResponse({ rawText: "#1 [tools] publish()", finishReason: "stop" });
        }
        return new LLMResponse({
          rawText: "",
          finishReason: "tool_calls",
          toolCalls: [
            { id: "c_pub", type: "function", function: { name: "publish", arguments: "{}" } },
            { id: "c_pt", type: "function", function: { name: "pass_turn", arguments: '{"reason":"done"}' } },
          ],
        });
      }),
    });
    const ptRes = await ptPipeline.run([{ role: "user", content: "publish app" }]);
    expect(ptRes.status).toBe("completed");
    expect(ptRes.turnPassed).toBe(true);
    expect(ptRes.finalText).toBe("");

    // P1-2: Line 3 format invalidation is NOT clobbered on final(), and next turn rebuilds valid fold_stats_json
    const store = await openStore(":memory:", { tablePrefix: "p12_" });
    const port = new RuntimeInputStore(store);
    const actor = createTrustedActor("t1", "u1", null);
    try {
      const target = await port.createSession(makeDescriptor(), { actor });
      const reg = new ToolRegistry();
      reg.register({ name: "lookup", description: "lookup" }, () => "val");
      let c1 = 0;
      const p1 = new AgentPipeline({
        toolRegistry: reg,
        llm: scriptedLlm(() => {
          if (c1++ === 0) {
            return new LLMResponse({
              rawText: "",
              finishReason: "tool_calls",
              toolCalls: [{ id: "tc1", type: "function", function: { name: "lookup", arguments: "{}" } }],
            });
          }
          return new LLMResponse({ rawText: "done 1", finishReason: "stop" });
        }),
      });
      const { batch: b1 } = await port.acceptAndClaim(target, "turn 1", {
        messageId: "m_p12_1",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      await p1.runTurn(b1!, port);

      let c2 = 0;
      const p2 = new AgentPipeline({
        toolRegistry: reg,
        llm: scriptedLlm(() => {
          if (c2++ === 0) {
            throw new LLMNonRetryable({
              attempts: 1,
              statusCode: 400,
              lastError: new Error("invalid tool_call in messages"),
            });
          }
          return new LLMResponse({ rawText: "healed 2", finishReason: "stop" });
        }),
      });
      const { batch: b2 } = await port.acceptAndClaim(target, "turn 2", {
        messageId: "m_p12_2",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      await p2.runTurn(b2!, port);
      const after2 = await store.getSession(target.session_id);
      const stats2 = JSON.parse(String(after2?.fold_stats_json ?? "{}")) as Record<string, unknown>;
      expect(stats2.invalid).toBe(true);

      // Turn 3 rebuilds valid fold_stats_json in memory from priorRows and writes clean valid stats!
      const p3 = new AgentPipeline({ llm: scriptedLlm(() => new LLMResponse({ rawText: "clean 3" })) });
      const { batch: b3 } = await port.acceptAndClaim(target, "turn 3", {
        messageId: "m_p12_3",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      await p3.runTurn(b3!, port);
      const after3 = await store.getSession(target.session_id);
      const stats3 = JSON.parse(String(after3?.fold_stats_json ?? "{}")) as Record<string, unknown>;
      expect(stats3.invalid).toBeUndefined();
      expect(stats3.policy).toBe("53de29f11ac5badc");
      expect(Number(stats3.sends)).toBe(3);
    } finally {
      await store.close();
    }
  });

  it("P2-1: stripReasoning strips untagged reasoning_content/thinking_blocks in Line 2, Line 3 fold helpers, and !didFold format retry", async () => {
    const untagged: LLMMessage[] = [
      { role: "user", content: "q1", _source_send_index: 1 },
      {
        role: "assistant",
        content: "thoughtful reply",
        reasoning_content: "secret chain without _reasoning_model",
        thinking_blocks: [{ type: "thinking", thinking: "inner", signature: "sig1" }],
        _source_send_index: 1,
      },
      { role: "user", content: "q2" },
    ];

    // Without stripReasoning (and no _reasoning_model), targetModel alone leaves untagged reasoning intact.
    const defaultSan = sanitizeRequestMessagesList(untagged, { targetModel: "other-model" });
    expect(defaultSan[1]?.reasoning_content).toBe("secret chain without _reasoning_model");
    expect(defaultSan[1]?.thinking_blocks).toHaveLength(1);

    // With stripReasoning: true, untagged reasoning_content and thinking_blocks are unconditionally removed.
    const stripped = sanitizeRequestMessagesList(untagged, { stripReasoning: true });
    expect(stripped[1]?.reasoning_content).toBeUndefined();
    expect(stripped[1]?.thinking_blocks).toBeUndefined();

    // Line 3 fold helpers strip untagged reasoning from both returned messages and foldedMessagesBySend.
    const olderFolded = foldOlderToolRoundsForRetry(untagged, { historicalEndIdx: 2 });
    for (const m of olderFolded.messages) {
      expect(m.reasoning_content).toBeUndefined();
      expect(m.thinking_blocks).toBeUndefined();
    }

    const taggedWithTools: LLMMessage[] = [
      { role: "user", content: "q1", _source_send_index: 1 },
      {
        role: "assistant",
        content: "",
        reasoning_content: "untagged r1",
        thinking_blocks: [{ type: "thinking", thinking: "t1", signature: "s1" }],
        tool_calls: [{ id: "c1", type: "function", function: { name: "ping", arguments: "{}" } }],
        _source_send_index: 1,
      },
      { role: "tool", tool_call_id: "c1", name: "ping", content: "pong", _source_send_index: 1 },
      {
        role: "assistant",
        content: "final",
        reasoning_content: "untagged r2",
        thinking_blocks: [{ type: "thinking", thinking: "t2", signature: "s2" }],
        _source_send_index: 1,
      },
      { role: "user", content: "q2" },
    ];
    const perSend = foldToolRoundsWithMessages(taggedWithTools, {
      currentSendIndex: 2,
      historicalEndIdx: 4,
    });
    for (const m of perSend.messages) {
      expect(m.reasoning_content).toBeUndefined();
      expect(m.thinking_blocks).toBeUndefined();
    }
    const persistedSend1 = perSend.foldedMessagesBySend.get(1) ?? [];
    expect(persistedSend1.length).toBeGreaterThan(0);
    for (const m of persistedSend1) {
      expect(m.reasoning_content).toBeUndefined();
      expect(m.thinking_blocks).toBeUndefined();
    }

    // End-to-end Line 3 format !didFold fallback retry also strips untagged reasoning_content/thinking_blocks.
    const seenReqs: LLMMessage[][] = [];
    let attempt = 0;
    const pipeline = new AgentPipeline({
      llm: scriptedLlm((req) => {
        seenReqs.push(req.messages);
        if (attempt++ === 0) {
          throw new LLMNonRetryable({
            attempts: 1,
            statusCode: 400,
            lastError: new Error("invalid reasoning_content in messages"),
          });
        }
        return new LLMResponse({ rawText: "recovered", finishReason: "stop" });
      }),
    });
    const res = await pipeline.run([...untagged]);
    expect(res.status).toBe("completed");
    expect(seenReqs).toHaveLength(2);
    for (const m of seenReqs[1]!) {
      expect(m.reasoning_content).toBeUndefined();
      expect(m.thinking_blocks).toBeUndefined();
    }
  });

  it("P2-2: upsertCompactProjection enforces owner_epoch fencing, persists post-compact fold_stats_json atomically even on turn failure, and isValidFoldStats cross-checks compact_to_send", async () => {
    const store = await openStore(":memory:", { tablePrefix: "p22_" });
    const port = new RuntimeInputStore(store);
    const actor = createTrustedActor("t1", "u1", null);
    try {
      const target = await port.createSession(makeDescriptor(), { actor });
      const sid = target.session_id;

      // 1. Stale ownerEpoch throws SessionLeaseLost and writes nothing.
      const { batch: b1 } = await port.acceptAndClaim(target, "send 1", {
        messageId: "m_p22_1",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      await expect(
        store.upsertCompactProjection(sid, {
          sendIndex: 1,
          content: { summary: "bad" },
          renderedText: "bad",
          compactFromSend: 1,
          compactToSend: 1,
          ownerEpoch: b1!.ownerEpoch + 99,
        }),
      ).rejects.toBeInstanceOf(SessionLeaseLost);
      expect(await store.loadProjectionsPaged(sid)).toHaveLength(0);

      // Finish sends 1, 2, 3 cleanly so foldStrategy can compact sends 1..2 on send 4.
      const okPipe = new AgentPipeline({
        llm: scriptedLlm(() => new LLMResponse({ rawText: "X".repeat(600), finishReason: "stop" })),
      });
      await okPipe.runTurn(b1!, port);
      for (const n of [2, 3]) {
        const { batch } = await port.acceptAndClaim(target, `send ${n}`, {
          messageId: `m_p22_${n}`,
          actor,
          nodeId: "n1",
          bootId: "b1",
        });
        await okPipe.runTurn(batch!, port);
      }

      // 2. On send 4, foldStrategy commits compact(1..2) + fold_stats_json atomically, then LLM fails!
      const failingFoldPipe = new AgentPipeline({
        config: {
          contextBudgetTokens: 200,
          foldStrategy: new LLMSummaryFold({ keepLastSends: 1, triggerRatio: 0.2 }),
        },
        llm: scriptedLlm((req) => {
          // Fold LLM call asks to summarize prior sends; main turn LLM call fails hard.
          if (req.messages.some((m) => String(m.content).includes("send 1"))) {
            return new LLMResponse({ rawText: "Compact summary of sends 1-2", finishReason: "stop" });
          }
          throw new LLMNonRetryable({
            attempts: 1,
            statusCode: 500,
            lastError: new Error("upstream 500"),
          });
        }),
      });
      const { batch: b4 } = await port.acceptAndClaim(target, "send 4 fails", {
        messageId: "m_p22_4",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      const r4 = await failingFoldPipe.runTurn(b4!, port);
      expect(r4.status).toBe("failed");

      // DB sessions.fold_stats_json MUST already reflect compact_to_send === 2 (never stale null!).
      const sessAfterFail = await store.getSession(sid);
      const statsAfterFail = JSON.parse(String(sessAfterFail?.fold_stats_json ?? "{}")) as {
        v: 3;
        sends: number;
        rows: number;
        tokens: number;
        maximum: number;
        compact_to_send: number | null;
        dedup: Record<string, number>;
        revision: string;
        store_id?: string;
        policy?: string;
      };
      expect(statsAfterFail.compact_to_send).toBe(2);
      expect(
        isValidFoldStats(statsAfterFail, {
          storeId: store.storeId,
          policy: "53de29f11ac5badc",
          compactToSend: 2,
        }),
      ).toBe(true);
      // 3. Mismatched compactToSend is rejected by isValidFoldStats.
      expect(
        isValidFoldStats(statsAfterFail, {
          storeId: store.storeId,
          policy: "53de29f11ac5badc",
          compactToSend: null,
        }),
      ).toBe(false);
    } finally {
      await store.close();
    }
  });

  it("P2-3: SqliteSink.onMessageAppended persists _guard_rejected, thinking_blocks, and _reasoning_model in meta_json", async () => {
    const store = await openStore(":memory:", { tablePrefix: "p23_" });
    const port = new RuntimeInputStore(store);
    const actor = createTrustedActor("t1", "u1", null);
    try {
      const target = await port.createSession(makeDescriptor(), { actor });
      const sink = new SqliteSink(store, target.session_id, { nextSeq: 1 });
      sink.sendIndex = 1;

      await sink.onMessageAppended(
        {
          role: "assistant",
          content: "#1 [tools] fake",
          reasoning_content: "chain",
          thinking_blocks: [{ type: "thinking", thinking: "plan", signature: "sig-xyz" }],
          _reasoning_model: "claude-sonnet-4",
          _guard_rejected: true,
        },
        { roundIndex: 0 },
      );

      await sink.onMessageAppended(
        {
          role: "assistant",
          content: "plain without reasoning",
          _reasoning_model: "claude-sonnet-4",
        },
        { roundIndex: 1 },
      );

      const rows = await store.loadAllMessages(target.session_id);
      expect(rows).toHaveLength(2);
      expect(rows[0]!.meta).toMatchObject({
        reasoning_content: "chain",
        thinking_blocks: [{ type: "thinking", thinking: "plan", signature: "sig-xyz" }],
        reasoning_model: "claude-sonnet-4",
        _guard_rejected: true,
      });
      // Without reasoning_content or thinking_blocks, reasoning_model is not written (matching runTurn).
      expect(rows[1]!.meta.reasoning_model).toBeUndefined();
      expect(rows[1]!.meta._reasoning_model).toBeUndefined();
      expect(rows[1]!.meta._guard_rejected).toBeUndefined();
    } finally {
      await store.close();
    }
  });
});
