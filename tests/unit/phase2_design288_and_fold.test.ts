import { describe, expect, it } from "vitest";
import {
  AgenticFold,
  CONTEXT_PROJECTION_GUIDANCE,
  createTrustedActor,
  decodeStoredMessageContent,
  distillMultimodalText,
  distillRowContent,
  type LLMMessage,
  LLMResponse,
  LLMSummaryFold,
  openStore,
  ProjectedRepresentation,
  type ProjectMessageRow,
  RegistryRuntimeFactory,
  Runtime,
  RuntimeInputStore,
  SqliteSink,
  StatefulAgentLoop,
  SystemPromptBuilder,
  updateFoldStats,
  validateRuntimeDescriptor,
} from "../../src/index.js";

function makeDescriptor(defRef = "p2.agent@215") {
  return validateRuntimeDescriptor({
    schema_version: 2,
    kind: "agent",
    definition_ref: defRef,
    model_profile_ref: null,
    tool_profile_ref: "spec.tools@215",
    hook_profile_ref: "spec.hooks@215",
    resource_profile_ref: "spec.resources@215",
    config: {},
    host_context: {},
  });
}

describe("Phase 2 — Design 288 Rev.4, Cross-Language Content Decoding & Fold Arbitration", () => {
  it("decodes Python claim() batch envelopes safely in decodeStoredMessageContent, distillMultimodalText, distillRowContent, and StatefulAgentLoop", async () => {
    const singleUserBatch = JSON.stringify({
      version: 1,
      items: [{ message_id: "m1", priority: "normal", kind: "user", content: "hello from python" }],
    });
    expect(decodeStoredMessageContent(singleUserBatch, { content_encoding: "json" })).toBe(
      "hello from python",
    );

    const multiBatchObj = {
      version: 1,
      items: [
        { message_id: "m1", priority: "normal", kind: "user", content: "first line" },
        { message_id: "m2", priority: "urgent", kind: "task_done", content: "child finished" },
      ],
    };
    const multiDecoded = decodeStoredMessageContent(JSON.stringify(multiBatchObj), {
      content_encoding: "json",
    });
    expect(typeof multiDecoded).toBe("string");
    expect(String(multiDecoded)).toContain("[user · m1 · normal]\n\nfirst line");
    expect(String(multiDecoded)).toContain("[task_done · m2 · urgent]\n\nchild finished");
    expect(distillMultimodalText(multiBatchObj)).toContain("child finished");

    const multimodalBatch = JSON.stringify({
      version: 1,
      items: [
        {
          message_id: "m3",
          priority: "normal",
          kind: "user",
          content: [
            { type: "text", text: "see screenshot" },
            {
              type: "attachment",
              attachment: { kind: "image", path: "/ws/a.png", filename: "a.png", ref: "img-1" },
            },
          ],
        },
      ],
    });
    const mmDecoded = decodeStoredMessageContent(multimodalBatch, { content_encoding: "json" });
    expect(Array.isArray(mmDecoded)).toBe(true);
    const recalled = distillRowContent(multimodalBatch, { content_encoding: "json" });
    expect(recalled.text).toContain("see screenshot");
    expect(recalled.text).toContain("[attachment: a.png · img-1]");
    expect(recalled.images).toEqual([{ path: "/ws/a.png", ref: "img-1" }]);

    // Arbitrary non-batch JSON object with content_encoding=json never returns a plain object as content
    const weirdObj = '{"foo":"bar"}';
    expect(decodeStoredMessageContent(weirdObj, { content_encoding: "json" })).toBe(weirdObj);

    // Omitted `content` key inside a Python batch envelope returns "" instead of undefined / TypeError
    const missingContentBatch = JSON.stringify({
      version: 1,
      items: [{ message_id: "m_empty", priority: "normal", kind: "user" }],
    });
    expect(decodeStoredMessageContent(missingContentBatch, { content_encoding: "json" })).toBe("");
    expect(distillRowContent(missingContentBatch, { content_encoding: "json" })).toEqual({
      text: "",
      images: [],
    });

    // StatefulAgentLoop decodes a Python batch row + both reasoning_model & legacy _reasoning_model
    const store = await openStore(":memory:", { tablePrefix: "p2sl_" });
    try {
      const sid = await store.createSession(makeDescriptor(), {
        actor: createTrustedActor("t1", "u1"),
      });
      await store.appendMessage(sid, {
        seq: 1,
        role: "user",
        content: singleUserBatch,
        meta: { content_encoding: "json" },
        sendIndex: 1,
      });
      await store.appendMessage(sid, {
        seq: 2,
        role: "assistant",
        content: "done",
        meta: {
          reasoning_content: "py thought",
          thinking_blocks: [{ type: "thinking", thinking: "py thought", signature: "sig-py" }],
          reasoning_model: "claude-sonnet-4",
        },
        sendIndex: 1,
      });
      await store.appendMessage(sid, {
        seq: 3,
        role: "assistant",
        content: "legacy",
        meta: {
          reasoning_content: "legacy thought",
          _reasoning_model: "claude-sonnet-4",
        },
        sendIndex: 1,
      });
      await store.db.execute(
        `UPDATE ${store.t.sessions} SET send_index = 1, next_seq = 4 WHERE session_id = ?`,
        [sid],
      );

      const seen: LLMMessage[][] = [];
      const loop = new StatefulAgentLoop({
        store,
        config: { model: "claude-sonnet-4" },
        llm: {
          async complete(req) {
            seen.push(req.messages);
            return new LLMResponse({ rawText: "turn-2 ok", finishReason: "stop" });
          },
          async *stream() {},
          async close() {},
        },
      });
      const res = await loop.send("next", { sessionId: sid });
      expect(res.status).toBe("completed");
      expect(seen[0]![0]?.content).toBe("hello from python");
      expect(seen[0]![1]?.thinking_blocks).toEqual([
        { type: "thinking", thinking: "py thought", signature: "sig-py" },
      ]);
      expect(seen[0]![1]?.reasoning_content).toContain("py thought");
      expect(seen[0]![1]?.reasoning_content).toContain("legacy thought");
    } finally {
      await store.close();
    }
  });

  it("renderRow returns closing assistant summary; grouped digest preserves recall_send & mid-send __user__ includes seq", () => {
    const rep = new ProjectedRepresentation({ maxChars: 40 });
    const row: ProjectMessageRow = {
      id: 1,
      session_id: "s1",
      send_index: 7,
      kind: "project",
      content: {
        tools: [
          {
            name: "bash",
            group_id: "g_long",
            n: 5,
            s: "A".repeat(120),
          },
          {
            name: "__user__",
            text: "please hurry",
            seq: 19,
          },
        ],
        final_text: "All done.",
      },
      rendered_text: null,
      source_seq_lo: 1,
      source_seq_hi: 20,
      compact_from_send: null,
      compact_to_send: null,
      completed_through_send_index: 7,
      projector_version: 2,
      representation_kind: "projection",
      token_estimate: 50,
      created_at: 0,
    };

    const msgs = rep.renderRowMessages(row);
    expect(msgs.map((m) => m.role)).toEqual(["user", "assistant"]);
    const digest = String(msgs[0]?.content ?? "");
    expect(digest).toContain('[grouped 5 calls; recall_send(send_index=7, group_id="g_long")]');
    expect(digest).toContain("- [mid-send user · seq=19] please hurry");

    // renderRow fallback returns the closing assistant summary, not the user History Digest
    const single = rep.renderRow(row);
    expect(single).toEqual({ role: "assistant", content: "All done." });
  });

  it("sectionContextProjection emits anti-imitation guidance even without recall_send, omitting recall_send cue", () => {
    const withoutRecall = new SystemPromptBuilder().build({
      toolDefinitions: [{ name: "read_file", description: "read" }],
    });
    expect(withoutRecall).toContain("# Context Projection & Memory Recall");
    expect(withoutRecall).toContain("NEVER imitate");
    expect(withoutRecall).not.toContain("recall_send(send_index=N");

    const withRecall = new SystemPromptBuilder().build({
      toolDefinitions: [{ name: "recall_send", description: "recall" }],
    });
    expect(withRecall).toContain(CONTEXT_PROJECTION_GUIDANCE);
    expect(withRecall).toContain("recall_send(send_index=N");
  });

  it("LLMSummaryFold & AgenticFold arbitrate via resolveSendProjections, handle repaired-only sends, and do not double-render superseded project rows", async () => {
    const rep = new ProjectedRepresentation();
    const prompts: string[] = [];
    const mockLlm = {
      async complete(req: { messages: LLMMessage[] }) {
        prompts.push(String(req.messages[0]?.content ?? ""));
        return new LLMResponse({ rawText: "<summary>merged summary</summary>", finishReason: "stop" });
      },
      async *stream() {},
      async close() {},
    };

    const rows: ProjectMessageRow[] = [
      {
        id: 1,
        session_id: "s1",
        send_index: 1,
        kind: "user",
        content: { input: ["turn 1"] },
        rendered_text: null,
        source_seq_lo: 1,
        source_seq_hi: 2,
        compact_from_send: null,
        compact_to_send: null,
        completed_through_send_index: 1,
        projector_version: 2,
        representation_kind: "projection",
        token_estimate: 10,
        created_at: 0,
      },
      {
        id: 2,
        session_id: "s1",
        send_index: 1,
        kind: "project",
        content: { tools: [], final_text: "STALE_SUPERSEDED_OUTPUT" },
        rendered_text: null,
        source_seq_lo: 1,
        source_seq_hi: 2,
        compact_from_send: null,
        compact_to_send: null,
        completed_through_send_index: 1,
        projector_version: 2,
        representation_kind: "projection",
        token_estimate: 10,
        created_at: 0,
      },
      {
        id: 3,
        session_id: "s1",
        send_index: 1,
        kind: "repaired",
        content: { role: "assistant", text: "REPAIRED_WINNING_OUTPUT" },
        rendered_text: "REPAIRED_WINNING_OUTPUT",
        source_seq_lo: 1,
        source_seq_hi: 3,
        compact_from_send: null,
        compact_to_send: null,
        completed_through_send_index: 1,
        projector_version: 2,
        representation_kind: "projection",
        token_estimate: 10,
        created_at: 0,
      },
      {
        id: 4,
        session_id: "s1",
        send_index: 2,
        kind: "repaired",
        content: { replace_turn: true, role: "assistant", text: "ONLY_REPAIRED_SEND_2" },
        rendered_text: "ONLY_REPAIRED_SEND_2",
        source_seq_lo: 4,
        source_seq_hi: 5,
        compact_from_send: null,
        compact_to_send: null,
        completed_through_send_index: 2,
        projector_version: 2,
        representation_kind: "projection",
        token_estimate: 10,
        created_at: 0,
      },
    ];

    const summaryFold = new LLMSummaryFold({ keepLastSends: 1 });
    const res1 = await summaryFold.fold(rows, {
      sessionId: "s1",
      roundIndex: 0,
      representation: rep,
      llm: mockLlm,
    });
    expect(res1?.foldedToSend).toBe(2);
    expect(prompts[0]).toContain("REPAIRED_WINNING_OUTPUT");
    expect(prompts[0]).toContain("ONLY_REPAIRED_SEND_2");
    expect(prompts[0]).not.toContain("STALE_SUPERSEDED_OUTPUT");

    const agenticFold = new AgenticFold({ keepLastSends: 1 });
    const res2 = await agenticFold.fold(rows.slice(3), {
      sessionId: "s1",
      roundIndex: 0,
      representation: rep,
      llm: mockLlm,
    });
    expect(res2?.foldedToSend).toBe(2);
  });

  it("updateFoldStats marks invalid=true on version, policy, or storeId drift; cross-send fold avoids double compact header & inherits compact_from_send", async () => {
    const base = updateFoldStats(null, {
      sendIndex: 1,
      tokenDelta: 100,
      rowDelta: 2,
      storeId: "store-a",
      policy: "pol-a",
    });
    expect(base.invalid).toBeUndefined();

    const policyDrift = updateFoldStats(base as unknown as Record<string, unknown>, {
      sendIndex: 2,
      tokenDelta: 50,
      storeId: "store-a",
      policy: "pol-b",
    });
    expect(policyDrift.invalid).toBe(true);

    const storeDrift = updateFoldStats(base as unknown as Record<string, unknown>, {
      sendIndex: 2,
      tokenDelta: 50,
      storeId: "store-b",
      policy: "pol-a",
    });
    expect(storeDrift.invalid).toBe(true);

    const versionDrift = updateFoldStats(
      { v: 2, sends: 1, rows: 2, tokens: 10, maximum: 1, dedup: {} },
      { sendIndex: 2, tokenDelta: 50, storeId: "store-a", policy: "pol-a" },
    );
    expect(versionDrift.invalid).toBe(true);

    // End-to-end Runtime chained cross-send fold: no double "[older sends ...]" prefix, inherits compact_from_send=1
    const store = await openStore(":memory:", { tablePrefix: "p2cf_" });
    const seenPrompts: LLMMessage[][] = [];
    const llm = {
      async complete(req: { messages: LLMMessage[] }) {
        const first = String(req.messages[0]?.content ?? "");
        if (first.startsWith("You are a conversation summarizer.")) {
          return new LLMResponse({
            rawText: "<summary>CHAINED_SUMMARY_BODY</summary>",
            finishReason: "stop",
          });
        }
        seenPrompts.push(req.messages);
        return new LLMResponse({ rawText: "X".repeat(260), finishReason: "stop" });
      },
      async *stream() {},
      async close() {},
    };
    const factory = new RegistryRuntimeFactory();
    factory.register("p2.fold@215", () => ({
      llm,
      config: {
        contextBudgetTokens: 200,
        foldStrategy: new LLMSummaryFold({ keepLastSends: 1, triggerRatio: 0.1, summaryLlm: llm }),
      },
    }));
    const rt = new Runtime({
      store,
      factory,
      nodeId: "p2_n1",
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    const actor = createTrustedActor("t1", "u1");
    await rt.start();
    try {
      const target = await rt.client.createSession(makeDescriptor("p2.fold@215"), { actor });
      for (let i = 1; i <= 5; i++) {
        const rc = await rt.client.send(target, `question ${i} ${"Q".repeat(200)}`, {
          actor,
          messageId: `p2_fold_${i}`,
        });
        await rt.client.wait(rc.input_ref!, { actor, deadlineMs: Date.now() + 10_000 });
      }
      const projRows = await store.loadContextProjections(target.session_id, { beforeSendIndex: 100 });
      const compact = projRows.find((r) => r.kind === "compact");
      expect(compact).toBeDefined();
      expect(compact!.compact_from_send).toBe(1);
      expect(compact!.compact_to_send).toBeGreaterThanOrEqual(2);
      expect(compact!.rendered_text).toBeNull();

      // Rendered compact prompt sent on turn 5 must contain "[older sends" ONCE (never doubled!)
      const lastPromptCompact = String(seenPrompts[seenPrompts.length - 1]?.[0]?.content ?? "");
      const headerMatches = lastPromptCompact.match(/\[older sends /g) ?? [];
      expect(headerMatches).toHaveLength(1);
      expect(lastPromptCompact).toContain("CHAINED_SUMMARY_BODY");
    } finally {
      await rt.aclose();
    }
  });

  it("repair(heal_broken) writes audit metadata and SqliteSink writes canonical reasoning_model", async () => {
    const store = await openStore(":memory:", { tablePrefix: "p2rep_" });
    const port = new RuntimeInputStore(store);
    const actor = createTrustedActor("t1", "u1");
    try {
      const target = await port.createSession(makeDescriptor(), { actor });
      const sink = new SqliteSink(store, target.session_id, { nextSeq: 1 });
      sink.sendIndex = 1;
      await sink.onMessageAppended(
        {
          role: "assistant",
          content: "",
          tool_calls: [{ id: "tc_hang", type: "function", function: { name: "bash", arguments: "{}" } }],
          reasoning_content: "think",
          _reasoning_model: "gpt-reason",
        },
        { roundIndex: 0 },
      );
      await store.db.execute(
        `UPDATE ${store.t.sessions} SET send_index = 1, next_seq = 2 WHERE session_id = ?`,
        [target.session_id],
      );

      const repRes = await port.repair(target, { actor, mode: "heal_broken" });
      expect(repRes.repairedMessages).toBe(1);

      const rows = await store.loadAllMessages(target.session_id);
      expect(rows[0]!.meta.reasoning_model).toBe("gpt-reason");
      expect(rows[1]!.role).toBe("tool");
      expect(rows[1]!.meta).toMatchObject({
        _assistant_seq: 1,
        repaired: true,
        interrupted: true,
        repair_source: "repair_heal_broken",
      });
    } finally {
      await store.close();
    }
  });

  it("Runtime runTurn() + RuntimeInputStore.final() persists reasoning_content, thinking_blocks, and canonical reasoning_model on completed sends (+0 extra SQL)", async () => {
    const store = await openStore(":memory:", { tablePrefix: "p2rt_" });
    const factory = new RegistryRuntimeFactory();
    factory.register("p2.reason@215", () => ({
      config: { model: "claude-sonnet-4" },
      llm: {
        async complete() {
          return new LLMResponse({
            rawText: "reasoned final answer",
            think: "runtime chain of thought",
            thinkingBlocks: [
              { type: "thinking", thinking: "runtime chain of thought", signature: "sig_rt_1" },
            ],
            finishReason: "stop",
          });
        },
        async *stream() {},
        async close() {},
      },
    }));
    const rt = new Runtime({
      store,
      factory,
      nodeId: "p2_rt_n1",
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    const actor = createTrustedActor("t1", "u1");
    await rt.start();
    try {
      const target = await rt.client.createSession(makeDescriptor("p2.reason@215"), { actor });
      const rc = await rt.client.send(target, "explain why", { actor, messageId: "p2_reason_m1" });
      const result = await rt.client.wait(rc.input_ref!, { actor, deadlineMs: Date.now() + 10_000 });
      expect(result.status).toBe("completed");
      expect(result.final_text).toBe("reasoned final answer");

      const rows = await store.loadAllMessages(target.session_id);
      const asst = rows.find((r) => r.role === "assistant");
      expect(asst).toBeDefined();
      expect(asst!.meta).toMatchObject({
        reasoning_content: "runtime chain of thought",
        thinking_blocks: [{ type: "thinking", thinking: "runtime chain of thought", signature: "sig_rt_1" }],
        reasoning_model: "claude-sonnet-4",
      });
      expect(asst!.meta._reasoning_model).toBeUndefined();
    } finally {
      await rt.aclose();
    }
  });
});
