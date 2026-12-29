import { describe, expect, it } from "vitest";
import {
  AnthropicChatClient,
  alignToolCallsWithIndexMap,
  type LLMMessage,
  LLMRequest,
  LLMResponse,
  type LLMService,
  type LLMStreamChunk,
  OpenAICompatibleChatClient,
  openStore,
  StatefulAgentLoop,
} from "../../src/index.js";

function sseResponse(chunks: string[], status = 200): Response {
  const encoder = new TextEncoder();
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const c of chunks) {
        controller.enqueue(encoder.encode(c));
      }
      controller.close();
    },
  });
  return new Response(stream, {
    status,
    headers: { "content-type": "text/event-stream; charset=utf-8" },
  });
}

describe("Batch 2 regressions (R3-04, R3-05, R3-11)", () => {
  it("R3-04: OpenAI SSE ignores trailing empty usage {} and partial/zero usage frames without clobbering accumulated usage", async () => {
    const client = new OpenAICompatibleChatClient({
      baseUrl: "https://mock.local/v1",
      apiKey: "sk-test",
      model: "gpt-test",
      fetch: async () =>
        sseResponse([
          'data: {"choices":[{"delta":{"content":"Hi"},"finish_reason":null}],"usage":{}}\n\n',
          'data: {"choices":[{"delta":{"content":"!"},"finish_reason":"stop"}]}\n\n',
          'data: {"choices":[],"usage":{"prompt_tokens":120,"completion_tokens":15,"total_tokens":135,"prompt_cache_hit_tokens":40}}\n\n',
          'data: {"choices":[],"usage":{}}\n\n',
          'data: {"choices":[],"usage":{"prompt_tokens":null,"completion_tokens":null}}\n\n',
          'data: {"choices":[],"usage":{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0}}\n\n',
          "data: [DONE]\n\n",
        ]),
    });

    const resp = await client.complete(LLMRequest.fromPrompt("hello"));
    expect(resp.rawText).toBe("Hi!");
    expect(resp.tokenUsage.prompt_tokens).toBe(120);
    expect(resp.tokenUsage.completion_tokens).toBe(15);
    expect(resp.tokenUsage.total_tokens).toBe(135);
    expect(resp.tokenUsage.cached_tokens).toBe(40);

    // Partial update merges cleanly without losing prompt_tokens
    const partialClient = new OpenAICompatibleChatClient({
      baseUrl: "https://mock.local/v1",
      apiKey: "sk-test",
      model: "gpt-test",
      fetch: async () =>
        sseResponse([
          'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":5,"total_tokens":105}}\n\n',
          'data: {"choices":[],"usage":{"completion_tokens":20}}\n\n',
          "data: [DONE]\n\n",
        ]),
    });
    const partialResp = await partialClient.complete(LLMRequest.fromPrompt("hi"));
    expect(partialResp.tokenUsage.prompt_tokens).toBe(100);
    expect(partialResp.tokenUsage.completion_tokens).toBe(20);
    expect(partialResp.tokenUsage.total_tokens).toBe(120);
  });

  it("R3-05: Anthropic message_delta preserves positive input/cache tokens when delta sends 0 or null", async () => {
    const client = new AnthropicChatClient({
      baseUrl: "https://anthropic.mock",
      apiKey: "ant-key",
      model: "claude-sonnet-4",
      fetch: async () =>
        sseResponse([
          'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":500,"cache_read_input_tokens":200,"cache_creation_input_tokens":50,"output_tokens":1}}}\n\n',
          'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n',
          'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Done"}}\n\n',
          'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":0,"cache_read_input_tokens":0,"cache_creation_input_tokens":null,"output_tokens":20}}\n\n',
          'event: message_stop\ndata: {"type":"message_stop"}\n\n',
        ]),
    });

    const resp = await client.complete(LLMRequest.fromPrompt("hello"));
    expect(resp.rawText).toBe("Done");
    expect(resp.tokenUsage.prompt_tokens).toBe(750);
    expect(resp.tokenUsage.cached_tokens).toBe(200);
    expect(resp.tokenUsage.cache_write_tokens).toBe(50);
    expect(resp.tokenUsage.prompt_cache_miss_tokens).toBe(550);
    expect(resp.tokenUsage.completion_tokens).toBe(20);
    expect(resp.tokenUsage.total_tokens).toBe(770);

    // If message_start had 0 and message_delta fills in real positive input_tokens, accept the update
    const lateClient = new AnthropicChatClient({
      baseUrl: "https://anthropic.mock",
      apiKey: "ant-key",
      model: "claude-sonnet-4",
      fetch: async () =>
        sseResponse([
          'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":0}}}\n\n',
          'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n',
          'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Ok"}}\n\n',
          'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":320,"output_tokens":12}}\n\n',
          'event: message_stop\ndata: {"type":"message_stop"}\n\n',
        ]),
    });
    const lateResp = await lateClient.complete(LLMRequest.fromPrompt("hello"));
    expect(lateResp.tokenUsage.prompt_tokens).toBe(320);
    expect(lateResp.tokenUsage.completion_tokens).toBe(12);
    expect(lateResp.tokenUsage.total_tokens).toBe(332);
  });

  it("R3-11: healHistory maps surviving messages 1:1 to exact original seqs/ords even with consecutive empty-content assistant tool calls and dropped orphans", async () => {
    // 1. Direct index-map verification with duplicate empty-content assistant turns, orphan drop, and synthetic closure
    const msgs: LLMMessage[] = [
      { role: "user", content: "step" }, // idx 0
      {
        role: "assistant",
        content: "",
        tool_calls: [{ id: "tc_1", type: "function", function: { name: "t1", arguments: "{}" } }],
      }, // idx 1 (dangling -> synthetic tool inserted right after!)
      {
        role: "assistant",
        content: "",
        tool_calls: [{ id: "tc_2", type: "function", function: { name: "t2", arguments: "{}" } }],
      }, // idx 2
      { role: "tool", tool_call_id: "tc_2", name: "t2", content: "ok" }, // idx 3
      { role: "tool", tool_call_id: "orphan_tc", name: "t_orphan", content: "stale" }, // idx 4 (dropped)
      { role: "assistant", content: "" }, // idx 5 (same empty content!)
    ];
    const aligned = alignToolCallsWithIndexMap(msgs);
    expect(aligned.sourceIndices).toEqual([0, 1, null, 2, 3, 5]);
    expect(aligned.messages[2]).toMatchObject({ role: "tool", tool_call_id: "tc_1" });
    expect(aligned.messages[3]?.tool_calls?.[0]?.id).toBe("tc_2");

    // 2. End-to-end StatefulAgentLoop reload + healHistory preserves DB seq alignment cleanly
    const store = await openStore(":memory:", { tablePrefix: "r311_" });
    try {
      const seenHistories: LLMMessage[][] = [];
      const llm: LLMService = {
        async complete(req: LLMRequest): Promise<LLMResponse> {
          seenHistories.push([...req.messages]);
          return new LLMResponse({ rawText: "healed ok", finishReason: "stop" });
        },
        async *stream(): AsyncIterable<LLMStreamChunk> {},
        async close(): Promise<void> {},
      };

      const loop = new StatefulAgentLoop({ store, llm });
      const sid = await loop.newSession({ sessionId: "s_r311" });
      await store.appendMessage(sid, { seq: 1, role: "user", content: "start", meta: { ord: 1 } });
      await store.appendMessage(sid, {
        seq: 2,
        role: "assistant",
        content: "",
        toolCalls: [{ id: "tc_1", type: "function", function: { name: "a", arguments: "{}" } }],
        meta: { ord: 2 },
      });
      // Dangling tc_1, followed by second empty-content assistant with tc_2 + matched tool + orphan tool
      await store.appendMessage(sid, {
        seq: 3,
        role: "assistant",
        content: "",
        toolCalls: [{ id: "tc_2", type: "function", function: { name: "b", arguments: "{}" } }],
        meta: { ord: 3 },
      });
      await store.appendMessage(sid, {
        seq: 4,
        role: "tool",
        toolCallId: "tc_2",
        name: "b",
        content: "res_b",
        meta: { ord: 4 },
      });
      await store.appendMessage(sid, {
        seq: 5,
        role: "tool",
        toolCallId: "tc_orphan",
        name: "orphan",
        content: "drop_me",
        meta: { ord: 5 },
      });
      await store.appendMessage(sid, { seq: 6, role: "assistant", content: "", meta: { ord: 6 } });

      const res = await loop.send("continue", { sessionId: sid });
      expect(res.finalText).toBe("healed ok");
      expect(seenHistories).toHaveLength(1);
      // Verify synthetic closure for tc_1 was inserted and orphan tool dropped
      const roles = seenHistories[0]!.map((m) => m.role);
      expect(roles).toEqual(["user", "assistant", "tool", "assistant", "tool", "user"]);
      expect(seenHistories[0]![2]).toMatchObject({ role: "tool", tool_call_id: "tc_1" });
    } finally {
      await store.close();
    }
  });
});
