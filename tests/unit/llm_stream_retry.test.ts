import { describe, expect, it } from "vitest";
import { AnthropicChatClient } from "../../src/llm/anthropic.js";
import { OpenAICompatibleChatClient } from "../../src/llm/openai_compatible.js";
import { LLMRequest, LLMRetryExhausted } from "../../src/llm/types.js";

function sseStream(chunks: string[], failAfterChunk?: Error): ReadableStream<Uint8Array> {
  const enc = new TextEncoder();
  let idx = 0;
  return new ReadableStream({
    pull(controller) {
      if (idx < chunks.length) {
        controller.enqueue(enc.encode(chunks[idx++]!));
        return;
      }
      if (failAfterChunk) {
        controller.error(failAfterChunk);
        return;
      }
      controller.close();
    },
  });
}

describe("LLM mid-stream terminated retry resilience", () => {
  it("OpenAICompatibleChatClient retries mid-stream TypeError('terminated') and succeeds on next attempt", async () => {
    let calls = 0;
    const mockFetch: typeof globalThis.fetch = async () => {
      calls += 1;
      if (calls === 1) {
        return new Response(
          sseStream(
            ['data: {"choices":[{"delta":{"reasoning_content":"thinking..."}}]}\n\n'],
            new TypeError("terminated"),
          ),
          { status: 200, headers: { "content-type": "text/event-stream" } },
        );
      }
      return new Response(
        sseStream([
          'data: {"choices":[{"delta":{"content":"hello world"}}]}\n\n',
          'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
          "data: [DONE]\n\n",
        ]),
        { status: 200, headers: { "content-type": "text/event-stream" } },
      );
    };

    const client = new OpenAICompatibleChatClient({
      baseUrl: "https://example.invalid/v1",
      apiKey: "test-key",
      model: "deepseek-flash",
      maxRetries: 2,
      retryBaseDelayS: 0.01,
      fetch: mockFetch,
    });

    const res = await client.complete(new LLMRequest({ messages: [{ role: "user", content: "hi" }] }));
    expect(calls).toBe(2);
    expect(res.rawText).toBe("hello world");
    expect(res.finishReason).toBe("stop");
  });

  it("OpenAICompatibleChatClient wraps exhausted mid-stream terminated errors into LLMRetryExhausted", async () => {
    let calls = 0;
    const mockFetch: typeof globalThis.fetch = async () => {
      calls += 1;
      return new Response(sseStream([], new TypeError("terminated")), {
        status: 200,
        headers: { "content-type": "text/event-stream" },
      });
    };

    const client = new OpenAICompatibleChatClient({
      baseUrl: "https://example.invalid/v1",
      apiKey: "test-key",
      model: "deepseek-flash",
      maxRetries: 2,
      retryBaseDelayS: 0.01,
      fetch: mockFetch,
    });

    await expect(
      client.complete(new LLMRequest({ messages: [{ role: "user", content: "hi" }] })),
    ).rejects.toBeInstanceOf(LLMRetryExhausted);
    expect(calls).toBe(3);
  });

  it("AnthropicChatClient retries mid-stream TypeError('terminated') and succeeds on next attempt", async () => {
    let calls = 0;
    const mockFetch: typeof globalThis.fetch = async () => {
      calls += 1;
      if (calls === 1) {
        return new Response(
          sseStream(
            [
              'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"partial"}}\n\n',
            ],
            new TypeError("terminated"),
          ),
          { status: 200, headers: { "content-type": "text/event-stream" } },
        );
      }
      return new Response(
        sseStream([
          'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"clean reply"}}\n\n',
          'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n\n',
          'event: message_stop\ndata: {"type":"message_stop"}\n\n',
        ]),
        { status: 200, headers: { "content-type": "text/event-stream" } },
      );
    };

    const client = new AnthropicChatClient({
      baseUrl: "https://example.invalid",
      apiKey: "test-key",
      model: "claude-sonnet",
      maxRetries: 2,
      retryBaseDelayS: 0.01,
      fetch: mockFetch,
    });

    const res = await client.complete(new LLMRequest({ messages: [{ role: "user", content: "hi" }] }));
    expect(calls).toBe(2);
    expect(res.rawText).toBe("clean reply");
  });
});
