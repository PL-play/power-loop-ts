import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import {
  AnthropicChatClient,
  coerceCapabilities,
  createAttachmentRef,
  LLMNonRetryable,
  LLMRequest,
  LLMRetryExhausted,
  LLMTimeout,
  ModelCapabilities,
  ModelCapabilityError,
  normalizeUsage,
  OpenAICompatibleChatClient,
  parseSseStream,
  RAW_IMAGE_PLACEHOLDER,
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

describe("Phase 2 LLM capabilities, multimodal rendering, SSE & clients", () => {
  it("ModelCapabilities is tri-state, resets across forModel(), and rejects unknown keys", () => {
    const caps = coerceCapabilities({ supports_image_input: true, supports_json_schema: false }, "model-a");
    expect(caps.seesImages).toBe(true);
    expect(caps.supportsJsonSchema).toBe(false);
    expect(caps.forModel("model-a")).toBe(caps);

    const other = caps.forModel("model-b");
    expect(other.model).toBe("model-b");
    expect(other.supportsImageInput).toBeNull();
    expect(other.seesImages).toBe(false);
    expect(() => other.requireImageInput("shot.png")).toThrow(ModelCapabilityError);

    expect(() => coerceCapabilities({ supports_tools: true } as Record<string, unknown>)).toThrow(
      /Unknown model capability key/,
    );
  });

  it("multimodal degrades images explicitly on non-vision models and preserves recall ref, while sending data URL on vision models", () => {
    const dir = mkdtempSync(join(tmpdir(), "pl-ts-mm-"));
    try {
      const imgPath = join(dir, "shot.webp");
      writeFileSync(imgPath, Buffer.from([0x52, 0x49, 0x46, 0x46]));
      const att = createAttachmentRef(imgPath, { ref: "file_uuid=abc123" });
      expect(att.mime_type).toBe("image/webp");
      expect(att.kind).toBe("image");

      const req = new LLMRequest({
        messages: [
          {
            role: "user",
            content: [
              { type: "text", text: "What is in this image?" },
              { type: "attachment", attachment: att as unknown as Record<string, unknown> },
              { type: "image_url", image_url: { url: "https://example.com/a.png" } },
            ],
          },
        ],
      });

      const blindMsgs = req.toMessages(new ModelCapabilities({ model: "text-only" }));
      const blindContent = String(blindMsgs[0]!.content);
      expect(blindContent).toContain("当前模型看不了图片");
      expect(blindContent).toContain("shot.webp · file_uuid=abc123");
      expect(blindContent).toContain(RAW_IMAGE_PLACEHOLDER);

      const visionMsgs = req.toMessages(
        new ModelCapabilities({ model: "vision-model", supportsImageInput: true }),
      );
      const parts = visionMsgs[0]!.content as Record<string, unknown>[];
      expect(Array.isArray(parts)).toBe(true);
      expect(parts.some((p) => p.type === "image_url")).toBe(true);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("LLMRequest.withStructuredFallback moves json_schema to system prompt unless supportsJsonSchema is true", () => {
    const req = new LLMRequest({
      systemPrompt: "Base sys",
      messages: [{ role: "user", content: "hi" }],
      responseFormat: {
        type: "json_schema",
        json_schema: {
          name: "Answer",
          schema: { type: "object", properties: { ok: { type: "boolean" } }, required: ["ok"] },
        },
      },
    });
    const fallback = req.withStructuredFallback(new ModelCapabilities({ model: "m1" }));
    expect(fallback.responseFormat).toBeNull();
    expect(fallback.systemPrompt).toContain("# Output format (hard requirement)");
    expect(fallback.systemPrompt).toContain('"required":["ok"]');

    const native = req.withStructuredFallback(
      new ModelCapabilities({ model: "m1", supportsJsonSchema: true }),
    );
    expect(native.responseFormat).toEqual(req.responseFormat);
  });

  it("parseSseStream handles split UTF-8 bytes, CRLF, comments, and multi-line data", async () => {
    const raw = new TextEncoder().encode(": keepalive\r\nevent: msg\r\ndata: 你好\r\ndata: 世界\r\n\r\n");
    // Slice right in the middle of a multi-byte UTF-8 character
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(raw.slice(0, 29));
        controller.enqueue(raw.slice(29));
        controller.close();
      },
    });
    const events = [];
    for await (const ev of parseSseStream(stream)) {
      events.push(ev);
    }
    expect(events).toEqual([{ event: "msg", data: "你好\n世界", id: null }]);
  });

  it("OpenAICompatibleChatClient streams text, thinking, split tool_calls, usage, and respects retries/401", async () => {
    const capturedPayloads: Record<string, unknown>[] = [];
    let callCount = 0;
    const mockFetch: typeof globalThis.fetch = async (_url, init) => {
      callCount += 1;
      capturedPayloads.push(JSON.parse(String(init?.body)) as Record<string, unknown>);
      if (callCount === 1) {
        return new Response("temporary overload", { status: 503 });
      }
      return sseResponse([
        'data: {"choices":[{"delta":{"reasoning_content":"let me think"},"finish_reason":null}]}\n\n',
        'data: {"choices":[{"delta":{"content":"Hel"},"finish_reason":null}]}\n\n',
        'data: {"choices":[{"delta":{"content":"lo!","tool_calls":[{"index":0,"id":"tc_1","type":"function","function":{"name":"add","arguments":"{\\"a\\":"}}]},"finish_reason":null}]}\n\n',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"2,\\"b\\":3}"}}]},"finish_reason":"tool_calls"}]}\n\n',
        'data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":8,"total_tokens":20,"prompt_cache_hit_tokens":4}}\n\n',
        "data: [DONE]\n\n",
      ]);
    };

    const client = new OpenAICompatibleChatClient({
      baseUrl: "https://mock.local/v1",
      apiKey: "sk-test",
      model: "deepseek-flash",
      maxRetries: 2,
      retryBaseDelayS: 0.01,
      fetch: mockFetch,
    });

    const deltas: string[] = [];
    const thinks: string[] = [];
    const resp = await client.complete(
      new LLMRequest({
        systemPrompt: "sys",
        messages: [{ role: "user", content: "hi" }],
      }),
      {
        onChunkDeltaText: (d) => {
          deltas.push(d);
        },
        onChunkThink: (t) => {
          thinks.push(t);
        },
      },
    );

    expect(callCount).toBe(2);
    expect(capturedPayloads[0]!.model).toBe("deepseek-flash");
    expect(resp.rawText).toBe("Hello!");
    expect(resp.think).toBe("let me think");
    expect(deltas).toEqual(["Hel", "lo!"]);
    expect(thinks).toEqual(["let me think"]);
    expect(resp.finishReason).toBe("tool_calls");
    expect(resp.getToolCalls()).toEqual([
      { id: "tc_1", type: "function", function: { name: "add", arguments: '{"a":2,"b":3}' } },
    ]);
    expect(resp.tokenUsage.prompt_tokens).toBe(12);
    expect(resp.tokenUsage.completion_tokens).toBe(8);
    expect(resp.tokenUsage.cached_tokens).toBe(4);

    // Non-retryable 401 fails immediately in 1 attempt
    let authCalls = 0;
    const authFailClient = new OpenAICompatibleChatClient({
      baseUrl: "https://mock.local/v1",
      apiKey: "bad",
      model: "deepseek-flash",
      maxRetries: 3,
      fetch: async () => {
        authCalls += 1;
        return new Response("unauthorized", { status: 401 });
      },
    });
    await expect(authFailClient.complete(LLMRequest.fromPrompt("hi"))).rejects.toBeInstanceOf(
      LLMNonRetryable,
    );
    expect(authCalls).toBe(1);

    // Retry exhaustion on persistent 500
    const errClient = new OpenAICompatibleChatClient({
      baseUrl: "https://mock.local/v1",
      apiKey: "sk",
      model: "m",
      maxRetries: 1,
      retryBaseDelayS: 0.01,
      fetch: async () => new Response("err", { status: 500 }),
    });
    await expect(errClient.complete(LLMRequest.fromPrompt("hi"))).rejects.toBeInstanceOf(LLMRetryExhausted);

    // Timeout classification
    const timeoutClient = new OpenAICompatibleChatClient({
      baseUrl: "https://mock.local/v1",
      apiKey: "sk",
      model: "m",
      maxRetries: 0,
      timeoutS: 0.05,
      fetch: async () => {
        const err = new Error("The operation timed out");
        err.name = "TimeoutError";
        throw err;
      },
    });
    await expect(timeoutClient.complete(LLMRequest.fromPrompt("hi"))).rejects.toBeInstanceOf(LLMTimeout);
  });

  it("AnthropicChatClient converts messages/tools and parses Anthropic SSE thinking + tool_use + usage", async () => {
    let sentBody: Record<string, unknown> | null = null;
    const mockFetch: typeof globalThis.fetch = async (_url, init) => {
      sentBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
      return sseResponse([
        'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":30,"cache_read_input_tokens":10}}}\n\n',
        'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}\n\n',
        'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"deep thought"}}\n\n',
        'event: content_block_start\ndata: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}\n\n',
        'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Working..."}}\n\n',
        'event: content_block_start\ndata: {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_99","name":"lookup"}}\n\n',
        'event: content_block_delta\ndata: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\\"q\\":"}}\n\n',
        'event: content_block_delta\ndata: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"\\"abc\\"}"}}\n\n',
        'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":15}}\n\n',
        'event: message_stop\ndata: {"type":"message_stop"}\n\n',
      ]);
    };

    const client = new AnthropicChatClient({
      baseUrl: "https://anthropic.mock",
      apiKey: "ant-key",
      model: "claude-sonnet-4",
      reason: true,
      fetch: mockFetch,
    });

    const resp = await client.complete(
      new LLMRequest({
        systemPrompt: "Be helpful",
        messages: [{ role: "user", content: "search abc" }],
        tools: [
          {
            type: "function",
            function: {
              name: "lookup",
              description: "Lookup q",
              parameters: { type: "object", properties: { q: { type: "string" } } },
            },
          },
        ],
      }),
    );

    expect(sentBody).not.toBeNull();
    expect(sentBody!.system).toBe("Be helpful");
    expect(sentBody!.thinking).toEqual({ type: "enabled", budget_tokens: 2048 });
    expect(resp.think).toBe("deep thought");
    expect(resp.rawText).toBe("Working...");
    expect(resp.finishReason).toBe("tool_use");
    expect(resp.getToolCalls()).toEqual([
      { id: "toolu_99", type: "function", function: { name: "lookup", arguments: '{"q":"abc"}' } },
    ]);
    expect(resp.tokenUsage.prompt_tokens).toBe(40);
    expect(resp.tokenUsage.completion_tokens).toBe(15);
    expect(resp.tokenUsage.total_tokens).toBe(55);
    expect(resp.tokenUsage.cached_tokens).toBe(10);

    // Direct normalizeUsage sanity check
    const u = normalizeUsage({ input_tokens: 5, output_tokens: 7 });
    expect(u.total_tokens).toBe(12);
  });

  it("streaming uses per-chunk idle timeout (active stream > timeoutS succeeds, silent stall times out)", async () => {
    const enc = new TextEncoder();
    const slowActiveStream = (chunks: string[], delayMs: number): Response => {
      const body = new ReadableStream<Uint8Array>({
        async start(controller) {
          for (const c of chunks) {
            await new Promise((r) => setTimeout(r, delayMs));
            controller.enqueue(enc.encode(c));
          }
          controller.close();
        },
      });
      return new Response(body, {
        status: 200,
        headers: { "content-type": "text/event-stream" },
      });
    };

    // OpenAI: timeoutS=0.14 (140ms), 5 chunks x 55ms = ~275ms total (> 1.9x timeoutS) -> must SUCCEED
    const oaiActive = new OpenAICompatibleChatClient({
      baseUrl: "https://mock.local/v1",
      apiKey: "sk",
      model: "m",
      timeoutS: 0.14,
      maxRetries: 0,
      fetch: async () =>
        slowActiveStream(
          [
            'data: {"choices":[{"delta":{"content":"a"}}]}\n\n',
            'data: {"choices":[{"delta":{"content":"b"}}]}\n\n',
            'data: {"choices":[{"delta":{"content":"c"}}]}\n\n',
            'data: {"choices":[{"delta":{"content":"d"},"finish_reason":"stop"}]}\n\n',
            "data: [DONE]\n\n",
          ],
          55,
        ),
    });
    const oaiResp = await oaiActive.complete(LLMRequest.fromPrompt("hi"));
    expect(oaiResp.rawText).toBe("abcd");

    // OpenAI: silent stall mid-stream > timeoutS -> must throw LLMTimeout
    const oaiStall = new OpenAICompatibleChatClient({
      baseUrl: "https://mock.local/v1",
      apiKey: "sk",
      model: "m",
      timeoutS: 0.12,
      maxRetries: 0,
      fetch: async () => {
        const body = new ReadableStream<Uint8Array>({
          start(controller) {
            controller.enqueue(enc.encode('data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'));
            // intentionally never sends another chunk or closes
          },
        });
        return new Response(body, {
          status: 200,
          headers: { "content-type": "text/event-stream" },
        });
      },
    });
    await expect(oaiStall.complete(LLMRequest.fromPrompt("hi"))).rejects.toBeInstanceOf(LLMTimeout);

    // Anthropic: timeoutS=0.14 (140ms), 5 chunks x 55ms = ~275ms total -> must SUCCEED
    const anthActive = new AnthropicChatClient({
      baseUrl: "https://anthropic.mock",
      apiKey: "ant",
      model: "claude-sonnet-4",
      timeoutS: 0.14,
      maxRetries: 0,
      fetch: async () =>
        slowActiveStream(
          [
            'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":5}}}\n\n',
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}\n\n',
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}\n\n',
            'event: message_stop\ndata: {"type":"message_stop"}\n\n',
          ],
          55,
        ),
    });
    const anthResp = await anthActive.complete(LLMRequest.fromPrompt("hi"));
    expect(anthResp.rawText).toBe("ok");

    // Anthropic: silent stall mid-stream > timeoutS -> must throw LLMTimeout
    const anthStall = new AnthropicChatClient({
      baseUrl: "https://anthropic.mock",
      apiKey: "ant",
      model: "claude-sonnet-4",
      timeoutS: 0.12,
      maxRetries: 0,
      fetch: async () => {
        const body = new ReadableStream<Uint8Array>({
          start(controller) {
            controller.enqueue(
              enc.encode(
                'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":1}}}\n\n',
              ),
            );
          },
        });
        return new Response(body, {
          status: 200,
          headers: { "content-type": "text/event-stream" },
        });
      },
    });
    await expect(anthStall.complete(LLMRequest.fromPrompt("hi"))).rejects.toBeInstanceOf(LLMTimeout);
  });

  it("LLMRetryExhausted preserves nested error cause and error code in message", async () => {
    const inner = Object.assign(new Error("Connect Timeout Error"), {
      name: "ConnectTimeoutError",
      code: "UND_ERR_CONNECT_TIMEOUT",
    });
    const outer = new TypeError("fetch failed", { cause: inner });
    const client = new OpenAICompatibleChatClient({
      baseUrl: "https://mock.local/v1",
      apiKey: "sk",
      model: "m",
      maxRetries: 1,
      retryBaseDelayS: 0.005,
      fetch: async () => {
        throw outer;
      },
    });
    await expect(client.complete(LLMRequest.fromPrompt("hi"))).rejects.toThrow(
      /TypeError: fetch failed \(cause: ConnectTimeoutError \[UND_ERR_CONNECT_TIMEOUT\]: Connect Timeout Error\)/,
    );
  });
});
