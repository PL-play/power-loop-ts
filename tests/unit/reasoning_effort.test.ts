import assert from "node:assert/strict";
import { beforeEach, describe, it } from "vitest";
import {
  AnthropicChatClient,
  applyAnthropicThinking,
  applyOpenAIThinking,
  clearUnsupportedReasonCache,
  LLMProviderConfig,
  LLMRequest,
  normalizeReasoningEffort,
  OpenAICompatibleChatClient,
} from "../../src/index.js";

describe("reasoningEffort support", () => {
  beforeEach(() => {
    clearUnsupportedReasonCache();
  });

  it("normalizes valid reasoning effort levels and rejects unknown values", () => {
    assert.equal(normalizeReasoningEffort("low"), "low");
    assert.equal(normalizeReasoningEffort("  HIGH "), "high");
    assert.equal(normalizeReasoningEffort("none"), "none");
    assert.equal(normalizeReasoningEffort("minimal"), "minimal");
    assert.equal(normalizeReasoningEffort("xhigh"), "xhigh");
    assert.equal(normalizeReasoningEffort(""), null);
    assert.equal(normalizeReasoningEffort("turbo"), null);
    assert.equal(normalizeReasoningEffort(null), null);
  });

  it("maps reasoningEffort cleanly on OpenRouter without conflicting top-level reasoning_effort", () => {
    const out = applyOpenAIThinking(
      { model: "moonshotai/kimi-k3.2-flash", messages: [], reasoning_effort: "high" },
      {
        baseUrl: "https://openrouter.ai/api/v1",
        model: "moonshotai/kimi-k3.2-flash",
        reason: true,
        reasoningEffort: "low",
      },
    );
    assert.deepEqual(out.payload.reasoning, { enabled: true, effort: "low" });
    assert.equal("reasoning_effort" in out.payload, false);
    assert.equal(out.injectedReason, true);
    assert.equal(out.injectedEffort, "low");
  });

  it("turns reasoning off when reason=false even if reasoningEffort was set, and when effort=none", () => {
    const disabledBySwitch = applyOpenAIThinking(
      { model: "moonshotai/kimi-k3.2-flash", messages: [] },
      {
        baseUrl: "https://openrouter.ai/api/v1",
        model: "moonshotai/kimi-k3.2-flash",
        reason: false,
        reasoningEffort: "high",
      },
    );
    assert.deepEqual(disabledBySwitch.payload.reasoning, { enabled: false });
    assert.equal(disabledBySwitch.injectedEffort, null);

    const disabledByNone = applyOpenAIThinking(
      { model: "moonshotai/kimi-k3.2-flash", messages: [] },
      {
        baseUrl: "https://openrouter.ai/api/v1",
        model: "moonshotai/kimi-k3.2-flash",
        reason: null,
        reasoningEffort: "none",
      },
    );
    assert.deepEqual(disabledByNone.payload.reasoning, { enabled: false });
    assert.equal(disabledByNone.injectedEffort, "none");
  });

  it("maps reasoningEffort to OpenAI reasoning_effort and Anthropic budget_tokens", () => {
    const oai = applyOpenAIThinking(
      { model: "gpt-5", messages: [] },
      {
        baseUrl: "https://api.openai.com/v1",
        model: "gpt-5",
        reason: true,
        reasoningEffort: "high",
      },
    );
    assert.equal(oai.payload.reasoning_effort, "high");
    assert.equal(oai.injectedReasoningEffort, true);

    const antLow = applyAnthropicThinking(
      { model: "claude-sonnet-4", max_tokens: 10000, messages: [] },
      {
        baseUrl: "https://api.anthropic.com",
        model: "claude-sonnet-4",
        reason: null,
        reasoningEffort: "low",
      },
    );
    assert.deepEqual(antLow.payload.thinking, { type: "enabled", budget_tokens: 2000 });

    const antHigh = applyAnthropicThinking(
      { model: "claude-sonnet-4", max_tokens: 10000, messages: [] },
      {
        baseUrl: "https://api.anthropic.com",
        model: "claude-sonnet-4",
        reason: true,
        reasoningEffort: "high",
      },
    );
    assert.deepEqual(antHigh.payload.thinking, { type: "enabled", budget_tokens: 7500 });
  });

  it("propagates reasoningEffort through LLMProviderConfig and OpenAICompatibleChatClient with fallback retry", async () => {
    const seenBodies: Record<string, unknown>[] = [];
    const mockFetch: typeof globalThis.fetch = async (_input, init) => {
      const body = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
      seenBodies.push(body);
      if (seenBodies.length === 1) {
        return new Response(
          JSON.stringify({ error: { message: "reasoning_effort value xhigh is unsupported" } }),
          { status: 400, headers: { "content-type": "application/json" } },
        );
      }
      return new Response(
        JSON.stringify({
          choices: [{ message: { role: "assistant", content: "OK" }, finish_reason: "stop" }],
          usage: { prompt_tokens: 10, completion_tokens: 2 },
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    };

    const cfg = new LLMProviderConfig({
      baseUrl: "https://openrouter.ai/api/v1",
      apiKey: "test-key",
      model: "moonshotai/kimi-k3.2-flash",
      reasoningEffort: "xhigh",
      fetch: mockFetch,
    });
    const client = new OpenAICompatibleChatClient({
      ...cfg.toOpenAICompatible(),
      stream: false,
      maxRetries: 0,
    });
    const resp = await client.complete(LLMRequest.fromPrompt("hi"));
    assert.equal(resp.rawText, "OK");
    assert.equal(seenBodies.length, 2);
    assert.deepEqual(seenBodies[0]?.reasoning, { enabled: true, effort: "xhigh" });
    assert.equal("reasoning" in (seenBodies[1] ?? {}), false);

    // Separate effort tier ("low") is NOT poisoned by xhigh cache entry.
    const seenLow: Record<string, unknown>[] = [];
    const clientLow = new OpenAICompatibleChatClient({
      baseUrl: "https://openrouter.ai/api/v1",
      apiKey: "test-key",
      model: "moonshotai/kimi-k3.2-flash",
      reasoningEffort: "low",
      stream: false,
      maxRetries: 0,
      fetch: async (_input, init) => {
        seenLow.push(JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>);
        return new Response(
          JSON.stringify({
            choices: [{ message: { role: "assistant", content: "LOW" }, finish_reason: "stop" }],
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      },
    });
    const respLow = await clientLow.complete(LLMRequest.fromPrompt("hi"));
    assert.equal(respLow.rawText, "LOW");
    assert.deepEqual(seenLow[0]?.reasoning, { enabled: true, effort: "low" });

    // AnthropicChatClient also respects reasoningEffort without default 2048 budget overriding it.
    const seenAnt: Record<string, unknown>[] = [];
    const antClient = new AnthropicChatClient({
      baseUrl: "https://api.anthropic.com",
      apiKey: "test-key",
      model: "claude-sonnet-4",
      maxTokens: 10000,
      reasoningEffort: "high",
      maxRetries: 0,
      fetch: async (_input, init) => {
        seenAnt.push(JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>);
        return new Response(
          'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":5}}}\n\n' +
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n' +
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"OK"}}\n\n' +
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}\n\n' +
            'event: message_stop\ndata: {"type":"message_stop"}\n\n',
          { status: 200, headers: { "content-type": "text/event-stream" } },
        );
      },
    });
    const antResp = await antClient.complete(LLMRequest.fromPrompt("hi"));
    assert.equal(antResp.rawText, "OK");
    assert.deepEqual(seenAnt[0]?.thinking, { type: "enabled", budget_tokens: 7500 });
  });
});
