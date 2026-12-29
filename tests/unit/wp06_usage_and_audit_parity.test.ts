import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { describe, expect, it } from "vitest";
import {
  AnthropicChatClient,
  addUsage,
  DefaultTokenUsageExtractor,
  emptyUsage,
  ensureTaskSchema,
  LLMNonRetryable,
  LLMRequest,
  LLMResponse,
  type LLMService,
  LLMTimeout,
  normalizeUsage,
  OpenAICompatibleChatClient,
  SessionStore,
  SqliteDatabase,
  StatefulAgentLoop,
} from "../../src/index.js";

describe("WP-06 & WP-10 power-loop-ts v2.0.3 audit regressions", () => {
  it("W8-01 + NEW-V8-03: normalizes OpenAI, DeepSeek, Anthropic, Gemini camelCase, and multimodal image tokens identically", () => {
    // 1. Anthropic input + cache read + cache creation
    const anth = normalizeUsage({
      input_tokens: 100,
      cache_read_input_tokens: 900,
      cache_creation_input_tokens: 500,
      output_tokens: 50,
    });
    expect(anth.prompt_tokens).toBe(1500);
    expect(anth.completion_tokens).toBe(50);
    expect(anth.total_tokens).toBe(1550);
    expect(anth.prompt_cached_tokens).toBe(900);
    expect(anth.cached_tokens).toBe(900);
    expect(anth.prompt_cache_miss_tokens).toBe(600);
    expect(anth.cache_miss_tokens).toBe(600);
    expect(anth.prompt_cache_write_tokens).toBe(500);
    expect(anth.cache_write_tokens).toBe(500);
    expect(anth.cache_creation_tokens).toBe(500);

    // 2. OpenAI / Qwen multimodal prompt_tokens_details.image_tokens + cached_tokens
    const oai = normalizeUsage({
      prompt_tokens: 1000,
      completion_tokens: 100,
      total_tokens: 1100,
      prompt_tokens_details: { cached_tokens: 200, image_tokens: 500, audio_tokens: 20, text_tokens: 280 },
      completion_tokens_details: { reasoning_tokens: 40, accepted_prediction_tokens: 12 },
    });
    expect(oai.prompt_tokens).toBe(1000);
    expect(oai.cached_tokens).toBe(200);
    expect(oai.prompt_image_tokens).toBe(500);
    expect(oai.image_tokens).toBe(500);
    expect(oai.prompt_audio_tokens).toBe(20);
    expect(oai.prompt_text_tokens).toBe(280);
    expect(oai.reasoning_tokens).toBe(40);
    expect(oai.accepted_prediction_tokens).toBe(12);
    expect(oai.cache_write_tokens).toBeNull();

    // 3. DeepSeek prompt_cache_hit_tokens + prompt_cache_miss_tokens
    const ds = normalizeUsage({
      prompt_tokens: 1200,
      completion_tokens: 80,
      prompt_cache_hit_tokens: 1000,
      prompt_cache_miss_tokens: 200,
    });
    expect(ds.prompt_tokens).toBe(1200);
    expect(ds.cached_tokens).toBe(1000);
    expect(ds.prompt_cache_miss_tokens).toBe(200);
    expect(ds.total_tokens).toBe(1280);

    // 4. Gemini camelCase usageMetadata (including thoughtsTokenCount)
    const gemRaw = {
      promptTokenCount: 1500,
      candidatesTokenCount: 120,
      totalTokenCount: 1920,
      cachedContentTokenCount: 900,
      thoughtsTokenCount: 300,
    };
    const gemNorm = normalizeUsage(gemRaw);
    expect(gemNorm.prompt_tokens).toBe(1500);
    expect(gemNorm.completion_tokens).toBe(120);
    expect(gemNorm.total_tokens).toBe(1920);
    expect(gemNorm.cached_tokens).toBe(900);
    expect(gemNorm.reasoning_tokens).toBe(300);
    expect(gemNorm.completion_reasoning_tokens).toBe(300);

    const gemExt = new DefaultTokenUsageExtractor().extract({ usageMetadata: gemRaw });
    expect(gemExt).not.toBeNull();
    expect(gemExt!.prompt_tokens).toBe(1500);
    expect(gemExt!.completion_tokens).toBe(120);
    expect(gemExt!.cached_tokens).toBe(900);
    expect(gemExt!.reasoning_tokens).toBe(300);

    // 5. addUsage preserves & sums cache_write_tokens and multimodal fields
    const sum = addUsage(addUsage(emptyUsage(), anth), oai);
    expect(sum.prompt_tokens).toBe(2500);
    expect(sum.completion_tokens).toBe(150);
    expect(sum.cached_tokens).toBe(1100);
    expect(sum.cache_write_tokens).toBe(500);
    expect(sum.prompt_cache_write_tokens).toBe(500);
    expect(sum.prompt_image_tokens).toBe(500);
    expect(sum.image_tokens).toBe(500);
    expect(sum.prompt_audio_tokens).toBe(20);
    expect(sum.accepted_prediction_tokens).toBe(12);
  });

  it("W8-02: file-backed SqliteDatabase sets auto_vacuum=INCREMENTAL and close() drains in-flight tx", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pl-sqlite-w802-"));
    const dbPath = path.join(tmpDir, "test.sqlite");
    const db = SqliteDatabase.connect(dbPath);
    try {
      const av = await db.fetchone("PRAGMA auto_vacuum");
      const fk = await db.fetchone("PRAGMA foreign_keys");
      const sync = await db.fetchone("PRAGMA synchronous");
      expect(Number(av?.auto_vacuum)).toBe(2); // INCREMENTAL
      expect(Number(fk?.foreign_keys)).toBe(1); // ON
      expect(Number(sync?.synchronous)).toBe(1); // NORMAL

      await db.execute("CREATE TABLE kv (k TEXT PRIMARY KEY, v TEXT)");

      let txCompleted = false;
      const txPromise = db.transaction(async (tx) => {
        await tx.execute("INSERT INTO kv (k, v) VALUES (?, ?)", ["a", "1"]);
        await new Promise((r) => setTimeout(r, 30));
        await tx.execute("INSERT INTO kv (k, v) VALUES (?, ?)", ["b", "2"]);
        txCompleted = true;
      });
      // Calling close() concurrently MUST wait for txPromise rather than failing mid-tx
      const closePromise = db.close();
      await Promise.all([txPromise, closePromise]);
      expect(txCompleted).toBe(true);

      const db2 = SqliteDatabase.connect(dbPath);
      try {
        const rows = await db2.fetchall("SELECT k, v FROM kv ORDER BY k");
        expect(rows).toEqual([
          { k: "a", v: "1" },
          { k: "b", v: "2" },
        ]);
      } finally {
        await db2.close();
      }
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it("W8-04 / NEW-V8-05: StatefulAgentLoop persists send_index before pipeline.run() and heals dangling tool_calls even at equal length", async () => {
    const db = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(db, "pl_", { create: true });
    const store = new SessionStore(db, { storeId, tablePrefix: "pl_" });
    try {
      let seenSendIndexDuringLlm: number | null = null;
      let observedMessages: unknown[] = [];

      const llm: LLMService = {
        async complete(req: LLMRequest): Promise<LLMResponse> {
          const sess = await store.getSession("s_heal");
          seenSendIndexDuringLlm = Number(sess?.send_index ?? 0);
          observedMessages = req.messages;
          return new LLMResponse({ rawText: "healed ok", finishReason: "stop" });
        },
        async *stream() {
          yield {
            deltaText: "healed ok",
            think: "",
            toolCalls: [],
            tokenUsage: null,
            finishReason: "stop",
            isFinal: true,
          };
        },
        async close() {},
      };

      const loop = new StatefulAgentLoop({ llm, store });
      await loop.newSession({ sessionId: "s_heal" });

      // Seed corrupt history: 1 orphan tool result (dropped) + 1 dangling assistant tool_call (synthesizes 1 tool result)
      // Resulting aligned array has the EXACT SAME length as input!
      await store.db.execute(
        `INSERT INTO ${store.t.messages} (session_id, seq, role, content, tool_call_id, tool_calls_json, state, meta_json, created_at)
         VALUES (?, 1, 'tool', 'orphan', 'call_orphan', NULL, 'active', '{"ord":1}', ?),
                (?, 2, 'assistant', '', NULL, ?, 'active', '{"ord":2}', ?)`,
        [
          "s_heal",
          Date.now(),
          "s_heal",
          JSON.stringify([
            { id: "call_dangle", type: "function", function: { name: "lookup", arguments: "{}" } },
          ]),
          Date.now(),
        ],
      );

      const res = await loop.send("next question", { sessionId: "s_heal" });
      expect(res.status).toBe("completed");
      // send_index was already persisted to 1 BEFORE llm.complete ran
      expect(seenSendIndexDuringLlm).toBe(1);
      // Orphan tool result dropped, dangling assistant call closed with synthetic tool result before user message
      const roles = (observedMessages as Array<{ role: string; tool_call_id?: string }>).map((m) => m.role);
      expect(roles).toEqual(["assistant", "tool", "user"]);
      expect((observedMessages[1] as { tool_call_id?: string }).tool_call_id).toBe("call_dangle");
    } finally {
      await store.close();
    }
  });

  it("W8-10: OpenAICompatibleChatClient & AnthropicChatClient enforce shared wall-clock total timeout budget and reject permanent 4xx", async () => {
    // Permanent 4xx (413, 405, 451) must not retry
    for (const status of [405, 413, 415, 451]) {
      let attempts = 0;
      const client = new OpenAICompatibleChatClient({
        baseUrl: "https://example.invalid/v1",
        apiKey: "k",
        model: "m",
        maxRetries: 3,
        retryBaseDelayS: 0.01,
        fetch: async () => {
          attempts += 1;
          return new Response("permanent err", { status });
        },
      });
      await expect(
        client.complete(new LLMRequest({ messages: [{ role: "user", content: "hi" }] })),
      ).rejects.toBeInstanceOf(LLMNonRetryable);
      expect(attempts).toBe(1);
    }

    // Shared wall-clock timeout budget: timeoutS=0.15 with maxRetries=3 MUST NOT multiply into 4*0.15s
    let oaiAttempts = 0;
    const oaiStarted = Date.now();
    const slowOai = new OpenAICompatibleChatClient({
      baseUrl: "https://example.invalid/v1",
      apiKey: "k",
      model: "m",
      timeoutS: 0.15,
      maxRetries: 3,
      retryBaseDelayS: 0.05,
      fetch: async (_url, init) => {
        oaiAttempts += 1;
        return await new Promise<Response>((_resolve, reject) => {
          init?.signal?.addEventListener("abort", () => {
            const e = new Error("TimeoutError");
            e.name = "TimeoutError";
            reject(e);
          });
        });
      },
    });
    await expect(
      slowOai.complete(new LLMRequest({ messages: [{ role: "user", content: "hi" }] })),
    ).rejects.toBeInstanceOf(LLMTimeout);
    const oaiElapsed = Date.now() - oaiStarted;
    expect(oaiAttempts).toBe(1);
    expect(oaiElapsed).toBeLessThan(400);

    // Same for AnthropicChatClient
    let anthAttempts = 0;
    const anthStarted = Date.now();
    const slowAnth = new AnthropicChatClient({
      baseUrl: "https://example.invalid",
      apiKey: "k",
      model: "claude-sonnet",
      timeoutS: 0.15,
      maxRetries: 3,
      retryBaseDelayS: 0.05,
      fetch: async (_url, init) => {
        anthAttempts += 1;
        return await new Promise<Response>((_resolve, reject) => {
          init?.signal?.addEventListener("abort", () => {
            const e = new Error("TimeoutError");
            e.name = "TimeoutError";
            reject(e);
          });
        });
      },
    });
    await expect(
      slowAnth.complete(new LLMRequest({ messages: [{ role: "user", content: "hi" }] })),
    ).rejects.toBeInstanceOf(LLMTimeout);
    const anthElapsed = Date.now() - anthStarted;
    expect(anthAttempts).toBe(1);
    expect(anthElapsed).toBeLessThan(400);
  });
});
