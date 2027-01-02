import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  bytesToBase64,
  createContextStore,
  isBrowser,
  normalizeAttachmentPath,
  randomHex,
  randomUuid,
  readDefaultAttachmentBytesAsync,
  readLocalAttachmentBytesSync,
  sha256Hex,
  utf8ByteLength,
} from "../../src/platform/browser.js";
import { VERSION } from "../../src/version.js";

describe("browser platform adapter & VERSION parity", () => {
  it("keeps VERSION constant in sync with package.json", () => {
    const pkg = JSON.parse(readFileSync(resolve(import.meta.dirname, "../../package.json"), "utf8")) as {
      version: string;
    };
    expect(VERSION).toBe(pkg.version);
  });

  it("matches Node crypto SHA-256 bit-for-bit across ASCII, UTF-8, and multi-block inputs", () => {
    const samples = [
      "",
      "abc",
      "hello world",
      "中文测试 🚀 emoji & multi-byte UTF-8",
      "a".repeat(55),
      "a".repeat(56),
      "a".repeat(64),
      "power-loop-ts/browser:".repeat(40),
    ];
    for (const s of samples) {
      const expected = createHash("sha256").update(s, "utf8").digest("hex");
      expect(sha256Hex(s)).toBe(expected);
    }
  });

  it("provides async-safe context store, base64, utf8 length, and random helpers", async () => {
    expect(isBrowser).toBe(true);
    const store = createContextStore<string>();
    expect(store.getStore()).toBeUndefined();

    const syncOut = store.run("outer", () => {
      expect(store.getStore()).toBe("outer");
      return store.run("inner", () => {
        expect(store.getStore()).toBe("inner");
        return "ok";
      });
    });
    expect(syncOut).toBe("ok");
    expect(store.getStore()).toBeUndefined();

    const asyncOut = await store.run("async-ctx", async () => {
      await Promise.resolve();
      expect(store.getStore()).toBe("async-ctx");
      return 42;
    });
    expect(asyncOut).toBe(42);
    expect(store.getStore()).toBeUndefined();

    expect(() =>
      store.run("throw-ctx", () => {
        throw new Error("boom");
      }),
    ).toThrow("boom");
    expect(store.getStore()).toBeUndefined();

    expect(utf8ByteLength("你好")).toBe(6);
    expect(bytesToBase64(new Uint8Array([72, 105, 33]))).toBe("SGkh");
    expect(randomHex(8)).toMatch(/^[0-9a-f]{16}$/);
    expect(randomUuid()).toMatch(/^[0-9a-f-]{36}$/i);
    expect(normalizeAttachmentPath("  a\\b//c.png ")).toBe("a/b/c.png");
    expect(() => readLocalAttachmentBytesSync("/etc/passwd", 1024)).toThrow(/unavailable in browser/i);
    await expect(
      readDefaultAttachmentBytesAsync(
        { path: "a.png", filename: "a.png", mime_type: "image/png", kind: "image", ref: "" },
        1024,
      ),
    ).resolves.toBeNull();
  });

  it("exports a browser entrypoint that runs a multi-turn tool-calling AgentPipeline over fetch", async () => {
    const browserMod = await import("../../src/browser.js");
    let callCount = 0;
    const mockFetch: typeof globalThis.fetch = async () => {
      callCount += 1;
      const payload =
        callCount === 1
          ? {
              id: "cmpl-1",
              choices: [
                {
                  index: 0,
                  finish_reason: "tool_calls",
                  message: {
                    role: "assistant",
                    content: null,
                    tool_calls: [
                      {
                        id: "tc_1",
                        type: "function",
                        function: { name: "add", arguments: JSON.stringify({ a: 2, b: 3 }) },
                      },
                    ],
                  },
                },
              ],
              usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 },
            }
          : {
              id: "cmpl-2",
              choices: [
                {
                  index: 0,
                  finish_reason: "stop",
                  message: { role: "assistant", content: "The sum is 5." },
                },
              ],
              usage: { prompt_tokens: 20, completion_tokens: 6, total_tokens: 26 },
            };
      return new Response(JSON.stringify(payload), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    };
    const llm = new browserMod.OpenAICompatibleChatClient({
      baseUrl: "https://example.invalid/v1",
      apiKey: "test-key",
      model: "test-model",
      stream: false,
      fetch: mockFetch,
    });
    const tools = new browserMod.ToolRegistry();
    tools.register(
      {
        name: "add",
        description: "Add two numbers",
        inputSchema: {
          type: "object",
          properties: { a: { type: "number" }, b: { type: "number" } },
          required: ["a", "b"],
        },
      },
      (args) => String(Number(args.a) + Number(args.b)),
    );
    const pipeline = new browserMod.AgentPipeline({
      llm,
      toolRegistry: tools,
      config: { systemPrompt: "You are helpful." },
    });
    const res = await pipeline.run([{ role: "user", content: "What is 2 + 3?" }]);
    expect(res.status).toBe("completed");
    expect(res.finalText).toBe("The sum is 5.");
    expect(callCount).toBe(2);
  });
});
