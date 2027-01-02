import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { describe, expect, it } from "vitest";
import { validateRuntimeDescriptor } from "../../src/canonical/descriptors.js";
import { SessionLeaseLost } from "../../src/canonical/errors.js";
import { createTrustedActor } from "../../src/canonical/identifiers.js";
import { AgentHooks, HookDirective, HookPoint } from "../../src/core/hooks.js";
import { AgentPipeline } from "../../src/core/pipeline.js";
import { AnthropicChatClient } from "../../src/llm/anthropic.js";
import { ModelCapabilities } from "../../src/llm/capabilities.js";
import { prepareAttachment } from "../../src/llm/multimodal.js";
import { LLMRequest, LLMResponse, type LLMService } from "../../src/llm/types.js";
import { RegistryRuntimeFactory } from "../../src/runtime/factory.js";
import { Runtime } from "../../src/runtime/runtime.js";
import { SqliteDatabase } from "../../src/store/backends/sqlite.js";
import { purgeExpired } from "../../src/store/retention.js";
import { ensureTaskSchema } from "../../src/store/schema.js";
import { SessionStore } from "../../src/store/session_store.js";

function makeDescriptor(definitionRef = "wave2.agent@215", config: Record<string, unknown> = {}) {
  return validateRuntimeDescriptor({
    schema_version: 2,
    kind: "agent",
    definition_ref: definitionRef,
    model_profile_ref: null,
    tool_profile_ref: "tools@215",
    hook_profile_ref: "hooks@215",
    resource_profile_ref: "res@215",
    config,
    host_context: {},
  });
}

function fixedLlm(fn: (req: LLMRequest, idx: number) => LLMResponse | Promise<LLMResponse>): LLMService {
  let idx = 0;
  return {
    async complete(req: LLMRequest): Promise<LLMResponse> {
      return await fn(req, idx++);
    },
    async *stream() {},
    async close(): Promise<void> {},
  };
}

/** Build a minimal valid PNG header buffer with arbitrary width & height for maxImageEdge testing. */
function makeMinimalPng(width: number, height: number): Buffer {
  const buf = Buffer.alloc(33);
  Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]).copy(buf, 0);
  buf.writeUInt32BE(13, 8);
  buf.write("IHDR", 12, "ascii");
  buf.writeUInt32BE(width, 16);
  buf.writeUInt32BE(height, 20);
  return buf;
}

describe("Wave 2 storage, lifecycle, pipeline & LLM fixes (P1-2, P1-3, P1-5, P1-14, P1-15, P1-18)", () => {
  it("P1-2: TS store strips \\x00 deeply across messages, runtime_state, timers, and inbox so \\u0000 never enters PG JSONB", async () => {
    const rawDb = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(rawDb, "pl_", { create: true });
    const store = new SessionStore(rawDb, { storeId, tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    const rt = new Runtime({ store, factory, nodeId: "n1", timersEnabled: false });
    const actor = createTrustedActor("t1", "u1", null);
    const target = await rt.openSession(makeDescriptor(), { actor });

    await store.appendMessage(target.session_id, {
      seq: 1,
      role: "assistant",
      content: "hi\0world",
      meta: { note: "bad\0meta" },
      sendIndex: 1,
    });
    await store.putRuntimeState(target.session_id, "custom:nul", { k: "val\0ue" });
    const timer = await store.createTimer(target.session_id, Date.now() + 60_000, {
      note: "timer\0bomb",
    });
    await rt.port.accept(target, "inbox\0body", { messageId: "m_nul", actor });

    const msgRow = await rawDb.fetchone(
      `SELECT content, meta_json FROM ${store.t.messages} WHERE session_id=? AND seq=1`,
      [target.session_id],
    );
    expect(String(msgRow?.content)).toBe("hiworld");
    expect(String(msgRow?.meta_json)).not.toContain("\\u0000");

    const rsRow = await rawDb.fetchone(
      `SELECT value_json FROM ${store.t.session_runtime_state} WHERE session_id=? AND state_key=?`,
      [target.session_id, `timer:${timer.timer_id}`],
    );
    expect(String(rsRow?.value_json)).not.toContain("\\u0000");
    expect(String(rsRow?.value_json)).not.toContain("\0");
    expect(String(rsRow?.value_json)).toContain("timerbomb");

    const qRow = await rawDb.fetchone(
      `SELECT content_json FROM ${store.t.follow_up_queue} WHERE session_id=? AND item_id='m_nul'`,
      [target.session_id],
    );
    expect(String(qRow?.content_json)).not.toContain("\\u0000");

    await rt.aclose();
    await rawDb.close();
  });

  it("P1-3: repair(compact) uses monotonic last_compact_seq counter, retention categories=['messages'] works on open sessions, and getResult() stays intact", async () => {
    const rawDb = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(rawDb, "pl_", { create: true });
    const store = new SessionStore(rawDb, { storeId, tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    factory.register("wave2.agent@215", () => ({
      llm: fixedLlm((_req, idx) => new LLMResponse({ rawText: `reply-${idx + 1}`, finishReason: "stop" })),
    }));
    const rt = new Runtime({ store, factory, nodeId: "n1", timersEnabled: false });
    const actor = createTrustedActor("t1", "u1", null);
    await rt.start();
    try {
      const target = await rt.openSession(makeDescriptor(), { actor });
      const r1 = await rt.client.send(target, "turn 1", { messageId: "m1", actor });
      await rt.client.wait(r1.input_ref!, { actor, deadlineMs: Date.now() + 3000 });
      const r2 = await rt.client.send(target, "turn 2", { messageId: "m2", actor });
      await rt.client.wait(r2.input_ref!, { actor, deadlineMs: Date.now() + 3000 });
      const r3 = await rt.client.send(target, "turn 3", { messageId: "m3", actor });
      await rt.client.wait(r3.input_ref!, { actor, deadlineMs: Date.now() + 3000 });

      await rt.port.repair(target, { actor, mode: "compact" });
      const sAfter = await store.getSession(target.session_id);
      // Monotonic compaction counter (1, not raw message seq 4!) matching Python store.py
      expect(Number(sAfter?.last_compact_seq)).toBe(1);

      // Age messages & session so retention evaluates open session under categories=['messages'] alone
      const oldTs = Date.now() - 40 * 86_400_000;
      await rawDb.execute(`UPDATE ${store.t.sessions} SET updated_at=? WHERE session_id=?`, [
        oldTs,
        target.session_id,
      ]);
      await rawDb.execute(`UPDATE ${store.t.messages} SET created_at=? WHERE session_id=?`, [
        oldTs,
        target.session_id,
      ]);

      const stats = await purgeExpired(store, Date.now(), {
        limit: 100,
        categories: ["messages"],
        retentionDays: { messages: 7 },
      });
      // Cold user messages compacted by compact projection ARE purged
      expect(stats.deleted.messages ?? 0).toBeGreaterThanOrEqual(1);
      // Critical: getResult() for turn 1 (un-materialized delivered row) MUST NOT break!
      const res1 = await rt.client.getResult(r1.input_ref!, { actor });
      expect(res1).not.toBeNull();
      expect(res1?.status).toBe("completed");
      expect(res1?.final_text).toBe("reply-1");
    } finally {
      await rt.aclose();
      await rawDb.close();
    }
  });

  it("P1-5: auto_close=true child with pending wake=0 inbox item does NOT auto-close and void it", async () => {
    const rawDb = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(rawDb, "pl_", { create: true });
    const store = new SessionStore(rawDb, { storeId, tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    const rt = new Runtime({ store, factory, nodeId: "n1", timersEnabled: false });
    const actor = createTrustedActor("t1", "u1", null);

    const parent = await rt.openSession(makeDescriptor("wave2.agent@215", { max_agent_depth: 2 }), { actor });
    const child = await rt.port.createChild(makeDescriptor("wave2.agent@215", { auto_close: true }), {
      parent,
      actor: createTrustedActor("t1", "u1", parent.session_id),
      callRef: {
        store_id: storeId,
        session_id: parent.session_id,
        id: 1,
        seq: 1,
        role: "assistant",
        tool_call_id: "tc1",
        send_index: 1,
        round_index: 0,
      },
      toolCallId: "tc1",
      body: "child work",
    });

    const batch = await rt.port.claim(child.target, { nodeId: "n1", bootId: "b1", ttlS: 30 });
    expect(batch).not.toBeNull();

    // Enqueue a wake=0 inbox item while child is running (pending_count=1, wake_pending_count=0)
    await rt.port.accept(child.target, "passive notice", {
      messageId: "passive_notice_1",
      actor: createTrustedActor("t1", "u1", parent.session_id),
      wake: false,
    });

    const fin = await rt.port.final(batch!, {
      status: "completed",
      finalText: "child done",
      deliverToParent: true,
    });
    expect(fin.autoClosed).toBe(false);

    const childRow = await store.getSession(child.target.session_id);
    expect(String(childRow?.lifecycle)).toBe("open");
    const pendingRow = await rawDb.fetchone(
      `SELECT status FROM ${store.t.follow_up_queue} WHERE session_id=? AND item_id='passive_notice_1'`,
      [child.target.session_id],
    );
    expect(String(pendingRow?.status)).toBe("pending");

    await rt.aclose();
    await rawDb.close();
  });

  it("P1-14: SessionLeaseLost skips SESSION_END hook and memory.remember() and is never masked", async () => {
    let sessionEndCalled = false;
    let rememberCalled = false;
    const hooks = new AgentHooks();
    hooks.register(HookPoint.SESSION_END, () => {
      sessionEndCalled = true;
      throw new Error("SESSION_END should not run or mask SessionLeaseLost");
    });

    const pipeline = new AgentPipeline({
      llm: fixedLlm(() => {
        throw new SessionLeaseLost("sess_lost");
      }),
      config: {
        systemPrompt: "sys",
        maxRounds: 2,
        memory: {
          async recall() {
            return [];
          },
          async remember() {
            rememberCalled = true;
          },
        },
      },
      hooks,
    });

    await expect(
      pipeline.run([{ role: "user", content: "hi" }], { sessionId: "sess_lost" }),
    ).rejects.toBeInstanceOf(SessionLeaseLost);
    expect(sessionEndCalled).toBe(false);
    expect(rememberCalled).toBe(false);
  });

  it("P1-15: AgentPipeline.runTurn() validates responseFormat, populates structured_output, and fails on invalid JSON", async () => {
    const rawDb = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(rawDb, "pl_", { create: true });
    const store = new SessionStore(rawDb, { storeId, tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    const schema = {
      type: "object",
      properties: { score: { type: "number" }, verdict: { type: "string" } },
      required: ["score", "verdict"],
    };
    let replyText = JSON.stringify({ score: 95, verdict: "pass" });
    factory.register("wave2.struct@215", () => ({
      llm: fixedLlm(() => new LLMResponse({ rawText: replyText, finishReason: "stop" })),
      config: {
        systemPrompt: "sys",
        responseFormat: { type: "json_schema", json_schema: { name: "grade", schema } },
      },
    }));

    const rt = new Runtime({ store, factory, nodeId: "n1", timersEnabled: false });
    const actor = createTrustedActor("t1", "u1", null);
    await rt.start();
    try {
      const sValid = await rt.openSession(makeDescriptor("wave2.struct@215"), { actor });
      const rOk = await rt.client.send(sValid, "grade this", { messageId: "m_ok", actor });
      const resOk = await rt.client.wait(rOk.input_ref!, { actor, deadlineMs: Date.now() + 3000 });
      expect(resOk.status).toBe("completed");
      expect(resOk.structured_output).toEqual({ score: 95, verdict: "pass" });

      // Invalid output violating required field must fail with structured_output_invalid
      replyText = "not valid json at all";
      const sBad = await rt.openSession(makeDescriptor("wave2.struct@215"), { actor });
      const rBad = await rt.client.send(sBad, "grade this", { messageId: "m_bad", actor });
      const resBad = await rt.client.wait(rBad.input_ref!, { actor, deadlineMs: Date.now() + 3000 });
      expect(resBad.status).toBe("failed");
      expect(resBad.error_code).toBe("structured_output_invalid");
      // Also verify descriptor.config.output_schema (spawn_agent style) auto-converts to responseFormat!
      replyText = JSON.stringify({ score: 88, verdict: "ok" });
      factory.register("wave2.outschema@215", () => ({
        llm: fixedLlm(() => new LLMResponse({ rawText: replyText, finishReason: "stop" })),
        config: { systemPrompt: "sys" },
      }));
      const sOutSchema = await rt.openSession(
        makeDescriptor("wave2.outschema@215", { output_schema: schema }),
        { actor },
      );
      const rOs = await rt.client.send(sOutSchema, "grade via output_schema", { messageId: "m_os", actor });
      const resOs = await rt.client.wait(rOs.input_ref!, { actor, deadlineMs: Date.now() + 3000 });
      expect(resOs.status).toBe("completed");
      expect(resOs.structured_output).toEqual({ score: 88, verdict: "ok" });
    } finally {
      await rt.aclose();
      await rawDb.close();
    }
  });

  it("P1-18: multimodal degrades non-native image formats & oversized maxImageEdge; Anthropic blocks non-https image URLs", async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "pl-w2-img-"));
    try {
      const heicPath = path.join(tmp, "photo.heic");
      fs.writeFileSync(heicPath, Buffer.from("fake-heic"));
      const heicPrep = prepareAttachment(
        { kind: "image", path: heicPath, mime_type: "image/heic", filename: "photo.heic" },
        new ModelCapabilities({ supportsImageInput: true, maxImageEdge: 2048 }),
      );
      expect(heicPrep.strategy).toBe("image-unsupported");

      const svgPath = path.join(tmp, "icon.svg");
      fs.writeFileSync(svgPath, "<svg></svg>");
      const svgPrep = prepareAttachment(
        { kind: "image", path: svgPath, mime_type: "image/svg+xml", filename: "icon.svg" },
        new ModelCapabilities({ supportsImageInput: true }),
      );
      expect(svgPrep.strategy).toBe("image-unsupported");

      const bigPng = path.join(tmp, "big.png");
      fs.writeFileSync(bigPng, makeMinimalPng(4096, 1024));
      const bigPrep = prepareAttachment(
        { kind: "image", path: bigPng, mime_type: "image/png", filename: "big.png" },
        new ModelCapabilities({ supportsImageInput: true, maxImageEdge: 2048 }),
      );
      expect(bigPrep.strategy).toBe("image-unsupported");

      const smallPng = path.join(tmp, "small.png");
      fs.writeFileSync(smallPng, makeMinimalPng(512, 512));
      const smallPrep = prepareAttachment(
        { kind: "image", path: smallPng, mime_type: "image/png", filename: "small.png" },
        new ModelCapabilities({ supportsImageInput: true, maxImageEdge: 2048 }),
      );
      expect(smallPrep.strategy).toBe("native-image");
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }

    // Anthropic URL scheme restriction: only https:// and data:...;base64,... allowed
    let capturedBody: Record<string, unknown> | null = null;
    const svc = new AnthropicChatClient({
      baseUrl: "https://api.anthropic.com",
      apiKey: "test-key",
      model: "claude-3-7-sonnet",
      capabilities: new ModelCapabilities({ supportsImageInput: true }),
      maxRetries: 0,
      fetch: (async (_url: unknown, init: any) => {
        capturedBody = JSON.parse(String(init?.body ?? "{}"));
        const sse = [
          'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","usage":{"input_tokens":1}}}\n\n',
          'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n',
          'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}\n\n',
          'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}\n\n',
          'event: message_stop\ndata: {"type":"message_stop"}\n\n',
        ].join("");
        return new Response(sse, {
          status: 200,
          headers: { "content-type": "text/event-stream" },
        });
      }) as typeof fetch,
    });
    await svc.complete(
      new LLMRequest({
        messages: [
          {
            role: "user",
            content: [
              { type: "image_url", image_url: { url: "file:///etc/passwd" } },
              { type: "image_url", image_url: { url: "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=" } },
              { type: "image", source: { type: "url", url: "http://169.254.169.254/latest/meta-data/" } },
              { type: "image_url", image_url: { url: "https://example.com/ok.png" } },
            ] as any,
          },
        ],
      }),
    );
    const sentBlocks = ((capturedBody as any)?.messages?.[0]?.content ?? []) as Record<string, unknown>[];
    expect(sentBlocks[0]?.type).toBe("text");
    expect(sentBlocks[1]?.type).toBe("text");
    expect(sentBlocks[2]?.type).toBe("text");
    expect(sentBlocks[3]).toEqual({
      type: "image",
      source: { type: "url", url: "https://example.com/ok.png" },
    });
  });
});
