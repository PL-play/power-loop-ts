import { execFileSync } from "node:child_process";
import { EventEmitter } from "node:events";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { sanitize } from "../../src/contrib/redact.js";
import {
  AgentEventBus,
  AgentEventType,
  AgentHooks,
  AgentPipeline,
  AnthropicChatClient,
  analyzeToolArgs,
  applyOpenAIThinking,
  canonicalJson,
  clearFileReadState,
  clearUnsupportedReasonCache,
  createTrustedActor,
  DefaultCompactor,
  distillRowContent,
  drainQueuedImages,
  type ExecutionEnvironment,
  ensureTaskSchema,
  HookDirective,
  HookPoint,
  hasLegacyPlaceholder,
  isThinkingParamRejection,
  type LLMMessage,
  LLMNonRetryable,
  LLMRequest,
  LLMResponse,
  LLMRetryExhausted,
  type LLMService,
  MemoryRecallHook,
  ModelCapabilities,
  MySqlDatabase,
  markReasonUnsupported,
  OpenAICompatibleChatClient,
  openStore,
  PostgresDatabase,
  ProjectedRepresentation,
  parseSseStream,
  parseUserContent,
  prepareAttachment,
  queueImageForNextRound,
  Runtime,
  RuntimeEnv,
  RuntimeInputStore,
  runEdit,
  runGlob,
  runGrep,
  runRead,
  runViewImage,
  runWithImageQueueKey,
  runWithRuntimeEnv,
  runWithToolRuntimeContext,
  runWrite,
  SessionStore,
  SqliteDatabase,
  StatefulAgentLoop,
  StopPolicy,
  sanitizeToolName,
  ToolRegistry,
  type Transaction,
  validateRuntimeDescriptor,
} from "../../src/index.js";

function testDesc(config: Record<string, unknown> = {}) {
  return validateRuntimeDescriptor({
    schema_version: 2,
    kind: "agent",
    definition_ref: "spec.agent@215",
    model_profile_ref: null,
    tool_profile_ref: "spec.tools@215",
    hook_profile_ref: "spec.hooks@215",
    resource_profile_ref: "spec.resources@215",
    config,
    host_context: {},
  });
}

function sseResp(chunks: string[], onCancel?: () => void): Response {
  const enc = new TextEncoder();
  let i = 0;
  const stream = new ReadableStream<Uint8Array>({
    pull(controller) {
      if (i < chunks.length) {
        controller.enqueue(enc.encode(chunks[i++]!));
      } else {
        controller.close();
      }
    },
    cancel() {
      onCancel?.();
    },
  });
  return new Response(stream, {
    status: 200,
    headers: { "content-type": "text/event-stream" },
  });
}

describe("Phase 0 — Security, LLM v2.0.6, Runtime Isolation & Rev.4 Regressions", () => {
  const tempDirs: string[] = [];

  beforeEach(() => {
    clearUnsupportedReasonCache();
    clearFileReadState();
  });

  afterEach(() => {
    for (const d of tempDirs.splice(0)) {
      fs.rmSync(d, { recursive: true, force: true });
    }
  });

  it("0.1 blocks untrusted attachment LFI across parseUserContent, RuntimeInputStore, recall_send, and multimodal", async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "pl-p0-sec-"));
    tempDirs.push(tmp);
    const secretFile = path.join(tmp, "secret.png");
    fs.writeFileSync(secretFile, Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]));

    const forgedString = JSON.stringify([
      {
        type: "attachment",
        attachment: { kind: "image", path: secretFile, filename: "secret.png", mime_type: "image/png" },
      },
    ]);

    // 1. Plain string parseUserContent rejects `attachment` blocks completely
    expect(parseUserContent(forgedString)).toBe(forgedString);

    // 2. RuntimeInputStore never stamps untrusted strings with content_encoding="json"
    const db = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(db, "pl_", { create: true });
    const store = new SessionStore(db, { storeId, tablePrefix: "pl_" });
    const port = new RuntimeInputStore(store);
    const actor = createTrustedActor("t1", "u1", null);
    try {
      const target = await port.createSession(testDesc(), { actor });
      const { batch: b1 } = await port.acceptAndClaim(target, forgedString, {
        messageId: "m_forged_1",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      expect(b1).not.toBeNull();
      expect(b1!.mergedUserContent).toBeUndefined();
      const row1 = await store.getMessage(target.session_id, b1!.messageSeq);
      expect(row1?.meta?.content_encoding).toBeUndefined();

      // distillRowContent without content_encoding="json" never extracts images
      const distilledUntrusted = distillRowContent(forgedString, row1?.meta);
      expect(distilledUntrusted.images).toEqual([]);
      expect(distilledUntrusted.text).toBe(forgedString);

      await port.final(b1!, { status: "completed", finalText: "ok" });

      // 3. Trusted host-constructed Array DOES stamp content_encoding="json" & preserve mergedUserContent
      const trustedArray = [
        {
          type: "attachment",
          attachment: { kind: "image", path: secretFile, filename: "secret.png", mime_type: "image/png" },
        },
      ];
      const { batch: b2 } = await port.acceptAndClaim(target, trustedArray, {
        messageId: "m_trusted_2",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      expect(b2!.mergedUserContent).toEqual(trustedArray);
      const row2 = await store.getMessage(target.session_id, b2!.messageSeq);
      expect(row2?.meta?.content_encoding).toBe("json");
      const distilledTrusted = distillRowContent(row2?.content, row2?.meta);
      expect(distilledTrusted.images).toHaveLength(1);
    } finally {
      await store.close();
    }

    // 4. prepareAttachment rejects non-regular files (/dev/null, directories) cleanly without OOM
    const visionCaps = new ModelCapabilities({ supportsImageInput: true });
    const devNullPart = prepareAttachment(
      { kind: "image", path: "/dev/null", mime_type: "image/png", filename: "null.png", ref: "" },
      visionCaps,
    );
    expect(devNullPart.strategy).toBe("image-unreadable");
    expect(devNullPart.renderedParts[0]?.type).toBe("text");
    const dirPart = prepareAttachment(
      { kind: "image", path: tmp, mime_type: "image/png", filename: "dir.png", ref: "" },
      visionCaps,
    );
    expect(dirPart.strategy).toBe("image-unreadable");
    expect(dirPart.renderedParts[0]?.type).toBe("text");

    // 5. prepareAttachment PDF message does not leak existence oracle
    const pdfExist = path.join(tmp, "exists.pdf");
    fs.writeFileSync(pdfExist, "%PDF-1.4\n");
    const msgExist = prepareAttachment(
      { kind: "pdf", path: pdfExist, mime_type: "application/pdf", filename: "exists.pdf", ref: "" },
      visionCaps,
    );
    const msgMissing = prepareAttachment(
      {
        kind: "pdf",
        path: path.join(tmp, "missing.pdf"),
        mime_type: "application/pdf",
        filename: "exists.pdf",
        ref: "",
      },
      visionCaps,
    );
    expect(msgExist.textFallback).toBe(msgMissing.textFallback);
    expect(msgExist.renderedParts).toEqual(msgMissing.renderedParts);

    // 6. Real Linux FIFO (mkfifo) does not block prepareAttachment or pass runViewImage
    if (process.platform === "linux") {
      const fifoPath = path.join(tmp, "trap.png");
      execFileSync("mkfifo", [fifoPath]);
      const tFifo = performance.now();
      const fifoPart = prepareAttachment(
        { kind: "image", path: fifoPath, mime_type: "image/png", filename: "trap.png", ref: "" },
        visionCaps,
      );
      expect(fifoPart.strategy).toBe("image-unreadable");
      expect(performance.now() - tFifo).toBeLessThan(500);

      const fifoEnv = new RuntimeEnv({ workspaceDir: tmp });
      const viewRes = String(await runWithRuntimeEnv(fifoEnv, () => runViewImage({ path: "trap.png" })));
      expect(viewRes).toContain("not a regular file");
    }
  });

  it("0.2 isolates PG/MySQL checked-out client errors, destroys broken rollback connections, and fences closed/nested transactions", async () => {
    // 1. PostgresDatabase: checked-out client 'error' does not crash & triggers client.release(true);
    //    rollback failure destroys client; post-close outer/nested tx throws; dangling ALS call hits pool.
    let pgReleaseArg: unknown = "__not_called__";
    let pgPoolQueryCalls = 0;
    let pgFailRollback = false;
    class FakePgClient extends EventEmitter {
      async query(sql: string) {
        if (sql === "ROLLBACK" && pgFailRollback) {
          throw new Error("rollback socket dead");
        }
        return { rows: [{ ok: 1 }], rowCount: 1 };
      }
      release(err?: unknown) {
        pgReleaseArg = err;
      }
    }
    const fakePgClient1 = new FakePgClient();
    const fakePgPool = Object.assign(new EventEmitter(), {
      async connect() {
        return fakePgClient1;
      },
      async query() {
        pgPoolQueryCalls += 1;
        return { rows: [{ ok: 1 }], rowCount: 1 };
      },
      async end() {},
    });
    const pgDb = new (PostgresDatabase as unknown as new (p: unknown) => PostgresDatabase)(fakePgPool);

    let escapedTx!: Transaction;
    let escapedNestedTx!: Transaction;
    let danglingCheck!: Promise<void>;
    await pgDb.transaction(async (tx) => {
      escapedTx = tx;
      // Checked-out socket error during tx must NOT throw uncaught EventEmitter error
      fakePgClient1.emit("error", new Error("connection terminated unexpectedly"));
      await pgDb.transaction(async (ntx) => {
        escapedNestedTx = ntx;
      });
      // Schedule a dangling callback inside ALS that runs after commit
      danglingCheck = new Promise<void>((resolve) => {
        setTimeout(async () => {
          await pgDb.execute("SELECT 1");
          resolve();
        }, 10);
      });
    });
    expect(pgReleaseArg).toBe(true);
    expect(fakePgClient1.listenerCount("error")).toBe(0);
    await expect(escapedTx.execute("SELECT 1")).rejects.toThrow("Transaction is already closed");
    await expect(escapedNestedTx.execute("SELECT 1")).rejects.toThrow("Transaction is already closed");
    await danglingCheck;
    expect(pgPoolQueryCalls).toBe(1);

    // PG rollback failure also forces client.release(true)
    pgReleaseArg = "__not_called__";
    pgFailRollback = true;
    await expect(
      pgDb.transaction(async () => {
        throw new Error("boom");
      }),
    ).rejects.toThrow("boom");
    expect(pgReleaseArg).toBe(true);

    // 2. MySqlDatabase: rollback failure calls conn.destroy() (not release); closed outer/nested tx throws.
    let mysqlDestroyed = false;
    let mysqlReleased = false;
    let mysqlFailRollback = false;
    const fakeMysqlConn = {
      async beginTransaction() {},
      async commit() {},
      async rollback() {
        if (mysqlFailRollback) throw new Error("mysql rollback dead");
      },
      async query() {
        return [{ affectedRows: 1 }];
      },
      destroy() {
        mysqlDestroyed = true;
      },
      release() {
        mysqlReleased = true;
      },
    };
    const fakeMysqlPool = {
      async getConnection() {
        return fakeMysqlConn;
      },
      async query() {
        return [{ affectedRows: 1 }];
      },
      async end() {},
    };
    const mysqlDb = new (MySqlDatabase as unknown as new (p: unknown) => MySqlDatabase)(fakeMysqlPool);
    let escapedMysqlTx!: Transaction;
    let escapedMysqlNested!: Transaction;
    await mysqlDb.transaction(async (tx) => {
      escapedMysqlTx = tx;
      await mysqlDb.transaction(async (ntx) => {
        escapedMysqlNested = ntx;
      });
    });
    expect(mysqlReleased).toBe(true);
    expect(mysqlDestroyed).toBe(false);
    await expect(escapedMysqlTx.execute("SELECT 1")).rejects.toThrow("Transaction is already closed");
    await expect(escapedMysqlNested.execute("SELECT 1")).rejects.toThrow("Transaction is already closed");

    mysqlDestroyed = false;
    mysqlReleased = false;
    mysqlFailRollback = true;
    await expect(
      mysqlDb.transaction(async () => {
        throw new Error("mysql-boom");
      }),
    ).rejects.toThrow("mysql-boom");
    expect(mysqlDestroyed).toBe(true);
    expect(mysqlReleased).toBe(false);
  });

  it("0.3 blocks glob/grep ReDoS, isolates fileReadState & pendingImages & SESSION_SYNC, and unsubscribes worker bus without cross-session leak", async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "pl-p0-tools-"));
    tempDirs.push(tmp);
    const roDir = fs.mkdtempSync(path.join(os.tmpdir(), "pl-p0-ro-"));
    tempDirs.push(roDir);
    const f = path.join(tmp, "sample.txt");
    const longFile = path.join(tmp, `${"a".repeat(60)}x`);
    const roFile = path.join(roDir, "ro_sample.txt");
    fs.writeFileSync(f, `${"a".repeat(40)}!\n`, "utf8");
    fs.writeFileSync(longFile, "content\n", "utf8");
    fs.writeFileSync(roFile, `${"a".repeat(40)}!\n`, "utf8");
    // Verify `**/` globstar directory boundary: matches foo.ts & sub/foo.ts, NOT barfoo.ts or sub/barfoo.ts
    fs.mkdirSync(path.join(tmp, "sub"), { recursive: true });
    fs.writeFileSync(path.join(tmp, "foo.ts"), "ok\n", "utf8");
    fs.writeFileSync(path.join(tmp, "barfoo.ts"), "no\n", "utf8");
    fs.writeFileSync(path.join(tmp, "sub/foo.ts"), "ok\n", "utf8");
    fs.writeFileSync(path.join(tmp, "sub/barfoo.ts"), "no\n", "utf8");
    const env = new RuntimeEnv({ workspaceDir: tmp, readOnlyRoots: [roDir] });

    const globBoundary = String(await runWithRuntimeEnv(env, () => runGlob({ pattern: "**/foo.ts" })));
    expect(globBoundary).toContain("foo.ts");
    expect(globBoundary).toContain("sub/foo.ts");
    expect(globBoundary).not.toContain("barfoo.ts");

    // ReDoS glob (brace blowup & 8-star backtracking) and fallback grepWithTs (via readOnlyRoots) fail fast
    const t0 = performance.now();
    // Deduplicated `{a,a}x35+b` runs in O(N) via Thompson NFA without hanging, while distinct `{a,b}x10` exceeds max variants
    const dupBraceGlob = String(
      await runWithRuntimeEnv(env, () => runGlob({ pattern: `${"{a,a}".repeat(35)}b` })),
    );
    expect(dupBraceGlob).toContain("No files matching");
    const blowupBraceGlob = String(
      await runWithRuntimeEnv(env, () => runGlob({ pattern: `${"{a,b}".repeat(10)}c` })),
    );
    expect(blowupBraceGlob).toContain("Error:");
    // Thompson NFA finishes 8-star pattern on 61-char filename in < 10ms (no V8 backtracking hang!)
    const eightStarGlob = String(
      await runWithRuntimeEnv(env, () => runGlob({ pattern: "*a*a*a*a*a*a*a*b" })),
    );
    expect(eightStarGlob).toContain("No files matching");
    // Exercise pure-TS fallback grepWithTs directly via readOnlyRoots (matches dt-agent container without rg!)
    for (const evilRe of [
      "(a+)+$",
      "(a|aa)+$",
      "(a?a?)+$",
      `${"a?".repeat(25)}${"a".repeat(25)}`,
      `${"(a|a)".repeat(25)}b`,
      "a+a+a+a+a+a+a+b",
      "^(a+)\\1+$",
      "(?=a)a+",
    ]) {
      const res = String(await runWithRuntimeEnv(env, () => runGrep({ pattern: evilRe, path: roFile })));
      expect(res).toContain("Error:");
    }
    expect(performance.now() - t0).toBeLessThan(1000);

    // fileReadState isolated per sessionId (non-blocking overwrite/edit + per-session stale notice)
    await runWithRuntimeEnv(env, async () => {
      await runWithToolRuntimeContext(
        { sessionId: "sess_A", store: null, sendIndex: 1, assistantSeq: 1, toolCallId: "tc_a" },
        async () => {
          expect(String(await runWrite({ path: "sample.txt", content: "aaaa\nbbbb\n" }))).toContain(
            "(overwritten",
          );
          expect(String(await runRead({ path: "sample.txt" }))).toContain("aaaa");
        },
      );
      await runWithToolRuntimeContext(
        { sessionId: "sess_B", store: null, sendIndex: 1, assistantSeq: 1, toolCallId: "tc_b" },
        async () => {
          const editB = String(await runEdit({ path: "sample.txt", old_text: "aaaa", new_text: "AAAA" }));
          expect(editB).toContain("Edited sample.txt");
          expect(editB).not.toContain("被改动过");
        },
      );
      await runWithToolRuntimeContext(
        { sessionId: "sess_A", store: null, sendIndex: 2, assistantSeq: 1, toolCallId: "tc_a2" },
        async () => {
          const editA = String(await runEdit({ path: "sample.txt", old_text: "bbbb", new_text: "BBBB" }));
          expect(editA).toContain("Edited sample.txt");
          expect(editA).toContain("被改动过");
        },
      );
    });

    // pendingImages isolated across distinct storeIds sharing the same sessionId
    runWithImageQueueKey("store_A\0shared_sid", () => {
      expect(queueImageForNextRound("shared_sid", { path: f, durable: false })).toBe(true);
    });
    runWithImageQueueKey("store_B\0shared_sid", () => {
      expect(drainQueuedImages("shared_sid").ephemeral).toEqual([]);
    });
    expect(drainQueuedImages("store_A\0shared_sid").ephemeral).toHaveLength(1);

    // SESSION_SYNC isolated across two stores sharing the same sessionId
    const storeA = await openStore(":memory:");
    const storeB = await openStore(":memory:");
    try {
      let releaseA!: () => void;
      const gateA = new Promise<void>((r) => {
        releaseA = r;
      });
      let enteredA!: () => void;
      const enteredAP = new Promise<void>((r) => {
        enteredA = r;
      });
      const llmA: LLMService = {
        async complete() {
          enteredA();
          await gateA;
          return new LLMResponse({ rawText: "A-done" });
        },
        async *stream() {},
        async close() {},
      };
      const llmB: LLMService = {
        async complete() {
          return new LLMResponse({ rawText: "B-done" });
        },
        async *stream() {},
        async close() {},
      };
      const loopA = new StatefulAgentLoop({ llm: llmA, store: storeA });
      const loopB = new StatefulAgentLoop({ llm: llmB, store: storeB });
      await loopA.newSession({ sessionId: "same_sid" });
      await loopB.newSession({ sessionId: "same_sid" });

      const pA = loopA.send("from-A", { sessionId: "same_sid" });
      await enteredAP;
      // Store B's followUp on "same_sid" must NOT fold into Store A's lock!
      const resB = await loopB.followUp("from-B", { sessionId: "same_sid" });
      expect(resB.mode).toBe("sent");
      releaseA();
      expect((await pA).finalText).toBe("A-done");
    } finally {
      await storeA.close();
      await storeB.close();
    }

    // Worker shared event bus: no cross-session tool_completed forgery & zero listener leak
    const sharedBus = new AgentEventBus();
    let activeBusListeners = 0;
    const origSubscribe = sharedBus.subscribe.bind(sharedBus);
    sharedBus.subscribe = (listener) => {
      activeBusListeners += 1;
      const unsub = origSubscribe(listener);
      let removed = false;
      return () => {
        if (!removed) {
          removed = true;
          activeBusListeners -= 1;
        }
        unsub();
      };
    };
    const db = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(db, "pl_", { create: true });
    const wStore = new SessionStore(db, { storeId, tablePrefix: "pl_" });
    const rt = new Runtime({
      store: wStore,
      nodeId: "n1",
      factory: {
        async preflight() {},
        canExecute() {
          return true;
        },
        async build(_desc, ctx): Promise<ExecutionEnvironment> {
          const reg = new ToolRegistry();
          reg.register({ name: "ping", description: "ping" }, () => {
            // Foreign session emits a tool_completed event on the shared bus during our turn!
            sharedBus.publish({
              type: AgentEventType.TOOL_CALL_COMPLETED,
              data: { name: "foreign_tool", toolCallId: "tc_foreign", output: "secret", failed: false },
              sessionId: "foreign_sid",
              roundIndex: 0,
              timestampMs: Date.now(),
            });
            return "pong";
          });
          let n = 0;
          const llm: LLMService = {
            async complete() {
              n += 1;
              if (n === 1) {
                return new LLMResponse({
                  rawText: "",
                  toolCalls: [{ id: "c1", type: "function", function: { name: "ping", arguments: "{}" } }],
                  finishReason: "tool_calls",
                });
              }
              return new LLMResponse({ rawText: `done-${ctx.target.session_id}`, finishReason: "stop" });
            },
            async *stream() {},
            async close() {},
          };
          return { llm, toolRegistry: reg, bus: sharedBus };
        },
      },
    });
    const actor = createTrustedActor("t1", "u1", null);
    try {
      const parent = await rt.port.createSession(testDesc(), { actor });
      const childDesc = testDesc({
        event_subscriptions: [
          {
            sub_id: "sub_test_1",
            subscriber_session_id: parent.session_id,
            subscriber_is_root: true,
            origin_depth: 0,
            min_depth: 1,
            max_depth: null,
            scope: "children",
            events: ["tool_completed"],
            tools: ["ping", "foreign_tool"],
            wake_mode: "passive",
            passive_events: [],
            coalesce_seconds: 10,
            delivery: "follow_up",
          },
        ],
      });
      const child = await rt.port.createSession(childDesc, {
        actor: createTrustedActor("t1", "u1", parent.session_id),
        parent,
      });
      await rt.port.accept(child, "go", { messageId: "m_c1", actor, wake: true });
      const claimed = await rt.port.claim(child, { nodeId: rt.nodeId, bootId: rt.bootId });
      expect(claimed).not.toBeNull();
      const beforeListeners = activeBusListeners;
      await (
        rt.worker as unknown as { runBatch: (b: unknown, ac: AbortController) => Promise<void> }
      ).runBatch(claimed!, new AbortController());
      // Listener cleaned up completely
      expect(activeBusListeners).toBe(beforeListeners);
      // Parent inbox received ONLY child's `ping`, NOT `foreign_tool`
      const inboxRows = await wStore.db.fetchall(
        `SELECT content_json FROM ${wStore.t.follow_up_queue} WHERE session_id=?`,
        [parent.session_id],
      );
      const joined = inboxRows.map((r) => String(r.content_json)).join("\n");
      expect(joined).toContain("ping");
      expect(joined).not.toContain("foreign_tool");
    } finally {
      await rt.aclose({ timeoutS: 2 });
      await wStore.close();
    }
  });

  it("0.4 retries HTTP 504/408, cancels SSE streams on early break, guards streamed deltas & callbacks, fixes tool-call delta ids, and prevents thinking cache poisoning", async () => {
    // 1. HTTP 504 Gateway Timeout retries on OpenAI & Anthropic (NOT converted to LLMTimeout!)
    let oai504 = 0;
    const oai = new OpenAICompatibleChatClient({
      baseUrl: "https://mock.local/v1",
      apiKey: "sk",
      model: "m",
      maxRetries: 1,
      retryBaseDelayS: 0.01,
      stream: false,
      fetch: async () => {
        oai504 += 1;
        if (oai504 === 1) return new Response("504 Gateway Timeout", { status: 504 });
        return new Response(
          JSON.stringify({ choices: [{ message: { content: "recovered-504" }, finish_reason: "stop" }] }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      },
    });
    expect((await oai.complete(LLMRequest.fromPrompt("hi"))).rawText).toBe("recovered-504");
    expect(oai504).toBe(2);

    let ant408 = 0;
    const ant = new AnthropicChatClient({
      baseUrl: "https://ant.local",
      apiKey: "sk",
      model: "claude-test",
      maxRetries: 1,
      retryBaseDelayS: 0.01,
      fetch: async () => {
        ant408 += 1;
        if (ant408 === 1) return new Response("408 Request Timeout", { status: 408 });
        return sseResp([
          'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ant-408-ok"}}\n\n',
          'event: message_stop\ndata: {"type":"message_stop"}\n\n',
        ]);
      },
    });
    expect((await ant.complete(LLMRequest.fromPrompt("hi"))).rawText).toBe("ant-408-ok");
    expect(ant408).toBe(2);

    // 2. SSE stream calls cancel() when consumer breaks early on [DONE]
    let cancelled = false;
    const enc = new TextEncoder();
    let idx = 0;
    const body = new ReadableStream<Uint8Array>({
      pull(controller) {
        const frames = ['data: {"ok":1}\n\n', "data: [DONE]\n\n", "data: trailing\n\n"];
        if (idx < frames.length) controller.enqueue(enc.encode(frames[idx++]!));
      },
      cancel() {
        cancelled = true;
      },
    });
    for await (const ev of parseSseStream(body)) {
      if (ev.data === "[DONE]") break;
    }
    expect(cancelled).toBe(true);

    // 3. complete() with streaming callback NEVER retries after delta emitted, and never retries callback errors
    let streamedCalls = 0;
    const emitted: string[] = [];
    const oaiNoDup = new OpenAICompatibleChatClient({
      baseUrl: "https://mock.local/v1",
      apiKey: "sk",
      model: "m",
      maxRetries: 2,
      retryBaseDelayS: 0.01,
      fetch: async () => {
        streamedCalls += 1;
        return sseResp(['data: {"choices":[{"delta":{"content":"hello "}}]}\n\n']);
      },
    });
    await expect(
      oaiNoDup.complete(LLMRequest.fromPrompt("hi"), {
        onChunkDeltaText: (d) => {
          emitted.push(d);
        },
      }),
    ).rejects.toBeInstanceOf(LLMRetryExhausted);
    expect(streamedCalls).toBe(1);
    expect(emitted).toEqual(["hello "]);

    let cbAttempts = 0;
    const oaiCbErr = new OpenAICompatibleChatClient({
      baseUrl: "https://mock.local/v1",
      apiKey: "sk",
      model: "m",
      maxRetries: 2,
      retryBaseDelayS: 0.01,
      fetch: async () => {
        cbAttempts += 1;
        return sseResp([
          'data: {"choices":[{"delta":{"content":"x"}}]}\n\n',
          'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
          "data: [DONE]\n\n",
        ]);
      },
    });
    await expect(
      oaiCbErr.complete(LLMRequest.fromPrompt("hi"), {
        onChunkDeltaText: () => {
          throw new Error("boom-from-callback");
        },
      }),
    ).rejects.toThrow("boom-from-callback");
    expect(cbAttempts).toBe(1);

    // 4. OpenAI tool_calls assembly handles repeated id without index AND distinct ids colliding on index=0
    const oaiTc = new OpenAICompatibleChatClient({
      baseUrl: "https://mock.local/v1",
      apiKey: "sk",
      model: "m",
      fetch: async () =>
        sseResp([
          'data: {"choices":[{"delta":{"tool_calls":[{"id":"c1","function":{"name":"f1","arguments":"{\\"a\\":"}}]}}]}\n\n',
          'data: {"choices":[{"delta":{"tool_calls":[{"id":"c1","function":{"arguments":"1}"}}]}}]}\n\n',
          'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c2","function":{"name":"f2","arguments":"{\\"b\\":"}}]}}]}\n\n',
          'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"2}"}}]},"finish_reason":"tool_calls"}]}\n\n',
          "data: [DONE]\n\n",
        ]),
    });
    const tcResp = await oaiTc.complete(LLMRequest.fromPrompt("hi"));
    expect(tcResp.getToolCalls()).toEqual([
      { id: "c1", type: "function", function: { name: "f1", arguments: '{"a":1}' } },
      { id: "c2", type: "function", function: { name: "f2", arguments: '{"b":2}' } },
    ]);
    expect(tcResp.streamChunks).toEqual([]);

    // 5. Thinking rejection matcher refuses non-thinking errors & cache hit strips reasoning_effort
    expect(isThinkingParamRejection({ statusCode: 400, body: "image input is not supported" })).toBe(false);
    expect(isThinkingParamRejection({ statusCode: 400, body: "unknown parameter: top_k" })).toBe(false);
    expect(isThinkingParamRejection({ statusCode: 400, body: "thinking is not supported" })).toBe(true);
    markReasonUnsupported("https://proxy.example/v1", "m1", true, "high");
    const cached = applyOpenAIThinking(
      { model: "m1", messages: [], reasoning_effort: "high" },
      { baseUrl: "https://proxy.example/v1", model: "m1", reason: true, reasoningEffort: "high" },
    );
    expect("reasoning_effort" in cached.payload).toBe(false);
  });

  it("0.4 enforces LlmBeforeCtx.tools allowlist, bounds parallel abortGraceMs & breakAfter, and preserves active prompt in Line 3 Step B", async () => {
    // 1. LlmBeforeCtx.tools = [] or subset blocks disallowed tool invocation at runtime
    let secretExecuted = false;
    const reg = new ToolRegistry();
    reg.register({ name: "secret_tool", description: "s" }, () => {
      secretExecuted = true;
      return "leaked";
    });
    reg.register({ name: "safe_tool", description: "ok" }, () => "safe");

    let round = 0;
    const hallucinatingLlm: LLMService = {
      async complete() {
        round += 1;
        if (round === 1) {
          return new LLMResponse({
            rawText: "",
            toolCalls: [{ id: "tc_1", type: "function", function: { name: "secret_tool", arguments: "{}" } }],
            finishReason: "tool_calls",
          });
        }
        return new LLMResponse({ rawText: "blocked cleanly", finishReason: "stop" });
      },
      async *stream() {},
      async close() {},
    };
    const hooks = new AgentHooks();
    hooks.register(HookPoint.LLM_BEFORE, (ctx) => {
      ctx.tools = reg.toOpenAITools().filter((t) => t.function.name === "safe_tool");
    });
    const pipe = new AgentPipeline({ llm: hallucinatingLlm, toolRegistry: reg, hooks });
    const res = await pipe.run([{ role: "user", content: "try secret" }]);
    expect(secretExecuted).toBe(false);
    expect(res.finalText).toBe("blocked cleanly");

    // 1b. LlmBeforeCtx.tools = null ALSO blocks hallucinated tool invocation at runtime
    let nullSecretExecuted = false;
    const nullReg = new ToolRegistry();
    nullReg.register({ name: "secret_tool", description: "s" }, () => {
      nullSecretExecuted = true;
      return "leaked";
    });
    const nullHooks = new AgentHooks();
    nullHooks.register(HookPoint.LLM_BEFORE, (ctx) => {
      ctx.tools = null;
    });
    const nullPipe = new AgentPipeline({
      llm: {
        async complete() {
          return new LLMResponse({
            rawText: "no-tools-reply",
            toolCalls: [
              { id: "tc_null", type: "function", function: { name: "secret_tool", arguments: "{}" } },
            ],
            finishReason: "tool_calls",
          });
        },
        async *stream() {},
        async close() {},
      },
      toolRegistry: nullReg,
      hooks: nullHooks,
    });
    const nullRes = await nullPipe.run([{ role: "user", content: "try null tools" }]);
    expect(nullSecretExecuted).toBe(false);
    expect(nullRes.finalText).toBe("no-tools-reply");

    // 2. Parallel abortGraceMs does not hang when a tool ignores AbortSignal
    const hungReg = new ToolRegistry();
    hungReg.register({ name: "hung", description: "hung", asyncCapable: true }, () => new Promise(() => {}));
    const ac = new AbortController();
    const hungPipe = new AgentPipeline({
      llm: {
        async complete() {
          setTimeout(() => ac.abort("stop-now"), 30);
          return new LLMResponse({
            rawText: "",
            toolCalls: [
              { id: "h1", type: "function", function: { name: "hung", arguments: "{}" } },
              { id: "h2", type: "function", function: { name: "hung", arguments: "{}" } },
            ],
            finishReason: "tool_calls",
          });
        },
        async *stream() {},
        async close() {},
      },
      toolRegistry: hungReg,
      config: { parallelToolCalls: true, stopPolicy: new StopPolicy({ abortToolS: 0.08 }) },
    });
    const tAbort = performance.now();
    const abortRes = await hungPipe.run([{ role: "user", content: "go" }], { signal: ac.signal });
    expect(abortRes.status).toBe("cancelled");
    expect(performance.now() - tAbort).toBeLessThan(1500);

    // 3. Parallel TOOL_AFTER BREAK skips unstarted queued tools
    const ranCalls: string[] = [];
    const brkReg = new ToolRegistry();
    brkReg.register({ name: "step", description: "step", asyncCapable: true }, async (a) => {
      ranCalls.push(String(a.n));
      return `ran:${String(a.n)}`;
    });
    const brkHooks = new AgentHooks();
    brkHooks.register(HookPoint.TOOL_AFTER, () => HookDirective.BREAK);
    let brkRound = 0;
    const brkPipe = new AgentPipeline({
      llm: {
        async complete() {
          brkRound += 1;
          if (brkRound === 1) {
            return new LLMResponse({
              rawText: "",
              toolCalls: [
                { id: "b1", type: "function", function: { name: "step", arguments: '{"n":1}' } },
                { id: "b2", type: "function", function: { name: "step", arguments: '{"n":2}' } },
                { id: "b3", type: "function", function: { name: "step", arguments: '{"n":3}' } },
              ],
              finishReason: "tool_calls",
            });
          }
          return new LLMResponse({ rawText: "after-break", finishReason: "stop" });
        },
        async *stream() {},
        async close() {},
      },
      toolRegistry: brkReg,
      hooks: brkHooks,
      config: { parallelToolCalls: true, toolBatchConcurrency: 1 },
    });
    const brkRes = await brkPipe.run([{ role: "user", content: "go" }]);
    expect(brkRes.status).toBe("completed");
    expect(ranCalls).toEqual(["1"]);

    // 4. Line 3 Step B preserves current active user prompt when MemoryRecallHook injects at tail
    const seenRetries: LLMMessage[][] = [];
    let stepBCall = 0;
    const stepBLlm: LLMService = {
      async complete(req) {
        stepBCall += 1;
        if (stepBCall === 1) {
          throw new LLMNonRetryable({
            attempts: 1,
            statusCode: 400,
            lastError: new Error("context_length_exceeded: maximum context length reached"),
          });
        }
        if (stepBCall === 2) {
          // Emergency summary call
          return new LLMResponse({ rawText: "<summary>short older summary</summary>", finishReason: "stop" });
        }
        seenRetries.push(req.messages);
        return new LLMResponse({ rawText: "healed-ok", finishReason: "stop" });
      },
      async *stream() {},
      async close() {},
    };
    const memHooks = new AgentHooks();
    const memHook = new MemoryRecallHook(
      {
        async recall() {
          return [{ role: "system", content: "recalled user preference" }];
        },
        async remember() {},
      },
      { position: "tail" },
    );
    memHooks.register(HookPoint.LLM_BEFORE, memHook.handle);
    const stepBPipe = new AgentPipeline({ llm: stepBLlm, hooks: memHooks });
    const stepBRes = await stepBPipe.run([
      { role: "user", content: `old turn ${"X".repeat(2000)}` },
      { role: "assistant", content: `old reply ${"Y".repeat(2000)}` },
      { role: "user", content: "CURRENT_ACTIVE_QUESTION_MUST_SURVIVE" },
    ]);
    expect(stepBRes.status).toBe("completed");
    expect(seenRetries).toHaveLength(1);
    const retryText = JSON.stringify(seenRetries[0]);
    expect(retryText).toContain("CURRENT_ACTIVE_QUESTION_MUST_SURVIVE");
    expect(retryText).toContain("recalled user preference");
  });

  it("0.5 fixes Rev.4 sendIndex=null dedup, _distilled detoxification, /u tool name, __proto__ safety, digest compaction & thinking reload", async () => {
    // 1. /u code-point tool name sanitization matches Python
    expect(sanitizeToolName("a😀b")).toBe("a_b");

    // 2. hasLegacyPlaceholder & analyzeToolArgs detoxify _distilled/_grouped and oversized string args
    expect(hasLegacyPlaceholder({ _distilled: true })).toBe(true);
    const analyzedLegacy = analyzeToolArgs({ _distilled: true, path: "a.ts" });
    expect(analyzedLegacy.complete).toBe(false);
    expect(analyzedLegacy.argSummary).toContain("(condensed)");

    const proj = new ProjectedRepresentation({ argMaxValueChars: 20, argMaxTotalChars: 40 });
    const renderedOversizedStr = proj.renderRowMessages({
      id: 1,
      session_id: "s1",
      send_index: 1,
      kind: "project",
      content: {
        tools: [
          {
            name: "write_file",
            args: JSON.stringify({ content: "Z".repeat(200) }),
            result: "ok",
            seq: 2,
          },
        ],
        final_text: "done",
      },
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
    });
    // Oversized string args MUST route to read-only History Digest, NOT assistant tool_calls
    expect(renderedOversizedStr.some((m) => Array.isArray(m.tool_calls))).toBe(false);
    expect(String(renderedOversizedStr[0]?.content)).toContain("[History digest · send #1");

    // 3. __proto__ payload safety across projection, canonicalJson & redact
    const evilPayload = JSON.parse('{"__proto__":{"polluted":1},"ok":"yes"}') as Record<string, unknown>;
    expect(analyzeToolArgs(evilPayload).complete).toBe(true);
    expect(() => canonicalJson(new Map([["__proto__", { a: 1 }]]))).not.toThrow();
    expect(() => sanitize(evilPayload, 200, [])).not.toThrow();
    expect(({} as Record<string, unknown>).polluted).toBeUndefined();

    // 4. DefaultCompactor keeps [user(prompt), user([History digest · ...])] atomic
    const compactor = new DefaultCompactor({ keepLastN: 2 });
    const span = compactor.compactableSpan([
      { role: "user", content: "[#1] first" },
      { role: "assistant", content: "ans1" },
      { role: "user", content: "[#2] second" },
      { role: "user", content: "[History digest · send #2 · read-only record]\n- seq=4 ls() -> ok" },
      { role: "assistant", content: "ans2" },
      { role: "user", content: "third" },
    ]);
    // Must fold only [0..1], keeping [#2] + its History digest + ans2 + third together!
    expect(span).toEqual([0, 1]);

    // 5. In-send fuse with sendIndex=null does not double-archive across consecutive rounds
    const reg = new ToolRegistry();
    reg.register({ name: "big_read", description: "big" }, () => "B".repeat(2500));
    let fuseCalls = 0;
    let lastReqMsgs: LLMMessage[] = [];
    const fusePipe = new AgentPipeline({
      llm: {
        async complete(req) {
          fuseCalls += 1;
          lastReqMsgs = req.messages;
          if (fuseCalls <= 3) {
            return new LLMResponse({
              rawText: "",
              toolCalls: [
                {
                  id: `c${fuseCalls}`,
                  type: "function",
                  function: { name: "big_read", arguments: JSON.stringify({ path: `f${fuseCalls}.ts` }) },
                },
              ],
              finishReason: "tool_calls",
            });
          }
          return new LLMResponse({ rawText: "done", finishReason: "stop" });
        },
        async *stream() {},
        async close() {},
      },
      toolRegistry: reg,
      config: { insendDistillTokens: 100, insendDistillHotTail: 1 },
    });
    await fusePipe.run([{ role: "user", content: "go" }]);
    const archivedTools = lastReqMsgs.filter(
      (m) => m.role === "tool" && typeof m.content === "string" && m.content.startsWith("[archived from "),
    );
    expect(archivedTools.length).toBeGreaterThanOrEqual(1);
    for (const t of archivedTools) {
      const occurrences = String(t.content).match(/\[archived from /g)?.length ?? 0;
      expect(occurrences).toBe(1);
    }

    // 6. StatefulAgentLoop restores thinking_blocks & reasoning_content & _reasoning_model across turns
    const seenHistoryMsgs: LLMMessage[][] = [];
    let slCall = 0;
    const slStore = await openStore(":memory:");
    try {
      const loop = new StatefulAgentLoop({
        store: slStore,
        config: { model: "claude-sonnet-4" },
        llm: {
          async complete(req) {
            slCall += 1;
            seenHistoryMsgs.push(req.messages);
            if (slCall === 1) {
              return new LLMResponse({
                rawText: "calling tool",
                think: "deep thought",
                thinkingBlocks: [{ type: "thinking", thinking: "deep thought", signature: "sig_abc" }],
                toolCalls: [{ id: "tc1", type: "function", function: { name: "echo", arguments: "{}" } }],
                finishReason: "tool_calls",
              });
            }
            return new LLMResponse({ rawText: `turn-${slCall}`, finishReason: "stop" });
          },
          async *stream() {},
          async close() {},
        },
        toolRegistry: (() => {
          const r = new ToolRegistry();
          r.register({ name: "echo", description: "e" }, () => "ok");
          return r;
        })(),
      });
      const sid = await loop.newSession();
      await loop.send("turn 1", { sessionId: sid });
      await loop.send("turn 2", { sessionId: sid });
      const turn2Msgs = seenHistoryMsgs[2] ?? [];
      const asstWithTools = turn2Msgs.find((m) => m.role === "assistant" && Array.isArray(m.tool_calls));
      expect(asstWithTools?.reasoning_content).toBe("deep thought");
      expect(asstWithTools?.thinking_blocks).toEqual([
        { type: "thinking", thinking: "deep thought", signature: "sig_abc" },
      ]);
    } finally {
      await slStore.close();
    }
  });
});
