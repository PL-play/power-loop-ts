import { describe, expect, it } from "vitest";
import {
  BACKGROUND_RUN_DEFINITION,
  createTargetRef,
  createTrustedActor,
  deleteSessions,
  ensureTaskSchema,
  executeBackgroundSession,
  executeWorkflowDriverBatch,
  type LLMRequest,
  LLMResponse,
  type LLMService,
  type LLMStreamChunk,
  RegistryRuntimeFactory,
  Runtime,
  RuntimeInputStore,
  runBackground,
  SessionLeaseLost,
  SessionStore,
  SqliteDatabase,
  SqliteSink,
  ToolRegistry,
  validateRuntimeDescriptor,
  WorkflowSpec,
} from "../../src/index.js";

function makeDesc(defRef = "agent@215", config: Record<string, unknown> = {}) {
  return validateRuntimeDescriptor({
    schema_version: 2,
    kind: "agent",
    definition_ref: defRef,
    model_profile_ref: null,
    tool_profile_ref: "tools@215",
    hook_profile_ref: "hooks@215",
    resource_profile_ref: "res@215",
    config,
    host_context: {},
  });
}

function scriptedLlm(
  fn: (req: LLMRequest, callIdx: number) => LLMResponse | Promise<LLMResponse>,
): LLMService {
  let n = 0;
  return {
    async complete(req: LLMRequest): Promise<LLMResponse> {
      n += 1;
      return fn(req, n);
    },
    async *stream(): AsyncIterable<LLMStreamChunk> {},
    async close(): Promise<void> {},
  };
}

async function openMemoryStore() {
  const db = SqliteDatabase.connect(":memory:");
  const { storeId } = await ensureTaskSchema(db, "pl_", { create: true });
  return { db, store: new SessionStore(db, { storeId, tablePrefix: "pl_" }) };
}

describe("Phase 1 persistence, lease fencing & concurrency regressions", () => {
  it("fences message, runtime_state, timer, note, child, and sink writes with owner_epoch", async () => {
    const { store } = await openMemoryStore();
    const port = new RuntimeInputStore(store);
    const actor = createTrustedActor("t1", "u1", null);
    const target = await port.createSession(makeDesc(), { actor });
    await port.accept(target, "hello", { messageId: "m1", actor });
    const batch = await port.claim(target, { nodeId: "n1", bootId: "b1", ttlS: 30 });
    expect(batch).not.toBeNull();
    const validEpoch = batch!.ownerEpoch;
    const staleEpoch = validEpoch + 99;

    // Stale epoch rejected on every fenced write API
    await expect(
      store.appendMessage(target.session_id, {
        seq: batch!.messageSeq + 1,
        role: "assistant",
        content: "stale",
        ownerEpoch: staleEpoch,
      }),
    ).rejects.toBeInstanceOf(SessionLeaseLost);

    await expect(
      store.putRuntimeState(target.session_id, "k1", { ok: true }, store.db, { ownerEpoch: staleEpoch }),
    ).rejects.toBeInstanceOf(SessionLeaseLost);

    await store.putRuntimeState(target.session_id, "k1", { ok: true }, store.db, { ownerEpoch: validEpoch });
    await expect(
      store.deleteRuntimeState(target.session_id, "k1", store.db, { ownerEpoch: staleEpoch }),
    ).rejects.toBeInstanceOf(SessionLeaseLost);

    await expect(
      store.createTimer(target.session_id, Date.now() + 60_000, { note: "t", ownerEpoch: staleEpoch }),
    ).rejects.toBeInstanceOf(SessionLeaseLost);
    const timer = await store.createTimer(target.session_id, Date.now() + 60_000, {
      note: "ok",
      ownerEpoch: validEpoch,
    });
    await expect(
      store.cancelTimer(target.session_id, timer.timer_id, { ownerEpoch: staleEpoch }),
    ).rejects.toBeInstanceOf(SessionLeaseLost);

    await expect(
      store.addNote(target.session_id, "stale", { ownerEpoch: staleEpoch }),
    ).rejects.toBeInstanceOf(SessionLeaseLost);
    const note = await store.addNote(target.session_id, "ok", {
      key: "n_key",
      ownerEpoch: validEpoch,
    });
    await expect(
      store.updateNote(target.session_id, note.note_id, { content: "x", ownerEpoch: staleEpoch }),
    ).rejects.toBeInstanceOf(SessionLeaseLost);
    await expect(
      store.deleteNote(target.session_id, note.note_id, { ownerEpoch: staleEpoch }),
    ).rejects.toBeInstanceOf(SessionLeaseLost);
    await expect(
      store.deleteNoteByKey(target.session_id, "n_key", { ownerEpoch: staleEpoch }),
    ).rejects.toBeInstanceOf(SessionLeaseLost);

    const callRef = {
      store_id: store.storeId,
      session_id: target.session_id,
      id: 1,
      seq: 1,
      role: "assistant" as const,
      tool_call_id: "tc_child_1",
      send_index: 1,
      round_index: 0,
    };
    await expect(
      port.createChild(makeDesc("child@215"), {
        parent: target,
        actor: createTrustedActor("t1", "u1", target.session_id),
        callRef,
        toolCallId: "tc_child_1",
        body: "go",
        ownerEpoch: staleEpoch,
      }),
    ).rejects.toBeInstanceOf(SessionLeaseLost);

    const staleSink = new SqliteSink(store, target.session_id, {
      nextSeq: batch!.messageSeq + 10,
      ownerEpoch: staleEpoch,
    });
    await expect(
      staleSink.onMessageAppended({ role: "assistant", content: "stale" }, { roundIndex: 0 }),
    ).rejects.toBeInstanceOf(SessionLeaseLost);

    // Valid epoch succeeds
    await store.appendMessage(target.session_id, {
      seq: batch!.messageSeq + 1,
      role: "assistant",
      content: "valid",
      ownerEpoch: validEpoch,
    });
    const validMsg = await store.getMessage(target.session_id, batch!.messageSeq + 1);
    expect(validMsg?.content).toBe("valid");
    await store.close();
  });

  it("SqliteDatabase preserves >2^53-1 64-bit integers accurately and fences closed transactions", async () => {
    const { db, store } = await openMemoryStore();
    await db.execute("CREATE TABLE big_ids (id INTEGER PRIMARY KEY, small_val INTEGER)");
    const snowflake = "9007199254740993"; // 2^53 + 1 (loses precision in float64)
    const hugeSnowflake = "1234567890123456789";
    await db.execute(`INSERT INTO big_ids (id, small_val) VALUES (${snowflake}, 42)`);
    await db.execute(`INSERT INTO big_ids (id, small_val) VALUES (${hugeSnowflake}, 7)`);

    const rows = await db.fetchall("SELECT id, small_val FROM big_ids ORDER BY id ASC");
    expect(rows[0]!.id).toBe(snowflake);
    expect(rows[0]!.small_val).toBe(42);
    expect(typeof rows[0]!.small_val).toBe("number");
    expect(rows[1]!.id).toBe(hugeSnowflake);

    // Closed outer & nested tx handles must reject subsequent calls
    let leakedOuter: { fetchone: (sql: string) => Promise<unknown> } | null = null;
    let leakedNested: { fetchone: (sql: string) => Promise<unknown> } | null = null;
    await db.transaction(async (outer) => {
      leakedOuter = outer;
      await db.transaction(async (nested) => {
        leakedNested = nested;
        await nested.fetchone("SELECT 1 AS ok");
      });
      await expect(leakedNested!.fetchone("SELECT 1")).rejects.toThrow(/closed/i);
    });
    await expect(leakedOuter!.fetchone("SELECT 1")).rejects.toThrow(/closed/i);

    await store.close();
  });

  it("final() closes idle linked grandchildren post-commit, patches meta_json on pre-persisted resultSeq, and never re-queues closing sessions", async () => {
    const { store } = await openMemoryStore();
    const port = new RuntimeInputStore(store);
    const rootActor = createTrustedActor("t1", "u1", null);
    const root = await port.createSession(makeDesc("root@215", { max_agent_depth: 3 }), { actor: rootActor });
    const childRes = await port.createChild(makeDesc("child@215", { auto_close: true, max_agent_depth: 3 }), {
      parent: root,
      actor: createTrustedActor("t1", "u1", root.session_id),
      callRef: {
        store_id: store.storeId,
        session_id: root.session_id,
        id: 1,
        seq: 1,
        role: "assistant",
        tool_call_id: "tc_c1",
        send_index: 1,
        round_index: 0,
      },
      toolCallId: "tc_c1",
      body: "go child",
      cancelPropagation: "linked",
    });
    const child = childRes.target;

    const grandRes = await port.createChild(makeDesc("grand@215"), {
      parent: child,
      actor: createTrustedActor("t1", "u1", child.session_id),
      callRef: {
        store_id: store.storeId,
        session_id: child.session_id,
        id: 1,
        seq: 1,
        role: "assistant",
        tool_call_id: "tc_g1",
        send_index: 1,
        round_index: 0,
      },
      toolCallId: "tc_g1",
      body: "grand initial",
      cancelPropagation: "linked",
    });
    const grand = grandRes.target;
    // Settle grandchild's initial turn so it is an IDLE open linked grandchild with a passive inbox row & armed timer
    const grandBatch = await port.claim(grand, { nodeId: "n1", bootId: "b1", ttlS: 30 });
    expect(grandBatch).not.toBeNull();
    await port.final(grandBatch!, {
      status: "completed",
      finalText: "grand done",
      deliverToParent: false,
    });
    await port.accept(grand, "passive grand notice", {
      messageId: "gm_passive",
      actor: rootActor,
      wake: false,
    });
    await store.createTimer(grand.session_id, Date.now() + 60_000, { note: "gt1" });

    // Run child turn with pre-persisted assistant message and autoCloseAfterDelivery
    const batch = await port.claim(child, { nodeId: "n1", bootId: "b1", ttlS: 30 });
    expect(batch).not.toBeNull();
    const preSeq = batch!.messageSeq + 1;
    await store.appendMessage(child.session_id, {
      seq: preSeq,
      role: "assistant",
      content: "pre-saved",
      sendIndex: batch!.sendIndex,
      ownerEpoch: batch!.ownerEpoch,
    });
    const fb = await port.final(batch!, {
      status: "completed",
      finalText: "pre-saved",
      resultSeq: preSeq,
      usage: { input_tokens: 12, output_tokens: 34 },
      rounds: 2,
      errorCode: null,
      errorDetail: null,
      deliverToParent: true,
    });
    expect(fb.autoClosed).toBe(true);

    // Verify pre-persisted assistant row had meta_json patched with usage & rounds
    const asst = await store.getMessage(child.session_id, preSeq);
    expect(asst?.meta?.usage).toEqual({ input_tokens: 12, output_tokens: 34 });
    expect(asst?.meta?.rounds).toBe(2);

    // Verify grandchild was closed post-commit and its timer was cancelled
    const grandRow = await store.getSession(grand.session_id);
    expect(grandRow?.lifecycle).toBe("closed");
    const grandTimers = await store.listTimers(grand.session_id, { statuses: ["armed"] });
    expect(grandTimers).toHaveLength(0);

    // Verify loadContextProjections includeSeed=true loads send_index=0 seed while default skips it
    await store.db.execute(
      `INSERT INTO ${store.t.project_messages} ` +
        `(session_id,send_index,kind,content_json,rendered_text,projector_version,token_estimate,created_at) ` +
        `VALUES (?,0,'seed',?,?,2,5,?)`,
      [root.session_id, JSON.stringify({ summary: "seeded" }), "seeded", Date.now()],
    );
    const withoutSeed = await store.loadContextProjections(root.session_id, { beforeSendIndex: 1 });
    expect(withoutSeed).toHaveLength(0);
    const withSeed = await store.loadContextProjections(root.session_id, {
      beforeSendIndex: 1,
      includeSeed: true,
    });
    expect(withSeed).toHaveLength(1);
    expect(withSeed[0]!.kind).toBe("seed");

    // Verify final() never transitions a closing session back to 'queued'
    const s2 = await port.createSession(makeDesc("closing@215"), { actor: rootActor });
    await port.accept(s2, "msg1", { messageId: "s2m1", actor: rootActor });
    const b2 = await port.claim(s2, { nodeId: "n1", bootId: "b1", ttlS: 30 });
    await port.accept(s2, "msg2", { messageId: "s2m2", actor: rootActor });
    await store.db.execute(`UPDATE ${store.t.sessions} SET lifecycle='closing' WHERE session_id=?`, [
      s2.session_id,
    ]);
    const fb2 = await port.final(b2!, { status: "completed", finalText: "done" });
    expect(fb2.executionState).toBe("idle");

    await store.close();
  });

  it("updateSubtreeSubscriptions syncs next_descriptor_json and deleteSessions cleans unbound child roots, subscriptions & routes", async () => {
    const { store } = await openMemoryStore();
    const port = new RuntimeInputStore(store);
    const rootActor = createTrustedActor("t1", "u1", null);
    const parent = await port.createSession(makeDesc("parent@215", { max_agent_depth: 3 }), {
      actor: rootActor,
    });
    const childRes = await port.createChild(makeDesc("child@215", { max_agent_depth: 3 }), {
      parent,
      actor: createTrustedActor("t1", "u1", parent.session_id),
      callRef: {
        store_id: store.storeId,
        session_id: parent.session_id,
        id: 1,
        seq: 1,
        role: "assistant",
        tool_call_id: "tc_dc1",
        send_index: 1,
        round_index: 0,
      },
      toolCallId: "tc_dc1",
      body: "child",
      cancelPropagation: "independent",
    });
    const child = childRes.target;
    const grandRes = await port.createChild(makeDesc("grand@215"), {
      parent: child,
      actor: createTrustedActor("t1", "u1", child.session_id),
      callRef: {
        store_id: store.storeId,
        session_id: child.session_id,
        id: 1,
        seq: 1,
        role: "assistant",
        tool_call_id: "tc_dg1",
        send_index: 1,
        round_index: 0,
      },
      toolCallId: "tc_dg1",
      body: "grand",
      cancelPropagation: "independent",
    });
    const grand = grandRes.target;

    // Stage next_descriptor_json on child before adding a subtree subscription
    const stagedDesc = makeDesc("child@215", { custom_next: true });
    await store.db.execute(
      `UPDATE ${store.t.sessions} SET next_descriptor_json=?, next_descriptor_hash='h0' WHERE session_id=?`,
      [JSON.stringify(stagedDesc), child.session_id],
    );

    await port.updateSubtreeSubscriptions(child, {
      actor: rootActor,
      subscriberSid: parent.session_id,
      add: [
        {
          sub_id: "sub_parent_watch",
          subscriber_session_id: parent.session_id,
          subscriber_is_root: true,
          origin_depth: 0,
          min_depth: 1,
          max_depth: null,
          definitions: [],
          names: [],
          events: ["completed"],
          tools: [],
          wake_mode: "immediate",
          passive_events: [],
          coalesce_seconds: 0,
          delivery: "follow_up",
          include_future: true,
          expires_at_ms: null,
        },
      ],
    });

    const childBeforeDel = await store.getSession(child.session_id);
    const nextDescBefore = JSON.parse(String(childBeforeDel!.next_descriptor_json));
    expect(nextDescBefore.config?.event_subscriptions).toHaveLength(1);
    expect(nextDescBefore.config?.event_subscriptions[0].subscriber_session_id).toBe(parent.session_id);

    // Clear child/grand inbox so deleteSessions(parent, { cascade: false }) isn't blocked by busy child
    await store.db.execute(`UPDATE ${store.t.sessions} SET execution_state='idle' WHERE session_id=?`, [
      parent.session_id,
    ]);

    // Delete parent with cascade=false -> child becomes new root (depth=0), grandchild becomes depth=1,
    // parent's subscription is pruned from both descriptor_json & next_descriptor_json, and stale route is cleared!
    const deleted = await deleteSessions(store, parent.session_id, { cascade: false });
    expect(deleted).toEqual([parent.session_id]);

    const childAfter = await store.getSession(child.session_id);
    const grandAfter = await store.getSession(grand.session_id);
    expect(childAfter?.parent_session_id).toBeNull();
    expect(childAfter?.root_session_id).toBe(child.session_id);
    expect(childAfter?.depth).toBe(0);
    expect(childAfter?.result_route_json).toBeNull();
    expect(JSON.parse(String(childAfter!.descriptor_json)).config?.event_subscriptions ?? []).toHaveLength(0);
    expect(
      JSON.parse(String(childAfter!.next_descriptor_json)).config?.event_subscriptions ?? [],
    ).toHaveLength(0);

    expect(grandAfter?.parent_session_id).toBe(child.session_id);
    expect(grandAfter?.root_session_id).toBe(child.session_id);
    expect(grandAfter?.depth).toBe(1);

    await store.close();
  });

  it("background_run(action='wait') succeeds at capacity=1 via slot suspension and executeBackgroundSession refuses reclaimed replay", async () => {
    const { store } = await openMemoryStore();
    const actor = createTrustedActor("t1", "u1", null);
    let parentCall = 0;
    let slowToolRuns = 0;

    const makeRegistry = () => {
      const reg = new ToolRegistry();
      reg.register(BACKGROUND_RUN_DEFINITION, (args) => runBackground(args as never));
      reg.register(
        {
          name: "slow_echo",
          description: "echo after brief delay",
          inputSchema: { type: "object", properties: { text: { type: "string" } } },
          asyncCapable: true,
        },
        async (args: Record<string, unknown>) => {
          slowToolRuns += 1;
          await new Promise((r) => setTimeout(r, 40));
          return `echo:${String(args.text ?? "")}`;
        },
      );
      return reg;
    };

    const factory = new RegistryRuntimeFactory();
    factory.register("agent@215", () => ({
      llm: scriptedLlm((req) => {
        parentCall += 1;
        if (parentCall === 1) {
          return new LLMResponse({
            rawText: "",
            toolCalls: [
              {
                id: "tc_bg_start",
                type: "function",
                function: {
                  name: "background_run",
                  arguments: JSON.stringify({
                    action: "tool",
                    tool: "slow_echo",
                    args: { text: "cap1_ok" },
                  }),
                },
              },
            ],
            finishReason: "tool_calls",
          });
        }
        if (parentCall === 2) {
          const lastToolMsg = [...req.messages].reverse().find((m) => m.role === "tool");
          const parsed = JSON.parse(String(lastToolMsg?.content ?? "{}"));
          return new LLMResponse({
            rawText: "",
            toolCalls: [
              {
                id: "tc_bg_wait",
                type: "function",
                function: {
                  name: "background_run",
                  arguments: JSON.stringify({
                    action: "wait",
                    task_id: parsed.task_id,
                    timeout_s: 5,
                  }),
                },
              },
            ],
            finishReason: "tool_calls",
          });
        }
        const waitMsg = [...req.messages].reverse().find((m) => m.role === "tool");
        return new LLMResponse({ rawText: `final:${String(waitMsg?.content ?? "")}`, finishReason: "stop" });
      }),
      toolRegistry: makeRegistry(),
    }));

    // Strict capacity=1 — previously deadlocked whenever parent waited on its own background child!
    const rt = new Runtime({
      store,
      factory,
      nodeId: "n_cap1",
      capacity: 1,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    await rt.start();
    try {
      const target = await rt.openSession(makeDesc(), { actor });
      const rcpt = await rt.client.send(target, "run bg and wait", { messageId: "bg1", actor });
      const res = await rt.client.wait(rcpt.input_ref!, { actor, deadlineMs: Date.now() + 5000 });
      expect(res.status).toBe("completed");
      expect(res.final_text).toContain("echo:cap1_ok");
      expect(slowToolRuns).toBe(1);

      // Concurrent tryClaimSession across multiple queued sessions must never exceed capacity=1
      const sessions = await Promise.all([
        rt.openSession(makeDesc(), { actor }),
        rt.openSession(makeDesc(), { actor }),
        rt.openSession(makeDesc(), { actor }),
      ]);
      for (let i = 0; i < sessions.length; i++) {
        await rt.port.accept(sessions[i]!, `q${i}`, { messageId: `qm_${i}`, actor });
      }
      const claimedFlags = await Promise.all(sessions.map((s) => rt.worker.tryClaimSession(s.session_id)));
      expect(claimedFlags.filter(Boolean).length).toBeLessThanOrEqual(1);
      expect(rt.worker.activeCount).toBeLessThanOrEqual(1);

      // executeBackgroundSession must refuse reclaimed replay (isReclaimed=true)
      const bgTarget = createTargetRef(store.storeId, "bg_fake");
      const reclaimedRes = await executeBackgroundSession(
        rt,
        {
          target: bgTarget,
          descriptor: makeDesc(),
          ownerEpoch: 2,
          sendIndex: 1,
          messageSeq: 1,
          cancelSeq: 0,
          tenantId: "t1",
          principalId: "u1",
          rootSessionId: target.session_id,
          parentSessionId: target.session_id,
          depth: 1,
          inputRefs: [],
          startInputMessageId: null,
          mergedUserText: "",
          mergedUserContent: null,
          isReclaimed: true,
          reclaimCount: 1,
          historySnapshot: [],
          foldStatsJson: null,
        } as never,
        { llm: scriptedLlm(() => new LLMResponse({ rawText: "" })), toolRegistry: makeRegistry() },
        new AbortController().signal,
      );
      expect(reclaimedRes.status).toBe("failed");
      expect(reclaimedRes.errorCode).toBe("background_interrupted");
    } finally {
      await rt.aclose();
      await store.close();
    }
  });

  it("repair(compact) avoids lone surrogates and PG/MySQL batchRenew & gracefulRelease use deep-first locking with deadlock retry", async () => {
    const { store } = await openMemoryStore();
    const port = new RuntimeInputStore(store);
    const actor = createTrustedActor("t1", "u1", null);
    const target = await port.createSession(makeDesc(), { actor });
    const emojiText = "😀".repeat(5000); // > 8000 code points, every emoji is a UTF-16 surrogate pair
    await port.accept(target, emojiText, { messageId: "m_emoji", actor });
    const b = await port.claim(target, { nodeId: "n1", bootId: "b1", ttlS: 30 });
    expect(b).not.toBeNull();
    await port.final(b!, { status: "completed", finalText: emojiText });

    const rep = await port.repair(target, { actor, mode: "compact" });
    expect(rep.mode).toBe("compact");
    const msgs = await store.loadAllMessages(target.session_id);
    for (const m of msgs) {
      if (typeof m.content === "string") {
        // Verify ZERO lone surrogates (valid JSON round-trip & regex check)
        expect(/[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/.test(m.content)).toBe(
          false,
        );
      }
    }

    // Verify PG & MySQL batchRenew / gracefulRelease deep-first locking & PG 40P01 deadlock retry
    const pgQueries: string[] = [];
    let pgFailedOnce = false;
    const pgDb = {
      dialect: "postgres" as const,
      async fetchall(sql: string) {
        pgQueries.push(sql);
        if (!pgFailedOnce) {
          pgFailedOnce = true;
          const err = new Error("deadlock detected") as Error & { code?: string };
          err.code = "40P01";
          throw err;
        }
        return [
          {
            session_id: "s1",
            owner_epoch: 1,
            cancel_seq: 0,
            cancel_by: null,
            cancel_reason: null,
            lifecycle: "open",
          },
        ];
      },
      async fetchone() {
        return null;
      },
      async execute(sql: string) {
        pgQueries.push(sql);
        return 1;
      },
      async transaction<T>(fn: (tx: unknown) => Promise<T>): Promise<T> {
        return fn(this);
      },
      async close() {},
    };
    const pgStore = new SessionStore(pgDb as never, { storeId: "st_pg", tablePrefix: "pl_" });
    const pgPort = new RuntimeInputStore(pgStore);
    const pgRows = await pgPort.batchRenew({ nodeId: "n1", bootId: "b1", ttlS: 30 });
    expect(pgRows).toHaveLength(1);
    expect(pgQueries).toHaveLength(2);
    expect(pgQueries[0]).toContain("ORDER BY depth DESC, session_id ASC FOR UPDATE");
    await pgPort.gracefulRelease({ nodeId: "n1", bootId: "b1" });
    expect(pgQueries[pgQueries.length - 1]).toContain("ORDER BY depth DESC, session_id ASC FOR UPDATE");

    const myQueries: string[] = [];
    const myDb = {
      dialect: "mysql" as const,
      async fetchall(sql: string) {
        myQueries.push(sql);
        return [
          {
            session_id: "s_child",
            owner_epoch: 1,
            depth: 1,
            cancel_seq: 0,
            cancel_by: null,
            cancel_reason: null,
            lifecycle: "open",
          },
          {
            session_id: "s_root",
            owner_epoch: 1,
            depth: 0,
            cancel_seq: 0,
            cancel_by: null,
            cancel_reason: null,
            lifecycle: "open",
          },
        ];
      },
      async fetchone() {
        return null;
      },
      async execute(sql: string) {
        myQueries.push(sql);
        return 1;
      },
      async transaction<T>(fn: (tx: unknown) => Promise<T>): Promise<T> {
        return fn(this);
      },
      async close() {},
    };
    const myStore = new SessionStore(myDb as never, { storeId: "st_my", tablePrefix: "pl_" });
    const myPort = new RuntimeInputStore(myStore);
    const myRows = await myPort.batchRenew({ nodeId: "n1", bootId: "b1", ttlS: 30 });
    expect(myRows).toHaveLength(2);
    expect(myQueries[0]).toContain("ORDER BY depth DESC, session_id ASC");
    expect(myQueries.filter((q) => q.includes("FORCE INDEX (PRIMARY)")).length).toBe(2);
    await myPort.gracefulRelease({ nodeId: "n1", bootId: "b1" });
    expect(myQueries[myQueries.length - 1]).toContain("FORCE INDEX (PRIMARY)");

    // B1: fenced appendMessage emits PG explicit CASTs + FOR SHARE on postgres & FOR SHARE on mysql
    const pgAppendSql: string[] = [];
    const pgAppendStore = new SessionStore(
      {
        dialect: "postgres" as const,
        async execute(sql: string) {
          pgAppendSql.push(sql);
          return 1;
        },
        async fetchone() {
          return null;
        },
        async fetchall() {
          return [];
        },
        async transaction<T>(fn: (tx: unknown) => Promise<T>): Promise<T> {
          return fn(this);
        },
        async close() {},
      } as never,
      { storeId: "st_pg2", tablePrefix: "pl_" },
    );
    await pgAppendStore.appendMessage("s1", {
      seq: 2,
      role: "assistant",
      content: "hi",
      roundIndex: 0,
      sendIndex: 1,
      ownerEpoch: 3,
    });
    expect(pgAppendSql[0]).toContain("CAST(? AS BIGINT)");
    expect(pgAppendSql[0]).toContain("CAST(? AS TEXT)");
    expect(pgAppendSql[0]).toContain("FOR SHARE");

    const myAppendSql: string[] = [];
    const myAppendStore = new SessionStore(
      {
        dialect: "mysql" as const,
        async execute(sql: string) {
          myAppendSql.push(sql);
          return 1;
        },
        async fetchone() {
          return null;
        },
        async fetchall() {
          return [];
        },
        async transaction<T>(fn: (tx: unknown) => Promise<T>): Promise<T> {
          return fn(this);
        },
        async close() {},
      } as never,
      { storeId: "st_my2", tablePrefix: "pl_" },
    );
    await myAppendStore.appendMessage("s1", {
      seq: 2,
      role: "assistant",
      content: "hi",
      ownerEpoch: 3,
    });
    expect(myAppendSql[0]).toContain("FOR SHARE");

    await store.close();
  });

  it("B3/B4/B5/B6/B7: client.wait & workflow lease loss, middle-node deleteSessions, cold seed turn 1, waiting_continuation descendant, and capacity=1 multi-wait", async () => {
    const { store } = await openMemoryStore();
    const port = new RuntimeInputStore(store);
    const rootActor = createTrustedActor("t1", "u1", null);

    // B4: delete middle node `mid` in root -> mid -> child (independent) -> grand (linked)
    const root = await port.createSession(makeDesc("root@215", { max_agent_depth: 3 }), {
      actor: rootActor,
    });
    const mid = (
      await port.createChild(makeDesc("mid@215", { agent_depth: 1, max_agent_depth: 3 }), {
        parent: root,
        actor: createTrustedActor("t1", "u1", root.session_id),
        callRef: {
          store_id: store.storeId,
          session_id: root.session_id,
          id: 1,
          seq: 1,
          role: "assistant",
          tool_call_id: "tc_mid",
          send_index: 1,
          round_index: 0,
        },
        toolCallId: "tc_mid",
        body: "mid",
        cancelPropagation: "independent",
      })
    ).target;
    const midBatch = await port.claim(mid, { nodeId: "n1", bootId: "b1", ttlS: 30 });
    await port.final(midBatch!, { status: "completed", finalText: "mid ok", deliverToParent: false });

    const rootSub = {
      sub_id: "sub_from_root",
      subscriber_session_id: root.session_id,
      subscriber_is_root: true,
      origin_depth: 0,
      min_depth: 1,
      max_depth: null,
      definitions: [] as string[],
      names: [] as string[],
      events: ["completed" as const],
      tools: [] as string[],
      wake_mode: "immediate" as const,
      passive_events: [] as "completed"[],
      coalesce_seconds: 0,
      delivery: "follow_up" as const,
      include_future: true,
      expires_at_ms: null,
    };
    await port.updateSubtreeSubscriptions(mid, {
      actor: createTrustedActor("t1", "u1", root.session_id),
      subscriberSid: root.session_id,
      add: [rootSub],
    });
    const child = (
      await port.createChild(makeDesc("child@215", { agent_depth: 2, max_agent_depth: 3 }), {
        parent: mid,
        actor: createTrustedActor("t1", "u1", mid.session_id),
        callRef: {
          store_id: store.storeId,
          session_id: mid.session_id,
          id: 1,
          seq: 1,
          role: "assistant",
          tool_call_id: "tc_ch",
          send_index: 1,
          round_index: 0,
        },
        toolCallId: "tc_ch",
        body: "child",
        cancelPropagation: "independent",
      })
    ).target;
    const childSub = {
      ...rootSub,
      sub_id: "sub_from_child",
      subscriber_session_id: child.session_id,
      subscriber_is_root: false,
      origin_depth: 2,
      min_depth: 3,
    };
    const grand = (
      await port.createChild(makeDesc("grand@215", { agent_depth: 3 }), {
        parent: child,
        actor: createTrustedActor("t1", "u1", child.session_id),
        callRef: {
          store_id: store.storeId,
          session_id: child.session_id,
          id: 1,
          seq: 1,
          role: "assistant",
          tool_call_id: "tc_gr",
          send_index: 1,
          round_index: 0,
        },
        toolCallId: "tc_gr",
        body: "grand",
        cancelPropagation: "linked",
        extraSubscriptions: [childSub],
      })
    ).target;

    // Delete middle node `mid` (cascade=false): non-deleted `root` sub MUST be stripped from both child & grand,
    // `childSub` MUST be preserved on `grand`, and agent_depth shifts by -2 (2->0, 3->1)!
    const delMid = await deleteSessions(store, mid.session_id, { cascade: false });
    expect(delMid).toEqual([mid.session_id]);
    const chAfter = await store.getSession(child.session_id);
    const grAfter = await store.getSession(grand.session_id);
    expect(chAfter?.parent_session_id).toBeNull();
    expect(chAfter?.root_session_id).toBe(child.session_id);
    expect(chAfter?.depth).toBe(0);
    expect(chAfter?.result_route_json).toBeNull();
    const chDesc = JSON.parse(String(chAfter!.descriptor_json));
    expect(chDesc.config?.event_subscriptions ?? []).toHaveLength(0);
    expect(chDesc.config?.agent_depth).toBe(0);

    expect(grAfter?.root_session_id).toBe(child.session_id);
    expect(grAfter?.depth).toBe(1);
    const grDesc = JSON.parse(String(grAfter!.descriptor_json));
    expect(grDesc.config?.agent_depth).toBe(1);
    expect(grDesc.config?.event_subscriptions).toHaveLength(1);
    expect(grDesc.config?.event_subscriptions[0].subscriber_session_id).toBe(child.session_id);

    // B6: closeIdleLinkedDescendantsDeepFirst must NOT close a linked descendant with waiting_continuation
    const pAuto = (
      await port.createChild(makeDesc("pauto@215", { auto_close: true, max_agent_depth: 3 }), {
        parent: root,
        actor: createTrustedActor("t1", "u1", root.session_id),
        callRef: {
          store_id: store.storeId,
          session_id: root.session_id,
          id: 2,
          seq: 2,
          role: "assistant",
          tool_call_id: "tc_pa",
          send_index: 1,
          round_index: 0,
        },
        toolCallId: "tc_pa",
        body: "go",
        cancelPropagation: "linked",
      })
    ).target;
    const wChild = (
      await port.createChild(makeDesc("wc@215"), {
        parent: pAuto,
        actor: createTrustedActor("t1", "u1", pAuto.session_id),
        callRef: {
          store_id: store.storeId,
          session_id: pAuto.session_id,
          id: 1,
          seq: 1,
          role: "assistant",
          tool_call_id: "tc_wc",
          send_index: 1,
          round_index: 0,
        },
        toolCallId: "tc_wc",
        body: "wc",
        cancelPropagation: "linked",
      })
    ).target;
    const wcBatch = await port.claim(wChild, { nodeId: "n1", bootId: "b1", ttlS: 30 });
    await port.final(wcBatch!, { status: "completed", finalText: "wc ok", deliverToParent: false });
    // Put a waiting_continuation row on wChild right before closing descendants directly
    await store.db.execute(
      `INSERT INTO ${store.t.follow_up_queue} (session_id,item_id,inbox_version,kind,priority,wake,` +
        "status,content_json,content_bytes,meta_json,request_hash,created_at,delivered_at,delivered_send_index) " +
        "VALUES (?,'wc_live',9,'user','normal',1,'waiting_continuation','\"w\"',3,'{}',?,?,?,1)",
      [wChild.session_id, "e".repeat(64), Date.now(), Date.now()],
    );
    await (
      port as unknown as { closeIdleLinkedDescendantsDeepFirst: (sid: string) => Promise<void> }
    ).closeIdleLinkedDescendantsDeepFirst(pAuto.session_id);
    expect((await store.getSession(wChild.session_id))?.lifecycle).toBe("open");

    // B5 + B7 + B3 (client.wait SessionLeaseLost) inside Runtime at capacity=1
    let seenSeedPrompt = false;
    let multiCall = 0;
    let bgRuns = 0;
    const makeReg = () => {
      const reg = new ToolRegistry();
      reg.register(BACKGROUND_RUN_DEFINITION, (args) => runBackground(args as never));
      reg.register(
        {
          name: "fast_job",
          description: "fast bg job",
          inputSchema: { type: "object", properties: { label: { type: "string" } } },
          asyncCapable: true,
        },
        async (args: Record<string, unknown>) => {
          bgRuns += 1;
          await new Promise((r) => setTimeout(r, 20));
          return `job:${String(args.label ?? "")}`;
        },
      );
      return reg;
    };

    const factory = new RegistryRuntimeFactory();
    factory.register("seed@215", () => ({
      llm: scriptedLlm((req) => {
        if (req.messages.some((m) => String(m.content ?? "").includes("PRIOR_SEED_FACT_XYZ"))) {
          seenSeedPrompt = true;
        }
        return new LLMResponse({ rawText: "seeded_ack", finishReason: "stop" });
      }),
    }));
    factory.register("multi@215", () => ({
      llm: scriptedLlm((req) => {
        multiCall += 1;
        if (multiCall === 1) {
          return new LLMResponse({
            rawText: "",
            toolCalls: [
              {
                id: "tc_b1",
                type: "function",
                function: {
                  name: "background_run",
                  arguments: JSON.stringify({ action: "tool", tool: "fast_job", args: { label: "one" } }),
                },
              },
              {
                id: "tc_b2",
                type: "function",
                function: {
                  name: "background_run",
                  arguments: JSON.stringify({ action: "tool", tool: "fast_job", args: { label: "two" } }),
                },
              },
            ],
            finishReason: "tool_calls",
          });
        }
        if (multiCall === 2) {
          const toolMsgs = req.messages.filter((m) => m.role === "tool").slice(-2);
          const ids = toolMsgs.map((m) => (JSON.parse(String(m.content)) as { task_id: string }).task_id);
          return new LLMResponse({
            rawText: "",
            toolCalls: [
              {
                id: "tc_wait_both",
                type: "function",
                function: {
                  name: "background_run",
                  arguments: JSON.stringify({ action: "wait", task_ids: ids, timeout_s: 5 }),
                },
              },
            ],
            finishReason: "tool_calls",
          });
        }
        const waitOut = [...req.messages].reverse().find((m) => m.role === "tool");
        return new LLMResponse({ rawText: `done:${String(waitOut?.content ?? "")}`, finishReason: "stop" });
      }),
      toolRegistry: makeReg(),
    }));

    const rt = new Runtime({
      store,
      factory,
      nodeId: "n_b5b7",
      capacity: 1,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    await rt.start();
    try {
      // B5: Cold seeded session with fold_stats_json = NULL, next_seq = 2, inbox_version = 1
      const seededTarget = await rt.openSession(makeDesc("seed@215"), { actor: rootActor });
      await store.db.execute(
        `INSERT INTO ${store.t.project_messages} ` +
          "(session_id,send_index,kind,content_json,rendered_text,projector_version,token_estimate,created_at) " +
          "VALUES (?,0,'seed',?,?,2,10,?)",
        [
          seededTarget.session_id,
          JSON.stringify({ summary: "PRIOR_SEED_FACT_XYZ" }),
          "PRIOR_SEED_FACT_XYZ",
          Date.now(),
        ],
      );
      await store.db.execute(
        `UPDATE ${store.t.sessions} SET next_seq=2, inbox_version=1 WHERE session_id=?`,
        [seededTarget.session_id],
      );
      const sRcpt = await rt.client.send(seededTarget, "first real turn", {
        messageId: "seed_m1",
        actor: rootActor,
      });
      const sRes = await rt.client.wait(sRcpt.input_ref!, {
        actor: rootActor,
        deadlineMs: Date.now() + 5000,
      });
      expect(sRes.status).toBe("completed");
      expect(seenSeedPrompt).toBe(true);

      // B7: capacity=1, recoveryIntervalS=null, sequential wait on TWO background tasks [B1, B2]
      const multiTarget = await rt.openSession(makeDesc("multi@215"), { actor: rootActor });
      const mRcpt = await rt.client.send(multiTarget, "run two bg tasks and wait", {
        messageId: "multi_m1",
        actor: rootActor,
      });
      const mRes = await rt.client.wait(mRcpt.input_ref!, {
        actor: rootActor,
        deadlineMs: Date.now() + 5000,
      });
      expect(mRes.status).toBe("completed");
      expect(mRes.final_text).toContain("job:one");
      expect(mRes.final_text).toContain("job:two");
      expect(bgRuns).toBe(2);

      // B3: RuntimeClient.wait propagates SessionLeaseLost directly (not masked as RuntimeRequestError)
      const ac = new AbortController();
      ac.abort(new SessionLeaseLost(multiTarget.session_id));
      await expect(
        rt.client.wait(mRcpt.input_ref!, { actor: rootActor, signal: ac.signal }),
      ).rejects.toBeInstanceOf(SessionLeaseLost);

      // B3: executeWorkflowDriverBatch on SessionLeaseLost rethrows SessionLeaseLost WITHOUT cancelling healthy leaf!
      let leafStarted!: () => void;
      const leafStartedPromise = new Promise<void>((r) => {
        leafStarted = r;
      });
      let releaseLeaf!: () => void;
      const releaseLeafPromise = new Promise<void>((r) => {
        releaseLeaf = r;
      });
      factory.register("slow_leaf@215", () => ({
        llm: scriptedLlm(async () => {
          leafStarted();
          await releaseLeafPromise;
          return new LLMResponse({ rawText: "leaf_alive_ok", finishReason: "stop" });
        }),
      }));
      const wfSpec = WorkflowSpec.fromYaml(
        "name: wf_lease_survival\njobs:\n  step1:\n    prompt: slow work\n",
      );
      const wfParent = await rt.openSession(makeDesc("slow_leaf@215"), { actor: rootActor });
      const wfDriverDesc = validateRuntimeDescriptor({
        schema_version: 2,
        kind: "workflow_driver",
        definition_ref: "slow_leaf@215",
        model_profile_ref: null,
        tool_profile_ref: "tools@215",
        hook_profile_ref: "hooks@215",
        resource_profile_ref: "res@215",
        config: {
          workflow: {
            spec: wfSpec.toDict(),
          },
        },
        host_context: {},
      });
      const drvCreated = await port.createChild(wfDriverDesc, {
        parent: wfParent,
        actor: createTrustedActor("t1", "u1", wfParent.session_id),
        callRef: {
          store_id: store.storeId,
          session_id: wfParent.session_id,
          id: 1,
          seq: 1,
          role: "assistant",
          tool_call_id: "tc_wf_drv",
          send_index: 1,
          round_index: 0,
        },
        toolCallId: "tc_wf_drv",
        body: { workflow_start: true },
        resultKind: "workflow_result",
        cancelPropagation: "linked",
      });
      const drvBatch = await port.claim(drvCreated.target, { nodeId: "n_drv", bootId: "b_drv", ttlS: 30 });
      expect(drvBatch).not.toBeNull();
      const drvAc = new AbortController();
      const drvPromise = executeWorkflowDriverBatch(rt, drvBatch!, drvAc.signal);
      // Race with drvPromise so an unexpected early failure surfaces immediately instead of hanging
      await Promise.race([leafStartedPromise, drvPromise]);
      drvAc.abort(new SessionLeaseLost(drvCreated.target.session_id));
      await expect(drvPromise).rejects.toBeInstanceOf(SessionLeaseLost);
      // Verify the leaf session was NOT cancelled!
      const leafRows = await store.db.fetchall(
        `SELECT session_id, lifecycle, cancel_by FROM ${store.t.sessions} WHERE parent_session_id=?`,
        [drvCreated.target.session_id],
      );
      expect(leafRows).toHaveLength(1);
      expect(leafRows[0]!.lifecycle).toBe("open");
      expect(leafRows[0]!.cancel_by).toBeNull();
      releaseLeaf();
    } finally {
      await rt.aclose();
      await store.close();
    }
  });
});
