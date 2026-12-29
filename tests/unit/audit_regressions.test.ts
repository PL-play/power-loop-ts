import { describe, expect, it } from "vitest";
import {
  asInt,
  CapacityError,
  canonicalJson,
  createInputRef,
  createTrustedActor,
  ensureTaskSchema,
  RuntimeInputStore,
  RuntimeRequestError,
  SessionStore,
  SqlCountingDatabase,
  SqliteDatabase,
  validateRuntimeDescriptor,
} from "../../src/index.js";

function makeDesc(config: Record<string, unknown> = {}) {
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

describe("Phase 1 audit regressions (B1-B5 + strict JSON)", () => {
  it("B1: SqliteDatabase serializes concurrent top-level transactions without SAVEPOINT hijacking", async () => {
    const db = SqliteDatabase.connect(":memory:");
    await db.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, v TEXT)");
    const order: string[] = [];

    try {
      await Promise.all([
        db.transaction(async (tx) => {
          order.push("t1:start");
          await tx.execute("INSERT INTO items VALUES (1, 'a')");
          await new Promise((r) => setTimeout(r, 30));
          // Nested same-stack savepoint still works inside t1
          await db.transaction(async (sp) => {
            await sp.execute("INSERT INTO items VALUES (2, 'b')");
          });
          order.push("t1:end");
        }),
        db.transaction(async (tx) => {
          order.push("t2:start");
          await tx.execute("INSERT INTO items VALUES (3, 'c')");
          order.push("t2:end");
        }),
      ]);
      expect(order).toEqual(["t1:start", "t1:end", "t2:start", "t2:end"]);
      const rows = await db.fetchall("SELECT id FROM items ORDER BY id");
      expect(rows.map((r) => r.id)).toEqual([1, 2, 3]);
    } finally {
      await db.close();
    }
  });

  it("B2: acceptAndClaim handles duplicate/conflict, expired deadlineMs, and inboxByteLimit", async () => {
    const db = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(db, "pl_", { create: true });
    const store = new SessionStore(db, { storeId, tablePrefix: "pl_" });
    const port = new RuntimeInputStore(store, { inboxByteLimit: 256 });
    const actor = createTrustedActor("t1", "u1", null);
    const target = await port.createSession(makeDesc(), { actor });

    try {
      // Exceeding inboxByteLimit throws CapacityError
      await expect(
        port.acceptAndClaim(target, "x".repeat(300), {
          messageId: "m_big",
          actor,
          nodeId: "n1",
          bootId: "b1",
        }),
      ).rejects.toThrow(CapacityError);

      // Expired deadline throws deadline_expired
      await expect(
        port.acceptAndClaim(target, "late", {
          messageId: "m_exp",
          actor,
          nodeId: "n1",
          bootId: "b1",
          deadlineMs: Date.now() - 1000,
        }),
      ).rejects.toMatchObject({ code: "deadline_expired" });

      // Normal fused acceptAndClaim + final
      const first = await port.acceptAndClaim(target, "hello", {
        messageId: "m_idem",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      expect(first.batch).not.toBeNull();
      await port.final(first.batch!, { status: "completed", finalText: "done" });

      // Duplicate retry on idle session returns newly_accepted=false and batch=null
      const dup = await port.acceptAndClaim(target, "hello", {
        messageId: "m_idem",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      expect(dup.receipt.newly_accepted).toBe(false);
      expect(dup.batch).toBeNull();

      // Conflicting body on same message_id throws request_conflict
      await expect(
        port.acceptAndClaim(target, "different", {
          messageId: "m_idem",
          actor,
          nodeId: "n1",
          bootId: "b1",
        }),
      ).rejects.toMatchObject({ code: "request_conflict" });
    } finally {
      await store.close();
    }
  });

  it("B3: accept() allows authorized grandparent ancestor without false CapacityError", async () => {
    const db = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(db, "pl_", { create: true });
    const store = new SessionStore(db, { storeId, tablePrefix: "pl_" });
    const port = new RuntimeInputStore(store);
    const host = createTrustedActor("t1", "u1", null);
    const root = await port.createSession(makeDesc({ max_agent_depth: 2, agent_depth: 0 }), { actor: host });

    try {
      const cr1 = {
        store_id: storeId,
        session_id: root.session_id,
        id: 1,
        seq: 1,
        role: "assistant",
        tool_call_id: "c1",
        send_index: 1,
        round_index: 0,
      };
      const rootActor = createTrustedActor("t1", "u1", root.session_id, {
        call_ref: cr1,
        tool_call_id: "c1",
      });
      const { target: child } = await port.createChild(makeDesc({ max_agent_depth: 2, agent_depth: 1 }), {
        parent: root,
        actor: rootActor,
        callRef: cr1,
        toolCallId: "c1",
        body: "child",
      });
      const cr2 = {
        store_id: storeId,
        session_id: child.session_id,
        id: 2,
        seq: 1,
        role: "assistant",
        tool_call_id: "c2",
        send_index: 1,
        round_index: 0,
      };
      const childActor = createTrustedActor("t1", "u1", child.session_id, {
        call_ref: cr2,
        tool_call_id: "c2",
      });
      const { target: gc } = await port.createChild(makeDesc({ max_agent_depth: 2, agent_depth: 2 }), {
        parent: child,
        actor: childActor,
        callRef: cr2,
        toolCallId: "c2",
        body: "gc",
      });

      // Root (grandparent) accepts directly into grandchild
      const rcpt = await port.accept(gc, "from grandparent", { messageId: "m_gp", actor: rootActor });
      expect(rcpt.newly_accepted).toBe(true);
    } finally {
      await store.close();
    }
  });

  it("B4: cancel(InputRef) cancels only that item; cancel(subtree) spares siblings and independent children", async () => {
    const db = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(db, "pl_", { create: true });
    const store = new SessionStore(db, { storeId, tablePrefix: "pl_" });
    const port = new RuntimeInputStore(store);
    const host = createTrustedActor("t1", "u1", null);
    const root = await port.createSession(makeDesc({ max_agent_depth: 2, agent_depth: 0 }), { actor: host });

    try {
      // Single InputRef cancel voids ONLY m1, leaving m2 pending
      await port.accept(root, "one", { messageId: "m1", actor: host });
      await port.accept(root, "two", { messageId: "m2", actor: host });
      const rcpt = await port.cancel(createInputRef(storeId, root.session_id, "m1"), { actor: host });
      expect(rcpt.state).toBe("cancelled");
      const q1 = await db.fetchone(
        `SELECT status FROM ${store.t.follow_up_queue} WHERE session_id=? AND item_id='m1'`,
        [root.session_id],
      );
      const q2 = await db.fetchone(
        `SELECT status FROM ${store.t.follow_up_queue} WHERE session_id=? AND item_id='m2'`,
        [root.session_id],
      );
      expect(q1?.status).toBe("void");
      expect(q2?.status).toBe("pending");

      // Subtree topology: root -> childA (linked) -> gcA_linked & gcA_indep; root -> childB (sibling) -> gcB
      const mkRef = (sid: string, tc: string) => ({
        store_id: storeId,
        session_id: sid,
        id: 1,
        seq: 1,
        role: "assistant",
        tool_call_id: tc,
        send_index: 1,
        round_index: 0,
      });
      const rootActor = createTrustedActor("t1", "u1", root.session_id);
      const { target: childA } = await port.createChild(makeDesc({ max_agent_depth: 2, agent_depth: 1 }), {
        parent: root,
        actor: rootActor,
        callRef: mkRef(root.session_id, "tA"),
        toolCallId: "tA",
        body: "A",
      });
      const { target: childB } = await port.createChild(makeDesc({ max_agent_depth: 2, agent_depth: 1 }), {
        parent: root,
        actor: rootActor,
        callRef: mkRef(root.session_id, "tB"),
        toolCallId: "tB",
        body: "B",
      });
      const actorA = createTrustedActor("t1", "u1", childA.session_id);
      const actorB = createTrustedActor("t1", "u1", childB.session_id);
      const { target: gcALinked } = await port.createChild(makeDesc({ max_agent_depth: 2, agent_depth: 2 }), {
        parent: childA,
        actor: actorA,
        callRef: mkRef(childA.session_id, "gAL"),
        toolCallId: "gAL",
        body: "gAL",
        cancelPropagation: "linked",
      });
      const { target: gcAIndep } = await port.createChild(makeDesc({ max_agent_depth: 2, agent_depth: 2 }), {
        parent: childA,
        actor: actorA,
        callRef: mkRef(childA.session_id, "gAI"),
        toolCallId: "gAI",
        body: "gAI",
        cancelPropagation: "independent",
      });
      const { target: gcB } = await port.createChild(makeDesc({ max_agent_depth: 2, agent_depth: 2 }), {
        parent: childB,
        actor: actorB,
        callRef: mkRef(childB.session_id, "gB"),
        toolCallId: "gB",
        body: "gB",
      });

      // Cancel subtree rooted at childA
      await port.cancel(childA, { actor: host, scope: "subtree" });
      expect((await store.getSession(gcALinked.session_id))?.execution_state).toBe("idle");
      expect((await store.getSession(gcALinked.session_id))?.cancel_by).toBe("subtree");
      // Independent child of A and sibling branch gcB MUST stay queued!
      expect((await store.getSession(gcAIndep.session_id))?.execution_state).toBe("queued");
      expect((await store.getSession(gcB.session_id))?.execution_state).toBe("queued");
    } finally {
      await store.close();
    }
  });

  it("B5: final() batches projections within <=7 fused SQL, preserves concurrent fold_stats_json, and delivers subtree-cancelled child with wake=0", async () => {
    const rawDb = SqliteDatabase.connect(":memory:");
    const counted = new SqlCountingDatabase(rawDb);
    const { storeId } = await ensureTaskSchema(counted, "pl_", { create: true });
    const store = new SessionStore(counted, { storeId, tablePrefix: "pl_" });
    const port = new RuntimeInputStore(store);
    const host = createTrustedActor("t1", "u1", null);
    const root = await port.createSession(makeDesc(), { actor: host });

    try {
      // 1. Fused send WITH 2-row ('user'+'project') projection stays <= 7 SQL!
      counted.reset();
      const { batch } = await port.acceptAndClaim(root, "with proj", {
        messageId: "m_proj",
        actor: host,
        nodeId: "n1",
        bootId: "b1",
      });
      expect(batch).not.toBeNull();
      await port.final(batch!, {
        status: "completed",
        finalText: "ok",
        projection: {
          rows: [
            { kind: "user", content: { text: "with proj" }, renderedText: "with proj" },
            { kind: "project", content: { text: "ok" }, renderedText: "ok" },
          ],
          sourceSeqLo: 1,
          sourceSeqHi: 2,
          projectorVersion: 1,
          foldStatsJson: JSON.stringify({
            v: 3,
            sends: 1,
            rows: 2,
            tokens: 10,
            maximum: 1,
            compact_to_send: null,
            dedup: {},
            revision: "r1",
          }),
        },
      });
      expect(counted.records.length).toBeLessThanOrEqual(7);
      expect(counted.counts().legacy_job_control).toBe(0);

      // 2. Concurrent fold_stats_json invalidation is NOT clobbered when projection is omitted
      const { batch: b2 } = await port.acceptAndClaim(root, "turn 2", {
        messageId: "m_p2",
        actor: host,
        nodeId: "n1",
        bootId: "b1",
      });
      const invalidSentinel = JSON.stringify({ v: 3, invalid: true, revision: "inv" });
      await rawDb.execute(`UPDATE ${store.t.sessions} SET fold_stats_json=? WHERE session_id=?`, [
        invalidSentinel,
        root.session_id,
      ]);
      await port.final(b2!, { status: "completed", finalText: "ok2" });
      expect((await store.getSession(root.session_id))?.fold_stats_json).toBe(invalidSentinel);

      // 3. Subtree-cancelled child delivers agent_result to parent with wake=0 (parent stays idle)
      const cr = {
        store_id: storeId,
        session_id: root.session_id,
        id: 1,
        seq: 1,
        role: "assistant",
        tool_call_id: "tc_sub",
        send_index: 1,
        round_index: 0,
      };
      const rootActor = createTrustedActor("t1", "u1", root.session_id, {
        call_ref: cr,
        tool_call_id: "tc_sub",
      });
      const { target: child } = await port.createChild(makeDesc(), {
        parent: root,
        actor: rootActor,
        callRef: cr,
        toolCallId: "tc_sub",
        body: "child",
      });
      const cbatch = await port.claim(child, { nodeId: "n1", bootId: "b1" });
      expect(cbatch).not.toBeNull();
      await port.cancel(root, { actor: host, scope: "subtree", reason: "stop_all" });
      await port.final(cbatch!, { status: "cancelled", finalText: "", deliverToParent: true });
      const parentRow = await store.getSession(root.session_id);
      expect(parentRow?.execution_state).toBe("idle");
      expect(asInt(parentRow?.wake_pending_count)).toBe(0);
      expect(asInt(parentRow?.pending_count)).toBe(1);
    } finally {
      await store.close();
    }
  });

  it("canonicalJson rejects non-plain objects (Date/Set/RegExp) and circular references", () => {
    expect(() => canonicalJson(new Date())).toThrow(RuntimeRequestError);
    expect(() => canonicalJson(new Set([1]))).toThrow(RuntimeRequestError);
    expect(() => canonicalJson(/abc/)).toThrow(RuntimeRequestError);
    const cyc: Record<string, unknown> = {};
    cyc.self = cyc;
    expect(() => canonicalJson(cyc)).toThrow(RuntimeRequestError);
  });
});
