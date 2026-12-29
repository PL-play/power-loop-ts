import pg from "pg";
import { describe, expect, it } from "vitest";
import {
  canonicalJson,
  createTrustedActor,
  ensureTaskSchema,
  RuntimeInputStore,
  RuntimeRequestError,
  SessionStore,
  SqliteDatabase,
  validateRuntimeDescriptor,
} from "../../src/index.js";
import { translatePlaceholders } from "../../src/store/backends/postgres.js";

function makeDesc(config: Record<string, unknown> = {}) {
  return validateRuntimeDescriptor({
    schema_version: 2,
    kind: "agent",
    definition_ref: "test.agent@215",
    model_profile_ref: null,
    tool_profile_ref: "test.tools@215",
    hook_profile_ref: "test.hooks@215",
    resource_profile_ref: "test.res@215",
    config,
    host_context: {},
  });
}

async function openMemoryStore() {
  const db = SqliteDatabase.connect(":memory:");
  const { storeId } = await ensureTaskSchema(db, "pl_", { create: true });
  const store = new SessionStore(db, { storeId, tablePrefix: "pl_" });
  const port = new RuntimeInputStore(store);
  return { db, store, port };
}

describe("Store concurrency, SQL backends, retention, canonical JSON & state-machine regressions", () => {
  it("SqliteDatabase serializes autocommit execute/fetchone against suspended BEGIN IMMEDIATE transactions", async () => {
    const { db, store } = await openMemoryStore();
    try {
      let releaseOuter!: () => void;
      const outerGate = new Promise<void>((r) => {
        releaseOuter = r;
      });
      let outerEntered!: () => void;
      const enteredReady = new Promise<void>((r) => {
        outerEntered = r;
      });

      const outerTx = db
        .transaction(async (tx) => {
          await tx.execute(
            `INSERT INTO ${store.t.session_runtime_state} (session_id,state_key,value_json,updated_at) VALUES (?,?,?,?)`,
            ["s_iso", "k_uncommitted", '{"v":1}', Date.now()],
          );
          outerEntered();
          await outerGate;
          throw new Error("intentional outer rollback");
        })
        .catch(() => "rolled_back");

      await enteredReady;

      // Launch concurrent autocommit read & write while outerTx is suspended mid-transaction
      const concurrentReadPromise = db.fetchone(
        `SELECT value_json FROM ${store.t.session_runtime_state} WHERE session_id=? AND state_key=?`,
        ["s_iso", "k_uncommitted"],
      );
      const concurrentWritePromise = db.execute(
        `INSERT INTO ${store.t.session_runtime_state} (session_id,state_key,value_json,updated_at) VALUES (?,?,?,?)`,
        ["s_iso", "k_autocommit", '{"survived":true}', Date.now()],
      );

      releaseOuter();
      expect(await outerTx).toBe("rolled_back");
      // Autocommit read must NOT dirty-read the rolled-back row
      expect(await concurrentReadPromise).toBeNull();
      // Autocommit write must survive outerTx rollback!
      expect(await concurrentWritePromise).toBe(1);
      const survived = await db.fetchone(
        `SELECT value_json FROM ${store.t.session_runtime_state} WHERE session_id=? AND state_key=?`,
        ["s_iso", "k_autocommit"],
      );
      expect(survived?.value_json).toBe('{"survived":true}');
    } finally {
      await store.close();
    }
  });

  it("SqliteDatabase serializes concurrent nested SAVEPOINTs inside Promise.all without corrupting sibling writes", async () => {
    const { db, store } = await openMemoryStore();
    try {
      await db.transaction(async () => {
        const res = await Promise.allSettled([
          db.transaction(async (spTx) => {
            await spTx.execute(
              `INSERT INTO ${store.t.session_runtime_state} (session_id,state_key,value_json,updated_at) VALUES (?,?,?,?)`,
              ["s_sp", "k_good", '{"ok":true}', Date.now()],
            );
            await new Promise((r) => setTimeout(r, 15));
          }),
          db.transaction(async (spTx) => {
            await spTx.execute(
              `INSERT INTO ${store.t.session_runtime_state} (session_id,state_key,value_json,updated_at) VALUES (?,?,?,?)`,
              ["s_sp", "k_bad", '{"ok":false}', Date.now()],
            );
            await new Promise((r) => setTimeout(r, 5));
            throw new Error("nested savepoint boom");
          }),
        ]);
        expect(res[0]!.status).toBe("fulfilled");
        expect(res[1]!.status).toBe("rejected");
      });

      const good = await store.getRuntimeState<{ ok: boolean }>("s_sp", "k_good");
      const bad = await store.getRuntimeState<{ ok: boolean }>("s_sp", "k_bad");
      expect(good).toEqual({ ok: true });
      expect(bad).toBeNull();
    } finally {
      await store.close();
    }
  });

  it("Postgres translatePlaceholders preserves ? inside quotes/comments/dollar-quotes and does not mutate global pg.types OID 20", () => {
    // Global pg.types OID 20 must remain default string parser (no global import-time mutation!)
    const globalInt8Parser = pg.types.getTypeParser(20, "text");
    expect(globalInt8Parser("9007199254740993")).toBe("9007199254740993");
    expect(typeof globalInt8Parser("42")).toBe("string");

    const sql =
      "SELECT 'what?', E'it\\'s ?', \"col?name\" -- comment ?\n" +
      "/* block ? comment */ FROM t WHERE a=? AND b=$$dollar ? quote$$ AND c=?";
    expect(translatePlaceholders(sql)).toBe(
      "SELECT 'what?', E'it\\'s ?', \"col?name\" -- comment ?\n" +
        "/* block ? comment */ FROM t WHERE a=$1 AND b=$$dollar ? quote$$ AND c=$2",
    );
  });

  it("retention deleteOrphanSharedState handles >1000 composite-key rows on SQLite without expression-tree depth crash", async () => {
    const { db, store } = await openMemoryStore();
    try {
      const oldTs = Date.now() - 10 * 86_400_000;
      await db.transaction(async (tx) => {
        for (let i = 0; i < 1050; i++) {
          await tx.execute(
            `INSERT INTO ${store.t.session_runtime_state} (session_id,state_key,value_json,updated_at) VALUES (?,?,?,?)`,
            [`orphan_${i}`, `shared:k_${i}`, `{"i":${i}}`, oldTs],
          );
        }
      });

      const page1 = await store.purgeExpired(Date.now(), {
        limit: 1000,
        categories: ["runtime"],
        retentionDays: { runtime: 1 },
      });
      expect(page1.deleted.runtime).toBe(1000);

      const page2 = await store.purgeExpired(Date.now(), {
        limit: 1000,
        categories: ["runtime"],
        retentionDays: { runtime: 1 },
      });
      expect(page2.deleted.runtime).toBe(50);
    } finally {
      await store.close();
    }
  });

  it("canonicalJson matches Python float scientific notation (<1e-4) and rejects lone UTF-16 surrogates", () => {
    expect(canonicalJson(2.5e-5)).toBe("2.5e-05");
    expect(canonicalJson(1e-7)).toBe("1e-07");
    expect(canonicalJson(1e-10)).toBe("1e-10");
    expect(canonicalJson(0.0001)).toBe("0.0001");
    expect(() => canonicalJson("\uD800")).toThrow(RuntimeRequestError);
    expect(() => canonicalJson({ "\uDC00": 1 })).toThrow(RuntimeRequestError);
  });

  it("RuntimeInputStore.final() honors concurrent cancel() (cancel_seq advance) and clamps next_seq after mid-turn crash", async () => {
    const { store, port } = await openMemoryStore();
    const actor = createTrustedActor("t1", "u1", null);
    try {
      // 1. Concurrent cancel while turn is in flight
      const target1 = await port.createSession(makeDesc(), { actor });
      const { batch: b1 } = await port.acceptAndClaim(target1, "work", {
        messageId: "m_cancel_race",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      expect(b1).not.toBeNull();
      const cancelRcpt = await port.cancel(target1, { actor, reason: "user aborted", cancelBy: "user" });
      expect(cancelRcpt.state).toBe("cancel_requested");

      // Worker finishes and attempts to commit `status: "completed"` without seeing the cancel yet
      await port.final(b1!, { status: "completed", finalText: "stale reply" });
      const res1 = await port.getResult(b1!.inputRefs[0]!, { actor });
      expect(res1?.status).toBe("cancelled");
      expect(res1?.cancel_by).toBe("user");

      // 2. Abnormal failure without explicit nextSeq after intermediate messages persisted
      const target2 = await port.createSession(makeDesc(), { actor });
      const { batch: b2 } = await port.acceptAndClaim(target2, "turn1", {
        messageId: "m_crash_seq_1",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      // Persist intermediate assistant (seq=2) + tool (seq=3) without updating sessions.next_seq
      await store.appendMessage(target2.session_id, {
        seq: 2,
        role: "assistant",
        content: "calling",
        sendIndex: 1,
      });
      await store.appendMessage(target2.session_id, { seq: 3, role: "tool", content: "ok", sendIndex: 1 });
      // Worker catch block finalizes as failed without passing nextSeq
      await port.final(b2!, { status: "failed", finalText: "", errorCode: "worker_error" });

      // Turn 2 must NOT collide with UNIQUE(session_id, seq) at seq=2!
      const { batch: b2Next } = await port.acceptAndClaim(target2, "turn2", {
        messageId: "m_crash_seq_2",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      expect(b2Next).not.toBeNull();
      expect(b2Next!.messageSeq).toBe(4);
      await port.final(b2Next!, { status: "completed", finalText: "turn2 ok" });
    } finally {
      await store.close();
    }
  });

  it("RuntimeInputStore.cancel() settles waiting_continuation child, unblocks close(), and notifies parent", async () => {
    const { store, port } = await openMemoryStore();
    const hostActor = createTrustedActor("t1", "u1", null);
    try {
      const parent = await port.createSession(makeDesc(), { actor: hostActor });
      const parentActor = createTrustedActor("t1", "u1", parent.session_id);
      const child = await port.createChild(makeDesc({ agent_depth: 1 }), {
        parent,
        actor: parentActor,
        callRef: {
          store_id: store.storeId,
          session_id: parent.session_id,
          id: 1,
          seq: 1,
          role: "assistant",
          tool_call_id: "tc_1",
          send_index: 1,
          round_index: 0,
        },
        toolCallId: "tc_1",
        body: "subtask",
      });

      const batch = await port.claim(child.target, { nodeId: "n1", bootId: "b1" });
      expect(batch).not.toBeNull();
      // Arm a timer so child suspends in waiting_continuation on final()
      await store.createTimer(child.target.session_id, Date.now() + 60_000, { note: "later" });
      const fb = await port.final(batch!, { status: "completed", finalText: "waiting", turnPassed: true });
      expect(fb.awaitingContinuation).toBe(true);

      // Cancel the suspended child directly (`scope: "self"`): must settle waiting_continuation + notify parent!
      const rcpt = await port.cancel(child.target, {
        actor: parentActor,
        scope: "self",
        reason: "no longer needed",
      });
      expect(rcpt.state).toBe("cancelled");

      const childRes = await port.getResult(child.startRef, { actor: parentActor });
      expect(childRes?.status).toBe("cancelled");

      // Parent inbox must have received the cancelled agent_result so parent never hangs!
      const parentQueue = await store.db.fetchall(
        `SELECT kind,content_json FROM ${store.t.follow_up_queue} WHERE session_id=? AND kind='agent_result'`,
        [parent.session_id],
      );
      expect(parentQueue).toHaveLength(1);
      expect(JSON.parse(String(parentQueue[0]!.content_json)).status).toBe("cancelled");

      // Child is no longer wedged as SessionBusy -> close() succeeds cleanly!
      await expect(port.close(child.target, { actor: parentActor })).resolves.toBeUndefined();
    } finally {
      await store.close();
    }
  });

  it("corrupt sub_evt: meta_json is quarantined instead of bricking promotePendingWake / findCoalescedSubEvts", async () => {
    const { store, port } = await openMemoryStore();
    const actor = createTrustedActor("t1", "u1", null);
    try {
      const target = await port.createSession(makeDesc(), { actor });
      await port.accept(target, "event", {
        messageId: `sub_evt:${"a".repeat(48)}`,
        actor,
        kind: "system_notice",
        wake: false,
        public: false,
        meta: { coalesce_due_ms: Date.now() - 100 },
      });
      // Corrupt meta_json directly in DB
      await store.db.execute(
        `UPDATE ${store.t.follow_up_queue} SET meta_json='{corrupt_json' WHERE session_id=?`,
        [target.session_id],
      );

      await expect(port.findCoalescedSubEvtsWithDue()).resolves.toEqual([]);
      const promo = await port.promotePendingWake(target);
      expect(promo.promoted).toBe(0);
      const qrow = await store.db.fetchone(
        `SELECT status,error_code FROM ${store.t.follow_up_queue} WHERE session_id=?`,
        [target.session_id],
      );
      expect(qrow?.status).toBe("void");
      expect(qrow?.error_code).toBe("corrupt_sub_evt");
    } finally {
      await store.close();
    }
  });
});
