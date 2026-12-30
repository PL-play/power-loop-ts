import { isSessionBusy } from "./closing.js";
import { asInt, lockSessionRow, type Row, type SqlParam, type Transaction } from "./db.js";
import type { SessionStore } from "./session_store.js";

export const DAY_MS = 86_400_000;

export interface RetentionDaysConfig {
  sessions: number;
  messages: number;
  inbox: number;
  runtime: number;
  projections: number;
}

export const DEFAULT_RETENTION_DAYS: Readonly<RetentionDaysConfig> = Object.freeze({
  sessions: 30,
  messages: 30,
  inbox: 7,
  runtime: 30,
  projections: 30,
});

export type RetentionCategory = keyof RetentionDaysConfig;
const VALID_CATEGORIES = new Set<string>(Object.keys(DEFAULT_RETENTION_DAYS));

export interface RetentionPage {
  readonly deleted: Record<string, number>;
  readonly scanned: number;
  readonly fetched: number;
  readonly next_after: string | null;
}

export function batchLimit(limit: number): number {
  if (typeof limit !== "number" || !Number.isInteger(limit) || limit < 1 || limit > 1000) {
    throw new Error("retention limit must be an integer between 1 and 1000");
  }
  return limit;
}

export async function deleteBatch(
  tx: Transaction,
  table: string,
  keys: readonly string[],
  where: string,
  params: readonly SqlParam[],
  limit: number,
  options: { order?: string } = {},
): Promise<number> {
  if (limit <= 0) return 0;
  const order = options.order ?? keys.join(",");
  const rows = await tx.fetchall(
    `SELECT ${keys.join(",")} FROM ${table} WHERE ${where} ORDER BY ${order} LIMIT ?`,
    [...params, limit],
  );
  if (rows.length === 0) return 0;
  if (keys.length === 1) {
    const col = keys[0]!;
    const marks = rows.map(() => "?").join(",");
    const vals = rows.map((r) => r[col] as SqlParam);
    return tx.execute(`DELETE FROM ${table} WHERE ${col} IN (${marks}) AND (${where})`, [...vals, ...params]);
  }
  const tupleMarks = `(${keys.map(() => "?").join(",")})`;
  const tuples = rows.map(() => tupleMarks).join(",");
  const vals: SqlParam[] = [];
  for (const r of rows) {
    for (const k of keys) vals.push(r[k] as SqlParam);
  }
  return tx.execute(`DELETE FROM ${table} WHERE (${keys.join(",")}) IN (${tuples}) AND (${where})`, [
    ...vals,
    ...params,
  ]);
}

const LIFECYCLE_ORDER = ["closed", "closing", "open", "suspended"] as const;
const LIFECYCLE_SET = new Set<string>(LIFECYCLE_ORDER);

// Leading ASCII Unit Separator (\x1f) is disallowed in legal session IDs -> zero collision.
const CURSOR_PREFIX = "\x1flc:";
const INCLUSIVE_CURSOR_PREFIX = "\x1flci:";
const RAW_EXCLUSIVE_PREFIX = "\x1fsid:gt:";
const RAW_INCLUSIVE_PREFIX = "\x1fsid:ge:";
const SUPPLEMENTARY_CURSOR_PREFIX = "\x1fsupp:";

function encodeSupplementaryCursor(step: number): string {
  return `${SUPPLEMENTARY_CURSOR_PREFIX}${Math.trunc(step)}`;
}

function decodeSupplementaryCursor(token: string): number | null {
  if (!token.startsWith(SUPPLEMENTARY_CURSOR_PREFIX)) return null;
  const raw = token.slice(SUPPLEMENTARY_CURSOR_PREFIX.length);
  if (!/^\d+$/.test(raw)) return null;
  const n = Number(raw);
  return n >= 1 ? n : null;
}

function encodeCursor(
  lifecycle: string,
  updatedAt: number,
  sessionId: string,
  options: { inclusive?: boolean; step?: number } = {},
): string {
  if (options.inclusive) {
    return `${INCLUSIVE_CURSOR_PREFIX}${Math.trunc(options.step ?? 1)}:${lifecycle}:${Math.trunc(updatedAt)}:${sessionId}`;
  }
  return `${CURSOR_PREFIX}${lifecycle}:${Math.trunc(updatedAt)}:${sessionId}`;
}

function encodeRawCursor(sessionId: string, options: { inclusive?: boolean; step?: number } = {}): string {
  if (options.inclusive) {
    return `${RAW_INCLUSIVE_PREFIX}${Math.trunc(options.step ?? 1)}:${sessionId}`;
  }
  return `${RAW_EXCLUSIVE_PREFIX}${sessionId}`;
}

function decodeCursor(
  token: string,
): { lifecycle: string; updatedAt: number; sessionId: string; inclusive: boolean; step: number } | null {
  if (token.startsWith(INCLUSIVE_CURSOR_PREFIX)) {
    const body = token.slice(INCLUSIVE_CURSOR_PREFIX.length);
    const i1 = body.indexOf(":");
    const i2 = i1 >= 0 ? body.indexOf(":", i1 + 1) : -1;
    const i3 = i2 >= 0 ? body.indexOf(":", i2 + 1) : -1;
    if (i1 < 0 || i2 < 0 || i3 < 0) return null;
    const stepRaw = body.slice(0, i1);
    const lc = body.slice(i1 + 1, i2);
    const tsRaw = body.slice(i2 + 1, i3);
    const sid = body.slice(i3 + 1);
    if (!/^\d+$/.test(stepRaw) || !/^-?\d+$/.test(tsRaw) || !LIFECYCLE_SET.has(lc)) {
      return null;
    }
    const step = Number(stepRaw);
    const ts = Number(tsRaw);
    if (!Number.isSafeInteger(step) || step < 1 || !Number.isSafeInteger(ts)) {
      return null;
    }
    return { lifecycle: lc, updatedAt: ts, sessionId: sid, inclusive: true, step };
  }
  if (token.startsWith(CURSOR_PREFIX)) {
    const body = token.slice(CURSOR_PREFIX.length);
    const i1 = body.indexOf(":");
    const i2 = i1 >= 0 ? body.indexOf(":", i1 + 1) : -1;
    if (i1 < 0 || i2 < 0) return null;
    const lc = body.slice(0, i1);
    const tsRaw = body.slice(i1 + 1, i2);
    const sid = body.slice(i2 + 1);
    if (!/^-?\d+$/.test(tsRaw) || !LIFECYCLE_SET.has(lc)) return null;
    const ts = Number(tsRaw);
    if (!Number.isSafeInteger(ts)) return null;
    return { lifecycle: lc, updatedAt: ts, sessionId: sid, inclusive: false, step: 0 };
  }
  return null;
}

async function deleteActiveTerminalInbox(
  store: SessionStore,
  tx: Transaction,
  options: { cutoffMs: number; limit: number; sessionId: string | null },
): Promise<number> {
  if (options.limit <= 0) return 0;
  let where =
    "((f.terminal_status IS NOT NULL AND f.completed_at<?) " +
    "OR (f.status='delivered' AND f.terminal_status IS NULL AND f.delivered_at<? " +
    "AND (s.session_id IS NULL OR f.delivered_send_index<s.send_index " +
    "OR (f.delivered_send_index=s.send_index AND s.execution_state<>'running')))) " +
    "AND (s.session_id IS NULL OR NOT (s.session_kind='workflow_driver' " +
    "AND s.lifecycle IN ('open','suspended') AND s.start_input_message_id=f.item_id))";
  const params: SqlParam[] = [options.cutoffMs, options.cutoffMs];
  if (options.sessionId !== null) {
    where += " AND f.session_id=?";
    params.push(options.sessionId);
  }
  const rows = await tx.fetchall(
    `SELECT f.id FROM ${store.t.follow_up_queue} f ` +
      `LEFT JOIN ${store.t.sessions} s ON s.session_id=f.session_id ` +
      `WHERE ${where} ORDER BY f.id ASC LIMIT ?`,
    [...params, options.limit],
  );
  if (rows.length === 0) return 0;
  const ids = rows.map((r) => asInt(r.id));
  const marks = ids.map(() => "?").join(",");
  return tx.execute(
    `DELETE FROM ${store.t.follow_up_queue} ` +
      `WHERE id IN (${marks}) AND (` +
      "(terminal_status IS NOT NULL AND completed_at<?) " +
      "OR (status='delivered' AND terminal_status IS NULL AND delivered_at<?)) " +
      `AND NOT EXISTS (SELECT 1 FROM ${store.t.sessions} s ` +
      `WHERE s.session_id=${store.t.follow_up_queue}.session_id ` +
      "AND s.session_kind='workflow_driver' AND s.lifecycle IN ('open','suspended') " +
      `AND s.start_input_message_id=${store.t.follow_up_queue}.item_id)`,
    [...ids, options.cutoffMs, options.cutoffMs],
  );
}

async function deleteSupersededProjections(
  store: SessionStore,
  tx: Transaction,
  options: { cutoffMs: number; limit: number; sessionId: string | null },
): Promise<number> {
  if (options.limit <= 0) return 0;
  let subWhere = "kind='compact'";
  const subParams: SqlParam[] = [];
  if (options.sessionId !== null) {
    subWhere += " AND session_id=?";
    subParams.push(options.sessionId);
  }
  const tbl = store.t.project_messages;
  const rows = await tx.fetchall(
    `SELECT p.id, p.session_id FROM ${tbl} p ` +
      "JOIN (" +
      "SELECT c1.session_id, c1.send_index AS latest_compact_send, " +
      "c1.compact_to_send AS latest_compact_to " +
      `FROM ${tbl} c1 ` +
      `JOIN (SELECT session_id, MAX(send_index) AS max_send FROM ${tbl} ` +
      `WHERE ${subWhere} GROUP BY session_id) m ` +
      "ON m.session_id=c1.session_id AND m.max_send=c1.send_index " +
      "WHERE c1.kind='compact' AND c1.compact_to_send IS NOT NULL" +
      ") c ON c.session_id=p.session_id " +
      "WHERE p.created_at<? AND (" +
      "(p.kind<>'compact' AND p.send_index<=c.latest_compact_to) " +
      "OR (p.kind='compact' AND p.send_index<c.latest_compact_send)) " +
      "ORDER BY p.id ASC LIMIT ?",
    [...subParams, options.cutoffMs, options.limit],
  );
  if (rows.length === 0) return 0;
  const ids = rows.map((r) => asInt(r.id));
  const marks = ids.map(() => "?").join(",");
  if (tx.dialect === "mysql") {
    const sids = [...new Set(rows.map((r) => String(r.session_id)))];
    const sidMarks = sids.map(() => "?").join(",");
    return tx.execute(
      `DELETE p FROM ${tbl} p ` +
        "JOIN (" +
        "SELECT c1.session_id, c1.send_index AS latest_compact_send, " +
        "c1.compact_to_send AS latest_compact_to " +
        `FROM ${tbl} c1 ` +
        `JOIN (SELECT session_id, MAX(send_index) AS max_send FROM ${tbl} ` +
        `WHERE kind='compact' AND session_id IN (${sidMarks}) GROUP BY session_id) m ` +
        "ON m.session_id=c1.session_id AND m.max_send=c1.send_index " +
        "WHERE c1.kind='compact' AND c1.compact_to_send IS NOT NULL" +
        ") c ON c.session_id=p.session_id " +
        `WHERE p.id IN (${marks}) AND p.created_at<? AND (` +
        "(p.kind<>'compact' AND p.send_index<=c.latest_compact_to) " +
        "OR (p.kind='compact' AND p.send_index<c.latest_compact_send))",
      [...sids, ...ids, options.cutoffMs],
    );
  }
  return tx.execute(
    `DELETE FROM ${tbl} WHERE id IN (${marks}) AND created_at<? ` +
      `AND EXISTS (SELECT 1 FROM ${tbl} c1 ` +
      `WHERE c1.session_id=${tbl}.session_id ` +
      "AND c1.kind='compact' AND c1.compact_to_send IS NOT NULL " +
      `AND c1.send_index=(SELECT MAX(c2.send_index) FROM ${tbl} c2 ` +
      `WHERE c2.session_id=${tbl}.session_id AND c2.kind='compact') ` +
      `AND ((${tbl}.kind<>'compact' AND ${tbl}.send_index<=c1.compact_to_send) ` +
      `OR (${tbl}.kind='compact' AND ${tbl}.send_index<c1.send_index)))`,
    [...ids, options.cutoffMs],
  );
}

async function deleteOrphanSharedState(
  store: SessionStore,
  tx: Transaction,
  options: { cutoffMs: number; limit: number; sessionId: string | null },
): Promise<number> {
  if (options.limit <= 0) return 0;
  let where =
    "r.state_key LIKE 'shared:%' " +
    "AND r.session_id NOT LIKE 'blackboard:%' " +
    "AND r.updated_at<? AND s.session_id IS NULL";
  const params: SqlParam[] = [options.cutoffMs];
  if (options.sessionId !== null) {
    where += " AND r.session_id=?";
    params.push(options.sessionId);
  }
  const rows = await tx.fetchall(
    `SELECT r.session_id, r.state_key FROM ${store.t.session_runtime_state} r ` +
      `LEFT JOIN ${store.t.sessions} s ON s.session_id=r.session_id ` +
      `WHERE ${where} ORDER BY r.session_id ASC, r.state_key ASC LIMIT ?`,
    [...params, options.limit],
  );
  if (rows.length === 0) return 0;
  const tuples = rows.map(() => "(?,?)").join(",");
  const vals: SqlParam[] = [];
  for (const r of rows) {
    vals.push(String(r.session_id), String(r.state_key));
  }
  return tx.execute(
    `DELETE FROM ${store.t.session_runtime_state} ` +
      `WHERE (session_id,state_key) IN (${tuples}) ` +
      "AND state_key LIKE 'shared:%' AND session_id NOT LIKE 'blackboard:%' AND updated_at<? " +
      `AND NOT EXISTS (SELECT 1 FROM ${store.t.sessions} s WHERE s.session_id=${store.t.session_runtime_state}.session_id)`,
    [...vals, options.cutoffMs],
  );
}

async function fetchLifecycleCandidates(
  store: SessionStore,
  options: {
    eligibilityCutoff: number;
    limit: number;
    lifecycles: readonly string[];
    afterSessionId: string | null;
    sessionId: string | null;
  },
): Promise<{ candidates: Row[]; useLifecycleCursor: boolean; cursorStep: number }> {
  if (options.sessionId !== null) {
    const row = await store.db.fetchone(
      `SELECT session_id,lifecycle,updated_at FROM ${store.t.sessions} ` +
        "WHERE session_id=? AND execution_state='idle' AND updated_at<?",
      [options.sessionId, options.eligibilityCutoff],
    );
    return { candidates: row ? [{ ...row }] : [], useLifecycleCursor: false, cursorStep: 0 };
  }

  let startLc: string | null = null;
  let startTs = 0;
  let startSid = "";
  let startInclusive = false;
  let cursorStep = 0;

  if (options.afterSessionId !== null) {
    const parsed = decodeCursor(options.afterSessionId);
    if (parsed === null) {
      let rawStep = 0;
      let rawSid = options.afterSessionId;
      let cmpOp = ">";
      if (options.afterSessionId.startsWith(RAW_INCLUSIVE_PREFIX)) {
        const body = options.afterSessionId.slice(RAW_INCLUSIVE_PREFIX.length);
        const sep = body.indexOf(":");
        if (sep > 0) {
          const stepNum = Number(body.slice(0, sep));
          const remSid = body.slice(sep + 1);
          if (Number.isInteger(stepNum) && stepNum >= 1 && remSid) {
            rawStep = stepNum;
            rawSid = remSid;
            cmpOp = ">=";
          }
        }
      } else if (options.afterSessionId.startsWith(RAW_EXCLUSIVE_PREFIX)) {
        rawSid = options.afterSessionId.slice(RAW_EXCLUSIVE_PREFIX.length);
        cmpOp = ">";
      }
      const ph = options.lifecycles.map(() => "?").join(",");
      const rows = await store.db.fetchall(
        `SELECT session_id,lifecycle,updated_at FROM ${store.t.sessions} ` +
          `WHERE lifecycle IN (${ph}) AND execution_state='idle' ` +
          `AND updated_at<? AND session_id${cmpOp}? ORDER BY session_id ASC LIMIT ?`,
        [...options.lifecycles, options.eligibilityCutoff, rawSid, options.limit],
      );
      return { candidates: rows.map((r) => ({ ...r })), useLifecycleCursor: false, cursorStep: rawStep };
    }
    startLc = parsed.lifecycle;
    startTs = parsed.updatedAt;
    startSid = parsed.sessionId;
    startInclusive = parsed.inclusive;
    cursorStep = parsed.step;
  }

  const collected: Row[] = [];
  let started = startLc === null;
  for (const lc of options.lifecycles) {
    if (collected.length >= options.limit) break;
    if (!started) {
      if (lc !== startLc) continue;
      started = true;
      const need = options.limit - collected.length;
      const cmpOp = startInclusive ? ">=" : ">";
      const rows = await store.db.fetchall(
        `SELECT session_id,lifecycle,updated_at FROM ${store.t.sessions} ` +
          "WHERE lifecycle=? AND execution_state='idle' AND updated_at<? " +
          `AND (updated_at>? OR (updated_at=? AND session_id${cmpOp}?)) ` +
          "ORDER BY updated_at ASC,session_id ASC LIMIT ?",
        [lc, options.eligibilityCutoff, startTs, startTs, startSid, need],
      );
      for (const r of rows) collected.push({ ...r });
    } else {
      const need = options.limit - collected.length;
      const rows = await store.db.fetchall(
        `SELECT session_id,lifecycle,updated_at FROM ${store.t.sessions} ` +
          "WHERE lifecycle=? AND execution_state='idle' AND updated_at<? " +
          "ORDER BY updated_at ASC,session_id ASC LIMIT ?",
        [lc, options.eligibilityCutoff, need],
      );
      for (const r of rows) collected.push({ ...r });
    }
  }
  return { candidates: collected, useLifecycleCursor: true, cursorStep };
}

export async function purgeExpired(
  store: SessionStore,
  nowMs: number,
  options: {
    limit: number;
    retentionDays?: Partial<RetentionDaysConfig> | null;
    sessionId?: string | null;
    categories?: Iterable<string> | null;
    candidateLimit?: number | null;
    afterSessionId?: string | null;
  },
): Promise<RetentionPage> {
  let remaining = batchLimit(options.limit);
  const rawDays: Record<string, unknown> = { ...DEFAULT_RETENTION_DAYS, ...(options.retentionDays ?? {}) };
  for (const [k, v] of Object.entries(rawDays)) {
    if (!VALID_CATEGORIES.has(k) || typeof v !== "number" || !Number.isFinite(v) || v < 0) {
      throw new Error("invalid retention days");
    }
  }
  const days = rawDays as unknown as RetentionDaysConfig;
  const wanted = new Set<string>(
    options.categories ? options.categories : Object.keys(DEFAULT_RETENTION_DAYS),
  );
  for (const c of wanted) {
    if (!VALID_CATEGORIES.has(c)) {
      throw new Error(`unknown retention category: ${c}`);
    }
  }

  const cutoff: Record<RetentionCategory, number> = {
    sessions: Math.trunc(nowMs - days.sessions * DAY_MS),
    messages: Math.trunc(nowMs - days.messages * DAY_MS),
    inbox: Math.trunc(nowMs - days.inbox * DAY_MS),
    runtime: Math.trunc(nowMs - days.runtime * DAY_MS),
    projections: Math.trunc(nowMs - days.projections * DAY_MS),
  };
  const eligibilityCutoff = Math.max(...Object.values(cutoff));
  const lifecycles =
    wanted.has("inbox") || wanted.has("messages") ? LIFECYCLE_ORDER : (["closed", "closing"] as const);
  const candidateLimit = options.candidateLimit ?? null;
  const scanLimit = candidateLimit === null ? remaining : candidateLimit;
  const afterSessionId = options.afterSessionId ?? null;
  const suppStep =
    candidateLimit !== null && afterSessionId !== null ? decodeSupplementaryCursor(afterSessionId) : null;

  const { candidates, useLifecycleCursor, cursorStep } =
    suppStep !== null
      ? { candidates: [] as Row[], useLifecycleCursor: true, cursorStep: 0 }
      : await fetchLifecycleCandidates(store, {
          eligibilityCutoff,
          limit: scanLimit,
          lifecycles,
          afterSessionId: candidateLimit !== null ? afterSessionId : null,
          sessionId: candidateLimit === null ? (options.sessionId ?? null) : null,
        });

  const counts: Record<string, number> = {};
  let scanned = 0;
  let last: string | null = null;
  let truncatedCursor: string | null = null;

  for (const candidate of candidates) {
    if (remaining <= 0) break;
    const sid = String(candidate.session_id);
    const candUpdatedAt = asInt(candidate.updated_at);
    const candLifecycle = String(candidate.lifecycle);
    scanned += 1;
    let sessionDeleted = false;

    if (candUpdatedAt >= eligibilityCutoff) {
      last = useLifecycleCursor ? encodeCursor(candLifecycle, candUpdatedAt, sid) : encodeRawCursor(sid);
      continue;
    }

    await store.db.transaction(async (tx) => {
      const state = await lockSessionRow(tx, store.t.sessions, sid);
      if (
        !state ||
        asInt(state.updated_at) >= eligibilityCutoff ||
        (await isSessionBusy(store, tx, sid, state))
      ) {
        return;
      }
      const hasChild = await tx.fetchone(
        `SELECT session_id FROM ${store.t.sessions} WHERE parent_session_id=? LIMIT 1`,
        [sid],
      );
      if (hasChild) return;

      if (wanted.has("inbox")) {
        const curSi = asInt(state.send_index);
        const execState = String(state.execution_state);
        const protectStart =
          String(state.session_kind) === "workflow_driver" &&
          (String(state.lifecycle) === "open" || String(state.lifecycle) === "suspended") &&
          state.start_input_message_id != null;
        const driverClause = protectStart ? " AND item_id<>?" : "";
        const driverParams: SqlParam[] = protectStart ? [String(state.start_input_message_id)] : [];
        const count = await deleteBatch(
          tx,
          store.t.follow_up_queue,
          ["id"],
          "session_id=? AND (" +
            "(terminal_status IS NOT NULL AND completed_at<?) " +
            "OR (status='delivered' AND terminal_status IS NULL AND delivered_at<? " +
            "AND (delivered_send_index<? OR (delivered_send_index=? AND ?<>'running')))" +
            `)${driverClause}`,
          [sid, cutoff.inbox, cutoff.inbox, curSi, curSi, execState, ...driverParams],
          remaining,
        );
        if (count > 0) counts.inbox = (counts.inbox ?? 0) + count;
        remaining -= count;
      }

      const lc = String(state.lifecycle);
      // Long-lived open/suspended sessions: safely purge already-compacted cold raw messages
      // strictly up to the authoritative compact projection's `source_seq_hi` (never conflating
      // the monotonic compaction counter `last_compact_seq` with message `seq`), while preserving
      // any assistant message still referenced by an un-materialized `follow_up_queue` row so
      // `getResult()` derivation remains intact.
      if (remaining > 0 && (lc === "open" || lc === "suspended") && wanted.has("messages")) {
        const hiRow = await tx.fetchone(
          `SELECT MAX(source_seq_hi) AS max_hi FROM ${store.t.project_messages} ` +
            "WHERE session_id=? AND kind='compact' AND source_seq_hi IS NOT NULL",
          [sid],
        );
        const safeCompactSeqHi = hiRow?.max_hi != null ? asInt(hiRow.max_hi, 0) : 0;
        if (safeCompactSeqHi > 0) {
          const count = await deleteBatch(
            tx,
            store.t.messages,
            ["id"],
            "session_id=? AND seq<=? AND created_at<? " +
              `AND NOT EXISTS (SELECT 1 FROM ${store.t.follow_up_queue} q ` +
              `WHERE q.session_id=${store.t.messages}.session_id ` +
              `AND (q.result_seq=${store.t.messages}.seq ` +
              `OR (q.status='delivered' AND q.terminal_status IS NULL AND q.result_seq IS NULL ` +
              `AND ${store.t.messages}.role='assistant' ` +
              `AND ${store.t.messages}.send_index=q.delivered_send_index)))`,
            [sid, safeCompactSeqHi, cutoff.messages],
            remaining,
          );
          if (count > 0) counts.messages = (counts.messages ?? 0) + count;
          remaining -= count;
        }
      }

      if (remaining > 0 && lc !== "open" && lc !== "suspended") {
        const anyInbox = await tx.fetchone(
          `SELECT id FROM ${store.t.follow_up_queue} WHERE session_id=? LIMIT 1`,
          [sid],
        );
        if (!anyInbox) {
          const tableSteps: readonly [RetentionCategory, string, readonly string[], string][] = [
            ["projections", store.t.project_messages, ["id"], "created_at"],
            ["runtime", store.t.session_runtime_state, ["state_key"], "updated_at"],
            ["messages", store.t.messages, ["id"], "created_at"],
          ];
          for (const [cat, table, keys, ageCol] of tableSteps) {
            if (wanted.has(cat) && remaining > 0) {
              const count = await deleteBatch(
                tx,
                table,
                keys,
                `session_id=? AND ${ageCol}<?`,
                [sid, cutoff[cat]],
                remaining,
              );
              if (count > 0) counts[cat] = (counts[cat] ?? 0) + count;
              remaining -= count;
            }
          }
          if (wanted.has("sessions") && remaining >= 1 && asInt(state.updated_at) < cutoff.sessions) {
            let retained = false;
            for (const tbl of [store.t.project_messages, store.t.session_runtime_state, store.t.messages]) {
              const found = await tx.fetchone(`SELECT session_id FROM ${tbl} WHERE session_id=? LIMIT 1`, [
                sid,
              ]);
              if (found) {
                retained = true;
                break;
              }
            }
            if (!retained) {
              const count = await tx.execute(`DELETE FROM ${store.t.sessions} WHERE session_id=?`, [sid]);
              if (count > 0) {
                counts.sessions = (counts.sessions ?? 0) + count;
                sessionDeleted = true;
              }
              remaining -= count;
            }
          }
        }
      }
    });

    if (remaining === 0 && !sessionDeleted) {
      const nextStep = cursorStep + 1;
      truncatedCursor = useLifecycleCursor
        ? encodeCursor(candLifecycle, candUpdatedAt, sid, { inclusive: true, step: nextStep })
        : encodeRawCursor(sid, { inclusive: true, step: nextStep });
      break;
    }
    last = useLifecycleCursor ? encodeCursor(candLifecycle, candUpdatedAt, sid) : encodeRawCursor(sid);
  }

  const fetched = candidates.length;
  let nextAfter: string | null = null;
  if (truncatedCursor !== null) {
    nextAfter = truncatedCursor;
  } else if (fetched === candidateLimit || scanned < fetched) {
    nextAfter = last;
  }

  // Supplementary bounded cleanup after lifecycle candidates complete
  if (nextAfter === null && remaining > 0) {
    const suppSid = candidateLimit === null ? (options.sessionId ?? null) : null;
    let suppDeleted = 0;
    await store.db.transaction(async (tx) => {
      if (wanted.has("inbox") && remaining > 0) {
        const count = await deleteActiveTerminalInbox(store, tx, {
          cutoffMs: cutoff.inbox,
          limit: remaining,
          sessionId: suppSid,
        });
        if (count > 0) {
          counts.inbox = (counts.inbox ?? 0) + count;
          suppDeleted += count;
          remaining -= count;
        }
      }
      if (wanted.has("projections") && remaining > 0) {
        const count = await deleteSupersededProjections(store, tx, {
          cutoffMs: cutoff.projections,
          limit: remaining,
          sessionId: suppSid,
        });
        if (count > 0) {
          counts.projections = (counts.projections ?? 0) + count;
          suppDeleted += count;
          remaining -= count;
        }
      }
      if (wanted.has("runtime") && remaining > 0) {
        const count = await deleteOrphanSharedState(store, tx, {
          cutoffMs: cutoff.runtime,
          limit: remaining,
          sessionId: suppSid,
        });
        if (count > 0) {
          counts.runtime = (counts.runtime ?? 0) + count;
          suppDeleted += count;
          remaining -= count;
        }
      }
    });
    if (remaining === 0 && suppDeleted > 0 && candidateLimit !== null) {
      nextAfter = encodeSupplementaryCursor((suppStep ?? 0) + 1);
    }
  }

  return { deleted: counts, scanned, fetched, next_after: nextAfter };
}
