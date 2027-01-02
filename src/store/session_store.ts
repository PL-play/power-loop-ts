import { randomBytes } from "node:crypto";
import type { RuntimeDescriptor } from "../canonical/descriptors.js";
import { RuntimeRequestError, SessionLeaseLost } from "../canonical/errors.js";
import { descriptorHash, rootCreationIdentityHash } from "../canonical/hashes.js";
import type { CancelPropagation, TrustedActor } from "../canonical/identifiers.js";
import { canonicalJson } from "../canonical/json.js";
import { closeIfIdle, deleteSessions } from "./closing.js";
import {
  asInt,
  asNullableInt,
  type Database,
  type DialectName,
  lockSessionRow,
  nowSql,
  pInt,
  pText,
  type Row,
  type SqlExecutor,
  type Transaction,
  upsertSql,
} from "./db.js";
import { DEFAULT_TABLE_PREFIX } from "./ddl.js";
import { invalidFoldStats, type ProjectMessageRow } from "./projection_fold.js";
import { purgeExpired, type RetentionDaysConfig, type RetentionPage } from "./retention.js";

export interface TableNames {
  readonly schema_migrations: string;
  readonly sessions: string;
  readonly follow_up_queue: string;
  readonly messages: string;
  readonly session_runtime_state: string;
  readonly project_messages: string;
}

export interface StoredMessage {
  id: number;
  session_id: string;
  seq: number;
  role: string;
  name: string | null;
  content: string | null;
  tool_calls: Record<string, unknown>[] | null;
  tool_call_id: string | null;
  round_index: number | null;
  state: string;
  meta: Record<string, unknown>;
  send_index: number | null;
  created_at: number;
}

export type TimerStatus = "armed" | "firing" | "fired" | "cancelled" | "unknown";

export interface TimerRow {
  session_id: string;
  timer_id: number;
  due_at: number;
  note: string;
  status: TimerStatus;
  interval_s: number | null;
  fire_count: number;
  last_fired_at: number | null;
  created_at: number;
  updated_at: number;
  after_delivery: boolean;
  armed_send_index?: number | null;
  operation_id?: string | null;
}

export interface NoteRow {
  session_id: string;
  note_id: number;
  content: string;
  pinned: boolean;
  created_at: number;
  updated_at: number;
  key: string | null;
  expires_at: number | null;
}

/** Strip literal NUL (`\x00`) bytes so PostgreSQL 16 UTF-8 TEXT columns never reject rows. */
export function stripNulString(v: string | null | undefined): string | null {
  if (v === undefined || v === null) return null;
  return v.includes("\0") ? v.replace(/\0/g, "") : v;
}

/** Recursively strip `\x00` from all strings/keys before JSON serialization so PG 16 `::jsonb` never throws `22P05` on `\u0000`. */
export function stripNulDeep<T>(value: T): T {
  if (typeof value === "string") {
    return (value.includes("\0") ? value.replace(/\0/g, "") : value) as unknown as T;
  }
  if (Array.isArray(value)) {
    return value.map((item) => stripNulDeep(item)) as unknown as T;
  }
  if (value !== null && typeof value === "object") {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      const cleanK = k.includes("\0") ? k.replace(/\0/g, "") : k;
      out[cleanK] = stripNulDeep(v);
    }
    return out as T;
  }
  return value;
}

function safeCanonicalJson(value: unknown): string {
  return canonicalJson(stripNulDeep(value));
}

function stateKeyPrefixSql(dialect: DialectName, prefix: string, col = "state_key"): string {
  if (dialect === "postgres") {
    return `${col} LIKE '${prefix}%'`;
  }
  const upper = prefix.slice(0, -1) + String.fromCharCode(prefix.charCodeAt(prefix.length - 1) + 1);
  return `${col} >= '${prefix}' AND ${col} < '${upper}'`;
}

function guardedJsonTextFieldSql(
  dialect: DialectName,
  prefixCond: string,
  field: string,
  col = "value_json",
): string {
  const raw =
    dialect === "postgres"
      ? `(${col}::jsonb)->>'${field}'`
      : dialect === "mysql"
        ? `JSON_UNQUOTE(JSON_EXTRACT(${col}, '$.${field}'))`
        : `json_extract(${col}, '$.${field}')`;
  return `(CASE WHEN ${prefixCond} THEN ${raw} END)`;
}

function guardedJsonIntFieldSql(
  dialect: DialectName,
  prefixCond: string,
  field: string,
  col = "value_json",
): string {
  const raw =
    dialect === "postgres"
      ? `CAST((${col}::jsonb)->>'${field}' AS BIGINT)`
      : dialect === "mysql"
        ? `CAST(JSON_UNQUOTE(JSON_EXTRACT(${col}, '$.${field}')) AS SIGNED)`
        : `CAST(json_extract(${col}, '$.${field}') AS INTEGER)`;
  return `(CASE WHEN ${prefixCond} THEN ${raw} END)`;
}

function normalizeNoteKey(raw: string | null | undefined): string | null {
  if (raw === undefined || raw === null) return null;
  if (typeof raw !== "string") {
    throw new Error("note key must be a string");
  }
  const trimmed = raw.trim();
  if (!trimmed) return null;
  if (trimmed.length > 100) {
    throw new Error("note key too long (max 100 chars)");
  }
  if (/[\n\r\0]/.test(trimmed)) {
    throw new Error("note key must be a single line without control characters");
  }
  return trimmed;
}

function parseTimerRow(rawJson: unknown): TimerRow {
  const obj = (typeof rawJson === "string" ? JSON.parse(rawJson) : rawJson) as Record<string, unknown>;
  const row: TimerRow = {
    session_id: String(obj.session_id),
    timer_id: asInt(obj.timer_id),
    due_at: asInt(obj.due_at),
    note: String(obj.note ?? ""),
    status: String(obj.status ?? "armed") as TimerStatus,
    interval_s: obj.interval_s == null ? null : asInt(obj.interval_s),
    fire_count: asInt(obj.fire_count, 0),
    last_fired_at: obj.last_fired_at == null ? null : asInt(obj.last_fired_at),
    created_at: asInt(obj.created_at),
    updated_at: asInt(obj.updated_at),
    after_delivery: Boolean(obj.after_delivery),
  };
  if (obj.armed_send_index != null) {
    row.armed_send_index = asInt(obj.armed_send_index);
  }
  if (typeof obj.operation_id === "string" && obj.operation_id.length > 0) {
    row.operation_id = obj.operation_id;
  }
  return row;
}

function serializeTimerRow(timer: TimerRow): Record<string, unknown> {
  const doc: Record<string, unknown> = {
    session_id: timer.session_id,
    timer_id: timer.timer_id,
    due_at: timer.due_at,
    note: timer.note,
    status: timer.status,
    interval_s: timer.interval_s,
    fire_count: timer.fire_count,
    last_fired_at: timer.last_fired_at,
    created_at: timer.created_at,
    updated_at: timer.updated_at,
  };
  if (timer.after_delivery === true) {
    doc.after_delivery = true;
  }
  if (timer.armed_send_index != null) {
    doc.armed_send_index = Math.trunc(timer.armed_send_index);
  }
  if (timer.operation_id) {
    doc.operation_id = timer.operation_id;
  }
  return doc;
}

function parseNoteRow(rawJson: unknown): NoteRow {
  const obj = (typeof rawJson === "string" ? JSON.parse(rawJson) : rawJson) as Record<string, unknown>;
  return {
    session_id: String(obj.session_id),
    note_id: asInt(obj.note_id),
    content: String(obj.content ?? ""),
    pinned: Boolean(obj.pinned),
    created_at: asInt(obj.created_at),
    updated_at: asInt(obj.updated_at),
    key: typeof obj.key === "string" && obj.key.length > 0 ? obj.key : null,
    expires_at: obj.expires_at == null ? null : asInt(obj.expires_at),
  };
}

function serializeNoteRow(note: NoteRow): Record<string, unknown> {
  return {
    session_id: note.session_id,
    note_id: note.note_id,
    content: note.content,
    pinned: note.pinned,
    created_at: note.created_at,
    updated_at: note.updated_at,
    key: note.key,
    expires_at: note.expires_at,
  };
}

export interface SessionStoreConfig {
  storeId: string;
  tablePrefix?: string;
  maxSpawnDepth?: number;
}

export class SessionStore {
  readonly db: Database;
  readonly storeId: string;
  readonly tablePrefix: string;
  readonly maxSpawnDepth: number;
  readonly t: TableNames;

  constructor(db: Database, config: SessionStoreConfig) {
    this.db = db;
    this.storeId = config.storeId;
    this.tablePrefix = config.tablePrefix ?? DEFAULT_TABLE_PREFIX;
    this.maxSpawnDepth = config.maxSpawnDepth ?? 8;
    const p = this.tablePrefix;
    this.t = Object.freeze({
      schema_migrations: `${p}schema_migrations`,
      sessions: `${p}sessions`,
      follow_up_queue: `${p}follow_up_queue`,
      messages: `${p}messages`,
      session_runtime_state: `${p}session_runtime_state`,
      project_messages: `${p}project_messages`,
    });
  }

  async createSession(
    descriptor: RuntimeDescriptor,
    options: {
      actor: TrustedActor;
      parentSessionId?: string | null;
      createdBySessionId?: string | null;
      resultRoute?: Record<string, unknown> | null;
      cancelPropagation?: CancelPropagation;
      sessionId?: string | null;
      creationIdentityHash?: string | null;
      creationCallRef?: Record<string, unknown> | null;
      creationToolCallId?: string | null;
      startInputMessageId?: string | null;
    },
  ): Promise<string> {
    const sid = options.sessionId ?? `sess_${randomBytes(12).toString("hex")}`;
    const parentSessionId = options.parentSessionId ?? null;
    const createdBySessionId = options.createdBySessionId ?? null;
    const cancelPropagation = options.cancelPropagation ?? "linked";
    const descJson = canonicalJson(descriptor);
    const descHash = descriptorHash(descriptor);
    const identity =
      options.creationIdentityHash ??
      rootCreationIdentityHash({
        storeId: this.storeId,
        parentSessionId,
        creationCallRef: options.creationCallRef ?? null,
        creationToolCallId: options.creationToolCallId ?? null,
        descriptor,
        startInputMessageId: options.startInputMessageId ?? null,
      });
    const now = nowSql(this.db.dialect);

    await this.db.transaction(async (tx) => {
      let rootSessionId = sid;
      let depth = 0;
      if (parentSessionId !== null) {
        const parent = await lockSessionRow(tx, this.t.sessions, parentSessionId);
        if (!parent) {
          throw new RuntimeRequestError("not_found", "parent session");
        }
        if (String(parent.lifecycle) !== "open") {
          throw new RuntimeRequestError("session_closed");
        }
        if (
          String(parent.tenant_id) !== options.actor.tenant_id ||
          String(parent.principal_id) !== options.actor.principal_id
        ) {
          throw new RuntimeRequestError("forbidden");
        }
        depth = asInt(parent.depth) + 1;
        if (depth > this.maxSpawnDepth) {
          throw new RuntimeRequestError("invalid_options", `child depth exceeds max ${this.maxSpawnDepth}`);
        }
        rootSessionId = String(parent.root_session_id);
      }

      await tx.execute(
        `INSERT INTO ${this.t.sessions} (` +
          "session_id,parent_session_id,created_by_session_id,root_session_id,depth," +
          "session_kind,descriptor_json,descriptor_hash,creation_identity_hash," +
          "creation_call_ref_json,creation_tool_call_id,start_input_message_id," +
          "tenant_id,principal_id,result_route_json,cancel_propagation," +
          `created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,${now},${now})`,
        [
          sid,
          parentSessionId,
          createdBySessionId,
          rootSessionId,
          depth,
          descriptor.kind,
          descJson,
          descHash,
          identity,
          options.creationCallRef ? canonicalJson(options.creationCallRef) : null,
          options.creationToolCallId ?? null,
          options.startInputMessageId ?? null,
          options.actor.tenant_id,
          options.actor.principal_id,
          options.resultRoute ? canonicalJson(options.resultRoute) : null,
          cancelPropagation,
        ],
      );
    });
    return sid;
  }

  async getSession(sessionId: string, reader: SqlExecutor = this.db): Promise<Row | null> {
    return reader.fetchone(`SELECT * FROM ${this.t.sessions} WHERE session_id=?`, [sessionId]);
  }

  async appendMessage(
    sessionId: string,
    msg: {
      seq: number;
      role: string;
      name?: string | null;
      content?: string | null;
      toolCalls?: Record<string, unknown>[] | null;
      toolCallId?: string | null;
      roundIndex?: number | null;
      state?: string;
      meta?: Record<string, unknown> | null;
      sendIndex?: number | null;
      ownerEpoch?: number | null;
    },
    writer: SqlExecutor = this.db,
  ): Promise<void> {
    const now = nowSql(writer.dialect);
    const vals: (string | number | null)[] = [
      sessionId,
      msg.seq,
      msg.role,
      stripNulString(msg.name),
      stripNulString(msg.content),
      msg.toolCalls ? safeCanonicalJson(msg.toolCalls) : null,
      stripNulString(msg.toolCallId),
      msg.roundIndex ?? null,
      msg.state ?? "active",
      msg.meta ? safeCanonicalJson(msg.meta) : null,
      msg.sendIndex ?? null,
    ];
    if (msg.ownerEpoch != null) {
      // Single-statement owner_epoch-fenced INSERT (Spec 03 §2.4, +0 extra SQL).
      // Explicit PG CASTs prevent untyped SELECT parameter errors on PG 16; FOR SHARE on
      // PG/MySQL prevents READ COMMITTED stale snapshot bypass during concurrent reclaim/final.
      const pt = pText(writer.dialect);
      const pi = pInt(writer.dialect);
      const lockSuffix = writer.dialect === "sqlite" ? "" : " FOR SHARE";
      const inserted = await writer.execute(
        `INSERT INTO ${this.t.messages} (` +
          "session_id,seq,role,name,content,tool_calls_json,tool_call_id,round_index,state,meta_json,send_index,created_at" +
          `) SELECT ${pt},${pi},${pt},${pt},${pt},${pt},${pt},${pi},${pt},${pt},${pi},${now} FROM ${this.t.sessions} ` +
          `WHERE session_id=? AND execution_state='running' AND owner_epoch=?${lockSuffix}`,
        [...vals, sessionId, Math.trunc(msg.ownerEpoch)],
      );
      if (inserted === 0) {
        throw new SessionLeaseLost(sessionId);
      }
      return;
    }
    await writer.execute(
      `INSERT INTO ${this.t.messages} (` +
        "session_id,seq,role,name,content,tool_calls_json,tool_call_id,round_index,state,meta_json,send_index,created_at" +
        `) VALUES (?,?,?,?,?,?,?,?,?,?,?,${now})`,
      vals,
    );
  }

  async listMessages(
    sessionId: string,
    options: { afterSeq?: number | null; limit?: number } = {},
    reader: SqlExecutor = this.db,
  ): Promise<{ items: StoredMessage[]; nextAfterSeq: number | null }> {
    const limit = Math.max(1, Math.min(options.limit ?? 20, 1000));
    const afterSeq = options.afterSeq ?? 0;
    const rows = await reader.fetchall(
      `SELECT id,session_id,seq,role,name,content,tool_calls_json,tool_call_id,round_index,state,meta_json,send_index,created_at ` +
        `FROM ${this.t.messages} WHERE session_id=? AND seq>? ORDER BY seq ASC LIMIT ?`,
      [sessionId, afterSeq, limit + 1],
    );
    const hasMore = rows.length > limit;
    const page = rows.slice(0, limit).map(
      (r): StoredMessage => ({
        id: asInt(r.id),
        session_id: String(r.session_id),
        seq: asInt(r.seq),
        role: String(r.role),
        name: r.name == null ? null : String(r.name),
        content: r.content == null ? null : String(r.content),
        tool_calls: r.tool_calls_json
          ? (JSON.parse(String(r.tool_calls_json)) as Record<string, unknown>[])
          : null,
        tool_call_id: r.tool_call_id == null ? null : String(r.tool_call_id),
        round_index: asNullableInt(r.round_index),
        state: String(r.state),
        meta: r.meta_json ? (JSON.parse(String(r.meta_json)) as Record<string, unknown>) : {},
        send_index: asNullableInt(r.send_index),
        created_at: asInt(r.created_at),
      }),
    );
    const last = page[page.length - 1];
    return {
      items: page,
      nextAfterSeq: hasMore && last ? last.seq : null,
    };
  }

  async getRuntimeState<T = unknown>(
    sessionId: string,
    stateKey: string,
    reader: SqlExecutor = this.db,
  ): Promise<T | null> {
    const row = await reader.fetchone(
      `SELECT value_json FROM ${this.t.session_runtime_state} WHERE session_id=? AND state_key=?`,
      [sessionId, stateKey],
    );
    if (!row || row.value_json === null || row.value_json === undefined) return null;
    return JSON.parse(String(row.value_json)) as T;
  }

  private assertOwnerEpochRow(
    sessionId: string,
    srow: Row | null,
    ownerEpoch: number | null | undefined,
  ): void {
    if (ownerEpoch == null) return;
    if (
      !srow ||
      String(srow.execution_state) !== "running" ||
      asInt(srow.owner_epoch) !== Math.trunc(ownerEpoch)
    ) {
      throw new SessionLeaseLost(sessionId);
    }
  }

  async putRuntimeState(
    sessionId: string,
    stateKey: string,
    value: unknown,
    writer: SqlExecutor = this.db,
    options?: { ownerEpoch?: number | null },
  ): Promise<void> {
    const now = nowSql(writer.dialect);
    const sql = upsertSql(
      writer.dialect,
      this.t.session_runtime_state,
      ["session_id", "state_key"],
      ["value_json", "updated_at"],
    ).replace("VALUES (?,?,?,?)", `VALUES (?,?,?,${now})`);
    const encodedValue = safeCanonicalJson(value);
    if (options?.ownerEpoch != null) {
      const epoch = Math.trunc(options.ownerEpoch);
      const runFenced = async (tx: SqlExecutor): Promise<void> => {
        const srow = await lockSessionRow(tx as Transaction, this.t.sessions, sessionId);
        this.assertOwnerEpochRow(sessionId, srow, epoch);
        await tx.execute(sql, [sessionId, stateKey, encodedValue]);
      };
      if (writer === this.db) {
        await this.db.transaction(runFenced);
      } else {
        await runFenced(writer);
      }
      return;
    }
    await writer.execute(sql, [sessionId, stateKey, encodedValue]);
  }

  async deleteRuntimeState(
    sessionId: string,
    stateKey: string,
    writer: SqlExecutor = this.db,
    options?: { ownerEpoch?: number | null },
  ): Promise<number> {
    if (options?.ownerEpoch != null) {
      const epoch = Math.trunc(options.ownerEpoch);
      const runFenced = async (tx: SqlExecutor): Promise<number> => {
        const srow = await lockSessionRow(tx as Transaction, this.t.sessions, sessionId);
        this.assertOwnerEpochRow(sessionId, srow, epoch);
        return tx.execute(`DELETE FROM ${this.t.session_runtime_state} WHERE session_id=? AND state_key=?`, [
          sessionId,
          stateKey,
        ]);
      };
      return writer === this.db ? this.db.transaction(runFenced) : runFenced(writer);
    }
    return writer.execute(`DELETE FROM ${this.t.session_runtime_state} WHERE session_id=? AND state_key=?`, [
      sessionId,
      stateKey,
    ]);
  }

  private mapProjectRow(r: Row): ProjectMessageRow {
    let content: Record<string, unknown> = {};
    if (r.content_json != null) {
      try {
        const parsed = JSON.parse(String(r.content_json));
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
          content = parsed as Record<string, unknown>;
        }
      } catch {
        content = {};
      }
    }
    return {
      id: asNullableInt(r.id),
      session_id: String(r.session_id),
      send_index: asInt(r.send_index),
      kind: String(r.kind),
      content,
      rendered_text: r.rendered_text == null ? null : String(r.rendered_text),
      source_seq_lo: asNullableInt(r.source_seq_lo),
      source_seq_hi: asNullableInt(r.source_seq_hi),
      compact_from_send: asNullableInt(r.compact_from_send),
      compact_to_send: asNullableInt(r.compact_to_send),
      completed_through_send_index: asNullableInt(r.completed_through_send_index),
      projector_version: asInt(r.projector_version, 1),
      representation_kind: r.representation_kind == null ? "projection" : String(r.representation_kind),
      token_estimate: asNullableInt(r.token_estimate),
      created_at: asInt(r.created_at),
    };
  }

  /**
   * Load active projection rows prior to `beforeSendIndex`.
   * Executes **0 SQL** when `beforeSendIndex <= 1` (cold session, no prior sends),
   * and **1 SQL** on warm sessions.
   */
  async loadContextProjections(
    sessionId: string,
    options: { beforeSendIndex?: number | null; limit?: number; includeSeed?: boolean } = {},
    reader: SqlExecutor = this.db,
  ): Promise<ProjectMessageRow[]> {
    const before = options.beforeSendIndex ?? null;
    if (before !== null && before <= 1 && !options.includeSeed) {
      return [];
    }
    const params: (string | number)[] = [sessionId];
    let where = "session_id=?";
    if (before !== null) {
      where +=
        ` AND send_index<? AND send_index>=COALESCE(` +
        `(SELECT MAX(send_index) FROM ${this.t.project_messages} WHERE session_id=? AND kind='compact' AND send_index<?),0)`;
      params.push(before, sessionId, before);
    } else {
      where +=
        ` AND send_index>=COALESCE(` +
        `(SELECT MAX(send_index) FROM ${this.t.project_messages} WHERE session_id=? AND kind='compact'),0)`;
      params.push(sessionId);
    }
    const limitSql = options.limit != null ? ` LIMIT ${Math.max(1, Math.trunc(options.limit))}` : "";
    const rows = await reader.fetchall(
      `SELECT id,session_id,send_index,kind,content_json,rendered_text,source_seq_lo,source_seq_hi,` +
        "compact_from_send,compact_to_send,completed_through_send_index,projector_version," +
        `token_estimate,created_at FROM ${this.t.project_messages} ` +
        `WHERE ${where} ORDER BY send_index ASC, id ASC${limitSql}`,
      params,
    );
    return rows.map((r) => this.mapProjectRow(r));
  }

  async loadProjectionsPaged(
    sessionId: string,
    options: { beforeSendIndex?: number | null; pageSize?: number } = {},
    reader: SqlExecutor = this.db,
  ): Promise<ProjectMessageRow[]> {
    const pageSize = Math.max(1, Math.min(options.pageSize ?? 500, 2000));
    const before = options.beforeSendIndex ?? null;
    const out: ProjectMessageRow[] = [];
    let afterId = 0;
    while (true) {
      const params: (string | number)[] = [sessionId, afterId];
      let where = "session_id=? AND id>?";
      if (before !== null) {
        where += " AND send_index<?";
        params.push(before);
      }
      params.push(pageSize);
      const rows = await reader.fetchall(
        `SELECT id,session_id,send_index,kind,content_json,rendered_text,source_seq_lo,source_seq_hi,` +
          "compact_from_send,compact_to_send,completed_through_send_index,projector_version," +
          `token_estimate,created_at FROM ${this.t.project_messages} ` +
          `WHERE ${where} ORDER BY id ASC LIMIT ?`,
        params,
      );
      if (rows.length === 0) break;
      for (const r of rows) {
        out.push(this.mapProjectRow(r));
        afterId = asInt(r.id);
      }
      if (rows.length < pageSize) break;
    }
    out.sort((a, b) =>
      a.send_index !== b.send_index ? a.send_index - b.send_index : (a.id ?? 0) - (b.id ?? 0),
    );
    return out;
  }

  /**
   * Persist a `kind='repaired'` projection via same-tx `DELETE + INSERT` (Design 288 §6.3.1),
   * fenced by `ownerEpoch` when provided (`SessionLeaseLost` on mismatch) and invalidating
   * `sessions.fold_stats_json`.
   */
  async upsertRepairedProjection(
    sessionId: string,
    options: {
      sendIndex: number;
      renderedText: string;
      content: Record<string, unknown>;
      sourceSeqLo?: number | null;
      sourceSeqHi?: number | null;
      projectorVersion?: number;
      ownerEpoch?: number | null;
    },
  ): Promise<void> {
    const si = Math.trunc(options.sendIndex);
    const projectorVersion = options.projectorVersion ?? 2;
    const tokEst = options.renderedText ? Math.max(1, Math.floor(options.renderedText.length / 4)) : 0;
    const now = nowSql(this.db.dialect);

    await this.db.transaction(async (tx) => {
      const srow = await lockSessionRow(tx, this.t.sessions, sessionId);
      if (options.ownerEpoch != null) {
        if (
          !srow ||
          String(srow.execution_state) !== "running" ||
          asInt(srow.owner_epoch) !== Math.trunc(options.ownerEpoch)
        ) {
          throw new SessionLeaseLost(sessionId);
        }
      }
      if (srow) {
        await tx.execute(
          `UPDATE ${this.t.sessions} SET fold_stats_json=?,updated_at=${now} WHERE session_id=?`,
          [canonicalJson(invalidFoldStats()), sessionId],
        );
      }
      await tx.execute(
        `DELETE FROM ${this.t.project_messages} WHERE session_id=? AND send_index=? AND kind='repaired'`,
        [sessionId, si],
      );
      await tx.execute(
        `INSERT INTO ${this.t.project_messages} (` +
          "session_id,send_index,kind,content_json,rendered_text,source_seq_lo,source_seq_hi," +
          "completed_through_send_index,compact_from_send,compact_to_send,projector_version," +
          `token_estimate,created_at) VALUES (?,?,'repaired',?,?,?,?,?,NULL,NULL,?,?,${now})`,
        [
          sessionId,
          si,
          safeCanonicalJson(options.content),
          stripNulString(options.renderedText) ?? "",
          options.sourceSeqLo ?? null,
          options.sourceSeqHi ?? null,
          si,
          projectorVersion,
          tokEst,
        ],
      );
    });
  }

  /**
   * Persist a `kind='compact'` projection via same-tx `DELETE + INSERT`,
   * fenced by `ownerEpoch` when provided (`SessionLeaseLost` on mismatch) and
   * atomically updating (or invalidating) `sessions.fold_stats_json`.
   */
  async upsertCompactProjection(
    sessionId: string,
    options: {
      sendIndex: number;
      content: Record<string, unknown>;
      renderedText?: string | null;
      sourceSeqLo?: number | null;
      sourceSeqHi?: number | null;
      compactFromSend: number;
      compactToSend: number;
      projectorVersion?: number;
      tokenEstimate?: number | null;
      ownerEpoch?: number | null;
      foldStatsJson?: string | null;
    },
  ): Promise<void> {
    const si = Math.trunc(options.sendIndex);
    const compactFrom = Math.trunc(options.compactFromSend);
    const compactTo = Math.trunc(options.compactToSend);
    const projectorVersion = options.projectorVersion ?? 2;
    const summaryFallback =
      options.renderedText ?? (typeof options.content.summary === "string" ? options.content.summary : "");
    const tokEst =
      options.tokenEstimate != null
        ? Math.max(0, Math.trunc(options.tokenEstimate))
        : summaryFallback
          ? Math.max(1, Math.floor(summaryFallback.length / 4))
          : 0;
    const now = nowSql(this.db.dialect);

    await this.db.transaction(async (tx) => {
      const srow = await lockSessionRow(tx, this.t.sessions, sessionId);
      if (options.ownerEpoch != null) {
        if (
          !srow ||
          String(srow.execution_state) !== "running" ||
          asInt(srow.owner_epoch) !== Math.trunc(options.ownerEpoch)
        ) {
          throw new SessionLeaseLost(sessionId);
        }
      }
      await tx.execute(
        `DELETE FROM ${this.t.project_messages} WHERE session_id=? AND kind='compact' AND send_index<=?`,
        [sessionId, Math.max(si, compactTo)],
      );
      await tx.execute(
        `INSERT INTO ${this.t.project_messages} (` +
          "session_id,send_index,kind,content_json,rendered_text,source_seq_lo,source_seq_hi," +
          "compact_from_send,compact_to_send,completed_through_send_index,projector_version," +
          `token_estimate,created_at) VALUES (?,?,'compact',?,?,?,?,?,?,?,?,?,${now})`,
        [
          sessionId,
          si,
          safeCanonicalJson(options.content),
          stripNulString(options.renderedText),
          options.sourceSeqLo ?? null,
          options.sourceSeqHi ?? null,
          compactFrom,
          compactTo,
          compactTo,
          projectorVersion,
          tokEst,
        ],
      );
      if (srow) {
        const nextStats = options.foldStatsJson ?? canonicalJson(invalidFoldStats());
        await tx.execute(
          `UPDATE ${this.t.sessions} SET fold_stats_json=?,updated_at=${now} WHERE session_id=?`,
          [nextStats, sessionId],
        );
      }
    });
  }

  async listAllMessages(sessionId: string, reader: SqlExecutor = this.db): Promise<StoredMessage[]> {
    const rows = await reader.fetchall(
      `SELECT id,session_id,seq,role,name,content,tool_calls_json,tool_call_id,round_index,state,meta_json,send_index,created_at ` +
        `FROM ${this.t.messages} WHERE session_id=? AND state='active' ORDER BY seq ASC`,
      [sessionId],
    );
    return rows.map((r) => ({
      id: asInt(r.id),
      session_id: String(r.session_id),
      seq: asInt(r.seq),
      role: String(r.role),
      name: r.name == null ? null : String(r.name),
      content: r.content == null ? null : String(r.content),
      tool_calls: r.tool_calls_json
        ? (JSON.parse(String(r.tool_calls_json)) as Record<string, unknown>[])
        : null,
      tool_call_id: r.tool_call_id == null ? null : String(r.tool_call_id),
      round_index: asNullableInt(r.round_index),
      state: String(r.state),
      meta: r.meta_json ? (JSON.parse(String(r.meta_json)) as Record<string, unknown>) : {},
      send_index: asNullableInt(r.send_index),
      created_at: asInt(r.created_at),
    }));
  }

  async listChildren(
    parentSessionId: string,
    options: {
      limit?: number;
      lifecycle?: "open" | "not_closed" | "all";
      order?: "asc" | "desc";
    } = {},
    reader: SqlExecutor = this.db,
  ): Promise<Row[]> {
    const limit = Math.max(1, Math.min(options.limit ?? 100, 1000));
    const lifecycleFilter =
      options.lifecycle === "open"
        ? " AND lifecycle='open'"
        : options.lifecycle === "not_closed"
          ? " AND lifecycle<>'closed'"
          : "";
    const orderSql =
      options.order === "desc"
        ? "ORDER BY created_at DESC, session_id DESC"
        : "ORDER BY created_at ASC, session_id ASC";
    return reader.fetchall(
      `SELECT session_id,parent_session_id,root_session_id,depth,session_kind,lifecycle,` +
        "execution_state,send_index,pending_count,wake_pending_count,cancel_propagation," +
        `descriptor_json,result_route_json,created_at,updated_at FROM ${this.t.sessions} ` +
        `WHERE parent_session_id=?${lifecycleFilter} ${orderSql} LIMIT ?`,
      [parentSessionId, limit],
    );
  }

  /**
   * Index-friendly direct child `workflow_driver` listing (`ORDER BY created_at DESC LIMIT ?`,
   * Design 299 / Spec 09 §2.6) avoiding 200-row historical blindness.
   */
  async listWorkflowDrivers(
    parentSessionId: string,
    options: { activeOnly?: boolean; limit?: number } = {},
    reader: SqlExecutor = this.db,
  ): Promise<Row[]> {
    const limit = Math.max(1, Math.min(options.limit ?? 30, 200));
    const activeSql = options.activeOnly
      ? " AND lifecycle='open' AND execution_state IN ('queued','running')"
      : "";
    return reader.fetchall(
      `SELECT session_id,parent_session_id,root_session_id,depth,session_kind,lifecycle,` +
        "execution_state,send_index,pending_count,wake_pending_count,cancel_propagation," +
        "start_input_message_id,tenant_id,principal_id," +
        `descriptor_json,result_route_json,created_at,updated_at FROM ${this.t.sessions} ` +
        `WHERE parent_session_id=? AND session_kind='workflow_driver'${activeSql} ` +
        "ORDER BY created_at DESC, session_id DESC LIMIT ?",
      [parentSessionId, limit],
    );
  }

  /** Direct lookup of a parent's child `workflow_driver` by `run_id` (`start_input_message_id`). */
  async getWorkflowDriverByRunId(
    parentSessionId: string,
    runId: string,
    reader: SqlExecutor = this.db,
  ): Promise<Row | null> {
    return reader.fetchone(
      `SELECT session_id,parent_session_id,root_session_id,depth,session_kind,lifecycle,` +
        "execution_state,send_index,pending_count,wake_pending_count,cancel_propagation," +
        "start_input_message_id,tenant_id,principal_id," +
        `descriptor_json,result_route_json,created_at,updated_at FROM ${this.t.sessions} ` +
        "WHERE parent_session_id=? AND session_kind='workflow_driver' AND start_input_message_id=?",
      [parentSessionId, runId],
    );
  }

  private mapStoredMessage(r: Row): StoredMessage {
    return {
      id: asInt(r.id),
      session_id: String(r.session_id),
      seq: asInt(r.seq),
      role: String(r.role),
      name: r.name == null ? null : String(r.name),
      content: r.content == null ? null : String(r.content),
      tool_calls: r.tool_calls_json
        ? (JSON.parse(String(r.tool_calls_json)) as Record<string, unknown>[])
        : null,
      tool_call_id: r.tool_call_id == null ? null : String(r.tool_call_id),
      round_index: asNullableInt(r.round_index),
      state: String(r.state),
      meta: r.meta_json ? (JSON.parse(String(r.meta_json)) as Record<string, unknown>) : {},
      send_index: asNullableInt(r.send_index),
      created_at: asInt(r.created_at),
    };
  }

  async getMessage(
    sessionId: string,
    seq: number,
    reader: SqlExecutor = this.db,
  ): Promise<StoredMessage | null> {
    const row = await reader.fetchone(
      `SELECT id,session_id,seq,role,name,content,tool_calls_json,tool_call_id,round_index,state,meta_json,send_index,created_at ` +
        `FROM ${this.t.messages} WHERE session_id=? AND seq=?`,
      [sessionId, Math.trunc(seq)],
    );
    return row ? this.mapStoredMessage(row) : null;
  }

  /** Load all messages for `sessionId` regardless of `state` (`active`, `compacted_out`, etc.). */
  async loadAllMessages(sessionId: string, reader: SqlExecutor = this.db): Promise<StoredMessage[]> {
    const rows = await reader.fetchall(
      `SELECT id,session_id,seq,role,name,content,tool_calls_json,tool_call_id,round_index,state,meta_json,send_index,created_at ` +
        `FROM ${this.t.messages} WHERE session_id=? ORDER BY seq ASC`,
      [sessionId],
    );
    return rows.map((r) => this.mapStoredMessage(r));
  }

  async getAssistantToolCalls(
    sessionId: string,
    assistantSeq: number,
    options: { sendIndex?: number | null } = {},
    reader: SqlExecutor = this.db,
  ): Promise<Record<string, unknown>[] | null> {
    const where = ["session_id=?", "seq=?", "role='assistant'"];
    const params: (string | number)[] = [sessionId, Math.trunc(assistantSeq)];
    if (options.sendIndex != null) {
      where.push("send_index=?");
      params.push(Math.trunc(options.sendIndex));
    }
    const row = await reader.fetchone(
      `SELECT tool_calls_json FROM ${this.t.messages} WHERE ${where.join(" AND ")}`,
      params,
    );
    if (!row || row.tool_calls_json == null) return null;
    try {
      const parsed = JSON.parse(String(row.tool_calls_json));
      return Array.isArray(parsed) ? (parsed as Record<string, unknown>[]) : null;
    } catch {
      return null;
    }
  }

  async historyBounds(
    sessionId: string,
    options: { sendIndex?: number | null } = {},
    reader: SqlExecutor = this.db,
  ): Promise<[number, number] | null> {
    const where = ["session_id=?"];
    const params: (string | number)[] = [sessionId];
    if (options.sendIndex != null) {
      where.push("send_index=?");
      params.push(Math.trunc(options.sendIndex));
    }
    const row = await reader.fetchone(
      `SELECT MIN(seq) AS lo, MAX(seq) AS hi FROM ${this.t.messages} WHERE ${where.join(" AND ")}`,
      params,
    );
    if (!row || row.lo == null || row.hi == null) return null;
    return [asInt(row.lo), asInt(row.hi)];
  }

  async historyRecords(
    sessionId: string,
    options: {
      source?: "messages" | "projection";
      sendIndex?: number | null;
      ids?: readonly number[] | null;
      /** When true and `ids` has length 2, treats `ids` as inclusive `[lo, hi]` coordinate range (`seq` or `id`). */
      idsRange?: boolean;
      id?: number | null;
      seq?: number | null;
      afterCoordinate?: number | null;
      limit?: number;
      latest?: boolean;
    } = {},
    reader: SqlExecutor = this.db,
  ): Promise<Row[]> {
    const source = options.source ?? "messages";
    const table = source === "projection" ? this.t.project_messages : this.t.messages;
    const coord = source === "projection" ? "id" : "seq";
    const limit = Math.max(1, Math.min(options.limit ?? 20, 500));
    const where: string[] = ["session_id=?"];
    const params: (string | number)[] = [sessionId];
    if (options.sendIndex != null) {
      where.push("send_index=?");
      params.push(Math.trunc(options.sendIndex));
    }
    if (options.id != null) {
      where.push("id=?");
      params.push(Math.trunc(options.id));
    }
    if (options.seq != null && source === "messages") {
      where.push("seq=?");
      params.push(Math.trunc(options.seq));
    }
    if (options.ids && options.ids.length > 0) {
      if (options.ids.length === 2 && options.idsRange) {
        where.push(`${coord}>=? AND ${coord}<=?`);
        params.push(Math.trunc(options.ids[0]!), Math.trunc(options.ids[1]!));
      } else {
        const ph = options.ids.map(() => "?").join(",");
        where.push(`id IN (${ph})`);
        for (const item of options.ids) {
          params.push(Math.trunc(item));
        }
      }
    }
    if (options.afterCoordinate != null) {
      where.push(`${coord}>?`);
      params.push(Math.trunc(options.afterCoordinate));
    }
    if (options.latest) {
      const rows = await reader.fetchall(
        `SELECT * FROM ${table} WHERE ${where.join(" AND ")} ORDER BY ${coord} DESC LIMIT ?`,
        [...params, limit],
      );
      return rows.reverse();
    }
    return reader.fetchall(
      `SELECT * FROM ${table} WHERE ${where.join(" AND ")} ORDER BY ${coord} ASC LIMIT ?`,
      [...params, limit],
    );
  }

  // ── Durable Timers (session_runtime_state: timer_seq, timer:<id>) ────────

  async createTimer(
    sessionId: string,
    dueAtMs: number,
    options: {
      note?: string;
      intervalS?: number | null;
      maxPerSession?: number;
      afterDelivery?: boolean;
      operationId?: string | null;
      sendIndex?: number | null;
      ownerEpoch?: number | null;
    } = {},
  ): Promise<TimerRow> {
    const maxPerSession = options.maxPerSession ?? 10;
    const afterDelivery = options.afterDelivery === true;
    const operationId = options.operationId?.trim() ? options.operationId.trim() : null;
    const intervalS = options.intervalS != null ? Math.trunc(options.intervalS) : null;
    const prefixCond = stateKeyPrefixSql(this.db.dialect, "timer:");
    const now = nowSql(this.db.dialect);

    return this.db.transaction(async (tx) => {
      const srow = await lockSessionRow(tx, this.t.sessions, sessionId);
      if (!srow) {
        throw new RuntimeRequestError("not_found", "session not found");
      }
      this.assertOwnerEpochRow(sessionId, srow, options.ownerEpoch);
      if (String(srow.lifecycle) !== "open") {
        throw new RuntimeRequestError("session_closed", "session is not open");
      }
      let descConfig: Record<string, unknown> = {};
      try {
        const parsed = JSON.parse(String(srow.descriptor_json)) as Record<string, unknown>;
        if (parsed.config && typeof parsed.config === "object" && !Array.isArray(parsed.config)) {
          descConfig = parsed.config as Record<string, unknown>;
        }
      } catch {
        descConfig = {};
      }
      if (String(srow.session_kind) !== "agent" || "workflow_node" in descConfig) {
        throw new RuntimeRequestError("forbidden", "timers are only allowed on non-workflow agent sessions");
      }

      const existingRows = await tx.fetchall(
        `SELECT state_key,value_json FROM ${this.t.session_runtime_state} ` +
          `WHERE session_id=? AND ${prefixCond}`,
        [sessionId],
      );
      let maxExistingId = 0;
      let liveCount = 0;
      for (const r of existingRows) {
        const parsed = parseTimerRow(r.value_json);
        if (parsed.timer_id > maxExistingId) maxExistingId = parsed.timer_id;
        if (operationId !== null && parsed.operation_id === operationId) {
          return parsed;
        }
        if (parsed.status === "armed" || parsed.status === "firing") {
          liveCount += 1;
        }
      }
      if (liveCount >= maxPerSession) {
        throw new RuntimeRequestError(
          "timer_limit_reached",
          `session already has ${liveCount} active timers (max ${maxPerSession})`,
        );
      }

      const seqObj = await this.getRuntimeState<{ last_timer_id?: number }>(sessionId, "timer_seq", tx);
      const lastSeqId =
        seqObj && typeof seqObj.last_timer_id === "number" ? Math.trunc(seqObj.last_timer_id) : 0;
      const timerId = Math.max(lastSeqId, maxExistingId) + 1;
      await this.putRuntimeState(sessionId, "timer_seq", { last_timer_id: timerId }, tx);

      const nowMs = Date.now();
      const timer: TimerRow = {
        session_id: sessionId,
        timer_id: timerId,
        due_at: Math.trunc(dueAtMs),
        note: stripNulString(options.note) ?? "",
        status: "armed",
        interval_s: intervalS,
        fire_count: 0,
        last_fired_at: null,
        created_at: nowMs,
        updated_at: nowMs,
        after_delivery: afterDelivery,
      };
      if (afterDelivery) {
        timer.armed_send_index =
          options.sendIndex != null ? Math.trunc(options.sendIndex) : asInt(srow.send_index);
      }
      if (operationId !== null) {
        timer.operation_id = operationId;
      }
      await this.putRuntimeState(sessionId, `timer:${timerId}`, serializeTimerRow(timer), tx);

      // Lazily tag non-root child agent session's result_route_json so final() knows about timers.
      // Always set has_timers=true (even for after_delivery timers, so failed/cancelled children
      // cancel them); only tag timer_armed_send_index for in-task periodic timers using srow.send_index.
      if (srow.parent_session_id != null && srow.result_route_json != null) {
        try {
          const route = JSON.parse(String(srow.result_route_json)) as Record<string, unknown>;
          if (route && typeof route === "object" && !Array.isArray(route)) {
            let changed = false;
            if (!route.has_async_waits) {
              route.has_async_waits = true;
              changed = true;
            }
            if (!route.has_timers) {
              route.has_timers = true;
              changed = true;
            }
            if (intervalS !== null && !afterDelivery) {
              const tsi = asInt(srow.send_index);
              if (route.timer_armed_send_index !== tsi) {
                route.timer_armed_send_index = tsi;
                changed = true;
              }
            }
            if (changed) {
              await tx.execute(
                `UPDATE ${this.t.sessions} SET result_route_json=?,updated_at=${now} WHERE session_id=?`,
                [canonicalJson(route), sessionId],
              );
            }
          }
        } catch {
          // Ignore malformed route JSON
        }
      }

      return timer;
    });
  }

  async getTimer(
    sessionId: string,
    timerId: number,
    reader: SqlExecutor = this.db,
  ): Promise<TimerRow | null> {
    const raw = await this.getRuntimeState<Record<string, unknown>>(
      sessionId,
      `timer:${Math.trunc(timerId)}`,
      reader,
    );
    return raw ? parseTimerRow(raw) : null;
  }

  async listTimers(
    sessionId: string,
    options: { statuses?: readonly TimerStatus[] | null } = {},
    reader: SqlExecutor = this.db,
  ): Promise<TimerRow[]> {
    const prefixCond = stateKeyPrefixSql(reader.dialect, "timer:");
    const rows = await reader.fetchall(
      `SELECT value_json FROM ${this.t.session_runtime_state} WHERE session_id=? AND ${prefixCond}`,
      [sessionId],
    );
    const allowed = options.statuses ? new Set<string>(options.statuses) : null;
    const out: TimerRow[] = [];
    for (const r of rows) {
      const parsed = parseTimerRow(r.value_json);
      if (allowed && !allowed.has(parsed.status)) continue;
      out.push(parsed);
    }
    out.sort((a, b) => (a.due_at !== b.due_at ? a.due_at - b.due_at : a.timer_id - b.timer_id));
    return out;
  }

  async dueTimers(
    options: { nowMs?: number; limit?: number } = {},
    reader: SqlExecutor = this.db,
  ): Promise<TimerRow[]> {
    const nowMs = Math.trunc(options.nowMs ?? Date.now());
    const limit = Math.max(1, Math.min(options.limit ?? 50, 1000));
    const prefixCond = stateKeyPrefixSql(reader.dialect, "timer:", "r.state_key");
    const statusSql = guardedJsonTextFieldSql(reader.dialect, prefixCond, "status", "r.value_json");
    const dueSql = guardedJsonIntFieldSql(reader.dialect, prefixCond, "due_at", "r.value_json");
    const rows = await reader.fetchall(
      `SELECT r.value_json FROM ${this.t.session_runtime_state} r ` +
        `JOIN ${this.t.sessions} s ON s.session_id = r.session_id ` +
        `WHERE s.lifecycle='open' AND s.session_kind='agent' ` +
        `AND ${prefixCond} AND ${statusSql}='armed' AND ${dueSql}<=? ` +
        `ORDER BY ${dueSql} ASC LIMIT ?`,
      [nowMs, limit],
    );
    return rows.map((r) => parseTimerRow(r.value_json));
  }

  async cancelTimer(
    sessionId: string,
    timerId: number,
    options?: { ownerEpoch?: number | null },
  ): Promise<boolean> {
    const key = `timer:${Math.trunc(timerId)}`;
    const lockSuffix = this.db.dialect === "sqlite" ? "" : " FOR UPDATE";
    return this.db.transaction(async (tx) => {
      if (options?.ownerEpoch != null) {
        const srow = await lockSessionRow(tx, this.t.sessions, sessionId);
        this.assertOwnerEpochRow(sessionId, srow, options.ownerEpoch);
      }
      const row = await tx.fetchone(
        `SELECT value_json FROM ${this.t.session_runtime_state} WHERE session_id=? AND state_key=?${lockSuffix}`,
        [sessionId, key],
      );
      if (!row || row.value_json == null) return false;
      const timer = parseTimerRow(row.value_json);
      const cancellable =
        timer.status === "armed" || (timer.status === "firing" && timer.interval_s !== null);
      if (!cancellable) return false;
      const next: TimerRow = {
        ...timer,
        status: "cancelled",
        updated_at: Date.now(),
      };
      await this.putRuntimeState(sessionId, key, serializeTimerRow(next), tx);
      return true;
    });
  }

  async transitionTimer(
    sessionId: string,
    timerId: number,
    options: {
      fromStatus: TimerStatus;
      toStatus: TimerStatus;
      expectedDueAt?: number;
      expectedFireCount?: number;
      dueAt?: number;
    },
  ): Promise<boolean> {
    const key = `timer:${Math.trunc(timerId)}`;
    const lockSuffix = this.db.dialect === "sqlite" ? "" : " FOR UPDATE";
    return this.db.transaction(async (tx) => {
      const row = await tx.fetchone(
        `SELECT value_json FROM ${this.t.session_runtime_state} WHERE session_id=? AND state_key=?${lockSuffix}`,
        [sessionId, key],
      );
      if (!row || row.value_json == null) return false;
      const timer = parseTimerRow(row.value_json);
      if (timer.status !== options.fromStatus) return false;
      if (options.expectedDueAt !== undefined && timer.due_at !== Math.trunc(options.expectedDueAt)) {
        return false;
      }
      if (
        options.expectedFireCount !== undefined &&
        timer.fire_count !== Math.trunc(options.expectedFireCount)
      ) {
        return false;
      }
      const next: TimerRow = {
        ...timer,
        status: options.toStatus,
        due_at: options.dueAt !== undefined ? Math.trunc(options.dueAt) : timer.due_at,
        updated_at: Date.now(),
      };
      await this.putRuntimeState(sessionId, key, serializeTimerRow(next), tx);
      return true;
    });
  }

  async finishFiringTimer(
    sessionId: string,
    timerId: number,
    options: { firedAtMs?: number; unknown?: boolean } = {},
  ): Promise<TimerRow | null> {
    const key = `timer:${Math.trunc(timerId)}`;
    const lockSuffix = this.db.dialect === "sqlite" ? "" : " FOR UPDATE";
    return this.db.transaction(async (tx) => {
      const row = await tx.fetchone(
        `SELECT value_json FROM ${this.t.session_runtime_state} WHERE session_id=? AND state_key=?${lockSuffix}`,
        [sessionId, key],
      );
      if (!row || row.value_json == null) return null;
      const timer = parseTimerRow(row.value_json);
      if (timer.status !== "firing") return null;
      const firedAt = Math.trunc(options.firedAtMs ?? Date.now());
      const nextFireCount = timer.fire_count + 1;
      let nextStatus: TimerStatus = options.unknown ? "unknown" : "fired";
      let nextDueAt = timer.due_at;
      if (timer.interval_s != null && timer.interval_s > 0) {
        const stepMs = timer.interval_s * 1000;
        const steps = firedAt >= timer.due_at ? Math.floor((firedAt - timer.due_at) / stepMs) + 1 : 1;
        nextDueAt = timer.due_at + steps * stepMs;
        nextStatus = "armed";
      }
      const next: TimerRow = {
        ...timer,
        status: nextStatus,
        due_at: nextDueAt,
        fire_count: nextFireCount,
        // Preserve prior last_fired_at when outcome is unknown (mirrors Python store.py:2241)
        last_fired_at: options.unknown ? timer.last_fired_at : firedAt,
        updated_at: firedAt,
      };
      await this.putRuntimeState(sessionId, key, serializeTimerRow(next), tx);
      return next;
    });
  }

  async recoverStaleFiringTimers(
    options: { olderThanMs?: number; limit?: number; nowMs?: number } = {},
  ): Promise<number> {
    const nowMs = Math.trunc(options.nowMs ?? Date.now());
    const cutoff = nowMs - Math.max(0, Math.trunc(options.olderThanMs ?? 120_000));
    const limit = Math.max(1, Math.min(options.limit ?? 50, 1000));
    const prefixCond = stateKeyPrefixSql(this.db.dialect, "timer:", "r.state_key");
    const statusSql = guardedJsonTextFieldSql(this.db.dialect, prefixCond, "status", "r.value_json");
    const lockSuffix = this.db.dialect === "sqlite" ? "" : " FOR UPDATE";

    const rows = await this.db.fetchall(
      `SELECT r.session_id, r.state_key, r.value_json FROM ${this.t.session_runtime_state} r ` +
        `JOIN ${this.t.sessions} s ON s.session_id = r.session_id ` +
        `WHERE s.lifecycle='open' AND ${prefixCond} AND ${statusSql}='firing' AND r.updated_at<=? ` +
        `ORDER BY r.updated_at ASC LIMIT ?`,
      [cutoff, limit],
    );
    let recovered = 0;
    for (const r of rows) {
      const sid = String(r.session_id);
      const stateKey = String(r.state_key);
      const snap = parseTimerRow(r.value_json);
      const updated = await this.db.transaction(async (tx) => {
        const curRow = await tx.fetchone(
          `SELECT value_json FROM ${this.t.session_runtime_state} WHERE session_id=? AND state_key=?${lockSuffix}`,
          [sid, stateKey],
        );
        if (!curRow || curRow.value_json == null) return false;
        const cur = parseTimerRow(curRow.value_json);
        if (cur.status !== "firing" || cur.fire_count !== snap.fire_count) return false;
        // Mirrors Python store.py:2248-2263: never replay uncertain one-shot deliveries;
        // cancel one-shot timers and advance periodic timers to the next interval.
        const next: TimerRow =
          cur.interval_s != null && cur.interval_s > 0
            ? {
                ...cur,
                status: "armed",
                due_at: nowMs + cur.interval_s * 1000,
                fire_count: cur.fire_count + 1,
                updated_at: nowMs,
              }
            : {
                ...cur,
                status: "cancelled",
                fire_count: cur.fire_count + 1,
                updated_at: nowMs,
              };
        await this.putRuntimeState(sid, stateKey, serializeTimerRow(next), tx);
        return true;
      });
      if (updated) recovered += 1;
    }
    return recovered;
  }

  async pruneTimers(
    sessionId: string | null = null,
    options: { olderThanMs?: number; limit?: number; nowMs?: number } = {},
  ): Promise<number> {
    const nowMs = Math.trunc(options.nowMs ?? Date.now());
    const cutoff = nowMs - Math.max(0, Math.trunc(options.olderThanMs ?? 86_400_000));
    const limit = Math.max(1, Math.min(options.limit ?? 100, 1000));
    const prefixCond = stateKeyPrefixSql(this.db.dialect, "timer:");
    const statusSql = guardedJsonTextFieldSql(this.db.dialect, prefixCond, "status");

    const where = [prefixCond, `${statusSql} IN ('fired','cancelled','unknown')`, "updated_at<=?"];
    const params: (string | number)[] = [cutoff];
    if (sessionId != null) {
      where.unshift("session_id=?");
      params.unshift(sessionId);
    }
    const candidates = await this.db.fetchall(
      `SELECT session_id, state_key FROM ${this.t.session_runtime_state} ` +
        `WHERE ${where.join(" AND ")} LIMIT ?`,
      [...params, limit],
    );
    if (candidates.length === 0) return 0;
    const tuples = candidates.map(() => "(?,?)").join(",");
    const vals: (string | number)[] = [];
    for (const r of candidates) {
      vals.push(String(r.session_id), String(r.state_key));
    }
    return this.db.execute(
      `DELETE FROM ${this.t.session_runtime_state} ` +
        `WHERE (session_id,state_key) IN (${tuples}) AND ${statusSql} IN ('fired','cancelled','unknown') AND updated_at<=?`,
      [...vals, cutoff],
    );
  }

  /**
   * Check whether `sessionId` currently has any armed/firing `after_delivery: true` timer.
   */
  async hasArmedAfterDeliveryTimersTx(tx: Transaction, sessionId: string): Promise<boolean> {
    const prefixCond = stateKeyPrefixSql(tx.dialect, "timer:");
    const statusSql = guardedJsonTextFieldSql(tx.dialect, prefixCond, "status");
    const rows = await tx.fetchall(
      `SELECT value_json FROM ${this.t.session_runtime_state} ` +
        `WHERE session_id=? AND ${prefixCond} AND ${statusSql} IN ('armed','firing')`,
      [sessionId],
    );
    for (const r of rows) {
      const timer = parseTimerRow(r.value_json);
      if (timer.after_delivery) return true;
    }
    return false;
  }

  /**
   * Pure MVCC primary-key prefix check for any in-task armed/firing timer on `sessionId`.
   * Mirrors Python `SessionStore.has_active_timers_tx`.
   */
  async hasActiveTimersTx(
    tx: Transaction,
    sessionId: string,
    options: { includePeriodic?: boolean } = {},
  ): Promise<boolean> {
    const includePeriodic = options.includePeriodic ?? true;
    const prefixCond = stateKeyPrefixSql(tx.dialect, "timer:");
    const statusSql = guardedJsonTextFieldSql(tx.dialect, prefixCond, "status");
    const rows = await tx.fetchall(
      `SELECT value_json FROM ${this.t.session_runtime_state} ` +
        `WHERE session_id=? AND ${prefixCond} AND ${statusSql} IN ('armed','firing')`,
      [sessionId],
    );
    for (const r of rows) {
      const timer = parseTimerRow(r.value_json);
      if (timer.after_delivery) continue;
      if (includePeriodic || timer.interval_s === null) {
        return true;
      }
    }
    return false;
  }

  /**
   * Cancel armed/firing timers across `sessionIds` inside the caller's transaction.
   * Mirrors Python `SessionStore.cancel_session_timers_tx`.
   */
  async cancelSessionTimersTx(
    tx: Transaction,
    sessionIds: readonly string[],
    options: { keepAfterDelivery?: boolean } = {},
  ): Promise<number> {
    const sids = [...new Set(sessionIds.filter((s) => typeof s === "string" && s.length > 0))];
    if (sids.length === 0) return 0;
    const keepAfterDelivery = options.keepAfterDelivery === true;
    const ph = sids.map(() => "?").join(",");
    const prefixCond = stateKeyPrefixSql(tx.dialect, "timer:");
    const statusSql = guardedJsonTextFieldSql(tx.dialect, prefixCond, "status");
    const rows = await tx.fetchall(
      `SELECT session_id, state_key, value_json FROM ${this.t.session_runtime_state} ` +
        `WHERE session_id IN (${ph}) AND ${prefixCond} AND ${statusSql} IN ('armed','firing')`,
      sids,
    );
    if (rows.length === 0) return 0;
    const nowMs = Date.now();
    let cancelled = 0;
    for (const r of rows) {
      const timer = parseTimerRow(r.value_json);
      if (keepAfterDelivery && timer.after_delivery) continue;
      const next: TimerRow = {
        ...timer,
        status: "cancelled",
        updated_at: nowMs,
      };
      await this.putRuntimeState(String(r.session_id), String(r.state_key), serializeTimerRow(next), tx);
      cancelled += 1;
    }
    return cancelled;
  }

  // ── Durable Notes (session_runtime_state: note:<id>) ─────────────────────

  async addNote(
    sessionId: string,
    content: string,
    options: {
      pinned?: boolean;
      key?: string | null;
      expiresAt?: number | null;
      ownerEpoch?: number | null;
    } = {},
  ): Promise<NoteRow> {
    const pinned = Boolean(options.pinned);
    const normKey = normalizeNoteKey(options.key);
    const expiresAt = options.expiresAt == null ? null : Math.trunc(options.expiresAt);
    const prefixCond = stateKeyPrefixSql(this.db.dialect, "note:");

    return this.db.transaction(async (tx) => {
      const srow = await lockSessionRow(tx, this.t.sessions, sessionId);
      if (!srow) {
        throw new RuntimeRequestError("not_found", "session not found");
      }
      this.assertOwnerEpochRow(sessionId, srow, options.ownerEpoch);
      const nowMs = Date.now();
      const rows = await tx.fetchall(
        `SELECT state_key, value_json FROM ${this.t.session_runtime_state} ` +
          `WHERE session_id=? AND ${prefixCond}`,
        [sessionId],
      );
      let maxId = 0;
      let existingKeyed: NoteRow | null = null;
      for (const r of rows) {
        const parsed = parseNoteRow(r.value_json);
        if (parsed.note_id > maxId) maxId = parsed.note_id;
        if (parsed.expires_at !== null && parsed.expires_at <= nowMs) {
          await this.deleteRuntimeState(sessionId, String(r.state_key), tx);
          continue;
        }
        if (normKey !== null && parsed.key === normKey) {
          existingKeyed = parsed;
        }
      }

      if (existingKeyed !== null) {
        const updated: NoteRow = {
          ...existingKeyed,
          content,
          pinned,
          expires_at: expiresAt,
          updated_at: nowMs,
        };
        await this.putRuntimeState(sessionId, `note:${updated.note_id}`, serializeNoteRow(updated), tx);
        return updated;
      }

      const noteId = maxId + 1;
      const note: NoteRow = {
        session_id: sessionId,
        note_id: noteId,
        content,
        pinned,
        created_at: nowMs,
        updated_at: nowMs,
        key: normKey,
        expires_at: expiresAt,
      };
      await this.putRuntimeState(sessionId, `note:${noteId}`, serializeNoteRow(note), tx);
      return note;
    });
  }

  async updateNote(
    sessionId: string,
    noteId: number,
    patch: {
      content?: string | null;
      pinned?: boolean | null;
      key?: string | null;
      /** Pass `null` to clear expiry; omit / `undefined` to preserve existing expiry. */
      expiresAt?: number | null | undefined;
      ownerEpoch?: number | null;
    },
  ): Promise<boolean> {
    const targetId = Math.trunc(noteId);
    const stateKey = `note:${targetId}`;
    const hasKeyPatch = patch.key !== undefined;
    const normNewKey = hasKeyPatch ? normalizeNoteKey(patch.key) : undefined;
    const prefixCond = stateKeyPrefixSql(this.db.dialect, "note:");

    return this.db.transaction(async (tx) => {
      const srow = await lockSessionRow(tx, this.t.sessions, sessionId);
      if (!srow) {
        this.assertOwnerEpochRow(sessionId, srow, patch.ownerEpoch);
        return false;
      }
      this.assertOwnerEpochRow(sessionId, srow, patch.ownerEpoch);
      const raw = await this.getRuntimeState<Record<string, unknown>>(sessionId, stateKey, tx);
      if (!raw) return false;
      const current = parseNoteRow(raw);
      const nowMs = Date.now();
      if (current.expires_at !== null && current.expires_at <= nowMs) {
        await this.deleteRuntimeState(sessionId, stateKey, tx);
        return false;
      }
      if (normNewKey) {
        const rows = await tx.fetchall(
          `SELECT state_key, value_json FROM ${this.t.session_runtime_state} ` +
            `WHERE session_id=? AND ${prefixCond}`,
          [sessionId],
        );
        for (const r of rows) {
          const other = parseNoteRow(r.value_json);
          if (other.note_id === targetId) continue;
          if (other.expires_at !== null && other.expires_at <= nowMs) {
            await this.deleteRuntimeState(sessionId, String(r.state_key), tx);
            continue;
          }
          if (other.key === normNewKey) {
            throw new Error(`note key '${normNewKey}' is already used by note #${other.note_id}`);
          }
        }
      }
      const next: NoteRow = {
        ...current,
        content: patch.content !== undefined && patch.content !== null ? patch.content : current.content,
        pinned: patch.pinned !== undefined && patch.pinned !== null ? Boolean(patch.pinned) : current.pinned,
        key: hasKeyPatch ? (normNewKey ?? null) : current.key,
        expires_at:
          patch.expiresAt === undefined
            ? current.expires_at
            : patch.expiresAt === null
              ? null
              : Math.trunc(patch.expiresAt),
        updated_at: nowMs,
      };
      await this.putRuntimeState(sessionId, stateKey, serializeNoteRow(next), tx);
      return true;
    });
  }

  async deleteNote(
    sessionId: string,
    noteId: number,
    options?: { ownerEpoch?: number | null },
  ): Promise<boolean> {
    const deleted = await this.deleteRuntimeState(sessionId, `note:${Math.trunc(noteId)}`, this.db, options);
    return deleted > 0;
  }

  async deleteNoteByKey(
    sessionId: string,
    key: string,
    options?: { ownerEpoch?: number | null },
  ): Promise<NoteRow | null> {
    const normKey = key.trim();
    if (!normKey) return null;
    const prefixCond = stateKeyPrefixSql(this.db.dialect, "note:");
    return this.db.transaction(async (tx) => {
      const srow = await lockSessionRow(tx, this.t.sessions, sessionId);
      if (!srow) {
        this.assertOwnerEpochRow(sessionId, srow, options?.ownerEpoch);
        return null;
      }
      this.assertOwnerEpochRow(sessionId, srow, options?.ownerEpoch);
      const nowMs = Date.now();
      const rows = await tx.fetchall(
        `SELECT state_key, value_json FROM ${this.t.session_runtime_state} ` +
          `WHERE session_id=? AND ${prefixCond}`,
        [sessionId],
      );
      for (const r of rows) {
        const parsed = parseNoteRow(r.value_json);
        if (parsed.expires_at !== null && parsed.expires_at <= nowMs) {
          await this.deleteRuntimeState(sessionId, String(r.state_key), tx);
          continue;
        }
        if (parsed.key === normKey) {
          await this.deleteRuntimeState(sessionId, String(r.state_key), tx);
          return parsed;
        }
      }
      return null;
    });
  }

  async listNotes(sessionId: string, options: { nowMs?: number } = {}): Promise<NoteRow[]> {
    const syntheticClock = options.nowMs !== undefined;
    const nowMs = Math.trunc(options.nowMs ?? Date.now());
    const prefixCond = stateKeyPrefixSql(this.db.dialect, "note:");
    const rows = await this.db.fetchall(
      `SELECT state_key, value_json, updated_at FROM ${this.t.session_runtime_state} ` +
        `WHERE session_id=? AND ${prefixCond}`,
      [sessionId],
    );
    const active: NoteRow[] = [];
    const expired: { key: string; updatedAt: number }[] = [];
    for (const r of rows) {
      const parsed = parseNoteRow(r.value_json);
      if (parsed.expires_at !== null && parsed.expires_at <= nowMs) {
        expired.push({ key: String(r.state_key), updatedAt: asInt(r.updated_at) });
      } else {
        active.push(parsed);
      }
    }
    if (!syntheticClock && expired.length > 0) {
      for (const item of expired) {
        await this.db.execute(
          `DELETE FROM ${this.t.session_runtime_state} WHERE session_id=? AND state_key=? AND updated_at<=?`,
          [sessionId, item.key, item.updatedAt],
        );
      }
    }
    active.sort((a, b) => a.note_id - b.note_id);
    return active;
  }

  async countNotes(sessionId: string): Promise<number> {
    const notes = await this.listNotes(sessionId);
    return notes.length;
  }

  async closeIfIdle(
    sessionIds: readonly string[],
    options?: { cascade?: boolean; limit?: number; resourceGuard?: (sids: string[]) => boolean },
  ): Promise<"closed" | "busy" | "cleanup_pending"> {
    return closeIfIdle(this, sessionIds, options);
  }

  async deleteSessions(
    sessionId: string | readonly string[],
    options?: { cascade?: boolean; limit?: number; resourceGuard?: (sids: string[]) => boolean },
  ): Promise<string[]> {
    return deleteSessions(this, sessionId, options);
  }

  async purgeExpired(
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
    return purgeExpired(this, nowMs, options);
  }

  async close(): Promise<void> {
    await this.db.close();
  }
}
