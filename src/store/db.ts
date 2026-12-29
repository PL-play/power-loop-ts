import { FORBIDDEN_TABLES } from "./ddl.js";

export type DialectName = "sqlite" | "postgres" | "mysql";
export type Row = Record<string, unknown>;
export type SqlParam = string | number | bigint | boolean | null | Uint8Array | undefined;

export interface SqlExecutor {
  readonly dialect: DialectName;
  execute(sql: string, params?: readonly SqlParam[]): Promise<number>;
  fetchone(sql: string, params?: readonly SqlParam[]): Promise<Row | null>;
  fetchall(sql: string, params?: readonly SqlParam[]): Promise<Row[]>;
}

export interface Transaction extends SqlExecutor {}

export interface Database extends SqlExecutor {
  transaction<T>(fn: (tx: Transaction) => Promise<T>): Promise<T>;
  close(): Promise<void>;
}

export function nowSql(dialect: DialectName): string {
  if (dialect === "sqlite") {
    return "CAST((julianday('now') - 2440587.5) * 86400000 AS INTEGER)";
  }
  if (dialect === "postgres") {
    return "CAST(EXTRACT(EPOCH FROM clock_timestamp()) * 1000 AS BIGINT)";
  }
  return "FLOOR(UNIX_TIMESTAMP(CURRENT_TIMESTAMP(3)) * 1000)";
}

export function pText(dialect: DialectName): string {
  return dialect === "postgres" ? "CAST(? AS TEXT)" : "?";
}

export function pInt(dialect: DialectName): string {
  return dialect === "postgres" ? "CAST(? AS BIGINT)" : "?";
}

export function upsertSql(
  dialect: DialectName,
  table: string,
  keyCols: readonly string[],
  updateCols: readonly string[],
): string {
  const allCols = [...keyCols, ...updateCols];
  const ph = allCols.map(() => "?").join(",");
  if (dialect === "mysql") {
    const sets = updateCols.map((c) => `${c}=_pl_new.${c}`).join(",");
    return `INSERT INTO ${table} (${allCols.join(",")}) VALUES (${ph}) AS _pl_new ON DUPLICATE KEY UPDATE ${sets}`;
  }
  const sets = updateCols.map((c) => `${c}=excluded.${c}`).join(",");
  return `INSERT INTO ${table} (${allCols.join(",")}) VALUES (${ph}) ON CONFLICT(${keyCols.join(",")}) DO UPDATE SET ${sets}`;
}

export async function lockSessionRow(
  tx: Transaction,
  sessionsTable: string,
  sessionId: string,
): Promise<Row | null> {
  const suffix = tx.dialect === "sqlite" ? "" : " FOR UPDATE";
  return tx.fetchone(`SELECT * FROM ${sessionsTable} WHERE session_id=?${suffix}`, [sessionId]);
}

export function isDuplicateKeyError(err: unknown): boolean {
  if (!err || typeof err !== "object") return false;
  const e = err as { code?: unknown; errno?: unknown; errstr?: unknown; message?: unknown };
  if (e.code === "23505" || e.code === "ER_DUP_ENTRY" || e.errno === 1062) return true;
  if (
    e.code === "ERR_SQLITE_ERROR" ||
    e.code === "SQLITE_CONSTRAINT_UNIQUE" ||
    e.code === "SQLITE_CONSTRAINT_PRIMARYKEY"
  ) {
    const msg = `${String(e.message ?? "")} ${String(e.errstr ?? "")}`;
    return /UNIQUE constraint failed|PRIMARY KEY constraint failed/i.test(msg);
  }
  return /UNIQUE constraint failed|duplicate key value violates unique constraint|Duplicate entry/i.test(
    String(e.message ?? ""),
  );
}

export function isDeadlockError(err: unknown): boolean {
  if (!err || typeof err !== "object") return false;
  const e = err as { code?: unknown; errno?: unknown; message?: unknown };
  if (e.code === "40P01" || e.code === "ER_LOCK_DEADLOCK" || e.errno === 1213) return true;
  return /deadlock detected|Deadlock found when trying to get lock/i.test(String(e.message ?? ""));
}

export function asInt(value: unknown, fallback = 0): number {
  if (value === null || value === undefined) return fallback;
  if (typeof value === "number") return Math.trunc(value);
  if (typeof value === "bigint") return Number(value);
  const n = Number(value);
  return Number.isFinite(n) ? Math.trunc(n) : fallback;
}

export function asNullableInt(value: unknown): number | null {
  if (value === null || value === undefined) return null;
  return asInt(value);
}

export type SqlCategory = "message" | "session_control" | "legacy_job_control" | "billing" | "periodic";

export interface SqlRecord {
  sql: string;
  category: SqlCategory;
}

const LEGACY_TABLE_RES = FORBIDDEN_TABLES.map((t) => new RegExp(`(?<![a-z0-9])${t}(?![a-z0-9])`, "i"));
const LEGACY_COLUMN_RES = [
  "target_job_id",
  "expected_job_generation",
  "delivered_job_id",
  "delivered_job_generation",
  "claim_token",
  "claim_owner_epoch",
].map((c) => new RegExp(`(?<![a-z0-9])${c}(?![a-z0-9])`, "i"));
const MESSAGE_TABLE_RE = /\b(?:[a-z0-9_]*_)?(?:messages|project_messages)\b/i;
const SESSION_TABLE_RE = /\b(?:[a-z0-9_]*_)?(?:sessions|follow_up_queue|session_runtime_state)\b/i;

export function classifySql(sql: string): SqlCategory {
  const norm = sql.trim().toLowerCase();
  for (const re of LEGACY_TABLE_RES) {
    if (re.test(norm)) return "legacy_job_control";
  }
  for (const re of LEGACY_COLUMN_RES) {
    if (re.test(norm)) return "legacy_job_control";
  }
  if (/billing_charges|user_quota_/.test(norm)) return "billing";
  if (/^insert\s+into\s+[a-z0-9_]*session_runtime_state\s*\(/.test(norm)) return "session_control";
  if (norm.startsWith("select last_insert_id()")) return "message";
  if (MESSAGE_TABLE_RE.test(norm)) return "message";
  if (SESSION_TABLE_RE.test(norm)) return "session_control";
  return "session_control";
}

export class SqlCountingDatabase implements Database {
  readonly dialect: DialectName;
  readonly records: SqlRecord[] = [];
  transactionCount = 0;

  constructor(private readonly inner: Database) {
    this.dialect = inner.dialect;
  }

  private record(sql: string): void {
    this.records.push({ sql, category: classifySql(sql) });
  }

  reset(): void {
    this.records.length = 0;
    this.transactionCount = 0;
  }

  counts(): Record<SqlCategory, number> {
    const out: Record<SqlCategory, number> = {
      message: 0,
      session_control: 0,
      legacy_job_control: 0,
      billing: 0,
      periodic: 0,
    };
    for (const r of this.records) {
      out[r.category] += 1;
    }
    return out;
  }

  async execute(sql: string, params?: readonly SqlParam[]): Promise<number> {
    this.record(sql);
    return this.inner.execute(sql, params);
  }

  async fetchone(sql: string, params?: readonly SqlParam[]): Promise<Row | null> {
    this.record(sql);
    return this.inner.fetchone(sql, params);
  }

  async fetchall(sql: string, params?: readonly SqlParam[]): Promise<Row[]> {
    this.record(sql);
    return this.inner.fetchall(sql, params);
  }

  async transaction<T>(fn: (tx: Transaction) => Promise<T>): Promise<T> {
    this.transactionCount += 1;
    return this.inner.transaction(async (rawTx) => {
      const wrapped: Transaction = {
        dialect: rawTx.dialect,
        execute: async (sql, params) => {
          this.record(sql);
          return rawTx.execute(sql, params);
        },
        fetchone: async (sql, params) => {
          this.record(sql);
          return rawTx.fetchone(sql, params);
        },
        fetchall: async (sql, params) => {
          this.record(sql);
          return rawTx.fetchall(sql, params);
        },
      };
      return fn(wrapped);
    });
  }

  async close(): Promise<void> {
    return this.inner.close();
  }
}
