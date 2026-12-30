import { AsyncLocalStorage } from "node:async_hooks";
import { mkdirSync } from "node:fs";
import { dirname } from "node:path";
import { DatabaseSync, type SQLInputValue } from "node:sqlite";
import type { Database, Row, SqlParam, Transaction } from "../db.js";

function normalizeParams(params?: readonly SqlParam[]): SQLInputValue[] {
  if (!params || params.length === 0) return [];
  return params.map((p): SQLInputValue => {
    if (p === undefined || p === null) return null;
    if (typeof p === "boolean") return p ? 1 : 0;
    return p;
  });
}

const MAX_SAFE_BIGINT = BigInt(Number.MAX_SAFE_INTEGER);
const MIN_SAFE_BIGINT = BigInt(Number.MIN_SAFE_INTEGER);

function normalizeSqliteValue(v: unknown): unknown {
  if (typeof v === "bigint") {
    return v >= MIN_SAFE_BIGINT && v <= MAX_SAFE_BIGINT ? Number(v) : v.toString(10);
  }
  return v;
}

function toPlainRow(raw: unknown): Row | null {
  if (raw === undefined || raw === null) return null;
  const out: Row = {};
  for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
    out[k] = normalizeSqliteValue(v);
  }
  return out;
}

interface ActiveSqliteTx {
  token: symbol;
  spChain: Promise<void>;
  closed: boolean;
  parent?: ActiveSqliteTx;
}

function isSqliteTxClosed(state: ActiveSqliteTx): boolean {
  let cur: ActiveSqliteTx | undefined = state;
  while (cur) {
    if (cur.closed) return true;
    cur = cur.parent;
  }
  return false;
}

export class SqliteDatabase implements Database {
  readonly dialect = "sqlite" as const;
  private readonly db: DatabaseSync;
  private readonly txOwner = new AsyncLocalStorage<ActiveSqliteTx>();
  private txChain: Promise<void> = Promise.resolve();
  private activeToken: symbol | null = null;
  private savepointSeq = 0;
  private closed = false;
  private readonly readOnly: boolean;

  private constructor(path: string, options?: { readOnly?: boolean }) {
    const readOnly = Boolean(options?.readOnly) && path !== ":memory:";
    this.readOnly = readOnly;
    if (!readOnly && path !== ":memory:" && !path.startsWith("file:")) {
      const parent = dirname(path);
      if (parent && parent !== ".") {
        mkdirSync(parent, { recursive: true });
      }
    }
    this.db = new DatabaseSync(path, { readBigInts: true, ...(readOnly ? { readOnly: true } : {}) });
    this.db.exec("PRAGMA busy_timeout = 5000");
    this.db.exec("PRAGMA foreign_keys = ON");
    if (readOnly) {
      this.db.exec("PRAGMA query_only = ON");
    } else if (path !== ":memory:") {
      // auto_vacuum=INCREMENTAL must be enabled on brand-new databases before creating tables or WAL
      const pageCountRow = this.db.prepare("PRAGMA page_count").get() as { page_count?: number } | undefined;
      if (Number(pageCountRow?.page_count ?? 0) === 0) {
        this.db.exec("PRAGMA auto_vacuum = INCREMENTAL");
      }
      this.db.exec("PRAGMA journal_mode = WAL");
      this.db.exec("PRAGMA synchronous = NORMAL");
    }
  }

  static connect(path: string, options?: { readOnly?: boolean }): SqliteDatabase {
    return new SqliteDatabase(path, options);
  }

  private execSync(sql: string, params?: readonly SqlParam[]): number {
    const stmt = this.db.prepare(sql);
    const res = stmt.run(...normalizeParams(params));
    return Number(res.changes ?? 0);
  }

  private fetchoneSync(sql: string, params?: readonly SqlParam[]): Row | null {
    const stmt = this.db.prepare(sql);
    return toPlainRow(stmt.get(...normalizeParams(params)));
  }

  private fetchallSync(sql: string, params?: readonly SqlParam[]): Row[] {
    const stmt = this.db.prepare(sql);
    const rows = stmt.all(...normalizeParams(params));
    return rows.map((r) => toPlainRow(r)!);
  }

  private async runSerialized<T>(fn: () => T): Promise<T> {
    const current = this.txOwner.getStore();
    if (current !== undefined && !isSqliteTxClosed(current) && current.token === this.activeToken) {
      return fn();
    }
    let release!: () => void;
    const prev = this.txChain;
    this.txChain = new Promise<void>((r) => {
      release = r;
    });
    await prev;
    try {
      return fn();
    } finally {
      release();
    }
  }

  async execute(sql: string, params?: readonly SqlParam[]): Promise<number> {
    return this.runSerialized(() => this.execSync(sql, params));
  }

  async fetchone(sql: string, params?: readonly SqlParam[]): Promise<Row | null> {
    return this.runSerialized(() => this.fetchoneSync(sql, params));
  }

  async fetchall(sql: string, params?: readonly SqlParam[]): Promise<Row[]> {
    return this.runSerialized(() => this.fetchallSync(sql, params));
  }

  private makeTx(state: ActiveSqliteTx): Transaction {
    const assertOpen = (): void => {
      if (isSqliteTxClosed(state) || this.activeToken !== state.token) {
        throw new Error("Transaction is already closed");
      }
    };
    return {
      dialect: "sqlite",
      execute: async (sql, params) => {
        assertOpen();
        return this.execSync(sql, params);
      },
      fetchone: async (sql, params) => {
        assertOpen();
        return this.fetchoneSync(sql, params);
      },
      fetchall: async (sql, params) => {
        assertOpen();
        return this.fetchallSync(sql, params);
      },
    };
  }

  async transaction<T>(fn: (tx: Transaction) => Promise<T>): Promise<T> {
    // Only the SAME async call stack that owns the active transaction enters a SAVEPOINT.
    // Serialize sibling SAVEPOINTs on `current.spChain` so Promise.all inside an outer tx
    // never interleaves SAVEPOINT / RELEASE / ROLLBACK order.
    const current = this.txOwner.getStore();
    if (current !== undefined && !isSqliteTxClosed(current) && current.token === this.activeToken) {
      let releaseSp!: () => void;
      const prevSp = current.spChain;
      current.spChain = new Promise<void>((r) => {
        releaseSp = r;
      });
      await prevSp;
      if (isSqliteTxClosed(current) || this.activeToken !== current.token) {
        releaseSp();
        throw new Error("Parent transaction closed before nested savepoint began");
      }
      const sp = `sp_${++this.savepointSeq}`;
      const nestedState: ActiveSqliteTx = {
        token: current.token,
        spChain: Promise.resolve(),
        closed: false,
        parent: current,
      };
      try {
        this.db.exec(`SAVEPOINT ${sp}`);
        try {
          const res = await this.txOwner.run(nestedState, () => fn(this.makeTx(nestedState)));
          if (!isSqliteTxClosed(current) && this.activeToken === current.token) {
            this.db.exec(`RELEASE SAVEPOINT ${sp}`);
          }
          return res;
        } catch (err) {
          if (!isSqliteTxClosed(current) && this.activeToken === current.token) {
            try {
              this.db.exec(`ROLLBACK TO SAVEPOINT ${sp}`);
              this.db.exec(`RELEASE SAVEPOINT ${sp}`);
            } catch {
              // ignore if outer tx already aborted
            }
          }
          throw err;
        } finally {
          nestedState.closed = true;
        }
      } finally {
        releaseSp();
      }
    }

    let release!: () => void;
    const prev = this.txChain;
    this.txChain = new Promise<void>((r) => {
      release = r;
    });
    await prev;

    const token = Symbol("sqlite-tx");
    const txState: ActiveSqliteTx = { token, spChain: Promise.resolve(), closed: false };
    let began = false;
    try {
      this.db.exec(this.readOnly ? "BEGIN" : "BEGIN IMMEDIATE");
      began = true;
      this.activeToken = token;
      const res = await this.txOwner.run(txState, () => fn(this.makeTx(txState)));
      this.db.exec("COMMIT");
      began = false;
      return res;
    } catch (err) {
      if (began) {
        try {
          this.db.exec("ROLLBACK");
        } catch {
          // ignore rollback error when statement already aborted tx
        }
      }
      throw err;
    } finally {
      txState.closed = true;
      if (this.activeToken === token) {
        this.activeToken = null;
      }
      release();
    }
  }

  async close(): Promise<void> {
    if (this.closed) return;
    let release!: () => void;
    const prev = this.txChain;
    this.txChain = new Promise<void>((r) => {
      release = r;
    });
    await prev;
    try {
      if (!this.closed) {
        this.closed = true;
        this.db.close();
      }
    } finally {
      release();
    }
  }
}
