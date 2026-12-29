import { AsyncLocalStorage } from "node:async_hooks";
import type mysql from "mysql2/promise";
import type { Database, Row, SqlParam, Transaction } from "../db.js";

function normalizeParams(params?: readonly SqlParam[]): unknown[] {
  if (!params || params.length === 0) return [];
  return params.map((p) => {
    if (p === undefined) return null;
    if (typeof p === "bigint") return p.toString(10);
    return p;
  });
}

interface ActiveMySqlTx {
  conn: mysql.PoolConnection;
  spChain: Promise<void>;
  closed: boolean;
  parent?: ActiveMySqlTx;
}

function isMySqlTxClosed(state: ActiveMySqlTx): boolean {
  let cur: ActiveMySqlTx | undefined = state;
  while (cur) {
    if (cur.closed) return true;
    cur = cur.parent;
  }
  return false;
}

export class MySqlDatabase implements Database {
  readonly dialect = "mysql" as const;
  private readonly txOwner = new AsyncLocalStorage<ActiveMySqlTx>();
  private savepointSeq = 0;

  private constructor(private readonly pool: mysql.Pool) {}

  static async connect(dsn: string): Promise<MySqlDatabase> {
    const mysqlMod = await import("mysql2/promise");
    const mysqlLib = (mysqlMod.default ?? mysqlMod) as typeof mysql;
    const url = new URL(dsn);
    const pool = mysqlLib.createPool({
      host: url.hostname || "127.0.0.1",
      port: url.port ? Number(url.port) : 3306,
      user: decodeURIComponent(url.username || "root"),
      password: decodeURIComponent(url.password || ""),
      database: url.pathname.replace(/^\//, ""),
      charset: "utf8mb4",
      // With supportBigNumbers=true and bigNumberStrings=false, mysql2 returns safe integers as
      // JS number and integers outside Number.MAX_SAFE_INTEGER (e.g. 64-bit Snowflake IDs) as
      // exact strings — matching PostgresDatabase.parsePgInt8 without breaking numeric seq/timestamp reads.
      supportBigNumbers: true,
      bigNumberStrings: false,
      connectionLimit: 10,
      timezone: "Z",
      flags: ["+FOUND_ROWS"],
    });
    pool.on("connection", (rawConn) => {
      // mysql2/promise emits the underlying callback-style PoolConnection here; attach a callback
      // so query failures never emit an unhandled 'error' event on the Query object and crash Node.
      const cbConn = rawConn as unknown as {
        query: (sql: string, cb: (err?: unknown) => void) => void;
      };
      cbConn.query("SET SESSION sql_notes = 0, transaction_isolation = 'READ-COMMITTED'", () => {});
    });
    try {
      await pool.query("SELECT 1");
      return new MySqlDatabase(pool);
    } catch (err) {
      await pool.end().catch(() => {});
      throw err;
    }
  }

  private makeTx(state: ActiveMySqlTx): Transaction {
    const assertOpen = (): mysql.PoolConnection => {
      if (isMySqlTxClosed(state)) {
        throw new Error("Transaction is already closed");
      }
      return state.conn;
    };
    return {
      dialect: "mysql",
      execute: async (sql, params) => {
        const conn = assertOpen();
        const [result] = await conn.query(sql, normalizeParams(params));
        return Number((result as mysql.ResultSetHeader).affectedRows ?? 0);
      },
      fetchone: async (sql, params) => {
        const conn = assertOpen();
        const [rows] = await conn.query(sql, normalizeParams(params));
        return (rows as Row[])[0] ?? null;
      },
      fetchall: async (sql, params) => {
        const conn = assertOpen();
        const [rows] = await conn.query(sql, normalizeParams(params));
        return rows as Row[];
      },
    };
  }

  async execute(sql: string, params?: readonly SqlParam[]): Promise<number> {
    const active = this.txOwner.getStore();
    const runner = active && !isMySqlTxClosed(active) ? active.conn : this.pool;
    const [result] = await runner.query(sql, normalizeParams(params));
    return Number((result as mysql.ResultSetHeader).affectedRows ?? 0);
  }

  async fetchone(sql: string, params?: readonly SqlParam[]): Promise<Row | null> {
    const active = this.txOwner.getStore();
    const runner = active && !isMySqlTxClosed(active) ? active.conn : this.pool;
    const [rows] = await runner.query(sql, normalizeParams(params));
    const arr = rows as Row[];
    return arr[0] ?? null;
  }

  async fetchall(sql: string, params?: readonly SqlParam[]): Promise<Row[]> {
    const active = this.txOwner.getStore();
    const runner = active && !isMySqlTxClosed(active) ? active.conn : this.pool;
    const [rows] = await runner.query(sql, normalizeParams(params));
    return rows as Row[];
  }

  async transaction<T>(fn: (tx: Transaction) => Promise<T>): Promise<T> {
    const active = this.txOwner.getStore();
    if (active && !isMySqlTxClosed(active)) {
      let releaseSp!: () => void;
      const prevSp = active.spChain;
      active.spChain = new Promise<void>((r) => {
        releaseSp = r;
      });
      await prevSp;
      if (isMySqlTxClosed(active)) {
        releaseSp();
        throw new Error("Parent transaction closed before nested savepoint began");
      }
      const sp = `sp_${++this.savepointSeq}`;
      const nestedState: ActiveMySqlTx = {
        conn: active.conn,
        spChain: Promise.resolve(),
        closed: false,
        parent: active,
      };
      try {
        await active.conn.query(`SAVEPOINT ${sp}`);
        try {
          const result = await this.txOwner.run(nestedState, () => fn(this.makeTx(nestedState)));
          await active.conn.query(`RELEASE SAVEPOINT ${sp}`);
          return result;
        } catch (err) {
          await active.conn.query(`ROLLBACK TO SAVEPOINT ${sp}`).catch(() => {});
          await active.conn.query(`RELEASE SAVEPOINT ${sp}`).catch(() => {});
          throw err;
        } finally {
          nestedState.closed = true;
        }
      } finally {
        releaseSp();
      }
    }

    const conn = await this.pool.getConnection();
    let connBroken = false;
    const txState: ActiveMySqlTx = { conn, spChain: Promise.resolve(), closed: false };
    try {
      await conn.beginTransaction();
      const result = await this.txOwner.run(txState, () => fn(this.makeTx(txState)));
      await conn.commit();
      return result;
    } catch (err) {
      try {
        await conn.rollback();
      } catch {
        connBroken = true;
      }
      throw err;
    } finally {
      txState.closed = true;
      if (connBroken) {
        conn.destroy();
      } else {
        conn.release();
      }
    }
  }

  async close(): Promise<void> {
    await this.pool.end();
  }
}
