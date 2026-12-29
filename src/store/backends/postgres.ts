import { AsyncLocalStorage } from "node:async_hooks";
import type pg from "pg";
import type { Database, Row, SqlParam, Transaction } from "../db.js";

function parsePgInt8(val: string): number | string {
  const n = Number(val);
  return Number.isSafeInteger(n) ? n : val;
}

function createPgPoolTypes(pgLib: typeof pg): pg.PoolConfig["types"] {
  return {
    getTypeParser(oid: number, format?: "text" | "binary") {
      if (oid === 20 && (format === undefined || format === "text")) {
        return parsePgInt8 as unknown as ReturnType<typeof pg.types.getTypeParser>;
      }
      return pgLib.types.getTypeParser(oid, format);
    },
  } as unknown as pg.PoolConfig["types"];
}

/**
 * Translate SQL `?` parameter placeholders to PostgreSQL `$1, $2, ...` while preserving
 * `?` inside single-quoted literals (`'...'`, `''`, `E'...'`), double-quoted identifiers,
 * `--` line comments, `/* ... *\/` block comments, and `$tag$...$tag$` dollar-quoted blocks.
 */
export function translatePlaceholders(sql: string): string {
  let out = "";
  let idx = 0;
  let i = 0;
  const n = sql.length;

  while (i < n) {
    const ch = sql[i]!;

    // Single-line comment -- ... \n
    if (ch === "-" && sql[i + 1] === "-") {
      const nl = sql.indexOf("\n", i + 2);
      if (nl === -1) {
        out += sql.slice(i);
        break;
      }
      out += sql.slice(i, nl + 1);
      i = nl + 1;
      continue;
    }

    // Block comment /* ... */ (PostgreSQL supports nested block comments)
    if (ch === "/" && sql[i + 1] === "*") {
      let depth = 1;
      let j = i + 2;
      while (j < n && depth > 0) {
        if (sql[j] === "/" && sql[j + 1] === "*") {
          depth += 1;
          j += 2;
        } else if (sql[j] === "*" && sql[j + 1] === "/") {
          depth -= 1;
          j += 2;
        } else {
          j += 1;
        }
      }
      out += sql.slice(i, j);
      i = j;
      continue;
    }

    // Escape string literal E'...' / e'...'
    if ((ch === "E" || ch === "e") && sql[i + 1] === "'" && (i === 0 || !/[A-Za-z0-9_$]/.test(sql[i - 1]!))) {
      let j = i + 2;
      while (j < n) {
        if (sql[j] === "\\") {
          j += 2;
          continue;
        }
        if (sql[j] === "'") {
          if (sql[j + 1] === "'") {
            j += 2;
            continue;
          }
          j += 1;
          break;
        }
        j += 1;
      }
      out += sql.slice(i, j);
      i = j;
      continue;
    }

    // Standard single-quoted string '...'
    if (ch === "'") {
      let j = i + 1;
      while (j < n) {
        if (sql[j] === "'") {
          if (sql[j + 1] === "'") {
            j += 2;
            continue;
          }
          j += 1;
          break;
        }
        j += 1;
      }
      out += sql.slice(i, j);
      i = j;
      continue;
    }

    // Double-quoted identifier "..."
    if (ch === '"') {
      let j = i + 1;
      while (j < n) {
        if (sql[j] === '"') {
          if (sql[j + 1] === '"') {
            j += 2;
            continue;
          }
          j += 1;
          break;
        }
        j += 1;
      }
      out += sql.slice(i, j);
      i = j;
      continue;
    }

    // Dollar-quoted string $tag$...$tag$
    if (ch === "$") {
      const m = /^\$[A-Za-z_]?[A-Za-z0-9_]*\$/.exec(sql.slice(i));
      if (m) {
        const tag = m[0];
        const end = sql.indexOf(tag, i + tag.length);
        if (end === -1) {
          out += sql.slice(i);
          break;
        }
        out += sql.slice(i, end + tag.length);
        i = end + tag.length;
        continue;
      }
    }

    if (ch === "?") {
      idx += 1;
      out += `$${idx}`;
      i += 1;
      continue;
    }

    out += ch;
    i += 1;
  }
  return out;
}

function normalizeParams(params?: readonly SqlParam[]): unknown[] {
  if (!params || params.length === 0) return [];
  return params.map((p) => {
    if (p === undefined) return null;
    if (typeof p === "bigint") return p.toString(10);
    return p;
  });
}

interface ActivePgTx {
  client: pg.PoolClient;
  spChain: Promise<void>;
  closed: boolean;
  parent?: ActivePgTx;
}

function isPgTxClosed(state: ActivePgTx): boolean {
  let cur: ActivePgTx | undefined = state;
  while (cur) {
    if (cur.closed) return true;
    cur = cur.parent;
  }
  return false;
}

export class PostgresDatabase implements Database {
  readonly dialect = "postgres" as const;
  private readonly txOwner = new AsyncLocalStorage<ActivePgTx>();
  private savepointSeq = 0;

  private constructor(private readonly pool: pg.Pool) {}

  static async connect(dsn: string): Promise<PostgresDatabase> {
    const pgMod = await import("pg");
    const pgLib = (pgMod.default ?? pgMod) as typeof pg;
    const pool = new pgLib.Pool({ connectionString: dsn, max: 10, types: createPgPoolTypes(pgLib) });
    // Prevent unhandled 'error' events on idle pooled sockets from crashing Node.js.
    pool.on("error", () => {});
    try {
      await pool.query("SELECT 1");
      return new PostgresDatabase(pool);
    } catch (err) {
      await pool.end().catch(() => {});
      throw err;
    }
  }

  private makeTx(state: ActivePgTx): Transaction {
    const assertOpen = (): pg.PoolClient => {
      if (isPgTxClosed(state)) {
        throw new Error("Transaction is already closed");
      }
      return state.client;
    };
    return {
      dialect: "postgres",
      execute: async (sql, params) => {
        const client = assertOpen();
        const res = await client.query(translatePlaceholders(sql), normalizeParams(params));
        return res.rowCount ?? 0;
      },
      fetchone: async (sql, params) => {
        const client = assertOpen();
        const res = await client.query(translatePlaceholders(sql), normalizeParams(params));
        return (res.rows[0] as Row | undefined) ?? null;
      },
      fetchall: async (sql, params) => {
        const client = assertOpen();
        const res = await client.query(translatePlaceholders(sql), normalizeParams(params));
        return res.rows as Row[];
      },
    };
  }

  async execute(sql: string, params?: readonly SqlParam[]): Promise<number> {
    const active = this.txOwner.getStore();
    const runner = active && !isPgTxClosed(active) ? active.client : this.pool;
    const res = await runner.query(translatePlaceholders(sql), normalizeParams(params));
    return res.rowCount ?? 0;
  }

  async fetchone(sql: string, params?: readonly SqlParam[]): Promise<Row | null> {
    const active = this.txOwner.getStore();
    const runner = active && !isPgTxClosed(active) ? active.client : this.pool;
    const res = await runner.query(translatePlaceholders(sql), normalizeParams(params));
    return (res.rows[0] as Row | undefined) ?? null;
  }

  async fetchall(sql: string, params?: readonly SqlParam[]): Promise<Row[]> {
    const active = this.txOwner.getStore();
    const runner = active && !isPgTxClosed(active) ? active.client : this.pool;
    const res = await runner.query(translatePlaceholders(sql), normalizeParams(params));
    return res.rows as Row[];
  }

  async transaction<T>(fn: (tx: Transaction) => Promise<T>): Promise<T> {
    const active = this.txOwner.getStore();
    if (active && !isPgTxClosed(active)) {
      let releaseSp!: () => void;
      const prevSp = active.spChain;
      active.spChain = new Promise<void>((r) => {
        releaseSp = r;
      });
      await prevSp;
      if (isPgTxClosed(active)) {
        releaseSp();
        throw new Error("Parent transaction closed before nested savepoint began");
      }
      const sp = `sp_${++this.savepointSeq}`;
      const nestedState: ActivePgTx = {
        client: active.client,
        spChain: Promise.resolve(),
        closed: false,
        parent: active,
      };
      try {
        await active.client.query(`SAVEPOINT ${sp}`);
        try {
          const result = await this.txOwner.run(nestedState, () => fn(this.makeTx(nestedState)));
          await active.client.query(`RELEASE SAVEPOINT ${sp}`);
          return result;
        } catch (err) {
          await active.client.query(`ROLLBACK TO SAVEPOINT ${sp}`).catch(() => {});
          await active.client.query(`RELEASE SAVEPOINT ${sp}`).catch(() => {});
          throw err;
        } finally {
          nestedState.closed = true;
        }
      } finally {
        releaseSp();
      }
    }

    const client = await this.pool.connect();
    let clientBroken = false;
    // pg-pool detaches its idle error listener on checkout; attach a checked-out error handler
    // so mid-transaction socket resets never emit an unhandled 'error' event and crash Node.js.
    const onClientError = () => {
      clientBroken = true;
    };
    client.on("error", onClientError);
    const txState: ActivePgTx = { client, spChain: Promise.resolve(), closed: false };
    try {
      await client.query("BEGIN");
      const result = await this.txOwner.run(txState, () => fn(this.makeTx(txState)));
      await client.query("COMMIT");
      return result;
    } catch (err) {
      try {
        await client.query("ROLLBACK");
      } catch {
        clientBroken = true;
      }
      throw err;
    } finally {
      txState.closed = true;
      client.removeListener("error", onClientError);
      client.release(clientBroken ? true : undefined);
    }
  }

  async close(): Promise<void> {
    await this.pool.end();
  }
}
