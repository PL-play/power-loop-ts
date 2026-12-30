import { RuntimeRequestError } from "../canonical/errors.js";
import { MySqlDatabase } from "./backends/mysql.js";
import { PostgresDatabase } from "./backends/postgres.js";
import { SqliteDatabase } from "./backends/sqlite.js";
import type { Database } from "./db.js";
import { DEFAULT_TABLE_PREFIX } from "./ddl.js";
import { ensureTaskSchema, type SchemaPolicy } from "./schema.js";
import { SessionStore } from "./session_store.js";

const SCHEME_RE = /^([a-zA-Z][a-zA-Z0-9.+-]*):\/\//;

export function splitDsnScheme(dsn: string): { scheme: string | null; normalized: string } {
  const m = SCHEME_RE.exec(dsn);
  if (!m) return { scheme: null, normalized: dsn };
  const base = m[1]!.toLowerCase().split("+")[0]!;
  return { scheme: base, normalized: base + dsn.slice(m[1]!.length) };
}

export function resolveSqlitePath(dsn: string): string {
  const { scheme } = splitDsnScheme(dsn);
  if (scheme === null) return dsn;
  const rest = dsn.split("://", 2)[1] ?? "";
  const path = rest.startsWith("/") ? rest.slice(1) : rest;
  return path || ":memory:";
}

export function assertTestDsn(dsn: string): void {
  if (dsn === ":memory:" || dsn.startsWith("/") || dsn.startsWith("./")) return;
  const { scheme } = splitDsnScheme(dsn);
  if (scheme === null || scheme === "sqlite" || scheme === "sqlite3") return;
  const url = new URL(dsn.replace(/^[a-zA-Z0-9.+-]+:\/\//, `${scheme}://`));
  const dbName = url.pathname.replace(/\/+$/, "").split("/").pop() ?? "";
  if (!dbName.endsWith("_test")) {
    throw new RuntimeRequestError("unsafe_test_dsn", `database name '${dbName}' must end with '_test'`);
  }
}

export async function connectDatabase(
  dsn: string,
  options?: { readOnly?: boolean },
): Promise<Database> {
  const { scheme, normalized } = splitDsnScheme(dsn);
  if (scheme === "postgresql" || scheme === "postgres") {
    return PostgresDatabase.connect(normalized);
  }
  if (scheme === "mysql") {
    return MySqlDatabase.connect(normalized);
  }
  if (scheme === null || scheme === "sqlite" || scheme === "sqlite3") {
    return SqliteDatabase.connect(resolveSqlitePath(dsn), { readOnly: options?.readOnly });
  }
  throw new RuntimeRequestError("invalid_options", `unsupported store DSN scheme '${scheme}'`);
}

export interface OpenStoreOptions {
  tablePrefix?: string;
  schema?: SchemaPolicy;
  maxSpawnDepth?: number;
  readOnly?: boolean;
}

export async function openStore(dsn = ":memory:", options: OpenStoreOptions = {}): Promise<SessionStore> {
  const tablePrefix = options.tablePrefix ?? DEFAULT_TABLE_PREFIX;
  const policy: SchemaPolicy = options.schema ?? "auto_create";
  const db = await connectDatabase(dsn, { readOnly: options.readOnly });
  try {
    const { storeId } = await ensureTaskSchema(db, tablePrefix, {
      create: policy === "auto_create" || policy === "tasks",
    });
    return new SessionStore(db, {
      storeId,
      tablePrefix,
      maxSpawnDepth: options.maxSpawnDepth ?? 8,
    });
  } catch (err) {
    await db.close().catch(() => {});
    throw err;
  }
}
