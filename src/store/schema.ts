import { provisionLockKey } from "../canonical/blake2b.js";
import { RuntimeRequestError, StoreSchemaError } from "../canonical/errors.js";
import { asInt, type Database, type DialectName, type Transaction } from "./db.js";
import {
  CONTRACT_TABLES,
  INDEXES,
  indexDdlStatement,
  provisioningDdl,
  TASK_PROTOCOL_VERSION,
  TASK_SCHEMA_VERSION,
} from "./ddl.js";

export type SchemaPolicy = "auto_create" | "verify" | "tasks";

const TABLE_PREFIX_RE = /^[A-Za-z_][A-Za-z0-9_]*$/;
const MAX_TABLE_PREFIX_LEN = 24;

export function validateTablePrefix(prefix: unknown): string {
  if (prefix === "") return "";
  if (typeof prefix !== "string" || !TABLE_PREFIX_RE.test(prefix)) {
    throw new RuntimeRequestError("invalid_options", `invalid table_prefix ${JSON.stringify(prefix)}`);
  }
  if (prefix.length > MAX_TABLE_PREFIX_LEN) {
    throw new RuntimeRequestError("invalid_options", `table_prefix ${JSON.stringify(prefix)} is too long`);
  }
  return prefix;
}

async function tableExistsTx(tx: Transaction, dialect: DialectName, table: string): Promise<boolean> {
  if (dialect === "sqlite") {
    const row = await tx.fetchone(
      "SELECT name FROM sqlite_master WHERE type IN ('table','view') AND name=?",
      [table],
    );
    return row !== null;
  }
  if (dialect === "postgres") {
    const row = await tx.fetchone("SELECT to_regclass(?) AS reg", [table]);
    return row !== null && row.reg !== null && row.reg !== undefined;
  }
  const row = await tx.fetchone(
    "SELECT 1 AS present FROM information_schema.tables WHERE table_schema=DATABASE() AND table_name=?",
    [table],
  );
  return row !== null;
}

async function acquireProvisionLock(tx: Transaction, dialect: DialectName, prefix: string): Promise<void> {
  if (dialect === "postgres") {
    const { pgLockInt64Str } = provisionLockKey(prefix);
    await tx.execute("SELECT pg_advisory_xact_lock(CAST(? AS BIGINT))", [pgLockInt64Str]);
  } else if (dialect === "mysql") {
    const { mysqlLockName } = provisionLockKey(prefix);
    const row = await tx.fetchone("SELECT GET_LOCK(?, 30) AS acquired", [mysqlLockName]);
    const acquired = row?.acquired;
    if (
      acquired === null ||
      acquired === undefined ||
      typeof acquired === "boolean" ||
      Number(acquired) !== 1
    ) {
      throw new StoreSchemaError(
        `failed to acquire MySQL schema provisioning lock '${mysqlLockName}' (GET_LOCK returned ${String(acquired)})`,
      );
    }
  }
}

async function releaseProvisionLock(tx: Transaction, dialect: DialectName, prefix: string): Promise<void> {
  if (dialect === "mysql") {
    const { mysqlLockName } = provisionLockKey(prefix);
    await tx.execute("SELECT RELEASE_LOCK(?)", [mysqlLockName]);
  }
}

interface IndexAudit {
  expected: Map<string, readonly [string, readonly string[]]>;
  actual: Map<string, string[]>;
  pgDefs: Map<string, string>;
}

async function readIndexes(tx: Transaction, dialect: DialectName, prefix: string): Promise<IndexAudit> {
  const expected = new Map<string, readonly [string, readonly string[]]>();
  for (const [name, pair] of Object.entries(INDEXES)) {
    expected.set(`${prefix}${name}`, pair);
  }
  const actual = new Map<string, string[]>();
  const pgDefs = new Map<string, string>();
  const names = [...expected.keys()];

  if (dialect === "sqlite") {
    for (const [name, [table]] of expected.entries()) {
      const exists = await tx.fetchone(
        "SELECT name FROM sqlite_master WHERE type='index' AND name=? AND tbl_name=?",
        [name, `${prefix}${table}`],
      );
      if (!exists) continue;
      const rows = await tx.fetchall(`PRAGMA index_info(${name})`);
      actual.set(
        name,
        rows.map((r) => String(r.name)),
      );
    }
  } else if (dialect === "postgres") {
    const lowerToCanon = new Map<string, string>();
    const pgNames: string[] = [];
    for (const fullName of names) {
      const lc = fullName.toLowerCase();
      lowerToCanon.set(lc, fullName);
      pgNames.push(lc);
    }
    const ph = pgNames.map(() => "?").join(",");
    const rows = await tx.fetchall(
      `SELECT tablename,indexname,indexdef FROM pg_indexes WHERE schemaname=current_schema() AND indexname IN (${ph})`,
      pgNames,
    );
    for (const row of rows) {
      const rawName = String(row.indexname);
      const canonName = lowerToCanon.get(rawName.toLowerCase()) ?? rawName;
      const spec = expected.get(canonName);
      if (!spec || String(row.tablename).toLowerCase() !== `${prefix}${spec[0]}`.toLowerCase()) continue;
      const def = String(row.indexdef ?? "");
      pgDefs.set(canonName, def);
      const match = /\(([^()]*)\)/.exec(def);
      if (match?.[1]) {
        const cols = match[1].split(",").map((part) => part.trim().split(/\s+/)[0]!.replace(/^"|"$/g, ""));
        actual.set(canonName, cols);
      } else {
        actual.set(canonName, []);
      }
    }
  } else {
    const ph = names.map(() => "?").join(",");
    const rows = await tx.fetchall(
      `SELECT table_name AS table_name,index_name AS index_name,column_name AS column_name FROM information_schema.statistics WHERE table_schema=DATABASE() AND index_name IN (${ph}) ORDER BY table_name,index_name,seq_in_index`,
      names,
    );
    for (const row of rows) {
      const name = String(row.index_name ?? row.INDEX_NAME);
      const tbl = String(row.table_name ?? row.TABLE_NAME);
      const col = String(row.column_name ?? row.COLUMN_NAME);
      const spec = expected.get(name);
      if (!spec || tbl !== `${prefix}${spec[0]}`) continue;
      const list = actual.get(name) ?? [];
      list.push(col);
      actual.set(name, list);
    }
  }
  return { expected, actual, pgDefs };
}

function indexCompatible(
  dialect: DialectName,
  prefix: string,
  fullName: string,
  expectedCols: readonly string[],
  audit: IndexAudit,
): boolean {
  const got = audit.actual.get(fullName);
  if (!got || got.length !== expectedCols.length) return false;
  for (let i = 0; i < expectedCols.length; i++) {
    if (got[i] !== expectedCols[i]) return false;
  }
  if (dialect === "postgres" && fullName === `${prefix}idx_runtime_state_key`) {
    return (audit.pgDefs.get(fullName) ?? "").includes("text_pattern_ops");
  }
  return true;
}

export async function verifyTaskSchema(db: Database, prefix: string): Promise<{ storeId: string }> {
  validateTablePrefix(prefix);
  return db.transaction(async (tx) => {
    const missing: string[] = [];
    for (const table of ["schema_migrations", ...CONTRACT_TABLES]) {
      if (!(await tableExistsTx(tx, db.dialect, `${prefix}${table}`))) {
        missing.push(table);
      }
    }
    if (missing.length > 0) {
      throw new StoreSchemaError(`session schema incomplete: ${JSON.stringify(missing)}`);
    }
    const row = await tx.fetchone(
      `SELECT version,store_id,protocol_version FROM ${prefix}schema_migrations WHERE id=1`,
    );
    if (!row || asInt(row.version) !== TASK_SCHEMA_VERSION) {
      throw new StoreSchemaError("existing store has an unsupported schema version");
    }
    const storeId = String(row.store_id ?? "");
    if (!storeId || asInt(row.protocol_version) !== TASK_PROTOCOL_VERSION) {
      throw new StoreSchemaError("session store identity/protocol missing or unsupported");
    }
    const audit = await readIndexes(tx, db.dialect, prefix);
    for (const [fullName, [, cols]] of audit.expected.entries()) {
      if (!indexCompatible(db.dialect, prefix, fullName, cols, audit)) {
        throw new StoreSchemaError(`session index missing or incompatible: ${fullName}`);
      }
    }
    return { storeId };
  });
}

async function ensureMissingIndexes(tx: Transaction, dialect: DialectName, prefix: string): Promise<void> {
  const audit = await readIndexes(tx, dialect, prefix);
  for (const [baseName, [table, cols]] of Object.entries(INDEXES)) {
    const fullName = `${prefix}${baseName}`;
    if (indexCompatible(dialect, prefix, fullName, cols, audit)) continue;
    if (audit.actual.has(fullName)) {
      if (dialect === "postgres" || dialect === "sqlite") {
        await tx.execute(`DROP INDEX IF EXISTS ${fullName}`);
      } else {
        await tx.execute(`DROP INDEX ${fullName} ON ${prefix}${table}`);
      }
    }
    await tx.execute(indexDdlStatement(dialect, prefix, baseName, table, cols));
  }
}

export async function ensureTaskSchema(
  db: Database,
  prefix: string,
  options: { create: boolean },
): Promise<{ version: number; storeId: string }> {
  validateTablePrefix(prefix);
  const vtable = `${prefix}schema_migrations`;
  await db.transaction(async (tx) => {
    await acquireProvisionLock(tx, db.dialect, prefix);
    try {
      const exists = await tableExistsTx(tx, db.dialect, vtable);
      const row = exists ? await tx.fetchone(`SELECT version FROM ${vtable} WHERE id=1`) : null;
      if (row !== null) {
        if (asInt(row.version) !== TASK_SCHEMA_VERSION) {
          throw new StoreSchemaError(
            `existing store is incompatible; create a fresh schema v${TASK_SCHEMA_VERSION} store`,
          );
        }
        if (options.create) {
          await ensureMissingIndexes(tx, db.dialect, prefix);
        }
      } else {
        if (!options.create) {
          throw new StoreSchemaError("session schema not initialized", provisioningDdl(db.dialect, prefix));
        }
        if (await tableExistsTx(tx, db.dialect, `${prefix}sessions`)) {
          throw new StoreSchemaError("unstamped store requires inspection");
        }
        const statements = provisioningDdl(db.dialect, prefix);
        try {
          for (const stmt of statements) {
            await tx.execute(stmt);
          }
        } catch (err) {
          throw new StoreSchemaError(
            `schema provisioning failed: ${err instanceof Error ? err.message : String(err)}`,
            statements,
          );
        }
      }
    } finally {
      try {
        await releaseProvisionLock(tx, db.dialect, prefix);
      } catch {
        // do not mask original provisioning failure if connection dropped
      }
    }
  });
  const { storeId } = await verifyTaskSchema(db, prefix);
  return { version: TASK_SCHEMA_VERSION, storeId };
}
