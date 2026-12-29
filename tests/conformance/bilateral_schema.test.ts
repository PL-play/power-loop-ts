import { spawn, spawnSync } from "node:child_process";
import { randomBytes } from "node:crypto";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import * as readline from "node:readline";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { assertTestDsn, CONTRACT_TABLES, connectDatabase } from "../../src/store/index.js";

const REPO_ROOT = resolve(import.meta.dirname, "../..");
const SPEC_ROOT = resolve(REPO_ROOT, "spec");

function resolvePythonWithPowerLoop(): string | null {
  const candidates = [
    process.env.POWER_LOOP_PY_BIN,
    resolve(REPO_ROOT, "../power-loop/.venv/bin/python"),
    "python3",
  ].filter((x): x is string => Boolean(x));

  for (const bin of candidates) {
    const res = spawnSync(bin, ["-c", "import power_loop, yaml"], { stdio: "ignore" });
    if (res.status === 0) return bin;
  }
  return null;
}

const PY_BIN = resolvePythonWithPowerLoop();

class JsonLinesClient {
  private proc: ReturnType<typeof spawn>;
  private rl: readline.Interface;
  private pending = new Map<string, { res: (v: Record<string, unknown>) => void; rej: (e: Error) => void }>();
  private stderrBuf = "";
  private exited: number | null = null;
  private seq = 0;

  constructor(cmd: string, args: string[]) {
    this.proc = spawn(cmd, args, {
      cwd: REPO_ROOT,
      stdio: ["pipe", "pipe", "pipe"],
      env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" },
    });
    this.proc.stderr?.on("data", (chunk) => {
      this.stderrBuf += String(chunk);
    });
    this.proc.on("exit", (code) => {
      this.exited = code ?? 1;
      const err = new Error(`process '${cmd}' exited with code ${this.exited}: ${this.stderrBuf.trim()}`);
      for (const [, waiter] of this.pending) waiter.rej(err);
      this.pending.clear();
    });
    this.rl = readline.createInterface({ input: this.proc.stdout! });
    this.rl.on("line", (line) => {
      if (!line.trim()) return;
      const resp = JSON.parse(line) as Record<string, unknown>;
      const id = String(resp.id);
      const waiter = this.pending.get(id);
      if (waiter) {
        this.pending.delete(id);
        waiter.res(resp);
      }
    });
  }

  call(op: string, params: Record<string, unknown>): Promise<Record<string, unknown>> {
    if (this.exited !== null) {
      return Promise.reject(new Error(`process already exited (${this.exited}): ${this.stderrBuf.trim()}`));
    }
    const id = `b${++this.seq}`;
    return new Promise((res, rej) => {
      const t = setTimeout(() => {
        this.pending.delete(id);
        rej(new Error(`timeout on ${op}${this.stderrBuf ? `: ${this.stderrBuf.trim()}` : ""}`));
      }, 20000);
      this.pending.set(id, {
        res: (resp) => {
          clearTimeout(t);
          res(resp);
        },
        rej: (err) => {
          clearTimeout(t);
          rej(err);
        },
      });
      this.proc.stdin!.write(`${JSON.stringify({ id, op, params })}\n`);
    });
  }

  async close(): Promise<void> {
    this.proc.stdin?.end();
    this.rl.close();
    if (this.exited !== null || this.proc.exitCode !== null) return;
    await new Promise<void>((r) => {
      const t = setTimeout(() => {
        this.proc.kill("SIGKILL");
        r();
      }, 5000);
      this.proc.once("close", () => {
        clearTimeout(t);
        r();
      });
    });
  }
}

async function dropPrefixed(
  dsn: string,
  dialect: "sqlite" | "postgres" | "mysql",
  prefix: string,
): Promise<void> {
  if (dialect === "sqlite") return;
  const db = await connectDatabase(dsn);
  try {
    for (const table of [...CONTRACT_TABLES, "schema_migrations"]) {
      await db.execute(`DROP TABLE IF EXISTS ${prefix}${table}`);
    }
  } finally {
    await db.close();
  }
}

const tmpDir = mkdtempSync(join(tmpdir(), "pl-ts-bilateral-"));
const targets: { dialect: "sqlite" | "postgres" | "mysql"; dsn: string }[] = [
  { dialect: "sqlite", dsn: join(tmpDir, "bilateral.db") },
];
if (process.env.POWER_LOOP_TEST_PG_DSN) {
  assertTestDsn(process.env.POWER_LOOP_TEST_PG_DSN);
  targets.push({ dialect: "postgres", dsn: process.env.POWER_LOOP_TEST_PG_DSN });
}
if (process.env.POWER_LOOP_TEST_MYSQL_DSN) {
  assertTestDsn(process.env.POWER_LOOP_TEST_MYSQL_DSN);
  targets.push({ dialect: "mysql", dsn: process.env.POWER_LOOP_TEST_MYSQL_DSN });
}

describe.skipIf(!PY_BIN)("bilateral Python <-> TypeScript schema verification", () => {
  let pySut: JsonLinesClient;
  let tsSut: JsonLinesClient;

  beforeAll(() => {
    pySut = new JsonLinesClient(PY_BIN!, ["-B", join(SPEC_ROOT, "harness/python_ref_sut.py")]);
    tsSut = new JsonLinesClient("pnpm", ["exec", "tsx", "bin/conformance-runner.ts"]);
  });

  afterAll(async () => {
    await pySut.close();
    await tsSut.close();
    rmSync(tmpDir, { recursive: true, force: true });
  });

  for (const { dialect, dsn: baseDsn } of targets) {
    it(`TS provision -> Python verify AND Python provision -> TS verify (${dialect})`, async () => {
      const pref1 = `bi_${randomBytes(4).toString("hex")}_`;
      const dsn1 = dialect === "sqlite" ? join(tmpDir, `ts2py_${pref1}.db`) : baseDsn;
      try {
        const tsProv = await tsSut.call("provision_schema", { dsn: dsn1, table_prefix: pref1 });
        expect(tsProv.ok, JSON.stringify(tsProv)).toBe(true);
        const pyVer = await pySut.call("verify_schema", { dsn: dsn1, table_prefix: pref1 });
        expect(pyVer.ok, JSON.stringify(pyVer)).toBe(true);
        expect((pyVer.result as { store_id: string }).store_id).toBe(
          (tsProv.result as { store_id: string }).store_id,
        );
      } finally {
        await dropPrefixed(dsn1, dialect, pref1);
      }

      const pref2 = `bi_${randomBytes(4).toString("hex")}_`;
      const dsn2 = dialect === "sqlite" ? join(tmpDir, `py2ts_${pref2}.db`) : baseDsn;
      try {
        const pyProv = await pySut.call("provision_schema", { dsn: dsn2, table_prefix: pref2 });
        expect(pyProv.ok, JSON.stringify(pyProv)).toBe(true);
        const tsVer = await tsSut.call("verify_schema", { dsn: dsn2, table_prefix: pref2 });
        expect(tsVer.ok, JSON.stringify(tsVer)).toBe(true);
        expect((tsVer.result as { store_id: string }).store_id).toBe(
          (pyProv.result as { store_id: string }).store_id,
        );
      } finally {
        await dropPrefixed(dsn2, dialect, pref2);
      }
    });
  }
});
