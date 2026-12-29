import { spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import * as readline from "node:readline";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import {
  classifyRepairKind,
  computeProjectionPolicyFingerprint,
  ProjectedRepresentation,
  type ProjectMessageRow,
  type SendMessageRecord,
  sanitizeRequestMessagesList,
  slimToolArgs,
} from "../../src/index.js";
import { assertTestDsn, CONTRACT_TABLES, connectDatabase, provisioningDdl } from "../../src/store/index.js";

const REPO_ROOT = resolve(import.meta.dirname, "../..");
const SPEC_ROOT = resolve(REPO_ROOT, "spec");

class RunnerClient {
  private proc: ReturnType<typeof spawn>;
  private rl: readline.Interface;
  private pending = new Map<string, (v: Record<string, unknown>) => void>();
  private seq = 0;

  constructor(cmd: string, args: string[], env?: Record<string, string>) {
    this.proc = spawn(cmd, args, {
      cwd: REPO_ROOT,
      stdio: ["pipe", "pipe", "pipe"],
      env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1", ...env },
    });
    this.rl = readline.createInterface({ input: this.proc.stdout! });
    this.rl.on("line", (line) => {
      if (!line.trim()) return;
      const resp = JSON.parse(line) as Record<string, unknown>;
      const id = String(resp.id);
      const resolver = this.pending.get(id);
      if (resolver) {
        this.pending.delete(id);
        resolver(resp);
      }
    });
  }

  call(op: string, params: Record<string, unknown>): Promise<Record<string, unknown>> {
    const id = `t${++this.seq}`;
    return new Promise((resolveFn, rejectFn) => {
      const timer = setTimeout(() => rejectFn(new Error(`timeout waiting for ${op}`)), 20000);
      this.pending.set(id, (resp) => {
        clearTimeout(timer);
        resolveFn(resp);
      });
      this.proc.stdin!.write(`${JSON.stringify({ id, op, params })}\n`);
    });
  }

  async close(): Promise<void> {
    this.proc.stdin?.end();
    this.rl.close();
    await new Promise<void>((r) => this.proc.once("close", () => r()));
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

function normalizeSql(s: string): string {
  return s.trim().replace(/\s+/g, " ");
}

const dialects: { name: "sqlite" | "postgres" | "mysql"; dsn: string }[] = [];
const tmpDir = mkdtempSync(join(tmpdir(), "pl-ts-vec-"));
dialects.push({ name: "sqlite", dsn: join(tmpDir, "sqlite.db") });
if (process.env.POWER_LOOP_TEST_PG_DSN) {
  assertTestDsn(process.env.POWER_LOOP_TEST_PG_DSN);
  dialects.push({ name: "postgres", dsn: process.env.POWER_LOOP_TEST_PG_DSN });
}
if (process.env.POWER_LOOP_TEST_MYSQL_DSN) {
  assertTestDsn(process.env.POWER_LOOP_TEST_MYSQL_DSN);
  dialects.push({ name: "mysql", dsn: process.env.POWER_LOOP_TEST_MYSQL_DSN });
}

describe("power-loop-spec v18.43.0 conformance vectors", () => {
  let sut: RunnerClient;

  beforeAll(() => {
    sut = new RunnerClient("pnpm", ["exec", "tsx", "bin/conformance-runner.ts"]);
  });

  afterAll(async () => {
    await sut.close();
    rmSync(tmpDir, { recursive: true, force: true });
  });

  it("ping reports Schema 18 + Protocol 43", async () => {
    const r = await sut.call("ping", {});
    expect(r.ok).toBe(true);
    expect(r.result).toMatchObject({
      implementation: "power-loop-ts",
      schema_version: 18,
      protocol_version: 43,
    });
  });

  it("DDL templates match spec/ddl/{sqlite,postgres,mysql}.sql statement-for-statement", () => {
    const fixedStore = "store_0123456789abcdef0123456789abcdef";
    for (const d of ["sqlite", "postgres", "mysql"] as const) {
      const specRaw = readFileSync(join(SPEC_ROOT, "ddl", `${d}.sql`), "utf8")
        .replaceAll("{{prefix}}", "pl_")
        .replaceAll("{{store_id}}", fixedStore);
      const specStmts = specRaw
        .split(";")
        .map((s) => s.trim())
        .filter(Boolean);
      const tsStmts = provisioningDdl(d, "pl_", fixedStore);
      expect(tsStmts.length).toBe(specStmts.length);
      for (let i = 0; i < specStmts.length; i++) {
        expect(normalizeSql(tsStmts[i]!)).toBe(normalizeSql(specStmts[i]!));
      }
    }
  });

  it("refuses non-_test server DSN with unsafe_test_dsn", async () => {
    const r = await sut.call("verify_schema", {
      dsn: "postgresql://u:p@127.0.0.1:5432/deeptalk",
      table_prefix: "pl_",
    });
    expect(r.ok).toBe(false);
    expect((r.error as { code: string }).code).toBe("unsafe_test_dsn");
  });

  it("passes 100% of vectors/canonical_hash.json", async () => {
    const doc = JSON.parse(readFileSync(join(SPEC_ROOT, "vectors/canonical_hash.json"), "utf8"));
    for (const c of doc.canonical_cases) {
      const req = "special_float" in c ? { special_float: c.special_float } : { input: c.input };
      const r = await sut.call("canonical_hash", req);
      if (c.expect_ok) {
        expect(r.ok, c.id).toBe(true);
        expect(r.result, c.id).toEqual({ canonical: c.expected_canonical, sha256: c.expected_sha256 });
      } else {
        expect(r.ok, c.id).toBe(false);
        expect((r.error as { code: string }).code, c.id).toBe(c.expected_error_code);
      }
    }
    for (const c of doc.table_prefix_cases) {
      const r = await sut.call("table_prefix_check", { prefix: c.prefix });
      expect(r.ok, c.id).toBe(c.expect_ok);
    }
    for (const c of doc.provision_lock_cases) {
      const r = await sut.call("provision_lock_key", { prefix: c.prefix });
      expect(r.ok, c.id).toBe(true);
      expect(r.result, c.id).toEqual({
        pg_lock_int64: String(c.expected_pg_lock_int64),
        mysql_lock_name: c.expected_mysql_lock_name,
      });
    }
    for (const c of doc.domain_hash_cases) {
      const r = await sut.call("domain_hash", { formula: c.formula, params: c.params });
      expect(r.ok, c.id).toBe(true);
      expect((r.result as { value: string }).value, c.id).toBe(c.expected);
    }
  });

  it("passes 100% of vectors/native_projection_and_sanitize.json against TS implementation", () => {
    const LONE_SURROGATE_MARKER = "__LONE_SURROGATE__";
    const expandMarkers = (value: unknown): unknown => {
      if (typeof value === "string") return value.replaceAll(LONE_SURROGATE_MARKER, "\uD800");
      if (Array.isArray(value)) return value.map(expandMarkers);
      if (value && typeof value === "object") {
        const out: Record<string, unknown> = Object.create(null);
        for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
          out[k.replaceAll(LONE_SURROGATE_MARKER, "\uD800")] = expandMarkers(v);
        }
        return out;
      }
      return value;
    };
    const toCamelRenderConfig = (rc: Record<string, unknown> | undefined) => {
      if (!rc) return undefined;
      return {
        ...(rc.empty_project !== undefined ? { emptyProject: String(rc.empty_project) } : {}),
        ...(rc.fold_note !== undefined ? { foldNote: String(rc.fold_note) } : {}),
        ...(rc.include_final_text !== undefined ? { includeFinalText: Boolean(rc.include_final_text) } : {}),
        ...(rc.include_tools !== undefined ? { includeTools: Boolean(rc.include_tools) } : {}),
        ...(rc.project_tag !== undefined ? { projectTag: String(rc.project_tag) } : {}),
        ...(rc.tool_arg_sep !== undefined ? { toolArgSep: String(rc.tool_arg_sep) } : {}),
        ...(rc.tool_only_tail !== undefined ? { toolOnlyTail: String(rc.tool_only_tail) } : {}),
        ...(rc.tool_sep !== undefined ? { toolSep: String(rc.tool_sep) } : {}),
        ...(rc.tools_header !== undefined ? { toolsHeader: String(rc.tools_header) } : {}),
        ...(rc.user_tag !== undefined ? { userTag: String(rc.user_tag) } : {}),
      };
    };

    const doc = JSON.parse(
      readFileSync(join(SPEC_ROOT, "vectors/native_projection_and_sanitize.json"), "utf8"),
    );
    for (const c of doc.slim_tool_args_cases) {
      const actual = slimToolArgs(expandMarkers(c.raw_args), {
        argMaxValueChars: c.arg_max_value_chars ?? 120,
        argMaxTotalChars: c.arg_max_total_chars ?? 240,
      });
      expect(actual, `slim_tool_args.${c.id}`).toBe(c.expected);
    }

    for (const c of doc.policy_fingerprint_cases) {
      const cfg = (c.config ?? {}) as Record<string, unknown>;
      const pol = computeProjectionPolicyFingerprint({
        version: cfg.version as number | undefined,
        maxChars: cfg.max_chars as number | undefined,
        argMaxValueChars: cfg.arg_max_value_chars as number | undefined,
        argMaxTotalChars: cfg.arg_max_total_chars as number | undefined,
        maxToolsPerBatch: cfg.max_tools_per_batch as number | undefined,
        recencyAware: cfg.recency_aware as boolean | undefined,
        hotWindow: cfg.hot_window as number | undefined,
        deduplicate: cfg.deduplicate as boolean | undefined,
        renderConfig: toCamelRenderConfig(cfg.render as Record<string, unknown> | undefined),
      });
      expect(pol.fingerprint, `policy.${c.id}.fingerprint`).toBe(c.expected_fingerprint);
      expect(pol.tag, `policy.${c.id}.tag`).toBe(c.expected_tag);
    }

    const toProjRow = (r: Record<string, unknown>): ProjectMessageRow => ({
      id: (r.id as number | null | undefined) ?? null,
      session_id: String(r.session_id ?? "vec_s1"),
      send_index: Number(r.send_index ?? 0),
      kind: String(r.kind),
      content: (r.content ?? {}) as Record<string, unknown>,
      rendered_text: (r.rendered_text as string | null | undefined) ?? null,
      source_seq_lo: (r.source_seq_lo as number | null | undefined) ?? null,
      source_seq_hi: (r.source_seq_hi as number | null | undefined) ?? null,
      compact_from_send: (r.compact_from_send as number | null | undefined) ?? null,
      compact_to_send: (r.compact_to_send as number | null | undefined) ?? null,
      completed_through_send_index: (r.completed_through_send_index as number | null | undefined) ?? null,
      projector_version: Number(r.projector_version ?? 2),
      representation_kind: "projection",
      token_estimate: (r.token_estimate as number | null | undefined) ?? null,
      created_at: 0,
    });

    for (const c of doc.projection_render_cases) {
      if (c.mode === "accepts_version") {
        const rep = new ProjectedRepresentation({ version: Number(c.rep_version) });
        expect(rep.acceptsVersion(Number(c.row_version)), `projection.${c.id}`).toBe(c.expected_accepted);
      } else if (c.mode === "project_and_render") {
        const rep = new ProjectedRepresentation({
          maxChars: c.max_chars ?? 300,
          argMaxValueChars: c.arg_max_value_chars ?? 120,
          argMaxTotalChars: c.arg_max_total_chars ?? 240,
          maxToolsPerBatch: c.max_tools_per_batch ?? 16,
          renderConfig: toCamelRenderConfig(c.render_config),
        });
        const sendRows: SendMessageRecord[] = (expandMarkers(c.send_rows) as Record<string, unknown>[]).map(
          (sr) => ({
            seq: Number(sr.seq),
            role: String(sr.role),
            content: sr.content,
            toolCalls: (sr.tool_calls as Record<string, unknown>[] | null | undefined) ?? null,
            toolCallId: (sr.tool_call_id as string | null | undefined) ?? null,
            meta: (sr.meta as Record<string, unknown> | null | undefined) ?? null,
          }),
        );
        const projected = rep.projectSend(sendRows, { sendIndex: Number(c.send_index) });
        const projRows: ProjectMessageRow[] = projected.rows.map((pr) =>
          toProjRow({
            kind: pr.kind,
            send_index: Number(c.send_index),
            content: pr.content,
            rendered_text: pr.renderedText,
          }),
        );
        if (c.expected_projected_rows) {
          const comparable = projected.rows.map((pr) => ({
            kind: pr.kind,
            send_index: Number(c.send_index),
            content: pr.content,
            rendered_text: pr.renderedText,
          }));
          expect(comparable, `projection.${c.id}.rows`).toEqual(c.expected_projected_rows);
        }
        expect(rep.render(projRows), `projection.${c.id}.messages`).toEqual(c.expected_messages);
      } else if (c.mode === "render_rows") {
        const rep = new ProjectedRepresentation({
          maxChars: c.max_chars ?? 300,
          argMaxValueChars: c.arg_max_value_chars ?? 120,
          argMaxTotalChars: c.arg_max_total_chars ?? 240,
          maxToolsPerBatch: c.max_tools_per_batch ?? 16,
          renderConfig: toCamelRenderConfig(c.render_config),
        });
        const rows = (expandMarkers(c.rows) as Record<string, unknown>[]).map(toProjRow);
        expect(rep.render(rows), `projection.${c.id}.messages`).toEqual(c.expected_messages);
      }
    }

    for (const c of doc.sanitize_request_messages_cases) {
      const msgsIn = expandMarkers(c.messages) as Parameters<typeof sanitizeRequestMessagesList>[0];
      const res = sanitizeRequestMessagesList(msgsIn, {
        strict: Boolean(c.strict ?? false),
        targetModel: (c.target_model as string | null | undefined) ?? null,
      });
      expect(res, `sanitize.${c.id}`).toEqual(c.expected_messages);
      const res2 = sanitizeRequestMessagesList(msgsIn, {
        strict: Boolean(c.strict ?? false),
        targetModel: (c.target_model as string | null | undefined) ?? null,
      });
      expect(res2, `sanitize.${c.id}.deterministic`).toEqual(res);
    }

    for (const c of doc.request_repair_kind_cases) {
      expect(classifyRepairKind(c.status_code ?? null, String(c.detail ?? "")), `repair_kind.${c.id}`).toBe(
        c.expected_kind,
      );
    }
  });

  it("passes 100% of vectors/descriptor_validation.json", async () => {
    const doc = JSON.parse(readFileSync(join(SPEC_ROOT, "vectors/descriptor_validation.json"), "utf8"));
    for (const c of doc.cases) {
      const r = await sut.call("validate_entity", { entity: c.entity, params: c.params });
      if (c.expect_ok) {
        expect(r.ok, c.id).toBe(true);
      } else {
        expect(r.ok, c.id).toBe(false);
        expect((r.error as { code: string }).code, c.id).toBe(c.expected_error_code);
      }
    }
  });

  it("passes 100% of fold_stats_cases in vectors/projection_fold.json", async () => {
    const doc = JSON.parse(readFileSync(join(SPEC_ROOT, "vectors/projection_fold.json"), "utf8"));
    for (const c of doc.fold_stats_cases) {
      const r = await sut.call("fold_stats_case", c);
      expect(r.ok, c.id).toBe(true);
      if (c.scenario === "fold_stats_eviction_cap") {
        expect(r.result, c.id).toEqual({
          v: 3,
          sends: c.expected_sends,
          rows: c.expected_rows,
          tokens: c.expected_tokens,
          maximum: c.expected_maximum,
          dedup_len: c.expected_dedup_len,
        });
      } else {
        expect(r.result, c.id).toEqual(c.expected);
      }
    }
  });

  it("passes 100% of yaml_compile_cases & continuation_plan_cases in vectors/workflow_dag.json", async () => {
    const doc = JSON.parse(readFileSync(join(SPEC_ROOT, "vectors/workflow_dag.json"), "utf8"));
    for (const c of doc.yaml_compile_cases) {
      const r = await sut.call("compile_workflow_yaml", {
        yaml: c.yaml,
        ...(c.output_mode ? { output_mode: c.output_mode } : {}),
      });
      if (c.expect_ok) {
        expect(r.ok, `${c.id}: ${JSON.stringify(r)}`).toBe(true);
        const res = r.result as { name: string; agent_ids: string[]; contains_fileref: boolean };
        expect(res.name, c.id).toBe(c.expected_name);
        expect(res.agent_ids, c.id).toEqual(c.expected_agent_ids);
        if (c.expected_contains_fileref !== undefined) {
          expect(res.contains_fileref, c.id).toBe(c.expected_contains_fileref);
        }
      } else {
        expect(r.ok, c.id).toBe(false);
      }
    }
    for (const c of doc.continuation_plan_cases) {
      const r = await sut.call("plan_continuation", { spec: c.spec, node_id: c.node_id });
      if (c.expect_ok) {
        expect(r.ok, `${c.id}: ${JSON.stringify(r)}`).toBe(true);
        expect((r.result as { invalidated: string[] }).invalidated, c.id).toEqual(c.expected_invalidated);
      } else {
        expect(r.ok, c.id).toBe(false);
      }
    }
  });

  for (const { name: dialect, dsn: baseDsn } of dialects) {
    describe(`dialect: ${dialect}`, () => {
      const dsnFor = (tag: string) => (dialect === "sqlite" ? join(tmpDir, `${tag}.db`) : baseDsn);

      it("verifies spec DDL, unstamped store rejection, and PG text_pattern_ops check", async () => {
        const pref = `t18_${randomBytes(4).toString("hex")}_`;
        const dsn = dsnFor(`ddl_${pref}`);
        try {
          const pr = await sut.call("provision_schema", { dsn, table_prefix: pref });
          expect(pr.ok).toBe(true);
          const vr = await sut.call("verify_schema", { dsn, table_prefix: pref });
          expect(vr.ok).toBe(true);

          if (dialect === "postgres") {
            const db = await connectDatabase(dsn);
            try {
              await db.execute(`DROP INDEX ${pref}idx_runtime_state_key`);
              await db.execute(
                `CREATE INDEX ${pref}idx_runtime_state_key ON ${pref}session_runtime_state(state_key,session_id)`,
              );
            } finally {
              await db.close();
            }
            const bad = await sut.call("verify_schema", { dsn, table_prefix: pref });
            expect(bad.ok).toBe(false);
          }
        } finally {
          await dropPrefixed(dsn, dialect, pref);
        }

        const prefUn = `t18_${randomBytes(4).toString("hex")}_`;
        const dsnUn = dsnFor(`unstamp_${prefUn}`);
        try {
          const db = await connectDatabase(dsnUn);
          try {
            await db.execute(`CREATE TABLE ${prefUn}sessions (session_id VARCHAR(64) PRIMARY KEY)`);
          } finally {
            await db.close();
          }
          expect((await sut.call("provision_schema", { dsn: dsnUn, table_prefix: prefUn })).ok).toBe(false);
          expect((await sut.call("verify_schema", { dsn: dsnUn, table_prefix: prefUn })).ok).toBe(false);
        } finally {
          await dropPrefixed(dsnUn, dialect, prefUn);
        }
      });

      it("passes all 12 DDL CHECK constraint vectors", async () => {
        const doc = JSON.parse(readFileSync(join(SPEC_ROOT, "vectors/inbox_transitions.json"), "utf8"));
        for (const c of doc.ddl_check_cases) {
          const pref = `t18_${randomBytes(4).toString("hex")}_`;
          const dsn = dsnFor(`chk_${c.id}_${pref}`);
          try {
            const r = await sut.call("run_ddl_check_case", {
              dsn,
              table_prefix: pref,
              table: c.table,
              mutation: c.mutation,
            });
            expect(r.ok, `${dialect}.${c.id}`).toBe(true);
            expect((r.result as { rejected: boolean }).rejected, `${dialect}.${c.id}`).toBe(true);
          } finally {
            await dropPrefixed(dsn, dialect, pref);
          }
        }
      });

      it("passes all 10 inbox transition scenarios", async () => {
        const doc = JSON.parse(readFileSync(join(SPEC_ROOT, "vectors/inbox_transitions.json"), "utf8"));
        for (const c of doc.store_cases) {
          const pref = `t18_${randomBytes(4).toString("hex")}_`;
          const dsn = dsnFor(`inb_${c.id}_${pref}`);
          try {
            const r = await sut.call("run_inbox_case", { dsn, table_prefix: pref, scenario: c.scenario });
            expect(r.ok, `${dialect}.${c.id}: ${JSON.stringify(r)}`).toBe(true);
            expect((r.result as { passed: boolean }).passed).toBe(true);
          } finally {
            await dropPrefixed(dsn, dialect, pref);
          }
        }
      });

      it("passes all 6 lease fencing scenarios", async () => {
        const doc = JSON.parse(readFileSync(join(SPEC_ROOT, "vectors/lease_fencing.json"), "utf8"));
        for (const c of doc.cases) {
          const pref = `t18_${randomBytes(4).toString("hex")}_`;
          const dsn = dsnFor(`lse_${c.id}_${pref}`);
          try {
            const r = await sut.call("run_lease_case", { dsn, table_prefix: pref, scenario: c.scenario });
            expect(r.ok, `${dialect}.${c.id}: ${JSON.stringify(r)}`).toBe(true);
            expect((r.result as { passed: boolean }).passed).toBe(true);
          } finally {
            await dropPrefixed(dsn, dialect, pref);
          }
        }
      });

      it("passes all 4 projection_fold store_cases (including frozen 7/7/8 & 10/10/11 SQL budgets)", async () => {
        const doc = JSON.parse(readFileSync(join(SPEC_ROOT, "vectors/projection_fold.json"), "utf8"));
        for (const c of doc.store_cases) {
          const pref = `t18_${randomBytes(4).toString("hex")}_`;
          const dsn = dsnFor(`prj_${c.id}_${pref}`);
          try {
            const r = await sut.call("run_projection_case", {
              dsn,
              table_prefix: pref,
              dialect,
              scenario: c.scenario,
            });
            expect(r.ok, `${dialect}.${c.id}: ${JSON.stringify(r)}`).toBe(true);
            expect((r.result as { passed: boolean }).passed).toBe(true);
          } finally {
            await dropPrefixed(dsn, dialect, pref);
          }
        }
      });

      it("passes all 3 workflow_dag runtime_cases (3-node DAG, resume_run tail recompute, target_not_resumable)", async () => {
        const doc = JSON.parse(readFileSync(join(SPEC_ROOT, "vectors/workflow_dag.json"), "utf8"));
        for (const c of doc.runtime_cases) {
          const pref = `t18_${randomBytes(4).toString("hex")}_`;
          const dsn = dsnFor(`wf_${c.id}_${pref}`);
          try {
            const r = await sut.call("run_workflow_case", {
              dsn,
              table_prefix: pref,
              scenario: c.scenario,
            });
            expect(r.ok, `${dialect}.${c.id}: ${JSON.stringify(r)}`).toBe(true);
            expect((r.result as { passed: boolean }).passed).toBe(true);
          } finally {
            await dropPrefixed(dsn, dialect, pref);
          }
        }
      });
    });
  }
});
