import { parseDocument } from "yaml";
import { PowerLoopError } from "../canonical/errors.js";
import type {
  AgentNode,
  ForeachNode,
  LoopNode,
  ParallelNode,
  WhenCondition,
  WorkflowNode,
  WorkflowSpecDict,
} from "./spec.js";

export const DEFAULT_PREVIEW_LINES = 80;
export const FILEREF_RE = /@@FILEREF:([^[\]@]+)(\[[^\]]*\])?@@/g;
export const FILEREF_SLICE_RE = /^\[(?:(-?\d+)|(-?\d*):(-?\d*))\]$/;

const FILEREF_PREFIX = "@@FILEREF:";

/**
 * Neutralize template (`{{`) and file-reference (`@@FILEREF:`) markers both inside an untrusted
 * substituted value and across its left/right boundaries against neighboring text.
 * Plain values without dangerous sequences or boundary collisions remain byte-identical.
 */
export function guardSubstitutedValue(
  outTail: string,
  val: string,
  rest: string,
  escapeBraces = true,
): string {
  let safe = val.replaceAll("\0", "");
  if (escapeBraces) {
    safe = safe.replaceAll("{{", "{\0{");
  }
  safe = safe.replaceAll("@@", "@\0@");
  if (!safe) {
    if (
      (escapeBraces && outTail.endsWith("{") && rest.startsWith("{")) ||
      (outTail.endsWith("@") && rest.startsWith("@"))
    ) {
      return "\0";
    }
    for (let k = 1; k < FILEREF_PREFIX.length; k++) {
      if (outTail.endsWith(FILEREF_PREFIX.slice(0, k)) && rest.startsWith(FILEREF_PREFIX[k]!)) {
        return "\0";
      }
    }
    return "";
  }
  let needLeft =
    (escapeBraces && outTail.endsWith("{") && safe.startsWith("{")) ||
    (outTail.endsWith("@") && safe.startsWith("@")) ||
    outTail.endsWith(FILEREF_PREFIX);
  if (!needLeft) {
    for (let k = 1; k < FILEREF_PREFIX.length; k++) {
      if (outTail.endsWith(FILEREF_PREFIX.slice(0, k)) && safe.startsWith(FILEREF_PREFIX[k]!)) {
        needLeft = true;
        break;
      }
    }
  }
  let needRight =
    (escapeBraces && safe.endsWith("{") && rest.startsWith("{")) ||
    (safe.endsWith("@") && rest.startsWith("@"));
  if (!needRight) {
    for (let k = 1; k < FILEREF_PREFIX.length; k++) {
      if (safe.endsWith(FILEREF_PREFIX.slice(0, k)) && rest.startsWith(FILEREF_PREFIX[k]!)) {
        needRight = true;
        break;
      }
    }
  }
  return (needLeft ? "\0" : "") + safe + (needRight ? "\0" : "");
}

export function escapeWorkflowInputValue(val: string): string {
  return guardSubstitutedValue("", val, "", true);
}

/** Restore neutralized `inputs.*` and boundary sentinels after runtime template & `@@FILEREF:` expansion. */
export function unescapeWorkflowInputValue(text: string): string {
  return text.replaceAll("\0", "");
}

function replaceExprsGuarded(
  text: string,
  resolve: (full: string, rawInner: string) => { value: string; untrusted: boolean },
): string {
  const parts: string[] = [];
  let outTail = "";
  let pos = 0;
  for (const m of text.matchAll(EXPR_RE)) {
    const start = m.index ?? 0;
    const end = start + m[0].length;
    const lit = text.slice(pos, start);
    if (lit) {
      parts.push(lit);
      outTail = (outTail + lit).slice(-16);
    }
    const resolved = resolve(m[0], m[1] ?? "");
    const emitted = resolved.untrusted
      ? guardSubstitutedValue(outTail, resolved.value, text.slice(end), true)
      : resolved.value;
    if (emitted) {
      parts.push(emitted);
      outTail = (outTail + emitted).slice(-16);
    }
    pos = end;
  }
  if (pos < text.length) {
    parts.push(text.slice(pos));
  }
  return parts.join("");
}

const FANOUT_MAX_CONCURRENCY = 64;
const JOB_ID_RE = /^[A-Za-z_][\w-]*$/;
const IDENT_RE = /^[A-Za-z_]\w*$/;
const EXPR_RE = /\$\{\{(.+?)\}\}/gs;
const SLICE_RE = FILEREF_SLICE_RE;
const IF_CMP_RE =
  /^\$\{\{\s*(?<neg>!)?\s*needs\.(?<job>[A-Za-z_][\w-]*)\.outputs\.(?<key>[A-Za-z_]\w*)\s*(?<op>==|!=)\s*(?<lit>true|false|-?\d+(?:\.\d+)?|'[^']*'|"[^"]*")\s*\}\}$/;
const IF_BOOL_RE =
  /^\$\{\{\s*(?<neg>!)?\s*needs\.(?<job>[A-Za-z_][\w-]*)\.outputs\.(?<key>[A-Za-z_]\w*)\s*\}\}$/;

const GHA_FALSE_FRIENDS: Record<string, string> = {
  "runs-on": "This platform has no runner: jobs run in the session workspace. Remove 'runs-on'.",
  steps: "Each job is a single agent leaf with no 'steps' array. Use tools inside the job prompt/action.",
  run: "Direct shell 'run:' is unsupported; describe work in 'prompt:' or 'uses:'.",
  on: "Workflows are invoked explicitly by agents, not triggered by 'on:' events. Remove 'on:'.",
  env: "Environment variables are not injected via 'env:'; pass values through 'with:'.",
  container: "Custom 'container:' selection is unsupported.",
  services: "'services:' is unsupported.",
  permissions: "Tool permissions are controlled by action/job 'tools' allowlists, not 'permissions:'.",
  concurrency: "Concurrency is capped by platform max_concurrency, not YAML 'concurrency:'.",
};

const TOP_KEYS = new Set(["name", "inputs", "jobs", "timeout-minutes", "loops", "concurrency-scope"]);
const LOOP_KEYS = new Set(["jobs", "until", "max-iterations", "continue", "on-exhausted", "strategy"]);
const JOB_KEYS = new Set([
  "name",
  "uses",
  "prompt",
  "needs",
  "with",
  "continue-on-error",
  "retry",
  "fallback",
  "output-file",
  "strategy",
  "continuation",
  "tools",
  "role-mode",
  "skills",
  "outputs",
  "if",
  "thinking",
  "reason",
  "system-prompt-prefix",
  "system_prompt_prefix",
]);
const OUT_TYPES = new Set(["string", "number", "integer", "boolean", "array", "object"]);
const RETRY_TRIGGERS = new Set(["failed", "empty", "hit_round_limit"]);
const LOOP_OUTPUTS: Record<string, { type: string; description?: string }> = {
  converged: { type: "boolean", description: "Whether until held on final iteration" },
  iterations: { type: "integer", description: "Number of iterations run" },
  why: { type: "string", description: "Final until evaluation explanation" },
};
const LOOP_MATRIX_OUTPUTS: Record<string, { type: string; description?: string }> = {
  items: { type: "array", description: "Per-item loop results" },
};

export class WorkflowYamlError extends PowerLoopError {
  readonly code = "workflow.yaml_error";
  readonly problems: readonly string[];

  constructor(problems: readonly string[]) {
    const list = [...problems];
    const body = list.map((p) => `  - ${p}`).join("\n");
    super(`workflow YAML has ${list.length} problem(s):\n${body}`);
    this.name = "WorkflowYamlError";
    this.problems = list;
  }
}

export interface CompileWorkflowYamlOptions {
  outputMode?: "text" | "file";
  fileResolver?: (path: string) => string;
  /** Optional pre-collected per-path read/security errors so `check` aggregates every `uses: file:` failure in one pass. */
  fileErrors?: ReadonlyMap<string, string>;
  args?: Record<string, unknown>;
  /** Optional dependency-closed subset of job IDs to compile. */
  path?: readonly string[] | null;
}

interface ParsedJob {
  id: string;
  name: string;
  uses: string | null;
  prompt: string | null;
  needs: string[];
  withMap: Record<string, unknown>;
  continueOnError: boolean;
  retry: Record<string, unknown> | null;
  continuation: Record<string, unknown> | null;
  fallback: string | null;
  outputFile: string | null;
  outputs: Record<string, { type: string; description?: string }> | null;
  ifExpr: string | null;
  tools: string[] | null;
  skills: string[] | null;
  roleMode: string | null;
  reason: boolean | null;
  systemPromptPrefix: string | null;
  matrixVar: string | null;
  matrixItems: unknown[] | null;
  matrixFrom: string | null;
  maxParallel: number | null;
  loopId: string | null;
  loopMatrixVar: string | null;
  isLoop: boolean;
}

interface ParsedLoop {
  id: string;
  body: string[];
  until: string;
  maxIterations: number;
  continueNodes: string[] | null;
  onExhausted: "fail" | "continue";
  matrixVar: string | null;
  matrixItems: unknown[] | null;
  matrixFrom: string | null;
  maxParallel: number | null;
}

function outputPath(jobId: string): string {
  return `outputs/${jobId}.md`;
}

function formatWorkflowInputValue(v: unknown): string {
  return typeof v === "object" && v !== null ? JSON.stringify(v) : String(v);
}

function isSafeWorkspaceMdRelPath(relPath: string): boolean {
  if (!relPath || relPath.includes("\0")) return false;
  if (relPath.startsWith("@") && !relPath.startsWith("@workspace/")) {
    return false;
  }
  const normalized = relPath.startsWith("@workspace/") ? relPath.slice("@workspace/".length) : relPath;
  if (
    !normalized ||
    normalized.startsWith("/") ||
    normalized.startsWith("\\") ||
    normalized.startsWith("~") ||
    /^[A-Za-z]:/.test(normalized)
  ) {
    return false;
  }
  const segs = normalized.replaceAll("\\", "/").split("/");
  if (segs.some((s) => s === ".." || s === ".git")) {
    return false;
  }
  return normalized.toLowerCase().endsWith(".md");
}

function parseLiteral(lit: string): unknown {
  if (lit === "true") return true;
  if (lit === "false") return false;
  if ((lit.startsWith("'") && lit.endsWith("'")) || (lit.startsWith('"') && lit.endsWith('"'))) {
    return lit.slice(1, -1);
  }
  return Number(lit);
}

function validateOutputFilePath(rawPath: string, where: string, problems: string[]): string | null {
  const trimmed = rawPath.trim();
  if (!trimmed) {
    problems.push(`${where}: output-file must be a non-empty relative path`);
    return null;
  }
  if (
    trimmed.includes("\0") ||
    trimmed.includes("{{") ||
    trimmed.includes("@@FILEREF:") ||
    trimmed.startsWith("/") ||
    trimmed.startsWith("\\") ||
    trimmed.startsWith("~") ||
    /^[A-Za-z]:/.test(trimmed)
  ) {
    problems.push(`${where}: output-file '${trimmed}' must be a safe workspace-relative path`);
    return null;
  }
  const segments = trimmed.replaceAll("\\", "/").split("/");
  if (segments.some((s) => s === "..")) {
    problems.push(`${where}: output-file '${trimmed}' must not traverse parent directories ('..')`);
    return null;
  }
  return trimmed;
}

function resolveRawInputExprs(
  text: string,
  inputDefaults: Map<string, string>,
  where: string,
  problems: string[],
): string {
  return text.replace(EXPR_RE, (full, rawInner: string) => {
    const expr = rawInner.trim();
    const m = /^inputs\.([A-Za-z_][\w-]*)$/.exec(expr);
    if (!m) {
      problems.push(`${where}: only \${{ inputs.<key> }} is allowed here, got '${full}'`);
      return "";
    }
    const key = m[1]!;
    if (!inputDefaults.has(key)) {
      problems.push(`${where}: undeclared input '${key}' in '${full}'`);
      return "";
    }
    return inputDefaults.get(key)!;
  });
}

function parseRetryBlock(raw: unknown, where: string, problems: string[]): Record<string, unknown> | null {
  if (raw === undefined || raw === null) return null;
  if (typeof raw !== "object" || Array.isArray(raw)) {
    problems.push(`${where}.retry: must be a mapping`);
    return null;
  }
  const obj = raw as Record<string, unknown>;
  const allowed = new Set([
    "max-attempts",
    "max_attempts",
    "on",
    "backoff-s",
    "backoff_s",
    "backoff-factor",
    "backoff_factor",
  ]);
  for (const k of Object.keys(obj)) {
    if (!allowed.has(k)) {
      problems.push(`${where}.retry: unknown key '${k}'`);
    }
  }
  const rawMax = obj["max-attempts"] ?? obj.max_attempts ?? 1;
  const maxAttempts = Number(rawMax);
  if (!Number.isInteger(maxAttempts) || maxAttempts < 1 || maxAttempts > 5) {
    problems.push(`${where}.retry.max-attempts: must be an integer in 1..5`);
  }
  const out: Record<string, unknown> = {
    max_attempts: Number.isInteger(maxAttempts) ? Math.min(5, Math.max(1, maxAttempts)) : 1,
  };
  if (obj.on !== undefined) {
    const list = typeof obj.on === "string" ? [obj.on] : Array.isArray(obj.on) ? obj.on : null;
    if (!list?.every((x) => typeof x === "string" && RETRY_TRIGGERS.has(x))) {
      problems.push(`${where}.retry.on: must be a list of ${[...RETRY_TRIGGERS].join(", ")}`);
    } else {
      out.on = [...list];
    }
  }
  const rawBackoff = obj["backoff-s"] ?? obj.backoff_s;
  if (rawBackoff !== undefined) {
    const b = Number(rawBackoff);
    if (!Number.isFinite(b) || b < 0) {
      problems.push(`${where}.retry.backoff-s: must be a non-negative number`);
    } else {
      out.backoff_s = b;
    }
  }
  const rawFactor = obj["backoff-factor"] ?? obj.backoff_factor;
  if (rawFactor !== undefined) {
    const f = Number(rawFactor);
    if (!Number.isFinite(f) || f < 1 || f > 10) {
      problems.push(`${where}.retry.backoff-factor: must be a number in 1..10`);
    } else {
      out.backoff_factor = f;
    }
  }
  return out;
}

function parseContinuationBlock(
  raw: unknown,
  where: string,
  problems: string[],
): Record<string, unknown> | null {
  if (raw === undefined || raw === null) return null;
  if (typeof raw !== "object" || Array.isArray(raw)) {
    problems.push(`${where}.continuation: must be a mapping`);
    return null;
  }
  const obj = raw as Record<string, unknown>;
  const allowed = new Set(["max-continuations", "max_continuations", "extra-rounds", "extra_rounds", "gate"]);
  for (const k of Object.keys(obj)) {
    if (!allowed.has(k)) {
      problems.push(`${where}.continuation: unknown key '${k}'`);
    }
  }
  const rawMax = obj["max-continuations"] ?? obj.max_continuations ?? 1;
  const maxCont = Number(rawMax);
  if (!Number.isInteger(maxCont) || maxCont < 1 || maxCont > 3) {
    problems.push(`${where}.continuation.max-continuations: must be an integer in 1..3`);
  }
  const rawExtra = obj["extra-rounds"] ?? obj.extra_rounds ?? 8;
  const extraRounds = Number(rawExtra);
  if (!Number.isInteger(extraRounds) || extraRounds < 1 || extraRounds > 50) {
    problems.push(`${where}.continuation.extra-rounds: must be an integer in 1..50`);
  }
  const gate = obj.gate === undefined ? "todo_remaining" : String(obj.gate);
  if (gate !== "todo_remaining" && gate !== "always") {
    problems.push(`${where}.continuation.gate: must be 'todo_remaining' or 'always'`);
  }
  return {
    max_continuations: Number.isInteger(maxCont) ? Math.min(3, Math.max(1, maxCont)) : 1,
    extra_rounds: Number.isInteger(extraRounds) ? Math.min(50, Math.max(1, extraRounds)) : 8,
    gate,
  };
}

function interpolateInputs(
  text: string,
  inputDefaults: Map<string, string>,
  where: string,
  problems: string[],
): string {
  return replaceExprsGuarded(text, (full, rawInner) => {
    const expr = rawInner.trim();
    const m = /^inputs\.([A-Za-z_][\w-]*)$/.exec(expr);
    if (!m) {
      problems.push(
        `${where}: role prompt may only reference \${{ inputs.<key> }}, got '${full}'. Pass upstream needs.* or matrix.* through 'with:'.`,
      );
      return { value: full, untrusted: false };
    }
    const key = m[1]!;
    if (!inputDefaults.has(key)) {
      problems.push(`${where}: undeclared input '${key}' in '${full}'`);
      return { value: full, untrusted: false };
    }
    return { value: inputDefaults.get(key)!, untrusted: true };
  });
}

function resolveWithValue(
  rawVal: unknown,
  job: ParsedJob,
  allJobs: Map<string, ParsedJob>,
  inputDefaults: Map<string, string>,
  outputMode: "text" | "file",
  where: string,
  problems: string[],
): string {
  if (typeof rawVal !== "string") {
    return String(rawVal ?? "");
  }
  return replaceExprsGuarded(rawVal, (full, rawInner) => {
    const expr = rawInner.trim();
    const inMatch = /^inputs\.([A-Za-z_][\w-]*)$/.exec(expr);
    if (inMatch) {
      const k = inMatch[1]!;
      if (!inputDefaults.has(k)) {
        problems.push(`${where}: undeclared input '${k}'`);
        return { value: full, untrusted: false };
      }
      return { value: inputDefaults.get(k)!, untrusted: true };
    }

    if (expr === "loop.iteration") {
      if (!job.loopId) {
        problems.push(`${where}: \${{ loop.iteration }} may only be used inside a loop job`);
        return { value: full, untrusted: false };
      }
      return { value: "{{loop_iteration}}", untrusted: false };
    }

    const matMatch = /^matrix\.([A-Za-z_]\w*)$/.exec(expr);
    if (matMatch) {
      const mvar = job.matrixVar ?? job.loopMatrixVar;
      if (mvar !== matMatch[1]) {
        problems.push(`${where}: matrix variable '${matMatch[1]}' not declared in strategy.matrix`);
        return { value: full, untrusted: false };
      }
      return { value: `{{${matMatch[1]}}}`, untrusted: false };
    }

    // Structured output: needs.<job>.outputs.<key>
    const outFieldMatch = /^needs\.([A-Za-z_][\w-]*)\.outputs\.([A-Za-z_]\w*)$/.exec(expr);
    if (outFieldMatch) {
      const depId = outFieldMatch[1]!;
      const fieldKey = outFieldMatch[2]!;
      if (!job.needs.includes(depId)) {
        problems.push(`${where}: '${depId}' must be listed in job '${job.id}'.needs`);
        return { value: full, untrusted: false };
      }
      const dep = allJobs.get(depId);
      if (!dep?.outputs || !Object.hasOwn(dep.outputs, fieldKey)) {
        problems.push(`${where}: job '${depId}' does not declare output '${fieldKey}'`);
        return { value: full, untrusted: false };
      }
      return { value: `{{${depId}.${fieldKey}}}`, untrusted: false };
    }

    // File output: needs.<job>.output or needs.<job>.output[lo:hi]
    const fileMatch = /^needs\.([A-Za-z_][\w-]*)\.output(\[[^\]]*\])?$/.exec(expr);
    if (fileMatch) {
      const depId = fileMatch[1]!;
      const slice = fileMatch[2] ?? "";
      if (outputMode !== "file") {
        problems.push(
          `${where}: file output reference '${full}' is forbidden in output_mode='text'; use output_mode='file' or structured outputs.`,
        );
        return { value: full, untrusted: false };
      }
      if (!job.needs.includes(depId)) {
        problems.push(`${where}: '${depId}' must be listed in job '${job.id}'.needs`);
        return { value: full, untrusted: false };
      }
      const dep = allJobs.get(depId);
      if (dep?.isLoop) {
        problems.push(`${where}: loop '${depId}' has no single output file; reference a job or outputs.*`);
        return { value: full, untrusted: false };
      }
      if (dep?.matrixVar || dep?.loopMatrixVar) {
        problems.push(
          `${where}: matrix job '${depId}' produces one file per iteration and has no single .output`,
        );
        return { value: full, untrusted: false };
      }
      if (slice && !SLICE_RE.test(slice)) {
        problems.push(`${where}: invalid line slice '${slice}' (empty or step slicing is forbidden)`);
        return { value: full, untrusted: false };
      }
      const path = dep?.outputFile ?? outputPath(depId);
      return { value: `@@FILEREF:${path}${slice}@@`, untrusted: false };
    }

    problems.push(`${where}: unsupported expression '${full}'`);
    return { value: full, untrusted: false };
  });
}

function compileIfExpr(
  rawIf: string,
  job: ParsedJob,
  allJobs: Map<string, ParsedJob>,
  problems: string[],
  whereOverride?: string,
): WhenCondition | null {
  const where = whereOverride ?? `jobs.${job.id}.if`;
  const trimmed = rawIf.trim();
  const cmpMatch = IF_CMP_RE.exec(trimmed);
  const boolMatch = cmpMatch ? null : IF_BOOL_RE.exec(trimmed);
  const m = cmpMatch ?? boolMatch;
  if (!m?.groups) {
    problems.push(`${where}: unsupported condition '${rawIf}'`);
    return null;
  }
  const depId = m.groups.job!;
  const key = m.groups.key!;
  if (!job.needs.includes(depId)) {
    problems.push(`${where}: '${depId}' must be listed in needs`);
    return null;
  }
  const dep = allJobs.get(depId);
  if (!dep?.outputs || !Object.hasOwn(dep.outputs, key)) {
    problems.push(`${where}: job '${depId}' does not declare output '${key}'`);
    return null;
  }
  const ref = `${depId}.${key}`;
  if (cmpMatch?.groups?.op) {
    let op: "eq" | "ne" = cmpMatch.groups.op === "==" ? "eq" : "ne";
    if (cmpMatch.groups.neg) {
      op = op === "eq" ? "ne" : "eq";
    }
    return { ref, op, value: parseLiteral(cmpMatch.groups.lit!) };
  }
  return { ref, op: boolMatch?.groups?.neg ? "falsy" : "truthy" };
}

/**
 * Compile GitHub Actions-style YAML 1.2 workflow text into a normalized `WorkflowSpecDict`.
 * Aggregates all validation problems into a single `WorkflowYamlError`.
 */
export function compileWorkflowYaml(
  yamlText: string,
  options: CompileWorkflowYamlOptions = {},
): WorkflowSpecDict {
  const outputMode = options.outputMode ?? "text";
  if (outputMode !== "text" && outputMode !== "file") {
    throw new WorkflowYamlError([`invalid output_mode '${outputMode}' (expected 'text' or 'file')`]);
  }

  // Strict YAML 1.2 (schema: "core", uniqueKeys: true) — duplicate keys fail, NO/yes/on/off stay strings!
  const doc = parseDocument(yamlText, { schema: "core", uniqueKeys: true, strict: true });
  if (doc.errors.length > 0) {
    throw new WorkflowYamlError(doc.errors.map((e) => e.message));
  }
  const raw = doc.toJS() as unknown;
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    throw new WorkflowYamlError(["top-level YAML document must be a mapping"]);
  }
  const rootObj = raw as Record<string, unknown>;
  const problems: string[] = [];

  for (const key of Object.keys(rootObj)) {
    if (Object.hasOwn(GHA_FALSE_FRIENDS, key)) {
      problems.push(`top-level '${key}': ${GHA_FALSE_FRIENDS[key]}`);
    } else if (!TOP_KEYS.has(key)) {
      problems.push(`unknown top-level key '${key}'`);
    }
  }

  const name = typeof rootObj.name === "string" && rootObj.name.trim() ? rootObj.name.trim() : "";
  if (!name) problems.push("top-level 'name' is required and must be a non-empty string");

  let timeoutS: number | null = null;
  if (rootObj["timeout-minutes"] !== undefined) {
    const tm = Number(rootObj["timeout-minutes"]);
    if (!Number.isFinite(tm) || tm <= 0) {
      problems.push("top-level 'timeout-minutes' must be a positive number");
    } else {
      timeoutS = Math.trunc(tm * 60);
    }
  }

  // Parse declared inputs
  const inputDefaults = new Map<string, string>();
  const requiredInputs = new Set<string>();
  if (rootObj.inputs !== undefined) {
    if (!rootObj.inputs || typeof rootObj.inputs !== "object" || Array.isArray(rootObj.inputs)) {
      problems.push("top-level 'inputs' must be a mapping");
    } else {
      for (const [k, v] of Object.entries(rootObj.inputs as Record<string, unknown>)) {
        if (!JOB_ID_RE.test(k)) {
          problems.push(`inputs.${k}: invalid input identifier`);
          continue;
        }
        const isObj = v !== null && typeof v === "object" && !Array.isArray(v);
        const hasDefault = isObj
          ? Object.hasOwn(v as Record<string, unknown>, "default") &&
            (v as Record<string, unknown>).default != null
          : v != null;
        if (hasDefault) {
          const defVal = isObj ? (v as Record<string, unknown>).default : v;
          inputDefaults.set(k, formatWorkflowInputValue(defVal));
        } else {
          requiredInputs.add(k);
          inputDefaults.set(k, "");
        }
      }
    }
  }
  if (options.args) {
    for (const [k, v] of Object.entries(options.args)) {
      if (v != null) {
        requiredInputs.delete(k);
        inputDefaults.set(k, formatWorkflowInputValue(v));
      }
    }
  }
  for (const missing of requiredInputs) {
    problems.push(`inputs.${missing}: missing required input (no default and not provided in args)`);
  }

  // Parse jobs
  const rawJobs = rootObj.jobs;
  if (
    !rawJobs ||
    typeof rawJobs !== "object" ||
    Array.isArray(rawJobs) ||
    Object.keys(rawJobs).length === 0
  ) {
    problems.push("top-level 'jobs' must be a non-empty mapping");
    throw new WorkflowYamlError(problems);
  }

  const jobs = new Map<string, ParsedJob>();
  for (const [jobId, rawJob] of Object.entries(rawJobs as Record<string, unknown>)) {
    const where = `jobs.${jobId}`;
    if (!JOB_ID_RE.test(jobId)) {
      problems.push(`${where}: invalid job id (must match /^[A-Za-z_][\\w-]*$/)`);
      continue;
    }
    if (!rawJob || typeof rawJob !== "object" || Array.isArray(rawJob)) {
      problems.push(`${where}: job definition must be a mapping`);
      continue;
    }
    const jObj = rawJob as Record<string, unknown>;
    for (const k of Object.keys(jObj)) {
      if (Object.hasOwn(GHA_FALSE_FRIENDS, k)) {
        problems.push(`${where}.${k}: ${GHA_FALSE_FRIENDS[k]}`);
      } else if (!JOB_KEYS.has(k)) {
        problems.push(`${where}: unknown job key '${k}'`);
      }
    }

    const hasUses = typeof jObj.uses === "string" && jObj.uses.trim().length > 0;
    const hasPrompt = typeof jObj.prompt === "string" && jObj.prompt.trim().length > 0;
    if (hasUses && hasPrompt) {
      problems.push(`${where}: define either 'uses' or 'prompt', not both`);
    } else if (!hasUses && !hasPrompt) {
      problems.push(`${where}: must define either 'uses' or 'prompt'`);
    }

    const uses = hasUses ? String(jObj.uses).trim() : null;
    if (uses && !uses.startsWith("skill:") && !uses.startsWith("file:")) {
      problems.push(`${where}.uses: must start with 'file:' (or use inline 'prompt:')`);
    }
    if (uses?.startsWith("skill:")) {
      problems.push(
        `${where}.uses: '${uses}' is not supported; use inline 'prompt:' or a workspace Markdown charter via 'uses: file:<path>.md'.`,
      );
    }
    if (uses?.startsWith("file:")) {
      const relPath = uses.slice("file:".length).trim();
      const normalizedRel = relPath.startsWith("@workspace/") ? relPath.slice("@workspace/".length) : relPath;
      if (!relPath || !normalizedRel) {
        problems.push(`${where}.uses: 'file:' requires a workspace-relative .md path`);
      } else if (
        relPath.includes("\0") ||
        (relPath.startsWith("@") && !relPath.startsWith("@workspace/")) ||
        normalizedRel.startsWith("/") ||
        normalizedRel.startsWith("\\") ||
        normalizedRel.startsWith("~") ||
        /^[A-Za-z]:/.test(normalizedRel) ||
        normalizedRel
          .replaceAll("\\", "/")
          .split("/")
          .some((s) => s === ".." || s === ".git")
      ) {
        problems.push(
          `${where}.uses: file reference '${relPath}' escapes workspace or targets forbidden path`,
        );
      } else if (!normalizedRel.toLowerCase().endsWith(".md")) {
        problems.push(`${where}.uses: file reference '${relPath}' must be a Markdown (.md) file`);
      }
    }

    let needs: string[] = [];
    if (jObj.needs !== undefined) {
      if (typeof jObj.needs === "string") {
        needs = [jObj.needs.trim()];
      } else if (Array.isArray(jObj.needs)) {
        needs = jObj.needs.map((n) => String(n).trim());
      } else {
        problems.push(`${where}.needs: must be a string or list of job IDs`);
      }
    }

    let withMap: Record<string, unknown> = {};
    if (jObj.with !== undefined) {
      if (!jObj.with || typeof jObj.with !== "object" || Array.isArray(jObj.with)) {
        problems.push(`${where}.with: must be a mapping`);
      } else {
        withMap = { ...(jObj.with as Record<string, unknown>) };
      }
    }

    let outputFile: string | null = null;
    if (jObj["output-file"] !== undefined) {
      if (outputMode !== "file") {
        problems.push(`${where}.output-file: forbidden in output_mode='text'`);
      } else {
        const resolvedPath = resolveRawInputExprs(
          String(jObj["output-file"]),
          inputDefaults,
          `${where}.output-file`,
          problems,
        );
        outputFile = validateOutputFilePath(resolvedPath, `${where}.output-file`, problems);
      }
    } else if (outputMode === "file") {
      outputFile = outputPath(jobId);
    }

    let outputs: Record<string, { type: string; description?: string }> | null = null;
    if (jObj.outputs !== undefined) {
      if (!jObj.outputs || typeof jObj.outputs !== "object" || Array.isArray(jObj.outputs)) {
        problems.push(`${where}.outputs: must be a mapping`);
      } else {
        const outMap: Record<string, { type: string; description?: string }> = Object.create(null);
        for (const [ok, ov] of Object.entries(jObj.outputs as Record<string, unknown>)) {
          if (!IDENT_RE.test(ok) || ok === "__proto__" || ok === "constructor" || ok === "prototype") {
            problems.push(`${where}.outputs.${ok}: invalid output key`);
            continue;
          }
          const spec =
            typeof ov === "string"
              ? { type: ov }
              : ov && typeof ov === "object" && !Array.isArray(ov)
                ? (ov as Record<string, unknown>)
                : {};
          const typ = String(spec.type ?? "string");
          if (!OUT_TYPES.has(typ)) {
            problems.push(`${where}.outputs.${ok}: invalid type '${typ}'`);
            continue;
          }
          outMap[ok] =
            typeof spec.description === "string"
              ? { type: typ, description: spec.description }
              : { type: typ };
        }
        outputs = outMap;
      }
    }

    let matrixVar: string | null = null;
    let matrixItems: unknown[] | null = null;
    let matrixFrom: string | null = null;
    let maxParallel: number | null = null;
    if (jObj.strategy !== undefined) {
      if (!jObj.strategy || typeof jObj.strategy !== "object" || Array.isArray(jObj.strategy)) {
        problems.push(`${where}.strategy: must be a mapping`);
      } else {
        const strat = jObj.strategy as Record<string, unknown>;
        if (typeof strat["max-parallel"] === "number") {
          maxParallel = Math.max(1, Math.trunc(strat["max-parallel"]));
        }
        if (strat.matrix && typeof strat.matrix === "object" && !Array.isArray(strat.matrix)) {
          const entries = Object.entries(strat.matrix as Record<string, unknown>);
          if (entries.length !== 1) {
            problems.push(`${where}.strategy.matrix: must define exactly 1 variable`);
          } else {
            const [mVar, mVal] = entries[0]!;
            matrixVar = mVar;
            if (Array.isArray(mVal)) {
              matrixItems = [...mVal];
            } else if (typeof mVal === "string") {
              const mm = /^\$\{\{\s*needs\.([A-Za-z_][\w-]*)\.outputs\.([A-Za-z_]\w*)\s*\}\}$/.exec(
                mVal.trim(),
              );
              if (mm) {
                const depId = mm[1]!;
                if (!needs.includes(depId)) {
                  problems.push(`${where}.strategy.matrix.${mVar}: '${depId}' must be listed in needs`);
                } else {
                  matrixFrom = `${depId}.${mm[2]}`;
                }
              } else {
                problems.push(
                  `${where}.strategy.matrix.${mVar}: must be a list or \${{ needs.<job>.outputs.<key> }}`,
                );
              }
            } else {
              problems.push(
                `${where}.strategy.matrix.${mVar}: must be a list or \${{ needs.<job>.outputs.<key> }}`,
              );
            }
          }
        }
      }
    }

    const reasonVal =
      typeof jObj.reason === "boolean"
        ? jObj.reason
        : typeof jObj.thinking === "boolean"
          ? jObj.thinking
          : null;

    let ifExpr: string | null = null;
    if (jObj.if !== undefined) {
      if (typeof jObj.if !== "string" || !jObj.if.trim()) {
        problems.push(`${where}.if: must be a non-empty \${{ ... }} condition string`);
      } else {
        ifExpr = jObj.if;
      }
    }

    const retry = parseRetryBlock(jObj.retry, where, problems);
    const continuation = parseContinuationBlock(jObj.continuation, where, problems);
    let fallback: string | null = null;
    if (jObj.fallback !== undefined && jObj.fallback !== null) {
      if (typeof jObj.fallback !== "string" || !jObj.fallback.trim()) {
        problems.push(`${where}.fallback: must be a non-empty job id string`);
      } else {
        fallback = jObj.fallback.trim();
      }
    }

    jobs.set(jobId, {
      id: jobId,
      name: typeof jObj.name === "string" && jObj.name.trim() ? jObj.name.trim() : jobId,
      uses,
      prompt: hasPrompt ? String(jObj.prompt) : null,
      needs,
      withMap,
      continueOnError: jObj["continue-on-error"] === true,
      retry,
      continuation,
      fallback,
      outputFile,
      outputs,
      ifExpr,
      tools: Array.isArray(jObj.tools) ? jObj.tools.map(String) : null,
      skills: Array.isArray(jObj.skills) ? jObj.skills.map(String) : null,
      roleMode: typeof jObj["role-mode"] === "string" ? jObj["role-mode"] : null,
      reason: reasonVal,
      systemPromptPrefix:
        typeof jObj["system-prompt-prefix"] === "string"
          ? jObj["system-prompt-prefix"]
          : typeof jObj.system_prompt_prefix === "string"
            ? jObj.system_prompt_prefix
            : null,
      matrixVar,
      matrixItems,
      matrixFrom,
      maxParallel,
      loopId: null,
      loopMatrixVar: null,
      isLoop: false,
    });
  }

  // Parse optional top-level `loops:` (Spec 06)
  const loops = new Map<string, ParsedLoop>();
  if (rootObj.loops !== undefined && rootObj.loops !== null) {
    if (typeof rootObj.loops !== "object" || Array.isArray(rootObj.loops)) {
      problems.push("top-level 'loops' must be a mapping");
    } else {
      for (const [loopId, rawLoop] of Object.entries(rootObj.loops as Record<string, unknown>)) {
        const where = `loops.${loopId}`;
        if (!JOB_ID_RE.test(loopId)) {
          problems.push(`${where}: invalid loop id`);
          continue;
        }
        if (jobs.has(loopId)) {
          problems.push(`${where}: loop id '${loopId}' collides with an existing job id`);
          continue;
        }
        if (!rawLoop || typeof rawLoop !== "object" || Array.isArray(rawLoop)) {
          problems.push(`${where}: loop definition must be a mapping`);
          continue;
        }
        const lObj = rawLoop as Record<string, unknown>;
        for (const lk of Object.keys(lObj)) {
          if (!LOOP_KEYS.has(lk)) {
            problems.push(`${where}: unknown loop key '${lk}'`);
          }
        }
        const bodyList = Array.isArray(lObj.jobs)
          ? lObj.jobs.map((x) => String(x).trim()).filter(Boolean)
          : [];
        if (bodyList.length === 0) {
          problems.push(`${where}.jobs: must be a non-empty list of job IDs`);
          continue;
        }
        for (const bj of bodyList) {
          const member = jobs.get(bj);
          if (!member) {
            problems.push(`${where}.jobs: unknown job '${bj}'`);
          } else if (member.loopId && member.loopId !== loopId) {
            problems.push(`${where}.jobs: job '${bj}' already belongs to loop '${member.loopId}'`);
          }
        }
        const until = typeof lObj.until === "string" && lObj.until.trim() ? lObj.until.trim() : "";
        if (!until) {
          problems.push(`${where}.until: must be a non-empty \${{ ... }} condition string`);
        }
        const rawMaxIter = lObj["max-iterations"] === undefined ? 3 : Number(lObj["max-iterations"]);
        if (!Number.isInteger(rawMaxIter) || rawMaxIter < 1 || rawMaxIter > 10) {
          problems.push(`${where}.max-iterations: must be an integer in 1..10`);
        }
        const rawOnExh = lObj["on-exhausted"] === undefined ? "fail" : lObj["on-exhausted"];
        if (rawOnExh !== "fail" && rawOnExh !== "continue") {
          problems.push(`${where}.on-exhausted: must be 'fail' or 'continue'`);
        }
        let continueNodes: string[] | null = null;
        if (lObj.continue !== undefined) {
          if (!Array.isArray(lObj.continue)) {
            problems.push(`${where}.continue: must be a list of job IDs in this loop`);
          } else {
            continueNodes = lObj.continue.map((x) => String(x).trim()).filter(Boolean);
            for (const cn of continueNodes) {
              if (!bodyList.includes(cn)) {
                problems.push(`${where}.continue: '${cn}' is not in loop '${loopId}'.jobs`);
              }
            }
          }
        }
        let lMatrixVar: string | null = null;
        let lMatrixItems: unknown[] | null = null;
        let lMatrixFrom: string | null = null;
        let lMaxParallel: number | null = null;
        if (lObj.strategy !== undefined) {
          if (!lObj.strategy || typeof lObj.strategy !== "object" || Array.isArray(lObj.strategy)) {
            problems.push(`${where}.strategy: must be a mapping`);
          } else {
            const strat = lObj.strategy as Record<string, unknown>;
            if (typeof strat["max-parallel"] === "number") {
              lMaxParallel = Math.max(1, Math.trunc(strat["max-parallel"]));
            }
            if (strat.matrix && typeof strat.matrix === "object" && !Array.isArray(strat.matrix)) {
              const entries = Object.entries(strat.matrix as Record<string, unknown>);
              if (entries.length !== 1) {
                problems.push(`${where}.strategy.matrix: must define exactly 1 variable`);
              } else {
                const [mVar, mVal] = entries[0]!;
                lMatrixVar = mVar;
                if (Array.isArray(mVal)) {
                  lMatrixItems = [...mVal];
                } else if (typeof mVal === "string") {
                  const mm = /^\$\{\{\s*needs\.([A-Za-z_][\w-]*)\.outputs\.([A-Za-z_]\w*)\s*\}\}$/.exec(
                    mVal.trim(),
                  );
                  if (mm) {
                    lMatrixFrom = `${mm[1]}.${mm[2]}`;
                  } else {
                    problems.push(
                      `${where}.strategy.matrix.${mVar}: must be a list or \${{ needs.<job>.outputs.<key> }}`,
                    );
                  }
                } else {
                  problems.push(
                    `${where}.strategy.matrix.${mVar}: must be a list or \${{ needs.<job>.outputs.<key> }}`,
                  );
                }
              }
            }
          }
        }
        for (const bj of bodyList) {
          const member = jobs.get(bj);
          if (member) {
            member.loopId = loopId;
            if (lMatrixVar) member.loopMatrixVar = lMatrixVar;
          }
        }
        loops.set(loopId, {
          id: loopId,
          body: bodyList,
          until,
          maxIterations: Number.isInteger(rawMaxIter) ? Math.min(10, Math.max(1, rawMaxIter)) : 3,
          continueNodes,
          onExhausted: rawOnExh === "continue" ? "continue" : "fail",
          matrixVar: lMatrixVar,
          matrixItems: lMatrixItems,
          matrixFrom: lMatrixFrom,
          maxParallel: lMaxParallel,
        });
        jobs.set(loopId, {
          id: loopId,
          name: loopId,
          uses: null,
          prompt: null,
          needs: [...bodyList],
          withMap: {},
          continueOnError: false,
          retry: null,
          continuation: null,
          fallback: null,
          outputFile: null,
          outputs: lMatrixVar ? LOOP_MATRIX_OUTPUTS : LOOP_OUTPUTS,
          ifExpr: null,
          tools: null,
          skills: null,
          roleMode: null,
          reason: null,
          systemPromptPrefix: null,
          matrixVar: null,
          matrixItems: null,
          matrixFrom: null,
          maxParallel: null,
          loopId: null,
          loopMatrixVar: null,
          isLoop: true,
        });
      }
    }
  }

  // Validate fallback jobs and exclude them from top-level DAG waves
  const fallbackIds = new Set<string>();
  const fallbackOwners = new Map<string, string>();
  for (const job of jobs.values()) {
    if (!job.fallback) continue;
    const target = jobs.get(job.fallback);
    if (!target) {
      problems.push(`jobs.${job.id}.fallback: unknown fallback job '${job.fallback}'`);
      continue;
    }
    if (job.fallback === job.id) {
      problems.push(`jobs.${job.id}.fallback: job cannot fall back to itself`);
      continue;
    }
    const prevOwner = fallbackOwners.get(job.fallback);
    if (prevOwner && prevOwner !== job.id) {
      problems.push(
        `jobs.${job.id}.fallback: fallback job '${job.fallback}' is already used by job '${prevOwner}' (each fallback job must be unique)`,
      );
      continue;
    }
    if (target.isLoop || target.loopId) {
      problems.push(`jobs.${job.id}.fallback: cannot target loop or loop member '${job.fallback}'`);
      continue;
    }
    if (target.fallback) {
      problems.push(
        `jobs.${job.id}.fallback: fallback job '${job.fallback}' cannot declare its own fallback`,
      );
      continue;
    }
    if (target.needs.length > 0) {
      problems.push(`jobs.${job.id}.fallback: fallback job '${job.fallback}' cannot declare needs`);
      continue;
    }
    for (const other of jobs.values()) {
      if (!other.isLoop && other.needs.includes(job.fallback)) {
        problems.push(
          `jobs.${other.id}.needs: cannot depend on fallback job '${job.fallback}' (not in main DAG)`,
        );
        break;
      }
    }
    fallbackOwners.set(job.fallback, job.id);
    fallbackIds.add(job.fallback);
  }

  const graphId = (jid: string): string => jobs.get(jid)?.loopId ?? jid;
  const topoSortWaves = (
    nodeIds: readonly string[],
    depsOf: (id: string) => readonly string[],
    label: string,
  ): string[][] => {
    const idSet = new Set(nodeIds);
    const inDeg = new Map<string, number>();
    const children = new Map<string, string[]>();
    for (const id of nodeIds) {
      inDeg.set(id, 0);
      children.set(id, []);
    }
    for (const id of nodeIds) {
      for (const dep of new Set(depsOf(id))) {
        if (!idSet.has(dep) || dep === id) continue;
        inDeg.set(id, (inDeg.get(id) ?? 0) + 1);
        children.get(dep)!.push(id);
      }
    }
    const out: string[][] = [];
    let ready = nodeIds.filter((id) => inDeg.get(id) === 0);
    let visited = 0;
    while (ready.length > 0) {
      out.push(ready);
      visited += ready.length;
      const nextReady: string[] = [];
      for (const id of ready) {
        for (const child of children.get(id) ?? []) {
          const deg = (inDeg.get(child) ?? 1) - 1;
          inDeg.set(child, deg);
          if (deg === 0) nextReady.push(child);
        }
      }
      ready = nextReady;
    }
    if (visited < nodeIds.length) {
      const cyclic = nodeIds.filter((id) => (inDeg.get(id) ?? 0) > 0);
      problems.push(`${label}dependency cycle detected involving job(s): ${cyclic.join(", ")}`);
    }
    return out;
  };

  // Validate needs references across all jobs
  for (const [id, job] of jobs.entries()) {
    if (job.isLoop) continue;
    for (const dep of job.needs) {
      if (!jobs.has(dep)) {
        problems.push(`jobs.${id}.needs: unknown job '${dep}'`);
      } else if (dep === id) {
        problems.push(`jobs.${id}.needs: job cannot depend on itself`);
      } else if (job.loopId && dep === job.loopId) {
        problems.push(`jobs.${id}.needs: job inside loop '${job.loopId}' cannot depend on the loop itself`);
      }
    }
  }

  // Build outer DAG (loops replace their member jobs; fallback jobs excluded)
  const outerIds: string[] = [];
  const outerDeps = new Map<string, string[]>();
  for (const [id, job] of jobs.entries()) {
    if (fallbackIds.has(id) || job.loopId) continue;
    outerIds.push(id);
    if (job.isLoop) {
      const lp = loops.get(id)!;
      const extDeps: string[] = [];
      for (const bj of lp.body) {
        for (const dep of jobs.get(bj)?.needs ?? []) {
          const dj = jobs.get(dep);
          if (dj && dj.loopId !== id) {
            extDeps.push(graphId(dep));
          }
        }
      }
      if (lp.matrixFrom) {
        const src = lp.matrixFrom.split(".", 1)[0]!;
        if (!jobs.has(src)) {
          problems.push(`loops.${id}.strategy.matrix: unknown upstream job '${src}'`);
        } else {
          extDeps.push(graphId(src));
        }
      }
      outerDeps.set(id, [...new Set(extDeps.filter((d) => d !== id))]);
    } else {
      outerDeps.set(id, [...new Set(job.needs.map(graphId).filter((d) => d !== id))]);
    }
  }

  const waves = topoSortWaves(outerIds, (id) => outerDeps.get(id) ?? [], "");

  // Compile each concrete job into an AgentNode (or ForeachNode wrapping AgentNode)
  const buildAgentNode = (job: ParsedJob, overrideId?: string): AgentNode => {
    const id = job.id;
    let sysPrompt = "";
    if (job.uses?.startsWith("skill:")) {
      // Fail-Closed diagnostic already appended during job validation above (never emit charter:skill: sentinel).
    } else if (job.uses?.startsWith("file:")) {
      const relPath = job.uses.slice("file:".length).trim();
      const preErr = relPath ? options.fileErrors?.get(relPath) : undefined;
      if (preErr) {
        problems.push(`jobs.${id}.uses: ${preErr}`);
      } else if (isSafeWorkspaceMdRelPath(relPath)) {
        if (!options.fileResolver) {
          problems.push(
            `jobs.${id}.uses: workspace file reference '${job.uses}' is disabled or no fileResolver is configured`,
          );
        } else {
          try {
            const rawBody = options.fileResolver(relPath);
            sysPrompt = interpolateInputs(rawBody, inputDefaults, `jobs.${id}.uses`, problems);
          } catch (err) {
            problems.push(`jobs.${id}.uses: ${err instanceof Error ? err.message : String(err)}`);
          }
        }
      }
    } else if (job.prompt !== null) {
      sysPrompt = interpolateInputs(job.prompt, inputDefaults, `jobs.${id}.prompt`, problems);
    }

    const withLines: string[] = [];
    for (const [wk, wv] of Object.entries(job.withMap)) {
      const resolved = resolveWithValue(
        wv,
        job,
        jobs,
        inputDefaults,
        outputMode,
        `jobs.${id}.with.${wk}`,
        problems,
      );
      withLines.push(`${wk}: ${resolved}`);
    }

    const when = job.ifExpr ? compileIfExpr(job.ifExpr, job, jobs, problems) : null;
    const fbTarget = job.fallback ? jobs.get(job.fallback) : undefined;
    const fbNode = fbTarget && !fbTarget.isLoop && !fbTarget.loopId ? buildAgentNode(fbTarget) : null;

    return {
      type: "agent",
      id: overrideId ?? job.id,
      spec: {
        name: job.name,
        system_prompt: sysPrompt,
        ...(job.tools ? { tools: job.tools } : {}),
        ...(job.skills ? { skills: job.skills } : {}),
        ...(job.roleMode ? { role_mode: job.roleMode } : {}),
        ...(job.reason !== null ? { reason: job.reason } : {}),
        ...(job.systemPromptPrefix !== null ? { system_prompt_prefix: job.systemPromptPrefix } : {}),
      },
      ...(withLines.length > 0 ? { input: withLines.join("\n") } : {}),
      ...(job.needs.length > 0 ? { inputs_from: [...job.needs] } : {}),
      ...(job.outputFile ? { output_file: job.outputFile } : {}),
      ...(job.continueOnError ? { continue_on_error: true } : {}),
      ...(job.retry ? { retry: job.retry } : {}),
      ...(job.continuation ? { continuation: job.continuation } : {}),
      ...(fbNode ? { fallback: fbNode } : {}),
      ...(when ? { when } : {}),
      ...(job.outputs
        ? {
            output_schema: {
              name: `${job.id}_output`,
              schema: {
                type: "object",
                properties: job.outputs,
                required: Object.keys(job.outputs),
              },
              strict: true,
            },
          }
        : {}),
    };
  };

  const compiledNodes = new Map<string, WorkflowNode>();
  for (const [id, job] of jobs.entries()) {
    if (job.isLoop || fallbackIds.has(id)) continue;
    if (job.matrixVar && (job.matrixItems || job.matrixFrom)) {
      const innerAgent = buildAgentNode(job, `${job.id}-item`);
      const fe: ForeachNode = {
        type: "foreach",
        id: job.id,
        as: job.matrixVar,
        body: innerAgent,
        parallel: true,
        max_concurrency: job.maxParallel ?? FANOUT_MAX_CONCURRENCY,
        ...(job.matrixItems ? { items: job.matrixItems } : {}),
        ...(job.matrixFrom ? { items_from: job.matrixFrom } : {}),
      };
      compiledNodes.set(id, fe);
    } else {
      compiledNodes.set(id, buildAgentNode(job));
    }
  }

  for (const [loopId, lp] of loops.entries()) {
    const bodySet = new Set(lp.body);
    const bodyWaves = topoSortWaves(
      lp.body.filter((id) => compiledNodes.has(id)),
      (id) => (jobs.get(id)?.needs ?? []).filter((d) => bodySet.has(d)),
      `loops.${loopId}: `,
    );
    const bodyWaveNodes: WorkflowNode[] = bodyWaves.map((wave) => {
      if (wave.length === 1) return compiledNodes.get(wave[0]!)!;
      return {
        type: "parallel",
        branches: wave.map((id) => compiledNodes.get(id)!),
        max_concurrency: FANOUT_MAX_CONCURRENCY,
      };
    });
    const bodyRoot: WorkflowNode =
      bodyWaveNodes.length === 1 ? bodyWaveNodes[0]! : { type: "sequence", steps: bodyWaveNodes };
    const holder = jobs.get(loopId)!;
    const until = compileIfExpr(lp.until, holder, jobs, problems, `loops.${loopId}.until`);
    const refJob = until?.ref.split(".", 1)[0] ?? "";
    const cont = lp.continueNodes ?? lp.body.filter((b) => b !== refJob);
    const loopNode: LoopNode = {
      type: "loop",
      id: lp.matrixVar ? `${loopId}-item` : loopId,
      body: bodyRoot,
      until: until ?? { ref: lp.body[0]!, op: "truthy" },
      max_iterations: lp.maxIterations,
      ...(cont.length > 0 ? { continue_nodes: cont } : {}),
      on_exhausted: lp.onExhausted,
    };
    if (lp.matrixVar && (lp.matrixItems || lp.matrixFrom)) {
      const fe: ForeachNode = {
        type: "foreach",
        id: loopId,
        as: lp.matrixVar,
        body: loopNode,
        parallel: true,
        max_concurrency: lp.maxParallel ?? FANOUT_MAX_CONCURRENCY,
        ...(lp.matrixItems ? { items: lp.matrixItems } : {}),
        ...(lp.matrixFrom ? { items_from: lp.matrixFrom } : {}),
      };
      compiledNodes.set(loopId, fe);
    } else {
      compiledNodes.set(loopId, loopNode);
    }
  }

  let concurrencyScope: "branch" | "leaf" = "branch";
  if (rootObj["concurrency-scope"] !== undefined) {
    const cs = rootObj["concurrency-scope"];
    if (cs !== "branch" && cs !== "leaf") {
      problems.push("top-level 'concurrency-scope' must be 'branch' or 'leaf'");
    } else {
      concurrencyScope = cs;
    }
  }

  if (problems.length > 0) {
    throw new WorkflowYamlError(problems);
  }

  const applyConcurrencyScope = (node: WorkflowNode): WorkflowNode => {
    if (concurrencyScope !== "leaf") return node;
    const markLeaf = (n: WorkflowNode): void => {
      if (n.type === "parallel") {
        (n as ParallelNode).concurrency_scope = "leaf";
        for (const b of n.branches) markLeaf(b);
      } else if (n.type === "sequence") {
        for (const s of n.steps) markLeaf(s);
      } else if (n.type === "foreach" || n.type === "loop") {
        markLeaf(n.body);
      } else if (n.type === "branch") {
        for (const c of Object.values(n.cases)) markLeaf(c);
        if (n.default) markLeaf(n.default);
      }
    };
    markLeaf(node);
    if (node.type !== "parallel") {
      return {
        type: "parallel",
        branches: [node],
        max_concurrency: FANOUT_MAX_CONCURRENCY,
        concurrency_scope: "leaf",
      };
    }
    return node;
  };

  const waveNodes: WorkflowNode[] = waves.map((wave) => {
    if (wave.length === 1) return compiledNodes.get(wave[0]!)!;
    return {
      type: "parallel",
      branches: wave.map((id) => compiledNodes.get(id)!),
      max_concurrency: FANOUT_MAX_CONCURRENCY,
    };
  });

  const root: WorkflowNode = applyConcurrencyScope(
    waveNodes.length === 1 ? waveNodes[0]! : { type: "sequence", steps: waveNodes },
  );

  if (options.path && options.path.length > 0) {
    const selectedSet = new Set(options.path.map((s) => s.trim()).filter(Boolean));
    const pathProblems: string[] = [];
    const unknown = [...selectedSet].filter((id) => !jobs.has(id));
    if (unknown.length > 0) {
      pathProblems.push(`unknown path node(s): ${unknown.join(", ")}`);
    }
    const selectedOuter = new Set<string>();
    for (const id of selectedSet) {
      const job = jobs.get(id);
      if (!job) continue;
      if (fallbackIds.has(id)) {
        pathProblems.push(`cannot select fallback job '${id}' directly in path; select its owning job`);
        continue;
      }
      if (job.loopId) {
        if (!selectedSet.has(job.loopId)) {
          pathProblems.push(`cannot select loop member '${id}' without its enclosing loop '${job.loopId}'`);
        }
        continue;
      }
      selectedOuter.add(id);
    }
    for (const id of selectedOuter) {
      for (const dep of outerDeps.get(id) ?? []) {
        if (!selectedOuter.has(dep)) {
          pathProblems.push(`path is not dependency-closed: ${id} needs ${dep}`);
        }
      }
    }
    if (pathProblems.length > 0) {
      throw new WorkflowYamlError(pathProblems);
    }
    const filteredWaves = waves
      .map((w) => w.filter((id) => selectedOuter.has(id)))
      .filter((w) => w.length > 0);
    if (filteredWaves.length === 0) {
      throw new WorkflowYamlError(["path selected no executable workflow nodes"]);
    }
    const filteredWaveNodes: WorkflowNode[] = filteredWaves.map((wave) => {
      if (wave.length === 1) return compiledNodes.get(wave[0]!)!;
      return {
        type: "parallel",
        branches: wave.map((id) => compiledNodes.get(id)!),
        max_concurrency: FANOUT_MAX_CONCURRENCY,
      };
    });
    const filteredRoot: WorkflowNode = applyConcurrencyScope(
      filteredWaveNodes.length === 1 ? filteredWaveNodes[0]! : { type: "sequence", steps: filteredWaveNodes },
    );
    return {
      name,
      ...(timeoutS !== null ? { timeout_s: timeoutS } : {}),
      root: filteredRoot,
      metadata: { workflow_path: [...selectedOuter] },
    };
  }

  return {
    name,
    ...(timeoutS !== null ? { timeout_s: timeoutS } : {}),
    root,
  };
}

/**
 * Parse a workflow YAML document and return a structural overview (inputs, jobs, DAG edges).
 */
export function inspectWorkflowYaml(
  yamlText: string,
  options: { where?: string } = {},
): Record<string, unknown> {
  const doc = parseDocument(yamlText, { schema: "core", uniqueKeys: true, strict: true });
  if (doc.errors.length > 0) {
    throw new WorkflowYamlError(doc.errors.map((e) => e.message));
  }
  const raw = doc.toJS() as unknown;
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    throw new WorkflowYamlError(["top-level YAML document must be a mapping"]);
  }
  const rootObj = raw as Record<string, unknown>;
  const rawJobs = rootObj.jobs;
  if (!rawJobs || typeof rawJobs !== "object" || Array.isArray(rawJobs)) {
    throw new WorkflowYamlError(["top-level 'jobs' must be a non-empty mapping"]);
  }
  const nodes: Record<string, unknown>[] = [];
  const edges: { from: string; to: string }[] = [];
  for (const [id, v] of Object.entries(rawJobs as Record<string, unknown>)) {
    const j = (v && typeof v === "object" && !Array.isArray(v) ? v : {}) as Record<string, unknown>;
    const needs = Array.isArray(j.needs)
      ? j.needs.map(String)
      : typeof j.needs === "string" && j.needs.trim()
        ? [j.needs.trim()]
        : [];
    for (const dep of needs) {
      edges.push({ from: dep, to: id });
    }
    nodes.push({
      id,
      name: typeof j.name === "string" ? j.name : id,
      needs,
      uses: typeof j.uses === "string" ? j.uses : null,
      has_prompt: typeof j.prompt === "string" && j.prompt.trim().length > 0,
      has_matrix: j.strategy != null,
      output_file:
        typeof j["output-file"] === "string"
          ? j["output-file"]
          : typeof j.output_file === "string"
            ? j.output_file
            : null,
    });
  }
  return {
    name: typeof rootObj.name === "string" ? rootObj.name : "",
    where: options.where ?? null,
    inputs:
      rootObj.inputs && typeof rootObj.inputs === "object" && !Array.isArray(rootObj.inputs)
        ? Object.keys(rootObj.inputs as Record<string, unknown>)
        : [],
    nodes,
    edges,
  };
}

/**
 * Resolve a valid dependency-closed path/subgraph between `fromNode`, `toNode`, or explicit `path` node IDs.
 */
export function resolveWorkflowPath(
  yamlText: string,
  options: {
    fromNode?: string | null;
    toNode?: string | null;
    path?: readonly string[] | string | null;
    where?: string;
  } = {},
): Record<string, unknown> {
  const overview = inspectWorkflowYaml(yamlText, { where: options.where });
  const nodes = overview.nodes as { id: string; needs: string[] }[];
  const needsById = new Map<string, string[]>();
  for (const n of nodes) {
    needsById.set(n.id, n.needs);
  }

  const collectAncestors = (target: string, acc: Set<string>): void => {
    if (!needsById.has(target)) {
      throw new WorkflowYamlError([`unknown workflow node '${target}'`]);
    }
    if (acc.has(target)) return;
    acc.add(target);
    for (const dep of needsById.get(target) ?? []) {
      collectAncestors(dep, acc);
    }
  };

  let explicit: string[] | null = null;
  if (typeof options.path === "string" && options.path.trim()) {
    explicit = options.path
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
  } else if (Array.isArray(options.path) && options.path.length > 0) {
    explicit = options.path.map((s) => String(s).trim()).filter(Boolean);
  }

  const selected = new Set<string>();
  if (explicit && explicit.length > 0) {
    for (const id of explicit) {
      collectAncestors(id, selected);
    }
  } else if (options.toNode) {
    collectAncestors(options.toNode.trim(), selected);
    if (options.fromNode) {
      const fromId = options.fromNode.trim();
      if (!needsById.has(fromId)) {
        throw new WorkflowYamlError([`unknown workflow node '${fromId}'`]);
      }
      if (!selected.has(fromId)) {
        throw new WorkflowYamlError([`no dependency path from '${fromId}' to '${options.toNode.trim()}'`]);
      }
    }
  } else if (options.fromNode) {
    const fromId = options.fromNode.trim();
    if (!needsById.has(fromId)) {
      throw new WorkflowYamlError([`unknown workflow node '${fromId}'`]);
    }
    collectAncestors(fromId, selected);
    let added = true;
    while (added) {
      added = false;
      for (const n of nodes) {
        if (!selected.has(n.id) && n.needs.some((d) => selected.has(d))) {
          collectAncestors(n.id, selected);
          added = true;
        }
      }
    }
  } else {
    for (const n of nodes) selected.add(n.id);
  }

  const inDegree = new Map<string, number>();
  for (const id of selected) {
    inDegree.set(id, (needsById.get(id) ?? []).filter((d) => selected.has(d)).length);
  }
  const ordered: string[] = [];
  const queue = [...selected].filter((id) => (inDegree.get(id) ?? 0) === 0);
  while (queue.length > 0) {
    const cur = queue.shift()!;
    ordered.push(cur);
    for (const id of selected) {
      if ((needsById.get(id) ?? []).includes(cur)) {
        const next = (inDegree.get(id) ?? 1) - 1;
        inDegree.set(id, next);
        if (next === 0) queue.push(id);
      }
    }
  }

  if (ordered.length < selected.size) {
    throw new WorkflowYamlError(["workflow graph contains a cycle"]);
  }

  return {
    name: overview.name,
    where: options.where ?? null,
    path: ordered,
    count: ordered.length,
  };
}
