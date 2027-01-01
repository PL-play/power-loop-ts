import { randomBytes } from "node:crypto";
import * as fs from "node:fs";
import * as path from "node:path";
import { parseDocument } from "yaml";
import { type RuntimeDescriptor, validateRuntimeDescriptor } from "../canonical/descriptors.js";
import { RuntimeRequestError, SessionLeaseLost, WaitTimeout } from "../canonical/errors.js";
import {
  createTargetRef,
  createTrustedActor,
  type InputRef,
  type MessageRef,
  type TargetRef,
  type TrustedActor,
} from "../canonical/identifiers.js";
import { canonicalJson, compareCodePoints, sha256Canonical } from "../canonical/json.js";
import {
  type AgentHooks,
  type BaseHookCtx,
  HookDirective,
  HookPoint,
  type HookPointName,
  type WorkflowBeforeRunCtx,
  type WorkflowGraphNodeSummary,
  type WorkflowGraphSummary,
  type WorkflowSettledCtx,
  type WorkflowSignaledCtx,
  type WorkflowStartedCtx,
} from "../core/hooks.js";
import { getToolRuntimeContext, type ToolRuntimeContext } from "../core/tools.js";
import type { Runtime } from "../runtime/runtime.js";
import { asInt, type Row } from "../store/db.js";
import type { Result } from "../store/runtime_input_store.js";
import { getRuntimeEnv, type RuntimeEnv, safePath } from "../tools/env.js";
import {
  isLocalFileBackend,
  lexicalCanonicalizePath,
  lexicalResolveTarget,
  targetToLogicalPath,
} from "../tools/file_backend.js";
import { planContinuation } from "./continuation.js";
import {
  getJournalEntry,
  listWorkflowNodeEntries,
  putJournalEntry,
  type WorkflowNodeJournalRecord,
  type WorkflowRunJournalRecord,
  workflowRunKey,
} from "./journal.js";
import { resumeRun, submitWorkflow, type WorkflowResult } from "./runner.js";
import {
  type AgentNode,
  type ForeachNode,
  type ParallelNode,
  type WorkflowNode,
  WorkflowSpec,
  WorkflowSpecError,
} from "./spec.js";
import { compileWorkflowYaml, WorkflowYamlError } from "./yaml.js";

export const DEFAULT_WORKFLOW_SYNC_TIMEOUT_S = 180;
export const MIN_WORKFLOW_SYNC_TIMEOUT_S = 10;
export const MAX_WORKFLOW_SYNC_TIMEOUT_S = 600;
export const DEFAULT_MAX_ACTIVE_WORKFLOWS = 4;
export const DEFAULT_MAX_YAML_BYTES = 256 * 1024;
export const DEFAULT_WORKFLOW_PS_LIMIT = 30;
export const DEFAULT_WORKFLOW_LOGS_TAIL = 15;
export const MAX_WORKFLOW_LOGS_TAIL = 30;

export const WORKFLOW_YAML_SYNTAX_CARD = [
  "# Workflow YAML 1.2 Quick Reference (output_mode='text' by default)",
  "name: my-pipeline              # required workflow name",
  "timeout-minutes: 15            # optional overall wall-clock limit",
  "inputs:                        # optional typed/defaulted inputs",
  "  topic: { default: 'demo' }   # omit default for required --arg",
  "jobs:",
  "  research:",
  "    prompt: |                  # inline charter (uses: skill: is disabled)",
  "      Research ${{ inputs.topic }} and return key findings.",
  "    tools: [read_file]         # optional subset of allowed workflow tools",
  "    outputs:                   # optional structured JSON outputs",
  "      items: { type: array }",
  "  worker:",
  "    needs: [research]          # DAG dependencies (same wave runs parallel)",
  "    strategy:",
  "      matrix: { item: '${{ needs.research.outputs.items }}' }",
  "      max-parallel: 4",
  "    prompt: 'Analyze ${{ inputs.topic }} item.'",
  "    with:",
  "      target: '${{ matrix.item }}'",
  "  summarize:",
  "    needs: [worker]",
  "    # Choose EITHER 'prompt:' OR workspace 'uses: file:prompts/sum.md' (never both)",
  "    prompt: 'Synthesize final report.'",
  "    if: '${{ needs.research.outputs.items }}'",
  "    retry: { max-attempts: 2, on: [failed, empty] }",
  "# Optional QA loop pattern (reference jobs declared in 'jobs:'):",
  "# jobs:",
  "#   draft:  { prompt: 'Write draft' }",
  "#   review: { needs: [draft], prompt: 'Review', outputs: { passed: boolean } }",
  "# loops:",
  "#   qa_cycle:",
  "#     jobs: [draft, review]",
  "#     until: '${{ needs.review.outputs.passed == true }}'",
  "#     max-iterations: 3",
  "#     on-exhausted: continue   # fail | continue",
  "# Tips: Pass inline YAML in 'input'; validate first via 'check'; pass '--bg' for async.",
].join("\n");

export interface WorkflowTemplateSummary {
  name: string;
  description?: string;
  inputs?: readonly string[];
  nodes?: readonly string[];
}

export interface WorkflowTemplateCatalog {
  resolveRaw: (
    name: string,
    ctx: {
      parentDescriptor: RuntimeDescriptor;
      parentSessionId: string;
    },
  ) => string | null | Promise<string | null>;
  list?: (ctx: {
    parentDescriptor: RuntimeDescriptor;
    parentSessionId: string;
    allowedTemplates?: ReadonlySet<string> | null;
  }) => readonly WorkflowTemplateSummary[] | Promise<readonly WorkflowTemplateSummary[]>;
  /** Strict 3-state semantics: null/undefined = unrestricted; empty Set = forbid all; non-empty Set = allowlist. */
  allowedTemplates?: ReadonlySet<string> | null;
}

export interface WorkflowCeiling {
  tools?: readonly string[] | null;
  toolExclude?: readonly string[] | null;
  inheritParentTools?: boolean;
  skills?: readonly string[] | null;
  inheritParentSkills?: boolean;
  leafSystemPromptPrefix?: string | null;
  maxConcurrency?: number | null;
  defaultBudget?: { max_tokens?: number; stop_at_remaining_pct?: number } | null;
  leafMaxRounds?: number | null;
  leafRoundsCeiling?: number | null;
  leafContinuation?: { enabled?: boolean; extra_rounds?: number; max_continuations?: number } | null;
  leafFinalize?: Record<string, unknown> | null;
}

export interface WorkflowManagerOptions {
  runtime: Runtime;
  templateCatalog?: WorkflowTemplateCatalog | null;
  ceiling?: WorkflowCeiling | null;
  runtimeEnv?: RuntimeEnv | null;
  outputMode?: "text" | "file";
  allowInlineYaml?: boolean;
  allowWorkspaceFiles?: boolean;
  defaultBackground?: boolean;
  defaultSyncTimeoutS?: number;
  maxActiveWorkflows?: number | null;
  maxYamlBytes?: number;
  hooks?: AgentHooks | null;
}

export interface WorkflowCheckRequest {
  template?: string | null;
  file?: string | null;
  yaml?: string | null;
  args?: Record<string, unknown> | null;
  input?: string | null;
  path?: readonly string[] | string | null;
}

export interface WorkflowRunRequest extends WorkflowCheckRequest {
  background?: boolean;
  timeoutS?: number | null;
  note?: string | null;
}

export interface WorkflowSendRequest {
  runId: string;
  node: string;
  message: string;
  nodeSessionId?: string | null;
  steer?: boolean;
  background?: boolean;
  timeoutS?: number | null;
}

export interface WorkflowPsRequest {
  runId?: string | null;
  all?: boolean;
  limit?: number;
}

export interface WorkflowLogsRequest {
  runId: string;
  node?: string | null;
  nodeSessionId?: string | null;
  tail?: number;
  exportFile?: string | null;
}

export interface WorkflowWaitRequest {
  runIds: string | readonly string[];
  mode?: "all" | "any";
  timeoutS?: number | null;
}

export interface WorkflowKillRequest {
  runId: string;
  node?: string | null;
  nodeSessionId?: string | null;
  reason?: string | null;
}

function runePrefix(raw: string, maxRunes: number): string {
  const chars = [...raw];
  return chars.length <= maxRunes ? raw : chars.slice(0, maxRunes).join("");
}

const TMPL_SPLIT_RE = /\{\{[^}]*\}\}/g;

/**
 * Build a recursive workflow graph summary isomorphic to `dt-admin-api/internal/activity/service.go:BuildWorkflowGraph`
 * (`{ name, root: { t, id, label, children?, probe?, total?, max? } }`).
 */
export function buildWorkflowGraphSummary(spec: WorkflowSpec): WorkflowGraphSummary {
  const walk = (n: WorkflowNode, depth: number): WorkflowGraphNodeSummary | null => {
    if (depth > 6) return null;
    const t = n.type;
    const id = runePrefix(n.id ?? "", 32);
    if (n.type === "agent") {
      const label = runePrefix((n.spec.name || n.id || "agent").trim(), 32);
      const node: WorkflowGraphNodeSummary = { t, id, label };
      if (typeof n.input === "string" && n.input.trim()) {
        let best = "";
        for (const seg of n.input.split(TMPL_SPLIT_RE)) {
          const trimmed = seg.trim();
          if ([...trimmed].length > [...best].length) {
            best = trimmed;
          }
        }
        if ([...best].length >= 4) {
          node.probe = runePrefix(best, 60);
        }
      }
      return node;
    }

    const label = runePrefix((n.id || t).trim(), 32);
    const node: WorkflowGraphNodeSummary = { t, id, label };
    let kids: WorkflowNode[] = [];
    if (n.type === "sequence") {
      kids = [...n.steps];
    } else if (n.type === "parallel") {
      kids = [...n.branches];
    } else if (n.type === "foreach") {
      kids = [n.body];
      if (Array.isArray(n.items) && n.items.length > 0) {
        node.total = Math.min(99, n.items.length);
      }
    } else if (n.type === "loop") {
      kids = [n.body];
      node.max = n.max_iterations ?? 3;
    } else if (n.type === "branch") {
      const keys = Object.keys(n.cases).sort(compareCodePoints);
      for (const k of keys) {
        const c = n.cases[k];
        if (c) kids.push(c);
      }
      if (n.default) kids.push(n.default);
    }

    const children: WorkflowGraphNodeSummary[] = [];
    for (const k of kids) {
      const walked = walk(k, depth + 1);
      if (walked) {
        children.push(walked);
        if (children.length >= 24) break;
      }
    }
    if (children.length > 0) {
      node.children = children;
    }
    return node;
  };

  return {
    name: runePrefix(spec.name, 40),
    root: walk(spec.root, 0) ?? { t: spec.root.type, id: spec.root.id ?? "", label: spec.name },
  };
}

function clampTimeoutS(raw: number | null | undefined, fallback: number): number {
  if (raw === undefined || raw === null) return fallback;
  if (typeof raw !== "number" || !Number.isFinite(raw)) {
    throw new RuntimeRequestError("invalid_options", "timeout_s must be a finite number");
  }
  return Math.max(MIN_WORKFLOW_SYNC_TIMEOUT_S, Math.min(MAX_WORKFLOW_SYNC_TIMEOUT_S, raw));
}

function normalizePathOpt(raw: readonly string[] | string | null | undefined): string[] | null {
  if (raw === undefined || raw === null) return null;
  const items =
    typeof raw === "string"
      ? raw
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean)
      : Array.isArray(raw)
        ? raw.map((s) => String(s).trim()).filter(Boolean)
        : null;
  if (!items || items.length === 0) {
    throw new RuntimeRequestError("invalid_options", "path must be a non-empty list of node IDs");
  }
  return items;
}

function parseDescriptorConfig(raw: unknown): Record<string, unknown> {
  if (typeof raw !== "string" || !raw) return {};
  try {
    const parsed = JSON.parse(raw) as { config?: Record<string, unknown> };
    return parsed.config && typeof parsed.config === "object" && !Array.isArray(parsed.config)
      ? parsed.config
      : {};
  } catch {
    return {};
  }
}

function extractWorkflowNameFromRow(row: Row): string | null {
  const cfg = parseDescriptorConfig(row.descriptor_json);
  const wf = cfg.workflow as Record<string, unknown> | undefined;
  const spec = wf?.spec as Record<string, unknown> | undefined;
  const raw = spec?.name;
  return typeof raw === "string" && raw.trim() ? raw.trim() : null;
}

function collectYamlFileRefs(rawYaml: string): string[] {
  const refs = new Set<string>();
  try {
    const doc = parseDocument(rawYaml, { schema: "core" });
    const parsed = doc.toJS() as unknown;
    const visit = (node: unknown): void => {
      if (!node || typeof node !== "object") return;
      if (Array.isArray(node)) {
        for (const item of node) visit(item);
        return;
      }
      const obj = node as Record<string, unknown>;
      if (typeof obj.uses === "string" && obj.uses.trim().startsWith("file:")) {
        const rel = obj.uses.trim().slice("file:".length).trim();
        if (rel) refs.add(rel);
      }
      for (const v of Object.values(obj)) visit(v);
    };
    visit(parsed);
  } catch {
    // Let compileWorkflowYaml report YAML parse errors cleanly
  }
  return [...refs];
}

function isSuspiciousWorkspaceRelPath(relPath: string): boolean {
  if (!relPath || relPath.includes("\0")) return true;
  if (relPath.startsWith("@") && !relPath.startsWith("@workspace/")) {
    return true;
  }
  const normalized = relPath.startsWith("@workspace/") ? relPath.slice("@workspace/".length) : relPath;
  if (
    !normalized ||
    normalized.startsWith("/") ||
    normalized.startsWith("\\") ||
    normalized.startsWith("~") ||
    /^[A-Za-z]:/.test(normalized)
  ) {
    return true;
  }
  const segs = normalized.replaceAll("\\", "/").split("/");
  return segs.some((s) => s === ".." || s === ".git");
}

function assertStrictlyInsideWorkspaceRoot(
  target: { rootKind: string; rootPath: string; relPath: string },
  env: RuntimeEnv,
  rawPath: string,
): void {
  if (target.rootKind !== "workspace") {
    throw new RuntimeRequestError("forbidden", `file '${rawPath}' must reside inside workspace root`);
  }
  if (env.workspaceDir) {
    const expectedRoot = lexicalCanonicalizePath(env.workspaceDir);
    const actualRoot = lexicalCanonicalizePath(target.rootPath);
    if (actualRoot !== expectedRoot) {
      throw new RuntimeRequestError("forbidden", `file '${rawPath}' escapes workspace root`);
    }
  }
  const segs = target.relPath.split("/").filter(Boolean);
  if (segs.some((s) => s === ".git" || s === "..")) {
    throw new RuntimeRequestError("forbidden", `file '${rawPath}' targets forbidden path`);
  }
}

async function readWorkspaceFileStrict(
  rawPath: string,
  env: RuntimeEnv | null,
  maxBytes: number,
  options: { requireExt?: readonly string[] } = {},
): Promise<string> {
  const trimmed = rawPath.trim();
  if (!trimmed) {
    throw new RuntimeRequestError("invalid_options", "workspace file path is required");
  }
  if (isSuspiciousWorkspaceRelPath(trimmed)) {
    throw new RuntimeRequestError(
      "forbidden",
      `file path '${trimmed}' escapes workspace or targets forbidden path`,
    );
  }
  const checkExt = (p: string): void => {
    if (options.requireExt && options.requireExt.length > 0) {
      const lower = p.toLowerCase();
      if (!options.requireExt.some((ext) => lower.endsWith(ext))) {
        throw new RuntimeRequestError(
          "invalid_options",
          `file '${trimmed}' must have one of extensions: ${options.requireExt.join(", ")}`,
        );
      }
    }
  };
  checkExt(trimmed);
  if (!env) {
    throw new RuntimeRequestError("feature_unavailable", "no RuntimeEnv / FileBackend is configured");
  }
  const fb = env.effectiveFileBackend;
  let target: ReturnType<typeof fb.resolveTarget>;
  try {
    if (isLocalFileBackend(fb)) {
      const lex = lexicalResolveTarget(trimmed, env, "read");
      assertStrictlyInsideWorkspaceRoot(lex, env, trimmed);
      let cur = lex.rootPath;
      for (const seg of lex.relPath.split("/").filter(Boolean)) {
        cur = path.join(cur, seg);
        try {
          if (fs.lstatSync(cur).isSymbolicLink()) {
            throw new RuntimeRequestError(
              "forbidden",
              `file '${trimmed}' cannot be or traverse a symbolic link`,
            );
          }
        } catch (err) {
          if (err instanceof RuntimeRequestError) throw err;
          const code = (err as NodeJS.ErrnoException)?.code;
          if (code === "ENOENT" || code === "ENOTDIR") break;
        }
      }
    }
    target = fb.resolveTarget(trimmed, env, "read");
  } catch (err) {
    if (err instanceof RuntimeRequestError) throw err;
    throw new RuntimeRequestError(
      "forbidden",
      `file '${trimmed}' rejected: ${err instanceof Error ? err.message : String(err)}`,
    );
  }
  assertStrictlyInsideWorkspaceRoot(target, env, trimmed);
  checkExt(target.relPath);
  const lst = await fb.lstat(target);
  if (!lst) {
    throw new RuntimeRequestError("not_found", `workspace file '${trimmed}' not found`);
  }
  if (lst.isSymbolicLink) {
    throw new RuntimeRequestError("forbidden", `file '${trimmed}' cannot be a symbolic link`);
  }
  const st = await fb.stat(target);
  if (!st?.isFile) {
    throw new RuntimeRequestError("not_found", `workspace file '${trimmed}' not found`);
  }
  if (st.size > maxBytes) {
    throw new RuntimeRequestError(
      "invalid_options",
      `workspace file '${trimmed}' exceeds ${maxBytes} byte limit (got ${st.size} bytes)`,
    );
  }
  const raw = await fb.readBytes(target, { maxBytes: maxBytes + 1 });
  if (raw.length > maxBytes) {
    throw new RuntimeRequestError(
      "invalid_options",
      `workspace file '${trimmed}' exceeds ${maxBytes} byte limit`,
    );
  }
  return Buffer.from(raw).toString("utf8");
}

function formatCompactOutcome(params: {
  runId: string;
  driverSid: string;
  name: string | null;
  result: Result | null;
  runDoc: WorkflowRunJournalRecord | null;
  durationMs?: number;
}): Record<string, unknown> {
  const { runId, driverSid, name, result, runDoc, durationMs } = params;
  const wfFromRes =
    result?.structured_output &&
    typeof result.structured_output === "object" &&
    !Array.isArray(result.structured_output)
      ? (result.structured_output as Partial<WorkflowResult>)
      : null;
  const wfFromDoc =
    runDoc?.result && typeof runDoc.result === "object" && !Array.isArray(runDoc.result)
      ? (runDoc.result as Partial<WorkflowResult>)
      : null;
  const wfData = wfFromRes ?? wfFromDoc;

  const status = result?.status ?? wfData?.status ?? runDoc?.status ?? "unknown";
  const resultsRaw = wfData?.results ?? {};
  const compactResults: Record<string, Record<string, unknown>> = {};
  for (const [k, v] of Object.entries(resultsRaw)) {
    if (!v || typeof v !== "object") continue;
    compactResults[k] = {
      status: v.status,
      session_id: v.session_id,
      final_text: v.final_text,
      ...(v.structured_output !== null && v.structured_output !== undefined
        ? { structured_output: v.structured_output }
        : {}),
      ...(v.error ? { error: v.error } : {}),
    };
  }
  const errors: string[] = Array.isArray(wfData?.errors) ? wfData!.errors.map(String) : [];
  if (result?.error && !errors.includes(result.error)) {
    errors.push(result.error);
  }
  const finalNode = wfData?.final ?? null;
  const finalText =
    (typeof finalNode?.final_text === "string" && finalNode.final_text) ||
    (typeof result?.final_text === "string" ? result.final_text : "");
  const cancelBy = result?.cancel_by ?? wfData?.cancel_by ?? runDoc?.cancel_by ?? null;

  return {
    run_id: runId,
    driver_session_id: driverSid,
    ...(name ? { name } : {}),
    status,
    ...(finalText ? { final_text: finalText } : {}),
    ...(finalNode
      ? {
          final: {
            node_id: finalNode.node_id,
            session_id: finalNode.session_id,
            status: finalNode.status,
            final_text: finalNode.final_text,
            ...(finalNode.structured_output !== null && finalNode.structured_output !== undefined
              ? { structured_output: finalNode.structured_output }
              : {}),
          },
        }
      : {}),
    results: compactResults,
    errors,
    ...(cancelBy ? { cancel_by: cancelBy } : {}),
    ...(durationMs !== undefined ? { duration_ms: durationMs } : {}),
  };
}

function truncatePreview(raw: unknown, maxChars = 400): string {
  const s = typeof raw === "string" ? raw : raw == null ? "" : JSON.stringify(raw);
  if (s.length <= maxChars) return s;
  return `${s.slice(0, Math.max(0, maxChars - 1))}…`;
}

export class WorkflowManager {
  readonly runtime: Runtime;
  readonly templateCatalog: WorkflowTemplateCatalog | null;
  readonly ceiling: WorkflowCeiling | null;
  readonly runtimeEnv: RuntimeEnv | null;
  readonly outputMode: "text" | "file";
  readonly allowInlineYaml: boolean;
  readonly allowWorkspaceFiles: boolean;
  readonly defaultBackground: boolean;
  readonly defaultSyncTimeoutS: number;
  readonly maxActiveWorkflows: number | null;
  readonly maxYamlBytes: number;
  readonly hooks: AgentHooks | null;
  /** Per-parent in-process mutex guarding maxActiveWorkflows check + submitWorkflow (NEVER wraps wait). */
  private readonly submitMutexByParent = new Map<string, Promise<void>>();

  constructor(options: WorkflowManagerOptions) {
    this.runtime = options.runtime;
    this.templateCatalog = options.templateCatalog ?? null;
    this.ceiling = options.ceiling ?? null;
    this.runtimeEnv = options.runtimeEnv ?? null;
    this.outputMode = options.outputMode ?? "text";
    if (this.outputMode !== "text" && this.outputMode !== "file") {
      throw new RuntimeRequestError("invalid_options", `invalid outputMode '${String(this.outputMode)}'`);
    }
    this.allowInlineYaml = options.allowInlineYaml !== false;
    this.allowWorkspaceFiles = options.allowWorkspaceFiles !== false;
    this.defaultBackground = options.defaultBackground === true;
    this.defaultSyncTimeoutS = clampTimeoutS(options.defaultSyncTimeoutS, DEFAULT_WORKFLOW_SYNC_TIMEOUT_S);
    this.maxActiveWorkflows =
      options.maxActiveWorkflows === undefined ? DEFAULT_MAX_ACTIVE_WORKFLOWS : options.maxActiveWorkflows;
    this.maxYamlBytes =
      options.maxYamlBytes !== undefined && options.maxYamlBytes > 0
        ? Math.trunc(options.maxYamlBytes)
        : DEFAULT_MAX_YAML_BYTES;
    this.hooks = options.hooks ?? null;
  }

  private resolveEnv(toolCtx: ToolRuntimeContext): RuntimeEnv | null {
    if (toolCtx.runtimeEnv) return toolCtx.runtimeEnv;
    if (this.runtimeEnv) return this.runtimeEnv;
    try {
      return getRuntimeEnv();
    } catch {
      return null;
    }
  }

  private async withParentSubmitLock<T>(parentSid: string, fn: () => Promise<T>): Promise<T> {
    const prev = this.submitMutexByParent.get(parentSid) ?? Promise.resolve();
    let release!: () => void;
    const next = new Promise<void>((resolve) => {
      release = resolve;
    });
    const chain = prev.then(() => next);
    this.submitMutexByParent.set(parentSid, chain);
    await prev;
    try {
      return await fn();
    } finally {
      release();
      if (this.submitMutexByParent.get(parentSid) === chain) {
        this.submitMutexByParent.delete(parentSid);
      }
    }
  }

  private async fireHook<C extends BaseHookCtx>(
    point: HookPointName,
    ctx: C,
    toolCtx: ToolRuntimeContext,
  ): Promise<C> {
    const targets: AgentHooks[] = [];
    const seen = new Set<AgentHooks>();
    for (const h of [toolCtx.hooks, this.hooks, this.runtime.hooks]) {
      if (h && !seen.has(h)) {
        seen.add(h);
        targets.push(h);
      }
    }
    for (const h of targets) {
      await h.runAsync(point, ctx);
      if (point === HookPoint.WORKFLOW_BEFORE_RUN && ctx.directive === HookDirective.SKIP) {
        break;
      }
    }
    return ctx;
  }

  private async requireParentContext(): Promise<{
    toolCtx: ToolRuntimeContext;
    parentSid: string;
    parentRow: Row;
    parentDesc: RuntimeDescriptor;
    parentCfg: Record<string, unknown>;
    parentTarget: TargetRef;
    tenantId: string;
    principalId: string;
  }> {
    const toolCtx = getToolRuntimeContext({ required: true });
    const parentSid = toolCtx.sessionId!;
    const store = toolCtx.store!;
    const parentRow = await store.getSession(parentSid);
    if (!parentRow) {
      throw new RuntimeRequestError("not_found", "active parent session not found");
    }
    const parentDesc = validateRuntimeDescriptor(
      JSON.parse(String(parentRow.descriptor_json)) as Record<string, unknown>,
    );
    const parentCfg = (parentDesc.config ?? {}) as Record<string, unknown>;
    return {
      toolCtx,
      parentSid,
      parentRow,
      parentDesc,
      parentCfg,
      parentTarget: createTargetRef(store.storeId, parentSid),
      tenantId: String(parentRow.tenant_id),
      principalId: String(parentRow.principal_id),
    };
  }

  private assertCanMutateOrStart(
    parentRow: Row,
    parentCfg: Record<string, unknown>,
    options: { checkDepth: boolean },
  ): void {
    if ("workflow_node" in parentCfg || String(parentRow.session_kind) !== "agent") {
      throw new RuntimeRequestError("forbidden", "workflow_node sessions cannot orchestrate workflows");
    }
    if (parentCfg.read_only === true) {
      throw new RuntimeRequestError("forbidden", "read-only sessions cannot start or mutate workflows");
    }
    if (options.checkDepth) {
      const agentDepth =
        typeof parentCfg.agent_depth === "number" ? parentCfg.agent_depth : asInt(parentRow.depth);
      const maxAgentDepth = typeof parentCfg.max_agent_depth === "number" ? parentCfg.max_agent_depth : 1;
      if (agentDepth >= maxAgentDepth) {
        throw new RuntimeRequestError(
          "forbidden",
          `agent depth limit reached (${agentDepth} >= ${maxAgentDepth}); cannot start nested workflows`,
        );
      }
      if (asInt(parentRow.depth) + 2 > this.runtime.store.maxSpawnDepth) {
        throw new RuntimeRequestError(
          "forbidden",
          `max spawn depth exceeded (workflow leaves require parent.depth + 2 <= ${this.runtime.store.maxSpawnDepth})`,
        );
      }
    }
  }

  private computeEffectiveCeilings(
    toolCtx: ToolRuntimeContext,
    parentCfg: Record<string, unknown>,
  ): {
    effectiveTools: Set<string> | null;
    effectiveSkills: Set<string> | null;
    excludeTools: Set<string>;
  } {
    const c = this.ceiling ?? {};
    const inheritTools = c.inheritParentTools !== false;
    const excludeTools = new Set((c.toolExclude ?? []).map((t) => t.trim()).filter(Boolean));
    const parentTools: string[] | null = toolCtx.effectiveTools
      ? [...toolCtx.effectiveTools]
      : Array.isArray(parentCfg.tools)
        ? parentCfg.tools.filter((t): t is string => typeof t === "string")
        : null;

    let effectiveTools: Set<string> | null;
    if (!inheritTools && (c.tools === undefined || c.tools === null)) {
      // Strict Fail-Closed (Design 299 P0-4 / Spec 09 §2.5 #4)
      effectiveTools = new Set<string>();
    } else if (c.tools !== undefined && c.tools !== null) {
      const explicit = new Set(c.tools.map((t) => t.trim()).filter(Boolean));
      if (inheritTools && parentTools !== null) {
        const parentSet = new Set(parentTools);
        effectiveTools = new Set([...explicit].filter((t) => parentSet.has(t)));
      } else {
        effectiveTools = explicit;
      }
    } else {
      effectiveTools = parentTools !== null ? new Set(parentTools) : null;
    }
    if (effectiveTools !== null && excludeTools.size > 0) {
      for (const ex of excludeTools) effectiveTools.delete(ex);
    }

    const inheritSkills = c.inheritParentSkills !== false;
    const parentSkills: string[] | null = Array.isArray(parentCfg.skills)
      ? parentCfg.skills.filter((s): s is string => typeof s === "string")
      : null;

    let effectiveSkills: Set<string> | null;
    if (!inheritSkills && (c.skills === undefined || c.skills === null)) {
      // Symmetric Fail-Closed (Spec 09 §2.5 #4)
      effectiveSkills = new Set<string>();
    } else if (c.skills !== undefined && c.skills !== null) {
      const explicit = new Set(c.skills.map((s) => s.trim()).filter(Boolean));
      if (inheritSkills && parentSkills !== null) {
        const parentSet = new Set(parentSkills);
        effectiveSkills = new Set([...explicit].filter((s) => parentSet.has(s)));
      } else {
        effectiveSkills = explicit;
      }
    } else {
      effectiveSkills = parentSkills !== null ? new Set(parentSkills) : null;
    }

    return { effectiveTools, effectiveSkills, excludeTools };
  }

  private async compileAndValidate(
    req: WorkflowCheckRequest,
    ctx: {
      toolCtx: ToolRuntimeContext;
      parentSid: string;
      parentDesc: RuntimeDescriptor;
      parentCfg: Record<string, unknown>;
    },
  ): Promise<{
    spec: WorkflowSpec;
    source: "template" | "file" | "inline";
    effectiveTools: Set<string> | null;
    effectiveSkills: Set<string> | null;
    excludeTools: Set<string>;
  }> {
    const hasTpl = typeof req.template === "string" && req.template.trim().length > 0;
    const hasFile = typeof req.file === "string" && req.file.trim().length > 0;
    const hasYaml = typeof req.yaml === "string" && req.yaml.trim().length > 0;
    const sourceCount = Number(hasTpl) + Number(hasFile) + Number(hasYaml);
    if (sourceCount !== 1) {
      throw new RuntimeRequestError(
        "invalid_options",
        "provide exactly one workflow source: 'template', 'file', or inline 'yaml'",
      );
    }

    const env = this.resolveEnv(ctx.toolCtx);
    let rawYaml: string;
    let source: "template" | "file" | "inline";

    if (hasTpl) {
      source = "template";
      const tplName = req.template!.trim();
      const cat = this.templateCatalog;
      if (!cat) {
        throw new RuntimeRequestError("feature_unavailable", "no WorkflowTemplateCatalog is configured");
      }
      const allowed = cat.allowedTemplates;
      if (allowed !== undefined && allowed !== null && !allowed.has(tplName)) {
        throw new RuntimeRequestError("forbidden", `workflow template '${tplName}' is not permitted`);
      }
      const resolved = await cat.resolveRaw(tplName, {
        parentDescriptor: ctx.parentDesc,
        parentSessionId: ctx.parentSid,
      });
      if (typeof resolved !== "string" || !resolved.trim()) {
        throw new RuntimeRequestError("not_found", `workflow template '${tplName}' not found`);
      }
      rawYaml = resolved;
    } else if (hasFile) {
      source = "file";
      if (!this.allowWorkspaceFiles) {
        throw new RuntimeRequestError("forbidden", "workspace workflow files are disabled");
      }
      rawYaml = await readWorkspaceFileStrict(req.file!.trim(), env, this.maxYamlBytes, {
        requireExt: [".yaml", ".yml"],
      });
    } else {
      source = "inline";
      if (!this.allowInlineYaml) {
        throw new RuntimeRequestError("forbidden", "inline workflow YAML is disabled");
      }
      rawYaml = req.yaml!;
    }

    const yamlBytes = Buffer.byteLength(rawYaml, "utf8");
    if (yamlBytes > this.maxYamlBytes) {
      throw new RuntimeRequestError(
        "invalid_options",
        `workflow YAML exceeds ${this.maxYamlBytes} byte limit (got ${yamlBytes} bytes)`,
      );
    }

    // Pre-fetch ALL `uses: file:` references and collect ALL errors so `check` reports every problem in 1 pass.
    const prefetched = new Map<string, string>();
    const fileErrors = new Map<string, string>();
    const fileRefs = collectYamlFileRefs(rawYaml);
    for (const relPath of fileRefs) {
      if (!this.allowWorkspaceFiles) {
        fileErrors.set(
          relPath,
          `workspace file reference 'file:${relPath}' is forbidden when allowWorkspaceFiles is disabled`,
        );
        continue;
      }
      // Suspicious/non-.md paths are already diagnosed directly by compileWorkflowYaml.
      if (isSuspiciousWorkspaceRelPath(relPath) || !relPath.toLowerCase().endsWith(".md")) {
        continue;
      }
      try {
        const content = await readWorkspaceFileStrict(relPath, env, this.maxYamlBytes, {
          requireExt: [".md"],
        });
        prefetched.set(relPath, content);
      } catch (err) {
        fileErrors.set(relPath, err instanceof Error ? err.message : String(err));
      }
    }

    const pathArg = normalizePathOpt(req.path);
    const argsObj =
      req.args && typeof req.args === "object" && !Array.isArray(req.args)
        ? (req.args as Record<string, unknown>)
        : {};

    const compiledDict = compileWorkflowYaml(rawYaml, {
      outputMode: this.outputMode,
      args: argsObj,
      path: pathArg,
      fileErrors,
      fileResolver: this.allowWorkspaceFiles
        ? (relPath: string) => {
            const hit = prefetched.get(relPath);
            if (hit === undefined) {
              throw new Error(`workspace file '${relPath}' not found`);
            }
            return hit;
          }
        : undefined,
    });

    if (typeof req.input === "string" && req.input.length > 0) {
      compiledDict.input = req.input;
    }

    let spec = WorkflowSpec.fromJson(compiledDict as unknown as Record<string, unknown>);

    // Enforce WorkflowCeiling & apply ceiling defaults
    const { effectiveTools, effectiveSkills, excludeTools } = this.computeEffectiveCeilings(
      ctx.toolCtx,
      ctx.parentCfg,
    );
    const c = this.ceiling ?? {};
    const leafPrefix =
      typeof c.leafSystemPromptPrefix === "string" && c.leafSystemPromptPrefix.trim()
        ? c.leafSystemPromptPrefix.trim()
        : null;
    const maxConc =
      typeof c.maxConcurrency === "number" && c.maxConcurrency > 0 ? Math.trunc(c.maxConcurrency) : null;
    const leafMaxRounds =
      typeof c.leafMaxRounds === "number" && c.leafMaxRounds > 0 ? Math.trunc(c.leafMaxRounds) : null;
    const leafRoundsCeiling =
      typeof c.leafRoundsCeiling === "number" && c.leafRoundsCeiling > 0
        ? Math.trunc(c.leafRoundsCeiling)
        : null;
    const leafCont = c.leafContinuation?.enabled
      ? {
          max_continuations: Math.min(3, Math.max(1, Math.trunc(c.leafContinuation.max_continuations ?? 1))),
          extra_rounds: Math.min(50, Math.max(1, Math.trunc(c.leafContinuation.extra_rounds ?? 8))),
          gate: "todo_remaining",
        }
      : null;

    const policyProblems: string[] = [];

    const transformNode = (node: WorkflowNode): WorkflowNode => {
      switch (node.type) {
        case "agent": {
          if (Array.isArray(node.spec.tools)) {
            for (const rawTool of node.spec.tools) {
              const t = String(rawTool).trim();
              if (excludeTools.has(t)) {
                policyProblems.push(
                  `jobs.${node.id}.tools: tool '${t}' is explicitly excluded by workflow ceiling`,
                );
              } else if (effectiveTools !== null && !effectiveTools.has(t)) {
                policyProblems.push(`jobs.${node.id}.tools: tool '${t}' exceeds allowed workflow ceiling`);
              }
            }
          }
          if (Array.isArray(node.spec.skills)) {
            for (const rawSkill of node.spec.skills) {
              const s = String(rawSkill).trim();
              if (effectiveSkills !== null && !effectiveSkills.has(s)) {
                policyProblems.push(`jobs.${node.id}.skills: skill '${s}' exceeds allowed workflow ceiling`);
              }
            }
          }

          const nextSpec = { ...node.spec };
          if (leafPrefix !== null) {
            const existingPrefix = (nextSpec.system_prompt_prefix ?? "").trim();
            nextSpec.system_prompt_prefix =
              !existingPrefix || existingPrefix === leafPrefix
                ? leafPrefix
                : existingPrefix.startsWith(`${leafPrefix}\n`)
                  ? existingPrefix
                  : `${leafPrefix}\n\n${existingPrefix}`;
          }
          const rawMr = typeof nextSpec.max_rounds === "number" ? Math.trunc(nextSpec.max_rounds) : null;
          if (rawMr !== null) {
            nextSpec.max_rounds = leafRoundsCeiling !== null ? Math.min(rawMr, leafRoundsCeiling) : rawMr;
          } else if (leafMaxRounds !== null) {
            nextSpec.max_rounds =
              leafRoundsCeiling !== null ? Math.min(leafMaxRounds, leafRoundsCeiling) : leafMaxRounds;
          } else if (leafRoundsCeiling !== null) {
            nextSpec.max_rounds = leafRoundsCeiling;
          }

          const nextNode: AgentNode = {
            ...node,
            spec: nextSpec,
            ...(!node.continuation && leafCont ? { continuation: { ...leafCont } } : {}),
            ...(node.fallback ? { fallback: transformNode(node.fallback) } : {}),
          };
          return nextNode;
        }
        case "sequence":
          return { ...node, steps: node.steps.map(transformNode) };
        case "parallel": {
          const pn: ParallelNode = {
            ...node,
            branches: node.branches.map(transformNode),
            ...(maxConc !== null
              ? { max_concurrency: Math.min(node.max_concurrency ?? maxConc, maxConc) }
              : {}),
          };
          return pn;
        }
        case "foreach": {
          const fn: ForeachNode = {
            ...node,
            body: transformNode(node.body),
            ...(maxConc !== null
              ? { max_concurrency: Math.min(node.max_concurrency ?? maxConc, maxConc) }
              : {}),
          };
          return fn;
        }
        case "loop":
          return { ...node, body: transformNode(node.body) };
        case "branch": {
          const cases: Record<string, WorkflowNode> = {};
          for (const [k, v] of Object.entries(node.cases)) {
            cases[k] = transformNode(v);
          }
          return {
            ...node,
            cases,
            ...(node.default ? { default: transformNode(node.default) } : {}),
          };
        }
      }
    };

    const nextRoot = transformNode(spec.root);
    if (policyProblems.length > 0) {
      throw new WorkflowSpecError(policyProblems);
    }

    // Apply defaultBudget / cap budget.max_tokens
    let nextBudget = spec.budget ? { ...spec.budget } : null;
    if (c.defaultBudget) {
      if (!nextBudget) {
        nextBudget = { ...c.defaultBudget };
      } else {
        if (typeof c.defaultBudget.max_tokens === "number" && c.defaultBudget.max_tokens > 0) {
          const curMax = typeof nextBudget.max_tokens === "number" ? nextBudget.max_tokens : Infinity;
          nextBudget.max_tokens = Math.min(curMax, c.defaultBudget.max_tokens);
        }
        if (typeof c.defaultBudget.stop_at_remaining_pct === "number") {
          const curPct =
            typeof nextBudget.stop_at_remaining_pct === "number" &&
            Number.isFinite(nextBudget.stop_at_remaining_pct)
              ? nextBudget.stop_at_remaining_pct
              : 0;
          nextBudget.stop_at_remaining_pct = Math.max(curPct, c.defaultBudget.stop_at_remaining_pct);
        }
      }
    }

    const nextDict = {
      ...spec.toDict(),
      root: nextRoot,
      ...(nextBudget ? { budget: nextBudget } : {}),
    };
    spec = WorkflowSpec.fromJson(nextDict as unknown as Record<string, unknown>);
    return { spec, source, effectiveTools, effectiveSkills, excludeTools };
  }

  private async resolveOwnedDriver(
    parentSid: string,
    runIdOrSid: string,
  ): Promise<{
    row: Row;
    driverSid: string;
    runId: string;
    driverTarget: TargetRef;
    name: string | null;
    runDoc: WorkflowRunJournalRecord | null;
  }> {
    const trimmed = String(runIdOrSid ?? "").trim();
    if (!trimmed) {
      throw new RuntimeRequestError("invalid_options", "run_id is required");
    }
    const store = this.runtime.store;
    let row = await store.getWorkflowDriverByRunId(parentSid, trimmed);
    if (!row) {
      const bySid = await store.getSession(trimmed);
      if (
        bySid &&
        String(bySid.parent_session_id ?? "") === parentSid &&
        String(bySid.session_kind) === "workflow_driver"
      ) {
        row = bySid;
      }
    }
    if (!row) {
      throw new RuntimeRequestError("not_found", `workflow run '${trimmed}' not found`);
    }
    const driverSid = String(row.session_id);
    const runId = String(row.start_input_message_id ?? trimmed);
    const runDoc = await getJournalEntry<WorkflowRunJournalRecord>(store, driverSid, workflowRunKey(runId));
    return {
      row,
      driverSid,
      runId,
      driverTarget: createTargetRef(store.storeId, driverSid),
      name: extractWorkflowNameFromRow(row),
      runDoc,
    };
  }

  private selectNodeEntry(
    nodes: readonly WorkflowNodeJournalRecord[],
    nodeName: string | null | undefined,
    nodeSessionId: string | null | undefined,
  ): WorkflowNodeJournalRecord {
    const hasName = typeof nodeName === "string" && nodeName.trim().length > 0;
    const hasSid = typeof nodeSessionId === "string" && nodeSessionId.trim().length > 0;
    if (!hasName && !hasSid) {
      throw new RuntimeRequestError("invalid_options", "specify 'node' or 'node_session_id'");
    }
    let matches: WorkflowNodeJournalRecord[];
    if (hasSid) {
      const wantedSid = nodeSessionId!.trim();
      matches = nodes.filter((n) => n.session_id === wantedSid);
      if (hasName && matches.length > 0) {
        const wantedName = nodeName!.trim();
        matches = matches.filter((n) => n.path === wantedName);
      }
    } else {
      const wantedName = nodeName!.trim();
      matches = nodes.filter((n) => n.path === wantedName);
    }

    const uniqueSids = [...new Set(matches.map((m) => m.session_id))];
    const uniqueIterPaths = new Set(matches.map((m) => canonicalJson(m.iteration_path ?? [])));
    if (uniqueSids.length === 0) {
      throw new RuntimeRequestError(
        "not_found",
        `workflow node '${hasSid ? nodeSessionId : nodeName}' not found`,
      );
    }
    if (!hasSid && uniqueSids.length > 1 && uniqueIterPaths.size > 1) {
      throw new RuntimeRequestError(
        "invalid_options",
        `workflow node '${nodeName}' has multiple instances (${uniqueSids.join(", ")}); specify --node-session / node_session_id (see 'ps <run_id>')`,
      );
    }
    return matches.reduce((a, b) => {
      if (b.continuation !== a.continuation) return b.continuation > a.continuation ? b : a;
      if (b.attempt !== a.attempt) return b.attempt > a.attempt ? b : a;
      return b.updated_at_ms >= a.updated_at_ms ? b : a;
    });
  }

  // ═══════════════════════════════════════════════════════════════════════
  // 1. templates / syntax / check
  // ═══════════════════════════════════════════════════════════════════════

  async templates(): Promise<Record<string, unknown>> {
    const { toolCtx, parentSid, parentDesc, parentCfg } = await this.requireParentContext();
    const { effectiveTools, effectiveSkills } = this.computeEffectiveCeilings(toolCtx, parentCfg);

    let list: WorkflowTemplateSummary[] = [];
    const cat = this.templateCatalog;
    if (cat) {
      const allowed = cat.allowedTemplates;
      if (allowed === undefined || allowed === null || allowed.size > 0) {
        if (cat.list) {
          const raw = await cat.list({
            parentDescriptor: parentDesc,
            parentSessionId: parentSid,
            allowedTemplates: allowed ?? null,
          });
          list = raw.filter((item) => allowed == null || allowed.has(item.name));
        } else if (allowed != null) {
          list = [...allowed].sort(compareCodePoints).map((name) => ({ name }));
        }
      }
    }

    return {
      templates: list,
      output_mode: this.outputMode,
      allow_inline_yaml: this.allowInlineYaml,
      allow_workspace_files: this.allowWorkspaceFiles,
      default_background: this.defaultBackground,
      ceiling: {
        tools: effectiveTools ? [...effectiveTools].sort(compareCodePoints) : null,
        skills: effectiveSkills ? [...effectiveSkills].sort(compareCodePoints) : null,
        max_concurrency: this.ceiling?.maxConcurrency ?? null,
        default_budget: this.ceiling?.defaultBudget ?? null,
      },
    };
  }

  syntax(): Record<string, unknown> {
    return {
      output_mode: this.outputMode,
      syntax: WORKFLOW_YAML_SYNTAX_CARD,
    };
  }

  async check(req: WorkflowCheckRequest): Promise<Record<string, unknown>> {
    const { toolCtx, parentSid, parentDesc, parentCfg } = await this.requireParentContext();
    try {
      const { spec, source, effectiveTools, effectiveSkills } = await this.compileAndValidate(req, {
        toolCtx,
        parentSid,
        parentDesc,
        parentCfg,
      });
      const graphSummary = buildWorkflowGraphSummary(spec);
      const leafIds = spec.collectAgentIds();
      return {
        valid: true,
        source,
        name: spec.name,
        node_count: leafIds.length,
        leaves: leafIds,
        graph: graphSummary,
        allowed_tools: effectiveTools ? [...effectiveTools].sort(compareCodePoints) : null,
        allowed_skills: effectiveSkills ? [...effectiveSkills].sort(compareCodePoints) : null,
      };
    } catch (err) {
      if (err instanceof WorkflowYamlError || err instanceof WorkflowSpecError) {
        return {
          valid: false,
          code: err.code,
          problems: [...err.problems],
        };
      }
      throw err;
    }
  }

  // ═══════════════════════════════════════════════════════════════════════
  // 2. run
  // ═══════════════════════════════════════════════════════════════════════

  async run(req: WorkflowRunRequest): Promise<Record<string, unknown>> {
    const startedAt = Date.now();
    const { toolCtx, parentSid, parentRow, parentDesc, parentCfg, parentTarget, tenantId, principalId } =
      await this.requireParentContext();
    this.assertCanMutateOrStart(parentRow, parentCfg, { checkDepth: true });

    const compiled = await this.compileAndValidate(req, {
      toolCtx,
      parentSid,
      parentDesc,
      parentCfg,
    });
    let spec = compiled.spec;

    const effectiveBackground = req.background !== undefined ? req.background : this.defaultBackground;
    const mode: "sync" | "bg" = effectiveBackground ? "bg" : "sync";
    const timeoutS = clampTimeoutS(req.timeoutS, this.defaultSyncTimeoutS);

    const beforeCtx = await this.fireHook<WorkflowBeforeRunCtx>(
      HookPoint.WORKFLOW_BEFORE_RUN,
      {
        directive: HookDirective.CONTINUE,
        sessionId: parentSid,
        roundIndex: 0,
        values: {},
        parentSessionId: parentSid,
        name: spec.name,
        source: compiled.source,
        isResume: false,
        mode,
        spec: structuredClone(spec.toDict()) as unknown as Record<string, unknown>,
        resumeMeta: null,
        rejectReason: null,
      },
      toolCtx,
    );
    if (beforeCtx.directive === HookDirective.SKIP) {
      throw new RuntimeRequestError(
        "forbidden",
        beforeCtx.rejectReason || `workflow '${spec.name}' rejected by before_run hook`,
      );
    }
    spec = WorkflowSpec.fromJson(beforeCtx.spec);

    const toolCallId = toolCtx.toolCallId ?? `wf_${randomBytes(4).toString("hex")}`;
    const callRef: MessageRef = {
      store_id: this.runtime.store.storeId,
      session_id: parentSid,
      id: toolCtx.assistantSeq ?? 1,
      seq: toolCtx.assistantSeq ?? 1,
      role: "assistant",
      tool_call_id: toolCallId,
      send_index: toolCtx.sendIndex ?? 1,
      round_index: 0,
    };
    const actor = createTrustedActor(tenantId, principalId, parentSid, {
      call_ref: callRef,
      tool_call_id: toolCallId,
    });

    const parentOwnerEpoch = toolCtx.ownerEpoch ?? asInt(parentRow.owner_epoch);
    const parentCancelSeq = toolCtx.cancelSeq ?? asInt(parentRow.cancel_seq);
    const syncWait =
      mode === "sync"
        ? {
            parent_owner_epoch: Math.trunc(parentOwnerEpoch),
            parent_cancel_seq: Math.trunc(parentCancelSeq),
          }
        : null;

    // Serialize maxActiveWorkflows check + submitWorkflow per parent (NEVER wraps sync wait).
    const handle = await this.withParentSubmitLock(parentSid, async () => {
      if (this.maxActiveWorkflows !== null && this.maxActiveWorkflows > 0) {
        const active = await this.runtime.store.listWorkflowDrivers(parentSid, {
          activeOnly: true,
          limit: this.maxActiveWorkflows + 1,
        });
        if (active.length >= this.maxActiveWorkflows) {
          throw new RuntimeRequestError(
            "capacity_exceeded",
            `active workflow limit reached (${active.length}/${this.maxActiveWorkflows}); wait for or kill an active workflow first`,
          );
        }
      }
      return submitWorkflow(this.runtime.client, parentTarget, spec, {
        messageId: `workflow:${toolCallId}`,
        actor,
        descriptor: toolCtx.descriptor ?? parentDesc,
        note: req.note ?? null,
        allowedTools: compiled.effectiveTools ? [...compiled.effectiveTools].sort(compareCodePoints) : null,
        toolExclude:
          compiled.excludeTools.size > 0 ? [...compiled.excludeTools].sort(compareCodePoints) : null,
        allowedSkills: compiled.effectiveSkills
          ? [...compiled.effectiveSkills].sort(compareCodePoints)
          : null,
        ownerEpoch: toolCtx.ownerEpoch ?? null,
        syncWait,
        deferWake: true,
      });
    });

    const graphSummary = buildWorkflowGraphSummary(spec);
    const leafIds = spec.collectAgentIds();
    await this.fireHook<WorkflowStartedCtx>(
      HookPoint.WORKFLOW_STARTED,
      {
        directive: HookDirective.CONTINUE,
        sessionId: parentSid,
        roundIndex: 0,
        values: {},
        parentSessionId: parentSid,
        driverSessionId: handle.target.session_id,
        runId: handle.runId,
        name: spec.name,
        mode,
        nodeCount: leafIds.length,
        graphSummary,
        newlyCreated: handle.newlyCreated,
      },
      toolCtx,
    );

    // Publish wake strictly AFTER WORKFLOW_STARTED so listeners see started before driver executes!
    await this.runtime.wakeTransport.publishWake(handle.target.session_id, { reason: "workflow_submit" });

    if (mode === "bg") {
      return {
        status: "running",
        run_id: handle.runId,
        driver_session_id: handle.target.session_id,
        name: spec.name,
        mode: "bg",
        node_count: leafIds.length,
        ...(req.note?.trim() ? { note: req.note.trim() } : {}),
      };
    }

    return this.awaitSyncDriverInput({
      parentSid,
      parentTarget,
      driverTarget: handle.target,
      inputRef: handle.inputRef,
      runId: handle.runId,
      name: spec.name,
      actor,
      timeoutS,
      startedAt,
      toolCtx,
    });
  }

  private async awaitSyncDriverInput(params: {
    parentSid: string;
    parentTarget: TargetRef;
    driverTarget: TargetRef;
    inputRef: InputRef;
    runId: string;
    name: string;
    actor: TrustedActor;
    timeoutS: number;
    startedAt: number;
    toolCtx: ToolRuntimeContext;
  }): Promise<Record<string, unknown>> {
    const {
      parentSid,
      parentTarget,
      driverTarget,
      inputRef,
      runId,
      name,
      actor,
      timeoutS,
      startedAt,
      toolCtx,
    } = params;
    const deadlineMs = Date.now() + Math.trunc(timeoutS * 1000);

    try {
      const res = await this.runtime.worker.withSuspendedSlot(parentSid, () =>
        this.runtime.client.wait(inputRef, {
          actor,
          deadlineMs,
          signal: toolCtx.signal,
        }),
      );
      const durationMs = Math.max(0, Date.now() - startedAt);
      const runDoc = await getJournalEntry<WorkflowRunJournalRecord>(
        this.runtime.store,
        driverTarget.session_id,
        workflowRunKey(runId),
      );
      const outcome = formatCompactOutcome({
        runId,
        driverSid: driverTarget.session_id,
        name,
        result: res,
        runDoc,
        durationMs,
      });
      const errArr = Array.isArray(outcome.errors) ? outcome.errors : [];
      await this.fireHook<WorkflowSettledCtx>(
        HookPoint.WORKFLOW_SETTLED,
        {
          directive: HookDirective.CONTINUE,
          sessionId: parentSid,
          roundIndex: 0,
          values: {},
          parentSessionId: parentSid,
          driverSessionId: driverTarget.session_id,
          runId,
          name,
          status: String(outcome.status),
          degradedToBg: false,
          durationMs,
          errorCount: errArr.length,
        },
        toolCtx,
      );
      return outcome;
    } catch (err) {
      if (toolCtx.signal?.aborted || err instanceof SessionLeaseLost) {
        // Invariant 4: NEVER call promoteSyncWaitToAsync when parent is aborted or lost lease.
        throw err;
      }
      if (!(err instanceof WaitTimeout)) {
        throw err;
      }
      const promo = await this.runtime.port.promoteSyncWaitToAsync(driverTarget, {
        actor,
        expectedMessageId: inputRef.message_id,
        parentTarget,
      });
      const durationMs = Math.max(0, Date.now() - startedAt);
      if (!promo.promoted && promo.settledResult) {
        const runDoc = await getJournalEntry<WorkflowRunJournalRecord>(
          this.runtime.store,
          driverTarget.session_id,
          workflowRunKey(runId),
        );
        const outcome = formatCompactOutcome({
          runId,
          driverSid: driverTarget.session_id,
          name,
          result: promo.settledResult,
          runDoc,
          durationMs,
        });
        const errArr = Array.isArray(outcome.errors) ? outcome.errors : [];
        await this.fireHook<WorkflowSettledCtx>(
          HookPoint.WORKFLOW_SETTLED,
          {
            directive: HookDirective.CONTINUE,
            sessionId: parentSid,
            roundIndex: 0,
            values: {},
            parentSessionId: parentSid,
            driverSessionId: driverTarget.session_id,
            runId,
            name,
            status: String(outcome.status),
            degradedToBg: false,
            durationMs,
            errorCount: errArr.length,
          },
          toolCtx,
        );
        return outcome;
      }

      await this.fireHook<WorkflowSettledCtx>(
        HookPoint.WORKFLOW_SETTLED,
        {
          directive: HookDirective.CONTINUE,
          sessionId: parentSid,
          roundIndex: 0,
          values: {},
          parentSessionId: parentSid,
          driverSessionId: driverTarget.session_id,
          runId,
          name,
          status: "running_in_background",
          degradedToBg: true,
          durationMs,
          errorCount: 0,
        },
        toolCtx,
      );
      return {
        status: "running_in_background",
        run_id: runId,
        driver_session_id: driverTarget.session_id,
        name,
        timeout_s: timeoutS,
        duration_ms: durationMs,
        message:
          "Workflow exceeded sync timeout and continues in the background. Use wait or ps to check progress.",
      };
    }
  }

  // ═══════════════════════════════════════════════════════════════════════
  // 3. send (dual semantics: running leaf follow-up/steer vs terminal resume_run)
  // ═══════════════════════════════════════════════════════════════════════

  async send(req: WorkflowSendRequest): Promise<Record<string, unknown>> {
    const startedAt = Date.now();
    const { toolCtx, parentSid, parentRow, parentCfg, parentTarget, tenantId, principalId } =
      await this.requireParentContext();
    this.assertCanMutateOrStart(parentRow, parentCfg, { checkDepth: false });

    const message = String(req.message ?? "").trim();
    if (!message) {
      throw new RuntimeRequestError("invalid_options", "send requires a non-empty message");
    }

    const owned = await this.resolveOwnedDriver(parentSid, req.runId);
    const { row: driverRow, driverSid, runId, driverTarget, name, runDoc } = owned;
    const isTerminal =
      runDoc?.aggregate_delivered === true ||
      runDoc?.status === "completed" ||
      runDoc?.status === "failed" ||
      runDoc?.status === "cancelled";

    const toolCallId = toolCtx.toolCallId ?? `wfs_${randomBytes(4).toString("hex")}`;
    const callRef: MessageRef = {
      store_id: this.runtime.store.storeId,
      session_id: parentSid,
      id: toolCtx.assistantSeq ?? 1,
      seq: toolCtx.assistantSeq ?? 1,
      role: "assistant",
      tool_call_id: toolCallId,
      send_index: toolCtx.sendIndex ?? 1,
      round_index: 0,
    };
    const actor = createTrustedActor(tenantId, principalId, parentSid, {
      call_ref: callRef,
      tool_call_id: toolCallId,
    });
    const messageId = `inp_${sha256Canonical(["workflow_mgr_send", callRef, toolCallId, runId, req.node]).slice(0, 56)}`;

    if (!isTerminal) {
      if ((req.timeoutS !== undefined && req.timeoutS !== null) || req.background === false) {
        throw new RuntimeRequestError(
          "invalid_options",
          `Cannot synchronously wait when sending to a running leaf node; send is non-blocking for running leaves — use 'wait ${runId}' to await workflow completion.`,
        );
      }
      const nodes = await listWorkflowNodeEntries(this.runtime.store, driverSid);
      const entry = this.selectNodeEntry(nodes, req.node, req.nodeSessionId);
      const leafTarget = createTargetRef(this.runtime.store.storeId, entry.session_id);
      const delivery = req.steer === true ? "steer" : "follow_up";
      const rcpt = await this.runtime.client.send(leafTarget, message, {
        messageId,
        actor,
        priority: req.steer === true ? "urgent" : "normal",
      });
      await this.fireHook<WorkflowSignaledCtx>(
        HookPoint.WORKFLOW_SIGNALED,
        {
          directive: HookDirective.CONTINUE,
          sessionId: parentSid,
          roundIndex: 0,
          values: {},
          action: req.steer === true ? "steer" : "send",
          parentSessionId: parentSid,
          driverSessionId: driverSid,
          runId,
          name,
          node: entry.path,
          targetSessionId: leafTarget.session_id,
          driverVoided: false,
        },
        toolCtx,
      );
      return {
        status: "sent_to_leaf",
        run_id: runId,
        driver_session_id: driverSid,
        ...(name ? { name } : {}),
        node: entry.path,
        node_session_id: leafTarget.session_id,
        message_id: rcpt.input_ref?.message_id ?? messageId,
        delivery,
      };
    }

    // Terminal workflow -> validate continuation plan, fire WORKFLOW_BEFORE_RUN(isResume=true), single-tx resumeRun
    const driverDesc = validateRuntimeDescriptor(
      JSON.parse(String(driverRow.descriptor_json)) as Record<string, unknown>,
    );
    const wfCfg = driverDesc.config.workflow as Record<string, unknown> | undefined;
    if (!wfCfg?.spec || typeof wfCfg.spec !== "object") {
      throw new RuntimeRequestError("invalid_options", "workflow spec missing from driver descriptor");
    }
    const spec = WorkflowSpec.fromJson(wfCfg.spec as Record<string, unknown>);
    let targetNode = String(req.node ?? "").trim();
    if (!targetNode && req.nodeSessionId) {
      const nodes = await listWorkflowNodeEntries(this.runtime.store, driverSid);
      targetNode = this.selectNodeEntry(nodes, null, req.nodeSessionId).path;
    }
    if (!targetNode) {
      throw new RuntimeRequestError("invalid_options", "resume send requires 'node'");
    }
    let plan: ReturnType<typeof planContinuation>;
    try {
      plan = planContinuation(spec, targetNode);
    } catch (err) {
      throw new RuntimeRequestError("invalid_options", err instanceof Error ? err.message : String(err));
    }

    const effectiveBackground = req.background !== undefined ? req.background : this.defaultBackground;
    const mode: "sync" | "bg" = effectiveBackground ? "bg" : "sync";
    const timeoutS = clampTimeoutS(req.timeoutS, this.defaultSyncTimeoutS);

    const beforeCtx = await this.fireHook<WorkflowBeforeRunCtx>(
      HookPoint.WORKFLOW_BEFORE_RUN,
      {
        directive: HookDirective.CONTINUE,
        sessionId: parentSid,
        roundIndex: 0,
        values: {},
        parentSessionId: parentSid,
        name: spec.name,
        source: "resume",
        isResume: true,
        mode,
        spec: structuredClone(spec.toDict()) as unknown as Record<string, unknown>,
        resumeMeta: {},
        rejectReason: null,
      },
      toolCtx,
    );
    if (beforeCtx.directive === HookDirective.SKIP) {
      throw new RuntimeRequestError(
        "forbidden",
        beforeCtx.rejectReason || `workflow resume for '${spec.name}' rejected by before_run hook`,
      );
    }
    const resumeMeta =
      beforeCtx.resumeMeta &&
      typeof beforeCtx.resumeMeta === "object" &&
      !Array.isArray(beforeCtx.resumeMeta) &&
      Object.keys(beforeCtx.resumeMeta).length > 0
        ? beforeCtx.resumeMeta
        : null;

    const parentOwnerEpoch = toolCtx.ownerEpoch ?? asInt(parentRow.owner_epoch);
    const parentCancelSeq = toolCtx.cancelSeq ?? asInt(parentRow.cancel_seq);
    const syncWait =
      mode === "sync"
        ? {
            parent_owner_epoch: Math.trunc(parentOwnerEpoch),
            parent_cancel_seq: Math.trunc(parentCancelSeq),
          }
        : null;

    const handle = await resumeRun(this.runtime.client, driverTarget, {
      nodeId: targetNode,
      message,
      messageId,
      actor,
      resumeMeta,
      syncWait,
      deferWake: true,
    });

    await this.fireHook<WorkflowSignaledCtx>(
      HookPoint.WORKFLOW_SIGNALED,
      {
        directive: HookDirective.CONTINUE,
        sessionId: parentSid,
        roundIndex: 0,
        values: {},
        action: "resume",
        parentSessionId: parentSid,
        driverSessionId: driverSid,
        runId,
        name: spec.name,
        node: targetNode,
        targetSessionId: driverSid,
        driverVoided: false,
      },
      toolCtx,
    );

    await this.runtime.wakeTransport.publishWake(driverSid, { reason: "workflow_resume" });

    if (mode === "bg") {
      return {
        status: "resumed",
        run_id: runId,
        driver_session_id: driverSid,
        name: spec.name,
        node: targetNode,
        invalidated_nodes: [...plan.invalidated],
      };
    }

    return this.awaitSyncDriverInput({
      parentSid,
      parentTarget,
      driverTarget,
      inputRef: handle.inputRef,
      runId,
      name: spec.name,
      actor,
      timeoutS,
      startedAt,
      toolCtx,
    });
  }

  // ═══════════════════════════════════════════════════════════════════════
  // 4. ps
  // ═══════════════════════════════════════════════════════════════════════

  async ps(req: WorkflowPsRequest = {}): Promise<Record<string, unknown>> {
    const { parentSid } = await this.requireParentContext();
    const store = this.runtime.store;

    if (typeof req.runId === "string" && req.runId.trim()) {
      const owned = await this.resolveOwnedDriver(parentSid, req.runId.trim());
      const nodes = await listWorkflowNodeEntries(store, owned.driverSid);
      return {
        run_id: owned.runId,
        driver_session_id: owned.driverSid,
        ...(owned.name ? { name: owned.name } : {}),
        status: owned.runDoc?.status ?? String(owned.row.execution_state),
        execution_state: String(owned.row.execution_state),
        lifecycle: String(owned.row.lifecycle),
        execution_revision: owned.runDoc?.execution_revision ?? 0,
        aggregate_delivered: owned.runDoc?.aggregate_delivered === true,
        ...(owned.runDoc?.note ? { note: owned.runDoc.note } : {}),
        nodes: nodes.map((n) => ({
          node: n.path,
          node_session_id: n.session_id,
          ...(n.iteration_path && n.iteration_path.length > 0 ? { iteration_path: n.iteration_path } : {}),
          status: n.status,
          attempt: n.attempt,
          continuation: n.continuation,
          ...(n.error ? { error: n.error } : {}),
          preview: truncatePreview(n.final_text, 200),
        })),
      };
    }

    const limit = Math.max(1, Math.min(req.limit ?? DEFAULT_WORKFLOW_PS_LIMIT, 100));
    const rows = await store.listWorkflowDrivers(parentSid, {
      activeOnly: req.all !== true,
      limit,
    });
    const workflows: Record<string, unknown>[] = [];
    for (const r of rows) {
      const driverSid = String(r.session_id);
      const runId = String(r.start_input_message_id ?? driverSid);
      const runDoc = await getJournalEntry<WorkflowRunJournalRecord>(store, driverSid, workflowRunKey(runId));
      const resObj = runDoc?.result as Partial<WorkflowResult> | null | undefined;
      workflows.push({
        run_id: runId,
        driver_session_id: driverSid,
        name: extractWorkflowNameFromRow(r) ?? runId,
        status: runDoc?.status ?? String(r.execution_state),
        execution_state: String(r.execution_state),
        lifecycle: String(r.lifecycle),
        created_at_ms: runDoc?.created_at_ms ?? asInt(r.created_at),
        ...(runDoc?.note ? { note: runDoc.note } : {}),
        error_count: Array.isArray(resObj?.errors) ? resObj.errors.length : 0,
      });
    }
    return {
      workflows,
      count: workflows.length,
      include_all: req.all === true,
    };
  }

  // ═══════════════════════════════════════════════════════════════════════
  // 5. logs
  // ═══════════════════════════════════════════════════════════════════════

  async logs(req: WorkflowLogsRequest): Promise<Record<string, unknown>> {
    const { toolCtx, parentSid, parentCfg, tenantId, principalId } = await this.requireParentContext();
    const owned = await this.resolveOwnedDriver(parentSid, req.runId);
    const store = this.runtime.store;
    const nodes = await listWorkflowNodeEntries(store, owned.driverSid);
    const entry = this.selectNodeEntry(nodes, req.node, req.nodeSessionId);
    const leafTarget = createTargetRef(store.storeId, entry.session_id);
    const actor = createTrustedActor(tenantId, principalId, parentSid);

    await this.runtime.client.inspect(leafTarget, { actor });
    const tail = Math.max(
      1,
      Math.min(MAX_WORKFLOW_LOGS_TAIL, Math.trunc(req.tail ?? DEFAULT_WORKFLOW_LOGS_TAIL)),
    );
    const rows = await store.historyRecords(leafTarget.session_id, {
      source: "messages",
      limit: tail,
      latest: true,
    });

    const exportPath =
      typeof req.exportFile === "string" && req.exportFile.trim() ? req.exportFile.trim() : null;
    if (exportPath !== null) {
      if (parentCfg.read_only === true) {
        throw new RuntimeRequestError("forbidden", "logs --export-file is forbidden in read-only mode");
      }
      if (isSuspiciousWorkspaceRelPath(exportPath)) {
        throw new RuntimeRequestError(
          "forbidden",
          `export path '${exportPath}' escapes workspace or targets forbidden path`,
        );
      }
      const env = this.resolveEnv(toolCtx);
      if (!env) {
        throw new RuntimeRequestError("feature_unavailable", "no RuntimeEnv / FileBackend is configured");
      }
      const text = rows.map((r) => JSON.stringify(r)).join("\n") + (rows.length > 0 ? "\n" : "");
      const fb = env.effectiveFileBackend;
      if (!isLocalFileBackend(fb)) {
        let target: ReturnType<typeof fb.resolveTarget>;
        try {
          target = fb.resolveTarget(exportPath, env, "write");
        } catch (err) {
          throw new RuntimeRequestError(
            "forbidden",
            `export path '${exportPath}' rejected: ${err instanceof Error ? err.message : String(err)}`,
          );
        }
        assertStrictlyInsideWorkspaceRoot(target, env, exportPath);
        if (await fb.lstat(target)) {
          throw new RuntimeRequestError(
            "workflow_export_path_exists",
            `export path '${exportPath}' already exists`,
          );
        }
        await fb.writeBytes(target, Buffer.from(text, "utf8"), { mode: 0o600, mkdirp: true });
      } else {
        let targetPath: string;
        let lexTarget: ReturnType<typeof lexicalResolveTarget>;
        try {
          lexTarget = lexicalResolveTarget(exportPath, env, "write");
          assertStrictlyInsideWorkspaceRoot(lexTarget, env, exportPath);
          targetPath = safePath(exportPath, "w", env);
        } catch (err) {
          if (err instanceof RuntimeRequestError) throw err;
          throw new RuntimeRequestError(
            "forbidden",
            `export path '${exportPath}' rejected: ${err instanceof Error ? err.message : String(err)}`,
          );
        }
        const rawLexical = targetToLogicalPath(lexTarget);
        try {
          fs.lstatSync(rawLexical);
          throw new RuntimeRequestError(
            "workflow_export_path_exists",
            `export path '${exportPath}' already exists`,
          );
        } catch (e) {
          if (e instanceof RuntimeRequestError) throw e;
        }
        fs.mkdirSync(path.dirname(targetPath), { recursive: true });
        try {
          const fd = fs.openSync(targetPath, "wx", 0o600);
          try {
            fs.writeFileSync(fd, text, "utf8");
          } finally {
            fs.closeSync(fd);
          }
        } catch (e) {
          const code = (e as NodeJS.ErrnoException)?.code;
          if (code === "EEXIST") {
            throw new RuntimeRequestError(
              "workflow_export_path_exists",
              `export path '${exportPath}' already exists`,
            );
          }
          throw e;
        }
      }
      return {
        status: "exported",
        run_id: owned.runId,
        node: entry.path,
        node_session_id: entry.session_id,
        path: exportPath,
        records: rows.length,
      };
    }

    return {
      run_id: owned.runId,
      driver_session_id: owned.driverSid,
      ...(owned.name ? { name: owned.name } : {}),
      node: entry.path,
      node_session_id: entry.session_id,
      status: entry.status,
      attempt: entry.attempt,
      continuation: entry.continuation,
      ...(entry.error ? { error: entry.error } : {}),
      messages: rows.map((r) => ({
        seq: r.seq != null ? String(r.seq) : undefined,
        role: r.role,
        ...(r.name ? { name: r.name } : {}),
        preview: truncatePreview(r.content ?? r.content_json ?? "", 500),
      })),
    };
  }

  // ═══════════════════════════════════════════════════════════════════════
  // 6. wait
  // ═══════════════════════════════════════════════════════════════════════

  async wait(req: WorkflowWaitRequest): Promise<Record<string, unknown>> {
    const startedAt = Date.now();
    const { toolCtx, parentSid, parentRow, parentTarget, tenantId, principalId } =
      await this.requireParentContext();
    const store = this.runtime.store;
    const mode: "all" | "any" = req.mode === "any" ? "any" : "all";
    const timeoutS = clampTimeoutS(req.timeoutS, this.defaultSyncTimeoutS);

    const rawList = Array.isArray(req.runIds)
      ? req.runIds
          .flatMap((t) => String(t).split(","))
          .map((s) => s.trim())
          .filter(Boolean)
      : String(req.runIds ?? "all")
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean);
    if (rawList.length === 0) {
      rawList.push("all");
    }

    interface WaitTargetItem {
      driverSid: string;
      runId: string;
      target: TargetRef;
      name: string;
    }

    const targets: WaitTargetItem[] = [];
    if (rawList.length === 1 && rawList[0]!.toLowerCase() === "all") {
      const activeRows = await store.listWorkflowDrivers(parentSid, { activeOnly: true, limit: 30 });
      if (activeRows.length === 0) {
        return {
          mode,
          status: "no_active_workflows",
          completed: [],
          still_running: [],
        };
      }
      for (const r of activeRows) {
        const driverSid = String(r.session_id);
        const runId = String(r.start_input_message_id ?? driverSid);
        targets.push({
          driverSid,
          runId,
          target: createTargetRef(store.storeId, driverSid),
          name: extractWorkflowNameFromRow(r) ?? runId,
        });
      }
    } else {
      const dedup = new Map<string, WaitTargetItem>();
      for (const id of rawList) {
        const owned = await this.resolveOwnedDriver(parentSid, id);
        dedup.set(owned.driverSid, {
          driverSid: owned.driverSid,
          runId: owned.runId,
          target: owned.driverTarget,
          name: owned.name ?? owned.runId,
        });
      }
      targets.push(...dedup.values());
    }

    const actor = createTrustedActor(tenantId, principalId, parentSid);
    const parentOwnerEpoch = toolCtx.ownerEpoch ?? asInt(parentRow.owner_epoch);
    const parentCancelSeq = toolCtx.cancelSeq ?? asInt(parentRow.cancel_seq);

    interface AttachedItem extends WaitTargetItem {
      inputRef: InputRef;
    }

    const attached: AttachedItem[] = [];
    const alreadyCompleted: Record<string, unknown>[] = [];

    const rollbackAttached = async (excludeSids?: ReadonlySet<string>): Promise<void> => {
      for (const item of attached) {
        if (excludeSids?.has(item.driverSid)) continue;
        try {
          await this.runtime.port.promoteSyncWaitToAsync(item.target, {
            actor,
            expectedMessageId: item.inputRef.message_id,
            parentTarget,
          });
        } catch {
          // Best-effort rollback
        }
      }
    };

    try {
      for (const item of targets) {
        const att = await this.runtime.port.attachSyncWait(item.target, {
          actor,
          parentTarget,
          parentOwnerEpoch,
          parentCancelSeq,
        });
        if (att.alreadySettled) {
          const runDoc = await getJournalEntry<WorkflowRunJournalRecord>(
            store,
            item.driverSid,
            workflowRunKey(item.runId),
          );
          alreadyCompleted.push({
            ...formatCompactOutcome({
              runId: item.runId,
              driverSid: item.driverSid,
              name: item.name,
              result: att.latestResult,
              runDoc,
            }),
            already_settled: true,
            ...(att.parentHasUnconsumedResult
              ? {
                  note: "An async workflow_result for this run is already queued in parent inbox.",
                }
              : {}),
          });
          if (mode === "any") break;
        } else if (att.inputRef) {
          attached.push({ ...item, inputRef: att.inputRef });
        }
      }
    } catch (err) {
      if (!toolCtx.signal?.aborted && !(err instanceof SessionLeaseLost)) {
        await rollbackAttached();
      }
      throw err;
    }

    const emitSettled = async (
      item: WaitTargetItem,
      status: string,
      degradedToBg: boolean,
      durationMs: number,
      errorCount: number,
    ): Promise<void> => {
      await this.fireHook<WorkflowSettledCtx>(
        HookPoint.WORKFLOW_SETTLED,
        {
          directive: HookDirective.CONTINUE,
          sessionId: parentSid,
          roundIndex: 0,
          values: {},
          parentSessionId: parentSid,
          driverSessionId: item.driverSid,
          runId: item.runId,
          name: item.name,
          status,
          degradedToBg,
          durationMs,
          errorCount,
        },
        toolCtx,
      );
    };

    if (mode === "any" && alreadyCompleted.length > 0) {
      const durationMs = Math.max(0, Date.now() - startedAt);
      const alsoCompleted: Record<string, unknown>[] = [];
      const stillRunning: Record<string, unknown>[] = [];
      for (const item of attached) {
        const promo = await this.runtime.port.promoteSyncWaitToAsync(item.target, {
          actor,
          expectedMessageId: item.inputRef.message_id,
          parentTarget,
        });
        if (!promo.promoted && promo.settledResult) {
          const runDoc = await getJournalEntry<WorkflowRunJournalRecord>(
            store,
            item.driverSid,
            workflowRunKey(item.runId),
          );
          const out = formatCompactOutcome({
            runId: item.runId,
            driverSid: item.driverSid,
            name: item.name,
            result: promo.settledResult,
            runDoc,
            durationMs,
          });
          alsoCompleted.push(out);
          await emitSettled(
            item,
            String(out.status),
            false,
            durationMs,
            Array.isArray(out.errors) ? out.errors.length : 0,
          );
        } else {
          stillRunning.push({
            run_id: item.runId,
            driver_session_id: item.driverSid,
            name: item.name,
            state: promo.state,
          });
          await emitSettled(item, "running_in_background", true, durationMs, 0);
        }
      }
      return {
        mode,
        completed: alreadyCompleted,
        ...(alsoCompleted.length > 0 ? { also_completed: alsoCompleted } : {}),
        still_running: stillRunning,
      };
    }

    if (attached.length === 0) {
      return {
        mode,
        completed: alreadyCompleted,
        still_running: [],
      };
    }

    const deadlineMs = Date.now() + Math.trunc(timeoutS * 1000);
    const localAbort = new AbortController();
    const onParentAbort = (): void => {
      localAbort.abort(toolCtx.signal?.reason);
    };
    if (toolCtx.signal) {
      if (toolCtx.signal.aborted) onParentAbort();
      else toolCtx.signal.addEventListener("abort", onParentAbort, { once: true });
    }

    if (mode === "all") {
      const settledMap = new Map<string, Result>();
      try {
        await this.runtime.worker.withSuspendedSlot(parentSid, async () => {
          const waiters = attached.map(async (item) => {
            try {
              const res = await this.runtime.client.wait(item.inputRef, {
                actor,
                deadlineMs,
                signal: localAbort.signal,
              });
              settledMap.set(item.driverSid, res);
            } catch (err) {
              if (toolCtx.signal?.aborted || err instanceof SessionLeaseLost) {
                localAbort.abort(err);
                throw err;
              }
              if (err instanceof WaitTimeout || localAbort.signal.aborted) {
                return;
              }
              localAbort.abort(err);
              throw err;
            }
          });
          try {
            await Promise.all(waiters);
          } finally {
            localAbort.abort("wait_all_finished");
            await Promise.allSettled(waiters);
          }
        });
      } catch (err) {
        if (!toolCtx.signal?.aborted && !(err instanceof SessionLeaseLost)) {
          await rollbackAttached(new Set(settledMap.keys()));
        }
        throw err;
      } finally {
        toolCtx.signal?.removeEventListener("abort", onParentAbort);
      }

      const durationMs = Math.max(0, Date.now() - startedAt);
      const completed = [...alreadyCompleted];
      const stillRunning: Record<string, unknown>[] = [];
      for (const item of attached) {
        const directRes = settledMap.get(item.driverSid);
        if (directRes) {
          const runDoc = await getJournalEntry<WorkflowRunJournalRecord>(
            store,
            item.driverSid,
            workflowRunKey(item.runId),
          );
          const out = formatCompactOutcome({
            runId: item.runId,
            driverSid: item.driverSid,
            name: item.name,
            result: directRes,
            runDoc,
            durationMs,
          });
          completed.push(out);
          await emitSettled(
            item,
            String(out.status),
            false,
            durationMs,
            Array.isArray(out.errors) ? out.errors.length : 0,
          );
          continue;
        }
        const promo = await this.runtime.port.promoteSyncWaitToAsync(item.target, {
          actor,
          expectedMessageId: item.inputRef.message_id,
          parentTarget,
        });
        if (!promo.promoted && promo.settledResult) {
          const runDoc = await getJournalEntry<WorkflowRunJournalRecord>(
            store,
            item.driverSid,
            workflowRunKey(item.runId),
          );
          const out = formatCompactOutcome({
            runId: item.runId,
            driverSid: item.driverSid,
            name: item.name,
            result: promo.settledResult,
            runDoc,
            durationMs,
          });
          completed.push(out);
          await emitSettled(
            item,
            String(out.status),
            false,
            durationMs,
            Array.isArray(out.errors) ? out.errors.length : 0,
          );
        } else {
          stillRunning.push({
            run_id: item.runId,
            driver_session_id: item.driverSid,
            name: item.name,
            state: promo.state,
          });
          await emitSettled(item, "running_in_background", true, durationMs, 0);
        }
      }
      return {
        mode,
        completed,
        still_running: stillRunning,
        duration_ms: durationMs,
      };
    }

    // mode === "any"
    let winner: { item: AttachedItem; res: Result } | null = null;
    try {
      await this.runtime.worker.withSuspendedSlot(parentSid, async () => {
        const racers = attached.map((item) =>
          this.runtime.client
            .wait(item.inputRef, {
              actor,
              deadlineMs,
              signal: localAbort.signal,
            })
            .then((res) => ({ kind: "settled" as const, item, res }))
            .catch((err: unknown) => {
              if (toolCtx.signal?.aborted || err instanceof SessionLeaseLost) {
                throw err;
              }
              if (err instanceof WaitTimeout) return { kind: "timeout" as const, item };
              if (localAbort.signal.aborted) return { kind: "aborted_loser" as const, item };
              throw err;
            }),
        );
        try {
          const first = await Promise.race(racers);
          if (first.kind === "settled") {
            winner = { item: first.item, res: first.res };
          }
        } finally {
          localAbort.abort("wait_any_settled");
          await Promise.allSettled(racers);
        }
      });
    } catch (err) {
      if (!toolCtx.signal?.aborted && !(err instanceof SessionLeaseLost)) {
        const won = winner as { item: AttachedItem; res: Result } | null;
        await rollbackAttached(won ? new Set([won.item.driverSid]) : undefined);
      }
      throw err;
    } finally {
      toolCtx.signal?.removeEventListener("abort", onParentAbort);
    }

    if (toolCtx.signal?.aborted) {
      if (toolCtx.signal.reason instanceof SessionLeaseLost) throw toolCtx.signal.reason;
      throw new RuntimeRequestError("cancelled", "wait aborted");
    }

    const durationMs = Math.max(0, Date.now() - startedAt);
    const completed: Record<string, unknown>[] = [];
    const alsoCompleted: Record<string, unknown>[] = [];
    const stillRunning: Record<string, unknown>[] = [];

    const win = winner as { item: AttachedItem; res: Result } | null;
    if (win) {
      const runDoc = await getJournalEntry<WorkflowRunJournalRecord>(
        store,
        win.item.driverSid,
        workflowRunKey(win.item.runId),
      );
      const out = formatCompactOutcome({
        runId: win.item.runId,
        driverSid: win.item.driverSid,
        name: win.item.name,
        result: win.res,
        runDoc,
        durationMs,
      });
      completed.push(out);
      await emitSettled(
        win.item,
        String(out.status),
        false,
        durationMs,
        Array.isArray(out.errors) ? out.errors.length : 0,
      );
    }

    for (const item of attached) {
      if (win && item.driverSid === win.item.driverSid) continue;
      const promo = await this.runtime.port.promoteSyncWaitToAsync(item.target, {
        actor,
        expectedMessageId: item.inputRef.message_id,
        parentTarget,
      });
      if (!promo.promoted && promo.settledResult) {
        const runDoc = await getJournalEntry<WorkflowRunJournalRecord>(
          store,
          item.driverSid,
          workflowRunKey(item.runId),
        );
        const out = formatCompactOutcome({
          runId: item.runId,
          driverSid: item.driverSid,
          name: item.name,
          result: promo.settledResult,
          runDoc,
          durationMs,
        });
        alsoCompleted.push(out);
        await emitSettled(
          item,
          String(out.status),
          false,
          durationMs,
          Array.isArray(out.errors) ? out.errors.length : 0,
        );
      } else {
        stillRunning.push({
          run_id: item.runId,
          driver_session_id: item.driverSid,
          name: item.name,
          state: promo.state,
        });
        await emitSettled(item, "running_in_background", true, durationMs, 0);
      }
    }

    return {
      mode,
      completed,
      also_completed: alsoCompleted,
      still_running: stillRunning,
      duration_ms: durationMs,
    };
  }

  // ═══════════════════════════════════════════════════════════════════════
  // 7. kill
  // ═══════════════════════════════════════════════════════════════════════

  async kill(req: WorkflowKillRequest): Promise<Record<string, unknown>> {
    const { toolCtx, parentSid, parentRow, parentCfg, tenantId, principalId } =
      await this.requireParentContext();
    this.assertCanMutateOrStart(parentRow, parentCfg, { checkDepth: false });

    const store = this.runtime.store;
    const actor = createTrustedActor(tenantId, principalId, parentSid);
    const reason =
      typeof req.reason === "string" && req.reason.trim() ? req.reason.trim() : "cancelled by user";
    const targetRaw = String(req.runId ?? "").trim();
    if (!targetRaw) {
      throw new RuntimeRequestError("invalid_options", "kill requires run_id or 'all'");
    }

    if (targetRaw.toLowerCase() === "all") {
      if (req.node || req.nodeSessionId) {
        throw new RuntimeRequestError("invalid_options", "cannot combine kill 'all' with node selector");
      }
      const activeRows = await store.listWorkflowDrivers(parentSid, { activeOnly: true, limit: 100 });
      const killed: Record<string, unknown>[] = [];
      for (const r of activeRows) {
        const driverSid = String(r.session_id);
        const runId = String(r.start_input_message_id ?? driverSid);
        const name = extractWorkflowNameFromRow(r) ?? runId;
        const res = await this.killWholeDriver({
          parentSid,
          driverSid,
          runId,
          name,
          actor,
          reason,
          toolCtx,
        });
        killed.push(res);
      }
      return {
        status: "cancelled",
        killed,
        count: killed.length,
      };
    }

    const owned = await this.resolveOwnedDriver(parentSid, targetRaw);
    if (req.node || req.nodeSessionId) {
      const nodes = await listWorkflowNodeEntries(store, owned.driverSid);
      const entry = this.selectNodeEntry(nodes, req.node, req.nodeSessionId);
      const leafTarget = createTargetRef(store.storeId, entry.session_id);
      const rcpt = await this.runtime.client.cancel(leafTarget, {
        actor,
        scope: "subtree",
        reason,
      });
      await this.fireHook<WorkflowSignaledCtx>(
        HookPoint.WORKFLOW_SIGNALED,
        {
          directive: HookDirective.CONTINUE,
          sessionId: parentSid,
          roundIndex: 0,
          values: {},
          action: "kill",
          parentSessionId: parentSid,
          driverSessionId: owned.driverSid,
          runId: owned.runId,
          name: owned.name,
          node: entry.path,
          targetSessionId: leafTarget.session_id,
          driverVoided: false,
        },
        toolCtx,
      );
      return {
        status: "cancelled",
        run_id: owned.runId,
        driver_session_id: owned.driverSid,
        node: entry.path,
        node_session_id: entry.session_id,
        cancelled_sessions: rcpt.cancelled_running_session_ids,
      };
    }

    return this.killWholeDriver({
      parentSid,
      driverSid: owned.driverSid,
      runId: owned.runId,
      name: owned.name ?? owned.runId,
      actor,
      reason,
      toolCtx,
    });
  }

  private async killWholeDriver(params: {
    parentSid: string;
    driverSid: string;
    runId: string;
    name: string;
    actor: TrustedActor;
    reason: string;
    toolCtx: ToolRuntimeContext;
  }): Promise<Record<string, unknown>> {
    const { parentSid, driverSid, runId, name, actor, reason, toolCtx } = params;
    const store = this.runtime.store;
    const driverTarget = createTargetRef(store.storeId, driverSid);

    const rcpt = await this.runtime.client.cancel(driverTarget, {
      actor,
      scope: "subtree",
      reason,
      cancelBy: "user",
    });

    // Spec 09 §2.3 #2 + P2-1: RuntimeInputStore.cancel() atomically closes open `workflow:run:<run_id>`
    // journals when voiding a non-running driver inside the cancel transaction (covering both direct kill
    // and parent subtree cancel). Keep fallback check if a custom store implementation didn't report it.
    let driverVoided = Boolean(rcpt.voided_workflow_driver_ids?.includes(driverSid));
    const cancelledRunning = rcpt.cancelled_running_session_ids ?? [];
    const wasRunningDriver = cancelledRunning.includes(driverSid);
    if (!driverVoided && !wasRunningDriver) {
      const afterRow = await store.getSession(driverSid);
      const afterExec = afterRow ? String(afterRow.execution_state) : "idle";
      if (afterExec !== "running") {
        const existingDoc = await getJournalEntry<WorkflowRunJournalRecord>(
          store,
          driverSid,
          workflowRunKey(runId),
        );
        if (existingDoc && existingDoc.aggregate_delivered !== true) {
          const cancelledResult: WorkflowResult = {
            run_id: runId,
            status: "cancelled",
            results: {},
            final: null,
            errors: [reason],
            cancel_by: "user",
          };
          const updatedDoc: WorkflowRunJournalRecord = {
            ...existingDoc,
            status: "cancelled",
            cancel_by: "user",
            result: cancelledResult as unknown as Record<string, unknown>,
            aggregate_delivered: true,
          };
          await putJournalEntry(store, driverSid, workflowRunKey(runId), updatedDoc);
          driverVoided = true;
        }
      }
    }

    await this.fireHook<WorkflowSignaledCtx>(
      HookPoint.WORKFLOW_SIGNALED,
      {
        directive: HookDirective.CONTINUE,
        sessionId: parentSid,
        roundIndex: 0,
        values: {},
        action: "kill",
        parentSessionId: parentSid,
        driverSessionId: driverSid,
        runId,
        name,
        node: null,
        targetSessionId: driverSid,
        driverVoided,
      },
      toolCtx,
    );

    return {
      status: "cancelled",
      run_id: runId,
      driver_session_id: driverSid,
      name,
      driver_voided: driverVoided,
      cancelled_running_session_ids: rcpt.cancelled_running_session_ids,
    };
  }
}

export function createWorkflowManager(options: WorkflowManagerOptions): WorkflowManager {
  return new WorkflowManager(options);
}
