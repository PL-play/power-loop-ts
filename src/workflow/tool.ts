import { randomBytes } from "node:crypto";
import * as fs from "node:fs";
import * as path from "node:path";
import { RuntimeRequestError } from "../canonical/errors.js";
import {
  createInputRef,
  createTargetRef,
  createTrustedActor,
  type MessageRef,
  type TargetRef,
  type TrustedActor,
} from "../canonical/identifiers.js";
import { canonicalJson, sha256Canonical } from "../canonical/json.js";
import { getToolRuntimeContext, type ToolDefinition, type ToolRegistry } from "../core/tools.js";
import { parseDocument } from "yaml";
import { asInt } from "../store/db.js";
import { getRuntimeEnv, RuntimeEnvError, safePath } from "../tools/env.js";
import { isLocalFileBackend } from "../tools/file_backend.js";
import {
  getJournalEntry,
  listWorkflowNodeEntries,
  type WorkflowNodeJournalRecord,
  type WorkflowRunJournalRecord,
  workflowRunKey,
} from "./journal.js";
import { resumeRun, submitWorkflow as submitWorkflowSdk, type WorkflowRunHandle } from "./runner.js";
import {
  type AgentNode,
  type WorkflowNode,
  WorkflowSpec,
  type WorkflowSpecDict,
  WorkflowSpecError,
} from "./spec.js";
import { compileWorkflowYaml, inspectWorkflowYaml, resolveWorkflowPath, WorkflowYamlError } from "./yaml.js";

const ACTIONS = [
  "help",
  "view",
  "path",
  "validate",
  "create",
  "status",
  "list",
  "cancel",
  "leaves",
  "logs",
  "send",
] as const;

const ACTION_SET = new Set<string>(ACTIONS);
const MAX_FILE_BYTES = 1024 * 1024;
const RUN_ID_RE = /^inp_[a-f0-9]{56}$/;

export class WorkflowToolInputError extends Error {
  readonly code: string;

  constructor(code: string) {
    super(code);
    this.name = "WorkflowToolInputError";
    this.code = code;
  }
}

export class WorkflowPolicyError extends WorkflowSpecError {
  constructor(problems: readonly string[]) {
    super(problems);
    this.name = "WorkflowPolicyError";
  }
}

export interface WorkflowToolPorts {
  loadSpec?: (
    ref: string,
    args: Record<string, unknown>,
    options?: { path?: string[] | null },
  ) =>
    | WorkflowSpec
    | WorkflowSpecDict
    | Record<string, unknown>
    | Promise<WorkflowSpec | WorkflowSpecDict | Record<string, unknown>>;
  loadRaw?: (ref: string) => string | Promise<string>;
  specTransform?: (spec: WorkflowSpec) => WorkflowSpec;
  allowedToolsFactory?: (sessionId: string | null) => Iterable<string> | null | undefined;
  onCompiled?: (specDict: WorkflowSpecDict) => void | Promise<void>;
  onAccepted?: (admission: WorkflowAdmission) => void | Promise<void>;
  allowInlineSpec?: boolean;
  observerTimeoutS?: number;
  inheritParentTools?: boolean;
  requireNote?: boolean;
  leafSystemPromptPrefix?: string | null;
}

export interface PreparedWorkflow {
  readonly spec: WorkflowSpec;
  readonly allowedTools: ReadonlySet<string> | null;
  readonly note: string | null;
}

export interface WorkflowAdmission {
  readonly spec: WorkflowSpec;
  readonly handle: WorkflowRunHandle;
  readonly receipt: Record<string, unknown>;
}

function normalizePorts(
  raw?: WorkflowToolPorts,
): Required<
  Pick<WorkflowToolPorts, "allowInlineSpec" | "observerTimeoutS" | "inheritParentTools" | "requireNote">
> &
  WorkflowToolPorts {
  const ports = raw ?? {};
  const observerTimeoutS = ports.observerTimeoutS ?? 2.0;
  if (!Number.isFinite(observerTimeoutS) || observerTimeoutS <= 0 || observerTimeoutS > 30) {
    throw new WorkflowToolInputError("invalid_workflow_observer_timeout");
  }
  return {
    ...ports,
    allowInlineSpec: ports.allowInlineSpec ?? true,
    observerTimeoutS,
    inheritParentTools: ports.inheritParentTools ?? true,
    requireNote: ports.requireNote ?? false,
  };
}

async function readWorkspaceFile(ref: string): Promise<string> {
  if (typeof ref !== "string" || !ref.trim()) {
    throw new WorkflowToolInputError("workflow_file_required");
  }
  const env = getRuntimeEnv();
  const backend = env.effectiveFileBackend;
  let target: ReturnType<typeof backend.resolveTarget>;
  try {
    target = backend.resolveTarget(ref.trim(), env, "read");
  } catch {
    throw new WorkflowToolInputError("workflow_file_outside_workspace");
  }
  if (target.rootKind !== "workspace") {
    throw new WorkflowToolInputError("workflow_file_outside_workspace");
  }
  const st = await backend.stat(target);
  if (!st || !st.isFile) {
    throw new WorkflowToolInputError("workflow_file_not_found");
  }
  if (st.size > MAX_FILE_BYTES) {
    throw new WorkflowToolInputError("workflow_file_too_large");
  }
  const raw = await backend.readBytes(target, { maxBytes: MAX_FILE_BYTES + 1 });
  if (raw.length > MAX_FILE_BYTES) {
    throw new WorkflowToolInputError("workflow_file_too_large");
  }
  return Buffer.from(raw).toString("utf8");
}

function collectYamlFilePromptRefs(rawYaml: string): string[] {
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
      if (typeof obj.uses === "string" && obj.uses.startsWith("file:")) {
        const rel = obj.uses.slice("file:".length).trim();
        if (rel) refs.add(rel);
      }
      for (const v of Object.values(obj)) visit(v);
    };
    visit(parsed);
  } catch {
    // Let compileWorkflowYaml surface syntax errors cleanly
  }
  return [...refs];
}

async function loadWorkspaceSpec(
  ref: string,
  args: Record<string, unknown>,
  options?: { path?: string[] | null },
): Promise<WorkflowSpec> {
  if (typeof ref !== "string" || (!ref.endsWith(".yaml") && !ref.endsWith(".yml"))) {
    throw new WorkflowToolInputError("workflow_yaml_file_required");
  }
  const rawYaml = await readWorkspaceFile(ref);
  const prefetched = new Map<string, string>();
  for (const relPath of collectYamlFilePromptRefs(rawYaml)) {
    prefetched.set(relPath, await readWorkspaceFile(relPath));
  }
  try {
    const dict = compileWorkflowYaml(rawYaml, {
      args,
      fileResolver: (relPath: string) => {
        const hit = prefetched.get(relPath);
        if (hit === undefined) {
          throw new WorkflowToolInputError("workflow_file_not_found");
        }
        return hit;
      },
      path: options?.path ?? null,
    });
    return WorkflowSpec.fromJson(dict as unknown as Record<string, unknown>);
  } catch (err) {
    if (err instanceof WorkflowYamlError) {
      throw new WorkflowSpecError(err.problems);
    }
    throw err;
  }
}

function normalizePathArg(rawPath: unknown): string[] | null {
  if (rawPath === undefined || rawPath === null) return null;
  let items: string[];
  if (typeof rawPath === "string") {
    items = rawPath
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
  } else if (Array.isArray(rawPath)) {
    items = [];
    for (const x of rawPath) {
      if (typeof x !== "string" || !x.trim()) {
        throw new WorkflowToolInputError("invalid_workflow_path");
      }
      items.push(x.trim());
    }
  } else {
    throw new WorkflowToolInputError("invalid_workflow_path");
  }
  if (items.length === 0) {
    throw new WorkflowToolInputError("invalid_workflow_path");
  }
  return items;
}

function applyLeafSystemPromptPrefix(node: WorkflowNode, prefix: string): WorkflowNode {
  switch (node.type) {
    case "agent": {
      const nodePrefix = (node.spec.system_prompt_prefix ?? "").trim();
      const mergedPrefix =
        !nodePrefix || nodePrefix === prefix
          ? prefix
          : nodePrefix.startsWith(`${prefix}\n`)
            ? nodePrefix
            : `${prefix}\n\n${nodePrefix}`;
      const nextNode: AgentNode = {
        ...node,
        spec: { ...node.spec, system_prompt_prefix: mergedPrefix },
        ...(node.fallback
          ? { fallback: applyLeafSystemPromptPrefix(node.fallback, prefix) }
          : {}),
      };
      return nextNode;
    }
    case "sequence":
      return { ...node, steps: node.steps.map((s) => applyLeafSystemPromptPrefix(s, prefix)) };
    case "parallel":
      return { ...node, branches: node.branches.map((b) => applyLeafSystemPromptPrefix(b, prefix)) };
    case "foreach":
      return { ...node, body: applyLeafSystemPromptPrefix(node.body, prefix) };
    case "loop":
      return { ...node, body: applyLeafSystemPromptPrefix(node.body, prefix) };
    case "branch": {
      const nextCases: Record<string, WorkflowNode> = {};
      for (const [k, v] of Object.entries(node.cases)) {
        nextCases[k] = applyLeafSystemPromptPrefix(v, prefix);
      }
      return {
        ...node,
        cases: nextCases,
        default: node.default ? applyLeafSystemPromptPrefix(node.default, prefix) : undefined,
      };
    }
  }
}

export async function prepareWorkflow(
  argumentsObj: Record<string, unknown>,
  rawPorts?: WorkflowToolPorts,
  options: { enforceNote?: boolean } = {},
): Promise<PreparedWorkflow> {
  const ports = normalizePorts(rawPorts);
  const opts = structuredClone(argumentsObj);
  const allowedKeys = new Set(["spec", "file", "args", "input", "note", "path"]);
  for (const key of Object.keys(opts)) {
    if (!allowedKeys.has(key)) {
      throw new WorkflowToolInputError("invalid_workflow_parameters");
    }
  }
  if (opts.note !== undefined && opts.note !== null && typeof opts.note !== "string") {
    throw new WorkflowToolInputError("workflow_note_must_be_string");
  }
  const note = typeof opts.note === "string" && opts.note.trim() ? opts.note.trim() : null;
  if (options.enforceNote && note === null) {
    throw new WorkflowToolInputError("workflow_note_required");
  }
  const pathArg = normalizePathArg(opts.path);

  const ctx = getToolRuntimeContext();
  let captured: Set<string> | null =
    ports.inheritParentTools && ctx.effectiveTools ? new Set(ctx.effectiveTools) : null;

  const hasSpec = opts.spec !== undefined && opts.spec !== null;
  const hasFile = opts.file !== undefined && opts.file !== null;
  if (hasSpec === hasFile) {
    throw new WorkflowToolInputError("workflow_requires_exactly_one_spec_or_file");
  }
  if (hasSpec && !ports.allowInlineSpec) {
    throw new WorkflowToolInputError("workflow_file_required");
  }
  if (opts.args !== undefined && opts.args !== null) {
    if (typeof opts.args !== "object" || Array.isArray(opts.args)) {
      throw new WorkflowToolInputError("workflow_args_must_be_object");
    }
    if (hasSpec) {
      throw new WorkflowToolInputError("workflow_args_require_file");
    }
  }
  if (hasSpec && pathArg !== null) {
    throw new WorkflowToolInputError("workflow_path_requires_file");
  }

  let payload: unknown;
  if (hasFile) {
    const ref = opts.file;
    if (typeof ref !== "string" || !ref.trim()) {
      throw new WorkflowToolInputError("workflow_file_required");
    }
    const loader = ports.loadSpec ?? loadWorkspaceSpec;
    payload = await loader(ref.trim(), (opts.args as Record<string, unknown> | undefined) ?? {}, {
      path: pathArg,
    });
  } else {
    payload = opts.spec;
  }

  let spec = WorkflowSpec.fromJson(
    structuredClone(
      (payload instanceof WorkflowSpec ? payload.toDict() : payload) as Record<string, unknown>,
    ),
  );
  if ("input" in opts && opts.input !== undefined) {
    if (typeof opts.input !== "string") {
      throw new WorkflowToolInputError("workflow_input_must_be_string");
    }
    spec = WorkflowSpec.fromJson({ ...spec.toDict(), input: opts.input } as unknown as Record<
      string,
      unknown
    >);
  }
  if (ports.specTransform) {
    try {
      spec = ports.specTransform(spec);
    } catch (err) {
      if (err instanceof WorkflowSpecError) {
        throw new WorkflowPolicyError(err.problems);
      }
      throw err;
    }
    spec = WorkflowSpec.fromJson(structuredClone(spec.toDict()) as unknown as Record<string, unknown>);
  }
  const leafPrefix =
    typeof ports.leafSystemPromptPrefix === "string" && ports.leafSystemPromptPrefix.trim()
      ? ports.leafSystemPromptPrefix.trim()
      : null;
  if (leafPrefix !== null) {
    const updatedRoot = applyLeafSystemPromptPrefix(spec.root, leafPrefix);
    spec = WorkflowSpec.fromJson(structuredClone({ ...spec.toDict(), root: updatedRoot }));
  }

  if (ports.allowedToolsFactory) {
    const allowed = ports.allowedToolsFactory(ctx.sessionId);
    if (allowed !== undefined && allowed !== null) {
      const allowedSet = new Set<string>();
      for (const name of allowed) {
        if (typeof name !== "string" || !name) {
          throw new TypeError("allowedToolsFactory returned invalid tool names");
        }
        allowedSet.add(name);
      }
      if (captured === null) {
        captured = allowedSet;
      } else {
        captured = new Set([...captured].filter((n) => allowedSet.has(n)));
      }
    }
  }

  return { spec, allowedTools: captured, note };
}

async function runBoundedObserver(
  callback: ((...args: never[]) => unknown) | undefined,
  timeoutS: number,
  arg: unknown,
): Promise<string | null> {
  if (!callback) return null;
  let timer: NodeJS.Timeout | null = null;
  try {
    const timeoutP = new Promise<never>((_resolve, reject) => {
      timer = setTimeout(() => reject(new Error("observer_timeout")), Math.trunc(timeoutS * 1000));
      timer.unref?.();
    });
    await Promise.race([Promise.resolve((callback as (a: unknown) => unknown)(arg)), timeoutP]);
    return null;
  } catch {
    return "presentation_observer_failed";
  } finally {
    if (timer) clearTimeout(timer);
  }
}

async function requireOrchestrationRole(): Promise<{
  sid: string;
  tenantId: string;
  principalId: string;
}> {
  const ctx = getToolRuntimeContext();
  if (!ctx.runtime || !ctx.store || !ctx.sessionId) {
    throw new WorkflowToolInputError("active_session_required");
  }
  const srow = await ctx.store.getSession(ctx.sessionId);
  if (!srow) {
    throw new WorkflowToolInputError("active_session_required");
  }
  let cfg: Record<string, unknown> = {};
  try {
    const desc = JSON.parse(String(srow.descriptor_json)) as Record<string, unknown>;
    if (desc.config && typeof desc.config === "object" && !Array.isArray(desc.config)) {
      cfg = desc.config as Record<string, unknown>;
    }
  } catch {
    cfg = {};
  }
  if ("workflow_node" in cfg || String(srow.session_kind) !== "agent") {
    throw new RuntimeRequestError("forbidden", "execution_role_forbids_workflow");
  }
  const agentDepth = typeof cfg.agent_depth === "number" ? cfg.agent_depth : asInt(srow.depth);
  const maxAgentDepth = typeof cfg.max_agent_depth === "number" ? cfg.max_agent_depth : 1;
  if (srow.parent_session_id != null && agentDepth >= maxAgentDepth) {
    throw new RuntimeRequestError("forbidden", "execution_role_forbids_workflow");
  }
  return {
    sid: ctx.sessionId,
    tenantId: String(srow.tenant_id),
    principalId: String(srow.principal_id),
  };
}

export async function submitWorkflowFromTool(
  argumentsObj: Record<string, unknown>,
  rawPorts?: WorkflowToolPorts,
): Promise<WorkflowAdmission> {
  const ports = normalizePorts(rawPorts);
  const opts = structuredClone(argumentsObj);
  const { sid, tenantId, principalId } = await requireOrchestrationRole();
  const ctx = getToolRuntimeContext({ required: true });
  const runtime = ctx.runtime!;
  const store = ctx.store!;

  if ("wait" in opts || "sync" in opts || ("detached" in opts && opts.detached !== true)) {
    throw new WorkflowToolInputError("workflow_async_only");
  }
  delete opts.detached;

  const prepared = await prepareWorkflow(opts, ports, { enforceNote: ports.requireNote });
  const viewWarnings: string[] = [];
  const w1 = await runBoundedObserver(
    ports.onCompiled as ((...a: never[]) => unknown) | undefined,
    ports.observerTimeoutS,
    structuredClone(prepared.spec.toDict()),
  );
  if (w1) viewWarnings.push(w1);

  const toolCallId = ctx.toolCallId ?? `wf_${randomBytes(4).toString("hex")}`;
  const callRef: MessageRef = {
    store_id: store.storeId,
    session_id: sid,
    id: ctx.assistantSeq ?? 1,
    seq: ctx.assistantSeq ?? 1,
    role: "assistant",
    tool_call_id: toolCallId,
    send_index: ctx.sendIndex ?? 1,
    round_index: 0,
  };
  const actor = createTrustedActor(tenantId, principalId, sid, {
    call_ref: callRef,
    tool_call_id: toolCallId,
  });

  const handle = await submitWorkflowSdk(runtime.client, createTargetRef(store.storeId, sid), prepared.spec, {
    messageId: `workflow:${toolCallId}`,
    actor,
    descriptor: ctx.descriptor ?? null,
    note: prepared.note,
    allowedTools: prepared.allowedTools ? [...prepared.allowedTools].sort() : null,
    ownerEpoch: ctx.ownerEpoch ?? null,
  });

  const receipt: Record<string, unknown> = {
    version: 1,
    status: "accepted",
    run_id: handle.runId,
    workflow: prepared.spec.name,
    target_ref: handle.target,
    input_ref: handle.inputRef,
    completion_delivery: "owner_inbox",
    view_warnings: viewWarnings,
  };
  if (prepared.note !== null) {
    receipt.note = prepared.note;
  }
  if (
    prepared.spec.metadata &&
    Array.isArray(prepared.spec.metadata.workflow_path) &&
    prepared.spec.metadata.workflow_path.length > 0
  ) {
    receipt.path = [...prepared.spec.metadata.workflow_path];
  }

  const admission: WorkflowAdmission = {
    spec: WorkflowSpec.fromJson(
      structuredClone(prepared.spec.toDict()) as unknown as Record<string, unknown>,
    ),
    handle,
    receipt: structuredClone(receipt),
  };
  const w2 = await runBoundedObserver(
    ports.onAccepted as ((...a: never[]) => unknown) | undefined,
    ports.observerTimeoutS,
    admission,
  );
  if (w2) {
    (receipt.view_warnings as string[]).push(w2);
  }
  return { spec: prepared.spec, handle, receipt };
}

function specSummary(spec: WorkflowSpec): string {
  const counts: Record<string, number> = {};
  const leafIds: string[] = [];
  const schemaIds: string[] = [];
  const walk = (node: WorkflowNode): void => {
    counts[node.type] = (counts[node.type] ?? 0) + 1;
    switch (node.type) {
      case "agent":
        leafIds.push(node.id);
        if (node.output_schema) schemaIds.push(node.id);
        return;
      case "sequence":
        for (const s of node.steps) walk(s);
        return;
      case "parallel":
        for (const b of node.branches) walk(b);
        return;
      case "foreach":
      case "loop":
        walk(node.body);
        return;
      case "branch":
        for (const c of Object.values(node.cases)) walk(c);
        if (node.default) walk(node.default);
        return;
    }
  };
  walk(spec.root);
  const total = Object.values(counts).reduce((a, b) => a + b, 0);
  const shape = Object.entries(counts)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([t, n]) => `${t}×${n}`)
    .join(", ");
  let out = `workflow '${spec.name}': ${total} node(s) (${shape}); ${leafIds.length} leaf agent(s): ${leafIds.join(", ")}`;
  if (schemaIds.length > 0) {
    out += `; structured output declared on: ${schemaIds.join(", ")}`;
  }
  return out;
}

function parseIntOpt(value: unknown, code: string, options: { min?: number; max?: number } = {}): number {
  if (typeof value === "boolean" || (typeof value !== "number" && typeof value !== "string")) {
    throw new WorkflowToolInputError(code);
  }
  const trimmed = typeof value === "string" ? value.trim() : value;
  if (trimmed === "") throw new WorkflowToolInputError(code);
  const n = Number(trimmed);
  if (!Number.isFinite(n) || !Number.isInteger(n)) {
    throw new WorkflowToolInputError(code);
  }
  if (options.min !== undefined && n < options.min) throw new WorkflowToolInputError(code);
  if (options.max !== undefined && n > options.max) throw new WorkflowToolInputError(code);
  return n;
}

async function listOwnedWorkflowRuns(
  callerSid: string,
): Promise<
  { driverSid: string; runId: string; record: WorkflowRunJournalRecord; nodes: WorkflowNodeJournalRecord[] }[]
> {
  const ctx = getToolRuntimeContext({ required: true });
  const store = ctx.store!;
  const rows = await store.db.fetchall(
    `SELECT session_id, start_input_message_id FROM ${store.t.sessions} ` +
      "WHERE parent_session_id=? AND session_kind='workflow_driver' " +
      "ORDER BY created_at DESC, session_id DESC LIMIT 200",
    [callerSid],
  );
  const runs: {
    driverSid: string;
    runId: string;
    record: WorkflowRunJournalRecord;
    nodes: WorkflowNodeJournalRecord[];
  }[] = [];
  for (const r of rows) {
    const driverSid = String(r.session_id);
    const runId = r.start_input_message_id == null ? null : String(r.start_input_message_id);
    if (!runId) continue;
    const record = await getJournalEntry<WorkflowRunJournalRecord>(store, driverSid, workflowRunKey(runId));
    if (!record) continue;
    const nodes = await listWorkflowNodeEntries(store, driverSid);
    runs.push({ driverSid, runId, record, nodes });
  }
  return runs;
}

async function loadOwnedWorkflow(
  callerSid: string,
  runId: unknown,
): Promise<{
  driverSid: string;
  runId: string;
  saved: WorkflowRunJournalRecord & { nodes: WorkflowNodeJournalRecord[] };
  actor: TrustedActor;
}> {
  if (typeof runId !== "string" || !RUN_ID_RE.test(runId)) {
    throw new WorkflowToolInputError("workflow_run_id_required");
  }
  const ctx = getToolRuntimeContext({ required: true });
  const runtime = ctx.runtime!;
  const store = ctx.store!;
  const row = await store.db.fetchone(
    `SELECT * FROM ${store.t.sessions} WHERE parent_session_id=? ` +
      "AND session_kind='workflow_driver' AND start_input_message_id=?",
    [callerSid, runId],
  );
  if (!row) {
    throw new WorkflowToolInputError("workflow_run_not_found");
  }
  const driverSid = String(row.session_id);
  const record = await getJournalEntry<WorkflowRunJournalRecord>(store, driverSid, workflowRunKey(runId));
  if (!record) {
    throw new WorkflowToolInputError("workflow_run_not_found");
  }
  const nodes = await listWorkflowNodeEntries(store, driverSid);
  const actor = createTrustedActor(String(row.tenant_id), String(row.principal_id), callerSid);
  await runtime.client.inspect(createInputRef(store.storeId, driverSid, runId), { actor });
  return {
    driverSid,
    runId,
    saved: { ...record, nodes },
    actor,
  };
}

function selectWorkflowNode(
  saved: WorkflowRunJournalRecord & { nodes: WorkflowNodeJournalRecord[] },
  options: Record<string, unknown>,
): { target: TargetRef; entry: WorkflowNodeJournalRecord | null } {
  const hasName = options.node !== undefined && options.node !== null;
  const hasSession = options.node_session_id !== undefined && options.node_session_id !== null;
  if (hasName && hasSession) {
    throw new WorkflowToolInputError("ambiguous_workflow_node_selector");
  }
  const driverTarget = saved.driver_target;
  if (!hasName && !hasSession) {
    return { target: driverTarget, entry: null };
  }
  let matches: WorkflowNodeJournalRecord[];
  if (hasSession) {
    const sid = String(options.node_session_id);
    matches = saved.nodes.filter((n) => n.session_id === sid);
  } else {
    const name = options.node;
    if (typeof name !== "string" || !name.trim()) {
      throw new WorkflowToolInputError("invalid_workflow_node");
    }
    const wanted = name.trim();
    matches = saved.nodes.filter((n) => n.path === wanted);
  }
  const uniqueSids = [...new Set(matches.map((m) => m.session_id))];
  const uniqueIterPaths = new Set(matches.map((m) => canonicalJson(m.iteration_path ?? [])));
  if (uniqueSids.length === 0) {
    throw new WorkflowToolInputError("workflow_node_not_found");
  }
  if (uniqueSids.length > 1 && uniqueIterPaths.size > 1) {
    throw new WorkflowToolInputError("workflow_node_ambiguous_choose_session");
  }
  const best = matches.reduce((a, b) => {
    if (b.continuation !== a.continuation) return b.continuation > a.continuation ? b : a;
    if (b.attempt !== a.attempt) return b.attempt > a.attempt ? b : a;
    return b.updated_at_ms >= a.updated_at_ms ? b : a;
  });
  return {
    target: createTargetRef(driverTarget.store_id, best.session_id),
    entry: best,
  };
}

async function readWorkflowLogs(
  target: TargetRef,
  actor: TrustedActor,
  options: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  const ctx = getToolRuntimeContext({ required: true });
  const runtime = ctx.runtime!;
  const store = ctx.store!;

  const source = options.source ?? "messages";
  if (source !== "messages" && source !== "projection") {
    throw new WorkflowToolInputError("invalid_workflow_history_source");
  }
  const limit =
    options.limit !== undefined && options.limit !== null
      ? Math.min(parseIntOpt(options.limit, "invalid_workflow_limit", { min: 1 }), 50)
      : 20;
  const preview =
    options.preview_chars !== undefined && options.preview_chars !== null
      ? parseIntOpt(options.preview_chars, "invalid_workflow_preview_chars", { min: 1 })
      : 500;
  const outputFile = options.output_file;
  if (
    outputFile !== undefined &&
    outputFile !== null &&
    (typeof outputFile !== "string" || !outputFile.trim())
  ) {
    throw new WorkflowToolInputError("workflow_export_path_invalid");
  }
  if (source === "projection" && options.seq !== undefined && options.seq !== null) {
    throw new WorkflowToolInputError("invalid_workflow_logs_filter");
  }

  let ids: number[] | null = null;
  if (options.message_ids !== undefined && options.message_ids !== null) {
    if (
      !Array.isArray(options.message_ids) ||
      options.message_ids.length === 0 ||
      options.message_ids.length > 100
    ) {
      throw new WorkflowToolInputError("invalid_workflow_message_ids");
    }
    ids = options.message_ids.map((v) => parseIntOpt(v, "invalid_workflow_message_ids", { min: 1 }));
  }
  const seq =
    options.seq !== undefined && options.seq !== null
      ? parseIntOpt(options.seq, "invalid_workflow_seq", { min: 1 })
      : null;
  const id =
    options.id !== undefined && options.id !== null
      ? parseIntOpt(options.id, "invalid_workflow_id", { min: 1 })
      : options.message_id !== undefined && options.message_id !== null
        ? parseIntOpt(options.message_id, "invalid_workflow_message_id", { min: 1 })
        : null;
  const sendIndex =
    options.send_index !== undefined && options.send_index !== null
      ? parseIntOpt(options.send_index, "invalid_workflow_send_index", { min: 1 })
      : null;
  const hasCursor = options.cursor !== undefined && options.cursor !== null;
  const cursor = hasCursor ? parseIntOpt(options.cursor, "invalid_workflow_cursor", { min: 0 }) : null;
  const latest = !hasCursor && seq === null && id === null && ids === null;

  await runtime.client.inspect(target, { actor });
  const rows = await store.historyRecords(target.session_id, {
    source,
    sendIndex,
    ids,
    id,
    seq,
    afterCoordinate: cursor,
    limit: latest ? limit : limit + 1,
    latest,
  });

  const hasMore = !latest && rows.length > limit;
  const pageRows = latest ? rows : rows.slice(0, limit);
  const coord = source === "projection" ? "id" : "seq";

  const records: Record<string, unknown>[] = [];
  for (const row of pageRows) {
    const item: Record<string, unknown> = { ...row };
    for (const k of ["id", "seq", "send_index", "source_seq_lo", "source_seq_hi"]) {
      if (item[k] !== undefined && item[k] !== null) {
        item[k] = String(item[k]);
      }
    }
    if (outputFile) {
      records.push(item);
    } else {
      const content = item.content ?? item.content_json ?? item.rendered_text ?? "";
      const summary: Record<string, unknown> = {};
      for (const k of ["id", "seq", "send_index", "role", "name", "kind"]) {
        if (k in item && item[k] !== undefined) summary[k] = item[k];
      }
      summary.preview = String(content).slice(0, preview);
      records.push(summary);
    }
  }

  if (outputFile) {
    try {
      const env = getRuntimeEnv();
      const outRaw = String(outputFile).trim();
      const text = records.map((r) => JSON.stringify(r)).join("\n") + (records.length > 0 ? "\n" : "");
      if (!isLocalFileBackend(env.fileBackend)) {
        const backend = env.effectiveFileBackend;
        const target = backend.resolveTarget(outRaw, env, "write");
        if (await backend.lstat(target)) {
          throw new WorkflowToolInputError("workflow_export_path_exists");
        }
        await backend.writeBytes(target, Buffer.from(text, "utf8"), { mode: 0o600, mkdirp: true });
        return { status: "exported", path: String(outputFile), records: records.length };
      }
      const targetPath = safePath(outRaw, "w", env);
      const rawLexical = path.resolve(env.requireWorkspaceDir(), outRaw);
      try {
        fs.lstatSync(rawLexical);
        throw new WorkflowToolInputError("workflow_export_path_exists");
      } catch (e) {
        if (e instanceof WorkflowToolInputError) throw e;
      }
      fs.mkdirSync(path.dirname(targetPath), { recursive: true });
      const fd = fs.openSync(targetPath, "wx", 0o600);
      try {
        fs.writeFileSync(fd, text, "utf8");
      } finally {
        fs.closeSync(fd);
      }
      return { status: "exported", path: String(outputFile), records: records.length };
    } catch (err) {
      if (err instanceof WorkflowToolInputError) throw err;
      if (err instanceof RuntimeEnvError || err instanceof Error) {
        throw new WorkflowToolInputError("workflow_export_path_invalid");
      }
      throw err;
    }
  }

  return {
    status: records.length > 0 ? "ok" : "unavailable",
    source,
    records,
    next_cursor: hasMore && pageRows.length > 0 ? String(pageRows[pageRows.length - 1]![coord]) : null,
  };
}

export function workflowToolDefinition(
  options: { allowInlineSpec?: boolean; descriptionSuffix?: string } = {},
): ToolDefinition {
  const properties: Record<string, unknown> = {
    action: { type: "string", enum: [...ACTIONS] },
    file: { type: "string" },
    args: { type: "object" },
    path: {
      type: "array",
      items: { type: "string" },
      description: "Optional node IDs selecting a valid dependency-closed path/subgraph on the YAML graph.",
    },
    from_node: { type: "string" },
    to_node: { type: "string" },
    input: { type: "string" },
    run_id: { type: "string" },
    node: { type: "string" },
    node_session_id: { type: "string" },
    message: { type: "string" },
    note: { type: "string" },
    urgent: { type: "boolean" },
    reason: { type: "string" },
    limit: { type: "integer", minimum: 1, maximum: 100 },
    cursor: { type: "string" },
    max_chars: { type: "integer", minimum: 1024, maximum: 32_000 },
    detail: { type: "boolean" },
    source: { type: "string", enum: ["messages", "projection"] },
    message_id: { type: "string" },
    message_ids: { type: "array", items: { type: "string" } },
    seq: { type: "string" },
    id: { type: "string" },
    send_index: { type: "integer", minimum: 1 },
    char_offset: { type: "integer", minimum: 0 },
    output_file: { type: "string" },
    preview_chars: { type: "integer", minimum: 100, maximum: 4000 },
  };
  if (options.allowInlineSpec !== false) {
    properties.spec = { type: "object" };
  }
  return {
    name: "workflow",
    backgroundAllowed: false,
    allowedRoles: ["main", "subagent"],
    description:
      "Create asynchronous workflows; inspect saved runs, leaves, and messages; cancel or send a message to an exact node. " +
      "Accepted is a receipt, not completion; results arrive in the owner inbox." +
      (options.descriptionSuffix ? ` ${options.descriptionSuffix}` : ""),
    inputSchema: {
      type: "object",
      properties,
      additionalProperties: false,
    },
  };
}

export async function runWorkflowTool(
  argumentsObj: Record<string, unknown> = {},
  rawPorts?: WorkflowToolPorts,
): Promise<string> {
  const ports = normalizePorts(rawPorts);
  const options = { ...argumentsObj };
  const action = typeof options.action === "string" ? options.action : "help";
  delete options.action;

  try {
    if (!ACTION_SET.has(action)) {
      throw new WorkflowToolInputError("invalid_workflow_action");
    }
    if (action === "help") {
      return JSON.stringify({ actions: [...ACTIONS], execution: "asynchronous" });
    }
    if (action === "create") {
      const admission = await submitWorkflowFromTool(options, ports);
      return JSON.stringify(admission.receipt);
    }

    const { sid, tenantId, principalId } = await requireOrchestrationRole();
    const ctx = getToolRuntimeContext({ required: true });
    const runtime = ctx.runtime!;

    if (action === "view" || action === "path") {
      const ref = options.file;
      if (typeof ref !== "string" || !ref.trim()) {
        throw new WorkflowToolInputError("workflow_file_required");
      }
      const rawLoader = ports.loadRaw ?? readWorkspaceFile;
      const rawYaml = await rawLoader(ref.trim());
      if (typeof rawYaml !== "string" || !rawYaml.trim()) {
        throw new WorkflowToolInputError("workflow_file_not_found");
      }
      try {
        if (action === "view") {
          return JSON.stringify(inspectWorkflowYaml(rawYaml, { where: ref.trim() }));
        }
        return JSON.stringify(
          resolveWorkflowPath(rawYaml, {
            fromNode: typeof options.from_node === "string" ? options.from_node : null,
            toNode: typeof options.to_node === "string" ? options.to_node : null,
            path: options.path as string[] | string | null | undefined,
            where: ref.trim(),
          }),
        );
      } catch (err) {
        if (err instanceof WorkflowYamlError) {
          return JSON.stringify({ error: { code: "workflow_yaml_error", problems: [...err.problems] } });
        }
        throw err;
      }
    }

    if (action === "validate") {
      const prepared = await prepareWorkflow(
        options,
        { ...ports, requireNote: false },
        { enforceNote: false },
      );
      return JSON.stringify({ status: "valid", summary: specSummary(prepared.spec) });
    }

    if (action === "list" || (action === "status" && !options.run_id)) {
      const allRuns = await listOwnedWorkflowRuns(sid);
      const offset =
        options.cursor !== undefined && options.cursor !== null
          ? parseIntOpt(options.cursor, "invalid_workflow_cursor", { min: 0 })
          : 0;
      const limit =
        options.limit !== undefined && options.limit !== null
          ? Math.min(parseIntOpt(options.limit, "invalid_workflow_limit", { min: 1 }), 100)
          : 20;
      const slice = allRuns.slice(offset, offset + limit);
      return JSON.stringify({
        runs: slice.map((r) => ({ ...r.record, nodes: r.nodes })),
        next_cursor: offset + slice.length < allRuns.length ? String(offset + slice.length) : null,
      });
    }

    const { saved, actor } = await loadOwnedWorkflow(sid, options.run_id);
    if (action === "status") {
      return JSON.stringify(saved);
    }
    if (action === "leaves") {
      return JSON.stringify({
        nodes: saved.nodes.slice(0, 100),
        truncated: saved.nodes.length > 100,
      });
    }

    const { target: selected, entry } = selectWorkflowNode(saved, options);
    if (action === "logs") {
      return JSON.stringify(await readWorkflowLogs(selected, actor, options));
    }
    if (action === "cancel") {
      const receipt = await runtime.client.cancel(selected, {
        actor,
        scope: "subtree",
        reason: typeof options.reason === "string" ? options.reason : "cancelled",
      });
      return JSON.stringify(receipt);
    }

    // action === "send"
    if (!entry) {
      throw new WorkflowToolInputError("workflow_node_required");
    }
    if (typeof options.message !== "string") {
      throw new WorkflowToolInputError("workflow_message_required");
    }
    if (options.note !== undefined && options.note !== null && typeof options.note !== "string") {
      throw new WorkflowToolInputError("workflow_note_must_be_string");
    }
    const sendNote = typeof options.note === "string" && options.note.trim() ? options.note.trim() : null;
    if (ports.requireNote && sendNote === null) {
      throw new WorkflowToolInputError("workflow_note_required");
    }

    const toolCallId = ctx.toolCallId ?? `wfs_${randomBytes(4).toString("hex")}`;
    const callRef: MessageRef = {
      store_id: runtime.store.storeId,
      session_id: sid,
      id: ctx.assistantSeq ?? 1,
      seq: ctx.assistantSeq ?? 1,
      role: "assistant",
      tool_call_id: toolCallId,
      send_index: ctx.sendIndex ?? 1,
      round_index: 0,
    };
    const trusted = createTrustedActor(tenantId, principalId, sid, {
      call_ref: callRef,
      tool_call_id: toolCallId,
    });

    // If the workflow run already settled into a terminal state, trigger post-completion resumeRun
    // so downstream nodes re-execute cleanly; otherwise send directly to the running/waiting leaf node.
    const messageId = `inp_${sha256Canonical(["workflow_node_send", callRef, toolCallId]).slice(0, 56)}`;
    const isTerminal =
      saved.status === "completed" || saved.status === "failed" || saved.status === "cancelled";
    if (isTerminal) {
      const handle = await resumeRun(runtime.client, saved.driver_target, {
        nodeId: entry.path,
        message: options.message,
        messageId,
        actor: trusted,
      });
      const res: Record<string, unknown> = {
        status: "resumed",
        run_id: handle.runId,
        target_ref: handle.target,
        input_ref: handle.inputRef,
        node: entry.path,
      };
      if (sendNote !== null) res.note = sendNote;
      return JSON.stringify(res);
    }

    const receipt = await runtime.client.send(selected, options.message, {
      messageId,
      actor: trusted,
      priority: options.urgent === true ? "urgent" : "normal",
    });
    const out: Record<string, unknown> = { ...(receipt as unknown as Record<string, unknown>) };
    if (sendNote !== null) out.note = sendNote;
    return JSON.stringify(out);
  } catch (err) {
    if (err instanceof WorkflowToolInputError) {
      return JSON.stringify({ error: { code: err.code } });
    }
    if (err instanceof WorkflowSpecError) {
      return JSON.stringify({ error: { code: err.code, problems: [...err.problems] } });
    }
    if (err instanceof RuntimeRequestError) {
      return JSON.stringify({ error: { code: err.code } });
    }
    throw err;
  }
}

export function registerWorkflowTool(
  registry: ToolRegistry,
  options: {
    ports?: WorkflowToolPorts;
    overwrite?: boolean;
    descriptionSuffix?: string;
  } = {},
): ToolRegistry {
  const selected = normalizePorts(options.ports);
  registry.register(
    workflowToolDefinition({
      allowInlineSpec: selected.allowInlineSpec,
      descriptionSuffix: options.descriptionSuffix,
    }),
    (args) => runWorkflowTool(args, selected),
    { overwrite: options.overwrite ?? false },
  );
  return registry;
}

export const CREATE_WORKFLOW_DEFINITION: ToolDefinition = {
  name: "create_workflow",
  backgroundAllowed: false,
  allowedRoles: ["main", "subagent"],
  interrupt: "background",
  description:
    "Author and run a deterministic multi-agent workflow from a WorkflowSpec JSON asynchronously. " +
    "Returns an accepted receipt and run_id immediately; completion arrives in the owner inbox.",
  inputSchema: {
    type: "object",
    properties: {
      spec: { type: "object", description: "WorkflowSpec JSON ({ name, input?, root })." },
      input: { type: "string", description: "Optional initial input overriding spec.input." },
    },
    required: ["spec"],
  },
  requiredParams: ["spec"],
};

export const VALIDATE_WORKFLOW_DEFINITION: ToolDefinition = {
  name: "validate_workflow",
  backgroundAllowed: false,
  allowedRoles: ["main", "subagent"],
  description:
    "Dry-run validate a WorkflowSpec JSON without executing it, reporting all problems at once or returning a structure summary.",
  inputSchema: {
    type: "object",
    properties: {
      spec: { type: "object", description: "WorkflowSpec JSON to validate." },
    },
    required: ["spec"],
  },
  requiredParams: ["spec"],
};

export const WORKFLOW_STATUS_DEFINITION: ToolDefinition = {
  name: "workflow_status",
  backgroundAllowed: false,
  allowedRoles: ["main", "subagent"],
  description:
    "Inspect workflows started by this session. Omit run_id to list runs, or pass run_id to inspect status and node records.",
  inputSchema: {
    type: "object",
    properties: {
      run_id: { type: "string", description: "Specific run_id to inspect (optional)." },
      detail: { type: "boolean", description: "Include detailed step records." },
    },
  },
};

export function registerWorkflowTools(
  registry: ToolRegistry,
  options: {
    overwrite?: boolean;
    specTransform?: (spec: WorkflowSpec) => WorkflowSpec;
    descriptionSuffix?: string;
    ports?: WorkflowToolPorts;
  } = {},
): ToolRegistry {
  if (options.ports && options.specTransform) {
    throw new Error("workflow_ports_and_individual_seams_are_mutually_exclusive");
  }
  const selected = normalizePorts(
    options.ports ?? (options.specTransform ? { specTransform: options.specTransform } : undefined),
  );
  const createDef: ToolDefinition = options.descriptionSuffix
    ? {
        ...CREATE_WORKFLOW_DEFINITION,
        description: `${CREATE_WORKFLOW_DEFINITION.description}\n\n${options.descriptionSuffix.trim()}`,
      }
    : CREATE_WORKFLOW_DEFINITION;

  registry.register(createDef, (args) => runWorkflowTool({ ...args, action: "create" }, selected), {
    overwrite: options.overwrite ?? false,
  });
  registry.register(
    WORKFLOW_STATUS_DEFINITION,
    (args) => {
      const hasRunId = args.run_id !== undefined && args.run_id !== null && String(args.run_id) !== "";
      const action = hasRunId ? "status" : "list";
      const cleaned = { ...args };
      if (action === "list") {
        delete cleaned.run_id;
        delete cleaned.detail;
      }
      return runWorkflowTool({ ...cleaned, action }, selected);
    },
    { overwrite: options.overwrite ?? false },
  );
  registry.register(
    VALIDATE_WORKFLOW_DEFINITION,
    async (args) => {
      if (args.spec == null && args.file == null) {
        return selected.allowInlineSpec
          ? "Error: validate_workflow requires 'spec'."
          : "Error: validate_workflow requires 'file'.";
      }
      try {
        const prepared = await prepareWorkflow(args, selected);
        return `VALID. ${specSummary(prepared.spec)}. Ready for create_workflow.`;
      } catch (err) {
        if (err instanceof WorkflowPolicyError) {
          return `INVALID (platform policy) — ${err.message}`;
        }
        if (err instanceof WorkflowSpecError) {
          return `INVALID — ${err.message}`;
        }
        return `Error: ${err instanceof Error ? err.message : String(err)}`;
      }
    },
    { overwrite: options.overwrite ?? false },
  );
  return registry;
}
