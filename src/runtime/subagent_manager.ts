import { randomBytes } from "node:crypto";
import * as fs from "node:fs";
import * as path from "node:path";
import { type RuntimeDescriptor, validateRuntimeDescriptor } from "../canonical/descriptors.js";
import { RuntimeRequestError, SessionBusy, SessionLeaseLost, WaitTimeout } from "../canonical/errors.js";
import { childSessionId } from "../canonical/hashes.js";
import {
  type CancelPropagation,
  createTargetRef,
  createTrustedActor,
  type InputRef,
  type MessageRef,
  type TargetRef,
} from "../canonical/identifiers.js";
import { canonicalJson, compareCodePoints, sha256Canonical } from "../canonical/json.js";
import {
  type AgentHooks,
  type BaseHookCtx,
  HookDirective,
  HookPoint,
  type HookPointName,
  type SubagentBeforeSpawnCtx,
  type SubagentSettledCtx,
  type SubagentSignaledCtx,
  type SubagentSpawnedCtx,
} from "../core/hooks.js";
import { getToolRuntimeContext, type ToolRuntimeContext } from "../core/tools.js";
import { normalizeReasoningEffort, type ReasoningEffort } from "../llm/thinking_control.js";
import { asInt, lockSessionRow, nowSql, type Row } from "../store/db.js";
import type { Result } from "../store/runtime_input_store.js";
import type { RuntimeEnv } from "../tools/env.js";
import { isLocalFileBackend, lexicalResolveTarget } from "../tools/file_backend.js";
import {
  type DefinitionCatalog,
  mergeResolvedDefinition,
  ResolvedAgentDefinition,
  type SubagentRoleSummary,
} from "./definition_lookup.js";
import {
  DEFAULT_COALESCE_SECONDS,
  type EventSubscriptionRecord,
  MAX_COALESCE_SECONDS,
  parseSubscribeInput,
} from "./event_subscriptions.js";
import type { Runtime } from "./runtime.js";

export const SUBAGENT_NAME_RE = /^[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}$/;
export const RESERVED_SUBAGENT_NAMES: ReadonlySet<string> = new Set(["parent", "all", "self", "none"]);

export const DEFAULT_MAX_TASK_FILE_BYTES = 65_536;
export const DEFAULT_MAX_ACTIVE_CHILDREN = 4;
export const DEFAULT_MAX_OPEN_CHILDREN = 16;
export const DEFAULT_SYNC_TIMEOUT_S = 180;
export const MIN_SYNC_TIMEOUT_S = 10;
export const MAX_SYNC_TIMEOUT_S = 600;

export interface AdHocCeiling {
  tools?: readonly string[] | null;
  skills?: readonly string[] | null;
  systemPrompt?: string | null;
  systemPromptPrefix?: string | null;
  model?: string | null;
  maxRounds?: number | null;
  reasoningEffort?: ReasoningEffort | null;
  skillNormalizer?: (raw: string) => string;
}

export interface ReadOnlyPolicy {
  deniedTools: ReadonlySet<string>;
  defaultTools: ReadonlySet<string>;
  promptNotice?: string | null;
}

export interface SubagentManagerOptions {
  runtime: Runtime;
  definitionCatalog?: DefinitionCatalog | null;
  adHocCeiling?: AdHocCeiling | null;
  readOnlyPolicy?: ReadOnlyPolicy | null;
  runtimeEnv?: RuntimeEnv | null;
  maxTaskFileBytes?: number;
  maxActiveChildren?: number | null;
  maxOpenChildren?: number | null;
  defaultSyncTimeoutS?: number;
  defaultSubscriptions?: unknown;
  defaultCoalesceSeconds?: number;
  allowCustomAdHoc?: boolean;
  exposeSubscriptions?: boolean;
  hooks?: AgentHooks | null;
}

export interface SubagentRunRequest {
  task?: string | null;
  taskFile?: string | null;
  role?: string | null;
  name?: string | null;
  readOnly?: boolean;
  background?: boolean;
  effort?: string | null;
  timeoutS?: number | null;
  tools?: readonly string[] | null;
  skills?: readonly string[] | null;
  systemPrompt?: string | null;
  maxRounds?: number | null;
  model?: string | null;
  cancelPropagation?: CancelPropagation;
  autoClose?: boolean;
  subscribe?: unknown;
}

export interface SubagentSendRequest {
  to: string;
  message: string;
  steer?: boolean;
  background?: boolean;
  timeoutS?: number | null;
}

export interface SubagentPsRequest {
  tree?: boolean;
  all?: boolean;
}

export interface SubagentLogsRequest {
  target: string;
  tail?: number;
}

export interface SubagentWaitRequest {
  targets: string | readonly string[];
  mode?: "all" | "any";
  timeoutS?: number | null;
}

export interface SubagentKillRequest {
  target: string;
}

function clampTimeoutS(raw: number | null | undefined, fallback: number): number {
  if (raw === undefined || raw === null) return fallback;
  if (typeof raw !== "number" || !Number.isFinite(raw)) {
    throw new RuntimeRequestError("invalid_options", "timeout_s must be a finite number");
  }
  return Math.max(MIN_SYNC_TIMEOUT_S, Math.min(MAX_SYNC_TIMEOUT_S, raw));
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

function extractNameFromRow(row: Row): string | null {
  const cfg = parseDescriptorConfig(row.descriptor_json);
  const rawChildSpec =
    cfg.child_spec && typeof cfg.child_spec === "object" && !Array.isArray(cfg.child_spec)
      ? (cfg.child_spec as Record<string, unknown>)
      : null;
  const raw = cfg.name ?? rawChildSpec?.name;
  return typeof raw === "string" && raw.trim() ? raw.trim() : null;
}

function extractRoleFromRow(row: Row): string | null {
  const cfg = parseDescriptorConfig(row.descriptor_json);
  const rawChildSpec =
    cfg.child_spec && typeof cfg.child_spec === "object" && !Array.isArray(cfg.child_spec)
      ? (cfg.child_spec as Record<string, unknown>)
      : null;
  const raw = cfg.specialist_definition ?? rawChildSpec?.definition ?? cfg.definition;
  return typeof raw === "string" && raw.trim() ? raw.trim() : null;
}

function isPureAgentRow(row: Row): boolean {
  if (String(row.session_kind) !== "agent") return false;
  const cfg = parseDescriptorConfig(row.descriptor_json);
  return !("workflow_node" in cfg);
}

function truncateLine(raw: unknown, maxChars = 160): string {
  const text = typeof raw === "string" ? raw : raw == null ? "" : JSON.stringify(raw);
  const single = text.replace(/\s+/g, " ").trim();
  if (single.length <= maxChars) return single;
  return `${single.slice(0, Math.max(0, maxChars - 1))}…`;
}

function formatSettledPayload(
  res: Result,
  meta: { name: string | null; role: string | null; durationMs?: number },
): Record<string, unknown> {
  return {
    status: res.status,
    session_id: res.target.session_id,
    ...(meta.name ? { name: meta.name } : {}),
    ...(meta.role ? { role: meta.role } : {}),
    result: res.final_text,
    ...(res.structured_output !== null && res.structured_output !== undefined
      ? { structured_output: res.structured_output }
      : {}),
    rounds: res.rounds,
    send_index: res.send_index,
    ...(meta.durationMs !== undefined ? { duration_ms: meta.durationMs } : {}),
    ...(res.error ? { error: res.error } : {}),
    ...(res.error_code ? { error_code: res.error_code } : {}),
  };
}

export class SubagentManager {
  readonly runtime: Runtime;
  readonly definitionCatalog: DefinitionCatalog | null;
  readonly adHocCeiling: AdHocCeiling | null;
  readonly readOnlyPolicy: ReadOnlyPolicy | null;
  readonly runtimeEnv: RuntimeEnv | null;
  readonly maxTaskFileBytes: number;
  readonly maxActiveChildren: number | null;
  readonly maxOpenChildren: number | null;
  readonly defaultSyncTimeoutS: number;
  readonly defaultSubscriptions: unknown;
  readonly defaultCoalesceSeconds: number;
  readonly allowCustomAdHoc: boolean;
  readonly exposeSubscriptions: boolean;
  readonly hooks: AgentHooks | null;

  /** Per-parent in-process mutex guarding duplicate-name check + createChild (NEVER wrapping wait). */
  private readonly spawnMutexByParent = new Map<string, Promise<void>>();
  /** Tracks children touched in a given `(parentSessionId, sendIndex)` turn so post-commit LRU skips them. */
  private readonly touchedByTurn = new Map<string, Set<string>>();

  constructor(options: SubagentManagerOptions) {
    this.runtime = options.runtime;
    this.definitionCatalog = options.definitionCatalog ?? null;
    this.adHocCeiling = options.adHocCeiling ?? null;
    this.readOnlyPolicy = options.readOnlyPolicy ?? null;
    this.runtimeEnv = options.runtimeEnv ?? null;
    this.maxTaskFileBytes =
      options.maxTaskFileBytes !== undefined && options.maxTaskFileBytes > 0
        ? Math.trunc(options.maxTaskFileBytes)
        : DEFAULT_MAX_TASK_FILE_BYTES;
    this.maxActiveChildren =
      options.maxActiveChildren === undefined ? DEFAULT_MAX_ACTIVE_CHILDREN : options.maxActiveChildren;
    this.maxOpenChildren =
      options.maxOpenChildren === undefined ? DEFAULT_MAX_OPEN_CHILDREN : options.maxOpenChildren;
    this.defaultSyncTimeoutS = clampTimeoutS(options.defaultSyncTimeoutS, DEFAULT_SYNC_TIMEOUT_S);
    this.defaultSubscriptions = options.defaultSubscriptions;
    this.defaultCoalesceSeconds = options.defaultCoalesceSeconds ?? DEFAULT_COALESCE_SECONDS;
    if (
      !Number.isSafeInteger(this.defaultCoalesceSeconds) ||
      this.defaultCoalesceSeconds < 0 ||
      this.defaultCoalesceSeconds > MAX_COALESCE_SECONDS
    ) {
      throw new RuntimeRequestError(
        "invalid_options",
        `defaultCoalesceSeconds must be an integer in 0..${MAX_COALESCE_SECONDS}`,
      );
    }
    this.allowCustomAdHoc = options.allowCustomAdHoc !== false;
    this.exposeSubscriptions = options.exposeSubscriptions === true;
    this.hooks = options.hooks ?? null;
  }

  private turnTouchKey(parentSid: string, sendIndex: number | null): string {
    return `${parentSid}\0${sendIndex ?? 0}`;
  }

  private markTouched(parentSid: string, sendIndex: number | null, childSid: string): void {
    const key = this.turnTouchKey(parentSid, sendIndex);
    let set = this.touchedByTurn.get(key);
    if (!set) {
      if (this.touchedByTurn.size > 512) {
        const oldest = this.touchedByTurn.keys().next().value;
        if (oldest !== undefined) this.touchedByTurn.delete(oldest);
      }
      set = new Set<string>();
      this.touchedByTurn.set(key, set);
    }
    set.add(childSid);
  }

  private getTouchedSet(parentSid: string, sendIndex: number | null): ReadonlySet<string> | null {
    return this.touchedByTurn.get(this.turnTouchKey(parentSid, sendIndex)) ?? null;
  }

  private async withParentSpawnLock<T>(parentSid: string, fn: () => Promise<T>): Promise<T> {
    const prev = this.spawnMutexByParent.get(parentSid) ?? Promise.resolve();
    let release!: () => void;
    const next = new Promise<void>((resolve) => {
      release = resolve;
    });
    const chain = prev.then(() => next);
    this.spawnMutexByParent.set(parentSid, chain);
    await prev;
    try {
      return await fn();
    } finally {
      release();
      if (this.spawnMutexByParent.get(parentSid) === chain) {
        this.spawnMutexByParent.delete(parentSid);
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
      if (point === HookPoint.SUBAGENT_BEFORE_SPAWN && ctx.directive === HookDirective.SKIP) {
        break;
      }
    }
    return ctx;
  }

  private requireContext(): {
    toolCtx: ToolRuntimeContext;
    callerSid: string;
    store: NonNullable<ToolRuntimeContext["store"]>;
  } {
    const toolCtx = getToolRuntimeContext({ required: true });
    return {
      toolCtx,
      callerSid: toolCtx.sessionId!,
      store: toolCtx.store!,
    };
  }

  private async listFilteredRoles(
    parentDesc: RuntimeDescriptor,
    parentSid: string,
  ): Promise<SubagentRoleSummary[]> {
    const cat = this.definitionCatalog;
    if (!cat) return [];
    const allowed = cat.allowedDefinitions;
    // Strict 3-state semantics: empty Set forbids ALL pre-defined roles.
    if (allowed !== undefined && allowed !== null && allowed.size === 0) {
      return [];
    }
    if (!cat.list) {
      if (allowed !== undefined && allowed !== null) {
        return [...allowed].sort(compareCodePoints).map((name) => ({ name }));
      }
      return [];
    }
    const raw = await cat.list({
      parentDescriptor: parentDesc,
      parentSessionId: parentSid,
      allowedDefinitions: allowed ?? null,
    });
    const out: SubagentRoleSummary[] = [];
    for (const item of raw) {
      if (allowed !== undefined && allowed !== null && !allowed.has(item.name)) {
        continue;
      }
      out.push(item);
    }
    return out;
  }

  private async readTaskFile(rawPath: string, toolCtx: ToolRuntimeContext): Promise<string> {
    const env = toolCtx.runtimeEnv ?? this.runtimeEnv;
    if (!env) {
      throw new RuntimeRequestError(
        "feature_unavailable",
        "cannot read task_file: no RuntimeEnv / FileBackend is configured",
      );
    }
    const fb = env.effectiveFileBackend;
    if (isLocalFileBackend(fb)) {
      let lexicalTarget: ReturnType<typeof lexicalResolveTarget>;
      try {
        lexicalTarget = lexicalResolveTarget(rawPath, env, "read");
      } catch (err) {
        throw new RuntimeRequestError(
          "forbidden",
          `task_file path rejected: ${err instanceof Error ? err.message : String(err)}`,
        );
      }
      if (lexicalTarget.rootKind !== "workspace" && lexicalTarget.rootKind !== "readonly") {
        throw new RuntimeRequestError(
          "forbidden",
          `task_file must reside in workspace or a read-only root (got rootKind='${lexicalTarget.rootKind}')`,
        );
      }
      const lexSegments = lexicalTarget.relPath.split("/").filter(Boolean);
      if (lexSegments.some((s) => s === ".git")) {
        throw new RuntimeRequestError("forbidden", "task_file under .git/ is forbidden");
      }
      let cur = lexicalTarget.rootPath;
      for (const seg of lexSegments) {
        cur = path.join(cur, seg);
        try {
          if (fs.lstatSync(cur).isSymbolicLink()) {
            throw new RuntimeRequestError(
              "forbidden",
              `task_file cannot be a symbolic link: ${rawPath}`,
            );
          }
        } catch (err) {
          if (err instanceof RuntimeRequestError) throw err;
          const code = (err as NodeJS.ErrnoException)?.code;
          if (code === "ENOENT" || code === "ENOTDIR") break;
        }
      }
    }

    let target: ReturnType<typeof fb.resolveTarget>;
    try {
      target = fb.resolveTarget(rawPath, env, "read");
    } catch (err) {
      throw new RuntimeRequestError(
        "forbidden",
        `task_file path rejected: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
    if (target.rootKind !== "workspace" && target.rootKind !== "readonly") {
      throw new RuntimeRequestError(
        "forbidden",
        `task_file must reside in workspace or a read-only root (got rootKind='${target.rootKind}')`,
      );
    }
    const segments = target.relPath.split("/").filter(Boolean);
    if (segments.some((s) => s === ".git")) {
      throw new RuntimeRequestError("forbidden", "task_file under .git/ is forbidden");
    }

    const lst = await fb.lstat(target);
    if (!lst) {
      throw new RuntimeRequestError("not_found", `task_file not found: ${rawPath}`);
    }
    if (lst.isSymbolicLink) {
      throw new RuntimeRequestError("forbidden", `task_file cannot be a symbolic link: ${rawPath}`);
    }
    const st = await fb.stat(target);
    if (!st || st.isDirectory || !st.isFile) {
      throw new RuntimeRequestError("invalid_options", `task_file must be a regular file: ${rawPath}`);
    }
    if (st.size > this.maxTaskFileBytes) {
      throw new RuntimeRequestError(
        "invalid_options",
        `task_file exceeds maximum size of ${this.maxTaskFileBytes} bytes (got ${st.size} bytes)`,
      );
    }

    const bytes = await fb.readBytes(target, { offset: 0, maxBytes: this.maxTaskFileBytes + 1 });
    if (bytes.length > this.maxTaskFileBytes) {
      throw new RuntimeRequestError(
        "invalid_options",
        `task_file exceeds maximum size of ${this.maxTaskFileBytes} bytes`,
      );
    }
    if (bytes.includes(0)) {
      throw new RuntimeRequestError("invalid_options", `task_file appears to be binary (contains NUL byte): ${rawPath}`);
    }
    const text = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString("utf8");
    if (!text.trim()) {
      throw new RuntimeRequestError("invalid_options", `task_file is empty: ${rawPath}`);
    }
    return text;
  }

  private validateSubagentName(raw: string): string {
    const trimmed = raw.trim();
    if (!trimmed) {
      throw new RuntimeRequestError("invalid_options", "name must be a non-empty string");
    }
    if (RESERVED_SUBAGENT_NAMES.has(trimmed.toLowerCase())) {
      throw new RuntimeRequestError(
        "invalid_options",
        `name '${trimmed}' is reserved (forbidden: parent, all, self, none)`,
      );
    }
    if (!SUBAGENT_NAME_RE.test(trimmed)) {
      throw new RuntimeRequestError(
        "invalid_options",
        `invalid subagent name '${trimmed}' (must match /^[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}$/)`,
      );
    }
    return trimmed;
  }

  private async resolveDirectChild(
    parentSid: string,
    rawTarget: string,
    options: { allowClosed?: boolean } = {},
  ): Promise<Row> {
    const { store } = this.requireContext();
    const target = rawTarget.trim();
    if (!target) {
      throw new RuntimeRequestError("invalid_options", "target is required");
    }

    // 1. Direct primary-key lookup by session_id (never truncated by 200+ closed siblings!)
    const directRow = await store.getSession(target);
    if (directRow && String(directRow.parent_session_id ?? "") === parentSid && isPureAgentRow(directRow)) {
      return directRow;
    }

    // 2. Match open direct children by name (SQL-filtered to lifecycle='open')
    const openChildren = (await store.listChildren(parentSid, { limit: 200, lifecycle: "open" })).filter(
      isPureAgentRow,
    );
    const openByName = openChildren.filter((r) => extractNameFromRow(r) === target);
    if (openByName.length === 1) {
      return openByName[0]!;
    }
    if (openByName.length > 1) {
      const ids = openByName.map((r) => String(r.session_id)).join(", ");
      throw new RuntimeRequestError(
        "ambiguous_target",
        `ambiguous subagent name '${target}' matches multiple open sessions (${ids}); specify session_id explicitly`,
      );
    }

    // 3. Fallback to non-open (suspended/closed) children by name if allowed (newest first)
    if (options.allowClosed) {
      const recentAll = (
        await store.listChildren(parentSid, { limit: 200, lifecycle: "all", order: "desc" })
      ).filter(isPureAgentRow);
      const nonOpenByName = recentAll.filter(
        (r) => String(r.lifecycle) !== "open" && extractNameFromRow(r) === target,
      );
      if (nonOpenByName.length === 1) {
        return nonOpenByName[0]!;
      }
      if (nonOpenByName.length > 1) {
        const ids = nonOpenByName.map((r) => String(r.session_id)).join(", ");
        throw new RuntimeRequestError(
          "ambiguous_target",
          `ambiguous subagent name '${target}' matches multiple sessions (${ids}); specify session_id explicitly`,
        );
      }
    }

    const available = openChildren.map((r) => {
      const nm = extractNameFromRow(r);
      return nm ? `${nm} (${String(r.session_id)})` : String(r.session_id);
    });
    const hint = available.length > 0 ? ` Active children: ${available.join(", ")}` : " No open children.";
    throw new RuntimeRequestError("not_found", `subagent '${target}' not found.${hint}`);
  }

  private async resolveSubtreeTarget(callerSid: string, rawTarget: string): Promise<Row> {
    const { store } = this.requireContext();
    const target = rawTarget.trim();
    if (!target) throw new RuntimeRequestError("invalid_options", "target is required");
    if (target === callerSid) {
      const selfRow = await store.getSession(callerSid);
      if (!selfRow) throw new RuntimeRequestError("not_found", callerSid);
      return selfRow;
    }

    // First try direct children (supporting readable names)
    try {
      return await this.resolveDirectChild(callerSid, target, { allowClosed: true });
    } catch (err) {
      if (err instanceof RuntimeRequestError && err.code === "ambiguous_target") throw err;
    }

    // Fallback: descendant anywhere in caller's subtree by session_id or unique open name
    const callerRow = await store.getSession(callerSid);
    if (!callerRow) throw new RuntimeRequestError("not_found", callerSid);
    const descendants = await this.collectSubtreeRows(callerRow);
    const byId = descendants.find((r) => String(r.session_id) === target);
    if (byId) return byId;

    const openByName = descendants.filter(
      (r) => String(r.lifecycle) === "open" && extractNameFromRow(r) === target,
    );
    if (openByName.length === 1) return openByName[0]!;
    if (openByName.length > 1) {
      const ids = openByName.map((r) => String(r.session_id)).join(", ");
      throw new RuntimeRequestError(
        "ambiguous_target",
        `ambiguous subagent name '${target}' matches multiple open descendants (${ids}); specify session_id`,
      );
    }
    throw new RuntimeRequestError("not_found", `subagent '${target}' not found in subtree`);
  }

  private async collectSubtreeRows(
    rootRow: Row,
    options: { pureAgentOnly?: boolean } = {},
  ): Promise<Row[]> {
    const pureAgentOnly = options.pureAgentOnly !== false;
    const { store } = this.requireContext();
    const startSid = String(rootRow.session_id);
    const rootSessionId = String(rootRow.root_session_id);
    const startDepth = asInt(rootRow.depth);
    const all = await store.db.fetchall(
      `SELECT session_id,parent_session_id,root_session_id,depth,session_kind,lifecycle,` +
        "execution_state,send_index,pending_count,wake_pending_count,cancel_propagation," +
        `descriptor_json,result_route_json,created_at,updated_at FROM ${store.t.sessions} ` +
        "WHERE root_session_id=? AND depth>? ORDER BY depth ASC, created_at ASC, session_id ASC",
      [rootSessionId, startDepth],
    );
    const byParent = new Map<string, Row[]>();
    for (const r of all) {
      if (pureAgentOnly && !isPureAgentRow(r)) continue;
      const pid = r.parent_session_id == null ? "" : String(r.parent_session_id);
      const list = byParent.get(pid) ?? [];
      list.push(r);
      byParent.set(pid, list);
    }
    const result: Row[] = [];
    const queue = [startSid];
    while (queue.length > 0) {
      const cur = queue.shift()!;
      for (const child of byParent.get(cur) ?? []) {
        result.push(child);
        queue.push(String(child.session_id));
      }
    }
    return result;
  }

  private async enforcePostCommitLruCleanup(
    parentSid: string,
    parentRow: Row,
    newlyCreatedSid: string,
    sendIndex: number | null,
  ): Promise<void> {
    if (this.maxOpenChildren === null || this.maxOpenChildren < 1) return;
    try {
      const { store } = this.requireContext();
      const openChildren = (
        await store.listChildren(parentSid, { limit: 200, lifecycle: "open" })
      ).filter(isPureAgentRow);
      if (openChildren.length <= this.maxOpenChildren) return;

      const touched = this.getTouchedSet(parentSid, sendIndex);
      const candidates = openChildren
        .filter((r) => {
          const sid = String(r.session_id);
          if (sid === newlyCreatedSid) return false;
          if (touched?.has(sid)) return false;
          if (String(r.execution_state) !== "idle") return false;
          if (asInt(r.pending_count) > 0 || asInt(r.wake_pending_count) > 0) return false;
          return true;
        })
        .sort((a, b) => {
          const ua = asInt(a.updated_at);
          const ub = asInt(b.updated_at);
          if (ua !== ub) return ua - ub;
          return String(a.session_id).localeCompare(String(b.session_id));
        });

      const actor = createTrustedActor(
        String(parentRow.tenant_id),
        String(parentRow.principal_id),
        parentSid,
      );
      let excess = openChildren.length - this.maxOpenChildren;
      for (const cand of candidates) {
        if (excess <= 0) break;
        const candSid = String(cand.session_id);
        // Skip children with active timers
        const timers = await store.listTimers(candSid, { statuses: ["armed", "firing"] });
        if (timers.length > 0) continue;
        // Skip non-leaf children that still have active/open descendants (incl. non-agent sessions)
        const descendants = await this.collectSubtreeRows(cand, { pureAgentOnly: false });
        const hasActiveDescendant = descendants.some(
          (d) =>
            String(d.lifecycle) !== "closed" &&
            (String(d.execution_state) !== "idle" ||
              asInt(d.pending_count) > 0 ||
              asInt(d.wake_pending_count) > 0),
        );
        if (hasActiveDescendant) continue;
        // Also skip if there are still open descendants (close() refuses non-leaf open children)
        if (descendants.some((d) => String(d.lifecycle) === "open")) continue;

        try {
          await this.runtime.client.close(createTargetRef(store.storeId, candSid), { actor });
          excess -= 1;
        } catch (err) {
          // Best-effort: tolerate SessionBusy or concurrent close and move to next candidate
          if (err instanceof SessionBusy || err instanceof RuntimeRequestError) {
            continue;
          }
        }
      }
    } catch {
      // Best-effort post-commit LRU cleanup must never fail an already-committed run()
    }
  }

  // ═══════════════════════════════════════════════════════════════════════
  // 1. roles()
  // ═══════════════════════════════════════════════════════════════════════

  async roles(): Promise<Record<string, unknown>> {
    const { callerSid, store, toolCtx } = this.requireContext();
    const parentRow = await store.getSession(callerSid);
    if (!parentRow) throw new RuntimeRequestError("not_found", "caller session");
    const parentDesc = validateRuntimeDescriptor(
      JSON.parse(String(parentRow.descriptor_json)) as Record<string, unknown>,
    );
    const list = await this.listFilteredRoles(parentDesc, callerSid);

    const out: Record<string, unknown> = {
      roles: list.map((r) => ({
        name: r.name,
        ...(r.description ? { description: r.description } : {}),
        ...(r.readOnly !== undefined ? { read_only: r.readOnly } : {}),
        ...(r.model ? { model: r.model } : {}),
        ...(r.aliases && r.aliases.length > 0 ? { aliases: [...r.aliases] } : {}),
      })),
      allow_custom_adhoc: this.allowCustomAdHoc,
    };

    if (this.allowCustomAdHoc) {
      const parentCfg = (parentDesc.config ?? {}) as Record<string, unknown>;
      const parentTools = Array.isArray(parentCfg.tools)
        ? parentCfg.tools.filter((t): t is string => typeof t === "string")
        : toolCtx.effectiveTools
          ? [...toolCtx.effectiveTools]
          : null;
      let ceilingTools = this.adHocCeiling?.tools ? [...this.adHocCeiling.tools] : parentTools;
      if (Boolean(parentCfg.read_only) && this.readOnlyPolicy) {
        if (ceilingTools !== null) {
          ceilingTools = ceilingTools.filter((t) => !this.readOnlyPolicy!.deniedTools.has(t));
        } else if (this.readOnlyPolicy.defaultTools.size > 0) {
          ceilingTools = [...this.readOnlyPolicy.defaultTools].filter(
            (t) => !this.readOnlyPolicy!.deniedTools.has(t),
          );
        }
      }
      const ceilingSkills = this.adHocCeiling?.skills
        ? [...this.adHocCeiling.skills]
        : Array.isArray(parentCfg.skills)
          ? parentCfg.skills.filter((s): s is string => typeof s === "string")
          : null;
      out.adhoc_ceiling = {
        tools: ceilingTools ? [...ceilingTools].sort() : null,
        skills: ceilingSkills ? [...ceilingSkills].sort() : null,
        ...(this.adHocCeiling?.maxRounds ? { max_rounds: this.adHocCeiling.maxRounds } : {}),
        ...(this.adHocCeiling?.reasoningEffort
          ? { reasoning_effort: this.adHocCeiling.reasoningEffort }
          : {}),
      };
    }
    return out;
  }

  // ═══════════════════════════════════════════════════════════════════════
  // 2. run(req)
  // ═══════════════════════════════════════════════════════════════════════

  async run(req: SubagentRunRequest): Promise<Record<string, unknown>> {
    const startedAt = Date.now();
    const { toolCtx, callerSid: parentSid, store } = this.requireContext();
    const parentRow = await store.getSession(parentSid);
    if (!parentRow) throw new RuntimeRequestError("not_found", "parent session");

    const parentDesc = validateRuntimeDescriptor(
      JSON.parse(String(parentRow.descriptor_json)) as Record<string, unknown>,
    );
    const parentDepth = asInt(parentRow.depth);
    const parentCfg = (parentDesc.config ?? {}) as Record<string, unknown>;
    const parentAgentDepth = typeof parentCfg.agent_depth === "number" ? parentCfg.agent_depth : parentDepth;
    const parentMaxDepth = typeof parentCfg.max_agent_depth === "number" ? parentCfg.max_agent_depth : 1;

    if ("workflow_node" in parentCfg || parentAgentDepth + 1 > parentMaxDepth) {
      throw new RuntimeRequestError("forbidden", "execution_role_forbids_subagent");
    }

    // Resolve task vs task_file (mutually exclusive)
    const rawTask = typeof req.task === "string" ? req.task : "";
    const rawTaskFile = typeof req.taskFile === "string" ? req.taskFile.trim() : "";
    if (rawTask.trim() && rawTaskFile) {
      throw new RuntimeRequestError(
        "invalid_options",
        "specify either 'task' or 'task_file', not both",
      );
    }
    let taskText = rawTask;
    if (rawTaskFile) {
      taskText = await this.readTaskFile(rawTaskFile, toolCtx);
    }
    if (!taskText.trim()) {
      throw new RuntimeRequestError("invalid_options", "task (or task_file) is required");
    }

    // Validate optional readable name
    const requestedName =
      req.name !== undefined && req.name !== null && String(req.name).trim() !== ""
        ? this.validateSubagentName(String(req.name))
        : null;

    const background = req.background === true;
    const mode: "sync" | "bg" = background ? "bg" : "sync";
    const timeoutS = clampTimeoutS(req.timeoutS, this.defaultSyncTimeoutS);

    // Validate effort if explicitly provided
    let requestedEffort: ReasoningEffort | null = null;
    if (req.effort !== undefined && req.effort !== null && String(req.effort).trim() !== "") {
      const norm = normalizeReasoningEffort(req.effort);
      if (!norm) {
        throw new RuntimeRequestError(
          "invalid_options",
          `invalid effort '${String(req.effort)}' (valid: none, minimal, low, medium, high, xhigh)`,
        );
      }
      requestedEffort = norm;
    }

    // Determine parent's effective tool & skill ceilings
    const cfgAllowedTools = Array.isArray(parentCfg.tools)
      ? new Set(parentCfg.tools.filter((t): t is string => typeof t === "string"))
      : null;
    const ctxAllowedTools = toolCtx.effectiveTools ?? null;
    let parentAllowedTools: Set<string> | null = null;
    if (cfgAllowedTools !== null && ctxAllowedTools !== null) {
      parentAllowedTools = new Set([...cfgAllowedTools].filter((t) => ctxAllowedTools.has(t)));
    } else if (cfgAllowedTools !== null) {
      parentAllowedTools = cfgAllowedTools;
    } else if (ctxAllowedTools !== null) {
      parentAllowedTools = new Set(ctxAllowedTools);
    }

    let rawParentSkills: unknown = parentCfg.skills;
    if (rawParentSkills == null && parentCfg.child_spec && typeof parentCfg.child_spec === "object") {
      rawParentSkills = (parentCfg.child_spec as Record<string, unknown>).skills;
    }
    const parentAllowedSkills = Array.isArray(rawParentSkills)
      ? new Set(
          rawParentSkills
            .filter((s): s is string => typeof s === "string" && s.trim().length > 0)
            .map((s) => s.trim()),
        )
      : null;

    const roleName =
      req.role !== undefined && req.role !== null && String(req.role).trim() !== ""
        ? String(req.role).trim()
        : null;

    let resolvedDef: ResolvedAgentDefinition | null = null;
    let effectiveCancelProp: CancelPropagation =
      req.cancelPropagation === "independent" ? "independent" : "linked";
    let effectiveAutoClose = req.autoClose === true;
    let childDesc: RuntimeDescriptor;
    let effectiveReadOnly = Boolean(parentCfg.read_only) || Boolean(req.readOnly);

    const normalizeSkills = (items: readonly string[]): string[] => {
      const fn = this.adHocCeiling?.skillNormalizer;
      return items
        .map((s) => (fn ? fn(s) : s.trim()))
        .map((s) => s.trim())
        .filter(Boolean);
    };

    const applyReadOnlyEnforcement = (params: {
      tools: string[] | null;
      toolsExplicitlyDeclared: boolean;
      explicitCallerTools: readonly string[] | null | undefined;
      upperBoundTools: ReadonlySet<string> | null;
      prefix: string | null;
    }): { tools: string[] | null; prefix: string | null } => {
      if (!effectiveReadOnly) {
        return { tools: params.tools, prefix: params.prefix };
      }
      const roPolicy = this.readOnlyPolicy;
      let nextTools = params.tools ? params.tools.map((t) => String(t).trim()).filter(Boolean) : null;
      if (roPolicy) {
        if (params.explicitCallerTools && params.explicitCallerTools.length > 0) {
          const normalizedExplicit = params.explicitCallerTools
            .map((t) => String(t).trim())
            .filter(Boolean);
          const denied = normalizedExplicit.filter((t) => roPolicy.deniedTools.has(t)).sort();
          if (denied.length > 0) {
            throw new RuntimeRequestError(
              "forbidden",
              `read_only subagent cannot request denied tools: ${denied.join(", ")}`,
            );
          }
        }
        if (!params.toolsExplicitlyDeclared && roPolicy.defaultTools.size > 0) {
          const baseDefault = [...roPolicy.defaultTools].filter((t) => !roPolicy.deniedTools.has(t));
          nextTools =
            params.upperBoundTools !== null
              ? baseDefault.filter((t) => params.upperBoundTools!.has(t))
              : baseDefault;
        } else if (nextTools !== null) {
          nextTools = nextTools.filter((t) => !roPolicy.deniedTools.has(t));
        } else if (roPolicy.deniedTools.size > 0 && toolCtx.toolRegistry) {
          nextTools = toolCtx.toolRegistry.names().filter((t) => !roPolicy.deniedTools.has(t));
        }
      }
      let nextPrefix = params.prefix;
      const notice = roPolicy?.promptNotice?.trim() || null;
      if (notice) {
        if (!nextPrefix) {
          nextPrefix = notice;
        } else if (!nextPrefix.includes(notice)) {
          nextPrefix = `${notice}\n\n${nextPrefix}`;
        }
      }
      return { tools: nextTools, prefix: nextPrefix };
    };

    if (roleName !== null) {
      // Strict 3-state allowedDefinitions check BEFORE catalog.resolve()
      const cat = this.definitionCatalog;
      const allowed = cat?.allowedDefinitions;
      if (allowed !== undefined && allowed !== null) {
        if (allowed.size === 0) {
          throw new RuntimeRequestError(
            "forbidden",
            `pre-defined role '${roleName}' is not allowed (allowedDefinitions is empty)`,
          );
        }
        if (!allowed.has(roleName)) {
          const valid = [...allowed].sort(compareCodePoints).join(", ");
          throw new RuntimeRequestError(
            "forbidden",
            `role '${roleName}' is not in allowedDefinitions (allowed: ${valid})`,
          );
        }
      }
      if (!cat) {
        throw new RuntimeRequestError(
          "definition_unavailable",
          `definition_not_found: role '${roleName}' not found (no definitionCatalog is configured)`,
        );
      }

      let resolved: ResolvedAgentDefinition | null = null;
      try {
        const candidate = await cat.resolve({
          definition: roleName,
          parentDescriptor: parentDesc,
          parentSessionId: parentSid,
          childAgentDepth: parentAgentDepth + 1,
          maxAgentDepth: parentMaxDepth,
        });
        if (candidate instanceof ResolvedAgentDefinition) {
          resolved = candidate;
        }
      } catch (err) {
        if (
          err instanceof RuntimeRequestError &&
          (err.code === "not_found" || err.code === "definition_unavailable")
        ) {
          resolved = null;
        } else {
          throw err;
        }
      }
      if (!resolved) {
        const avail = await this.listFilteredRoles(parentDesc, parentSid);
        const availNames = avail.map((r) => r.name);
        const hint =
          availNames.length > 0
            ? ` Available roles: ${availNames.join(", ")}`
            : " No pre-defined roles available.";
        throw new RuntimeRequestError(
          "definition_unavailable",
          `definition_not_found: role '${roleName}' does not exist.${hint}`,
        );
      }
      if (resolved.descriptor && resolved.descriptor.kind !== "agent") {
        throw new RuntimeRequestError(
          "invalid_options",
          `definition descriptor must have kind 'agent' (got ${resolved.descriptor.kind})`,
        );
      }
      resolvedDef = resolved;

      // Monotonic read-only inheritance: parent || def || def.descriptor.config.read_only || req (NEVER relax)
      effectiveReadOnly =
        Boolean(parentCfg.read_only) ||
        Boolean(resolved.readOnly) ||
        Boolean(resolved.descriptor?.config?.read_only) ||
        Boolean(req.readOnly);

      const merged = mergeResolvedDefinition(resolved, {
        definitionName: roleName,
        name: requestedName,
        systemPrompt: typeof req.systemPrompt === "string" ? req.systemPrompt : null,
        tools: Array.isArray(req.tools) ? req.tools : null,
        skills: Array.isArray(req.skills) ? normalizeSkills(req.skills) : null,
        maxRounds: typeof req.maxRounds === "number" ? req.maxRounds : null,
        model: typeof req.model === "string" ? req.model : null,
        autoClose: req.autoClose !== undefined ? req.autoClose : false,
      });

      let defTools = merged.tools ? [...merged.tools] : null;
      let defSkills = merged.skills ? [...merged.skills] : null;
      const toolsIndependent = Boolean(resolved.independentTools && resolved.tools !== null);
      const skillsIndependent = Boolean(resolved.independentTools && resolved.skills !== null);
      if (!toolsIndependent) {
        if (defTools !== null && parentAllowedTools !== null) {
          const extra = defTools.filter((t) => !parentAllowedTools.has(t)).sort();
          if (extra.length > 0) {
            throw new RuntimeRequestError(
              "forbidden",
              `definition tools exceed parent tool grant: ${JSON.stringify(extra)}`,
            );
          }
        } else if (defTools === null && parentAllowedTools !== null) {
          defTools = [...parentAllowedTools];
        }
      }
      if (!skillsIndependent) {
        if (defSkills !== null && parentAllowedSkills !== null) {
          const extraSk = defSkills.filter((s) => !parentAllowedSkills.has(s)).sort();
          if (extraSk.length > 0) {
            throw new RuntimeRequestError(
              "forbidden",
              `definition skills exceed parent skill grant: ${JSON.stringify(extraSk)}`,
            );
          }
        } else if (defSkills === null && parentAllowedSkills !== null) {
          defSkills = [...parentAllowedSkills];
        }
      }

      // Enforce monotonic read-only EVEN when independentTools === true!
      const roleToolsExplicit = Array.isArray(req.tools) || resolved.tools !== null;
      const roApplied = applyReadOnlyEnforcement({
        tools: defTools,
        toolsExplicitlyDeclared: roleToolsExplicit,
        explicitCallerTools: req.tools,
        upperBoundTools: toolsIndependent ? null : parentAllowedTools,
        prefix: merged.system_prompt_prefix,
      });
      defTools = roApplied.tools;

      effectiveAutoClose = req.autoClose === true;
      effectiveCancelProp = merged.lifecycle === "independent" ? "independent" : "linked";
      const baseDesc = resolved.descriptor ?? parentDesc;
      const effEffort = requestedEffort ?? resolved.reasoningEffort ?? null;

      const aliasSet = new Set<string>([roleName]);
      if (resolved.name?.trim()) aliasSet.add(resolved.name.trim());
      for (const a of resolved.aliases) {
        if (typeof a === "string" && a.trim()) aliasSet.add(a.trim());
      }
      if (resolved.descriptor) {
        const resCfg = (resolved.descriptor.config ?? {}) as Record<string, unknown>;
        if (typeof resCfg.specialist_definition === "string" && resCfg.specialist_definition.trim()) {
          aliasSet.add(resCfg.specialist_definition.trim());
        }
        if (Array.isArray(resCfg.specialist_definition_aliases)) {
          for (const a of resCfg.specialist_definition_aliases) {
            if (typeof a === "string" && a.trim()) aliasSet.add(a.trim());
          }
        }
      }

      const nextConfig: Record<string, unknown> = {
        ...baseDesc.config,
        specialist_definition: roleName,
        specialist_definition_aliases: [...aliasSet].sort(compareCodePoints),
        ...(requestedName ? { name: requestedName } : merged.name ? { name: merged.name } : {}),
        system_prompt: merged.system_prompt,
        ...(roApplied.prefix ? { system_prompt_prefix: roApplied.prefix } : {}),
        ...(defTools !== null ? { tools: defTools } : {}),
        ...(defSkills !== null ? { skills: defSkills } : {}),
        max_rounds: merged.max_rounds,
        ...(merged.model ? { model: merged.model } : {}),
        ...(effEffort
          ? { reasoning_effort: effEffort, reason: effEffort !== "none" }
          : merged.reason !== null
            ? { reason: merged.reason }
            : {}),
        ...(effectiveReadOnly ? { read_only: true } : {}),
        agent_depth: parentAgentDepth + 1,
        max_agent_depth: parentMaxDepth,
      };
      if (defTools === null) {
        delete nextConfig.tools;
      }
      if (!resolved.descriptor) {
        delete nextConfig.definition;
        delete nextConfig.child_spec;
      }
      if (effectiveAutoClose) nextConfig.auto_close = true;
      else delete nextConfig.auto_close;
      delete nextConfig.event_subscriptions;

      childDesc = validateRuntimeDescriptor({
        schema_version: 2,
        kind: "agent",
        definition_ref: baseDesc.definition_ref,
        model_profile_ref: baseDesc.model_profile_ref,
        tool_profile_ref: baseDesc.tool_profile_ref,
        hook_profile_ref: baseDesc.hook_profile_ref,
        resource_profile_ref: baseDesc.resource_profile_ref,
        config: nextConfig,
        host_context: structuredClone(baseDesc.host_context),
      });
    } else {
      // Ad-hoc subagent
      if (!this.allowCustomAdHoc) {
        throw new RuntimeRequestError(
          "forbidden",
          "custom ad-hoc subagents are disabled; specify a pre-defined role via 'role' / '--role'",
        );
      }
      const ceiling = this.adHocCeiling;
      const toolCeiling =
        ceiling?.tools !== undefined && ceiling.tools !== null
          ? new Set(ceiling.tools)
          : parentAllowedTools;
      const skillCeiling =
        ceiling?.skills !== undefined && ceiling.skills !== null
          ? new Set(normalizeSkills(ceiling.skills))
          : parentAllowedSkills;

      let effTools: string[] | null = null;
      if (req.tools !== undefined && req.tools !== null) {
        const requested = req.tools.map((t) => t.trim()).filter(Boolean);
        if (toolCeiling !== null) {
          const extra = requested.filter((t) => !toolCeiling.has(t)).sort();
          if (extra.length > 0) {
            throw new RuntimeRequestError(
              "forbidden",
              `requested tools exceed ceiling: ${JSON.stringify(extra)}`,
            );
          }
        }
        effTools = requested;
      } else if (toolCeiling !== null) {
        effTools = [...toolCeiling];
      }

      let effSkills: string[] | null = null;
      if (req.skills !== undefined && req.skills !== null) {
        const requested = normalizeSkills(req.skills);
        if (skillCeiling !== null) {
          const extra = requested.filter((s) => !skillCeiling.has(s)).sort();
          if (extra.length > 0) {
            throw new RuntimeRequestError(
              "forbidden",
              `requested skills exceed ceiling: ${JSON.stringify(extra)}`,
            );
          }
        }
        effSkills = requested;
      } else if (skillCeiling !== null) {
        effSkills = [...skillCeiling];
      }

      const roApplied = applyReadOnlyEnforcement({
        tools: effTools,
        toolsExplicitlyDeclared: req.tools !== undefined && req.tools !== null,
        explicitCallerTools: req.tools,
        upperBoundTools: toolCeiling,
        prefix: ceiling?.systemPromptPrefix?.trim() || null,
      });
      effTools = roApplied.tools;

      const effSysPrompt =
        typeof req.systemPrompt === "string" && req.systemPrompt.trim()
          ? req.systemPrompt.trim()
          : ceiling?.systemPrompt?.trim() || undefined;
      const effMaxRounds =
        typeof req.maxRounds === "number" && Number.isInteger(req.maxRounds) && req.maxRounds > 0
          ? ceiling?.maxRounds
            ? Math.min(req.maxRounds, ceiling.maxRounds)
            : req.maxRounds
          : ceiling?.maxRounds ?? undefined;
      const effModel =
        typeof req.model === "string" && req.model.trim()
          ? req.model.trim()
          : ceiling?.model?.trim() || undefined;
      const effEffort = requestedEffort ?? ceiling?.reasoningEffort ?? null;

      const nextConfig: Record<string, unknown> = {
        ...(requestedName ? { name: requestedName } : {}),
        ...(effSysPrompt ? { system_prompt: effSysPrompt } : {}),
        ...(roApplied.prefix ? { system_prompt_prefix: roApplied.prefix } : {}),
        ...(effTools !== null ? { tools: effTools } : {}),
        ...(effSkills !== null ? { skills: effSkills } : {}),
        ...(effMaxRounds !== undefined ? { max_rounds: effMaxRounds } : {}),
        ...(effModel ? { model: effModel } : {}),
        ...(effEffort ? { reasoning_effort: effEffort, reason: effEffort !== "none" } : {}),
        ...(effectiveReadOnly ? { read_only: true } : {}),
        ...(effectiveAutoClose ? { auto_close: true } : {}),
        agent_depth: parentAgentDepth + 1,
        max_agent_depth: parentMaxDepth,
      };
      delete nextConfig.child_spec;
      delete nextConfig.specialist_definition;
      delete nextConfig.specialist_definition_aliases;
      delete nextConfig.definition;
      delete nextConfig.event_subscriptions;

      childDesc = validateRuntimeDescriptor({
        schema_version: 2,
        kind: "agent",
        definition_ref: parentDesc.definition_ref,
        model_profile_ref: parentDesc.model_profile_ref,
        tool_profile_ref: parentDesc.tool_profile_ref,
        hook_profile_ref: parentDesc.hook_profile_ref,
        resource_profile_ref: parentDesc.resource_profile_ref,
        config: nextConfig,
        host_context: structuredClone(parentDesc.host_context),
      });
    }

    // Fire SUBAGENT_BEFORE_SPAWN hook (may stamp host_context/config or SKIP with rejectReason)
    const beforeCtx: SubagentBeforeSpawnCtx = {
      directive: HookDirective.CONTINUE,
      sessionId: parentSid,
      roundIndex: 0,
      values: {},
      parentSessionId: parentSid,
      role: roleName,
      name: requestedName,
      readOnly: effectiveReadOnly,
      mode,
      descriptor: childDesc,
      task: taskText,
    };
    await this.fireHook(HookPoint.SUBAGENT_BEFORE_SPAWN, beforeCtx, toolCtx);
    if (beforeCtx.directive === HookDirective.SKIP) {
      throw new RuntimeRequestError("forbidden", beforeCtx.rejectReason || "subagent spawn rejected by hook");
    }
    childDesc = validateRuntimeDescriptor(beforeCtx.descriptor as unknown as Record<string, unknown>);
    // Re-assert monotonic read_only after hook so hooks cannot accidentally drop it
    if (effectiveReadOnly && childDesc.config.read_only !== true) {
      childDesc = validateRuntimeDescriptor({
        ...childDesc,
        config: { ...childDesc.config, read_only: true },
      });
    }

    // Compile subscriptions (explicit only when exposeSubscriptions === true; defaultSubscriptions always applied)
    const hasExplicitSub = this.exposeSubscriptions && req.subscribe !== undefined && req.subscribe !== null;
    const explicitSubs: EventSubscriptionRecord[] = hasExplicitSub
      ? parseSubscribeInput(req.subscribe, {
          callerSid: parentSid,
          callerIsRoot: parentRow.parent_session_id == null,
          callerDepth: parentAgentDepth,
          targetDepth: parentAgentDepth + 1,
          action: "create",
          subSessionIsAll: false,
          defaultCoalesceSeconds: this.defaultCoalesceSeconds,
        })
      : [];
    const defaultSubs: EventSubscriptionRecord[] =
      !hasExplicitSub && this.defaultSubscriptions !== undefined && this.defaultSubscriptions !== null
        ? parseSubscribeInput(this.defaultSubscriptions, {
            callerSid: parentSid,
            callerIsRoot: parentRow.parent_session_id == null,
            callerDepth: parentAgentDepth,
            targetDepth: parentAgentDepth + 1,
            action: "create",
            subSessionIsAll: false,
            defaultCoalesceSeconds: this.defaultCoalesceSeconds,
          })
        : [];

    const toolCallId = toolCtx.toolCallId ?? `tc_${randomBytes(4).toString("hex")}`;
    const callRef: MessageRef = {
      store_id: store.storeId,
      session_id: parentSid,
      id: toolCtx.assistantSeq ?? 1,
      seq: toolCtx.assistantSeq ?? 1,
      role: "assistant",
      tool_call_id: toolCallId,
      send_index: toolCtx.sendIndex ?? 1,
      round_index: 0,
    };
    const parentTarget = createTargetRef(store.storeId, parentSid);
    const parentActor = createTrustedActor(
      String(parentRow.tenant_id),
      String(parentRow.principal_id),
      parentSid,
      { call_ref: callRef, tool_call_id: toolCallId },
    );

    const parentOwnerEpoch = toolCtx.ownerEpoch ?? asInt(parentRow.owner_epoch);
    const parentCancelSeq = toolCtx.cancelSeq ?? asInt(parentRow.cancel_seq);
    const expectedChildSid = childSessionId(store.storeId, parentSid, callRef, toolCallId);

    // Critical section: per-parent mutex wraps ONLY duplicate-name check + createChild (NEVER client.wait!)
    const created = await this.withParentSpawnLock(parentSid, async () => {
      if (requestedName) {
        const openSiblings = (
          await store.listChildren(parentSid, { limit: 200, lifecycle: "open" })
        ).filter(isPureAgentRow);
        const dup = openSiblings.find(
          (r) => String(r.session_id) !== expectedChildSid && extractNameFromRow(r) === requestedName,
        );
        if (dup) {
          throw new RuntimeRequestError(
            "request_conflict",
            `subagent name '${requestedName}' is already in use by open session '${String(dup.session_id)}'; choose a different name or send to '${requestedName}'`,
          );
        }
      }
      return this.runtime.port.createChild(childDesc, {
        parent: parentTarget,
        actor: parentActor,
        callRef,
        toolCallId,
        body: taskText,
        cancelPropagation: effectiveCancelProp,
        extraSubscriptions: explicitSubs.length > 0 ? explicitSubs : undefined,
        defaultSubscriptions: defaultSubs.length > 0 ? defaultSubs : undefined,
        maxActiveChildren: this.maxActiveChildren,
        ownerEpoch: toolCtx.ownerEpoch ?? null,
        syncWait: background
          ? null
          : {
              parent_owner_epoch: parentOwnerEpoch,
              parent_cancel_seq: parentCancelSeq,
            },
      });
    });

    const childSid = created.target.session_id;
    const childCfg = (created.effectiveDescriptor.config ?? {}) as Record<string, unknown>;
    const effectiveName =
      typeof childCfg.name === "string" && childCfg.name.trim() ? childCfg.name.trim() : requestedName;
    const effectiveRole =
      typeof childCfg.specialist_definition === "string" && childCfg.specialist_definition.trim()
        ? childCfg.specialist_definition.trim()
        : roleName;

    this.markTouched(parentSid, toolCtx.sendIndex, childSid);

    if (created.newlyCreated) {
      const aliases = Array.isArray(childCfg.specialist_definition_aliases)
        ? childCfg.specialist_definition_aliases
            .filter((a): a is string => typeof a === "string" && a.trim().length > 0)
            .map((a) => a.trim())
        : [];
      await this.runtime.worker.emitSubtreeEvent({
        tenantId: String(parentRow.tenant_id),
        principalId: String(parentRow.principal_id),
        sourceSid: childSid,
        sourceParentSid: parentSid,
        sourceDepth: created.depth,
        sourceName: effectiveName,
        sourceDefinition: effectiveRole,
        sourceDefinitionAliases: aliases,
        subscriptions: created.effectiveDescriptor.config.event_subscriptions,
        eventType: "spawned",
        taskPreview: taskText,
      });
    }

    // Fire SUBAGENT_SPAWNED BEFORE publishWake(childSid) so Turn 1 `started` is strictly
    // ordered ahead of child execution / SESSION_ENDED (eliminates fast-fail race).
    await this.fireHook<SubagentSpawnedCtx>(
      HookPoint.SUBAGENT_SPAWNED,
      {
        directive: HookDirective.CONTINUE,
        sessionId: parentSid,
        roundIndex: 0,
        values: {},
        parentSessionId: parentSid,
        childSessionId: childSid,
        name: effectiveName,
        role: effectiveRole,
        mode,
        depth: created.depth,
        readOnly: effectiveReadOnly,
        newlyCreated: created.newlyCreated,
      },
      toolCtx,
    );

    if (created.newlyCreated) {
      await this.runtime.wakeTransport.publishWake(childSid, { reason: "subagent_run" });
    } else if (created.executionState === "queued") {
      // Idempotent retry wake safety (Design 297 §4.1.2 Invariant 1)
      await this.runtime.wakeTransport.publishWake(childSid, { reason: "subagent_run_retry" });
    }

    // Post-commit best-effort LRU cleanup (never inside createChild transaction -> zero AB-BA deadlock)
    if (created.newlyCreated) {
      await this.enforcePostCommitLruCleanup(parentSid, parentRow, childSid, toolCtx.sendIndex);
    }

    if (background) {
      return {
        status: "running",
        mode: "bg",
        session_id: childSid,
        ...(effectiveName ? { name: effectiveName } : {}),
        ...(effectiveRole ? { role: effectiveRole } : {}),
        start_message_id: created.startRef.message_id,
        newly_created: created.newlyCreated,
        read_only: effectiveReadOnly,
      };
    }

    // Synchronous wait under ref-counted slot suspension
    return this.awaitSyncChildInput({
      parentSid,
      parentTarget,
      actor: parentActor,
      childTarget: created.target,
      inputRef: created.startRef,
      childName: effectiveName,
      childRole: effectiveRole,
      timeoutS,
      startedAt,
      toolCtx,
    });
  }

  private async awaitSyncChildInput(params: {
    parentSid: string;
    parentTarget: TargetRef;
    actor: ReturnType<typeof createTrustedActor>;
    childTarget: TargetRef;
    inputRef: InputRef;
    childName: string | null;
    childRole: string | null;
    timeoutS: number;
    startedAt: number;
    toolCtx: ToolRuntimeContext;
  }): Promise<Record<string, unknown>> {
    const deadlineMs = Date.now() + Math.trunc(params.timeoutS * 1000);
    try {
      const res = await this.runtime.worker.withSuspendedSlot(params.parentSid, () =>
        this.runtime.client.wait(params.inputRef, {
          actor: params.actor,
          deadlineMs,
          signal: params.toolCtx.signal,
        }),
      );
      const durationMs = Math.max(0, Date.now() - params.startedAt);
      await this.fireHook<SubagentSettledCtx>(
        HookPoint.SUBAGENT_SETTLED,
        {
          directive: HookDirective.CONTINUE,
          sessionId: params.parentSid,
          roundIndex: 0,
          values: {},
          parentSessionId: params.parentSid,
          childSessionId: params.childTarget.session_id,
          name: params.childName,
          role: params.childRole,
          status: res.status,
          degradedToBg: false,
          durationMs,
          rounds: res.rounds,
          errorCode: res.error_code,
        },
        params.toolCtx,
      );
      return formatSettledPayload(res, {
        name: params.childName,
        role: params.childRole,
        durationMs,
      });
    } catch (err) {
      // Invariant 4: Parent abort/cancel MUST NOT call promoteSyncWaitToAsync!
      if (params.toolCtx.signal?.aborted || err instanceof SessionLeaseLost) {
        throw err;
      }
      if (err instanceof WaitTimeout) {
        const promo = await this.runtime.port.promoteSyncWaitToAsync(params.childTarget, {
          actor: params.actor,
          expectedMessageId: params.inputRef.message_id,
          parentTarget: params.parentTarget,
        });
        const durationMs = Math.max(0, Date.now() - params.startedAt);
        if (!promo.promoted && promo.settledResult) {
          // Branch A: microsecond race already settled
          await this.fireHook<SubagentSettledCtx>(
            HookPoint.SUBAGENT_SETTLED,
            {
              directive: HookDirective.CONTINUE,
              sessionId: params.parentSid,
              roundIndex: 0,
              values: {},
              parentSessionId: params.parentSid,
              childSessionId: params.childTarget.session_id,
              name: params.childName,
              role: params.childRole,
              status: promo.settledResult.status,
              degradedToBg: false,
              durationMs,
              rounds: promo.settledResult.rounds,
              errorCode: promo.settledResult.error_code,
            },
            params.toolCtx,
          );
          return formatSettledPayload(promo.settledResult, {
            name: params.childName,
            role: params.childRole,
            durationMs,
          });
        }
        // Branch B: smoothly demoted to background
        await this.fireHook<SubagentSettledCtx>(
          HookPoint.SUBAGENT_SETTLED,
          {
            directive: HookDirective.CONTINUE,
            sessionId: params.parentSid,
            roundIndex: 0,
            values: {},
            parentSessionId: params.parentSid,
            childSessionId: params.childTarget.session_id,
            name: params.childName,
            role: params.childRole,
            status: "running_in_background",
            degradedToBg: true,
            durationMs,
            rounds: promo.sendIndex,
            errorCode: null,
          },
          params.toolCtx,
        );
        return {
          status: "running_in_background",
          session_id: params.childTarget.session_id,
          ...(params.childName ? { name: params.childName } : {}),
          ...(params.childRole ? { role: params.childRole } : {}),
          state: promo.state,
          send_index: promo.sendIndex,
          duration_ms: durationMs,
          notice: `Timed out after ${params.timeoutS}s; subagent continues running in the background and will notify you upon completion (or inspect via ps/logs/wait).`,
        };
      }
      throw err;
    }
  }

  // ═══════════════════════════════════════════════════════════════════════
  // 3. send(req)
  // ═══════════════════════════════════════════════════════════════════════

  async send(req: SubagentSendRequest): Promise<Record<string, unknown>> {
    const startedAt = Date.now();
    const { toolCtx, callerSid, store } = this.requireContext();
    const callerRow = await store.getSession(callerSid);
    if (!callerRow) throw new RuntimeRequestError("not_found", "caller session");
    if (!isPureAgentRow(callerRow)) {
      throw new RuntimeRequestError("forbidden", "execution_role_forbids_subagent_send");
    }

    const rawTo = String(req.to ?? "").trim();
    if (!rawTo) throw new RuntimeRequestError("invalid_options", "to is required");
    const msg = String(req.message ?? "");
    if (!msg.trim()) throw new RuntimeRequestError("invalid_options", "message is required");

    const steer = req.steer === true;
    const priority = steer ? "urgent" : "normal";
    const callerParentSid = callerRow.parent_session_id == null ? null : String(callerRow.parent_session_id);
    const isParentAsk =
      rawTo.toLowerCase() === "parent" || (callerParentSid !== null && rawTo === callerParentSid);

    if (isParentAsk) {
      if (!callerParentSid) {
        throw new RuntimeRequestError("forbidden", "root session has no parent session");
      }
      // Live DB check: if parent is synchronously blocked waiting on this child's turn,
      // return anti-deadlock guidance instead of queueing a message that parent cannot read until we finish!
      const freshChildRow = await store.getSession(callerSid);
      const childRoute =
        freshChildRow && typeof freshChildRow.result_route_json === "string" && freshChildRow.result_route_json
          ? (JSON.parse(freshChildRow.result_route_json) as Record<string, unknown>)
          : null;
      const rawSw = childRoute?.sync_wait;
      const parentRow = await store.getSession(callerParentSid);
      if (
        !parentRow ||
        String(parentRow.tenant_id) !== String(callerRow.tenant_id) ||
        String(parentRow.principal_id) !== String(callerRow.principal_id)
      ) {
        throw new RuntimeRequestError("forbidden", "parent session inaccessible");
      }
      if (rawSw && typeof rawSw === "object" && !Array.isArray(rawSw)) {
        const sw = rawSw as Record<string, unknown>;
        const swMsgId = typeof sw.message_id === "string" ? sw.message_id.trim() : "";
        const swEpoch = typeof sw.parent_owner_epoch === "number" ? sw.parent_owner_epoch : null;
        const swCancel = typeof sw.parent_cancel_seq === "number" ? sw.parent_cancel_seq : null;
        // Verify sw.message_id is still active on this child's follow_up_queue (Schema 18 0-UPDATE aware)
        let swMsgActive = false;
        if (swMsgId) {
          const swQRow = await store.db.fetchone(
            `SELECT status, wake, terminal_status, delivered_send_index FROM ${store.t.follow_up_queue} WHERE session_id=? AND item_id=?`,
            [callerSid, swMsgId],
          );
          if (swQRow && swQRow.terminal_status == null) {
            const st = String(swQRow.status ?? "");
            if (st === "waiting_continuation") {
              swMsgActive = true;
            } else if (st === "pending") {
              swMsgActive = asInt(swQRow.wake) === 1;
            } else if (st === "delivered") {
              const dsi = swQRow.delivered_send_index == null ? null : asInt(swQRow.delivered_send_index);
              swMsgActive =
                String(freshChildRow?.execution_state ?? "") === "running" &&
                dsi !== null &&
                dsi === asInt(freshChildRow?.send_index);
            }
          }
        }
        const dbNowRow = await store.db.fetchone(`SELECT ${nowSql(store.db.dialect)} AS db_now`);
        const dbNow = asInt(dbNowRow?.db_now, Date.now());
        const parentSyncAlive =
          swMsgActive &&
          String(parentRow.lifecycle) === "open" &&
          String(parentRow.execution_state) === "running" &&
          swEpoch !== null &&
          asInt(parentRow.owner_epoch) === swEpoch &&
          swCancel !== null &&
          asInt(parentRow.cancel_seq) === swCancel &&
          asInt(parentRow.owner_lease_until_ms) > dbNow;
        if (parentSyncAlive) {
          return {
            status: "parent_waiting_sync",
            to: "parent",
            notice:
              "Your parent is currently waiting synchronously for your final response. Do NOT call send parent; write your question, blocker, or answer directly in your final response text so it is returned immediately.",
          };
        }
      }

      const parentLc = String(parentRow.lifecycle);
      if (parentLc === "suspended") {
        throw new RuntimeRequestError("session_suspended", "parent session is suspended");
      }
      if (parentLc !== "open") {
        throw new RuntimeRequestError("session_closed", "parent session is not open");
      }
      if (!isPureAgentRow(parentRow)) {
        throw new RuntimeRequestError("forbidden", "cannot message non-agent parent session");
      }

      const messageId = `ma_${sha256Canonical([
        callerSid,
        toolCtx.assistantSeq ?? 0,
        toolCtx.toolCallId ?? "",
        callerParentSid,
      ]).slice(0, 24)}`;
      const hostActor = createTrustedActor(
        String(callerRow.tenant_id),
        String(callerRow.principal_id),
        null,
      );
      const parentTarget = createTargetRef(store.storeId, callerParentSid);
      const envelope = `[SYSTEM · AGENT_MESSAGE · from=${callerSid}]\n${msg}`;
      const now = nowSql(store.db.dialect);

      // Stamp last_outbound_msg_seq + last_outbound_msg_id before delivery (Design 291 Stage A)
      let stamped: { messageId: string; prevSeq: unknown; prevId: unknown } | null = null;
      await store.db.transaction(async (tx) => {
        const crow = await lockSessionRow(tx, store.t.sessions, callerSid);
        if (
          !crow ||
          String(crow.execution_state) !== "running" ||
          (toolCtx.ownerEpoch != null && asInt(crow.owner_epoch) !== Math.trunc(toolCtx.ownerEpoch))
        ) {
          throw new SessionLeaseLost(callerSid);
        }
        if (String(crow.lifecycle) !== "open") {
          throw new RuntimeRequestError("session_closed");
        }
        if (crow.result_route_json != null) {
          try {
            const route = JSON.parse(String(crow.result_route_json)) as Record<string, unknown>;
            const prevSeq = route.last_outbound_msg_seq;
            const prevId = route.last_outbound_msg_id;
            const effSeq = Math.max(toolCtx.assistantSeq ?? 0, asInt(crow.next_seq, 1) - 1, 1);
            const prevNum = typeof prevSeq === "number" && Number.isInteger(prevSeq) ? prevSeq : 0;
            route.last_outbound_msg_seq = Math.max(prevNum, effSeq);
            route.last_outbound_msg_id = messageId;
            await tx.execute(
              `UPDATE ${store.t.sessions} SET result_route_json=?,updated_at=${now} WHERE session_id=?`,
              [canonicalJson(route), callerSid],
            );
            stamped = { messageId, prevSeq, prevId };
          } catch {
            // ignore malformed route
          }
        }
      });

      let receipt: Awaited<ReturnType<typeof this.runtime.client.send>>;
      try {
        receipt = await this.runtime.client.send(parentTarget, envelope, {
          messageId,
          actor: hostActor,
          kind: "system_notice",
          priority,
          wake: true,
        });
      } catch (err) {
        if (err instanceof RuntimeRequestError && stamped !== null) {
          const comp = stamped as { messageId: string; prevSeq: unknown; prevId: unknown };
          await store.db.transaction(async (tx) => {
            const crow = await lockSessionRow(tx, store.t.sessions, callerSid);
            if (
              !crow ||
              String(crow.execution_state) !== "running" ||
              (toolCtx.ownerEpoch != null && asInt(crow.owner_epoch) !== Math.trunc(toolCtx.ownerEpoch)) ||
              crow.result_route_json == null
            ) {
              return;
            }
            try {
              const route = JSON.parse(String(crow.result_route_json)) as Record<string, unknown>;
              if (route.last_outbound_msg_id !== comp.messageId) return;
              if (comp.prevSeq === undefined) {
                delete route.last_outbound_msg_seq;
                delete route.last_outbound_msg_id;
              } else {
                route.last_outbound_msg_seq = comp.prevSeq;
                if (comp.prevId === undefined) delete route.last_outbound_msg_id;
                else route.last_outbound_msg_id = comp.prevId;
              }
              await tx.execute(
                `UPDATE ${store.t.sessions} SET result_route_json=?,updated_at=${now} WHERE session_id=?`,
                [canonicalJson(route), callerSid],
              );
            } catch {
              // ignore malformed route
            }
          });
        }
        throw err;
      }

      toolCtx.messagedTargets?.add(callerParentSid);
      await this.fireHook<SubagentSignaledCtx>(
        HookPoint.SUBAGENT_SIGNALED,
        {
          directive: HookDirective.CONTINUE,
          sessionId: callerSid,
          roundIndex: 0,
          values: {},
          action: steer ? "steer" : "send",
          fromSessionId: callerSid,
          toSessionId: callerParentSid,
          targetName: "parent",
          mode: "bg",
        },
        toolCtx,
      );
      return {
        status: "sent_to_parent",
        to: "parent",
        target_session_id: callerParentSid,
        message_id: receipt.message_id,
        delivery: steer ? "steer" : "follow_up",
      };
    }

    // Parent -> direct child
    const targetRow = await this.resolveDirectChild(callerSid, rawTo, { allowClosed: true });
    const targetSid = String(targetRow.session_id);
    const targetName = extractNameFromRow(targetRow);
    const targetRole = extractRoleFromRow(targetRow);
    const targetRef = createTargetRef(store.storeId, targetSid);
    const parentTarget = createTargetRef(store.storeId, callerSid);
    const actor = createTrustedActor(
      String(callerRow.tenant_id),
      String(callerRow.principal_id),
      callerSid,
    );

    const background = req.background === true;
    const mode: "sync" | "bg" = background ? "bg" : "sync";
    const timeoutS = clampTimeoutS(req.timeoutS, this.defaultSyncTimeoutS);

    const messageId = `ma_${sha256Canonical([
      callerSid,
      toolCtx.assistantSeq ?? 0,
      toolCtx.toolCallId ?? "",
      targetSid,
    ]).slice(0, 24)}`;
    const envelope = `[SYSTEM · AGENT_MESSAGE · from=${callerSid}]\n${msg}`;

    let existingRoutesToCaller = false;
    if (typeof targetRow.result_route_json === "string" && targetRow.result_route_json) {
      try {
        const parsedRoute = JSON.parse(targetRow.result_route_json) as { target?: { session_id?: string } };
        existingRoutesToCaller = parsedRoute.target?.session_id === callerSid;
      } catch {
        existingRoutesToCaller = false;
      }
    }
    const replyRoute = existingRoutesToCaller
      ? undefined
      : {
          target: parentTarget,
          result_kind: "agent_result" as const,
        };

    const parentOwnerEpoch = toolCtx.ownerEpoch ?? asInt(callerRow.owner_epoch);
    const parentCancelSeq = toolCtx.cancelSeq ?? asInt(callerRow.cancel_seq);
    const syncWaitPatch = background
      ? null
      : {
          message_id: messageId,
          parent_owner_epoch: parentOwnerEpoch,
          parent_cancel_seq: parentCancelSeq,
        };

    const receipt = await this.runtime.client.send(targetRef, envelope, {
      messageId,
      actor,
      priority,
      wake: true,
      ...(replyRoute ? { replyRoute } : {}),
      syncWaitPatch,
    });

    this.markTouched(callerSid, toolCtx.sendIndex, targetSid);
    toolCtx.messagedTargets?.add(targetSid);

    // Non-root parent sending async -> mark has_async_waits on caller route
    if (background && callerParentSid !== null) {
      const now = nowSql(store.db.dialect);
      await store.db.transaction(async (tx) => {
        const crow = await lockSessionRow(tx, store.t.sessions, callerSid);
        if (
          !crow ||
          String(crow.execution_state) !== "running" ||
          (toolCtx.ownerEpoch != null && asInt(crow.owner_epoch) !== Math.trunc(toolCtx.ownerEpoch))
        ) {
          throw new SessionLeaseLost(callerSid);
        }
        if (typeof crow.result_route_json === "string" && crow.result_route_json) {
          try {
            const route = JSON.parse(crow.result_route_json) as Record<string, unknown>;
            if (!route.has_async_waits) {
              route.has_async_waits = true;
              await tx.execute(
                `UPDATE ${store.t.sessions} SET result_route_json=?,updated_at=${now} WHERE session_id=?`,
                [canonicalJson(route), callerSid],
              );
            }
          } catch {
            // ignore
          }
        }
      });
    }

    await this.fireHook<SubagentSignaledCtx>(
      HookPoint.SUBAGENT_SIGNALED,
      {
        directive: HookDirective.CONTINUE,
        sessionId: callerSid,
        roundIndex: 0,
        values: {},
        action: steer ? "steer" : "send",
        fromSessionId: callerSid,
        toSessionId: targetSid,
        targetName,
        mode,
      },
      toolCtx,
    );

    if (background) {
      return {
        status: "running",
        mode: "bg",
        session_id: targetSid,
        ...(targetName ? { name: targetName } : {}),
        ...(targetRole ? { role: targetRole } : {}),
        message_id: receipt.message_id,
        delivery: steer ? "steer" : "follow_up",
        state: receipt.state,
      };
    }

    const waitRef = receipt.input_ref ?? {
      store_id: store.storeId,
      session_id: targetSid,
      message_id: messageId,
    };
    return this.awaitSyncChildInput({
      parentSid: callerSid,
      parentTarget,
      actor,
      childTarget: targetRef,
      inputRef: waitRef,
      childName: targetName,
      childRole: targetRole,
      timeoutS,
      startedAt,
      toolCtx,
    });
  }

  // ═══════════════════════════════════════════════════════════════════════
  // 4. ps(req)
  // ═══════════════════════════════════════════════════════════════════════

  async ps(req: SubagentPsRequest = {}): Promise<Record<string, unknown>> {
    const { callerSid, store } = this.requireContext();
    const callerRow = await store.getSession(callerSid);
    if (!callerRow) throw new RuntimeRequestError("not_found", "caller session");

    const includeAll = req.all === true;
    const rows = req.tree
      ? await this.collectSubtreeRows(callerRow)
      : (
          await store.listChildren(callerSid, {
            limit: 200,
            lifecycle: includeAll ? "all" : "not_closed",
            order: includeAll ? "desc" : "asc",
          })
        ).filter(isPureAgentRow);

    const filtered = includeAll ? rows : rows.filter((r) => String(r.lifecycle) !== "closed");
    const nowMs = Date.now();

    const items = await Promise.all(
      filtered.map(async (r) => {
        const sid = String(r.session_id);
        const createdMs = asInt(r.created_at);
        const ageS = createdMs > 0 ? Math.max(0, Math.round((nowMs - createdMs) / 1000)) : 0;
        const lastMsg = await store.db.fetchone(
          `SELECT role, content FROM ${store.t.messages} WHERE session_id=? ORDER BY seq DESC LIMIT 1`,
          [sid],
        );
        const lastPreview = lastMsg ? truncateLine(lastMsg.content, 120) : "";
        const lc = String(r.lifecycle);
        const execState = String(r.execution_state);
        const state = lc === "open" ? execState : lc;
        return {
          session_id: sid,
          ...(extractNameFromRow(r) ? { name: extractNameFromRow(r) } : {}),
          ...(extractRoleFromRow(r) ? { role: extractRoleFromRow(r) } : {}),
          ...(req.tree && r.parent_session_id ? { parent_session_id: String(r.parent_session_id) } : {}),
          state,
          lifecycle: lc,
          rounds: asInt(r.send_index),
          age_s: ageS,
          depth: asInt(r.depth),
          pending: asInt(r.pending_count),
          last_preview: lastPreview,
        };
      }),
    );

    return {
      count: items.length,
      tree: Boolean(req.tree),
      all: includeAll,
      agents: items,
    };
  }

  // ═══════════════════════════════════════════════════════════════════════
  // 5. logs(req)
  // ═══════════════════════════════════════════════════════════════════════

  async logs(req: SubagentLogsRequest): Promise<Record<string, unknown>> {
    const { callerSid, store, toolCtx } = this.requireContext();
    const targetRow = await this.resolveSubtreeTarget(callerSid, req.target);
    const targetSid = String(targetRow.session_id);
    this.markTouched(callerSid, toolCtx.sendIndex, targetSid);

    const tail =
      typeof req.tail === "number" && Number.isFinite(req.tail) && req.tail > 0
        ? Math.min(50, Math.trunc(req.tail))
        : 10;

    const todo = await store.getRuntimeState(targetSid, "todo");
    const timers = await store.listTimers(targetSid, { statuses: ["armed", "firing"] });
    const directChildren = (
      await store.listChildren(targetSid, { limit: 50, lifecycle: "not_closed" })
    ).filter(isPureAgentRow);

    // Fetch last `tail` messages in chronological order
    const msgRows = await store.db.fetchall(
      `SELECT seq, role, name, content, send_index FROM ${store.t.messages} ` +
        "WHERE session_id=? ORDER BY seq DESC LIMIT ?",
      [targetSid, tail],
    );
    msgRows.reverse();

    return {
      session_id: targetSid,
      ...(extractNameFromRow(targetRow) ? { name: extractNameFromRow(targetRow) } : {}),
      ...(extractRoleFromRow(targetRow) ? { role: extractRoleFromRow(targetRow) } : {}),
      lifecycle: String(targetRow.lifecycle),
      execution_state: String(targetRow.execution_state),
      send_index: asInt(targetRow.send_index),
      depth: asInt(targetRow.depth),
      pending_count: asInt(targetRow.pending_count),
      todo: todo ?? null,
      active_timers: timers.map((t) => ({
        timer_id: t.timer_id,
        due_at: t.due_at,
        status: t.status,
        note: t.note,
      })),
      children: directChildren.map((c) => ({
        session_id: String(c.session_id),
        ...(extractNameFromRow(c) ? { name: extractNameFromRow(c) } : {}),
        ...(extractRoleFromRow(c) ? { role: extractRoleFromRow(c) } : {}),
        lifecycle: String(c.lifecycle),
        execution_state: String(c.execution_state),
        send_index: asInt(c.send_index),
      })),
      messages: msgRows.map((m) => ({
        seq: asInt(m.seq),
        role: String(m.role),
        ...(m.name != null ? { name: String(m.name) } : {}),
        send_index: asInt(m.send_index),
        content: truncateLine(m.content, 500),
      })),
    };
  }

  // ═══════════════════════════════════════════════════════════════════════
  // 6. wait(req)
  // ═══════════════════════════════════════════════════════════════════════

  async wait(req: SubagentWaitRequest): Promise<Record<string, unknown>> {
    const startedAt = Date.now();
    const { toolCtx, callerSid: parentSid, store } = this.requireContext();
    const parentRow = await store.getSession(parentSid);
    if (!parentRow) throw new RuntimeRequestError("not_found", "parent session");

    const mode: "all" | "any" = req.mode === "any" ? "any" : "all";
    const timeoutS = clampTimeoutS(req.timeoutS, this.defaultSyncTimeoutS);
    const parentTarget = createTargetRef(store.storeId, parentSid);
    const actor = createTrustedActor(
      String(parentRow.tenant_id),
      String(parentRow.principal_id),
      parentSid,
    );
    const parentOwnerEpoch = toolCtx.ownerEpoch ?? asInt(parentRow.owner_epoch);
    const parentCancelSeq = toolCtx.cancelSeq ?? asInt(parentRow.cancel_seq);

    // Resolve target list ("all", comma-separated string, or array)
    const rawList = Array.isArray(req.targets)
      ? req.targets.flatMap((t) => String(t).split(",")).map((s) => s.trim()).filter(Boolean)
      : String(req.targets ?? "")
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean);
    if (rawList.length === 0) {
      throw new RuntimeRequestError("invalid_options", "wait requires at least one target or 'all'");
    }

    let targetRows: Row[];
    if (rawList.length === 1 && rawList[0]!.toLowerCase() === "all") {
      const activeRows = await store.db.fetchall(
        `SELECT c.session_id,c.parent_session_id,c.root_session_id,c.depth,c.session_kind,c.lifecycle,` +
          "c.execution_state,c.send_index,c.pending_count,c.wake_pending_count,c.cancel_propagation," +
          `c.descriptor_json,c.result_route_json,c.created_at,c.updated_at FROM ${store.t.sessions} c ` +
          "WHERE c.parent_session_id=? AND c.lifecycle='open' AND (" +
          "c.execution_state IN ('queued','running') OR c.wake_pending_count > 0 OR EXISTS (" +
          `SELECT 1 FROM ${store.t.follow_up_queue} q WHERE q.session_id=c.session_id ` +
          "AND q.status='waiting_continuation' AND q.terminal_status IS NULL" +
          ")) ORDER BY c.created_at ASC, c.session_id ASC LIMIT 200",
        [parentSid],
      );
      targetRows = activeRows.filter(isPureAgentRow);
      if (targetRows.length === 0) {
        return {
          mode,
          status: "no_active_children",
          completed: [],
          still_running: [],
        };
      }
    } else {
      const dedup = new Map<string, Row>();
      for (const t of rawList) {
        const row = await this.resolveDirectChild(parentSid, t, { allowClosed: true });
        dedup.set(String(row.session_id), row);
      }
      targetRows = [...dedup.values()];
    }

    interface AttachedEntry {
      sid: string;
      target: TargetRef;
      inputRef: InputRef;
      name: string | null;
      role: string | null;
    }

    const attached: AttachedEntry[] = [];
    const alreadyCompleted: Record<string, unknown>[] = [];

    const rollbackAttached = async (excludeSids?: ReadonlySet<string>): Promise<void> => {
      for (const item of attached) {
        if (excludeSids?.has(item.sid)) continue;
        try {
          await this.runtime.port.promoteSyncWaitToAsync(item.target, {
            actor,
            expectedMessageId: item.inputRef.message_id,
            parentTarget,
          });
        } catch {
          // Best-effort rollback to prevent orphan sync_wait on partial failure
        }
      }
    };

    try {
      for (const row of targetRows) {
        const sid = String(row.session_id);
        const name = extractNameFromRow(row);
        const role = extractRoleFromRow(row);
        const childTarget = createTargetRef(store.storeId, sid);
        this.markTouched(parentSid, toolCtx.sendIndex, sid);

        const att = await this.runtime.port.attachSyncWait(childTarget, {
          actor,
          parentTarget,
          parentOwnerEpoch,
          parentCancelSeq,
        });

        if (att.alreadySettled) {
          alreadyCompleted.push({
            ...(att.latestResult
              ? formatSettledPayload(att.latestResult, { name, role })
              : {
                  status: att.lifecycle === "closed" ? "closed" : att.state,
                  session_id: sid,
                  ...(name ? { name } : {}),
                  ...(role ? { role } : {}),
                  send_index: att.sendIndex,
                }),
            already_settled: true,
            ...(att.parentHasUnconsumedResult
              ? {
                  note: "An async agent_result for this round is already queued in parent inbox.",
                }
              : {}),
          });
          if (mode === "any") {
            break;
          }
        } else if (att.inputRef) {
          attached.push({ sid, target: childTarget, inputRef: att.inputRef, name, role });
        }
      }
    } catch (err) {
      // Invariant 4: NEVER call promoteSyncWaitToAsync on parent abort or lease loss
      if (!toolCtx.signal?.aborted && !(err instanceof SessionLeaseLost)) {
        await rollbackAttached();
      }
      throw err;
    }

    // If mode="any" already found an immediately settled target, demote any previously attached entries!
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
          alsoCompleted.push(formatSettledPayload(promo.settledResult, { name: item.name, role: item.role }));
          await this.fireHook<SubagentSettledCtx>(
            HookPoint.SUBAGENT_SETTLED,
            {
              directive: HookDirective.CONTINUE,
              sessionId: parentSid,
              roundIndex: 0,
              values: {},
              parentSessionId: parentSid,
              childSessionId: item.sid,
              name: item.name,
              role: item.role,
              status: promo.settledResult.status,
              degradedToBg: false,
              durationMs,
              rounds: promo.settledResult.rounds,
              errorCode: promo.settledResult.error_code,
            },
            toolCtx,
          );
        } else {
          stillRunning.push({
            session_id: item.sid,
            ...(item.name ? { name: item.name } : {}),
            ...(item.role ? { role: item.role } : {}),
            state: promo.state,
            send_index: promo.sendIndex,
          });
          await this.fireHook<SubagentSettledCtx>(
            HookPoint.SUBAGENT_SETTLED,
            {
              directive: HookDirective.CONTINUE,
              sessionId: parentSid,
              roundIndex: 0,
              values: {},
              parentSessionId: parentSid,
              childSessionId: item.sid,
              name: item.name,
              role: item.role,
              status: "running_in_background",
              degradedToBg: true,
              durationMs,
              rounds: promo.sendIndex,
              errorCode: null,
            },
            toolCtx,
          );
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
    const settledMap = new Map<string, Result>();

    if (mode === "all") {
      const localAbort = new AbortController();
      const onParentAbort = (): void => {
        localAbort.abort(toolCtx.signal?.reason);
      };
      if (toolCtx.signal) {
        if (toolCtx.signal.aborted) onParentAbort();
        else toolCtx.signal.addEventListener("abort", onParentAbort, { once: true });
      }
      try {
        await this.runtime.worker.withSuspendedSlot(parentSid, async () => {
          const waiters = attached.map(async (item) => {
            try {
              const res = await this.runtime.client.wait(item.inputRef, {
                actor,
                deadlineMs,
                signal: localAbort.signal,
              });
              settledMap.set(item.sid, res);
            } catch (err) {
              if (toolCtx.signal?.aborted || err instanceof SessionLeaseLost) {
                localAbort.abort(err);
                throw err;
              }
              if (err instanceof WaitTimeout) {
                return;
              }
              if (localAbort.signal.aborted) {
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

      const completed = [...alreadyCompleted];
      const stillRunning: Record<string, unknown>[] = [];
      const durationMs = Math.max(0, Date.now() - startedAt);
      for (const item of attached) {
        const directRes = settledMap.get(item.sid);
        if (directRes) {
          completed.push(formatSettledPayload(directRes, { name: item.name, role: item.role, durationMs }));
          await this.fireHook<SubagentSettledCtx>(
            HookPoint.SUBAGENT_SETTLED,
            {
              directive: HookDirective.CONTINUE,
              sessionId: parentSid,
              roundIndex: 0,
              values: {},
              parentSessionId: parentSid,
              childSessionId: item.sid,
              name: item.name,
              role: item.role,
              status: directRes.status,
              degradedToBg: false,
              durationMs,
              rounds: directRes.rounds,
              errorCode: directRes.error_code,
            },
            toolCtx,
          );
          continue;
        }
        const promo = await this.runtime.port.promoteSyncWaitToAsync(item.target, {
          actor,
          expectedMessageId: item.inputRef.message_id,
          parentTarget,
        });
        if (!promo.promoted && promo.settledResult) {
          completed.push(
            formatSettledPayload(promo.settledResult, { name: item.name, role: item.role, durationMs }),
          );
          await this.fireHook<SubagentSettledCtx>(
            HookPoint.SUBAGENT_SETTLED,
            {
              directive: HookDirective.CONTINUE,
              sessionId: parentSid,
              roundIndex: 0,
              values: {},
              parentSessionId: parentSid,
              childSessionId: item.sid,
              name: item.name,
              role: item.role,
              status: promo.settledResult.status,
              degradedToBg: false,
              durationMs,
              rounds: promo.settledResult.rounds,
              errorCode: promo.settledResult.error_code,
            },
            toolCtx,
          );
        } else {
          stillRunning.push({
            session_id: item.sid,
            ...(item.name ? { name: item.name } : {}),
            ...(item.role ? { role: item.role } : {}),
            state: promo.state,
            send_index: promo.sendIndex,
          });
          await this.fireHook<SubagentSettledCtx>(
            HookPoint.SUBAGENT_SETTLED,
            {
              directive: HookDirective.CONTINUE,
              sessionId: parentSid,
              roundIndex: 0,
              values: {},
              parentSessionId: parentSid,
              childSessionId: item.sid,
              name: item.name,
              role: item.role,
              status: "running_in_background",
              degradedToBg: true,
              durationMs,
              rounds: promo.sendIndex,
              errorCode: null,
            },
            toolCtx,
          );
        }
      }
      return {
        mode,
        completed,
        still_running: stillRunning,
        duration_ms: durationMs,
      };
    }

    // mode === "any": race all attached targets, then promote ALL others (collecting Branch-A races in also_completed!)
    const localAbort = new AbortController();
    const onParentAbort = (): void => {
      localAbort.abort(toolCtx.signal?.reason);
    };
    if (toolCtx.signal) {
      if (toolCtx.signal.aborted) {
        onParentAbort();
      } else {
        toolCtx.signal.addEventListener("abort", onParentAbort, { once: true });
      }
    }

    let winner: { item: AttachedEntry; res: Result } | null = null;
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
              if (err instanceof WaitTimeout) {
                return { kind: "timeout" as const, item };
              }
              if (localAbort.signal.aborted) {
                return { kind: "aborted_loser" as const, item };
              }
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
          // Let sibling wait promises unwind cleanly
          await Promise.allSettled(racers);
        }
      });
    } catch (err) {
      if (!toolCtx.signal?.aborted && !(err instanceof SessionLeaseLost)) {
        const won = winner as { item: AttachedEntry; res: Result } | null;
        await rollbackAttached(won ? new Set([won.item.sid]) : undefined);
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

    const win = winner as { item: AttachedEntry; res: Result } | null;
    if (win) {
      completed.push(formatSettledPayload(win.res, { name: win.item.name, role: win.item.role, durationMs }));
      await this.fireHook<SubagentSettledCtx>(
        HookPoint.SUBAGENT_SETTLED,
        {
          directive: HookDirective.CONTINUE,
          sessionId: parentSid,
          roundIndex: 0,
          values: {},
          parentSessionId: parentSid,
          childSessionId: win.item.sid,
          name: win.item.name,
          role: win.item.role,
          status: win.res.status,
          degradedToBg: false,
          durationMs,
          rounds: win.res.rounds,
          errorCode: win.res.error_code,
        },
        toolCtx,
      );
    }

    // Demote every non-winner target: Branch A MUST go to `also_completed` (zero result loss!)
    for (const item of attached) {
      if (win && item.sid === win.item.sid) continue;
      const promo = await this.runtime.port.promoteSyncWaitToAsync(item.target, {
        actor,
        expectedMessageId: item.inputRef.message_id,
        parentTarget,
      });
      if (!promo.promoted && promo.settledResult) {
        alsoCompleted.push(
          formatSettledPayload(promo.settledResult, { name: item.name, role: item.role, durationMs }),
        );
        await this.fireHook<SubagentSettledCtx>(
          HookPoint.SUBAGENT_SETTLED,
          {
            directive: HookDirective.CONTINUE,
            sessionId: parentSid,
            roundIndex: 0,
            values: {},
            parentSessionId: parentSid,
            childSessionId: item.sid,
            name: item.name,
            role: item.role,
            status: promo.settledResult.status,
            degradedToBg: false,
            durationMs,
            rounds: promo.settledResult.rounds,
            errorCode: promo.settledResult.error_code,
          },
          toolCtx,
        );
      } else {
        stillRunning.push({
          session_id: item.sid,
          ...(item.name ? { name: item.name } : {}),
          ...(item.role ? { role: item.role } : {}),
          state: promo.state,
          send_index: promo.sendIndex,
        });
        await this.fireHook<SubagentSettledCtx>(
          HookPoint.SUBAGENT_SETTLED,
          {
            directive: HookDirective.CONTINUE,
            sessionId: parentSid,
            roundIndex: 0,
            values: {},
            parentSessionId: parentSid,
            childSessionId: item.sid,
            name: item.name,
            role: item.role,
            status: "running_in_background",
            degradedToBg: true,
            durationMs,
            rounds: promo.sendIndex,
            errorCode: null,
          },
          toolCtx,
        );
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
  // 7. kill(req)
  // ═══════════════════════════════════════════════════════════════════════

  async kill(req: SubagentKillRequest): Promise<Record<string, unknown>> {
    const { toolCtx, callerSid: parentSid, store } = this.requireContext();
    const parentRow = await store.getSession(parentSid);
    if (!parentRow) throw new RuntimeRequestError("not_found", "parent session");

    const rawTarget = String(req.target ?? "").trim();
    if (!rawTarget) throw new RuntimeRequestError("invalid_options", "kill requires target or 'all'");

    const actor = createTrustedActor(
      String(parentRow.tenant_id),
      String(parentRow.principal_id),
      parentSid,
    );

    let targets: Row[];
    if (rawTarget.toLowerCase() === "all") {
      targets = (
        await store.listChildren(parentSid, { limit: 200, lifecycle: "not_closed" })
      ).filter(isPureAgentRow);
    } else {
      targets = [await this.resolveDirectChild(parentSid, rawTarget, { allowClosed: true })];
    }

    const killed: Record<string, unknown>[] = [];
    for (const rootTargetRow of targets) {
      const targetSid = String(rootTargetRow.session_id);
      const targetName = extractNameFromRow(rootTargetRow);
      const targetRef = createTargetRef(store.storeId, targetSid);

      // 1. Collect full subtree (including non-agent linked background/workflow descendants) BEFORE cancelling.
      const descendants = await this.collectSubtreeRows(rootTargetRow, { pureAgentOnly: false });
      const bottomUp = [...descendants, rootTargetRow].sort(
        (a, b) => asInt(b.depth) - asInt(a.depth),
      );

      // 2. Cascade cancel entire subtree (linked + independent)
      await this.runtime.client.cancel(targetRef, {
        actor,
        scope: "subtree",
        onlyLinked: false,
        reason: "killed by parent",
      });

      // 3. Bottom-up close via setLifecycle("closed", { inflight: "abort" }) aligned with Python
      //    so slow-exiting workers (>375ms) never stay stranded in lifecycle='open'.
      const closedIds: string[] = [];
      const pendingCloseIds: string[] = [];
      for (const nodeRow of bottomUp) {
        const nodeSid = String(nodeRow.session_id);
        const nodeRef = createTargetRef(store.storeId, nodeSid);
        let closed = false;
        const fresh = await store.getSession(nodeSid);
        if (!fresh || String(fresh.lifecycle) === "closed") {
          closed = true;
        } else {
          try {
            await this.runtime.client.setLifecycle(nodeRef, "closed", {
              actor,
              inflight: "abort",
              reason: "killed by parent",
            });
            closed = true;
          } catch {
            // Fallback retry via close() if a transient race occurred
            for (let attempt = 0; attempt < 5; attempt++) {
              const check = await store.getSession(nodeSid);
              if (!check || String(check.lifecycle) === "closed") {
                closed = true;
                break;
              }
              try {
                await this.runtime.client.close(nodeRef, { actor });
                closed = true;
                break;
              } catch (err) {
                if (err instanceof SessionBusy) {
                  await new Promise((r) => setTimeout(r, 25));
                  continue;
                }
                break;
              }
            }
          }
        }
        if (closed) closedIds.push(nodeSid);
        else pendingCloseIds.push(nodeSid);
      }

      await this.fireHook<SubagentSignaledCtx>(
        HookPoint.SUBAGENT_SIGNALED,
        {
          directive: HookDirective.CONTINUE,
          sessionId: parentSid,
          roundIndex: 0,
          values: {},
          action: "kill",
          fromSessionId: parentSid,
          toSessionId: targetSid,
          targetName,
          mode: null,
        },
        toolCtx,
      );

      killed.push({
        session_id: targetSid,
        ...(targetName ? { name: targetName } : {}),
        status: pendingCloseIds.length === 0 ? "closed" : "cancel_requested",
        closed_session_ids: closedIds,
        ...(pendingCloseIds.length > 0 ? { pending_close_session_ids: pendingCloseIds } : {}),
      });
    }

    return {
      killed_count: killed.length,
      killed,
    };
  }
}

export function createSubagentManager(options: SubagentManagerOptions): SubagentManager {
  return new SubagentManager(options);
}
