import { type RuntimeDescriptor, validateRuntimeDescriptor } from "../canonical/descriptors.js";
import {
  CapacityError,
  RuntimeRequestError,
  SessionBusy,
  SessionLeaseLost,
  StoreError,
} from "../canonical/errors.js";
import {
  childCreationIdentityHash,
  childSessionId,
  childStartMessageId,
  descriptorHash,
  requestHash,
  resultMessageId,
} from "../canonical/hashes.js";
import {
  type CancelPropagation,
  createInputRef,
  createTargetRef,
  type ExecutionState,
  type InputRef,
  type MessageRef,
  PROTOCOL_VERSION,
  type Priority,
  PUBLIC_INPUT_KINDS,
  RESERVED_INPUT_PREFIXES,
  type ResultKind,
  type TargetRef,
  type TerminalStatus,
  type TrustedActor,
  VALID_INPUT_KINDS,
  VALID_RESULT_KINDS,
} from "../canonical/identifiers.js";
import { canonicalJson } from "../canonical/json.js";
import { stringifyMessagesForSummary } from "../core/fold.js";
import { formatArchivedInterruptedTool, formatArchivedToolStep } from "../core/history_sanitize.js";
import { cpSlice, ProjectedRepresentation, sanitizeLoneSurrogates } from "../core/projection.js";
import {
  type ActiveSubscriptionSummary,
  checkSubscriptionQuotas,
  type EventSubscriptionRecord,
  enforceSubscriptionQuotasSilently,
  matchesSubscriptionIdentity,
  mergeInheritedSubscriptions,
  parsePersistedSubscriptions,
  summarizeActiveSubscriptions,
} from "../runtime/event_subscriptions.js";
import {
  asInt,
  asNullableInt,
  type Database,
  isDeadlockError,
  isDuplicateKeyError,
  lockSessionRow,
  nowSql,
  pInt,
  pText,
  type Row,
  type SqlExecutor,
  type Transaction,
} from "./db.js";
import {
  estimateTextTokens,
  invalidFoldStats,
  parseFoldStats,
  resolveSendProjections,
  updateFoldStats,
} from "./projection_fold.js";
import { type SessionStore, stripNulDeep, stripNulString } from "./session_store.js";

export const SOFT_PENDING_LIMIT = 100;
export const HARD_PENDING_LIMIT = 1024;
export const DEFAULT_MAX_PENDING_BYTES = 1_048_576;

export const NOTICE_UNCLOSED_AUTO_CLOSED =
  "Child finished turn with an unclosed message_agent; session auto-closed with 1 rewake " +
  "remaining (call message_agent to wake and continue once, or ignore if no reply is needed).";

export const NOTICE_UNCLOSED_OPEN =
  "Child finished turn with an unclosed message_agent; session remains open " +
  "(call message_agent to reply and continue, or ignore if no reply is needed).";

export const NOTICE_UNCLOSED_DEFERRED =
  "Child finished turn with an unclosed message_agent; auto-close is currently deferred so " +
  "session remains open (call message_agent to reply and continue, or ignore if no reply is needed).";

const REWAKE_TRACKING_KEYS = [
  "last_outbound_msg_seq",
  "last_outbound_msg_id",
  "last_inbound_parent_msg_seq",
] as const;

const REWAKE_ALL_KEYS = [...REWAKE_TRACKING_KEYS, "rewake_quota"] as const;

function isParentAgentMessage(kind: string, itemId: string): boolean {
  return kind === "user" && (itemId.startsWith("ma_") || itemId.startsWith("msg_"));
}

function parseRewakeQuota(route: Record<string, unknown> | null | undefined): number {
  if (!route) return 0;
  const rq = route.rewake_quota;
  return typeof rq === "number" && Number.isInteger(rq) && rq > 0 ? rq : 0;
}

function hasRewakeOrTrackingKeys(route: Record<string, unknown> | null | undefined): boolean {
  if (!route) return false;
  for (const k of REWAKE_ALL_KEYS) {
    if (Object.hasOwn(route, k)) return true;
  }
  return false;
}

function stripRewakeRouteKeys(route: Record<string, unknown>, includeQuota: boolean): boolean {
  let dirty = false;
  const keys = includeQuota ? REWAKE_ALL_KEYS : REWAKE_TRACKING_KEYS;
  for (const k of keys) {
    if (Object.hasOwn(route, k)) {
      delete route[k];
      dirty = true;
    }
  }
  return dirty;
}

function stripRewakeRouteJson(
  rawRoute: unknown,
  includeQuota: boolean,
): { changed: boolean; nextJson: string | null } {
  const parsed = tryParseOptionalJson<Record<string, unknown>>(rawRoute);
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    return { changed: false, nextJson: null };
  }
  if (!stripRewakeRouteKeys(parsed, includeQuota)) {
    return { changed: false, nextJson: null };
  }
  return { changed: true, nextJson: canonicalJson(parsed) };
}

export interface SyncWaitRoute {
  message_id: string;
  parent_owner_epoch: number;
  parent_cancel_seq: number;
}

export interface AttachSyncWaitResult {
  alreadySettled: boolean;
  inputRef: InputRef | null;
  latestResult: Result | null;
  parentHasUnconsumedResult: boolean;
  state: string;
  lifecycle: string;
  sendIndex: number;
}

export interface PromoteSyncWaitResult {
  promoted: boolean;
  settledResult: Result | null;
  state: string;
  sendIndex: number;
}

function parseSyncWaitRoute(raw: unknown): SyncWaitRoute | null {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  const obj = raw as Record<string, unknown>;
  if (typeof obj.message_id !== "string" || !obj.message_id.trim()) return null;
  if (typeof obj.parent_owner_epoch !== "number" || !Number.isInteger(obj.parent_owner_epoch)) return null;
  if (typeof obj.parent_cancel_seq !== "number" || !Number.isInteger(obj.parent_cancel_seq)) return null;
  return {
    message_id: obj.message_id,
    parent_owner_epoch: obj.parent_owner_epoch,
    parent_cancel_seq: obj.parent_cancel_seq,
  };
}

export interface Receipt {
  input_ref: InputRef | null;
  target: TargetRef;
  message_id: string | null;
  newly_accepted: boolean;
  state: string;
  send_index: number | null;
  notification: string;
  reason?: string | null;
  cancelled_running_session_ids?: string[];
  voided_workflow_driver_ids?: string[];
}

export interface Result {
  input_ref: InputRef;
  target: TargetRef;
  status: TerminalStatus;
  send_index: number | null;
  result_seq: number | null;
  final_text: string;
  usage: Record<string, unknown>;
  structured_output: unknown;
  error: string | null;
  error_code: string | null;
  result_delivery_error: string | null;
  cancel_by: string | null;
  rounds: number;
}

export interface ClaimedBatch {
  target: TargetRef;
  sendIndex: number;
  messageSeq: number;
  inputRefs: readonly InputRef[];
  ownerEpoch: number;
  ownerNodeId: string;
  ownerBootId: string;
  descriptor: RuntimeDescriptor;
  tenantId: string;
  principalId: string;
  parentSessionId: string | null;
  rootSessionId: string;
  depth: number;
  startInputMessageId: string | null;
  resultRoute: Record<string, unknown> | null;
  foldStatsJson: string | null;
  inboxVersion?: number;
  cancelSeq: number;
  isReclaimed: boolean;
  mergedUserText: string;
  /** Structured per-item metadata for claimed follow_up_queue rows (0 extra SQL; avoids merged-text ambiguity). */
  claimedInputs?: readonly { ref: InputRef; kind: string; contentJson: string }[];
  /** Structured multimodal content blocks when inbox body was explicitly supplied as a trusted block array. */
  mergedUserContent?: Record<string, unknown>[];
  /** Design 291: message seq of the latest parent->child message_agent absorbed in this batch. */
  absorbedParentMsgSeq?: number | null;
  reclaimedNextSeq?: number;
  reclaimedHasAssistant?: boolean;
  reclaimedWasCancelled?: boolean;
  reclaimedCancelBy?: string | null;
  reclaimedCancelReason?: string | null;
}

export interface FinalBatch {
  executionState: ExecutionState;
  effectiveStatus: TerminalStatus;
  awaitingContinuation: boolean;
  resultRef: InputRef | null;
  resultSeq: number | null;
  sendIndex: number;
  autoClosed?: boolean;
  unclosedMessageAgent?: boolean;
  rewakeRemaining?: number | "unlimited" | null;
  eventSubscriptions?: readonly Record<string, unknown>[];
}

export interface PendingProjection {
  rows: readonly {
    kind: string;
    content: unknown;
    renderedText: string | null;
    tokenEstimate?: number | null;
  }[];
  sourceSeqLo: number | null;
  sourceSeqHi: number | null;
  projectorVersion: number;
  foldStatsJson?: string | null;
}

export type RepairMode = "heal_broken" | "fold_tools_to_text" | "compact";

export interface SetLifecycleOptions {
  actor: TrustedActor;
  inflight?: "abort" | "drain";
  subtree?: "none" | "linked" | "all";
  reason?: string | null;
}

export interface SetLifecycleResult {
  target: TargetRef;
  lifecycle: "open" | "suspended" | "closed";
  execution_state: ExecutionState;
  need_wake: boolean;
  stopped_running_session_ids: string[];
  updated_descendant_ids: string[];
  voided_pending_inputs: number;
}

export interface RepairResult {
  target: TargetRef;
  mode: RepairMode;
  repairedMessages: number;
  repairedProjections: number;
  sendIndex: number;
  nextSeq: number;
  summary: string | null;
}

function isTrustedMultimodalBlock(block: unknown): block is Record<string, unknown> {
  if (block === null || typeof block !== "object" || Array.isArray(block)) return false;
  const b = block as Record<string, unknown>;
  switch (b.type) {
    case "text":
      return typeof b.text === "string";
    case "image_url":
      return (
        typeof b.image_url === "string" ||
        (b.image_url !== null &&
          typeof b.image_url === "object" &&
          !Array.isArray(b.image_url) &&
          typeof (b.image_url as Record<string, unknown>).url === "string")
      );
    case "image":
      return (
        (b.source !== null && typeof b.source === "object" && !Array.isArray(b.source)) ||
        typeof b.url === "string" ||
        typeof b.image_url === "string"
      );
    case "input_image":
      return typeof b.image_url === "string" || typeof b.url === "string" || typeof b.file_id === "string";
    case "attachment":
      return b.attachment !== null && typeof b.attachment === "object" && !Array.isArray(b.attachment);
    default:
      return false;
  }
}

function isTrustedMultimodalArray(value: unknown): value is Record<string, unknown>[] {
  return Array.isArray(value) && value.length > 0 && value.every(isTrustedMultimodalBlock);
}

function mergeInboxContent(rows: readonly Row[]): {
  mergedUserText: string;
  mergedUserContent?: Record<string, unknown>[];
  isMultimodal: boolean;
} {
  const parts: string[] = [];
  const segments: (string | Record<string, unknown>[])[] = [];
  let hasStructuredBlocks = false;

  for (const r of rows) {
    const raw = String(r.content_json ?? "");
    try {
      const parsed: unknown = JSON.parse(raw);
      if (typeof parsed === "string") {
        parts.push(parsed);
        segments.push(parsed);
      } else if (isTrustedMultimodalArray(parsed)) {
        hasStructuredBlocks = true;
        parts.push(raw);
        segments.push(parsed);
      } else {
        parts.push(raw);
        segments.push(raw);
      }
    } catch {
      parts.push(raw);
      segments.push(raw);
    }
  }

  if (!hasStructuredBlocks) {
    return { mergedUserText: parts.join("\n"), isMultimodal: false };
  }

  const mergedBlocks: Record<string, unknown>[] = [];
  const textBuf: string[] = [];
  const flushText = (): void => {
    if (textBuf.length > 0) {
      const joined = textBuf.join("\n");
      if (joined.length > 0) {
        mergedBlocks.push({ type: "text", text: joined });
      }
      textBuf.length = 0;
    }
  };
  for (const seg of segments) {
    if (typeof seg === "string") {
      textBuf.push(seg);
    } else {
      flushText();
      mergedBlocks.push(...seg);
    }
  }
  flushText();

  return {
    mergedUserText: JSON.stringify(mergedBlocks),
    mergedUserContent: mergedBlocks,
    isMultimodal: true,
  };
}

function parseOptionalJson<T = Record<string, unknown>>(raw: unknown): T | null {
  if (raw === null || raw === undefined || raw === "") return null;
  return JSON.parse(String(raw)) as T;
}

function tryParseOptionalJson<T = Record<string, unknown>>(raw: unknown): T | null {
  if (raw === null || raw === undefined || raw === "") return null;
  try {
    return JSON.parse(String(raw)) as T;
  } catch {
    return null;
  }
}

function parseIntConfig(cfg: Record<string, unknown>, key: string): number | null {
  const v = cfg[key];
  if (v === undefined || v === null) return null;
  if (typeof v !== "number" || !Number.isInteger(v)) {
    throw new RuntimeRequestError("invalid_options", `invalid ${key}`);
  }
  return v;
}

export class RuntimeInputStore {
  readonly store: SessionStore;
  readonly db: Database;
  readonly softPendingLimit: number;
  readonly hardPendingLimit: number;
  readonly inboxByteLimit: number;

  constructor(
    store: SessionStore,
    options: {
      softPendingLimit?: number;
      hardPendingLimit?: number;
      inboxByteLimit?: number;
    } = {},
  ) {
    this.store = store;
    this.db = store.db;
    this.softPendingLimit = options.softPendingLimit ?? SOFT_PENDING_LIMIT;
    this.hardPendingLimit = options.hardPendingLimit ?? HARD_PENDING_LIMIT;
    this.inboxByteLimit = options.inboxByteLimit ?? DEFAULT_MAX_PENDING_BYTES;
  }

  private get s(): string {
    return this.store.t.sessions;
  }

  private get q(): string {
    return this.store.t.follow_up_queue;
  }

  private get m(): string {
    return this.store.t.messages;
  }

  private get p(): string {
    return this.store.t.project_messages;
  }

  checkStore(ref: { store_id: string }): void {
    if (ref.store_id !== this.store.storeId) {
      throw new RuntimeRequestError("wrong_store");
    }
  }

  private async isAncestor(
    reader: SqlExecutor,
    parentSessionId: string | null,
    ancestorSessionId: string,
  ): Promise<boolean> {
    let cur = parentSessionId;
    for (let hops = 0; hops < 64 && cur !== null; hops++) {
      if (cur === ancestorSessionId) return true;
      const row = await reader.fetchone(`SELECT parent_session_id FROM ${this.s} WHERE session_id=?`, [cur]);
      if (!row) return false;
      cur = row.parent_session_id == null ? null : String(row.parent_session_id);
    }
    return false;
  }

  private async authorizeRow(reader: SqlExecutor, row: Row, actor: TrustedActor): Promise<void> {
    if (String(row.tenant_id) !== actor.tenant_id || String(row.principal_id) !== actor.principal_id) {
      throw new RuntimeRequestError("forbidden");
    }
    if (actor.session_id !== null) {
      const sid = String(row.session_id);
      const pid = row.parent_session_id == null ? null : String(row.parent_session_id);
      if (actor.session_id !== sid && actor.session_id !== pid) {
        if (!(await this.isAncestor(reader, pid, actor.session_id))) {
          throw new RuntimeRequestError("forbidden");
        }
      }
    }
  }

  async authorizeSession(target: TargetRef, actor: TrustedActor): Promise<Row> {
    this.checkStore(target);
    const srow = await this.store.getSession(target.session_id);
    if (!srow) throw new RuntimeRequestError("not_found");
    await this.authorizeRow(this.db, srow, actor);
    return srow;
  }

  async createSession(
    descriptor: RuntimeDescriptor,
    options: {
      actor: TrustedActor;
      parent?: TargetRef | null;
      resultRoute?: Record<string, unknown> | null;
      cancelPropagation?: CancelPropagation;
      sessionId?: string | null;
      startInput?: InputRef | null;
    },
  ): Promise<TargetRef> {
    const cancelPropagation = options.cancelPropagation ?? "linked";
    if (cancelPropagation !== "linked" && cancelPropagation !== "independent") {
      throw new RuntimeRequestError("invalid_options", "cancel_propagation");
    }
    let parentId: string | null = null;
    if (options.parent) {
      this.checkStore(options.parent);
      parentId = options.parent.session_id;
    }
    const sid = await this.store.createSession(descriptor, {
      actor: options.actor,
      parentSessionId: parentId,
      createdBySessionId: options.actor.session_id,
      resultRoute: options.resultRoute ?? null,
      cancelPropagation,
      sessionId: options.sessionId ?? null,
      startInputMessageId: options.startInput?.message_id ?? null,
    });
    return createTargetRef(this.store.storeId, sid);
  }

  async configureSession(
    target: TargetRef,
    options: {
      actor: TrustedActor;
      descriptor?: RuntimeDescriptor | null;
      cancelPropagation?: CancelPropagation | null;
    },
  ): Promise<{ session_id: string; applied_immediately: boolean; staged: boolean }> {
    this.checkStore(target);
    if (
      options.cancelPropagation != null &&
      options.cancelPropagation !== "linked" &&
      options.cancelPropagation !== "independent"
    ) {
      throw new RuntimeRequestError("invalid_options", "cancel_propagation");
    }
    const now = nowSql(this.db.dialect);

    return this.db.transaction(async (tx) => {
      const row = await lockSessionRow(tx, this.s, target.session_id);
      if (!row) throw new RuntimeRequestError("not_found");
      await this.authorizeRow(tx, row, options.actor);
      const lc = String(row.lifecycle);
      if (lc !== "open" && lc !== "suspended") {
        throw new RuntimeRequestError("session_closed");
      }
      // Design 290 P0-1: preserve existing runtime event_subscriptions when incoming descriptor.config
      // does not explicitly include the 'event_subscriptions' key.
      let effectiveDesc = options.descriptor ?? null;
      if (effectiveDesc !== null) {
        const incCfg = (effectiveDesc.config ?? {}) as Record<string, unknown>;
        if (!Object.hasOwn(incCfg, "event_subscriptions")) {
          const curRaw =
            row.next_descriptor_json != null && String(row.next_descriptor_json).length > 0
              ? String(row.next_descriptor_json)
              : String(row.descriptor_json ?? "");
          if (curRaw) {
            try {
              const curObj = JSON.parse(curRaw) as { config?: Record<string, unknown> };
              const preserved = curObj.config?.event_subscriptions;
              if (Array.isArray(preserved) && preserved.length > 0) {
                effectiveDesc = validateRuntimeDescriptor({
                  ...effectiveDesc,
                  config: { ...incCfg, event_subscriptions: preserved },
                });
              }
            } catch {
              // ignore malformed existing descriptor
            }
          }
        }
      }
      const descJson = effectiveDesc ? canonicalJson(effectiveDesc) : null;
      const descHash = effectiveDesc ? descriptorHash(effectiveDesc) : null;

      const appliedImmediately = String(row.execution_state) !== "running";
      const sets: string[] = [`updated_at=${now}`];
      const params: (string | number | null)[] = [];
      if (descJson !== null && descHash !== null) {
        if (appliedImmediately) {
          sets.push(
            "descriptor_json=?",
            "descriptor_hash=?",
            "next_descriptor_json=NULL",
            "next_descriptor_hash=NULL",
          );
          params.push(descJson, descHash);
        } else {
          sets.push("next_descriptor_json=?", "next_descriptor_hash=?");
          params.push(descJson, descHash);
        }
      }
      if (options.cancelPropagation != null) {
        sets.push("cancel_propagation=?");
        params.push(options.cancelPropagation);
      }
      params.push(target.session_id);
      await tx.execute(`UPDATE ${this.s} SET ${sets.join(",")} WHERE session_id=?`, params);
      return {
        session_id: target.session_id,
        applied_immediately: appliedImmediately,
        staged: descJson !== null && !appliedImmediately,
      };
    });
  }

  async createChild(
    descriptor: RuntimeDescriptor,
    options: {
      parent: TargetRef;
      actor: TrustedActor;
      callRef: MessageRef;
      toolCallId: string;
      body: unknown;
      cancelPropagation?: CancelPropagation;
      resultKind?: ResultKind;
      extraSubscriptions?: readonly EventSubscriptionRecord[];
      defaultSubscriptions?: readonly EventSubscriptionRecord[];
      maxActiveChildren?: number | null;
      ownerEpoch?: number | null;
      syncWait?: {
        parent_owner_epoch: number;
        parent_cancel_seq: number;
        message_id?: string;
      } | null;
    },
  ): Promise<{
    target: TargetRef;
    startRef: InputRef;
    newlyCreated: boolean;
    effectiveDescriptor: RuntimeDescriptor;
    depth: number;
    parentDepth: number;
    executionState: ExecutionState;
  }> {
    this.checkStore(options.parent);
    if (options.actor.session_id !== options.parent.session_id) {
      throw new RuntimeRequestError("forbidden", "child creation requires the direct parent actor");
    }
    const cancelPropagation = options.cancelPropagation ?? "linked";
    if (cancelPropagation !== "linked" && cancelPropagation !== "independent") {
      throw new RuntimeRequestError("invalid_options", "cancel_propagation");
    }
    const resultKind = options.resultKind ?? "agent_result";
    if (!VALID_RESULT_KINDS.has(resultKind)) {
      throw new RuntimeRequestError("invalid_options", "result_kind");
    }

    const sid = childSessionId(
      options.parent.store_id,
      options.parent.session_id,
      options.callRef,
      options.toolCallId,
    );
    const startMid = childStartMessageId(options.parent.store_id, sid);
    const target = createTargetRef(options.parent.store_id, sid);
    const startRef = createInputRef(options.parent.store_id, sid, startMid);
    const identity = childCreationIdentityHash({
      storeId: options.parent.store_id,
      parentSessionId: options.parent.session_id,
      callRef: options.callRef,
      toolCallId: options.toolCallId,
      descriptor,
      startInput: startRef,
    });
    const content = canonicalJson(options.body);
    const meta = canonicalJson({ accepted_protocol: PROTOCOL_VERSION });
    const contentBytes = Buffer.byteLength(content, "utf8") + Buffer.byteLength(meta, "utf8");
    if (contentBytes > this.inboxByteLimit) {
      throw new CapacityError();
    }
    const reqHash = requestHash(target, options.body, "normal");
    const route: Record<string, unknown> = {
      target: options.parent,
      input_ref: startRef,
      result_kind: resultKind,
    };
    if (options.syncWait != null) {
      route.sync_wait = {
        message_id: options.syncWait.message_id ?? startMid,
        parent_owner_epoch: Math.trunc(options.syncWait.parent_owner_epoch),
        parent_cancel_seq: Math.trunc(options.syncWait.parent_cancel_seq),
      };
    }
    const now = nowSql(this.db.dialect);

    try {
      return await this.db.transaction(async (tx) => {
        // Deep-first lock order: existing child (if any) before parent.
        const existing = await lockSessionRow(tx, this.s, sid);
        const parentRow = await lockSessionRow(tx, this.s, options.parent.session_id);
        if (!parentRow) throw new RuntimeRequestError("not_found", "parent session");
        if (
          options.ownerEpoch != null &&
          (String(parentRow.execution_state) !== "running" ||
            asInt(parentRow.owner_epoch) !== Math.trunc(options.ownerEpoch))
        ) {
          throw new SessionLeaseLost(options.parent.session_id);
        }
        await this.authorizeRow(tx, parentRow, options.actor);
        if (String(parentRow.lifecycle) !== "open") {
          throw new RuntimeRequestError("session_closed");
        }

        // Enforce agent_depth / max_agent_depth inheritance rules ONLY for pure agent children
        // (mirrors Python runtime_store.py:1155-1164): background tools and workflow_node leaves
        // are not constrained by subagent spawn depth.
        const parentDesc = JSON.parse(String(parentRow.descriptor_json)) as RuntimeDescriptor;
        const cCfg = descriptor.config ?? {};
        const isPureAgentChild = descriptor.kind === "agent" && !("workflow_node" in cCfg);
        if (isPureAgentChild && String(parentRow.session_kind) !== "workflow_driver") {
          const pCfg = parentDesc.config ?? {};
          if ("workflow_node" in pCfg) {
            throw new RuntimeRequestError("forbidden", "execution_role_forbids_subagent");
          }
          const pDepth = parseIntConfig(pCfg, "agent_depth") ?? asInt(parentRow.depth);
          const pMaxDepth = parseIntConfig(pCfg, "max_agent_depth") ?? 1;
          const cMaxDepth = parseIntConfig(cCfg, "max_agent_depth") ?? pMaxDepth;
          const cDepth = parseIntConfig(cCfg, "agent_depth") ?? pDepth + 1;
          if (cMaxDepth > pMaxDepth) {
            throw new RuntimeRequestError("forbidden", "child cannot widen max_agent_depth");
          }
          if (cDepth <= pDepth) {
            throw new RuntimeRequestError("forbidden", "child cannot lower agent_depth");
          }
          if (cDepth > pMaxDepth) {
            throw new RuntimeRequestError("forbidden", "execution_role_forbids_subagent");
          }
        }

        if (existing) {
          if (String(existing.creation_identity_hash) !== identity) {
            throw new RuntimeRequestError("creation_conflict");
          }
          const exDesc = validateRuntimeDescriptor(
            JSON.parse(String(existing.descriptor_json)) as Record<string, unknown>,
          );
          return {
            target,
            startRef,
            newlyCreated: false,
            effectiveDescriptor: exDesc,
            depth: asInt(existing.depth),
            parentDepth: asInt(parentRow.depth),
            executionState: String(existing.execution_state) as ExecutionState,
          };
        }

        const depth = asInt(parentRow.depth) + 1;
        if (depth > this.store.maxSpawnDepth) {
          throw new RuntimeRequestError(
            "invalid_options",
            `child depth exceeds max ${this.store.maxSpawnDepth}`,
          );
        }
        const rootSid = String(parentRow.root_session_id);

        // Design 290 P1-7: enforce max_active_children on pure-agent children (working open children only;
        // never blocks idle persistent children; excludes deterministic sid for idempotent retry).
        if (options.maxActiveChildren !== undefined && options.maxActiveChildren !== null) {
          if (
            typeof options.maxActiveChildren !== "number" ||
            !Number.isSafeInteger(options.maxActiveChildren) ||
            options.maxActiveChildren < 1
          ) {
            throw new RuntimeRequestError("invalid_options", "maxActiveChildren must be a positive integer");
          }
        }
        const isPureAgent = descriptor.kind === "agent" && !descriptor.config?.workflow_node;
        if (isPureAgent && String(parentRow.session_kind) !== "workflow_driver") {
          const pCfg = (parentDesc.config ?? {}) as Record<string, unknown>;
          const parentCap = parseIntConfig(pCfg, "max_active_children");
          const argCap = options.maxActiveChildren ?? null;
          const effCap =
            parentCap !== null && argCap !== null ? Math.min(parentCap, argCap) : (parentCap ?? argCap);
          if (effCap !== null) {
            const cntRow = await tx.fetchone(
              `SELECT COUNT(*) AS cnt FROM ${this.s} c ` +
                "WHERE c.parent_session_id=? AND c.session_id<>? AND c.session_kind='agent' AND c.lifecycle='open' " +
                "AND (c.execution_state IN ('queued','running') OR c.wake_pending_count>0 " +
                `OR EXISTS (SELECT 1 FROM ${this.q} q WHERE q.session_id=c.session_id ` +
                "AND q.status='waiting_continuation' AND q.terminal_status IS NULL))",
              [options.parent.session_id, sid],
            );
            const activeCount = asInt(cntRow?.cnt);
            if (activeCount >= effCap) {
              throw new CapacityError(
                `active direct child agent limit reached (${activeCount}/${effCap}); ` +
                  "wait for a child to finish or close one via spawn_agent(action='close')",
              );
            }
          }
        }

        // Design 277 / 290 pre-birth inheritance: creation_identity_hash stays bound to the RAW
        // pre-inheritance descriptor; descriptor_json & descriptor_hash carry inherited subscriptions.
        let effectiveDescriptor = descriptor;
        if (isPureAgent) {
          const rawDescSubs = parsePersistedSubscriptions(descriptor.config?.event_subscriptions);
          const extraSubs = options.extraSubscriptions ?? [];
          const defaultSubs = options.defaultSubscriptions ?? [];
          for (const rec of [...rawDescSubs, ...extraSubs, ...defaultSubs]) {
            if (rec.subscriber_session_id !== options.parent.session_id) {
              throw new RuntimeRequestError(
                "forbidden",
                `subscription subscriber_session_id '${rec.subscriber_session_id}' must match parent session '${options.parent.session_id}'`,
              );
            }
          }
          const ownSubs = [...rawDescSubs, ...extraSubs];
          const mergedSubs = mergeInheritedSubscriptions(parentDesc.config?.event_subscriptions, ownSubs, {
            childDepth: depth,
            defaultRaw: options.defaultSubscriptions,
            raiseOnLimit: true,
          });
          if (mergedSubs.length > 0) {
            effectiveDescriptor = validateRuntimeDescriptor({
              ...descriptor,
              config: {
                ...descriptor.config,
                event_subscriptions: mergedSubs,
              },
            });
          } else if (descriptor.config && "event_subscriptions" in descriptor.config) {
            const cleanCfg = { ...descriptor.config };
            delete cleanCfg.event_subscriptions;
            effectiveDescriptor = validateRuntimeDescriptor({
              ...descriptor,
              config: cleanCfg,
            });
          }
        }

        await tx.execute(
          `INSERT INTO ${this.s} (` +
            "session_id,parent_session_id,created_by_session_id,root_session_id,depth," +
            "session_kind,descriptor_json,descriptor_hash,creation_identity_hash," +
            "creation_call_ref_json,creation_tool_call_id,start_input_message_id," +
            "tenant_id,principal_id,result_route_json,cancel_propagation," +
            "execution_state,inbox_version,wake_inbox_seq,wake_pending_count,pending_count,pending_bytes," +
            `created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'queued',1,1,1,1,?,${now},${now})`,
          [
            sid,
            options.parent.session_id,
            options.actor.session_id,
            rootSid,
            depth,
            effectiveDescriptor.kind,
            canonicalJson(effectiveDescriptor),
            descriptorHash(effectiveDescriptor),
            identity,
            canonicalJson(options.callRef),
            options.toolCallId,
            startMid,
            options.actor.tenant_id,
            options.actor.principal_id,
            canonicalJson(route),
            cancelPropagation,
            contentBytes,
          ],
        );

        await tx.execute(
          `INSERT INTO ${this.q} (` +
            "session_id,item_id,inbox_version,kind,priority,wake,status," +
            "reply_to_session_id,reply_result_kind,content_json,content_bytes," +
            "meta_json,request_hash,result_kind,created_at" +
            `) VALUES (?,?,1,'user','normal',1,'pending',?,?,?,?,?,?,?,${now})`,
          [
            sid,
            startMid,
            options.parent.session_id,
            resultKind,
            content,
            contentBytes,
            meta,
            reqHash,
            resultKind,
          ],
        );

        // Mark has_async_waits on parent's result_route_json ONLY for async spawns (Design 297 §4.1.2).
        const parentRoute = parseOptionalJson(parentRow.result_route_json);
        if (parentRoute) {
          let parentRouteDirty = false;
          if (!parentRoute.has_children) {
            parentRoute.has_children = true;
            parentRouteDirty = true;
          }
          if (options.syncWait == null && !parentRoute.has_async_waits) {
            parentRoute.has_async_waits = true;
            parentRouteDirty = true;
          }
          if (parentRouteDirty) {
            await tx.execute(
              `UPDATE ${this.s} SET result_route_json=?,updated_at=${now} WHERE session_id=?`,
              [canonicalJson(parentRoute), options.parent.session_id],
            );
          }
        }

        return {
          target,
          startRef,
          newlyCreated: true,
          effectiveDescriptor,
          depth,
          parentDepth: asInt(parentRow.depth),
          executionState: "queued",
        };
      });
    } catch (err) {
      if (isDuplicateKeyError(err)) {
        const existing = await this.store.getSession(sid);
        if (existing) {
          if (String(existing.creation_identity_hash) !== identity) {
            throw new RuntimeRequestError("creation_conflict");
          }
          const exDesc = validateRuntimeDescriptor(
            JSON.parse(String(existing.descriptor_json)) as Record<string, unknown>,
          );
          return {
            target,
            startRef,
            newlyCreated: false,
            effectiveDescriptor: exDesc,
            depth: asInt(existing.depth),
            parentDepth: Math.max(0, asInt(existing.depth) - 1),
            executionState: String(existing.execution_state) as ExecutionState,
          };
        }
      }
      throw err;
    }
  }

  /**
   * True when a follow_up_queue row is actively waking, running, or waiting_continuation.
   * Aware of Schema 18 Python 0-UPDATE fast path where completed rows stay
   * `status='delivered', terminal_status=NULL` once no longer running that send.
   */
  private isQRowActive(qRow: Row | null, execState: string, sendIndex: number): boolean {
    if (!qRow || qRow.terminal_status != null) return false;
    const status = String(qRow.status ?? "");
    if (status === "waiting_continuation") return true;
    if (status === "pending") return asInt(qRow.wake) === 1;
    if (status === "delivered") {
      const dsi = asNullableInt(qRow.delivered_send_index);
      return execState === "running" && dsi !== null && dsi === sendIndex;
    }
    return false;
  }

  /**
   * @internal Merge `sync_wait` into an existing session `result_route_json` while holding the session row lock.
   * Enforces the Single Active Sync Waiter Constraint and preserves all sibling runtime keys
   * (`has_async_waits`, `has_timers`, `rewake_quota`, etc.).
   */
  async mergeSyncWaitIntoRouteTx(
    tx: Transaction,
    sessionId: string,
    rawRoute: unknown,
    syncWaitPatch: SyncWaitRoute,
    replyRoute: { target: TargetRef; result_kind: ResultKind } | null | undefined,
    fallbackRef: InputRef,
    execState: string,
    sendIndex: number,
  ): Promise<{ route: Record<string, unknown>; routeJson: string }> {
    const existing = tryParseOptionalJson<Record<string, unknown>>(rawRoute);
    const route: Record<string, unknown> =
      existing && typeof existing === "object" && !Array.isArray(existing) ? { ...existing } : {};

    if (replyRoute) {
      if (!route.target) route.target = replyRoute.target;
      if (!route.result_kind) route.result_kind = replyRoute.result_kind;
      if (!route.input_ref) route.input_ref = fallbackRef;
    }

    const curSw = parseSyncWaitRoute(route.sync_wait);
    if (curSw && curSw.message_id !== syncWaitPatch.message_id) {
      const qRow = await tx.fetchone(
        `SELECT status, wake, terminal_status, delivered_send_index FROM ${this.q} WHERE session_id=? AND item_id=?`,
        [sessionId, curSw.message_id],
      );
      if (this.isQRowActive(qRow, execState, sendIndex)) {
        throw new RuntimeRequestError(
          "request_conflict",
          `session ${sessionId} already has an active synchronous waiter (message_id=${curSw.message_id}); wait for it to finish or send with background=true`,
        );
      }
    }

    route.sync_wait = {
      message_id: syncWaitPatch.message_id,
      parent_owner_epoch: Math.trunc(syncWaitPatch.parent_owner_epoch),
      parent_cancel_seq: Math.trunc(syncWaitPatch.parent_cancel_seq),
    };
    return { route, routeJson: canonicalJson(route) };
  }

  /** @internal Validate public/internal accept arguments (shared with atomic workflow resume). */
  validateAcceptArgs(
    target: TargetRef,
    body: unknown,
    options: {
      messageId: string;
      priority?: Priority;
      kind?: string;
      wake?: boolean;
      resultKind?: ResultKind | null;
      public?: boolean;
      maxRounds?: number | null;
      meta?: Record<string, unknown> | null;
    },
  ): {
    ref: InputRef;
    digest: string;
    content: string;
    metaJson: string;
    contentBytes: number;
    wakeInt: number;
    priority: Priority;
    kind: string;
    isPublic: boolean;
  } {
    const priority = options.priority ?? "normal";
    const kind = options.kind ?? "user";
    const isPublic = options.public ?? true;
    const wakeInt = (options.wake ?? true) ? 1 : 0;

    if (priority !== "normal" && priority !== "urgent") {
      throw new RuntimeRequestError("invalid_options", "priority");
    }
    if (isPublic && typeof options.messageId === "string") {
      for (const pref of RESERVED_INPUT_PREFIXES) {
        if (options.messageId.startsWith(pref)) {
          throw new RuntimeRequestError("invalid_options", "reserved message_id prefix");
        }
      }
    }
    if (!VALID_INPUT_KINDS.has(kind) || (isPublic && !PUBLIC_INPUT_KINDS.has(kind))) {
      throw new RuntimeRequestError("invalid_options", "kind");
    }
    if (isPublic && options.resultKind != null) {
      throw new RuntimeRequestError("invalid_options", "result_kind");
    }
    if (isPublic && options.meta != null) {
      throw new RuntimeRequestError("invalid_options", "meta is internal-only");
    }
    if (options.maxRounds != null) {
      if (isPublic || !Number.isInteger(options.maxRounds) || options.maxRounds < 1) {
        throw new RuntimeRequestError("invalid_options", "max_rounds");
      }
    }
    this.checkStore(target);
    const ref = createInputRef(target.store_id, target.session_id, options.messageId);
    const cleanBody = stripNulDeep(body);
    const content = canonicalJson(cleanBody);
    const metaObj: Record<string, unknown> = Object.assign(Object.create(null), {
      accepted_protocol: PROTOCOL_VERSION,
    });
    if (options.maxRounds != null) metaObj.max_rounds = options.maxRounds;
    if (options.meta) {
      for (const [k, v] of Object.entries(options.meta)) {
        if (k !== "accepted_protocol" && k !== "max_rounds") metaObj[k] = v;
      }
    }
    const metaJson = canonicalJson(stripNulDeep(metaObj));
    const contentBytes = Buffer.byteLength(content, "utf8") + Buffer.byteLength(metaJson, "utf8");
    const digest = requestHash(target, cleanBody, priority, options.maxRounds ?? null);
    return { ref, digest, content, metaJson, contentBytes, wakeInt, priority, kind, isPublic };
  }

  private receiptFromRow(ref: InputRef, row: Row, newlyAccepted = false): Receipt {
    const terminal = row.terminal_status;
    const status = String(row.status ?? "pending");
    const state = terminal != null ? String(terminal) : status === "delivered" ? "running" : "accepted";
    return {
      input_ref: ref,
      target: createTargetRef(ref.store_id, ref.session_id),
      message_id: ref.message_id,
      newly_accepted: newlyAccepted,
      state,
      send_index: asNullableInt(row.result_send_index) ?? asNullableInt(row.delivered_send_index),
      notification: "not_needed",
      reason: row.error_detail == null ? null : String(row.error_detail),
    };
  }

  async accept(
    target: TargetRef,
    body: unknown,
    options: {
      messageId: string;
      actor: TrustedActor;
      priority?: Priority;
      deadlineMs?: number | null;
      kind?: string;
      resultKind?: ResultKind | null;
      wake?: boolean;
      replyToSessionId?: string | null;
      replyResultKind?: ResultKind | null;
      replyRoute?: { target: TargetRef; result_kind: ResultKind } | null;
      syncWaitPatch?: SyncWaitRoute | null;
      public?: boolean;
      maxRounds?: number | null;
      meta?: Record<string, unknown> | null;
    },
  ): Promise<Receipt> {
    const v = this.validateAcceptArgs(target, body, options);
    const limit = v.isPublic ? this.softPendingLimit : this.hardPendingLimit;
    const now = nowSql(this.db.dialect);
    const pi = pInt(this.db.dialect);
    const deadlineMs = options.deadlineMs ?? null;

    // Design 297 §4.1.2: when syncWaitPatch is present, take single-row locked RMW merge path
    // (preserving all sibling runtime keys and enforcing Single Active Sync Waiter);
    // when syncWaitPatch == null, keep original zero-pre-SELECT fast path (+0 SQL).
    if (options.syncWaitPatch != null) {
      return this.acceptWithSyncWait(target, v, options, options.syncWaitPatch, limit, deadlineMs);
    }
    const replyRouteJson = options.replyRoute
      ? canonicalJson({
          target: options.replyRoute.target,
          result_kind: options.replyRoute.result_kind,
          input_ref: v.ref,
        })
      : null;
    const effReplyToSid = options.replyRoute?.target.session_id ?? options.replyToSessionId ?? null;
    const effReplyKind = options.replyRoute?.result_kind ?? options.replyResultKind ?? null;

    try {
      const fastResult = await this.db.transaction(async (tx) => {
        let newVer: number | null = null;
        if (this.db.dialect === "mysql") {
          const actorSid = options.actor.session_id;
          const routeSetSql = replyRouteJson !== null ? "result_route_json=?," : "";
          const routeParams = replyRouteJson !== null ? [replyRouteJson] : [];
          const updated = await tx.execute(
            `UPDATE ${this.s} SET ` +
              "inbox_version=inbox_version+1," +
              "wake_inbox_seq=wake_inbox_seq+?," +
              "cancel_by=CASE WHEN execution_state='idle' AND ?=1 THEN NULL ELSE cancel_by END," +
              "wake_pending_count=wake_pending_count+?," +
              "pending_count=pending_count+1," +
              "pending_bytes=pending_bytes+?," +
              routeSetSql +
              "execution_state=CASE WHEN execution_state='idle' AND ?=1 THEN 'queued' ELSE execution_state END," +
              `updated_at=${now} ` +
              "WHERE session_id=? AND tenant_id=? AND principal_id=? " +
              "AND (? IS NULL OR session_id=? OR parent_session_id=?) " +
              "AND lifecycle='open' " +
              `AND (? IS NULL OR ?>${now}) ` +
              "AND pending_count<? AND (pending_bytes+?)<=?",
            [
              v.wakeInt,
              v.wakeInt,
              v.wakeInt,
              v.contentBytes,
              ...routeParams,
              v.wakeInt,
              target.session_id,
              options.actor.tenant_id,
              options.actor.principal_id,
              actorSid,
              actorSid,
              actorSid,
              deadlineMs,
              deadlineMs,
              limit,
              v.contentBytes,
              this.inboxByteLimit,
            ],
          );
          if (updated === 0) return null;
          await tx.execute(
            `INSERT INTO ${this.q} (` +
              "session_id,item_id,inbox_version,kind,priority,wake,status," +
              "reply_to_session_id,reply_result_kind,content_json,content_bytes," +
              "meta_json,request_hash,result_kind,created_at,expires_at" +
              ") SELECT session_id,?,inbox_version,?,?,?,'pending',?,?,?,?,?,?,?," +
              `${now},? FROM ${this.s} WHERE session_id=?`,
            [
              v.ref.message_id,
              v.kind,
              v.priority,
              v.wakeInt,
              effReplyToSid,
              effReplyKind,
              v.content,
              v.contentBytes,
              v.metaJson,
              v.digest,
              options.resultKind ?? null,
              deadlineMs,
              target.session_id,
            ],
          );
          return {
            input_ref: v.ref,
            target,
            message_id: v.ref.message_id,
            newly_accepted: true,
            state: "accepted",
            send_index: null,
            notification: "not_needed",
          } satisfies Receipt;
        } else {
          const actorSid = options.actor.session_id;
          const pt = pText(this.db.dialect);
          const routeSetSql = replyRouteJson !== null ? "result_route_json=?," : "";
          const routeParams = replyRouteJson !== null ? [replyRouteJson] : [];
          const row = await tx.fetchone(
            `UPDATE ${this.s} SET ` +
              "inbox_version=inbox_version+1," +
              "wake_inbox_seq=wake_inbox_seq+?," +
              "cancel_by=CASE WHEN execution_state='idle' AND ?=1 THEN NULL ELSE cancel_by END," +
              "wake_pending_count=wake_pending_count+?," +
              "pending_count=pending_count+1," +
              "pending_bytes=pending_bytes+?," +
              routeSetSql +
              "execution_state=CASE WHEN execution_state='idle' AND ?=1 THEN 'queued' ELSE execution_state END," +
              `updated_at=${now} ` +
              "WHERE session_id=? AND tenant_id=? AND principal_id=? " +
              `AND (${pt} IS NULL OR session_id=? OR parent_session_id=?) ` +
              "AND lifecycle='open' " +
              `AND (${pi} IS NULL OR ${pi}>${now}) ` +
              "AND pending_count<? AND (pending_bytes+?)<=? " +
              "RETURNING inbox_version",
            [
              v.wakeInt,
              v.wakeInt,
              v.wakeInt,
              v.contentBytes,
              ...routeParams,
              v.wakeInt,
              target.session_id,
              options.actor.tenant_id,
              options.actor.principal_id,
              actorSid,
              actorSid,
              actorSid,
              deadlineMs,
              deadlineMs,
              limit,
              v.contentBytes,
              this.inboxByteLimit,
            ],
          );
          if (row) newVer = asInt(row.inbox_version);
        }

        if (newVer === null) {
          return null;
        }

        await tx.execute(
          `INSERT INTO ${this.q} (` +
            "session_id,item_id,inbox_version,kind,priority,wake,status," +
            "reply_to_session_id,reply_result_kind,content_json,content_bytes," +
            "meta_json,request_hash,result_kind,created_at,expires_at" +
            `) VALUES (?,?,?,?,?,?,'pending',?,?,?,?,?,?,?,${now},?)`,
          [
            target.session_id,
            v.ref.message_id,
            newVer,
            v.kind,
            v.priority,
            v.wakeInt,
            effReplyToSid,
            effReplyKind,
            v.content,
            v.contentBytes,
            v.metaJson,
            v.digest,
            options.resultKind ?? null,
            deadlineMs,
          ],
        );
        return {
          input_ref: v.ref,
          target,
          message_id: v.ref.message_id,
          newly_accepted: true,
          state: "accepted",
          send_index: null,
          notification: "not_needed",
        } satisfies Receipt;
      });

      if (fastResult !== null) return fastResult;
    } catch (err) {
      if (err instanceof RuntimeRequestError) throw err;
      if (isDuplicateKeyError(err)) {
        const ex = await this.db.fetchone(
          `SELECT status,terminal_status,request_hash,result_send_index,delivered_send_index,error_detail ` +
            `FROM ${this.q} WHERE session_id=? AND item_id=?`,
          [target.session_id, v.ref.message_id],
        );
        if (ex) {
          if (String(ex.request_hash) !== v.digest) {
            throw new RuntimeRequestError("request_conflict");
          }
          return this.receiptFromRow(v.ref, ex, false);
        }
      }
      throw new StoreError(v.ref, err instanceof Error ? err.message : String(err));
    }

    // Slow diagnostic path: pinpoint exact reason fast UPDATE matched 0 rows.
    const diag = await this.db.fetchone(
      `SELECT s.session_id,s.tenant_id,s.principal_id,s.parent_session_id,s.session_kind,s.lifecycle,` +
        `s.result_route_json,s.pending_count,s.pending_bytes,${now} AS db_now,` +
        "q.id AS existing_id,q.status AS status,q.terminal_status AS terminal_status," +
        "q.request_hash AS existing_hash,q.result_send_index AS result_send_index," +
        "q.delivered_send_index AS delivered_send_index,q.error_detail AS error_detail " +
        `FROM ${this.s} s LEFT JOIN ${this.q} q ON q.session_id=s.session_id AND q.item_id=? WHERE s.session_id=?`,
      [v.ref.message_id, target.session_id],
    );
    if (!diag) throw new RuntimeRequestError("not_found");
    await this.authorizeRow(this.db, diag, options.actor);
    // Design 291 Stage D: idempotent retry check MUST precede session_closed / session_suspended!
    if (diag.existing_id != null) {
      if (String(diag.existing_hash) !== v.digest) {
        throw new RuntimeRequestError("request_conflict");
      }
      return this.receiptFromRow(v.ref, diag, false);
    }
    const diagLc = String(diag.lifecycle);
    if (diagLc === "suspended") throw new RuntimeRequestError("session_suspended");
    if (diagLc === "closed") {
      const isDirectParent =
        options.actor.session_id !== null &&
        diag.parent_session_id != null &&
        options.actor.session_id === String(diag.parent_session_id);
      const diagRoute = tryParseOptionalJson<Record<string, unknown>>(diag.result_route_json);
      if (
        v.wakeInt === 1 &&
        isDirectParent &&
        String(diag.session_kind) === "agent" &&
        parseRewakeQuota(diagRoute) >= 1
      ) {
        return this.acceptReopenClosedChild(target, v, options, limit, deadlineMs);
      }
      throw new RuntimeRequestError("session_closed");
    }
    if (diagLc !== "open") throw new RuntimeRequestError("session_closed");
    if (deadlineMs !== null && deadlineMs <= asInt(diag.db_now)) {
      throw new RuntimeRequestError("deadline_expired");
    }

    // Authorized deep-ancestor (grandparent+) OR concurrent state-transition recovery
    // (e.g. a closed revivable child reopened or capacity freed between the fast UPDATE and diag SELECT):
    // re-verify authorization, lifecycle, deadline, and capacity under lock.
    const isDeepAncestor =
      options.actor.session_id !== null &&
      options.actor.session_id !== String(diag.session_id) &&
      options.actor.session_id !== String(diag.parent_session_id ?? "");
    const hasCapacity =
      asInt(diag.pending_count) < limit && asInt(diag.pending_bytes) + v.contentBytes <= this.inboxByteLimit;
    if (isDeepAncestor || hasCapacity) {
      try {
        return await this.db.transaction(async (tx) => {
          const locked = await lockSessionRow(tx, this.s, target.session_id);
          if (!locked) throw new RuntimeRequestError("not_found");
          await this.authorizeRow(tx, locked, options.actor);
          if (String(locked.lifecycle) === "suspended") throw new RuntimeRequestError("session_suspended");
          if (String(locked.lifecycle) !== "open") throw new RuntimeRequestError("session_closed");
          const dbNowRow = await tx.fetchone(`SELECT ${now} AS db_now`);
          if (deadlineMs !== null && deadlineMs <= asInt(dbNowRow?.db_now)) {
            throw new RuntimeRequestError("deadline_expired");
          }
          if (
            asInt(locked.pending_count) >= limit ||
            asInt(locked.pending_bytes) + v.contentBytes > this.inboxByteLimit
          ) {
            throw new CapacityError();
          }
          const newVer = asInt(locked.inbox_version) + 1;
          const flipQueued = String(locked.execution_state) === "idle" && v.wakeInt === 1;
          const routeSetSql = replyRouteJson !== null ? "result_route_json=?," : "";
          const routeParams = replyRouteJson !== null ? [replyRouteJson] : [];
          await tx.execute(
            `UPDATE ${this.s} SET inbox_version=?,wake_inbox_seq=wake_inbox_seq+?,` +
              "cancel_by=CASE WHEN ?=1 THEN NULL ELSE cancel_by END," +
              "wake_pending_count=wake_pending_count+?,pending_count=pending_count+1," +
              "pending_bytes=pending_bytes+?," +
              routeSetSql +
              "execution_state=CASE WHEN ?=1 THEN 'queued' ELSE execution_state END," +
              `updated_at=${now} WHERE session_id=?`,
            [
              newVer,
              v.wakeInt,
              flipQueued ? 1 : 0,
              v.wakeInt,
              v.contentBytes,
              ...routeParams,
              flipQueued ? 1 : 0,
              target.session_id,
            ],
          );
          await tx.execute(
            `INSERT INTO ${this.q} (` +
              "session_id,item_id,inbox_version,kind,priority,wake,status," +
              "reply_to_session_id,reply_result_kind,content_json,content_bytes," +
              "meta_json,request_hash,result_kind,created_at,expires_at" +
              `) VALUES (?,?,?,?,?,?,'pending',?,?,?,?,?,?,?,${now},?)`,
            [
              target.session_id,
              v.ref.message_id,
              newVer,
              v.kind,
              v.priority,
              v.wakeInt,
              effReplyToSid,
              effReplyKind,
              v.content,
              v.contentBytes,
              v.metaJson,
              v.digest,
              options.resultKind ?? null,
              deadlineMs,
            ],
          );
          return {
            input_ref: v.ref,
            target,
            message_id: v.ref.message_id,
            newly_accepted: true,
            state: "accepted",
            send_index: null,
            notification: "not_needed",
          } satisfies Receipt;
        });
      } catch (err) {
        if (err instanceof RuntimeRequestError) throw err;
        if (isDuplicateKeyError(err)) {
          const ex = await this.db.fetchone(
            `SELECT status,terminal_status,request_hash,result_send_index,delivered_send_index,error_detail ` +
              `FROM ${this.q} WHERE session_id=? AND item_id=?`,
            [target.session_id, v.ref.message_id],
          );
          if (ex) {
            if (String(ex.request_hash) !== v.digest) {
              throw new RuntimeRequestError("request_conflict");
            }
            return this.receiptFromRow(v.ref, ex, false);
          }
        }
        throw new StoreError(v.ref, err instanceof Error ? err.message : String(err));
      }
    }
    throw new CapacityError();
  }

  private async acceptWithSyncWait(
    target: TargetRef,
    v: ReturnType<RuntimeInputStore["validateAcceptArgs"]>,
    options: {
      messageId: string;
      actor: TrustedActor;
      priority?: Priority;
      deadlineMs?: number | null;
      kind?: string;
      resultKind?: ResultKind | null;
      wake?: boolean;
      replyToSessionId?: string | null;
      replyResultKind?: ResultKind | null;
      replyRoute?: { target: TargetRef; result_kind: ResultKind } | null;
      syncWaitPatch?: SyncWaitRoute | null;
      public?: boolean;
      maxRounds?: number | null;
      meta?: Record<string, unknown> | null;
    },
    syncWaitPatch: SyncWaitRoute,
    limit: number,
    deadlineMs: number | null,
  ): Promise<Receipt> {
    if (v.wakeInt === 0) {
      throw new RuntimeRequestError("invalid_options", "syncWaitPatch cannot be combined with wake=false");
    }
    const now = nowSql(this.db.dialect);
    const effReplyToSid = options.replyRoute?.target.session_id ?? options.replyToSessionId ?? null;
    const effReplyKind = options.replyRoute?.result_kind ?? options.replyResultKind ?? null;
    let shouldReopenClosed = false;

    try {
      const receipt = await this.db.transaction(async (tx) => {
        // Lock ONLY child session row (no parent lock -> zero deadlock risk).
        const locked = await lockSessionRow(tx, this.s, target.session_id);
        if (!locked) throw new RuntimeRequestError("not_found");
        await this.authorizeRow(tx, locked, options.actor);

        // Idempotent retry check under lock before lifecycle/capacity checks.
        const existing = await tx.fetchone(
          `SELECT status,terminal_status,request_hash,result_send_index,delivered_send_index,error_detail ` +
            `FROM ${this.q} WHERE session_id=? AND item_id=?`,
          [target.session_id, v.ref.message_id],
        );
        if (existing) {
          if (String(existing.request_hash) !== v.digest) {
            throw new RuntimeRequestError("request_conflict");
          }
          return this.receiptFromRow(v.ref, existing, false);
        }

        const lc = String(locked.lifecycle);
        if (lc === "suspended") throw new RuntimeRequestError("session_suspended");
        if (lc === "closed") {
          const isDirectParent =
            options.actor.session_id !== null &&
            locked.parent_session_id != null &&
            options.actor.session_id === String(locked.parent_session_id);
          const lockedRoute = tryParseOptionalJson<Record<string, unknown>>(locked.result_route_json);
          if (
            v.wakeInt === 1 &&
            isDirectParent &&
            String(locked.session_kind) === "agent" &&
            parseRewakeQuota(lockedRoute) >= 1
          ) {
            shouldReopenClosed = true;
            return null;
          }
          throw new RuntimeRequestError("session_closed");
        }
        if (lc !== "open") throw new RuntimeRequestError("session_closed");

        if (deadlineMs !== null) {
          const dbNowRow = await tx.fetchone(`SELECT ${now} AS db_now`);
          if (deadlineMs <= asInt(dbNowRow?.db_now)) {
            throw new RuntimeRequestError("deadline_expired");
          }
        }
        if (
          asInt(locked.pending_count) >= limit ||
          asInt(locked.pending_bytes) + v.contentBytes > this.inboxByteLimit
        ) {
          throw new CapacityError();
        }

        const { routeJson } = await this.mergeSyncWaitIntoRouteTx(
          tx,
          target.session_id,
          locked.result_route_json,
          syncWaitPatch,
          options.replyRoute,
          v.ref,
          String(locked.execution_state),
          asInt(locked.send_index),
        );

        const newVer = asInt(locked.inbox_version) + 1;
        const flipQueued = String(locked.execution_state) === "idle" && v.wakeInt === 1;
        await tx.execute(
          `UPDATE ${this.s} SET inbox_version=?,wake_inbox_seq=wake_inbox_seq+?,` +
            "cancel_by=CASE WHEN ?=1 THEN NULL ELSE cancel_by END," +
            "wake_pending_count=wake_pending_count+?,pending_count=pending_count+1," +
            "pending_bytes=pending_bytes+?,result_route_json=?," +
            "execution_state=CASE WHEN ?=1 THEN 'queued' ELSE execution_state END," +
            `updated_at=${now} WHERE session_id=?`,
          [
            newVer,
            v.wakeInt,
            flipQueued ? 1 : 0,
            v.wakeInt,
            v.contentBytes,
            routeJson,
            flipQueued ? 1 : 0,
            target.session_id,
          ],
        );
        await tx.execute(
          `INSERT INTO ${this.q} (` +
            "session_id,item_id,inbox_version,kind,priority,wake,status," +
            "reply_to_session_id,reply_result_kind,content_json,content_bytes," +
            "meta_json,request_hash,result_kind,created_at,expires_at" +
            `) VALUES (?,?,?,?,?,?,'pending',?,?,?,?,?,?,?,${now},?)`,
          [
            target.session_id,
            v.ref.message_id,
            newVer,
            v.kind,
            v.priority,
            v.wakeInt,
            effReplyToSid,
            effReplyKind,
            v.content,
            v.contentBytes,
            v.metaJson,
            v.digest,
            options.resultKind ?? null,
            deadlineMs,
          ],
        );
        return {
          input_ref: v.ref,
          target,
          message_id: v.ref.message_id,
          newly_accepted: true,
          state: "accepted",
          send_index: null,
          notification: "not_needed",
        } satisfies Receipt;
      });
      if (receipt !== null) return receipt;
    } catch (err) {
      if (err instanceof RuntimeRequestError) throw err;
      if (isDuplicateKeyError(err)) {
        const ex = await this.db.fetchone(
          `SELECT status,terminal_status,request_hash,result_send_index,delivered_send_index,error_detail ` +
            `FROM ${this.q} WHERE session_id=? AND item_id=?`,
          [target.session_id, v.ref.message_id],
        );
        if (ex) {
          if (String(ex.request_hash) !== v.digest) {
            throw new RuntimeRequestError("request_conflict");
          }
          return this.receiptFromRow(v.ref, ex, false);
        }
      }
      throw new StoreError(v.ref, err instanceof Error ? err.message : String(err));
    }

    if (shouldReopenClosed) {
      return this.acceptReopenClosedChild(target, v, options, limit, deadlineMs);
    }
    throw new CapacityError();
  }

  private async acceptReopenClosedChild(
    target: TargetRef,
    v: ReturnType<RuntimeInputStore["validateAcceptArgs"]>,
    options: {
      messageId: string;
      actor: TrustedActor;
      priority?: Priority;
      deadlineMs?: number | null;
      kind?: string;
      resultKind?: ResultKind | null;
      wake?: boolean;
      replyToSessionId?: string | null;
      replyResultKind?: ResultKind | null;
      replyRoute?: { target: TargetRef; result_kind: ResultKind } | null;
      syncWaitPatch?: SyncWaitRoute | null;
      public?: boolean;
      maxRounds?: number | null;
      meta?: Record<string, unknown> | null;
    },
    limit: number,
    deadlineMs: number | null,
  ): Promise<Receipt> {
    const now = nowSql(this.db.dialect);
    const parentSid = options.actor.session_id;
    if (!parentSid) throw new RuntimeRequestError("session_closed");

    for (let attempt = 0; attempt < 4; attempt++) {
      try {
        return await this.db.transaction(async (tx) => {
          // Global deep-first lock order (Design 217): lock child (depth=d+1) FIRST!
          const locked = await lockSessionRow(tx, this.s, target.session_id);
          if (!locked) throw new RuntimeRequestError("not_found");
          await this.authorizeRow(tx, locked, options.actor);

          // Idempotency check under lock BEFORE lifecycle/quota errors.
          const existing = await tx.fetchone(
            `SELECT status,terminal_status,request_hash,result_send_index,delivered_send_index,error_detail ` +
              `FROM ${this.q} WHERE session_id=? AND item_id=?`,
            [target.session_id, v.ref.message_id],
          );
          if (existing) {
            if (String(existing.request_hash) !== v.digest) {
              throw new RuntimeRequestError("request_conflict");
            }
            return this.receiptFromRow(v.ref, existing, false);
          }

          if (
            locked.parent_session_id == null ||
            String(locked.parent_session_id) !== parentSid ||
            String(locked.session_kind) !== "agent"
          ) {
            throw new RuntimeRequestError("forbidden");
          }

          const dbNowRow = await tx.fetchone(`SELECT ${now} AS db_now`);
          const dbNow = asInt(dbNowRow?.db_now, Date.now());
          if (deadlineMs !== null && deadlineMs <= dbNow) {
            throw new RuntimeRequestError("deadline_expired");
          }

          const lc = String(locked.lifecycle);
          // Concurrent-open safe branch: another message already reopened this child!
          if (lc === "open") {
            if (
              asInt(locked.pending_count) >= limit ||
              asInt(locked.pending_bytes) + v.contentBytes > this.inboxByteLimit
            ) {
              throw new CapacityError();
            }
            let routeSetSql = "";
            const routeParams: (string | number | null)[] = [];
            if (options.syncWaitPatch != null) {
              const merged = await this.mergeSyncWaitIntoRouteTx(
                tx,
                target.session_id,
                locked.result_route_json,
                options.syncWaitPatch,
                options.replyRoute,
                v.ref,
                String(locked.execution_state),
                asInt(locked.send_index),
              );
              routeSetSql = "result_route_json=?,";
              routeParams.push(merged.routeJson);
            }
            const newVer = asInt(locked.inbox_version) + 1;
            const flipQueued = String(locked.execution_state) === "idle" && v.wakeInt === 1;
            await tx.execute(
              `UPDATE ${this.s} SET inbox_version=?,wake_inbox_seq=wake_inbox_seq+?,` +
                "cancel_by=CASE WHEN ?=1 THEN NULL ELSE cancel_by END," +
                "wake_pending_count=wake_pending_count+?,pending_count=pending_count+1," +
                `pending_bytes=pending_bytes+?,${routeSetSql}` +
                "execution_state=CASE WHEN ?=1 THEN 'queued' ELSE execution_state END," +
                `updated_at=${now} WHERE session_id=?`,
              [
                newVer,
                v.wakeInt,
                flipQueued ? 1 : 0,
                v.wakeInt,
                v.contentBytes,
                ...routeParams,
                flipQueued ? 1 : 0,
                target.session_id,
              ],
            );
            await tx.execute(
              `INSERT INTO ${this.q} (` +
                "session_id,item_id,inbox_version,kind,priority,wake,status," +
                "reply_to_session_id,reply_result_kind,content_json,content_bytes," +
                "meta_json,request_hash,result_kind,created_at,expires_at" +
                `) VALUES (?,?,?,?,?,?,'pending',?,?,?,?,?,?,?,${now},?)`,
              [
                target.session_id,
                v.ref.message_id,
                newVer,
                v.kind,
                v.priority,
                v.wakeInt,
                options.replyToSessionId ?? null,
                options.replyResultKind ?? null,
                v.content,
                v.contentBytes,
                v.metaJson,
                v.digest,
                options.resultKind ?? null,
                deadlineMs,
              ],
            );
            return {
              input_ref: v.ref,
              target,
              message_id: v.ref.message_id,
              newly_accepted: true,
              state: "accepted",
              send_index: null,
              notification: "not_needed",
            } satisfies Receipt;
          }

          if (lc === "suspended") throw new RuntimeRequestError("session_suspended");
          if (lc !== "closed" || String(locked.execution_state) !== "idle") {
            throw new RuntimeRequestError("session_closed");
          }

          const route = tryParseOptionalJson<Record<string, unknown>>(locked.result_route_json);
          const quota = parseRewakeQuota(route);
          if (!route || quota < 1) {
            throw new RuntimeRequestError("session_closed");
          }

          // Reject workflow_node even if somehow marked with rewake_quota.
          const rawEffDescJson =
            locked.next_descriptor_json != null && String(locked.next_descriptor_json).length > 0
              ? String(locked.next_descriptor_json)
              : String(locked.descriptor_json);
          const effDesc = validateRuntimeDescriptor(JSON.parse(rawEffDescJson) as Record<string, unknown>);
          if (effDesc.config && "workflow_node" in effDesc.config) {
            throw new RuntimeRequestError("forbidden");
          }

          // Lock direct parent (depth=d) SECOND!
          const parentRow = await lockSessionRow(tx, this.s, parentSid);
          if (!parentRow || String(parentRow.lifecycle) !== "open") {
            throw new RuntimeRequestError("session_closed");
          }

          if (
            asInt(locked.pending_count) >= limit ||
            asInt(locked.pending_bytes) + v.contentBytes > this.inboxByteLimit
          ) {
            throw new CapacityError();
          }

          // Consume 1 rewake quota and clear any stale tracking keys.
          const nextQuota = quota - 1;
          stripRewakeRouteKeys(route, true);
          if (nextQuota > 0) {
            route.rewake_quota = nextQuota;
          }
          let finalRouteJson = canonicalJson(route);
          if (options.syncWaitPatch != null) {
            const merged = await this.mergeSyncWaitIntoRouteTx(
              tx,
              target.session_id,
              finalRouteJson,
              options.syncWaitPatch,
              options.replyRoute,
              v.ref,
              String(locked.execution_state),
              asInt(locked.send_index),
            );
            finalRouteJson = merged.routeJson;
          }

          // Promote next_descriptor_json ?? descriptor_json with lazy TTL pruning of expired subscriptions
          // (never re-merging parentSubs so single-child unsubscribe never resurrects).
          const effCfg = { ...(effDesc.config ?? {}) };
          if (Array.isArray(effCfg.event_subscriptions)) {
            const pruned = parsePersistedSubscriptions(effCfg.event_subscriptions).filter(
              (s) => s.expires_at_ms === null || dbNow < s.expires_at_ms,
            );
            if (pruned.length > 0) effCfg.event_subscriptions = pruned;
            else delete effCfg.event_subscriptions;
          }
          const finalDesc = validateRuntimeDescriptor({ ...effDesc, config: effCfg });
          const finalDescJson = canonicalJson(finalDesc);
          const finalDescHash = descriptorHash(finalDesc);

          const newVer = asInt(locked.inbox_version) + 1;
          const updated = await tx.execute(
            `UPDATE ${this.s} SET lifecycle='open',execution_state='queued',` +
              "inbox_version=?,wake_inbox_seq=wake_inbox_seq+1,cancel_by=NULL,cancel_reason=NULL," +
              "wake_pending_count=wake_pending_count+1,pending_count=pending_count+1," +
              "pending_bytes=pending_bytes+?,result_route_json=?," +
              "descriptor_json=?,descriptor_hash=?,next_descriptor_json=NULL,next_descriptor_hash=NULL," +
              `updated_at=${now} WHERE session_id=? AND lifecycle='closed' AND execution_state='idle'`,
            [newVer, v.contentBytes, finalRouteJson, finalDescJson, finalDescHash, target.session_id],
          );
          if (updated !== 1) {
            throw new RuntimeRequestError("session_closed");
          }

          await tx.execute(
            `INSERT INTO ${this.q} (` +
              "session_id,item_id,inbox_version,kind,priority,wake,status," +
              "reply_to_session_id,reply_result_kind,content_json,content_bytes," +
              "meta_json,request_hash,result_kind,created_at,expires_at" +
              `) VALUES (?,?,?,?,?,1,'pending',?,?,?,?,?,?,?,${now},?)`,
            [
              target.session_id,
              v.ref.message_id,
              newVer,
              v.kind,
              v.priority,
              options.replyToSessionId ?? null,
              options.replyResultKind ?? null,
              v.content,
              v.contentBytes,
              v.metaJson,
              v.digest,
              options.resultKind ?? null,
              deadlineMs,
            ],
          );

          return {
            input_ref: v.ref,
            target,
            message_id: v.ref.message_id,
            newly_accepted: true,
            state: "accepted",
            send_index: null,
            notification: "not_needed",
          } satisfies Receipt;
        });
      } catch (err) {
        if (isDeadlockError(err) && attempt < 3) continue;
        if (err instanceof RuntimeRequestError) throw err;
        if (isDuplicateKeyError(err)) {
          const ex = await this.db.fetchone(
            `SELECT status,terminal_status,request_hash,result_send_index,delivered_send_index,error_detail ` +
              `FROM ${this.q} WHERE session_id=? AND item_id=?`,
            [target.session_id, v.ref.message_id],
          );
          if (ex) {
            if (String(ex.request_hash) !== v.digest) {
              throw new RuntimeRequestError("request_conflict");
            }
            return this.receiptFromRow(v.ref, ex, false);
          }
        }
        throw new StoreError(v.ref, err instanceof Error ? err.message : String(err));
      }
    }
    throw new RuntimeRequestError("session_closed");
  }

  async acceptAndClaim(
    target: TargetRef,
    body: unknown,
    options: {
      messageId: string;
      actor: TrustedActor;
      nodeId: string;
      bootId: string;
      ttlS?: number;
      priority?: Priority;
      deadlineMs?: number | null;
      kind?: string;
      replyRoute?: { target: TargetRef; result_kind: ResultKind } | null;
      syncWaitPatch?: SyncWaitRoute | null;
      public?: boolean;
      canExecute?: (descriptor: RuntimeDescriptor) => boolean;
    },
  ): Promise<{ receipt: Receipt; batch: ClaimedBatch | null }> {
    const ttlS = options.ttlS ?? 30.0;
    if (ttlS <= 0) throw new RuntimeRequestError("invalid_options", "ttl_s");
    const v = this.validateAcceptArgs(target, body, options);
    if (v.contentBytes > this.inboxByteLimit) {
      throw new CapacityError();
    }
    const ttlMs = Math.trunc(ttlS * 1000);
    const now = nowSql(this.db.dialect);
    const pi = pInt(this.db.dialect);
    const deadlineMs = options.deadlineMs ?? null;

    // Design 297 §4.1.2: when syncWaitPatch is present, take single-row locked RMW merge path
    // so fuseLocalSend atomically merges `sync_wait` + claims in one tx (eliminating overwrite/fuse races),
    // while keeping syncWaitPatch == null on the original zero-pre-SELECT fast path (+0 SQL).
    if (options.syncWaitPatch != null) {
      return this.acceptAndClaimWithSyncWait(
        target,
        body,
        v,
        options,
        options.syncWaitPatch,
        ttlS,
        ttlMs,
        deadlineMs,
      );
    }
    const replyRouteJson = options.replyRoute
      ? canonicalJson({
          target: options.replyRoute.target,
          result_kind: options.replyRoute.result_kind,
          input_ref: v.ref,
        })
      : null;
    const effReplyToSid = options.replyRoute?.target.session_id ?? null;
    const effReplyKind = options.replyRoute?.result_kind ?? null;

    // Try fused 1-tx accept + claim on idle session with 0 pending items (3 SQL on SQLite/PG).
    let fused: { receipt: Receipt; batch: ClaimedBatch } | null = null;
    try {
      fused = await this.db.transaction(async (tx) => {
        let srow: Row | null = null;
        let sendIndex: number;
        let userSeq: number;
        let ownerEpoch: number;
        let newInboxVer: number;
        let effDescJson: string;

        if (this.db.dialect === "mysql") {
          srow = await lockSessionRow(tx, this.s, target.session_id);
          if (!srow) return null;
          await this.authorizeRow(tx, srow, options.actor);
          let deadlineExpired = false;
          if (deadlineMs !== null) {
            const dbNowRow = await tx.fetchone(`SELECT ${now} AS db_now`);
            deadlineExpired = deadlineMs <= asInt(dbNowRow?.db_now);
          }
          if (
            String(srow.lifecycle) !== "open" ||
            String(srow.execution_state) !== "idle" ||
            asInt(srow.pending_count) !== 0 ||
            deadlineExpired
          ) {
            return null;
          }
          sendIndex = asInt(srow.send_index) + 1;
          userSeq = asInt(srow.next_seq);
          const nextSeq = String(srow.session_kind) === "workflow_driver" ? userSeq : userSeq + 1;
          ownerEpoch = asInt(srow.owner_epoch) + 1;
          newInboxVer = asInt(srow.inbox_version) + 1;
          effDescJson =
            srow.next_descriptor_json != null
              ? String(srow.next_descriptor_json)
              : String(srow.descriptor_json);
          const parsedDesc = validateRuntimeDescriptor(JSON.parse(effDescJson) as Record<string, unknown>);
          if (options.canExecute && !options.canExecute(parsedDesc)) {
            throw new Error("__PL_CANNOT_EXECUTE_FUSE__");
          }
          const effDescHash =
            srow.next_descriptor_hash != null
              ? String(srow.next_descriptor_hash)
              : String(srow.descriptor_hash);

          const routeSetSql = replyRouteJson !== null ? "result_route_json=?," : "";
          const routeParams = replyRouteJson !== null ? [replyRouteJson] : [];
          await tx.execute(
            `UPDATE ${this.s} SET execution_state='running',owner_node_id=?,owner_boot_id=?,` +
              `owner_lease_until_ms=${now}+?,owner_epoch=?,send_index=?,next_seq=?,` +
              "inbox_version=?,wake_inbox_seq=wake_inbox_seq+1,cancel_by=NULL,cancel_reason=NULL," +
              routeSetSql +
              "descriptor_json=?,descriptor_hash=?,next_descriptor_json=NULL,next_descriptor_hash=NULL," +
              `updated_at=${now} WHERE session_id=?`,
            [
              options.nodeId,
              options.bootId,
              ttlMs,
              ownerEpoch,
              sendIndex,
              nextSeq,
              newInboxVer,
              ...routeParams,
              effDescJson,
              effDescHash,
              target.session_id,
            ],
          );
        } else {
          const actorSid = options.actor.session_id;
          const pt = pText(this.db.dialect);
          const routeSetSql = replyRouteJson !== null ? "result_route_json=?," : "";
          const routeParams = replyRouteJson !== null ? [replyRouteJson] : [];
          srow = await tx.fetchone(
            `UPDATE ${this.s} SET execution_state='running',owner_node_id=?,owner_boot_id=?,` +
              `owner_lease_until_ms=${now}+?,owner_epoch=owner_epoch+1,send_index=send_index+1,` +
              "next_seq=CASE WHEN session_kind='workflow_driver' THEN next_seq ELSE next_seq+1 END," +
              "inbox_version=inbox_version+1,wake_inbox_seq=wake_inbox_seq+1,cancel_by=NULL,cancel_reason=NULL," +
              routeSetSql +
              "descriptor_json=COALESCE(next_descriptor_json,descriptor_json)," +
              "descriptor_hash=COALESCE(next_descriptor_hash,descriptor_hash)," +
              "next_descriptor_json=NULL,next_descriptor_hash=NULL," +
              `updated_at=${now} ` +
              "WHERE session_id=? AND tenant_id=? AND principal_id=? " +
              `AND (${pt} IS NULL OR session_id=? OR parent_session_id=?) ` +
              `AND (${pi} IS NULL OR ${pi}>${now}) ` +
              "AND lifecycle='open' AND execution_state='idle' AND pending_count=0 " +
              "RETURNING send_index,next_seq,owner_epoch,inbox_version,session_kind,descriptor_json," +
              "tenant_id,principal_id,parent_session_id,root_session_id,depth,start_input_message_id," +
              "result_route_json,fold_stats_json,cancel_seq",
            [
              options.nodeId,
              options.bootId,
              ttlMs,
              ...routeParams,
              target.session_id,
              options.actor.tenant_id,
              options.actor.principal_id,
              actorSid,
              actorSid,
              actorSid,
              deadlineMs,
              deadlineMs,
            ],
          );
          if (!srow) return null;
          sendIndex = asInt(srow.send_index);
          userSeq =
            String(srow.session_kind) === "workflow_driver" ? asInt(srow.next_seq) : asInt(srow.next_seq) - 1;
          ownerEpoch = asInt(srow.owner_epoch);
          newInboxVer = asInt(srow.inbox_version);
          effDescJson = String(srow.descriptor_json);
          if (
            options.canExecute &&
            !options.canExecute(validateRuntimeDescriptor(JSON.parse(effDescJson) as Record<string, unknown>))
          ) {
            throw new Error("__PL_CANNOT_EXECUTE_FUSE__");
          }
        }

        await tx.execute(
          `INSERT INTO ${this.q} (` +
            "session_id,item_id,inbox_version,kind,priority,wake,status," +
            "reply_to_session_id,reply_result_kind,content_json,content_bytes,meta_json,request_hash," +
            "created_at,expires_at,delivered_at,delivered_seq,delivered_send_index" +
            `) VALUES (?,?,?,?,?,1,'delivered',?,?,?,?,?,?,${now},?,${now},?,?)`,
          [
            target.session_id,
            v.ref.message_id,
            newInboxVer,
            v.kind,
            v.priority,
            effReplyToSid,
            effReplyKind,
            v.content,
            v.contentBytes,
            v.metaJson,
            v.digest,
            deadlineMs,
            userSeq,
            sendIndex,
          ],
        );

        const isMm = isTrustedMultimodalArray(body);
        const mergedUserText = typeof body === "string" ? body : v.content;
        if (String(srow.session_kind) !== "workflow_driver") {
          await this.store.appendMessage(
            target.session_id,
            {
              seq: userSeq,
              role: "user",
              content: mergedUserText,
              meta: isMm ? { content_encoding: "json" } : null,
              sendIndex,
            },
            tx,
          );
        }

        const receipt: Receipt = {
          input_ref: v.ref,
          target,
          message_id: v.ref.message_id,
          newly_accepted: true,
          state: "running",
          send_index: sendIndex,
          notification: "not_needed",
        };
        const batch: ClaimedBatch = {
          target,
          sendIndex,
          messageSeq: userSeq,
          inputRefs: [v.ref],
          ownerEpoch,
          ownerNodeId: options.nodeId,
          ownerBootId: options.bootId,
          descriptor: validateRuntimeDescriptor(JSON.parse(effDescJson) as Record<string, unknown>),
          tenantId: String(srow.tenant_id),
          principalId: String(srow.principal_id),
          parentSessionId: srow.parent_session_id == null ? null : String(srow.parent_session_id),
          rootSessionId: String(srow.root_session_id),
          depth: asInt(srow.depth),
          startInputMessageId:
            srow.start_input_message_id == null ? null : String(srow.start_input_message_id),
          resultRoute:
            replyRouteJson !== null
              ? parseOptionalJson(replyRouteJson)
              : parseOptionalJson(srow.result_route_json),
          foldStatsJson: srow.fold_stats_json == null ? null : String(srow.fold_stats_json),
          inboxVersion: newInboxVer,
          cancelSeq: asInt(srow.cancel_seq),
          isReclaimed: false,
          mergedUserText,
          claimedInputs: [{ ref: v.ref, kind: v.kind, contentJson: v.content }],
          ...(isMm ? { mergedUserContent: body } : {}),
          absorbedParentMsgSeq: isParentAgentMessage(v.kind, v.ref.message_id) ? userSeq : null,
        };
        return { receipt, batch };
      });
    } catch (err) {
      if (err instanceof Error && err.message === "__PL_CANNOT_EXECUTE_FUSE__") {
        // Rolled back cleanly; fall through to standard accept() so another capable worker claims it.
        const receipt = await this.accept(target, body, options);
        return { receipt, batch: null };
      }
      if (err instanceof RuntimeRequestError) throw err;
      if (isDuplicateKeyError(err)) {
        const ex = await this.db.fetchone(
          `SELECT status,terminal_status,request_hash,result_send_index,delivered_send_index,error_detail ` +
            `FROM ${this.q} WHERE session_id=? AND item_id=?`,
          [target.session_id, v.ref.message_id],
        );
        if (ex) {
          if (String(ex.request_hash) !== v.digest) {
            throw new RuntimeRequestError("request_conflict");
          }
          return { receipt: this.receiptFromRow(v.ref, ex, false), batch: null };
        }
      }
      throw new StoreError(v.ref, err instanceof Error ? err.message : String(err));
    }

    if (fused !== null) return fused;
    const receipt = await this.accept(target, body, options);
    const batch = receipt.newly_accepted
      ? await this.claim(target, {
          nodeId: options.nodeId,
          bootId: options.bootId,
          ttlS,
          canExecute: options.canExecute,
        })
      : null;
    if (batch) {
      receipt.state = "running";
      receipt.send_index = batch.sendIndex;
    }
    return { receipt, batch };
  }

  private async acceptAndClaimWithSyncWait(
    target: TargetRef,
    body: unknown,
    v: ReturnType<RuntimeInputStore["validateAcceptArgs"]>,
    options: {
      messageId: string;
      actor: TrustedActor;
      nodeId: string;
      bootId: string;
      ttlS?: number;
      priority?: Priority;
      deadlineMs?: number | null;
      kind?: string;
      replyRoute?: { target: TargetRef; result_kind: ResultKind } | null;
      syncWaitPatch?: SyncWaitRoute | null;
      public?: boolean;
      canExecute?: (descriptor: RuntimeDescriptor) => boolean;
    },
    syncWaitPatch: SyncWaitRoute,
    ttlS: number,
    ttlMs: number,
    deadlineMs: number | null,
  ): Promise<{ receipt: Receipt; batch: ClaimedBatch | null }> {
    if (v.wakeInt === 0) {
      throw new RuntimeRequestError("invalid_options", "syncWaitPatch cannot be combined with wake=false");
    }
    const now = nowSql(this.db.dialect);
    const effReplyToSid = options.replyRoute?.target.session_id ?? null;
    const effReplyKind = options.replyRoute?.result_kind ?? null;

    let fused: { receipt: Receipt; batch: ClaimedBatch } | null = null;
    try {
      fused = await this.db.transaction(async (tx) => {
        const srow = await lockSessionRow(tx, this.s, target.session_id);
        if (!srow) return null;
        await this.authorizeRow(tx, srow, options.actor);
        if (deadlineMs !== null) {
          const dbNowRow = await tx.fetchone(`SELECT ${now} AS db_now`);
          if (deadlineMs <= asInt(dbNowRow?.db_now)) {
            return null;
          }
        }
        if (
          String(srow.lifecycle) !== "open" ||
          String(srow.execution_state) !== "idle" ||
          asInt(srow.pending_count) !== 0
        ) {
          return null;
        }

        const effDescJson =
          srow.next_descriptor_json != null
            ? String(srow.next_descriptor_json)
            : String(srow.descriptor_json);
        const parsedDesc = validateRuntimeDescriptor(JSON.parse(effDescJson) as Record<string, unknown>);
        if (options.canExecute && !options.canExecute(parsedDesc)) {
          throw new Error("__PL_CANNOT_EXECUTE_FUSE__");
        }
        const effDescHash =
          srow.next_descriptor_hash != null
            ? String(srow.next_descriptor_hash)
            : String(srow.descriptor_hash);

        const { route, routeJson } = await this.mergeSyncWaitIntoRouteTx(
          tx,
          target.session_id,
          srow.result_route_json,
          syncWaitPatch,
          options.replyRoute,
          v.ref,
          String(srow.execution_state),
          asInt(srow.send_index),
        );

        const sendIndex = asInt(srow.send_index) + 1;
        const userSeq = asInt(srow.next_seq);
        const nextSeq = String(srow.session_kind) === "workflow_driver" ? userSeq : userSeq + 1;
        const ownerEpoch = asInt(srow.owner_epoch) + 1;
        const newInboxVer = asInt(srow.inbox_version) + 1;

        await tx.execute(
          `UPDATE ${this.s} SET execution_state='running',owner_node_id=?,owner_boot_id=?,` +
            `owner_lease_until_ms=${now}+?,owner_epoch=?,send_index=?,next_seq=?,` +
            "inbox_version=?,wake_inbox_seq=wake_inbox_seq+1,cancel_by=NULL,cancel_reason=NULL," +
            "result_route_json=?," +
            "descriptor_json=?,descriptor_hash=?,next_descriptor_json=NULL,next_descriptor_hash=NULL," +
            `updated_at=${now} WHERE session_id=?`,
          [
            options.nodeId,
            options.bootId,
            ttlMs,
            ownerEpoch,
            sendIndex,
            nextSeq,
            newInboxVer,
            routeJson,
            effDescJson,
            effDescHash,
            target.session_id,
          ],
        );

        await tx.execute(
          `INSERT INTO ${this.q} (` +
            "session_id,item_id,inbox_version,kind,priority,wake,status," +
            "reply_to_session_id,reply_result_kind,content_json,content_bytes,meta_json,request_hash," +
            "created_at,expires_at,delivered_at,delivered_seq,delivered_send_index" +
            `) VALUES (?,?,?,?,?,1,'delivered',?,?,?,?,?,?,${now},?,${now},?,?)`,
          [
            target.session_id,
            v.ref.message_id,
            newInboxVer,
            v.kind,
            v.priority,
            effReplyToSid,
            effReplyKind,
            v.content,
            v.contentBytes,
            v.metaJson,
            v.digest,
            deadlineMs,
            userSeq,
            sendIndex,
          ],
        );

        const isMm = isTrustedMultimodalArray(body);
        const mergedUserText = typeof body === "string" ? body : v.content;
        if (String(srow.session_kind) !== "workflow_driver") {
          await this.store.appendMessage(
            target.session_id,
            {
              seq: userSeq,
              role: "user",
              content: mergedUserText,
              meta: isMm ? { content_encoding: "json" } : null,
              sendIndex,
            },
            tx,
          );
        }

        const receipt: Receipt = {
          input_ref: v.ref,
          target,
          message_id: v.ref.message_id,
          newly_accepted: true,
          state: "running",
          send_index: sendIndex,
          notification: "not_needed",
        };
        const batch: ClaimedBatch = {
          target,
          sendIndex,
          messageSeq: userSeq,
          inputRefs: [v.ref],
          ownerEpoch,
          ownerNodeId: options.nodeId,
          ownerBootId: options.bootId,
          descriptor: parsedDesc,
          tenantId: String(srow.tenant_id),
          principalId: String(srow.principal_id),
          parentSessionId: srow.parent_session_id == null ? null : String(srow.parent_session_id),
          rootSessionId: String(srow.root_session_id),
          depth: asInt(srow.depth),
          startInputMessageId:
            srow.start_input_message_id == null ? null : String(srow.start_input_message_id),
          resultRoute: route,
          foldStatsJson: srow.fold_stats_json == null ? null : String(srow.fold_stats_json),
          inboxVersion: newInboxVer,
          cancelSeq: asInt(srow.cancel_seq),
          isReclaimed: false,
          mergedUserText,
          claimedInputs: [{ ref: v.ref, kind: v.kind, contentJson: v.content }],
          ...(isMm ? { mergedUserContent: body } : {}),
          absorbedParentMsgSeq: isParentAgentMessage(v.kind, v.ref.message_id) ? userSeq : null,
        };
        return { receipt, batch };
      });
    } catch (err) {
      if (err instanceof Error && err.message === "__PL_CANNOT_EXECUTE_FUSE__") {
        const receipt = await this.accept(target, body, options);
        return { receipt, batch: null };
      }
      if (err instanceof RuntimeRequestError) throw err;
      if (isDuplicateKeyError(err)) {
        const ex = await this.db.fetchone(
          `SELECT status,terminal_status,request_hash,result_send_index,delivered_send_index,error_detail ` +
            `FROM ${this.q} WHERE session_id=? AND item_id=?`,
          [target.session_id, v.ref.message_id],
        );
        if (ex) {
          if (String(ex.request_hash) !== v.digest) {
            throw new RuntimeRequestError("request_conflict");
          }
          return { receipt: this.receiptFromRow(v.ref, ex, false), batch: null };
        }
      }
      throw new StoreError(v.ref, err instanceof Error ? err.message : String(err));
    }

    if (fused !== null) return fused;
    const receipt = await this.accept(target, body, options);
    const batch = receipt.newly_accepted
      ? await this.claim(target, {
          nodeId: options.nodeId,
          bootId: options.bootId,
          ttlS,
          canExecute: options.canExecute,
        })
      : null;
    if (batch) {
      receipt.state = "running";
      receipt.send_index = batch.sendIndex;
    }
    return { receipt, batch };
  }

  async claim(
    target: TargetRef,
    options: {
      nodeId: string;
      bootId: string;
      ttlS?: number;
      canExecute?: (desc: RuntimeDescriptor) => boolean;
    },
  ): Promise<ClaimedBatch | null> {
    this.checkStore(target);
    const ttlS = options.ttlS ?? 30.0;
    if (ttlS <= 0) throw new RuntimeRequestError("invalid_options", "ttl_s");
    const ttlMs = Math.trunc(ttlS * 1000);
    const now = nowSql(this.db.dialect);

    return this.db.transaction(async (tx) => {
      const srow = await lockSessionRow(tx, this.s, target.session_id);
      if (!srow || String(srow.lifecycle) !== "open" || String(srow.execution_state) !== "queued") {
        return null;
      }

      const effDescJson =
        srow.next_descriptor_json != null ? String(srow.next_descriptor_json) : String(srow.descriptor_json);
      const effDesc = validateRuntimeDescriptor(JSON.parse(effDescJson) as Record<string, unknown>);
      if (options.canExecute && !options.canExecute(effDesc)) {
        return null;
      }

      const pending = await tx.fetchall(
        `SELECT id,item_id,kind,priority,wake,content_json,content_bytes,meta_json ` +
          `FROM ${this.q} WHERE session_id=? AND status='pending' ` +
          "ORDER BY CASE WHEN priority='urgent' THEN 0 ELSE 1 END ASC, id ASC",
        [target.session_id],
      );
      if (pending.length === 0) {
        return null;
      }

      const sendIndex = asInt(srow.send_index) + 1;
      const userSeq = asInt(srow.next_seq);
      const isDriver = String(srow.session_kind) === "workflow_driver";
      const nextSeq = isDriver ? userSeq : userSeq + 1;
      const ownerEpoch = asInt(srow.owner_epoch) + 1;
      const effDescHash =
        srow.next_descriptor_hash != null ? String(srow.next_descriptor_hash) : String(srow.descriptor_hash);

      let drainedBytes = 0;
      let drainedWake = 0;
      let absorbedParentMsgSeq: number | null = null;
      const ids: number[] = [];
      const inputRefs: InputRef[] = [];
      const claimedInputs: { ref: InputRef; kind: string; contentJson: string }[] = [];
      for (const r of pending) {
        ids.push(asInt(r.id));
        drainedBytes += asInt(r.content_bytes);
        drainedWake += asInt(r.wake);
        const itemId = String(r.item_id);
        const kind = String(r.kind);
        if (isParentAgentMessage(kind, itemId)) {
          absorbedParentMsgSeq = userSeq;
        }
        const ref = createInputRef(target.store_id, target.session_id, itemId);
        inputRefs.push(ref);
        claimedInputs.push({ ref, kind, contentJson: String(r.content_json ?? "") });
      }

      const newPendingCount = Math.max(0, asInt(srow.pending_count) - pending.length);
      const newWakePending = Math.max(0, asInt(srow.wake_pending_count) - drainedWake);
      const newPendingBytes = Math.max(0, asInt(srow.pending_bytes) - drainedBytes);

      await tx.execute(
        `UPDATE ${this.s} SET execution_state='running',owner_node_id=?,owner_boot_id=?,` +
          `owner_lease_until_ms=${now}+?,owner_epoch=?,send_index=?,next_seq=?,` +
          "pending_count=?,wake_pending_count=?,pending_bytes=?,cancel_by=NULL,cancel_reason=NULL," +
          "descriptor_json=?,descriptor_hash=?,next_descriptor_json=NULL,next_descriptor_hash=NULL," +
          `updated_at=${now} WHERE session_id=?`,
        [
          options.nodeId,
          options.bootId,
          ttlMs,
          ownerEpoch,
          sendIndex,
          nextSeq,
          newPendingCount,
          newWakePending,
          newPendingBytes,
          effDescJson,
          effDescHash,
          target.session_id,
        ],
      );

      const ph = ids.map(() => "?").join(",");
      await tx.execute(
        `UPDATE ${this.q} SET status='delivered',delivered_at=${now},delivered_seq=?,delivered_send_index=? ` +
          `WHERE id IN (${ph})`,
        [userSeq, sendIndex, ...ids],
      );

      const { mergedUserText, mergedUserContent, isMultimodal } = mergeInboxContent(pending);
      if (!isDriver) {
        await this.store.appendMessage(
          target.session_id,
          {
            seq: userSeq,
            role: "user",
            content: mergedUserText,
            meta: isMultimodal ? { content_encoding: "json" } : null,
            sendIndex,
          },
          tx,
        );
      }

      return {
        target,
        sendIndex,
        messageSeq: userSeq,
        inputRefs,
        ownerEpoch,
        ownerNodeId: options.nodeId,
        ownerBootId: options.bootId,
        descriptor: effDesc,
        tenantId: String(srow.tenant_id),
        principalId: String(srow.principal_id),
        parentSessionId: srow.parent_session_id == null ? null : String(srow.parent_session_id),
        rootSessionId: String(srow.root_session_id),
        depth: asInt(srow.depth),
        startInputMessageId: srow.start_input_message_id == null ? null : String(srow.start_input_message_id),
        resultRoute: parseOptionalJson(srow.result_route_json),
        foldStatsJson: srow.fold_stats_json == null ? null : String(srow.fold_stats_json),
        inboxVersion: asInt(srow.inbox_version),
        cancelSeq: asInt(srow.cancel_seq),
        isReclaimed: false,
        mergedUserText,
        claimedInputs,
        ...(mergedUserContent ? { mergedUserContent } : {}),
        absorbedParentMsgSeq,
      };
    });
  }

  async reclaimRunning(
    target: TargetRef,
    options: {
      expectedEpoch?: number | null;
      nodeId: string;
      bootId: string;
      ttlS?: number;
      canExecute?: (desc: RuntimeDescriptor) => boolean;
    },
  ): Promise<ClaimedBatch | null> {
    this.checkStore(target);
    const ttlS = options.ttlS ?? 30.0;
    if (ttlS <= 0) throw new RuntimeRequestError("invalid_options", "ttl_s");
    const ttlMs = Math.trunc(ttlS * 1000);
    const now = nowSql(this.db.dialect);

    return this.db.transaction(async (tx) => {
      const srow = await lockSessionRow(tx, this.s, target.session_id);
      if (!srow || String(srow.execution_state) !== "running") return null;
      const dbNowRow = await tx.fetchone(`SELECT ${now} AS db_now`);
      const dbNow = asInt(dbNowRow?.db_now);
      if (asInt(srow.owner_lease_until_ms) > dbNow) return null;
      const curEpoch = asInt(srow.owner_epoch);
      if (options.expectedEpoch != null && curEpoch !== options.expectedEpoch) return null;

      const descriptor = validateRuntimeDescriptor(
        JSON.parse(String(srow.descriptor_json)) as Record<string, unknown>,
      );
      if (options.canExecute && !options.canExecute(descriptor)) {
        return null;
      }

      const sendIndex = asInt(srow.send_index);
      const maxSeqRow = await tx.fetchone(
        `SELECT seq AS max_seq FROM ${this.m} WHERE session_id=? ORDER BY seq DESC LIMIT 1`,
        [target.session_id],
      );
      const asstRow = await tx.fetchone(
        `SELECT 1 AS ok FROM ${this.m} WHERE session_id=? AND send_index=? AND role='assistant' LIMIT 1`,
        [target.session_id, sendIndex],
      );
      const maxSeq = asInt(maxSeqRow?.max_seq, 0);
      const safeNextSeq = Math.max(asInt(srow.next_seq), maxSeq + 1);
      const hasAssistant = asstRow !== null;

      const newEpoch = curEpoch + 1;
      await tx.execute(
        `UPDATE ${this.s} SET owner_epoch=?,owner_node_id=?,owner_boot_id=?,` +
          `owner_lease_until_ms=${now}+?,next_seq=?,updated_at=${now} ` +
          "WHERE session_id=? AND execution_state='running' AND owner_epoch=?",
        [newEpoch, options.nodeId, options.bootId, ttlMs, safeNextSeq, target.session_id, curEpoch],
      );

      const delivered = await tx.fetchall(
        `SELECT item_id,kind,delivered_seq,content_json FROM ${this.q} ` +
          "WHERE session_id=? AND delivered_send_index=? AND status='delivered' AND terminal_status IS NULL ORDER BY id ASC",
        [target.session_id, sendIndex],
      );
      const inputRefs = delivered.map((r) =>
        createInputRef(target.store_id, target.session_id, String(r.item_id)),
      );
      const reclaimedClaimedInputs = delivered.map((r, idx) => ({
        ref: inputRefs[idx]!,
        kind: String(r.kind),
        contentJson: String(r.content_json ?? ""),
      }));
      const msgSeq = delivered[0] ? asInt(delivered[0].delivered_seq, 1) : Math.max(1, safeNextSeq - 1);
      let reclaimedAbsorbedParentSeq: number | null = null;
      for (const r of delivered) {
        if (isParentAgentMessage(String(r.kind), String(r.item_id))) {
          const dseq = asInt(r.delivered_seq, msgSeq);
          if (reclaimedAbsorbedParentSeq === null || dseq > reclaimedAbsorbedParentSeq) {
            reclaimedAbsorbedParentSeq = dseq;
          }
        }
      }

      const reclaimedMerged = mergeInboxContent(delivered);
      return {
        target,
        sendIndex,
        messageSeq: msgSeq,
        inputRefs,
        ownerEpoch: newEpoch,
        ownerNodeId: options.nodeId,
        ownerBootId: options.bootId,
        descriptor,
        tenantId: String(srow.tenant_id),
        principalId: String(srow.principal_id),
        parentSessionId: srow.parent_session_id == null ? null : String(srow.parent_session_id),
        rootSessionId: String(srow.root_session_id),
        depth: asInt(srow.depth),
        startInputMessageId: srow.start_input_message_id == null ? null : String(srow.start_input_message_id),
        resultRoute: parseOptionalJson(srow.result_route_json),
        foldStatsJson: srow.fold_stats_json == null ? null : String(srow.fold_stats_json),
        inboxVersion: asInt(srow.inbox_version),
        cancelSeq: asInt(srow.cancel_seq),
        isReclaimed: true,
        mergedUserText: reclaimedMerged.mergedUserText,
        claimedInputs: reclaimedClaimedInputs,
        ...(reclaimedMerged.mergedUserContent
          ? { mergedUserContent: reclaimedMerged.mergedUserContent }
          : {}),
        absorbedParentMsgSeq: reclaimedAbsorbedParentSeq,
        reclaimedNextSeq: safeNextSeq,
        reclaimedHasAssistant: hasAssistant,
        reclaimedWasCancelled: asInt(srow.cancel_seq) > 0 && srow.cancel_by != null,
        reclaimedCancelBy: srow.cancel_by == null ? null : String(srow.cancel_by),
        reclaimedCancelReason: srow.cancel_reason == null ? null : String(srow.cancel_reason),
      };
    });
  }

  async batchRenew(options: { nodeId: string; bootId: string; ttlS?: number }): Promise<Row[]> {
    const ttlMs = Math.trunc((options.ttlS ?? 30.0) * 1000);
    const now = nowSql(this.db.dialect);

    if (this.db.dialect === "postgres") {
      // Lock targets in Design 217 deep-first order (depth DESC, session_id ASC) in 1 SQL statement
      // to eliminate PG 40P01 AB-BA deadlocks with final()/cancel()/close().
      for (let attempt = 0; attempt < 4; attempt++) {
        try {
          return await this.db.fetchall(
            `WITH targets AS (` +
              `SELECT session_id FROM ${this.s} ` +
              `WHERE owner_node_id=? AND execution_state='running' ` +
              `AND owner_boot_id=? AND owner_lease_until_ms>${now} ` +
              "ORDER BY depth DESC, session_id ASC FOR UPDATE" +
              `) UPDATE ${this.s} s SET owner_lease_until_ms=${now}+?,updated_at=${now} ` +
              "FROM targets t WHERE s.session_id=t.session_id " +
              "RETURNING s.session_id,s.owner_epoch,s.cancel_seq,s.cancel_by,s.cancel_reason,s.lifecycle",
            [options.nodeId, options.bootId, ttlMs],
          );
        } catch (err) {
          if (isDeadlockError(err) && attempt < 3) continue;
          throw err;
        }
      }
    }

    if (this.db.dialect === "mysql") {
      // Read active sessions in Design 217 deep-first order (depth DESC, session_id ASC),
      // then update per-depth batches using FORCE INDEX (PRIMARY) with deadlock retry.
      const selectSql =
        `SELECT session_id,depth,owner_epoch,cancel_seq,cancel_by,cancel_reason,lifecycle ` +
        `FROM ${this.s} WHERE owner_node_id=? AND execution_state='running' ` +
        `AND owner_boot_id=? AND owner_lease_until_ms>${now} ORDER BY depth DESC, session_id ASC`;
      for (let attempt = 0; attempt < 4; attempt++) {
        try {
          const rows = await this.db.fetchall(selectSql, [options.nodeId, options.bootId]);
          if (rows.length === 0) return [];
          const byDepth = new Map<number, Row[]>();
          for (const r of rows) {
            const d = asInt(r.depth);
            const list = byDepth.get(d) ?? [];
            list.push(r);
            byDepth.set(d, list);
          }
          const depths = [...byDepth.keys()].sort((a, b) => b - a);
          let totalUpdated = 0;
          for (const d of depths) {
            const group = byDepth.get(d)!;
            const sids = group.map((r) => String(r.session_id));
            const pairParams: (string | number)[] = [];
            for (const r of group) {
              pairParams.push(String(r.session_id), asInt(r.owner_epoch));
            }
            const phSids = sids.map(() => "?").join(",");
            const phPairs = sids.map(() => "(?,?)").join(",");
            totalUpdated += await this.db.execute(
              `UPDATE ${this.s} FORCE INDEX (PRIMARY) ` +
                `SET owner_lease_until_ms=${now}+?,updated_at=${now} ` +
                `WHERE session_id IN (${phSids}) AND (session_id,owner_epoch) IN (${phPairs}) ` +
                `AND owner_node_id=? AND execution_state='running' AND owner_boot_id=? AND owner_lease_until_ms>${now}`,
              [ttlMs, ...sids, ...pairParams, options.nodeId, options.bootId],
            );
          }
          if (totalUpdated === rows.length) return rows;
          if (totalUpdated === 0) return [];
        } catch (err) {
          if (isDeadlockError(err) && attempt < 3) continue;
          throw err;
        }
      }
      return this.db.fetchall(selectSql, [options.nodeId, options.bootId]);
    }

    return this.db.fetchall(
      `UPDATE ${this.s} SET owner_lease_until_ms=${now}+?,updated_at=${now} ` +
        `WHERE owner_node_id=? AND execution_state='running' AND owner_boot_id=? AND owner_lease_until_ms>${now} ` +
        "RETURNING session_id,owner_epoch,cancel_seq,cancel_by,cancel_reason,lifecycle",
      [ttlMs, options.nodeId, options.bootId],
    );
  }

  async discoverExpiredLeases(options: { limit?: number } = {}): Promise<Row[]> {
    const limit = options.limit ?? 32;
    const now = nowSql(this.db.dialect);
    return this.db.fetchall(
      `SELECT session_id,session_kind,owner_epoch,owner_node_id,owner_boot_id,owner_lease_until_ms ` +
        `FROM ${this.s} WHERE execution_state='running' AND owner_lease_until_ms<=${now} ` +
        "ORDER BY owner_lease_until_ms ASC, session_id ASC LIMIT ?",
      [limit],
    );
  }

  async discoverQueued(options: { limit?: number } = {}): Promise<Row[]> {
    const limit = options.limit ?? 32;
    return this.db.fetchall(
      `SELECT session_id,session_kind FROM ${this.s} ` +
        "WHERE execution_state='queued' AND lifecycle='open' AND owner_lease_until_ms IS NULL AND wake_pending_count>0 " +
        "ORDER BY session_id ASC LIMIT ?",
      [limit],
    );
  }

  async gracefulRelease(options: { nodeId: string; bootId: string }): Promise<number> {
    const now = nowSql(this.db.dialect);
    if (this.db.dialect === "postgres") {
      for (let attempt = 0; attempt < 4; attempt++) {
        try {
          return await this.db.execute(
            `WITH targets AS (` +
              `SELECT session_id FROM ${this.s} ` +
              "WHERE owner_node_id=? AND execution_state='running' AND owner_boot_id=? " +
              "ORDER BY depth DESC, session_id ASC FOR UPDATE" +
              `) UPDATE ${this.s} s SET owner_lease_until_ms=0,updated_at=${now} ` +
              "FROM targets t WHERE s.session_id=t.session_id",
            [options.nodeId, options.bootId],
          );
        } catch (err) {
          if (isDeadlockError(err) && attempt < 3) continue;
          throw err;
        }
      }
    }
    if (this.db.dialect === "mysql") {
      for (let attempt = 0; attempt < 4; attempt++) {
        try {
          const rows = await this.db.fetchall(
            `SELECT session_id,depth FROM ${this.s} ` +
              "WHERE owner_node_id=? AND execution_state='running' AND owner_boot_id=? " +
              "ORDER BY depth DESC, session_id ASC",
            [options.nodeId, options.bootId],
          );
          if (rows.length === 0) return 0;
          const byDepth = new Map<number, string[]>();
          for (const r of rows) {
            const d = asInt(r.depth);
            const list = byDepth.get(d) ?? [];
            list.push(String(r.session_id));
            byDepth.set(d, list);
          }
          let released = 0;
          for (const d of [...byDepth.keys()].sort((a, b) => b - a)) {
            const sids = byDepth.get(d)!;
            const ph = sids.map(() => "?").join(",");
            released += await this.db.execute(
              `UPDATE ${this.s} FORCE INDEX (PRIMARY) SET owner_lease_until_ms=0,updated_at=${now} ` +
                `WHERE session_id IN (${ph}) AND owner_node_id=? AND execution_state='running' AND owner_boot_id=?`,
              [...sids, options.nodeId, options.bootId],
            );
          }
          return released;
        } catch (err) {
          if (isDeadlockError(err) && attempt < 3) continue;
          throw err;
        }
      }
    }
    return this.db.execute(
      `UPDATE ${this.s} SET owner_lease_until_ms=0,updated_at=${now} ` +
        "WHERE owner_node_id=? AND execution_state='running' AND owner_boot_id=?",
      [options.nodeId, options.bootId],
    );
  }

  /**
   * Release ONLY a single claimed session lease matching `(session_id, owner_epoch)`,
   * never disturbing other healthy sessions held by the same worker.
   */
  async releaseClaim(target: TargetRef, options: { ownerEpoch: number }): Promise<number> {
    this.checkStore(target);
    const now = nowSql(this.db.dialect);
    return this.db.execute(
      `UPDATE ${this.s} SET owner_lease_until_ms=0,updated_at=${now} ` +
        "WHERE session_id=? AND execution_state='running' AND owner_epoch=?",
      [target.session_id, options.ownerEpoch],
    );
  }

  private async hasUnfinishedAsyncWaitsTx(
    tx: Transaction,
    sid: string,
    options: {
      nextState: ExecutionState;
      route: Record<string, unknown> | null;
      sendIndex: number;
      turnPassed: boolean;
    },
  ): Promise<boolean> {
    // Condition 1 (0 SQL): pending wake arrived during execution
    if (options.nextState === "queued") {
      return true;
    }

    // Condition 2 (1 indexed MVCC SELECT): active direct child session
    const child = await tx.fetchone(
      `SELECT session_id FROM ${this.s} ` +
        "WHERE parent_session_id=? " +
        "AND session_kind IN ('agent','workflow_driver','background') " +
        "AND lifecycle='open' " +
        "AND (execution_state IN ('queued','running') OR wake_pending_count>0 " +
        `OR EXISTS (SELECT 1 FROM ${this.q} q WHERE q.session_id=${this.s}.session_id ` +
        "AND q.status='waiting_continuation' AND q.terminal_status IS NULL)) LIMIT 1",
      [sid],
    );
    if (child !== null) {
      return true;
    }

    // Condition 3 (only if this child ever armed a non-after_delivery timer)
    if (options.route?.has_timers) {
      const armedThisSend =
        options.route.timer_armed_send_index != null &&
        asInt(options.route.timer_armed_send_index) === Math.trunc(options.sendIndex);
      const includePeriodic = Boolean(options.turnPassed || armedThisSend);
      if (await this.store.hasActiveTimersTx(tx, sid, { includePeriodic })) {
        return true;
      }
    }

    return false;
  }

  async final(
    batch: ClaimedBatch,
    options: {
      status?: TerminalStatus;
      finalText?: string;
      usage?: Record<string, unknown> | null;
      structuredOutput?: unknown;
      errorCode?: string | null;
      errorDetail?: string | null;
      cancelBy?: string | null;
      resultSeq?: number | null;
      nextSeq?: number | null;
      deliverToParent?: boolean;
      /**
       * Optional transient delivery InputRef (e.g. `workflow_resume` input ref).
       * Used ONLY for parent delivery `resultMessageId` & `payload.input_ref`;
       * NEVER written back to persisted `sessions.result_route_json.input_ref` (Design 299 R2-2).
       */
      deliverInputRef?: InputRef | null;
      turnPassed?: boolean;
      projection?: PendingProjection | null;
      rounds?: number;
      reasoningContent?: string | null;
      thinkingBlocks?: Record<string, unknown>[] | null;
      reasoningModel?: string | null;
      /** Optional callback executed inside the owner_epoch-fenced final() transaction. */
      preCommit?: (
        tx: Transaction,
        info: {
          effectiveStatus: TerminalStatus;
          effectiveCancelBy: string | null;
          effectiveErrorDetail: string | null;
          cancelledConcurrently: boolean;
        },
      ) => Promise<void>;
      /** Run `preCommit` even when `cancelledConcurrently === true` (used by `workflow_driver` journal settlement). */
      runPreCommitOnCancel?: boolean;
    } = {},
  ): Promise<FinalBatch> {
    const sid = batch.target.session_id;
    const status: TerminalStatus = options.status ?? "completed";
    const finalText = options.finalText ?? "";
    const deliverToParent = options.deliverToParent ?? true;
    const turnPassed = options.turnPassed ?? false;
    const rounds = options.rounds ?? 1;
    const now = nowSql(this.db.dialect);

    const attachReasoningMeta = (meta: Record<string, unknown>): void => {
      if (options.reasoningContent) {
        meta.reasoning_content = options.reasoningContent;
      }
      if (Array.isArray(options.thinkingBlocks) && options.thinkingBlocks.length > 0) {
        meta.thinking_blocks = options.thinkingBlocks;
      }
      if (
        (options.reasoningContent ||
          (Array.isArray(options.thinkingBlocks) && options.thinkingBlocks.length > 0)) &&
        options.reasoningModel
      ) {
        meta.reasoning_model = options.reasoningModel;
      }
    };

    const insertProjectionBatch = async (tx: Transaction, proj: PendingProjection): Promise<void> => {
      if (proj.rows.length === 0) return;
      const valueGroups: string[] = [];
      const params: (string | number | null)[] = [];
      for (const prow of proj.rows) {
        valueGroups.push(`(?,?,?,?,?,?,?,?,?,?,${now})`);
        params.push(
          sid,
          batch.sendIndex,
          prow.kind,
          canonicalJson(stripNulDeep(prow.content)),
          stripNulString(prow.renderedText),
          proj.sourceSeqLo,
          proj.sourceSeqHi,
          batch.sendIndex,
          proj.projectorVersion,
          prow.tokenEstimate ?? null,
        );
      }
      const baseInsert =
        `INSERT INTO ${this.p} (` +
        "session_id,send_index,kind,content_json,rendered_text,source_seq_lo,source_seq_hi," +
        "completed_through_send_index,projector_version,token_estimate,created_at" +
        `) VALUES ${valueGroups.join(",")}`;
      const upsertClause =
        this.db.dialect === "mysql"
          ? " AS _new ON DUPLICATE KEY UPDATE " +
            "content_json=_new.content_json,rendered_text=_new.rendered_text," +
            "source_seq_lo=_new.source_seq_lo,source_seq_hi=_new.source_seq_hi," +
            "completed_through_send_index=_new.completed_through_send_index," +
            "projector_version=_new.projector_version,token_estimate=_new.token_estimate"
          : " ON CONFLICT(session_id,send_index,kind) DO UPDATE SET " +
            "content_json=excluded.content_json,rendered_text=excluded.rendered_text," +
            "source_seq_lo=excluded.source_seq_lo,source_seq_hi=excluded.source_seq_hi," +
            "completed_through_send_index=excluded.completed_through_send_index," +
            "projector_version=excluded.projector_version,token_estimate=excluded.token_estimate";
      await tx.execute(`${baseInsert}${upsertClause}`, params);
    };

    const patchPrePersistedAssistantMeta = async (
      tx: Transaction,
      assistantSeq: number,
      metaPatch: Record<string, unknown>,
    ): Promise<void> => {
      const existing = await tx.fetchone(`SELECT meta_json FROM ${this.m} WHERE session_id=? AND seq=?`, [
        sid,
        assistantSeq,
      ]);
      if (!existing) return;
      const curMeta = tryParseOptionalJson<Record<string, unknown>>(existing.meta_json) ?? {};
      const merged: Record<string, unknown> = { ...curMeta, ...metaPatch };
      await tx.execute(`UPDATE ${this.m} SET meta_json=? WHERE session_id=? AND seq=?`, [
        canonicalJson(stripNulDeep(merged)),
        sid,
        assistantSeq,
      ]);
    };

    const runFinalTx = async (): Promise<FinalBatch> =>
      this.db.transaction(async (tx) => {
        // Fast path on SQLite/PG for root sessions without result_route (no extra SELECT,
        // 0 inbox UPDATE on happy-path completion, 1 batched multi-row projection INSERT).
        const isHappyRootComplete =
          status === "completed" &&
          options.errorCode == null &&
          options.errorDetail == null &&
          options.structuredOutput == null;
        if (
          this.db.dialect !== "mysql" &&
          batch.resultRoute === null &&
          !turnPassed &&
          !options.preCommit &&
          status === "completed" &&
          batch.descriptor.kind !== "workflow_driver"
        ) {
          const shouldWriteAssistant =
            options.resultSeq == null && (status === "completed" || finalText.length > 0);
          const explicitNextSeq = options.nextSeq != null ? Math.trunc(options.nextSeq) : null;
          const resultSeqFloor = options.resultSeq != null ? Math.trunc(options.resultSeq) + 1 : null;
          const updateFoldStats = options.projection?.foldStatsJson !== undefined;
          const foldSetSql = updateFoldStats ? "fold_stats_json=?," : "";
          let nextSeqSql: string;
          const updateParams: (string | number | null)[] = [];
          if (explicitNextSeq !== null) {
            const targetNext = Math.max(
              explicitNextSeq + (shouldWriteAssistant ? 1 : 0),
              resultSeqFloor ?? 0,
            );
            nextSeqSql = "next_seq=CASE WHEN next_seq<? THEN ? ELSE next_seq END,";
            updateParams.push(targetNext, targetNext);
          } else if (resultSeqFloor !== null) {
            nextSeqSql = "next_seq=CASE WHEN next_seq<? THEN ? ELSE next_seq END,";
            updateParams.push(resultSeqFloor, resultSeqFloor);
          } else {
            nextSeqSql = "next_seq=CASE WHEN ?=1 THEN next_seq+1 ELSE next_seq END,";
            updateParams.push(shouldWriteAssistant ? 1 : 0);
          }
          if (updateFoldStats) updateParams.push(options.projection!.foldStatsJson ?? null);
          updateParams.push(sid, batch.ownerEpoch, batch.cancelSeq);

          const updatedRow = await tx.fetchone(
            `UPDATE ${this.s} SET ` +
              "execution_state=CASE WHEN wake_pending_count>0 THEN 'queued' ELSE 'idle' END," +
              "owner_node_id=NULL,owner_boot_id=NULL,owner_lease_until_ms=NULL," +
              `${nextSeqSql}${foldSetSql}updated_at=${now} ` +
              "WHERE session_id=? AND lifecycle='open' AND execution_state='running' AND owner_epoch=? AND cancel_seq=? " +
              "RETURNING execution_state,next_seq",
            updateParams,
          );
          if (updatedRow) {
            const assistantSeq = shouldWriteAssistant
              ? explicitNextSeq !== null
                ? explicitNextSeq
                : asInt(updatedRow.next_seq) - 1
              : (options.resultSeq ?? null);
            const termMeta: Record<string, unknown> = { usage: options.usage ?? {}, rounds };
            if (options.structuredOutput !== undefined && options.structuredOutput !== null) {
              termMeta.structured_output = options.structuredOutput;
            }
            if (options.errorCode != null) termMeta.error_code = options.errorCode;
            if (options.errorDetail != null) termMeta.error = options.errorDetail;
            if (shouldWriteAssistant && assistantSeq !== null) {
              attachReasoningMeta(termMeta);
              await this.store.appendMessage(
                sid,
                {
                  seq: assistantSeq,
                  role: "assistant",
                  content: finalText,
                  meta: termMeta,
                  sendIndex: batch.sendIndex,
                },
                tx,
              );
            } else if (!shouldWriteAssistant && assistantSeq !== null) {
              await patchPrePersistedAssistantMeta(tx, assistantSeq, termMeta);
            }
            // Happy-path root completion skips inbox UPDATE (derived in getResult, matching Python Design 217).
            if (!isHappyRootComplete) {
              const resultJsonStr =
                options.structuredOutput !== undefined && options.structuredOutput !== null
                  ? canonicalJson(stripNulDeep(options.structuredOutput))
                  : null;
              await tx.execute(
                `UPDATE ${this.q} SET status='delivered',terminal_status=?,result_seq=?,result_send_index=?,` +
                  `result_json=?,error_code=?,error_detail=?,completed_at=${now} ` +
                  "WHERE session_id=? AND status IN ('delivered','waiting_continuation') AND terminal_status IS NULL " +
                  "AND (delivered_send_index=? OR status='waiting_continuation')",
                [
                  status,
                  assistantSeq,
                  batch.sendIndex,
                  resultJsonStr,
                  stripNulString(options.errorCode),
                  stripNulString(options.errorDetail),
                  sid,
                  batch.sendIndex,
                ],
              );
            }
            if (options.projection) {
              await insertProjectionBatch(tx, options.projection);
            }
            return {
              executionState: String(updatedRow.execution_state) as ExecutionState,
              effectiveStatus: status,
              awaitingContinuation: false,
              resultRef: null,
              resultSeq: assistantSeq,
              sendIndex: batch.sendIndex,
            };
          }
          // Fall through to locked slow path to distinguish SessionLeaseLost from concurrent cancel().
        }

        const srow = await lockSessionRow(tx, this.s, sid);
        if (
          !srow ||
          String(srow.execution_state) !== "running" ||
          asInt(srow.owner_epoch) !== batch.ownerEpoch
        ) {
          throw new SessionLeaseLost(sid);
        }

        const cancelledConcurrently =
          asInt(srow.cancel_seq) > batch.cancelSeq || String(srow.lifecycle) === "closing";
        const effStatus: TerminalStatus = cancelledConcurrently ? "cancelled" : status;
        const effCancelBy: string | null =
          effStatus === "cancelled"
            ? (options.cancelBy ?? (srow.cancel_by == null ? "user" : String(srow.cancel_by)))
            : null;
        const effErrorCode: string | null = cancelledConcurrently
          ? "cancelled"
          : (options.errorCode ?? (effStatus === "cancelled" ? "cancelled" : null));
        const effErrorDetail: string | null = cancelledConcurrently
          ? String(srow.cancel_reason ?? "cancelled")
          : (options.errorDetail ?? null);
        const effFinalText = cancelledConcurrently ? "" : finalText;
        const isDriver = String(srow.session_kind) === "workflow_driver";
        let effStructuredOutput = options.structuredOutput;
        if (
          cancelledConcurrently &&
          isDriver &&
          effStructuredOutput &&
          typeof effStructuredOutput === "object" &&
          !Array.isArray(effStructuredOutput)
        ) {
          effStructuredOutput = {
            ...(effStructuredOutput as Record<string, unknown>),
            status: effStatus,
            cancel_by: effCancelBy,
          };
        }

        if (options.preCommit && (!cancelledConcurrently || options.runPreCommitOnCancel)) {
          await options.preCommit(tx, {
            effectiveStatus: effStatus,
            effectiveCancelBy: effCancelBy,
            effectiveErrorDetail: effErrorDetail,
            cancelledConcurrently,
          });
        }

        const route = parseOptionalJson<Record<string, unknown>>(srow.result_route_json);
        let routeTarget = route?.target as TargetRef | undefined;
        let routeResultKind = (route?.result_kind as ResultKind | undefined) ?? null;
        const routeInputRef = route?.input_ref as InputRef | undefined;
        const effectiveDeliverInputRef = options.deliverInputRef ?? routeInputRef;
        const hasAsyncFlag = Boolean(route && (route.has_async_waits || route.has_child_workflow));
        const prelimNextState: ExecutionState = asInt(srow.wake_pending_count) > 0 ? "queued" : "idle";

        // Check child waiting_continuation suspension (mirrors Python runtime_store.py:3870-3925,
        // and also supports workflow_node leaves awaiting background_run tasks).
        let awaitingContinuation = false;
        let hasDeferredWaiting = false;
        if (
          !cancelledConcurrently &&
          routeTarget &&
          (routeResultKind === "agent_result" || routeResultKind === "workflow_node_result") &&
          !isDriver &&
          hasAsyncFlag
        ) {
          if (
            effStatus === "completed" &&
            (await this.hasUnfinishedAsyncWaitsTx(tx, sid, {
              nextState: prelimNextState,
              route,
              sendIndex: batch.sendIndex,
              turnPassed,
            }))
          ) {
            awaitingContinuation = true;
          } else if (batch.sendIndex > 1 || effStatus !== "completed") {
            const wrow = await tx.fetchone(
              `SELECT item_id FROM ${this.q} ` +
                "WHERE session_id=? AND status='waiting_continuation' AND terminal_status IS NULL LIMIT 1",
              [sid],
            );
            hasDeferredWaiting = wrow !== null;
          }
        }

        // Post-delivery self-timer silent check: if an open child woken solely by its own timer(s)
        // after previous delivery passes the turn silently with no output, settle quietly without
        // waking the parent with an empty agent_result.
        const TIMER_INPUT_ID_RE = /^timer-\d+-\d+-\d+$/;
        if (
          !awaitingContinuation &&
          !hasDeferredWaiting &&
          !isDriver &&
          routeResultKind === "agent_result" &&
          effStatus === "completed" &&
          turnPassed &&
          effFinalText.trim().length === 0 &&
          options.structuredOutput == null &&
          batch.sendIndex > 1 &&
          batch.inputRefs.length > 0 &&
          batch.inputRefs.every((ref) => TIMER_INPUT_ID_RE.test(ref.message_id))
        ) {
          routeTarget = undefined;
          routeResultKind = null;
        }

        let assistantSeq = options.resultSeq ?? null;
        let nextSeq =
          options.nextSeq != null
            ? Math.max(Math.trunc(options.nextSeq), asInt(srow.next_seq))
            : asInt(srow.next_seq);
        if (assistantSeq !== null) {
          nextSeq = Math.max(nextSeq, Math.trunc(assistantSeq) + 1);
        }

        if (effStatus !== "completed" && options.nextSeq == null) {
          const maxRow = await tx.fetchone(
            `SELECT COALESCE(MAX(seq), 0) AS max_seq FROM ${this.m} WHERE session_id=?`,
            [sid],
          );
          nextSeq = Math.max(nextSeq, asInt(maxRow?.max_seq, 0) + 1);
        }

        // Persist the assistant message even when `awaitingContinuation` is true so Send #2
        // retains Send #1's history/projections (`getResult()` stays null while `status='waiting_continuation'`).
        const slowTermMeta: Record<string, unknown> = {
          usage: options.usage ?? {},
          rounds,
        };
        if (options.structuredOutput !== undefined && options.structuredOutput !== null) {
          slowTermMeta.structured_output = options.structuredOutput;
        }
        if (effErrorCode != null) slowTermMeta.error_code = effErrorCode;
        if (effErrorDetail != null) slowTermMeta.error = effErrorDetail;
        if (
          !cancelledConcurrently &&
          !isDriver &&
          assistantSeq === null &&
          (effStatus === "completed" || effFinalText.length > 0)
        ) {
          assistantSeq = nextSeq;
          nextSeq += 1;
          attachReasoningMeta(slowTermMeta);
          await this.store.appendMessage(
            sid,
            {
              seq: assistantSeq,
              role: "assistant",
              content: effFinalText,
              meta: slowTermMeta,
              sendIndex: batch.sendIndex,
            },
            tx,
          );
        } else if (!cancelledConcurrently && !isDriver && assistantSeq !== null) {
          await patchPrePersistedAssistantMeta(tx, assistantSeq, slowTermMeta);
        }

        // Compute auto_close eligibility before building parent payload so `payload.auto_closed` is accurate.
        let autoClosed = false;
        const childSpecCfg = batch.descriptor.config?.child_spec;
        const autoCloseFlag =
          batch.descriptor.config?.auto_close === true ||
          (childSpecCfg &&
            typeof childSpecCfg === "object" &&
            !Array.isArray(childSpecCfg) &&
            (childSpecCfg as Record<string, unknown>).auto_close === true);
        const wantAutoCloseCandidate =
          effStatus === "completed" &&
          String(srow.lifecycle) === "open" &&
          !awaitingContinuation &&
          !isDriver &&
          routeTarget !== undefined &&
          routeResultKind === "agent_result" &&
          deliverToParent &&
          autoCloseFlag &&
          asInt(srow.pending_count) === 0;
        if (wantAutoCloseCandidate) {
          // Check entire linked descendant subtree (not just direct children) in 1 query
          // so an active linked grandchild under an idle linked child blocks auto_close.
          const treeCandidates = await tx.fetchall(
            `SELECT s.session_id,s.parent_session_id,s.cancel_propagation,s.lifecycle,s.execution_state,` +
              "s.wake_pending_count,s.pending_count," +
              `(SELECT 1 FROM ${this.q} q WHERE q.session_id=s.session_id ` +
              "AND q.status='waiting_continuation' AND q.terminal_status IS NULL LIMIT 1) AS has_waiting " +
              `FROM ${this.s} s WHERE s.root_session_id=? AND s.depth>?`,
            [String(srow.root_session_id), asInt(srow.depth)],
          );
          const byParent = new Map<string, Row[]>();
          for (const r of treeCandidates) {
            const pid = r.parent_session_id == null ? "" : String(r.parent_session_id);
            const list = byParent.get(pid) ?? [];
            list.push(r);
            byParent.set(pid, list);
          }
          let hasActiveLinkedDescendant = false;
          const bfsQueue: string[] = [sid];
          while (bfsQueue.length > 0 && !hasActiveLinkedDescendant) {
            const cur = bfsQueue.shift()!;
            for (const c of byParent.get(cur) ?? []) {
              if (String(c.cancel_propagation) !== "linked") continue;
              const cLc = String(c.lifecycle);
              if (cLc === "open" || cLc === "suspended") {
                const cExec = String(c.execution_state);
                if (
                  cExec === "queued" ||
                  cExec === "running" ||
                  asInt(c.wake_pending_count) > 0 ||
                  c.has_waiting != null
                ) {
                  hasActiveLinkedDescendant = true;
                  break;
                }
                bfsQueue.push(String(c.session_id));
              }
            }
          }
          const hasAfterDeliveryTimers = route?.has_timers
            ? await this.store.hasArmedAfterDeliveryTimersTx(tx, sid)
            : false;
          if (!hasActiveLinkedDescendant && !hasAfterDeliveryTimers) {
            autoClosed = true;
          }
        }

        // Design 291 Stage C: evaluate unclosed child->parent message_agent, clean tracking keys,
        // and prepare normative 3-branch AGENT_RESULT payload + rewake_quota (+0 SQL on normal sends).
        let routeDirty = false;
        let unclosedMessageAgent = false;
        let rewakeRemaining: number | "unlimited" | null = null;
        let unclosedNotice: string | null = null;
        if (route !== null && !isDriver) {
          const rawLastOut = route.last_outbound_msg_seq;
          const lastOut = typeof rawLastOut === "number" && Number.isInteger(rawLastOut) ? rawLastOut : null;
          const rawLastIn = route.last_inbound_parent_msg_seq;
          const persistedIn = typeof rawLastIn === "number" && Number.isInteger(rawLastIn) ? rawLastIn : 0;
          const lastIn = Math.max(persistedIn, batch.absorbedParentMsgSeq ?? 0);
          if (awaitingContinuation) {
            if (lastIn > persistedIn) {
              route.last_inbound_parent_msg_seq = lastIn;
              routeDirty = true;
            }
          } else {
            if (
              effStatus === "completed" &&
              !cancelledConcurrently &&
              lastOut !== null &&
              lastIn <= lastOut
            ) {
              if (prelimNextState === "queued") {
                const queuedParentReply = await tx.fetchone(
                  `SELECT 1 AS present FROM ${this.q} ` +
                    "WHERE session_id=? AND status='pending' AND kind='user' " +
                    "AND (item_id LIKE 'ma!_%' ESCAPE '!' OR item_id LIKE 'msg!_%' ESCAPE '!') " +
                    "LIMIT 1",
                  [sid],
                );
                unclosedMessageAgent = queuedParentReply === null;
              } else {
                unclosedMessageAgent = true;
              }
            }
            if (stripRewakeRouteKeys(route, effStatus === "cancelled")) {
              routeDirty = true;
            }
            if (
              unclosedMessageAgent &&
              deliverToParent &&
              routeTarget !== undefined &&
              routeResultKind === "agent_result"
            ) {
              if (autoClosed) {
                rewakeRemaining = 1;
                unclosedNotice = NOTICE_UNCLOSED_AUTO_CLOSED;
              } else if (!autoCloseFlag) {
                rewakeRemaining = "unlimited";
                unclosedNotice = NOTICE_UNCLOSED_OPEN;
              } else {
                rewakeRemaining = 1;
                unclosedNotice = NOTICE_UNCLOSED_DEFERRED;
              }
            }
          }
        }

        // Design 297 §4.1.2: Zero-DDL sync_wait suppression & six-part parent liveness guard.
        // Guard 1: When awaitingContinuation === true, settledIds = ∅ -> MUST skip the entire
        // sync_wait matching/cleanup branch and preserve route.sync_wait intact.
        // Guard 2: Normal async children have route.sync_wait == null -> 0 extra SQL.
        let suppressParentDelivery = false;
        let preLockedParentRow: Row | null | undefined;
        if (
          !awaitingContinuation &&
          route !== null &&
          Object.hasOwn(route, "sync_wait") &&
          route.sync_wait != null
        ) {
          const sw = parseSyncWaitRoute(route.sync_wait);
          if (!sw) {
            delete route.sync_wait;
            routeDirty = true;
          } else {
            const settledIds = new Set<string>(batch.inputRefs.map((r) => r.message_id));
            const waitingContRows = await tx.fetchall(
              `SELECT item_id FROM ${this.q} ` +
                "WHERE session_id=? AND status='waiting_continuation' AND terminal_status IS NULL",
              [sid],
            );
            for (const wr of waitingContRows) {
              settledIds.add(String(wr.item_id));
            }

            if (settledIds.has(sw.message_id)) {
              // This round settles sw.message_id -> always clear sync_wait.
              delete route.sync_wait;
              routeDirty = true;
              if (deliverToParent && routeTarget && routeResultKind && effectiveDeliverInputRef) {
                // Deep-first lock order: child row is already locked; lock parent row second.
                preLockedParentRow = await lockSessionRow(tx, this.s, routeTarget.session_id);
                const dbNowRow = await tx.fetchone(`SELECT ${now} AS db_now`);
                const dbNow = asInt(dbNowRow?.db_now, Date.now());
                const parentAlive =
                  preLockedParentRow !== null &&
                  String(preLockedParentRow.lifecycle) === "open" &&
                  String(preLockedParentRow.execution_state) === "running" &&
                  asInt(preLockedParentRow.owner_epoch) === sw.parent_owner_epoch &&
                  asInt(preLockedParentRow.owner_lease_until_ms) > dbNow &&
                  asInt(preLockedParentRow.cancel_seq) === sw.parent_cancel_seq;
                if (parentAlive) {
                  suppressParentDelivery = true;
                }
              }
            } else {
              // Check whether sw.message_id belongs to a queued subsequent waking synchronous request.
              const swRow = await tx.fetchone(
                `SELECT status, wake, terminal_status, delivered_send_index FROM ${this.q} WHERE session_id=? AND item_id=?`,
                [sid, sw.message_id],
              );
              const swStillActive = this.isQRowActive(swRow, "idle", batch.sendIndex);
              if (!swStillActive) {
                delete route.sync_wait;
                routeDirty = true;
              }
            }
          }
        }

        // Atomic parent result delivery (same transaction!)
        let deliveredRef: InputRef | null = null;
        let deliveryError: string | null = null;
        if (
          !awaitingContinuation &&
          !suppressParentDelivery &&
          deliverToParent &&
          routeTarget &&
          routeResultKind &&
          effectiveDeliverInputRef
        ) {
          const resItemId = resultMessageId(
            batch.target,
            effectiveDeliverInputRef,
            batch.sendIndex,
            routeResultKind,
          );
          const parentRow =
            preLockedParentRow !== undefined
              ? preLockedParentRow
              : await lockSessionRow(tx, this.s, routeTarget.session_id);
          const parentLc = parentRow ? String(parentRow.lifecycle) : "";
          if (
            parentRow &&
            (parentLc === "open" || parentLc === "suspended") &&
            String(parentRow.tenant_id) === batch.tenantId
          ) {
            const existingRes = await tx.fetchone(
              `SELECT id FROM ${this.q} WHERE session_id=? AND item_id=?`,
              [routeTarget.session_id, resItemId],
            );
            if (existingRes) {
              deliveredRef = createInputRef(routeTarget.store_id, routeTarget.session_id, resItemId);
            } else {
              const isSubtreeCancel = String(effCancelBy ?? srow.cancel_by ?? "") === "subtree";
              const isWorkflowNodeResult = routeResultKind === "workflow_node_result";
              const wakeInt = isSubtreeCancel || isWorkflowNodeResult || parentLc !== "open" ? 0 : 1;
              const payload: Record<string, unknown> = {
                child_target: batch.target,
                input_ref: effectiveDeliverInputRef,
                status: effStatus,
                send_index: batch.sendIndex,
                result_seq: assistantSeq,
                final_text: effFinalText,
                structured_output: effStructuredOutput ?? null,
                usage: options.usage ?? {},
                error: effErrorDetail,
                error_code: effErrorCode,
                cancel_by: effCancelBy,
                auto_closed: autoClosed,
                ...(unclosedMessageAgent && unclosedNotice !== null
                  ? {
                      unclosed_message_agent: true,
                      rewake_remaining: rewakeRemaining,
                      notice: unclosedNotice,
                    }
                  : {}),
              };
              const cleanPayload = stripNulDeep(payload);
              const content = canonicalJson(cleanPayload);
              const meta = canonicalJson({ accepted_protocol: PROTOCOL_VERSION });
              const contentBytes = Buffer.byteLength(content, "utf8") + Buffer.byteLength(meta, "utf8");
              if (
                asInt(parentRow.pending_count) + 1 > this.hardPendingLimit ||
                asInt(parentRow.pending_bytes) + contentBytes > this.inboxByteLimit
              ) {
                deliveryError = "parent_inbox_full";
                autoClosed = false;
              } else {
                const reqHash = requestHash(routeTarget, cleanPayload, "normal");
                const newParentVer = asInt(parentRow.inbox_version) + 1;
                const flipQueued =
                  parentLc === "open" && String(parentRow.execution_state) === "idle" && wakeInt === 1;

                await tx.execute(
                  `UPDATE ${this.s} SET inbox_version=?,wake_inbox_seq=wake_inbox_seq+?,` +
                    "wake_pending_count=wake_pending_count+?,pending_count=pending_count+1," +
                    "pending_bytes=pending_bytes+?," +
                    `execution_state=CASE WHEN ?=1 THEN 'queued' ELSE execution_state END,updated_at=${now} ` +
                    "WHERE session_id=?",
                  [newParentVer, wakeInt, wakeInt, contentBytes, flipQueued ? 1 : 0, routeTarget.session_id],
                );
                await tx.execute(
                  `INSERT INTO ${this.q} (` +
                    "session_id,item_id,inbox_version,kind,priority,wake,status," +
                    "content_json,content_bytes,meta_json,request_hash,result_kind,created_at" +
                    `) VALUES (?,?,?,?,'normal',?,'pending',?,?,?,?,?,${now})`,
                  [
                    routeTarget.session_id,
                    resItemId,
                    newParentVer,
                    routeResultKind,
                    wakeInt,
                    content,
                    contentBytes,
                    meta,
                    reqHash,
                    routeResultKind,
                  ],
                );
                deliveredRef = createInputRef(routeTarget.store_id, routeTarget.session_id, resItemId);
              }
            }
          } else {
            deliveryError = "parent_session_unavailable";
            autoClosed = false;
          }
        } else if (!suppressParentDelivery) {
          autoClosed = false;
        }

        if (awaitingContinuation) {
          await tx.execute(
            `UPDATE ${this.q} SET status='waiting_continuation' ` +
              "WHERE session_id=? AND delivered_send_index=? AND status='delivered' AND terminal_status IS NULL",
            [sid, batch.sendIndex],
          );
        } else if (
          !(
            this.db.dialect === "mysql" &&
            !routeTarget &&
            !isDriver &&
            !turnPassed &&
            options.resultSeq == null &&
            isHappyRootComplete &&
            !cancelledConcurrently &&
            deliveryError === null
          )
        ) {
          const resultJsonStr =
            effStructuredOutput !== undefined && effStructuredOutput !== null
              ? canonicalJson(stripNulDeep(effStructuredOutput))
              : null;
          await tx.execute(
            `UPDATE ${this.q} SET status='delivered',terminal_status=?,cancel_by=?,result_seq=?,result_send_index=?,` +
              `result_json=?,error_code=?,error_detail=?,result_delivery_error=?,completed_at=${now} ` +
              "WHERE session_id=? AND status IN ('delivered','waiting_continuation') AND terminal_status IS NULL " +
              "AND (delivered_send_index=? OR status='waiting_continuation')",
            [
              effStatus,
              effCancelBy,
              assistantSeq,
              batch.sendIndex,
              resultJsonStr,
              stripNulString(effErrorCode),
              stripNulString(effErrorDetail),
              deliveryError,
              sid,
              batch.sendIndex,
            ],
          );
        }

        // Persist projections even when suspending in awaitingContinuation so Send #2 retains Send #1 context.
        if (options.projection && !cancelledConcurrently) {
          await insertProjectionBatch(tx, options.projection);
        }
        const updateFoldStats = !cancelledConcurrently && options.projection?.foldStatsJson !== undefined;
        const foldSetSql = updateFoldStats ? "fold_stats_json=?," : "";

        // For workflow_driver sessions, drain any settled leaf `workflow_node_result` inbox rows
        // delivered while this turn awaited leaves so driver cleanly returns to `idle` (eligible for resume_run).
        let pendingCountDelta = 0;
        let pendingBytesDelta = 0;
        let wakePendingDelta = 0;
        if (isDriver) {
          const staleNodeRows = await tx.fetchall(
            `SELECT content_bytes, wake FROM ${this.q} ` +
              "WHERE session_id=? AND status='pending' AND kind='workflow_node_result'",
            [sid],
          );
          if (staleNodeRows.length > 0) {
            for (const r of staleNodeRows) {
              pendingCountDelta += 1;
              pendingBytesDelta += asInt(r.content_bytes);
              wakePendingDelta += asInt(r.wake) ? 1 : 0;
            }
            await tx.execute(
              `UPDATE ${this.q} SET status='delivered',terminal_status='completed',` +
                `delivered_send_index=?,result_send_index=?,completed_at=${now} ` +
                "WHERE session_id=? AND status='pending' AND kind='workflow_node_result'",
              [batch.sendIndex, batch.sendIndex, sid],
            );
          }
        }

        // Grant or clear rewake_quota atomically in the ownership-release UPDATE (+0 extra SQL).
        if (deliveryError !== null) {
          rewakeRemaining = null;
          if (route !== null && Object.hasOwn(route, "rewake_quota")) {
            delete route.rewake_quota;
            routeDirty = true;
          }
        } else if (autoClosed && deliveredRef !== null && route !== null) {
          if (unclosedMessageAgent) {
            route.rewake_quota = 1;
            routeDirty = true;
          } else if (Object.hasOwn(route, "rewake_quota")) {
            delete route.rewake_quota;
            routeDirty = true;
          }
        }

        // Release ownership
        const remainingPendingCount = Math.max(0, asInt(srow.pending_count) - pendingCountDelta);
        const remainingPendingBytes = Math.max(0, asInt(srow.pending_bytes) - pendingBytesDelta);
        const remainingWakePending = Math.max(0, asInt(srow.wake_pending_count) - wakePendingDelta);
        const nextExecState: ExecutionState =
          !autoClosed && String(srow.lifecycle) === "open" && remainingWakePending > 0 ? "queued" : "idle";
        const lifecycleSql = autoClosed
          ? "lifecycle='closed',pending_count=0,pending_bytes=0,"
          : pendingCountDelta > 0
            ? "pending_count=?,pending_bytes=?,wake_pending_count=?,"
            : "";
        const routeSetSql = routeDirty && route !== null ? "result_route_json=?," : "";
        const relParams: (string | number | null)[] = [nextExecState, nextSeq];
        if (!autoClosed && pendingCountDelta > 0) {
          relParams.push(remainingPendingCount, remainingPendingBytes, remainingWakePending);
        }
        if (routeDirty && route !== null) {
          relParams.push(canonicalJson(route));
        }
        if (updateFoldStats) relParams.push(options.projection!.foldStatsJson ?? null);
        relParams.push(sid, batch.ownerEpoch);

        const updated = await tx.execute(
          `UPDATE ${this.s} SET execution_state=?,owner_node_id=NULL,owner_boot_id=NULL,` +
            `owner_lease_until_ms=NULL,next_seq=?,${lifecycleSql}${routeSetSql}${foldSetSql}updated_at=${now} ` +
            "WHERE session_id=? AND execution_state='running' AND owner_epoch=?",
          relParams,
        );
        if (updated === 0) {
          throw new SessionLeaseLost(sid);
        }
        if (autoClosed && asInt(srow.pending_count) > 0) {
          await tx.execute(
            `UPDATE ${this.q} SET status='void',terminal_status='cancelled',cancel_by='removed',` +
              `error_code='session_closed',completed_at=${now} WHERE session_id=? AND status='pending'`,
            [sid],
          );
        }

        // Auto-cancel leftover in-task timers on terminal delivery or auto_close
        if (!awaitingContinuation && (route?.has_timers || autoClosed)) {
          await this.store.cancelSessionTimersTx(tx, [sid], {
            keepAfterDelivery: effStatus === "completed" && !autoClosed && deliveryError === null,
          });
        }

        // Authoritative event_subscriptions from the locked session row (+0 SQL, Design 290 §3.4).
        let finalEventSubscriptions: readonly Record<string, unknown>[] | undefined;
        if (String(srow.session_kind) === "agent" && srow.descriptor_json) {
          try {
            const liveDesc = JSON.parse(String(srow.descriptor_json)) as { config?: Record<string, unknown> };
            const liveCfg = liveDesc.config;
            if (liveCfg && !("workflow_node" in liveCfg) && Array.isArray(liveCfg.event_subscriptions)) {
              finalEventSubscriptions = liveCfg.event_subscriptions as Record<string, unknown>[];
            } else {
              finalEventSubscriptions = [];
            }
          } catch {
            finalEventSubscriptions = [];
          }
        }

        return {
          executionState: nextExecState,
          effectiveStatus: effStatus,
          awaitingContinuation,
          resultRef: deliveredRef,
          resultSeq: assistantSeq,
          sendIndex: batch.sendIndex,
          autoClosed,
          unclosedMessageAgent,
          rewakeRemaining,
          ...(finalEventSubscriptions !== undefined ? { eventSubscriptions: finalEventSubscriptions } : {}),
        };
      });

    let finalResult!: FinalBatch;
    for (let attempt = 0; attempt < 4; attempt++) {
      try {
        finalResult = await runFinalTx();
        break;
      } catch (err) {
        if (isDeadlockError(err) && attempt < 3) continue;
        throw err;
      }
    }

    // Cascade-close idle linked descendants in a dedicated post-commit deep-first transaction
    // (Design 217: never lock child -> parent -> grandchild inside final()'s transaction!).
    if (finalResult.autoClosed) {
      await this.closeIdleLinkedDescendantsDeepFirst(sid).catch(() => {});
    }

    return finalResult;
  }

  private async closeIdleLinkedDescendantsDeepFirst(parentSid: string): Promise<void> {
    const now = nowSql(this.db.dialect);
    for (let attempt = 0; attempt < 4; attempt++) {
      try {
        await this.db.transaction(async (tx) => {
          const parentRow = await this.store.getSession(parentSid, tx);
          if (!parentRow || String(parentRow.lifecycle) !== "closed") return;
          const treeRows = await tx.fetchall(
            `SELECT session_id,parent_session_id,depth,cancel_propagation,lifecycle,execution_state,wake_pending_count,result_route_json ` +
              `FROM ${this.s} WHERE root_session_id=? AND depth>? ORDER BY depth ASC, session_id ASC`,
            [String(parentRow.root_session_id), asInt(parentRow.depth)],
          );
          const byParent = new Map<string, Row[]>();
          for (const r of treeRows) {
            const pid = r.parent_session_id == null ? "" : String(r.parent_session_id);
            const list = byParent.get(pid) ?? [];
            list.push(r);
            byParent.set(pid, list);
          }
          const targets: {
            sid: string;
            depth: number;
            expectedParentSid: string;
            closedQuotaOnly: boolean;
          }[] = [];
          const queue = [parentSid];
          while (queue.length > 0) {
            const cur = queue.shift()!;
            for (const c of byParent.get(cur) ?? []) {
              if (String(c.cancel_propagation) !== "linked") continue;
              const lc = String(c.lifecycle);
              const cSid = String(c.session_id);
              if (lc === "open" || lc === "suspended") {
                targets.push({
                  sid: cSid,
                  depth: asInt(c.depth),
                  expectedParentSid: cur,
                  closedQuotaOnly: false,
                });
                queue.push(cSid);
              } else if (lc === "closed") {
                const cRoute = tryParseOptionalJson<Record<string, unknown>>(c.result_route_json);
                if (hasRewakeOrTrackingKeys(cRoute)) {
                  targets.push({
                    sid: cSid,
                    depth: asInt(c.depth),
                    expectedParentSid: cur,
                    closedQuotaOnly: true,
                  });
                }
                // Penetrate closed linked intermediate nodes so nested revivable descendants are cleared too.
                queue.push(cSid);
              }
            }
          }
          if (targets.length === 0) return;
          // Deep-first lock order: depth DESC, session_id ASC
          targets.sort((a, b) =>
            b.depth !== a.depth ? b.depth - a.depth : a.sid < b.sid ? -1 : a.sid > b.sid ? 1 : 0,
          );
          const closedSids: string[] = [];
          const unclosedParents = new Set<string>();
          for (const t of targets) {
            const crow = await lockSessionRow(tx, this.s, t.sid);
            if (!crow) continue;
            const lc = String(crow.lifecycle);
            const actualParent = crow.parent_session_id == null ? "" : String(crow.parent_session_id);
            // Re-verify ancestry under lock (guards against concurrent rebind_children).
            if (actualParent !== t.expectedParentSid) {
              if (!t.closedQuotaOnly) unclosedParents.add(t.expectedParentSid);
              continue;
            }
            if (lc === "closed") {
              const stripped = stripRewakeRouteJson(crow.result_route_json, true);
              if (stripped.changed) {
                await tx.execute(
                  `UPDATE ${this.s} SET result_route_json=?,updated_at=${now} WHERE session_id=?`,
                  [stripped.nextJson, t.sid],
                );
              }
              continue;
            }
            // Never close a linked parent above an active/unclosed linked descendant.
            if (unclosedParents.has(t.sid)) {
              unclosedParents.add(t.expectedParentSid);
              continue;
            }
            const basicIdle =
              (lc === "open" || lc === "suspended") &&
              String(crow.cancel_propagation) === "linked" &&
              String(crow.execution_state) === "idle" &&
              asInt(crow.wake_pending_count) === 0;
            if (!basicIdle) {
              if (lc === "open" || lc === "suspended") {
                unclosedParents.add(t.expectedParentSid);
              }
              continue;
            }
            // Never close a descendant waiting on async continuations or newly spawned linked children.
            const waitingRow = await tx.fetchone(
              `SELECT 1 AS ok FROM ${this.q} ` +
                "WHERE session_id=? AND status='waiting_continuation' AND terminal_status IS NULL LIMIT 1",
              [t.sid],
            );
            const openLinkedChild = await tx.fetchone(
              `SELECT session_id FROM ${this.s} ` +
                "WHERE parent_session_id=? AND cancel_propagation='linked' " +
                "AND lifecycle IN ('open','suspended') LIMIT 1",
              [t.sid],
            );
            if (waitingRow !== null || openLinkedChild !== null) {
              unclosedParents.add(t.expectedParentSid);
              continue;
            }
            const stripped = stripRewakeRouteJson(crow.result_route_json, true);
            if (stripped.changed) {
              await tx.execute(
                `UPDATE ${this.s} SET lifecycle='closed',pending_count=0,pending_bytes=0,result_route_json=?,updated_at=${now} WHERE session_id=?`,
                [stripped.nextJson, t.sid],
              );
            } else {
              await tx.execute(
                `UPDATE ${this.s} SET lifecycle='closed',pending_count=0,pending_bytes=0,updated_at=${now} WHERE session_id=?`,
                [t.sid],
              );
            }
            if (asInt(crow.pending_count) > 0) {
              await tx.execute(
                `UPDATE ${this.q} SET status='void',terminal_status='cancelled',cancel_by='removed',` +
                  `error_code='session_closed',completed_at=${now} WHERE session_id=? AND status='pending'`,
                [t.sid],
              );
            }
            closedSids.push(t.sid);
          }
          if (closedSids.length > 0) {
            await this.store.cancelSessionTimersTx(tx, closedSids, { keepAfterDelivery: false });
          }
        });
        return;
      } catch (err) {
        if (isDeadlockError(err) && attempt < 3) continue;
        throw err;
      }
    }
  }

  async cancel(
    ref: TargetRef | InputRef,
    options: {
      actor: TrustedActor;
      scope?: "self" | "subtree";
      reason?: string;
      cancelBy?: string | null;
      onlyLinked?: boolean;
    },
  ): Promise<Receipt> {
    const scope = options.scope ?? "self";
    if (scope !== "self" && scope !== "subtree") {
      throw new RuntimeRequestError("invalid_options", "scope");
    }
    const isInputRef = "message_id" in ref;
    if (isInputRef && scope === "subtree") {
      throw new RuntimeRequestError("invalid_options", "InputRef subtree");
    }
    const target = createTargetRef(ref.store_id, ref.session_id);
    this.checkStore(target);
    const reason = options.reason ?? "cancelled";
    const cancelBy = options.cancelBy ?? (options.actor.session_id !== null ? "agent" : "user");
    const onlyLinked = options.onlyLinked ?? true;
    const now = nowSql(this.db.dialect);

    for (let attempt = 0; attempt < 6; attempt++) {
      try {
        return await this.db.transaction(async (tx) => {
          const rootRow = await this.store.getSession(target.session_id, tx);
          if (!rootRow) throw new RuntimeRequestError("not_found");
          await this.authorizeRow(tx, rootRow, options.actor);

          // Single InputRef cancellation: target ONLY the specific item_id.
          if (isInputRef) {
            const srow = await lockSessionRow(tx, this.s, target.session_id);
            if (!srow) throw new RuntimeRequestError("not_found");
            const qrow = await tx.fetchone(
              `SELECT id,status,terminal_status,wake,content_bytes,delivered_send_index ` +
                `FROM ${this.q} WHERE session_id=? AND item_id=?`,
              [target.session_id, ref.message_id],
            );
            if (!qrow) throw new RuntimeRequestError("not_found");

            let stateStr: string;
            if (String(qrow.status) === "pending") {
              await tx.execute(
                `UPDATE ${this.q} SET status='void',terminal_status='cancelled',cancel_by=?,` +
                  `error_code='cancelled',error_detail=?,completed_at=${now} WHERE id=? AND status='pending'`,
                [cancelBy, reason, asInt(qrow.id)],
              );
              const newPending = Math.max(0, asInt(srow.pending_count) - 1);
              const newWake = Math.max(0, asInt(srow.wake_pending_count) - asInt(qrow.wake));
              const newBytes = Math.max(0, asInt(srow.pending_bytes) - asInt(qrow.content_bytes));
              const nextExec =
                String(srow.execution_state) === "queued" && newWake === 0
                  ? "idle"
                  : String(srow.execution_state);
              await tx.execute(
                `UPDATE ${this.s} SET execution_state=?,pending_count=?,wake_pending_count=?,pending_bytes=?,` +
                  `updated_at=${now} WHERE session_id=?`,
                [nextExec, newPending, newWake, newBytes, target.session_id],
              );
              stateStr = "cancelled";
            } else if (
              String(qrow.status) === "waiting_continuation" &&
              qrow.terminal_status == null &&
              String(srow.execution_state) !== "running"
            ) {
              await tx.execute(
                `UPDATE ${this.q} SET status='delivered',terminal_status='cancelled',cancel_by=?,` +
                  `result_send_index=COALESCE(delivered_send_index, 1),` +
                  `error_code='cancelled',error_detail=?,completed_at=${now} ` +
                  "WHERE id=? AND status='waiting_continuation' AND terminal_status IS NULL",
                [cancelBy, reason, asInt(qrow.id)],
              );
              stateStr = "cancelled";
            } else if (
              String(qrow.status) === "delivered" &&
              qrow.terminal_status == null &&
              String(srow.execution_state) === "running" &&
              asNullableInt(qrow.delivered_send_index) === asInt(srow.send_index)
            ) {
              await tx.execute(
                `UPDATE ${this.s} SET cancel_seq=cancel_seq+1,cancel_by=?,cancel_reason=?,updated_at=${now} ` +
                  "WHERE session_id=?",
                [cancelBy, reason, target.session_id],
              );
              stateStr = "cancel_requested";
            } else {
              stateStr = qrow.terminal_status != null ? String(qrow.terminal_status) : String(qrow.status);
            }

            return {
              input_ref: ref,
              target,
              message_id: ref.message_id,
              newly_accepted: false,
              state: stateStr,
              send_index: asNullableInt(qrow.delivered_send_index),
              notification: "not_needed",
              reason,
            };
          }

          // Collect ONLY true descendants of target.session_id (never sibling branches!)
          // and respect cancel_propagation='independent' (except workflow_driver).
          // Strict Design 217 deep-first lock order: include any intermediate route parents
          // (depth > targetDepth) referenced by active descendants BEFORE locking target so
          // parent notifications never invert lock order (D+2 -> D -> D+1).
          const cancelOrder: string[] = [];
          const lockCandidates: { sid: string; depth: number; cancel: boolean }[] = [];
          if (scope === "subtree") {
            const targetDepth = asInt(rootRow.depth);
            const treeRows = await tx.fetchall(
              `SELECT session_id,parent_session_id,depth,session_kind,cancel_propagation,execution_state,result_route_json ` +
                `FROM ${this.s} WHERE root_session_id=? AND depth>? ORDER BY depth ASC, session_id ASC`,
              [String(rootRow.root_session_id), targetDepth],
            );
            const byParent = new Map<string, Row[]>();
            const depthBySid = new Map<string, number>();
            for (const r of treeRows) {
              const rSid = String(r.session_id);
              depthBySid.set(rSid, asInt(r.depth));
              const pid = r.parent_session_id == null ? "" : String(r.parent_session_id);
              const list = byParent.get(pid) ?? [];
              list.push(r);
              byParent.set(pid, list);
            }
            const queue: string[] = [target.session_id];
            const allReachable: {
              sid: string;
              depth: number;
              execState: string;
              hasRewakeKeys: boolean;
              routeTargetSid: string | null;
            }[] = [];
            while (queue.length > 0) {
              const parentSid = queue.shift()!;
              for (const child of byParent.get(parentSid) ?? []) {
                const cSid = String(child.session_id);
                const prop = String(child.cancel_propagation);
                const isWfDriver = String(child.session_kind) === "workflow_driver";
                if (onlyLinked && prop === "independent" && !isWfDriver) {
                  continue;
                }
                queue.push(cSid);
                const cRoute = tryParseOptionalJson<Record<string, unknown>>(child.result_route_json);
                const rt = cRoute?.target as Record<string, unknown> | undefined;
                const rtSid = typeof rt?.session_id === "string" ? rt.session_id : null;
                allReachable.push({
                  sid: cSid,
                  depth: asInt(child.depth),
                  execState: String(child.execution_state),
                  hasRewakeKeys: hasRewakeOrTrackingKeys(cRoute),
                  routeTargetSid: rtSid,
                });
              }
            }
            // Include queued/running descendants, closed/idle descendants holding revivable rewake keys,
            // and idle descendants holding waiting_continuation rows or armed/firing timers.
            const idleSids = allReachable
              .filter((d) => d.execState !== "queued" && d.execState !== "running" && !d.hasRewakeKeys)
              .map((d) => d.sid);
            const suspendedWithWaits = new Set<string>();
            if (idleSids.length > 0) {
              const ph = idleSids.map(() => "?").join(",");
              const wRows = await tx.fetchall(
                `SELECT DISTINCT session_id FROM ${this.q} ` +
                  `WHERE session_id IN (${ph}) AND status='waiting_continuation' AND terminal_status IS NULL`,
                idleSids,
              );
              for (const wr of wRows) suspendedWithWaits.add(String(wr.session_id));

              const timerPrefix =
                tx.dialect === "postgres"
                  ? "state_key LIKE 'timer:%'"
                  : "state_key >= 'timer:' AND state_key < 'timer;'";
              const statusExpr =
                tx.dialect === "postgres"
                  ? `(CASE WHEN ${timerPrefix} THEN (value_json::jsonb)->>'status' END)`
                  : tx.dialect === "mysql"
                    ? `(CASE WHEN ${timerPrefix} THEN JSON_UNQUOTE(JSON_EXTRACT(value_json, '$.status')) END)`
                    : `(CASE WHEN ${timerPrefix} THEN json_extract(value_json, '$.status') END)`;
              const tRows = await tx.fetchall(
                `SELECT DISTINCT session_id FROM ${this.store.t.session_runtime_state} ` +
                  `WHERE session_id IN (${ph}) AND ${timerPrefix} AND ${statusExpr} IN ('armed','firing')`,
                idleSids,
              );
              for (const tr of tRows) suspendedWithWaits.add(String(tr.session_id));
            }
            const activeDescendants = allReachable.filter(
              (d) =>
                d.execState === "queued" ||
                d.execState === "running" ||
                d.hasRewakeKeys ||
                suspendedWithWaits.has(d.sid),
            );
            const activeSidSet = new Set(activeDescendants.map((d) => d.sid));
            const extraParents = new Map<string, number>();
            for (const d of activeDescendants) {
              const rtSid = d.routeTargetSid;
              if (rtSid && rtSid !== target.session_id && !activeSidSet.has(rtSid)) {
                const rtDepth = depthBySid.get(rtSid);
                if (rtDepth !== undefined && rtDepth > targetDepth) {
                  extraParents.set(rtSid, rtDepth);
                }
              }
              lockCandidates.push({ sid: d.sid, depth: d.depth, cancel: true });
            }
            for (const [pSid, pDepth] of extraParents.entries()) {
              lockCandidates.push({ sid: pSid, depth: pDepth, cancel: false });
            }
            lockCandidates.sort((a, b) =>
              b.depth !== a.depth ? b.depth - a.depth : a.sid < b.sid ? -1 : a.sid > b.sid ? 1 : 0,
            );
          }
          lockCandidates.push({ sid: target.session_id, depth: asInt(rootRow.depth), cancel: true });

          const lockedRows = new Map<string, Row>();
          for (const item of lockCandidates) {
            const srow = await lockSessionRow(tx, this.s, item.sid);
            if (srow) {
              lockedRows.set(item.sid, srow);
            }
            if (item.cancel) {
              cancelOrder.push(item.sid);
            }
          }

          let targetState = "cancelled";
          const cancelledRunningSessionIds: string[] = [];
          const voidedWorkflowDriverIds: string[] = [];
          const cancelOrderSet = new Set(cancelOrder);
          const pendingParentNotifications: {
            childSid: string;
            childTarget: TargetRef;
            tenantId: string;
            sendIndex: number;
            routeTarget: TargetRef;
            routeResultKind: ResultKind;
            routeInputRef: InputRef;
            effCancelBy: string;
          }[] = [];

          for (const sid of cancelOrder) {
            const srow = lockedRows.get(sid);
            if (!srow) continue;
            const effCancelBy = sid === target.session_id ? cancelBy : "subtree";
            const voided = await tx.execute(
              `UPDATE ${this.q} SET status='void',terminal_status='cancelled',cancel_by=?,` +
                `error_code='cancelled',error_detail=?,completed_at=${now} ` +
                "WHERE session_id=? AND status='pending'",
              [effCancelBy, reason, sid],
            );
            const execState = String(srow.execution_state);
            const strippedRoute = stripRewakeRouteJson(srow.result_route_json, true);
            if (execState === "running") {
              if (strippedRoute.changed) {
                await tx.execute(
                  `UPDATE ${this.s} SET cancel_seq=cancel_seq+1,cancel_by=?,cancel_reason=?,` +
                    `pending_count=0,wake_pending_count=0,pending_bytes=0,result_route_json=?,updated_at=${now} WHERE session_id=?`,
                  [effCancelBy, reason, strippedRoute.nextJson, sid],
                );
              } else {
                await tx.execute(
                  `UPDATE ${this.s} SET cancel_seq=cancel_seq+1,cancel_by=?,cancel_reason=?,` +
                    `pending_count=0,wake_pending_count=0,pending_bytes=0,updated_at=${now} WHERE session_id=?`,
                  [effCancelBy, reason, sid],
                );
              }
              cancelledRunningSessionIds.push(sid);
              if (sid === target.session_id) targetState = "cancel_requested";
            } else {
              const settledWaiting = await tx.execute(
                `UPDATE ${this.q} SET status='delivered',terminal_status='cancelled',cancel_by=?,` +
                  `result_send_index=COALESCE(delivered_send_index, 1),` +
                  `error_code='cancelled',error_detail=?,completed_at=${now} ` +
                  "WHERE session_id=? AND status='waiting_continuation' AND terminal_status IS NULL",
                [effCancelBy, reason, sid],
              );
              let nextRouteJson = strippedRoute.changed ? strippedRoute.nextJson : null;
              let routeChanged = strippedRoute.changed;
              if (voided > 0 || settledWaiting > 0) {
                const parsedRouteForSw = tryParseOptionalJson<Record<string, unknown>>(
                  routeChanged ? nextRouteJson : srow.result_route_json,
                );
                if (parsedRouteForSw && Object.hasOwn(parsedRouteForSw, "sync_wait")) {
                  delete parsedRouteForSw.sync_wait;
                  nextRouteJson = canonicalJson(parsedRouteForSw);
                  routeChanged = true;
                }
              }
              if (routeChanged) {
                await tx.execute(
                  `UPDATE ${this.s} SET execution_state='idle',cancel_seq=cancel_seq+1,cancel_by=?,cancel_reason=?,` +
                    `pending_count=0,wake_pending_count=0,pending_bytes=0,result_route_json=?,updated_at=${now} WHERE session_id=?`,
                  [effCancelBy, reason, nextRouteJson, sid],
                );
              } else {
                await tx.execute(
                  `UPDATE ${this.s} SET execution_state='idle',cancel_seq=cancel_seq+1,cancel_by=?,cancel_reason=?,` +
                    `pending_count=0,wake_pending_count=0,pending_bytes=0,updated_at=${now} WHERE session_id=?`,
                  [effCancelBy, reason, sid],
                );
              }
              if (String(srow.session_kind) === "workflow_driver" && (voided > 0 || settledWaiting > 0)) {
                const wfRunId =
                  srow.start_input_message_id == null ? sid : String(srow.start_input_message_id);
                const runKey = `workflow:run:${wfRunId}`;
                const existingDoc = await this.store.getRuntimeState<Record<string, unknown>>(
                  sid,
                  runKey,
                  tx,
                );
                if (existingDoc && existingDoc.aggregate_delivered !== true) {
                  await this.store.putRuntimeState(
                    sid,
                    runKey,
                    {
                      ...existingDoc,
                      status: "cancelled",
                      cancel_by: effCancelBy,
                      result: {
                        run_id: wfRunId,
                        status: "cancelled",
                        results: {},
                        final: null,
                        errors: [reason],
                        cancel_by: effCancelBy,
                      },
                      aggregate_delivered: true,
                    },
                    tx,
                  );
                  voidedWorkflowDriverIds.push(sid);
                }
              }
              if (sid === target.session_id) {
                targetState = voided > 0 || settledWaiting > 0 ? "cancelled" : "idle";
              }
              if (settledWaiting > 0 && srow.result_route_json != null) {
                const route = tryParseOptionalJson<Record<string, unknown>>(srow.result_route_json);
                const routeTarget = route?.target as TargetRef | undefined;
                const routeResultKind = route?.result_kind as ResultKind | undefined;
                const routeInputRef = route?.input_ref as InputRef | undefined;
                if (
                  routeTarget &&
                  routeResultKind &&
                  routeInputRef &&
                  !cancelOrderSet.has(routeTarget.session_id)
                ) {
                  pendingParentNotifications.push({
                    childSid: sid,
                    childTarget: createTargetRef(this.store.storeId, sid),
                    tenantId: String(srow.tenant_id),
                    sendIndex: Math.max(1, asInt(srow.send_index, 1)),
                    routeTarget,
                    routeResultKind,
                    routeInputRef,
                    effCancelBy,
                  });
                }
              }
            }
          }

          // Deliver cancelled result to parents outside the cancelled set so parents never hang waiting.
          // Any intermediate parent deeper than target was already locked deep-first in lockedRows.
          // Pre-lock any outer parents in deterministic session_id order and keep lockedRows updated
          // after each delivery so multiple notifications to the same parent preserve monotonic inbox_version
          // and accurate pending_count / pending_bytes enforcement.
          const outerParentSids = [
            ...new Set(
              pendingParentNotifications
                .map((n) => n.routeTarget.session_id)
                .filter((sid) => !lockedRows.has(sid)),
            ),
          ].sort();
          for (const outerSid of outerParentSids) {
            const fetched = await lockSessionRow(tx, this.s, outerSid);
            if (fetched) {
              lockedRows.set(outerSid, fetched);
            }
          }
          for (const notif of pendingParentNotifications) {
            const parentRow = lockedRows.get(notif.routeTarget.session_id);
            const parentLc = parentRow ? String(parentRow.lifecycle) : "";
            if (
              !parentRow ||
              (parentLc !== "open" && parentLc !== "suspended") ||
              String(parentRow.tenant_id) !== notif.tenantId
            ) {
              continue;
            }
            const resItemId = resultMessageId(
              notif.childTarget,
              notif.routeInputRef,
              notif.sendIndex,
              notif.routeResultKind,
            );
            const exists = await tx.fetchone(`SELECT id FROM ${this.q} WHERE session_id=? AND item_id=?`, [
              notif.routeTarget.session_id,
              resItemId,
            ]);
            if (exists) continue;
            const wakeInt =
              notif.effCancelBy === "subtree" ||
              notif.routeResultKind === "workflow_node_result" ||
              parentLc !== "open"
                ? 0
                : 1;
            const payload = {
              child_target: notif.childTarget,
              input_ref: notif.routeInputRef,
              status: "cancelled",
              send_index: notif.sendIndex,
              result_seq: null,
              final_text: "",
              structured_output: null,
              usage: {},
              error: reason,
              error_code: "cancelled",
              cancel_by: notif.effCancelBy,
              auto_closed: false,
            };
            const cleanCancelPayload = stripNulDeep(payload);
            const content = canonicalJson(cleanCancelPayload);
            const meta = canonicalJson({ accepted_protocol: PROTOCOL_VERSION });
            const contentBytes = Buffer.byteLength(content, "utf8") + Buffer.byteLength(meta, "utf8");
            if (
              asInt(parentRow.pending_count) + 1 > this.hardPendingLimit ||
              asInt(parentRow.pending_bytes) + contentBytes > this.inboxByteLimit
            ) {
              continue;
            }
            const reqHash = requestHash(notif.routeTarget, cleanCancelPayload, "normal");
            const newParentVer = asInt(parentRow.inbox_version) + 1;
            const flipQueued =
              parentLc === "open" && String(parentRow.execution_state) === "idle" && wakeInt === 1;
            await tx.execute(
              `UPDATE ${this.s} SET inbox_version=?,wake_inbox_seq=wake_inbox_seq+?,` +
                "wake_pending_count=wake_pending_count+?,pending_count=pending_count+1," +
                "pending_bytes=pending_bytes+?," +
                `execution_state=CASE WHEN ?=1 THEN 'queued' ELSE execution_state END,updated_at=${now} ` +
                "WHERE session_id=?",
              [
                newParentVer,
                wakeInt,
                wakeInt,
                contentBytes,
                flipQueued ? 1 : 0,
                notif.routeTarget.session_id,
              ],
            );
            await tx.execute(
              `INSERT INTO ${this.q} (` +
                "session_id,item_id,inbox_version,kind,priority,wake,status," +
                "content_json,content_bytes,meta_json,request_hash,result_kind,created_at" +
                `) VALUES (?,?,?,?,'normal',?,'pending',?,?,?,?,?,${now})`,
              [
                notif.routeTarget.session_id,
                resItemId,
                newParentVer,
                notif.routeResultKind,
                wakeInt,
                content,
                contentBytes,
                meta,
                reqHash,
                notif.routeResultKind,
              ],
            );
            lockedRows.set(notif.routeTarget.session_id, {
              ...parentRow,
              inbox_version: newParentVer,
              pending_count: asInt(parentRow.pending_count) + 1,
              pending_bytes: asInt(parentRow.pending_bytes) + contentBytes,
              wake_pending_count: asInt(parentRow.wake_pending_count) + wakeInt,
              execution_state: flipQueued ? "queued" : String(parentRow.execution_state),
            });
          }

          // Cancel armed/firing timers on all cancelled sessions (keep_after_delivery=false)
          await this.store.cancelSessionTimersTx(tx, cancelOrder, { keepAfterDelivery: false });

          return {
            input_ref: null,
            target,
            message_id: null,
            newly_accepted: false,
            state: targetState,
            send_index: null,
            notification: "not_needed",
            reason,
            cancelled_running_session_ids: cancelledRunningSessionIds,
            voided_workflow_driver_ids: voidedWorkflowDriverIds,
          };
        });
      } catch (err) {
        if (isDeadlockError(err) && attempt < 5) {
          await new Promise((r) => setTimeout(r, 15 * (attempt + 1)));
          continue;
        }
        throw err;
      }
    }
    throw new StoreError("cancel failed after deadlock retries");
  }

  async close(target: TargetRef, options: { actor: TrustedActor }): Promise<void> {
    this.checkStore(target);
    const now = nowSql(this.db.dialect);

    await this.db.transaction(async (tx) => {
      const state = await lockSessionRow(tx, this.s, target.session_id);
      if (!state) throw new RuntimeRequestError("not_found");
      await this.authorizeRow(tx, state, options.actor);
      const strippedRoute = stripRewakeRouteJson(state.result_route_json, true);
      if (String(state.lifecycle) === "closed") {
        if (strippedRoute.changed) {
          await tx.execute(`UPDATE ${this.s} SET result_route_json=?,updated_at=${now} WHERE session_id=?`, [
            strippedRoute.nextJson,
            target.session_id,
          ]);
        }
        return;
      }
      if (String(state.execution_state) !== "idle" || asInt(state.wake_pending_count) > 0) {
        throw new SessionBusy(target.session_id);
      }
      const waiting = await tx.fetchone(
        `SELECT id FROM ${this.q} WHERE session_id=? AND status='waiting_continuation' LIMIT 1`,
        [target.session_id],
      );
      if (waiting) throw new SessionBusy(target.session_id);
      const linkedChild = await tx.fetchone(
        `SELECT session_id FROM ${this.s} WHERE parent_session_id=? AND cancel_propagation='linked' ` +
          "AND lifecycle IN ('open','suspended') LIMIT 1",
        [target.session_id],
      );
      if (linkedChild) throw new SessionBusy(target.session_id);

      if (strippedRoute.changed) {
        await tx.execute(
          `UPDATE ${this.s} SET lifecycle='closed',pending_count=0,pending_bytes=0,result_route_json=?,updated_at=${now} ` +
            "WHERE session_id=? AND lifecycle IN ('open','suspended','closing')",
          [strippedRoute.nextJson, target.session_id],
        );
      } else {
        await tx.execute(
          `UPDATE ${this.s} SET lifecycle='closed',pending_count=0,pending_bytes=0,updated_at=${now} ` +
            "WHERE session_id=? AND lifecycle IN ('open','suspended','closing')",
          [target.session_id],
        );
      }
      if (asInt(state.pending_count) > 0) {
        await tx.execute(
          `UPDATE ${this.q} SET status='void',terminal_status='cancelled',cancel_by='removed',` +
            `error_code='session_closed',completed_at=${now} WHERE session_id=? AND status='pending'`,
          [target.session_id],
        );
      }
      await this.store.cancelSessionTimersTx(tx, [target.session_id], { keepAfterDelivery: false });
    });
  }

  /**
   * Unified session lifecycle state machine (`'open'` | `'suspended'` | `'closed'`).
   * Uses strict deep-first lock order (`depth DESC, session_id ASC`) with deadlock retries.
   */
  async setLifecycle(
    target: TargetRef,
    lifecycle: "open" | "suspended" | "closed",
    options: SetLifecycleOptions,
  ): Promise<SetLifecycleResult> {
    this.checkStore(target);
    if (lifecycle !== "open" && lifecycle !== "suspended" && lifecycle !== "closed") {
      throw new RuntimeRequestError("invalid_options", "lifecycle");
    }
    const inflight = options.inflight ?? "abort";
    if (inflight !== "abort" && inflight !== "drain") {
      throw new RuntimeRequestError("invalid_options", "inflight");
    }
    const subtree = options.subtree ?? "none";
    if (subtree !== "none" && subtree !== "linked" && subtree !== "all") {
      throw new RuntimeRequestError("invalid_options", "subtree");
    }
    const sid = target.session_id;
    const now = nowSql(this.db.dialect);
    const effReason = options.reason ?? (lifecycle === "closed" ? "removed" : lifecycle);
    const cancelBy = options.actor.session_id !== null ? "agent" : "user";

    for (let attempt = 0; attempt < 6; attempt++) {
      try {
        return await this.db.transaction(async (tx) => {
          if (lifecycle === "open") {
            const state = await lockSessionRow(tx, this.s, sid);
            if (!state) throw new RuntimeRequestError("not_found");
            await this.authorizeRow(tx, state, options.actor);
            const curLc = String(state.lifecycle);
            if (curLc === "closed" || curLc === "closing") {
              throw new RuntimeRequestError("session_closed");
            }
            const curExec = String(state.execution_state) as ExecutionState;
            if (curLc !== "suspended") {
              return {
                target,
                lifecycle: "open",
                execution_state: curExec,
                need_wake: false,
                stopped_running_session_ids: [],
                updated_descendant_ids: [],
                voided_pending_inputs: 0,
              };
            }
            const shouldQueue = curExec === "idle" && asInt(state.wake_pending_count) > 0;
            const nextExec: ExecutionState = shouldQueue ? "queued" : curExec;
            await tx.execute(
              `UPDATE ${this.s} SET lifecycle='open',` +
                "execution_state=CASE WHEN execution_state='idle' AND wake_pending_count>0 THEN 'queued' ELSE execution_state END," +
                "cancel_by=CASE WHEN execution_state<>'running' THEN NULL ELSE cancel_by END," +
                "cancel_reason=CASE WHEN execution_state<>'running' THEN NULL ELSE cancel_reason END," +
                `updated_at=${now} WHERE session_id=? AND lifecycle='suspended'`,
              [sid],
            );
            return {
              target,
              lifecycle: "open",
              execution_state: nextExec,
              need_wake: shouldQueue,
              stopped_running_session_ids: [],
              updated_descendant_ids: [],
              voided_pending_inputs: 0,
            };
          }

          // lifecycle === "suspended" | "closed"
          const probe = await this.store.getSession(sid, tx);
          if (!probe) throw new RuntimeRequestError("not_found");
          await this.authorizeRow(tx, probe, options.actor);

          const targetDepth = asInt(probe.depth);
          const rootSid = String(probe.root_session_id);
          const lockList: { sid: string; depth: number; expectedParent: string | null }[] = [
            { sid, depth: targetDepth, expectedParent: null },
          ];
          const discoveredSet = new Set<string>([sid]);

          if (subtree !== "none") {
            const treeRows = await tx.fetchall(
              `SELECT session_id,parent_session_id,depth,cancel_propagation,lifecycle,result_route_json ` +
                `FROM ${this.s} WHERE root_session_id=? AND depth>? ORDER BY depth ASC, session_id ASC`,
              [rootSid, targetDepth],
            );
            const byParent = new Map<string, Row[]>();
            for (const r of treeRows) {
              const pid = r.parent_session_id == null ? "" : String(r.parent_session_id);
              const list = byParent.get(pid) ?? [];
              list.push(r);
              byParent.set(pid, list);
            }
            const bfs = [sid];
            while (bfs.length > 0) {
              const cur = bfs.shift()!;
              for (const c of byParent.get(cur) ?? []) {
                if (subtree === "linked" && String(c.cancel_propagation) !== "linked") continue;
                const cSid = String(c.session_id);
                const cLc = String(c.lifecycle);
                if (cLc === "open" || cLc === "suspended") {
                  lockList.push({ sid: cSid, depth: asInt(c.depth), expectedParent: cur });
                  discoveredSet.add(cSid);
                  bfs.push(cSid);
                } else if (lifecycle === "closed" && cLc === "closed") {
                  const cRoute = tryParseOptionalJson<Record<string, unknown>>(c.result_route_json);
                  if (hasRewakeOrTrackingKeys(cRoute)) {
                    lockList.push({ sid: cSid, depth: asInt(c.depth), expectedParent: cur });
                  }
                  discoveredSet.add(cSid);
                  bfs.push(cSid);
                }
              }
            }
          }

          // Strict deep-first lock order: depth DESC, session_id ASC
          lockList.sort((a, b) =>
            b.depth !== a.depth ? b.depth - a.depth : a.sid < b.sid ? -1 : a.sid > b.sid ? 1 : 0,
          );
          const lockedMap = new Map<string, Row>();
          for (const item of lockList) {
            const row = await lockSessionRow(tx, this.s, item.sid);
            if (row) lockedMap.set(item.sid, row);
          }

          const targetLocked = lockedMap.get(sid);
          if (!targetLocked) throw new RuntimeRequestError("not_found");
          await this.authorizeRow(tx, targetLocked, options.actor);
          const targetLc = String(targetLocked.lifecycle);
          if (lifecycle === "suspended" && (targetLc === "closed" || targetLc === "closing")) {
            throw new RuntimeRequestError("session_closed");
          }

          const stoppedRunning: string[] = [];
          const updatedDescendants: string[] = [];
          const closedForTimers: string[] = [];
          let voidedPending = 0;

          for (const item of lockList) {
            const row = lockedMap.get(item.sid);
            if (!row) continue;
            const isTarget = item.sid === sid;
            if (!isTarget) {
              const curParent = row.parent_session_id == null ? null : String(row.parent_session_id);
              if (curParent !== item.expectedParent) continue;
            }
            const rowLc = String(row.lifecycle);
            const rowExec = String(row.execution_state);

            if (lifecycle === "suspended") {
              if (rowLc === "closed" || rowLc === "closing") continue;
              const abortRunning = rowExec === "running" && inflight === "abort";
              if (abortRunning) {
                stoppedRunning.push(item.sid);
                await tx.execute(
                  `UPDATE ${this.s} SET lifecycle='suspended',cancel_seq=cancel_seq+1,` +
                    `cancel_by=?,cancel_reason=?,updated_at=${now} WHERE session_id=?`,
                  [cancelBy, effReason, item.sid],
                );
              } else {
                await tx.execute(
                  `UPDATE ${this.s} SET lifecycle='suspended',` +
                    "execution_state=CASE WHEN execution_state='queued' THEN 'idle' ELSE execution_state END," +
                    `updated_at=${now} WHERE session_id=?`,
                  [item.sid],
                );
              }
              if (!isTarget) updatedDescendants.push(item.sid);
            } else {
              // lifecycle === "closed"
              const stripped = stripRewakeRouteJson(row.result_route_json, true);
              if (rowLc === "closed") {
                if (stripped.changed) {
                  await tx.execute(
                    `UPDATE ${this.s} SET result_route_json=?,updated_at=${now} WHERE session_id=?`,
                    [stripped.nextJson, item.sid],
                  );
                  if (!isTarget) updatedDescendants.push(item.sid);
                }
                continue;
              }
              const abortRunning = rowExec === "running" && inflight === "abort";
              if (abortRunning) stoppedRunning.push(item.sid);
              const routeSet = stripped.changed ? "result_route_json=?," : "";
              const routeParams = stripped.changed ? [stripped.nextJson] : [];
              if (abortRunning) {
                await tx.execute(
                  `UPDATE ${this.s} SET lifecycle='closed',pending_count=0,wake_pending_count=0,pending_bytes=0,` +
                    `${routeSet}cancel_seq=cancel_seq+1,cancel_by=?,cancel_reason=?,updated_at=${now} WHERE session_id=?`,
                  [...routeParams, cancelBy, effReason, item.sid],
                );
              } else {
                await tx.execute(
                  `UPDATE ${this.s} SET lifecycle='closed',pending_count=0,wake_pending_count=0,pending_bytes=0,` +
                    "execution_state=CASE WHEN execution_state='queued' THEN 'idle' ELSE execution_state END," +
                    `${routeSet}updated_at=${now} WHERE session_id=?`,
                  [...routeParams, item.sid],
                );
              }
              if (asInt(row.pending_count) > 0) {
                const vc = await tx.execute(
                  `UPDATE ${this.q} SET status='void',terminal_status='cancelled',cancel_by='removed',` +
                    `error_code='session_closed',completed_at=${now} WHERE session_id=? AND status='pending'`,
                  [item.sid],
                );
                voidedPending += vc;
              }
              closedForTimers.push(item.sid);
              if (!isTarget) updatedDescendants.push(item.sid);
            }
          }

          if (closedForTimers.length > 0) {
            await this.store.cancelSessionTimersTx(tx, closedForTimers, { keepAfterDelivery: false });
          }

          const finalTargetExec: ExecutionState =
            String(targetLocked.execution_state) === "running" ? "running" : "idle";
          return {
            target,
            lifecycle,
            execution_state: finalTargetExec,
            need_wake: false,
            stopped_running_session_ids: stoppedRunning,
            updated_descendant_ids: updatedDescendants,
            voided_pending_inputs: voidedPending,
          };
        });
      } catch (err) {
        if (isDeadlockError(err) && attempt < 5) {
          await new Promise((r) => setTimeout(r, 15 * (attempt + 1)));
          continue;
        }
        throw err;
      }
    }
    throw new StoreError("setLifecycle failed after deadlock retries");
  }

  private parseResultFromJoinedRow(ref: InputRef, row: Row): Result | null {
    let terminal: TerminalStatus | null =
      row.input_terminal_status == null ? null : (String(row.input_terminal_status) as TerminalStatus);
    let resultSeq = asNullableInt(row.input_result_seq);
    let resultSendIndex = asNullableInt(row.input_result_send_index);

    // Derive happy-path completion written with 0 inbox UPDATE (Python Design 217 optimization):
    // delivered row with terminal_status IS NULL once send_index is no longer running.
    if (terminal === null && String(row.input_status) === "delivered") {
      const dsi = asNullableInt(row.input_delivered_send_index);
      const isDriver = String(row.session_kind) === "workflow_driver";
      const startId = row.start_input_message_id == null ? null : String(row.start_input_message_id);
      if (dsi !== null && !(isDriver && startId !== null && String(row.input_item_id) === startId)) {
        const curSi = asInt(row.send_index);
        const finished = String(row.execution_state) !== "running" || curSi > dsi;
        if (finished && row.message_seq != null) {
          terminal = "completed";
          resultSendIndex = dsi;
          resultSeq = asInt(row.message_seq);
        }
      }
    }

    if (terminal === null) return null;

    let finalText = "";
    let usage: Record<string, unknown> = {};
    let structured: unknown = null;
    let rounds = 0;

    if (row.message_seq != null) {
      finalText = row.message_content == null ? "" : String(row.message_content);
      const meta = parseOptionalJson(row.message_meta_json) ?? {};
      if (meta.usage && typeof meta.usage === "object") {
        usage = meta.usage as Record<string, unknown>;
      }
      if (meta.structured_output !== undefined) {
        structured = meta.structured_output;
      }
      if (meta.rounds != null) {
        rounds = asInt(meta.rounds);
      }
    }
    if (structured === null && row.input_result_json != null) {
      structured = JSON.parse(String(row.input_result_json));
    }

    return {
      input_ref: ref,
      target: createTargetRef(ref.store_id, ref.session_id),
      status: terminal,
      send_index: resultSendIndex,
      result_seq: resultSeq,
      final_text: finalText,
      usage,
      structured_output: structured,
      error: row.input_error_detail == null ? null : String(row.input_error_detail),
      error_code: row.input_error_code == null ? null : String(row.input_error_code),
      result_delivery_error:
        row.input_result_delivery_error == null ? null : String(row.input_result_delivery_error),
      cancel_by: row.input_cancel_by == null ? null : String(row.input_cancel_by),
      rounds,
    };
  }

  private async fetchResultJoinedRow(reader: SqlExecutor, ref: InputRef): Promise<Row | null> {
    return reader.fetchone(
      `SELECT s.session_id,s.tenant_id,s.principal_id,s.parent_session_id,` +
        "s.session_kind,s.execution_state,s.send_index,s.start_input_message_id," +
        "q.item_id AS input_item_id,q.status AS input_status," +
        "q.terminal_status AS input_terminal_status,q.result_seq AS input_result_seq," +
        "q.result_send_index AS input_result_send_index,q.delivered_send_index AS input_delivered_send_index," +
        "q.result_json AS input_result_json,q.error_code AS input_error_code," +
        "q.error_detail AS input_error_detail,q.result_delivery_error AS input_result_delivery_error," +
        "q.cancel_by AS input_cancel_by," +
        "m.seq AS message_seq,m.content AS message_content,m.meta_json AS message_meta_json " +
        `FROM ${this.s} s LEFT JOIN ${this.q} q ON q.session_id=s.session_id AND q.item_id=? ` +
        `LEFT JOIN ${this.m} m ON m.session_id=s.session_id AND m.seq=COALESCE(` +
        `q.result_seq,(SELECT MAX(m2.seq) FROM ${this.m} m2 ` +
        "WHERE m2.session_id=s.session_id AND m2.send_index=q.delivered_send_index AND m2.role='assistant')) " +
        "WHERE s.session_id=?",
      [ref.message_id, ref.session_id],
    );
  }

  async getResult(ref: InputRef, options: { actor: TrustedActor }): Promise<Result | null> {
    this.checkStore(ref);
    const row = await this.fetchResultJoinedRow(this.db, ref);
    if (!row) throw new RuntimeRequestError("not_found");
    await this.authorizeRow(this.db, row, options.actor);
    if (row.input_item_id == null) throw new RuntimeRequestError("not_found");
    return this.parseResultFromJoinedRow(ref, row);
  }

  /**
   * Design 297 §4.1.2 Invariant 3: Atomically attach `sync_wait` onto a child's latest non-terminal
   * `follow_up_queue` row for `wait(targets)`, or report `alreadySettled: true` with the latest
   * settled output if the child is already idle/terminal.
   */
  async attachSyncWait(
    childTarget: TargetRef,
    options: {
      actor: TrustedActor;
      parentTarget: TargetRef;
      parentOwnerEpoch: number;
      parentCancelSeq: number;
    },
  ): Promise<AttachSyncWaitResult> {
    this.checkStore(childTarget);
    this.checkStore(options.parentTarget);
    const now = nowSql(this.db.dialect);

    for (let attempt = 0; attempt < 4; attempt++) {
      try {
        return await this.db.transaction(async (tx) => {
          const childRow = await lockSessionRow(tx, this.s, childTarget.session_id);
          if (!childRow) throw new RuntimeRequestError("not_found");
          await this.authorizeRow(tx, childRow, options.actor);

          const execState = String(childRow.execution_state);
          const curSi = asInt(childRow.send_index);
          const isDriver = String(childRow.session_kind) === "workflow_driver";
          // Design 299 P0-2: workflow_driver inbox holds `workflow_node_result` rows marked completed
          // with higher IDs than start_input_message_id; restrict to driver source inputs only.
          const kindFilterSql = isDriver ? " AND kind IN ('user','workflow_continue')" : "";
          const fallbackResultKind: ResultKind = isDriver ? "workflow_result" : "agent_result";

          // Only select actively waking / in-flight / waiting_continuation inputs; NEVER bind to
          // passive wake=0 sub_evt rows OR already-completed Schema 18 0-UPDATE delivered rows.
          const activeRow = await tx.fetchone(
            `SELECT item_id FROM ${this.q} ` +
              `WHERE session_id=?${kindFilterSql} AND terminal_status IS NULL AND (` +
              "status='waiting_continuation' " +
              "OR (status='pending' AND wake=1) " +
              "OR (status='delivered' AND ?='running' AND delivered_send_index=?)" +
              ") ORDER BY id DESC LIMIT 1",
            [childTarget.session_id, execState, curSi],
          );

          if (activeRow) {
            const itemId = String(activeRow.item_id);
            const inputRef = createInputRef(childTarget.store_id, childTarget.session_id, itemId);
            const { routeJson } = await this.mergeSyncWaitIntoRouteTx(
              tx,
              childTarget.session_id,
              childRow.result_route_json,
              {
                message_id: itemId,
                parent_owner_epoch: Math.trunc(options.parentOwnerEpoch),
                parent_cancel_seq: Math.trunc(options.parentCancelSeq),
              },
              { target: options.parentTarget, result_kind: fallbackResultKind },
              inputRef,
              execState,
              curSi,
            );
            await tx.execute(
              `UPDATE ${this.s} SET result_route_json=?,updated_at=${now} WHERE session_id=?`,
              [routeJson, childTarget.session_id],
            );
            return {
              alreadySettled: false,
              inputRef,
              latestResult: null,
              parentHasUnconsumedResult: false,
              state: execState,
              lifecycle: String(childRow.lifecycle),
              sendIndex: curSi,
            };
          }

          // Child has no active non-terminal input: fetch latest delivered/settled round's result
          // (excluding passive pending wake=0 rows; including Schema 18 0-UPDATE completed delivered rows,
          // and voided-cancelled driver start rows when killed while queued).
          const lastStatusPredicate = isDriver
            ? "(status='delivered' AND (" +
              "terminal_status IS NOT NULL " +
              "OR (delivered_send_index IS NOT NULL AND delivered_send_index<=? " +
              "AND NOT (?='running' AND delivered_send_index=?))" +
              ") OR (status='void' AND terminal_status IS NOT NULL))"
            : "status='delivered' AND (" +
              "terminal_status IS NOT NULL " +
              "OR (delivered_send_index IS NOT NULL AND delivered_send_index<=? " +
              "AND NOT (?='running' AND delivered_send_index=?))" +
              ")";
          const lastRow = await tx.fetchone(
            `SELECT item_id, result_send_index, delivered_send_index FROM ${this.q} ` +
              `WHERE session_id=?${kindFilterSql} AND ${lastStatusPredicate} ORDER BY id DESC LIMIT 1`,
            [childTarget.session_id, curSi, execState, curSi],
          );
          let latestResult: Result | null = null;
          let parentHasUnconsumedResult = false;
          if (lastRow) {
            const lastRef = createInputRef(
              childTarget.store_id,
              childTarget.session_id,
              String(lastRow.item_id),
            );
            const joined = await this.fetchResultJoinedRow(tx, lastRef);
            if (joined && joined.input_item_id != null) {
              latestResult = this.parseResultFromJoinedRow(lastRef, joined);
            }
            const route = tryParseOptionalJson<Record<string, unknown>>(childRow.result_route_json);
            const routeInputRef = route?.input_ref as InputRef | undefined;
            const effectiveResultKind = (route?.result_kind as ResultKind | undefined) ?? fallbackResultKind;
            const effectiveDeliverRef = isDriver ? lastRef : (routeInputRef ?? lastRef);
            const resSendIdx =
              latestResult?.send_index ??
              asNullableInt(lastRow.result_send_index) ??
              asNullableInt(lastRow.delivered_send_index);
            if (effectiveDeliverRef && resSendIdx != null) {
              const resItemId = resultMessageId(
                childTarget,
                effectiveDeliverRef,
                resSendIdx,
                effectiveResultKind,
              );
              const pRes = await tx.fetchone(
                `SELECT 1 AS present FROM ${this.q} ` +
                  "WHERE session_id=? AND item_id=? AND status='pending' LIMIT 1",
                [options.parentTarget.session_id, resItemId],
              );
              parentHasUnconsumedResult = pRes !== null;
            }
          }

          return {
            alreadySettled: true,
            inputRef: latestResult?.input_ref ?? null,
            latestResult,
            parentHasUnconsumedResult,
            state: String(childRow.execution_state),
            lifecycle: String(childRow.lifecycle),
            sendIndex: asInt(childRow.send_index),
          };
        });
      } catch (err) {
        if (isDeadlockError(err) && attempt < 3) continue;
        throw err;
      }
    }
    throw new RuntimeRequestError("store_commit_unknown", "attachSyncWait exhausted deadlock retries");
  }

  /**
   * Design 297 §4.1.2 Invariant 3: Atomic timeout/fallback demotion from sync wait to async background
   * notification, strictly obeying deep-first lock order (child row first, non-root parent row second)
   * so AB-BA deadlocks with `final()` are impossible.
   *
   * - Branch A (already terminal in any Schema 18 terminal status: completed/failed/cancelled/interrupted):
   *   returns `{ promoted: false, settledResult }` so results are NEVER lost.
   * - Branch B (still pending/delivered/waiting_continuation):
   *   clears matching `result_route_json.sync_wait` and sets `has_async_waits=true` on non-root parent,
   *   returning `{ promoted: true, settledResult: null }`.
   */
  async promoteSyncWaitToAsync(
    childTarget: TargetRef,
    options: {
      actor: TrustedActor;
      expectedMessageId: string;
      parentTarget?: TargetRef | null;
    },
  ): Promise<PromoteSyncWaitResult> {
    this.checkStore(childTarget);
    if (options.parentTarget) this.checkStore(options.parentTarget);
    const now = nowSql(this.db.dialect);
    const expectedRef = createInputRef(
      childTarget.store_id,
      childTarget.session_id,
      options.expectedMessageId,
    );

    for (let attempt = 0; attempt < 4; attempt++) {
      try {
        return await this.db.transaction(async (tx) => {
          // Deep-first lock order: ALWAYS lock child session row first.
          const childRow = await lockSessionRow(tx, this.s, childTarget.session_id);
          if (!childRow) throw new RuntimeRequestError("not_found");
          await this.authorizeRow(tx, childRow, options.actor);

          const joined = await this.fetchResultJoinedRow(tx, expectedRef);
          const settledResult =
            joined && joined.input_item_id != null
              ? this.parseResultFromJoinedRow(expectedRef, joined)
              : null;

          const route = tryParseOptionalJson<Record<string, unknown>>(childRow.result_route_json);
          const curSw = route ? parseSyncWaitRoute(route.sync_wait) : null;
          const swMatches = curSw !== null && curSw.message_id === options.expectedMessageId;

          if (settledResult !== null) {
            // Branch A: microsecond-race already settled (covers completed/failed/cancelled/interrupted).
            if (route && swMatches) {
              delete route.sync_wait;
              await tx.execute(
                `UPDATE ${this.s} SET result_route_json=?,updated_at=${now} WHERE session_id=?`,
                [canonicalJson(route), childTarget.session_id],
              );
            }
            return {
              promoted: false,
              settledResult,
              state: String(childRow.execution_state),
              sendIndex: asInt(childRow.send_index),
            };
          }

          // Branch B: still active -> clear sync_wait on child so final() delivers asynchronously to parent.
          if (route && swMatches) {
            delete route.sync_wait;
            await tx.execute(
              `UPDATE ${this.s} SET result_route_json=?,updated_at=${now} WHERE session_id=?`,
              [canonicalJson(route), childTarget.session_id],
            );
          }

          // Lock parent row SECOND (only for non-root parents that hold a result_route_json).
          const parentSid =
            options.parentTarget?.session_id ??
            (childRow.parent_session_id == null ? null : String(childRow.parent_session_id));
          if (parentSid) {
            const parentRow = await lockSessionRow(tx, this.s, parentSid);
            if (parentRow && parentRow.parent_session_id != null && parentRow.result_route_json != null) {
              const parentRoute = tryParseOptionalJson<Record<string, unknown>>(parentRow.result_route_json);
              if (parentRoute && !parentRoute.has_async_waits) {
                parentRoute.has_async_waits = true;
                await tx.execute(
                  `UPDATE ${this.s} SET result_route_json=?,updated_at=${now} WHERE session_id=?`,
                  [canonicalJson(parentRoute), parentSid],
                );
              }
            }
          }

          return {
            promoted: true,
            settledResult: null,
            state: String(childRow.execution_state),
            sendIndex: asInt(childRow.send_index),
          };
        });
      } catch (err) {
        if (isDeadlockError(err) && attempt < 3) continue;
        throw err;
      }
    }
    throw new RuntimeRequestError(
      "store_commit_unknown",
      "promoteSyncWaitToAsync exhausted deadlock retries",
    );
  }

  /**
   * Explicit session repair primitive (Design 217 §4.4).
   * - `compact`: snapshots active projections, checks concurrent mutations under lock,
   *   writes a `kind='compact'` projection row covering summarized sends, and resets
   *   `sessions.fold_stats_json` (`compactReset: true`) + `last_compact_seq`.
   * - `heal_broken`: stitches dangling assistant `tool_calls` (missing `tool` results)
   *   by persisting `kind='repaired'` projections per affected send.
   * - `fold_tools_to_text`: folds tool call/result rounds per send into plain text and
   *   persists `kind='repaired'` projections (`id > max(user.id, project.id)`).
   */
  async repair(
    target: TargetRef,
    options: {
      mode?: RepairMode;
      actor: TrustedActor;
      transform?: (
        messages: Record<string, unknown>[],
      ) => Record<string, unknown>[] | Promise<Record<string, unknown>[]>;
      summarizer?: (lines: string[]) => string | Promise<string>;
    },
  ): Promise<RepairResult> {
    this.checkStore(target);
    const mode: RepairMode = options.mode ?? "heal_broken";
    if (mode !== "heal_broken" && mode !== "fold_tools_to_text" && mode !== "compact") {
      throw new RuntimeRequestError("invalid_options", "mode");
    }
    const sid = target.session_id;
    const now = nowSql(this.db.dialect);

    if (mode === "compact" && !options.transform) {
      const srow = await this.store.getSession(sid);
      if (!srow) throw new RuntimeRequestError("not_found");
      await this.authorizeRow(this.db, srow, options.actor);
      if (String(srow.execution_state) === "running") {
        throw new SessionBusy(sid);
      }

      const snapSendIndex = asInt(srow.send_index);
      const snapNextSeq = asInt(srow.next_seq);
      const snapInboxVer = asInt(srow.inbox_version);
      const snapOwnerEpoch = asInt(srow.owner_epoch);
      const snapFoldStats = srow.fold_stats_json == null ? null : String(srow.fold_stats_json);
      const snapProjRow = await this.db.fetchone(
        `SELECT id FROM ${this.p} WHERE session_id=? ORDER BY id DESC LIMIT 1`,
        [sid],
      );
      const snapMaxProjId = snapProjRow ? asInt(snapProjRow.id) : 0;
      const pagedRows = await this.store.loadProjectionsPaged(sid, {
        beforeSendIndex: snapSendIndex + 1,
      });

      const { compactRow: priorCompact, bySend } = resolveSendProjections(pagedRows, {
        beforeSendIndex: snapSendIndex + 1,
      });
      const sends = [...bySend.keys()].sort((a, b) => a - b);
      if (sends.length === 0) {
        return {
          target,
          mode: "compact",
          repairedMessages: 0,
          repairedProjections: 0,
          sendIndex: snapSendIndex,
          nextSeq: snapNextSeq,
          summary: null,
        };
      }

      // Narrow to pre-gap sends BEFORE building summary so post-gap sends are never leaked.
      const priorCutoff = priorCompact?.compact_to_send ?? null;
      const loCheck = priorCutoff !== null ? priorCutoff + 1 : 0;
      const lastSend = sends[sends.length - 1]!;
      const snapGapRow = await this.db.fetchone(
        `SELECT m.send_index FROM ${this.m} m ` +
          "WHERE m.session_id=? AND m.state='active' " +
          "AND (m.name IS NULL OR m.name<>'compact_note') " +
          "AND m.send_index>=? AND m.send_index<=? " +
          `AND NOT EXISTS (SELECT 1 FROM ${this.p} p WHERE p.session_id=m.session_id AND p.send_index=m.send_index AND p.kind<>'compact') ` +
          "ORDER BY m.send_index ASC LIMIT 1",
        [sid, loCheck, lastSend],
      );
      const snapFirstGap = snapGapRow ? asInt(snapGapRow.send_index) : null;
      const compactSends = snapFirstGap !== null ? sends.filter((si) => si < snapFirstGap) : sends;
      const remainingSends = snapFirstGap !== null ? sends.filter((si) => si > snapFirstGap) : [];
      if (compactSends.length === 0) {
        return {
          target,
          mode: "compact",
          repairedMessages: 0,
          repairedProjections: 0,
          sendIndex: snapSendIndex,
          nextSeq: snapNextSeq,
          summary: null,
        };
      }

      // Build deterministic summary strictly over compactSends outside the write lock.
      const defaultRep = new ProjectedRepresentation();
      const summaryLines: string[] = [];
      if (priorCompact) {
        const priorText = priorCompact.rendered_text || String(priorCompact.content.summary ?? "");
        if (priorText.trim()) summaryLines.push(priorText.trim());
      }
      for (const si of compactSends) {
        for (const prow of bySend.get(si) ?? []) {
          if (prow.kind === "project") {
            const renderedMsgs = defaultRep.renderRowMessages(prow);
            const text = stringifyMessagesForSummary(renderedMsgs).trim();
            if (text) summaryLines.push(text);
          } else if (prow.kind === "user") {
            const rawInput = prow.content.input ?? prow.content.human ?? [];
            const inputs = Array.isArray(rawInput) ? rawInput : [rawInput];
            if (inputs.length > 0) {
              summaryLines.push(`[#${si}] ${inputs.map(String).join("\n")}`);
            } else if (prow.rendered_text?.trim()) {
              summaryLines.push(prow.rendered_text.trim());
            }
          } else if (prow.rendered_text?.trim()) {
            summaryLines.push(prow.rendered_text.trim());
          } else {
            const renderedMsgs = defaultRep.renderRowMessages(prow);
            const text = stringifyMessagesForSummary(renderedMsgs).trim();
            if (text) summaryLines.push(text);
          }
        }
      }
      const computedSummary = options.summarizer
        ? await options.summarizer(summaryLines)
        : cpSlice(sanitizeLoneSurrogates(summaryLines.join("\n")), 8000);

      return this.db.transaction(async (tx) => {
        const state = await lockSessionRow(tx, this.s, sid);
        if (!state) throw new RuntimeRequestError("not_found");
        if (String(state.execution_state) === "running") {
          throw new SessionBusy(sid);
        }
        const curProjRow = await tx.fetchone(
          `SELECT id FROM ${this.p} WHERE session_id=? ORDER BY id DESC LIMIT 1`,
          [sid],
        );
        const curMaxProjId = curProjRow ? asInt(curProjRow.id) : 0;
        const curFoldStats = state.fold_stats_json == null ? null : String(state.fold_stats_json);
        if (
          asInt(state.send_index) !== snapSendIndex ||
          asInt(state.next_seq) !== snapNextSeq ||
          asInt(state.inbox_version) !== snapInboxVer ||
          asInt(state.owner_epoch) !== snapOwnerEpoch ||
          curFoldStats !== snapFoldStats ||
          curMaxProjId !== snapMaxProjId
        ) {
          throw new RuntimeRequestError("request_conflict", "session state changed during compact snapshot");
        }

        const curGapRow = await tx.fetchone(
          `SELECT m.send_index FROM ${this.m} m ` +
            "WHERE m.session_id=? AND m.state='active' " +
            "AND (m.name IS NULL OR m.name<>'compact_note') " +
            "AND m.send_index>=? AND m.send_index<=? " +
            `AND NOT EXISTS (SELECT 1 FROM ${this.p} p WHERE p.session_id=m.session_id AND p.send_index=m.send_index AND p.kind<>'compact') ` +
            "ORDER BY m.send_index ASC LIMIT 1",
          [sid, loCheck, lastSend],
        );
        const curFirstGap = curGapRow ? asInt(curGapRow.send_index) : null;
        if (curFirstGap !== snapFirstGap) {
          throw new RuntimeRequestError("request_conflict", "projection gap changed during compact snapshot");
        }

        const fromSend =
          priorCompact?.compact_from_send != null ? priorCompact.compact_from_send : compactSends[0]!;
        const toSend = compactSends[compactSends.length - 1]!;

        let seqLo: number | null = priorCompact?.source_seq_lo ?? null;
        let seqHi: number | null = priorCompact?.source_seq_hi ?? null;
        for (const si of compactSends) {
          for (const prow of bySend.get(si) ?? []) {
            if (prow.source_seq_lo != null && (seqLo === null || prow.source_seq_lo < seqLo)) {
              seqLo = prow.source_seq_lo;
            }
            if (prow.source_seq_hi != null && (seqHi === null || prow.source_seq_hi > seqHi)) {
              seqHi = prow.source_seq_hi;
            }
          }
        }

        const tokenEst = estimateTextTokens(computedSummary);
        const contentObj = {
          summary: computedSummary,
          from_send: fromSend,
          to_send: toSend,
        };

        // Remove obsolete older/same compact rows covered by this new compact boundary
        await tx.execute(`DELETE FROM ${this.p} WHERE session_id=? AND send_index<=? AND kind='compact'`, [
          sid,
          toSend,
        ]);
        await tx.execute(
          `INSERT INTO ${this.p} (` +
            "session_id,send_index,kind,content_json,rendered_text,source_seq_lo,source_seq_hi," +
            "compact_from_send,compact_to_send,completed_through_send_index,projector_version," +
            `token_estimate,created_at) VALUES (?,?,'compact',?,?,?,?,?,?,?,2,?,${now})`,
          [
            sid,
            toSend,
            canonicalJson(stripNulDeep(contentObj)),
            stripNulString(computedSummary),
            seqLo,
            seqHi,
            fromSend,
            toSend,
            toSend,
            tokenEst,
          ],
        );

        const existingFold = parseFoldStats(curFoldStats) as Record<string, unknown> | null;
        const nextFold =
          remainingSends.length > 0
            ? { ...invalidFoldStats(), compact_to_send: toSend }
            : updateFoldStats(existingFold, {
                sendIndex: toSend,
                tokenDelta: tokenEst,
                compactReset: true,
                storeId: this.store.storeId,
                policy: defaultRep.foldStatisticsPolicy().tag,
              });
        const newCompactSeq = asInt(state.last_compact_seq, 0) + 1;
        await tx.execute(
          `UPDATE ${this.s} SET last_compact_seq=?,fold_stats_json=?,updated_at=${now} WHERE session_id=?`,
          [newCompactSeq, canonicalJson(nextFold), sid],
        );

        return {
          target,
          mode: "compact",
          repairedMessages: 0,
          repairedProjections: 1,
          sendIndex: snapSendIndex,
          nextSeq: snapNextSeq,
          summary: computedSummary,
        };
      });
    }

    // heal_broken / fold_tools_to_text / custom transform
    return this.db.transaction(async (tx) => {
      const state = await lockSessionRow(tx, this.s, sid);
      if (!state) throw new RuntimeRequestError("not_found");
      await this.authorizeRow(tx, state, options.actor);
      if (String(state.execution_state) === "running") {
        throw new SessionBusy(sid);
      }

      const curSi = asInt(state.send_index);
      const curNextSeq = asInt(state.next_seq);
      const msgs = await this.store.listAllMessages(sid, tx);

      if (options.transform) {
        const plainMsgs = msgs.map((m) => ({
          role: m.role,
          content: m.content ?? "",
          ...(m.name ? { name: m.name } : {}),
          ...(m.tool_calls ? { tool_calls: m.tool_calls } : {}),
          ...(m.tool_call_id ? { tool_call_id: m.tool_call_id } : {}),
        }));
        const transformed = await options.transform(plainMsgs);
        const targetSi = Math.max(1, curSi);
        await tx.execute(`DELETE FROM ${this.p} WHERE session_id=? AND send_index<=?`, [sid, targetSi]);
        const rendered = transformed.map((m) => String(m.content ?? "")).join("\n");
        await tx.execute(
          `INSERT INTO ${this.p} (` +
            "session_id,send_index,kind,content_json,rendered_text,completed_through_send_index," +
            `projector_version,token_estimate,created_at) VALUES (?,?,'repaired',?,?,?,2,?,${now})`,
          [
            sid,
            targetSi,
            canonicalJson(stripNulDeep({ replace_turn: true, messages: transformed })),
            stripNulString(rendered),
            targetSi,
            estimateTextTokens(rendered),
          ],
        );
        await tx.execute(`UPDATE ${this.s} SET fold_stats_json=?,updated_at=${now} WHERE session_id=?`, [
          canonicalJson(invalidFoldStats()),
          sid,
        ]);
        return {
          target,
          mode,
          repairedMessages: transformed.length,
          repairedProjections: 1,
          sendIndex: curSi,
          nextSeq: curNextSeq,
          summary: null,
        };
      }

      // Group active messages by send_index
      const bySend = new Map<number, typeof msgs>();
      for (const m of msgs) {
        const si = m.send_index ?? 0;
        const list = bySend.get(si) ?? [];
        list.push(m);
        bySend.set(si, list);
      }

      let repairedMessages = 0;
      let repairedProjections = 0;
      const maxMsgSeq = msgs.reduce((maxSeq, m) => Math.max(maxSeq, m.seq), 0);
      let nextSeq = Math.max(curNextSeq, maxMsgSeq + 1);

      for (const [si, sendMsgs] of [...bySend.entries()].sort((a, b) => a[0] - b[0])) {
        if (si <= 0) continue;
        if (mode === "heal_broken") {
          const answeredIds = new Set(
            sendMsgs.filter((m) => m.role === "tool" && m.tool_call_id).map((m) => m.tool_call_id!),
          );
          const dangling: { id: string; name: string; assistantSeq: number }[] = [];
          for (const m of sendMsgs) {
            if (m.role === "assistant" && Array.isArray(m.tool_calls)) {
              for (const tc of m.tool_calls) {
                const tcId = String(tc.id ?? "");
                const fn = (tc.function as Record<string, unknown> | undefined) ?? {};
                const tcName = String(fn.name ?? tc.name ?? "tool");
                if (tcId && !answeredIds.has(tcId)) {
                  dangling.push({ id: tcId, name: tcName, assistantSeq: m.seq });
                }
              }
            }
          }
          if (dangling.length === 0) continue;
          for (const d of dangling) {
            await this.store.appendMessage(
              sid,
              {
                seq: nextSeq++,
                role: "tool",
                name: d.name,
                toolCallId: d.id,
                content: formatArchivedInterruptedTool(d.name),
                meta: {
                  _assistant_seq: d.assistantSeq,
                  repaired: true,
                  interrupted: true,
                  repair_source: "repair_heal_broken",
                },
                sendIndex: si,
              },
              tx,
            );
            repairedMessages += 1;
          }
          const summaryParts = sendMsgs
            .filter((m) => m.role === "assistant" && m.content && m.meta?._guard_rejected !== true)
            .map((m) => m.content!);
          for (const d of dangling) {
            summaryParts.push(formatArchivedInterruptedTool(d.name));
          }
          const repText = summaryParts.join("\n");
          await tx.execute(`DELETE FROM ${this.p} WHERE session_id=? AND send_index=? AND kind='repaired'`, [
            sid,
            si,
          ]);
          await tx.execute(
            `INSERT INTO ${this.p} (` +
              "session_id,send_index,kind,content_json,rendered_text,source_seq_lo,source_seq_hi," +
              `completed_through_send_index,projector_version,token_estimate,created_at) VALUES (?,?,'repaired',?,?,?,?,?,2,?,${now})`,
            [
              sid,
              si,
              canonicalJson(
                stripNulDeep({
                  role: "assistant",
                  text: repText,
                  healed_tool_call_ids: dangling.map((d) => d.id),
                }),
              ),
              stripNulString(repText),
              sendMsgs[0]?.seq ?? null,
              nextSeq - 1,
              si,
              estimateTextTokens(repText),
            ],
          );
          repairedProjections += 1;
        } else if (mode === "fold_tools_to_text") {
          const hasTools = sendMsgs.some(
            (m) =>
              m.role === "tool" ||
              (m.role === "assistant" && Array.isArray(m.tool_calls) && m.tool_calls.length > 0),
          );
          if (!hasTools) continue;
          const lines: string[] = [];
          const callNameById = new Map<string, string>();
          for (const m of sendMsgs) {
            if (m.role === "assistant") {
              if (Array.isArray(m.tool_calls)) {
                for (const tc of m.tool_calls) {
                  const fn = (tc.function as Record<string, unknown> | undefined) ?? {};
                  const tid = String(tc.id ?? "");
                  const tname = String(fn.name ?? tc.name ?? "tool");
                  if (tid) callNameById.set(tid, tname);
                }
              }
              if (m.content?.trim()) lines.push(m.content.trim());
            } else if (m.role === "tool") {
              const tname = m.name || callNameById.get(String(m.tool_call_id ?? "")) || "tool";
              lines.push(formatArchivedToolStep(tname, m.content));
            }
          }
          const foldedText = lines.join("\n") || "[Archived history]";
          await tx.execute(`DELETE FROM ${this.p} WHERE session_id=? AND send_index=? AND kind='repaired'`, [
            sid,
            si,
          ]);
          await tx.execute(
            `INSERT INTO ${this.p} (` +
              "session_id,send_index,kind,content_json,rendered_text,source_seq_lo,source_seq_hi," +
              `completed_through_send_index,projector_version,token_estimate,created_at) VALUES (?,?,'repaired',?,?,?,?,?,2,?,${now})`,
            [
              sid,
              si,
              canonicalJson(stripNulDeep({ role: "assistant", text: foldedText, folded_tools: true })),
              stripNulString(foldedText),
              sendMsgs[0]?.seq ?? null,
              sendMsgs[sendMsgs.length - 1]?.seq ?? null,
              si,
              estimateTextTokens(foldedText),
            ],
          );
          repairedMessages += sendMsgs.length;
          repairedProjections += 1;
        }
      }

      if (repairedMessages > 0 || repairedProjections > 0) {
        await tx.execute(
          `UPDATE ${this.s} SET next_seq=?,fold_stats_json=?,updated_at=${now} WHERE session_id=?`,
          [nextSeq, canonicalJson(invalidFoldStats()), sid],
        );
      }

      return {
        target,
        mode,
        repairedMessages,
        repairedProjections,
        sendIndex: curSi,
        nextSeq,
        summary: null,
      };
    });
  }

  /**
   * Promote pending `wake=0` coalesced `sub_evt:` inbox row(s) to `wake=1` (Design 277).
   * Pure `passive` rows (without `meta.coalesce_due_ms`) are NEVER promoted.
   */
  async promotePendingWake(
    target: TargetRef,
    options: { itemId?: string | null; onlyDue?: boolean; includeHostManaged?: boolean } = {},
  ): Promise<{ promoted: number; shouldWake: boolean }> {
    this.checkStore(target);
    const sid = target.session_id;
    const now = nowSql(this.db.dialect);

    return this.db.transaction(async (tx) => {
      const srow = await lockSessionRow(tx, this.s, sid);
      if (!srow || String(srow.lifecycle) !== "open") {
        return { promoted: 0, shouldWake: false };
      }
      const candidates = options.itemId
        ? await tx.fetchall(
            `SELECT id,item_id,content_json,content_bytes,meta_json FROM ${this.q} WHERE session_id=? AND item_id=? AND status='pending' AND wake=0`,
            [sid, options.itemId],
          )
        : await tx.fetchall(
            `SELECT id,item_id,content_json,content_bytes,meta_json FROM ${this.q} WHERE session_id=? AND item_id LIKE 'sub!_evt:%' ESCAPE '!' AND status='pending' AND wake=0`,
            [sid],
          );
      if (candidates.length === 0) {
        return { promoted: 0, shouldWake: false };
      }

      const nowMs = Date.now();
      const idsToPromote: number[] = [];
      const corruptIds: number[] = [];
      let corruptBytes = 0;
      for (const r of candidates) {
        if (!options.itemId && !String(r.item_id ?? "").startsWith("sub_evt:")) {
          continue;
        }
        // D290-P2-10: align corrupt sub_evt validation & error_code='corrupt_sub_evt' with Python.
        let isCorrupt = false;
        if (typeof r.content_json !== "string") {
          isCorrupt = true;
        } else {
          try {
            JSON.parse(r.content_json);
          } catch {
            isCorrupt = true;
          }
        }
        const rawMeta = tryParseOptionalJson<unknown>(r.meta_json);
        const meta =
          rawMeta !== null && typeof rawMeta === "object" && !Array.isArray(rawMeta)
            ? (rawMeta as Record<string, unknown>)
            : null;
        if (!isCorrupt && r.meta_json != null && String(r.meta_json).length > 0 && meta === null) {
          isCorrupt = true;
        }
        if (
          !isCorrupt &&
          meta !== null &&
          meta.coalesce_due_ms !== undefined &&
          meta.coalesce_due_ms !== null &&
          (typeof meta.coalesce_due_ms !== "number" ||
            !Number.isFinite(meta.coalesce_due_ms) ||
            meta.coalesce_due_ms < 0)
        ) {
          isCorrupt = true;
        }
        if (
          !isCorrupt &&
          meta !== null &&
          meta.sub_evt !== undefined &&
          meta.sub_evt !== null &&
          (typeof meta.sub_evt !== "object" || Array.isArray(meta.sub_evt))
        ) {
          isCorrupt = true;
        }
        if (isCorrupt) {
          corruptIds.push(asInt(r.id));
          corruptBytes += asInt(r.content_bytes, 0);
          continue;
        }
        const dueMs = meta?.coalesce_due_ms;
        // Pure passive rows have no coalesce_due_ms — never promote them!
        if (typeof dueMs !== "number" || !Number.isFinite(dueMs)) continue;
        // D290-P1-8: skip host_managed_wake rows unless includeHostManaged=true (interop with Python).
        const subEvtMeta =
          meta?.sub_evt && typeof meta.sub_evt === "object" && !Array.isArray(meta.sub_evt)
            ? (meta.sub_evt as Record<string, unknown>)
            : null;
        if (subEvtMeta?.host_managed_wake === true && !options.includeHostManaged) {
          continue;
        }
        if (options.onlyDue && dueMs > nowMs) continue;
        idsToPromote.push(asInt(r.id));
      }
      if (corruptIds.length > 0) {
        const cph = corruptIds.map(() => "?").join(",");
        await tx.execute(
          `UPDATE ${this.q} SET status='void',terminal_status='failed',error_code='corrupt_sub_evt',error_detail='corrupt_sub_evt',completed_at=${now} ` +
            `WHERE id IN (${cph}) AND status='pending'`,
          corruptIds,
        );
        await tx.execute(
          `UPDATE ${this.s} SET pending_count=?,pending_bytes=?,updated_at=${now} WHERE session_id=?`,
          [
            Math.max(0, asInt(srow.pending_count) - corruptIds.length),
            Math.max(0, asInt(srow.pending_bytes) - corruptBytes),
            sid,
          ],
        );
      }
      if (idsToPromote.length === 0) {
        return { promoted: 0, shouldWake: false };
      }

      const ph = idsToPromote.map(() => "?").join(",");
      const promoted = await tx.execute(
        `UPDATE ${this.q} SET wake=1 WHERE id IN (${ph}) AND status='pending' AND wake=0`,
        idsToPromote,
      );
      if (promoted === 0) {
        return { promoted: 0, shouldWake: false };
      }
      const wasIdle = String(srow.execution_state) === "idle";
      await tx.execute(
        `UPDATE ${this.s} SET ` +
          "inbox_version=inbox_version+1," +
          "wake_inbox_seq=wake_inbox_seq+?," +
          "wake_pending_count=wake_pending_count+?," +
          "cancel_by=CASE WHEN execution_state='idle' THEN NULL ELSE cancel_by END," +
          "execution_state=CASE WHEN execution_state='idle' THEN 'queued' ELSE execution_state END," +
          `updated_at=${now} WHERE session_id=?`,
        [promoted, promoted, sid],
      );
      return { promoted, shouldWake: wasIdle };
    });
  }

  /**
   * Startup self-healing scan for stranded coalesced `sub_evt:` rows (Design 277 §5.2).
   * Skips pure `passive` rows (missing `coalesce_due_ms`) and returns each session's earliest due timestamp.
   */
  async findCoalescedSubEvtsWithDue(
    options: { limit?: number; includeHostManaged?: boolean } = {},
  ): Promise<{ sessionId: string; minDueMs: number }[]> {
    const limit = Math.max(1, Math.min(options.limit ?? 64, 500));
    const dueFilter =
      this.db.dialect === "postgres"
        ? "q.meta_json LIKE '%coalesce_due_ms%'"
        : "q.meta_json LIKE '%coalesce_due_ms%'";
    const rows = await this.db.fetchall(
      `SELECT s.session_id, q.item_id, q.meta_json FROM ${this.s} s ` +
        `INNER JOIN ${this.q} q ON q.session_id=s.session_id ` +
        "WHERE s.lifecycle='open' AND s.pending_count>0 " +
        `AND q.status='pending' AND q.wake=0 AND q.item_id LIKE 'sub!_evt:%' ESCAPE '!' AND ${dueFilter} ` +
        "ORDER BY s.session_id ASC, q.id ASC LIMIT ?",
      [limit * 8],
    );
    const minBySid = new Map<string, number>();
    for (const r of rows) {
      if (!String(r.item_id ?? "").startsWith("sub_evt:")) continue;
      const rawMeta = tryParseOptionalJson<unknown>(r.meta_json);
      const meta =
        rawMeta !== null && typeof rawMeta === "object" && !Array.isArray(rawMeta)
          ? (rawMeta as Record<string, unknown>)
          : null;
      const dueMs = meta?.coalesce_due_ms;
      if (typeof dueMs !== "number" || !Number.isFinite(dueMs) || dueMs < 0) continue;
      const subEvtMeta =
        meta?.sub_evt && typeof meta.sub_evt === "object" && !Array.isArray(meta.sub_evt)
          ? (meta.sub_evt as Record<string, unknown>)
          : null;
      if (subEvtMeta?.host_managed_wake === true && !options.includeHostManaged) continue;
      const sid = String(r.session_id);
      const prev = minBySid.get(sid);
      if (prev === undefined || dueMs < prev) {
        minBySid.set(sid, dueMs);
      }
      if (minBySid.size >= limit) break;
    }
    return [...minBySid.entries()].map(([sessionId, minDueMs]) => ({ sessionId, minDueMs }));
  }

  async findCoalescedSubEvts(options: { limit?: number } = {}): Promise<string[]> {
    const items = await this.findCoalescedSubEvtsWithDue(options);
    return items.map((i) => i.sessionId);
  }

  /**
   * Dynamically add or remove Design 290 subscriptions across `target` (or `"all"` subtrees under
   * `subscriberSid`) using Design 217 deep-first lock order (`depth DESC, session_id ASC`, caller last)
   * with post-lock topology re-verification, closed-intermediate penetration, and un-claimed wake=0/1 cleanup.
   */
  async updateSubtreeSubscriptions(
    target: TargetRef | null,
    options: {
      actor: TrustedActor;
      subscriberSid: string;
      add?: readonly EventSubscriptionRecord[] | null;
      addFactory?: (ctx: {
        callerDepth: number;
        callerIsRoot: boolean;
        targetDepth: number | null;
      }) => readonly EventSubscriptionRecord[];
      expectedTargetDepth?: number | null;
      expectedCallerDepth?: number | null;
      removeSubIds?: ReadonlySet<string> | "*" | null;
      ownerEpoch?: number | null;
      nowMs?: number;
    },
  ): Promise<{
    updatedSessions: number;
    updatedDescriptors: Array<{ sessionId: string; descriptor: RuntimeDescriptor }>;
    removedSubIds: string[];
    removedRules: number;
    activeCount: number;
    voidedPendingEvents: number;
    prunedPendingEvents: number;
    remainingCoalesced: number;
    remainingRules: ActiveSubscriptionSummary[];
  }> {
    if (target !== null) this.checkStore(target);
    const isAll = target === null;
    const isAdd = Boolean((options.add && options.add.length > 0) || options.addFactory);
    const isRemove = options.removeSubIds !== undefined && options.removeSubIds !== null;
    const now = nowSql(this.db.dialect);
    const effNowMs = options.nowMs ?? Date.now();
    const MAX_RETRIES = 8;

    class TopologyRetry extends Error {}

    for (let attempt = 0; attempt < MAX_RETRIES; attempt++) {
      try {
        return await this.db.transaction(async (tx) => {
          const callerRow = await this.store.getSession(options.subscriberSid, tx);
          if (!callerRow) throw new RuntimeRequestError("not_found", "caller session");
          await this.authorizeRow(tx, callerRow, options.actor);
          const tenantId = String(callerRow.tenant_id);
          const principalId = String(callerRow.principal_id);
          const callerDepth = asInt(callerRow.depth);
          const callerIsRoot = callerRow.parent_session_id == null;

          let rootRow: Row | null = null;
          let expectedRootDepth: number | null = null;
          if (!isAll && target !== null) {
            if (target.session_id === options.subscriberSid) {
              throw new RuntimeRequestError("forbidden", "target session cannot be the subscriber itself");
            }
            rootRow = await this.store.getSession(target.session_id, tx);
            if (!rootRow) throw new RuntimeRequestError("not_found");
            await this.authorizeRow(tx, rootRow, options.actor);
            const rootParentSid =
              rootRow.parent_session_id == null ? null : String(rootRow.parent_session_id);
            const isDescendant = await this.isAncestor(tx, rootParentSid, options.subscriberSid);
            if (!isDescendant) {
              throw new RuntimeRequestError(
                "forbidden",
                `target session '${target.session_id}' is not a descendant of '${options.subscriberSid}'`,
              );
            }
            expectedRootDepth = asInt(rootRow.depth);
            if (isAdd && String(rootRow.lifecycle) !== "open") {
              throw new RuntimeRequestError("session_closed");
            }
            if (String(rootRow.session_kind) !== "agent") {
              throw new RuntimeRequestError("forbidden", "subscriptions only apply to agent sessions");
            }
            try {
              const rParsed = JSON.parse(String(rootRow.descriptor_json ?? "{}")) as {
                config?: Record<string, unknown>;
              };
              if (rParsed.config && "workflow_node" in rParsed.config) {
                throw new RuntimeRequestError(
                  "forbidden",
                  "subscriptions do not apply to workflow_node sessions",
                );
              }
            } catch (e) {
              if (e instanceof RuntimeRequestError) throw e;
            }
          }

          const addList = options.addFactory
            ? options.addFactory({
                callerDepth,
                callerIsRoot,
                targetDepth: expectedRootDepth,
              })
            : (options.add ?? []);
          if (options.addFactory && addList.length === 0) {
            throw new RuntimeRequestError("invalid_options", "subscribe spec required");
          }
          for (const rec of addList) {
            if (rec.subscriber_session_id !== options.subscriberSid) {
              throw new RuntimeRequestError(
                "forbidden",
                `subscription subscriber_session_id '${rec.subscriber_session_id}' must match caller session '${options.subscriberSid}'`,
              );
            }
          }

          // Penetrating BFS through ALL descendants (including closed/suspended, Design 290 P0-4 / D290-P1-2).
          // Separate active cap (256) vs total scan cap (10_000), open-first ordering, and 200-item IN chunking.
          const MAX_OPEN_SUBTREE_NODES = 256;
          const MAX_SCAN_NODES = 10_000;
          const IN_CHUNK_SIZE = 200;
          const allDescendantSids = new Set<string>();
          const openNodes: Array<{
            sid: string;
            depth: number;
            parentSid: string | null;
            cfg: Record<string, unknown>;
            closedRevivable: boolean;
          }> = [];
          const anyAddIncludeFuture = isAdd && addList.some((r) => r.include_future);
          const includeClosedRevivable = isRemove || anyAddIncludeFuture;
          const checkParents = new Set<string>();
          const visited = new Set<string>();

          let frontier: string[];
          let firstHop = true;
          if (isAll) {
            const directRows = await tx.fetchall(
              `SELECT session_id FROM ${this.s} ` +
                "WHERE parent_session_id=? AND tenant_id=? AND principal_id=? " +
                "ORDER BY CASE WHEN lifecycle='open' THEN 0 ELSE 1 END, depth ASC, session_id ASC",
              [options.subscriberSid, tenantId, principalId],
            );
            frontier = directRows.map((r) => String(r.session_id));
          } else {
            frontier = [target!.session_id];
          }

          while (frontier.length > 0) {
            const rows: Row[] = [];
            for (let i = 0; i < frontier.length; i += IN_CHUNK_SIZE) {
              const chunk = frontier.slice(i, i + IN_CHUNK_SIZE);
              const ph = chunk.map(() => "?").join(",");
              const chunkRows = firstHop
                ? await tx.fetchall(
                    `SELECT session_id,parent_session_id,depth,session_kind,descriptor_json,result_route_json,lifecycle ` +
                      `FROM ${this.s} WHERE session_id IN (${ph}) AND tenant_id=? AND principal_id=? ` +
                      "ORDER BY CASE WHEN lifecycle='open' THEN 0 ELSE 1 END, depth ASC, session_id ASC",
                    [...chunk, tenantId, principalId],
                  )
                : await tx.fetchall(
                    `SELECT session_id,parent_session_id,depth,session_kind,descriptor_json,result_route_json,lifecycle ` +
                      `FROM ${this.s} WHERE parent_session_id IN (${ph}) AND tenant_id=? AND principal_id=? ` +
                      "ORDER BY CASE WHEN lifecycle='open' THEN 0 ELSE 1 END, depth ASC, session_id ASC",
                    [...chunk, tenantId, principalId],
                  );
              rows.push(...chunkRows);
            }
            firstHop = false;
            const nextFrontier: string[] = [];
            for (const row of rows) {
              const sid = String(row.session_id);
              if (visited.has(sid)) continue;
              if (visited.size >= MAX_SCAN_NODES) {
                throw new CapacityError(
                  `subtree scan limit exceeded (${MAX_SCAN_NODES} descendant sessions); target a narrower sub_session`,
                );
              }
              visited.add(sid);
              allDescendantSids.add(sid);
              nextFrontier.push(sid);
              const rowLc = String(row.lifecycle);
              const isOpenAgent = rowLc === "open" && String(row.session_kind) === "agent";
              const isClosedRevivableAgent =
                includeClosedRevivable &&
                rowLc === "closed" &&
                String(row.session_kind) === "agent" &&
                parseRewakeQuota(tryParseOptionalJson<Record<string, unknown>>(row.result_route_json)) >= 1;
              if (isOpenAgent || isClosedRevivableAgent) {
                let cfg: Record<string, unknown> = {};
                try {
                  const parsed = JSON.parse(String(row.descriptor_json)) as {
                    config?: Record<string, unknown>;
                  };
                  cfg = parsed.config ?? {};
                } catch {
                  cfg = {};
                }
                if (!("workflow_node" in cfg)) {
                  if (openNodes.length >= MAX_OPEN_SUBTREE_NODES) {
                    throw new CapacityError(
                      `active subtree limit exceeded (${MAX_OPEN_SUBTREE_NODES} open agent sessions); target a narrower sub_session`,
                    );
                  }
                  openNodes.push({
                    sid,
                    depth: asInt(row.depth),
                    parentSid: row.parent_session_id == null ? null : String(row.parent_session_id),
                    cfg,
                    closedRevivable: isClosedRevivableAgent,
                  });
                  checkParents.add(sid);
                }
              }
            }
            frontier = nextFrontier;
          }
          if (!isAll && target !== null) {
            allDescendantSids.add(target.session_id);
          }

          const writeCallerSeed = isAll && isAdd && addList.some((r) => r.include_future);
          const lockCaller = isAdd || isRemove || options.ownerEpoch != null;

          // Design 217 deep-first lock order: descendants (depth DESC, sid ASC), caller LAST.
          openNodes.sort((a, b) =>
            b.depth !== a.depth ? b.depth - a.depth : a.sid < b.sid ? -1 : a.sid > b.sid ? 1 : 0,
          );
          const lockedRows = new Map<string, Row>();
          for (const item of openNodes) {
            const lrow = await lockSessionRow(tx, this.s, item.sid);
            if (lrow) lockedRows.set(item.sid, lrow);
          }
          // Ensure exact target is locked even if it transitioned concurrently before lock acquisition.
          if (!isAll && target !== null && !lockedRows.has(target.session_id)) {
            const lroot = await lockSessionRow(tx, this.s, target.session_id);
            if (lroot) lockedRows.set(target.session_id, lroot);
          }
          let callerLocked: Row | null = null;
          if (lockCaller) {
            callerLocked = await lockSessionRow(tx, this.s, options.subscriberSid);
            if (callerLocked) {
              lockedRows.set(options.subscriberSid, callerLocked);
              if (
                options.ownerEpoch != null &&
                (String(callerLocked.lifecycle) !== "open" ||
                  String(callerLocked.execution_state) !== "running" ||
                  asInt(callerLocked.owner_epoch) !== Math.trunc(options.ownerEpoch))
              ) {
                throw new SessionLeaseLost(options.subscriberSid);
              }
              if (isAdd && String(callerLocked.lifecycle) !== "open") {
                throw new RuntimeRequestError("session_closed", "caller session is not open");
              }
            } else if (options.ownerEpoch != null) {
              throw new SessionLeaseLost(options.subscriberSid);
            } else if (isAdd) {
              throw new RuntimeRequestError("not_found", "caller session");
            }
          }

          // Post-lock target liveness, ancestor chain & depth drift re-verification (Design 290 P1-7 TOCTOU guard).
          let lockedRootDepth: number | null = null;
          if (!isAll && target !== null) {
            const lockedRoot = lockedRows.get(target.session_id);
            if (!lockedRoot) throw new RuntimeRequestError("not_found");
            if (isAdd && String(lockedRoot.lifecycle) !== "open") {
              throw new RuntimeRequestError("session_closed");
            }
            const lockedParent =
              lockedRoot.parent_session_id == null ? null : String(lockedRoot.parent_session_id);
            const stillDescendant = await this.isAncestor(tx, lockedParent, options.subscriberSid);
            if (!stillDescendant) {
              throw new RuntimeRequestError(
                "forbidden",
                `target session '${target.session_id}' is no longer a descendant of '${options.subscriberSid}'`,
              );
            }
            lockedRootDepth = asInt(lockedRoot.depth);
          }

          if (isAdd && callerLocked) {
            const actualCallerDepth = asInt(callerLocked.depth);
            const actualCallerIsRoot = callerLocked.parent_session_id == null;
            const callerDrifted = actualCallerDepth !== callerDepth || actualCallerIsRoot !== callerIsRoot;
            const targetDrifted =
              !isAll && expectedRootDepth !== null && lockedRootDepth !== expectedRootDepth;

            if (options.addFactory) {
              if (callerDrifted || targetDrifted) {
                throw new TopologyRetry();
              }
            } else {
              const staticCallerMismatch =
                callerDrifted ||
                (options.expectedCallerDepth != null && actualCallerDepth !== options.expectedCallerDepth) ||
                addList.some((r) => r.origin_depth !== actualCallerDepth);
              const staticTargetMismatch =
                targetDrifted ||
                (!isAll &&
                  options.expectedTargetDepth != null &&
                  lockedRootDepth !== options.expectedTargetDepth);
              if (staticCallerMismatch || staticTargetMismatch) {
                throw new RuntimeRequestError("request_conflict", "concurrent depth shift during subscribe");
              }
            }
          }

          // Post-lock topology re-verification (Design 290 P1-2)
          for (const item of openNodes) {
            const lrow = lockedRows.get(item.sid);
            if (!lrow) continue;
            const curParent = lrow.parent_session_id == null ? null : String(lrow.parent_session_id);
            if (asInt(lrow.depth) !== item.depth || curParent !== item.parentSid) {
              throw new TopologyRetry();
            }
          }
          const knownAll = new Set<string>(allDescendantSids);
          if (writeCallerSeed || (isAll && isRemove)) {
            checkParents.add(options.subscriberSid);
            knownAll.add(options.subscriberSid);
          }
          if (checkParents.size > 0) {
            const cpArr = [...checkParents].sort();
            for (let i = 0; i < cpArr.length; i += IN_CHUNK_SIZE) {
              const chunk = cpArr.slice(i, i + IN_CHUNK_SIZE);
              const ph = chunk.map(() => "?").join(",");
              const crows = await tx.fetchall(
                `SELECT session_id FROM ${this.s} ` +
                  `WHERE parent_session_id IN (${ph}) AND tenant_id=? AND principal_id=? ` +
                  "AND lifecycle='open' AND session_kind='agent'",
                [...chunk, tenantId, principalId],
              );
              for (const cr of crows) {
                const csid = String(cr.session_id);
                if (!knownAll.has(csid)) {
                  throw new TopologyRetry();
                }
              }
            }
          }

          let updatedSessions = 0;
          const updatedDescriptors: Array<{ sessionId: string; descriptor: RuntimeDescriptor }> = [];
          const removedSubIdSet = new Set<string>();
          let removedRules = 0;
          let activeCount = 0;
          const allActiveCallerSubIds = new Set<string>();
          if (isAll && !writeCallerSeed && !isRemove && callerLocked !== null) {
            try {
              const cDesc = JSON.parse(String(callerLocked.descriptor_json ?? "{}")) as {
                config?: Record<string, unknown>;
              };
              for (const s of parsePersistedSubscriptions(cDesc.config?.event_subscriptions)) {
                if (
                  s.subscriber_session_id === options.subscriberSid &&
                  (s.expires_at_ms === null || effNowMs < s.expires_at_ms)
                ) {
                  allActiveCallerSubIds.add(s.sub_id);
                }
              }
            } catch {
              // ignore malformed caller descriptor
            }
          }
          const remainingRulesMap = new Map<string, EventSubscriptionRecord>();

          const nodesToUpdate: Array<{ sid: string; depth: number; closedRevivable: boolean }> =
            openNodes.map((n) => ({
              sid: n.sid,
              depth: n.depth,
              closedRevivable: n.closedRevivable,
            }));
          if ((writeCallerSeed || (isAll && isRemove)) && callerLocked !== null) {
            nodesToUpdate.push({ sid: options.subscriberSid, depth: callerDepth, closedRevivable: false });
          }

          for (const item of nodesToUpdate) {
            const srow = lockedRows.get(item.sid);
            if (!srow || String(srow.session_kind) !== "agent") {
              continue;
            }
            const sLc = String(srow.lifecycle);
            const isClosedRevivableLive =
              sLc === "closed" &&
              parseRewakeQuota(tryParseOptionalJson<Record<string, unknown>>(srow.result_route_json)) >= 1;
            if (sLc !== "open" && !(includeClosedRevivable && isClosedRevivableLive)) {
              continue;
            }
            const rawDescJson = String(srow.descriptor_json);
            const curParsed = validateRuntimeDescriptor(JSON.parse(rawDescJson) as Record<string, unknown>);
            if (curParsed.config?.workflow_node) continue;

            const extractIdentity = (cfg: Record<string, unknown>) => {
              const rawCs =
                cfg.child_spec && typeof cfg.child_spec === "object" && !Array.isArray(cfg.child_spec)
                  ? (cfg.child_spec as Record<string, unknown>)
                  : null;
              const rawDef = cfg.specialist_definition ?? rawCs?.definition ?? cfg.definition;
              const sDef = typeof rawDef === "string" && rawDef.trim() ? rawDef.trim() : null;
              const sAliases = Array.isArray(cfg.specialist_definition_aliases)
                ? cfg.specialist_definition_aliases
                    .filter((a): a is string => typeof a === "string" && a.trim().length > 0)
                    .map((a) => a.trim())
                : [];
              const rawName = rawCs?.name ?? cfg.name;
              const sName = typeof rawName === "string" && rawName.trim() ? rawName.trim() : null;
              return { sDef, sAliases, sName };
            };

            const applySubUpdate = (
              rawJson: string,
              recordMetrics: boolean,
            ): {
              changed: boolean;
              desc: RuntimeDescriptor;
              json: string;
              hash: string;
              finalSubs: EventSubscriptionRecord[];
            } => {
              const parsedDesc = validateRuntimeDescriptor(JSON.parse(rawJson) as Record<string, unknown>);
              const cfgObj = (parsedDesc.config ?? {}) as Record<string, unknown>;
              let subs = parsePersistedSubscriptions(cfgObj.event_subscriptions);

              if (isRemove && options.removeSubIds != null) {
                const kept: EventSubscriptionRecord[] = [];
                for (const s of subs) {
                  const matchesCaller = s.subscriber_session_id === options.subscriberSid;
                  const matchesId = options.removeSubIds === "*" || options.removeSubIds.has(s.sub_id);
                  if (matchesCaller && matchesId) {
                    if (recordMetrics) {
                      removedRules += 1;
                      removedSubIdSet.add(s.sub_id);
                    }
                  } else {
                    kept.push(s);
                    if (recordMetrics && matchesCaller) {
                      remainingRulesMap.set(s.sub_id, s);
                    }
                  }
                }
                subs = kept;
              }

              if (isAdd) {
                const { sDef, sAliases, sName } = extractIdentity(cfgObj);
                const applicable: EventSubscriptionRecord[] = [];
                for (const r of addList) {
                  if (item.sid === options.subscriberSid) {
                    if (r.include_future) applicable.push(r);
                  } else if (isClosedRevivableLive) {
                    // Design 291: closed revivable descendants only receive future:on rules (silently capped).
                    if (r.include_future && (r.max_depth === null || item.depth <= r.max_depth)) {
                      applicable.push(r);
                    }
                  } else if (r.include_future) {
                    if (r.max_depth === null || item.depth <= r.max_depth) {
                      applicable.push(r);
                    }
                  } else {
                    // Snapshot mode (future:off): attach ONLY to matching existing nodes
                    if (
                      r.min_depth <= item.depth &&
                      (r.max_depth === null || item.depth <= r.max_depth) &&
                      matchesSubscriptionIdentity(r, {
                        sourceDefinition: sDef,
                        sourceDefinitionAliases: sAliases,
                        sourceName: sName,
                      })
                    ) {
                      applicable.push(r);
                    }
                  }
                }
                if (applicable.length > 0) {
                  // D290-P1-1: prune expired TTL rules before merging and quota checking so expired rules never jam quotas.
                  const byKey = new Map<string, EventSubscriptionRecord>();
                  for (const s of subs) {
                    if (s.expires_at_ms !== null && effNowMs >= s.expires_at_ms) continue;
                    byKey.set(`${s.subscriber_session_id}\0${s.sub_id}`, s);
                  }
                  for (const r of applicable) {
                    if (r.expires_at_ms !== null && effNowMs >= r.expires_at_ms) continue;
                    byKey.set(`${r.subscriber_session_id}\0${r.sub_id}`, r);
                  }
                  subs = [...byKey.values()];
                  if (isClosedRevivableLive) {
                    subs = enforceSubscriptionQuotasSilently(subs);
                  } else {
                    checkSubscriptionQuotas(subs);
                  }
                }
              }

              const nextConfig = { ...cfgObj };
              if (subs.length > 0) {
                nextConfig.event_subscriptions = subs;
              } else {
                delete nextConfig.event_subscriptions;
              }
              const nextDesc = validateRuntimeDescriptor({ ...parsedDesc, config: nextConfig });
              const nextJson = canonicalJson(nextDesc);
              return {
                changed: nextJson !== canonicalJson(parsedDesc),
                desc: nextDesc,
                json: nextJson,
                hash: descriptorHash(nextDesc),
                finalSubs: subs,
              };
            };

            const curUpd = applySubUpdate(rawDescJson, true);
            const hasStaged =
              srow.next_descriptor_json != null && String(srow.next_descriptor_json).length > 0;
            const stagedUpd = hasStaged ? applySubUpdate(String(srow.next_descriptor_json), false) : null;

            for (const s of curUpd.finalSubs) {
              if (
                s.subscriber_session_id === options.subscriberSid &&
                (s.expires_at_ms === null || effNowMs < s.expires_at_ms)
              ) {
                allActiveCallerSubIds.add(s.sub_id);
              }
            }

            if (!curUpd.changed && !stagedUpd?.changed) continue;

            if (stagedUpd?.changed) {
              await tx.execute(
                `UPDATE ${this.s} SET descriptor_json=?,descriptor_hash=?,` +
                  `next_descriptor_json=?,next_descriptor_hash=?,updated_at=${now} WHERE session_id=?`,
                [curUpd.json, curUpd.hash, stagedUpd.json, stagedUpd.hash, item.sid],
              );
            } else {
              await tx.execute(
                `UPDATE ${this.s} SET descriptor_json=?,descriptor_hash=?,updated_at=${now} WHERE session_id=?`,
                [curUpd.json, curUpd.hash, item.sid],
              );
            }
            updatedSessions += 1;
            if (curUpd.changed) {
              updatedDescriptors.push({ sessionId: item.sid, descriptor: curUpd.desc });
            }
          }
          activeCount = allActiveCallerSubIds.size;

          // Inbox cleanup on subscriberSid (covers BOTH un-claimed wake=0 and wake=1 rows, Design 290 P1-4 / R2-1).
          let voidedPendingEvents = 0;
          let prunedPendingEvents = 0;
          let remainingCoalesced = 0;
          if (isRemove && options.removeSubIds != null && callerLocked !== null) {
            const pendingSubEvts = await tx.fetchall(
              `SELECT id,item_id,wake,content_bytes,meta_json FROM ${this.q} ` +
                "WHERE session_id=? AND status='pending' AND item_id LIKE 'sub!_evt:%' ESCAPE '!' ORDER BY id ASC",
              [options.subscriberSid],
            );
            const toVoid: number[] = [];
            const toPrune: { id: number; nextMetaJson: string }[] = [];
            let freedBytes = 0;
            let voidWakes = 0;
            for (const pr of pendingSubEvts) {
              if (!String(pr.item_id ?? "").startsWith("sub_evt:")) continue;
              const qWake = asInt(pr.wake);
              const rawMeta = tryParseOptionalJson<unknown>(pr.meta_json);
              const meta =
                rawMeta !== null && typeof rawMeta === "object" && !Array.isArray(rawMeta)
                  ? (rawMeta as Record<string, unknown>)
                  : null;
              if (meta === null && pr.meta_json != null && String(pr.meta_json).length > 0) {
                toVoid.push(asInt(pr.id));
                freedBytes += asInt(pr.content_bytes);
                voidWakes += qWake;
                continue;
              }
              const se = meta?.sub_evt as Record<string, unknown> | undefined;
              const sourceSid = typeof se?.source_session_id === "string" ? se.source_session_id : null;
              const isCoalesced = meta?.coalesce_due_ms != null;
              const inScope = isAll || (sourceSid !== null && allDescendantSids.has(sourceSid));
              if (inScope) {
                const subIds = Array.isArray(se?.sub_ids) ? (se.sub_ids as unknown[]).map(String) : [];
                if (options.removeSubIds === "*") {
                  toVoid.push(asInt(pr.id));
                  freedBytes += asInt(pr.content_bytes);
                  voidWakes += qWake;
                  continue;
                }
                const matchedAny = subIds.some((id) => (options.removeSubIds as ReadonlySet<string>).has(id));
                if (matchedAny) {
                  const remaining = subIds.filter(
                    (id) => !(options.removeSubIds as ReadonlySet<string>).has(id),
                  );
                  if (remaining.length === 0) {
                    toVoid.push(asInt(pr.id));
                    freedBytes += asInt(pr.content_bytes);
                    voidWakes += qWake;
                    continue;
                  }
                  const nextMeta = {
                    ...meta,
                    sub_evt: { ...se, sub_ids: remaining },
                  };
                  toPrune.push({ id: asInt(pr.id), nextMetaJson: canonicalJson(nextMeta) });
                }
              }
              if (isCoalesced && qWake === 0) {
                remainingCoalesced += 1;
              }
            }
            for (const p of toPrune) {
              await tx.execute(`UPDATE ${this.q} SET meta_json=? WHERE id=? AND status='pending'`, [
                p.nextMetaJson,
                p.id,
              ]);
              prunedPendingEvents += 1;
            }
            if (toVoid.length > 0) {
              for (let i = 0; i < toVoid.length; i += IN_CHUNK_SIZE) {
                const chunk = toVoid.slice(i, i + IN_CHUNK_SIZE);
                const ph = chunk.map(() => "?").join(",");
                await tx.execute(
                  `UPDATE ${this.q} SET status='void',terminal_status='cancelled',cancel_by='removed',` +
                    `error_code='unsubscribed',delivered_send_index=NULL,delivered_seq=NULL,delivered_at=NULL,` +
                    `result_send_index=NULL,completed_at=${now} WHERE id IN (${ph}) AND status='pending'`,
                  chunk,
                );
              }
              const pCnt = toVoid.length;
              // Design 290 Note 1: execution_state=CASE ... MUST precede wake_pending_count=... for MySQL!
              // Never decrement monotonic wake_inbox_seq.
              await tx.execute(
                `UPDATE ${this.s} SET ` +
                  "execution_state=CASE WHEN execution_state='queued' AND wake_pending_count<=? " +
                  "THEN 'idle' ELSE execution_state END," +
                  "wake_pending_count=CASE WHEN wake_pending_count>=? THEN wake_pending_count-? ELSE 0 END," +
                  "pending_count=CASE WHEN pending_count>=? THEN pending_count-? ELSE 0 END," +
                  "pending_bytes=CASE WHEN pending_bytes>=? THEN pending_bytes-? ELSE 0 END," +
                  `updated_at=${now} WHERE session_id=?`,
                [voidWakes, voidWakes, voidWakes, pCnt, pCnt, freedBytes, freedBytes, options.subscriberSid],
              );
              voidedPendingEvents = pCnt;
            }
          }

          return {
            updatedSessions,
            updatedDescriptors,
            removedSubIds: [...removedSubIdSet].sort(),
            removedRules,
            activeCount,
            voidedPendingEvents,
            prunedPendingEvents,
            remainingCoalesced,
            remainingRules: summarizeActiveSubscriptions([...remainingRulesMap.values()], {
              nowMs: effNowMs,
            }),
          };
        });
      } catch (err) {
        if (err instanceof TopologyRetry || isDeadlockError(err)) {
          if (attempt === MAX_RETRIES - 1) {
            if (isDeadlockError(err)) throw err;
            throw new RuntimeRequestError(
              "request_conflict",
              "concurrent subtree mutation during subscription update",
            );
          }
          continue;
        }
        throw err;
      }
    }
    throw new RuntimeRequestError(
      "request_conflict",
      "concurrent subtree mutation during subscription update",
    );
  }
}
