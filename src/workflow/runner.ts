import { type RuntimeDescriptor, validateRuntimeDescriptor } from "../canonical/descriptors.js";
import { CapacityError, RuntimeRequestError, SessionLeaseLost, WaitTimeout } from "../canonical/errors.js";
import {
  descriptorHash,
  requestHash,
  rootCreationIdentityHash,
  workflowDriverSessionId,
  workflowStartMessageId,
} from "../canonical/hashes.js";
import {
  createInputRef,
  createTargetRef,
  createTrustedActor,
  type InputRef,
  type MessageRef,
  PROTOCOL_VERSION,
  type TargetRef,
  type TerminalStatus,
  type TrustedActor,
} from "../canonical/identifiers.js";
import { canonicalJson, sha256Canonical } from "../canonical/json.js";
import { parseStructured } from "../core/structured.js";
import { addUsage, emptyUsage, normalizeUsage } from "../llm/usage.js";
import type { RuntimeClient } from "../runtime/client.js";
import type { Runtime } from "../runtime/runtime.js";
import { asInt, isDuplicateKeyError, lockSessionRow, nowSql } from "../store/db.js";
import type { ClaimedBatch } from "../store/runtime_input_store.js";
import { getRuntimeEnv, type RuntimeEnv } from "../tools/env.js";
import { planContinuation } from "./continuation.js";
import {
  getJournalEntry,
  listWorkflowNodeEntries,
  putFencedJournalEntry,
  putJournalEntry,
  type WorkflowNodeJournalRecord,
  type WorkflowRunJournalRecord,
  workflowNodeKey,
  workflowRunKey,
} from "./journal.js";
import { type AgentNode, type WhenCondition, type WorkflowNode, WorkflowSpec } from "./spec.js";
import {
  DEFAULT_PREVIEW_LINES,
  FILEREF_RE,
  FILEREF_SLICE_RE,
  guardSubstitutedValue,
  unescapeWorkflowInputValue,
} from "./yaml.js";

export interface AgentResult {
  node_id: string;
  session_id: string;
  status: string;
  final_text: string;
  structured_output: unknown;
  error?: string | null;
}

export interface WorkflowResult {
  run_id: string;
  status: TerminalStatus;
  results: Record<string, AgentResult>;
  final: AgentResult | null;
  errors: string[];
  cancel_by: string | null;
}

export class WorkflowRunHandle {
  readonly client: RuntimeClient;
  readonly actor: TrustedActor;
  readonly target: TargetRef;
  readonly inputRef: InputRef;
  readonly runId: string;
  readonly newlyCreated: boolean;

  constructor(
    client: RuntimeClient,
    actor: TrustedActor,
    target: TargetRef,
    inputRef: InputRef,
    runId?: string,
    newlyCreated = true,
  ) {
    if (inputRef.store_id !== target.store_id || inputRef.session_id !== target.session_id) {
      throw new RuntimeRequestError("invalid_options", "workflow handle target/start mismatch");
    }
    this.client = client;
    this.actor = actor;
    this.target = target;
    this.inputRef = inputRef;
    this.runId = runId ?? inputRef.message_id;
    this.newlyCreated = newlyCreated;
  }

  async wait(options: { deadlineMs?: number; pollIntervalMs?: number } = {}): Promise<WorkflowResult> {
    const res = await this.client.wait(this.inputRef, {
      actor: this.actor,
      deadlineMs: options.deadlineMs,
      pollIntervalMs: options.pollIntervalMs,
    });
    const data = res.structured_output as Partial<WorkflowResult> | null;
    if (!data || typeof data !== "object") {
      return {
        run_id: this.runId,
        status: res.status,
        results: {},
        final: null,
        errors: res.error ? [res.error] : [],
        cancel_by: res.cancel_by,
      };
    }
    return {
      run_id: data.run_id ?? this.runId,
      status: (data.status as TerminalStatus) ?? res.status,
      results: data.results ?? {},
      final: data.final ?? null,
      errors: data.errors ?? [],
      cancel_by: data.cancel_by ?? res.cancel_by ?? null,
    };
  }

  async resume(options: { nodeId: string; message: string; messageId: string }): Promise<WorkflowRunHandle> {
    return resumeRun(this.client, this.target, {
      nodeId: options.nodeId,
      message: options.message,
      messageId: options.messageId,
      actor: this.actor,
    });
  }
}

export async function submitWorkflow(
  client: RuntimeClient,
  parentTarget: TargetRef,
  rawSpec: WorkflowSpec | Record<string, unknown>,
  options: {
    messageId: string;
    actor: TrustedActor;
    descriptor?: RuntimeDescriptor | Record<string, unknown> | null;
    note?: string | null;
    allowedTools?: readonly string[] | null;
    toolExclude?: readonly string[] | null;
    allowedSkills?: readonly string[] | null;
    ownerEpoch?: number | null;
    syncWait?: { message_id?: string; parent_owner_epoch: number; parent_cancel_seq: number } | null;
    deferWake?: boolean;
  },
): Promise<WorkflowRunHandle> {
  const spec = WorkflowSpec.fromJson(rawSpec);
  const store = client.store;
  const port = client.port;

  port.checkStore(parentTarget);
  const authorizedParent = await port.authorizeSession(parentTarget, options.actor);

  let baseDesc: RuntimeDescriptor;
  if (options.descriptor) {
    baseDesc = validateRuntimeDescriptor(options.descriptor as Record<string, unknown>);
  } else {
    baseDesc = validateRuntimeDescriptor(
      JSON.parse(String(authorizedParent.descriptor_json)) as Record<string, unknown>,
    );
  }

  const driverSid = workflowDriverSessionId(
    parentTarget.store_id,
    parentTarget.session_id,
    options.messageId,
    options.actor.call_ref ?? null,
    options.actor.tool_call_id ?? null,
  );
  const driverTarget = createTargetRef(parentTarget.store_id, driverSid);
  const startMid = workflowStartMessageId(parentTarget.store_id, driverSid);
  const startRef = createInputRef(parentTarget.store_id, driverSid, startMid);

  const wfEntry: Record<string, unknown> = {
    spec: spec.toDict(),
  };
  if (options.note?.trim()) wfEntry.note = options.note.trim();
  if (options.allowedTools !== undefined && options.allowedTools !== null) {
    wfEntry.allowed_tools = [...new Set(options.allowedTools)].sort();
  }
  if (options.toolExclude !== undefined && options.toolExclude !== null && options.toolExclude.length > 0) {
    wfEntry.tool_exclude = [...new Set(options.toolExclude.map((t) => t.trim()).filter(Boolean))].sort();
  }
  if (options.allowedSkills !== undefined && options.allowedSkills !== null) {
    wfEntry.allowed_skills = [...new Set(options.allowedSkills)].sort();
  }

  const driverDesc = validateRuntimeDescriptor({
    ...baseDesc,
    kind: "workflow_driver",
    config: {
      ...baseDesc.config,
      workflow: wfEntry,
    },
  });

  const startedAtMs = Date.now();
  const initialJournal: WorkflowRunJournalRecord = {
    version: 1,
    run_id: startMid,
    driver_target: driverTarget,
    start_input_ref: startRef,
    caller_target: parentTarget,
    definition_ref: startRef,
    created_at_ms: startedAtMs,
    attempt_started_at_ms: startedAtMs,
    status: "running",
    cancel_by: null,
    result: null,
    result_seq: null,
    aggregate_delivered: false,
    continuation: {},
    execution_revision: 0,
    ...(options.note?.trim() ? { note: options.note.trim() } : {}),
  };

  const identity = rootCreationIdentityHash({
    storeId: store.storeId,
    parentSessionId: parentTarget.session_id,
    creationCallRef: options.actor.call_ref ?? null,
    creationToolCallId: options.actor.tool_call_id ?? null,
    descriptor: driverDesc,
    startInputMessageId: startMid,
  });

  const content = canonicalJson(spec.input);
  const meta = canonicalJson({ accepted_protocol: PROTOCOL_VERSION });
  const contentBytes = Buffer.byteLength(content, "utf8") + Buffer.byteLength(meta, "utf8");
  if (contentBytes > port.inboxByteLimit) throw new CapacityError();
  const reqHash = requestHash(driverTarget, spec.input, "normal");
  const route: Record<string, unknown> = {
    target: parentTarget,
    input_ref: startRef,
    result_kind: "workflow_result",
  };
  if (options.syncWait) {
    route.sync_wait = {
      message_id: options.syncWait.message_id || startMid,
      parent_owner_epoch: Math.trunc(options.syncWait.parent_owner_epoch),
      parent_cancel_seq: Math.trunc(options.syncWait.parent_cancel_seq),
    };
  }
  const now = nowSql(store.db.dialect);

  let newlyCreated = false;
  let existingQueued = false;
  try {
    newlyCreated = await store.db.transaction(async (tx) => {
      const existing = await lockSessionRow(tx, store.t.sessions, driverSid);
      const parentRow = await lockSessionRow(tx, store.t.sessions, parentTarget.session_id);
      if (!parentRow) throw new RuntimeRequestError("not_found", "parent session");
      if (
        options.ownerEpoch != null &&
        (String(parentRow.execution_state) !== "running" ||
          asInt(parentRow.owner_epoch) !== Math.trunc(options.ownerEpoch))
      ) {
        throw new SessionLeaseLost(parentTarget.session_id);
      }
      if (String(parentRow.lifecycle) !== "open") throw new RuntimeRequestError("session_closed");
      if (
        String(parentRow.tenant_id) !== options.actor.tenant_id ||
        String(parentRow.principal_id) !== options.actor.principal_id
      ) {
        throw new RuntimeRequestError("forbidden");
      }

      if (existing) {
        if (String(existing.creation_identity_hash) !== identity) {
          throw new RuntimeRequestError("creation_conflict");
        }
        existingQueued = String(existing.execution_state) === "queued";
        return false;
      }

      // Design 299 P1-2: driver is at parent.depth + 1 and its leaves are at parent.depth + 2.
      const depth = asInt(parentRow.depth) + 1;
      if (depth + 1 > store.maxSpawnDepth) {
        throw new RuntimeRequestError(
          "forbidden",
          `max spawn depth exceeded (workflow leaves require parent.depth + 2 <= ${store.maxSpawnDepth})`,
        );
      }
      // In sync mode, skip marking has_child_workflow on non-root parent (0 extra parent SQL;
      // promoteSyncWaitToAsync sets has_async_waits atomically if sync wait times out to bg).
      if (!options.syncWait && parentRow.result_route_json) {
        try {
          const pr = JSON.parse(String(parentRow.result_route_json)) as Record<string, unknown>;
          if (!pr.has_child_workflow) {
            pr.has_child_workflow = true;
            await tx.execute(
              `UPDATE ${store.t.sessions} SET result_route_json=?,updated_at=${now} WHERE session_id=?`,
              [canonicalJson(pr), parentTarget.session_id],
            );
          }
        } catch {
          // ignore malformed route
        }
      }
      await tx.execute(
        `INSERT INTO ${store.t.sessions} (` +
          "session_id,parent_session_id,created_by_session_id,root_session_id,depth," +
          "session_kind,descriptor_json,descriptor_hash,creation_identity_hash," +
          "creation_call_ref_json,creation_tool_call_id,start_input_message_id," +
          "tenant_id,principal_id,result_route_json,cancel_propagation," +
          "execution_state,inbox_version,wake_inbox_seq,wake_pending_count,pending_count,pending_bytes," +
          `created_at,updated_at) VALUES (?,?,?,?,?,'workflow_driver',?,?,?,?,?,?,?,?,?,'independent','queued',1,1,1,1,?,${now},${now})`,
        [
          driverSid,
          parentTarget.session_id,
          options.actor.session_id,
          String(parentRow.root_session_id),
          depth,
          canonicalJson(driverDesc),
          descriptorHash(driverDesc),
          identity,
          options.actor.call_ref ? canonicalJson(options.actor.call_ref) : null,
          options.actor.tool_call_id ?? null,
          startMid,
          options.actor.tenant_id,
          options.actor.principal_id,
          canonicalJson(route),
          contentBytes,
        ],
      );

      await tx.execute(
        `INSERT INTO ${store.t.follow_up_queue} (` +
          "session_id,item_id,inbox_version,kind,priority,wake,status," +
          "reply_to_session_id,reply_result_kind,content_json,content_bytes," +
          "meta_json,request_hash,result_kind,created_at" +
          `) VALUES (?,?,1,'user','normal',1,'pending',?,?,?,?,?,?,?,${now})`,
        [
          driverSid,
          startMid,
          parentTarget.session_id,
          "workflow_result",
          content,
          contentBytes,
          meta,
          reqHash,
          "workflow_result",
        ],
      );

      await putJournalEntry(store, driverSid, workflowRunKey(startMid), initialJournal, tx);
      return true;
    });
  } catch (err) {
    if (isDuplicateKeyError(err)) {
      const existing = await store.getSession(driverSid);
      if (existing && String(existing.creation_identity_hash) !== identity) {
        throw new RuntimeRequestError("creation_conflict");
      }
      newlyCreated = false;
      existingQueued = existing ? String(existing.execution_state) === "queued" : false;
    } else {
      throw err;
    }
  }

  if (!options.deferWake && (newlyCreated || existingQueued)) {
    await client.wakeTransport.publishWake(driverSid, { reason: "workflow_submit" });
  }
  return new WorkflowRunHandle(client, options.actor, driverTarget, startRef, startMid, newlyCreated);
}

function checkBudgetExhausted(
  budget: Record<string, unknown> | null | undefined,
  usage: Record<string, unknown> | undefined,
): void {
  if (!budget || !usage) return;
  const rawTotals =
    usage.totals && typeof usage.totals === "object" && !Array.isArray(usage.totals)
      ? (usage.totals as Record<string, unknown>)
      : usage;
  const numField = (obj: Record<string, unknown>, key: string): number | null =>
    typeof obj[key] === "number" && Number.isFinite(obj[key] as number) ? (obj[key] as number) : null;

  const stopPctRaw = numField(budget, "stop_at_remaining_pct");
  const stopFactor = stopPctRaw !== null && stopPctRaw > 0 && stopPctRaw <= 100 ? 1 - stopPctRaw / 100 : 1;

  const totalTokens =
    numField(rawTotals, "total_tokens") ??
    (numField(rawTotals, "prompt_tokens") ?? numField(rawTotals, "input_tokens") ?? 0) +
      (numField(rawTotals, "completion_tokens") ?? numField(rawTotals, "output_tokens") ?? 0);

  const checks: [string, number][] = [
    ["max_tokens", totalTokens],
    ["max_cost_usd", numField(rawTotals, "cost_usd") ?? 0],
    ["max_rounds", numField(rawTotals, "rounds") ?? 0],
    ["max_calls", numField(rawTotals, "calls") ?? 0],
  ];
  for (const [bKey, used] of checks) {
    const limit = numField(budget, bKey);
    if (limit !== null && limit > 0) {
      const effectiveLimit = limit * stopFactor;
      if (used >= effectiveLimit) {
        throw new RuntimeRequestError("budget_exceeded", `${bKey} (${used}/${effectiveLimit}) exceeded`);
      }
    }
  }
}

/**
 * Post-completion `resume_run`: validates finished driver journal (`aggregate_delivered === true`),
 * checks idempotency & `spec.budget`, computes monotone downstream closure via `planContinuation(spec, nodeId)`,
 * and enqueues a `workflow_resume` input onto the driver session WITHOUT mutating the journal before accept.
 */
export async function resumeRun(
  client: RuntimeClient,
  driverTarget: TargetRef,
  options: {
    nodeId: string;
    message: string;
    messageId: string;
    actor: TrustedActor;
    resumeMeta?: Record<string, unknown> | null;
    syncWait?: { message_id?: string; parent_owner_epoch: number; parent_cancel_seq: number } | null;
    deferWake?: boolean;
  },
): Promise<WorkflowRunHandle> {
  const store = client.store;
  const port = client.port;

  port.checkStore(driverTarget);
  const srow = await port.authorizeSession(driverTarget, options.actor);
  if (String(srow.session_kind) !== "workflow_driver") {
    throw new RuntimeRequestError("not_found", "workflow_driver session required");
  }
  const runId = String(srow.start_input_message_id ?? "");
  const driverDesc = validateRuntimeDescriptor(
    JSON.parse(String(srow.descriptor_json)) as Record<string, unknown>,
  );
  const wfCfg = driverDesc.config.workflow as Record<string, unknown> | undefined;
  if (!wfCfg?.spec || typeof wfCfg.spec !== "object") {
    throw new RuntimeRequestError("invalid_options", "workflow spec missing from driver descriptor");
  }
  const spec = WorkflowSpec.fromJson(wfCfg.spec as Record<string, unknown>);

  // Validate target node & downstream closure BEFORE touching DB state
  try {
    planContinuation(spec, options.nodeId);
  } catch (err) {
    throw new RuntimeRequestError("invalid_options", err instanceof Error ? err.message : String(err));
  }

  // Canonical resume payload matching spec/06-workflow-yaml.md & spec/09-workflow-manager.md
  const resumeInner: Record<string, unknown> = {
    node_id: options.nodeId,
    message: options.message,
  };
  if (options.resumeMeta && Object.keys(options.resumeMeta).length > 0) {
    resumeInner.resume_meta = options.resumeMeta;
  }
  const resumePayload = {
    workflow_resume: resumeInner,
  };
  const v = port.validateAcceptArgs(driverTarget, resumePayload, {
    messageId: options.messageId,
    wake: true,
    public: true,
  });
  if (v.contentBytes > port.inboxByteLimit) {
    throw new CapacityError();
  }
  const now = nowSql(store.db.dialect);

  // Atomic admission + enqueue inside ONE locked transaction (eliminates TOCTOU between check and accept).
  let newlyAccepted = false;
  let existingQueued = false;
  try {
    newlyAccepted = await store.db.transaction(async (tx) => {
      const locked = await lockSessionRow(tx, store.t.sessions, driverTarget.session_id);
      if (!locked) throw new RuntimeRequestError("not_found");
      // Check idempotency BEFORE lifecycle guards (matches accept() and Python resume_run)
      const existingItem = await tx.fetchone(
        `SELECT item_id, request_hash FROM ${store.t.follow_up_queue} WHERE session_id=? AND item_id=?`,
        [driverTarget.session_id, v.ref.message_id],
      );
      if (existingItem) {
        if (String(existingItem.request_hash) !== v.digest) {
          throw new RuntimeRequestError("request_conflict");
        }
        existingQueued = String(locked.execution_state) === "queued";
        return false;
      }
      if (String(locked.lifecycle) === "suspended") {
        throw new RuntimeRequestError("session_suspended");
      }
      if (String(locked.lifecycle) !== "open") {
        throw new RuntimeRequestError("session_closed");
      }
      const runDoc = await getJournalEntry<WorkflowRunJournalRecord>(
        store,
        driverTarget.session_id,
        workflowRunKey(runId),
        tx,
      );
      if (runDoc?.aggregate_delivered !== true || String(locked.execution_state) !== "idle") {
        throw new RuntimeRequestError("target_not_resumable", "Use send for a running leaf.");
      }
      const runUsage =
        runDoc.usage ??
        ((runDoc.result as Record<string, unknown> | null)?.usage as Record<string, unknown> | undefined);
      checkBudgetExhausted(spec.budget, runUsage);
      if (
        asInt(locked.pending_count) >= port.softPendingLimit ||
        asInt(locked.pending_bytes) + v.contentBytes > port.inboxByteLimit
      ) {
        throw new CapacityError();
      }
      const newVer = asInt(locked.inbox_version) + 1;
      const parentSid =
        locked.parent_session_id == null ? options.actor.session_id : String(locked.parent_session_id);
      if (options.syncWait) {
        const fallbackParent = parentSid
          ? createTargetRef(store.storeId, parentSid)
          : createTargetRef(store.storeId, driverTarget.session_id);
        const startFallbackRef = createInputRef(
          store.storeId,
          driverTarget.session_id,
          runId || v.ref.message_id,
        );
        const { routeJson } = await port.mergeSyncWaitIntoRouteTx(
          tx,
          driverTarget.session_id,
          locked.result_route_json,
          {
            message_id: options.syncWait.message_id || v.ref.message_id,
            parent_owner_epoch: Math.trunc(options.syncWait.parent_owner_epoch),
            parent_cancel_seq: Math.trunc(options.syncWait.parent_cancel_seq),
          },
          { target: fallbackParent, result_kind: "workflow_result" },
          startFallbackRef,
          String(locked.execution_state),
          asInt(locked.send_index),
        );
        await tx.execute(
          `UPDATE ${store.t.sessions} SET inbox_version=?,wake_inbox_seq=wake_inbox_seq+1,` +
            "cancel_by=NULL,wake_pending_count=wake_pending_count+1,pending_count=pending_count+1," +
            `pending_bytes=pending_bytes+?,execution_state='queued',result_route_json=?,updated_at=${now} WHERE session_id=?`,
          [newVer, v.contentBytes, routeJson, driverTarget.session_id],
        );
      } else {
        await tx.execute(
          `UPDATE ${store.t.sessions} SET inbox_version=?,wake_inbox_seq=wake_inbox_seq+1,` +
            "cancel_by=NULL,wake_pending_count=wake_pending_count+1,pending_count=pending_count+1," +
            `pending_bytes=pending_bytes+?,execution_state='queued',updated_at=${now} WHERE session_id=?`,
          [newVer, v.contentBytes, driverTarget.session_id],
        );
        // Spec 09 §2.1.3 #4: async resume_run after an earlier sync run must mark non-root parent async flags
        // (deep-first lock order: driver row is already locked, parent row locked second).
        if (parentSid) {
          const parentRow = await lockSessionRow(tx, store.t.sessions, parentSid);
          if (parentRow && parentRow.parent_session_id != null && parentRow.result_route_json != null) {
            try {
              const pr = JSON.parse(String(parentRow.result_route_json)) as Record<string, unknown>;
              if (!pr.has_child_workflow || !pr.has_async_waits) {
                pr.has_child_workflow = true;
                pr.has_async_waits = true;
                await tx.execute(
                  `UPDATE ${store.t.sessions} SET result_route_json=?,updated_at=${now} WHERE session_id=?`,
                  [canonicalJson(pr), parentSid],
                );
              }
            } catch {
              // ignore malformed route
            }
          }
        }
      }
      await tx.execute(
        `INSERT INTO ${store.t.follow_up_queue} (` +
          "session_id,item_id,inbox_version,kind,priority,wake,status," +
          "reply_to_session_id,reply_result_kind,content_json,content_bytes," +
          "meta_json,request_hash,result_kind,created_at,expires_at" +
          `) VALUES (?,?,?,'user','normal',1,'pending',NULL,NULL,?,?,?,?,NULL,${now},NULL)`,
        [driverTarget.session_id, v.ref.message_id, newVer, v.content, v.contentBytes, v.metaJson, v.digest],
      );
      return true;
    });
  } catch (err) {
    if (err instanceof RuntimeRequestError) throw err;
    if (isDuplicateKeyError(err)) {
      const ex = await store.db.fetchone(
        `SELECT item_id, request_hash FROM ${store.t.follow_up_queue} WHERE session_id=? AND item_id=?`,
        [driverTarget.session_id, v.ref.message_id],
      );
      if (ex) {
        if (String(ex.request_hash) !== v.digest) {
          throw new RuntimeRequestError("request_conflict");
        }
        newlyAccepted = false;
      } else {
        throw err;
      }
    } else {
      throw err;
    }
  }

  if (!options.deferWake && (newlyAccepted || existingQueued)) {
    await client.wakeTransport.publishWake(driverTarget.session_id, { reason: "workflow_resume" });
  }

  return new WorkflowRunHandle(client, options.actor, driverTarget, v.ref, runId, newlyAccepted);
}

// ── Graph Evaluator (executes inside RuntimeWorker, occupying 0 LLM slots) ──

function parseJsonBestEffort(text: string): unknown {
  const trimmed = text.trim();
  if (!trimmed) return null;
  const fenced = /```(?:json)?\s*([\s\S]*?)```/i.exec(trimmed);
  const candidate = fenced ? fenced[1]!.trim() : trimmed;
  try {
    return JSON.parse(candidate);
  } catch {
    return null;
  }
}

function resolveRefValue(ref: string, results: Map<string, AgentResult>): unknown {
  const [nodeId, ...rest] = ref.split(".");
  if (!nodeId) return undefined;
  const res = results.get(nodeId);
  if (!res) return undefined;
  if (rest.length === 0) return res.structured_output ?? res.final_text;
  let cur: unknown = res.structured_output;
  if (cur == null && res.final_text) {
    cur = parseJsonBestEffort(res.final_text);
  }
  for (const part of rest) {
    if (Array.isArray(cur) && part === "items") {
      continue;
    }
    if (cur && typeof cur === "object" && !Array.isArray(cur) && Object.hasOwn(cur, part)) {
      cur = (cur as Record<string, unknown>)[part];
    } else {
      return undefined;
    }
  }
  return cur;
}

function evalCondition(cond: WhenCondition, results: Map<string, AgentResult>): boolean {
  const val = resolveRefValue(cond.ref, results);
  switch (cond.op) {
    case "eq":
      return val === cond.value;
    case "ne":
      return val !== cond.value;
    case "in":
      return Array.isArray(cond.value) && cond.value.includes(val);
    case "truthy":
      return Boolean(val);
    case "falsy":
      return !val;
  }
}

const MAX_FILEREF_BYTES = 5 * 1024 * 1024;

function applyLineSlice(lines: readonly string[], rawSlice: string): { sliced: string[]; desc: string } {
  if (!rawSlice) {
    if (lines.length <= DEFAULT_PREVIEW_LINES) {
      return { sliced: [...lines], desc: "all lines" };
    }
    return {
      sliced: lines.slice(0, DEFAULT_PREVIEW_LINES),
      desc: `first ${DEFAULT_PREVIEW_LINES} lines`,
    };
  }
  const m = FILEREF_SLICE_RE.exec(rawSlice);
  if (!m) {
    return { sliced: [...lines], desc: "all lines" };
  }
  if (m[1] !== undefined) {
    const idx = Number.parseInt(m[1], 10);
    const resolved = idx < 0 ? lines.length + idx : idx;
    if (resolved < 0 || resolved >= lines.length) {
      return { sliced: [], desc: `line ${idx} out of range` };
    }
    return { sliced: [lines[resolved]!], desc: `line ${idx}` };
  }
  const start = m[2] ? Number.parseInt(m[2], 10) : undefined;
  const stop = m[3] ? Number.parseInt(m[3], 10) : undefined;
  const out = lines.slice(start, stop);
  if (start !== undefined && start < 0 && stop === undefined) {
    return { sliced: out, desc: `last ${Math.abs(start)} lines` };
  }
  if (start === undefined && stop !== undefined && stop >= 0) {
    return { sliced: out, desc: `first ${stop} lines` };
  }
  return { sliced: out, desc: `lines ${start ?? 0}:${stop ?? "end"}` };
}

async function expandFileRefs(
  text: string,
  hostContext: Record<string, unknown> | undefined,
): Promise<string> {
  FILEREF_RE.lastIndex = 0;
  const matches = [...text.matchAll(FILEREF_RE)];
  if (matches.length === 0) return text;
  const hcWs =
    typeof hostContext?.workspace === "string" && hostContext.workspace.trim()
      ? hostContext.workspace.trim()
      : typeof hostContext?.workspace_dir === "string" && hostContext.workspace_dir.trim()
        ? hostContext.workspace_dir.trim()
        : null;
  const baseEnv = getRuntimeEnv();
  const env: RuntimeEnv = hcWs ? baseEnv.withOverrides({ workspaceDir: hcWs }) : baseEnv;
  const backend = env.effectiveFileBackend;

  const parts: string[] = [];
  let cursor = 0;
  for (const m of matches) {
    const start = m.index ?? 0;
    parts.push(text.slice(cursor, start));
    cursor = start + m[0].length;
    const rawPath = m[1] ?? "";
    const rawSlice = m[2];
    const relPath = rawPath.trim();
    if (
      relPath.includes("\0") ||
      relPath.startsWith("/") ||
      relPath.startsWith("\\") ||
      relPath.startsWith("~") ||
      /^[A-Za-z]:/.test(relPath) ||
      relPath
        .replaceAll("\\", "/")
        .split("/")
        .some((s) => s === "..")
    ) {
      throw new Error(`Path escapes allowed directories: ${relPath}`);
    }
    if (!env.workspaceDir) {
      parts.push(`(upstream artifact \`${relPath}\` does not exist yet)`);
      continue;
    }
    const target = backend.resolveTarget(relPath, env, "read");
    const st = await backend.stat(target);
    if (!st) {
      parts.push(`(upstream artifact \`${relPath}\` does not exist yet)`);
      continue;
    }
    if (!st.isFile) {
      throw new Error(`workflow file reference '${relPath}' is not a regular file`);
    }
    if (st.size > MAX_FILEREF_BYTES) {
      throw new Error(`workflow file reference '${relPath}' exceeds ${MAX_FILEREF_BYTES} byte limit`);
    }
    const raw = await backend.readBytes(target, { maxBytes: MAX_FILEREF_BYTES + 1 });
    if (raw.length > MAX_FILEREF_BYTES) {
      throw new Error(`workflow file reference '${relPath}' exceeds ${MAX_FILEREF_BYTES} byte limit`);
    }
    const content = Buffer.from(raw).toString("utf8");
    const lines = content.split(/\r?\n/);
    const { sliced, desc } = applyLineSlice(lines, rawSlice ?? "");
    const omitted = lines.length - sliced.length;
    const head =
      omitted > 0
        ? `(upstream artifact \`${relPath}\`, ${lines.length} lines, showing ${desc}; ${omitted} lines omitted — use read_file('${relPath}') for full content)`
        : `(upstream artifact \`${relPath}\`, ${lines.length} lines, ${desc})`;
    parts.push(`${head}\n\`\`\`\n${sliced.join("\n")}\n\`\`\``);
  }
  parts.push(text.slice(cursor));
  return parts.join("");
}

const TEMPLATE_VAR_RE = /\{\{\s*([a-zA-Z_][\w-]*(?:\.[a-zA-Z_]\w*)?)\s*\}\}/g;

function interpolateTemplates(
  text: string,
  results: Map<string, AgentResult>,
  loopVars: Record<string, unknown>,
): string {
  const parts: string[] = [];
  let outTail = "";
  let pos = 0;
  for (const m of text.matchAll(TEMPLATE_VAR_RE)) {
    const start = m.index ?? 0;
    const end = start + m[0].length;
    const lit = text.slice(pos, start);
    if (lit) {
      parts.push(lit);
      outTail = (outTail + lit).slice(-16);
    }
    const expr = m[1]!;
    let emitted: string;
    if (!expr.includes(".") && Object.hasOwn(loopVars, expr)) {
      emitted = guardSubstitutedValue(outTail, String(loopVars[expr] ?? ""), text.slice(end), false);
    } else {
      const v = resolveRefValue(expr, results);
      if (v === undefined) {
        emitted = m[0];
      } else {
        const rendered = typeof v === "string" ? v : JSON.stringify(v);
        emitted = guardSubstitutedValue(outTail, rendered, text.slice(end), false);
      }
    }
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

async function runWithConcurrency<T, R>(
  items: readonly T[],
  maxConcurrency: number | undefined,
  fn: (item: T, index: number) => Promise<R>,
): Promise<R[]> {
  if (items.length === 0) return [];
  const limit = maxConcurrency && maxConcurrency > 0 ? Math.min(maxConcurrency, items.length) : items.length;
  const out = new Array<R>(items.length);
  let nextIdx = 0;
  const worker = async (): Promise<void> => {
    while (nextIdx < items.length) {
      const cur = nextIdx++;
      out[cur] = await fn(items[cur]!, cur);
    }
  };
  const settled = await Promise.allSettled(Array.from({ length: limit }, () => worker()));
  // Wait for ALL sibling workers to drain their cancellation cleanup before propagating the first real error!
  let firstRealErr: unknown = null;
  let firstCancelErr: unknown = null;
  for (const s of settled) {
    if (s.status === "rejected") {
      if (s.reason instanceof WorkflowCancelledError) {
        if (firstCancelErr === null) firstCancelErr = s.reason;
      } else if (firstRealErr === null) {
        firstRealErr = s.reason;
      }
    }
  }
  if (firstRealErr !== null) throw firstRealErr;
  if (firstCancelErr !== null) throw firstCancelErr;
  return out;
}

class WorkflowCancelledError extends Error {
  constructor(message = "workflow cancelled") {
    super(message);
    this.name = "WorkflowCancelledError";
  }
}

export interface WorkflowDriverExecutionOutcome {
  runId: string;
  runJournal: WorkflowRunJournalRecord;
  status: TerminalStatus;
  finalText: string;
  structuredOutput: WorkflowResult;
  errorCode: string | null;
  errorDetail: string | null;
  isResume: boolean;
  deliverInputRef: InputRef | null;
}

export interface ExtractedWorkflowResume {
  resume: Record<string, unknown>;
  inputRef: InputRef;
}

/**
 * Extract a `workflow_resume` payload and its exact `InputRef` from a claimed driver batch,
 * strictly ignoring co-claimed `workflow_node_result` (e.g. late wake=0 leaf completions)
 * so merged inbox text never breaks JSON parsing or shifts `deliverInputRef` (POST-299-P1-7).
 */
export function extractWorkflowResumeFromBatch(batch: ClaimedBatch): ExtractedWorkflowResume | null {
  if (Array.isArray(batch.claimedInputs) && batch.claimedInputs.length > 0) {
    let matched: ExtractedWorkflowResume | null = null;
    for (const item of batch.claimedInputs) {
      if (item.kind !== "user" && item.kind !== "workflow_continue") continue;
      try {
        const parsed = JSON.parse(item.contentJson) as Record<string, unknown>;
        if (
          parsed &&
          typeof parsed === "object" &&
          !Array.isArray(parsed) &&
          parsed.workflow_resume &&
          typeof parsed.workflow_resume === "object" &&
          !Array.isArray(parsed.workflow_resume)
        ) {
          matched = {
            resume: parsed.workflow_resume as Record<string, unknown>,
            inputRef: item.ref,
          };
        }
      } catch {
        // Non-JSON user/continue payload (e.g. initial plain-text workflow input)
      }
    }
    return matched;
  }

  // Fallback for synthetic ClaimedBatch fixtures without claimedInputs
  try {
    const parsedBody = JSON.parse(batch.mergedUserText) as Record<string, unknown>;
    if (
      parsedBody &&
      typeof parsedBody === "object" &&
      !Array.isArray(parsedBody) &&
      parsedBody.workflow_resume &&
      typeof parsedBody.workflow_resume === "object" &&
      !Array.isArray(parsedBody.workflow_resume)
    ) {
      const ref = batch.inputRefs[batch.inputRefs.length - 1];
      if (ref) {
        return {
          resume: parsedBody.workflow_resume as Record<string, unknown>,
          inputRef: ref,
        };
      }
    }
  } catch {
    // initial non-JSON run input
  }
  return null;
}

export async function executeWorkflowDriverBatch(
  runtime: Runtime,
  batch: ClaimedBatch,
  signal: AbortSignal,
): Promise<WorkflowDriverExecutionOutcome> {
  const store = runtime.store;
  const port = runtime.port;
  const driverSid = batch.target.session_id;
  const runId = batch.startInputMessageId ?? batch.inputRefs[0]?.message_id ?? `run_${batch.sendIndex}`;
  const wfCfg = batch.descriptor.config.workflow as Record<string, unknown>;
  const spec = WorkflowSpec.fromJson(wfCfg.spec as Record<string, unknown>);

  // Parse whether this turn is an initial run or a `workflow_resume` (ignoring late workflow_node_result rows)
  let resumeReq: {
    node_id: string;
    message: string;
    invalidated: string[];
    resume_meta: Record<string, unknown> | null;
    inputRef: InputRef;
  } | null = null;
  const extractedResume = extractWorkflowResumeFromBatch(batch);
  if (extractedResume) {
    const wr = extractedResume.resume;
    const nodeId = String(wr.node_id ?? "");
    const explicitInv = Array.isArray(wr.invalidated) ? wr.invalidated.map(String) : [];
    const computedInv =
      explicitInv.length > 0 ? explicitInv : [...planContinuation(spec, nodeId).invalidated];
    const rawMeta = wr.resume_meta;
    const resumeMeta =
      rawMeta && typeof rawMeta === "object" && !Array.isArray(rawMeta)
        ? (rawMeta as Record<string, unknown>)
        : null;
    resumeReq = {
      node_id: nodeId,
      message: String(wr.message ?? ""),
      invalidated: computedInv,
      resume_meta: resumeMeta,
      inputRef: extractedResume.inputRef,
    };
  }

  let runDoc = await getJournalEntry<WorkflowRunJournalRecord>(store, driverSid, workflowRunKey(runId));
  let continuationSeq = runDoc?.execution_revision ?? 0;

  // Owner-epoch-fenced journal transition on resume (only increment revision once per resume input)
  if (resumeReq) {
    const prevCont = runDoc?.continuation as Record<string, unknown> | undefined;
    const sameActiveResume =
      runDoc?.aggregate_delivered === false &&
      runDoc?.status === "running" &&
      prevCont?.resume_send_index === batch.sendIndex;
    if (!sameActiveResume) {
      continuationSeq = (runDoc?.execution_revision ?? 0) + 1;
      const resumedRunDoc: WorkflowRunJournalRecord = {
        ...(runDoc ?? {
          version: 1,
          run_id: runId,
          driver_target: batch.target,
          start_input_ref: createInputRef(store.storeId, driverSid, runId),
          caller_target: createTargetRef(store.storeId, batch.parentSessionId ?? driverSid),
          definition_ref: createInputRef(store.storeId, driverSid, runId),
          created_at_ms: Date.now(),
          attempt_started_at_ms: Date.now(),
          cancel_by: null,
          result: null,
          result_seq: null,
        }),
        attempt_started_at_ms: Date.now(),
        status: "running",
        aggregate_delivered: false,
        execution_revision: continuationSeq,
        continuation: {
          node_id: resumeReq.node_id,
          invalidated: [...resumeReq.invalidated],
          resume_send_index: batch.sendIndex,
          ...(resumeReq.resume_meta ? { resume_meta: resumeReq.resume_meta } : {}),
        },
      };
      await putFencedJournalEntry(store, driverSid, batch.ownerEpoch, workflowRunKey(runId), resumedRunDoc);
      runDoc = resumedRunDoc;
    }
  }

  const invalidatedSet = new Set<string>(resumeReq?.invalidated ?? []);
  const existingNodes = await listWorkflowNodeEntries(store, driverSid);
  const priorByComposite = new Map<string, WorkflowNodeJournalRecord>();
  const lastSessionByScopedNode = new Map<string, string>();
  const compositeKey = (nodeId: string, iterPath: readonly unknown[]): string =>
    canonicalJson([nodeId, iterPath]);
  const scopedSessionKey = (nodeId: string, iterPath: readonly unknown[]): string =>
    canonicalJson([nodeId, iterPath.slice(0, -1)]);

  for (const rec of existingNodes) {
    const ck = compositeKey(rec.path, rec.iteration_path ?? []);
    const prev = priorByComposite.get(ck);
    if (
      !prev ||
      rec.continuation > prev.continuation ||
      (rec.continuation === prev.continuation && rec.updated_at_ms >= prev.updated_at_ms)
    ) {
      priorByComposite.set(ck, rec);
    }
    if (
      rec.session_id &&
      rec.status === "completed" &&
      (resumeReq === null || !invalidatedSet.has(rec.path) || rec.continuation >= continuationSeq)
    ) {
      lastSessionByScopedNode.set(scopedSessionKey(rec.path, rec.iteration_path ?? []), rec.session_id);
    }
  }

  const rootResults = new Map<string, AgentResult>();
  const errors: string[] = [];
  const state: { lastResult: AgentResult | null } = { lastResult: null };
  let consumedResumeTarget = false;
  const activeLeaves = new Set<TargetRef>();
  const attemptStartedAtMs = runDoc?.attempt_started_at_ms ?? Date.now();
  const savedUsage =
    runDoc?.usage ??
    ((runDoc?.result as Record<string, unknown> | null)?.usage as Record<string, unknown> | undefined);
  const rawSavedUsage =
    savedUsage &&
    typeof savedUsage === "object" &&
    !Array.isArray(savedUsage) &&
    "totals" in savedUsage &&
    savedUsage.totals &&
    typeof savedUsage.totals === "object"
      ? (savedUsage.totals as Record<string, unknown>)
      : savedUsage;
  let totalUsage = normalizeUsage(rawSavedUsage ?? emptyUsage());

  const checkBudget = (): void => {
    checkBudgetExhausted(spec.budget as Record<string, unknown> | null | undefined, totalUsage);
  };

  const driverActor = createTrustedActor(batch.tenantId, batch.principalId, driverSid);
  const hostActor = createTrustedActor(batch.tenantId, batch.principalId, null);

  const cancelActiveLeaves = (): void => {
    // Never cancel healthy leaf sessions when this driver merely lost its lease (another worker can reclaim).
    if (signal.reason instanceof SessionLeaseLost) return;
    for (const target of [...activeLeaves]) {
      void runtime.client
        .cancel(target, {
          actor: driverActor,
          scope: "subtree",
          reason: "workflow cancelled",
          cancelBy: "subtree",
        })
        .catch(() => {});
    }
  };
  signal.addEventListener("abort", cancelActiveLeaves);

  const runAgentNode = async (
    node: AgentNode,
    iterPath: readonly unknown[],
    loopVars: Record<string, unknown>,
    execSignal: AbortSignal,
    continueNodes: ReadonlySet<string>,
    scopedResults: Map<string, AgentResult>,
    loopFeedback: string | null = null,
  ): Promise<AgentResult | null> => {
    if (execSignal.aborted) {
      if (execSignal.reason instanceof SessionLeaseLost) throw execSignal.reason;
      throw new WorkflowCancelledError();
    }

    // Check conditional `when`
    if (node.when && !evalCondition(node.when, scopedResults)) {
      return null;
    }

    // Reuse cached journal output on:
    //  1) crash recovery of initial run (resumeReq === null), OR
    //  2) resume_run when node is NOT invalidated, OR
    //  3) crash recovery of resume_run when node already completed for current continuationSeq.
    const prior = priorByComposite.get(compositeKey(node.id, iterPath));
    const canReusePrior =
      prior?.status === "completed" &&
      (resumeReq === null || !invalidatedSet.has(node.id) || prior.continuation >= continuationSeq);
    if (canReusePrior && prior) {
      const reused: AgentResult = {
        node_id: node.id,
        session_id: prior.session_id,
        status: prior.status,
        final_text: prior.final_text,
        structured_output: prior.structured_output,
      };
      scopedResults.set(node.id, reused);
      if (iterPath.length === 0) rootResults.set(node.id, reused);
      state.lastResult = reused;
      return reused;
    }

    checkBudget();

    // Assemble leaf input prompt
    const promptParts: string[] = [];
    const isInitialResumedTarget =
      resumeReq !== null && resumeReq.node_id === node.id && !consumedResumeTarget && !loopFeedback;
    if (isInitialResumedTarget) {
      consumedResumeTarget = true;
      promptParts.push(resumeReq!.message);
    } else {
      if (loopFeedback && continueNodes.has(node.id)) {
        promptParts.push(loopFeedback);
      }
      if (spec.input) promptParts.push(spec.input);
      if (node.input) {
        const templated = interpolateTemplates(node.input, scopedResults, loopVars);
        const expanded = await expandFileRefs(
          templated,
          batch.descriptor.host_context as Record<string, unknown> | undefined,
        );
        promptParts.push(unescapeWorkflowInputValue(expanded));
      }
      for (const depId of node.inputs_from ?? []) {
        const depRes = scopedResults.get(depId);
        if (depRes) {
          promptParts.push(`[${depId}]\n${depRes.final_text}`);
        }
      }
    }
    const leafPrompt = promptParts.filter(Boolean).join("\n\n") || `Execute node ${node.id}`;

    // On resumeRun, ONLY reuse prior.session_id for the exact resumed target node on its initial resumed execution;
    // invalidated downstream nodes MUST spawn fresh sessions so they don't inherit stale conversation history!
    const scopedKey = scopedSessionKey(node.id, iterPath);
    const existingSidForContinue =
      (isInitialResumedTarget ? prior?.session_id : undefined) ??
      (continueNodes.has(node.id) ? lastSessionByScopedNode.get(scopedKey) : undefined);

    const rawRetry = node.retry as Record<string, unknown> | null | undefined;
    const maxAttempts =
      typeof rawRetry?.max_attempts === "number" ? Math.max(1, Math.trunc(rawRetry.max_attempts)) : 1;
    const retryBackoffS = typeof rawRetry?.backoff_s === "number" ? Math.max(0, rawRetry.backoff_s) : 0;

    let lastAgentRes: AgentResult | null = null;
    for (let attempt = 1; attempt <= maxAttempts; attempt++) {
      let leafTarget: TargetRef;
      let waitRef: InputRef;

      // Deterministic IDs across parallel timing and crash recovery (zero mutable counters)
      if (existingSidForContinue && attempt === 1) {
        leafTarget = createTargetRef(store.storeId, existingSidForContinue);
        const contMsgId = `wfc_${sha256Canonical([driverSid, node.id, iterPath, continuationSeq, attempt]).slice(0, 40)}`;
        const rcpt = await port.accept(leafTarget, leafPrompt, {
          messageId: contMsgId,
          actor: driverActor,
          kind: "workflow_continue",
          wake: true,
          public: false,
        });
        waitRef = rcpt.input_ref!;
        await runtime.wakeTransport.publishWake(leafTarget.session_id, { reason: "workflow_continue" });
      } else {
        const detHash = sha256Canonical([node.id, iterPath, continuationSeq, attempt]);
        const toolCallId = `wf_${detHash.slice(0, 24)}`;
        const detSeq = Number.parseInt(detHash.slice(0, 7), 16) + 1;
        const callRef: MessageRef = {
          store_id: store.storeId,
          session_id: driverSid,
          id: detSeq,
          seq: detSeq,
          role: "assistant",
          tool_call_id: toolCallId,
          send_index: batch.sendIndex,
          round_index: 0,
        };
        const wfAllowedRaw = (batch.descriptor.config.workflow as Record<string, unknown> | undefined)
          ?.allowed_tools;
        const wfAllowedSet = Array.isArray(wfAllowedRaw)
          ? new Set(wfAllowedRaw.filter((t): t is string => typeof t === "string"))
          : null;
        const wfExcludedRaw = (batch.descriptor.config.workflow as Record<string, unknown> | undefined)
          ?.tool_exclude;
        const wfExcludedSet = Array.isArray(wfExcludedRaw)
          ? new Set(
              wfExcludedRaw
                .filter((t): t is string => typeof t === "string")
                .map((t) => t.trim())
                .filter(Boolean),
            )
          : null;
        const nodeSpecTools = Array.isArray(node.spec.tools)
          ? node.spec.tools.filter((t): t is string => typeof t === "string")
          : null;
        let effectiveLeafTools: string[] | undefined;
        if (wfAllowedSet !== null && nodeSpecTools !== null) {
          effectiveLeafTools = nodeSpecTools.filter((t) => wfAllowedSet.has(t));
        } else if (wfAllowedSet !== null) {
          effectiveLeafTools = [...wfAllowedSet];
        } else if (nodeSpecTools !== null) {
          effectiveLeafTools = [...nodeSpecTools];
        }
        if (effectiveLeafTools !== undefined && wfExcludedSet && wfExcludedSet.size > 0) {
          effectiveLeafTools = effectiveLeafTools.filter((t) => !wfExcludedSet.has(t));
        }

        const wfAllowedSkillsRaw = (batch.descriptor.config.workflow as Record<string, unknown> | undefined)
          ?.allowed_skills;
        const wfAllowedSkillSet = Array.isArray(wfAllowedSkillsRaw)
          ? new Set(wfAllowedSkillsRaw.filter((s): s is string => typeof s === "string"))
          : null;
        const nodeSpecSkills = Array.isArray(node.spec.skills)
          ? node.spec.skills.filter((s): s is string => typeof s === "string")
          : null;
        let effectiveLeafSkills: string[] | undefined;
        if (wfAllowedSkillSet !== null && nodeSpecSkills !== null) {
          effectiveLeafSkills = nodeSpecSkills.filter((s) => wfAllowedSkillSet.has(s));
        } else if (wfAllowedSkillSet !== null) {
          effectiveLeafSkills = [...wfAllowedSkillSet];
        } else if (nodeSpecSkills !== null) {
          effectiveLeafSkills = [...nodeSpecSkills];
        }

        const rawLeafPrompt = unescapeWorkflowInputValue(
          interpolateTemplates(node.spec.system_prompt, scopedResults, loopVars),
        );
        const rawLeafPrefix =
          typeof node.spec.system_prompt_prefix === "string" && node.spec.system_prompt_prefix.trim()
            ? unescapeWorkflowInputValue(
                interpolateTemplates(node.spec.system_prompt_prefix, scopedResults, loopVars),
              )
            : null;
        const leafDesc = validateRuntimeDescriptor({
          schema_version: 2,
          kind: "agent",
          definition_ref: batch.descriptor.definition_ref,
          model_profile_ref: batch.descriptor.model_profile_ref,
          tool_profile_ref: batch.descriptor.tool_profile_ref,
          hook_profile_ref: batch.descriptor.hook_profile_ref,
          resource_profile_ref: batch.descriptor.resource_profile_ref,
          config: {
            workflow_node: true,
            workflow_node_id: node.id,
            system_prompt: rawLeafPrompt,
            ...(rawLeafPrefix ? { system_prompt_prefix: rawLeafPrefix } : {}),
            ...(effectiveLeafTools !== undefined ? { tools: effectiveLeafTools } : {}),
            ...(wfExcludedSet && wfExcludedSet.size > 0 ? { excluded_tools: [...wfExcludedSet].sort() } : {}),
            ...(effectiveLeafSkills !== undefined ? { skills: effectiveLeafSkills } : {}),
            ...(typeof node.spec.model === "string" && node.spec.model ? { model: node.spec.model } : {}),
            ...(typeof node.spec.max_rounds === "number" ? { max_rounds: node.spec.max_rounds } : {}),
            ...(typeof node.spec.max_tokens === "number" ? { max_tokens: node.spec.max_tokens } : {}),
            ...(typeof node.spec.temperature === "number" ? { temperature: node.spec.temperature } : {}),
            ...(node.output_schema
              ? { response_format: { type: "json_schema", json_schema: node.output_schema } }
              : {}),
            ...(node.spec.reason !== undefined ? { reason: node.spec.reason } : {}),
          },
          host_context: batch.descriptor.host_context,
        });

        const created = await port.createChild(leafDesc, {
          parent: batch.target,
          actor: createTrustedActor(batch.tenantId, batch.principalId, driverSid, {
            call_ref: callRef,
            tool_call_id: toolCallId,
          }),
          callRef,
          toolCallId,
          body: leafPrompt,
          resultKind: "workflow_node_result",
          cancelPropagation: "linked",
          ownerEpoch: batch.ownerEpoch,
        });
        leafTarget = created.target;
        waitRef = created.startRef;
        await runtime.wakeTransport.publishWake(leafTarget.session_id, { reason: "workflow_node" });
      }

      activeLeaves.add(leafTarget);
      // Record running leaf immediately in workflow:node journal (GATE-299-W1 P1-1) so ps <run_id>,
      // send --steer, logs, and kill --node can address actively running leaf sessions.
      const nKey = workflowNodeKey(batch.target, runId, [node.id], iterPath, attempt, continuationSeq);
      const runningNodeRec: WorkflowNodeJournalRecord = {
        path: node.id,
        iteration_path: [...iterPath],
        session_id: leafTarget.session_id,
        status: "running",
        final_text: "",
        structured_output: null,
        attempt,
        continuation: continuationSeq,
        error: null,
        updated_at_ms: Date.now(),
      };
      await putFencedJournalEntry(store, driverSid, batch.ownerEpoch, nKey, runningNodeRec);

      let leafResult: Awaited<ReturnType<RuntimeClient["wait"]>>;
      // Apply run-level wall-clock deadline when spec.timeoutS is set; do NOT impose an arbitrary 120s cap otherwise.
      const runDeadlineMs =
        spec.timeoutS != null ? attemptStartedAtMs + spec.timeoutS * 1000 : Date.now() + 86_400_000;
      try {
        leafResult = await runtime.client.wait(waitRef, {
          actor: hostActor,
          deadlineMs: runDeadlineMs,
          pollIntervalMs: 25,
          signal: execSignal,
        });
      } catch (waitErr) {
        if (waitErr instanceof SessionLeaseLost) throw waitErr;
        if (signal.reason instanceof SessionLeaseLost) throw signal.reason;
        if (execSignal.reason instanceof SessionLeaseLost) throw execSignal.reason;
        if (execSignal.aborted || waitErr instanceof WaitTimeout) {
          await runtime.client
            .cancel(leafTarget, {
              actor: driverActor,
              scope: "subtree",
              reason: waitErr instanceof WaitTimeout ? "workflow timeout" : "workflow cancelled",
              cancelBy: "subtree",
            })
            .catch(() => {});
          await putFencedJournalEntry(store, driverSid, batch.ownerEpoch, nKey, {
            ...runningNodeRec,
            status: execSignal.aborted ? "cancelled" : "failed",
            error: waitErr instanceof WaitTimeout ? "workflow timeout" : "workflow cancelled",
            updated_at_ms: Date.now(),
          }).catch(() => {});
          if (execSignal.aborted) {
            throw new WorkflowCancelledError();
          }
        }
        throw waitErr;
      } finally {
        activeLeaves.delete(leafTarget);
      }

      if (leafResult.usage) {
        totalUsage = addUsage(totalUsage, normalizeUsage(leafResult.usage));
      }

      lastSessionByScopedNode.set(scopedKey, leafTarget.session_id);

      let effLeafStatus: string = leafResult.status;
      let effLeafError: string | null = leafResult.error;
      let structured: unknown = leafResult.structured_output ?? null;

      if (effLeafStatus === "completed" && node.output_schema) {
        const rawSchema =
          node.output_schema.schema && typeof node.output_schema.schema === "object"
            ? (node.output_schema.schema as Record<string, unknown>)
            : (node.output_schema as unknown as Record<string, unknown>);
        if (structured !== null && typeof structured === "object" && !Array.isArray(structured)) {
          try {
            structured = parseStructured(JSON.stringify(structured), { schema: rawSchema });
          } catch (schemaErr) {
            effLeafStatus = "failed";
            effLeafError = `output_schema violation: ${schemaErr instanceof Error ? schemaErr.message : String(schemaErr)}`;
            structured = null;
          }
        } else {
          try {
            structured = parseStructured(leafResult.final_text, { schema: rawSchema });
          } catch (schemaErr) {
            effLeafStatus = "failed";
            effLeafError = `output_schema violation: ${schemaErr instanceof Error ? schemaErr.message : String(schemaErr)}`;
            structured = null;
          }
        }
      }

      const agentRes: AgentResult = {
        node_id: node.id,
        session_id: leafTarget.session_id,
        status: effLeafStatus,
        final_text: leafResult.final_text,
        structured_output: structured,
        error: effLeafError,
      };
      lastAgentRes = agentRes;

      // Owner-epoch-fenced per-node journal update under workflow:node:<sha256>
      const jRec: WorkflowNodeJournalRecord = {
        path: node.id,
        iteration_path: [...iterPath],
        session_id: leafTarget.session_id,
        status: effLeafStatus,
        final_text: leafResult.final_text,
        structured_output: structured,
        attempt,
        continuation: continuationSeq,
        error: effLeafError,
        updated_at_ms: Date.now(),
      };
      await putFencedJournalEntry(store, driverSid, batch.ownerEpoch, nKey, jRec);

      if (signal.reason instanceof SessionLeaseLost) throw signal.reason;
      if (execSignal.reason instanceof SessionLeaseLost) throw execSignal.reason;
      if (effLeafStatus === "cancelled" || execSignal.aborted) {
        throw new WorkflowCancelledError();
      }

      if (effLeafStatus === "completed") {
        scopedResults.set(node.id, agentRes);
        if (iterPath.length === 0) rootResults.set(node.id, agentRes);
        state.lastResult = agentRes;
        return agentRes;
      }

      if (attempt < maxAttempts && retryBackoffS > 0) {
        await new Promise((r) => setTimeout(r, Math.trunc(retryBackoffS * 1000)));
      }
    }

    const failedRes = lastAgentRes!;
    if (node.fallback) {
      const fbRes = await evalNode(
        node.fallback,
        iterPath,
        loopVars,
        execSignal,
        continueNodes,
        scopedResults,
        loopFeedback,
      );
      if (fbRes && fbRes.status === "completed") {
        const aliased: AgentResult = { ...fbRes, node_id: node.id };
        scopedResults.set(node.id, aliased);
        if (iterPath.length === 0) rootResults.set(node.id, aliased);
        state.lastResult = aliased;
        return aliased;
      }
      return fbRes;
    }
    if (node.continue_on_error) {
      scopedResults.set(node.id, failedRes);
      if (iterPath.length === 0) rootResults.set(node.id, failedRes);
      state.lastResult = failedRes;
      return failedRes;
    }
    errors.push(`${node.id}: ${failedRes.error ?? failedRes.status}`);
    throw new Error(`workflow node '${node.id}' failed: ${failedRes.error ?? failedRes.status}`);
  };

  const evalNode = async (
    node: WorkflowNode,
    iterPath: readonly unknown[],
    loopVars: Record<string, unknown>,
    execSignal: AbortSignal,
    continueNodes: ReadonlySet<string>,
    scopedResults: Map<string, AgentResult>,
    loopFeedback: string | null = null,
  ): Promise<AgentResult | null> => {
    if (execSignal.aborted) {
      if (execSignal.reason instanceof SessionLeaseLost) throw execSignal.reason;
      if (signal.reason instanceof SessionLeaseLost) throw signal.reason;
      throw new WorkflowCancelledError();
    }

    if (node.type === "agent") {
      return runAgentNode(node, iterPath, loopVars, execSignal, continueNodes, scopedResults, loopFeedback);
    }

    if (node.type === "sequence") {
      let last: AgentResult | null = null;
      for (const step of node.steps) {
        const r = await evalNode(
          step,
          iterPath,
          loopVars,
          execSignal,
          continueNodes,
          scopedResults,
          loopFeedback,
        );
        if (r) last = r;
      }
      return last;
    }

    if (node.type === "parallel") {
      const groupAc = new AbortController();
      const onParentAbort = () => groupAc.abort(execSignal.reason);
      execSignal.addEventListener("abort", onParentAbort, { once: true });
      if (execSignal.aborted) groupAc.abort(execSignal.reason);
      const preResults = new Map<string, AgentResult>(scopedResults);
      try {
        const settled = await runWithConcurrency(node.branches, node.max_concurrency, async (b) => {
          const branchResults = new Map<string, AgentResult>(preResults);
          try {
            const res = await evalNode(
              b,
              iterPath,
              loopVars,
              groupAc.signal,
              continueNodes,
              branchResults,
              loopFeedback,
            );
            for (const [k, v] of branchResults.entries()) {
              if (preResults.get(k) !== v) {
                scopedResults.set(k, v);
                if (iterPath.length === 0) rootResults.set(k, v);
              }
            }
            return res;
          } catch (err) {
            groupAc.abort(err);
            throw err;
          }
        });
        return settled.filter((r): r is AgentResult => r !== null).pop() ?? null;
      } finally {
        execSignal.removeEventListener("abort", onParentAbort);
      }
    }

    if (node.type === "branch") {
      const val = resolveRefValue(node.on, scopedResults);
      const caseKey = String(val);
      const chosen = Object.hasOwn(node.cases, caseKey) ? node.cases[caseKey] : (node.default ?? null);
      return chosen
        ? evalNode(chosen, iterPath, loopVars, execSignal, continueNodes, scopedResults, loopFeedback)
        : null;
    }

    if (node.type === "foreach") {
      const rawItems = node.items ?? resolveRefValue(node.items_from ?? "", scopedResults);
      const items = Array.isArray(rawItems) ? rawItems : [];
      if (node.parallel) {
        const groupAc = new AbortController();
        const onParentAbort = () => groupAc.abort(execSignal.reason);
        execSignal.addEventListener("abort", onParentAbort, { once: true });
        if (execSignal.aborted) groupAc.abort(execSignal.reason);
        try {
          const settled = await runWithConcurrency(items, node.max_concurrency, async (item, idx) => {
            // Isolate per-iteration results so parallel foreach iterations NEVER overwrite each other!
            const iterResults = new Map<string, AgentResult>(scopedResults);
            try {
              return await evalNode(
                node.body,
                [...iterPath, idx],
                { ...loopVars, [node.as]: item },
                groupAc.signal,
                continueNodes,
                iterResults,
                loopFeedback,
              );
            } catch (err) {
              groupAc.abort(err);
              throw err;
            }
          });
          const aggItems = settled.filter((r): r is AgentResult => r !== null);
          if (node.id) {
            const aggRes: AgentResult = {
              node_id: node.id,
              session_id: driverSid,
              status: "completed",
              final_text: aggItems.map((r) => r.final_text).join("\n"),
              structured_output: aggItems.map((r) => r.structured_output ?? r.final_text),
            };
            scopedResults.set(node.id, aggRes);
            if (iterPath.length === 0) rootResults.set(node.id, aggRes);
          }
          return aggItems[aggItems.length - 1] ?? null;
        } finally {
          execSignal.removeEventListener("abort", onParentAbort);
        }
      }
      const aggItems: AgentResult[] = [];
      for (let idx = 0; idx < items.length; idx++) {
        const iterResults = new Map<string, AgentResult>(scopedResults);
        const r = await evalNode(
          node.body,
          [...iterPath, idx],
          { ...loopVars, [node.as]: items[idx] },
          execSignal,
          continueNodes,
          iterResults,
          loopFeedback,
        );
        if (r) aggItems.push(r);
      }
      if (node.id) {
        const aggRes: AgentResult = {
          node_id: node.id,
          session_id: driverSid,
          status: "completed",
          final_text: aggItems.map((r) => r.final_text).join("\n"),
          structured_output: aggItems.map((r) => r.structured_output ?? r.final_text),
        };
        scopedResults.set(node.id, aggRes);
        if (iterPath.length === 0) rootResults.set(node.id, aggRes);
      }
      return aggItems[aggItems.length - 1] ?? null;
    }

    if (node.type === "loop") {
      const maxIter = node.max_iterations ?? 3;
      const mergedContinue = new Set<string>([...continueNodes, ...(node.continue_nodes ?? [])]);
      let last: AgentResult | null = null;
      let converged = false;
      let nextFeedback: string | null = null;
      const untilNodeId = node.until.ref.split(".")[0]?.trim() ?? "";

      let itersRun = 0;
      for (let i = 0; i < maxIter; i++) {
        itersRun = i + 1;
        const r = await evalNode(
          node.body,
          [...iterPath, i],
          { ...loopVars, loop_iteration: i + 1 },
          execSignal,
          mergedContinue,
          scopedResults,
          nextFeedback,
        );
        if (r) last = r;
        if (evalCondition(node.until, scopedResults)) {
          converged = true;
          break;
        }
        const untilRes = untilNodeId ? scopedResults.get(untilNodeId) : last;
        const feedbackBody = untilRes
          ? untilRes.structured_output != null
            ? JSON.stringify(untilRes.structured_output)
            : untilRes.final_text
          : "";
        nextFeedback =
          `[Loop iteration ${i + 2}/${maxIter} — condition '${node.until.ref}' not yet satisfied]` +
          (feedbackBody ? `\nPrevious feedback (${untilNodeId || "reviewer"}):\n${feedbackBody}` : "");
      }
      const loopAgg: AgentResult = {
        node_id: node.id,
        session_id: driverSid,
        status: converged || node.on_exhausted === "continue" ? "completed" : "failed",
        final_text: last?.final_text ?? "",
        structured_output: {
          converged,
          iterations: itersRun,
          why: converged ? "until satisfied" : `exhausted after ${itersRun} iterations`,
        },
      };
      scopedResults.set(node.id, loopAgg);
      if (iterPath.length === 0) rootResults.set(node.id, loopAgg);
      if (!converged && node.on_exhausted !== "continue") {
        throw new Error(`workflow loop '${node.id}' exhausted after ${maxIter} iterations`);
      }
      return last;
    }

    return null;
  };

  let status: TerminalStatus = "completed";
  let errorCode: string | null = null;
  let errorDetail: string | null = null;

  try {
    await evalNode(spec.root, [], {}, signal, new Set<string>(), rootResults);
  } catch (err) {
    if (err instanceof SessionLeaseLost) throw err;
    if (signal.aborted && signal.reason instanceof SessionLeaseLost) throw signal.reason;
    // Only outer driver cancellation marks the workflow "cancelled"; internal parallel branch abort is "failed".
    const isCancel = signal.aborted;
    status = isCancel ? "cancelled" : "failed";
    errorDetail = err instanceof Error ? err.message : String(err);
    errorCode = isCancel ? "cancelled" : "workflow_failed";
    if (!errors.includes(errorDetail)) errors.push(errorDetail);
  } finally {
    signal.removeEventListener("abort", cancelActiveLeaves);
  }

  const wfResult: WorkflowResult = {
    run_id: runId,
    status,
    results: Object.fromEntries(rootResults.entries()),
    final: state.lastResult,
    errors,
    cancel_by: status === "cancelled" ? "user" : null,
  };

  // Prepare final workflow:run:<run_id> journal to be committed atomically inside port.final()
  const updatedRunDoc: WorkflowRunJournalRecord = {
    ...(runDoc ?? {
      version: 1,
      run_id: runId,
      driver_target: batch.target,
      start_input_ref: createInputRef(store.storeId, driverSid, runId),
      caller_target: createTargetRef(store.storeId, batch.parentSessionId ?? driverSid),
      definition_ref: createInputRef(store.storeId, driverSid, runId),
      created_at_ms: Date.now(),
      attempt_started_at_ms: attemptStartedAtMs,
      cancel_by: null,
      result_seq: null,
      continuation: {},
      execution_revision: 0,
    }),
    status,
    cancel_by: status === "cancelled" ? "user" : null,
    usage: {
      prompt_tokens: totalUsage.prompt_tokens ?? 0,
      completion_tokens: totalUsage.completion_tokens ?? 0,
      total_tokens: totalUsage.total_tokens ?? 0,
    },
    result: wfResult as unknown as Record<string, unknown>,
    aggregate_delivered: true,
    execution_revision: continuationSeq,
  };

  return {
    runId,
    runJournal: updatedRunDoc,
    status,
    finalText: state.lastResult?.final_text ?? "",
    structuredOutput: wfResult,
    errorCode,
    errorDetail,
    isResume: resumeReq !== null,
    deliverInputRef: resumeReq !== null ? resumeReq.inputRef : null,
  };
}
