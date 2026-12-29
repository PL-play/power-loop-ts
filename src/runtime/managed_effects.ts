import { CancellationRequested, RuntimeRequestError, SessionLeaseLost } from "../canonical/errors.js";
import type { MessageRef } from "../canonical/identifiers.js";
import { canonicalJson, sha256Canonical } from "../canonical/json.js";
import { getToolRuntimeContext, type ToolDefinition, type ToolHandler } from "../core/tools.js";
import { asInt, lockSessionRow, nowSql, upsertSql } from "../store/db.js";
import type { RuntimeInputStore } from "../store/runtime_input_store.js";
import type { SessionStore } from "../store/session_store.js";

export const MANAGED_EFFECT_KEY_PREFIX = "managed_effect:";
const KEY_RE = /^[a-z][a-z0-9_.-]{0,63}$/;
const HEX64_RE = /^[0-9a-f]{64}$/;

export type ManagedEffectResolution = "committed" | "rejected" | "not_dispatched";
export type ManagedEffectPhase = "prepared" | "dispatched" | "unknown" | "completed" | "failed";

export interface ManagedToolContract {
  readonly key: string;
  readonly implementationHash: string;
  readonly maxResultChars?: number;
  readonly resourceModel?: "finite_effect";
  readonly paidRequests?: 0;
}

export interface ManagedToolResult {
  readonly display: string;
  readonly reference: Record<string, unknown>;
  readonly resolution?: ManagedEffectResolution;
}

export interface ManagedToolPreparation {
  readonly reference: Record<string, unknown>;
  readonly localResult?: ManagedToolResult | null;
}

export interface ManagedToolContext {
  readonly sessionId: string;
  readonly sendIndex: number | null;
  readonly ownerEpoch: number;
  readonly callRef: MessageRef | Record<string, unknown>;
  readonly toolCallId: string;
}

export interface ManagedTool {
  readonly contract: ManagedToolContract;
  prepare(ctx: ManagedToolContext, args: Record<string, unknown>): Promise<ManagedToolPreparation>;
  execute(ctx: ManagedToolContext, reference: Record<string, unknown>): Promise<ManagedToolResult>;
  recover(ctx: ManagedToolContext, reference: Record<string, unknown>): Promise<ManagedToolResult | null>;
}

export interface ManagedEffectStateRecord {
  version: 1;
  phase: ManagedEffectPhase;
  adapter_key: string;
  contract_hash: string;
  owner_epoch: number;
  reference: Record<string, unknown>;
  result?: ManagedToolResult | null;
  error?: string | null;
  updated_at_ms: number;
}

export function validateManagedContract(contract: ManagedToolContract): void {
  if (!KEY_RE.test(contract.key) || !HEX64_RE.test(contract.implementationHash)) {
    throw new RuntimeRequestError("invalid_options", "managed_effect_adapter_invalid");
  }
  const maxChars = contract.maxResultChars ?? 4096;
  if (!Number.isInteger(maxChars) || maxChars < 1 || maxChars > 4096) {
    throw new RuntimeRequestError("invalid_options", "managed_effect_adapter_invalid");
  }
  if (contract.resourceModel !== undefined && contract.resourceModel !== "finite_effect") {
    throw new RuntimeRequestError("invalid_options", "managed_effect_adapter_invalid");
  }
  if (contract.paidRequests !== undefined && contract.paidRequests !== 0) {
    throw new RuntimeRequestError("invalid_options", "managed_effect_adapter_invalid");
  }
}

export function validateManagedResult(result: ManagedToolResult, maxResultChars = 4096): ManagedToolResult {
  const limit = Math.min(4096, Math.max(1, maxResultChars));
  if (
    typeof result.display !== "string" ||
    !result.display ||
    result.display.includes("\0") ||
    result.display.length > limit
  ) {
    throw new RuntimeRequestError("invalid_options", "managed_effect_result_invalid");
  }
  const resolution: ManagedEffectResolution = result.resolution ?? "committed";
  if (resolution !== "committed" && resolution !== "rejected" && resolution !== "not_dispatched") {
    throw new RuntimeRequestError("invalid_options", "managed_effect_result_invalid");
  }
  if (!result.reference || typeof result.reference !== "object" || Array.isArray(result.reference)) {
    throw new RuntimeRequestError("invalid_options", "managed_effect_result_invalid");
  }
  // Ensure reference is finite canonical JSON <= 16 KiB
  if (Buffer.byteLength(canonicalJson(result.reference), "utf8") > 16384) {
    throw new RuntimeRequestError("invalid_options", "managed_effect_document_invalid");
  }
  return { display: result.display, reference: result.reference, resolution };
}

/**
 * Deterministic `session_runtime_state` key matching spec/05-runtime-state-keys.md:
 * `"managed_effect:" + sha256_canonical([call_ref, call_id])[:80]`
 */
export function managedEffectStateKey(
  callRef: MessageRef | Record<string, unknown>,
  toolCallId: string,
): string {
  return `${MANAGED_EFFECT_KEY_PREFIX}${sha256Canonical([callRef, toolCallId]).slice(0, 80)}`;
}

export class FunctionManagedTool implements ManagedTool {
  readonly contract: ManagedToolContract;
  private readonly onPrepare: ManagedTool["prepare"];
  private readonly onExecute: ManagedTool["execute"];
  private readonly onRecover: ManagedTool["recover"];

  constructor(options: {
    contract: ManagedToolContract;
    prepare: ManagedTool["prepare"];
    execute: ManagedTool["execute"];
    recover: ManagedTool["recover"];
  }) {
    validateManagedContract(options.contract);
    this.contract = Object.freeze({ ...options.contract });
    this.onPrepare = options.prepare;
    this.onExecute = options.execute;
    this.onRecover = options.recover;
  }

  prepare(ctx: ManagedToolContext, args: Record<string, unknown>): Promise<ManagedToolPreparation> {
    return this.onPrepare(ctx, args);
  }

  execute(ctx: ManagedToolContext, reference: Record<string, unknown>): Promise<ManagedToolResult> {
    return this.onExecute(ctx, reference);
  }

  recover(ctx: ManagedToolContext, reference: Record<string, unknown>): Promise<ManagedToolResult | null> {
    return this.onRecover(ctx, reference);
  }
}

async function readFencedState(
  store: SessionStore,
  sessionId: string,
  ownerEpoch: number,
  stateKey: string,
): Promise<ManagedEffectStateRecord | null> {
  return store.db.transaction(async (tx) => {
    const srow = await lockSessionRow(tx, store.t.sessions, sessionId);
    if (!srow || String(srow.execution_state) !== "running" || asInt(srow.owner_epoch) !== ownerEpoch) {
      throw new SessionLeaseLost(sessionId);
    }
    return store.getRuntimeState<ManagedEffectStateRecord>(sessionId, stateKey, tx);
  });
}

async function writeFencedState(
  store: SessionStore,
  sessionId: string,
  ownerEpoch: number,
  stateKey: string,
  record: ManagedEffectStateRecord,
  options: { checkActiveOpen?: boolean; signal?: AbortSignal } = {},
): Promise<void> {
  if (options.checkActiveOpen && options.signal?.aborted) {
    throw new CancellationRequested(String(options.signal.reason ?? "cancelled"));
  }
  const now = nowSql(store.db.dialect);
  await store.db.transaction(async (tx) => {
    const srow = await lockSessionRow(tx, store.t.sessions, sessionId);
    if (!srow || String(srow.execution_state) !== "running" || asInt(srow.owner_epoch) !== ownerEpoch) {
      throw new SessionLeaseLost(sessionId);
    }
    if (options.checkActiveOpen && (String(srow.lifecycle) !== "open" || srow.cancel_by != null)) {
      throw new CancellationRequested(String(srow.cancel_reason ?? "cancelled"));
    }
    const sql = upsertSql(
      tx.dialect,
      store.t.session_runtime_state,
      ["session_id", "state_key"],
      ["value_json", "updated_at"],
    ).replace("VALUES (?,?,?,?)", `VALUES (?,?,?,${now})`);
    await tx.execute(sql, [sessionId, stateKey, canonicalJson(record)]);
  });
}

/**
 * Execute a finite managed effect with durable `prepared -> dispatched -> completed|failed`
 * state in `session_runtime_state` fenced by `owner_epoch`.
 *
 * Crash safety:
 * - If already `completed`, returns stored result immediately without re-executing.
 * - If `prepared` or `dispatched` (e.g. after crash & lease takeover), invokes `recover()`
 *   first so committed external effects never double-fire.
 * - If `dispatched` and `recover()` returns `null`, fails explicitly (`managed_effect_unresolved`)
 *   instead of blindly re-executing a potentially committed side effect.
 */
export async function executeManagedEffect(options: {
  store: SessionStore;
  sessionId: string;
  sendIndex: number | null;
  ownerEpoch: number;
  callRef: MessageRef | Record<string, unknown>;
  toolCallId: string;
  adapter: ManagedTool;
  args: Record<string, unknown>;
}): Promise<ManagedToolResult> {
  validateManagedContract(options.adapter.contract);
  const stateKey = managedEffectStateKey(options.callRef, options.toolCallId);
  const ctx: ManagedToolContext = {
    sessionId: options.sessionId,
    sendIndex: options.sendIndex,
    ownerEpoch: options.ownerEpoch,
    callRef: options.callRef,
    toolCallId: options.toolCallId,
  };

  const makeRec = (
    phase: ManagedEffectPhase,
    reference: Record<string, unknown>,
    extra: { result?: ManagedToolResult | null; error?: string | null } = {},
  ): ManagedEffectStateRecord => ({
    version: 1,
    phase,
    adapter_key: options.adapter.contract.key,
    contract_hash: options.adapter.contract.implementationHash,
    owner_epoch: options.ownerEpoch,
    reference,
    result: extra.result ?? null,
    error: extra.error ?? null,
    updated_at_ms: Date.now(),
  });

  const existing = await readFencedState(options.store, options.sessionId, options.ownerEpoch, stateKey);
  let reference: Record<string, unknown>;

  if (existing) {
    if (
      existing.adapter_key !== options.adapter.contract.key ||
      existing.contract_hash !== options.adapter.contract.implementationHash
    ) {
      throw new RuntimeRequestError("request_conflict", "managed_effect_binding_changed");
    }
    if (existing.phase === "completed" && existing.result) {
      return existing.result;
    }
    if (existing.phase === "failed") {
      throw new RuntimeRequestError(
        "request_conflict",
        existing.error ?? "managed_effect_failed: managed effect previously failed",
      );
    }
    // `prepared`, `dispatched`, or `unknown`: always query-only recover first!
    const recovered = await options.adapter.recover(ctx, existing.reference);
    if (recovered !== null) {
      const valid = validateManagedResult(recovered, options.adapter.contract.maxResultChars ?? 4096);
      await writeFencedState(
        options.store,
        options.sessionId,
        options.ownerEpoch,
        stateKey,
        makeRec("completed", valid.reference, { result: valid }),
      );
      return valid;
    }
    if (existing.phase === "dispatched" || existing.phase === "unknown") {
      const msg =
        "managed_effect_unresolved: effect was dispatched prior to crash/error and recover() returned null";
      await writeFencedState(
        options.store,
        options.sessionId,
        options.ownerEpoch,
        stateKey,
        makeRec("failed", existing.reference, { error: msg }),
      );
      throw new RuntimeRequestError("request_conflict", msg);
    }
    reference = existing.reference;
  } else {
    const prep = await options.adapter.prepare(ctx, options.args);
    if (!prep.reference || typeof prep.reference !== "object" || Array.isArray(prep.reference)) {
      throw new RuntimeRequestError("invalid_options", "managed_effect_preparation_invalid");
    }
    if (prep.localResult) {
      const valid = validateManagedResult(prep.localResult, options.adapter.contract.maxResultChars ?? 4096);
      await writeFencedState(
        options.store,
        options.sessionId,
        options.ownerEpoch,
        stateKey,
        makeRec("completed", valid.reference, { result: valid }),
      );
      return valid;
    }
    reference = prep.reference;
    await writeFencedState(
      options.store,
      options.sessionId,
      options.ownerEpoch,
      stateKey,
      makeRec("prepared", reference),
    );
  }

  // Transition to `dispatched` under owner_epoch + open/non-cancelled fence BEFORE invoking external side effect.
  const activeSignal = getToolRuntimeContext()?.signal;
  await writeFencedState(
    options.store,
    options.sessionId,
    options.ownerEpoch,
    stateKey,
    makeRec("dispatched", reference),
    { checkActiveOpen: true, signal: activeSignal },
  );

  let valid: ManagedToolResult;
  try {
    const rawResult = await options.adapter.execute(ctx, reference);
    valid = validateManagedResult(rawResult, options.adapter.contract.maxResultChars ?? 4096);
  } catch (err) {
    if (err instanceof SessionLeaseLost) throw err;
    const msg = err instanceof Error ? err.message : String(err);
    // Record `unknown` (NOT `failed`) on uncertain execute() failure so retry/takeover calls `recover()`!
    await writeFencedState(
      options.store,
      options.sessionId,
      options.ownerEpoch,
      stateKey,
      makeRec("unknown", reference, { error: msg }),
    );
    throw err;
  }

  // Commit completion separately so a DB error here never overwrites `dispatched` with `failed`.
  await writeFencedState(
    options.store,
    options.sessionId,
    options.ownerEpoch,
    stateKey,
    makeRec("completed", valid.reference, { result: valid }),
  );
  return valid;
}

export function bindManagedTool(
  definition: ToolDefinition,
  adapter: ManagedTool,
  options: {
    getOwnerEpoch: (sessionId: string) => number | null;
    port?: RuntimeInputStore;
  },
): { definition: ToolDefinition; handler: ToolHandler } {
  validateManagedContract(adapter.contract);
  if (definition.asyncCapable) {
    throw new RuntimeRequestError("invalid_options", "managed_effect_tool_policy_invalid");
  }
  const boundDef: ToolDefinition = { ...definition, asyncCapable: false };
  const handler: ToolHandler = async (args) => {
    const toolCtx = getToolRuntimeContext({ required: true });
    const sid = toolCtx.sessionId!;
    const store = toolCtx.store!;
    const ownerEpoch = options.getOwnerEpoch(sid);
    if (ownerEpoch === null) {
      throw new SessionLeaseLost(sid);
    }
    const callRef: Record<string, unknown> = {
      store_id: store.storeId,
      session_id: sid,
      seq: toolCtx.assistantSeq ?? 0,
      role: "assistant",
      tool_call_id: toolCtx.toolCallId ?? "",
      send_index: toolCtx.sendIndex ?? 0,
    };
    const res = await executeManagedEffect({
      store,
      sessionId: sid,
      sendIndex: toolCtx.sendIndex,
      ownerEpoch,
      callRef,
      toolCallId: toolCtx.toolCallId ?? "",
      adapter,
      args,
    });
    return res.display;
  };
  return { definition: boundDef, handler };
}
