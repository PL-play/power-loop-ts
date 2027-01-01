import { type RuntimeDescriptor, validateRuntimeDescriptor } from "../canonical/descriptors.js";
import { RuntimeRequestError, SessionLeaseLost, WaitTimeout } from "../canonical/errors.js";
import type {
  CancelPropagation,
  InputRef,
  Priority,
  ResultKind,
  TargetRef,
  TrustedActor,
} from "../canonical/identifiers.js";
import type { Row } from "../store/db.js";
import type {
  AttachSyncWaitResult,
  PromoteSyncWaitResult,
  Receipt,
  RepairMode,
  RepairResult,
  Result,
  RuntimeInputStore,
  SetLifecycleOptions,
  SetLifecycleResult,
  SyncWaitRoute,
} from "../store/runtime_input_store.js";
import type { SessionStore, StoredMessage } from "../store/session_store.js";
import { submitWorkflow, type WorkflowRunHandle } from "../workflow/runner.js";
import type { WorkflowSpec } from "../workflow/spec.js";
import type { WakeTransport } from "./wake_transport.js";
import type { RuntimeWorker } from "./worker.js";

export class RuntimeClient {
  readonly store: SessionStore;
  readonly port: RuntimeInputStore;
  readonly wakeTransport: WakeTransport;
  private localWorker: RuntimeWorker | null = null;
  private fuseLocalSend = true;
  private closed = false;
  private readonly activeWaiters = new Set<() => void>();

  constructor(options: {
    store: SessionStore;
    port: RuntimeInputStore;
    wakeTransport: WakeTransport;
    fuseLocalSend?: boolean;
  }) {
    this.store = options.store;
    this.port = options.port;
    this.wakeTransport = options.wakeTransport;
    this.fuseLocalSend = options.fuseLocalSend ?? true;
  }

  attachLocalWorker(worker: RuntimeWorker, fuseLocalSend = true): void {
    this.localWorker = worker;
    this.fuseLocalSend = fuseLocalSend;
  }

  private requireOpen(): void {
    if (this.closed) throw new RuntimeRequestError("session_closed");
  }

  async workflow(
    parentTarget: TargetRef,
    spec: WorkflowSpec | Record<string, unknown>,
    options: {
      messageId: string;
      actor: TrustedActor;
      descriptor?: RuntimeDescriptor | Record<string, unknown> | null;
      note?: string | null;
    },
  ): Promise<WorkflowRunHandle> {
    this.requireOpen();
    return submitWorkflow(this, parentTarget, spec, options);
  }

  async createSession(
    descriptor: RuntimeDescriptor | Record<string, unknown>,
    options: { actor: TrustedActor; cancelPropagation?: CancelPropagation },
  ): Promise<TargetRef> {
    this.requireOpen();
    return this.port.createSession(validateRuntimeDescriptor(descriptor as Record<string, unknown>), options);
  }

  async send(
    target: TargetRef,
    body: unknown,
    options: {
      messageId: string;
      actor: TrustedActor;
      priority?: Priority;
      deadlineMs?: number | null;
      wake?: boolean;
      kind?: string;
      replyRoute?: { target: TargetRef; result_kind: ResultKind } | null;
      syncWaitPatch?: SyncWaitRoute | null;
    },
  ): Promise<Receipt> {
    this.requireOpen();
    const wake = options.wake ?? true;
    const worker = this.localWorker;

    // Session-Core 2-tx fused acceptAndClaim fast path when local worker is started & has capacity
    if (worker?.isStarted && wake && this.fuseLocalSend && worker.tryReserveFuse(target.session_id)) {
      let dispatched = false;
      try {
        const { receipt, batch } = await this.port.acceptAndClaim(target, body, {
          messageId: options.messageId,
          actor: options.actor,
          nodeId: worker.runtime.nodeId,
          bootId: worker.runtime.bootId,
          ttlS: worker.runtime.sessionLeaseTtlS,
          priority: options.priority,
          deadlineMs: options.deadlineMs,
          kind: options.kind,
          replyRoute: options.replyRoute,
          syncWaitPatch: options.syncWaitPatch,
          canExecute: (desc) => worker.runtime.factory.canExecute(desc),
        });
        if (batch !== null) {
          dispatched = worker.dispatchClaimed(batch);
          if (dispatched) {
            return { ...receipt, notification: "published" };
          }
        }
        if (receipt.state === "accepted" || batch !== null) {
          await this.wakeTransport.publishWake(target.session_id, {
            reason: options.priority === "urgent" ? "urgent" : "accept",
          });
        }
        return receipt;
      } finally {
        worker.releaseFuseReservation(target.session_id, dispatched);
      }
    }

    // Standard 3-tx path: durable accept + wake notification
    const receipt = await this.port.accept(target, body, options);
    if (wake && receipt.state === "accepted") {
      await this.wakeTransport.publishWake(target.session_id, {
        reason: options.priority === "urgent" ? "urgent" : "accept",
      });
    }
    return receipt;
  }

  async getResult(ref: InputRef, options: { actor: TrustedActor }): Promise<Result | null> {
    return this.port.getResult(ref, options);
  }

  async attachSyncWait(
    childTarget: TargetRef,
    options: {
      actor: TrustedActor;
      parentTarget: TargetRef;
      parentOwnerEpoch: number;
      parentCancelSeq: number;
    },
  ): Promise<AttachSyncWaitResult> {
    this.requireOpen();
    return this.port.attachSyncWait(childTarget, options);
  }

  async promoteSyncWaitToAsync(
    childTarget: TargetRef,
    options: {
      actor: TrustedActor;
      expectedMessageId: string;
      parentTarget?: TargetRef | null;
    },
  ): Promise<PromoteSyncWaitResult> {
    this.requireOpen();
    return this.port.promoteSyncWaitToAsync(childTarget, options);
  }

  async inspect(
    ref: TargetRef | InputRef,
    options: { actor: TrustedActor },
  ): Promise<{
    session_id: string;
    session_kind: string;
    lifecycle: string;
    execution_state: string;
    send_index: number;
    pending_count: number;
    wake_pending_count: number;
    rewake_remaining?: number;
  }> {
    this.requireOpen();
    const target: TargetRef = { store_id: ref.store_id, session_id: ref.session_id };
    const row = await this.port.authorizeSession(target, options.actor);
    let rewakeRemaining: number | undefined;
    if (typeof row.result_route_json === "string" && row.result_route_json) {
      try {
        const route = JSON.parse(row.result_route_json) as Record<string, unknown>;
        if (
          typeof route.rewake_quota === "number" &&
          Number.isInteger(route.rewake_quota) &&
          route.rewake_quota > 0
        ) {
          rewakeRemaining = route.rewake_quota;
        }
      } catch {
        // ignore malformed route
      }
    }
    return {
      session_id: String(row.session_id),
      session_kind: String(row.session_kind),
      lifecycle: String(row.lifecycle),
      execution_state: String(row.execution_state),
      send_index: Number(row.send_index ?? 0),
      pending_count: Number(row.pending_count ?? 0),
      wake_pending_count: Number(row.wake_pending_count ?? 0),
      ...(rewakeRemaining !== undefined ? { rewake_remaining: rewakeRemaining } : {}),
    };
  }

  async wait(
    ref: InputRef,
    options: { actor: TrustedActor; deadlineMs?: number; pollIntervalMs?: number; signal?: AbortSignal },
  ): Promise<Result> {
    const deadlineMs = options.deadlineMs ?? Date.now() + 30_000;
    const pollIntervalMs = Math.max(10, options.pollIntervalMs ?? 50);
    const signal = options.signal;

    while (true) {
      if (this.closed) {
        throw new RuntimeRequestError("session_closed", "runtime client is closed");
      }
      if (signal?.aborted) {
        if (signal.reason instanceof SessionLeaseLost) {
          throw signal.reason;
        }
        throw new RuntimeRequestError("cancelled", "wait aborted");
      }
      const res = await this.port.getResult(ref, { actor: options.actor });
      if (res !== null) return res;
      const remaining = deadlineMs - Date.now();
      if (remaining <= 0) {
        throw new WaitTimeout(`wait timed out for ${ref.session_id}/${ref.message_id}`);
      }

      // Wait for local worker settlement signal, abort signal, client close, or bounded poll interval
      const sleepMs = Math.min(pollIntervalMs, remaining);
      await new Promise<void>((resolve) => {
        let done = false;
        const finish = (): void => {
          if (done) return;
          done = true;
          clearTimeout(timer);
          unsub?.();
          this.activeWaiters.delete(finish);
          signal?.removeEventListener("abort", finish);
          resolve();
        };
        this.activeWaiters.add(finish);
        const timer = setTimeout(finish, sleepMs);
        const unsub = this.localWorker?.onTurnSettled((sid) => {
          if (sid === ref.session_id) finish();
        });
        if (this.closed || signal?.aborted) {
          finish();
        } else if (signal) {
          signal.addEventListener("abort", finish, { once: true });
        }
      });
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
    this.requireOpen();
    const receipt = await this.port.cancel(ref, options);
    const cancelBy = options.cancelBy ?? (options.actor.session_id !== null ? "agent" : "user");
    const runningToNotify = receipt.cancelled_running_session_ids ?? [];
    if (runningToNotify.length > 0) {
      for (const sid of runningToNotify) {
        await this.wakeTransport.publishCancel(sid, { cancelBy });
      }
    } else if (receipt.state === "cancel_requested") {
      await this.wakeTransport.publishCancel(ref.session_id, { cancelBy });
    }
    return receipt;
  }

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
    this.requireOpen();
    return this.port.repair(target, options);
  }

  async close(target: TargetRef, options: { actor: TrustedActor }): Promise<void> {
    this.requireOpen();
    await this.port.close(target, options);
  }

  async setLifecycle(
    target: TargetRef,
    lifecycle: "open" | "suspended" | "closed",
    options: SetLifecycleOptions,
  ): Promise<SetLifecycleResult> {
    this.requireOpen();
    const res = await this.port.setLifecycle(target, lifecycle, options);
    if (res.need_wake) {
      await this.wakeTransport.publishWake(target.session_id, { reason: "lifecycle_open" });
    }
    const cancelBy = options.actor.session_id !== null ? "agent" : "user";
    for (const stoppedSid of res.stopped_running_session_ids) {
      await this.wakeTransport.publishCancel(stoppedSid, { cancelBy });
    }
    return res;
  }

  async listMessages(
    target: TargetRef,
    options: { actor?: TrustedActor; afterSeq?: number | null; limit?: number } = {},
  ): Promise<{ items: StoredMessage[]; nextAfterSeq: number | null }> {
    this.requireOpen();
    if (target.store_id !== this.store.storeId) {
      throw new RuntimeRequestError("wrong_store", `expected ${this.store.storeId}`);
    }
    if (options.actor) {
      await this.port.authorizeSession(target, options.actor);
    }
    return this.store.listMessages(target.session_id, options);
  }

  async listChildren(
    target: TargetRef,
    options: { actor?: TrustedActor; limit?: number } = {},
  ): Promise<Row[]> {
    this.requireOpen();
    if (target.store_id !== this.store.storeId) {
      throw new RuntimeRequestError("wrong_store", `expected ${this.store.storeId}`);
    }
    if (options.actor) {
      await this.port.authorizeSession(target, options.actor);
    }
    return this.store.listChildren(target.session_id, options);
  }

  async aclose(): Promise<void> {
    this.closed = true;
    for (const wake of [...this.activeWaiters]) {
      wake();
    }
    this.activeWaiters.clear();
  }
}
