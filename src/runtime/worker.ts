import type { RuntimeDescriptor } from "../canonical/descriptors.js";
import { CapacityError, RuntimeRequestError, SessionLeaseLost } from "../canonical/errors.js";
import {
  createTargetRef,
  createTrustedActor,
  type InputRef,
  type TerminalStatus,
} from "../canonical/identifiers.js";
import { AgentEventBus, AgentEventType } from "../core/events.js";
import { type AgentLoopConfig, AgentPipeline } from "../core/pipeline.js";
import type { ToolExecutionRole } from "../core/tools.js";
import { normalizeReasoningEffort } from "../llm/thinking_control.js";
import { asInt } from "../store/db.js";
import type { ClaimedBatch, RuntimeInputStore } from "../store/runtime_input_store.js";
import {
  getJournalEntry,
  putJournalEntry,
  type WorkflowRunJournalRecord,
  workflowRunKey,
} from "../workflow/journal.js";
import { executeWorkflowDriverBatch, extractWorkflowResumeFromBatch } from "../workflow/runner.js";
import { executeBackgroundSession } from "./background_execution.js";
import {
  aggregateMatchingRules,
  formatSubtreeEventEnvelope,
  hasMatchingToolSubscriptions,
  MAX_TOOL_EVENTS_PER_SEND,
  type SubscriptionEventType,
  subtreeEventMessageId,
} from "./event_subscriptions.js";
import type { ExecutionEnvironment } from "./factory.js";
import type { Runtime } from "./runtime.js";
import { outputResponseFormat } from "./spec.js";
import { LEAF_AGENT_CTL_DEFINITION, wrapLeafAgentCliHandler } from "./subagent_cli.js";

interface ActiveTurn {
  ownerEpoch: number;
  controller: AbortController;
  cancelSeqSeen: number;
  isDriver: boolean;
  descriptor: RuntimeDescriptor;
  ensureToolListener?: () => void;
}

export interface ShutdownResult {
  drained: boolean;
  releasedLeases: number;
  remainingTasks: number;
}

export interface WorkflowDriverSettledEvent {
  readonly sessionId: string;
  readonly parentSessionId: string | null;
  readonly runId: string;
  readonly name: string;
  readonly status: TerminalStatus;
  readonly errorDetail: string | null;
  readonly descriptor: RuntimeDescriptor;
  readonly isResume: boolean;
}

export class RuntimeWorker {
  readonly runtime: Runtime;
  readonly port: RuntimeInputStore;
  private readonly active = new Map<string, ActiveTurn>();
  private readonly tasks = new Set<Promise<void>>();
  private readonly bgTasks = new Set<Promise<void>>();
  private readonly fusedReservations = new Set<string>();
  private readonly pendingClaims = new Set<string>();
  private readonly pendingLlmClaims = new Set<string>();
  private readonly pendingRewakes = new Set<string>();
  private readonly suspendedSlotCounts = new Map<string, number>();
  private capacitySaturated = false;
  private readonly coalesceTimers = new Map<string, { timer: NodeJS.Timeout; dueMs: number }>();
  private readonly settledListeners = new Set<(sessionId: string, sendIndex: number) => void>();
  private readonly workflowDriverSettledListeners = new Set<
    (event: WorkflowDriverSettledEvent) => void | Promise<void>
  >();
  private unsubWake: (() => void) | null = null;
  private unsubCancel: (() => void) | null = null;
  private periodicTimer: NodeJS.Timeout | null = null;
  private leaseTimer: NodeJS.Timeout | null = null;
  private periodicInFlight = false;
  private leaseInFlight = false;
  private lastRenewMs = 0;
  private started = false;
  private stopping = false;
  lastError: string | null = null;
  shutdownResult: ShutdownResult | null = null;

  constructor(runtime: Runtime) {
    this.runtime = runtime;
    this.port = runtime.port;
  }

  get isStarted(): boolean {
    return this.started && !this.stopping;
  }

  get activeCount(): number {
    let n = 0;
    for (const [sid, turn] of this.active.entries()) {
      if (!turn.isDriver && !this.suspendedSlotCounts.has(sid)) n += 1;
    }
    return n;
  }

  private get occupiedLlmSlots(): number {
    return this.activeCount + this.fusedReservations.size + this.pendingLlmClaims.size;
  }

  private trackBgTask(p: Promise<unknown>): void {
    const wrapped = p
      .then(() => undefined)
      .catch((err) => {
        if (!this.stopping) {
          this.lastError = err instanceof Error ? err.message : String(err);
        }
      })
      .finally(() => {
        this.bgTasks.delete(wrapped);
      });
    this.bgTasks.add(wrapped);
  }

  /**
   * Temporarily suspend this session's LLM execution slot while it awaits an out-of-band
   * child/background operation (e.g. concurrent sync `SubagentManager.run` or `background_run(action="wait")`),
   * using reference counting so sibling concurrent waits never prematurely clear suspension.
   * Prevents capacity=1 self-deadlock while keeping the session's lease active and renewed.
   */
  async withSuspendedSlot<T>(sessionId: string, fn: () => Promise<T>): Promise<T> {
    const turn = this.active.get(sessionId);
    if (!turn || turn.isDriver) {
      return await fn();
    }
    const prev = this.suspendedSlotCounts.get(sessionId) ?? 0;
    this.suspendedSlotCounts.set(sessionId, prev + 1);
    if (prev === 0 && this.isStarted) {
      this.trackBgTask(this.wakeQueuedSessions());
    }
    try {
      return await fn();
    } finally {
      const cur = this.suspendedSlotCounts.get(sessionId) ?? 0;
      if (cur <= 1) {
        this.suspendedSlotCounts.delete(sessionId);
      } else {
        this.suspendedSlotCounts.set(sessionId, cur - 1);
      }
    }
  }

  private async wakeQueuedSessions(): Promise<void> {
    if (!this.isStarted) return;
    const queued = await this.port.discoverQueued({ limit: this.runtime.claimLimit });
    for (const row of queued) {
      if (!this.isStarted) break;
      const rowIsDriver = String(row.session_kind) === "workflow_driver";
      if (!rowIsDriver && this.occupiedLlmSlots >= this.runtime.capacity) {
        this.capacitySaturated = true;
        continue;
      }
      const sid = String(row.session_id);
      if (this.active.has(sid) || this.fusedReservations.has(sid) || this.pendingClaims.has(sid)) {
        continue;
      }
      await this.tryClaimSession(sid, rowIsDriver);
    }
    if (queued.length >= this.runtime.claimLimit && this.occupiedLlmSlots >= this.runtime.capacity) {
      this.capacitySaturated = true;
    }
  }

  getActiveOwnerEpoch(sessionId: string): number | null {
    return this.active.get(sessionId)?.ownerEpoch ?? null;
  }

  refreshActiveDescriptor(sessionId: string, nextDescriptor: RuntimeDescriptor): void {
    const turn = this.active.get(sessionId);
    if (!turn) return;
    turn.descriptor = nextDescriptor;
    turn.ensureToolListener?.();
  }

  cancelCoalescedPromote(subscriberSid: string): void {
    const entry = this.coalesceTimers.get(subscriberSid);
    if (entry !== undefined) {
      clearTimeout(entry.timer);
      this.coalesceTimers.delete(subscriberSid);
    }
  }

  onTurnSettled(listener: (sessionId: string, sendIndex: number) => void): () => void {
    this.settledListeners.add(listener);
    return () => {
      this.settledListeners.delete(listener);
    };
  }

  onWorkflowDriverSettled(listener: (event: WorkflowDriverSettledEvent) => void | Promise<void>): () => void {
    this.workflowDriverSettledListeners.add(listener);
    return () => {
      this.workflowDriverSettledListeners.delete(listener);
    };
  }

  private async notifyWorkflowDriverSettled(event: WorkflowDriverSettledEvent): Promise<void> {
    const listeners = [...this.workflowDriverSettledListeners];
    if (this.runtime.onWorkflowDriverSettled) {
      listeners.unshift(this.runtime.onWorkflowDriverSettled);
    }
    for (const fn of listeners) {
      try {
        await fn(event);
      } catch {
        // Never propagate host observer errors into worker finalization or next_queued wakeups.
      }
    }
  }

  private notifySettled(sessionId: string, sendIndex: number): void {
    for (const fn of [...this.settledListeners]) {
      try {
        fn(sessionId, sendIndex);
      } catch {
        // never propagate listener errors
      }
    }
  }

  tryReserveFuse(sessionId: string): boolean {
    if (!this.isStarted) return false;
    if (
      this.active.has(sessionId) ||
      this.fusedReservations.has(sessionId) ||
      this.pendingClaims.has(sessionId)
    ) {
      return false;
    }
    if (this.occupiedLlmSlots >= this.runtime.capacity) {
      this.capacitySaturated = true;
      return false;
    }
    this.fusedReservations.add(sessionId);
    return true;
  }

  releaseFuseReservation(sessionId: string, dispatched: boolean): void {
    this.fusedReservations.delete(sessionId);
    if (
      !dispatched &&
      !this.active.has(sessionId) &&
      this.pendingRewakes.delete(sessionId) &&
      this.isStarted
    ) {
      this.trackBgTask(this.tryClaimSession(sessionId).then(() => undefined));
    }
    if (!dispatched && this.isStarted && (this.suspendedSlotCounts.size > 0 || this.capacitySaturated)) {
      this.capacitySaturated = false;
      this.trackBgTask(this.wakeQueuedSessions());
    }
  }

  dispatchClaimed(batch: ClaimedBatch): boolean {
    const sid = batch.target.session_id;
    const isDriver = batch.descriptor.kind === "workflow_driver";
    const reserved = this.fusedReservations.has(sid) || this.pendingLlmClaims.has(sid);
    const usedExcludingSelf = this.occupiedLlmSlots - (reserved ? 1 : 0);
    const overCapacity = !isDriver && usedExcludingSelf >= this.runtime.capacity;
    if (overCapacity) {
      this.capacitySaturated = true;
    }
    if (
      !this.isStarted ||
      this.active.has(sid) ||
      overCapacity ||
      (!isDriver && !this.runtime.factory.canExecute(batch.descriptor))
    ) {
      // Release ONLY this single (session_id, owner_epoch) claim — never other healthy sessions!
      const relTask = this.port
        .releaseClaim(batch.target, { ownerEpoch: batch.ownerEpoch })
        .then(() => undefined)
        .catch(() => {})
        .finally(() => {
          this.tasks.delete(relTask);
        });
      this.tasks.add(relTask);
      return false;
    }
    this.launchTurn(batch);
    return true;
  }

  async start(): Promise<void> {
    if (this.started) return;
    await this.runtime.factory.preflight(this.runtime.requiredProfiles);
    this.stopping = false;
    this.started = true;

    this.unsubWake = this.runtime.wakeTransport.subscribeWake((sid) => {
      if (this.active.has(sid) || this.fusedReservations.has(sid) || this.pendingClaims.has(sid)) {
        this.pendingRewakes.add(sid);
        return;
      }
      const claimTask = this.tryClaimSession(sid)
        .then(() => undefined)
        .catch((err) => {
          if (!this.stopping) {
            this.lastError = err instanceof Error ? err.message : String(err);
          }
        })
        .finally(() => {
          this.tasks.delete(claimTask);
        });
      this.tasks.add(claimTask);
    });
    this.unsubCancel = this.runtime.wakeTransport.subscribeCancel((sid, cancelBy) => {
      const turn = this.active.get(sid);
      if (turn && !turn.controller.signal.aborted) {
        turn.controller.abort(`cancelled:${cancelBy}`);
      }
    });

    // Design 277 startup self-healing: promote due coalesced sub_evt: rows and re-arm future ones
    await this.recoverCoalescedSubEvts();

    // Always run a dedicated lease-renewal heartbeat (even when recoveryIntervalS === null)
    // so long-running turns (> sessionLeaseTtlS) never lose their leases!
    // Skip redundant ticks when periodicTick already renewed leases recently.
    const heartbeatMs = Math.max(50, Math.trunc((this.runtime.sessionLeaseTtlS * 1000) / 3));
    this.leaseTimer = setInterval(() => {
      if (this.leaseInFlight || this.periodicInFlight || this.stopping || this.active.size === 0) return;
      if (Date.now() - this.lastRenewMs < Math.trunc(heartbeatMs / 2)) return;
      this.leaseInFlight = true;
      this.trackBgTask(
        this.renewActiveLeases().finally(() => {
          this.leaseInFlight = false;
        }),
      );
    }, heartbeatMs);
    this.leaseTimer.unref?.();

    if (this.runtime.recoveryIntervalS !== null) {
      const effRecoveryS = Math.min(
        this.runtime.recoveryIntervalS,
        Math.max(0.15, this.runtime.sessionLeaseTtlS / 3),
      );
      const intervalMs = Math.max(50, Math.trunc(effRecoveryS * 1000));
      this.periodicTimer = setInterval(() => {
        if (this.periodicInFlight || this.stopping) return;
        this.periodicInFlight = true;
        this.trackBgTask(
          this.periodicTick().finally(() => {
            this.periodicInFlight = false;
          }),
        );
      }, intervalMs);
      this.periodicTimer.unref?.();
    }
  }

  /**
   * Renew all active leases owned by this worker, aborting any active turn whose lease
   * expired or was reclaimed by another worker (missing from `renewedRows` or mismatched epoch),
   * and cancelling any turn whose `cancel_seq` advanced or `lifecycle` left `'open'`.
   */
  async renewActiveLeases(): Promise<number> {
    const ownedSnapshot = new Map<string, ActiveTurn>();
    for (const [sid, turn] of this.active.entries()) {
      ownedSnapshot.set(sid, turn);
    }
    const renewedRows = await this.port.batchRenew({
      nodeId: this.runtime.nodeId,
      bootId: this.runtime.bootId,
      ttlS: this.runtime.sessionLeaseTtlS,
    });
    this.lastRenewMs = Date.now();
    const renewedBySid = new Map<string, Record<string, unknown>>();
    for (const r of renewedRows) {
      renewedBySid.set(String(r.session_id), r);
    }
    for (const [sid, turn] of ownedSnapshot.entries()) {
      const current = this.active.get(sid);
      if (!current || current.ownerEpoch !== turn.ownerEpoch) continue; // finished during batchRenew
      const row = renewedBySid.get(sid);
      if (!row || asInt(row.owner_epoch) !== turn.ownerEpoch) {
        if (!turn.controller.signal.aborted) {
          turn.controller.abort(new SessionLeaseLost(sid));
        }
        continue;
      }
      const cseq = asInt(row.cancel_seq);
      if (String(row.lifecycle) === "closing" || cseq > turn.cancelSeqSeen) {
        turn.cancelSeqSeen = cseq;
        if (!turn.controller.signal.aborted) {
          turn.controller.abort(String(row.cancel_reason ?? "cancelled"));
        }
      }
    }
    return renewedRows.length;
  }

  /**
   * Startup self-healing for stranded coalesced `sub_evt:` rows left behind by a prior crash.
   * Promotes past-due rows immediately and re-arms in-memory timers for future `coalesce_due_ms`.
   */
  async recoverCoalescedSubEvts(): Promise<number> {
    const stranded = await this.port.findCoalescedSubEvtsWithDue({ limit: 64 });
    const nowMs = Date.now();
    let promotedTotal = 0;
    for (const item of stranded) {
      if (item.minDueMs > nowMs) {
        this.scheduleCoalescedPromote(item.sessionId, (item.minDueMs - nowMs) / 1000);
        continue;
      }
      const target = createTargetRef(this.runtime.store.storeId, item.sessionId);
      const res = await this.port.promotePendingWake(target, { onlyDue: true });
      if (res.promoted > 0) {
        promotedTotal += res.promoted;
        if (res.shouldWake) {
          await this.runtime.wakeTransport.publishWake(item.sessionId, { reason: "coalesced_recovery" });
        }
      }
    }
    return promotedTotal;
  }

  /**
   * Periodic maintenance tick bounded to the frozen Design 217 SQL budget:
   * `<= 3` SQL on SQLite / PostgreSQL 16, `<= 4` SQL on MySQL 8.4 when idle/steady-state:
   * 1) `batchRenew` (1 SQL SQLite/PG, <= 2 SQL MySQL)
   * 2) `discoverExpiredLeases` (1 SQL)
   * 3) `discoverQueued` (1 SQL)
   */
  async periodicTick(): Promise<{ renewed: number; reclaimed: number; claimed: number }> {
    let renewed = 0;
    let reclaimed = 0;
    let claimed = 0;

    // 1. Renew all active leases on this worker & detect lost leases / external cancel/close
    renewed = await this.renewActiveLeases();

    // 2. Discover expired leases and reclaim up to available capacity (workflow_driver uses 0 LLM slots)
    const expired = await this.port.discoverExpiredLeases({ limit: this.runtime.claimLimit });
    for (const row of expired) {
      if (!this.isStarted) break;
      const rowIsDriver = String(row.session_kind) === "workflow_driver";
      if (!rowIsDriver && this.occupiedLlmSlots >= this.runtime.capacity) {
        this.capacitySaturated = true;
        continue;
      }
      const sid = String(row.session_id);
      if (this.active.has(sid) || this.fusedReservations.has(sid) || this.pendingClaims.has(sid)) {
        continue;
      }
      this.pendingClaims.add(sid);
      if (!rowIsDriver) this.pendingLlmClaims.add(sid);
      try {
        const target = createTargetRef(this.runtime.store.storeId, sid);
        const batch = await this.port.reclaimRunning(target, {
          expectedEpoch: asInt(row.owner_epoch),
          nodeId: this.runtime.nodeId,
          bootId: this.runtime.bootId,
          ttlS: this.runtime.sessionLeaseTtlS,
          canExecute: (desc) => desc.kind === "workflow_driver" || this.runtime.factory.canExecute(desc),
        });
        if (batch) {
          if (this.dispatchClaimed(batch)) {
            reclaimed += 1;
          }
        }
      } finally {
        this.pendingClaims.delete(sid);
        this.pendingLlmClaims.delete(sid);
      }
    }

    // 3. Discover queued sessions and claim up to available capacity
    const queued = await this.port.discoverQueued({ limit: this.runtime.claimLimit });
    for (const row of queued) {
      if (!this.isStarted) break;
      const rowIsDriver = String(row.session_kind) === "workflow_driver";
      if (!rowIsDriver && this.occupiedLlmSlots >= this.runtime.capacity) {
        this.capacitySaturated = true;
        continue;
      }
      const sid = String(row.session_id);
      if (this.active.has(sid) || this.fusedReservations.has(sid) || this.pendingClaims.has(sid)) {
        continue;
      }
      const didClaim = await this.tryClaimSession(sid, rowIsDriver);
      if (didClaim) claimed += 1;
    }

    return { renewed, reclaimed, claimed };
  }

  async tryClaimSession(sessionId: string, knownIsDriver?: boolean): Promise<boolean> {
    if (!this.isStarted) return false;
    if (
      this.active.has(sessionId) ||
      this.fusedReservations.has(sessionId) ||
      this.pendingClaims.has(sessionId)
    ) {
      return false;
    }
    this.pendingClaims.add(sessionId);
    let reservedLlmSlot = false;
    let launchedNonDriver = false;
    try {
      if (knownIsDriver === true) {
        // workflow_driver occupies 0 LLM slots
      } else if (this.occupiedLlmSlots >= this.runtime.capacity) {
        this.capacitySaturated = true;
        if (knownIsDriver === false) {
          return false;
        }
        const srow = await this.runtime.store.getSession(sessionId);
        if (!srow) return false;
        if (String(srow.session_kind) !== "workflow_driver") {
          // Re-check capacity after async DB read in case a slot freed during getSession().
          if (this.occupiedLlmSlots >= this.runtime.capacity) {
            this.capacitySaturated = true;
            return false;
          }
          this.pendingLlmClaims.add(sessionId);
          reservedLlmSlot = true;
        }
      } else {
        this.pendingLlmClaims.add(sessionId);
        reservedLlmSlot = true;
      }

      const target = createTargetRef(this.runtime.store.storeId, sessionId);
      const batch = await this.port.claim(target, {
        nodeId: this.runtime.nodeId,
        bootId: this.runtime.bootId,
        ttlS: this.runtime.sessionLeaseTtlS,
        canExecute: (desc) => desc.kind === "workflow_driver" || this.runtime.factory.canExecute(desc),
      });
      if (!batch) return false;
      const dispatched = this.dispatchClaimed(batch);
      if (dispatched && batch.descriptor.kind !== "workflow_driver") {
        launchedNonDriver = true;
      }
      return dispatched;
    } finally {
      this.pendingClaims.delete(sessionId);
      if (reservedLlmSlot) {
        this.pendingLlmClaims.delete(sessionId);
        if (
          !launchedNonDriver &&
          this.isStarted &&
          (this.suspendedSlotCounts.size > 0 || this.capacitySaturated)
        ) {
          this.capacitySaturated = false;
          this.trackBgTask(this.wakeQueuedSessions());
        }
      }
      if (!this.active.has(sessionId) && this.pendingRewakes.delete(sessionId) && this.isStarted) {
        this.trackBgTask(this.tryClaimSession(sessionId).then(() => undefined));
      }
    }
  }

  private launchTurn(batch: ClaimedBatch): void {
    const sid = batch.target.session_id;
    const isDriver = batch.descriptor.kind === "workflow_driver";
    const controller = new AbortController();
    this.active.set(sid, {
      ownerEpoch: batch.ownerEpoch,
      controller,
      cancelSeqSeen: batch.cancelSeq,
      isDriver,
      descriptor: batch.descriptor,
    });

    const runner =
      batch.descriptor.kind === "workflow_driver"
        ? this.runWorkflowDriverBatch(batch, controller)
        : batch.descriptor.kind === "background"
          ? this.runBackgroundBatch(batch, controller)
          : this.runBatch(batch, controller);

    const task = runner
      .catch((err) => {
        this.lastError = err instanceof Error ? err.message : String(err);
      })
      .finally(() => {
        const cur = this.active.get(sid);
        if (cur && cur.ownerEpoch === batch.ownerEpoch) {
          this.active.delete(sid);
          this.suspendedSlotCounts.delete(sid);
        }
        this.tasks.delete(task);
        if (!this.active.has(sid) && this.pendingRewakes.delete(sid) && this.isStarted) {
          this.trackBgTask(this.tryClaimSession(sid).then(() => undefined));
        }
        if (!isDriver && this.isStarted && (this.suspendedSlotCounts.size > 0 || this.capacitySaturated)) {
          this.capacitySaturated = false;
          this.trackBgTask(this.wakeQueuedSessions());
        }
      });
    this.tasks.add(task);
  }

  private async runWorkflowDriverBatch(batch: ClaimedBatch, controller: AbortController): Promise<void> {
    const sid = batch.target.session_id;
    const runId = batch.startInputMessageId ?? batch.inputRefs[0]?.message_id ?? `run_${batch.sendIndex}`;
    const wfCfg = batch.descriptor.config?.workflow as Record<string, unknown> | undefined;
    const wfSpec = wfCfg?.spec as Record<string, unknown> | undefined;
    const wfName = typeof wfSpec?.name === "string" && wfSpec.name.trim() ? wfSpec.name.trim() : runId;
    const extractedResume = extractWorkflowResumeFromBatch(batch);
    const detectedResume = extractedResume !== null;
    const resumeDeliverRef: InputRef | null = extractedResume ? extractedResume.inputRef : null;
    try {
      const wfOut = await executeWorkflowDriverBatch(this.runtime, batch, controller.signal);
      const finalBatch = await this.port.final(batch, {
        status: wfOut.status,
        finalText: wfOut.finalText,
        structuredOutput: wfOut.structuredOutput,
        errorCode: wfOut.errorCode,
        errorDetail: wfOut.errorDetail,
        deliverToParent: true,
        deliverInputRef: wfOut.deliverInputRef,
        runPreCommitOnCancel: true,
        preCommit: async (tx, info) => {
          const journalToSave: WorkflowRunJournalRecord =
            info.effectiveStatus === "cancelled" && wfOut.runJournal.status !== "cancelled"
              ? {
                  ...wfOut.runJournal,
                  status: "cancelled",
                  cancel_by: info.effectiveCancelBy ?? "user",
                  result: {
                    ...(wfOut.structuredOutput as unknown as Record<string, unknown>),
                    status: "cancelled",
                    cancel_by: info.effectiveCancelBy ?? "user",
                  },
                  aggregate_delivered: true,
                }
              : wfOut.runJournal;
          await putJournalEntry(this.runtime.store, sid, workflowRunKey(wfOut.runId), journalToSave, tx);
        },
      });
      this.notifySettled(sid, batch.sendIndex);
      await this.notifyWorkflowDriverSettled({
        sessionId: sid,
        parentSessionId: batch.parentSessionId,
        runId: wfOut.runId,
        name: wfName,
        status: finalBatch.effectiveStatus,
        errorDetail:
          finalBatch.effectiveStatus === "cancelled" ? (wfOut.errorDetail ?? "cancelled") : wfOut.errorDetail,
        descriptor: batch.descriptor,
        isResume: wfOut.isResume,
      });
      if (finalBatch.resultRef) {
        await this.runtime.wakeTransport.publishWake(finalBatch.resultRef.session_id, {
          reason: "workflow_result",
        });
      }
      if (finalBatch.executionState === "queued" && this.isStarted) {
        const cur = this.active.get(sid);
        if (cur && cur.ownerEpoch === batch.ownerEpoch) {
          this.active.delete(sid);
        }
        await this.runtime.wakeTransport.publishWake(sid, { reason: "next_queued" });
      }
    } catch (err) {
      if (err instanceof SessionLeaseLost) return;
      const errMsg = err instanceof Error ? err.message : String(err);
      this.lastError = errMsg;
      try {
        const failResult = {
          run_id: runId,
          status: "failed" as const,
          results: {},
          final: null,
          errors: [errMsg],
          cancel_by: null,
        };
        const finalBatch = await this.port.final(batch, {
          status: "failed",
          finalText: "",
          structuredOutput: failResult,
          errorCode: "workflow_driver_error",
          errorDetail: errMsg,
          deliverToParent: true,
          deliverInputRef: resumeDeliverRef,
          runPreCommitOnCancel: true,
          preCommit: async (tx, info) => {
            const existing = await getJournalEntry<WorkflowRunJournalRecord>(
              this.runtime.store,
              sid,
              workflowRunKey(runId),
              tx,
            );
            if (existing) {
              const effStatus = info.effectiveStatus === "cancelled" ? "cancelled" : "failed";
              const effCancelBy = effStatus === "cancelled" ? (info.effectiveCancelBy ?? "user") : null;
              await putJournalEntry(
                this.runtime.store,
                sid,
                workflowRunKey(runId),
                {
                  ...existing,
                  status: effStatus,
                  cancel_by: effCancelBy,
                  result: {
                    ...failResult,
                    status: effStatus,
                    cancel_by: effCancelBy,
                  } as unknown as Record<string, unknown>,
                  aggregate_delivered: true,
                },
                tx,
              );
            }
          },
        });
        this.notifySettled(sid, batch.sendIndex);
        await this.notifyWorkflowDriverSettled({
          sessionId: sid,
          parentSessionId: batch.parentSessionId,
          runId,
          name: wfName,
          status: finalBatch.effectiveStatus,
          errorDetail: errMsg,
          descriptor: batch.descriptor,
          isResume: detectedResume,
        });
        if (finalBatch.resultRef) {
          await this.runtime.wakeTransport.publishWake(finalBatch.resultRef.session_id, {
            reason: "workflow_result",
          });
        }
        if (finalBatch.executionState === "queued" && this.isStarted) {
          const cur = this.active.get(sid);
          if (cur && cur.ownerEpoch === batch.ownerEpoch) {
            this.active.delete(sid);
          }
          await this.runtime.wakeTransport.publishWake(sid, { reason: "next_queued" });
        }
      } catch {
        // ignore secondary failure
      }
    }
  }

  private async runBackgroundBatch(batch: ClaimedBatch, controller: AbortController): Promise<void> {
    const sid = batch.target.session_id;
    let env: ExecutionEnvironment | null = null;
    let beforeFinalRan = false;
    const isLeaseLost = (): boolean =>
      controller.signal.aborted && controller.signal.reason instanceof SessionLeaseLost;
    const runBeforeFinalOnce = async (): Promise<void> => {
      if (beforeFinalRan || !env?.onBeforeFinal) return;
      if (isLeaseLost()) {
        throw controller.signal.reason;
      }
      beforeFinalRan = true;
      await env.onBeforeFinal();
    };
    try {
      const actor = createTrustedActor(batch.tenantId, batch.principalId, sid);
      env = await this.runtime.factory.build(batch.descriptor, {
        target: batch.target,
        sendIndex: batch.sendIndex,
        ownerEpoch: batch.ownerEpoch,
        actor,
        runtime: this.runtime,
      });
      const result = await executeBackgroundSession(this.runtime, batch, env, controller.signal);
      await runBeforeFinalOnce();
      const finalBatch = await this.port.final(batch, {
        status: result.status,
        finalText: result.finalText,
        usage: result.usage ?? {},
        errorCode: result.errorCode ?? null,
        errorDetail: result.error ?? null,
        deliverToParent: true,
      });
      this.notifySettled(sid, batch.sendIndex);
      if (finalBatch.resultRef) {
        await this.runtime.wakeTransport.publishWake(finalBatch.resultRef.session_id, {
          reason: "background_result",
        });
      }
      if (finalBatch.executionState === "queued" && this.isStarted) {
        const cur = this.active.get(sid);
        if (cur && cur.ownerEpoch === batch.ownerEpoch) {
          this.active.delete(sid);
        }
        await this.runtime.wakeTransport.publishWake(sid, { reason: "next_queued" });
      }
    } catch (err) {
      if (err instanceof SessionLeaseLost || isLeaseLost()) return;
      let errMsg = err instanceof Error ? err.message : String(err);
      if (!beforeFinalRan && env?.onBeforeFinal) {
        try {
          await runBeforeFinalOnce();
        } catch (bfErr) {
          if (bfErr instanceof SessionLeaseLost) return;
          const bfMsg = bfErr instanceof Error ? bfErr.message : String(bfErr);
          errMsg = `${errMsg}; onBeforeFinal failed: ${bfMsg}`;
        }
      }
      this.lastError = errMsg;
      try {
        const fb = await this.port.final(batch, {
          status: "failed",
          finalText: "",
          errorCode: "background_worker_error",
          errorDetail: errMsg,
          deliverToParent: true,
        });
        this.notifySettled(sid, batch.sendIndex);
        if (fb.resultRef) {
          await this.runtime.wakeTransport.publishWake(fb.resultRef.session_id, {
            reason: "background_result",
          });
        }
        if (fb.executionState === "queued" && this.isStarted) {
          const cur = this.active.get(sid);
          if (cur && cur.ownerEpoch === batch.ownerEpoch) {
            this.active.delete(sid);
          }
          await this.runtime.wakeTransport.publishWake(sid, { reason: "next_queued" });
        }
      } catch {
        // ignore secondary failure
      }
    } finally {
      if (env?.aclose) {
        await env.aclose().catch(() => {});
      }
    }
  }

  private async runBatch(batch: ClaimedBatch, controller: AbortController): Promise<void> {
    const sid = batch.target.session_id;
    let env: ExecutionEnvironment | null = null;
    let beforeFinalRan = false;
    const isLeaseLost = (): boolean =>
      controller.signal.aborted && controller.signal.reason instanceof SessionLeaseLost;
    const runBeforeFinalOnce = async (): Promise<void> => {
      if (beforeFinalRan || !env?.onBeforeFinal) return;
      if (isLeaseLost()) {
        throw controller.signal.reason;
      }
      beforeFinalRan = true;
      await env.onBeforeFinal();
    };
    const toolEmitPromises: Promise<number>[] = [];
    const messagedTargets = new Set<string>();
    let unsubToolEvt = null as (() => void) | null;
    let turnClosed = false;
    const closeToolListener = (): void => {
      if (turnClosed) return;
      turnClosed = true;
      const cur = this.active.get(sid);
      if (cur && cur.ownerEpoch === batch.ownerEpoch) {
        cur.ensureToolListener = undefined;
      }
      unsubToolEvt?.();
      unsubToolEvt = null;
    };
    try {
      const actor = createTrustedActor(batch.tenantId, batch.principalId, sid);
      env = await this.runtime.factory.build(batch.descriptor, {
        target: batch.target,
        sendIndex: batch.sendIndex,
        ownerEpoch: batch.ownerEpoch,
        actor,
        runtime: this.runtime,
      });

      const bus = env.bus ?? new AgentEventBus();
      const getLiveDescriptor = (): RuntimeDescriptor => {
        const activeTurn = this.active.get(sid);
        return activeTurn && activeTurn.ownerEpoch === batch.ownerEpoch
          ? activeTurn.descriptor
          : batch.descriptor;
      };
      const extractSourceIdentity = (desc: RuntimeDescriptor) => {
        const cfg = (desc.config ?? {}) as Record<string, unknown>;
        const rawChildSpec =
          cfg.child_spec && typeof cfg.child_spec === "object" && !Array.isArray(cfg.child_spec)
            ? (cfg.child_spec as Record<string, unknown>)
            : null;
        const rawName = rawChildSpec?.name ?? cfg.name;
        const sourceName = typeof rawName === "string" && rawName.trim() ? rawName.trim() : null;
        // Design 290 P0-3: never fall back to descriptor.definition_ref when no specialist definition is set.
        const rawDef = cfg.specialist_definition ?? rawChildSpec?.definition ?? cfg.definition;
        const sourceDefinition = typeof rawDef === "string" && rawDef.trim() ? rawDef.trim() : null;
        const sourceDefinitionAliases = Array.isArray(cfg.specialist_definition_aliases)
          ? cfg.specialist_definition_aliases
              .filter((a): a is string => typeof a === "string" && a.trim().length > 0)
              .map((a) => a.trim())
          : [];
        return { sourceName, sourceDefinition, sourceDefinitionAliases };
      };
      const toolCountsBySub = new Map<string, number>();

      const ensureToolListener = (): void => {
        if (turnClosed || unsubToolEvt !== null) return;
        const liveDesc = getLiveDescriptor();
        const liveSubs = liveDesc.config?.event_subscriptions;
        const liveIdentity = extractSourceIdentity(liveDesc);
        if (
          !hasMatchingToolSubscriptions(liveSubs, batch.depth, {
            currentSid: sid,
            sourceDefinition: liveIdentity.sourceDefinition,
            sourceDefinitionAliases: liveIdentity.sourceDefinitionAliases,
            sourceName: liveIdentity.sourceName,
          })
        ) {
          return;
        }
        unsubToolEvt = bus.subscribe((ev) => {
          if (turnClosed) return;
          if (ev.type !== AgentEventType.TOOL_CALL_COMPLETED) return;
          if (ev.sessionId !== sid) return;
          const curDesc = getLiveDescriptor();
          const curSubs = curDesc.config?.event_subscriptions;
          if (!curSubs) return;
          const curId = extractSourceIdentity(curDesc);
          const failed = Boolean(ev.data.failed);
          const evType: SubscriptionEventType = failed ? "tool_failed" : "tool_completed";
          const toolName = String(ev.data.name ?? "");
          const nowMs = Date.now();
          const matched = aggregateMatchingRules(curSubs, {
            sourceDepth: batch.depth,
            sourceParentSid: batch.parentSessionId,
            eventType: evType,
            sourceSid: sid,
            sourceDefinition: curId.sourceDefinition,
            sourceDefinitionAliases: curId.sourceDefinitionAliases,
            sourceName: curId.sourceName,
            toolName,
            nowMs,
          });
          if (matched.size === 0) return;

          const normalSubs = new Set<string>();
          const truncatedSubs = new Set<string>();
          for (const subSid of matched.keys()) {
            const nextCount = (toolCountsBySub.get(subSid) ?? 0) + 1;
            toolCountsBySub.set(subSid, nextCount);
            if (nextCount <= MAX_TOOL_EVENTS_PER_SEND) {
              normalSubs.add(subSid);
            } else if (nextCount === MAX_TOOL_EVENTS_PER_SEND + 1) {
              truncatedSubs.add(subSid);
            }
          }
          if (normalSubs.size === 0 && truncatedSubs.size === 0) return;

          const rawOut = String(ev.data.output ?? "");
          const buckets: Array<[Set<string>, string]> = [
            [normalSubs, rawOut],
            [
              truncatedSubs,
              `[truncated: reached ${MAX_TOOL_EVENTS_PER_SEND} tool events this send] ${rawOut}`.slice(
                0,
                200,
              ),
            ],
          ];
          for (const [bucketSubs, preview] of buckets) {
            if (bucketSubs.size === 0) continue;
            const p = this.emitSubtreeEvent({
              tenantId: batch.tenantId,
              principalId: batch.principalId,
              sourceSid: sid,
              sourceParentSid: batch.parentSessionId,
              sourceDepth: batch.depth,
              sourceName: curId.sourceName,
              sourceDefinition: curId.sourceDefinition,
              sourceDefinitionAliases: curId.sourceDefinitionAliases,
              subscriptions: curSubs,
              eventType: evType,
              sendIndex: batch.sendIndex,
              toolName,
              toolCallId: String(ev.data.toolCallId ?? ""),
              outputPreview: preview,
              onlySubscribers: bucketSubs,
              nowMs,
            }).catch(() => 0);
            toolEmitPromises.push(p);
          }
        });
      };

      const activeTurn = this.active.get(sid);
      if (activeTurn && activeTurn.ownerEpoch === batch.ownerEpoch) {
        activeTurn.ensureToolListener = ensureToolListener;
      }
      ensureToolListener();

      const dcfg = (batch.descriptor.config ?? {}) as Record<string, unknown>;
      const execRole: ToolExecutionRole = dcfg.workflow_node
        ? "workflow_node"
        : batch.parentSessionId !== null
          ? "subagent"
          : "main";

      // Compose descriptor-level system prompt + prefix overrides for ALL agent sessions (not just workflow_node),
      // unless the host RuntimeFactory explicitly marked `env.config.systemPromptResolved = true` after rendering them.
      const rawSysPrompt = typeof dcfg.system_prompt === "string" ? dcfg.system_prompt : undefined;
      const rawSysPrefix =
        typeof dcfg.system_prompt_prefix === "string" && dcfg.system_prompt_prefix.trim()
          ? dcfg.system_prompt_prefix.trim()
          : undefined;
      let effectiveSystemPrompt = env.config?.systemPrompt ?? undefined;
      if (!env.config?.systemPromptResolved) {
        if (rawSysPrompt !== undefined) {
          effectiveSystemPrompt = rawSysPrefix ? `${rawSysPrefix}\n\n${rawSysPrompt}` : rawSysPrompt;
        } else if (rawSysPrefix) {
          effectiveSystemPrompt = effectiveSystemPrompt
            ? `${rawSysPrefix}\n\n${effectiveSystemPrompt}`
            : rawSysPrefix;
        }
      }

      const rawOutputSchema =
        dcfg.output_schema && typeof dcfg.output_schema === "object" && !Array.isArray(dcfg.output_schema)
          ? (dcfg.output_schema as Record<string, unknown>)
          : dcfg.child_spec &&
              typeof dcfg.child_spec === "object" &&
              !Array.isArray(dcfg.child_spec) &&
              (dcfg.child_spec as Record<string, unknown>).output_schema &&
              typeof (dcfg.child_spec as Record<string, unknown>).output_schema === "object" &&
              !Array.isArray((dcfg.child_spec as Record<string, unknown>).output_schema)
            ? ((dcfg.child_spec as Record<string, unknown>).output_schema as Record<string, unknown>)
            : null;
      const effectiveResponseFormat =
        dcfg.response_format &&
        typeof dcfg.response_format === "object" &&
        !Array.isArray(dcfg.response_format)
          ? (dcfg.response_format as Record<string, unknown>)
          : rawOutputSchema !== null
            ? outputResponseFormat(rawOutputSchema)
            : undefined;

      const mergedConfig: AgentLoopConfig = {
        ...env.config,
        role: execRole,
        ...(effectiveSystemPrompt !== undefined ? { systemPrompt: effectiveSystemPrompt } : {}),
        ...(typeof dcfg.model === "string" && dcfg.model.trim() ? { model: dcfg.model.trim() } : {}),
        ...(typeof dcfg.max_rounds === "number" && Number.isInteger(dcfg.max_rounds) && dcfg.max_rounds > 0
          ? { maxRounds: dcfg.max_rounds }
          : {}),
        ...(typeof dcfg.max_tokens === "number" && Number.isInteger(dcfg.max_tokens) && dcfg.max_tokens > 0
          ? { maxTokens: dcfg.max_tokens }
          : {}),
        ...(typeof dcfg.temperature === "number" && Number.isFinite(dcfg.temperature)
          ? { temperature: dcfg.temperature }
          : {}),
        ...(typeof dcfg.reason === "boolean" ? { reason: dcfg.reason } : {}),
        ...(normalizeReasoningEffort(dcfg.reasoning_effort) !== null
          ? { reasoningEffort: normalizeReasoningEffort(dcfg.reasoning_effort) }
          : {}),
        ...(effectiveResponseFormat !== undefined ? { responseFormat: effectiveResponseFormat } : {}),
      };

      // Enforce execution-role allowedRoles, descriptor-level tool grant/exclude clamping, and immutable agent depth cap.
      const rawToolsGrant = dcfg.tools;
      const rawExcludedTools = dcfg.excluded_tools;
      let effectiveRegistry = env.toolRegistry ? env.toolRegistry.filterByRole(execRole) : null;
      if (effectiveRegistry && Array.isArray(rawToolsGrant)) {
        effectiveRegistry = effectiveRegistry.subset(
          rawToolsGrant.filter((t): t is string => typeof t === "string"),
        );
      }
      if (effectiveRegistry && Array.isArray(rawExcludedTools) && rawExcludedTools.length > 0) {
        for (const rawEx of rawExcludedTools) {
          if (typeof rawEx === "string" && rawEx.trim()) {
            effectiveRegistry.unregister(rawEx.trim());
          }
        }
      }
      const agentDepth = typeof dcfg.agent_depth === "number" ? dcfg.agent_depth : batch.depth;
      const maxAgentDepth = typeof dcfg.max_agent_depth === "number" ? dcfg.max_agent_depth : 1;
      if (effectiveRegistry && (execRole === "workflow_node" || agentDepth >= maxAgentDepth)) {
        for (const def of effectiveRegistry.definitions()) {
          if (def.workflowCapability) {
            effectiveRegistry.unregister(def.name);
          }
        }
      }
      if (effectiveRegistry && agentDepth >= maxAgentDepth) {
        for (const def of effectiveRegistry.definitions()) {
          const cap = def.subagentCapability;
          if (cap === "spawn" || cap === "manage" || (!cap && def.name === "spawn_agent")) {
            effectiveRegistry.unregister(def.name);
          } else if (cap === "cli") {
            const existing = effectiveRegistry.get(def.name);
            if (existing) {
              // Swap to distinct immutable LEAF_AGENT_CTL_DEFINITION (never mutate frozen definition).
              if (def.name !== LEAF_AGENT_CTL_DEFINITION.name) {
                effectiveRegistry.unregister(def.name);
              }
              effectiveRegistry.register(
                LEAF_AGENT_CTL_DEFINITION,
                wrapLeafAgentCliHandler(existing.handler),
                { overwrite: true },
              );
            }
          }
        }
      }

      const pipeline = new AgentPipeline({
        llm: env.llm,
        config: mergedConfig,
        toolRegistry: effectiveRegistry,
        hooks: env.hooks,
        bus,
        runtime: this.runtime,
        descriptor: batch.descriptor,
        runtimeEnv: env.runtimeEnv ?? null,
      });

      const result = await pipeline.runTurn(batch, this.port, {
        signal: controller.signal,
        deliverToParent: true,
        messagedTargets,
        onBeforeFinal: runBeforeFinalOnce,
      });

      // Close tool listener BEFORE awaiting promises, removing active entry, or waking next queued turn (D290-P1-5).
      closeToolListener();

      if (toolEmitPromises.length > 0) {
        await Promise.allSettled(toolEmitPromises);
      }

      this.notifySettled(sid, batch.sendIndex);

      // Wake parent if child result was atomically delivered (MUST happen before optional subtree events!)
      if (result.finalBatch?.resultRef) {
        await this.runtime.wakeTransport.publishWake(result.finalBatch.resultRef.session_id, {
          reason: "child_result",
        });
      }

      // Capture live identity BEFORE deleting active entry (prevents cross-epoch read after next_queued wake).
      const liveDescSnapshot = getLiveDescriptor();

      // Immediately schedule next queued turn if more work arrived during execution
      if (result.finalBatch?.executionState === "queued" && this.isStarted) {
        // Delete active entry before re-claiming so tryClaimSession can take it
        const cur = this.active.get(sid);
        if (cur && cur.ownerEpoch === batch.ownerEpoch) {
          this.active.delete(sid);
        }
        await this.runtime.wakeTransport.publishWake(sid, { reason: "next_queued" });
      }

      // Emit Design 290 terminal or waiting subtree event using authoritative subscriptions & effectiveStatus from final()
      const finalSubs =
        result.finalBatch?.eventSubscriptions !== undefined
          ? result.finalBatch.eventSubscriptions
          : liveDescSnapshot.config?.event_subscriptions;
      if (finalSubs && Array.isArray(finalSubs) && finalSubs.length > 0) {
        const curId = extractSourceIdentity(liveDescSnapshot);
        const effStatus = result.finalBatch?.effectiveStatus ?? result.status;
        const evType: SubscriptionEventType = result.finalBatch?.awaitingContinuation
          ? "waiting"
          : effStatus === "completed"
            ? "completed"
            : effStatus === "cancelled"
              ? "cancelled"
              : "failed";
        await this.emitSubtreeEvent({
          tenantId: batch.tenantId,
          principalId: batch.principalId,
          sourceSid: sid,
          sourceParentSid: batch.parentSessionId,
          sourceDepth: batch.depth,
          sourceName: curId.sourceName,
          sourceDefinition: curId.sourceDefinition,
          sourceDefinitionAliases: curId.sourceDefinitionAliases,
          subscriptions: finalSubs,
          eventType: evType,
          sendIndex: batch.sendIndex,
          rounds: result.rounds,
          summary: evType === "completed" ? result.finalText : null,
          errorCode: evType === "cancelled" ? "cancelled" : result.errorCode,
          error: evType === "failed" ? result.error : null,
          cancelReason: evType === "cancelled" ? (result.error ?? "cancelled") : null,
          waitingReason: evType === "waiting" ? (result.passReason ?? "awaiting async waits") : null,
          messagedTargets,
        }).catch(() => 0);
      }
    } catch (err) {
      closeToolListener();
      if (err instanceof SessionLeaseLost || isLeaseLost()) {
        return;
      }
      let errMsg = err instanceof Error ? err.message : String(err);
      if (!beforeFinalRan && env?.onBeforeFinal) {
        try {
          await runBeforeFinalOnce();
        } catch (bfErr) {
          if (bfErr instanceof SessionLeaseLost) {
            return;
          }
          const bfMsg = bfErr instanceof Error ? bfErr.message : String(bfErr);
          errMsg = `${errMsg}; onBeforeFinal failed: ${bfMsg}`;
        }
      }
      this.lastError = errMsg;
      try {
        const fb = await this.port.final(batch, {
          status: "failed",
          finalText: "",
          errorCode: "worker_error",
          errorDetail: errMsg,
          deliverToParent: true,
        });
        this.notifySettled(sid, batch.sendIndex);
        if (fb.resultRef) {
          await this.runtime.wakeTransport.publishWake(fb.resultRef.session_id, {
            reason: "child_result",
          });
        }
        const curTurnBeforeDel = this.active.get(sid);
        const failLiveDesc =
          curTurnBeforeDel && curTurnBeforeDel.ownerEpoch === batch.ownerEpoch
            ? curTurnBeforeDel.descriptor
            : batch.descriptor;
        if (fb.executionState === "queued" && this.isStarted) {
          if (curTurnBeforeDel && curTurnBeforeDel.ownerEpoch === batch.ownerEpoch) {
            this.active.delete(sid);
          }
          await this.runtime.wakeTransport.publishWake(sid, { reason: "next_queued" });
        }
        const failSubs =
          fb.eventSubscriptions !== undefined
            ? fb.eventSubscriptions
            : failLiveDesc.config?.event_subscriptions;
        if (failSubs && Array.isArray(failSubs) && failSubs.length > 0) {
          const batchCfg = (failLiveDesc.config ?? {}) as Record<string, unknown>;
          const rawChildSpec =
            batchCfg.child_spec &&
            typeof batchCfg.child_spec === "object" &&
            !Array.isArray(batchCfg.child_spec)
              ? (batchCfg.child_spec as Record<string, unknown>)
              : null;
          const rawName = rawChildSpec?.name ?? batchCfg.name;
          const rawDef = batchCfg.specialist_definition ?? rawChildSpec?.definition ?? batchCfg.definition;
          const aliases = Array.isArray(batchCfg.specialist_definition_aliases)
            ? batchCfg.specialist_definition_aliases
                .filter((a): a is string => typeof a === "string" && a.trim().length > 0)
                .map((a) => a.trim())
            : [];
          const failEvType: SubscriptionEventType =
            fb.effectiveStatus === "cancelled" ? "cancelled" : "failed";
          await this.emitSubtreeEvent({
            tenantId: batch.tenantId,
            principalId: batch.principalId,
            sourceSid: sid,
            sourceParentSid: batch.parentSessionId,
            sourceDepth: batch.depth,
            sourceName: typeof rawName === "string" && rawName.trim() ? rawName.trim() : null,
            sourceDefinition: typeof rawDef === "string" && rawDef.trim() ? rawDef.trim() : null,
            sourceDefinitionAliases: aliases,
            subscriptions: failSubs,
            eventType: failEvType,
            sendIndex: batch.sendIndex,
            errorCode: failEvType === "cancelled" ? "cancelled" : "worker_error",
            error: failEvType === "failed" ? errMsg : null,
            cancelReason: failEvType === "cancelled" ? "cancelled" : null,
            messagedTargets,
          }).catch(() => {});
        }
      } catch {
        // Lease may already be lost; ignore secondary failure
      }
    } finally {
      closeToolListener();
      if (toolEmitPromises.length > 0) {
        await Promise.allSettled(toolEmitPromises);
      }
      if (env?.aclose) {
        await env.aclose().catch(() => {});
      }
    }
  }

  /**
   * Deliver a Design 277 subtree event to all matching ancestor subscribers with deterministic
   * `sub_evt:` inbox IDs and immediate / coalesced / passive wake scheduling.
   */
  async emitSubtreeEvent(params: {
    tenantId: string;
    principalId: string;
    sourceSid: string;
    sourceParentSid: string | null;
    sourceDepth: number;
    sourceName?: string | null;
    sourceDefinition?: string | null;
    sourceDefinitionAliases?: readonly string[] | null;
    subscriptions: unknown;
    eventType: SubscriptionEventType;
    sendIndex?: number | null;
    rounds?: number | null;
    summary?: string | null;
    errorCode?: string | null;
    error?: string | null;
    cancelReason?: string | null;
    waitingReason?: string | null;
    taskPreview?: string | null;
    toolName?: string | null;
    toolCallId?: string | null;
    outputPreview?: string | null;
    onlySubscribers?: ReadonlySet<string>;
    messagedTargets?: ReadonlySet<string> | null;
    nowMs?: number;
  }): Promise<number> {
    if (!params.subscriptions) return 0;
    const effNowMs = params.nowMs ?? Date.now();
    const aggregated = aggregateMatchingRules(params.subscriptions, {
      sourceDepth: params.sourceDepth,
      sourceParentSid: params.sourceParentSid,
      eventType: params.eventType,
      sourceSid: params.sourceSid,
      sourceDefinition: params.sourceDefinition ?? null,
      sourceDefinitionAliases: params.sourceDefinitionAliases ?? null,
      sourceName: params.sourceName ?? null,
      toolName: params.toolName,
      messagedTargets: params.messagedTargets ?? null,
      nowMs: effNowMs,
    });
    if (aggregated.size === 0) return 0;

    const storeId = this.runtime.store.storeId;
    const hostActor = createTrustedActor(params.tenantId, params.principalId, null);
    let delivered = 0;

    for (const [subSid, agg] of aggregated.entries()) {
      if (subSid === params.sourceSid) continue;
      if (params.onlySubscribers && !params.onlySubscribers.has(subSid)) continue;
      try {
        const subTarget = createTargetRef(storeId, subSid);
        const relDepth = Math.max(1, params.sourceDepth - agg.originDepth);
        const envelope = formatSubtreeEventEnvelope({
          eventType: params.eventType,
          sourceSessionId: params.sourceSid,
          sourceDepth: params.sourceDepth,
          relDepth,
          sourceParentSessionId: params.sourceParentSid,
          sourceName: params.sourceName,
          sourceDefinition: params.sourceDefinition,
          sendIndex: params.sendIndex,
          rounds: params.rounds,
          summary: params.summary,
          errorCode: params.errorCode,
          error: params.error,
          cancelReason: params.cancelReason,
          waitingReason: params.waitingReason,
          taskPreview: params.taskPreview,
          toolName: params.toolName,
          toolCallId: params.toolCallId,
          outputPreview: params.outputPreview,
          timestampMs: effNowMs,
        });
        const msgId = subtreeEventMessageId({
          storeId,
          subscriberSid: subSid,
          sourceSid: params.sourceSid,
          eventType: params.eventType,
          sendIndex: params.sendIndex ?? null,
          toolCallId: params.toolCallId ?? null,
        });

        const wakeNow = agg.wakeMode === "immediate";
        const meta: Record<string, unknown> = {
          sub_evt: {
            event_type: params.eventType,
            source_session_id: params.sourceSid,
            source_send_index: params.eventType === "spawned" ? null : (params.sendIndex ?? null),
            tool_call_id:
              (params.eventType === "tool_completed" || params.eventType === "tool_failed") &&
              params.toolCallId
                ? params.toolCallId
                : null,
            planned_delay_s: agg.wakeMode === "coalesced" ? agg.coalesceSeconds : 0,
            sub_ids: agg.subIds,
          },
        };
        if (agg.wakeMode === "coalesced") {
          meta.coalesce_due_ms = effNowMs + agg.coalesceSeconds * 1000;
        }

        const rcpt = await this.port.accept(subTarget, envelope, {
          messageId: msgId,
          actor: hostActor,
          kind: "system_notice",
          priority: agg.wakeMode === "passive" ? "normal" : agg.delivery === "steer" ? "urgent" : "normal",
          wake: wakeNow,
          public: false,
          meta,
        });
        if (!rcpt.newly_accepted) continue;
        delivered += 1;

        if (wakeNow) {
          await this.runtime.wakeTransport.publishWake(subSid, {
            reason: agg.delivery === "steer" ? "urgent" : "subtree_event",
          });
        } else if (agg.wakeMode === "coalesced") {
          this.scheduleCoalescedPromote(subSid, agg.coalesceSeconds, effNowMs);
        }
      } catch (err) {
        if (
          err instanceof CapacityError ||
          (err instanceof RuntimeRequestError &&
            (err.code === "not_found" ||
              err.code === "session_closed" ||
              err.code === "session_suspended" ||
              err.code === "forbidden"))
        ) {
          continue;
        }
        throw err;
      }
    }
    return delivered;
  }

  private scheduleCoalescedPromote(subscriberSid: string, delaySeconds: number, nowMs?: number): void {
    if (this.stopping) return;
    const baseMs = nowMs ?? Date.now();
    const delayMs = Math.max(0, Math.trunc(delaySeconds * 1000));
    const dueMs = baseMs + delayMs;
    const existing = this.coalesceTimers.get(subscriberSid);
    if (existing !== undefined) {
      if (existing.dueMs <= dueMs) return;
      clearTimeout(existing.timer);
      this.coalesceTimers.delete(subscriberSid);
    }
    const waitMs = Math.max(0, dueMs - Date.now());
    const timer = setTimeout(() => {
      const cur = this.coalesceTimers.get(subscriberSid);
      if (cur && cur.timer === timer) {
        this.coalesceTimers.delete(subscriberSid);
      }
      this.trackBgTask(this.promoteCoalesced(subscriberSid));
    }, waitMs);
    timer.unref?.();
    this.coalesceTimers.set(subscriberSid, { timer, dueMs });
  }

  private async promoteCoalesced(subscriberSid: string): Promise<void> {
    if (this.stopping) return;
    try {
      const target = createTargetRef(this.runtime.store.storeId, subscriberSid);
      const res = await this.port.promotePendingWake(target);
      if (res.shouldWake) {
        await this.runtime.wakeTransport.publishWake(subscriberSid, {
          reason: "subtree_event_coalesced",
        });
      }
    } catch {
      // Startup recovery self-heals any stranded coalesced rows.
    }
  }

  async shutdown(options: { timeoutS?: number; cancelRunning?: boolean } = {}): Promise<ShutdownResult> {
    if (this.shutdownResult) return this.shutdownResult;
    this.stopping = true;
    this.started = false;

    if (this.periodicTimer !== null) {
      clearInterval(this.periodicTimer);
      this.periodicTimer = null;
    }
    if (this.leaseTimer !== null) {
      clearInterval(this.leaseTimer);
      this.leaseTimer = null;
    }
    for (const entry of this.coalesceTimers.values()) {
      clearTimeout(entry.timer);
    }
    this.coalesceTimers.clear();
    this.pendingRewakes.clear();
    this.unsubWake?.();
    this.unsubWake = null;
    this.unsubCancel?.();
    this.unsubCancel = null;

    if (options.cancelRunning) {
      for (const turn of this.active.values()) {
        if (!turn.controller.signal.aborted) {
          turn.controller.abort("worker_shutdown");
        }
      }
    }

    const timeoutMs = Math.max(10, Math.trunc((options.timeoutS ?? 30) * 1000));
    const deadline = Date.now() + timeoutMs;
    while (this.tasks.size > 0 || this.bgTasks.size > 0) {
      const remainingMs = deadline - Date.now();
      if (remainingMs <= 0) break;
      const snapshot = [...this.tasks, ...this.bgTasks];
      let drainTimer: NodeJS.Timeout | undefined;
      try {
        await Promise.race([
          Promise.allSettled(snapshot),
          new Promise<void>((resolve) => {
            drainTimer = setTimeout(resolve, remainingMs);
            drainTimer.unref?.();
          }),
        ]);
      } finally {
        if (drainTimer !== undefined) clearTimeout(drainTimer);
      }
    }

    const releasedLeases = await this.port.gracefulRelease({
      nodeId: this.runtime.nodeId,
      bootId: this.runtime.bootId,
    });

    const remainingTasks = this.tasks.size + this.bgTasks.size;
    this.shutdownResult = {
      drained: remainingTasks === 0,
      releasedLeases,
      remainingTasks,
    };
    return this.shutdownResult;
  }
}
