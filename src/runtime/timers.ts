import { createTargetRef, createTrustedActor } from "../canonical/identifiers.js";
import { type AgentEventBus, AgentEventType } from "../core/events.js";
import { type AgentHooks, HookDirective, HookPoint, type TimerFireCtx } from "../core/hooks.js";
import type { SessionStore, TimerRow, TimerStatus } from "../store/session_store.js";
import type { RuntimeClient } from "./client.js";

export const DEFAULT_SCAN_INTERVAL_S = 2.0;
export const DEFAULT_PRUNE_INTERVAL_S = 300.0;
export const DEFAULT_PRUNE_OLDER_THAN_MS = 86_400_000;

export interface TimerCreateContext {
  readonly sessionId: string;
  readonly sendIndex?: number | null;
  readonly operationId?: string | null;
  readonly ownerEpoch?: number | null;
}

export interface TimerCreateRequest {
  readonly delayS?: number | null;
  readonly dueAtMs?: number | null;
  readonly note: string;
  readonly intervalS?: number | null;
  readonly afterDelivery?: boolean;
  readonly maxPerSession?: number;
}

export interface TimerBackend {
  readonly name: string;
  create(ctx: TimerCreateContext, req: TimerCreateRequest): Promise<TimerRow>;
  list(ctx: TimerCreateContext, options?: { statuses?: readonly TimerStatus[] }): Promise<TimerRow[]>;
  cancel(ctx: TimerCreateContext, timerId: number): Promise<boolean>;
}

export class StoreTimerBackend implements TimerBackend {
  readonly name = "store";
  private readonly store: SessionStore;

  constructor(store: SessionStore) {
    this.store = store;
  }

  async create(ctx: TimerCreateContext, req: TimerCreateRequest): Promise<TimerRow> {
    const hasDelay = req.delayS !== undefined && req.delayS !== null;
    const hasDueAt = req.dueAtMs !== undefined && req.dueAtMs !== null;
    if (hasDelay === hasDueAt) {
      throw new Error("exactly one of delayS or dueAtMs must be provided");
    }
    if (hasDelay && (!Number.isFinite(req.delayS!) || req.delayS! < 0)) {
      throw new Error("delayS must be a non-negative number");
    }
    if (hasDueAt && (!Number.isFinite(req.dueAtMs!) || req.dueAtMs! <= 0)) {
      throw new Error("dueAtMs must be a positive timestamp");
    }
    const note = String(req.note ?? "").trim();
    if (!note) {
      throw new Error("note is required");
    }
    if (
      req.intervalS !== undefined &&
      req.intervalS !== null &&
      (!Number.isFinite(req.intervalS) || req.intervalS < 1)
    ) {
      throw new Error("intervalS must be >= 1");
    }
    const dueAtMs = hasDueAt ? Math.trunc(req.dueAtMs!) : Date.now() + Math.trunc(req.delayS! * 1000);
    return this.store.createTimer(ctx.sessionId, dueAtMs, {
      note,
      intervalS: req.intervalS ?? null,
      maxPerSession: req.maxPerSession ?? 10,
      afterDelivery: req.afterDelivery === true,
      operationId: ctx.operationId ?? null,
      sendIndex: ctx.sendIndex ?? null,
      ownerEpoch: ctx.ownerEpoch ?? null,
    });
  }

  async list(
    ctx: TimerCreateContext,
    options: { statuses?: readonly TimerStatus[] } = {},
  ): Promise<TimerRow[]> {
    return this.store.listTimers(ctx.sessionId, { statuses: options.statuses ?? null });
  }

  async cancel(ctx: TimerCreateContext, timerId: number): Promise<boolean> {
    return this.store.cancelTimer(ctx.sessionId, timerId, { ownerEpoch: ctx.ownerEpoch ?? null });
  }
}

export interface TimerDriverStatus {
  readonly backend: string;
  readonly ready: boolean;
  readonly pending: number;
  readonly oldestDueMs: number | null;
  readonly lastScanMs: number | null;
  readonly lastError: string | null;
}

export function formatTimerMessage(timer: Pick<TimerRow, "timer_id" | "note">): string {
  return (
    `<timer id=${timer.timer_id}>\nYour scheduled wake-up has fired. ` +
    `Your note to yourself was:\n${timer.note}\n</timer>`
  );
}

export interface TimerRunnerOptions {
  store: SessionStore;
  client: RuntimeClient;
  hooks?: AgentHooks | null;
  eventBus?: AgentEventBus | null;
  scanIntervalS?: number;
  batchSize?: number;
  acceptanceTimeoutS?: number;
  pruneIntervalS?: number;
  pruneOlderThanMs?: number;
}

export class TimerRunner {
  readonly store: SessionStore;
  readonly client: RuntimeClient;
  readonly hooks: AgentHooks | null;
  readonly eventBus: AgentEventBus | null;
  readonly scanIntervalS: number;
  readonly batchSize: number;
  readonly acceptanceTimeoutS: number;
  readonly pruneIntervalS: number;
  readonly pruneOlderThanMs: number;

  private timer: NodeJS.Timeout | null = null;
  private scanning = false;
  private stopped = true;
  private inFlightScan: Promise<void> | null = null;
  private lastRecoveryMonoMs: number | null = null;
  private lastPruneMonoMs: number | null = null;
  private currentStatus: TimerDriverStatus = {
    backend: "store",
    ready: false,
    pending: 0,
    oldestDueMs: null,
    lastScanMs: null,
    lastError: null,
  };

  constructor(options: TimerRunnerOptions) {
    const scanIntervalS = options.scanIntervalS ?? DEFAULT_SCAN_INTERVAL_S;
    const batchSize = options.batchSize ?? 50;
    const acceptanceTimeoutS = options.acceptanceTimeoutS ?? 10;
    const pruneIntervalS = options.pruneIntervalS ?? DEFAULT_PRUNE_INTERVAL_S;
    const pruneOlderThanMs = options.pruneOlderThanMs ?? DEFAULT_PRUNE_OLDER_THAN_MS;
    if (
      scanIntervalS <= 0 ||
      batchSize < 1 ||
      batchSize > 1000 ||
      acceptanceTimeoutS <= 0 ||
      pruneIntervalS <= 0 ||
      pruneOlderThanMs < 0
    ) {
      throw new Error("invalid timer driver limits");
    }
    this.store = options.store;
    this.client = options.client;
    this.hooks = options.hooks ?? null;
    this.eventBus = options.eventBus ?? null;
    this.scanIntervalS = scanIntervalS;
    this.batchSize = batchSize;
    this.acceptanceTimeoutS = acceptanceTimeoutS;
    this.pruneIntervalS = pruneIntervalS;
    this.pruneOlderThanMs = Math.trunc(pruneOlderThanMs);
  }

  status(): TimerDriverStatus {
    return this.currentStatus;
  }

  async start(): Promise<void> {
    if (!this.stopped) return;
    this.stopped = false;
    this.currentStatus = { ...this.currentStatus, ready: true, lastError: null };
    const intervalMs = Math.max(20, Math.trunc(this.scanIntervalS * 1000));
    this.timer = setInterval(() => {
      if (this.scanning || this.stopped) return;
      void this.runTick();
    }, intervalMs);
    this.timer.unref?.();
  }

  async stop(): Promise<void> {
    this.stopped = true;
    if (this.timer) {
      clearInterval(this.timer);
      this.timer = null;
    }
    if (this.inFlightScan) {
      await this.inFlightScan.catch(() => {});
    }
    this.currentStatus = { ...this.currentStatus, ready: false };
  }

  private async runTick(): Promise<void> {
    this.scanning = true;
    const p = (async () => {
      try {
        await this.scanOnce();
      } catch (err) {
        this.currentStatus = {
          ...this.currentStatus,
          ready: false,
          lastError: (err instanceof Error ? err.message : String(err)).slice(0, 500),
        };
      } finally {
        this.scanning = false;
        this.inFlightScan = null;
      }
    })();
    this.inFlightScan = p;
    await p;
  }

  async scanOnce(): Promise<number> {
    const nowMono = performance.now();
    if (this.lastRecoveryMonoMs === null || nowMono - this.lastRecoveryMonoMs >= 120_000) {
      await this.store.recoverStaleFiringTimers({
        olderThanMs: Math.max(120_000, Math.trunc(this.acceptanceTimeoutS * 2000)),
        limit: this.batchSize,
      });
      this.lastRecoveryMonoMs = nowMono;
    }
    if (this.lastPruneMonoMs === null || nowMono - this.lastPruneMonoMs >= this.pruneIntervalS * 1000) {
      await this.store.pruneTimers(null, {
        olderThanMs: this.pruneOlderThanMs,
        limit: this.batchSize,
      });
      this.lastPruneMonoMs = nowMono;
    }

    const due = await this.store.dueTimers({ limit: this.batchSize });
    this.currentStatus = {
      ...this.currentStatus,
      pending: due.length,
      oldestDueMs: due[0]?.due_at ?? null,
    };

    let count = 0;
    for (const timer of due) {
      const claimed = await this.store.transitionTimer(timer.session_id, timer.timer_id, {
        fromStatus: "armed",
        toStatus: "firing",
        expectedDueAt: timer.due_at,
        expectedFireCount: timer.fire_count,
      });
      if (!claimed) continue;

      const attempt = { sendStarted: false, released: false, timedOut: false };
      const releaseOnce = async (): Promise<void> => {
        if (attempt.released) return;
        attempt.released = true;
        await this.store.transitionTimer(timer.session_id, timer.timer_id, {
          fromStatus: "firing",
          toStatus: "armed",
        });
      };

      const timeoutMs = Math.max(10, Math.trunc(this.acceptanceTimeoutS * 1000));
      let timeoutHandle: NodeJS.Timeout | null = null;
      const timeoutPromise = new Promise<never>((_resolve, reject) => {
        timeoutHandle = setTimeout(() => {
          attempt.timedOut = true;
          reject(new Error("__TIMER_ACCEPTANCE_TIMEOUT__"));
        }, timeoutMs);
        timeoutHandle.unref?.();
      });

      const deliverPromise = this.deliver(timer, attempt);
      // Prevent unhandled rejections if deliver() rejects after timeoutPromise already won the race
      deliverPromise.catch(() => {});

      try {
        await Promise.race([deliverPromise, timeoutPromise]);
        count += 1;
      } catch (err) {
        if (!attempt.sendStarted) {
          const isTimeout = err instanceof Error && err.message === "__TIMER_ACCEPTANCE_TIMEOUT__";
          const errMsg = isTimeout
            ? "pre-send timeout"
            : err instanceof Error
              ? `${err.name}: ${err.message}`
              : String(err);
          const msg = `timer ${timer.session_id}/${timer.timer_id} pre-send error: ${errMsg}`;
          this.currentStatus = { ...this.currentStatus, lastError: msg.slice(0, 500) };
          await releaseOnce();
        } else {
          // Never automatically replay an uncertain accepted input. End this occurrence
          // (allowing a recurring timer's next occurrence to proceed).
          const errMsg = err instanceof Error ? `${err.name}: ${err.message}` : String(err);
          const msg = `timer ${timer.session_id}/${timer.timer_id} unknown: ${errMsg}`;
          this.currentStatus = { ...this.currentStatus, lastError: msg.slice(0, 500) };
          await this.store.finishFiringTimer(timer.session_id, timer.timer_id, { unknown: true });
          this.emit(timer, "unknown");
        }
      } finally {
        if (timeoutHandle) clearTimeout(timeoutHandle);
      }
    }

    this.currentStatus = {
      ...this.currentStatus,
      ready: true,
      lastScanMs: Date.now(),
    };
    return count;
  }

  private async deliver(
    timer: TimerRow,
    attempt: { sendStarted: boolean; released: boolean; timedOut: boolean },
  ): Promise<void> {
    if (attempt.timedOut) return;
    const session = await this.store.getSession(timer.session_id);
    if (attempt.timedOut) return;
    if (!session) {
      await this.store.transitionTimer(timer.session_id, timer.timer_id, {
        fromStatus: "firing",
        toStatus: "cancelled",
      });
      this.emit(timer, "cancelled");
      return;
    }

    let descCfg: Record<string, unknown> = {};
    try {
      const parsed = JSON.parse(String(session.descriptor_json)) as Record<string, unknown>;
      if (parsed.config && typeof parsed.config === "object" && !Array.isArray(parsed.config)) {
        descCfg = parsed.config as Record<string, unknown>;
      }
    } catch {
      descCfg = {};
    }

    if (String(session.lifecycle) === "suspended") {
      if (attempt.timedOut) return;
      await this.store.transitionTimer(timer.session_id, timer.timer_id, {
        fromStatus: "firing",
        toStatus: "armed",
        dueAt: Date.now() + 1000,
      });
      this.emit(timer, "postponed");
      return;
    }

    if (
      String(session.session_kind) !== "agent" ||
      String(session.lifecycle) !== "open" ||
      "workflow_node" in descCfg
    ) {
      if (attempt.timedOut) return;
      await this.store.transitionTimer(timer.session_id, timer.timer_id, {
        fromStatus: "firing",
        toStatus: "cancelled",
      });
      this.emit(timer, "forbidden");
      return;
    }

    // First-principles guard for `after_delivery: true`: never fire while the armed turn
    // is still running or suspended in `waiting_continuation` before delivering its result!
    if (timer.after_delivery) {
      let stillPendingDelivery = false;
      if (timer.armed_send_index != null) {
        const armedSi = Math.trunc(timer.armed_send_index);
        const curSi = Number(session.send_index ?? 0);
        stillPendingDelivery = String(session.execution_state) === "running" && curSi <= armedSi;
        if (!stillPendingDelivery) {
          const wrow = await this.store.db.fetchone(
            `SELECT id FROM ${this.store.t.follow_up_queue} ` +
              "WHERE session_id=? AND status='waiting_continuation' AND terminal_status IS NULL " +
              "AND delivered_send_index<=? LIMIT 1",
            [timer.session_id, armedSi],
          );
          if (wrow) stillPendingDelivery = true;
        }
      } else {
        stillPendingDelivery = String(session.execution_state) === "running";
        if (!stillPendingDelivery) {
          const wrow = await this.store.db.fetchone(
            `SELECT id FROM ${this.store.t.follow_up_queue} ` +
              "WHERE session_id=? AND status='waiting_continuation' AND terminal_status IS NULL LIMIT 1",
            [timer.session_id],
          );
          if (wrow) stillPendingDelivery = true;
        }
      }
      if (stillPendingDelivery) {
        if (attempt.timedOut) return;
        await this.store.transitionTimer(timer.session_id, timer.timer_id, {
          fromStatus: "firing",
          toStatus: "armed",
          dueAt: Date.now() + 500,
        });
        this.emit(timer, "postponed");
        return;
      }
    }

    const ctx: TimerFireCtx = {
      directive: HookDirective.CONTINUE,
      sessionId: timer.session_id,
      roundIndex: 0,
      values: {},
      timerId: timer.timer_id,
      note: timer.note,
      dueAt: timer.due_at,
      message: formatTimerMessage(timer),
      postponeS: null,
    };
    if (this.hooks) {
      await this.hooks.runAsync(HookPoint.TIMER_FIRE, ctx);
    }
    if (attempt.timedOut) return;

    let outcome = "accepted";
    if (ctx.directive === HookDirective.BREAK) {
      await this.store.transitionTimer(timer.session_id, timer.timer_id, {
        fromStatus: "firing",
        toStatus: "cancelled",
      });
      outcome = "cancelled";
    } else if (ctx.directive === HookDirective.SKIP) {
      await this.store.finishFiringTimer(timer.session_id, timer.timer_id);
      outcome = "skipped";
    } else if (typeof ctx.postponeS === "number" && ctx.postponeS > 0) {
      await this.store.transitionTimer(timer.session_id, timer.timer_id, {
        fromStatus: "firing",
        toStatus: "armed",
        dueAt: Date.now() + Math.trunc(ctx.postponeS * 1000),
      });
      outcome = "postponed";
    } else {
      attempt.sendStarted = true;
      await this.client.send(createTargetRef(this.store.storeId, timer.session_id), ctx.message, {
        messageId: `timer-${timer.timer_id}-${timer.created_at}-${timer.fire_count}`,
        actor: createTrustedActor(String(session.tenant_id), String(session.principal_id), null),
      });
      if (attempt.timedOut) return;
      await this.store.finishFiringTimer(timer.session_id, timer.timer_id);
    }

    this.emit(timer, outcome);
  }

  private emit(timer: TimerRow, outcome: string): void {
    if (!this.eventBus) return;
    this.eventBus.publish({
      type: AgentEventType.TIMER_FIRED,
      data: {
        timer_id: timer.timer_id,
        note: timer.note,
        due_at: timer.due_at,
        outcome,
      },
      sessionId: timer.session_id,
      roundIndex: null,
      timestampMs: Date.now(),
    });
  }
}
