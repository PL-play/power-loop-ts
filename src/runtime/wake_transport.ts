import type { RuntimeInputStore } from "../store/runtime_input_store.js";

export type WakeHandler = (sessionId: string, reason: string) => void | Promise<void>;
export type CancelHandler = (sessionId: string, cancelBy: string) => void | Promise<void>;

/**
 * Session-Core wake/cancel notification transport (Design 217 §4.5).
 * Durable consumption always belongs to the database; transports carry best-effort wake hints.
 */
export interface WakeTransport {
  readonly scope: "process" | "shared";
  publishWake(sessionId: string, options?: { reason?: string }): Promise<void>;
  publishCancel(sessionId: string, options?: { cancelBy?: string }): Promise<void>;
  subscribeWake(cb: WakeHandler): () => void;
  subscribeCancel(cb: CancelHandler): () => void;
  aclose(): Promise<void>;
}

/**
 * Zero-SQL in-process wake/cancel transport (single-process default).
 */
export class InMemoryWakeTransport implements WakeTransport {
  readonly scope = "process" as const;
  private readonly wakeHandlers = new Set<WakeHandler>();
  private readonly cancelHandlers = new Set<CancelHandler>();
  private closed = false;

  async publishWake(sessionId: string, options: { reason?: string } = {}): Promise<void> {
    if (this.closed) return;
    const reason = options.reason ?? "accept";
    for (const cb of [...this.wakeHandlers]) {
      try {
        await cb(sessionId, reason);
      } catch {
        // Wake hints are best-effort; durable state lives in DB.
      }
    }
  }

  async publishCancel(sessionId: string, options: { cancelBy?: string } = {}): Promise<void> {
    if (this.closed) return;
    const cancelBy = options.cancelBy ?? "user";
    for (const cb of [...this.cancelHandlers]) {
      try {
        await cb(sessionId, cancelBy);
      } catch {
        // Cancel hints are best-effort; worker also checks cancel_seq via batchRenew.
      }
    }
  }

  subscribeWake(cb: WakeHandler): () => void {
    this.wakeHandlers.add(cb);
    return () => {
      this.wakeHandlers.delete(cb);
    };
  }

  subscribeCancel(cb: CancelHandler): () => void {
    this.cancelHandlers.add(cb);
    return () => {
      this.cancelHandlers.delete(cb);
    };
  }

  async aclose(): Promise<void> {
    this.closed = true;
    this.wakeHandlers.clear();
    this.cancelHandlers.clear();
  }
}

/**
 * Zero-middleware multi-process wake transport backed by bounded indexed DB scans.
 */
export class DatabasePollingWakeTransport implements WakeTransport {
  readonly scope = "shared" as const;
  private readonly port: RuntimeInputStore;
  private readonly intervalMs: number;
  private readonly pageSize: number;
  private readonly wakeHandlers = new Set<WakeHandler>();
  private readonly cancelHandlers = new Set<CancelHandler>();
  private timer: NodeJS.Timeout | null = null;
  private polling = false;
  private closed = false;

  constructor(port: RuntimeInputStore, options: { intervalMs?: number; pageSize?: number } = {}) {
    const intervalMs = options.intervalMs ?? 500;
    const pageSize = options.pageSize ?? 64;
    if (intervalMs <= 0 || pageSize < 1 || pageSize > 100) {
      throw new Error("DatabasePollingWakeTransport requires positive intervalMs and pageSize in 1..100");
    }
    this.port = port;
    this.intervalMs = intervalMs;
    this.pageSize = pageSize;
  }

  private ensurePolling(): void {
    if (this.closed || this.timer !== null || this.wakeHandlers.size === 0) return;
    this.timer = setInterval(() => {
      void this.pollOnce();
    }, this.intervalMs);
    this.timer.unref?.();
  }

  private stopPolling(): void {
    if (this.timer !== null) {
      clearInterval(this.timer);
      this.timer = null;
    }
  }

  async pollOnce(): Promise<void> {
    if (this.closed || this.polling || this.wakeHandlers.size === 0) return;
    this.polling = true;
    try {
      const queued = await this.port.discoverQueued({ limit: this.pageSize });
      for (const row of queued) {
        const sid = String(row.session_id);
        for (const cb of [...this.wakeHandlers]) {
          try {
            await cb(sid, "db_poll");
          } catch {
            // ignore individual subscriber errors
          }
        }
      }
    } catch {
      // transient DB errors will retry on next poll interval
    } finally {
      this.polling = false;
    }
  }

  async publishWake(sessionId: string, options: { reason?: string } = {}): Promise<void> {
    if (this.closed) return;
    const reason = options.reason ?? "accept";
    // Local fast-path delivery; remote processes discover via DB poll.
    for (const cb of [...this.wakeHandlers]) {
      try {
        await cb(sessionId, reason);
      } catch {
        // best-effort
      }
    }
  }

  async publishCancel(sessionId: string, options: { cancelBy?: string } = {}): Promise<void> {
    if (this.closed) return;
    const cancelBy = options.cancelBy ?? "user";
    for (const cb of [...this.cancelHandlers]) {
      try {
        await cb(sessionId, cancelBy);
      } catch {
        // best-effort
      }
    }
  }

  subscribeWake(cb: WakeHandler): () => void {
    this.wakeHandlers.add(cb);
    this.ensurePolling();
    return () => {
      this.wakeHandlers.delete(cb);
      if (this.wakeHandlers.size === 0) this.stopPolling();
    };
  }

  subscribeCancel(cb: CancelHandler): () => void {
    this.cancelHandlers.add(cb);
    return () => {
      this.cancelHandlers.delete(cb);
    };
  }

  async aclose(): Promise<void> {
    this.closed = true;
    this.stopPolling();
    this.wakeHandlers.clear();
    this.cancelHandlers.clear();
  }
}
