import { randomBytes } from "node:crypto";
import { type RuntimeDescriptor, validateRuntimeDescriptor } from "../canonical/descriptors.js";
import { RuntimeRequestError } from "../canonical/errors.js";
import { identifier, type TargetRef, type TrustedActor } from "../canonical/identifiers.js";
import type { AgentEventBus } from "../core/events.js";
import type { AgentHooks } from "../core/hooks.js";
import { RuntimeInputStore } from "../store/runtime_input_store.js";
import type { SessionStore } from "../store/session_store.js";
import { RuntimeClient } from "./client.js";
import type { DefinitionLookup } from "./definition_lookup.js";
import type { RuntimeFactory } from "./factory.js";
import { StoreTimerBackend, type TimerBackend, TimerRunner } from "./timers.js";
import { InMemoryWakeTransport, type WakeTransport } from "./wake_transport.js";
import { RuntimeWorker, type ShutdownResult, type WorkflowDriverSettledEvent } from "./worker.js";

const PROCESS_BOOT_ID = `boot_${randomBytes(8).toString("hex")}`;

export interface RuntimeOptions {
  store: SessionStore;
  factory: RuntimeFactory;
  nodeId: string;
  bootId?: string;
  wakeTransport?: WakeTransport;
  fuseLocalSend?: boolean;
  capacity?: number;
  sessionLeaseTtlS?: number;
  recoveryIntervalS?: number | null;
  claimLimit?: number;
  requiredProfiles?: Iterable<string>;
  timersEnabled?: boolean;
  timerScanIntervalS?: number;
  timerBackend?: TimerBackend | null;
  hooks?: AgentHooks | null;
  eventBus?: AgentEventBus | null;
  definitionLookup?: DefinitionLookup | null;
  onWorkflowDriverSettled?: ((event: WorkflowDriverSettledEvent) => void | Promise<void>) | null;
}

export class Runtime {
  readonly store: SessionStore;
  readonly port: RuntimeInputStore;
  readonly factory: RuntimeFactory;
  readonly wakeTransport: WakeTransport;
  readonly nodeId: string;
  readonly bootId: string;
  readonly fuseLocalSend: boolean;
  readonly capacity: number;
  readonly sessionLeaseTtlS: number;
  readonly recoveryIntervalS: number | null;
  readonly claimLimit: number;
  readonly requiredProfiles: ReadonlySet<string>;
  readonly client: RuntimeClient;
  readonly worker: RuntimeWorker;
  readonly timerBackend: TimerBackend | null;
  readonly timers: TimerRunner | null;
  readonly hooks: AgentHooks | null;
  readonly definitionLookup: DefinitionLookup | null;
  readonly onWorkflowDriverSettled: ((event: WorkflowDriverSettledEvent) => void | Promise<void>) | null;
  private closed = false;

  constructor(options: RuntimeOptions) {
    this.nodeId = identifier(options.nodeId);
    this.bootId = identifier(options.bootId ?? PROCESS_BOOT_ID);
    const capacity = options.capacity ?? 8;
    const claimLimit = options.claimLimit ?? 100;
    const ttlS = options.sessionLeaseTtlS ?? 90.0;
    if (capacity < 1 || claimLimit < 1 || claimLimit > 100 || ttlS <= 0) {
      throw new RuntimeRequestError("invalid_options", "invalid runtime limits");
    }
    if (
      options.recoveryIntervalS !== undefined &&
      options.recoveryIntervalS !== null &&
      options.recoveryIntervalS <= 0
    ) {
      throw new RuntimeRequestError("invalid_options", "recoveryIntervalS must be positive or null");
    }

    this.store = options.store;
    this.port = new RuntimeInputStore(options.store);
    this.factory = options.factory;
    this.wakeTransport = options.wakeTransport ?? new InMemoryWakeTransport();
    this.fuseLocalSend = options.fuseLocalSend ?? true;
    this.capacity = capacity;
    this.claimLimit = claimLimit;
    this.sessionLeaseTtlS = ttlS;
    this.recoveryIntervalS = options.recoveryIntervalS === undefined ? 30.0 : options.recoveryIntervalS;
    this.requiredProfiles = new Set(options.requiredProfiles ?? []);

    this.client = new RuntimeClient({
      store: this.store,
      port: this.port,
      wakeTransport: this.wakeTransport,
      fuseLocalSend: this.fuseLocalSend,
    });
    this.worker = new RuntimeWorker(this);
    this.client.attachLocalWorker(this.worker, this.fuseLocalSend);
    const timersEnabled = options.timersEnabled ?? true;
    this.hooks = options.hooks ?? null;
    this.timerBackend = timersEnabled ? (options.timerBackend ?? new StoreTimerBackend(this.store)) : null;
    this.definitionLookup = options.definitionLookup ?? null;
    this.onWorkflowDriverSettled = options.onWorkflowDriverSettled ?? null;
    this.timers = timersEnabled
      ? new TimerRunner({
          store: this.store,
          client: this.client,
          hooks: options.hooks ?? null,
          eventBus: options.eventBus ?? null,
          scanIntervalS: options.timerScanIntervalS,
        })
      : null;
  }

  async start(): Promise<void> {
    await this.worker.start();
    if (this.timers) {
      await this.timers.start();
    }
  }

  async openSession(
    rawDescriptor: RuntimeDescriptor | Record<string, unknown>,
    options: { actor: TrustedActor },
  ): Promise<TargetRef> {
    const desc = validateRuntimeDescriptor(rawDescriptor as Record<string, unknown>);
    if (desc.kind !== "agent") {
      throw new RuntimeRequestError("capability_unavailable", `unsupported root session kind: ${desc.kind}`);
    }
    if (options.actor.session_id !== null) {
      throw new RuntimeRequestError("forbidden", "host identity required to open a root session");
    }
    return this.client.createSession(desc, options);
  }

  status(): Record<string, unknown> {
    return {
      started: this.worker.isStarted,
      node_id: this.nodeId,
      boot_id: this.bootId,
      active_sessions: this.worker.activeCount,
      capacity: this.capacity,
      fuse_local_send: this.fuseLocalSend,
      last_error: this.worker.lastError,
      required_profiles: [...this.requiredProfiles].sort(),
      transport_scope: this.wakeTransport.scope,
      timers: this.timers ? this.timers.status() : null,
    };
  }

  async aclose(
    options: { timeoutS?: number; cancelRunning?: boolean; closeStore?: boolean } = {},
  ): Promise<ShutdownResult | null> {
    if (this.closed) return this.worker.shutdownResult;
    if (this.timers) {
      await this.timers.stop();
    }
    const res = await this.worker.shutdown({
      timeoutS: options.timeoutS ?? 30,
      cancelRunning: options.cancelRunning ?? false,
    });
    await this.client.aclose();
    await this.wakeTransport.aclose();
    if (options.closeStore ?? true) {
      await this.store.close();
    }
    this.closed = true;
    return res;
  }
}
