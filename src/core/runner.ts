import { AsyncLocalStorage } from "node:async_hooks";
import { AgentEventBus } from "./events.js";
import { AgentHooks } from "./hooks.js";

export interface RunnerContext {
  readonly eventBus: AgentEventBus;
  readonly hooks: AgentHooks;
  readonly sessionId: string | null;
  readonly role: string;
}

const runnerStorage = new AsyncLocalStorage<RunnerContext>();

export const DEFAULT_EVENT_BUS = new AgentEventBus();
export const DEFAULT_HOOKS = new AgentHooks();

export function getCurrentRunnerContext(): RunnerContext | null {
  return runnerStorage.getStore() ?? null;
}

/**
 * Per-session isolation scope for event bus, hooks, and session ID using `AsyncLocalStorage`.
 */
export class AgentRunner {
  readonly eventBus: AgentEventBus;
  readonly hooks: AgentHooks;

  constructor(options: { eventBus?: AgentEventBus | null; hooks?: AgentHooks | null } = {}) {
    this.eventBus = options.eventBus ?? new AgentEventBus();
    this.hooks = options.hooks ?? new AgentHooks();
  }

  session<T>(fn: (runner: AgentRunner) => T, options: { sessionId?: string | null; role?: string } = {}): T {
    const ctx: RunnerContext = {
      eventBus: this.eventBus,
      hooks: this.hooks,
      sessionId: options.sessionId ?? null,
      role: options.role ?? "main",
    };
    return runnerStorage.run(ctx, () => fn(this));
  }

  async sessionAsync<T>(
    fn: (runner: AgentRunner) => Promise<T>,
    options: { sessionId?: string | null; role?: string } = {},
  ): Promise<T> {
    const ctx: RunnerContext = {
      eventBus: this.eventBus,
      hooks: this.hooks,
      sessionId: options.sessionId ?? null,
      role: options.role ?? "main",
    };
    return runnerStorage.run(ctx, () => fn(this));
  }
}
