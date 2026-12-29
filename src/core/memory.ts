import type { LLMMessage } from "../llm/types.js";
import { type AgentEventBus, AgentEventType } from "./events.js";
import {
  type AgentHooks,
  HookDirective,
  HookPoint,
  type LlmBeforeCtx,
  type MemoryRecalledCtx,
} from "./hooks.js";

const RECALL_MEMO_MAX_SESSIONS = 64;

export interface MemorySnapshot {
  readonly sessionId: string;
  readonly messages: readonly LLMMessage[];
  readonly finalText: string;
  readonly rounds: number;
  readonly status: string;
  readonly metadata: Record<string, unknown>;
}

export interface MemoryProvider {
  recall(params: {
    messages: readonly LLMMessage[];
    sessionId: string | null;
    budgetTokens: number;
  }): Promise<LLMMessage[]>;

  remember(params: { snapshot: MemorySnapshot; sessionId: string | null }): Promise<void>;
}

/**
 * Ensure every recalled message is a `role: "system"` message with `name` starting with `prefix`.
 * Idempotent and non-destructive.
 */
export function tagAsMemory(messages: readonly LLMMessage[], prefix = "memory_"): LLMMessage[] {
  return messages.map((m, i) => {
    const existingName = typeof m.name === "string" ? m.name : "";
    const taggedName = existingName.startsWith(prefix) ? existingName : `${prefix}${existingName || i}`;
    return {
      ...m,
      role: "system",
      name: taggedName,
    };
  });
}

export interface MemoryRecallHookOptions {
  budgetTokens?: number;
  position?: "tail" | "front";
  hooks?: AgentHooks | null;
  eventBus?: AgentEventBus | null;
}

/**
 * Built-in `LLM_BEFORE` hook that injects recalled memory ephemerally at the tail (or front)
 * of the per-call message list without polluting persisted history or the store.
 * Memoizes per session (LRU cap 64) on `roundIndex === 0`.
 */
export class MemoryRecallHook {
  static readonly NAME = "builtin.memory_recall";

  private readonly provider: MemoryProvider;
  private readonly budgetTokens: number;
  private readonly position: "tail" | "front";
  private readonly hooks: AgentHooks | null;
  private readonly eventBus: AgentEventBus | null;
  private readonly memo = new Map<string, LLMMessage[]>();

  constructor(provider: MemoryProvider, options: MemoryRecallHookOptions = {}) {
    this.provider = provider;
    this.budgetTokens = Math.max(0, Math.trunc(options.budgetTokens ?? 1500));
    this.position = options.position === "front" ? "front" : "tail";
    this.hooks = options.hooks ?? null;
    this.eventBus = options.eventBus ?? null;
  }

  readonly handle = async (ctx: LlmBeforeCtx): Promise<void> => {
    const runKey =
      typeof ctx.values.__memoryRunKey === "string"
        ? ctx.values.__memoryRunKey
        : (ctx.sessionId ?? "__ephemeral__");
    if (ctx.roundIndex === 0 || !this.memo.has(runKey)) {
      const recalled = await this.recallOnce(ctx);
      this.memo.delete(runKey);
      this.memo.set(runKey, recalled);
      while (this.memo.size > RECALL_MEMO_MAX_SESSIONS) {
        const oldest = this.memo.keys().next().value;
        if (oldest === undefined) break;
        this.memo.delete(oldest);
      }
    } else {
      const existing = this.memo.get(runKey)!;
      this.memo.delete(runKey);
      this.memo.set(runKey, existing);
    }

    const block = this.memo.get(runKey);
    if (!block || block.length === 0) return;

    const copies = block.map((m) => (this.position === "tail" ? { ...m, _ephemeral_tail: true } : { ...m }));
    if (this.position === "front") {
      let insertAt = 0;
      while (insertAt < ctx.messages.length && ctx.messages[insertAt]?.role === "system") {
        insertAt += 1;
      }
      ctx.messages.splice(insertAt, 0, ...copies);
    } else {
      ctx.messages.push(...copies);
    }
  };

  private async recallOnce(ctx: LlmBeforeCtx): Promise<LLMMessage[]> {
    let recalled: LLMMessage[];
    try {
      const raw = await this.provider.recall({
        messages: ctx.messages,
        sessionId: ctx.sessionId,
        budgetTokens: this.budgetTokens,
      });
      recalled = Array.isArray(raw) ? [...raw] : [];
    } catch (err) {
      this.emitFailed(ctx, err);
      return [];
    }

    const returned = recalled.length;
    if (this.hooks && recalled.length > 0) {
      const mrCtx: MemoryRecalledCtx = {
        directive: HookDirective.CONTINUE,
        sessionId: ctx.sessionId,
        roundIndex: ctx.roundIndex,
        values: {},
        recalled,
        budgetTokens: this.budgetTokens,
      };
      await this.hooks.runAsync(HookPoint.MEMORY_RECALLED, mrCtx);
      if (mrCtx.directive === HookDirective.SKIP) {
        this.emitRecalled(ctx, returned, 0);
        return [];
      }
      recalled = Array.isArray(mrCtx.recalled) ? [...mrCtx.recalled] : [];
    }

    const tagged = tagAsMemory(recalled);
    this.emitRecalled(ctx, returned, tagged.length);
    return tagged;
  }

  private emitRecalled(ctx: LlmBeforeCtx, returned: number, injected: number): void {
    if (!this.eventBus) return;
    this.eventBus.publish({
      type: AgentEventType.MEMORY_RECALLED,
      data: {
        budget_tokens: this.budgetTokens,
        returned,
        injected,
      },
      sessionId: ctx.sessionId,
      roundIndex: ctx.roundIndex,
      timestampMs: Date.now(),
    });
  }

  private emitFailed(ctx: LlmBeforeCtx, err: unknown): void {
    if (!this.eventBus) return;
    this.eventBus.publish({
      type: AgentEventType.MEMORY_FAILED,
      data: {
        phase: "recall",
        error_type: err instanceof Error ? err.name : typeof err,
        error_message: (err instanceof Error ? err.message : String(err)).slice(0, 500),
      },
      sessionId: ctx.sessionId,
      roundIndex: ctx.roundIndex,
      timestampMs: Date.now(),
    });
  }
}
