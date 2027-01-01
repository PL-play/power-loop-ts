import type { RuntimeDescriptor } from "../canonical/descriptors.js";
import type { LLMMessage, LLMResponse, LLMTool } from "../llm/types.js";

export const HookPoint = {
  SESSION_START: "session.start",
  SESSION_END: "session.end",
  ROUND_START: "round.start",
  ROUND_END: "round.end",
  LLM_BEFORE: "llm.before",
  LLM_AFTER: "llm.after",
  TOOLS_BATCH_BEFORE: "tools.batch.before",
  TOOLS_BATCH_AFTER: "tools.batch.after",
  TOOL_BEFORE: "tool.before",
  TOOL_AFTER: "tool.after",
  TOOL_ERROR: "tool.error",
  ROUND_DECIDE: "round.decide",
  COMPLETE_DECIDE: "complete.decide",
  COMPACT_BEFORE: "compact.before",
  COMPACT_AFTER: "compact.after",
  MESSAGE_APPEND: "message.append",
  MEMORY_RECALLED: "memory.recalled",
  TIMER_FIRE: "timer.fire",
  EXECUTION_ACQUIRED: "execution_acquired",
  EXECUTION_LOST: "execution_lost",
  EXECUTION_RELEASED: "execution_released",
  MESSAGE_ACCEPTED: "message_accepted",
  EXECUTION_FINISHED: "execution_finished",
  SESSION_TAKEOVER: "session_takeover",
  TURN_REPAIR: "turn_repair",
  RESULT_UNDELIVERABLE: "result_undeliverable",
  SUBAGENT_BEFORE_SPAWN: "subagent.before_spawn",
  SUBAGENT_SPAWNED: "subagent.spawned",
  SUBAGENT_SETTLED: "subagent.settled",
  SUBAGENT_SIGNALED: "subagent.signaled",
  WORKFLOW_BEFORE_RUN: "workflow.before_run",
  WORKFLOW_STARTED: "workflow.started",
  WORKFLOW_SETTLED: "workflow.settled",
  WORKFLOW_SIGNALED: "workflow.signaled",
} as const;

export type HookPointName = (typeof HookPoint)[keyof typeof HookPoint] | (string & {});

export const HookDirective = {
  CONTINUE: "continue",
  SKIP: "skip",
  BREAK: "break",
  SHORT_CIRCUIT: "short_circuit",
} as const;

export type HookDirectiveValue = (typeof HookDirective)[keyof typeof HookDirective];

export interface BaseHookCtx {
  directive: HookDirectiveValue;
  sessionId: string | null;
  roundIndex: number;
  values: Record<string, unknown>;
}

export interface SessionStartCtx extends BaseHookCtx {
  sendIndex: number | null;
}

export interface SessionEndCtx extends BaseHookCtx {
  status: string;
  finalText: string;
  rounds: number;
}

export interface RoundStartCtx extends BaseHookCtx {
  maxRounds: number;
}

export interface RoundEndCtx extends BaseHookCtx {
  executedToolCount: number;
}

export interface LlmBeforeCtx extends BaseHookCtx {
  messages: LLMMessage[];
  systemPrompt: string;
  tools?: LLMTool[] | null;
  response?: LLMResponse;
}

export interface LlmAfterCtx extends BaseHookCtx {
  response: LLMResponse;
}

export interface RoundDecideCtx extends BaseHookCtx {
  response: LLMResponse;
  hasToolCalls: boolean;
  toolOutput?: string;
}

export interface CompleteDecideCtx extends BaseHookCtx {
  response: LLMResponse | null;
  finalText: string;
  reason?: "completed" | "hit_round_limit" | "budget_exceeded";
  fireCount?: number;
  inject?: string | null;
  extraRounds?: number;
  /** Read-only current round ceiling observed by hooks (Design 288 §7.2.1). */
  maxRounds?: number;
  /** Read-only remaining extra-round budget available for SHORT_CIRCUIT injections. */
  remainingExtraRounds?: number;
}

export interface ToolsBatchBeforeCtx extends BaseHookCtx {
  toolCalls: Record<string, unknown>[];
  toolOutput?: string;
}

export interface ToolsBatchAfterCtx extends BaseHookCtx {
  toolCalls: Record<string, unknown>[];
  results: { toolCallId: string; toolName: string; output: string; failed: boolean }[];
}

export interface ToolBeforeCtx extends BaseHookCtx {
  toolCallId: string;
  toolName: string;
  toolArgs: Record<string, unknown>;
  toolOutput?: string;
}

export interface ToolAfterCtx extends BaseHookCtx {
  toolCallId: string;
  toolName: string;
  toolArgs: Record<string, unknown>;
  output: string;
  failed: boolean;
}

export interface ToolErrorCtx extends BaseHookCtx {
  toolCallId: string;
  toolName: string;
  toolArgs: Record<string, unknown>;
  error: unknown;
  toolOutput?: string;
}

export interface MessageAppendCtx extends BaseHookCtx {
  message: LLMMessage;
}

export interface MemoryRecalledCtx extends BaseHookCtx {
  recalled: LLMMessage[];
  budgetTokens: number;
}

export interface CompactBeforeCtx extends BaseHookCtx {
  messages: LLMMessage[];
  maxContextTokens: number;
}

export interface CompactAfterCtx extends BaseHookCtx {
  foldStartIdx: number;
  foldEndIdx: number;
  summaryText: string;
  beforeTokens: number;
  afterTokens: number;
}

export interface TimerFireCtx extends BaseHookCtx {
  timerId: number;
  note: string;
  dueAt: number;
  message: string;
  postponeS?: number | null;
}

export interface SubagentBeforeSpawnCtx extends BaseHookCtx {
  parentSessionId: string;
  role: string | null;
  name: string | null;
  readOnly: boolean;
  mode: "sync" | "bg";
  descriptor: RuntimeDescriptor;
  task: string;
  rejectReason?: string | null;
}

export interface SubagentSpawnedCtx extends BaseHookCtx {
  parentSessionId: string;
  childSessionId: string;
  name: string | null;
  role: string | null;
  mode: "sync" | "bg";
  depth: number;
  readOnly: boolean;
  newlyCreated: boolean;
}

export interface SubagentSettledCtx extends BaseHookCtx {
  parentSessionId: string;
  childSessionId: string;
  name: string | null;
  role: string | null;
  status: string;
  degradedToBg: boolean;
  durationMs: number;
  rounds: number;
  errorCode?: string | null;
}

export interface SubagentSignaledCtx extends BaseHookCtx {
  action: "send" | "steer" | "kill";
  fromSessionId: string;
  toSessionId: string;
  targetName?: string | null;
  mode?: "sync" | "bg" | null;
}

export interface WorkflowGraphNodeSummary {
  t: string;
  id: string;
  label: string;
  children?: WorkflowGraphNodeSummary[];
  probe?: string;
  total?: number;
  max?: number;
}

export interface WorkflowGraphSummary {
  name: string;
  root: WorkflowGraphNodeSummary;
}

export interface WorkflowBeforeRunCtx extends BaseHookCtx {
  parentSessionId: string;
  name: string;
  source: "template" | "file" | "inline" | "resume";
  isResume: boolean;
  mode: "sync" | "bg";
  spec: Record<string, unknown>;
  resumeMeta?: Record<string, unknown> | null;
  rejectReason?: string | null;
}

export interface WorkflowStartedCtx extends BaseHookCtx {
  parentSessionId: string;
  driverSessionId: string;
  runId: string;
  name: string;
  mode: "sync" | "bg";
  nodeCount: number;
  graphSummary: WorkflowGraphSummary;
  newlyCreated: boolean;
}

export interface WorkflowSettledCtx extends BaseHookCtx {
  parentSessionId: string;
  driverSessionId: string;
  runId: string;
  name: string;
  status: string;
  degradedToBg: boolean;
  durationMs: number;
  errorCount: number;
}

export interface WorkflowSignaledCtx extends BaseHookCtx {
  action: "send" | "steer" | "resume" | "kill";
  parentSessionId: string;
  driverSessionId: string;
  runId: string;
  name?: string | null;
  node?: string | null;
  targetSessionId?: string | null;
  driverVoided?: boolean;
}

export interface HookContextMap {
  [HookPoint.SESSION_START]: SessionStartCtx;
  [HookPoint.SESSION_END]: SessionEndCtx;
  [HookPoint.ROUND_START]: RoundStartCtx;
  [HookPoint.ROUND_END]: RoundEndCtx;
  [HookPoint.LLM_BEFORE]: LlmBeforeCtx;
  [HookPoint.LLM_AFTER]: LlmAfterCtx;
  [HookPoint.TOOLS_BATCH_BEFORE]: ToolsBatchBeforeCtx;
  [HookPoint.TOOLS_BATCH_AFTER]: ToolsBatchAfterCtx;
  [HookPoint.TOOL_BEFORE]: ToolBeforeCtx;
  [HookPoint.TOOL_AFTER]: ToolAfterCtx;
  [HookPoint.TOOL_ERROR]: ToolErrorCtx;
  [HookPoint.ROUND_DECIDE]: RoundDecideCtx;
  [HookPoint.COMPLETE_DECIDE]: CompleteDecideCtx;
  [HookPoint.COMPACT_BEFORE]: CompactBeforeCtx;
  [HookPoint.COMPACT_AFTER]: CompactAfterCtx;
  [HookPoint.MESSAGE_APPEND]: MessageAppendCtx;
  [HookPoint.MEMORY_RECALLED]: MemoryRecalledCtx;
  [HookPoint.TIMER_FIRE]: TimerFireCtx;
  [HookPoint.SUBAGENT_BEFORE_SPAWN]: SubagentBeforeSpawnCtx;
  [HookPoint.SUBAGENT_SPAWNED]: SubagentSpawnedCtx;
  [HookPoint.SUBAGENT_SETTLED]: SubagentSettledCtx;
  [HookPoint.SUBAGENT_SIGNALED]: SubagentSignaledCtx;
  [HookPoint.WORKFLOW_BEFORE_RUN]: WorkflowBeforeRunCtx;
  [HookPoint.WORKFLOW_STARTED]: WorkflowStartedCtx;
  [HookPoint.WORKFLOW_SETTLED]: WorkflowSettledCtx;
  [HookPoint.WORKFLOW_SIGNALED]: WorkflowSignaledCtx;
}

export type HookContextFor<P extends HookPointName> = P extends keyof HookContextMap
  ? HookContextMap[P]
  : BaseHookCtx;

export type HookReturn = HookDirectiveValue | undefined;
export type HookHandler<C extends BaseHookCtx = BaseHookCtx> =
  | ((ctx: C) => HookReturn)
  | ((ctx: C) => void)
  | ((ctx: C) => Promise<HookReturn>)
  | ((ctx: C) => Promise<void>);

interface HookEntry {
  handler: (ctx: BaseHookCtx) => unknown;
  order: number;
  name: string | null;
}

const VALID_DIRECTIVES = new Set<string>(Object.values(HookDirective));

export class AgentHooks {
  private readonly handlers = new Map<string, HookEntry[]>();

  register<P extends HookPointName>(
    hookPoint: P,
    handler: HookHandler<HookContextFor<P>>,
    options: { order?: number; name?: string | null; replace?: boolean } = {},
  ): this {
    const key = String(hookPoint);
    const list = this.handlers.get(key) ?? [];
    const name = options.name ?? null;
    if (name !== null && options.replace) {
      for (let i = list.length - 1; i >= 0; i--) {
        if (list[i]!.name === name) list.splice(i, 1);
      }
    }
    list.push({
      handler: handler as HookEntry["handler"],
      order: options.order ?? 0,
      name,
    });
    list.sort((a, b) => a.order - b.order);
    this.handlers.set(key, list);
    return this;
  }

  replace<P extends HookPointName>(
    hookPoint: P,
    handler: HookHandler<HookContextFor<P>>,
    options: { name: string; order?: number },
  ): this {
    return this.register(hookPoint, handler, { ...options, replace: true });
  }

  remove(name: string, hookPoint?: HookPointName): number {
    const keys = hookPoint !== undefined ? [String(hookPoint)] : [...this.handlers.keys()];
    let removed = 0;
    for (const key of keys) {
      const list = this.handlers.get(key);
      if (!list) continue;
      const before = list.length;
      const kept = list.filter((e) => e.name !== name);
      removed += before - kept.length;
      if (kept.length === 0) {
        this.handlers.delete(key);
      } else {
        this.handlers.set(key, kept);
      }
    }
    return removed;
  }

  has(name: string, hookPoint?: HookPointName): boolean {
    const keys = hookPoint !== undefined ? [String(hookPoint)] : [...this.handlers.keys()];
    for (const key of keys) {
      const list = this.handlers.get(key);
      if (list?.some((e) => e.name === name)) return true;
    }
    return false;
  }

  clear(hookPoint?: HookPointName): void {
    if (hookPoint === undefined) {
      this.handlers.clear();
    } else {
      this.handlers.delete(String(hookPoint));
    }
  }

  async runAsync<C extends BaseHookCtx>(hookPoint: HookPointName, ctx: C): Promise<C> {
    const list = this.handlers.get(String(hookPoint));
    if (!list || list.length === 0) return ctx;
    for (const entry of [...list]) {
      const result = await entry.handler(ctx);
      if (typeof result === "string" && VALID_DIRECTIVES.has(result)) {
        // Do not let a later hook returning CONTINUE clobber an earlier SKIP/BREAK/SHORT_CIRCUIT.
        if (result !== HookDirective.CONTINUE || ctx.directive === HookDirective.CONTINUE) {
          ctx.directive = result as HookDirectiveValue;
        }
      }
    }
    return ctx;
  }
}
