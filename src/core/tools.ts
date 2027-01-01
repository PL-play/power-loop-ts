import { AsyncLocalStorage } from "node:async_hooks";
import type { RuntimeDescriptor } from "../canonical/descriptors.js";
import type { PricingSpec } from "../llm/pricing.js";
import { type LLMTool, ToolNotFound, ToolValidationError } from "../llm/types.js";
import type { Runtime } from "../runtime/runtime.js";
import type { SessionStore } from "../store/session_store.js";
import type { RuntimeEnv } from "../tools/env.js";
import type { AgentEventBus } from "./events.js";
import type { AgentHooks } from "./hooks.js";
import type { AgentLoopConfig } from "./pipeline.js";

export type ToolExecutionRole = "main" | "subagent" | "workflow_node";
export type ToolInterruptMode = "finish" | "abort" | "background";
export type SubagentToolCapability = "spawn" | "message" | "manage" | "cli";
export type WorkflowToolCapability = "run" | "message" | "manage" | "cli";

export interface ToolDefinition {
  name: string;
  description: string;
  inputSchema?: Record<string, unknown>;
  requiredParams?: readonly string[];
  /**
   * `true` = safe to run concurrently in a tool batch;
   * `false` (default) = run sequentially;
   * `readonly string[]` = action-level concurrency (`args.action` must match).
   */
  asyncCapable?: boolean | readonly string[];
  /** Whether this tool may be invoked via `background_run` (default `true`). */
  backgroundAllowed?: boolean;
  /** Optional role allowlist (`main`, `subagent`, `workflow_node`). */
  allowedRoles?: readonly ToolExecutionRole[];
  /** Cancellation / background execution hint (`finish` | `abort` | `background`). */
  interrupt?: ToolInterruptMode;
  usageHint?: string;
  /** Optional host pricing contract for metered or free tool invocations. */
  pricing?: PricingSpec;
  /** Optional static subagent capability tag for immutable depth-based leaf trimming (Design 297). */
  readonly subagentCapability?: SubagentToolCapability;
  /** Optional static workflow capability tag for leaf / workflow_node trimming (Design 299). */
  readonly workflowCapability?: WorkflowToolCapability;
  /** Optional custom deterministic summary hook for `ProjectedRepresentation`. */
  project?: (args: Record<string, unknown>, result: string | null) => Record<string, unknown> | string | null;
}

export type ToolHandler = (args: Record<string, unknown>) => unknown | Promise<unknown>;

export interface RegisteredTool {
  readonly definition: ToolDefinition;
  readonly handler: ToolHandler;
}

export interface ToolRuntimeContext {
  readonly sessionId: string | null;
  readonly store: SessionStore | null;
  readonly sendIndex: number | null;
  readonly assistantSeq: number | null;
  readonly toolCallId: string | null;
  readonly ownerEpoch?: number | null;
  readonly cancelSeq?: number | null;
  readonly signal?: AbortSignal;
  readonly runtime?: Runtime | null;
  readonly descriptor?: RuntimeDescriptor | null;
  readonly toolRegistry?: ToolRegistry | null;
  readonly effectiveTools?: ReadonlySet<string> | null;
  readonly role?: ToolExecutionRole | null;
  readonly config?: AgentLoopConfig | null;
  readonly hooks?: AgentHooks | null;
  readonly runtimeEnv?: RuntimeEnv | null;
  readonly bus?: AgentEventBus | null;
  readonly messagedTargets?: Set<string> | null;
}

const toolContextStorage = new AsyncLocalStorage<ToolRuntimeContext>();

export function runWithToolRuntimeContext<T>(ctx: ToolRuntimeContext, fn: () => T): T {
  return toolContextStorage.run(ctx, fn);
}

export function getToolRuntimeContext(options: { required?: boolean } = {}): ToolRuntimeContext {
  const ctx = toolContextStorage.getStore() ?? {
    sessionId: null,
    store: null,
    sendIndex: null,
    assistantSeq: null,
    toolCallId: null,
  };
  if (options.required && (ctx.sessionId === null || ctx.store === null)) {
    throw new Error("No active AgentPipeline session/store is available for this tool call.");
  }
  return ctx;
}

/**
 * Determine whether a tool call may run concurrently with sibling tool calls.
 * When `asyncCapable` is an action whitelist and `args` is missing, conservatively returns `false`.
 */
export function asyncCapableFor(
  definition: ToolDefinition | null | undefined,
  args?: Record<string, unknown> | null,
): boolean {
  if (!definition) return false;
  const flag = definition.asyncCapable;
  if (typeof flag === "boolean") return flag;
  if (!Array.isArray(flag) || flag.length === 0) return false;
  const action = typeof args?.action === "string" ? args.action.trim() : "";
  return action.length > 0 && flag.includes(action);
}

function findMissingRequired(definition: ToolDefinition, args: Record<string, unknown>): string[] {
  const required = new Set<string>(definition.requiredParams ?? []);
  const schemaReq = definition.inputSchema?.required;
  if (Array.isArray(schemaReq)) {
    for (const item of schemaReq) {
      if (typeof item === "string") required.add(item);
    }
  }
  const missing: string[] = [];
  for (const key of required) {
    if (!(key in args) || args[key] === undefined) {
      missing.push(key);
    }
  }
  return missing;
}

export class ToolRegistry {
  private readonly tools = new Map<string, RegisteredTool>();

  register(definition: ToolDefinition, handler: ToolHandler, options: { overwrite?: boolean } = {}): this {
    if (!options.overwrite && this.tools.has(definition.name)) {
      throw new Error(`Tool already registered: ${definition.name}`);
    }
    this.tools.set(definition.name, Object.freeze({ definition, handler }));
    return this;
  }

  unregister(name: string): void {
    this.tools.delete(name);
  }

  has(name: string): boolean {
    return this.tools.has(name);
  }

  get(name: string): RegisteredTool | undefined {
    return this.tools.get(name);
  }

  definitions(): ToolDefinition[] {
    return [...this.tools.values()].map((t) => t.definition);
  }

  names(): string[] {
    return [...this.tools.keys()];
  }

  subset(names: Iterable<string>): ToolRegistry {
    const wanted = new Set(names);
    const next = new ToolRegistry();
    for (const [name, rt] of this.tools.entries()) {
      if (wanted.has(name)) {
        next.tools.set(name, rt);
      }
    }
    return next;
  }

  clone(): ToolRegistry {
    const next = new ToolRegistry();
    for (const [name, rt] of this.tools.entries()) {
      next.tools.set(name, rt);
    }
    return next;
  }

  filterByRole(role: ToolExecutionRole): ToolRegistry {
    const next = new ToolRegistry();
    for (const [name, rt] of this.tools.entries()) {
      const allowed = rt.definition.allowedRoles;
      if (!allowed || allowed.length === 0 || allowed.includes(role)) {
        next.tools.set(name, rt);
      }
    }
    return next;
  }

  toOpenAITools(options: { role?: ToolExecutionRole | null } = {}): LLMTool[] {
    const role = options.role ?? null;
    return this.definitions()
      .filter((d) => !role || !d.allowedRoles || d.allowedRoles.length === 0 || d.allowedRoles.includes(role))
      .map((d) => ({
        type: "function",
        function: {
          name: d.name,
          description: d.description,
          parameters: d.inputSchema ? structuredClone(d.inputSchema) : { type: "object", properties: {} },
        },
      }));
  }

  validate(name: string, args: Record<string, unknown>): string | null {
    const tool = this.tools.get(name);
    if (!tool) return `Unknown tool: ${name}`;
    const missing = findMissingRequired(tool.definition, args);
    if (missing.length > 0) {
      return `Error: missing required parameter(s): ${missing.join(", ")}`;
    }
    return null;
  }

  async invokeAsync(name: string, args: Record<string, unknown>): Promise<unknown> {
    const tool = this.tools.get(name);
    if (!tool) {
      throw new ToolNotFound(name);
    }
    const ctx = getToolRuntimeContext();
    const role = ctx?.role ?? null;
    const allowed = tool.definition.allowedRoles;
    if (role && allowed && allowed.length > 0 && !allowed.includes(role)) {
      throw new ToolValidationError(name, `tool '${name}' is not allowed for role '${role}'`);
    }
    const missing = findMissingRequired(tool.definition, args);
    if (missing.length > 0) {
      throw new ToolValidationError(name, `missing required parameter(s): ${missing.join(", ")}`);
    }
    return await tool.handler({ ...args });
  }
}
