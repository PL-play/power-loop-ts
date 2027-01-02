import { RuntimeRequestError } from "../canonical/errors.js";
import type { RegisteredTool, ToolDefinition, ToolHandler, ToolRegistry } from "../core/tools.js";
import type { SubagentManager } from "./subagent_manager.js";

export interface SubagentToolsOptions {
  /** Override whether ad-hoc parameters (`tools`, `skills`, `system_prompt`, `max_rounds`, `model`) are exposed in `spawn_agent` schema. Defaults to `manager.allowCustomAdHoc`. */
  allowCustomAdHoc?: boolean;
}

export interface SubagentToolset {
  readonly spawn_agent: RegisteredTool;
  readonly message_agent: RegisteredTool;
  readonly manage_agents: RegisteredTool;
  readonly tools: readonly RegisteredTool[];
  register(registry: ToolRegistry, options?: { overwrite?: boolean }): ToolRegistry;
}

/**
 * Official JSON `2+1` subagent toolset (`spawn_agent`, `message_agent`, `manage_agents`)
 * backed by `SubagentManager` (Design 297 §5.1).
 *
 * All tools explicitly declare `asyncCapable` so multi-call LLM turns execute in parallel.
 * Legacy async `createSpawnAgentTool` / `createMessageAgentTool` remain untouched in `subagents.ts`.
 */
export function createSubagentTools(
  manager: SubagentManager,
  options: SubagentToolsOptions = {},
): SubagentToolset {
  const allowCustomAdHoc = options.allowCustomAdHoc ?? manager.allowCustomAdHoc;

  const spawnProperties: Record<string, unknown> = {
    task: {
      type: "string",
      description: "Task prompt for the child subagent (mutually exclusive with task_file).",
    },
    task_file: {
      type: "string",
      description:
        "Workspace or read-only file path containing the task prompt (<= 64 KiB; mutually exclusive with task).",
    },
    role: {
      type: "string",
      description:
        "Pre-defined specialist role name (list available roles via manage_agents action='roles').",
    },
    name: {
      type: "string",
      description:
        "Optional readable name for addressing this subagent (must be unique among open children).",
    },
    read_only: {
      type: "boolean",
      description: "Run the subagent in strict read-only mode (cannot write files or mutate workspace).",
    },
    background: {
      type: "boolean",
      description:
        "Run asynchronously in the background and return immediately (default: false, waits synchronously).",
    },
    effort: {
      type: "string",
      enum: ["none", "minimal", "low", "medium", "high", "xhigh"],
      description: "Optional reasoning effort level for the subagent.",
    },
    timeout_s: {
      type: "number",
      description:
        "Synchronous wait timeout in seconds (10..600, default 180). On timeout, demotes smoothly to background.",
    },
    ...(allowCustomAdHoc
      ? {
          tools: {
            type: "array",
            items: { type: "string" },
            description: "Optional subset of allowed tools for an ad-hoc subagent.",
          },
          skills: {
            type: "array",
            items: { type: "string" },
            description: "Optional subset of allowed skills for an ad-hoc subagent.",
          },
          system_prompt: {
            type: "string",
            description: "Optional system prompt override for an ad-hoc subagent.",
          },
          max_rounds: {
            type: "integer",
            description: "Optional maximum round count for the subagent.",
          },
          model: {
            type: "string",
            description: "Optional model override for the subagent.",
          },
        }
      : {}),
  };

  const spawnDef: ToolDefinition = Object.freeze({
    name: "spawn_agent",
    description:
      "Run a child subagent to handle a delegated task. Synchronous by default (blocks and returns the final result; issue multiple spawn_agent calls in the same turn to run in parallel). Pass background=true for long background work.",
    asyncCapable: true,
    backgroundAllowed: false,
    allowedRoles: ["main", "subagent"] as const,
    subagentCapability: "spawn" as const,
    inputSchema: {
      type: "object",
      properties: spawnProperties,
      required: [],
    },
    requiredParams: [],
  });

  const spawnHandler: ToolHandler = async (args) =>
    manager.run({
      task: typeof args.task === "string" ? args.task : null,
      taskFile: typeof args.task_file === "string" ? args.task_file : null,
      role: typeof args.role === "string" ? args.role : null,
      name: typeof args.name === "string" ? args.name : null,
      readOnly: args.read_only === true,
      background: args.background === true,
      effort: typeof args.effort === "string" ? args.effort : null,
      timeoutS: typeof args.timeout_s === "number" ? args.timeout_s : null,
      tools: Array.isArray(args.tools) ? (args.tools as string[]) : null,
      skills: Array.isArray(args.skills) ? (args.skills as string[]) : null,
      systemPrompt: typeof args.system_prompt === "string" ? args.system_prompt : null,
      maxRounds: typeof args.max_rounds === "number" ? args.max_rounds : null,
      model: typeof args.model === "string" ? args.model : null,
    });

  const messageDef: ToolDefinition = Object.freeze({
    name: "message_agent",
    description:
      "Send a follow-up or steering message to a child subagent (by name or session_id), or send an async update/question to 'parent' when running in the background. Synchronous by default for child targets.",
    asyncCapable: true,
    backgroundAllowed: false,
    allowedRoles: ["main", "subagent"] as const,
    subagentCapability: "message" as const,
    inputSchema: {
      type: "object",
      properties: {
        to: {
          type: "string",
          description: "Target subagent name, session_id, or 'parent'.",
        },
        message: {
          type: "string",
          description: "Message body to deliver.",
        },
        steer: {
          type: "boolean",
          description: "Deliver as urgent steering input to an actively running subagent (default: false).",
        },
        background: {
          type: "boolean",
          description: "Do not block waiting for the child's reply (default: false).",
        },
        timeout_s: {
          type: "number",
          description: "Synchronous wait timeout in seconds (10..600, default 180).",
        },
      },
      required: ["to", "message"],
    },
    requiredParams: ["to", "message"],
  });

  const messageHandler: ToolHandler = async (args) =>
    manager.send({
      to: String(args.to ?? ""),
      message: String(args.message ?? ""),
      steer: args.steer === true,
      background: args.background === true,
      timeoutS: typeof args.timeout_s === "number" ? args.timeout_s : null,
    });

  const manageDef: ToolDefinition = Object.freeze({
    name: "manage_agents",
    description:
      "List roles, inspect running/idle subagents, read logs, wait for background subagents, or kill subagents.",
    asyncCapable: ["roles", "ps", "logs", "wait"] as const,
    backgroundAllowed: false,
    allowedRoles: ["main", "subagent"] as const,
    subagentCapability: "manage" as const,
    inputSchema: {
      type: "object",
      properties: {
        action: {
          type: "string",
          enum: ["roles", "ps", "logs", "wait", "kill"],
          description: "Operation to perform.",
        },
        target: {
          anyOf: [{ type: "string" }, { type: "array", items: { type: "string" } }],
          description: "Target subagent name, session_id, list of targets, or 'all' (for logs/wait/kill).",
        },
        tail: {
          type: "integer",
          description: "Number of recent messages to return for action='logs' (default: 10).",
        },
        timeout_s: {
          type: "number",
          description: "Wait timeout in seconds for action='wait' (10..600, default 180).",
        },
        tree: {
          type: "boolean",
          description: "Include nested descendants for action='ps' (default: false).",
        },
        all: {
          type: "boolean",
          description: "Include closed subagents for action='ps' (default: false).",
        },
        mode: {
          type: "string",
          enum: ["all", "any"],
          description:
            "Wait mode for action='wait' ('all' waits for every target; 'any' returns on first settlement).",
        },
      },
      required: ["action"],
    },
    requiredParams: ["action"],
  });

  const manageHandler: ToolHandler = async (args) => {
    const action = String(args.action ?? "")
      .trim()
      .toLowerCase();
    switch (action) {
      case "roles":
        return manager.roles();
      case "ps":
        return manager.ps({ tree: args.tree === true, all: args.all === true });
      case "logs":
        return manager.logs({
          target: String(args.target ?? ""),
          tail: typeof args.tail === "number" ? args.tail : undefined,
        });
      case "wait": {
        const rawTarget = Array.isArray(args.target)
          ? (args.target as string[]).length > 0
            ? (args.target as string[])
            : "all"
          : typeof args.target === "string" && args.target.trim()
            ? args.target.trim()
            : "all";
        return manager.wait({
          targets: rawTarget,
          mode: args.mode === "any" ? "any" : "all",
          timeoutS: typeof args.timeout_s === "number" ? args.timeout_s : null,
        });
      }
      case "kill":
        return manager.kill({ target: String(args.target ?? "") });
      default:
        throw new RuntimeRequestError(
          "invalid_options",
          `Unknown manage_agents action '${action}' (valid: roles, ps, logs, wait, kill)`,
        );
    }
  };

  const spawn_agent: RegisteredTool = Object.freeze({ definition: spawnDef, handler: spawnHandler });
  const message_agent: RegisteredTool = Object.freeze({ definition: messageDef, handler: messageHandler });
  const manage_agents: RegisteredTool = Object.freeze({ definition: manageDef, handler: manageHandler });
  const tools = Object.freeze([spawn_agent, message_agent, manage_agents]);

  return {
    spawn_agent,
    message_agent,
    manage_agents,
    tools,
    register(registry: ToolRegistry, regOpts?: { overwrite?: boolean }): ToolRegistry {
      for (const t of tools) {
        registry.register(t.definition, t.handler, regOpts);
      }
      return registry;
    },
  };
}
