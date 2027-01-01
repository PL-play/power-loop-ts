import { RuntimeRequestError } from "../canonical/errors.js";
import type { RegisteredTool, ToolDefinition, ToolHandler, ToolRegistry } from "../core/tools.js";
import type { WorkflowManager } from "./workflow_manager.js";

export interface WorkflowToolsOptions {
  /** Override whether inline `yaml` parameter is advertised in `run_workflow` schema. Defaults to `manager.allowInlineYaml`. */
  allowInlineYaml?: boolean;
  /** Override whether workspace `file` parameter is advertised in `run_workflow` schema. Defaults to `manager.allowWorkspaceFiles`. */
  allowWorkspaceFiles?: boolean;
}

export interface WorkflowToolset {
  readonly run_workflow: RegisteredTool;
  readonly message_workflow: RegisteredTool;
  readonly manage_workflows: RegisteredTool;
  readonly tools: readonly RegisteredTool[];
  register(registry: ToolRegistry, options?: { overwrite?: boolean }): ToolRegistry;
}

/**
 * Official JSON `2+1` workflow toolset (`run_workflow`, `message_workflow`, `manage_workflows`)
 * backed by `WorkflowManager` (Design 299 / Spec 09 §4.1).
 *
 * All tools declare `asyncCapable` explicitly for concurrent multi-call LLM turns and tag
 * `workflowCapability` for automatic worker stripping on `workflow_node` and depth-capped leaves.
 * Legacy `registerWorkflowTool` / `registerWorkflowTools` remain untouched in `tool.ts`.
 */
export function createWorkflowTools(
  manager: WorkflowManager,
  options: WorkflowToolsOptions = {},
): WorkflowToolset {
  const allowInlineYaml = options.allowInlineYaml ?? manager.allowInlineYaml;
  const allowWorkspaceFiles = options.allowWorkspaceFiles ?? manager.allowWorkspaceFiles;

  const runProperties: Record<string, unknown> = {
    template: {
      type: "string",
      description:
        "Pre-configured workflow template name (list permitted templates via manage_workflows action='templates').",
    },
    ...(allowWorkspaceFiles
      ? {
          file: {
            type: "string",
            description: "Workspace-relative .yaml/.yml workflow file path.",
          },
        }
      : {}),
    ...(allowInlineYaml
      ? {
          yaml: {
            type: "string",
            description:
              "Inline YAML 1.2 workflow definition (call manage_workflows action='syntax' for quick reference).",
          },
        }
      : {}),
    args: {
      type: "object",
      description: "Key-value input arguments mapped into workflow YAML inputs.",
    },
    input: {
      type: "string",
      description: "Optional initial task/input string passed to workflow nodes.",
    },
    path: {
      type: "array",
      items: { type: "string" },
      description: "Optional dependency-closed subset of job IDs to execute.",
    },
    dry_run: {
      type: "boolean",
      description: "Validate YAML and policy ceilings without starting a run (default: false).",
    },
    background: {
      type: "boolean",
      description:
        "Start asynchronously in background and return run_id immediately (default: false, waits synchronously).",
    },
    timeout_s: {
      type: "number",
      description:
        "Synchronous wait timeout in seconds (10..600, default 180). On timeout, promotes smoothly to background.",
    },
    note: {
      type: "string",
      description: "Optional short label/note stored on the workflow run.",
    },
  };

  const runDef: ToolDefinition = Object.freeze({
    name: "run_workflow",
    description:
      "Compile and run a deterministic multi-stage YAML workflow (specify exactly one of template, file, or yaml). " +
      "Synchronous by default (blocks until completion and returns compact WorkflowResult; promotes smoothly to background on timeout). " +
      "Set dry_run=true to validate before running, or background=true to run asynchronously.",
    asyncCapable: true,
    backgroundAllowed: false,
    allowedRoles: ["main", "subagent"] as const,
    workflowCapability: "run" as const,
    inputSchema: {
      type: "object",
      properties: runProperties,
      required: [],
    },
    requiredParams: [],
  });

  const runHandler: ToolHandler = async (args) => {
    const req = {
      template: typeof args.template === "string" ? args.template : null,
      file: typeof args.file === "string" ? args.file : null,
      yaml: typeof args.yaml === "string" ? args.yaml : null,
      args:
        args.args && typeof args.args === "object" && !Array.isArray(args.args)
          ? (args.args as Record<string, unknown>)
          : null,
      input: typeof args.input === "string" ? args.input : null,
      path: Array.isArray(args.path)
        ? (args.path as string[])
        : typeof args.path === "string"
          ? args.path
          : null,
      background: typeof args.background === "boolean" ? args.background : undefined,
      timeoutS: typeof args.timeout_s === "number" ? args.timeout_s : null,
      note: typeof args.note === "string" ? args.note : null,
    };
    if (args.dry_run === true) {
      return manager.check(req);
    }
    return manager.run(req);
  };

  const messageDef: ToolDefinition = Object.freeze({
    name: "message_workflow",
    description:
      "Send a message to a workflow node. If the workflow is running, delivers a non-blocking follow-up/steer message to the active leaf node. " +
      "If the workflow has finished, triggers post-completion resume_run (reusing upstream outputs and recomputing only downstream nodes; synchronous by default).",
    asyncCapable: true,
    backgroundAllowed: false,
    allowedRoles: ["main", "subagent"] as const,
    workflowCapability: "message" as const,
    inputSchema: {
      type: "object",
      properties: {
        run_id: {
          type: "string",
          description: "Target workflow run_id (e.g. inp_...).",
        },
        node: {
          type: "string",
          description: "Target job/node ID inside the workflow.",
        },
        message: {
          type: "string",
          description: "Message body or revision instructions.",
        },
        node_session_id: {
          type: "string",
          description:
            "Optional leaf session_id to disambiguate foreach/loop instances (see manage_workflows action='ps').",
        },
        steer: {
          type: "boolean",
          description: "Deliver as urgent steering message to an actively running leaf (default: false).",
        },
        background: {
          type: "boolean",
          description: "For post-completion resume_run, return immediately without waiting synchronously.",
        },
        timeout_s: {
          type: "number",
          description: "Synchronous wait timeout in seconds for post-completion resume_run (10..600).",
        },
      },
      required: ["run_id", "node", "message"],
    },
    requiredParams: ["run_id", "node", "message"],
  });

  const messageHandler: ToolHandler = async (args) =>
    manager.send({
      runId: String(args.run_id ?? ""),
      node: String(args.node ?? ""),
      message: String(args.message ?? ""),
      nodeSessionId: typeof args.node_session_id === "string" ? args.node_session_id : null,
      steer: args.steer === true,
      background: typeof args.background === "boolean" ? args.background : undefined,
      timeoutS: typeof args.timeout_s === "number" ? args.timeout_s : null,
    });

  const manageDef: ToolDefinition = Object.freeze({
    name: "manage_workflows",
    description:
      "List workflow templates, inspect YAML syntax, list/inspect runs and per-instance node_session_ids, read/export node logs, wait for background workflows, or cancel workflows.",
    asyncCapable: ["templates", "syntax", "ps", "logs", "wait"] as const,
    backgroundAllowed: false,
    allowedRoles: ["main", "subagent"] as const,
    workflowCapability: "manage" as const,
    inputSchema: {
      type: "object",
      properties: {
        action: {
          type: "string",
          enum: ["templates", "syntax", "ps", "logs", "wait", "kill"],
          description: "Operation to perform.",
        },
        run_id: {
          anyOf: [{ type: "string" }, { type: "array", items: { type: "string" } }],
          description: "Target run_id, list of run_ids, or 'all' (omitted wait defaults to 'all').",
        },
        node: {
          type: "string",
          description: "Target node ID (for logs or single-node kill).",
        },
        node_session_id: {
          type: "string",
          description: "Optional leaf session_id to disambiguate foreach/loop instances.",
        },
        tail: {
          type: "integer",
          description: "Number of recent messages to return for action='logs' (1..30, default 15).",
        },
        timeout_s: {
          type: "number",
          description: "Wait timeout in seconds for action='wait' (10..600, default 180).",
        },
        all: {
          type: "boolean",
          description: "Include completed/failed/cancelled runs for action='ps' (default: false).",
        },
        mode: {
          type: "string",
          enum: ["all", "any"],
          description:
            "Wait mode for action='wait' ('all' waits for every target; 'any' returns on first settlement).",
        },
        export_file: {
          type: "string",
          description:
            "Optional workspace path to export up to tail (1..30) JSONL log records (refuses overwrite; forbidden in read-only mode).",
        },
        reason: {
          type: "string",
          description: "Optional cancellation reason for action='kill'.",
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
      case "templates":
        return manager.templates();
      case "syntax":
        return manager.syntax();
      case "ps":
        return manager.ps({
          runId: typeof args.run_id === "string" ? args.run_id : null,
          all: args.all === true,
        });
      case "logs":
        return manager.logs({
          runId: typeof args.run_id === "string" ? args.run_id : "",
          node: typeof args.node === "string" ? args.node : null,
          nodeSessionId: typeof args.node_session_id === "string" ? args.node_session_id : null,
          tail: typeof args.tail === "number" ? args.tail : undefined,
          exportFile: typeof args.export_file === "string" ? args.export_file : null,
        });
      case "wait": {
        const rawTarget = Array.isArray(args.run_id)
          ? (args.run_id as string[]).length > 0
            ? (args.run_id as string[])
            : "all"
          : typeof args.run_id === "string" && args.run_id.trim()
            ? args.run_id.trim()
            : "all";
        return manager.wait({
          runIds: rawTarget,
          mode: args.mode === "any" ? "any" : "all",
          timeoutS: typeof args.timeout_s === "number" ? args.timeout_s : null,
        });
      }
      case "kill":
        return manager.kill({
          runId: typeof args.run_id === "string" ? args.run_id : "",
          node: typeof args.node === "string" ? args.node : null,
          nodeSessionId: typeof args.node_session_id === "string" ? args.node_session_id : null,
          reason: typeof args.reason === "string" ? args.reason : null,
        });
      default:
        throw new RuntimeRequestError(
          "invalid_options",
          `Unknown manage_workflows action '${action}' (valid: templates, syntax, ps, logs, wait, kill)`,
        );
    }
  };

  const run_workflow: RegisteredTool = Object.freeze({ definition: runDef, handler: runHandler });
  const message_workflow: RegisteredTool = Object.freeze({ definition: messageDef, handler: messageHandler });
  const manage_workflows: RegisteredTool = Object.freeze({ definition: manageDef, handler: manageHandler });
  const tools = Object.freeze([run_workflow, message_workflow, manage_workflows]);

  return {
    run_workflow,
    message_workflow,
    manage_workflows,
    tools,
    register(registry: ToolRegistry, regOpts?: { overwrite?: boolean }): ToolRegistry {
      for (const t of tools) {
        registry.register(t.definition, t.handler, regOpts);
      }
      return registry;
    },
  };
}
