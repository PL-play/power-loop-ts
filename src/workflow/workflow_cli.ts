import type { RegisteredTool, ToolDefinition, ToolHandler } from "../core/tools.js";
import {
  type CliAppSpec,
  parseSubcommandFlags,
  renderCliHelp,
  resolveSubcommand,
  tokenizeVirtualCli,
  VirtualCliError,
} from "../runtime/cli_kit.js";
import type { WorkflowManager } from "./workflow_manager.js";

export const WORKFLOW_CTL_SPEC: CliAppSpec = {
  toolName: "workflow_ctl",
  summary:
    "Manage deterministic YAML workflows (synchronous by default; issue multiple tool calls to run in parallel).",
  stripPrefixes: ["workflow"],
  helpNameWidth: 10,
  subcommands: [
    {
      name: "templates",
      summary: "List permitted workflow templates and effective tool/skill ceilings.",
      usage: "templates",
      examples: ["templates"],
    },
    {
      name: "syntax",
      summary: "Show concise YAML 1.2 workflow authoring reference card.",
      usage: "syntax",
      examples: ["syntax"],
    },
    {
      name: "check",
      summary: "Dry-run compile and validate a workflow template, file, or inline YAML (via 'input').",
      usage: "check [--template <name> | --file <path>] [--arg k=v ...] [--path a,b] [--input-text <text>]",
      aliases: ["validate"],
      flags: [
        {
          name: "--template",
          aliases: ["--tpl"],
          type: "string",
          valueHint: "name",
          description: "Pre-configured template name.",
        },
        {
          name: "--file",
          type: "string",
          valueHint: "path",
          description: "Workspace-relative .yaml/.yml file path.",
        },
        {
          name: "--arg",
          type: "string",
          multi: true,
          splitComma: false,
          valueHint: "k=v",
          description: "Input argument key=value (repeatable; preserves commas & JSON).",
        },
        {
          name: "--path",
          type: "string",
          multi: true,
          valueHint: "n1,n2",
          description: "Optional dependency-closed subset of job IDs.",
        },
        {
          name: "--input-text",
          type: "string",
          valueHint: "text",
          description: "Initial workflow input text.",
        },
      ],
      notes: ["To validate inline YAML, pass the YAML body in the separate 'input' parameter."],
      examples: ["check --template deploy --arg env=staging", "check --file workflows/pipeline.yaml"],
    },
    {
      name: "run",
      summary: "Run a workflow from template, workspace file, or inline YAML in 'input' (sync by default).",
      usage:
        "run [--template <name> | --file <path>] [--arg k=v ...] [--bg] [--timeout <sec>] [--note <text>]",
      aliases: ["create", "submit"],
      flags: [
        {
          name: "--template",
          aliases: ["--tpl"],
          type: "string",
          valueHint: "name",
          description: "Pre-configured template name.",
        },
        {
          name: "--file",
          type: "string",
          valueHint: "path",
          description: "Workspace-relative .yaml/.yml file path.",
        },
        {
          name: "--arg",
          type: "string",
          multi: true,
          splitComma: false,
          valueHint: "k=v",
          description: "Input argument key=value (repeatable; preserves commas & JSON).",
        },
        {
          name: "--path",
          type: "string",
          multi: true,
          valueHint: "n1,n2",
          description: "Optional dependency-closed subset of job IDs.",
        },
        {
          name: "--input-text",
          type: "string",
          valueHint: "text",
          description: "Initial workflow input text.",
        },
        {
          name: "--bg",
          aliases: ["--background"],
          type: "boolean",
          description: "Run asynchronously in background and return run_id immediately.",
        },
        {
          name: "--timeout",
          aliases: ["--timeout-s"],
          type: "number",
          valueHint: "sec",
          description: "Sync wait timeout in seconds (10..600, default 180).",
        },
        {
          name: "--note",
          type: "string",
          valueHint: "text",
          description: "Optional short label stored on this run.",
        },
      ],
      notes: [
        "Pass inline YAML in the separate 'input' parameter (no shell escaping needed).",
        "When --template or --file is used, the separate 'input' parameter is forwarded as workflow input text.",
      ],
      examples: [
        'run --template review --arg items=\'["a","b"]\' --arg note="hello, world"',
        "run --bg --file workflows/release.yaml",
      ],
    },
    {
      name: "send",
      summary:
        "Send to a running leaf node (non-blocking) or resume a finished workflow from a node (sync by default).",
      usage: "send [--steer] [--bg] [--timeout <sec>] [--node-session <sid>] <run_id> <node> <message>",
      flags: [
        {
          name: "--steer",
          type: "boolean",
          description: "Deliver as urgent steering message to an actively running leaf.",
        },
        {
          name: "--bg",
          aliases: ["--background"],
          type: "boolean",
          description: "For post-completion resume_run, return immediately without waiting.",
        },
        {
          name: "--timeout",
          aliases: ["--timeout-s"],
          type: "number",
          valueHint: "sec",
          description: "Sync wait timeout in seconds for resume_run (10..600).",
        },
        {
          name: "--node-session",
          type: "string",
          valueHint: "sid",
          description: "Leaf session_id to disambiguate foreach/loop instances.",
        },
      ],
      notes: ["Long message bodies may be passed via the separate 'input' parameter."],
      examples: [
        'send inp_abc123 draft "Tighten section 2 and cite metrics"',
        'send --steer inp_abc123 worker "Stop scanning docs/"',
      ],
    },
    {
      name: "ps",
      summary:
        "List workflows (active by default; --all includes history) or inspect a run's nodes & node_session_ids.",
      usage: "ps [--all] [<run_id>]",
      aliases: ["list", "status", "leaves"],
      flags: [{ name: "--all", type: "boolean", description: "Include completed/failed/cancelled runs." }],
      examples: ["ps", "ps --all", "ps inp_abc123"],
    },
    {
      name: "logs",
      summary: "Inspect recent messages of a workflow leaf node (or export JSONL inside workspace).",
      usage: "logs [--tail <n>] [--node-session <sid>] [--export-file <path>] <run_id> <node>",
      flags: [
        {
          name: "--tail",
          type: "number",
          valueHint: "n",
          description: "Recent message count (1..30, default 15).",
        },
        {
          name: "--node-session",
          type: "string",
          valueHint: "sid",
          description: "Leaf session_id to disambiguate foreach/loop instances.",
        },
        {
          name: "--export-file",
          type: "string",
          valueHint: "path",
          description: "Export JSONL to new workspace file (mode 0600; refuses overwrite).",
        },
      ],
      examples: [
        "logs inp_abc123 reviewer",
        "logs --tail 20 --export-file logs/rev.jsonl inp_abc123 reviewer",
      ],
    },
    {
      name: "wait",
      summary: "Wait for one, multiple, or all background workflows to settle.",
      usage: "wait [--any] [--timeout <sec>] [<run_id>...|all]",
      flags: [
        {
          name: "--any",
          type: "boolean",
          description:
            "Return as soon as any workflow settles (returns also_completed for concurrent races).",
        },
        {
          name: "--timeout",
          aliases: ["--timeout-s"],
          type: "number",
          valueHint: "sec",
          description: "Wait timeout in seconds (10..600).",
        },
      ],
      examples: ["wait all", "wait --any inp_abc123 inp_def456"],
    },
    {
      name: "kill",
      summary: "Cancel a workflow run (or a single node, or 'all' active workflows).",
      usage: "kill [--node <id>] [--node-session <sid>] [--reason <text>] <run_id|all>",
      aliases: ["cancel"],
      flags: [
        {
          name: "--node",
          type: "string",
          valueHint: "id",
          description: "Cancel only a specific node instead of the entire workflow.",
        },
        {
          name: "--node-session",
          type: "string",
          valueHint: "sid",
          description: "Cancel a specific leaf session_id.",
        },
        { name: "--reason", type: "string", valueHint: "text", description: "Cancellation reason." },
      ],
      examples: ["kill inp_abc123", "kill all"],
    },
  ],
};

export const WORKFLOW_CTL_DEFINITION: ToolDefinition = Object.freeze({
  name: "workflow_ctl",
  description: [
    "In-process deterministic YAML workflow CLI (NOT a shell; do not chain commands with &&, ||, ;, or |).",
    "Commands:",
    "  templates                                      List permitted templates & tool/skill ceilings",
    "  syntax                                         Print concise YAML 1.2 authoring reference",
    "  check [--template T | --file F] [--arg k=v]    Validate YAML & policy ceilings without running",
    "  run [--template T | --file F] [--bg] [--arg k=v]  Run workflow (sync by default; inline YAML in 'input')",
    "  send [--steer] [--bg] <run_id> <node> <msg>    Message running leaf or resume finished workflow",
    "  ps [--all] [<run_id>]                          List workflows or inspect per-node status & node_session_ids",
    "  logs [--tail N] [--export-file P] <run_id> <node>  Read or export leaf node messages",
    "  wait [--any] [--timeout S] [<run_id>...|all]   Wait for background workflow(s)",
    "  kill [--node N] [--reason R] <run_id|all>      Cancel workflow(s)",
    "Run '<cmd> --help' for all flags. Pass inline YAML or long message bodies in the 'input' parameter.",
  ].join("\n"),
  asyncCapable: true,
  backgroundAllowed: false,
  allowedRoles: ["main", "subagent"] as const,
  workflowCapability: "cli" as const,
  inputSchema: {
    type: "object",
    properties: {
      command: {
        type: "string",
        description:
          "Single workflow_ctl command line (e.g. 'syntax', 'check', 'run --template review', 'ps').",
      },
      input: {
        type: "string",
        description:
          "Optional inline YAML 1.2 body (for 'check'/'run' without --template/--file) or long text body (for 'send'/workflow input).",
      },
    },
    required: ["command"],
  },
  requiredParams: ["command"],
});

function parseArgPairs(rawArgs: unknown, subName: string): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  if (!Array.isArray(rawArgs)) return out;
  for (const item of rawArgs) {
    const entry = String(item);
    const eq = entry.indexOf("=");
    if (eq <= 0) {
      throw new VirtualCliError(
        "invalid_flag_value",
        `workflow_ctl ${subName}: --arg expects 'key=value', got '${entry}'.`,
      );
    }
    const key = entry.slice(0, eq).trim();
    const rawVal = entry.slice(eq + 1);
    if (!key) {
      throw new VirtualCliError(
        "invalid_flag_value",
        `workflow_ctl ${subName}: --arg key cannot be empty in '${entry}'.`,
      );
    }
    out[key] = parseTypedArgValue(rawVal);
  }
  return out;
}

function parseTypedArgValue(rawVal: string): unknown {
  const trimmed = rawVal.trim();
  if (trimmed === "true") return true;
  if (trimmed === "false") return false;
  if (trimmed === "null") return null;
  if (/^-?\d+(?:\.\d+)?$/.test(trimmed)) {
    const n = Number(trimmed);
    if (Number.isFinite(n)) return n;
  }
  if (
    (trimmed.startsWith("[") && trimmed.endsWith("]")) ||
    (trimmed.startsWith("{") && trimmed.endsWith("}"))
  ) {
    try {
      return JSON.parse(trimmed);
    } catch {
      return rawVal;
    }
  }
  return rawVal;
}

function extractWorkflowSourceFromFlags(
  flags: Record<string, string | number | boolean | string[]>,
  positionals: readonly string[],
  extraInput: string,
): {
  template: string | null;
  file: string | null;
  yaml: string | null;
  input: string | null;
} {
  let template = typeof flags["--template"] === "string" ? flags["--template"].trim() || null : null;
  let file = typeof flags["--file"] === "string" ? flags["--file"].trim() || null : null;
  if (!template && !file && positionals.length > 0) {
    const first = positionals[0]!.trim();
    if (first.endsWith(".yaml") || first.endsWith(".yml")) {
      file = first;
    } else if (first) {
      template = first;
    }
  }
  const inputTextFlag = typeof flags["--input-text"] === "string" ? flags["--input-text"] : null;
  if (!template && !file) {
    return {
      template: null,
      file: null,
      yaml: extraInput.trim() ? extraInput : null,
      input: inputTextFlag,
    };
  }
  const combinedInput = [inputTextFlag?.trim(), extraInput.trim()].filter(Boolean).join("\n\n") || null;
  return {
    template,
    file,
    yaml: null,
    input: combinedInput,
  };
}

export interface ExecuteWorkflowCliContext {
  // Reserved for future sandbox UDS passthrough metadata.
  readonly source?: string;
}

/**
 * Decoupled pure argv execution entrypoint for `workflow_ctl` (Design 299 / Spec 09 §4.2).
 */
export async function executeWorkflowCli(
  argv: readonly string[],
  input: string | null | undefined,
  manager: WorkflowManager,
  _ctx: ExecuteWorkflowCliContext = {},
): Promise<Record<string, unknown> | string> {
  const resolved = resolveSubcommand(argv, WORKFLOW_CTL_SPEC);
  if (resolved.helpRequested || !resolved.subcommand) {
    return renderCliHelp(WORKFLOW_CTL_SPEC, resolved.subcommand);
  }

  const sub = resolved.subcommand;
  const parsed = parseSubcommandFlags(resolved.rest, sub, WORKFLOW_CTL_SPEC.toolName);
  if (parsed.helpRequested) {
    return renderCliHelp(WORKFLOW_CTL_SPEC, sub);
  }

  const hints = [...resolved.hints, ...parsed.hints];
  const attachHints = (payload: Record<string, unknown>): Record<string, unknown> =>
    hints.length > 0 ? { ...payload, hints } : payload;

  const extraInput = typeof input === "string" ? input : "";

  switch (sub.name) {
    case "templates": {
      if (parsed.positionals.length > 0) {
        throw new VirtualCliError("unexpected_args", "workflow_ctl templates takes no positional arguments.");
      }
      return attachHints(await manager.templates());
    }
    case "syntax": {
      if (parsed.positionals.length > 0) {
        throw new VirtualCliError("unexpected_args", "workflow_ctl syntax takes no positional arguments.");
      }
      return attachHints(manager.syntax());
    }
    case "check": {
      const src = extractWorkflowSourceFromFlags(parsed.flags, parsed.positionals, extraInput);
      const argsObj = parseArgPairs(parsed.flags["--arg"], "check");
      const pathOpt = Array.isArray(parsed.flags["--path"]) ? (parsed.flags["--path"] as string[]) : null;
      return attachHints(
        await manager.check({
          template: src.template,
          file: src.file,
          yaml: src.yaml,
          args: argsObj,
          input: src.input,
          path: pathOpt,
        }),
      );
    }
    case "run": {
      const src = extractWorkflowSourceFromFlags(parsed.flags, parsed.positionals, extraInput);
      const argsObj = parseArgPairs(parsed.flags["--arg"], "run");
      const pathOpt = Array.isArray(parsed.flags["--path"]) ? (parsed.flags["--path"] as string[]) : null;
      return attachHints(
        await manager.run({
          template: src.template,
          file: src.file,
          yaml: src.yaml,
          args: argsObj,
          input: src.input,
          path: pathOpt,
          background: typeof parsed.flags["--bg"] === "boolean" ? parsed.flags["--bg"] : undefined,
          timeoutS: typeof parsed.flags["--timeout"] === "number" ? parsed.flags["--timeout"] : null,
          note: typeof parsed.flags["--note"] === "string" ? parsed.flags["--note"] : null,
        }),
      );
    }
    case "send": {
      const runId = parsed.positionals[0]?.trim() ?? "";
      const node = parsed.positionals[1]?.trim() ?? "";
      if (!runId || !node) {
        throw new VirtualCliError(
          "missing_args",
          "workflow_ctl send requires <run_id> <node> <message>. Run 'send --help'.",
        );
      }
      const posMsg = parsed.positionals.slice(2).join(" ").trim();
      const msg = [posMsg, extraInput.trim()].filter(Boolean).join("\n\n");
      if (!msg) {
        throw new VirtualCliError(
          "missing_message",
          "workflow_ctl send requires a non-empty message (positional or 'input').",
        );
      }
      return attachHints(
        await manager.send({
          runId,
          node,
          message: msg,
          nodeSessionId:
            typeof parsed.flags["--node-session"] === "string" ? parsed.flags["--node-session"] : null,
          steer: parsed.flags["--steer"] === true,
          background: typeof parsed.flags["--bg"] === "boolean" ? parsed.flags["--bg"] : undefined,
          timeoutS: typeof parsed.flags["--timeout"] === "number" ? parsed.flags["--timeout"] : null,
        }),
      );
    }
    case "ps": {
      const runId = parsed.positionals[0]?.trim() || null;
      return attachHints(
        await manager.ps({
          runId,
          all: parsed.flags["--all"] === true,
        }),
      );
    }
    case "logs": {
      const runId = parsed.positionals[0]?.trim() ?? "";
      const node = parsed.positionals[1]?.trim() || null;
      const nodeSessionId =
        typeof parsed.flags["--node-session"] === "string" ? parsed.flags["--node-session"] : null;
      if (!runId || (!node && !nodeSessionId)) {
        throw new VirtualCliError(
          "missing_args",
          "workflow_ctl logs requires <run_id> <node> (or --node-session <sid>). Run 'logs --help'.",
        );
      }
      return attachHints(
        await manager.logs({
          runId,
          node,
          nodeSessionId,
          tail: typeof parsed.flags["--tail"] === "number" ? parsed.flags["--tail"] : undefined,
          exportFile:
            typeof parsed.flags["--export-file"] === "string" ? parsed.flags["--export-file"] : null,
        }),
      );
    }
    case "wait": {
      const targets = parsed.positionals.length > 0 ? parsed.positionals : ["all"];
      return attachHints(
        await manager.wait({
          runIds: targets,
          mode: parsed.flags["--any"] === true ? "any" : "all",
          timeoutS: typeof parsed.flags["--timeout"] === "number" ? parsed.flags["--timeout"] : null,
        }),
      );
    }
    case "kill": {
      const runId = parsed.positionals[0]?.trim() ?? "";
      if (!runId) {
        throw new VirtualCliError(
          "missing_target",
          "workflow_ctl kill requires <run_id|all>. Run 'kill --help'.",
        );
      }
      return attachHints(
        await manager.kill({
          runId,
          node: typeof parsed.flags["--node"] === "string" ? parsed.flags["--node"] : null,
          nodeSessionId:
            typeof parsed.flags["--node-session"] === "string" ? parsed.flags["--node-session"] : null,
          reason: typeof parsed.flags["--reason"] === "string" ? parsed.flags["--reason"] : null,
        }),
      );
    }
    default:
      throw new VirtualCliError("unknown_subcommand", `workflow_ctl: unsupported subcommand '${sub.name}'`);
  }
}

export interface WorkflowCliToolOptions {
  readonly descriptionSuffix?: string;
}

/**
 * Official in-process virtual CLI tool `workflow_ctl(command, input?)` (Design 299 / Spec 09 §4.2).
 */
export function createWorkflowCliTool(
  manager: WorkflowManager,
  options: WorkflowCliToolOptions = {},
): RegisteredTool {
  const definition: ToolDefinition = options.descriptionSuffix
    ? Object.freeze({
        ...WORKFLOW_CTL_DEFINITION,
        description: `${WORKFLOW_CTL_DEFINITION.description}\n\n${options.descriptionSuffix.trim()}`,
      })
    : WORKFLOW_CTL_DEFINITION;
  const handler: ToolHandler = async (args) => {
    const command = typeof args.command === "string" ? args.command : "";
    const input = typeof args.input === "string" ? args.input : null;
    const argv = tokenizeVirtualCli(command, {
      toolName: "workflow_ctl",
      maxBytesHint: "Put long YAML or text in the 'input' parameter or use '--file'.",
    });
    return executeWorkflowCli(argv, input, manager);
  };
  return Object.freeze({ definition, handler });
}
