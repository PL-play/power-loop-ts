import { RuntimeRequestError } from "../canonical/errors.js";
import type { RegisteredTool, ToolDefinition, ToolHandler } from "../core/tools.js";
import {
  type CliAppSpec,
  parseSubcommandFlags,
  renderCliHelp,
  resolveSubcommand,
  tokenizeVirtualCli,
  VirtualCliError,
} from "./cli_kit.js";
import type { SubagentManager } from "./subagent_manager.js";

export const AGENT_CTL_SPEC: CliAppSpec = {
  toolName: "agent_ctl",
  summary: "Manage child subagents (synchronous by default; issue multiple tool calls to run in parallel).",
  stripPrefixes: ["subagent"],
  subcommands: [
    {
      name: "roles",
      summary: "List available pre-defined subagent roles and ad-hoc tool/skill ceilings.",
      usage: "roles",
      examples: ["roles"],
    },
    {
      name: "run",
      summary: "Spawn and run a subagent (sync by default; pass --bg for background).",
      usage: "run [--role <role>] [--name <name>] [--read-only] [--bg] [--timeout <sec>] [flags...] <task>",
      flags: [
        {
          name: "--role",
          aliases: ["--def"],
          type: "string",
          valueHint: "role",
          description: "Pre-defined specialist role.",
        },
        {
          name: "--name",
          type: "string",
          valueHint: "name",
          description: "Readable unique name for this child.",
        },
        {
          name: "--read-only",
          aliases: ["--ro"],
          type: "boolean",
          description: "Enforce strict read-only mode.",
        },
        {
          name: "--bg",
          aliases: ["--background"],
          type: "boolean",
          description: "Run asynchronously in background.",
        },
        {
          name: "--timeout",
          aliases: ["--timeout-s"],
          type: "number",
          valueHint: "sec",
          description: "Sync wait timeout in seconds (10..600, default 180).",
        },
        {
          name: "--effort",
          type: "string",
          valueHint: "level",
          description: "Reasoning effort (none|minimal|low|medium|high|xhigh).",
        },
        {
          name: "--task-file",
          type: "string",
          valueHint: "path",
          description: "Read task prompt from workspace/read-only file (<= 64 KiB).",
        },
        {
          name: "--tools",
          type: "string",
          multi: true,
          valueHint: "t1,t2",
          description: "Tool allowlist (comma-separated or repeated).",
        },
        {
          name: "--skills",
          type: "string",
          multi: true,
          valueHint: "s1,s2",
          description: "Skill allowlist (comma-separated or repeated).",
        },
        {
          name: "--system-prompt",
          type: "string",
          valueHint: "text",
          description: "Custom system prompt for ad-hoc subagent.",
        },
        {
          name: "--max-rounds",
          type: "number",
          valueHint: "n",
          description: "Max LLM rounds for the subagent.",
        },
        { name: "--model", type: "string", valueHint: "model", description: "Model override." },
      ],
      notes: [
        "Pass long/multiline task text via the separate 'input' parameter or '--task-file'.",
        "Run multiple subagents in parallel by issuing multiple agent_ctl tool calls in the same turn.",
      ],
      examples: [
        'run --role research --read-only "Inspect auth middleware"',
        'run --name worker1 --bg --timeout 180 "Implement unit tests"',
      ],
    },
    {
      name: "send",
      summary: "Send a follow-up/steering message to a child subagent or 'parent'.",
      usage: "send [--steer] [--bg] [--timeout <sec>] <target|parent> <message>",
      flags: [
        {
          name: "--steer",
          type: "boolean",
          description: "Deliver as urgent steering message to a running child.",
        },
        {
          name: "--bg",
          aliases: ["--background"],
          type: "boolean",
          description: "Send without waiting synchronously for reply.",
        },
        {
          name: "--timeout",
          aliases: ["--timeout-s"],
          type: "number",
          valueHint: "sec",
          description: "Sync wait timeout in seconds (10..600).",
        },
      ],
      notes: ["Long message bodies may be passed via the separate 'input' parameter."],
      examples: ['send worker1 "Also cover edge case X"', 'send --steer worker1 "Stop and switch to plan B"'],
    },
    {
      name: "ps",
      summary: "List active/idle child subagents.",
      usage: "ps [--tree] [--all]",
      aliases: ["list"],
      flags: [
        { name: "--tree", type: "boolean", description: "Show nested descendant subtree." },
        { name: "--all", type: "boolean", description: "Include closed subagents." },
      ],
      examples: ["ps", "ps --tree --all"],
    },
    {
      name: "logs",
      summary: "Inspect a subagent's state, todo, timers, children, and recent messages.",
      usage: "logs [--tail <n>] <target>",
      aliases: ["status"],
      flags: [
        {
          name: "--tail",
          type: "number",
          valueHint: "n",
          description: "Number of recent messages to display (default 10).",
        },
      ],
      examples: ["logs worker1", "logs --tail 20 worker1"],
    },
    {
      name: "wait",
      summary: "Wait for one, multiple, or all background subagents to settle.",
      usage: "wait [--any] [--timeout <sec>] <target...|all>",
      flags: [
        {
          name: "--any",
          type: "boolean",
          description: "Return as soon as any target settles (returns also_completed for concurrent races).",
        },
        {
          name: "--timeout",
          aliases: ["--timeout-s"],
          type: "number",
          valueHint: "sec",
          description: "Wait timeout in seconds (10..600).",
        },
      ],
      examples: ["wait all", "wait --any worker1 worker2"],
    },
    {
      name: "kill",
      summary: "Cascade-cancel and close a subagent (or 'all' direct children).",
      usage: "kill <target|all>",
      aliases: ["cancel", "close"],
      examples: ["kill worker1", "kill all"],
    },
  ],
};

export const LEAF_AGENT_CTL_SPEC: CliAppSpec = {
  toolName: "agent_ctl",
  summary: "Leaf subagent communication (max agent depth reached: spawning/managing children is disabled).",
  stripPrefixes: ["subagent"],
  subcommands: [
    {
      name: "send",
      summary: "Send an asynchronous message/question to 'parent' (only when running in background).",
      usage: "send [--steer] [--bg] parent <message>",
      flags: [
        { name: "--steer", type: "boolean", description: "Deliver as urgent message to parent." },
        {
          name: "--bg",
          aliases: ["--background"],
          type: "boolean",
          description: "Send asynchronously (default for parent).",
        },
      ],
      notes: [
        "Only 'send parent' is permitted at maximum agent depth.",
        "If your parent is waiting synchronously, put your answer directly in your final response instead.",
      ],
      examples: ['send parent "Need clarification on API schema"'],
    },
  ],
};

export const AGENT_CTL_DEFINITION: ToolDefinition = Object.freeze({
  name: "agent_ctl",
  description: [
    "In-process subagent manager CLI (NOT a shell; do not chain commands with &&, ||, ;, or |).",
    "Commands:",
    "  roles                                  List pre-defined roles & ad-hoc ceilings",
    "  run [--role R] [--name N] [--read-only] [--bg] <task>  Run a subagent (sync by default)",
    "  send [--steer] [--bg] <target|parent> <msg>            Continue/steer a child or message parent",
    "  ps [--tree] [--all]                    Show child subagent table",
    "  logs [--tail N] <target>               Inspect state, todo, timers & recent messages",
    "  wait [--any] [--timeout S] <target|all>  Wait for background subagent(s)",
    "  kill <target|all>                      Cancel & close subagent subtree",
    "Run '<cmd> --help' for all flags (--tools/--skills/--task-file/--effort/--max-rounds/--model). Put long text in 'input'.",
  ].join("\n"),
  asyncCapable: true,
  backgroundAllowed: false,
  allowedRoles: ["main", "subagent"] as const,
  subagentCapability: "cli" as const,
  inputSchema: {
    type: "object",
    properties: {
      command: {
        type: "string",
        description: "Single agent_ctl command line (e.g. 'roles', 'run --role research \"...\"', 'ps').",
      },
      input: {
        type: "string",
        description: "Optional long or multiline body for 'run' (task) or 'send' (message).",
      },
    },
    required: ["command"],
  },
  requiredParams: ["command"],
});

/**
 * Distinct immutable ToolDefinition used by RuntimeWorker when `agentDepth >= maxAgentDepth`
 * (Design 297 §4.2.4 — never mutates frozen AGENT_CTL_DEFINITION in place).
 */
export const LEAF_AGENT_CTL_DEFINITION: ToolDefinition = Object.freeze({
  name: "agent_ctl",
  description: [
    "Leaf subagent communication CLI (max agent depth reached; spawning/managing children is disabled).",
    "Allowed command:",
    "  send parent <message>   Send an async message/question to your parent (when running in background)",
    "Run 'send --help' for usage. Put long text in 'input'.",
  ].join("\n"),
  asyncCapable: true,
  backgroundAllowed: false,
  allowedRoles: ["subagent"] as const,
  subagentCapability: "cli" as const,
  inputSchema: {
    type: "object",
    properties: {
      command: {
        type: "string",
        description: "Allowed leaf command: 'send parent <message>' or '--help'.",
      },
      input: {
        type: "string",
        description: "Optional long or multiline message body for 'send parent'.",
      },
    },
    required: ["command"],
  },
  requiredParams: ["command"],
});

export interface ExecuteSubagentCliContext {
  leafOnly?: boolean;
}

/**
 * Decoupled pure argv execution entrypoint for `agent_ctl` (Design 297 §5.2).
 * Separated from tool registration so future sandbox UDS passthrough clients bind 1:1.
 */
export async function executeSubagentCli(
  argv: readonly string[],
  input: string | null | undefined,
  manager: SubagentManager,
  ctx: ExecuteSubagentCliContext = {},
): Promise<Record<string, unknown> | string> {
  const leafOnly = ctx.leafOnly === true;
  const spec = leafOnly ? LEAF_AGENT_CTL_SPEC : AGENT_CTL_SPEC;

  // In leafOnly mode, explicitly reject forbidden non-send subcommands with a clear depth-limit error
  if (leafOnly) {
    const cleaned = [...argv];
    if (
      cleaned.length > 0 &&
      (cleaned[0]!.toLowerCase() === "agent_ctl" || cleaned[0]!.toLowerCase() === "subagent")
    ) {
      cleaned.shift();
    }
    const head = cleaned[0]?.toLowerCase() ?? "";
    if (head && head !== "send" && head !== "--help" && head !== "-h" && head !== "help") {
      const knownNonLeaf = new Set([
        "roles",
        "run",
        "ps",
        "list",
        "logs",
        "status",
        "wait",
        "kill",
        "cancel",
        "close",
      ]);
      if (knownNonLeaf.has(head)) {
        throw new RuntimeRequestError(
          "forbidden",
          `agent_ctl '${head}' is disabled at maximum agent depth; only 'send parent <message>' is allowed.`,
        );
      }
    }
  }

  const resolved = resolveSubcommand(argv, spec);
  if (resolved.helpRequested || !resolved.subcommand) {
    return renderCliHelp(spec, resolved.subcommand);
  }

  const sub = resolved.subcommand;
  const parsed = parseSubcommandFlags(resolved.rest, sub, spec.toolName);
  if (parsed.helpRequested) {
    return renderCliHelp(spec, sub);
  }

  const hints = [...resolved.hints, ...parsed.hints];
  const attachHints = (payload: Record<string, unknown>): Record<string, unknown> =>
    hints.length > 0 ? { ...payload, hints } : payload;

  const extraInput = typeof input === "string" ? input : "";

  switch (sub.name) {
    case "roles": {
      if (parsed.positionals.length > 0) {
        throw new VirtualCliError("unexpected_args", "agent_ctl roles takes no positional arguments.");
      }
      return attachHints(await manager.roles());
    }
    case "run": {
      const taskFile = typeof parsed.flags["--task-file"] === "string" ? parsed.flags["--task-file"] : null;
      const posTask = parsed.positionals.join(" ").trim();
      const combinedTask = [posTask, extraInput.trim()].filter(Boolean).join("\n\n") || null;
      const res = await manager.run({
        task: combinedTask,
        taskFile,
        role: typeof parsed.flags["--role"] === "string" ? parsed.flags["--role"] : null,
        name: typeof parsed.flags["--name"] === "string" ? parsed.flags["--name"] : null,
        readOnly: parsed.flags["--read-only"] === true,
        background: parsed.flags["--bg"] === true,
        timeoutS: typeof parsed.flags["--timeout"] === "number" ? parsed.flags["--timeout"] : null,
        effort: typeof parsed.flags["--effort"] === "string" ? parsed.flags["--effort"] : null,
        tools: Array.isArray(parsed.flags["--tools"]) ? (parsed.flags["--tools"] as string[]) : null,
        skills: Array.isArray(parsed.flags["--skills"]) ? (parsed.flags["--skills"] as string[]) : null,
        systemPrompt:
          typeof parsed.flags["--system-prompt"] === "string" ? parsed.flags["--system-prompt"] : null,
        maxRounds: typeof parsed.flags["--max-rounds"] === "number" ? parsed.flags["--max-rounds"] : null,
        model: typeof parsed.flags["--model"] === "string" ? parsed.flags["--model"] : null,
      });
      return attachHints(res);
    }
    case "send": {
      const to = parsed.positionals[0]?.trim() ?? "";
      if (!to) {
        throw new VirtualCliError(
          "missing_target",
          "agent_ctl send requires <target|parent> <message>. Run 'send --help'.",
        );
      }
      if (leafOnly && to.toLowerCase() !== "parent") {
        throw new RuntimeRequestError(
          "forbidden",
          `agent_ctl send target '${to}' is forbidden at maximum agent depth; only 'send parent <message>' is allowed.`,
        );
      }
      const posMsg = parsed.positionals.slice(1).join(" ").trim();
      const msg = [posMsg, extraInput.trim()].filter(Boolean).join("\n\n");
      if (!msg) {
        throw new VirtualCliError(
          "missing_message",
          "agent_ctl send requires a non-empty message (positional or 'input').",
        );
      }
      const res = await manager.send({
        to,
        message: msg,
        steer: parsed.flags["--steer"] === true,
        background: parsed.flags["--bg"] === true,
        timeoutS: typeof parsed.flags["--timeout"] === "number" ? parsed.flags["--timeout"] : null,
      });
      return attachHints(res);
    }
    case "ps": {
      if (parsed.positionals.length > 0) {
        throw new VirtualCliError("unexpected_args", "agent_ctl ps takes no positional arguments.");
      }
      return attachHints(
        await manager.ps({
          tree: parsed.flags["--tree"] === true,
          all: parsed.flags["--all"] === true,
        }),
      );
    }
    case "logs": {
      const target = parsed.positionals[0]?.trim() ?? "";
      if (!target) {
        throw new VirtualCliError("missing_target", "agent_ctl logs requires <target>. Run 'logs --help'.");
      }
      return attachHints(
        await manager.logs({
          target,
          tail: typeof parsed.flags["--tail"] === "number" ? parsed.flags["--tail"] : undefined,
        }),
      );
    }
    case "wait": {
      const targets = parsed.positionals.length > 0 ? parsed.positionals : ["all"];
      return attachHints(
        await manager.wait({
          targets,
          mode: parsed.flags["--any"] === true ? "any" : "all",
          timeoutS: typeof parsed.flags["--timeout"] === "number" ? parsed.flags["--timeout"] : null,
        }),
      );
    }
    case "kill": {
      const target = parsed.positionals[0]?.trim() ?? "";
      if (!target) {
        throw new VirtualCliError(
          "missing_target",
          "agent_ctl kill requires <target|all>. Run 'kill --help'.",
        );
      }
      return attachHints(await manager.kill({ target }));
    }
    default:
      throw new VirtualCliError("unknown_subcommand", `agent_ctl: unsupported subcommand '${sub.name}'`);
  }
}

export interface SubagentCliToolOptions {
  leafOnly?: boolean;
}

/**
 * Wraps an existing `agent_ctl` tool handler with leaf-depth enforcement so `RuntimeWorker`
 * can swap `AGENT_CTL_DEFINITION` -> `LEAF_AGENT_CTL_DEFINITION` without mutating any frozen object.
 */
export function wrapLeafAgentCliHandler(inner: ToolHandler): ToolHandler {
  return async (args) => {
    const command = typeof args.command === "string" ? args.command : "";
    const tokens = tokenizeVirtualCli(command, { toolName: "agent_ctl" });
    const cleaned = [...tokens];
    if (
      cleaned.length > 0 &&
      (cleaned[0]!.toLowerCase() === "agent_ctl" || cleaned[0]!.toLowerCase() === "subagent")
    ) {
      cleaned.shift();
    }
    const head = cleaned[0]?.toLowerCase() ?? "";
    if (!head || head === "--help" || head === "-h" || head === "help") {
      if (head === "help" && cleaned[1]?.toLowerCase() === "send") {
        return renderCliHelp(LEAF_AGENT_CTL_SPEC, LEAF_AGENT_CTL_SPEC.subcommands[0]);
      }
      return renderCliHelp(LEAF_AGENT_CTL_SPEC);
    }
    if (head !== "send") {
      const knownNonLeaf = new Set([
        "roles",
        "run",
        "ps",
        "list",
        "logs",
        "status",
        "wait",
        "kill",
        "cancel",
        "close",
      ]);
      if (knownNonLeaf.has(head)) {
        throw new RuntimeRequestError(
          "forbidden",
          `agent_ctl '${head}' is disabled at maximum agent depth; only 'send parent <message>' is allowed.`,
        );
      }
      // Unknown/misspelled subcommand: delegate to resolveSubcommand for typo suggestion (e.g. 'sned' -> 'send')
      resolveSubcommand(cleaned, LEAF_AGENT_CTL_SPEC);
    }
    const rest = cleaned.slice(1);
    const parsed = parseSubcommandFlags(rest, LEAF_AGENT_CTL_SPEC.subcommands[0]!, "agent_ctl");
    if (parsed.helpRequested) {
      return renderCliHelp(LEAF_AGENT_CTL_SPEC, LEAF_AGENT_CTL_SPEC.subcommands[0]);
    }
    const to = parsed.positionals[0]?.trim().toLowerCase() ?? "";
    if (to !== "parent") {
      throw new RuntimeRequestError(
        "forbidden",
        `agent_ctl send target '${parsed.positionals[0] ?? ""}' is forbidden at maximum agent depth; only 'send parent <message>' is allowed.`,
      );
    }
    return inner(args);
  };
}

/**
 * Official in-process virtual CLI tool `agent_ctl(command, input?)` (Design 297 §5.2).
 */
export function createSubagentCliTool(
  manager: SubagentManager,
  options: SubagentCliToolOptions = {},
): RegisteredTool {
  const leafOnly = options.leafOnly === true;
  const definition = leafOnly ? LEAF_AGENT_CTL_DEFINITION : AGENT_CTL_DEFINITION;
  const handler: ToolHandler = async (args) => {
    const command = typeof args.command === "string" ? args.command : "";
    const input = typeof args.input === "string" ? args.input : null;
    const argv = tokenizeVirtualCli(command, { toolName: "agent_ctl" });
    return executeSubagentCli(argv, input, manager, { leafOnly });
  };
  return Object.freeze({ definition, handler });
}
