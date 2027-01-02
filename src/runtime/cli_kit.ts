/**
 * Shared in-process virtual CLI lexical kit (`cli_kit`) for `power-loop` SDK shells
 * (used by Design 297 `agent_ctl` and future Design 298 `workflow_ctl`).
 *
 * Security contract:
 * - Pure in-process lexical tokenization; NEVER invokes `/bin/sh` or any subprocess.
 * - Enforces byte and token ceilings (`maxCommandBytes=8192`, `maxTokens=128`).
 * - Rejects unquoted bare shell operators (`&&`, `||`, `;`, `|`, bare `` ` ``, bare `$(`)
 *   ONLY outside quotes; single/double-quoted arguments (including Markdown backticks and `&&`)
 *   and separate `input` bodies pass through verbatim without false positives.
 */

export const DEFAULT_MAX_CLI_COMMAND_BYTES = 8192;
export const DEFAULT_MAX_CLI_TOKENS = 128;

export class VirtualCliError extends Error {
  readonly code: string;

  constructor(code: string, message: string) {
    super(message);
    this.name = "VirtualCliError";
    this.code = code;
  }
}

export interface TokenizeOptions {
  toolName?: string;
  maxBytes?: number;
  maxTokens?: number;
  maxBytesHint?: string;
}

/**
 * Pure lexical `shlex`-like tokenizer with strict unquoted shell-operator guard.
 */
export function tokenizeVirtualCli(command: string, options: TokenizeOptions = {}): string[] {
  const toolName = options.toolName ?? "agent_ctl";
  const maxBytes = options.maxBytes ?? DEFAULT_MAX_CLI_COMMAND_BYTES;
  const maxTokens = options.maxTokens ?? DEFAULT_MAX_CLI_TOKENS;
  const maxBytesHint =
    options.maxBytesHint ?? "Put long task text in the 'input' parameter or use '--task-file'.";

  if (typeof command !== "string") {
    throw new VirtualCliError("invalid_command", `${toolName}: command must be a string`);
  }
  const byteLen = Buffer.byteLength(command, "utf8");
  if (byteLen > maxBytes) {
    throw new VirtualCliError(
      "command_too_long",
      `${toolName}: command exceeds ${maxBytes} bytes (got ${byteLen} bytes). ${maxBytesHint}`,
    );
  }

  const shellOpError = (op: string): VirtualCliError =>
    new VirtualCliError(
      "shell_operator_forbidden",
      `${toolName} is an in-process single-command tool (not a shell) and does not accept unquoted '${op}'. ` +
        `To run commands in parallel, issue multiple ${toolName} tool calls in the same turn; ` +
        `if '${op}' is literal text inside an argument, wrap the argument in quotes or pass it via the 'input' parameter.`,
    );

  const tokens: string[] = [];
  let buf = "";
  let hasToken = false;
  let quote: "'" | '"' | null = null;

  const pushToken = (): void => {
    if (!hasToken) return;
    tokens.push(buf);
    buf = "";
    hasToken = false;
    if (tokens.length > maxTokens) {
      throw new VirtualCliError(
        "too_many_tokens",
        `${toolName}: command exceeds maximum of ${maxTokens} tokens.`,
      );
    }
  };

  for (let i = 0; i < command.length; i++) {
    const ch = command[i]!;
    if (quote === "'") {
      if (ch === "'") {
        quote = null;
      } else {
        buf += ch;
      }
      continue;
    }
    if (quote === '"') {
      if (ch === '"') {
        quote = null;
      } else if (ch === "\\") {
        const next = command[i + 1];
        if (next === undefined) {
          throw new VirtualCliError("unclosed_quote", `${toolName}: unclosed double quote in command.`);
        }
        if (next === '"' || next === "\\") {
          buf += next;
          i += 1;
        } else {
          // Preserve backslash escapes like \n, \$, \` verbatim inside double quotes.
          buf += "\\" + next;
          i += 1;
        }
      } else {
        buf += ch;
      }
      continue;
    }

    // Outside quotes: check whitespace, quotes, escapes, and bare shell operators.
    if (ch === " " || ch === "\t" || ch === "\n" || ch === "\r") {
      pushToken();
      continue;
    }
    if (ch === "'" || ch === '"') {
      quote = ch;
      hasToken = true;
      continue;
    }
    if (ch === "\\") {
      const next = command[i + 1];
      if (next === undefined) {
        throw new VirtualCliError(
          "unterminated_escape",
          `${toolName}: trailing backslash at end of command.`,
        );
      }
      buf += next;
      hasToken = true;
      i += 1;
      continue;
    }

    // Unquoted bare shell operators MUST be rejected explicitly.
    if (ch === "&" && command[i + 1] === "&") {
      throw shellOpError("&&");
    }
    if (ch === "|" && command[i + 1] === "|") {
      throw shellOpError("||");
    }
    if (ch === "|") {
      throw shellOpError("|");
    }
    if (ch === ";") {
      throw shellOpError(";");
    }
    if (ch === "`") {
      throw shellOpError("`");
    }
    if (ch === "$" && command[i + 1] === "(") {
      throw shellOpError("$(");
    }

    buf += ch;
    hasToken = true;
  }

  if (quote !== null) {
    throw new VirtualCliError(
      "unclosed_quote",
      `${toolName}: unclosed ${quote === "'" ? "single" : "double"} quote in command.`,
    );
  }
  pushToken();
  return tokens;
}

export function levenshtein(a: string, b: string): number {
  const m = a.length;
  const n = b.length;
  if (m === 0) return n;
  if (n === 0) return m;
  // Optimal String Alignment (Damerau-Levenshtein with adjacent transposition cost = 1)
  // so common typos like `--rloe` -> `--role` or `rnu` -> `run` have distance 1.
  const dp: number[][] = Array.from({ length: m + 1 }, () => new Array<number>(n + 1).fill(0));
  for (let i = 0; i <= m; i++) dp[i]![0] = i;
  for (let j = 0; j <= n; j++) dp[0]![j] = j;
  for (let i = 1; i <= m; i++) {
    const ca = a.charCodeAt(i - 1);
    for (let j = 1; j <= n; j++) {
      const cb = b.charCodeAt(j - 1);
      const cost = ca === cb ? 0 : 1;
      let val = Math.min(dp[i - 1]![j]! + 1, dp[i]![j - 1]! + 1, dp[i - 1]![j - 1]! + cost);
      if (i > 1 && j > 1 && ca === b.charCodeAt(j - 2) && a.charCodeAt(i - 2) === cb) {
        val = Math.min(val, dp[i - 2]![j - 2]! + 1);
      }
      dp[i]![j] = val;
    }
  }
  return dp[m]![n]!;
}

export function suggestClosest(raw: string, candidates: Iterable<string>, maxDistance = 2): string | null {
  const needle = raw.toLowerCase();
  let best: string | null = null;
  let bestDist = maxDistance + 1;
  for (const cand of candidates) {
    const d = levenshtein(needle, cand.toLowerCase());
    if (d < bestDist || (d === bestDist && best !== null && cand < best)) {
      bestDist = d;
      best = cand;
    }
  }
  return bestDist <= maxDistance ? best : null;
}

export interface CliFlagSpec {
  /** Canonical flag name including leading dashes (e.g. `"--role"`, `"--bg"`). */
  readonly name: string;
  readonly type: "boolean" | "string" | "number";
  /** Multi-value string flag supporting repeated invocations (and comma-splitting unless `splitComma === false`). */
  readonly multi?: boolean;
  /** Whether a `multi` string flag splits values on commas (default `true`; set `false` for `--arg k=v`). */
  readonly splitComma?: boolean;
  readonly aliases?: readonly string[];
  readonly description?: string;
  readonly valueHint?: string;
}

export interface CliSubcommandSpec {
  readonly name: string;
  readonly summary: string;
  readonly usage: string;
  readonly aliases?: readonly string[];
  readonly flags?: readonly CliFlagSpec[];
  readonly examples?: readonly string[];
  readonly notes?: readonly string[];
}

export interface CliAppSpec {
  readonly toolName: string;
  readonly summary: string;
  readonly stripPrefixes?: readonly string[];
  readonly helpNameWidth?: number;
  readonly subcommands: readonly CliSubcommandSpec[];
}

export interface ParsedCliFlags {
  readonly flags: Record<string, string | number | boolean | string[]>;
  readonly positionals: string[];
  readonly hints: string[];
  readonly helpRequested: boolean;
}

/**
 * Parse subcommand argv against `CliFlagSpec[]`, normalizing aliases with 1-line hints,
 * supporting comma + repeated multi-value flags, and suggesting Levenshtein <= 2 fixes for typos.
 */
export function parseSubcommandFlags(
  argv: readonly string[],
  subSpec: CliSubcommandSpec,
  toolName: string,
): ParsedCliFlags {
  const canonicalByFlag = new Map<string, CliFlagSpec>();
  const aliasToCanonical = new Map<string, string>();
  const canonicalFlags: string[] = ["--help", "-h"];

  for (const f of subSpec.flags ?? []) {
    canonicalByFlag.set(f.name, f);
    canonicalFlags.push(f.name);
    for (const a of f.aliases ?? []) {
      canonicalByFlag.set(a, f);
      aliasToCanonical.set(a, f.name);
    }
  }

  const flags: Record<string, string | number | boolean | string[]> = {};
  const positionals: string[] = [];
  const hints: string[] = [];
  const seenHints = new Set<string>();
  let helpRequested = false;
  let afterDoubleDash = false;

  const addHint = (msg: string): void => {
    if (!seenHints.has(msg)) {
      seenHints.add(msg);
      hints.push(msg);
    }
  };

  const applyValue = (spec: CliFlagSpec, rawVal: string): void => {
    if (spec.type === "boolean") {
      const lower = rawVal.trim().toLowerCase();
      if (lower === "true" || lower === "1" || lower === "yes") {
        flags[spec.name] = true;
      } else if (lower === "false" || lower === "0" || lower === "no") {
        flags[spec.name] = false;
      } else {
        throw new VirtualCliError(
          "invalid_flag_value",
          `${toolName} ${subSpec.name}: flag '${spec.name}' expects a boolean (true/false), got '${rawVal}'.`,
        );
      }
      return;
    }
    if (spec.type === "number") {
      const trimmed = rawVal.trim();
      const n = Number(trimmed);
      if (trimmed === "" || !Number.isFinite(n)) {
        throw new VirtualCliError(
          "invalid_flag_value",
          `${toolName} ${subSpec.name}: flag '${spec.name}' expects a number, got '${rawVal}'.`,
        );
      }
      flags[spec.name] = n;
      return;
    }
    if (spec.multi) {
      const prev = Array.isArray(flags[spec.name]) ? (flags[spec.name] as string[]) : [];
      if (spec.splitComma === false) {
        flags[spec.name] = rawVal.length > 0 ? [...prev, rawVal] : prev;
      } else {
        const parts = rawVal
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean);
        flags[spec.name] = [...prev, ...parts];
      }
      return;
    }
    flags[spec.name] = rawVal;
  };

  for (let i = 0; i < argv.length; i++) {
    const tok = argv[i]!;
    if (afterDoubleDash) {
      positionals.push(tok);
      continue;
    }
    if (tok === "--") {
      afterDoubleDash = true;
      continue;
    }
    if (tok === "--help" || tok === "-h") {
      helpRequested = true;
      continue;
    }
    if (tok.startsWith("-") && tok.length > 1) {
      let flagName = tok;
      let inlineVal: string | undefined;
      const eqIdx = tok.indexOf("=");
      if (eqIdx > 0) {
        flagName = tok.slice(0, eqIdx);
        inlineVal = tok.slice(eqIdx + 1);
      }
      const spec = canonicalByFlag.get(flagName);
      if (!spec) {
        const suggestion = suggestClosest(flagName, canonicalFlags, 2);
        const example = subSpec.examples?.[0] ? ` Example: ${subSpec.examples[0]}` : "";
        const didYouMean = suggestion ? ` Did you mean '${suggestion}'?` : "";
        throw new VirtualCliError(
          "unknown_flag",
          `${toolName} ${subSpec.name}: unknown flag '${flagName}'.${didYouMean}${example} Run '${subSpec.name} --help' to see valid flags.`,
        );
      }
      const canon = aliasToCanonical.get(flagName);
      if (canon) {
        addHint(`Note: '${flagName}' is an alias for '${canon}'.`);
      }
      if (spec.type === "boolean") {
        if (inlineVal !== undefined) {
          applyValue(spec, inlineVal);
        } else {
          flags[spec.name] = true;
        }
      } else {
        if (inlineVal !== undefined) {
          applyValue(spec, inlineVal);
        } else {
          const next = argv[i + 1];
          if (next === undefined) {
            throw new VirtualCliError(
              "missing_flag_value",
              `${toolName} ${subSpec.name}: flag '${spec.name}' requires a value. Run '${subSpec.name} --help' for usage.`,
            );
          }
          i += 1;
          applyValue(spec, next);
        }
      }
      continue;
    }
    positionals.push(tok);
  }

  return { flags, positionals, hints, helpRequested };
}

export function resolveSubcommand(
  rawTokens: readonly string[],
  appSpec: CliAppSpec,
): {
  subcommand: CliSubcommandSpec | null;
  rest: string[];
  hints: string[];
  helpRequested: boolean;
} {
  const tokens = [...rawTokens];
  const hints: string[] = [];
  const stripSet = new Set([appSpec.toolName, ...(appSpec.stripPrefixes ?? [])].map((s) => s.toLowerCase()));
  if (tokens.length > 0 && stripSet.has(tokens[0]!.toLowerCase())) {
    tokens.shift();
  }
  if (tokens.length === 0) {
    return { subcommand: null, rest: [], hints, helpRequested: true };
  }
  const head = tokens[0]!;
  if (head === "--help" || head === "-h" || head === "help") {
    if (tokens.length >= 2) {
      const target = findSubcommand(tokens[1]!, appSpec);
      if (target) {
        return {
          subcommand: target.spec,
          rest: [],
          hints: target.hint ? [target.hint] : [],
          helpRequested: true,
        };
      }
    }
    return { subcommand: null, rest: [], hints, helpRequested: true };
  }

  const matched = findSubcommand(head, appSpec);
  if (!matched) {
    const canonicalNames = appSpec.subcommands.map((s) => s.name);
    const suggestion = suggestClosest(head, canonicalNames, 2);
    const didYouMean = suggestion ? ` Did you mean '${suggestion}'?` : "";
    const firstEx = appSpec.subcommands[0]?.examples?.[0];
    const exText = firstEx ? ` Example: ${firstEx}` : "";
    throw new VirtualCliError(
      "unknown_subcommand",
      `${appSpec.toolName}: unknown subcommand '${head}'.${didYouMean}${exText} Valid subcommands: ${appSpec.subcommands.map((s) => s.name).join(", ")}.`,
    );
  }
  if (matched.hint) hints.push(matched.hint);
  return { subcommand: matched.spec, rest: tokens.slice(1), hints, helpRequested: false };
}

function findSubcommand(
  raw: string,
  appSpec: CliAppSpec,
): { spec: CliSubcommandSpec; hint: string | null } | null {
  const lower = raw.toLowerCase();
  for (const s of appSpec.subcommands) {
    if (s.name.toLowerCase() === lower) {
      return { spec: s, hint: null };
    }
    for (const a of s.aliases ?? []) {
      if (a.toLowerCase() === lower) {
        return { spec: s, hint: `Note: '${raw}' is an alias for '${s.name}'.` };
      }
    }
  }
  return null;
}

export function renderCliHelp(appSpec: CliAppSpec, subSpec?: CliSubcommandSpec | null): string {
  if (subSpec) {
    const lines: string[] = [
      `${appSpec.toolName} ${subSpec.name} — ${subSpec.summary}`,
      `Usage: ${subSpec.usage}`,
    ];
    if (subSpec.aliases && subSpec.aliases.length > 0) {
      lines.push(`Aliases: ${subSpec.aliases.join(", ")}`);
    }
    if (subSpec.flags && subSpec.flags.length > 0) {
      lines.push("Flags:");
      for (const f of subSpec.flags) {
        const aliasStr = f.aliases && f.aliases.length > 0 ? ` (aliases: ${f.aliases.join(", ")})` : "";
        const valHint = f.type === "boolean" ? "" : ` <${f.valueHint ?? f.type}>`;
        lines.push(`  ${f.name}${valHint}${aliasStr} — ${f.description ?? ""}`);
      }
    }
    if (subSpec.notes && subSpec.notes.length > 0) {
      lines.push("Notes:");
      for (const n of subSpec.notes) lines.push(`  - ${n}`);
    }
    if (subSpec.examples && subSpec.examples.length > 0) {
      lines.push("Examples:");
      for (const ex of subSpec.examples) lines.push(`  ${ex}`);
    }
    return lines.join("\n");
  }

  const maxNameLen = appSpec.subcommands.reduce((m, s) => Math.max(m, s.name.length), 0);
  const colWidth = appSpec.helpNameWidth ?? Math.max(8, maxNameLen);
  const lines: string[] = [
    `${appSpec.toolName} — ${appSpec.summary}`,
    "Subcommands:",
    ...appSpec.subcommands.map((s) => `  ${s.name.padEnd(colWidth)} ${s.summary}`),
    `Run '<subcommand> --help' for detailed flags and examples.`,
  ];
  return lines.join("\n");
}
