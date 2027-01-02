import * as path from "node:path";

export const CATEGORIES = ["package_install", "download", "pipe_to_shell", "daemon"] as const;
export type CommandCategory = (typeof CATEGORIES)[number];

export interface DenyPattern {
  readonly name: string;
  readonly pattern: string;
  readonly reason: string;
}

export const DEFAULT_DENY_PROGRAMS: ReadonlySet<string> = new Set([
  "sudo",
  "su",
  "shutdown",
  "reboot",
  "halt",
  "poweroff",
  "mkfs",
  "diskutil",
  "dd",
]);

export const DEFAULT_DENY_PATTERNS: readonly DenyPattern[] = [
  {
    name: "rm_rf_system",
    pattern:
      "\\brm[ \\t]+" +
      "(?:(?:-[a-z]+|--[a-z0-9-]+)[ \\t]+)*" +
      "(?:-[a-z]*[rf][a-z]*|--(?:recursive|force|no-preserve-root))[ \\t]+" +
      "(?:(?:[^\\s;&|()'\"`]+|'[^']*'|\"[^\"]*\")[ \\t]+)*" +
      "[\"']?(?:/+(?:\\*|\\s|$|[\"'])" +
      "|~(?:/|\\s|$|[\"'])" +
      "|\\$home(?:/|\\s|$|[\"'])|\\$\\{home\\}" +
      "|/+(?:bin|boot|dev|etc|home|lib|lib64|opt|proc|root|run|sbin|srv|sys|usr|var)(?:/|\\s|$|[\"']))",
    reason: "refusing recursive deletion of a root/home/system path",
  },
  {
    name: "raw_device_redirect",
    pattern: ">\\s*/dev/(sd|disk|rdisk|nvme|zero|mem)",
    reason: "refusing redirection to raw device paths",
  },
];

export const DEFAULT_ALWAYS_BLOCKED: ReadonlySet<string> = new Set(["pipe_to_shell"]);

export const DEFAULT_CATEGORY_MESSAGES: Readonly<Record<string, string>> = {
  package_install:
    "installing packages (npm/pip/apt/cargo…) is disabled for this agent. Use what is preinstalled " +
    "in the sandbox; if something is genuinely missing, tell the user so the platform can add it. " +
    "For screenshots of HTML prototypes use the render_html tool, not a browser install.",
  download:
    "downloading files with curl/wget/git clone is disabled for this agent. Use the platform's " +
    "fetch_file / web_read tools for content you need, or ask the user to provide the file.",
  pipe_to_shell: "piping a download straight into a shell/interpreter (curl … | sh) is never allowed.",
  daemon:
    "starting long-running/background daemons is disabled for this agent. Run the command in the " +
    "foreground with a timeout, or use the background_run tool for a bounded job.",
};

export interface CommandRules {
  readonly denyPrograms: ReadonlySet<string>;
  readonly denyPatterns: readonly DenyPattern[];
  readonly alwaysBlocked: ReadonlySet<string>;
  readonly categoryPatterns: Readonly<Record<string, readonly string[]>>;
  readonly categoryMessages: Readonly<Record<string, string>>;
}

export const DEFAULT_COMMAND_RULES: CommandRules = {
  denyPrograms: DEFAULT_DENY_PROGRAMS,
  denyPatterns: DEFAULT_DENY_PATTERNS,
  alwaysBlocked: DEFAULT_ALWAYS_BLOCKED,
  categoryPatterns: {},
  categoryMessages: { ...DEFAULT_CATEGORY_MESSAGES },
};

export interface CommandRulesOverrides {
  denyPrograms?: Iterable<string> | null;
  denyPatterns?: readonly DenyPattern[] | null;
  alwaysBlocked?: Iterable<string> | null;
  categoryPatterns?: Readonly<Record<string, readonly string[]>> | null;
  categoryMessages?: Readonly<Record<string, string>> | null;
}

const regexCache = new Map<string, RegExp>();

function compileRegex(pattern: string, flags = ""): RegExp {
  const key = `${flags}::${pattern}`;
  let re = regexCache.get(key);
  if (!re) {
    re = new RegExp(pattern, flags);
    if (regexCache.size > 512) regexCache.clear();
    regexCache.set(key, re);
  }
  return re;
}

export function fromOverrides(overrides?: CommandRulesOverrides | null): CommandRules {
  if (!overrides) return DEFAULT_COMMAND_RULES;
  const denyPatterns =
    overrides.denyPatterns !== undefined && overrides.denyPatterns !== null
      ? [...overrides.denyPatterns]
      : DEFAULT_COMMAND_RULES.denyPatterns;
  const categoryPatterns =
    overrides.categoryPatterns !== undefined && overrides.categoryPatterns !== null
      ? { ...overrides.categoryPatterns }
      : DEFAULT_COMMAND_RULES.categoryPatterns;

  // Validate regexes eagerly so malformed overrides fail at construction time
  for (const dp of denyPatterns) {
    if (!dp.pattern || typeof dp.pattern !== "string") {
      throw new Error(`Invalid denyPattern '${dp.name}': pattern must be a non-empty string`);
    }
    compileRegex(dp.pattern);
  }
  for (const [cat, pats] of Object.entries(categoryPatterns)) {
    if (!pats) continue;
    for (const pat of pats) {
      if (typeof pat !== "string" || !pat) {
        throw new Error(`Invalid categoryPatterns['${cat}']: pattern must be a non-empty string`);
      }
      compileRegex(pat, "i");
    }
  }

  return {
    denyPrograms:
      overrides.denyPrograms !== undefined && overrides.denyPrograms !== null
        ? new Set(overrides.denyPrograms)
        : DEFAULT_COMMAND_RULES.denyPrograms,
    denyPatterns,
    alwaysBlocked:
      overrides.alwaysBlocked !== undefined && overrides.alwaysBlocked !== null
        ? new Set(overrides.alwaysBlocked)
        : DEFAULT_COMMAND_RULES.alwaysBlocked,
    categoryPatterns,
    categoryMessages:
      overrides.categoryMessages !== undefined && overrides.categoryMessages !== null
        ? { ...DEFAULT_CATEGORY_MESSAGES, ...overrides.categoryMessages }
        : DEFAULT_COMMAND_RULES.categoryMessages,
  };
}

function simpleShellWords(text: string, preserveSeparators = false): string[] {
  const out: string[] = [];
  let cur = "";
  let inSingle = false;
  let inDouble = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i]!;
    if (inSingle) {
      if (ch === "'") inSingle = false;
      else cur += ch;
      continue;
    }
    if (inDouble) {
      if (ch === "\\" && i + 1 < text.length) {
        cur += text[++i]!;
      } else if (ch === '"') {
        inDouble = false;
      } else {
        cur += ch;
      }
      continue;
    }
    if (ch === "'") {
      inSingle = true;
      continue;
    }
    if (ch === '"') {
      inDouble = true;
      continue;
    }
    if (ch === "\\" && i + 1 < text.length) {
      cur += text[++i]!;
      continue;
    }
    if (/[\s;|&()<>]/.test(ch)) {
      if (cur) {
        out.push(cur);
        cur = "";
      }
      if (preserveSeparators && (ch === "\n" || /[;|&()<>]/.test(ch))) {
        out.push(ch === "\n" ? ";" : ch);
      }
      continue;
    }
    cur += ch;
  }
  if (cur) out.push(cur);
  return out;
}

function tokenizeForDeny(command: string, preserveSeparators = false): string[] {
  const tokens: string[] = [];
  for (const tok of simpleShellWords(command, preserveSeparators)) {
    if (!tok) continue;
    let cleaned = tok;
    if (cleaned.startsWith("$(")) cleaned = cleaned.slice(2);
    cleaned = cleaned.replace(/^`+|`+$/g, "");
    if (cleaned) tokens.push(cleaned);
    if (tok.includes("$(") || tok.includes("`")) {
      const inner = tok.replace(/\$\(/g, " ").replace(/`/g, " ");
      for (const sub of simpleShellWords(inner)) {
        const subClean = sub.replace(/^[`(){}]+|[`(){}]+$/g, "");
        if (subClean) tokens.push(subClean);
      }
    } else if (cleaned.includes("{") || cleaned.includes("}")) {
      const stripped = cleaned.replace(/^[{}]+|[{}]+$/g, "");
      if (stripped && stripped !== cleaned) tokens.push(stripped);
    }
  }
  return tokens;
}

const NESTED_SHELLS = new Set(["sh", "bash", "zsh", "dash", "ksh", "ash"]);

function extractNestedScripts(tokens: readonly string[]): string[] {
  const scripts: string[] = [];
  for (let i = 0; i < tokens.length; i++) {
    const base = path.posix.basename(tokens[i]!).toLowerCase();
    if (NESTED_SHELLS.has(base)) {
      let sawC = false;
      for (let j = i + 1; j < tokens.length; j++) {
        const flag = tokens[j]!;
        if (flag === "--") {
          const script = tokens[j + 1];
          if (sawC && script?.trim()) scripts.push(script);
          break;
        }
        if (flag === "-o" || flag === "+o" || flag === "-O" || flag === "+O") {
          j += 1;
          continue;
        }
        if (flag === "-c" || /^-[a-zA-Z]*c[a-zA-Z]*$/.test(flag)) {
          sawC = true;
          continue;
        }
        if (flag.startsWith("-") || flag.startsWith("+")) {
          continue;
        }
        if (sawC && flag.trim()) scripts.push(flag);
        break;
      }
    } else if (base === "eval" && i + 1 < tokens.length) {
      let evalArgs = tokens.slice(i + 1);
      if (evalArgs[0] === "--") {
        evalArgs = evalArgs.slice(1);
      }
      const rest = evalArgs.join(" ").trim();
      if (rest) scripts.push(rest);
    }
  }
  return scripts;
}

/**
 * Absolute deny-list check. Returns refusal reason, or `null` when allowed.
 */
export function dangerousCommandReason(
  command: string,
  rules?: CommandRules | null,
  depth = 0,
): string | null {
  if (depth > 4) return null;
  const r = rules ?? DEFAULT_COMMAND_RULES;
  // Elide POSIX line continuations before pattern/token checks (F-TS-P0-10).
  const unwrapped = command.replace(/\\\r?\n/g, "");
  const tokens = tokenizeForDeny(unwrapped);
  // Preserve newline & operator statement boundaries while collapsing horizontal whitespace
  // so multi-line scripts (e.g. `rm -rf ./tmp\ncd /home/user`) never falsely match across lines.
  const normalizedLines = unwrapped
    .replace(/\r\n?/g, "\n")
    .trim()
    .toLowerCase()
    .replace(/[ \t]+/g, " ");
  const compactCandidates = [normalizedLines];
  const sepTokens = tokenizeForDeny(unwrapped, true);
  if (sepTokens.length > 0) {
    const dequoted = sepTokens
      .join(" ")
      .trim()
      .toLowerCase()
      .replace(/[ \t]+/g, " ");
    if (dequoted !== compactCandidates[0]) compactCandidates.push(dequoted);
  }
  for (const dp of r.denyPatterns) {
    const re = compileRegex(dp.pattern);
    if (compactCandidates.some((cand) => re.test(cand))) {
      return dp.reason;
    }
  }
  if (r.denyPrograms.size > 0) {
    const used = new Set<string>();
    for (const tok of tokens) {
      if (!tok || tok.startsWith("-") || tok === "{" || tok === "}" || tok === "!" || tok === ";") continue;
      const base = path.posix.basename(tok).toLowerCase();
      if (r.denyPrograms.has(base)) {
        used.add(base);
      }
    }
    if (used.size > 0) {
      return `refusing privileged or device-level command: ${[...used].sort().join(", ")}`;
    }
  }
  if (depth < 4) {
    for (const script of extractNestedScripts(tokens)) {
      const nested = dangerousCommandReason(script, r, depth + 1);
      if (nested !== null) return nested;
    }
  }
  return null;
}

export function extraCategories(command: string, rules?: CommandRules | null): Set<string> {
  const r = rules ?? DEFAULT_COMMAND_RULES;
  const matched = new Set<string>();
  for (const [cat, pats] of Object.entries(r.categoryPatterns)) {
    if (!pats) continue;
    for (const pat of pats) {
      if (compileRegex(pat, "i").test(command)) {
        matched.add(cat);
        break;
      }
    }
  }
  return matched;
}

export function categoryMessage(category: string, rules?: CommandRules | null): string {
  const r = rules ?? DEFAULT_COMMAND_RULES;
  if (Object.hasOwn(r.categoryMessages, category)) {
    return r.categoryMessages[category]!;
  }
  if (Object.hasOwn(DEFAULT_CATEGORY_MESSAGES, category)) {
    return DEFAULT_CATEGORY_MESSAGES[category]!;
  }
  return `command category '${category}' is disabled for this agent.`;
}
