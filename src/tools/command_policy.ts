import * as path from "node:path";
import {
  CATEGORIES,
  type CommandRules,
  categoryMessage,
  DEFAULT_ALWAYS_BLOCKED,
  DEFAULT_COMMAND_RULES,
  extraCategories,
} from "./command_rules.js";

export const ALWAYS_BLOCKED: ReadonlySet<string> = DEFAULT_ALWAYS_BLOCKED;

const PIPE_OPERATORS = new Set(["|", "|&"]);
const SHELL_KEYWORDS = new Set([
  "{",
  "}",
  "!",
  "if",
  "then",
  "elif",
  "else",
  "fi",
  "do",
  "done",
  "while",
  "until",
  "coproc",
]);
const INTERPRETERS = new Set([
  "sh",
  "bash",
  "zsh",
  "dash",
  "ksh",
  "python",
  "python3",
  "node",
  "perl",
  "ruby",
  "php",
]);
const WRAPPERS = new Set([
  "env",
  "nice",
  "time",
  "command",
  "exec",
  "builtin",
  "nohup",
  "setsid",
  "stdbuf",
  "timeout",
  "sudo",
]);
const WRAPPER_VALUE_FLAGS: Readonly<Record<string, ReadonlySet<string>>> = {
  env: new Set(["-u", "--unset", "-C", "--chdir"]),
  nice: new Set(["-n", "--adjustment"]),
  stdbuf: new Set(["-i", "-o", "-e", "--input", "--output", "--error"]),
  timeout: new Set(["-k", "-s", "--kill-after", "--signal"]),
  sudo: new Set(["-u", "-g", "-C", "-h", "-p", "-r", "-t", "-T", "-U", "--user", "--group"]),
};
const DOWNLOAD_PIPE_SOURCES = new Set(["curl", "wget"]);
const DOWNLOAD_PROGS = new Set(["wget", "aria2c", "axel"]);
const NODE_PM = new Set(["npm", "pnpm", "yarn", "bun"]);
const NODE_PM_INSTALL = new Set(["i", "install", "add", "ci", "update", "upgrade", "up", "dlx", "exec"]);
const PY_PM = new Set(["pip", "pip3", "pipx", "poetry", "uv", "conda", "mamba", "pipenv"]);
const PY_PM_INSTALL = new Set(["install", "add", "sync", "download"]);
const PY_PM_VALUE_FLAGS = new Set([
  "--cache-dir",
  "--python",
  "-p",
  "--target",
  "-t",
  "--prefix",
  "--index-url",
  "-i",
  "--extra-index-url",
  "--find-links",
  "-f",
  "--requirement",
  "-r",
  "--constraint",
  "-c",
  "--directory",
  "-C",
  "--project",
  "--venv",
  "-n",
  "--name",
]);
const SYS_PM = new Set(["apt", "apt-get", "apk", "yum", "dnf", "brew", "pacman", "zypper", "snap"]);
const SYS_PM_INSTALL = new Set(["install", "add", "reinstall", "upgrade", "dist-upgrade"]);
const LANG_PM: Readonly<Record<string, ReadonlySet<string>>> = {
  cargo: new Set(["install"]),
  gem: new Set(["install"]),
  go: new Set(["install", "get"]),
  cpan: new Set(["install"]),
};
const DAEMON_PROGS = new Set([
  "systemctl",
  "service",
  "daemonize",
  "pm2",
  "forever",
  "supervisord",
  "supervisorctl",
  "screen",
  "tmux",
  "start-stop-daemon",
]);
const SERVER_PROGS = new Set([
  "node",
  "python",
  "python3",
  "npm",
  "npx",
  "pnpm",
  "yarn",
  "bun",
  "deno",
  "serve",
  "http-server",
  "uvicorn",
  "gunicorn",
  "flask",
  "ruby",
  "php",
  "caddy",
  "nginx",
]);
const STDOUT_FILE_REDIRS = new Set([">", ">>", ">|", "1>", "1>>", "1>|", "&>", "&>>"]);
const PIPE_TO_SHELL_RE =
  /<\(\s*(?:\/\S+\/)?(?:curl|wget)\b|(?:^|[\s;&|({!])(?:\/\S+\/)?(?:sh|bash|zsh|dash|ksh|python\d*(?:\.\d+)?|node|perl|ruby|php)[ \t]+-[a-zA-Z]*c[a-zA-Z]*[ \t]+["']?(?:\$\(|`)\s*(?:\/\S+\/)?(?:curl|wget)\b|(?:^|[\s;&|({!])(?:\/\S+\/)?(?:sh|bash|zsh|dash|ksh|python\d*(?:\.\d+)?|node|perl|ruby|php)(?:[ \t]+[^\s;&|()<>]+)*[ \t]*<<<[ \t]*["']?(?:\$\(|`)\s*(?:\/\S+\/)?(?:curl|wget)\b|(?:^|[\s;&|({!])eval[ \t]+["']?(?:\$\(|`)\s*(?:\/\S+\/)?(?:curl|wget)\b/i;

function isInterpreter(prog: string): boolean {
  const name = prog.toLowerCase();
  return INTERPRETERS.has(name) || /^python\d+(?:\.\d+)?$/.test(name);
}

type ShellToken = { text: string; kind: "word" | "redir" | "op" };

function lexShellTokens(command: string): ShellToken[] {
  const out: ShellToken[] = [];
  let buf = "";
  let inWord = false;
  let wordQuoted = false;
  let i = 0;
  const n = command.length;

  const flush = (): void => {
    if (inWord) {
      out.push({ text: buf, kind: "word" });
      buf = "";
      inWord = false;
      wordQuoted = false;
    }
  };

  const emitRedir = (op: string): void => {
    if (inWord && !wordQuoted && !op.startsWith("&") && /^\d+$/.test(buf)) {
      const fd = buf;
      buf = "";
      inWord = false;
      wordQuoted = false;
      out.push({ text: fd + op, kind: "redir" });
    } else {
      flush();
      out.push({ text: op, kind: "redir" });
    }
  };

  while (i < n) {
    const ch = command[i]!;
    if (ch === " " || ch === "\t" || ch === "\r") {
      flush();
      i += 1;
      continue;
    }
    if (ch === "\n") {
      flush();
      out.push({ text: ";", kind: "op" });
      i += 1;
      continue;
    }
    if (ch === "'") {
      inWord = true;
      wordQuoted = true;
      i += 1;
      while (i < n && command[i] !== "'") {
        buf += command[i++];
      }
      if (i < n) i += 1;
      continue;
    }
    if (ch === '"') {
      inWord = true;
      wordQuoted = true;
      i += 1;
      while (i < n && command[i] !== '"') {
        if (command[i] === "\\" && i + 1 < n) {
          if (command[i + 1] === "\n") {
            i += 2;
          } else if (command[i + 1] === "\r" && command[i + 2] === "\n") {
            i += 3;
          } else if (
            command[i + 1] === '"' ||
            command[i + 1] === "\\" ||
            command[i + 1] === "$" ||
            command[i + 1] === "`"
          ) {
            buf += command[i + 1]!;
            i += 2;
          } else {
            buf += command[i]!;
            i += 1;
          }
        } else {
          buf += command[i++];
        }
      }
      if (i < n) i += 1;
      continue;
    }
    if (ch === "\\" && i + 1 < n) {
      // Line continuation (\<newline> or \<\r\n>) is elided by POSIX shells
      if (command[i + 1] === "\n") {
        i += 2;
        continue;
      }
      if (command[i + 1] === "\r" && command[i + 2] === "\n") {
        i += 3;
        continue;
      }
      inWord = true;
      wordQuoted = true;
      buf += command[i + 1]!;
      i += 2;
      continue;
    }
    if (ch === "#" && !inWord) {
      while (i < n && command[i] !== "\n") i += 1;
      continue;
    }
    const three = command.slice(i, i + 3);
    if (three === "<<<" || three === "&>>" || three === "<<-") {
      emitRedir(three);
      i += 3;
      continue;
    }
    const two = command.slice(i, i + 2);
    if (two === "||" || two === "&&" || two === ";;" || two === "|&") {
      flush();
      out.push({ text: two, kind: "op" });
      i += 2;
      continue;
    }
    if (
      two === ">>" ||
      two === "<<" ||
      two === "<>" ||
      two === ">|" ||
      two === ">&" ||
      two === "<&" ||
      two === "&>"
    ) {
      emitRedir(two);
      i += 2;
      continue;
    }
    if (ch === "|" || ch === ";" || ch === "&" || ch === "(" || ch === ")") {
      flush();
      out.push({ text: ch, kind: "op" });
      i += 1;
      continue;
    }
    if (ch === "<" || ch === ">") {
      emitRedir(ch);
      i += 1;
      continue;
    }
    inWord = true;
    buf += ch;
    i += 1;
  }
  flush();
  return out;
}

interface SimpleCmd {
  words: string[];
  redirs: { op: string; target: string }[];
  followedByOp: string | null;
  groupOp?: "(" | ")";
}

function splitSimpleCommands(tokens: ShellToken[]): SimpleCmd[] {
  const cmds: SimpleCmd[] = [];
  let words: string[] = [];
  let redirs: { op: string; target: string }[] = [];
  let pendingRedirOp: string | null = null;

  for (const tok of tokens) {
    if (tok.kind === "op") {
      // Preserve '(' and ')' as explicit marker entries so commandCategories can track
      // subshell pipe taint (`curl ... | (true; sh)` AND `(curl ...) | sh`).
      if (tok.text === "(" || tok.text === ")") {
        if (words.length > 0) {
          cmds.push({ words, redirs, followedByOp: null });
          words = [];
          redirs = [];
        }
        cmds.push({ words: [], redirs: [], followedByOp: null, groupOp: tok.text });
        pendingRedirOp = null;
        continue;
      }
      if (words.length > 0) {
        cmds.push({ words, redirs, followedByOp: tok.text });
        words = [];
        redirs = [];
      } else if (cmds.length > 0) {
        cmds[cmds.length - 1]!.followedByOp = tok.text;
      }
      pendingRedirOp = null;
      continue;
    }
    if (tok.kind === "redir") {
      if (pendingRedirOp !== null) {
        redirs.push({ op: pendingRedirOp, target: "" });
      }
      pendingRedirOp = tok.text;
      continue;
    }
    if (pendingRedirOp !== null) {
      redirs.push({ op: pendingRedirOp, target: tok.text });
      pendingRedirOp = null;
      continue;
    }
    words.push(tok.text);
  }
  if (pendingRedirOp !== null) {
    redirs.push({ op: pendingRedirOp, target: "" });
  }
  if (words.length > 0) {
    cmds.push({ words, redirs, followedByOp: null });
  }
  return cmds;
}

function splitEnvSplitString(raw: string): string[] {
  return lexShellTokens(raw)
    .filter((t) => t.kind === "word")
    .map((t) => t.text);
}

function unwrapCommand(initialWords: string[]): { prog: string; args: string[]; sawDaemonWrapper: boolean } {
  const words = [...initialWords];
  let idx = 0;
  let sawDaemonWrapper = false;
  while (idx < words.length) {
    const w = words[idx]!;
    if (SHELL_KEYWORDS.has(w)) {
      idx += 1;
      continue;
    }
    // Skip leading VAR=val env assignments
    if (/^[A-Za-z_][A-Za-z0-9_]*=/.test(w)) {
      idx += 1;
      continue;
    }
    const base = path.posix.basename(w).toLowerCase();
    if (!WRAPPERS.has(base)) break;
    if (base === "nohup" || base === "setsid") sawDaemonWrapper = true;
    idx += 1;
    const valFlags = WRAPPER_VALUE_FLAGS[base];
    while (idx < words.length && words[idx]!.startsWith("-")) {
      const flag = words[idx]!;
      idx += 1;
      if (flag === "--") {
        break;
      }
      // Handle `env -S "..."` and `env --split-string=...` / `--split-string "..."`
      if (base === "env") {
        if (flag === "-S" || flag === "--split-string") {
          if (idx < words.length) {
            const splitParts = splitEnvSplitString(words[idx]!);
            words.splice(idx, 1, ...splitParts);
            break;
          }
        } else if (flag.startsWith("--split-string=")) {
          const splitParts = splitEnvSplitString(flag.slice("--split-string=".length));
          words.splice(idx, 0, ...splitParts);
          break;
        } else if (flag.startsWith("-S") && flag.length > 2) {
          const splitParts = splitEnvSplitString(flag.slice(2));
          words.splice(idx, 0, ...splitParts);
          break;
        }
      }
      if (valFlags?.has(flag) && idx < words.length) {
        idx += 1;
      }
    }
    // timeout takes a positional duration argument before the wrapped command
    if (base === "timeout" && idx < words.length && /^\d+(?:\.\d+)?[smhd]?$/i.test(words[idx]!)) {
      idx += 1;
    }
  }
  if (idx >= words.length) {
    return { prog: "", args: [], sawDaemonWrapper };
  }
  const prog = path.posix.basename(words[idx]!).toLowerCase();
  return { prog, args: words.slice(idx + 1), sawDaemonWrapper };
}

function positionalsSkippingFlags(args: string[], valueFlags?: ReadonlySet<string>): string[] {
  const out: string[] = [];
  for (let i = 0; i < args.length; i++) {
    const a = args[i]!;
    if (a === "--") {
      out.push(...args.slice(i + 1).map((x) => x.toLowerCase()));
      break;
    }
    if (a.startsWith("-")) {
      if (valueFlags?.has(a) && i + 1 < args.length) {
        i += 1;
      }
      continue;
    }
    out.push(a.toLowerCase());
  }
  return out;
}

function curlWritesFile(args: string[], redirs: readonly { op: string; target: string }[]): boolean {
  for (const a of args) {
    if (
      a === "-o" ||
      a === "-O" ||
      a === "-J" ||
      a === "--output" ||
      a === "--remote-name" ||
      a === "--remote-name-all" ||
      a === "--remote-header-name" ||
      a.startsWith("--output=")
    ) {
      return true;
    }
    // Bundled short flags like -fsSLO, -oout.sh, -sOJ
    if (a.startsWith("-") && !a.startsWith("--") && a.length > 2) {
      const rest = a.slice(1);
      if (/[oOJ]/.test(rest)) return true;
    }
  }
  return redirs.some((r) => STDOUT_FILE_REDIRS.has(r.op) && r.target !== "/dev/null");
}

function extractEmbeddedSubcommands(command: string): string[] {
  const out: string[] = [];
  let inSingle = false;
  let inDouble = false;
  let i = 0;
  const n = command.length;
  while (i < n) {
    const ch = command[i]!;
    if (inSingle) {
      if (ch === "'") inSingle = false;
      i += 1;
      continue;
    }
    if (ch === "\\" && i + 1 < n) {
      i += 2;
      continue;
    }
    if (ch === "'" && !inDouble) {
      inSingle = true;
      i += 1;
      continue;
    }
    if (ch === '"') {
      inDouble = !inDouble;
      i += 1;
      continue;
    }
    if (ch === "$" && command[i + 1] === "(") {
      let depth = 1;
      let j = i + 2;
      let subSingle = false;
      let subDouble = false;
      while (j < n && depth > 0) {
        const c = command[j]!;
        if (subSingle) {
          if (c === "'") subSingle = false;
          j += 1;
          continue;
        }
        if (c === "\\" && j + 1 < n) {
          j += 2;
          continue;
        }
        if (c === "'" && !subDouble) {
          subSingle = true;
          j += 1;
          continue;
        }
        if (c === '"') {
          subDouble = !subDouble;
          j += 1;
          continue;
        }
        if (!subDouble) {
          if (c === "(") {
            depth += 1;
          } else if (c === ")") {
            depth -= 1;
            if (depth === 0) break;
          }
        }
        j += 1;
      }
      const inner = command.slice(i + 2, j).trim();
      if (inner) out.push(inner);
      i = j + 1;
      continue;
    }
    if (ch === "`") {
      let j = i + 1;
      while (j < n && command[j] !== "`") {
        if (command[j] === "\\" && j + 1 < n) j += 2;
        else j += 1;
      }
      const inner = command.slice(i + 1, j).trim();
      if (inner) out.push(inner);
      i = j + 1;
      continue;
    }
    i += 1;
  }
  return out;
}

const SHELL_C_INTERPRETERS = new Set(["sh", "bash", "zsh", "dash", "ksh", "ash"]);

function extractShellCScript(args: readonly string[]): string | null {
  let sawC = false;
  for (let i = 0; i < args.length; i++) {
    const a = args[i]!;
    if (a === "--") {
      return sawC && i + 1 < args.length ? (args[i + 1] ?? null) : null;
    }
    if (a === "-o" || a === "+o" || a === "-O" || a === "+O") {
      i += 1;
      continue;
    }
    if (a === "-c" || /^-[a-zA-Z]*c[a-zA-Z]*$/.test(a)) {
      sawC = true;
      continue;
    }
    if (a.startsWith("-") || a.startsWith("+")) {
      continue;
    }
    return sawC ? a : null;
  }
  return null;
}

export function commandCategories(command: string, rules?: CommandRules | null, depth = 0): Set<string> {
  // Normalize POSIX line continuations before regex and lexical inspection (F-TS-P0-10).
  const normalized = command.replace(/\\\r?\n/g, "");
  const cats = extraCategories(normalized, rules);
  if (PIPE_TO_SHELL_RE.test(normalized)) {
    cats.add("pipe_to_shell");
  }

  // Recursively inspect `$(...)` and backtick command substitutions (bounded recursion depth).
  if (depth < 4) {
    for (const subCmd of extractEmbeddedSubcommands(normalized)) {
      for (const c of commandCategories(subCmd, rules, depth + 1)) {
        cats.add(c);
      }
    }
  }

  const tokens = lexShellTokens(normalized);
  const cmds = splitSimpleCommands(tokens);
  let pipelineHasDownload = false;
  // Each open compound group `(` or `{` tracks [stdinTainted, producedDownload]
  const groupStack: [boolean, boolean][] = [];

  const popGroup = (): void => {
    const frame = groupStack.pop();
    if (!frame) return;
    if (frame[1]) {
      pipelineHasDownload = true;
      if (groupStack.length > 0) {
        groupStack[groupStack.length - 1]![1] = true;
      }
    } else {
      pipelineHasDownload = groupStack.some((f) => f[0]);
    }
  };

  for (let i = 0; i < cmds.length; i++) {
    const cmd = cmds[i]!;
    const prevOp = i > 0 ? cmds[i - 1]!.followedByOp : null;
    const isPipedIn = prevOp !== null && PIPE_OPERATORS.has(prevOp);

    if (cmd.groupOp === "(") {
      const enteredTainted: boolean = (isPipedIn && pipelineHasDownload) || groupStack.some((f) => f[0]);
      groupStack.push([enteredTainted, false]);
      pipelineHasDownload = enteredTainted;
      continue;
    }
    if (cmd.groupOp === ")") {
      popGroup();
      continue;
    }

    const groupStdinTainted = groupStack.some((f) => f[0]);
    if (!isPipedIn) {
      pipelineHasDownload = groupStdinTainted;
    }

    // Track brace-group `{` ... `}` boundaries so `curl ... | { true; sh; }` keeps stdin taint
    // and `{ curl ...; } | sh` propagates download production out of `}`.
    let leadingBraces = 0;
    while (leadingBraces < cmd.words.length && cmd.words[leadingBraces] === "{") {
      const enteredTainted: boolean =
        (leadingBraces === 0 && isPipedIn && pipelineHasDownload) || groupStack.some((f) => f[0]);
      groupStack.push([enteredTainted, false]);
      pipelineHasDownload = enteredTainted;
      leadingBraces += 1;
    }
    const curGroupStdinTainted = groupStack.some((f) => f[0]);
    let trailingCloses = 0;
    while (trailingCloses < cmd.words.length && cmd.words[cmd.words.length - 1 - trailingCloses] === "}") {
      trailingCloses += 1;
    }

    const { prog, args, sawDaemonWrapper } = unwrapCommand(cmd.words);
    if (!prog) {
      for (let c = 0; c < trailingCloses; c++) popGroup();
      if (!cmd.followedByOp || !PIPE_OPERATORS.has(cmd.followedByOp)) {
        pipelineHasDownload = groupStack.some((f) => f[0]);
      }
      continue;
    }

    // Recursively inspect `sh -c [--] "..."`, `bash -c -e "..."`, `bash -lc "..."`, and `eval [--] "..."`.
    if (depth < 4 && SHELL_C_INTERPRETERS.has(prog)) {
      const script = extractShellCScript(args);
      if (script?.trim()) {
        for (const c of commandCategories(script, rules, depth + 1)) {
          cats.add(c);
        }
      }
    } else if (depth < 4 && prog === "eval" && args.length > 0) {
      const evalArgs = args[0] === "--" ? args.slice(1) : args;
      const evalScript = evalArgs.join(" ").trim();
      if (evalScript) {
        for (const c of commandCategories(evalScript, rules, depth + 1)) {
          cats.add(c);
        }
      }
    }

    // 1. pipe_to_shell: taint propagates across multi-stage pipelines & piped compound groups
    const effectivePipedIn = isPipedIn || curGroupStdinTainted;
    if (effectivePipedIn && (pipelineHasDownload || curGroupStdinTainted) && isInterpreter(prog)) {
      cats.add("pipe_to_shell");
    }
    if (DOWNLOAD_PIPE_SOURCES.has(prog)) {
      pipelineHasDownload = true;
      if (groupStack.length > 0) {
        groupStack[groupStack.length - 1]![1] = true;
      }
    }

    // 2. package_install
    const pos = positionalsSkippingFlags(args, PY_PM_VALUE_FLAGS);
    const sub = pos[0] ?? null;
    const sub2 = pos[1] ?? null;
    if (NODE_PM.has(prog) && ((sub && NODE_PM_INSTALL.has(sub)) || (prog === "yarn" && sub === null))) {
      cats.add("package_install");
    } else if (prog === "npx" || prog === "corepack") {
      cats.add("package_install");
    } else if (prog === "playwright" && sub === "install") {
      cats.add("package_install");
    } else if (
      PY_PM.has(prog) &&
      ((sub && PY_PM_INSTALL.has(sub)) || (prog === "uv" && sub === "pip" && sub2 && PY_PM_INSTALL.has(sub2)))
    ) {
      cats.add("package_install");
      if (sub === "download" || (prog === "uv" && sub === "pip" && sub2 === "download")) {
        cats.add("download");
      }
    } else if (/^python\d*(?:\.\d+)?$/.test(prog) && args.includes("-m")) {
      const mIdx = args.indexOf("-m");
      const mod = args[mIdx + 1]?.toLowerCase();
      if (mod === "ensurepip") {
        cats.add("package_install");
      } else if (mod === "pip") {
        const modPos = positionalsSkippingFlags(args.slice(mIdx + 2), PY_PM_VALUE_FLAGS);
        if (modPos.some((a) => PY_PM_INSTALL.has(a))) {
          cats.add("package_install");
        }
        if (modPos.includes("download")) {
          cats.add("download");
        }
      }
    } else if (SYS_PM.has(prog) && sub && SYS_PM_INSTALL.has(sub)) {
      cats.add("package_install");
    } else if (Object.hasOwn(LANG_PM, prog) && sub && LANG_PM[prog]!.has(sub)) {
      cats.add("package_install");
    }

    // 3. download
    if (DOWNLOAD_PROGS.has(prog)) {
      cats.add("download");
    } else if (prog === "curl") {
      if (curlWritesFile(args, cmd.redirs)) {
        cats.add("download");
      }
    } else if (prog === "git" && (sub === "clone" || sub === "fetch" || sub === "pull")) {
      cats.add("download");
    }

    // 4. daemon
    if (DAEMON_PROGS.has(prog) || sawDaemonWrapper) {
      cats.add("daemon");
    } else if (cmd.followedByOp === "&" && SERVER_PROGS.has(prog)) {
      cats.add("daemon");
    }
    for (let c = 0; c < trailingCloses; c++) popGroup();
  }

  return cats;
}

export function classifyCommand(command: string, rules?: CommandRules | null): string | null {
  const cats = commandCategories(command, rules);
  for (const c of CATEGORIES) {
    if (cats.has(c)) return c;
  }
  const first = [...cats][0];
  return first ?? null;
}

export function commandPolicyReason(
  command: string,
  blockedCategories?: ReadonlySet<string> | Iterable<string>,
  rules?: CommandRules | null,
): string | null {
  const r = rules ?? DEFAULT_COMMAND_RULES;
  const blocked = new Set<string>(r.alwaysBlocked);
  if (blockedCategories) {
    for (const c of blockedCategories) blocked.add(c);
  }
  if (blocked.size === 0) return null;

  const cats = commandCategories(command, r);
  const ordered = [...CATEGORIES, ...[...cats].filter((c) => !(CATEGORIES as readonly string[]).includes(c))];
  for (const cat of ordered) {
    if (cats.has(cat) && blocked.has(cat)) {
      return `Error: Command blocked by policy (${cat}): ${categoryMessage(cat, r)}`;
    }
  }
  return null;
}
