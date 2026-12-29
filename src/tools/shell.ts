import { type ChildProcess, spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import * as path from "node:path";
import { StringDecoder } from "node:string_decoder";
import { getToolRuntimeContext, type ToolDefinition, type ToolHandler } from "../core/tools.js";
import { commandPolicyReason } from "./command_policy.js";
import { dangerousCommandReason } from "./command_rules.js";
import { canonicalizePath, getRuntimeEnv, type RuntimeEnv, type ShellBackend } from "./env.js";

const SENTINEL_PREFIX = "___POWER_LOOP_CMD_DONE_";
// biome-ignore lint/suspicious/noControlCharactersInRegex: intentional ANSI escape stripping
const ANSI_RE = /\x1b\[[0-?]*[ -/]*[@-~]/g;
const RESULT_MAX_CHARS = 20_000;
const BASH_HEAD_KEEP = 256;
const BASH_TAIL_KEEP = 2048;
const BASH_READER_MAX_LINE_BYTES = 16 * 1024;
const BASH_HEAD_MAX_BYTES = 512 * 1024;
const BASH_TAIL_MAX_BYTES = 1536 * 1024;
const MAX_BASH_SESSIONS = 64;
const COMPLEX_HOME_VAR_RE = /\$\{POWER_LOOP_HOME(?![A-Za-z0-9_}])[^}]+\}/;
const SIMPLE_HOME_VAR_RE = /\$\{POWER_LOOP_HOME\}|\$POWER_LOOP_HOME(?![A-Za-z0-9_])/g;

const SENSITIVE_ENV_KEY_RE =
  /(?:^|_)(?:API_?KEY|SECRET|TOKEN|PASSWORD|PASSWD|CREDENTIAL|PRIVATE_?KEY|AUTH|COOKIE|DSN)(?:$|_)|^(?:DATABASE_URL|REDIS_URL|PGPASSWORD|MYSQL_PWD|AWS_SECRET_ACCESS_KEY|AWS_SESSION_TOKEN|GITHUB_TOKEN|NPM_TOKEN)$/i;

export function sanitizeSubprocessEnv(
  source: NodeJS.ProcessEnv = process.env,
  extra?: Record<string, string | undefined>,
): Record<string, string | undefined> {
  const clean: Record<string, string | undefined> = {};
  for (const [k, v] of Object.entries(source)) {
    if (v === undefined) continue;
    if (SENSITIVE_ENV_KEY_RE.test(k)) continue;
    clean[k] = v;
  }
  if (extra) {
    for (const [k, v] of Object.entries(extra)) {
      if (v === undefined) delete clean[k];
      else clean[k] = v;
    }
  }
  return clean;
}

export class LocalShellBackend implements ShellBackend {
  sessionKey(workspaceDir: string): string {
    return `local:${canonicalizePath(workspaceDir)}`;
  }

  launchArgv(_workspaceDir: string): readonly string[] {
    return ["/bin/bash", "--noprofile", "--norc"];
  }

  launchCwd(workspaceDir: string): string {
    return canonicalizePath(workspaceDir);
  }

  launchEnv(_workspaceDir: string): Record<string, string | undefined> {
    return sanitizeSubprocessEnv(process.env, {
      TERM: "dumb",
      PAGER: "cat",
      GIT_PAGER: "cat",
    });
  }
}

export const DEFAULT_SHELL_BACKEND: ShellBackend = new LocalShellBackend();

function cleanTerminalLine(line: string): string {
  return line.replace(ANSI_RE, "").replace(/\r$/, "");
}

export function truncateLines(lines: readonly string[], head = 30, tail = 170): string {
  const limit = head + tail;
  if (lines.length <= limit) return lines.join("\n");
  const omitted = lines.length - limit;
  return `${lines.slice(0, head).join("\n")}\n\n... (${omitted} lines omitted) ...\n\n${lines.slice(-tail).join("\n")}`;
}

export function truncateChars(text: string, limit = RESULT_MAX_CHARS): string {
  if (!limit || text.length <= limit) return text;
  const head = Math.floor(limit / 2);
  const tail = Math.max(0, limit - head - 80);
  const omitted = text.length - head - tail;
  return `${text.slice(0, head)}\n\n... (${omitted} chars omitted) ...\n\n${text.slice(text.length - tail)}`;
}

function clampInt(value: unknown, fallback: number, min: number, max: number): number {
  const n = typeof value === "number" ? Math.trunc(value) : Number.parseInt(String(value ?? ""), 10);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(n, max));
}

function validateBashCommandScope(command: string, env: RuntimeEnv): string | null {
  if (!env.homeDir) return null;
  const unwrapped = command.replace(/\\\r?\n/g, "");
  if (COMPLEX_HOME_VAR_RE.test(unwrapped)) {
    return (
      `Error: Complex \${POWER_LOOP_HOME...} expansion is blocked (restricted POWER_LOOP_HOME). ` +
      "Only @home/.cache, @home/logs, and configured skills_dir are accessible."
    );
  }
  const home = canonicalizePath(env.homeDir);
  // Strip quote characters inside path tokens (e.g. `/home/.cache/"../secret"`) so mid-path
  // quoting cannot hide `..` traversal from the scope check.
  const expanded = unwrapped.replace(SIMPLE_HOME_VAR_RE, home);
  const dequoted = expanded.replace(/["']/g, "");
  const allowlist = env.homeRwAllowlist;
  const candidateHomes = new Set<string>([home]);
  if (env.rawHomeDir) candidateHomes.add(env.rawHomeDir);

  for (const text of [expanded, dequoted]) {
    for (const hRoot of candidateHomes) {
      const escapedHome = hRoot.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      // Enforce path boundary after hRoot so `/tmp/home-other` never falsely matches `/tmp/home`
      const re = new RegExp(
        `(?<=^|[\\s"'=:(;|&<>])${escapedHome}(?:/[^\\s"'|;&<>):]*)?(?=$|[\\s"'|;&<>):])`,
        "g",
      );
      for (const match of text.matchAll(re)) {
        const rawTarget = match[0];
        if (!rawTarget) continue;
        const resolved = canonicalizePath(rawTarget);
        const allowed = allowlist.some((root) => {
          const rel = path.relative(root, resolved);
          return rel === "" || (!rel.startsWith("..") && !path.isAbsolute(rel));
        });
        if (!allowed) {
          return (
            `Error: Command references restricted POWER_LOOP_HOME path (${rawTarget}). ` +
            "Only @home/.cache, @home/logs, and configured skills_dir are accessible."
          );
        }
      }
    }
  }
  return null;
}

/**
 * Find the largest UTF-16 code unit prefix of `str` whose UTF-8 byte length is `<= maxBytes`
 * without splitting a UTF-16 surrogate pair.
 */
export function utf8SafeSplitIndex(str: string, maxBytes: number): number {
  if (maxBytes <= 0 || str.length === 0) return 0;
  if (Buffer.byteLength(str, "utf8") <= maxBytes) return str.length;
  let bytes = 0;
  let i = 0;
  while (i < str.length) {
    const cp = str.codePointAt(i)!;
    const step = cp > 0xffff ? 2 : 1;
    const charBytes = cp <= 0x7f ? 1 : cp <= 0x7ff ? 2 : cp <= 0xffff ? 3 : 4;
    if (bytes + charBytes > maxBytes) {
      break;
    }
    bytes += charBytes;
    i += step;
  }
  return i > 0 ? i : str.codePointAt(0)! > 0xffff ? 2 : 1;
}

export class BashSession {
  readonly cwd: string;
  readonly backend: ShellBackend;
  private proc: ChildProcess | null = null;
  private closed = false;
  private queueTail: Promise<unknown> = Promise.resolve();
  private lineListeners = new Set<(line: string) => void>();
  private closeListeners = new Set<() => void>();
  private outBuf = "";
  private outDec = new StringDecoder("utf8");

  constructor(workspaceDir: string, backend: ShellBackend = DEFAULT_SHELL_BACKEND) {
    this.cwd = canonicalizePath(workspaceDir);
    this.backend = backend;
  }

  private emitLine(line: string): void {
    for (const fn of this.lineListeners) fn(line);
  }

  private start(): void {
    if (this.closed) return;
    const argv = this.backend.launchArgv(this.cwd);
    const cwd = this.backend.launchCwd(this.cwd);
    const env = this.backend.launchEnv(this.cwd);
    const [cmd, ...args] = argv;
    const proc = spawn(cmd!, args, {
      cwd,
      env,
      stdio: ["pipe", "pipe", "pipe"],
      detached: process.platform !== "win32",
    });
    this.proc = proc;
    this.outBuf = "";
    this.outDec = new StringDecoder("utf8");

    // Merge stderr into stdout inside bash so stderr never races past the stdout sentinel
    proc.stdin?.on("error", () => {
      if (this.proc === proc) {
        this.proc = null;
        for (const fn of [...this.closeListeners]) fn();
      }
    });
    try {
      proc.stdin?.write("exec 2>&1\n");
    } catch {
      // handled by error/close listeners
    }

    const feed = (chunk: Buffer): void => {
      this.outBuf += this.outDec.write(chunk);
      let idx = this.outBuf.search(/\r?\n/);
      while (idx >= 0) {
        const line = this.outBuf.slice(0, idx);
        const sepLen = this.outBuf[idx] === "\r" && this.outBuf[idx + 1] === "\n" ? 2 : 1;
        this.outBuf = this.outBuf.slice(idx + sepLen);
        this.emitLine(line);
        idx = this.outBuf.search(/\r?\n/);
      }
      // Cap single-line memory buffer to BASH_READER_MAX_LINE_BYTES without splitting surrogate pairs
      while (Buffer.byteLength(this.outBuf, "utf8") >= BASH_READER_MAX_LINE_BYTES) {
        const cut = utf8SafeSplitIndex(this.outBuf, BASH_READER_MAX_LINE_BYTES);
        this.emitLine(this.outBuf.slice(0, cut));
        this.outBuf = this.outBuf.slice(cut);
      }
    };

    proc.stdout?.on("data", (d: Buffer) => {
      if (this.proc !== proc) return;
      feed(d);
    });
    proc.stderr?.on("data", (d: Buffer) => {
      if (this.proc !== proc) return;
      feed(d);
    });
    proc.on("error", () => {
      if (this.proc !== proc) return;
      this.proc = null;
      for (const fn of [...this.closeListeners]) fn();
    });
    proc.on("close", () => {
      if (this.proc !== proc) return;
      const tail = this.outBuf + this.outDec.end();
      this.outBuf = "";
      if (tail) this.emitLine(tail);
      this.proc = null;
      for (const fn of [...this.closeListeners]) fn();
    });
  }

  private async stopProcAsync(): Promise<void> {
    const proc = this.proc;
    this.proc = null;
    if (!proc) return;
    try {
      proc.stdin?.end();
    } catch {
      // ignore
    }
    const alreadyExited = proc.exitCode !== null || proc.signalCode !== null;
    const pid = proc.pid;
    if (pid) {
      if (process.platform !== "win32") {
        try {
          process.kill(-pid, "SIGTERM");
        } catch {
          try {
            proc.kill("SIGTERM");
          } catch {
            // already dead
          }
        }
      } else if (!alreadyExited) {
        try {
          proc.kill("SIGKILL");
        } catch {
          // ignore
        }
      }
    }

    if (!alreadyExited) {
      await new Promise<void>((resolve) => {
        let done = false;
        const finish = (): void => {
          if (done) return;
          done = true;
          clearTimeout(killTimer);
          clearTimeout(capTimer);
          proc.removeListener("close", finish);
          proc.removeListener("exit", finish);
          resolve();
        };
        proc.once("close", finish);
        proc.once("exit", finish);
        const killTimer = setTimeout(() => {
          if (pid && process.platform !== "win32") {
            try {
              process.kill(-pid, "SIGKILL");
            } catch {
              try {
                proc.kill("SIGKILL");
              } catch {
                // already dead
              }
            }
          } else {
            try {
              proc.kill("SIGKILL");
            } catch {
              // ignore
            }
          }
        }, 150);
        killTimer.unref?.();
        const capTimer = setTimeout(finish, 600);
        capTimer.unref?.();
      });
    } else if (pid && process.platform !== "win32") {
      // Ensure orphaned grandchildren in the same process group are cleaned up
      try {
        process.kill(-pid, "SIGKILL");
      } catch {
        // group already gone
      }
    }
  }

  private stopProc(): void {
    void this.stopProcAsync();
  }

  private inFlight = 0;

  get isBusy(): boolean {
    return this.inFlight > 0;
  }

  private runSerialized<T>(fn: () => Promise<T>): Promise<T> {
    this.inFlight += 1;
    const wrapped = async (): Promise<T> => {
      try {
        return await fn();
      } finally {
        this.inFlight = Math.max(0, this.inFlight - 1);
      }
    };
    const next = this.queueTail.then(wrapped, wrapped);
    this.queueTail = next.then(
      () => undefined,
      () => undefined,
    );
    return next;
  }

  async execute(command: string, options: { timeoutS?: number; signal?: AbortSignal } = {}): Promise<string> {
    const env = getRuntimeEnv();
    const danger = dangerousCommandReason(command, env.commandRules);
    if (danger) {
      return `Error: Dangerous command blocked (${danger}). Run it manually if you really intend it.`;
    }
    const policyErr = commandPolicyReason(command, env.blockedCommandCategories, env.commandRules);
    if (policyErr) return policyErr;
    const scopeErr = validateBashCommandScope(command, env);
    if (scopeErr) return scopeErr;

    const signal = options.signal ?? getToolRuntimeContext()?.signal;
    if (signal?.aborted) {
      return "exit_code=? (cancelled)\n(no output)";
    }

    try {
      this.backend.touch?.(this.cwd);
    } catch {
      // liveness hint only
    }

    const timeoutS = clampInt(options.timeoutS ?? 120, 120, 1, 600);

    return this.runSerialized(async () => {
      if (this.closed) {
        return "exit_code=? (session closed)\n(no output)";
      }
      if (signal?.aborted) {
        return "exit_code=? (cancelled)\n(no output)";
      }
      if (!this.proc || this.proc.exitCode !== null || this.proc.signalCode !== null) {
        this.start();
      }
      const proc = this.proc;
      if (!proc?.stdin) {
        this.stopProc();
        if (!this.closed) this.start();
        return "Error: Bash session failed to start. Please retry the command.";
      }

      const sentinel = `${SENTINEL_PREFIX}${randomBytes(12).toString("hex")}___`;
      const head: string[] = [];
      let headBytes = 0;
      const tail: { line: string; bytes: number }[] = [];
      let tailBytes = 0;
      let dropped = 0;

      const accumulate = (line: string): void => {
        const bytes = Buffer.byteLength(line, "utf8");
        if (head.length < BASH_HEAD_KEEP && headBytes + bytes <= BASH_HEAD_MAX_BYTES) {
          head.push(line);
          headBytes += bytes;
          return;
        }
        if (tail.length >= BASH_TAIL_KEEP) {
          const evicted = tail.shift()!;
          tailBytes -= evicted.bytes;
          dropped += 1;
        }
        tail.push({ line, bytes });
        tailBytes += bytes;
        while (tailBytes > BASH_TAIL_MAX_BYTES && tail.length > 1) {
          const evicted = tail.shift()!;
          tailBytes -= evicted.bytes;
          dropped += 1;
        }
      };

      const outcome = await new Promise<{ exitCode: string | null; timedOut: boolean; cancelled: boolean }>(
        (resolve) => {
          let settled = false;
          const finish = (res: { exitCode: string | null; timedOut: boolean; cancelled: boolean }): void => {
            if (settled) return;
            settled = true;
            clearTimeout(timer);
            this.lineListeners.delete(onLine);
            this.closeListeners.delete(onClose);
            signal?.removeEventListener("abort", onAbort);
            resolve(res);
          };

          const onLine = (rawLine: string): void => {
            const line = cleanTerminalLine(rawLine);
            const idx = line.indexOf(sentinel);
            if (idx >= 0) {
              const before = line.slice(0, idx);
              if (before) accumulate(before);
              const after = line.slice(idx + sentinel.length).trim();
              const m = /^(-?\d+)/.exec(after);
              finish({ exitCode: m ? m[1]! : "0", timedOut: false, cancelled: false });
              return;
            }
            accumulate(line);
          };

          const onClose = (): void => {
            finish({ exitCode: null, timedOut: false, cancelled: false });
          };

          const onAbort = (): void => {
            finish({ exitCode: null, timedOut: false, cancelled: true });
          };

          const timer = setTimeout(() => {
            finish({ exitCode: null, timedOut: true, cancelled: false });
          }, timeoutS * 1000);

          this.lineListeners.add(onLine);
          this.closeListeners.add(onClose);
          if (signal) {
            if (signal.aborted) {
              onAbort();
              return;
            }
            signal.addEventListener("abort", onAbort, { once: true });
          }

          const payload = `${command}\nprintf '\\n${sentinel} %s\\n' $?\n`;
          try {
            proc.stdin!.write(payload);
          } catch {
            finish({ exitCode: null, timedOut: false, cancelled: false });
          }
        },
      );

      if (outcome.cancelled || outcome.timedOut || outcome.exitCode === null) {
        await this.stopProcAsync();
        if (!this.closed) {
          this.start();
        }
      }

      const middle = dropped > 0 ? [`... (${dropped} line(s) omitted) ...`] : [];
      const lines = [...head, ...middle, ...tail.map((t) => t.line)];
      let header = `exit_code=${outcome.exitCode ?? "?"}`;
      if (this.closed) {
        header += " (session closed)";
      } else if (outcome.cancelled) {
        header += " (cancelled; bash session was restarted)";
      } else if (outcome.timedOut) {
        header += ` (timed out after ${timeoutS}s; bash session was restarted)`;
      }
      const body = lines.length > 0 ? truncateLines(lines) : "(no output)";
      return truncateChars(`${header}\n${body}`);
    });
  }

  async restart(): Promise<string> {
    return this.runSerialized(async () => {
      this.closed = false;
      await this.stopProcAsync();
      this.start();
      return "Bash session restarted.";
    });
  }

  close(): void {
    this.closed = true;
    this.stopProc();
    // Unblock any in-flight execute() immediately instead of waiting for timeoutS
    for (const fn of [...this.closeListeners]) fn();
  }
}

const bashSessions = new Map<string, BashSession>();

function bashForCurrentWorkspace(): BashSession {
  const env = getRuntimeEnv();
  const ws = env.requireWorkspaceDir();
  const backend = env.shellBackend ?? DEFAULT_SHELL_BACKEND;
  const key = backend.sessionKey(ws);
  const existing = bashSessions.get(key);
  if (existing) {
    // LRU touch
    bashSessions.delete(key);
    bashSessions.set(key, existing);
    return existing;
  }
  const created = new BashSession(ws, backend);
  bashSessions.set(key, created);
  while (bashSessions.size > MAX_BASH_SESSIONS) {
    let victimKey: string | undefined;
    for (const [k, s] of bashSessions.entries()) {
      if (k !== key && !s.isBusy) {
        victimKey = k;
        break;
      }
    }
    if (victimKey === undefined) break;
    const evicted = bashSessions.get(victimKey);
    bashSessions.delete(victimKey);
    try {
      evicted?.close();
    } catch {
      // ignore
    }
  }
  return created;
}

export function closeAllBashSessions(): void {
  for (const s of bashSessions.values()) {
    try {
      s.close();
    } catch {
      // ignore
    }
  }
  bashSessions.clear();
}

export const BASH_TOOL_DEFINITION: ToolDefinition = {
  name: "bash",
  usageHint:
    "persistent session — cwd and env vars survive across calls. Use restart=true to reset. Avoid dangerous commands (rm -rf /, sudo).",
  description:
    "View file contents -> read_file; find files -> glob; search content -> grep. Do not write these as " +
    "cat/head/sed -n/ls/find/grep commands — bash is for running programs: builds, tests, scripts, package managers, git.\n" +
    "Runs in a persistent bash session rooted at the workspace. Output is truncated, timeouts restart the shell " +
    "to prevent leftover commands, and obviously dangerous privileged/device-level commands are blocked. Set " +
    "restart=true to reset the session.",
  inputSchema: {
    type: "object",
    properties: {
      command: { type: "string", description: "Shell command to run." },
      description: {
        type: "string",
        minLength: 1,
        maxLength: 1000,
        description: "One sentence describing the purpose.",
      },
      context_policy: {
        type: "string",
        enum: ["retire", "keep"],
        default: "retire",
        description:
          "Default retire. keep only for reading persistent instructions/skills needed throughout this send.",
      },
      restart: {
        type: "boolean",
        description: "Restart the persistent bash session instead of running command.",
      },
      timeout: { type: "integer", description: "Seconds to wait before timing out. Range: 1-600." },
    },
  },
};

export const runBash: ToolHandler = async (args) => {
  const bash = bashForCurrentWorkspace();
  if (args.restart === true) {
    return bash.restart();
  }
  const command = typeof args.command === "string" ? args.command : "";
  if (!command.trim()) {
    return "Error: command is required (or set restart=true).";
  }
  const timeoutS = clampInt(args.timeout, 120, 1, 600);
  return bash.execute(command, { timeoutS });
};
