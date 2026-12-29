import { AsyncLocalStorage } from "node:async_hooks";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { PowerLoopError } from "../canonical/errors.js";
import type { CommandRules } from "./command_rules.js";

export class RuntimeEnvError extends PowerLoopError {
  readonly code = "runtime.env_error";

  constructor(message: string) {
    super(message);
    this.name = "RuntimeEnvError";
  }
}

export interface ShellBackend {
  sessionKey(workspaceDir: string): string;
  launchArgv(workspaceDir: string): readonly string[];
  launchCwd(workspaceDir: string): string;
  launchEnv(workspaceDir: string): Record<string, string | undefined>;
  touch?(workspaceDir: string): void;
}

export interface RuntimeEnvInit {
  workspaceDir?: string | null;
  homeDir?: string | null;
  skillsDir?: string | null;
  shellBackend?: ShellBackend | null;
  blackboard?: unknown | null;
  blackboardId?: string | null;
  blockedCommandCategories?: Iterable<string>;
  readOnlyRoots?: readonly string[];
  backgroundTimeoutS?: number;
  commandRules?: CommandRules | null;
}

function expandHome(raw: string): string {
  if (raw === "~") return os.homedir();
  if (raw.startsWith("~/") || raw.startsWith(`~${path.sep}`)) {
    return path.join(os.homedir(), raw.slice(2));
  }
  return raw;
}

const MAX_SYMLINK_DEPTH = 40;

/**
 * Resolve a path canonically component-by-component (matching Python `Path.resolve(strict=False)`),
 * following symlinks via `lstatSync` + `readlinkSync` even when the target does NOT yet exist
 * (dangling symlinks). Prevents dangling symlink escapes out of workspace or into `readOnlyRoots`.
 */
export function canonicalizePath(targetPath: string): string {
  const abs = path.resolve(expandHome(targetPath));
  const parsed = path.parse(abs);
  let current = parsed.root;
  const remaining = abs
    .slice(parsed.root.length)
    .split(path.sep)
    .filter((seg) => seg.length > 0);
  let symlinksFollowed = 0;

  while (remaining.length > 0) {
    const seg = remaining.shift()!;
    if (seg === ".") continue;
    if (seg === "..") {
      current = path.dirname(current);
      continue;
    }
    const next = path.join(current, seg);
    let st: fs.Stats | null = null;
    try {
      st = fs.lstatSync(next);
    } catch {
      // Non-existent path segment: append lexically and continue resolving remaining segments
      current = next;
      continue;
    }
    if (st.isSymbolicLink()) {
      symlinksFollowed += 1;
      if (symlinksFollowed > MAX_SYMLINK_DEPTH) {
        throw new Error(`Too many levels of symbolic links: ${targetPath}`);
      }
      const linkTarget = fs.readlinkSync(next);
      const resolvedLink = path.isAbsolute(linkTarget)
        ? path.resolve(linkTarget)
        : path.resolve(current, linkTarget);
      const linkParsed = path.parse(resolvedLink);
      current = linkParsed.root;
      const linkParts = resolvedLink
        .slice(linkParsed.root.length)
        .split(path.sep)
        .filter((s) => s.length > 0);
      remaining.unshift(...linkParts);
    } else {
      current = next;
    }
  }
  return current;
}

function isRelativeTo(child: string, parent: string): boolean {
  const rel = path.relative(parent, child);
  return rel === "" || (!rel.startsWith("..") && !path.isAbsolute(rel));
}

function resolveOptionalPath(explicit: string | null | undefined, envKey: string): string | null {
  const raw = explicit !== undefined && explicit !== null ? explicit : (process.env[envKey] ?? "").trim();
  if (!raw?.trim()) return null;
  return canonicalizePath(raw.trim());
}

export class RuntimeEnv {
  readonly workspaceDir: string | null;
  readonly homeDir: string | null;
  /** Unresolved lexical home path (retained for bash command scope checks when homeDir is symlinked). */
  readonly rawHomeDir: string | null;
  readonly skillsDir: string | null;
  readonly shellBackend: ShellBackend | null;
  readonly blackboard: unknown | null;
  readonly blackboardId: string | null;
  readonly blockedCommandCategories: ReadonlySet<string>;
  readonly readOnlyRoots: readonly string[];
  readonly backgroundTimeoutS: number;
  readonly commandRules: CommandRules | null;
  readonly hasExplicitBackgroundTimeout: boolean;

  constructor(init: RuntimeEnvInit = {}) {
    this.workspaceDir = init.workspaceDir ? canonicalizePath(init.workspaceDir) : null;
    this.rawHomeDir = init.homeDir ? path.resolve(expandHome(init.homeDir)) : null;
    this.homeDir = init.homeDir ? canonicalizePath(init.homeDir) : null;
    this.skillsDir = init.skillsDir ? canonicalizePath(init.skillsDir) : null;
    this.shellBackend = init.shellBackend ?? null;
    this.blackboard = init.blackboard ?? null;
    this.blackboardId = init.blackboardId ?? null;
    this.blockedCommandCategories = new Set(init.blockedCommandCategories ?? []);
    this.readOnlyRoots = (init.readOnlyRoots ?? []).map((r) => canonicalizePath(r));
    this.hasExplicitBackgroundTimeout = init.backgroundTimeoutS !== undefined;
    this.backgroundTimeoutS = init.backgroundTimeoutS ?? 300;
    this.commandRules = init.commandRules ?? null;
  }

  static fromEnv(
    opts: {
      workspaceDir?: string | null;
      homeDir?: string | null;
      skillsDir?: string | null;
      shellBackend?: ShellBackend | null;
      blackboard?: unknown | null;
      blackboardId?: string | null;
      blockedCommandCategories?: Iterable<string>;
      readOnlyRoots?: readonly string[];
      backgroundTimeoutS?: number;
      commandRules?: CommandRules | null;
    } = {},
  ): RuntimeEnv {
    const rawHome =
      opts.homeDir !== undefined && opts.homeDir !== null
        ? opts.homeDir
        : (process.env.POWER_LOOP_HOME ?? "").trim();
    return new RuntimeEnv({
      ...opts,
      workspaceDir: resolveOptionalPath(opts.workspaceDir, "POWER_LOOP_WORKSPACE"),
      homeDir: rawHome?.trim() ? rawHome.trim() : null,
      skillsDir: resolveOptionalPath(opts.skillsDir, "POWER_LOOP_SKILLS_DIR"),
    });
  }

  withOverrides(overrides: Partial<RuntimeEnvInit>): RuntimeEnv {
    return new RuntimeEnv({
      workspaceDir: overrides.workspaceDir !== undefined ? overrides.workspaceDir : this.workspaceDir,
      homeDir: overrides.homeDir !== undefined ? overrides.homeDir : (this.rawHomeDir ?? this.homeDir),
      skillsDir: overrides.skillsDir !== undefined ? overrides.skillsDir : this.skillsDir,
      shellBackend: overrides.shellBackend !== undefined ? overrides.shellBackend : this.shellBackend,
      blackboard: overrides.blackboard !== undefined ? overrides.blackboard : this.blackboard,
      blackboardId: overrides.blackboardId !== undefined ? overrides.blackboardId : this.blackboardId,
      blockedCommandCategories:
        overrides.blockedCommandCategories !== undefined
          ? overrides.blockedCommandCategories
          : this.blockedCommandCategories,
      readOnlyRoots: overrides.readOnlyRoots !== undefined ? overrides.readOnlyRoots : this.readOnlyRoots,
      backgroundTimeoutS:
        overrides.backgroundTimeoutS !== undefined ? overrides.backgroundTimeoutS : this.backgroundTimeoutS,
      commandRules: overrides.commandRules !== undefined ? overrides.commandRules : this.commandRules,
    });
  }

  requireWorkspaceDir(): string {
    if (!this.workspaceDir) {
      throw new RuntimeEnvError(
        "POWER_LOOP_WORKSPACE is required for default filesystem, search, shell, and background tools. " +
          "Pass workspaceDir to createDefaultToolRegistry(...) or set POWER_LOOP_WORKSPACE.",
      );
    }
    return this.workspaceDir;
  }

  requireHomeDir(): string {
    if (!this.homeDir) {
      throw new RuntimeEnvError(
        "POWER_LOOP_HOME is required for runtime cache/home access. " +
          "Pass homeDir to createDefaultToolRegistry(...) or set POWER_LOOP_HOME.",
      );
    }
    return this.homeDir;
  }

  requireSkillsDir(): string {
    if (!this.skillsDir) {
      throw new RuntimeEnvError(
        "POWER_LOOP_SKILLS_DIR is required for default skill loading. " +
          "Pass skillsDir or set POWER_LOOP_SKILLS_DIR.",
      );
    }
    return this.skillsDir;
  }

  get homeRwAllowlist(): readonly string[] {
    const home = this.requireHomeDir();
    const roots = [canonicalizePath(path.join(home, ".cache")), canonicalizePath(path.join(home, "logs"))];
    if (this.skillsDir) {
      roots.push(this.skillsDir);
    }
    return roots;
  }
}

const runtimeEnvStorage = new AsyncLocalStorage<RuntimeEnv>();

export function getRuntimeEnv(): RuntimeEnv {
  return runtimeEnvStorage.getStore() ?? RuntimeEnv.fromEnv();
}

export function runWithRuntimeEnv<T>(env: RuntimeEnv, fn: () => T): T {
  return runtimeEnvStorage.run(env, fn);
}

/**
 * Merge a bound path-level `RuntimeEnv` with any outer ambient `RuntimeEnv` (matching Python H5.1):
 * explicitly configured fields on `bound` win, while unset fields inherit from the outer context.
 */
export function mergeBoundRuntimeEnv(bound: RuntimeEnv): RuntimeEnv {
  const outer = runtimeEnvStorage.getStore() ?? RuntimeEnv.fromEnv();
  return new RuntimeEnv({
    workspaceDir: bound.workspaceDir ?? outer.workspaceDir,
    homeDir: bound.rawHomeDir ?? bound.homeDir ?? outer.rawHomeDir ?? outer.homeDir,
    skillsDir: bound.skillsDir ?? outer.skillsDir,
    shellBackend: bound.shellBackend ?? outer.shellBackend,
    blackboard: bound.blackboard ?? outer.blackboard,
    blackboardId: bound.blackboardId ?? outer.blackboardId,
    blockedCommandCategories:
      bound.blockedCommandCategories.size > 0
        ? bound.blockedCommandCategories
        : outer.blockedCommandCategories,
    readOnlyRoots: bound.readOnlyRoots.length > 0 ? bound.readOnlyRoots : outer.readOnlyRoots,
    backgroundTimeoutS: bound.hasExplicitBackgroundTimeout
      ? bound.backgroundTimeoutS
      : outer.backgroundTimeoutS,
    commandRules: bound.commandRules ?? outer.commandRules,
  });
}

function isInHomeRwAllowlist(resolvedPath: string, env: RuntimeEnv): boolean {
  for (const root of env.homeRwAllowlist) {
    if (isRelativeTo(resolvedPath, root)) return true;
  }
  return false;
}

function readOnlyRootOf(resolvedPath: string, env: RuntimeEnv): string | null {
  for (const root of env.readOnlyRoots) {
    if (isRelativeTo(resolvedPath, root)) return root;
  }
  return null;
}

/**
 * Resolve `p` inside the directories this runtime is authorized to touch.
 * `purpose === "r"` permits reading from `readOnlyRoots`; any write purpose (`"rw"`, `"w"`)
 * rejects paths under `readOnlyRoots`.
 */
export function safePath(p: string, purpose: "r" | "rw" | "w" = "rw", env?: RuntimeEnv): string {
  const runtimeEnv = env ?? getRuntimeEnv();
  const workspaceDir = canonicalizePath(runtimeEnv.requireWorkspaceDir());
  const homeDir = runtimeEnv.homeDir ? canonicalizePath(runtimeEnv.homeDir) : null;

  const rawInput = (p ?? "").trim();
  if (!rawInput) {
    throw new Error("Path is required");
  }

  let candidate: string;
  if (rawInput.startsWith("@workspace/")) {
    candidate = canonicalizePath(path.join(workspaceDir, rawInput.slice("@workspace/".length)));
  } else if (rawInput === "@workspace") {
    candidate = workspaceDir;
  } else if (rawInput.startsWith("@home/")) {
    const h = canonicalizePath(runtimeEnv.requireHomeDir());
    candidate = canonicalizePath(path.join(h, rawInput.slice("@home/".length)));
  } else if (rawInput === "@home") {
    candidate = canonicalizePath(runtimeEnv.requireHomeDir());
  } else {
    const expanded = expandHome(rawInput);
    candidate = path.isAbsolute(expanded)
      ? canonicalizePath(expanded)
      : canonicalizePath(path.join(workspaceDir, expanded));
  }

  const roRoot = readOnlyRootOf(candidate, runtimeEnv);
  if (roRoot !== null) {
    if (purpose === "r") return candidate;
    throw new Error(
      `${p} is under a read-only directory (${roRoot}): it can be read, not written. ` +
        "Write your own files in the workspace instead.",
    );
  }

  if (isRelativeTo(candidate, workspaceDir)) {
    return candidate;
  }

  if (homeDir !== null && isRelativeTo(candidate, homeDir)) {
    if (isInHomeRwAllowlist(candidate, runtimeEnv)) {
      return candidate;
    }
    throw new Error(
      `Access to POWER_LOOP_HOME is restricted. Workspace is at ${workspaceDir}, ` +
        `home is at ${runtimeEnv.homeDir}. Use relative paths, @workspace/<path>, ` +
        "or an allowlisted @home/.cache, @home/logs, or skills path.",
    );
  }

  throw new Error(
    `Path escapes allowed directories: ${p}. Workspace: ${workspaceDir}. Use relative paths or @workspace/<path>.`,
  );
}

export function displayPath(resolvedPath: string, env?: RuntimeEnv): string {
  const runtimeEnv = env ?? getRuntimeEnv();
  const resolved = canonicalizePath(resolvedPath);
  const ws = runtimeEnv.workspaceDir ? canonicalizePath(runtimeEnv.workspaceDir) : null;
  const home = runtimeEnv.homeDir ? canonicalizePath(runtimeEnv.homeDir) : null;
  if (ws !== null && isRelativeTo(resolved, ws)) {
    const rel = path.relative(ws, resolved);
    return rel === "" ? "." : rel.split(path.sep).join("/");
  }
  if (home !== null && isRelativeTo(resolved, home)) {
    const rel = path.relative(home, resolved).split(path.sep).join("/");
    return rel === "" ? "@home" : `@home/${rel}`;
  }
  return resolved;
}
