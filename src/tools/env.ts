import { AsyncLocalStorage } from "node:async_hooks";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { PowerLoopError } from "../canonical/errors.js";
import type { CommandRules } from "./command_rules.js";
import {
  DEFAULT_FILE_BACKEND,
  type FileBackend,
  isLocalFileBackend,
  isSubpath,
  lexicalCanonicalizePath,
  targetToLogicalPath,
} from "./file_backend.js";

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
  fileBackend?: FileBackend | null;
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
  return isSubpath(child, parent);
}

export class RuntimeEnv {
  readonly workspaceDir: string | null;
  readonly homeDir: string | null;
  /** Unresolved lexical home path (retained for bash command scope checks when homeDir is symlinked). */
  readonly rawHomeDir: string | null;
  readonly skillsDir: string | null;
  readonly shellBackend: ShellBackend | null;
  readonly fileBackend: FileBackend | null;
  readonly blackboard: unknown | null;
  readonly blackboardId: string | null;
  readonly blockedCommandCategories: ReadonlySet<string>;
  readonly readOnlyRoots: readonly string[];
  readonly backgroundTimeoutS: number;
  readonly commandRules: CommandRules | null;
  readonly hasExplicitBackgroundTimeout: boolean;

  constructor(init: RuntimeEnvInit = {}) {
    this.fileBackend = init.fileBackend ?? null;
    const norm = isLocalFileBackend(this.fileBackend) ? canonicalizePath : lexicalCanonicalizePath;
    this.workspaceDir = init.workspaceDir ? norm(init.workspaceDir) : null;
    this.rawHomeDir = init.homeDir ? path.resolve(expandHome(init.homeDir)) : null;
    this.homeDir = init.homeDir ? norm(init.homeDir) : null;
    this.skillsDir = init.skillsDir ? norm(init.skillsDir) : null;
    this.shellBackend = init.shellBackend ?? null;
    this.blackboard = init.blackboard ?? null;
    this.blackboardId = init.blackboardId ?? null;
    this.blockedCommandCategories = new Set(init.blockedCommandCategories ?? []);
    this.readOnlyRoots = (init.readOnlyRoots ?? []).map((r) => norm(r));
    this.hasExplicitBackgroundTimeout = init.backgroundTimeoutS !== undefined;
    this.backgroundTimeoutS = init.backgroundTimeoutS ?? 300;
    this.commandRules = init.commandRules ?? null;
  }

  get effectiveFileBackend(): FileBackend {
    return this.fileBackend ?? DEFAULT_FILE_BACKEND;
  }

  static fromEnv(
    opts: {
      workspaceDir?: string | null;
      homeDir?: string | null;
      skillsDir?: string | null;
      shellBackend?: ShellBackend | null;
      fileBackend?: FileBackend | null;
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
    const rawWs =
      opts.workspaceDir !== undefined && opts.workspaceDir !== null
        ? opts.workspaceDir
        : (process.env.POWER_LOOP_WORKSPACE ?? "").trim();
    const rawSkills =
      opts.skillsDir !== undefined && opts.skillsDir !== null
        ? opts.skillsDir
        : (process.env.POWER_LOOP_SKILLS_DIR ?? "").trim();
    return new RuntimeEnv({
      ...opts,
      workspaceDir: rawWs?.trim() ? rawWs.trim() : null,
      homeDir: rawHome?.trim() ? rawHome.trim() : null,
      skillsDir: rawSkills?.trim() ? rawSkills.trim() : null,
    });
  }

  withOverrides(overrides: Partial<RuntimeEnvInit>): RuntimeEnv {
    return new RuntimeEnv({
      workspaceDir: overrides.workspaceDir !== undefined ? overrides.workspaceDir : this.workspaceDir,
      homeDir: overrides.homeDir !== undefined ? overrides.homeDir : (this.rawHomeDir ?? this.homeDir),
      skillsDir: overrides.skillsDir !== undefined ? overrides.skillsDir : this.skillsDir,
      shellBackend: overrides.shellBackend !== undefined ? overrides.shellBackend : this.shellBackend,
      fileBackend: overrides.fileBackend !== undefined ? overrides.fileBackend : this.fileBackend,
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
    const norm = isLocalFileBackend(this.fileBackend) ? canonicalizePath : lexicalCanonicalizePath;
    const roots = [norm(path.join(home, ".cache")), norm(path.join(home, "logs"))];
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
    fileBackend: bound.fileBackend ?? outer.fileBackend,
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

/**
 * Resolve `p` inside the directories this runtime is authorized to touch.
 * `purpose === "r"` permits reading from `readOnlyRoots` and `skillsDir`; any write purpose (`"rw"`, `"w"`)
 * rejects paths under `readOnlyRoots` or non-workspace `skillsDir`.
 */
export function safePath(p: string, purpose: "r" | "rw" | "w" = "rw", env?: RuntimeEnv): string {
  const runtimeEnv = env ?? getRuntimeEnv();
  const target = runtimeEnv.effectiveFileBackend.resolveTarget(
    p,
    runtimeEnv,
    purpose === "r" ? "read" : "write",
  );
  return targetToLogicalPath(target);
}

export function displayPath(resolvedPath: string, env?: RuntimeEnv): string {
  const runtimeEnv = env ?? getRuntimeEnv();
  const norm = isLocalFileBackend(runtimeEnv.fileBackend) ? canonicalizePath : lexicalCanonicalizePath;
  const resolved = norm(resolvedPath);
  const ws = runtimeEnv.workspaceDir ? norm(runtimeEnv.workspaceDir) : null;
  const home = runtimeEnv.homeDir ? norm(runtimeEnv.homeDir) : null;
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
