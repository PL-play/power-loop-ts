import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { canonicalizePath, type RuntimeEnv } from "./env.js";

export type FileRootKind = "workspace" | "skills" | "readonly";

export interface ResolvedFileTarget {
  rootKind: FileRootKind;
  rootPath: string; // Logical root identifier (e.g. workspaceDir / skillsDir / "/liveapp-ref")
  relPath: string; // Normalized POSIX relative path (never leading '/', never '..')
}

export interface FileStat {
  isFile: boolean;
  isDirectory: boolean;
  isSymbolicLink: boolean;
  size: number;
  mtimeMs: number;
  mtimeNs?: bigint;
  mode: number;
}

export interface DirEntry {
  name: string;
  isFile: boolean;
  isDirectory: boolean;
  isSymbolicLink: boolean;
}

export interface FileBackend {
  /** Resolve and authorize rawPath against runtime roots (remote implementations MUST NOT call host fs.lstatSync). */
  resolveTarget(rawPath: string, env: RuntimeEnv, access: "read" | "write"): ResolvedFileTarget;

  readBytes(target: ResolvedFileTarget, opts?: { offset?: number; maxBytes?: number }): Promise<Uint8Array>;
  writeBytes(
    target: ResolvedFileTarget,
    data: Uint8Array,
    opts?: { mode?: number; mkdirp?: boolean },
  ): Promise<void>;
  appendBytes(target: ResolvedFileTarget, data: Uint8Array, opts?: { mkdirp?: boolean }): Promise<void>;
  stat(target: ResolvedFileTarget): Promise<FileStat | null>;
  lstat(target: ResolvedFileTarget): Promise<FileStat | null>;
  readdir(target: ResolvedFileTarget): Promise<DirEntry[]>;
  mkdir(target: ResolvedFileTarget, opts?: { recursive?: boolean }): Promise<void>;
  rm(target: ResolvedFileTarget, opts?: { recursive?: boolean; force?: boolean }): Promise<void>;
  chmod(target: ResolvedFileTarget, mode: number): Promise<void>;

  /** Optional server-side pushdown glob returning normalized relative paths. */
  glob?(target: ResolvedFileTarget, opts: { pattern: string; limit?: number }): Promise<string[]>;
  /** Optional server-side pushdown grep returning matching lines. */
  grep?(
    target: ResolvedFileTarget,
    opts: {
      pattern: string;
      glob?: string;
      caseInsensitive?: boolean;
      includeHidden?: boolean;
      contextLines?: number;
      maxMatches?: number;
    },
  ): Promise<Array<{ path: string; line: number; text: string }>>;
}

export function assertCleanRawPath(rawPath: string): void {
  if (rawPath.includes("\0")) {
    throw new Error("Path contains forbidden NUL byte");
  }
  if (path.sep === "/" && rawPath.includes("\\")) {
    throw new Error(`Path contains forbidden backslash: ${rawPath}`);
  }
}

function expandHomeLexical(raw: string): string {
  if (raw === "~") return os.homedir();
  if (raw.startsWith("~/") || raw.startsWith(`~${path.sep}`)) {
    return path.join(os.homedir(), raw.slice(2));
  }
  return raw;
}

/**
 * Pure lexical absolute path normalization (zero host filesystem syscalls).
 */
export function lexicalCanonicalizePath(targetPath: string): string {
  assertCleanRawPath(targetPath);
  return path.resolve(expandHomeLexical(targetPath));
}

export function isSubpath(child: string, parent: string): boolean {
  const rel = path.relative(parent, child);
  return rel === "" || (rel !== ".." && !rel.startsWith(`..${path.sep}`) && !path.isAbsolute(rel));
}

function toPosixRelPath(root: string, candidate: string): string {
  const rel = path.relative(root, candidate);
  if (rel === "" || rel === ".") return "";
  if (rel === ".." || rel.startsWith(`..${path.sep}`) || path.isAbsolute(rel)) {
    throw new Error(`Path escapes root ${root}: ${candidate}`);
  }
  const posix = rel.split(path.sep).join("/");
  for (const seg of posix.split("/")) {
    if (seg === "..") {
      throw new Error(`Path contains forbidden '..' segment: ${candidate}`);
    }
  }
  return posix;
}

export function targetToLogicalPath(target: ResolvedFileTarget): string {
  if (!target.relPath) return target.rootPath;
  return path.join(target.rootPath, ...target.relPath.split("/"));
}

/**
 * Pure lexical multi-root target resolver (`readonly` -> `skills` -> `workspace` -> `@home` allowlist).
 * Performs ZERO host filesystem syscalls (`lstatSync` / `realpathSync`), safe for diskless remote workers.
 */
export function lexicalResolveTarget(
  rawPath: string,
  env: RuntimeEnv,
  access: "read" | "write",
): ResolvedFileTarget {
  const rawInput = (rawPath ?? "").trim();
  if (!rawInput) {
    throw new Error("Path is required");
  }
  assertCleanRawPath(rawInput);

  const workspaceDir = lexicalCanonicalizePath(env.requireWorkspaceDir());
  const homeDir = env.homeDir ? lexicalCanonicalizePath(env.homeDir) : null;
  const skillsDir = env.skillsDir ? lexicalCanonicalizePath(env.skillsDir) : null;
  const roRoots = env.readOnlyRoots.map((r) => lexicalCanonicalizePath(r));

  let candidate: string;
  if (rawInput.startsWith("@workspace/")) {
    candidate = lexicalCanonicalizePath(path.join(workspaceDir, rawInput.slice("@workspace/".length)));
  } else if (rawInput === "@workspace") {
    candidate = workspaceDir;
  } else if (rawInput.startsWith("@home/")) {
    const h = lexicalCanonicalizePath(env.requireHomeDir());
    candidate = lexicalCanonicalizePath(path.join(h, rawInput.slice("@home/".length)));
  } else if (rawInput === "@home") {
    candidate = lexicalCanonicalizePath(env.requireHomeDir());
  } else {
    const expanded = expandHomeLexical(rawInput);
    candidate = path.isAbsolute(expanded)
      ? lexicalCanonicalizePath(expanded)
      : lexicalCanonicalizePath(path.join(workspaceDir, expanded));
  }

  for (const roRoot of roRoots) {
    if (isSubpath(candidate, roRoot)) {
      if (access === "read") {
        return { rootKind: "readonly", rootPath: roRoot, relPath: toPosixRelPath(roRoot, candidate) };
      }
      throw new Error(
        `${rawPath} is under a read-only directory (${roRoot}): it can be read, not written. ` +
          "Write your own files in the workspace instead.",
      );
    }
  }

  if (skillsDir !== null && isSubpath(candidate, skillsDir) && !isSubpath(candidate, workspaceDir)) {
    if (access === "read") {
      return { rootKind: "skills", rootPath: skillsDir, relPath: toPosixRelPath(skillsDir, candidate) };
    }
    throw new Error(
      `${rawPath} is under the skills directory (${skillsDir}): it can be read, not written. ` +
        "Write your own files in the workspace instead.",
    );
  }

  if (isSubpath(candidate, workspaceDir)) {
    return {
      rootKind: "workspace",
      rootPath: workspaceDir,
      relPath: toPosixRelPath(workspaceDir, candidate),
    };
  }

  if (homeDir !== null && isSubpath(candidate, homeDir)) {
    const allowlist = [
      lexicalCanonicalizePath(path.join(homeDir, ".cache")),
      lexicalCanonicalizePath(path.join(homeDir, "logs")),
      ...(skillsDir ? [skillsDir] : []),
    ];
    for (const allowedRoot of allowlist) {
      if (isSubpath(candidate, allowedRoot)) {
        if (skillsDir && allowedRoot === skillsDir) {
          if (access !== "read") {
            throw new Error(
              `${rawPath} is under the skills directory (${skillsDir}): it can be read, not written. ` +
                "Write your own files in the workspace instead.",
            );
          }
          return { rootKind: "skills", rootPath: skillsDir, relPath: toPosixRelPath(skillsDir, candidate) };
        }
        return {
          rootKind: "workspace",
          rootPath: allowedRoot,
          relPath: toPosixRelPath(allowedRoot, candidate),
        };
      }
    }
    throw new Error(
      `Access to POWER_LOOP_HOME is restricted. Workspace is at ${workspaceDir}, ` +
        `home is at ${env.homeDir}. Use relative paths, @workspace/<path>, ` +
        "or an allowlisted @home/.cache, @home/logs, or skills path.",
    );
  }

  throw new Error(
    `Path escapes allowed directories: ${rawPath}. Workspace: ${workspaceDir}. Use relative paths or @workspace/<path>.`,
  );
}

function toFileStat(st: fs.BigIntStats): FileStat {
  return {
    isFile: st.isFile(),
    isDirectory: st.isDirectory(),
    isSymbolicLink: st.isSymbolicLink(),
    size: Number(st.size),
    mtimeMs: Number(st.mtimeMs),
    mtimeNs: st.mtimeNs,
    mode: Number(st.mode) & 0o777,
  };
}

/**
 * Default local filesystem `FileBackend` preserving exact local symlink-canonicalization,
 * non-blocking bounded fd reads, and nanosecond `mtimeNs` precision.
 */
export class LocalFileBackend implements FileBackend {
  resolveTarget(rawPath: string, env: RuntimeEnv, access: "read" | "write"): ResolvedFileTarget {
    const rawInput = (rawPath ?? "").trim();
    if (!rawInput) {
      throw new Error("Path is required");
    }
    assertCleanRawPath(rawInput);

    const workspaceDir = canonicalizePath(env.requireWorkspaceDir());
    const homeDir = env.homeDir ? canonicalizePath(env.homeDir) : null;
    const skillsDir = env.skillsDir ? canonicalizePath(env.skillsDir) : null;
    const roRoots = env.readOnlyRoots.map((r) => canonicalizePath(r));

    let candidate: string;
    if (rawInput.startsWith("@workspace/")) {
      candidate = canonicalizePath(path.join(workspaceDir, rawInput.slice("@workspace/".length)));
    } else if (rawInput === "@workspace") {
      candidate = workspaceDir;
    } else if (rawInput.startsWith("@home/")) {
      const h = canonicalizePath(env.requireHomeDir());
      candidate = canonicalizePath(path.join(h, rawInput.slice("@home/".length)));
    } else if (rawInput === "@home") {
      candidate = canonicalizePath(env.requireHomeDir());
    } else {
      const expanded = expandHomeLexical(rawInput);
      candidate = path.isAbsolute(expanded)
        ? canonicalizePath(expanded)
        : canonicalizePath(path.join(workspaceDir, expanded));
    }

    for (const roRoot of roRoots) {
      if (isSubpath(candidate, roRoot)) {
        if (access === "read") {
          return { rootKind: "readonly", rootPath: roRoot, relPath: toPosixRelPath(roRoot, candidate) };
        }
        throw new Error(
          `${rawPath} is under a read-only directory (${roRoot}): it can be read, not written. ` +
            "Write your own files in the workspace instead.",
        );
      }
    }

    if (skillsDir !== null && isSubpath(candidate, skillsDir) && !isSubpath(candidate, workspaceDir)) {
      if (access === "read") {
        return { rootKind: "skills", rootPath: skillsDir, relPath: toPosixRelPath(skillsDir, candidate) };
      }
      throw new Error(
        `${rawPath} is under the skills directory (${skillsDir}): it can be read, not written. ` +
          "Write your own files in the workspace instead.",
      );
    }

    if (isSubpath(candidate, workspaceDir)) {
      return {
        rootKind: "workspace",
        rootPath: workspaceDir,
        relPath: toPosixRelPath(workspaceDir, candidate),
      };
    }

    if (homeDir !== null && isSubpath(candidate, homeDir)) {
      for (const allowedRoot of env.homeRwAllowlist) {
        if (isSubpath(candidate, allowedRoot)) {
          if (skillsDir && allowedRoot === skillsDir) {
            if (access !== "read") {
              throw new Error(
                `${rawPath} is under the skills directory (${skillsDir}): it can be read, not written. ` +
                  "Write your own files in the workspace instead.",
              );
            }
            return { rootKind: "skills", rootPath: skillsDir, relPath: toPosixRelPath(skillsDir, candidate) };
          }
          return {
            rootKind: "workspace",
            rootPath: allowedRoot,
            relPath: toPosixRelPath(allowedRoot, candidate),
          };
        }
      }
      throw new Error(
        `Access to POWER_LOOP_HOME is restricted. Workspace is at ${workspaceDir}, ` +
          `home is at ${env.homeDir}. Use relative paths, @workspace/<path>, ` +
          "or an allowlisted @home/.cache, @home/logs, or skills path.",
      );
    }

    throw new Error(
      `Path escapes allowed directories: ${rawPath}. Workspace: ${workspaceDir}. Use relative paths or @workspace/<path>.`,
    );
  }

  private toHostPath(target: ResolvedFileTarget): string {
    return targetToLogicalPath(target);
  }

  async readBytes(
    target: ResolvedFileTarget,
    opts?: { offset?: number; maxBytes?: number },
  ): Promise<Uint8Array> {
    const fp = this.toHostPath(target);
    const openFlags = fs.constants.O_RDONLY | (fs.constants.O_NONBLOCK ?? 0);
    const fd = fs.openSync(fp, openFlags);
    try {
      const st = fs.fstatSync(fd);
      if (!st.isFile()) {
        throw new Error(`Refusing to read non-regular file: ${fp}`);
      }
      const startOffset = Math.max(0, opts?.offset ?? 0);
      const maxBytes = opts?.maxBytes;
      if (maxBytes !== undefined && maxBytes <= 0) {
        return new Uint8Array(0);
      }
      const chunkSize = 64 * 1024;
      const scratch = Buffer.allocUnsafe(chunkSize);
      const chunks: Buffer[] = [];
      let total = 0;
      let pos = startOffset;
      while (true) {
        const toRead = maxBytes !== undefined ? Math.min(chunkSize, maxBytes - total) : chunkSize;
        if (toRead <= 0) break;
        const n = fs.readSync(fd, scratch, 0, toRead, pos);
        if (n <= 0) break;
        chunks.push(Buffer.from(scratch.subarray(0, n)));
        total += n;
        pos += n;
      }
      return total === 0 ? new Uint8Array(0) : Buffer.concat(chunks, total);
    } finally {
      try {
        fs.closeSync(fd);
      } catch {
        // ignore close errors
      }
    }
  }

  async writeBytes(
    target: ResolvedFileTarget,
    data: Uint8Array,
    opts?: { mode?: number; mkdirp?: boolean },
  ): Promise<void> {
    const fp = this.toHostPath(target);
    if (opts?.mkdirp) {
      await fs.promises.mkdir(path.dirname(fp), { recursive: true });
    }
    await fs.promises.writeFile(fp, data, opts?.mode !== undefined ? { mode: opts.mode } : undefined);
  }

  async appendBytes(
    target: ResolvedFileTarget,
    data: Uint8Array,
    opts?: { mkdirp?: boolean },
  ): Promise<void> {
    const fp = this.toHostPath(target);
    if (opts?.mkdirp) {
      await fs.promises.mkdir(path.dirname(fp), { recursive: true });
    }
    await fs.promises.appendFile(fp, data);
  }

  async stat(target: ResolvedFileTarget): Promise<FileStat | null> {
    const fp = this.toHostPath(target);
    try {
      const st = await fs.promises.stat(fp, { bigint: true });
      return toFileStat(st);
    } catch (err) {
      const code = (err as NodeJS.ErrnoException)?.code;
      if (code === "ENOENT" || code === "ENOTDIR") return null;
      throw err;
    }
  }

  async lstat(target: ResolvedFileTarget): Promise<FileStat | null> {
    const fp = this.toHostPath(target);
    try {
      const st = await fs.promises.lstat(fp, { bigint: true });
      return toFileStat(st);
    } catch (err) {
      const code = (err as NodeJS.ErrnoException)?.code;
      if (code === "ENOENT" || code === "ENOTDIR") return null;
      throw err;
    }
  }

  async readdir(target: ResolvedFileTarget): Promise<DirEntry[]> {
    const dp = this.toHostPath(target);
    const entries = await fs.promises.readdir(dp, { withFileTypes: true });
    return entries.map((e) => ({
      name: e.name,
      isFile: e.isFile(),
      isDirectory: e.isDirectory(),
      isSymbolicLink: e.isSymbolicLink(),
    }));
  }

  async mkdir(target: ResolvedFileTarget, opts?: { recursive?: boolean }): Promise<void> {
    await fs.promises.mkdir(this.toHostPath(target), { recursive: opts?.recursive ?? true });
  }

  async rm(target: ResolvedFileTarget, opts?: { recursive?: boolean; force?: boolean }): Promise<void> {
    await fs.promises.rm(this.toHostPath(target), {
      recursive: opts?.recursive ?? false,
      force: opts?.force ?? false,
    });
  }

  async chmod(target: ResolvedFileTarget, mode: number): Promise<void> {
    await fs.promises.chmod(this.toHostPath(target), mode & 0o777);
  }
}

export const DEFAULT_FILE_BACKEND: FileBackend = new LocalFileBackend();

export function isLocalFileBackend(backend: FileBackend | null | undefined): boolean {
  return backend == null || backend instanceof LocalFileBackend;
}
