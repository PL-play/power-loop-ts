import { execFile } from "node:child_process";
import * as fs from "node:fs";
import * as path from "node:path";
import { promisify } from "node:util";
import { getToolRuntimeContext, type ToolDefinition, type ToolHandler } from "../core/tools.js";
import { canonicalizePath, displayPath, getRuntimeEnv, type RuntimeEnv } from "./env.js";
import {
  type FileBackend,
  isLocalFileBackend,
  lexicalCanonicalizePath,
  type ResolvedFileTarget,
  targetToLogicalPath,
} from "./file_backend.js";
import { truncateChars } from "./shell.js";

const execFileAsync = promisify(execFile);

const TEXT_FILE_MAX_BYTES = 5 * 1024 * 1024;
const READ_DEFAULT_LIMIT = 2000;
const READ_MAX_LIMIT = 20_000;
const SEARCH_MAX_RESULTS = 500;
const GLOB_MAX_RESULTS = 500;
const MAX_GLOB_ENTRIES = 50_000;
const MAX_GREP_FILES = 10_000;
const MAX_FALLBACK_REGEX_LEN = 500;
const MAX_FILE_READ_STATE = 4096;

export const COMMON_SKIP_DIRS: ReadonlySet<string> = new Set([
  ".git",
  ".hg",
  ".svn",
  ".mypy_cache",
  ".pytest_cache",
  ".ruff_cache",
  ".tox",
  ".venv",
  "__pycache__",
  "build",
  "dist",
  "node_modules",
  "target",
  "vendor",
]);

interface FileStamp {
  mtimeNs: bigint;
  size: bigint;
}

const fileReadState = new Map<string, FileStamp>();

export function clearFileReadState(): void {
  fileReadState.clear();
}

async function fileStamp(target: ResolvedFileTarget, backend: FileBackend): Promise<FileStamp | null> {
  const st = await backend.stat(target);
  if (!st) return null;
  const mtimeNs = st.mtimeNs ?? BigInt(Math.trunc(st.mtimeMs)) * 1_000_000n;
  return { mtimeNs, size: BigInt(st.size) };
}

function readStateKey(fp: string, env: RuntimeEnv): string {
  const sid = getToolRuntimeContext().sessionId ?? "__global__";
  const norm = isLocalFileBackend(env.fileBackend) ? canonicalizePath(fp) : lexicalCanonicalizePath(fp);
  return `${sid}\0${norm}`;
}

async function rememberRead(
  target: ResolvedFileTarget,
  fp: string,
  backend: FileBackend,
  env: RuntimeEnv,
): Promise<void> {
  const stamp = await fileStamp(target, backend);
  if (!stamp) return;
  const key = readStateKey(fp, env);
  fileReadState.delete(key);
  fileReadState.set(key, stamp);
  while (fileReadState.size > MAX_FILE_READ_STATE) {
    const oldest = fileReadState.keys().next().value;
    if (oldest === undefined) break;
    fileReadState.delete(oldest);
  }
}

async function readStateKind(
  target: ResolvedFileTarget,
  fp: string,
  backend: FileBackend,
  env: RuntimeEnv,
): Promise<"unread" | "stale" | null> {
  const key = readStateKey(fp, env);
  const prev = fileReadState.get(key);
  if (!prev) return "unread";
  const cur = await fileStamp(target, backend);
  if (cur && (cur.mtimeNs !== prev.mtimeNs || cur.size !== prev.size)) {
    return "stale";
  }
  return null;
}

function looksBinary(data: Buffer): boolean {
  if (data.includes(0)) return true;
  if (data.length === 0) return false;
  const sample = data.subarray(0, 4096);
  let asciiIsh = 0;
  for (const byte of sample) {
    if (
      byte === 10 ||
      byte === 13 ||
      byte === 9 ||
      byte === 8 ||
      byte === 12 ||
      (byte >= 32 && byte <= 126)
    ) {
      asciiIsh += 1;
    }
  }
  if (asciiIsh / sample.length >= 0.7) return false;
  const text = sample.toString("utf8");
  let bad = 0;
  for (const ch of text) {
    const cp = ch.codePointAt(0) ?? 0;
    if (
      ch === "\uFFFD" ||
      cp === 0x7f ||
      (cp < 32 && ch !== "\n" && ch !== "\r" && ch !== "\t" && ch !== "\f" && ch !== "\b")
    ) {
      bad += 1;
    }
  }
  return text.length > 0 && bad / text.length > 0.15;
}

async function readTextFile(
  target: ResolvedFileTarget,
  fp: string,
  backend: FileBackend,
  env: RuntimeEnv,
  maxBytes = TEXT_FILE_MAX_BYTES,
): Promise<string> {
  const st = await backend.stat(target);
  if (!st) throw new Error(`File not found: ${displayPath(fp, env)}`);
  if (st.isDirectory) throw new Error(`Is a directory: ${displayPath(fp, env)}`);
  if (!st.isFile) {
    throw new Error(`Refusing to read non-regular file as text: ${displayPath(fp, env)}`);
  }
  if (st.size > maxBytes) {
    throw new Error(
      `File is too large to read as text (${st.size} bytes > ${maxBytes} bytes): ${displayPath(fp, env)}. ` +
        "Use grep/glob for targeted search.",
    );
  }
  const raw = await backend.readBytes(target, { maxBytes: maxBytes + 1 });
  if (raw.length > maxBytes) {
    throw new Error(`File is too large to read as text (>${maxBytes} bytes): ${displayPath(fp, env)}.`);
  }
  const data = Buffer.from(raw);
  if (looksBinary(data)) {
    throw new Error(`Refusing to read binary-looking file as text: ${displayPath(fp, env)}`);
  }
  return data.toString("utf8");
}

function splitBom(raw: string): { bom: string; content: string } {
  if (raw.startsWith("\uFEFF")) {
    return { bom: "\uFEFF", content: raw.slice(1) };
  }
  return { bom: "", content: raw };
}

function detectLineEnding(content: string): "\r\n" | "\r" | "\n" {
  let crlf = 0;
  let lf = 0;
  let cr = 0;
  for (let i = 0; i < content.length; i++) {
    const ch = content[i];
    if (ch === "\r") {
      if (content[i + 1] === "\n") {
        crlf += 1;
        i += 1;
      } else {
        cr += 1;
      }
    } else if (ch === "\n") {
      lf += 1;
    }
  }
  if (crlf >= lf && crlf >= cr && crlf > 0) return "\r\n";
  if (cr > lf && cr > crlf) return "\r";
  return "\n";
}

function normalizeToLf(text: string): string {
  return text.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
}

function restoreLineEndings(text: string, ending: "\r\n" | "\r" | "\n"): string {
  if (ending === "\n") return text;
  return text.replace(/\n/g, ending);
}

function clampInt(value: unknown, fallback: number, min: number, max: number): number {
  const n = typeof value === "number" ? Math.trunc(value) : Number.parseInt(String(value ?? ""), 10);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(n, max));
}

function countOccurrences(haystack: string, needle: string): number {
  if (!needle) return 0;
  let count = 0;
  let pos = 0;
  while (true) {
    const idx = haystack.indexOf(needle, pos);
    if (idx === -1) break;
    count += 1;
    pos = idx + needle.length;
  }
  return count;
}

function lineNumbersForOffsets(content: string, needle: string, maxLines = 5): string[] {
  const out: string[] = [];
  let pos = 0;
  while (out.length < maxLines) {
    const idx = content.indexOf(needle, pos);
    if (idx === -1) break;
    const lineNo = content.slice(0, idx).split("\n").length;
    out.push(String(lineNo));
    pos = idx + needle.length;
  }
  return out;
}

function generateSimpleDiff(before: string, after: string): string {
  const aLines = before.split("\n");
  const bLines = after.split("\n");
  let start = 0;
  while (start < aLines.length && start < bLines.length && aLines[start] === bLines[start]) {
    start += 1;
  }
  let endA = aLines.length - 1;
  let endB = bLines.length - 1;
  while (endA >= start && endB >= start && aLines[endA] === bLines[endB]) {
    endA -= 1;
    endB -= 1;
  }
  const ctxLo = Math.max(0, start - 2);
  const ctxHiA = Math.min(aLines.length - 1, endA + 2);
  const ctxHiB = Math.min(bLines.length - 1, endB + 2);
  const out: string[] = [`@@ -${ctxLo + 1},${ctxHiA - ctxLo + 1} +${ctxLo + 1},${ctxHiB - ctxLo + 1} @@`];
  for (let i = ctxLo; i < start; i++) out.push(` ${aLines[i]}`);
  for (let i = start; i <= endA; i++) out.push(`-${aLines[i]}`);
  for (let i = start; i <= endB; i++) out.push(`+${bLines[i]}`);
  for (let i = endA + 1; i <= ctxHiA; i++) out.push(` ${aLines[i]}`);
  return out.slice(0, 120).join("\n");
}

function jsonSyntaxWarning(fp: string, updated: string, env: RuntimeEnv): string {
  if (path.extname(fp).toLowerCase() !== ".json") return "";
  try {
    JSON.parse(updated);
    return "";
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return `\nWARNING: ${displayPath(fp, env)} is NOT valid JSON after this change (${msg}). The file was written anyway — fix the syntax before using it.`;
  }
}

// ── read_file ──

export const READ_FILE_DEFINITION: ToolDefinition = {
  name: "read_file",
  usageHint:
    'returns numbered lines ("  1|code"). Use offset/limit for large files. Pass a directory path to list contents.',
  description:
    "Read a UTF-8 text file with stable line numbers, or list a directory. " +
    "Large files are paged by line range using offset and limit. " +
    "Binary-looking files are refused.",
  inputSchema: {
    type: "object",
    properties: {
      path: {
        type: "string",
        description: "Workspace-relative path, absolute workspace path, or @workspace/...",
      },
      offset: { type: "integer", description: "1-based starting line. Defaults to 1." },
      limit: { type: "integer", description: "Maximum number of lines to return." },
    },
    required: ["path"],
  },
  requiredParams: ["path"],
  asyncCapable: true,
};

function childTarget(parent: ResolvedFileTarget, name: string): ResolvedFileTarget {
  return {
    rootKind: parent.rootKind,
    rootPath: parent.rootPath,
    relPath: parent.relPath ? `${parent.relPath}/${name}` : name,
  };
}

async function listDirectory(
  target: ResolvedFileTarget,
  dp: string,
  backend: FileBackend,
  env: RuntimeEnv,
  limit = 200,
): Promise<string> {
  const entries = (await backend.readdir(target)).sort((a, b) => {
    const ad = a.isDirectory ? 0 : 1;
    const bd = b.isDirectory ? 0 : 1;
    if (ad !== bd) return ad - bd;
    return a.name.toLowerCase().localeCompare(b.name.toLowerCase());
  });
  const lines = [`Directory: ${displayPath(dp, env)}/`];
  for (const entry of entries.slice(0, limit)) {
    const prefix = entry.isDirectory ? "d " : "f ";
    let size = "";
    if (entry.isFile) {
      try {
        const st = await backend.stat(childTarget(target, entry.name));
        size = st ? ` (${st.size} bytes)` : " (size unavailable)";
      } catch {
        size = " (size unavailable)";
      }
    }
    lines.push(`  ${prefix}${entry.name}${size}`);
  }
  if (entries.length > limit) {
    lines.push(`  ... and ${entries.length - limit} more entries`);
  }
  return lines.join("\n");
}

export const runRead: ToolHandler = async (args) => {
  try {
    const env = getRuntimeEnv();
    const backend = env.effectiveFileBackend;
    const target = backend.resolveTarget(String(args.path ?? ""), env, "read");
    const fp = targetToLogicalPath(target);
    const st = await backend.stat(target);
    if (st?.isDirectory) {
      return await listDirectory(target, fp, backend, env);
    }
    const text = await readTextFile(target, fp, backend, env);
    const normalizedText = normalizeToLf(text);
    const allLines = normalizedText.length === 0 ? [] : normalizedText.split("\n");
    if (allLines.length > 0 && normalizedText.endsWith("\n")) {
      allLines.pop();
    }
    const total = allLines.length;
    const rawOffset =
      args.offset !== undefined && args.offset !== null ? clampInt(args.offset, 1, 1, 10_000_000) : 1;
    const start = Math.max(0, rawOffset - 1);
    const pageLimit =
      args.limit !== undefined && args.limit !== null
        ? clampInt(args.limit, READ_DEFAULT_LIMIT, 1, READ_MAX_LIMIT)
        : READ_DEFAULT_LIMIT;
    const end = Math.min(total, start + pageLimit);
    const selected = allLines.slice(start, end);
    const numbered = selected.map((line, i) => `${String(start + i + 1).padStart(6, " ")}|${line}`);
    let header = `(${displayPath(fp, env)}: showing lines ${start + 1}-${end} of ${total})`;
    if (end < total) {
      header += ` Use offset=${end + 1} to continue.`;
    }
    await rememberRead(target, fp, backend, env);
    return truncateChars(`${header}\n${numbered.length > 0 ? numbered.join("\n") : "(empty file)"}`);
  } catch (err) {
    return `Error: ${err instanceof Error ? err.message : String(err)}`;
  }
};

// ── write_file ──

export const WRITE_FILE_DEFINITION: ToolDefinition = {
  name: "write_file",
  usageHint: "create or overwrite a UTF-8 text file with complete content ('path' and 'content' required).",
  description:
    "Create a new UTF-8 text file or overwrite an existing one with the complete provided content. " +
    "Parent directories are created automatically. Set overwrite=false to refuse overwriting an existing file.",
  inputSchema: {
    type: "object",
    properties: {
      path: {
        type: "string",
        description: "Workspace-relative path, absolute workspace path, or @workspace/...",
      },
      content: { type: "string", description: "Complete UTF-8 file content to write." },
      overwrite: {
        type: "boolean",
        description: "Whether an existing file may be overwritten. Defaults to true.",
      },
    },
    required: ["path", "content"],
  },
  requiredParams: ["path", "content"],
};

export const runWrite: ToolHandler = async (args) => {
  try {
    const env = getRuntimeEnv();
    const backend = env.effectiveFileBackend;
    const target = backend.resolveTarget(String(args.path ?? ""), env, "write");
    const fp = targetToLogicalPath(target);
    const content = String(args.content ?? "");
    const overwrite = args.overwrite !== false;
    const prev = await backend.stat(target);
    if (prev?.isDirectory) {
      return `Error: Cannot write file because path is a directory: ${displayPath(fp, env)}`;
    }
    const existed = prev !== null;
    if (existed && !overwrite) {
      return `Error: File already exists and overwrite=false: ${displayPath(fp, env)}`;
    }
    const oldSize = prev ? prev.size : 0;
    const data = Buffer.from(content, "utf8");
    await backend.writeBytes(target, data, { mkdirp: true });
    await rememberRead(target, fp, backend, env);
    const bytes = data.length;
    const normContent = normalizeToLf(content);
    const lineCount =
      normContent.length === 0
        ? 0
        : (normContent.endsWith("\n") ? normContent.slice(0, -1) : normContent).split("\n").length;
    const disp = displayPath(fp, env);
    if (existed) {
      return `Wrote ${bytes} bytes (${lineCount} lines) to ${disp} (overwritten, was ${oldSize} bytes)`;
    }
    return `Wrote ${bytes} bytes (${lineCount} lines) to ${disp} (new file)`;
  } catch (err) {
    return `Error: ${err instanceof Error ? err.message : String(err)}`;
  }
};

// ── edit_file ──

export const EDIT_FILE_DEFINITION: ToolDefinition = {
  name: "edit_file",
  usageHint:
    "str_replace (old_text -> new_text). old_text must be unique — include more context if ambiguous. Set replace_all=true to replace every occurrence.",
  description:
    "Replace text in an existing UTF-8 file using an exact, unique old_text snippet. Include enough surrounding " +
    "context so old_text matches once, or set replace_all=true to replace every occurrence. " +
    "Preserves BOM and dominant line endings and returns a diff.",
  inputSchema: {
    type: "object",
    properties: {
      path: { type: "string", description: "File to edit." },
      old_text: { type: "string", description: "Exact current text to replace. Must not be empty." },
      new_text: { type: "string", description: "Replacement text." },
      replace_all: {
        type: "boolean",
        description: "Replace every exact occurrence instead of requiring uniqueness. Defaults to false.",
      },
    },
    required: ["path", "old_text", "new_text"],
  },
  requiredParams: ["path", "old_text", "new_text"],
};

function normalizedForDiagnostic(text: string): string {
  return text.replace(/[ \t]+/g, " ").trim();
}

export const runEdit: ToolHandler = async (args) => {
  try {
    const env = getRuntimeEnv();
    const backend = env.effectiveFileBackend;
    const rawPath = String(args.path ?? "");
    const oldText = String(args.old_text ?? "");
    const newText = String(args.new_text ?? "");
    const replaceAll = args.replace_all === true;

    const target = backend.resolveTarget(rawPath, env, "write");
    const fp = targetToLogicalPath(target);
    const kind = await readStateKind(target, fp, backend, env);
    const rawContent = await readTextFile(target, fp, backend, env);
    const { bom, content } = splitBom(rawContent);
    const originalEnding = detectLineEnding(content);
    const normalized = normalizeToLf(content);
    const normOld = normalizeToLf(oldText);
    const normNew = normalizeToLf(newText);

    const staleNote =
      kind === "stale"
        ? "\n这个文件在你上次读过之后**被改动过**（不是你改的）。old_text 仍然命中，" +
          "所以这次替换照做了；但你手里那份内容已经不是最新的——接着改之前先重读一遍。"
        : "";

    if (normOld === "") {
      return "Error: old_text must not be empty.";
    }
    if (normOld === normNew) {
      return (
        `No change: old_text 与 new_text 完全相同，${displayPath(fp, env)} 未改动` +
        "（它已经是你想要的样子了；如果你想改的是别处，换一个 old_text）。"
      );
    }

    const count = countOccurrences(normalized, normOld);
    if (count === 0) {
      const diagOld = normalizedForDiagnostic(normOld);
      if (diagOld && normalizedForDiagnostic(normalized).includes(diagOld)) {
        return (
          `Error: Text was only found after fuzzy normalization in ${rawPath}. ` +
          "Use read_file and provide the exact current text to avoid unintended edits."
        );
      }
      return `Error: Text not found in ${rawPath}. Use read_file and provide a larger exact snippet.`;
    }
    if (!replaceAll && count > 1) {
      const lines = lineNumbersForOffsets(normalized, normOld).join(", ");
      return (
        `Error: old_text matches ${count} locations in ${rawPath} (first lines: ${lines}). ` +
        "Provide more surrounding context to make it unique, or set replace_all=true."
      );
    }

    let updated: string;
    if (replaceAll) {
      updated = normalized.split(normOld).join(normNew);
    } else {
      const idx = normalized.indexOf(normOld);
      updated = normalized.slice(0, idx) + normNew + normalized.slice(idx + normOld.length);
    }

    const finalContent = bom + restoreLineEndings(updated, originalEnding);
    await backend.writeBytes(target, Buffer.from(finalContent, "utf8"), { mkdirp: true });
    await rememberRead(target, fp, backend, env);
    const label = replaceAll ? "replace_all" : "exact";
    const diffOut = generateSimpleDiff(normalized, updated);
    return (
      `Edited ${displayPath(fp, env)} (${label}, ${count} replacement${count !== 1 ? "s" : ""})` +
      staleNote +
      jsonSyntaxWarning(fp, updated, env) +
      (diffOut ? `\n${diffOut}` : "")
    );
  } catch (err) {
    return `Error: ${err instanceof Error ? err.message : String(err)}`;
  }
};

// ── apply_patch ──

export interface PatchHunk {
  changes: [string, string][];
  oldStart: number | null;
  anchor: string | null;
}

const UNIFIED_HEADER_RE = /^@@\s+-(\d+)(?:,\d+)?\s+\+(\d+)(?:,\d+)?\s+@@(?:\s*(.*))?$/;

function parsePatch(patchText: string): PatchHunk[] {
  const hunks: PatchHunk[] = [];
  let current: PatchHunk | null = null;
  for (const rawLine of normalizeToLf(patchText).split("\n")) {
    if (
      rawLine.startsWith("--- ") ||
      rawLine.startsWith("+++ ") ||
      rawLine.startsWith("diff --git ") ||
      rawLine.startsWith("index ") ||
      rawLine.startsWith("new file mode ") ||
      rawLine.startsWith("deleted file mode ")
    ) {
      continue;
    }
    if (rawLine.startsWith("@@")) {
      if (current) hunks.push(current);
      const m = UNIFIED_HEADER_RE.exec(rawLine);
      if (m) {
        current = { changes: [], oldStart: Number.parseInt(m[1]!, 10), anchor: null };
      } else {
        const anchor = rawLine.slice(2).trim();
        current = { changes: [], oldStart: null, anchor: anchor || null };
      }
      continue;
    }
    if (!current) continue;
    if (rawLine.startsWith("+") || rawLine.startsWith("-") || rawLine.startsWith(" ")) {
      current.changes.push([rawLine[0]!, rawLine.slice(1)]);
    }
  }
  if (current) hunks.push(current);
  return hunks.filter((h) => h.changes.length > 0);
}

function lineMatches(fileLine: string, patchLine: string): boolean {
  return fileLine === patchLine || fileLine.trimEnd() === patchLine.trimEnd();
}

function findSequence(
  lines: readonly string[],
  seq: readonly string[],
  start = 0,
): { pos: number | null; ambiguous: boolean } {
  if (seq.length === 0) return { pos: start, ambiguous: false };
  const positions: number[] = [];
  const maxStart = lines.length - seq.length;
  for (let idx = Math.max(0, start); idx <= maxStart; idx++) {
    let ok = true;
    for (let j = 0; j < seq.length; j++) {
      if (!lineMatches(lines[idx + j]!, seq[j]!)) {
        ok = false;
        break;
      }
    }
    if (ok) {
      positions.push(idx);
      if (positions.length > 1) return { pos: positions[0]!, ambiguous: true };
    }
  }
  return positions.length > 0 ? { pos: positions[0]!, ambiguous: false } : { pos: null, ambiguous: false };
}

function applyHunks(lines: string[], hunks: readonly PatchHunk[], rawPath: string): string[] | string {
  let cursor = 0;
  for (let i = 0; i < hunks.length; i++) {
    const hunk = hunks[i]!;
    const hunkNum = i + 1;
    const oldSeq = hunk.changes.filter(([op]) => op === " " || op === "-").map(([, text]) => text);

    let searchFrom = hunk.oldStart !== null ? Math.max(0, hunk.oldStart - 1) : cursor;
    if (hunk.anchor && oldSeq.length === 0) {
      const aRes = findSequence(lines, [hunk.anchor], cursor);
      if (aRes.pos === null) {
        return `Error: Could not locate anchor for hunk ${hunkNum} in ${rawPath}: ${JSON.stringify(hunk.anchor)}`;
      }
      if (aRes.ambiguous) {
        return `Error: Anchor for hunk ${hunkNum} is ambiguous in ${rawPath}: ${JSON.stringify(hunk.anchor)}`;
      }
      searchFrom = aRes.pos + 1;
    }

    let found = findSequence(lines, oldSeq, searchFrom);
    if (found.pos === null && hunk.oldStart !== null) {
      found = findSequence(lines, oldSeq, cursor);
    }
    if (found.pos === null) {
      return `Error: Could not locate original lines for hunk ${hunkNum} in ${rawPath}. First expected lines:\n${oldSeq.slice(0, 5).join("\n")}`;
    }
    if (found.ambiguous) {
      return `Error: Hunk ${hunkNum} matches multiple locations in ${rawPath}. Add more context lines.`;
    }

    const matched = lines.slice(found.pos, found.pos + oldSeq.length);
    const replacement: string[] = [];
    let fi = 0;
    for (const [op, text] of hunk.changes) {
      if (op === " ") {
        replacement.push(matched[fi++]!);
      } else if (op === "-") {
        fi += 1;
      } else if (op === "+") {
        replacement.push(text);
      }
    }
    lines.splice(found.pos, oldSeq.length, ...replacement);
    cursor = found.pos + replacement.length;
  }
  return lines;
}

export const APPLY_PATCH_DEFINITION: ToolDefinition = {
  name: "apply_patch",
  usageHint: "apply unified-diff hunks using @@ context lines and +/- line changes.",
  description:
    "Apply one or more unified-diff style hunks to an existing file. Each hunk includes context " +
    "lines beginning with a space, deleted lines beginning with '-', and added lines beginning with '+'. Ambiguous " +
    "or non-matching hunks are rejected.",
  inputSchema: {
    type: "object",
    properties: {
      path: { type: "string", description: "File to patch." },
      patch: {
        type: "string",
        description: "Unified diff hunks, e.g. @@ -1,2 +1,2 @@ followed by context/delete/add lines.",
      },
    },
    required: ["path", "patch"],
  },
  requiredParams: ["path", "patch"],
};

export const runApplyPatch: ToolHandler = async (args) => {
  try {
    const env = getRuntimeEnv();
    const backend = env.effectiveFileBackend;
    const rawPath = String(args.path ?? "");
    const patch = String(args.patch ?? "");
    const target = backend.resolveTarget(rawPath, env, "write");
    const fp = targetToLogicalPath(target);

    const rawContent = await readTextFile(target, fp, backend, env);
    const { bom, content } = splitBom(rawContent);
    const originalEnding = detectLineEnding(content);
    const normalized = normalizeToLf(content);
    const lines = normalized.split("\n");

    const hunks = parsePatch(patch);
    if (hunks.length === 0) {
      return (
        "Error: No valid hunks found. Use unified diff hunks like " +
        "'@@ -1,2 +1,2 @@' with space/context, -delete, and +add lines."
      );
    }

    const applied = applyHunks([...lines], hunks, rawPath);
    if (typeof applied === "string") return applied;
    const updated = applied.join("\n");
    if (updated === normalized) {
      return `No changes applied to ${displayPath(fp, env)}.`;
    }

    const finalContent = bom + restoreLineEndings(updated, originalEnding);
    await backend.writeBytes(target, Buffer.from(finalContent, "utf8"), { mkdirp: true });
    await rememberRead(target, fp, backend, env);
    const diffOut = generateSimpleDiff(normalized, updated);
    return (
      `Patched ${displayPath(fp, env)} (${hunks.length} hunk${hunks.length !== 1 ? "s" : ""})` +
      `${jsonSyntaxWarning(fp, updated, env)}\n${diffOut}`
    );
  } catch (err) {
    return `Error: ${err instanceof Error ? err.message : String(err)}`;
  }
};

// ── glob & grep helpers ──

type GlobToken =
  | { kind: "lit"; ch: string }
  | { kind: "any" }
  | { kind: "star" }
  | { kind: "globstar" }
  | { kind: "globstar_dir" };

const MAX_GLOB_PATTERN_CHARS = 512;
const MAX_GLOB_BRACE_BRANCHES = 16;
const MAX_GLOB_VARIANTS = 32;

function expandGlobBraces(pattern: string): string[] {
  let variants: string[] = [""];
  let i = 0;
  while (i < pattern.length) {
    const ch = pattern[i]!;
    if (ch === "{") {
      const close = pattern.indexOf("}", i + 1);
      if (close > i) {
        const inner = pattern.slice(i + 1, close);
        if (inner.includes("{")) {
          throw new Error("Nested brace expressions are not supported in glob pattern");
        }
        const branches = inner.split(",");
        if (branches.length > MAX_GLOB_BRACE_BRANCHES) {
          throw new Error(`Glob brace alternation has too many branches (max ${MAX_GLOB_BRACE_BRANCHES})`);
        }
        const nextVariants: string[] = [];
        const dedup = new Set<string>();
        for (const prefix of variants) {
          for (const branch of branches) {
            const candidate = prefix + branch;
            if (!dedup.has(candidate)) {
              dedup.add(candidate);
              nextVariants.push(candidate);
              if (nextVariants.length > MAX_GLOB_VARIANTS) {
                throw new Error(`Glob brace expansion exceeds max ${MAX_GLOB_VARIANTS} variants`);
              }
            }
          }
        }
        variants = nextVariants;
        i = close + 1;
        continue;
      }
    }
    for (let v = 0; v < variants.length; v++) {
      variants[v] = `${variants[v]!}${ch}`;
    }
    i += 1;
  }
  return variants;
}

function tokenizeGlobVariant(raw: string): GlobToken[] {
  const collapsed = raw
    .replace(/\*{3,}/g, "**")
    .replace(/(?:^|\/)\*\*(?:\/\*\*)+(?=\/|$)/g, (m) => (m.startsWith("/") ? "/**" : "**"));
  const tokens: GlobToken[] = [];
  let i = 0;
  while (i < collapsed.length) {
    const ch = collapsed[i]!;
    if (ch === "*") {
      if (collapsed[i + 1] === "*") {
        if (collapsed[i + 2] === "/") {
          tokens.push({ kind: "globstar_dir" });
          i += 3;
        } else {
          tokens.push({ kind: "globstar" });
          i += 2;
        }
      } else {
        tokens.push({ kind: "star" });
        i += 1;
      }
    } else if (ch === "?") {
      tokens.push({ kind: "any" });
      i += 1;
    } else {
      tokens.push({ kind: "lit", ch });
      i += 1;
    }
  }
  return tokens;
}

/**
 * Thompson NFA simulation for glob matching: strictly O(|tokens| * |target|) worst-case time,
 * O(|tokens|) space, and immune to catastrophic backtracking (ReDoS) regardless of star/brace count.
 */
function matchGlobTokens(tokens: readonly GlobToken[], target: string): boolean {
  const n = tokens.length;
  let cur = new Uint8Array(n + 1);
  let next = new Uint8Array(n + 1);

  const addEpsilon = (states: Uint8Array, idx: number): void => {
    let s = idx;
    while (s <= n && !states[s]) {
      states[s] = 1;
      if (s === n) break;
      const tok = tokens[s]!;
      if (tok.kind === "star" || tok.kind === "globstar" || tok.kind === "globstar_dir") {
        s += 1;
      } else {
        break;
      }
    }
  };

  addEpsilon(cur, 0);

  for (let ci = 0; ci < target.length; ci++) {
    const ch = target[ci]!;
    next.fill(0);
    let anyActive = false;
    for (let s = 0; s < n; s++) {
      if (!cur[s]) continue;
      const tok = tokens[s]!;
      if (tok.kind === "lit") {
        if (tok.ch === ch) {
          addEpsilon(next, s + 1);
          anyActive = true;
        }
      } else if (tok.kind === "any") {
        if (ch !== "/") {
          addEpsilon(next, s + 1);
          anyActive = true;
        }
      } else if (tok.kind === "star") {
        if (ch !== "/") {
          addEpsilon(next, s);
          anyActive = true;
        }
      } else if (tok.kind === "globstar") {
        addEpsilon(next, s);
        anyActive = true;
      } else if (tok.kind === "globstar_dir") {
        // Stay at state `s` while consuming path characters; only exit to `s + 1` upon consuming '/'.
        next[s] = 1;
        if (ch === "/") {
          addEpsilon(next, s + 1);
        }
        anyActive = true;
      }
    }
    if (!anyActive) return false;
    const tmp = cur;
    cur = next;
    next = tmp;
  }

  return cur[n] === 1;
}

function compileGlobMatcher(rawGlob: string): (target: string) => boolean {
  if (rawGlob.length > MAX_GLOB_PATTERN_CHARS) {
    throw new Error(`Glob pattern is too long (max ${MAX_GLOB_PATTERN_CHARS} chars)`);
  }
  const variants = expandGlobBraces(rawGlob);
  const compiled = variants.map(tokenizeGlobVariant);
  return (target: string) => compiled.some((toks) => matchGlobTokens(toks, target));
}

/**
 * Guard the pure-TS fallback RegExp against catastrophic backtracking (ReDoS).
 * Rejects nested quantifiers, quantified alternations (`(a|aa)+`), backreferences (`\1`),
 * lookarounds (`(?=...)`), large bounded repetitions, and excessive unbounded quantifiers.
 */
function assertSafeFallbackRegex(pattern: string): void {
  if (pattern.length > MAX_FALLBACK_REGEX_LEN) {
    throw new Error(`Fallback regex too long (max ${MAX_FALLBACK_REGEX_LEN} chars)`);
  }
  const groupHasRisk: boolean[] = [];
  const groupHasAlt: boolean[] = [];
  let inClass = false;
  let unboundedQuantifiers = 0;
  let optionalQuantifiers = 0;
  let altGroupCount = 0;
  let prevWasQuantifier = false;

  for (let i = 0; i < pattern.length; i++) {
    const ch = pattern[i]!;
    if (ch === "\\") {
      const next = pattern[i + 1] ?? "";
      if (!inClass && ((next >= "1" && next <= "9") || next === "k")) {
        throw new Error(
          "Regex backreferences are not permitted in fallback search; simplify or set literal=true",
        );
      }
      prevWasQuantifier = false;
      i += 1;
      continue;
    }
    if (ch === "[" && !inClass) {
      inClass = true;
      prevWasQuantifier = false;
      continue;
    }
    if (ch === "]" && inClass) {
      inClass = false;
      prevWasQuantifier = false;
      continue;
    }
    if (inClass) continue;

    if (ch === "(") {
      let groupPrefixSkip = 0;
      if (pattern[i + 1] === "?") {
        const afterQ = pattern[i + 2] ?? "";
        const afterQ2 = pattern[i + 3] ?? "";
        if (afterQ === "=" || afterQ === "!" || (afterQ === "<" && (afterQ2 === "=" || afterQ2 === "!"))) {
          throw new Error(
            "Regex lookarounds are not permitted in fallback search; simplify or set literal=true",
          );
        }
        // Skip the '?' in non-capturing `(?:...)` or named `(?<name>...)` group headers.
        groupPrefixSkip = 1;
      }
      groupHasRisk.push(false);
      groupHasAlt.push(false);
      prevWasQuantifier = false;
      i += groupPrefixSkip;
      continue;
    }
    if (ch === "|") {
      if (groupHasRisk.length > 0) {
        groupHasRisk[groupHasRisk.length - 1] = true;
        groupHasAlt[groupHasAlt.length - 1] = true;
      }
      prevWasQuantifier = false;
      continue;
    }
    if (ch === ")") {
      const hadInnerRisk = groupHasRisk.pop() ?? false;
      const hadInnerAlt = groupHasAlt.pop() ?? false;
      if (hadInnerAlt) {
        altGroupCount += 1;
        if (altGroupCount > 4) {
          throw new Error(
            "Regex has too many alternation groups for safe fallback search (max 4); simplify or set literal=true",
          );
        }
      }
      const next = pattern[i + 1] ?? "";
      const quantified = next === "+" || next === "*" || next === "{";
      if (hadInnerRisk && quantified) {
        throw new Error(
          "Regex contains nested quantifiers or quantified alternation and was rejected for safety; simplify or set literal=true",
        );
      }
      if ((hadInnerRisk || quantified || next === "?") && groupHasRisk.length > 0) {
        groupHasRisk[groupHasRisk.length - 1] = true;
      }
      prevWasQuantifier = false;
      continue;
    }
    if (ch === "?") {
      if (!prevWasQuantifier) {
        optionalQuantifiers += 1;
        if (optionalQuantifiers > 6) {
          throw new Error(
            "Regex has too many optional quantifiers for safe fallback search (max 6); simplify or set literal=true",
          );
        }
        if (groupHasRisk.length > 0) {
          groupHasRisk[groupHasRisk.length - 1] = true;
        }
      }
      prevWasQuantifier = false;
      continue;
    }
    if (ch === "+" || ch === "*") {
      unboundedQuantifiers += 1;
      if (unboundedQuantifiers > 3) {
        throw new Error(
          "Regex has too many unbounded quantifiers for safe fallback search (max 3); simplify or set literal=true",
        );
      }
      if (groupHasRisk.length > 0) {
        groupHasRisk[groupHasRisk.length - 1] = true;
      }
      prevWasQuantifier = true;
      continue;
    }
    if (ch === "{") {
      const close = pattern.indexOf("}", i + 1);
      if (close > i) {
        const spec = pattern.slice(i + 1, close);
        const m = /^(\d+)(?:,(\d*))?$/.exec(spec);
        if (m) {
          const minRep = Number.parseInt(m[1]!, 10);
          const hasComma = m[2] !== undefined;
          const maxRep = hasComma && m[2] !== "" ? Number.parseInt(m[2]!, 10) : null;
          if (minRep > 100 || (maxRep !== null && maxRep > 100)) {
            throw new Error(
              "Regex repetition count is too large for safe fallback search (max 100); simplify or set literal=true",
            );
          }
          if (hasComma && maxRep === null) {
            unboundedQuantifiers += 1;
            if (unboundedQuantifiers > 3) {
              throw new Error(
                "Regex has too many unbounded quantifiers for safe fallback search (max 3); simplify or set literal=true",
              );
            }
          } else if (hasComma && maxRep !== minRep) {
            optionalQuantifiers += 1;
            if (optionalQuantifiers > 6) {
              throw new Error(
                "Regex has too many variable repetitions for safe fallback search (max 6); simplify or set literal=true",
              );
            }
          }
          if (groupHasRisk.length > 0) {
            groupHasRisk[groupHasRisk.length - 1] = true;
          }
          prevWasQuantifier = true;
          i = close;
          continue;
        }
      }
    }
    prevWasQuantifier = false;
  }
}

function patternMentionsHidden(pattern: string): boolean {
  return pattern.split("/").some((seg) => seg.startsWith(".") && seg !== "." && seg !== "..");
}

function isHiddenRelative(relPosix: string): boolean {
  return relPosix.split("/").some((seg) => seg.startsWith(".") && seg !== "." && seg !== "..");
}

function isWithinRoot(target: string, root: string): boolean {
  const rel = path.relative(root, target);
  return rel === "" || (rel !== ".." && !rel.startsWith(`..${path.sep}`) && !path.isAbsolute(rel));
}

// ── glob ──

export const GLOB_DEFINITION: ToolDefinition = {
  name: "glob",
  usageHint: "find files or directories by glob pattern (e.g. '*.py', '**/*.ts').",
  description:
    "Find files or directories by glob pattern, sorted by modification time newest first. " +
    "A bare name like '*.py' searches recursively as '**/*.py'. Common bulky directories such " +
    "as .git, node_modules, build, and dist are skipped. Hidden paths are skipped unless include_hidden=true or the " +
    "pattern explicitly mentions a hidden segment.",
  inputSchema: {
    type: "object",
    properties: {
      pattern: { type: "string", description: "Glob pattern. Bare filenames are searched recursively." },
      path: { type: "string", description: "Directory to search. Defaults to workspace root." },
      max_results: { type: "integer", description: "Maximum paths to return. Defaults to 100, max 500." },
      include_hidden: {
        type: "boolean",
        description: "Include hidden files and directories. Defaults to false.",
      },
    },
    required: ["pattern"],
  },
  requiredParams: ["pattern"],
  asyncCapable: true,
};

export const runGlob: ToolHandler = async (args) => {
  try {
    const env = getRuntimeEnv();
    const backend = env.effectiveFileBackend;
    const rawPattern = String(args.pattern ?? "").trim();
    if (!rawPattern) return "Error: pattern is required";
    const rawBase = typeof args.path === "string" && args.path.trim() ? args.path : ".";
    const baseTarget = backend.resolveTarget(rawBase, env, "read");
    const base = targetToLogicalPath(baseTarget);
    const baseStat = await backend.stat(baseTarget);
    if (!baseStat || !baseStat.isDirectory) {
      return `Error: ${rawBase} is not a directory`;
    }
    const maxResults = clampInt(args.max_results, 100, 1, GLOB_MAX_RESULTS);
    const includeHidden = args.include_hidden === true;
    const searchPattern =
      rawPattern.startsWith("**/") || rawPattern.includes("/") ? rawPattern : `**/${rawPattern}`;
    const allowHidden = includeHidden || patternMentionsHidden(searchPattern);

    if (typeof backend.glob === "function") {
      const remoteMatches = await backend.glob(baseTarget, { pattern: searchPattern, limit: maxResults + 1 });
      const filtered = remoteMatches.filter((rel) => allowHidden || !isHiddenRelative(rel));
      if (filtered.length === 0) {
        return `No files matching '${searchPattern}' in ${displayPath(base, env)}`;
      }
      const limited = filtered.slice(0, maxResults);
      const lines = [
        `[searched in: ${displayPath(base, env)}]`,
        ...limited.map((rel) => {
          const joined = rel ? targetToLogicalPath(childTarget(baseTarget, rel)) : base;
          return displayPath(joined, env);
        }),
      ];
      if (filtered.length > maxResults) {
        lines.push(`... and ${filtered.length - maxResults} more`);
      }
      return lines.join("\n");
    }

    const matchers = [compileGlobMatcher(searchPattern)];
    if (searchPattern.startsWith("**/")) {
      matchers.push(compileGlobMatcher(searchPattern.slice(3)));
    }
    const patternSegments = new Set(searchPattern.split("/"));
    const matches: { abs: string; mtimeMs: number }[] = [];
    const localMode = isLocalFileBackend(backend);
    const visitedRealDirs = new Set<string>();
    let visitedEntries = 0;
    let scanCapped = false;
    if (localMode) {
      try {
        visitedRealDirs.add(fs.realpathSync(base));
      } catch {
        visitedRealDirs.add(base);
      }
    }
    const walk = async (curTarget: ResolvedFileTarget, relDir: string): Promise<void> => {
      if (scanCapped) return;
      let entries: Awaited<ReturnType<typeof backend.readdir>>;
      try {
        entries = await backend.readdir(curTarget);
      } catch {
        return;
      }
      for (const entry of entries) {
        if (++visitedEntries > MAX_GLOB_ENTRIES) {
          scanCapped = true;
          return;
        }
        const entryTarget = childTarget(curTarget, entry.name);
        const full = targetToLogicalPath(entryTarget);
        const rel = relDir ? `${relDir}/${entry.name}` : entry.name;
        let isDir = entry.isDirectory;
        let realTarget: string | null = null;
        if (entry.isSymbolicLink) {
          if (!localMode) continue;
          try {
            realTarget = fs.realpathSync(full);
            if (!isWithinRoot(realTarget, base)) continue;
            isDir = fs.statSync(realTarget).isDirectory();
          } catch {
            continue;
          }
        }
        if (isDir) {
          if (COMMON_SKIP_DIRS.has(entry.name) && !patternSegments.has(entry.name)) continue;
          if (!allowHidden && entry.name.startsWith(".")) continue;
        } else if (!allowHidden && isHiddenRelative(rel)) {
          continue;
        }
        if (matchers.some((fn) => fn(rel))) {
          let mtimeMs = 0;
          try {
            const st = await backend.stat(entryTarget);
            mtimeMs = st?.mtimeMs ?? 0;
          } catch {
            // ignore
          }
          matches.push({ abs: full, mtimeMs });
        }
        if (isDir) {
          if (localMode) {
            const dirKey = realTarget ?? full;
            if (visitedRealDirs.has(dirKey)) continue;
            visitedRealDirs.add(dirKey);
          }
          await walk(entryTarget, rel);
        }
      }
    };
    await walk(baseTarget, "");

    matches.sort((a, b) => b.mtimeMs - a.mtimeMs);
    if (matches.length === 0) {
      return scanCapped
        ? `No files matching '${searchPattern}' in ${displayPath(base, env)} (scan capped at ${MAX_GLOB_ENTRIES} entries)`
        : `No files matching '${searchPattern}' in ${displayPath(base, env)}`;
    }
    const limited = matches.slice(0, maxResults);
    const lines = [
      `[searched in: ${displayPath(base, env)}]`,
      ...limited.map((m) => displayPath(m.abs, env)),
    ];
    if (matches.length > maxResults) {
      lines.push(`... and ${matches.length - maxResults} more`);
    }
    if (scanCapped) {
      lines.push(`... scan capped at ${MAX_GLOB_ENTRIES} directory entries`);
    }
    return lines.join("\n");
  } catch (err) {
    return `Error: ${err instanceof Error ? err.message : String(err)}`;
  }
};

// ── grep ──

export const GREP_DEFINITION: ToolDefinition = {
  name: "grep",
  usageHint: "search UTF-8 file contents by regex or literal string, with optional include glob filter.",
  description:
    "Search UTF-8 text file contents by regex, returning file:line:content matches with workspace scoping, " +
    "result caps, and binary/bulky directory filtering. " +
    "Use include for a glob filter such as '*.py' or 'src/**/*.ts', or set literal=true for plain-text matching.",
  inputSchema: {
    type: "object",
    properties: {
      pattern: { type: "string", description: "Regex pattern unless literal=true." },
      path: { type: "string", description: "File or directory to search. Defaults to workspace root." },
      include: { type: "string", description: "Optional glob filter, e.g. '*.py' or 'src/**/*.ts'." },
      max_results: { type: "integer", description: "Maximum matches to return. Defaults to 50, max 500." },
      literal: {
        type: "boolean",
        description: "Treat pattern as plain text instead of regex. Defaults to false.",
      },
      case_sensitive: { type: "boolean", description: "Case-sensitive search. Defaults to true." },
      include_hidden: {
        type: "boolean",
        description: "Include hidden files and directories. Defaults to false.",
      },
    },
    required: ["pattern"],
  },
  requiredParams: ["pattern"],
  asyncCapable: true,
};

function grepWithTs(
  pattern: string,
  base: string,
  scopeRoot: string,
  options: {
    include: string | null;
    maxResults: number;
    literal: boolean;
    caseSensitive: boolean;
    includeHidden: boolean;
    signal?: AbortSignal;
  },
): string {
  const flags = options.caseSensitive ? "" : "i";
  if (!options.literal) {
    assertSafeFallbackRegex(pattern);
  }
  const escaped = options.literal ? pattern.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") : pattern;
  const compiled = new RegExp(escaped, flags);
  const includeMatcher = options.include
    ? compileGlobMatcher(options.include.includes("/") ? options.include : `**/${options.include}`)
    : null;
  const includeBareMatcher =
    options.include && !options.include.includes("/") ? compileGlobMatcher(options.include) : null;

  const files: string[] = [];
  if (fs.statSync(base).isFile()) {
    files.push(base);
  } else {
    const visitedRealDirs = new Set<string>();
    try {
      visitedRealDirs.add(fs.realpathSync(base));
    } catch {
      visitedRealDirs.add(base);
    }
    const walk = (dir: string): void => {
      if (files.length >= MAX_GREP_FILES || options.signal?.aborted) return;
      let entries: fs.Dirent[];
      try {
        entries = fs.readdirSync(dir, { withFileTypes: true });
      } catch {
        return;
      }
      for (const entry of entries) {
        if (files.length >= MAX_GREP_FILES || options.signal?.aborted) return;
        const full = path.join(dir, entry.name);
        let isDir = entry.isDirectory();
        let isFile = entry.isFile();
        let realTarget: string | null = null;
        if (entry.isSymbolicLink()) {
          try {
            realTarget = fs.realpathSync(full);
            if (!isWithinRoot(realTarget, scopeRoot)) continue;
            const st = fs.statSync(realTarget);
            isDir = st.isDirectory();
            isFile = st.isFile();
          } catch {
            continue;
          }
        }
        if (isDir) {
          if (COMMON_SKIP_DIRS.has(entry.name)) continue;
          if (!options.includeHidden && entry.name.startsWith(".")) continue;
          const dirKey = realTarget ?? full;
          if (visitedRealDirs.has(dirKey)) continue;
          visitedRealDirs.add(dirKey);
          walk(full);
        } else if (isFile) {
          if (!options.includeHidden && entry.name.startsWith(".")) continue;
          const rel = path.relative(base, full).split(path.sep).join("/");
          if (includeMatcher && !includeMatcher(rel) && !includeBareMatcher?.(entry.name)) {
            continue;
          }
          files.push(full);
        }
      }
    };
    walk(base);
  }

  const hits: string[] = [];
  let truncated = false;
  for (const fp of files) {
    if (options.signal?.aborted) break;
    let realFp: string;
    try {
      realFp = fs.realpathSync(fp);
      if (!isWithinRoot(realFp, scopeRoot)) continue;
      const openFlags = fs.constants.O_RDONLY | (fs.constants.O_NONBLOCK ?? 0);
      const fd = fs.openSync(realFp, openFlags);
      let buf: Buffer;
      try {
        const st = fs.fstatSync(fd);
        if (!st.isFile() || st.size > TEXT_FILE_MAX_BYTES) continue;
        const chunks: Buffer[] = [];
        let total = 0;
        const scratch = Buffer.allocUnsafe(Math.min(64 * 1024, Math.max(4096, st.size)));
        let oversized = false;
        while (true) {
          const n = fs.readSync(fd, scratch, 0, scratch.length, null);
          if (n <= 0) break;
          total += n;
          if (total > TEXT_FILE_MAX_BYTES) {
            oversized = true;
            break;
          }
          chunks.push(Buffer.from(scratch.subarray(0, n)));
        }
        if (oversized) continue;
        buf = total === 0 ? Buffer.alloc(0) : Buffer.concat(chunks, total);
      } finally {
        try {
          fs.closeSync(fd);
        } catch {
          // ignore
        }
      }
      if (looksBinary(buf)) continue;
      const text = buf.toString("utf8");
      const lines = text.split(/\r?\n/);
      const disp = displayPath(realFp);
      for (let i = 0; i < lines.length; i++) {
        if (compiled.test(lines[i]!)) {
          hits.push(`${disp}:${i + 1}:${lines[i]}`);
          if (hits.length >= options.maxResults) {
            truncated = true;
            break;
          }
        }
      }
    } catch {
      continue;
    }
    if (truncated) break;
  }

  if (hits.length === 0) return "";
  if (truncated) hits.push(`... results truncated at ${options.maxResults}`);
  return truncateChars(hits.join("\n"));
}

async function grepWithBackend(
  pattern: string,
  baseTarget: ResolvedFileTarget,
  backend: FileBackend,
  env: RuntimeEnv,
  options: {
    include: string | null;
    maxResults: number;
    literal: boolean;
    caseSensitive: boolean;
    includeHidden: boolean;
    signal?: AbortSignal;
  },
): Promise<string> {
  const flags = options.caseSensitive ? "" : "i";
  if (!options.literal) {
    assertSafeFallbackRegex(pattern);
  }
  const escaped = options.literal ? pattern.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") : pattern;
  const compiled = new RegExp(escaped, flags);
  const includeMatcher = options.include
    ? compileGlobMatcher(options.include.includes("/") ? options.include : `**/${options.include}`)
    : null;
  const includeBareMatcher =
    options.include && !options.include.includes("/") ? compileGlobMatcher(options.include) : null;

  const files: ResolvedFileTarget[] = [];
  const baseStat = await backend.stat(baseTarget);
  if (!baseStat) return "";
  if (baseStat.isFile) {
    files.push(baseTarget);
  } else if (baseStat.isDirectory) {
    const walk = async (curTarget: ResolvedFileTarget, relDir: string): Promise<void> => {
      if (files.length >= MAX_GREP_FILES || options.signal?.aborted) return;
      let entries: Awaited<ReturnType<typeof backend.readdir>>;
      try {
        entries = await backend.readdir(curTarget);
      } catch {
        return;
      }
      for (const entry of entries) {
        if (files.length >= MAX_GREP_FILES || options.signal?.aborted) return;
        if (entry.isSymbolicLink) continue;
        const entryTarget = childTarget(curTarget, entry.name);
        const rel = relDir ? `${relDir}/${entry.name}` : entry.name;
        if (entry.isDirectory) {
          if (COMMON_SKIP_DIRS.has(entry.name)) continue;
          if (!options.includeHidden && entry.name.startsWith(".")) continue;
          await walk(entryTarget, rel);
        } else if (entry.isFile) {
          if (!options.includeHidden && entry.name.startsWith(".")) continue;
          if (includeMatcher && !includeMatcher(rel) && !includeBareMatcher?.(entry.name)) {
            continue;
          }
          files.push(entryTarget);
        }
      }
    };
    await walk(baseTarget, "");
  }

  const hits: string[] = [];
  let truncated = false;
  for (const ft of files) {
    if (options.signal?.aborted) break;
    try {
      const st = await backend.stat(ft);
      if (!st || !st.isFile || st.size > TEXT_FILE_MAX_BYTES) continue;
      const raw = await backend.readBytes(ft, { maxBytes: TEXT_FILE_MAX_BYTES + 1 });
      if (raw.length > TEXT_FILE_MAX_BYTES) continue;
      const buf = Buffer.from(raw);
      if (looksBinary(buf)) continue;
      const lines = buf.toString("utf8").split(/\r?\n/);
      const disp = displayPath(targetToLogicalPath(ft), env);
      for (let i = 0; i < lines.length; i++) {
        if (compiled.test(lines[i]!)) {
          hits.push(`${disp}:${i + 1}:${lines[i]}`);
          if (hits.length >= options.maxResults) {
            truncated = true;
            break;
          }
        }
      }
    } catch {
      continue;
    }
    if (truncated) break;
  }

  if (hits.length === 0) return "";
  if (truncated) hits.push(`... results truncated at ${options.maxResults}`);
  return truncateChars(hits.join("\n"));
}

export const runGrep: ToolHandler = async (args) => {
  try {
    const env = getRuntimeEnv();
    const backend = env.effectiveFileBackend;
    const pattern = String(args.pattern ?? "");
    if (!pattern) return "Error: pattern is required";
    const rawBase = typeof args.path === "string" && args.path.trim() ? args.path : ".";
    const baseTarget = backend.resolveTarget(rawBase, env, "read");
    const base = targetToLogicalPath(baseTarget);
    const baseStat = await backend.stat(baseTarget);
    if (!baseStat) {
      return `Error: path does not exist: ${rawBase}`;
    }

    const maxResults = clampInt(args.max_results, 50, 1, SEARCH_MAX_RESULTS);
    const literal = args.literal === true;
    const caseSensitive = args.case_sensitive !== false;
    const includeHidden = args.include_hidden === true;
    const include = typeof args.include === "string" && args.include.trim() ? args.include.trim() : null;
    const signal = getToolRuntimeContext().signal;

    // Validate regex upfront even when using pushdown or rg
    if (!literal) {
      try {
        new RegExp(pattern, caseSensitive ? "" : "i");
      } catch (reErr) {
        return `Error: Invalid regex: ${reErr instanceof Error ? reErr.message : String(reErr)}`;
      }
    }

    if (typeof backend.grep === "function") {
      const effectivePattern = literal ? pattern.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") : pattern;
      const remoteHitsRaw = await backend.grep(baseTarget, {
        pattern: effectivePattern,
        glob: include ?? undefined,
        caseInsensitive: !caseSensitive,
        includeHidden,
        maxMatches: maxResults + 1,
      });
      const remoteHits = includeHidden
        ? remoteHitsRaw
        : remoteHitsRaw.filter(
            (h) => !h.path.split("/").some((seg) => seg.startsWith(".") && seg !== "." && seg !== ".."),
          );
      const limited = remoteHits.slice(0, maxResults);
      if (limited.length === 0) return `No matches for '${pattern}' in ${displayPath(base, env)}`;
      const outLines = limited.map((h) => {
        const joined = h.path ? targetToLogicalPath(childTarget(baseTarget, h.path)) : base;
        return `${displayPath(joined, env)}:${h.line}:${h.text}`;
      });
      if (remoteHits.length > maxResults) {
        outLines.push(`... results truncated at ${maxResults}`);
      }
      return truncateChars(outLines.join("\n"));
    }

    if (!isLocalFileBackend(backend)) {
      const output = await grepWithBackend(pattern, baseTarget, backend, env, {
        include,
        maxResults,
        literal,
        caseSensitive,
        includeHidden,
        signal,
      });
      return output || `No matches for '${pattern}' in ${displayPath(base, env)}`;
    }

    const ws = canonicalizePath(env.requireWorkspaceDir());
    // Compute scopeRoot from the LEXICAL target path (without following target symlinks into
    // another authorized root such as readOnlyRoots or homeRwAllowlist).
    let lexicalTarget: string;
    const trimmedRaw = rawBase.trim();
    if (trimmedRaw.startsWith("@workspace/")) {
      lexicalTarget = path.resolve(ws, trimmedRaw.slice("@workspace/".length));
    } else if (trimmedRaw === "@workspace") {
      lexicalTarget = ws;
    } else if (trimmedRaw.startsWith("@home/")) {
      lexicalTarget = path.resolve(canonicalizePath(env.requireHomeDir()), trimmedRaw.slice("@home/".length));
    } else if (trimmedRaw === "@home") {
      lexicalTarget = canonicalizePath(env.requireHomeDir());
    } else {
      lexicalTarget = path.isAbsolute(trimmedRaw) ? path.resolve(trimmedRaw) : path.resolve(ws, trimmedRaw);
    }
    const candidates = [...env.readOnlyRoots, ws, ...(env.homeDir ? env.homeRwAllowlist : [])];
    const matchingRoots = candidates.filter((r) => isWithinRoot(lexicalTarget, r));
    if (matchingRoots.length === 0) {
      return `No matches for '${pattern}' in ${rawBase}`;
    }
    const scopeRoot = matchingRoots.sort((a, b) => b.length - a.length)[0]!;
    if (!isWithinRoot(base, scopeRoot)) {
      return `No matches for '${pattern}' in ${rawBase}`;
    }

    // Try fast non-blocking ripgrep when searching within workspace; fall back to pure-TS walker only if rg is absent
    if (isWithinRoot(base, ws)) {
      const rgArgs = [
        "--no-heading",
        "--line-number",
        "--with-filename",
        "--color=never",
        "--max-filesize",
        "5M",
        "--max-count",
        String(maxResults + 1),
      ];
      if (includeHidden) rgArgs.push("--hidden");
      if (literal) rgArgs.push("--fixed-strings");
      if (!caseSensitive) rgArgs.push("--ignore-case");
      if (include) rgArgs.push("--glob", include);
      for (const skip of [...COMMON_SKIP_DIRS].sort()) {
        rgArgs.push("--glob", `!**/${skip}/**`);
      }
      if (!includeHidden) {
        rgArgs.push("--glob", "!.*", "--glob", "!**/.*");
      }
      const relTarget = path.relative(ws, base) || ".";
      rgArgs.push("--", pattern, relTarget);
      try {
        const { stdout } = await execFileAsync("rg", rgArgs, {
          cwd: ws,
          encoding: "utf8",
          timeout: 30_000,
          maxBuffer: 8 * 1024 * 1024,
          signal,
        });
        const allLines = stdout.split(/\r?\n/).filter(Boolean);
        const limited = allLines.slice(0, maxResults);
        if (limited.length === 0) return `No matches for '${pattern}' in ${displayPath(base, env)}`;
        if (allLines.length > maxResults) {
          limited.push(`... results truncated at ${maxResults}`);
        }
        return truncateChars(limited.join("\n"));
      } catch (err) {
        const e = err as {
          status?: number;
          code?: string | number;
          stderr?: string;
          killed?: boolean;
          message?: string;
        };
        if (signal?.aborted) {
          return "Error: Search aborted.";
        }
        if (e.status === 1 || e.code === 1) {
          return `No matches for '${pattern}' in ${displayPath(base, env)}`;
        }
        if (e.status === 2 || e.code === 2) {
          const detail = (e.stderr || e.message || "invalid regex or search error").trim();
          return `Error: Search failed: ${detail}`;
        }
        if (e.killed) {
          return "Error: Search timed out.";
        }
        if (e.code !== "ENOENT") {
          const detail = (e.stderr || e.message || "search failed").trim();
          return `Error: Search failed: ${detail}`;
        }
      }
    }

    const output = grepWithTs(pattern, base, scopeRoot, {
      include,
      maxResults,
      literal,
      caseSensitive,
      includeHidden,
      signal,
    });
    return output || `No matches for '${pattern}' in ${displayPath(base, env)}`;
  } catch (err) {
    return `Error: ${err instanceof Error ? err.message : String(err)}`;
  }
};
