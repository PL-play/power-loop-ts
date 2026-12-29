import { createHash } from "node:crypto";
import { canonicalJson, compareCodePoints } from "../canonical/json.js";
import type { LLMMessage, LLMToolCall } from "../llm/types.js";
import { type ProjectMessageRow, parseFoldStats, updateFoldStats } from "../store/projection_fold.js";
import type { PendingProjection } from "../store/runtime_input_store.js";
import { CHARS_PER_TOKEN, estimateTokens } from "./budget.js";
import type { ToolRegistry } from "./tools.js";

export interface SendMessageRecord {
  seq: number;
  role: string;
  content: unknown;
  toolCalls?: Record<string, unknown>[] | null;
  toolCallId?: string | null;
  meta?: Record<string, unknown> | null;
}

export interface ProjectedRow {
  kind: "user" | "project";
  content: Record<string, unknown>;
  renderedText: string | null;
}

export interface ProjectedSend {
  rows: ProjectedRow[];
  sourceSeqLo: number | null;
  sourceSeqHi: number | null;
}

export interface ProjectionRenderConfig {
  userTag: string;
  projectTag: string;
  toolsHeader: string;
  toolSep: string;
  toolArgSep: string;
  includeTools: boolean;
  includeFinalText: boolean;
  emptyProject: string;
  foldNote: string;
  toolOnlyTail: string;
}

export interface ProjectionFoldPolicy {
  readonly fingerprint: string;
  readonly tag: string;
  readonly hotWindow: number;
  readonly deduplicate: boolean;
}

export const DEFAULT_RENDER_CONFIG: ProjectionRenderConfig = {
  userTag: "[#{n}] ",
  projectTag: "#{n} ",
  toolsHeader: "[tools] ",
  toolSep: "; ",
  toolArgSep: ", ",
  includeTools: true,
  includeFinalText: true,
  emptyProject: "(no output)",
  foldNote: "[older sends {range} folded — recall_send(send_index=N) to expand]",
  toolOnlyTail: "(turn completed)",
};

const DATA_URL_RE = /data:[\w.+-]+\/[\w.+-]+;base64,[A-Za-z0-9+/=\s]{32,}/g;
const LONE_SURROGATE_RE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/g;
const TOOL_NAME_SANITIZE_RE = /[^A-Za-z0-9_-]/gu;
const LEGACY_FAKE_ARG_KEYS = new Set(["_distilled", "_grouped"]);
const TOOL_META_KEYS = new Set([
  "name",
  "call_id",
  "args",
  "args_condensed",
  "arg_summary",
  "seq",
  "call_seq",
  "k",
  "truncated",
  "group_id",
  "n",
  "seqs",
]);
const LEGACY_OMITTED_SUFFIX_RE = /…\[omitted \d+ chars\]$/;
const LEGACY_OMITTED_CONTAINER_RE = /^<omitted (?:array|object), \d+ chars>$/;
const ASCII_WS_RE = /[ \t\r\n\f\v]+/g;
const ASCII_EDGE_WS_RE = /^[ \t\r\n\f\v]+|[ \t\r\n\f\v]+$/g;
const NO_RESULT = Symbol("NO_RESULT");

/** Replace unpaired UTF-16 surrogates with U+FFFD so strict canonicalJson never throws. */
export function sanitizeLoneSurrogates(s: string): string {
  return s.replace(LONE_SURROGATE_RE, "\uFFFD");
}

/** Unicode code-point count (matches Python `len(s)`). */
export function cpLen(s: string): number {
  return Array.from(s).length;
}

/** Code-point-safe prefix slice (never splits UTF-16 surrogate pairs). */
export function cpSlice(s: string, maxCodePoints: number): string {
  if (maxCodePoints <= 0) return "";
  return Array.from(s).slice(0, maxCodePoints).join("");
}

/** Recursively sanitize lone surrogates and non-finite floats before canonical JSON serialization. */
export function sanitizeJsonValue(value: unknown): unknown {
  if (value === null || value === undefined) return null;
  if (typeof value === "boolean") return value;
  if (typeof value === "number") return Number.isFinite(value) ? value : null;
  if (typeof value === "string") return sanitizeLoneSurrogates(value);
  if (Array.isArray(value)) return value.map(sanitizeJsonValue);
  if (typeof value === "object") {
    const out: Record<string, unknown> = Object.create(null);
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      if (v === undefined) continue;
      out[sanitizeLoneSurrogates(k)] = sanitizeJsonValue(v);
    }
    return out;
  }
  return sanitizeLoneSurrogates(String(value));
}

export function canonicalCompactJson(value: unknown): string {
  return canonicalJson(sanitizeJsonValue(value));
}

export function sanitizeToolName(raw: unknown): string | null {
  if (typeof raw !== "string") return null;
  const trimmed = raw.trim();
  if (!trimmed) return null;
  const cleaned = trimmed.replace(TOOL_NAME_SANITIZE_RE, "_").slice(0, 64);
  if (!cleaned || /^_+$/.test(cleaned)) return "tool";
  return cleaned;
}

function truncateCp(val: unknown, maxChars: number): string {
  const s = val == null ? "" : sanitizeLoneSurrogates(String(val));
  if (maxChars <= 0 || cpLen(s) <= maxChars) return s;
  return `${cpSlice(s, maxChars)}…`;
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  if (!v || typeof v !== "object" || Array.isArray(v)) return false;
  const proto = Object.getPrototypeOf(v);
  return proto === Object.prototype || proto === null;
}

/** Detect legacy Rev.3 synthetic argument placeholders and fake keys (never allowed in assistant tool_calls). */
export function hasLegacyPlaceholder(value: unknown): boolean {
  if (typeof value === "string") {
    return (
      value === "<omitted>" || LEGACY_OMITTED_SUFFIX_RE.test(value) || LEGACY_OMITTED_CONTAINER_RE.test(value)
    );
  }
  if (Array.isArray(value)) {
    return value.some(hasLegacyPlaceholder);
  }
  if (isPlainObject(value)) {
    for (const [k, v] of Object.entries(value)) {
      if (LEGACY_FAKE_ARG_KEYS.has(k) || hasLegacyPlaceholder(v)) {
        return true;
      }
    }
  }
  return false;
}

/** Collapse ASCII whitespace runs to single spaces and truncate by Unicode code points. */
export function singleLinePreview(val: unknown, maxChars: number): string {
  const s = (val == null ? "" : sanitizeLoneSurrogates(String(val)))
    .replace(ASCII_WS_RE, " ")
    .replace(ASCII_EDGE_WS_RE, "");
  if (maxChars <= 0 || cpLen(s) <= maxChars) return s;
  return `${cpSlice(s, maxChars)}…`;
}

export function cleanArgsObject(parsed: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = Object.create(null);
  const sortedRawKeys = Object.keys(parsed).sort((a, b) =>
    compareCodePoints(sanitizeLoneSurrogates(a), sanitizeLoneSurrogates(b)),
  );
  for (const rawK of sortedRawKeys) {
    const k = sanitizeLoneSurrogates(rawK);
    if (LEGACY_FAKE_ARG_KEYS.has(k)) continue;
    const v = parsed[rawK];
    if (v === undefined) continue;
    out[k] = sanitizeJsonValue(v);
  }
  return out;
}

/**
 * Deterministic Memory Cue summarizer for read-only History Digest / archive headers.
 * Renders short locating keys first (<=48 code points) and oversized payload previews + char counts second.
 */
export function summarizeToolArgs(
  cleanObj: Record<string, unknown>,
  options: { previewChars?: number; maxSummaryChars?: number } = {},
): string {
  const previewChars = options.previewChars ?? 80;
  const maxSummaryChars = options.maxSummaryChars ?? 320;
  const shortParts: string[] = [];
  const largeParts: string[] = [];
  const keys = Object.keys(cleanObj).sort(compareCodePoints);
  for (const k of keys) {
    const v = cleanObj[k];
    if (v === null || typeof v === "boolean" || typeof v === "number") {
      shortParts.push(`${k}=${canonicalCompactJson(v)}`);
    } else if (typeof v === "string") {
      const sv = sanitizeLoneSurrogates(v);
      const len = cpLen(sv);
      if (len <= 48) {
        shortParts.push(`${k}=${canonicalCompactJson(singleLinePreview(sv, 48))}`);
      } else {
        largeParts.push(`${k}(${len}c): ${canonicalCompactJson(singleLinePreview(sv, previewChars))}`);
      }
    } else if (Array.isArray(v)) {
      const ser = canonicalCompactJson(v);
      const len = cpLen(ser);
      if (len <= 48) {
        shortParts.push(`${k}=${ser}`);
      } else {
        largeParts.push(`${k}[${v.length}](${len}c)`);
      }
    } else if (isPlainObject(v)) {
      const ser = canonicalCompactJson(v);
      const len = cpLen(ser);
      if (len <= 48) {
        shortParts.push(`${k}=${ser}`);
      } else {
        const ks = Object.keys(v).sort(compareCodePoints);
        const keyLabel = ks.slice(0, 4).join(",") + (ks.length > 4 ? ",…" : "");
        largeParts.push(`${k}{${keyLabel}}(${len}c)`);
      }
    } else {
      const sv = sanitizeLoneSurrogates(String(v));
      const len = cpLen(sv);
      if (len <= 48) {
        shortParts.push(`${k}=${canonicalCompactJson(singleLinePreview(sv, 48))}`);
      } else {
        largeParts.push(`${k}(${len}c): ${canonicalCompactJson(singleLinePreview(sv, previewChars))}`);
      }
    }
  }
  const joined = [...shortParts, ...largeParts].join(", ");
  if (maxSummaryChars > 0 && cpLen(joined) > maxSummaryChars) {
    return `${cpSlice(joined, maxSummaryChars)}…`;
  }
  return joined;
}

export interface AnalyzedToolArgs {
  complete: boolean;
  verbatimJson: string | null;
  argSummary: string;
}

/**
 * Classify tool call arguments for Fidelity-Split Anti-Imitation Projection (Design 288 Rev.4).
 * Returns `complete: true` with exact canonical verbatim JSON iff every argument fits cleanly
 * within budget with zero placeholders; otherwise returns `complete: false` with a concise
 * `argSummary` cue for the read-only `role: "user"` History Digest.
 */
export function analyzeToolArgs(
  rawArgs: unknown,
  options: { argMaxValueChars?: number; argMaxTotalChars?: number } = {},
): AnalyzedToolArgs {
  const argMaxValueChars = options.argMaxValueChars ?? 120;
  const argMaxTotalChars = options.argMaxTotalChars ?? 240;

  if (rawArgs === null || rawArgs === undefined) {
    return { complete: true, verbatimJson: "{}", argSummary: "" };
  }
  let parsed: unknown = rawArgs;
  if (typeof rawArgs === "string") {
    const trimmed = rawArgs.trim();
    if (!trimmed) return { complete: true, verbatimJson: "{}", argSummary: "" };
    try {
      parsed = JSON.parse(trimmed);
    } catch {
      return { complete: false, verbatimJson: null, argSummary: "" };
    }
  }
  if (!isPlainObject(parsed)) {
    return { complete: false, verbatimJson: null, argSummary: "" };
  }

  const hadLegacy = hasLegacyPlaceholder(parsed);
  const cleanObj = cleanArgsObject(parsed);
  let allFit = !hadLegacy && !hasLegacyPlaceholder(cleanObj);
  if (allFit && argMaxValueChars > 0) {
    for (const v of Object.values(cleanObj)) {
      if (typeof v === "string") {
        if (cpLen(v) > argMaxValueChars) {
          allFit = false;
          break;
        }
      } else if (Array.isArray(v) || isPlainObject(v)) {
        if (cpLen(canonicalJson(v)) > argMaxValueChars) {
          allFit = false;
          break;
        }
      }
    }
  }
  const encoded = canonicalJson(cleanObj);
  if (allFit && (argMaxTotalChars <= 0 || cpLen(encoded) <= argMaxTotalChars)) {
    return { complete: true, verbatimJson: encoded, argSummary: "" };
  }

  let stripped = hadLegacy;
  const safeForSummary: Record<string, unknown> = Object.create(null);
  for (const [k, v] of Object.entries(cleanObj)) {
    if (hasLegacyPlaceholder(v)) {
      stripped = true;
    } else {
      safeForSummary[k] = v;
    }
  }
  let summary = summarizeToolArgs(safeForSummary);
  if (stripped) {
    summary = summary ? `${summary}, (condensed)` : "(condensed)";
  }
  return { complete: false, verbatimJson: null, argSummary: summary };
}

/**
 * Zero-placeholder argument slimmer (Spec 04 §1.3.2 / Design 288 Rev.4).
 * NEVER emits `"<omitted>"`, `"…[omitted N chars]"`, or `"<omitted array/object>"`.
 * Retains only genuine verbatim-fitting key-value pairs; drops oversized keys cleanly.
 */
export function slimToolArgs(
  rawArgs: unknown,
  options: { argMaxValueChars?: number; argMaxTotalChars?: number } = {},
): string {
  const argMaxValueChars = options.argMaxValueChars ?? 120;
  const argMaxTotalChars = options.argMaxTotalChars ?? 240;

  let parsed: unknown = rawArgs;
  if (typeof rawArgs === "string") {
    const trimmed = rawArgs.trim();
    if (!trimmed) return "{}";
    try {
      parsed = JSON.parse(trimmed);
    } catch {
      return "{}";
    }
  }
  if (!isPlainObject(parsed)) return "{}";

  const cleanObj = cleanArgsObject(parsed);
  const out: Record<string, unknown> = Object.create(null);
  for (const [k, v] of Object.entries(cleanObj)) {
    if (hasLegacyPlaceholder(v)) continue;
    if (typeof v === "string") {
      if (argMaxValueChars <= 0 || cpLen(v) <= argMaxValueChars) {
        out[k] = v;
      }
    } else if (Array.isArray(v) || isPlainObject(v)) {
      if (argMaxValueChars <= 0 || cpLen(canonicalJson(v)) <= argMaxValueChars) {
        out[k] = v;
      }
    } else {
      out[k] = v;
    }
  }

  let encoded = canonicalJson(out);
  if (argMaxTotalChars <= 0 || cpLen(encoded) <= argMaxTotalChars) {
    return encoded;
  }

  const keys = Object.keys(out);
  const entryCosts = new Map<string, number>();
  for (const k of keys) {
    entryCosts.set(k, cpLen(canonicalJson({ [k]: out[k] })));
  }
  const order = [...keys].sort((a, b) => {
    const diff = (entryCosts.get(b) ?? 0) - (entryCosts.get(a) ?? 0);
    return diff !== 0 ? diff : compareCodePoints(a, b);
  });

  for (const k of order) {
    delete out[k];
    encoded = canonicalJson(out);
    if (cpLen(encoded) <= argMaxTotalChars) return encoded;
  }

  return "{}";
}

function renderConfigToSnakeCase(rc: ProjectionRenderConfig): Record<string, unknown> {
  return {
    empty_project: rc.emptyProject,
    fold_note: rc.foldNote,
    include_final_text: rc.includeFinalText,
    include_tools: rc.includeTools,
    project_tag: rc.projectTag,
    tool_arg_sep: rc.toolArgSep,
    tool_only_tail: rc.toolOnlyTail,
    tool_sep: rc.toolSep,
    tools_header: rc.toolsHeader,
    user_tag: rc.userTag,
  };
}

export function computeProjectionPolicyFingerprint(
  options: {
    version?: number;
    maxChars?: number;
    argMaxValueChars?: number;
    argMaxTotalChars?: number;
    maxToolsPerBatch?: number;
    recencyAware?: boolean;
    hotWindow?: number;
    deduplicate?: boolean;
    renderConfig?: Partial<ProjectionRenderConfig>;
  } = {},
): ProjectionFoldPolicy {
  const version = options.version ?? 2;
  const maxChars = options.maxChars ?? 300;
  const argMaxValueChars = options.argMaxValueChars ?? 120;
  const argMaxTotalChars = options.argMaxTotalChars ?? 240;
  const maxToolsPerBatch = options.maxToolsPerBatch ?? 16;
  const recencyAware = Boolean(options.recencyAware ?? false);
  const hotWindow = Math.max(0, Math.trunc(options.hotWindow ?? 4));
  const effectiveHotWindow = recencyAware ? hotWindow : 0;
  const deduplicate = Boolean(options.deduplicate ?? false);
  const rc: ProjectionRenderConfig = { ...DEFAULT_RENDER_CONFIG, ...options.renderConfig };

  const identity = [
    "projection-fold-statistics-v3",
    CHARS_PER_TOKEN,
    "projection",
    version,
    {
      arg_max_total_chars: argMaxTotalChars,
      arg_max_value_chars: argMaxValueChars,
      max_chars: maxChars,
      max_tools_per_batch: maxToolsPerBatch,
      recency_aware: recencyAware,
      render: renderConfigToSnakeCase(rc),
    },
    effectiveHotWindow,
    deduplicate,
  ];
  const fingerprint = createHash("sha256").update(canonicalCompactJson(identity), "utf8").digest("hex");
  return {
    fingerprint,
    tag: fingerprint.slice(0, 16),
    hotWindow: effectiveHotWindow,
    deduplicate,
  };
}

function stripDataUrls(text: string | null): string | null {
  return text === null ? null : sanitizeLoneSurrogates(text.replace(DATA_URL_RE, "<image data omitted>"));
}

function distillBlock(block: unknown): string {
  if (typeof block === "string") return block;
  if (!block || typeof block !== "object") return String(block);
  const b = block as Record<string, unknown>;
  const btype = String(b.type ?? "");
  if (btype === "text") return String(b.text ?? "");
  if (btype === "attachment") {
    const att = (b.attachment ?? {}) as Record<string, unknown>;
    const name = String(att.filename || att.path || "file");
    const kind = String(att.kind || "file");
    const ref = String(att.ref ?? "").trim();
    return ref ? `[${kind}: ${name} · ${ref}]` : `[${kind}: ${name}]`;
  }
  if (btype === "image_url") {
    const raw = b.image_url;
    const url = String(
      raw && typeof raw === "object" ? ((raw as Record<string, unknown>).url ?? "") : (raw ?? ""),
    );
    return url.startsWith("data:") ? "[image]" : `[image: ${url}]`;
  }
  if (btype === "image") return "[image]";
  return `[${btype || "block"}]`;
}

export function isPythonBatchEnvelope(
  value: unknown,
): value is { version: 1; items: Record<string, unknown>[] } {
  return isPlainObject(value) && value.version === 1 && Array.isArray(value.items);
}

function batchItemText(content: unknown): string {
  if (content === undefined) return "";
  if (typeof content === "string") return content;
  if (isPlainObject(content)) {
    const inner = content.content;
    if (inner !== undefined && inner !== null) {
      return batchItemText(inner);
    }
    return JSON.stringify(content);
  }
  if (Array.isArray(content)) {
    const parts: string[] = [];
    for (const block of content) {
      if (typeof block === "string") {
        parts.push(block);
      } else if (isPlainObject(block)) {
        if (block.type === "text") {
          parts.push(String(block.text ?? ""));
        } else {
          parts.push(`[${String(block.type || "block")}]`);
        }
      } else {
        parts.push(String(block));
      }
    }
    return parts.filter(Boolean).join("\n");
  }
  return JSON.stringify(content) ?? "";
}

function batchItemHeader(item: Record<string, unknown>): string {
  return `[${String(item.kind || "user")} · ${String(item.message_id ?? "")} · ${String(item.priority || "normal")}]`;
}

function hasNonTextBatchBlock(content: unknown): boolean {
  if (!Array.isArray(content)) return false;
  return content.some((b) => isPlainObject(b) && b.type != null && b.type !== "text");
}

/**
 * Deterministically render a Python `session_batch_content` envelope (`{"version": 1, "items": [...]}`)
 * into LLM-ready `string | Record<string, unknown>[]` matching `power_loop/agent/follow_up.py`.
 */
export function renderPythonBatchContent(merged: {
  version: 1;
  items: readonly unknown[];
}): string | Record<string, unknown>[] {
  const items = merged.items.filter(isPlainObject);
  if (items.length === 0) return "";
  const bodies = items.map((item) =>
    isPlainObject(item.content) && item.content.content !== undefined ? item.content.content : item.content,
  );
  if (!bodies.some(hasNonTextBatchBlock)) {
    if (items.length === 1) {
      const only = items[0]!;
      const kind = String(only.kind || "user");
      const priority = String(only.priority || "normal");
      const body = batchItemText(only.content);
      if (kind === "user" && priority === "normal") return body;
      return `${batchItemHeader(only)}\n\n${body}`;
    }
    const lines: string[] = [];
    for (const item of items) {
      lines.push(batchItemHeader(item));
      lines.push(batchItemText(item.content));
    }
    return lines.join("\n\n");
  }
  if (
    items.length === 1 &&
    String(items[0]!.kind || "user") === "user" &&
    String(items[0]!.priority || "normal") === "normal" &&
    Array.isArray(bodies[0])
  ) {
    return bodies[0] as Record<string, unknown>[];
  }
  const blocks: Record<string, unknown>[] = [];
  for (let i = 0; i < items.length; i++) {
    const item = items[i]!;
    const body = bodies[i];
    blocks.push({ type: "text", text: batchItemHeader(item) });
    if (Array.isArray(body)) {
      for (const b of body) {
        if (isPlainObject(b)) {
          blocks.push(b);
        } else if (typeof b === "string") {
          blocks.push({ type: "text", text: b });
        } else {
          blocks.push({ type: "text", text: String(b) });
        }
      }
    } else {
      blocks.push({ type: "text", text: batchItemText(item.content) });
    }
  }
  return blocks;
}

/**
 * Safely decode `pl_messages.content` honoring `meta.content_encoding === "json"`.
 * Handles both multimodal content block arrays and Python `{"version": 1, "items": [...]}`
 * batch envelopes, and NEVER returns a plain object as `LLMMessage["content"]`.
 */
export function decodeStoredMessageContent(
  rawContent: string | null | undefined,
  meta?: Record<string, unknown> | null,
): string | Record<string, unknown>[] {
  if (rawContent == null) return "";
  if (meta?.content_encoding === "json") {
    try {
      const parsed: unknown = JSON.parse(rawContent);
      if (Array.isArray(parsed)) {
        return parsed as Record<string, unknown>[];
      }
      if (isPythonBatchEnvelope(parsed)) {
        return renderPythonBatchContent(parsed);
      }
      if (typeof parsed === "string") {
        return parsed;
      }
      return rawContent;
    } catch {
      return rawContent;
    }
  }
  return rawContent;
}

export function distillMultimodalText(content: unknown): string | null {
  if (content === null || content === undefined) return null;
  if (typeof content === "string") return stripDataUrls(content);
  if (isPythonBatchEnvelope(content)) {
    return distillMultimodalText(renderPythonBatchContent(content));
  }
  if (Array.isArray(content)) {
    const parts = content.map(distillBlock).filter(Boolean);
    return stripDataUrls(parts.join("\n"));
  }
  return stripDataUrls(String(content));
}

function parseArgs(raw: unknown): Record<string, unknown> {
  if (isPlainObject(raw)) {
    return raw;
  }
  if (typeof raw === "string") {
    try {
      const parsed: unknown = JSON.parse(raw);
      if (isPlainObject(parsed)) {
        return parsed;
      }
    } catch {
      return {};
    }
  }
  return {};
}

export class ProjectedRepresentation {
  readonly kind = "projection";
  readonly version: number;
  readonly maxChars: number;
  readonly argMaxValueChars: number;
  readonly argMaxTotalChars: number;
  readonly maxToolsPerBatch: number;
  readonly hotWindow: number;
  readonly recencyAware: boolean;
  readonly renderConfig: ProjectionRenderConfig;

  constructor(
    options: {
      version?: number;
      maxChars?: number;
      argMaxValueChars?: number;
      argMaxTotalChars?: number;
      maxToolsPerBatch?: number;
      hotWindow?: number;
      recencyAware?: boolean;
      renderConfig?: Partial<ProjectionRenderConfig>;
    } = {},
  ) {
    this.version = options.version ?? 2;
    if (this.version < 1) {
      throw new Error(`representation version must be >= 1; got ${this.version}`);
    }
    this.maxChars = options.maxChars ?? 300;
    this.argMaxValueChars = options.argMaxValueChars ?? 120;
    this.argMaxTotalChars = options.argMaxTotalChars ?? 240;
    this.maxToolsPerBatch = Math.max(1, Math.trunc(options.maxToolsPerBatch ?? 16));
    this.hotWindow = Math.max(0, Math.trunc(options.hotWindow ?? 4));
    this.recencyAware = Boolean(options.recencyAware ?? false);
    this.renderConfig = { ...DEFAULT_RENDER_CONFIG, ...options.renderConfig };
  }

  /** v2 natively renders both legacy v1 and v2 stored projection rows with 0 rebuild SQL. */
  acceptsVersion(rowVersion: number): boolean {
    return rowVersion === this.version || (this.version === 2 && rowVersion === 1);
  }

  foldStatisticsPolicy(): ProjectionFoldPolicy {
    return computeProjectionPolicyFingerprint({
      version: this.version,
      maxChars: this.maxChars,
      argMaxValueChars: this.argMaxValueChars,
      argMaxTotalChars: this.argMaxTotalChars,
      maxToolsPerBatch: this.maxToolsPerBatch,
      recencyAware: this.recencyAware,
      hotWindow: this.hotWindow,
      deduplicate: false,
      renderConfig: this.renderConfig,
    });
  }

  projectSend(
    sendRows: readonly SendMessageRecord[],
    options: { sendIndex: number; toolRegistry?: ToolRegistry | null },
  ): ProjectedSend {
    const results = new Map<string, { content: string | null; seq: number }[]>();
    for (const r of sendRows) {
      if (r.role === "tool") {
        const key = r.toolCallId ?? "";
        const bucket = results.get(key) ?? [];
        bucket.push({ content: r.content == null ? null : String(r.content), seq: r.seq });
        results.set(key, bucket);
      }
    }

    const tools: Record<string, unknown>[] = [];
    const inputs: (string | null)[] = [];
    let finalText: string | null = null;
    let seenAssistant = false;

    for (const r of sendRows) {
      const meta = isPlainObject(r.meta) ? r.meta : {};
      if (r.role === "user") {
        if (seenAssistant || meta.context_timeline === true) {
          tools.push({
            name: "__user__",
            text: distillMultimodalText(r.content),
            seq: r.seq,
          });
        } else {
          inputs.push(distillMultimodalText(r.content));
        }
        continue;
      }
      if (r.role !== "assistant") continue;
      seenAssistant = true;
      if (typeof r.content === "string" && r.content.trim().length > 0 && meta._guard_rejected !== true) {
        finalText = r.content;
      }
      for (const tc of r.toolCalls ?? []) {
        const fn = (tc.function as Record<string, unknown> | undefined) ?? {};
        const name = String(fn.name ?? tc.name ?? "tool");
        const rawArgs = fn.arguments ?? tc.arguments;
        const args = parseArgs(rawArgs);
        const rawCid = tc.id;
        const tcId = rawCid != null && String(rawCid) ? String(rawCid) : "";
        const callId = tcId || null;
        const analyzed = analyzeToolArgs(rawArgs, {
          argMaxValueChars: this.argMaxValueChars,
          argMaxTotalChars: this.argMaxTotalChars,
        });
        const bucket = results.get(tcId);
        const match = bucket?.shift();
        const entry = this.projectTool(
          name,
          args,
          match ? match.content : NO_RESULT,
          options.toolRegistry ?? null,
        );
        if (!("call_id" in entry)) entry.call_id = callId;
        if (!("seq" in entry)) entry.seq = match ? match.seq : null;
        if (!("call_seq" in entry)) entry.call_seq = r.seq;
        if (!("args" in entry) && !("args_condensed" in entry)) {
          if (analyzed.complete && analyzed.verbatimJson !== null) {
            entry.args = analyzed.verbatimJson;
          } else {
            entry.args_condensed = true;
            entry.arg_summary = analyzed.argSummary;
          }
        }
        tools.push(entry);
      }
    }

    const seqs = sendRows.map((r) => r.seq);
    const rows: ProjectedRow[] = [];
    if (inputs.length > 0) {
      rows.push({
        kind: "user",
        content: { input: inputs },
        renderedText: null,
      });
    }
    rows.push({
      kind: "project",
      content: {
        tools,
        final_text: finalText ? truncateCp(finalText, this.maxChars) : null,
      },
      renderedText: null,
    });

    return {
      rows,
      sourceSeqLo: seqs.length > 0 ? Math.min(...seqs) : null,
      sourceSeqHi: seqs.length > 0 ? Math.max(...seqs) : null,
    };
  }

  /** Public single-call summary seam shared with the in-send context fuse. */
  distillToolCall(
    name: string,
    args: unknown,
    result: unknown,
    toolRegistry: ToolRegistry | null = null,
  ): string {
    const parsedArgs = parseArgs(args);
    const resultStr = result == null ? null : String(result);
    const entry = this.projectTool(name, parsedArgs, resultStr, toolRegistry);
    return this.formatToolResultContent(entry, null, false);
  }

  private projectTool(
    name: string,
    args: Record<string, unknown>,
    result: string | null | typeof NO_RESULT,
    toolRegistry: ToolRegistry | null,
  ): Record<string, unknown> {
    const missing = result === NO_RESULT;
    const resultStr = missing ? null : result;
    const rt = toolRegistry?.get(name);
    const projFn = rt?.definition.project;
    if (projFn) {
      try {
        const out = projFn(args, resultStr);
        if (out && typeof out === "object" && !Array.isArray(out)) {
          return { name, ...(sanitizeJsonValue(out) as Record<string, unknown>) };
        }
        if (out != null) {
          return { name, summary: truncateCp(out, this.maxChars) };
        }
      } catch {
        // A misbehaving tool projector must never break projection.
      }
    }
    if (missing) return { name, result: "<missing>" };
    const cleanStr = resultStr == null ? "" : sanitizeLoneSurrogates(resultStr);
    const wasTruncated = this.maxChars > 0 && cpLen(cleanStr) > this.maxChars;
    const entry: Record<string, unknown> = {
      name,
      result: truncateCp(cleanStr, this.maxChars),
    };
    if (wasTruncated) entry.truncated = true;
    return entry;
  }

  stampRenderContext(rows: ProjectMessageRow[], currentSendIndex: number | null): void {
    const latestKey: Record<string, number> = Object.create(null);
    for (const r of rows) {
      if (r.kind !== "project") continue;
      const tools = Array.isArray(r.content.tools) ? r.content.tools : [];
      for (const t of tools) {
        if (t && typeof t === "object" && typeof (t as Record<string, unknown>).k === "string") {
          const k = (t as Record<string, unknown>).k as string;
          if (r.send_index > (latestKey[k] ?? -1)) {
            latestKey[k] = r.send_index;
          }
        }
      }
    }
    for (const r of rows) {
      r.recency = currentSendIndex === null ? 1e9 : Math.max(0, currentSendIndex - 1 - r.send_index);
      r.renderCtx = { latestKey, hotWindow: this.hotWindow };
    }
  }

  render(rows: readonly ProjectMessageRow[]): LLMMessage[] {
    const out: LLMMessage[] = [];
    for (const r of rows) {
      out.push(...this.renderRowMessages(r));
    }
    return out;
  }

  renderRowMessages(r: ProjectMessageRow): LLMMessage[] {
    const content = isPlainObject(r.content) ? r.content : {};
    if (
      (r.kind === "seed" || r.kind === "repaired") &&
      Array.isArray(content.messages) &&
      content.messages.length > 0
    ) {
      const msgs: LLMMessage[] = [];
      for (const m of content.messages) {
        if (m && typeof m === "object" && typeof (m as Record<string, unknown>).role === "string") {
          msgs.push({ ...(m as LLMMessage) });
        }
      }
      return msgs;
    }
    if (r.kind === "user") {
      return [{ role: "user", content: this.renderUserContent(content, r.send_index) }];
    }
    if (r.kind === "project") {
      const isCold = this.recencyAware && typeof r.recency === "number" && r.recency >= this.hotWindow;
      return this.renderProjectMessages(content, r.send_index, isCold);
    }
    if (r.kind === "compact") {
      return [this.renderCompactRow(r)];
    }
    if (r.kind === "seed") {
      const text = r.rendered_text || String(content.rendered ?? content.text ?? "");
      return [{ role: "user", content: text }];
    }
    if (r.kind === "repaired") {
      const text = r.rendered_text || String(content.text ?? "[repaired]");
      const role = content.role === "user" ? "user" : "assistant";
      return [{ role, content: text }];
    }
    return [];
  }

  renderRow(r: ProjectMessageRow): LLMMessage | null {
    const msgs = this.renderRowMessages(r);
    if (msgs.length === 0) return null;
    return r.kind === "project" ? msgs[msgs.length - 1]! : msgs[0]!;
  }

  private sendTag(template: string, sendIndex: number | null): string {
    if (sendIndex === null || !template) return "";
    return template.replace("{n}", String(sendIndex));
  }

  private renderUserContent(content: Record<string, unknown>, sendIndex: number | null): string {
    const raw = content.input ?? content.human ?? [];
    const inputs: unknown[] = Array.isArray(raw) ? raw : [raw];
    return this.sendTag(this.renderConfig.userTag, sendIndex) + inputs.map(String).join("\n");
  }

  private entryIsVerbatimComplete(entry: Record<string, unknown>): boolean {
    if (entry.args_condensed === true || entry.group_id) return false;
    if (!("args" in entry) || entry.args === null || entry.args === undefined) return false;
    const raw = entry.args;
    if (typeof raw === "string") {
      const trimmed = sanitizeLoneSurrogates(raw).trim();
      if (!trimmed) return false;
      return analyzeToolArgs(trimmed, {
        argMaxValueChars: this.argMaxValueChars,
        argMaxTotalChars: this.argMaxTotalChars,
      }).complete;
    }
    if (isPlainObject(raw)) {
      return analyzeToolArgs(raw, {
        argMaxValueChars: this.argMaxValueChars,
        argMaxTotalChars: this.argMaxTotalChars,
      }).complete;
    }
    return false;
  }

  private safeRenderArgs(entry: Record<string, unknown>): string {
    const raw = entry.args;
    if (typeof raw === "string") {
      const trimmed = sanitizeLoneSurrogates(raw).trim();
      if (trimmed) {
        try {
          const parsed: unknown = JSON.parse(trimmed);
          if (isPlainObject(parsed)) {
            return canonicalJson(cleanArgsObject(parsed));
          }
        } catch {
          // fall through
        }
      }
      return "{}";
    }
    if (isPlainObject(raw)) {
      return canonicalJson(cleanArgsObject(raw));
    }
    return "{}";
  }

  private formatDigestArgCue(entry: Record<string, unknown>): string {
    const explicit = entry.arg_summary;
    if (typeof explicit === "string" && explicit.trim().length > 0) {
      return explicit.trim();
    }
    const raw = entry.args;
    let parsed: unknown = null;
    if (typeof raw === "string") {
      const trimmed = raw.trim();
      if (trimmed) {
        try {
          parsed = JSON.parse(trimmed);
        } catch {
          parsed = null;
        }
      }
    } else if (isPlainObject(raw)) {
      parsed = raw;
    }
    if (!isPlainObject(parsed)) return "";
    const hadLegacy = hasLegacyPlaceholder(parsed);
    const clean = cleanArgsObject(parsed);
    let stripped = hadLegacy;
    const safe: Record<string, unknown> = Object.create(null);
    for (const [k, v] of Object.entries(clean)) {
      if (hasLegacyPlaceholder(v)) {
        stripped = true;
      } else {
        safe[k] = v;
      }
    }
    let cue = summarizeToolArgs(safe);
    if (stripped) {
      cue = cue ? `${cue}, (condensed)` : "(condensed)";
    }
    return cue;
  }

  private formatDigestResultCue(entry: Record<string, unknown>, isCold: boolean): string {
    const cap = isCold ? 120 : this.maxChars > 0 ? this.maxChars : 300;
    let raw: string;
    if (entry.s !== undefined && entry.s !== null) {
      raw = String(entry.s);
    } else if (entry.result !== undefined && entry.result !== null) {
      raw = String(entry.result);
    } else {
      const extra: Record<string, unknown> = Object.create(null);
      for (const [k, v] of Object.entries(entry)) {
        if (!TOOL_META_KEYS.has(k)) extra[k] = v;
      }
      const extraKeys = Object.keys(extra);
      if (extraKeys.length > 0) {
        raw =
          extraKeys.length === 1 && extraKeys[0] === "summary"
            ? String(extra.summary ?? "")
            : canonicalCompactJson(extra);
      } else {
        raw = "(ok)";
      }
    }
    let text = singleLinePreview(raw, cap);
    if (!text) text = "(ok)";
    if (entry.truncated === true && !text.includes("recall_send(")) {
      text = `${text} [truncated]`;
    }
    return text;
  }

  private formatToolResultContent(
    entry: Record<string, unknown>,
    sendIndex: number | null,
    isCold: boolean,
  ): string {
    if (entry.group_id) {
      let body = String(entry.s !== undefined && entry.s !== null ? entry.s : (entry.result ?? "")).trim();
      if (!body.includes("recall_send(")) {
        const suffix =
          sendIndex !== null
            ? `[grouped ${String(entry.n ?? "?")} calls; recall_send(send_index=${sendIndex}, group_id="${String(entry.group_id)}")]`
            : `[grouped ${String(entry.n ?? "?")} calls; group_id="${String(entry.group_id)}"]`;
        body = body ? `${body}\n${suffix}` : suffix;
      }
      return body || "(ok)";
    }
    if (entry.s !== undefined && entry.s !== null) {
      const text = String(entry.s);
      if (isCold && cpLen(text) > 120) {
        const clipped = `${cpSlice(text, 120)}…`;
        return sendIndex !== null && entry.seq != null
          ? `${clipped}\n[truncated; recall_send(send_index=${sendIndex}, seq=${String(entry.seq)})]`
          : clipped;
      }
      return text.trim() ? text : "(ok)";
    }
    if (entry.result !== undefined && entry.result !== null) {
      let text = String(entry.result);
      let truncated = entry.truncated === true;
      if (isCold && cpLen(text) > 120) {
        text = `${cpSlice(text, 120)}…`;
        truncated = true;
      }
      if (truncated && sendIndex !== null && entry.seq != null) {
        text = `${text}\n[truncated; recall_send(send_index=${sendIndex}, seq=${String(entry.seq)})]`;
      }
      return text.trim() ? text : "(ok)";
    }
    const extra: Record<string, unknown> = Object.create(null);
    for (const [k, v] of Object.entries(entry)) {
      if (!TOOL_META_KEYS.has(k)) extra[k] = v;
    }
    const extraKeys = Object.keys(extra);
    if (extraKeys.length > 0) {
      if (extraKeys.length === 1 && extraKeys[0] === "summary") {
        const text = String(extra.summary ?? "");
        return text.trim() ? text : "(ok)";
      }
      return canonicalCompactJson(extra);
    }
    return "(ok)";
  }

  private renderProjectMessages(
    content: Record<string, unknown>,
    sendIndex: number | null,
    isCold: boolean,
  ): LLMMessage[] {
    const rowOut: LLMMessage[] = [];
    const rawTools = Array.isArray(content.tools) ? content.tools : [];
    const validToolEntries = rawTools.filter(
      (e): e is Record<string, unknown> =>
        isPlainObject(e) && e.name !== "__user__" && sanitizeToolName(e.name) !== null,
    );
    const needsDigest =
      this.renderConfig.includeTools &&
      validToolEntries.length > 0 &&
      (isCold || validToolEntries.some((e) => !this.entryIsVerbatimComplete(e)));

    if (needsDigest) {
      const header =
        sendIndex !== null
          ? `[History digest · send #${sendIndex} · read-only record; call recall_send(send_index=${sendIndex}, seq=S) for full call args & output]`
          : "[History digest · read-only record]";
      const lines: string[] = [header];
      for (const rawEntry of rawTools) {
        if (!isPlainObject(rawEntry)) continue;
        const rawName = rawEntry.name;
        if (rawName === "__user__") {
          const uText = singleLinePreview(rawEntry.text ?? "", 240);
          if (uText) {
            const uLabel =
              rawEntry.seq != null ? `[mid-send user · seq=${String(rawEntry.seq)}]` : "[mid-send user]";
            lines.push(`- ${uLabel} ${uText}`);
          }
          continue;
        }
        const sname = sanitizeToolName(rawName);
        if (sname === null) continue;
        if (rawEntry.group_id) {
          const cap = isCold ? 120 : this.maxChars > 0 ? this.maxChars : 300;
          const rawBody = String(
            rawEntry.s !== undefined && rawEntry.s !== null ? rawEntry.s : (rawEntry.result ?? ""),
          ).trim();
          const bodyPreview = singleLinePreview(rawBody, cap);
          let body: string;
          if (bodyPreview.includes("recall_send(")) {
            body = bodyPreview;
          } else {
            const suffix =
              sendIndex !== null
                ? `[grouped ${String(rawEntry.n ?? "?")} calls; recall_send(send_index=${sendIndex}, group_id="${String(rawEntry.group_id)}")]`
                : `[grouped ${String(rawEntry.n ?? "?")} calls; group_id="${String(rawEntry.group_id)}"]`;
            body = bodyPreview ? `${bodyPreview} ${suffix}` : suffix;
          }
          lines.push(
            `- [group=${String(rawEntry.group_id)}, ${String(rawEntry.n ?? "?")} calls] ${sname} -> ${body}`,
          );
          continue;
        }
        const coord =
          rawEntry.seq != null
            ? `seq=${String(rawEntry.seq)}`
            : rawEntry.call_seq != null
              ? `call_seq=${String(rawEntry.call_seq)}`
              : "";
        const argCue = this.formatDigestArgCue(rawEntry);
        const resCue = this.formatDigestResultCue(rawEntry, isCold);
        const prefix = coord ? `- ${coord} ` : "- ";
        lines.push(`${prefix}${sname}(${argCue}) -> ${resCue}`);
      }
      rowOut.push({ role: "user", content: lines.join("\n") });
      const ft = content.final_text;
      if (typeof ft === "string" && ft.trim().length > 0 && this.renderConfig.includeFinalText) {
        rowOut.push({ role: "assistant", content: ft });
      } else {
        rowOut.push({ role: "assistant", content: this.renderConfig.toolOnlyTail });
      }
      return rowOut;
    }

    let batch: { idx: number; entry: Record<string, unknown> }[] = [];
    let batchCallSeq: unknown;
    const siLabel = sendIndex === null ? 0 : Math.trunc(sendIndex);

    const flushBatch = (): void => {
      if (batch.length === 0) return;
      const toolCalls: LLMToolCall[] = [];
      const toolMsgs: LLMMessage[] = [];
      for (const { idx, entry } of batch) {
        const sname = sanitizeToolName(entry.name) ?? "tool";
        const cid = `pl_s${siLabel}_${idx}`;
        toolCalls.push({
          id: cid,
          type: "function",
          function: {
            name: sname,
            arguments: this.safeRenderArgs(entry),
          },
        });
        toolMsgs.push({
          role: "tool",
          tool_call_id: cid,
          name: sname,
          content: this.formatToolResultContent(entry, sendIndex, isCold),
        });
      }
      rowOut.push({ role: "assistant", content: "", tool_calls: toolCalls });
      rowOut.push(...toolMsgs);
      batch = [];
      batchCallSeq = undefined;
    };

    for (let idx = 0; idx < rawTools.length; idx++) {
      const rawEntry = rawTools[idx];
      if (!isPlainObject(rawEntry)) continue;
      const rawName = rawEntry.name;
      if (rawName === "__user__") {
        flushBatch();
        const uText = String(rawEntry.text ?? "");
        if (uText.trim().length > 0) {
          if (rowOut.length > 0 && rowOut[rowOut.length - 1]!.role === "tool") {
            rowOut.push({ role: "assistant", content: this.renderConfig.toolOnlyTail });
          }
          rowOut.push({ role: "user", content: uText });
        }
        continue;
      }
      if (!this.renderConfig.includeTools) continue;
      if (sanitizeToolName(rawName) === null) continue;
      const cseq = rawEntry.call_seq ?? null;
      if (batch.length > 0) {
        const prevNull = batchCallSeq === null || batchCallSeq === undefined;
        const curNull = cseq === null || cseq === undefined;
        const differentSeq = (!prevNull && !curNull && cseq !== batchCallSeq) || prevNull !== curNull;
        if (batch.length >= this.maxToolsPerBatch || differentSeq) {
          flushBatch();
        }
      }
      if (batch.length === 0) {
        batchCallSeq = cseq;
      }
      batch.push({ idx, entry: rawEntry });
    }

    flushBatch();

    const ft = content.final_text;
    if (typeof ft === "string" && ft.trim().length > 0 && this.renderConfig.includeFinalText) {
      rowOut.push({ role: "assistant", content: ft });
    } else if (rowOut.length > 0) {
      rowOut.push({ role: "assistant", content: this.renderConfig.toolOnlyTail });
    } else {
      rowOut.push({ role: "assistant", content: this.renderConfig.emptyProject });
    }
    return rowOut;
  }

  private renderCompactRow(r: ProjectMessageRow): LLMMessage {
    const content = isPlainObject(r.content) ? r.content : {};
    const text = r.rendered_text || String(content.summary ?? "");
    const lo = r.compact_from_send;
    const hi = r.compact_to_send;
    if (lo !== null && hi !== null && hi >= lo && hi > 0) {
      const rng = lo === hi ? `#${lo}` : `#${lo}–#${hi}`;
      const note = this.renderConfig.foldNote.replace("{range}", rng);
      return { role: "user", content: `${note}\n${text}` };
    }
    return { role: "user", content: text };
  }

  /**
   * Build the `PendingProjection` (2 rows + inline updated `foldStatsJson`) passed to
   * `RuntimeInputStore.final()` for a single atomic commit with 0 `session_runtime_state` SQL.
   */
  buildPendingProjection(options: {
    sendIndex: number;
    sendRows: readonly SendMessageRecord[];
    toolRegistry?: ToolRegistry | null;
    previousFoldStatsJson?: string | null;
    storeId?: string;
  }): PendingProjection {
    const projected = this.projectSend(options.sendRows, {
      sendIndex: options.sendIndex,
      toolRegistry: options.toolRegistry,
    });
    const dedupKeys: unknown[] = [];
    let tokenDelta = 0;
    const policyTag = this.foldStatisticsPolicy().tag;

    const pendingRows = projected.rows.map((r) => {
      const tempRow: ProjectMessageRow = {
        id: null,
        session_id: "",
        send_index: options.sendIndex,
        kind: r.kind,
        content: r.content,
        rendered_text: r.renderedText,
        source_seq_lo: projected.sourceSeqLo,
        source_seq_hi: projected.sourceSeqHi,
        compact_from_send: null,
        compact_to_send: null,
        completed_through_send_index: options.sendIndex,
        projector_version: this.version,
        representation_kind: this.kind,
        token_estimate: null,
        created_at: 0,
      };
      const est = estimateTokens(this.renderRowMessages(tempRow));
      tokenDelta += est;
      if (r.kind === "project" && Array.isArray(r.content.tools)) {
        for (const t of r.content.tools) {
          if (t && typeof t === "object" && "k" in t && (t as Record<string, unknown>).k) {
            dedupKeys.push((t as Record<string, unknown>).k);
          }
        }
      }
      return {
        kind: r.kind,
        content: r.content,
        renderedText: r.renderedText,
        tokenEstimate: est,
      };
    });

    const prev = parseFoldStats(options.previousFoldStatsJson) as Record<string, unknown> | null;
    const updatedFold = updateFoldStats(prev, {
      sendIndex: options.sendIndex,
      dedupKeys,
      tokenDelta,
      rowDelta: pendingRows.length,
      storeId: options.storeId,
      policy: policyTag,
    });

    return {
      rows: pendingRows,
      sourceSeqLo: projected.sourceSeqLo,
      sourceSeqHi: projected.sourceSeqHi,
      projectorVersion: this.version,
      foldStatsJson: canonicalJson(updatedFold),
    };
  }
}
