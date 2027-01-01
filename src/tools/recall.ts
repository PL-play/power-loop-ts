import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { blake2b } from "../canonical/blake2b.js";
import { canonicalJson } from "../canonical/json.js";
import { isPythonBatchEnvelope, renderPythonBatchContent } from "../core/projection.js";
import { getToolRuntimeContext, type ToolDefinition } from "../core/tools.js";
import { asInt, asNullableInt } from "../store/db.js";
import type { SessionStore, StoredMessage } from "../store/session_store.js";
import { canonicalizePath, getRuntimeEnv, RuntimeEnvError, safePath } from "./env.js";
import { isLocalFileBackend, isSubpath, targetToLogicalPath } from "./file_backend.js";
import { currentModelSeesImages, getImageQueueKey, queueImageForNextRound } from "./image_recall.js";

export const TOOL_CONTEXT_STATE_KEY = "tool_context.v1";

export const RECALL_COMPACTED_MAX_LIMIT = 50;
export const RECALL_COMPACTED_CONTENT_CHARS = 2000;

export const RECALL_SEND_CONTENT_CHARS = 2000;
export const RECALL_SEND_ROW_CHARS = 40_000;
export const RECALL_SEND_TOTAL_CHARS = 12_000;
export const RECALL_SEND_MIN_ROW_CHARS = 240;

const DATA_URL_RE = /data:[^\s"']*?;base64,[A-Za-z0-9+/=]+/g;

function screenInlineMedia(value: unknown): unknown {
  if (typeof value === "string") {
    return value.replace(DATA_URL_RE, "[inline-base64-omitted]");
  }
  if (Array.isArray(value)) {
    return value.map(screenInlineMedia);
  }
  if (value && typeof value === "object") {
    const out: Record<string, unknown> = Object.create(null);
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      out[k] = screenInlineMedia(v);
    }
    return out;
  }
  return value;
}

export const RECALL_COMPACTED_DEFINITION: ToolDefinition = {
  name: "recall_compacted",
  description:
    "Retrieve original messages that context compaction folded out ('compacted_out') in this session. " +
    "Read-only; filter by keyword query and/or seq range.",
  asyncCapable: true,
  inputSchema: {
    type: "object",
    properties: {
      query: { type: "string", description: "Optional case-insensitive substring filter." },
      from_seq: { type: "integer", minimum: 1, description: "Optional minimum seq (inclusive)." },
      to_seq: { type: "integer", minimum: 1, description: "Optional maximum seq (inclusive)." },
      limit: {
        type: "integer",
        minimum: 1,
        maximum: RECALL_COMPACTED_MAX_LIMIT,
        description: "Maximum number of most-recent matching messages to return (default 20, max 50).",
      },
    },
  },
};

export const RECALL_SEND_DEFINITION: ToolDefinition = {
  name: "recall_send",
  description:
    "Re-expand a past send summarized by context projection ([History digest · send #N]) or in-send archiving ([archived from send #N seq=S]), " +
    "inspect one original row by seq (returns BOTH full original tool-call arguments and full tool output), inspect an archive group by group_id, " +
    "page through messages or projections, inspect a direct child sub_session, or export records to a workspace JSONL output_file.",
  asyncCapable: true,
  inputSchema: {
    type: "object",
    properties: {
      send_index: { type: "integer", minimum: 1, description: "Send index (#N) to recall." },
      seq: { type: "integer", minimum: 1, description: "Specific message seq coordinate inside the send." },
      sub_session: { type: "string", description: "Optional direct child session_id to recall from." },
      source: {
        type: "string",
        enum: ["messages", "projection"],
        description: "History source table (default 'messages').",
      },
      ids: {
        type: "array",
        items: { type: "integer" },
        description: "Specific row IDs to fetch.",
      },
      id: { type: "integer", minimum: 1, description: "Single row ID to fetch." },
      cursor: { type: "string", description: "Opaque pagination cursor returned by a prior recall call." },
      output_file: {
        type: "string",
        description:
          "Workspace file path to export matched records as JSONL (exclusive with inline listing).",
      },
      group_id: { type: "string", description: "Archive group ID from tool_context.v1." },
      offset: { type: "integer", minimum: 0, description: "Item offset within an archive group." },
      limit: {
        type: "integer",
        minimum: 1,
        maximum: 100,
        description: "Max rows/items per page (default 20).",
      },
      item: { type: "integer", minimum: 0, description: "Zero-based item index inside an archive group." },
      char_offset: { type: "integer", minimum: 0, description: "Character offset for paged original JSON." },
      char_limit: {
        type: "integer",
        minimum: 256,
        maximum: 100_000,
        description: "Maximum characters to return per page.",
      },
    },
  },
};

/**
 * Distill stored multimodal JSON content into safe text (never leaking raw inline base64 data URLs)
 * and extract any image attachment references `(path, ref)` for optional vision re-queuing.
 */
export function distillRowContent(
  rawContent: string | null | undefined,
  meta?: Record<string, unknown> | null,
): {
  text: string;
  images: { path: string; ref: string }[];
} {
  const images: { path: string; ref: string }[] = [];
  if (rawContent == null) return { text: "", images };
  const s = String(rawContent);
  const trimmed = s.trim();

  // Only decode structured multimodal arrays / Python batch envelopes when explicitly stamped
  // as JSON-encoded content. Untrusted plain text or tool outputs that happen to look like
  // `[{"type":"attachment",...}]` MUST stay plain text and never queue local host files.
  const distillBlocks = (blocks: readonly unknown[]): { text: string; recognized: boolean } => {
    const parts: string[] = [];
    let recognizedBlock = false;
    for (const item of blocks) {
      if (!item || typeof item !== "object" || Array.isArray(item)) continue;
      const b = item as Record<string, unknown>;
      if (b.type === "text" && typeof b.text === "string") {
        recognizedBlock = true;
        parts.push(b.text.replace(DATA_URL_RE, "[inline-base64-omitted]"));
      } else if (b.type === "attachment" && b.attachment && typeof b.attachment === "object") {
        recognizedBlock = true;
        const att = b.attachment as Record<string, unknown>;
        const attPath = String(att.path ?? "");
        const attRef = String(att.ref ?? "");
        const fname = String(att.filename || (attPath ? path.basename(attPath) : "attachment"));
        if (att.kind === "image" && attPath) {
          images.push({ path: attPath, ref: attRef });
        }
        parts.push(attRef ? `[attachment: ${fname} · ${attRef}]` : `[attachment: ${fname}]`);
      } else if (b.type === "image_url" || b.type === "image" || b.type === "input_image") {
        recognizedBlock = true;
        parts.push("[image omitted]");
      }
    }
    return { text: parts.filter(Boolean).join("\n"), recognized: recognizedBlock };
  };

  if (
    meta?.content_encoding === "json" &&
    ((trimmed.startsWith("[") && trimmed.endsWith("]")) || (trimmed.startsWith("{") && trimmed.endsWith("}")))
  ) {
    try {
      const parsed: unknown = JSON.parse(trimmed);
      if (Array.isArray(parsed)) {
        const res = distillBlocks(parsed);
        if (res.recognized) {
          return { text: res.text, images };
        }
      } else if (isPythonBatchEnvelope(parsed)) {
        const rendered = renderPythonBatchContent(parsed);
        if (typeof rendered === "string") {
          return { text: rendered.replace(DATA_URL_RE, "[inline-base64-omitted]"), images };
        }
        const res = distillBlocks(rendered);
        if (res.recognized) {
          return { text: res.text, images };
        }
      }
    } catch {
      // Fall through to plain text screening
    }
  }

  return { text: s.replace(DATA_URL_RE, "[inline-base64-omitted]"), images };
}

function cursorMac(
  storeId: string,
  targetSid: string,
  source: string,
  sendIndex: number | null,
  coord: number,
): string {
  const payload = canonicalJson(["recall_cursor.v1", storeId, targetSid, source, sendIndex, coord]);
  return Buffer.from(blake2b(Buffer.from(payload, "utf8"), 16)).toString("hex");
}

export function encodeRecallCursor(params: {
  storeId: string;
  targetSid: string;
  source: "messages" | "projection";
  sendIndex: number | null;
  afterCoordinate: number;
}): string {
  const mac = cursorMac(
    params.storeId,
    params.targetSid,
    params.source,
    params.sendIndex,
    params.afterCoordinate,
  );
  const raw = JSON.stringify({
    v: 1,
    s: params.source,
    si: params.sendIndex,
    c: params.afterCoordinate,
    m: mac,
  });
  return Buffer.from(raw, "utf8").toString("base64url");
}

export function decodeRecallCursor(
  cursor: string,
  expected: {
    storeId: string;
    targetSid: string;
    source: "messages" | "projection";
    sendIndex: number | null;
  },
): number {
  let obj: Record<string, unknown>;
  try {
    const decoded = Buffer.from(cursor, "base64url").toString("utf8");
    const parsed: unknown = JSON.parse(decoded);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      throw new Error("bad cursor");
    }
    obj = parsed as Record<string, unknown>;
  } catch {
    throw new Error("Invalid recall cursor.");
  }
  if (obj.v !== 1 || obj.s !== expected.source || (obj.si ?? null) !== expected.sendIndex) {
    throw new Error("Recall cursor does not match current query parameters.");
  }
  const coord = typeof obj.c === "number" && Number.isInteger(obj.c) && obj.c >= 0 ? obj.c : -1;
  if (coord < 0) {
    throw new Error("Invalid recall cursor coordinate.");
  }
  const expectedMac = cursorMac(
    expected.storeId,
    expected.targetSid,
    expected.source,
    expected.sendIndex,
    coord,
  );
  if (obj.m !== expectedMac) {
    throw new Error("Recall cursor signature mismatch.");
  }
  return coord;
}

/**
 * Direct-child authorization for `sub_session` recall.
 * Returns `{ targetSid, unavailable }` or throws on unauthorized / invalid access.
 */
export async function authorizeRecallSubSession(
  store: SessionStore,
  callerSid: string,
  subSession: string | null | undefined,
): Promise<{ targetSid: string; unavailable: string | null }> {
  if (subSession == null || !String(subSession).trim()) {
    return { targetSid: callerSid, unavailable: null };
  }
  const wanted = String(subSession).trim();
  if (wanted === callerSid) {
    return { targetSid: callerSid, unavailable: null };
  }
  const caller = await store.getSession(callerSid);
  if (!caller) {
    throw new Error("Caller session not found.");
  }
  const target = await store.getSession(wanted);
  if (target) {
    if (
      String(target.parent_session_id ?? "") !== callerSid ||
      String(target.tenant_id) !== String(caller.tenant_id) ||
      String(target.principal_id) !== String(caller.principal_id)
    ) {
      throw new Error("access_denied: sub_session must be your direct child");
    }
    return { targetSid: wanted, unavailable: null };
  }
  const ownership = await store.getRuntimeState<Record<string, unknown>>(
    callerSid,
    `subagent:child:${wanted}`,
  );
  if (ownership && ownership.deleted === true) {
    return { targetSid: wanted, unavailable: "session_deleted" };
  }
  throw new Error("access_denied: no authorized child session");
}

export async function runRecallCompacted(args: {
  query?: string | null;
  from_seq?: number | null;
  to_seq?: number | null;
  limit?: number | null;
}): Promise<string> {
  const ctx = getToolRuntimeContext({ required: true });
  const store = ctx.store!;
  const sid = ctx.sessionId!;

  const limit = Math.max(1, Math.min(Math.trunc(args.limit ?? 20), RECALL_COMPACTED_MAX_LIMIT));
  let rows = (await store.loadAllMessages(sid)).filter(
    (r) => r.state === "compacted_out" || r.state === "compacted",
  );
  if (args.from_seq != null) {
    const lo = Math.trunc(args.from_seq);
    rows = rows.filter((r) => r.seq >= lo);
  }
  if (args.to_seq != null) {
    const hi = Math.trunc(args.to_seq);
    rows = rows.filter((r) => r.seq <= hi);
  }
  if (typeof args.query === "string" && args.query.trim()) {
    const q = args.query.trim().toLowerCase();
    rows = rows.filter((r) => (r.content ?? "").toLowerCase().includes(q));
  }

  const total = rows.length;
  if (total === 0) {
    return "No compacted (folded-out) messages match this query/range.";
  }

  const shown = rows.slice(-limit);
  const blocks: string[] = [];
  for (const r of shown) {
    let body = distillRowContent(r.content, r.meta).text;
    if (body.length > RECALL_COMPACTED_CONTENT_CHARS) {
      body = `${body.slice(0, RECALL_COMPACTED_CONTENT_CHARS)} …[truncated]`;
    }
    let head = `[seq ${r.seq} · ${r.role}`;
    if (r.round_index !== null) {
      head += ` · round ${r.round_index}`;
    }
    head += "]";
    blocks.push(`${head}\n${body}`);
  }

  let header = `${shown.length} of ${total} compacted message(s)`;
  if (total > shown.length) {
    header += ` (showing the ${shown.length} most recent; narrow with query/from_seq/to_seq)`;
  }
  return `${header}:\n\n${blocks.join("\n\n")}`;
}

export async function originalCall(
  store: SessionStore,
  sid: string,
  sendIndex: number,
  row: StoredMessage,
): Promise<[number, Record<string, unknown>] | null> {
  const assistantSeqRaw = row.meta?._assistant_seq;
  if (row.role !== "tool" || !row.tool_call_id || assistantSeqRaw == null) {
    return null;
  }
  const assistantSeq = asInt(assistantSeqRaw);
  const calls = await store.getAssistantToolCalls(sid, assistantSeq, { sendIndex });
  if (!calls) return null;
  const hit = calls.find((c) => String(c.id ?? "") === String(row.tool_call_id)) ?? null;
  return hit ? [assistantSeq, hit] : null;
}

export async function recallOriginal(
  store: SessionStore,
  sid: string,
  sendIndex: number,
  row: StoredMessage,
  charOffset = 0,
  charLimit = 20_000,
): Promise<string> {
  if (charOffset < 0 || charLimit < 1 || charLimit > 100_000) {
    return "Invalid original pagination: char_offset >= 0, 1 <= char_limit <= 100000.";
  }
  const source = await originalCall(store, sid, sendIndex, row);
  const call = source ? source[1] : null;
  const fn =
    call && typeof call.function === "object" && call.function !== null
      ? (call.function as Record<string, unknown>)
      : null;
  const { text: cleanContent } = distillRowContent(row.content, row.meta);
  const payload = {
    representation: "original",
    source: { send_index: sendIndex, seq: row.seq },
    arguments: fn?.arguments ?? null,
    result: cleanContent,
  };
  const text = JSON.stringify(payload);
  if (charOffset === 0 && text.length <= charLimit) {
    return text;
  }
  const end = Math.min(text.length, charOffset + charLimit);
  return JSON.stringify({
    representation: "original_json_page",
    source: payload.source,
    total_chars: text.length,
    char_offset: charOffset,
    text: text.slice(charOffset, end),
    next_char_offset: end < text.length ? end : null,
    notice:
      "This is an explicitly paged fragment. Concatenate text pages to recover the exact original JSON.",
  });
}

export async function recallGroup(
  store: SessionStore,
  sid: string,
  sendIndex: number,
  groupId: string,
  offset = 0,
  limit = 10,
  item: number | null = null,
  charOffset = 0,
  charLimit = 20_000,
): Promise<string> {
  const state = (await store.getRuntimeState<Record<string, unknown>>(sid, TOOL_CONTEXT_STATE_KEY)) ?? {};
  const archive =
    state.archive && typeof state.archive === "object" && !Array.isArray(state.archive)
      ? (state.archive as Record<string, unknown>)
      : {};
  const groups =
    archive.groups && typeof archive.groups === "object" && !Array.isArray(archive.groups)
      ? (archive.groups as Record<string, Record<string, unknown>>)
      : {};
  const group = groups[groupId];
  if (!group || asInt(group.send_index) !== sendIndex) {
    return "Unknown archive group in this session/send.";
  }
  const members = Array.isArray(group.members) ? (group.members as Record<string, unknown>[]) : [];
  if (item === null || item === undefined) {
    if (offset < 0 || limit < 1 || limit > 100) {
      return "Invalid pagination: offset >= 0, 1 <= limit <= 100.";
    }
    const items = members.slice(offset, offset + limit).map((m, idx) => ({ item: offset + idx, ...m }));
    return JSON.stringify({
      group_id: groupId,
      count: members.length,
      offset,
      items,
      next_offset: offset + limit < members.length ? offset + limit : null,
    });
  }
  if (item < 0 || item >= members.length) {
    return "Invalid archive item.";
  }
  const ref = members[item]!;
  const row = await store.getMessage(sid, asInt(ref.seq));
  if (!row || row.send_index !== sendIndex || row.tool_call_id !== String(ref.call_id ?? "")) {
    return "Archived original is unavailable; no substitute content was generated.";
  }
  return recallOriginal(store, sid, sendIndex, row, charOffset, charLimit);
}

async function renderRecallRow(
  hit: StoredMessage,
  sourceCall: [number, Record<string, unknown>] | null,
  options: { cap: number; head: string; sessionId: string | null },
): Promise<string> {
  const blocks: string[] = [];
  if (hit.role === "tool") {
    if (!sourceCall) {
      blocks.push("Original call arguments unavailable.");
    } else {
      const [assistantSeq, tc] = sourceCall;
      const fn =
        tc.function && typeof tc.function === "object" && !Array.isArray(tc.function)
          ? (tc.function as Record<string, unknown>)
          : {};
      const name = String(fn.name ?? tc.name ?? "?");
      blocks.push(`[seq ${assistantSeq} · assistant call · ${name}]\n${String(fn.arguments ?? "")}`);
    }
  }
  const { text: rawBody, images } = distillRowContent(hit.content, hit.meta);
  const total = rawBody.length;
  const body =
    total > options.cap
      ? `${rawBody.slice(0, options.cap)} …[truncated: ${total - options.cap} more chars of ${total}]`
      : rawBody;
  const label = `[seq ${hit.seq} · ${hit.role}${hit.name ? ` · ${hit.name}` : ""}]`;
  blocks.push(`${label}\n${body}`);

  if (images.length > 0) {
    if (currentModelSeesImages() !== true) {
      const where = images
        .map((img) => `${path.basename(img.path)}${img.ref ? ` · ${img.ref}` : ""}`)
        .join("；");
      blocks.push(
        `[这一行有 ${images.length} 张图（${where}），当前模型看不了图片，没有放进上下文。` +
          "不要凭空描述它们；需要知道内容就用能看图的工具去看。]",
      );
    } else {
      const env = getRuntimeEnv();
      const queueKey = getImageQueueKey() ?? options.sessionId;
      let queued = 0;
      for (const img of images) {
        let validatedPath: string | null = null;
        if (!isLocalFileBackend(env.fileBackend)) {
          try {
            const backend = env.effectiveFileBackend;
            const target = backend.resolveTarget(img.path, env, "read");
            const st = await backend.stat(target);
            if (st?.isFile) {
              validatedPath = targetToLogicalPath(target);
            }
          } catch {
            validatedPath = null;
          }
        } else if (env.workspaceDir) {
          try {
            validatedPath = safePath(img.path, "r", env);
          } catch {
            validatedPath = null;
          }
        } else {
          try {
            const canon = canonicalizePath(img.path);
            const allowedRoots = [
              canonicalizePath(os.tmpdir()),
              ...env.readOnlyRoots,
              ...(env.homeDir ? env.homeRwAllowlist : []),
            ];
            const inAllowed = allowedRoots.some((root) => isSubpath(canon, root));
            if (inAllowed && fs.statSync(canon).isFile()) {
              validatedPath = canon;
            }
          } catch {
            validatedPath = null;
          }
        }
        if (
          validatedPath &&
          queueImageForNextRound(queueKey, {
            path: validatedPath,
            ref: img.ref,
            note: `（${options.head} 里的图，已放回你眼前）`,
          })
        ) {
          queued += 1;
        }
      }
      if (queued > 0) {
        blocks.push(
          `[${queued} 张图已放到你眼前——它们只在这一轮可见，看完就没了；还要再看就再 recall 一次。]`,
        );
      } else {
        blocks.push(
          "[这一行有图，但没能放进上下文（会话不可用或本轮排队已满）；可以按原路径使用可用的图片查看工具。]",
        );
      }
    }
  }
  return `${options.head} — original row (${total} chars):\n\n${blocks.join("\n\n")}`;
}

export async function recall(
  store: SessionStore,
  callerSid: string,
  options: {
    subSession?: string | null;
    source?: string | null;
    ids?: readonly number[] | null;
    seq?: number | null;
    id?: number | null;
    sendIndex?: number | null;
    cursor?: string | null;
    limit?: number | null;
    charOffset?: number | null;
    charLimit?: number | null;
    outputFile?: string | null;
  } = {},
): Promise<string> {
  const sourceRaw = String(options.source ?? "messages")
    .trim()
    .toLowerCase();
  if (sourceRaw !== "messages" && sourceRaw !== "projection") {
    return JSON.stringify({ status: "error", error: "source must be 'messages' or 'projection'" });
  }
  const source: "messages" | "projection" = sourceRaw;

  let targetSid = callerSid;
  try {
    const auth = await authorizeRecallSubSession(store, callerSid, options.subSession);
    if (auth.unavailable) {
      return JSON.stringify({ status: "unavailable", reason: auth.unavailable });
    }
    targetSid = auth.targetSid;
  } catch (err) {
    return JSON.stringify({ status: "error", error: err instanceof Error ? err.message : String(err) });
  }

  const limit = options.limit == null ? 20 : Math.trunc(options.limit);
  const charOffset = options.charOffset ?? 0;
  const charLimit = options.charLimit ?? 8000;
  if (limit < 1 || limit > 100 || charOffset < 0 || charLimit < 256 || charLimit > 32_000) {
    return JSON.stringify({
      status: "error",
      error: "invalid pagination (limit 1-100; char_limit 256-32000; char_offset >= 0)",
    });
  }

  const sendIndex = options.sendIndex != null ? Math.trunc(options.sendIndex) : null;
  let afterCoordinate: number | null = null;
  if (options.cursor) {
    try {
      afterCoordinate = decodeRecallCursor(options.cursor, {
        storeId: store.storeId,
        targetSid,
        source,
        sendIndex,
      });
    } catch (err) {
      return JSON.stringify({ status: "error", error: err instanceof Error ? err.message : String(err) });
    }
  }

  const idsRange = Array.isArray(options.ids) && options.ids.length === 2;
  if (idsRange && options.ids![0]! > options.ids![1]!) {
    return JSON.stringify({ status: "error", error: "ids start exceeds end" });
  }

  const normalizeRow = (r: Record<string, unknown>): Record<string, unknown> => {
    const rec: Record<string, unknown> = {
      id: asInt(r.id),
      send_index: asNullableInt(r.send_index),
    };
    if (source === "messages") {
      rec.seq = asInt(r.seq);
      rec.role = String(r.role ?? "");
      if (r.name != null) rec.name = String(r.name);
      if (r.round_index != null) rec.round_index = asInt(r.round_index);
      rec.state = String(r.state ?? "active");
      let rowMeta: Record<string, unknown> | null = null;
      if (r.meta_json != null) {
        try {
          const parsed: unknown = JSON.parse(String(r.meta_json));
          if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
            rowMeta = parsed as Record<string, unknown>;
          }
        } catch {
          rowMeta = null;
        }
      }
      rec.content = distillRowContent(r.content == null ? null : String(r.content), rowMeta).text;
      if (r.tool_calls_json != null) {
        try {
          rec.tool_calls = screenInlineMedia(JSON.parse(String(r.tool_calls_json)));
        } catch {
          // ignore
        }
      }
      if (r.tool_call_id != null) rec.tool_call_id = String(r.tool_call_id);
    } else {
      rec.kind = String(r.kind ?? "");
      rec.rendered_text = r.rendered_text == null ? null : String(screenInlineMedia(String(r.rendered_text)));
      if (r.content_json != null) {
        try {
          rec.content = screenInlineMedia(JSON.parse(String(r.content_json)));
        } catch {
          rec.content = screenInlineMedia(String(r.content_json));
        }
      }
      rec.source_seq_lo = asNullableInt(r.source_seq_lo);
      rec.source_seq_hi = asNullableInt(r.source_seq_hi);
    }
    return rec;
  };

  const coordKey = source === "projection" ? "id" : "seq";

  if (options.outputFile != null) {
    const outRaw = String(options.outputFile).trim();
    if (!outRaw) {
      return JSON.stringify({ status: "error", error: "output_file must be non-empty" });
    }
    try {
      const env = getRuntimeEnv();
      if (!isLocalFileBackend(env.fileBackend)) {
        const backend = env.effectiveFileBackend;
        const target = backend.resolveTarget(outRaw, env, "write");
        const existing = await backend.lstat(target);
        if (existing) {
          return JSON.stringify({ status: "error", error: `output_file already exists: ${outRaw}` });
        }
        const chunks: string[] = [];
        let exportedCount = 0;
        let nextAfter = afterCoordinate;
        while (true) {
          const batch = await store.historyRecords(targetSid, {
            source,
            sendIndex,
            ids: options.ids ?? null,
            idsRange,
            id: options.id ?? null,
            seq: options.seq ?? null,
            afterCoordinate: nextAfter,
            limit: 500,
          });
          if (batch.length === 0) break;
          chunks.push(`${batch.map((r) => JSON.stringify(normalizeRow(r))).join("\n")}\n`);
          exportedCount += batch.length;
          nextAfter = asInt(batch[batch.length - 1]![coordKey]);
          if (batch.length < 500) break;
        }
        await backend.writeBytes(target, Buffer.from(chunks.join(""), "utf8"), {
          mode: 0o600,
          mkdirp: true,
        });
        return JSON.stringify({
          status: "exported",
          source,
          path: outRaw,
          records: exportedCount,
        });
      }
      const targetPath = safePath(outRaw, "w", env);
      const rawLexical = path.resolve(env.requireWorkspaceDir(), outRaw);
      try {
        fs.lstatSync(rawLexical);
        return JSON.stringify({ status: "error", error: `output_file already exists: ${outRaw}` });
      } catch {
        // does not exist yet (not even as a dangling symlink)
      }
      fs.mkdirSync(path.dirname(targetPath), { recursive: true });
      // Refuse to overwrite existing files or symlinks (atomic O_CREAT | O_EXCL via 'wx')
      const fd = fs.openSync(targetPath, "wx", 0o600);
      let exportedCount = 0;
      try {
        let nextAfter = afterCoordinate;
        while (true) {
          const batch = await store.historyRecords(targetSid, {
            source,
            sendIndex,
            ids: options.ids ?? null,
            idsRange,
            id: options.id ?? null,
            seq: options.seq ?? null,
            afterCoordinate: nextAfter,
            limit: 500,
          });
          if (batch.length === 0) break;
          const chunk = `${batch.map((r) => JSON.stringify(normalizeRow(r))).join("\n")}\n`;
          fs.writeSync(fd, chunk, undefined, "utf8");
          exportedCount += batch.length;
          nextAfter = asInt(batch[batch.length - 1]![coordKey]);
          if (batch.length < 500) break;
        }
      } finally {
        fs.closeSync(fd);
      }
      return JSON.stringify({
        status: "exported",
        source,
        path: outRaw,
        records: exportedCount,
      });
    } catch (err) {
      const code = (err as NodeJS.ErrnoException | null)?.code;
      if (code === "EEXIST") {
        return JSON.stringify({ status: "error", error: `output_file already exists: ${outRaw}` });
      }
      const msg = err instanceof RuntimeEnvError || err instanceof Error ? err.message : String(err);
      return JSON.stringify({ status: "error", error: msg });
    }
  }

  const rows = await store.historyRecords(targetSid, {
    source,
    sendIndex,
    ids: options.ids ?? null,
    idsRange,
    id: options.id ?? null,
    seq: options.seq ?? null,
    afterCoordinate,
    limit: limit + 1,
  });

  const hasMore = rows.length > limit;
  const pageRows = rows.slice(0, limit);
  const normalized = pageRows.map(normalizeRow);

  // Fit records within charOffset/charLimit envelope
  const jsonPayload = JSON.stringify({
    status: normalized.length > 0 ? "ok" : "unavailable",
    source,
    session_id: targetSid,
    records: normalized,
    next_cursor:
      hasMore && pageRows.length > 0
        ? encodeRecallCursor({
            storeId: store.storeId,
            targetSid,
            source,
            sendIndex,
            afterCoordinate: asInt(pageRows[pageRows.length - 1]![coordKey]),
          })
        : null,
  });

  if (charOffset === 0 && jsonPayload.length <= charLimit) {
    return jsonPayload;
  }
  const end = Math.min(jsonPayload.length, charOffset + charLimit);
  return JSON.stringify({
    status: "paged",
    source,
    session_id: targetSid,
    total_chars: jsonPayload.length,
    char_offset: charOffset,
    text: jsonPayload.slice(charOffset, end),
    next_char_offset: end < jsonPayload.length ? end : null,
  });
}

export async function runRecallSend(args: {
  send_index?: number | null;
  seq?: number | null;
  sub_session?: string | null;
  source?: string | null;
  ids?: number[] | null;
  id?: number | null;
  cursor?: string | null;
  output_file?: string | null;
  group_id?: string | null;
  offset?: number | null;
  limit?: number | null;
  item?: number | null;
  char_offset?: number | null;
  char_limit?: number | null;
}): Promise<string> {
  const ctx = getToolRuntimeContext({ required: true });
  const store = ctx.store!;
  const callerSid = ctx.sessionId!;
  const source = args.source ?? "messages";
  const limit = args.limit ?? 20;
  const offset = args.offset ?? 0;

  if (
    args.group_id != null &&
    (source !== "messages" ||
      args.ids != null ||
      args.id != null ||
      args.cursor != null ||
      args.output_file != null)
  ) {
    return "Error: group_id requires messages/send_index; use record ids for export or projection.";
  }

  if (
    args.group_id == null &&
    (args.sub_session != null ||
      source !== "messages" ||
      args.ids != null ||
      args.id != null ||
      args.send_index == null ||
      args.cursor != null ||
      args.output_file != null)
  ) {
    return recall(store, callerSid, {
      subSession: args.sub_session,
      source,
      ids: args.ids,
      seq: args.seq,
      id: args.id,
      sendIndex: args.send_index,
      cursor: args.cursor,
      limit,
      charOffset: args.char_offset,
      charLimit: args.char_limit,
      outputFile: args.output_file,
    });
  }

  let targetSid = callerSid;
  if (args.sub_session != null) {
    try {
      const auth = await authorizeRecallSubSession(store, callerSid, args.sub_session);
      if (auth.unavailable) {
        return JSON.stringify({ status: "unavailable", reason: auth.unavailable });
      }
      targetSid = auth.targetSid;
    } catch (err) {
      return JSON.stringify({ status: "error", error: err instanceof Error ? err.message : String(err) });
    }
  }

  const charOffset = args.char_offset ?? 0;
  const charLimit = args.char_limit ?? 8000;
  if (charOffset < 0 || charLimit < 256 || charLimit > 32_000 || limit < 1 || limit > 100) {
    return "Error: invalid pagination (limit 1–100; char_limit 256–32000; offset >= 0).";
  }

  const target = Number(args.send_index);
  if (!Number.isInteger(target) || target < 1) {
    return `Invalid send_index: ${String(args.send_index)} (expected an integer).`;
  }

  if (args.group_id != null) {
    return recallGroup(
      store,
      targetSid,
      target,
      String(args.group_id),
      offset,
      limit,
      args.item ?? null,
      charOffset,
      charLimit,
    );
  }

  if (args.seq != null) {
    const want = Number(args.seq);
    if (!Number.isInteger(want) || want < 1) {
      return `Invalid seq: ${String(args.seq)} (expected an integer).`;
    }
    const hit = await store.getMessage(targetSid, want);
    if (!hit || hit.send_index !== target) {
      const bounds = await store.historyBounds(targetSid, { sendIndex: target });
      if (!bounds) {
        return `No messages found for send #${target} in this session.`;
      }
      const [lo, hi] = bounds;
      return (
        `No row seq ${want} in send #${target} (its rows span seq ${lo}–${hi}). ` +
        "Use the exact «sS» coordinate from the summary line, or omit seq to list the whole send."
      );
    }
    if (charOffset > 0) {
      return recallOriginal(store, targetSid, target, hit, charOffset, charLimit);
    }
    const src = await originalCall(store, targetSid, target, hit);
    return await renderRecallRow(hit, src, {
      cap: Math.min(charLimit, RECALL_SEND_ROW_CHARS),
      head: `send #${target} · seq ${want}`,
      sessionId: targetSid,
    });
  }

  const rawRows = await store.historyRecords(targetSid, {
    source: "messages",
    sendIndex: target,
    limit: limit + 1,
  });
  if (rawRows.length === 0) {
    return `No messages found for send #${target} in this session.`;
  }
  const totalRawChars = rawRows.reduce((acc, r) => acc + String(r.content ?? "").length, 0);
  if (rawRows.length > limit || totalRawChars > charLimit) {
    return recall(store, callerSid, {
      subSession: args.sub_session,
      source: "messages",
      sendIndex: target,
      limit,
      charLimit,
    });
  }

  const rows: StoredMessage[] = rawRows.map((r) => ({
    id: asInt(r.id),
    session_id: String(r.session_id),
    seq: asInt(r.seq),
    role: String(r.role),
    name: r.name == null ? null : String(r.name),
    content: r.content == null ? null : String(r.content),
    tool_calls: r.tool_calls_json
      ? (JSON.parse(String(r.tool_calls_json)) as Record<string, unknown>[])
      : null,
    tool_call_id: r.tool_call_id == null ? null : String(r.tool_call_id),
    round_index: asNullableInt(r.round_index),
    state: String(r.state),
    meta: r.meta_json ? (JSON.parse(String(r.meta_json)) as Record<string, unknown>) : {},
    send_index: asNullableInt(r.send_index),
    created_at: asInt(r.created_at),
  }));

  const tcName = (tc: Record<string, unknown>): string => {
    const fn =
      tc.function && typeof tc.function === "object" && !Array.isArray(tc.function)
        ? (tc.function as Record<string, unknown>)
        : null;
    return String(fn?.name ?? tc.name ?? "?");
  };

  const bodies = rows.map((r) => distillRowContent(r.content, r.meta).text);
  let cap = RECALL_SEND_CONTENT_CHARS;
  if (bodies.reduce((acc, b) => acc + Math.min(b.length, cap), 0) > RECALL_SEND_TOTAL_CHARS) {
    cap = Math.max(RECALL_SEND_MIN_ROW_CHARS, Math.floor(RECALL_SEND_TOTAL_CHARS / Math.max(1, rows.length)));
  }

  const blocks: string[] = [];
  let trimmed = 0;
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i]!;
    let body = bodies[i]!;
    const suffix =
      r.tool_calls && r.tool_calls.length > 0 ? `[tool_calls: ${r.tool_calls.map(tcName).join(", ")}]` : "";
    const full = body.length;
    if (full > cap) {
      trimmed += 1;
      body =
        body.slice(0, cap) +
        ` …[truncated: ${full} chars — recall_send(send_index=${target}, seq=${r.seq}) for the original]`;
    }
    if (suffix) {
      body = body ? `${body}\n${suffix}` : suffix;
    }
    let head = `[seq ${r.seq} · ${r.role}`;
    if (r.name) head += ` · ${r.name}`;
    if (r.round_index !== null) head += ` · round ${r.round_index}`;
    head += "]";
    blocks.push(`${head}\n${body}`);
  }

  let header = `send #${target} — ${rows.length} message(s)`;
  if (trimmed > 0) {
    header +=
      `; ${trimmed} body(ies) trimmed to ${cap} chars to keep this listing small. ` +
      `This is a MAP — for one original, call recall_send(send_index=${target}, seq=S) ` +
      "with the seq you want (returns that row in full).";
  }
  return `${header}:\n\n${blocks.join("\n\n")}`;
}
