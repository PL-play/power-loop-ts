import type { MemoryProvider, MemorySnapshot } from "../core/memory.js";
import { getToolRuntimeContext, type ToolDefinition } from "../core/tools.js";
import type { LLMMessage } from "../llm/types.js";
import type { NoteRow, SessionStore } from "../store/session_store.js";

export const NOTE_MIN_TTL_MINUTES = 1;
export const NOTE_MAX_TTL_MINUTES = 30 * 24 * 60; // 43200 (30 days)

export interface NotesPolicy {
  readonly maxNotes: number;
  readonly maxNoteChars: number;
  readonly injectMaxChars: number;
  readonly eviction: "reject" | "fifo";
}

export const DEFAULT_NOTES_POLICY: NotesPolicy = Object.freeze({
  maxNotes: 50,
  maxNoteChars: 1000,
  injectMaxChars: 8000,
  eviction: "reject",
});

export class NotesFullError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "NotesFullError";
  }
}

export const NOTE_DEFINITION: ToolDefinition = {
  name: "note",
  description:
    "Manage durable per-session notes that survive context compaction (action: 'add' | 'update' | 'delete' | 'list'). " +
    "Supports semantic key upsert, pinned notes (protected from eviction/budget elision), and optional ttl_minutes expiry.",
  inputSchema: {
    type: "object",
    properties: {
      action: {
        type: "string",
        enum: ["add", "update", "delete", "list"],
        description: "Note operation.",
      },
      note_id: {
        type: "integer",
        description: "Note ID for update/delete.",
      },
      content: {
        type: "string",
        description: "Concise durable fact to remember (max 1000 chars by default).",
      },
      pinned: {
        type: "boolean",
        description: "Pin note so it is never evicted and always survives recall budget.",
      },
      key: {
        type: "string",
        description: "Optional semantic key for in-place upsert / keyed update / keyed delete.",
      },
      ttl_minutes: {
        type: "integer",
        minimum: 0,
        maximum: NOTE_MAX_TTL_MINUTES,
        description: "Optional expiry in minutes (1..43200; pass 0 on update to clear expiry).",
      },
    },
    required: ["action"],
  },
  requiredParams: ["action"],
};

function computeExpiresAt(
  ttlMinutes: number | null | undefined,
  options: { allowZeroClear: boolean },
): number | null | undefined {
  if (ttlMinutes === undefined || ttlMinutes === null) return undefined;
  if (typeof ttlMinutes === "boolean" || !Number.isInteger(ttlMinutes)) {
    throw new Error("ttl_minutes must be an integer");
  }
  if (ttlMinutes === 0) {
    if (options.allowZeroClear) return null;
    throw new Error(`ttl_minutes must be between ${NOTE_MIN_TTL_MINUTES} and ${NOTE_MAX_TTL_MINUTES}`);
  }
  if (ttlMinutes < NOTE_MIN_TTL_MINUTES || ttlMinutes > NOTE_MAX_TTL_MINUTES) {
    throw new Error(`ttl_minutes must be between ${NOTE_MIN_TTL_MINUTES} and ${NOTE_MAX_TTL_MINUTES}`);
  }
  return Date.now() + ttlMinutes * 60_000;
}

export async function addNoteChecked(
  store: SessionStore,
  sessionId: string,
  content: string,
  options: {
    pinned?: boolean;
    key?: string | null;
    ttlMinutes?: number | null;
    policy?: NotesPolicy;
    ownerEpoch?: number | null;
  } = {},
): Promise<NoteRow> {
  const policy = options.policy ?? DEFAULT_NOTES_POLICY;
  const trimmed = String(content ?? "").trim();
  if (!trimmed) {
    throw new Error("note content is empty");
  }
  if (trimmed.length > policy.maxNoteChars) {
    throw new Error(`note too long (${trimmed.length} chars > ${policy.maxNoteChars})`);
  }
  const expiresAt = computeExpiresAt(options.ttlMinutes, { allowZeroClear: false }) ?? null;
  const normKey = typeof options.key === "string" && options.key.trim() ? options.key.trim() : null;

  const existing = await store.listNotes(sessionId);
  const isUpsert = normKey !== null && existing.some((n) => n.key === normKey);

  if (!isUpsert && existing.length >= policy.maxNotes) {
    if (policy.eviction === "fifo") {
      const unpinned = existing.filter((n) => !n.pinned);
      if (unpinned.length === 0) {
        throw new NotesFullError(
          `notes full (${existing.length}/${policy.maxNotes}) and all existing notes are pinned — unpin or delete one first`,
        );
      }
      await store.deleteNote(sessionId, unpinned[0]!.note_id, { ownerEpoch: options.ownerEpoch ?? null });
    } else {
      throw new NotesFullError(
        `notes full (${existing.length}/${policy.maxNotes}) — consolidate or delete an old note first`,
      );
    }
  }

  return store.addNote(sessionId, trimmed, {
    pinned: Boolean(options.pinned),
    key: normKey,
    expiresAt,
    ownerEpoch: options.ownerEpoch ?? null,
  });
}

export async function updateNoteChecked(
  store: SessionStore,
  sessionId: string,
  noteId: number,
  options: {
    content?: string | null;
    pinned?: boolean | null;
    key?: string | null;
    ttlMinutes?: number | null;
    policy?: NotesPolicy;
    ownerEpoch?: number | null;
  } = {},
): Promise<void> {
  const policy = options.policy ?? DEFAULT_NOTES_POLICY;
  let nextContent: string | undefined;
  if (options.content !== undefined && options.content !== null) {
    nextContent = String(options.content).trim();
    if (!nextContent) {
      throw new Error("note content is empty; use note(action=delete) to remove a note");
    }
    if (nextContent.length > policy.maxNoteChars) {
      throw new Error(`note too long (${nextContent.length} chars > ${policy.maxNoteChars})`);
    }
  }
  if (
    nextContent === undefined &&
    options.pinned == null &&
    options.key === undefined &&
    options.ttlMinutes == null
  ) {
    throw new Error("nothing to update — pass content, pinned, key, and/or ttl_minutes");
  }
  const expiresAt = computeExpiresAt(options.ttlMinutes, { allowZeroClear: true });
  const ok = await store.updateNote(sessionId, noteId, {
    content: nextContent,
    pinned: options.pinned ?? undefined,
    key: options.key,
    expiresAt,
    ownerEpoch: options.ownerEpoch ?? null,
  });
  if (!ok) {
    throw new Error(`note #${noteId} does not exist`);
  }
}

export function renderNotes(
  notes: readonly NoteRow[],
  options: { policy?: NotesPolicy; nowMs?: number } = {},
): string {
  if (notes.length === 0) return "";
  const policy = options.policy ?? DEFAULT_NOTES_POLICY;
  const now = options.nowMs ?? Date.now();
  const pinned = notes.filter((n) => n.pinned);
  const unpinned = notes.filter((n) => !n.pinned);

  const formatLine = (n: NoteRow): string => {
    const tags: string[] = [];
    if (n.pinned) tags.push("[pinned]");
    if (n.key) tags.push(`[key=${n.key}]`);
    if (n.expires_at !== null) {
      const remM = Math.max(1, Math.floor((n.expires_at - now + 59_999) / 60_000));
      tags.push(`[ttl=${remM}m]`);
    }
    const prefixTags = tags.length > 0 ? ` ${tags.join(" ")}` : "";
    return `#${n.note_id}${prefixTags} ${n.content}`;
  };

  const budget = policy.injectMaxChars;
  let used = 0;
  for (const n of pinned) {
    used += formatLine(n).length + 1;
  }
  const keptUnpinned: NoteRow[] = [];
  for (let i = unpinned.length - 1; i >= 0; i--) {
    const n = unpinned[i]!;
    const cost = formatLine(n).length + 1;
    if (used + cost > budget) break;
    keptUnpinned.push(n);
    used += cost;
  }
  keptUnpinned.reverse();
  const hidden = unpinned.length - keptUnpinned.length;

  const shown = [...pinned, ...keptUnpinned].sort((a, b) => a.note_id - b.note_id);
  const lines = [
    "YOUR NOTES (persistent memory you maintain with the note tool; survives context compaction):",
    ...shown.map(formatLine),
  ];
  if (hidden > 0) {
    lines.push(`(… ${hidden} older note(s) hidden by budget — consolidate or delete)`);
  }
  return lines.join("\n");
}

/**
 * `MemoryProvider` that injects the session's durable notes every send.
 * `remember()` is a no-op because notes are mutated in real time via the `note` tool.
 */
export class NoteMemory implements MemoryProvider {
  private readonly store: SessionStore;
  private readonly policy: NotesPolicy;

  constructor(store: SessionStore, options: { policy?: NotesPolicy } = {}) {
    this.store = store;
    this.policy = options.policy ?? DEFAULT_NOTES_POLICY;
  }

  async recall(params: {
    messages: readonly LLMMessage[];
    sessionId: string | null;
    budgetTokens: number;
  }): Promise<LLMMessage[]> {
    if (!params.sessionId) return [];
    const notes = await this.store.listNotes(params.sessionId);
    const text = renderNotes(notes, { policy: this.policy });
    if (!text) return [];
    return [{ role: "system", name: "memory_notes", content: text }];
  }

  async remember(_params: { snapshot: MemorySnapshot; sessionId: string | null }): Promise<void> {
    // Notes are persisted eagerly via `note` tool calls.
  }
}

function tagStr(rowKey: string | null, ttlM: number | null | undefined): string {
  const parts: string[] = [];
  if (rowKey) parts.push(`[key=${rowKey}]`);
  if (ttlM != null && ttlM > 0) parts.push(`[ttl=${ttlM}m]`);
  return parts.length > 0 ? ` ${parts.join(" ")}` : "";
}

export async function runNote(args: {
  action: string;
  note_id?: number | null;
  content?: string | null;
  pinned?: boolean | null;
  key?: string | null;
  ttl_minutes?: number | null;
}): Promise<string> {
  const operation = String(args.action ?? "")
    .trim()
    .toLowerCase();
  const ctx = getToolRuntimeContext({ required: true });
  const store = ctx.store!;
  const sid = ctx.sessionId!;
  const policy = ctx.config?.notesPolicy ?? DEFAULT_NOTES_POLICY;
  const ownerEpoch = ctx.ownerEpoch ?? null;

  if (operation === "add") {
    if (args.content === undefined || args.content === null) {
      throw new Error("note action=add requires content");
    }
    const row = await addNoteChecked(store, sid, args.content, {
      pinned: Boolean(args.pinned),
      key: args.key,
      ttlMinutes: args.ttl_minutes,
      policy,
      ownerEpoch,
    });
    const count = await store.countNotes(sid);
    return `noted as #${row.note_id}${tagStr(row.key, args.ttl_minutes)} (${count}/${policy.maxNotes} notes used)`;
  }

  if (operation === "update") {
    if (args.note_id == null && typeof args.key === "string" && args.key.trim()) {
      const normK = args.key.trim();
      const existing = (await store.listNotes(sid)).find((n) => n.key === normK) ?? null;
      if (existing) {
        await updateNoteChecked(store, sid, existing.note_id, {
          content: args.content,
          pinned: args.pinned,
          ttlMinutes: args.ttl_minutes,
          policy,
          ownerEpoch,
        });
        return `note #${existing.note_id}${tagStr(existing.key, args.ttl_minutes)} updated`;
      }
      if (!String(args.content ?? "").trim()) {
        throw new Error(`note with key '${normK}' does not exist; pass content to create it`);
      }
      const row = await addNoteChecked(store, sid, String(args.content), {
        pinned: Boolean(args.pinned),
        key: normK,
        ttlMinutes: args.ttl_minutes,
        policy,
        ownerEpoch,
      });
      const count = await store.countNotes(sid);
      return `noted as #${row.note_id}${tagStr(row.key, args.ttl_minutes)} (${count}/${policy.maxNotes} notes used)`;
    }
    if (args.note_id == null) {
      if (!String(args.content ?? "").trim()) {
        throw new Error(
          "note action=update without note_id or key needs content (or use action=list to find the #id)",
        );
      }
      const row = await addNoteChecked(store, sid, String(args.content), {
        pinned: Boolean(args.pinned),
        key: args.key,
        ttlMinutes: args.ttl_minutes,
        policy,
        ownerEpoch,
      });
      const count = await store.countNotes(sid);
      return (
        `warning: update had no note_id, so this was recorded as a NEW note #${row.note_id} ` +
        `(${count}/${policy.maxNotes} used). Pass note_id=#${row.note_id} or a semantic key to update in-place; ` +
        "if you meant an older note, list notes, update that one and delete this duplicate."
      );
    }
    const noteId = Math.trunc(args.note_id);
    // Preserve existing note key when `key` is omitted or JSON-schema `null`; only explicit empty string clears.
    const keyPatch = args.key === null ? undefined : args.key;
    await updateNoteChecked(store, sid, noteId, {
      content: args.content,
      pinned: args.pinned,
      key: keyPatch,
      ttlMinutes: args.ttl_minutes,
      policy,
      ownerEpoch,
    });
    const normK = typeof args.key === "string" && args.key.trim() ? args.key.trim() : null;
    return `note #${noteId}${tagStr(normK, args.ttl_minutes)} updated`;
  }

  if (operation === "delete") {
    if (args.note_id == null && typeof args.key === "string" && args.key.trim()) {
      const deleted = await store.deleteNoteByKey(sid, args.key, { ownerEpoch });
      if (!deleted) {
        throw new Error(`note with key '${args.key.trim()}' does not exist`);
      }
      const rem = await store.countNotes(sid);
      return `note #${deleted.note_id} [key=${deleted.key}] deleted (${rem} remaining)`;
    }
    if (args.note_id == null) {
      throw new Error("note action=delete requires note_id or key");
    }
    const noteId = Math.trunc(args.note_id);
    if (!(await store.deleteNote(sid, noteId, { ownerEpoch }))) {
      throw new Error(`note #${noteId} does not exist`);
    }
    const rem = await store.countNotes(sid);
    return `note #${noteId} deleted (${rem} remaining)`;
  }

  if (operation === "list") {
    const notes = await store.listNotes(sid);
    if (notes.length === 0) {
      return "(no notes yet — use note(action=add, key=..., content=...) to remember durable facts)";
    }
    return renderNotes(notes, { policy });
  }

  throw new Error("note action must be one of: add, update, delete, list");
}
