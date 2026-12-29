import type { LLMMessage } from "../llm/types.js";
import { nowSql } from "../store/db.js";
import type { SessionStore } from "../store/session_store.js";

export interface RuntimeProjectorContext {
  store: SessionStore;
  sessionId: string;
  roundIndex: number;
}

/**
 * Projects persisted `session_runtime_state` into transient LLM messages (never persisted
 * to `messages`). Opt-in per loop so plain sends perform 0 `session_runtime_state` SQL.
 */
export interface RuntimeProjector {
  project(ctx: RuntimeProjectorContext): Promise<LLMMessage[]>;
}

export class TodoRuntimeProjector implements RuntimeProjector {
  readonly stateKey: string;

  constructor(stateKey = "todo") {
    this.stateKey = stateKey;
  }

  async project(ctx: RuntimeProjectorContext): Promise<LLMMessage[]> {
    const todoState = await ctx.store.getRuntimeState<Record<string, unknown>>(ctx.sessionId, this.stateKey);
    const rendered = todoState && typeof todoState.rendered === "string" ? todoState.rendered : null;
    if (!rendered?.trim()) return [];
    return [
      {
        role: "user",
        name: "runtime_todo_state",
        content: `<current_todos>\n${rendered}\n</current_todos>`,
      },
    ];
  }
}

export interface BlackboardEntry {
  id: number;
  text: string;
  kind: string;
  status: string | null;
  author: string | null;
  created_at: string;
  updated_at: string;
}

export class BlackboardError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "BlackboardError";
  }
}

export const BLACKBOARD_OWNER_PREFIX = "blackboard:";
const BOARD_STATE_KEY = "shared:board";

interface BlackboardDoc {
  version: number;
  next_id: number;
  entries: BlackboardEntry[];
}

export function renderBlackboardEntries(entries: readonly BlackboardEntry[], header?: string): string {
  if (entries.length === 0) return "";
  const body = entries
    .map((e) => {
      const tag = e.status ? `${e.kind}·${e.status}` : e.kind;
      const who = e.author ? ` (${e.author})` : "";
      return `- #${e.id} [${tag}]${who} ${e.text}`;
    })
    .join("\n");
  return header ? `${header}\n${body}` : body;
}

export class StoreBlackboard {
  private readonly store: SessionStore;
  private readonly maxEntries: number;
  private readonly maxTextLen: number;

  constructor(store: SessionStore, options: { maxEntries?: number; maxTextLen?: number } = {}) {
    this.store = store;
    this.maxEntries = options.maxEntries ?? 60;
    this.maxTextLen = options.maxTextLen ?? 2000;
  }

  private owner(boardId: string): string {
    if (!boardId) throw new BlackboardError("board_id is required");
    return `${BLACKBOARD_OWNER_PREFIX}${boardId}`;
  }

  private async edit<T>(boardId: string, fn: (doc: BlackboardDoc) => T): Promise<T> {
    const owner = this.owner(boardId);
    const table = this.store.t.session_runtime_state;
    const now = nowSql(this.store.db.dialect);
    const emptyJson = JSON.stringify({ version: 1, next_id: 1, entries: [] });

    return this.store.db.transaction(async (tx) => {
      if (tx.dialect === "mysql") {
        await tx.execute(
          `INSERT IGNORE INTO ${table} (session_id,state_key,value_json,updated_at) VALUES (?,?,?,${now})`,
          [owner, BOARD_STATE_KEY, emptyJson],
        );
      } else if (tx.dialect === "postgres") {
        await tx.execute(
          `INSERT INTO ${table} (session_id,state_key,value_json,updated_at) VALUES (?,?,?,${now}) ` +
            "ON CONFLICT (session_id,state_key) DO NOTHING",
          [owner, BOARD_STATE_KEY, emptyJson],
        );
      } else {
        await tx.execute(
          `INSERT OR IGNORE INTO ${table} (session_id,state_key,value_json,updated_at) VALUES (?,?,?,${now})`,
          [owner, BOARD_STATE_KEY, emptyJson],
        );
      }
      const forUpdate = tx.dialect === "sqlite" ? "" : " FOR UPDATE";
      const row = await tx.fetchone(
        `SELECT value_json FROM ${table} WHERE session_id=? AND state_key=?${forUpdate}`,
        [owner, BOARD_STATE_KEY],
      );
      const doc: BlackboardDoc = row?.value_json
        ? (JSON.parse(String(row.value_json)) as BlackboardDoc)
        : { version: 1, next_id: 1, entries: [] };
      const out = fn(doc);
      await tx.execute(
        `UPDATE ${table} SET value_json=?,updated_at=${now} WHERE session_id=? AND state_key=?`,
        [JSON.stringify(doc), owner, BOARD_STATE_KEY],
      );
      return out;
    });
  }

  async read(boardId: string): Promise<BlackboardEntry[]> {
    const doc = await this.store.getRuntimeState<BlackboardDoc>(this.owner(boardId), BOARD_STATE_KEY);
    return doc?.entries ? [...doc.entries] : [];
  }

  async post(
    boardId: string,
    options: { text: string; kind?: string; status?: string | null; author?: string | null },
  ): Promise<BlackboardEntry> {
    const body = options.text.trim().slice(0, this.maxTextLen);
    if (!body) throw new BlackboardError("text is required");
    return this.edit(boardId, (doc) => {
      if (doc.entries.length >= this.maxEntries) {
        throw new BlackboardError(`board is full (${this.maxEntries} entries)`);
      }
      const id = doc.next_id || 1;
      doc.next_id = id + 1;
      const nowIso = new Date().toISOString().replace(/\.\d{3}Z$/, "Z");
      const entry: BlackboardEntry = {
        id,
        text: body,
        kind: options.kind ?? "note",
        status: options.status ?? null,
        author: options.author ?? null,
        created_at: nowIso,
        updated_at: nowIso,
      };
      doc.entries.push(entry);
      return entry;
    });
  }

  async update(
    boardId: string,
    entryId: number,
    options: { text?: string; status?: string | null },
  ): Promise<BlackboardEntry> {
    if (options.text === undefined && options.status === undefined) {
      throw new BlackboardError("nothing to update: provide text and/or status");
    }
    return this.edit(boardId, (doc) => {
      const entry = doc.entries.find((e) => e.id === entryId);
      if (!entry) throw new BlackboardError(`no board entry with id #${entryId}`);
      if (options.text !== undefined) {
        const body = options.text.trim().slice(0, this.maxTextLen);
        if (!body) throw new BlackboardError("text cannot be empty");
        entry.text = body;
      }
      if (options.status !== undefined) {
        entry.status = options.status;
      }
      entry.updated_at = new Date().toISOString().replace(/\.\d{3}Z$/, "Z");
      return { ...entry };
    });
  }

  async remove(boardId: string, entryId: number): Promise<boolean> {
    return this.edit(boardId, (doc) => {
      const idx = doc.entries.findIndex((e) => e.id === entryId);
      if (idx === -1) throw new BlackboardError(`no board entry with id #${entryId}`);
      doc.entries.splice(idx, 1);
      return true;
    });
  }

  async delete(boardId: string): Promise<void> {
    await this.store.deleteRuntimeState(this.owner(boardId), BOARD_STATE_KEY);
  }
}

export class BlackboardRuntimeProjector implements RuntimeProjector {
  readonly boardId: string;
  readonly header?: string;

  constructor(boardId: string, options: { header?: string } = {}) {
    this.boardId = boardId;
    this.header = options.header;
  }

  async project(ctx: RuntimeProjectorContext): Promise<LLMMessage[]> {
    const board = new StoreBlackboard(ctx.store);
    const entries = await board.read(this.boardId);
    const rendered = renderBlackboardEntries(entries, this.header);
    if (!rendered.trim()) return [];
    return [
      {
        role: "user",
        name: "runtime_blackboard_state",
        content: `<shared_blackboard>\n${rendered}\n</shared_blackboard>`,
      },
    ];
  }
}
