import {
  type BlackboardEntry,
  BlackboardError,
  renderBlackboardEntries,
  StoreBlackboard,
} from "../core/runtime_projector.js";
import type { ToolDefinition, ToolRegistry } from "../core/tools.js";
import { getRuntimeEnv } from "./env.js";

export interface BlackboardLike {
  post(
    boardId: string,
    options: { text: string; kind?: string; status?: string | null; author?: string | null },
  ): Promise<BlackboardEntry> | BlackboardEntry;

  read(boardId: string): Promise<BlackboardEntry[]> | BlackboardEntry[];

  update(
    boardId: string,
    entryId: number,
    options: { text?: string; status?: string | null },
  ): Promise<BlackboardEntry> | BlackboardEntry;

  remove(boardId: string, entryId: number): Promise<boolean> | boolean;
}

export class InMemoryBlackboard implements BlackboardLike {
  private readonly boards = new Map<string, { nextId: number; entries: BlackboardEntry[] }>();
  private readonly maxEntries: number;
  private readonly maxTextLen: number;

  constructor(options: { maxEntries?: number; maxTextLen?: number } = {}) {
    this.maxEntries = options.maxEntries ?? 60;
    this.maxTextLen = options.maxTextLen ?? 2000;
  }

  private getBoard(boardId: string): { nextId: number; entries: BlackboardEntry[] } {
    if (!boardId) throw new BlackboardError("board_id is required");
    let board = this.boards.get(boardId);
    if (!board) {
      board = { nextId: 1, entries: [] };
      this.boards.set(boardId, board);
    }
    return board;
  }

  read(boardId: string): BlackboardEntry[] {
    const board = this.boards.get(boardId);
    return board ? board.entries.map((e) => ({ ...e })) : [];
  }

  post(
    boardId: string,
    options: { text: string; kind?: string; status?: string | null; author?: string | null },
  ): BlackboardEntry {
    const body = options.text.trim().slice(0, this.maxTextLen);
    if (!body) throw new BlackboardError("text is required");
    const board = this.getBoard(boardId);
    if (board.entries.length >= this.maxEntries) {
      throw new BlackboardError(`board is full (${this.maxEntries} entries)`);
    }
    const id = board.nextId;
    board.nextId += 1;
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
    board.entries.push(entry);
    return { ...entry };
  }

  update(
    boardId: string,
    entryId: number,
    options: { text?: string; status?: string | null },
  ): BlackboardEntry {
    if (options.text === undefined && options.status === undefined) {
      throw new BlackboardError("nothing to update: provide text and/or status");
    }
    const board = this.getBoard(boardId);
    const entry = board.entries.find((e) => e.id === entryId);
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
  }

  remove(boardId: string, entryId: number): boolean {
    const board = this.getBoard(boardId);
    const idx = board.entries.findIndex((e) => e.id === entryId);
    if (idx === -1) throw new BlackboardError(`no board entry with id #${entryId}`);
    board.entries.splice(idx, 1);
    return true;
  }
}

export const BOARD_TOOL_DEFINITION: ToolDefinition = {
  name: "board",
  description:
    "Read or write shared blackboard entries visible across collaborating agents (action: 'post' | 'read' | 'update' | 'remove').",
  asyncCapable: ["read"],
  inputSchema: {
    type: "object",
    properties: {
      action: {
        type: "string",
        enum: ["post", "read", "update", "remove"],
        description: "Blackboard operation.",
      },
      entry_id: {
        type: "integer",
        minimum: 1,
        description: "Entry ID (#N) for update/remove.",
      },
      text: {
        type: "string",
        description: "Entry text (required for post; optional for update).",
      },
      kind: {
        type: "string",
        description: "Optional entry kind/category (default 'note').",
      },
      status: {
        type: "string",
        description: "Optional status tag (e.g., 'open', 'done', 'blocked').",
      },
      author: {
        type: "string",
        description: "Optional author label.",
      },
    },
    required: ["action"],
  },
  requiredParams: ["action"],
};

function resolveBlackboard(explicit?: { blackboard?: BlackboardLike | null; blackboardId?: string | null }): {
  board: BlackboardLike;
  boardId: string;
} {
  const env = getRuntimeEnv();
  const board = (explicit?.blackboard ?? env.blackboard) as BlackboardLike | null;
  if (!board || typeof board.post !== "function" || typeof board.read !== "function") {
    throw new BlackboardError("Blackboard is not configured in RuntimeEnv.");
  }
  const boardId = (explicit?.blackboardId ?? env.blackboardId ?? "default").trim() || "default";
  return { board, boardId };
}

export async function runBoard(
  args: {
    action: string;
    entry_id?: number | null;
    text?: string | null;
    kind?: string | null;
    status?: string | null;
    author?: string | null;
  },
  explicit?: { blackboard?: BlackboardLike | null; blackboardId?: string | null },
): Promise<string> {
  const { board, boardId } = resolveBlackboard(explicit);
  const action = String(args.action ?? "")
    .trim()
    .toLowerCase();

  if (action === "post") {
    const text = String(args.text ?? "").trim();
    if (!text) throw new BlackboardError("board action=post requires text");
    const entry = await board.post(boardId, {
      text,
      kind: args.kind ?? undefined,
      status: args.status ?? null,
      author: args.author ?? null,
    });
    return `Posted #${entry.id} [${entry.kind}${entry.status ? `·${entry.status}` : ""}]: ${entry.text}`;
  }

  if (action === "read") {
    const entries = await board.read(boardId);
    if (entries.length === 0) {
      return "Blackboard is empty.";
    }
    return renderBlackboardEntries(entries, `Blackboard (${boardId}, ${entries.length} entries):`);
  }

  if (action === "update") {
    if (args.entry_id == null) {
      throw new BlackboardError("board action=update requires entry_id");
    }
    const entryId = Math.trunc(args.entry_id);
    const updated = await board.update(boardId, entryId, {
      text: args.text ?? undefined,
      status: args.status === undefined ? undefined : args.status,
    });
    return `Updated #${updated.id} [${updated.kind}${updated.status ? `·${updated.status}` : ""}]: ${updated.text}`;
  }

  if (action === "remove") {
    if (args.entry_id == null) {
      throw new BlackboardError("board action=remove requires entry_id");
    }
    const entryId = Math.trunc(args.entry_id);
    await board.remove(boardId, entryId);
    return `Removed #${entryId} from blackboard.`;
  }

  throw new BlackboardError("board action must be one of: post, read, update, remove");
}

export function registerBlackboardTools(
  registry: ToolRegistry,
  options: {
    blackboard?: BlackboardLike | null;
    blackboardId?: string | null;
    overwrite?: boolean;
  } = {},
): ToolRegistry {
  registry.register(
    BOARD_TOOL_DEFINITION,
    (args) =>
      runBoard(args as Parameters<typeof runBoard>[0], {
        blackboard: options.blackboard ?? null,
        blackboardId: options.blackboardId ?? null,
      }),
    { overwrite: options.overwrite ?? false },
  );
  return registry;
}

export { StoreBlackboard };
