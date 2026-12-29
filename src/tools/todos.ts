import { getToolRuntimeContext, type ToolDefinition } from "../core/tools.js";

export const MAX_TODOS = 20;
export const VALID_TODO_STATUSES = ["pending", "in_progress", "completed"] as const;
export const VALID_TODO_OWNERS = ["self", "background", "subagent", "workflow"] as const;

export type TodoStatus = (typeof VALID_TODO_STATUSES)[number];
export type TodoOwner = (typeof VALID_TODO_OWNERS)[number];

export interface TodoItem {
  id: string;
  text: string;
  status: TodoStatus;
  owner: TodoOwner;
  ref?: string;
}

export interface TodoCounts {
  total: number;
  completed: number;
  delegated: number;
}

const STATUS_SET = new Set<string>(VALID_TODO_STATUSES);
const OWNER_SET = new Set<string>(VALID_TODO_OWNERS);
const MAX_EPHEMERAL_TODO_SESSIONS = 512;

const ephemeralTodoFallback = new Map<string, { items: TodoItem[]; rendered: string; counts: TodoCounts }>();

export const TODO_DEFINITION: ToolDefinition = {
  name: "todo",
  description:
    "Update the session's structured task checklist (max 20 items). " +
    "At most one item with owner='self' may have status='in_progress'. " +
    "Delegated items (owner in 'background' | 'subagent' | 'workflow') must include a non-empty ref.",
  inputSchema: {
    type: "object",
    properties: {
      items: {
        type: "array",
        maxItems: MAX_TODOS,
        items: {
          type: "object",
          properties: {
            id: { type: "string" },
            text: { type: "string" },
            status: { type: "string", enum: [...VALID_TODO_STATUSES] },
            owner: { type: "string", enum: [...VALID_TODO_OWNERS] },
            ref: { type: "string" },
          },
          required: ["text"],
        },
      },
    },
    required: ["items"],
  },
  requiredParams: ["items"],
};

export function validateTodos(items: readonly Record<string, unknown>[]): TodoItem[] {
  if (!Array.isArray(items)) {
    throw new Error("items must be an array");
  }
  if (items.length > MAX_TODOS) {
    throw new Error(`Max ${MAX_TODOS} todos allowed`);
  }
  const validated: TodoItem[] = [];
  const seenIds = new Set<string>();
  let selfInProgress = 0;

  for (let i = 0; i < items.length; i++) {
    const raw = items[i];
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
      throw new Error(`Item ${i + 1}: must be an object`);
    }
    const text = String(raw.text ?? "").trim();
    if (!text) {
      throw new Error(`Item ${i + 1}: text is required`);
    }
    const status = String(raw.status ?? "pending")
      .trim()
      .toLowerCase();
    if (!STATUS_SET.has(status)) {
      throw new Error(`Item ${i + 1}: invalid status '${status}'`);
    }
    const owner = String(raw.owner ?? "self")
      .trim()
      .toLowerCase();
    if (!OWNER_SET.has(owner)) {
      throw new Error(`Item ${i + 1}: invalid owner '${owner}'`);
    }
    const ref = typeof raw.ref === "string" ? raw.ref.trim() : "";
    if (owner !== "self" && !ref) {
      throw new Error(`Item ${i + 1}: owner '${owner}' requires a non-empty ref`);
    }
    if (owner === "self" && status === "in_progress") {
      selfInProgress += 1;
      if (selfInProgress > 1) {
        throw new Error("Only one self item can be in_progress at a time");
      }
    }
    const id = typeof raw.id === "string" && raw.id.trim() ? raw.id.trim() : String(i + 1);
    if (seenIds.has(id)) {
      throw new Error(`Duplicate todo id '${id}'`);
    }
    seenIds.add(id);
    const item: TodoItem = {
      id,
      text,
      status: status as TodoStatus,
      owner: owner as TodoOwner,
    };
    if (ref) {
      item.ref = ref;
    }
    validated.push(item);
  }
  return validated;
}

export function todoCounts(items: readonly TodoItem[]): TodoCounts {
  let completed = 0;
  let delegated = 0;
  for (const item of items) {
    if (item.status === "completed") completed += 1;
    // Mirrors Python power_loop/runtime/todos.py: delegated = in_progress items owned by non-self
    if (item.owner !== "self" && item.status === "in_progress") delegated += 1;
  }
  return { total: items.length, completed, delegated };
}

export function renderTodos(items: readonly TodoItem[]): string {
  if (items.length === 0) return "No todos.";
  const lines = items.map((item) => {
    let marker: string;
    if (item.status === "completed") {
      marker = "[x]";
    } else if (item.status === "in_progress") {
      marker = item.owner === "self" ? "[>]" : `[~ ${item.owner}:${item.ref ?? ""}]`;
    } else {
      marker = item.owner === "self" ? "[ ]" : `[  ${item.owner}:${item.ref ?? ""}]`;
    }
    return `${marker} ${item.id}. ${item.text}`;
  });
  const counts = todoCounts(items);
  lines.push(`(${counts.completed}/${counts.total} completed)`);
  return lines.join("\n");
}

export async function runTodo(items: readonly Record<string, unknown>[]): Promise<string> {
  const validated = validateTodos(items);
  const rendered = renderTodos(validated);
  const counts = todoCounts(validated);
  const payload = { items: validated, rendered, counts };

  const ctx = getToolRuntimeContext();
  if (ctx.store && ctx.sessionId) {
    await ctx.store.putRuntimeState(ctx.sessionId, "todo", payload, undefined, {
      ownerEpoch: ctx.ownerEpoch ?? null,
    });
  } else {
    const key = ctx.sessionId ?? "__default__";
    ephemeralTodoFallback.delete(key);
    ephemeralTodoFallback.set(key, payload);
    while (ephemeralTodoFallback.size > MAX_EPHEMERAL_TODO_SESSIONS) {
      const oldest = ephemeralTodoFallback.keys().next().value;
      if (oldest === undefined) break;
      ephemeralTodoFallback.delete(oldest);
    }
  }
  return rendered;
}

export function getEphemeralTodos(sessionId?: string | null): {
  items: TodoItem[];
  rendered: string;
  counts: TodoCounts;
} | null {
  return ephemeralTodoFallback.get(sessionId ?? "__default__") ?? null;
}

export function clearEphemeralTodos(sessionId?: string | null): void {
  if (sessionId === undefined) {
    ephemeralTodoFallback.clear();
  } else {
    ephemeralTodoFallback.delete(sessionId ?? "__default__");
  }
}
