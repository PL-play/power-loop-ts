import { RuntimeRequestError } from "../canonical/errors.js";
import { sha256Canonical } from "../canonical/json.js";
import { getToolRuntimeContext, type ToolDefinition } from "../core/tools.js";
import { StoreTimerBackend, type TimerBackend, type TimerCreateContext } from "../runtime/timers.js";

export const WAKEUP_MIN_DELAY_S = 5;
export const WAKEUP_MAX_DELAY_S = 30 * 86_400;
export const WAKEUP_MAX_LIVE = 10;

export const SCHEDULE_WAKEUP_DEFINITION: ToolDefinition = {
  name: "schedule_wakeup",
  description:
    "Schedule, list, or cancel durable future wake-up timers for this session (action: 'schedule' | 'list' | 'cancel'). " +
    "If action is omitted, it is inferred: delay_seconds -> schedule, timer_id -> cancel, otherwise list.",
  backgroundAllowed: false,
  allowedRoles: ["main", "subagent"],
  inputSchema: {
    type: "object",
    properties: {
      action: {
        type: "string",
        enum: ["schedule", "list", "cancel"],
        description: "Timer operation (optional; inferred from parameters if omitted).",
      },
      delay_seconds: {
        type: "integer",
        minimum: WAKEUP_MIN_DELAY_S,
        maximum: WAKEUP_MAX_DELAY_S,
        description: "Seconds from now until the wake-up fires (5 to 2592000).",
      },
      note: {
        type: "string",
        description: "Note to your future self describing what to do when woken.",
      },
      every_seconds: {
        type: "integer",
        minimum: WAKEUP_MIN_DELAY_S,
        maximum: WAKEUP_MAX_DELAY_S,
        description: "Optional recurring interval in seconds (5 to 2592000).",
      },
      timer_id: {
        type: "integer",
        description: "Timer ID to cancel (required for action='cancel').",
      },
      after_delivery: {
        type: "boolean",
        description:
          "If true on a child session, this timer is a post-delivery follow-up and does not block current task delivery.",
      },
    },
  },
};

function parseOptionalInt(value: unknown, field: string): number | null {
  if (value === undefined || value === null) return null;
  if (typeof value === "boolean") {
    throw new Error(`${field} must be an integer`);
  }
  const n = typeof value === "number" ? value : Number(String(value).trim());
  if (!Number.isFinite(n) || !Number.isInteger(n)) {
    throw new Error(`${field} must be an integer`);
  }
  return n;
}

async function resolveTimerBackendAndCtx(): Promise<{
  backend: TimerBackend;
  timerCtx: TimerCreateContext;
}> {
  const ctx = getToolRuntimeContext({ required: true });
  const store = ctx.store!;
  const sessionId = ctx.sessionId!;
  const sessionRow = await store.getSession(sessionId);
  if (!sessionRow) {
    throw new RuntimeRequestError("not_found", "active session not found");
  }
  let descCfg: Record<string, unknown> = {};
  try {
    const parsed = JSON.parse(String(sessionRow.descriptor_json)) as Record<string, unknown>;
    if (parsed.config && typeof parsed.config === "object" && !Array.isArray(parsed.config)) {
      descCfg = parsed.config as Record<string, unknown>;
    }
  } catch {
    descCfg = {};
  }
  if (String(sessionRow.session_kind) !== "agent" || "workflow_node" in descCfg) {
    throw new RuntimeRequestError("forbidden", "timers are only allowed on non-workflow agent sessions");
  }

  if (ctx.runtime && ctx.runtime.timerBackend === null) {
    throw new RuntimeRequestError("capability_unavailable", "timers are disabled on this runtime");
  }
  const backend = ctx.runtime?.timerBackend ?? new StoreTimerBackend(store);
  const operationId = ctx.toolCallId
    ? `timer-tool-${sha256Canonical([store.storeId, sessionId, ctx.assistantSeq ?? 0, ctx.toolCallId])}`
    : null;
  return {
    backend,
    timerCtx: {
      sessionId,
      sendIndex: ctx.sendIndex,
      operationId,
      ownerEpoch: ctx.ownerEpoch ?? null,
    },
  };
}

export async function runScheduleWakeup(args: {
  action?: string | null;
  delay_seconds?: number | null;
  note?: string | null;
  every_seconds?: number | null;
  timer_id?: number | null;
  after_delivery?: boolean | null;
}): Promise<string> {
  let operation = typeof args.action === "string" ? args.action.trim().toLowerCase() : "";
  if (!operation) {
    if (args.delay_seconds !== undefined && args.delay_seconds !== null) {
      operation = "schedule";
    } else if (args.every_seconds !== undefined && args.every_seconds !== null) {
      operation = "schedule";
    } else if (args.timer_id !== undefined && args.timer_id !== null) {
      operation = "cancel";
    } else {
      operation = "list";
    }
  }

  if (operation === "schedule") {
    const everyS = parseOptionalInt(args.every_seconds, "every_seconds");
    const delayRaw =
      args.delay_seconds !== undefined && args.delay_seconds !== null
        ? parseOptionalInt(args.delay_seconds, "delay_seconds")
        : everyS;
    if (delayRaw === null) {
      throw new Error("schedule_wakeup action=schedule requires delay_seconds");
    }
    if (args.note === undefined || args.note === null) {
      throw new Error("schedule_wakeup action=schedule requires note");
    }
    const noteText = String(args.note).trim();
    if (!noteText) {
      throw new Error("note is required — write what future-you should do");
    }
    if (
      args.after_delivery !== undefined &&
      args.after_delivery !== null &&
      typeof args.after_delivery !== "boolean"
    ) {
      throw new Error("schedule_wakeup after_delivery must be a boolean");
    }
    const afterDelivery = args.after_delivery === true;

    if (delayRaw < WAKEUP_MIN_DELAY_S || delayRaw > WAKEUP_MAX_DELAY_S) {
      throw new Error(`delay_seconds must be between ${WAKEUP_MIN_DELAY_S} and ${WAKEUP_MAX_DELAY_S}`);
    }
    if (everyS !== null && (everyS < WAKEUP_MIN_DELAY_S || everyS > WAKEUP_MAX_DELAY_S)) {
      throw new Error(`every_seconds must be between ${WAKEUP_MIN_DELAY_S} and ${WAKEUP_MAX_DELAY_S}`);
    }

    const { backend, timerCtx } = await resolveTimerBackendAndCtx();
    const timer = await backend.create(timerCtx, {
      delayS: delayRaw,
      note: noteText,
      intervalS: everyS,
      afterDelivery,
      maxPerSession: WAKEUP_MAX_LIVE,
    });

    if (everyS !== null) {
      const suffix = afterDelivery ? " (after_delivery=true: does not block current task delivery)" : "";
      return (
        `Recurring wake-up #${timer.timer_id} scheduled: first in ${delayRaw}s, ` +
        `then every ${everyS}s until you cancel it${suffix}.`
      );
    }
    if (afterDelivery) {
      return (
        `Post-delivery wake-up #${timer.timer_id} scheduled in ${delayRaw}s ` +
        "(after_delivery=true: will not block current task delivery; fires after completion)."
      );
    }
    return `Wake-up #${timer.timer_id} scheduled in ${delayRaw}s. You'll receive your note.`;
  }

  if (operation === "list") {
    const { backend, timerCtx } = await resolveTimerBackendAndCtx();
    const timers = await backend.list(timerCtx, { statuses: ["armed", "firing"] });
    if (timers.length === 0) {
      return "No wake-ups scheduled.";
    }
    const now = Date.now();
    return timers
      .map((t) => {
        const remS = Math.max(0, Math.floor((t.due_at - now) / 1000));
        const recurring = t.interval_s ? ` (every ${t.interval_s}s, fired ${t.fire_count}x)` : "";
        const ad = t.after_delivery ? " [after_delivery]" : "";
        return `#${t.timer_id} in ${remS}s${recurring}${ad} (${t.status}): ${t.note}`;
      })
      .join("\n");
  }

  if (operation === "cancel") {
    const timerId = parseOptionalInt(args.timer_id, "timer_id");
    if (timerId === null) {
      throw new Error("schedule_wakeup action=cancel requires timer_id");
    }
    const { backend, timerCtx } = await resolveTimerBackendAndCtx();
    const cancelled = await backend.cancel(timerCtx, timerId);
    if (cancelled) {
      return `Wake-up #${timerId} cancelled.`;
    }
    return `Wake-up #${timerId} not found or already fired.`;
  }

  throw new Error("schedule_wakeup action must be one of: schedule, list, cancel");
}
