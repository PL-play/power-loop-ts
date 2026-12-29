import { randomBytes } from "node:crypto";
import { validateRuntimeDescriptor } from "../canonical/descriptors.js";
import {
  CancellationRequested,
  RuntimeRequestError,
  SessionLeaseLost,
  WaitTimeout,
} from "../canonical/errors.js";
import {
  createInputRef,
  createTargetRef,
  createTrustedActor,
  type InputRef,
  type MessageRef,
  type TargetRef,
  type TerminalStatus,
  type TrustedActor,
} from "../canonical/identifiers.js";
import { canonicalJson, sha256Canonical } from "../canonical/json.js";
import {
  asyncCapableFor,
  getToolRuntimeContext,
  runWithToolRuntimeContext,
  type ToolDefinition,
} from "../core/tools.js";
import type { ClaimedBatch } from "../store/runtime_input_store.js";
import type { ExecutionEnvironment } from "./factory.js";
import type { Runtime } from "./runtime.js";

export interface BackgroundToolResult {
  readonly status: TerminalStatus;
  readonly finalText: string;
  readonly usage?: Record<string, unknown> | null;
  readonly error?: string | null;
  readonly errorCode?: string | null;
}

export const BACKGROUND_RUN_DEFINITION: ToolDefinition = {
  name: "background_run",
  description:
    "Run a shell command or async-capable tool in an isolated background session whose result is delivered automatically to your inbox. " +
    "Actions: 'run' (bash command), 'tool' (named async-capable tool + args), 'list', 'check', 'wait', 'cancel'.",
  backgroundAllowed: false,
  inputSchema: {
    type: "object",
    properties: {
      action: {
        type: "string",
        enum: ["run", "tool", "list", "check", "wait", "cancel"],
        description: "Background execution action.",
      },
      command: { type: "string", description: "Shell command for action='run'." },
      tool: { type: "string", description: "Tool name for action='tool'." },
      args: { type: "object", description: "Tool arguments for action='tool'." },
      task_id: { type: "string", description: "Single background task/session ID for check/wait/cancel." },
      task_ids: {
        type: "array",
        items: { type: "string" },
        description: "Multiple background task/session IDs for check/wait/cancel.",
      },
      timeout_s: {
        type: "number",
        minimum: 0.01,
        maximum: 3600,
        description: "Optional wait timeout in seconds (default 600).",
      },
    },
    required: ["action"],
  },
  requiredParams: ["action"],
};

function toolOpenAISchema(def: ToolDefinition): Record<string, unknown> {
  return {
    type: "function",
    function: {
      name: def.name,
      description: def.description,
      parameters: def.inputSchema ?? { type: "object", properties: {} },
    },
  };
}

function isBackgroundAllowed(def: ToolDefinition): boolean {
  return def.backgroundAllowed !== false && def.name !== "background_run";
}

function asyncCapableActions(def: ToolDefinition): string[] {
  return Array.isArray(def.asyncCapable) ? [...def.asyncCapable] : [];
}

async function resolveBackgroundCaller(): Promise<{
  runtime: Runtime;
  parentTarget: TargetRef;
  actor: TrustedActor;
  callRef: MessageRef;
  toolCallId: string;
}> {
  const ctx = getToolRuntimeContext({ required: true });
  const runtime = ctx.runtime;
  if (!runtime) {
    throw new RuntimeRequestError(
      "capability_unavailable",
      "background_run requires an active Runtime session",
    );
  }
  const store = ctx.store!;
  const sid = ctx.sessionId!;
  const srow = await store.getSession(sid);
  if (!srow) {
    throw new RuntimeRequestError("not_found", "active session not found");
  }
  const toolCallId = ctx.toolCallId ?? `bg_${randomBytes(4).toString("hex")}`;
  const callRef: MessageRef = {
    store_id: store.storeId,
    session_id: sid,
    id: ctx.assistantSeq ?? 1,
    seq: ctx.assistantSeq ?? 1,
    role: "assistant",
    tool_call_id: toolCallId,
    send_index: ctx.sendIndex ?? 1,
    round_index: 0,
  };
  const actor = createTrustedActor(String(srow.tenant_id), String(srow.principal_id), sid, {
    call_ref: callRef,
    tool_call_id: toolCallId,
  });
  return {
    runtime,
    parentTarget: createTargetRef(store.storeId, sid),
    actor,
    callRef,
    toolCallId,
  };
}

export async function createBackgroundTask(params: {
  toolName: string;
  arguments: Record<string, unknown>;
  command?: boolean;
  automatic?: boolean;
}): Promise<Record<string, unknown>> {
  const ctx = getToolRuntimeContext({ required: true });
  const { runtime, parentTarget, actor, callRef, toolCallId } = await resolveBackgroundCaller();
  const registry = ctx.toolRegistry;
  if (!registry) {
    throw new RuntimeRequestError("capability_unavailable", "tool registry unavailable");
  }
  const registered = registry.get(params.toolName);
  const allowed = ctx.effectiveTools;
  if (!registered || (allowed && !allowed.has(params.toolName))) {
    throw new RuntimeRequestError("forbidden", "background target is outside the tool grant");
  }
  if (
    !isBackgroundAllowed(registered.definition) ||
    (!params.command && !params.automatic && !asyncCapableFor(registered.definition, params.arguments))
  ) {
    const choices: string[] = [];
    for (const def of registry.definitions()) {
      if (!isBackgroundAllowed(def)) continue;
      if (allowed && !allowed.has(def.name)) continue;
      const acts = asyncCapableActions(def);
      if (acts.length > 0) {
        choices.push(`${def.name}(${acts.sort().join("/")})`);
      } else if (asyncCapableFor(def, {})) {
        choices.push(def.name);
      }
    }
    throw new RuntimeRequestError(
      "invalid_options",
      `tool does not allow background execution: ${params.toolName}. Available: ${choices.sort().join(", ")}`,
    );
  }

  const validationErr = registry.validate(params.toolName, params.arguments);
  if (validationErr) {
    throw new RuntimeRequestError("invalid_options", validationErr);
  }

  const parentRow = await runtime.store.getSession(parentTarget.session_id);
  if (!parentRow) throw new RuntimeRequestError("not_found", "parent session not found");
  const parentDesc =
    ctx.descriptor ??
    validateRuntimeDescriptor(JSON.parse(String(parentRow.descriptor_json)) as Record<string, unknown>);

  const frozen = {
    tool: params.toolName,
    arguments: params.arguments,
    definition_hash: sha256Canonical(toolOpenAISchema(registered.definition)),
    call_ref: callRef,
    call_id: toolCallId,
  };
  const nextConfig: Record<string, unknown> = {
    ...parentDesc.config,
    background: frozen,
  };
  delete nextConfig.event_subscriptions;

  const descriptor = validateRuntimeDescriptor({
    ...parentDesc,
    kind: "background",
    config: nextConfig,
  });

  const created = await runtime.port.createChild(descriptor, {
    parent: parentTarget,
    actor,
    callRef,
    toolCallId,
    body: frozen,
    resultKind: "background_result",
    ownerEpoch: ctx.ownerEpoch ?? null,
  });

  await runtime.wakeTransport.publishWake(created.target.session_id, {
    reason: "background_run",
  });

  return {
    target_ref: created.target,
    input_ref: created.startRef,
    task_id: created.target.session_id,
    session_id: created.target.session_id,
    run_id: created.startRef.message_id,
    status: "accepted",
    newly_accepted: created.newlyCreated,
    mode: "create",
  };
}

async function resolveStartForBackgroundTask(
  runtime: Runtime,
  actor: TrustedActor,
  taskId: string,
): Promise<{ target: TargetRef; start: InputRef }> {
  const target = createTargetRef(runtime.store.storeId, taskId);
  const srow = await runtime.port.authorizeSession(target, actor);
  if (String(srow.session_kind) !== "background" || srow.start_input_message_id == null) {
    throw new RuntimeRequestError("invalid_options", "not a background session");
  }
  return {
    target,
    start: createInputRef(target.store_id, taskId, String(srow.start_input_message_id)),
  };
}

export async function runBackground(args: {
  action: string;
  command?: string | null;
  task_id?: string | null;
  tool?: string | null;
  args?: Record<string, unknown> | null;
  task_ids?: string[] | null;
  timeout_s?: number | null;
}): Promise<string> {
  const action = String(args.action ?? "")
    .trim()
    .toLowerCase();

  if (action === "run" || action === "tool") {
    if (action === "run" && (!args.command || !String(args.command).trim())) {
      throw new RuntimeRequestError("invalid_options", "command is required for action=run");
    }
    if (action === "tool" && (!args.tool || !String(args.tool).trim())) {
      throw new RuntimeRequestError("invalid_options", "tool is required for action=tool");
    }
    const receipt = await createBackgroundTask({
      toolName: action === "run" ? "bash" : String(args.tool),
      arguments:
        action === "run"
          ? { command: String(args.command), description: "Run the requested background command" }
          : { ...(args.args ?? {}) },
      command: action === "run",
    });
    return canonicalJson({
      ...receipt,
      message: "The result will be delivered automatically. Do not poll unless it appears stuck.",
    });
  }

  if (action !== "list" && action !== "check" && action !== "wait" && action !== "cancel") {
    throw new RuntimeRequestError("invalid_options", "unknown background action");
  }

  const { runtime, actor } = await resolveBackgroundCaller();
  const rawIds =
    Array.isArray(args.task_ids) && args.task_ids.length > 0
      ? args.task_ids.map(String)
      : args.task_id
        ? [String(args.task_id)]
        : [];
  let ids = [...new Set(rawIds.filter((s) => s.trim().length > 0))];

  if (ids.length === 0 && action === "list") {
    const rows = await runtime.store.db.fetchall(
      `SELECT session_id FROM ${runtime.store.t.sessions} ` +
        "WHERE parent_session_id=? AND session_kind='background' AND tenant_id=? AND principal_id=? " +
        "ORDER BY created_at DESC, session_id DESC LIMIT 1000",
      [actor.session_id, actor.tenant_id, actor.principal_id],
    );
    ids = rows.map((r) => String(r.session_id));
  }

  if ((action === "check" || action === "wait" || action === "cancel") && ids.length === 0) {
    throw new RuntimeRequestError("invalid_options", "task_id is required");
  }

  const timeoutS = Math.min(Math.max(Number(args.timeout_s ?? 600), 0.01), 3600);
  const deadlineMs = Date.now() + Math.trunc(timeoutS * 1000);

  if (action === "cancel") {
    const cancelled: Record<string, unknown>[] = [];
    for (const currentId of ids) {
      const { target } = await resolveStartForBackgroundTask(runtime, actor, currentId);
      const receipt = await runtime.client.cancel(target, {
        actor,
        scope: "subtree",
        reason: "background cancelled",
      });
      cancelled.push(receipt as unknown as Record<string, unknown>);
    }
    if (cancelled.length === 1 && !args.task_ids) {
      return canonicalJson(cancelled[0]);
    }
    return canonicalJson({ cancelled });
  }

  const toolCtx = getToolRuntimeContext();
  const records: Record<string, unknown>[] = [];
  for (const currentId of ids) {
    const { target, start } = await resolveStartForBackgroundTask(runtime, actor, currentId);
    if (action === "wait") {
      try {
        const doWait = () => runtime.client.wait(start, { actor, deadlineMs, signal: toolCtx.signal });
        if (actor.session_id) {
          await runtime.worker.withSuspendedSlot(actor.session_id, doWait);
        } else {
          await doWait();
        }
      } catch (err) {
        if (!(err instanceof WaitTimeout)) {
          throw err;
        }
      }
    }
    const status = await runtime.client.inspect(start, { actor });
    const result = await runtime.port.getResult(start, { actor });
    records.push({
      task_id: currentId,
      target_ref: target,
      input_ref: start,
      status: result ? result.status : status.execution_state,
      result: result ? result.final_text : null,
      result_ref: start,
    });
  }
  return canonicalJson({ tasks: records });
}

/**
 * Execute a claimed `session_kind === "background"` batch exactly once.
 * Recovery or follow-up sends never re-invoke the frozen tool.
 */
export async function executeBackgroundSession(
  runtime: Runtime,
  batch: ClaimedBatch,
  env: ExecutionEnvironment,
  signal: AbortSignal,
): Promise<BackgroundToolResult> {
  if (batch.isReclaimed) {
    return {
      status: "failed",
      finalText: "",
      error: "background task lease expired before completion; refusing non-idempotent replay",
      errorCode: "background_interrupted",
    };
  }
  if (
    batch.sendIndex !== 1 ||
    (batch.startInputMessageId !== null &&
      !batch.inputRefs.some((ref) => ref.message_id === batch.startInputMessageId))
  ) {
    return {
      status: "failed",
      finalText: "",
      error: "background session executes only its initial send",
      errorCode: "background_replay_forbidden",
    };
  }

  const frozen = batch.descriptor.config?.background as
    | {
        tool?: unknown;
        arguments?: unknown;
        definition_hash?: unknown;
        call_id?: unknown;
      }
    | undefined;
  if (!frozen || typeof frozen.tool !== "string" || !frozen.tool) {
    return {
      status: "failed",
      finalText: "",
      error: "missing frozen background tool descriptor",
      errorCode: "definition_unavailable",
    };
  }

  const name = frozen.tool;
  const toolArgs =
    frozen.arguments && typeof frozen.arguments === "object" && !Array.isArray(frozen.arguments)
      ? (frozen.arguments as Record<string, unknown>)
      : {};
  const registered = env.toolRegistry?.get(name);
  if (
    !registered ||
    sha256Canonical(toolOpenAISchema(registered.definition)) !== String(frozen.definition_hash ?? "")
  ) {
    return {
      status: "failed",
      finalText: "",
      error: "definition_unavailable: background tool changed",
      errorCode: "definition_unavailable",
    };
  }

  if (signal.aborted) {
    if (signal.reason instanceof SessionLeaseLost) throw signal.reason;
    return {
      status: "cancelled",
      finalText: "",
      error: String(signal.reason ?? "cancelled"),
      errorCode: "cancelled",
    };
  }

  const effectiveTools = env.toolRegistry ? new Set(env.toolRegistry.names()) : null;
  const invokePromise = runWithToolRuntimeContext(
    {
      sessionId: batch.target.session_id,
      store: runtime.store,
      sendIndex: batch.sendIndex,
      assistantSeq: batch.messageSeq,
      toolCallId: typeof frozen.call_id === "string" ? frozen.call_id : null,
      ownerEpoch: batch.ownerEpoch,
      signal,
      runtime,
      descriptor: batch.descriptor,
      toolRegistry: env.toolRegistry ?? null,
      effectiveTools,
      config: env.config ?? null,
      bus: env.bus ?? null,
    },
    () => env.toolRegistry!.invokeAsync(name, toolArgs),
  );
  // Avoid unhandled rejections if abort grace timer settles first
  invokePromise.catch(() => {});

  const graceMs = Math.max(10, Math.trunc((env.config?.stopPolicy?.abortToolS ?? 2) * 1000));
  let abortGraceTimer: NodeJS.Timeout | null = null;
  let onAbort: (() => void) | null = null;
  const abortRace = new Promise<never>((_resolve, reject) => {
    const startGrace = (): void => {
      if (abortGraceTimer !== null) return;
      abortGraceTimer = setTimeout(() => {
        reject(new Error("__BG_ABORT_TIMEOUT__"));
      }, graceMs);
      abortGraceTimer.unref?.();
    };
    onAbort = startGrace;
    if (signal.aborted) {
      startGrace();
    } else {
      signal.addEventListener("abort", startGrace, { once: true });
    }
  });

  try {
    const raw = await Promise.race([invokePromise, abortRace]);
    if (signal.aborted) {
      if (signal.reason instanceof SessionLeaseLost) throw signal.reason;
      return {
        status: "cancelled",
        finalText: "",
        error: String(signal.reason ?? "cancelled"),
        errorCode: "cancelled",
      };
    }
    const text = typeof raw === "string" ? raw : canonicalJson(raw ?? "");
    if (text.startsWith("Error:")) {
      return {
        status: "failed",
        finalText: text,
        error: text,
        errorCode: "tool_failed",
      };
    }
    return {
      status: "completed",
      finalText: text,
      usage: {},
    };
  } catch (err) {
    if (err instanceof SessionLeaseLost) throw err;
    if (signal.aborted && signal.reason instanceof SessionLeaseLost) throw signal.reason;
    if (err instanceof CancellationRequested || signal.aborted) {
      const reason =
        err instanceof CancellationRequested
          ? err.message
          : signal.reason != null
            ? String(signal.reason)
            : "cancelled";
      return {
        status: "cancelled",
        finalText: "",
        error: reason,
        errorCode: "cancelled",
      };
    }
    const msg = err instanceof Error ? `${err.name}: ${err.message}` : String(err);
    return {
      status: "failed",
      finalText: "",
      error: msg,
      errorCode: "tool_failed",
    };
  } finally {
    if (abortGraceTimer !== null) clearTimeout(abortGraceTimer);
    if (onAbort !== null) signal.removeEventListener("abort", onAbort);
  }
}
