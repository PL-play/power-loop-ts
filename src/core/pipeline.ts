import { randomUUID } from "node:crypto";
import type { RuntimeDescriptor } from "../canonical/descriptors.js";
import { CancellationRequested, SessionLeaseLost } from "../canonical/errors.js";
import type { TerminalStatus } from "../canonical/identifiers.js";
import { canonicalJson } from "../canonical/json.js";
import type { ReasoningEffort } from "../llm/thinking_control.js";
import {
  CompactionFailed,
  type LLMContent,
  type LLMMessage,
  LLMNonRetryable,
  LLMRequest,
  type LLMResponse,
  LLMRetryExhausted,
  type LLMService,
  LLMTimeout,
  type LLMTool,
  type LLMToolCall,
  ToolNotFound,
  ToolValidationError,
} from "../llm/types.js";
import { addUsage, emptyUsage, type LLMTokenUsage } from "../llm/usage.js";
import type { Runtime } from "../runtime/runtime.js";
import {
  invalidFoldStats,
  isValidFoldStats,
  parseFoldStats,
  resolveSendProjections,
  updateFoldStats,
} from "../store/projection_fold.js";
import type { ClaimedBatch, FinalBatch, RuntimeInputStore } from "../store/runtime_input_store.js";
import type { SessionStore } from "../store/session_store.js";
import type { RuntimeEnv } from "../tools/env.js";
import {
  discardQueuedImages,
  drainQueuedImages,
  runWithImageQueueKey,
  runWithModelVisionCapability,
} from "../tools/image_recall.js";
import type { NotesPolicy } from "../tools/notes.js";
import { CHARS_PER_TOKEN, estimateTextTokens, estimateTokens } from "./budget.js";
import { buildCompactNoteMessage, type CompactionPlan, type Compactor, DefaultCompactor } from "./compact.js";
import { AgentEventBus, AgentEventType } from "./events.js";
import { parseStructured, StructuredOutputError } from "./structured.js";
import { type FoldStrategy, foldDue } from "./fold.js";
import {
  foldToolRoundsWithMessages,
  formatArchivedInterruptedTool,
  sanitizeRequestMessages,
} from "./history_sanitize.js";
import {
  AgentHooks,
  type CompactAfterCtx,
  type CompactBeforeCtx,
  type CompleteDecideCtx,
  HookDirective,
  HookPoint,
  type LlmAfterCtx,
  type LlmBeforeCtx,
  type MessageAppendCtx,
  type RoundDecideCtx,
  type RoundEndCtx,
  type RoundStartCtx,
  type SessionEndCtx,
  type SessionStartCtx,
  type ToolAfterCtx,
  type ToolBeforeCtx,
  type ToolErrorCtx,
  type ToolsBatchAfterCtx,
  type ToolsBatchBeforeCtx,
} from "./hooks.js";
import { type MemoryProvider, MemoryRecallHook } from "./memory.js";
import {
  clearPassRequest,
  currentPassTurn,
  ensurePassTurn,
  notePassStep,
  passRequested,
  runWithPassTurnScope,
} from "./pass_turn.js";
import {
  cleanArgsObject,
  decodeStoredMessageContent,
  hasLegacyPlaceholder,
  ProjectedRepresentation,
  type SendMessageRecord,
  summarizeToolArgs,
} from "./projection.js";
import { requestRepairKind } from "./retry_repair.js";
import { getCurrentRunnerContext } from "./runner.js";
import type { RuntimeProjector } from "./runtime_projector.js";
import type { StopPolicy } from "./stop_policy.js";
import { resolveRuntimeSystemPrompt } from "./system_prompt.js";
import {
  asyncCapableFor,
  runWithToolRuntimeContext,
  type ToolExecutionRole,
  type ToolRegistry,
} from "./tools.js";

const TRUNCATION_FINISH_REASONS = new Set(["length", "max_tokens", "model_length"]);
const PRESERVE_MARKER_RE = /<\/?preserve(?:\s|>)/i;

const TRUNCATION_NOTICE =
  "[系统] 你上一轮的输出**超过了单轮长度上限，被从中间截断了**——所以那一轮什么都没生效" +
  "（工具调用的 JSON 断在半路，解析不出来）。原样再写一遍只会再被截断一次。\n" +
  "把它拆小再来：一次只写一个文件；单个文件很大就先写骨架、再用增量编辑分几次补内容。";

const THINK_ONLY_NOTICE =
  "[系统] 你上一轮**只产出了思考、没有任何正文和工具调用**——那一轮对外什么都没发生。" +
  "思考内容也算在单轮长度上限里，想得太久就没有余量写答案了。\n" +
  "这一轮直接给结论或直接调工具：先写要做的那一步，别再展开推演。";

export interface AgentLoopConfig {
  systemPrompt?: string | null;
  /** When true, RuntimeWorker trusts `env.config.systemPrompt` as already resolved by the host factory and skips overwriting it with raw `descriptor.config.system_prompt` / `system_prompt_prefix`. */
  systemPromptResolved?: boolean;
  model?: string | null;
  temperature?: number | null;
  maxTokens?: number | null;
  maxRounds?: number;
  toolResultMaxChars?: number;
  injectToolDescriptions?: boolean;
  toolCatalogHeader?: string;
  reason?: boolean | null;
  reasoningEffort?: ReasoningEffort | null;
  responseFormat?: Record<string, unknown> | null;
  /** Opt-in per-round runtime state projectors (default `[]` -> 0 `session_runtime_state` SQL on plain send). */
  runtimeProjectors?: readonly RuntimeProjector[];
  representation?: ProjectedRepresentation;
  parallelToolCalls?: boolean;
  emptyResponseMaxRetries?: number;
  truncatedMaxRetries?: number;
  /** Optional long-term / notes memory provider (attaches MemoryRecallHook at LLM_BEFORE + calls remember() at SESSION_END). */
  memory?: MemoryProvider | null;
  memoryBudgetTokens?: number;
  memoryPosition?: "tail" | "front";
  /** Optional policy override for the built-in `note` tool. */
  notesPolicy?: NotesPolicy;
  /** Optional skills directory override for `load_skill` and system prompt skill catalog. */
  skillsDir?: string | null;
  /** Optional context compactor invoked at `ROUND_START` (unset -> 0 overhead). */
  compactor?: Compactor | null;
  /** Context window token ceiling used by `compactor` (defaults to `128_000`). */
  maxContextTokens?: number | null;
  /** Optional cross-send fold strategy (`LLMSummaryFold` / `AgenticFold`) invoked in `runTurn()`. */
  foldStrategy?: FoldStrategy | null;
  /** Token budget threshold used by `foldStrategy`. */
  contextBudgetTokens?: number | null;
  /** Max projected context rows threshold used by `foldStrategy`. */
  maxContextRows?: number | null;
  /** Optional total token budget per run (`budget_exceeded` check at round boundary). */
  maxTokensPerRun?: number | null;
  /** Cap on total extra rounds granted by `COMPLETE_DECIDE` hooks (defaults to `3`). */
  maxExtraRounds?: number;
  /** Concurrency cap for parallel tool batches (defaults to `4`). */
  toolBatchConcurrency?: number;
  /** Execution role used to enforce `ToolDefinition.allowedRoles`. */
  role?: ToolExecutionRole | null;
  /** Optional stop/shutdown timeout policy. */
  stopPolicy?: StopPolicy | null;
  /** Trigger in-send context fuse when prompt tokens reach this threshold (default null = off). */
  insendDistillTokens?: number | null;
  /** Number of most-recent tool calls inside the current send kept verbatim (default 4). */
  insendDistillHotTail?: number;
  /** Tool names exempt from in-send distillation (e.g. ["todo", "note", "load_skill"]). */
  insendDistillKeepTools?: readonly string[];
}

export interface AgentLoopResult {
  status: TerminalStatus;
  finalText: string;
  structuredOutput?: Record<string, unknown> | null;
  rounds: number;
  usage: LLMTokenUsage;
  sendIndex: number | null;
  resultSeq: number | null;
  error: string | null;
  errorCode: string | null;
  turnPassed: boolean;
  passReason?: string | null;
  /** True when the turn's final assistant row was already persisted via `onIntermediateMessage` (e.g. `pass_turn` / post-persist `BREAK`). */
  finalAssistantPersisted?: boolean;
  /** True when Line 3 `upsertRepairedProjection` invalidated `sessions.fold_stats_json` during this turn. */
  foldStatsInvalidated?: boolean;
  /** Reasoning / thinking metadata from the final assistant response (when not already persisted). */
  finalReasoningContent?: string | null;
  finalThinkingBlocks?: Record<string, unknown>[] | null;
  finalReasoningModel?: string | null;
  finalBatch?: FinalBatch;
}

function isStrictMultimodalBlock(block: unknown): block is Record<string, unknown> {
  if (block === null || typeof block !== "object" || Array.isArray(block)) return false;
  const b = block as Record<string, unknown>;
  switch (b.type) {
    case "text":
      return typeof b.text === "string";
    case "image_url":
      return (
        typeof b.image_url === "string" ||
        (b.image_url !== null &&
          typeof b.image_url === "object" &&
          !Array.isArray(b.image_url) &&
          typeof (b.image_url as Record<string, unknown>).url === "string")
      );
    case "image":
      return (
        (b.source !== null && typeof b.source === "object" && !Array.isArray(b.source)) ||
        typeof b.url === "string" ||
        typeof b.image_url === "string"
      );
    case "input_image":
      return typeof b.image_url === "string" || typeof b.url === "string" || typeof b.file_id === "string";
    default:
      return false;
  }
}

function tryParseMultimodalBlockArray(raw: string): Record<string, unknown>[] | null {
  const trimmed = raw.trim();
  if (!trimmed.startsWith("[") || !trimmed.endsWith("]")) return null;
  try {
    const parsed: unknown = JSON.parse(trimmed);
    if (Array.isArray(parsed) && parsed.length > 0 && parsed.every(isStrictMultimodalBlock)) {
      return parsed;
    }
  } catch {
    // Plain text starting with '['
  }
  return null;
}

/**
 * Parse a claimed inbox `mergedUserText` into `LLMContent`.
 * Recognizes ONLY strict multimodal block arrays (`text`, `image_url`, `image`, `input_image`)
 * — both standalone and across `\n`-merged multi-item inbox batches — while leaving arbitrary domain JSON
 * arrays (e.g. `[{"type":"bug"}]`), untrusted `attachment` strings, and plain text untouched as a string.
 */
export function parseUserContent(text: string): LLMContent {
  const whole = tryParseMultimodalBlockArray(text);
  if (whole) return whole;

  if (!text.includes("\n")) return text;

  const lines = text.split("\n");
  let hasMediaBlock = false;
  const segments: (Record<string, unknown>[] | string)[] = [];
  for (const line of lines) {
    const blocks = tryParseMultimodalBlockArray(line);
    if (blocks) {
      if (blocks.some((b) => b.type !== "text")) {
        hasMediaBlock = true;
      }
      segments.push(blocks);
    } else {
      segments.push(line);
    }
  }
  if (!hasMediaBlock) return text;

  const merged: Record<string, unknown>[] = [];
  const textBuf: string[] = [];
  const flushText = (): void => {
    if (textBuf.length > 0) {
      const joined = textBuf.join("\n");
      if (joined.length > 0) {
        merged.push({ type: "text", text: joined });
      }
      textBuf.length = 0;
    }
  };
  for (const seg of segments) {
    if (typeof seg === "string") {
      textBuf.push(seg);
    } else {
      flushText();
      merged.push(...seg);
    }
  }
  flushText();
  return merged;
}

function truncateToolOutput(output: unknown, limit: number): string {
  const s = typeof output === "string" ? output : JSON.stringify(output ?? "");
  if (limit <= 0 || s.length <= limit) return s;
  const note = `\n\n... (${s.length - limit} of ${s.length} chars omitted) ...\n\n`;
  const head = Math.max(0, Math.floor((limit - note.length) / 2));
  const tail = Math.max(0, limit - note.length - head);
  return s.slice(0, head) + note + (tail > 0 ? s.slice(-tail) : "");
}

function sanitizeToolCalls(toolCalls: readonly LLMToolCall[]): {
  calls: LLMToolCall[];
  unparseable: boolean;
} {
  let unparseable = false;
  const calls: LLMToolCall[] = toolCalls.map((tc, idx) => {
    const rawArgs = tc.function?.arguments ?? "{}";
    let cleanArgs = "{}";
    if (typeof rawArgs === "string") {
      const trimmed = rawArgs.trim();
      if (!trimmed) {
        cleanArgs = "{}";
      } else {
        try {
          JSON.parse(trimmed);
          cleanArgs = trimmed;
        } catch {
          const repaired = trimmed.replace(/\n/g, "\\n").replace(/\r/g, "\\r").replace(/\t/g, "\\t");
          try {
            JSON.parse(repaired);
            cleanArgs = repaired;
          } catch {
            cleanArgs = "{}";
            unparseable = true;
          }
        }
      }
    }
    return {
      id: tc.id || `call_${idx}`,
      type: "function",
      function: {
        name: tc.function?.name || "unknown",
        arguments: cleanArgs,
      },
    };
  });
  return { calls, unparseable };
}

function estimateToolsTokens(tools: readonly LLMTool[] | null | undefined): number {
  if (!tools || tools.length === 0) return 0;
  return estimateTextTokens(JSON.stringify(tools));
}

function decodeHistoryRowToSendRecord(r: Record<string, unknown>): SendMessageRecord {
  let meta: Record<string, unknown> | null = null;
  if (r.meta_json != null) {
    try {
      const parsed: unknown = JSON.parse(String(r.meta_json));
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        meta = parsed as Record<string, unknown>;
      }
    } catch {
      meta = null;
    }
  }
  const content: unknown =
    typeof r.content === "string" || r.content == null
      ? decodeStoredMessageContent(r.content == null ? null : r.content, meta)
      : r.content;
  let toolCalls: Record<string, unknown>[] | null = null;
  if (r.tool_calls_json != null) {
    try {
      const parsed: unknown = JSON.parse(String(r.tool_calls_json));
      if (Array.isArray(parsed)) {
        toolCalls = parsed as Record<string, unknown>[];
      }
    } catch {
      toolCalls = null;
    }
  }
  return {
    seq: Number(r.seq),
    role: String(r.role),
    content,
    toolCalls,
    toolCallId: r.tool_call_id == null ? null : String(r.tool_call_id),
    meta,
  };
}

function parseToolCallArgs(tc: LLMToolCall): Record<string, unknown> {
  try {
    const parsed = JSON.parse(tc.function.arguments || "{}");
    return parsed && typeof parsed === "object" && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : {};
  } catch {
    return {};
  }
}

export class AgentPipeline {
  readonly llm: LLMService;
  readonly config: Required<
    Pick<
      AgentLoopConfig,
      | "maxRounds"
      | "toolResultMaxChars"
      | "injectToolDescriptions"
      | "toolCatalogHeader"
      | "parallelToolCalls"
      | "emptyResponseMaxRetries"
      | "truncatedMaxRetries"
    >
  > &
    AgentLoopConfig;
  readonly toolRegistry: ToolRegistry | null;
  readonly hooks: AgentHooks;
  readonly bus: AgentEventBus;
  readonly representation: ProjectedRepresentation;
  readonly runtimeProjectors: readonly RuntimeProjector[];
  readonly systemPrompt: string;
  readonly runtime: Runtime | null;
  readonly descriptor: RuntimeDescriptor | null;
  readonly runtimeEnv: RuntimeEnv | null;

  constructor(options: {
    llm: LLMService;
    config?: AgentLoopConfig;
    toolRegistry?: ToolRegistry | null;
    hooks?: AgentHooks;
    bus?: AgentEventBus;
    runtime?: Runtime | null;
    descriptor?: RuntimeDescriptor | null;
    runtimeEnv?: RuntimeEnv | null;
  }) {
    this.llm = options.llm;
    const cfg = options.config ?? {};
    this.config = {
      ...cfg,
      maxRounds: cfg.maxRounds ?? 20,
      toolResultMaxChars: cfg.toolResultMaxChars ?? 20_000,
      injectToolDescriptions: cfg.injectToolDescriptions ?? false,
      toolCatalogHeader: cfg.toolCatalogHeader ?? "# Available Tools",
      parallelToolCalls: cfg.parallelToolCalls ?? true,
      emptyResponseMaxRetries: cfg.emptyResponseMaxRetries ?? 3,
      truncatedMaxRetries: cfg.truncatedMaxRetries ?? 2,
    };
    const runnerCtx = getCurrentRunnerContext();
    this.toolRegistry = options.toolRegistry ? ensurePassTurn(options.toolRegistry) : null;
    this.hooks = options.hooks ?? runnerCtx?.hooks ?? new AgentHooks();
    this.bus = options.bus ?? runnerCtx?.eventBus ?? new AgentEventBus();
    this.representation = cfg.representation ?? new ProjectedRepresentation();
    this.runtimeProjectors = cfg.runtimeProjectors ?? [];
    this.runtime = options.runtime ?? null;
    this.descriptor = options.descriptor ?? null;
    this.runtimeEnv = options.runtimeEnv ?? null;
    this.systemPrompt = resolveRuntimeSystemPrompt({
      base: cfg.systemPrompt,
      injectToolDescriptions: this.config.injectToolDescriptions,
      toolCatalogHeader: this.config.toolCatalogHeader,
      toolRegistry: this.toolRegistry,
      skillsDir: cfg.skillsDir,
    });
    if (cfg.memory && !this.hooks.has(MemoryRecallHook.NAME, HookPoint.LLM_BEFORE)) {
      const recallHook = new MemoryRecallHook(cfg.memory, {
        budgetTokens: cfg.memoryBudgetTokens ?? 1500,
        position: cfg.memoryPosition ?? "tail",
        hooks: this.hooks,
        eventBus: this.bus,
      });
      this.hooks.register(HookPoint.LLM_BEFORE, recallHook.handle, {
        name: MemoryRecallHook.NAME,
        order: 100,
      });
    }
  }

  private emit(
    type: (typeof AgentEventType)[keyof typeof AgentEventType],
    data: Record<string, unknown>,
    sessionId: string | null,
    roundIndex: number | null = null,
  ): void {
    this.bus.publish({
      type,
      data,
      sessionId,
      roundIndex,
      timestampMs: Date.now(),
    });
  }

  /**
   * Execute a claimed turn against `RuntimeInputStore` with `+0` `session_control` SQL per
   * tool round, 0 projection read SQL on cold sends, 0 KV SQL on plain sends, and a single
   * atomic `port.final()` commit with inline `fold_stats_json`.
   */
  async runTurn(
    batch: ClaimedBatch,
    port: RuntimeInputStore,
    options: {
      signal?: AbortSignal;
      deliverToParent?: boolean;
      messagedTargets?: Set<string>;
      onBeforeFinal?: () => Promise<void>;
    } = {},
  ): Promise<AgentLoopResult> {
    const sid = batch.target.session_id;
    const store = port.store;

    // 0. Reclaimed lease crash-recovery handling (Design 217):
    //    - If the turn was cancelled before the prior worker crashed, settle immediately as cancelled.
    //    - If the prior worker already persisted >=1 assistant round, heal dangling tool_calls and
    //      settle as `interrupted` without re-executing non-idempotent side effects or colliding on seq.
    if (batch.isReclaimed) {
      if (batch.reclaimedWasCancelled) {
        const fb = await port.final(batch, {
          status: "cancelled",
          finalText: "",
          cancelBy: batch.reclaimedCancelBy ?? "user",
          errorCode: "cancelled",
          errorDetail: batch.reclaimedCancelReason ?? "cancelled",
          nextSeq: batch.reclaimedNextSeq ?? batch.messageSeq + 1,
          deliverToParent: options.deliverToParent,
        });
        return {
          status: "cancelled",
          finalText: "",
          rounds: 0,
          usage: emptyUsage(),
          sendIndex: batch.sendIndex,
          resultSeq: fb.resultSeq,
          error: batch.reclaimedCancelReason ?? "cancelled",
          errorCode: "cancelled",
          turnPassed: false,
          finalBatch: fb,
        };
      }
      if (batch.reclaimedHasAssistant) {
        const existingSendMsgs = await store.historyRecords(sid, {
          source: "messages",
          sendIndex: batch.sendIndex,
          limit: 500,
        });
        const decodedSendRows: SendMessageRecord[] = existingSendMsgs.map((r) =>
          decodeHistoryRowToSendRecord(r as Record<string, unknown>),
        );
        let repairSeq = Math.max(batch.messageSeq + 1, batch.reclaimedNextSeq ?? batch.messageSeq + 1);
        const answeredIds = new Set<string>();
        for (const r of decodedSendRows) {
          if (r.role === "tool" && r.toolCallId != null) {
            answeredIds.add(r.toolCallId);
          }
        }
        const repairedTools: {
          seq: number;
          name: string;
          content: string;
          toolCallId: string;
          meta: Record<string, unknown>;
        }[] = [];
        for (const r of decodedSendRows) {
          if (r.role !== "assistant" || !r.toolCalls || r.toolCalls.length === 0) continue;
          const asstSeq = r.seq;
          for (const tc of r.toolCalls) {
            const tid = String(tc.id ?? "");
            if (!tid || answeredIds.has(tid)) continue;
            const fn = (tc.function as Record<string, unknown> | undefined) ?? {};
            const toolName = String(fn.name ?? tc.name ?? "unknown");
            repairedTools.push({
              seq: repairSeq++,
              name: toolName,
              content: formatArchivedInterruptedTool(toolName),
              toolCallId: tid,
              meta: { _assistant_seq: asstSeq, interrupted: true, repaired: true },
            });
            answeredIds.add(tid);
          }
        }
        const reclaimedSendRows: SendMessageRecord[] = [
          ...decodedSendRows,
          ...repairedTools.map((rt) => ({
            seq: rt.seq,
            role: "tool",
            content: rt.content,
            toolCallId: rt.toolCallId,
            meta: rt.meta,
          })),
        ];
        const reclaimedProjection = this.representation.buildPendingProjection({
          sendIndex: batch.sendIndex,
          sendRows: reclaimedSendRows,
          toolRegistry: this.toolRegistry,
          previousFoldStatsJson: batch.foldStatsJson,
          storeId: store.storeId,
        });
        const fb = await port.final(batch, {
          status: "interrupted",
          finalText: "",
          errorCode: "lease_expired_mid_turn",
          errorDetail: "worker lease expired during tool execution",
          nextSeq: repairSeq,
          deliverToParent: options.deliverToParent,
          projection: reclaimedProjection,
          preCommit:
            repairedTools.length > 0
              ? async (tx) => {
                  for (const rt of repairedTools) {
                    await store.appendMessage(
                      sid,
                      {
                        seq: rt.seq,
                        role: "tool",
                        name: rt.name,
                        content: rt.content,
                        toolCallId: rt.toolCallId,
                        meta: rt.meta,
                        sendIndex: batch.sendIndex,
                      },
                      tx,
                    );
                  }
                }
              : undefined,
        });
        return {
          status: "interrupted",
          finalText: "",
          rounds: 0,
          usage: emptyUsage(),
          sendIndex: batch.sendIndex,
          resultSeq: fb.resultSeq,
          error: "worker lease expired during tool execution",
          errorCode: "lease_expired_mid_turn",
          turnPassed: false,
          finalBatch: fb,
        };
      }
    }

    // 1. Load prior context projections (0 SQL when sendIndex <= 1 and unseeded, 1 SQL on warm/seeded sessions).
    const includeSeed =
      batch.foldStatsJson !== null ||
      batch.messageSeq > 1 ||
      (batch.inboxVersion != null && batch.inboxVersion > batch.inputRefs.length);
    let priorRows = await store.loadContextProjections(sid, {
      beforeSendIndex: batch.sendIndex,
      includeSeed,
    });
    let effectiveFoldStatsJson = batch.foldStatsJson;
    const policyTag = this.representation.foldStatisticsPolicy().tag;

    // Validate inline fold_stats_json (Spec 04 §2.2); if invalid or mismatched store_id/policy/compact_to_send,
    // rebuild cleanly in memory from already-loaded `priorRows` (0 extra SQL).
    const initialResolved =
      priorRows.length > 0 ? resolveSendProjections(priorRows, { beforeSendIndex: batch.sendIndex }) : null;
    const latestCompactToSend = initialResolved?.compactRow?.compact_to_send ?? null;
    const parsedInitialFold = parseFoldStats(effectiveFoldStatsJson);
    if (
      !isValidFoldStats(parsedInitialFold, {
        storeId: store.storeId,
        policy: policyTag,
        compactToSend: latestCompactToSend,
      })
    ) {
      if (initialResolved) {
        const { compactRow, bySend } = initialResolved;
        let rebuilt = compactRow
          ? updateFoldStats(null, {
              sendIndex: compactRow.compact_to_send ?? compactRow.send_index,
              tokenDelta:
                compactRow.token_estimate != null
                  ? compactRow.token_estimate
                  : estimateTokens(this.representation.renderRowMessages(compactRow)),
              compactReset: true,
              storeId: store.storeId,
              policy: policyTag,
            })
          : null;
        for (const si of [...bySend.keys()].sort((a, b) => a - b)) {
          const srows = bySend.get(si) ?? [];
          let sTokens = 0;
          const sDedup: unknown[] = [];
          for (const sr of srows) {
            sTokens +=
              sr.token_estimate != null
                ? sr.token_estimate
                : estimateTokens(this.representation.renderRowMessages(sr));
            if (sr.kind === "project" && Array.isArray(sr.content.tools)) {
              for (const t of sr.content.tools) {
                if (t && typeof t === "object" && "k" in t && (t as Record<string, unknown>).k) {
                  sDedup.push((t as Record<string, unknown>).k);
                }
              }
            }
          }
          rebuilt = updateFoldStats(rebuilt as unknown as Record<string, unknown> | null, {
            sendIndex: si,
            dedupKeys: sDedup,
            tokenDelta: sTokens,
            rowDelta: srows.length,
            storeId: store.storeId,
            policy: policyTag,
          });
        }
        effectiveFoldStatsJson = rebuilt ? canonicalJson(rebuilt) : null;
      } else {
        effectiveFoldStatsJson = null;
      }
    }

    // Optional cross-send FoldStrategy when configured and budget threshold is reached.
    const foldStrategy = this.config.foldStrategy ?? null;
    if (foldStrategy && initialResolved && batch.sendIndex > foldStrategy.keepLastSends + 1) {
      const stats = parseFoldStats(effectiveFoldStatsJson);
      const budget = this.config.contextBudgetTokens ?? this.config.maxContextTokens ?? 128_000;
      const due =
        isValidFoldStats(stats, {
          storeId: store.storeId,
          policy: policyTag,
          compactToSend: latestCompactToSend,
        }) &&
        foldDue(
          stats.tokens,
          Math.trunc(budget * foldStrategy.triggerRatio),
          stats.rows,
          this.config.maxContextRows ?? null,
        );
      if (due && stats !== null) {
        const { compactRow, bySend } = initialResolved;
        const sortedSends = [...bySend.keys()].filter((si) => si > 0).sort((a, b) => a - b);
        const keepCount = Math.max(1, foldStrategy.keepLastSends);
        if (sortedSends.length > keepCount) {
          const toFoldSends = sortedSends.slice(0, sortedSends.length - keepCount);
          const keptSends = sortedSends.slice(sortedSends.length - keepCount);
          const seedRows = !compactRow ? (bySend.get(0) ?? []) : [];
          const olderRows = [
            ...(compactRow ? [compactRow] : []),
            ...seedRows,
            ...toFoldSends.flatMap((si) => bySend.get(si) ?? []),
          ];
          const throughSendIndex = toFoldSends[toFoldSends.length - 1]!;
          const foldRes = await foldStrategy.fold(olderRows, {
            sessionId: sid,
            roundIndex: 0,
            representation: this.representation,
            llm: this.llm,
            toolRegistry: this.toolRegistry,
            memory: this.config.memory ?? null,
            maxTokens: budget,
            currentTokens: stats.tokens,
          });
          if (foldRes) {
            const sourceLo = olderRows.reduce<number | null>(
              (acc, r) =>
                r.source_seq_lo == null
                  ? acc
                  : acc == null
                    ? r.source_seq_lo
                    : Math.min(acc, r.source_seq_lo),
              null,
            );
            const sourceHi = olderRows.reduce<number | null>(
              (acc, r) =>
                r.source_seq_hi == null
                  ? acc
                  : acc == null
                    ? r.source_seq_hi
                    : Math.max(acc, r.source_seq_hi),
              null,
            );
            const summaryBody = foldRes.renderedText ?? String(foldRes.content.summary ?? "");
            const compactTokEst = Math.max(1, estimateTextTokens(summaryBody));
            let nextFold = updateFoldStats(stats as unknown as Record<string, unknown>, {
              sendIndex: foldRes.foldedToSend,
              tokenDelta: compactTokEst,
              compactReset: true,
              storeId: store.storeId,
              policy: policyTag,
            });
            for (const ksi of keptSends) {
              const krows = bySend.get(ksi) ?? [];
              let kTokens = 0;
              const kDedup: unknown[] = [];
              for (const kr of krows) {
                kTokens +=
                  kr.token_estimate != null
                    ? kr.token_estimate
                    : estimateTokens(this.representation.renderRowMessages(kr));
                if (kr.kind === "project" && Array.isArray(kr.content.tools)) {
                  for (const t of kr.content.tools) {
                    if (t && typeof t === "object" && "k" in t && (t as Record<string, unknown>).k) {
                      kDedup.push((t as Record<string, unknown>).k);
                    }
                  }
                }
              }
              nextFold = updateFoldStats(nextFold as unknown as Record<string, unknown>, {
                sendIndex: ksi,
                dedupKeys: kDedup,
                tokenDelta: kTokens,
                rowDelta: krows.length,
                storeId: store.storeId,
                policy: policyTag,
              });
            }
            const nextFoldJson = canonicalJson(nextFold);
            await store.upsertCompactProjection(sid, {
              sendIndex: throughSendIndex,
              content: foldRes.content,
              renderedText: foldRes.renderedText ?? null,
              sourceSeqLo: sourceLo,
              sourceSeqHi: sourceHi,
              compactFromSend: compactRow?.compact_from_send ?? toFoldSends[0] ?? 1,
              compactToSend: foldRes.foldedToSend,
              projectorVersion: this.representation.version,
              tokenEstimate: compactTokEst,
              ownerEpoch: batch.ownerEpoch,
              foldStatsJson: nextFoldJson,
            });
            for (const op of foldRes.noteOps) {
              try {
                if (op.op === "add" && typeof op.content === "string" && op.content.trim()) {
                  await store.addNote(sid, op.content, {
                    pinned: Boolean(op.pinned),
                    ownerEpoch: batch.ownerEpoch,
                  });
                } else if (op.op === "update" && typeof op.noteId === "number") {
                  await store.updateNote(sid, op.noteId, {
                    content: op.content,
                    pinned: op.pinned,
                    ownerEpoch: batch.ownerEpoch,
                  });
                }
              } catch (err) {
                if (err instanceof SessionLeaseLost) throw err;
              }
            }
            effectiveFoldStatsJson = nextFoldJson;
            priorRows = await store.loadContextProjections(sid, { beforeSendIndex: batch.sendIndex });
          }
        }
      }
    }

    const history: LLMMessage[] = [];
    if (priorRows.length > 0) {
      const { compactRow, bySend } = resolveSendProjections(priorRows, {
        beforeSendIndex: batch.sendIndex,
      });
      const ordered = compactRow ? [compactRow] : [];
      const sortedSends = [...bySend.keys()].sort((a, b) => a - b);
      for (const si of sortedSends) {
        ordered.push(...(bySend.get(si) ?? []));
      }
      this.representation.stampRenderContext(ordered, batch.sendIndex);
      if (compactRow) {
        history.push(...this.representation.renderRowMessages(compactRow));
      }
      for (const si of sortedSends) {
        for (const prow of bySend.get(si) ?? []) {
          for (const msg of this.representation.renderRowMessages(prow)) {
            msg._source_send_index = si;
            history.push(msg);
          }
        }
      }
    }
    const historicalEndIdx = history.length;

    // 2. Seed current turn's user message (already written by claim / acceptAndClaim).
    const initialContent: LLMContent = batch.mergedUserContent ?? parseUserContent(batch.mergedUserText);
    const initialUserMsg: LLMMessage = { role: "user", content: initialContent };
    history.push(initialUserMsg);
    const sendRows: SendMessageRecord[] = [{ seq: batch.messageSeq, role: "user", content: initialContent }];

    let nextSeq = Math.max(batch.messageSeq + 1, batch.reclaimedNextSeq ?? batch.messageSeq + 1);
    let currentAssistantToolSeq: number | null = null;
    const appendDurable = async (msg: LLMMessage, roundIndex: number): Promise<number> => {
      const appendCtx: MessageAppendCtx = {
        directive: HookDirective.CONTINUE,
        sessionId: sid,
        roundIndex,
        values: {},
        message: msg,
      };
      await this.hooks.runAsync(HookPoint.MESSAGE_APPEND, appendCtx);
      const finalMsg = appendCtx.message;
      const seq = nextSeq++;
      const isStructuredContent = finalMsg.content != null && typeof finalMsg.content !== "string";
      const meta: Record<string, unknown> = {};
      if (isStructuredContent) {
        meta.content_encoding = "json";
      }
      if (finalMsg.role === "assistant") {
        if (finalMsg.reasoning_content) {
          meta.reasoning_content = finalMsg.reasoning_content;
        }
        if (finalMsg.thinking_blocks && finalMsg.thinking_blocks.length > 0) {
          meta.thinking_blocks = finalMsg.thinking_blocks;
        }
        if (
          (finalMsg.reasoning_content || (finalMsg.thinking_blocks && finalMsg.thinking_blocks.length > 0)) &&
          typeof finalMsg._reasoning_model === "string" &&
          finalMsg._reasoning_model
        ) {
          meta.reasoning_model = finalMsg._reasoning_model;
        }
        if (finalMsg._guard_rejected === true) {
          meta._guard_rejected = true;
        }
        if (finalMsg.tool_calls && finalMsg.tool_calls.length > 0) {
          currentAssistantToolSeq = seq;
        }
      } else if (finalMsg.role === "tool" && currentAssistantToolSeq !== null) {
        meta._assistant_seq = currentAssistantToolSeq;
      }
      await store.appendMessage(sid, {
        seq,
        role: finalMsg.role,
        name: finalMsg.name ?? null,
        content:
          typeof finalMsg.content === "string" ? finalMsg.content : JSON.stringify(finalMsg.content ?? ""),
        toolCalls: finalMsg.tool_calls ? (finalMsg.tool_calls as unknown as Record<string, unknown>[]) : null,
        toolCallId: finalMsg.tool_call_id ?? null,
        roundIndex,
        meta: Object.keys(meta).length > 0 ? meta : null,
        sendIndex: batch.sendIndex,
        ownerEpoch: batch.ownerEpoch,
      });
      history.push(finalMsg);
      sendRows.push({
        seq,
        role: finalMsg.role,
        content: finalMsg.content,
        toolCalls: finalMsg.tool_calls as unknown as Record<string, unknown>[] | undefined,
        toolCallId: finalMsg.tool_call_id ?? null,
        meta: Object.keys(meta).length > 0 ? meta : null,
      });
      return seq;
    };

    const execResult = await this.executeLoop({
      sessionId: sid,
      sendIndex: batch.sendIndex,
      ownerEpoch: batch.ownerEpoch,
      cancelSeq: batch.cancelSeq,
      historicalEndIdx,
      history,
      store,
      signal: options.signal,
      messagedTargets: options.messagedTargets,
      onIntermediateMessage: appendDurable,
    });

    // Only synthesize a trailing assistant row in `sendRows` / `port.final()` when the loop did NOT
    // already persist its final assistant message (e.g. `pass_turn` or post-persist `HookDirective.BREAK`).
    const alreadyPersisted = Boolean(execResult.finalAssistantPersisted);
    const assistantSeq = alreadyPersisted
      ? execResult.resultSeq
      : execResult.status === "completed" || execResult.finalText.length > 0
        ? nextSeq
        : null;
    if (!alreadyPersisted && assistantSeq !== null) {
      sendRows.push({
        seq: assistantSeq,
        role: "assistant",
        content: execResult.finalText,
      });
    }

    const projection =
      execResult.status === "completed"
        ? this.representation.buildPendingProjection({
            sendIndex: batch.sendIndex,
            sendRows,
            toolRegistry: this.toolRegistry,
            previousFoldStatsJson: execResult.foldStatsInvalidated
              ? canonicalJson(invalidFoldStats())
              : effectiveFoldStatsJson,
            storeId: store.storeId,
          })
        : null;

    if (options.onBeforeFinal) {
      await options.onBeforeFinal();
    }

    const finalBatch = await port.final(batch, {
      status: execResult.status,
      finalText: execResult.finalText,
      structuredOutput: execResult.structuredOutput ?? null,
      usage: execResult.usage as Record<string, unknown>,
      errorCode: execResult.errorCode,
      errorDetail: execResult.error,
      resultSeq: alreadyPersisted ? execResult.resultSeq : null,
      nextSeq,
      rounds: execResult.rounds,
      deliverToParent: options.deliverToParent,
      turnPassed: execResult.turnPassed,
      projection,
      reasoningContent: execResult.finalReasoningContent,
      thinkingBlocks: execResult.finalThinkingBlocks,
      reasoningModel: execResult.finalReasoningModel,
    });

    return {
      ...execResult,
      resultSeq: finalBatch.resultSeq ?? execResult.resultSeq,
      finalBatch,
    };
  }

  /**
   * Run the agent loop with optional store/sink callbacks, useful for standalone calls,
   * `StatefulAgentLoop`, and tests.
   */
  async run(
    messages: LLMMessage[],
    options: {
      sessionId?: string | null;
      sendIndex?: number | null;
      store?: SessionStore | null;
      signal?: AbortSignal;
      onIntermediateMessage?: (msg: LLMMessage, roundIndex: number) => Promise<number>;
      onCompaction?: (
        plan: CompactionPlan & { roundIndex: number; expectedHistoryLen: number },
      ) => Promise<void>;
      takeRoundBonus?: (sessionId: string | null) => number;
    } = {},
  ): Promise<AgentLoopResult> {
    const history = messages.map((m) => ({ ...m }));
    return this.executeLoop({
      sessionId: options.sessionId ?? null,
      sendIndex: options.sendIndex ?? null,
      history,
      store: options.store ?? null,
      signal: options.signal,
      onIntermediateMessage: async (msg, roundIndex) => {
        const appendCtx: MessageAppendCtx = {
          directive: HookDirective.CONTINUE,
          sessionId: options.sessionId ?? null,
          roundIndex,
          values: {},
          message: msg,
        };
        await this.hooks.runAsync(HookPoint.MESSAGE_APPEND, appendCtx);
        history.push(appendCtx.message);
        if (options.onIntermediateMessage) {
          return await options.onIntermediateMessage(appendCtx.message, roundIndex);
        }
        return history.length;
      },
      onCompaction: options.onCompaction,
      takeRoundBonus: options.takeRoundBonus,
    });
  }

  private async executeLoop(ctx: {
    sessionId: string | null;
    sendIndex: number | null;
    ownerEpoch?: number | null;
    cancelSeq?: number | null;
    historicalEndIdx?: number | null;
    history: LLMMessage[];
    store: SessionStore | null;
    signal?: AbortSignal;
    messagedTargets?: Set<string>;
    onIntermediateMessage: (msg: LLMMessage, roundIndex: number) => Promise<number>;
    onCompaction?: (
      plan: CompactionPlan & { roundIndex: number; expectedHistoryLen: number },
    ) => Promise<void>;
    takeRoundBonus?: (sessionId: string | null) => number;
  }): Promise<AgentLoopResult> {
    const rawCaps = this.llm.capabilities;
    const effCaps = rawCaps ? rawCaps.forModel(this.config.model ?? null) : null;
    const seesImages: boolean | null = effCaps === null ? null : effCaps.supportsImageInput === true;
    const imageQueueKey = ctx.sessionId
      ? ctx.store
        ? `${ctx.store.storeId}\0${ctx.sessionId}`
        : ctx.sessionId
      : `__ephemeral_${randomUUID()}__`;
    return runWithPassTurnScope(() =>
      runWithModelVisionCapability(seesImages, () =>
        runWithImageQueueKey(imageQueueKey, () => this.executeLoopInner(ctx, imageQueueKey)),
      ),
    );
  }

  private async executeLoopInner(
    ctx: {
      sessionId: string | null;
      sendIndex: number | null;
      ownerEpoch?: number | null;
      cancelSeq?: number | null;
      historicalEndIdx?: number | null;
      history: LLMMessage[];
      store: SessionStore | null;
      signal?: AbortSignal;
      messagedTargets?: Set<string>;
      onIntermediateMessage: (msg: LLMMessage, roundIndex: number) => Promise<number>;
      onCompaction?: (
        plan: CompactionPlan & { roundIndex: number; expectedHistoryLen: number },
      ) => Promise<void>;
      takeRoundBonus?: (sessionId: string | null) => number;
    },
    imageQueueKey: string,
  ): Promise<AgentLoopResult> {
    const { sessionId, sendIndex, history, store, signal } = ctx;
    let totalUsage = emptyUsage();
    let finalText = "";
    let structuredOutput: Record<string, unknown> | null = null;
    let leaseLost = false;
    let finalReasoningContent: string | null = null;
    let finalThinkingBlocks: Record<string, unknown>[] | null = null;
    let finalReasoningModel: string | null = null;
    const captureFinalReasoning = (resp: LLMResponse): void => {
      finalReasoningContent = resp.think || null;
      finalThinkingBlocks = resp.thinkingBlocks?.length ? resp.thinkingBlocks : null;
      finalReasoningModel = finalReasoningContent || finalThinkingBlocks ? (this.config.model ?? null) : null;
    };
    let status: TerminalStatus = "completed";
    let error: string | null = null;
    let errorCode: string | null = null;
    let roundsExecuted = 0;
    let maxRounds = this.config.maxRounds;
    const maxExtraRounds = Math.max(0, Math.trunc(this.config.maxExtraRounds ?? 3));
    let grantedExtraRounds = 0;
    let completeDecideFires = 0;
    let emptyRetries = 0;
    let truncRetries = 0;
    let turnPassed = false;
    let finalAssistantPersisted = false;
    let foldStatsInvalidated = false;
    let persistedAssistantSeq: number | null = null;
    let lastNonEmptyAssistantText = "";
    let lastNonEmptyAssistantSeq: number | null = null;
    let exitedNormally = false;
    let lastResponse: LLMResponse | null = null;
    let turnHistoryStart = history.length;
    let historicalEndIdx: number | null = ctx.historicalEndIdx ?? null;
    const toolSeqByCallId = new Map<string, number>();
    let lastReportedPromptTokens = 0;
    let lastReportedHistoryTokens = 0;
    const insendDistillTokens = this.config.insendDistillTokens ?? null;
    const insendDistillHotTail = Math.max(0, Math.trunc(this.config.insendDistillHotTail ?? 4));
    const keepToolsSet = new Set(this.config.insendDistillKeepTools ?? []);
    const memoryRunKey = `${sessionId ?? "__ephemeral__"}:${randomUUID()}`;
    const execRole: ToolExecutionRole | null =
      this.config.role ?? (this.descriptor?.config?.workflow_node ? "workflow_node" : null);

    const distillOldestToolRows = (opts: {
      hotTail: number;
      targetTokens: number;
    }): {
      freedTokens: number;
      distilledCount: number;
      mutatedByOrigRef: Map<LLMMessage, LLMMessage>;
    } => {
      const hotTail = Math.max(0, Math.trunc(opts.hotTail));
      const targetTokens = Math.max(1, Math.trunc(opts.targetTokens));
      const mutatedByOrigRef = new Map<LLMMessage, LLMMessage>();

      const pairs: { asstIdx: number; tcIdx: number; toolIdx: number; callId: string; toolName: string }[] =
        [];
      for (let i = turnHistoryStart; i < history.length; i++) {
        const m = history[i]!;
        if (m.role !== "assistant" || !Array.isArray(m.tool_calls) || m.tool_calls.length === 0) continue;
        const roundToolIdxByCallId = new Map<string, number>();
        for (let k = i + 1; k < history.length && history[k]!.role === "tool"; k++) {
          const tid = history[k]!.tool_call_id;
          if (typeof tid === "string" && tid && !roundToolIdxByCallId.has(tid)) {
            roundToolIdxByCallId.set(tid, k);
          }
        }
        for (let j = 0; j < m.tool_calls.length; j++) {
          const tc = m.tool_calls[j]!;
          const toolIdx = roundToolIdxByCallId.get(tc.id);
          if (toolIdx === undefined) continue;
          pairs.push({
            asstIdx: i,
            tcIdx: j,
            toolIdx,
            callId: tc.id,
            toolName: tc.function.name,
          });
        }
      }
      if (pairs.length <= hotTail) {
        return { freedTokens: 0, distilledCount: 0, mutatedByOrigRef };
      }

      const candidates = hotTail > 0 ? pairs.slice(0, pairs.length - hotTail) : pairs;
      let freedChars = 0;
      let distilledCount = 0;
      const clonedAsst = new Map<number, { orig: LLMMessage; copy: LLMMessage }>();

      for (const p of candidates) {
        if (Math.floor(freedChars / CHARS_PER_TOKEN) >= targetTokens) break;
        if (keepToolsSet.has(p.toolName)) continue;

        const origToolMsg = history[p.toolIdx]!;
        const origToolContent =
          typeof origToolMsg.content === "string"
            ? origToolMsg.content
            : JSON.stringify(origToolMsg.content ?? "");
        if (
          origToolContent.includes("[archived from send #") ||
          origToolContent.startsWith("[archived from ")
        ) {
          continue;
        }

        const origAsstMsg = history[p.asstIdx]!;
        const curAsst = clonedAsst.get(p.asstIdx)?.copy ?? origAsstMsg;
        const curTc = curAsst.tool_calls![p.tcIdx]!;
        const origArgs = curTc.function.arguments || "{}";

        // Honor <preserve> markers and per-call bash context_policy="keep" alongside keepToolsSet.
        if (PRESERVE_MARKER_RE.test(origToolContent)) {
          continue;
        }
        let parsedOrigArgs: Record<string, unknown> | null = null;
        try {
          const parsed = origArgs.trim() ? JSON.parse(origArgs) : null;
          if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
            parsedOrigArgs = parsed as Record<string, unknown>;
          }
        } catch {
          parsedOrigArgs = null;
        }
        if (p.toolName === "bash" && parsedOrigArgs?.context_policy === "keep") {
          continue;
        }

        const summary = this.representation.distillToolCall(
          p.toolName,
          origArgs,
          origToolContent,
          this.toolRegistry,
        );
        let inputCue = "";
        if (parsedOrigArgs) {
          const clean = cleanArgsObject(parsedOrigArgs);
          const safeArgs: Record<string, unknown> = Object.create(null);
          for (const [k, v] of Object.entries(clean)) {
            if (!hasLegacyPlaceholder(v)) {
              safeArgs[k] = v;
            }
          }
          inputCue = summarizeToolArgs(safeArgs, { previewChars: 64, maxSummaryChars: 160 });
        }
        const inputPart = inputCue ? `; input: ${inputCue}` : "";
        const toolSeq = toolSeqByCallId.get(p.callId);
        const header =
          sendIndex != null && toolSeq != null
            ? `[archived from send #${sendIndex} seq=${toolSeq}${inputPart}; call recall_send(send_index=${sendIndex}, seq=${toolSeq}) for full args & output]`
            : sendIndex != null
              ? `[archived from send #${sendIndex}${inputPart}; call recall_send(send_index=${sendIndex}) for full args & output]`
              : inputCue
                ? `[archived from current send; input: ${inputCue}]`
                : "[archived from current send]";
        const newToolContent = `${header}\n${summary}`;
        const newArgs = "{}";

        const savedChars =
          origArgs.length - newArgs.length + (origToolContent.length - newToolContent.length);
        if (savedChars <= 0) continue;

        let asstSlot = clonedAsst.get(p.asstIdx);
        if (!asstSlot) {
          const copy: LLMMessage = {
            ...origAsstMsg,
            tool_calls: origAsstMsg.tool_calls!.map((tc) => ({ ...tc, function: { ...tc.function } })),
          };
          asstSlot = { orig: origAsstMsg, copy };
          clonedAsst.set(p.asstIdx, asstSlot);
        }
        asstSlot.copy.tool_calls![p.tcIdx]!.function.arguments = newArgs;
        history[p.asstIdx] = asstSlot.copy;
        mutatedByOrigRef.set(asstSlot.orig, asstSlot.copy);

        const newToolMsg: LLMMessage = { ...origToolMsg, content: newToolContent };
        history[p.toolIdx] = newToolMsg;
        mutatedByOrigRef.set(origToolMsg, newToolMsg);

        freedChars += savedChars;
        distilledCount += 1;
      }

      return {
        freedTokens: Math.floor(freedChars / CHARS_PER_TOKEN),
        distilledCount,
        mutatedByOrigRef,
      };
    };

    const startCtx: SessionStartCtx = {
      directive: HookDirective.CONTINUE,
      sessionId,
      roundIndex: 0,
      values: {},
      sendIndex,
    };
    await this.hooks.runAsync(HookPoint.SESSION_START, startCtx);
    this.emit(AgentEventType.SESSION_STARTED, { sendIndex }, sessionId, null);

    try {
      for (let roundIndex = 0; roundIndex < maxRounds; roundIndex++) {
        if (signal?.aborted) {
          if (signal.reason instanceof SessionLeaseLost) throw signal.reason;
          throw new CancellationRequested(String(signal.reason ?? "cancelled"));
        }
        if (
          this.config.maxTokensPerRun != null &&
          this.config.maxTokensPerRun > 0 &&
          (totalUsage.total_tokens ?? 0) >= this.config.maxTokensPerRun
        ) {
          const budgetCtx: CompleteDecideCtx = {
            directive: HookDirective.CONTINUE,
            sessionId,
            roundIndex,
            values: {},
            response: lastResponse,
            finalText: lastNonEmptyAssistantText,
            reason: "budget_exceeded",
            fireCount: ++completeDecideFires,
            maxRounds,
            remainingExtraRounds: Math.max(0, maxExtraRounds - grantedExtraRounds),
          };
          await this.hooks.runAsync(HookPoint.COMPLETE_DECIDE, budgetCtx);
          status = "failed";
          errorCode = "budget_exceeded";
          error = `Token budget exceeded (${totalUsage.total_tokens} >= ${this.config.maxTokensPerRun})`;
          finalText = budgetCtx.finalText || lastNonEmptyAssistantText;
          exitedNormally = true;
          break;
        }
        if (ctx.takeRoundBonus) {
          const bonus = ctx.takeRoundBonus(sessionId);
          if (bonus > 0) maxRounds += bonus;
        }

        const roundStartCtx: RoundStartCtx = {
          directive: HookDirective.CONTINUE,
          sessionId,
          roundIndex,
          values: {},
          maxRounds,
        };
        await this.hooks.runAsync(HookPoint.ROUND_START, roundStartCtx);
        if (roundStartCtx.directive === HookDirective.BREAK) {
          exitedNormally = true;
          break;
        }
        if (roundStartCtx.directive === HookDirective.SKIP) continue;

        if (this.config.compactor) {
          const maxCtxTokens = this.config.maxContextTokens ?? 128_000;
          const compactBeforeCtx: CompactBeforeCtx = {
            directive: HookDirective.CONTINUE,
            sessionId,
            roundIndex,
            values: {},
            messages: history,
            maxContextTokens: maxCtxTokens,
          };
          await this.hooks.runAsync(HookPoint.COMPACT_BEFORE, compactBeforeCtx);
          if (compactBeforeCtx.directive !== HookDirective.SKIP) {
            const plan = await this.config.compactor.maybeCompact(history, {
              llm: this.llm,
              maxTokens: compactBeforeCtx.maxContextTokens,
              roundIndex,
              context: {
                sessionId,
                memory: this.config.memory ?? null,
                roundIndex,
              },
            });
            if (plan) {
              const { foldStartIdx, foldEndIdx, summaryText, beforeTokens, afterTokens } = plan;
              if (foldStartIdx >= 0 && foldStartIdx <= foldEndIdx && foldEndIdx < history.length) {
                const expectedHistoryLen = history.length;
                history.splice(
                  foldStartIdx,
                  foldEndIdx - foldStartIdx + 1,
                  buildCompactNoteMessage(summaryText),
                );
                const removedDelta = foldEndIdx - foldStartIdx;
                if (foldEndIdx < turnHistoryStart) {
                  turnHistoryStart -= removedDelta;
                } else if (foldStartIdx < turnHistoryStart && turnHistoryStart <= foldEndIdx) {
                  turnHistoryStart = foldStartIdx + 1;
                }
                if (historicalEndIdx !== null) {
                  if (foldEndIdx < historicalEndIdx) {
                    historicalEndIdx -= removedDelta;
                  } else if (foldStartIdx < historicalEndIdx && historicalEndIdx <= foldEndIdx) {
                    historicalEndIdx = foldStartIdx + 1;
                  }
                }
                await ctx.onCompaction?.({
                  ...plan,
                  roundIndex,
                  expectedHistoryLen,
                });
                const compactAfterCtx: CompactAfterCtx = {
                  directive: HookDirective.CONTINUE,
                  sessionId,
                  roundIndex,
                  values: {},
                  foldStartIdx,
                  foldEndIdx,
                  summaryText,
                  beforeTokens,
                  afterTokens,
                };
                await this.hooks.runAsync(HookPoint.COMPACT_AFTER, compactAfterCtx);
                this.emit(
                  AgentEventType.COMPACT_APPLIED,
                  { foldStartIdx, foldEndIdx, beforeTokens, afterTokens },
                  sessionId,
                  roundIndex,
                );
              }
            }
          }
        }

        // In-send context fuse (Design 288 §5.3): runs after compactor and before transientMsgs/LLM_BEFORE,
        // 0 DB writes, leaves pl_messages immutable and protects prior-send KV prompt cache.
        if (roundIndex > 0 && insendDistillTokens != null && insendDistillTokens > 0) {
          const curHistTokens = estimateTokens(history);
          const defaultTools = this.toolRegistry ? this.toolRegistry.toOpenAITools({ role: execRole }) : null;
          const total =
            lastReportedPromptTokens > 0
              ? Math.max(0, lastReportedPromptTokens + (curHistTokens - lastReportedHistoryTokens))
              : curHistTokens + estimateTextTokens(this.systemPrompt) + estimateToolsTokens(defaultTools);
          if (total >= insendDistillTokens) {
            const targetTokens = Math.max(1, total - Math.floor(insendDistillTokens * 0.85));
            distillOldestToolRows({ hotTail: insendDistillHotTail, targetTokens });
          }
        }

        this.emit(AgentEventType.ROUND_STARTED, { roundIndex, maxRounds }, sessionId, roundIndex);

        // Build per-round transient projected messages (opt-in: empty by default -> 0 KV SQL).
        const transientMsgs: LLMMessage[] = [];
        const queuedImgs = drainQueuedImages(imageQueueKey);
        for (const durableImg of queuedImgs.durable) {
          await ctx.onIntermediateMessage(durableImg, roundIndex);
        }
        if (queuedImgs.ephemeral.length > 0) {
          transientMsgs.push(...queuedImgs.ephemeral.map((m) => ({ ...m, _ephemeral_tail: true })));
        }
        if (store && sessionId && this.runtimeProjectors.length > 0) {
          for (const projector of this.runtimeProjectors) {
            const projected = await projector.project({ store, sessionId, roundIndex });
            if (projected.length > 0) {
              transientMsgs.push(...projected.map((m) => ({ ...m, _ephemeral_tail: true })));
            }
          }
        }

        const llmBeforeCtx: LlmBeforeCtx = {
          directive: HookDirective.CONTINUE,
          sessionId,
          roundIndex,
          values: { __memoryRunKey: memoryRunKey },
          messages: [...history, ...transientMsgs],
          systemPrompt: this.systemPrompt,
        };
        await this.hooks.runAsync(HookPoint.LLM_BEFORE, llmBeforeCtx);
        if (llmBeforeCtx.directive === HookDirective.BREAK) {
          finalText = lastNonEmptyAssistantText;
          exitedNormally = true;
          break;
        }

        const effectiveRequestTools =
          llmBeforeCtx.tools !== undefined
            ? llmBeforeCtx.tools
            : this.toolRegistry
              ? this.toolRegistry.toOpenAITools({ role: execRole })
              : null;
        const allowedToolNames =
          llmBeforeCtx.tools === null
            ? new Set<string>()
            : effectiveRequestTools !== null
              ? new Set(effectiveRequestTools.map((t) => t.function.name))
              : null;

        let response: LLMResponse;
        if (llmBeforeCtx.directive === HookDirective.SHORT_CIRCUIT) {
          if (!llmBeforeCtx.response) {
            throw new Error("LLM_BEFORE SHORT_CIRCUIT requires ctx.response");
          }
          response = llmBeforeCtx.response;
        } else {
          const preSanitizeMessages = llmBeforeCtx.messages;
          const modelName = this.config.model ?? "";
          const { messages: sanitizedMessages, systemPrompt: effectiveSystemPrompt } =
            sanitizeRequestMessages(preSanitizeMessages, llmBeforeCtx.systemPrompt, {
              targetModel: modelName || null,
            });
          let preCallHistoryTokens = estimateTokens(history);
          const llmStartMs = performance.now();
          this.emit(AgentEventType.LLM_CALL_STARTED, { roundIndex, model: modelName }, sessionId, roundIndex);

          const invokeLlmOnce = async (
            reqMessages: LLMMessage[],
            reqSystemPrompt: string,
            onChunk: (kind: "text" | "think", delta: string) => void,
          ): Promise<LLMResponse> => {
            const req = new LLMRequest({
              messages: reqMessages,
              systemPrompt: reqSystemPrompt,
              model: this.config.model ?? null,
              temperature: this.config.temperature ?? null,
              maxTokens: this.config.maxTokens ?? null,
              reason: this.config.reason ?? null,
              reasoningEffort: this.config.reasoningEffort ?? null,
              tools: effectiveRequestTools,
              responseFormat: this.config.responseFormat ?? null,
              signal,
            });
            return this.llm.complete(req, {
              onChunkDeltaText: (delta) => onChunk("text", delta),
              onChunkThink: (delta) => onChunk("think", delta),
            });
          };

          let streamedAny = false;
          let usedRequestOnlyRetry = false;
          const emitChunk = (kind: "text" | "think", delta: string): void => {
            if (delta) streamedAny = true;
            this.emit(AgentEventType.LLM_STREAM_DELTA, { delta, kind }, sessionId, roundIndex);
          };

          try {
            response = await invokeLlmOnce(sanitizedMessages, effectiveSystemPrompt, emitChunk);
          } catch (llmErr) {
            const repairKind = !streamedAny ? requestRepairKind(llmErr) : null;
            if (repairKind === null) {
              this.emit(
                AgentEventType.LLM_CALL_COMPLETED,
                {
                  roundIndex,
                  model: modelName,
                  duration_ms: Math.max(0, performance.now() - llmStartMs),
                  success: false,
                  error: llmErr instanceof Error ? llmErr.message : String(llmErr),
                },
                sessionId,
                roundIndex,
              );
              throw llmErr;
            }

            let retryMessages: LLMMessage[] | null = null;
            let retrySystemPrompt = llmBeforeCtx.systemPrompt;

            if (repairKind === "format") {
              usedRequestOnlyRetry = true;
              const folded = foldToolRoundsWithMessages(preSanitizeMessages, {
                currentSendIndex: sendIndex ?? 1,
                historicalEndIdx,
              });
              if (folded.foldedBySend.size > 0 && store && sessionId) {
                for (const [origSi, ftxt] of folded.foldedBySend.entries()) {
                  const tMsgs = folded.foldedMessagesBySend.get(origSi);
                  const hasUserMsg = Boolean(tMsgs?.some((m) => m.role === "user"));
                  const contentObj: Record<string, unknown> = {
                    role: "assistant",
                    text: ftxt,
                    folded_on_400: true,
                  };
                  if (tMsgs && tMsgs.length > 0) {
                    contentObj.messages = tMsgs;
                    if (hasUserMsg) contentObj.replace_turn = true;
                  }
                  await store.upsertRepairedProjection(sessionId, {
                    sendIndex: origSi,
                    renderedText: ftxt,
                    content: contentObj,
                    projectorVersion: this.representation.version,
                    ownerEpoch: ctx.ownerEpoch ?? null,
                  });
                  foldStatsInvalidated = true;
                }
              }
              const didFold =
                folded.foldedBySend.size > 0 ||
                folded.historicalFoldedText.length > 0 ||
                folded.currentTurnFoldedText.length > 0;
              const sanitizedRetry = sanitizeRequestMessages(
                didFold ? folded.messages : preSanitizeMessages,
                llmBeforeCtx.systemPrompt,
                { strict: !didFold, targetModel: modelName || null, stripReasoning: true },
              );
              retryMessages = sanitizedRetry.messages;
              retrySystemPrompt = sanitizedRetry.systemPrompt;
            } else if (repairKind === "context") {
              const estTokens = Math.max(
                1,
                estimateTokens(sanitizedMessages) +
                  estimateTextTokens(effectiveSystemPrompt) +
                  estimateToolsTokens(effectiveRequestTools),
              );
              const stepA = distillOldestToolRows({
                hotTail: 2,
                targetTokens: Math.max(1000, Math.floor(estTokens * 0.35)),
              });
              if (stepA.mutatedByOrigRef.size > 0) {
                preCallHistoryTokens = estimateTokens(history);
              }
              const postStepAPreSanitize =
                stepA.mutatedByOrigRef.size > 0
                  ? preSanitizeMessages.map((m) => stepA.mutatedByOrigRef.get(m) ?? m)
                  : preSanitizeMessages;
              const sufficientThreshold = Math.max(500, Math.floor(estTokens * 0.15));

              if (stepA.freedTokens >= sufficientThreshold) {
                const sanitizedRetry = sanitizeRequestMessages(
                  postStepAPreSanitize,
                  llmBeforeCtx.systemPrompt,
                  { targetModel: modelName || null },
                );
                retryMessages = sanitizedRetry.messages;
                retrySystemPrompt = sanitizedRetry.systemPrompt;
              } else {
                usedRequestOnlyRetry = true;
                // Peel off ephemeral tail injections (MemoryRecallHook tail, runtime projectors,
                // ephemeral images) before running DefaultCompactor({ keepLastN: 1 }) so they never
                // masquerade as the active user turn and cause the current prompt + tool results to be folded.
                let tailSplitIdx = postStepAPreSanitize.length;
                while (tailSplitIdx > 0) {
                  const cand = postStepAPreSanitize[tailSplitIdx - 1]!;
                  const isTaggedTail = cand._ephemeral_tail === true;
                  const isTailSystemInjection =
                    cand.role === "system" &&
                    typeof cand.name === "string" &&
                    (cand.name.startsWith("memory_") || cand.name.startsWith("runtime_"));
                  if (isTaggedTail || isTailSystemInjection) {
                    tailSplitIdx -= 1;
                  } else {
                    break;
                  }
                }
                const coreBeforeTail = postStepAPreSanitize.slice(0, tailSplitIdx);
                const ephemeralTail = postStepAPreSanitize.slice(tailSplitIdx);

                const preStepBSanitized = sanitizeRequestMessages(coreBeforeTail, llmBeforeCtx.systemPrompt, {
                  targetModel: modelName || null,
                });
                const emergencyCompactor = new DefaultCompactor({
                  triggerRatio: 0,
                  keepLastN: 1,
                  absoluteThreshold: 1,
                });
                const beforeTok = estimateTokens(sanitizedMessages);
                const coreTok = estimateTokens(preStepBSanitized.messages);
                const plan = await emergencyCompactor.maybeCompact(preStepBSanitized.messages, {
                  llm: this.llm,
                  maxTokens: Math.max(1, Math.floor(coreTok * 0.5)),
                  roundIndex,
                  context: {
                    sessionId,
                    memory: this.config.memory ?? null,
                    roundIndex,
                    currentTokens: coreTok,
                  },
                });
                if (!plan) {
                  this.emit(
                    AgentEventType.LLM_CALL_COMPLETED,
                    {
                      roundIndex,
                      model: modelName,
                      duration_ms: Math.max(0, performance.now() - llmStartMs),
                      success: false,
                      error: llmErr instanceof Error ? llmErr.message : String(llmErr),
                    },
                    sessionId,
                    roundIndex,
                  );
                  throw new CompactionFailed(
                    `Context overflow self-heal could not shrink request (stepA freed=${stepA.freedTokens}/${sufficientThreshold}, before=${beforeTok})`,
                  );
                }
                const compactedSlice: LLMMessage[] = [
                  ...preStepBSanitized.messages.slice(0, plan.foldStartIdx),
                  { role: "user", content: `[历史摘要]\n${plan.summaryText}` },
                  ...preStepBSanitized.messages.slice(plan.foldEndIdx + 1),
                  ...ephemeralTail,
                ];
                const sanitizedRetry = sanitizeRequestMessages(
                  compactedSlice,
                  preStepBSanitized.systemPrompt,
                  { targetModel: modelName || null },
                );
                if (estimateTokens(sanitizedRetry.messages) >= beforeTok) {
                  this.emit(
                    AgentEventType.LLM_CALL_COMPLETED,
                    {
                      roundIndex,
                      model: modelName,
                      duration_ms: Math.max(0, performance.now() - llmStartMs),
                      success: false,
                      error: llmErr instanceof Error ? llmErr.message : String(llmErr),
                    },
                    sessionId,
                    roundIndex,
                  );
                  throw new CompactionFailed(
                    `Context overflow self-heal summary did not shrink request (before=${beforeTok})`,
                  );
                }
                retryMessages = sanitizedRetry.messages;
                retrySystemPrompt = sanitizedRetry.systemPrompt;
              }
            }

            try {
              response = await invokeLlmOnce(retryMessages!, retrySystemPrompt, emitChunk);
            } catch (retryErr) {
              this.emit(
                AgentEventType.LLM_CALL_COMPLETED,
                {
                  roundIndex,
                  model: modelName,
                  duration_ms: Math.max(0, performance.now() - llmStartMs),
                  success: false,
                  error: retryErr instanceof Error ? retryErr.message : String(retryErr),
                },
                sessionId,
                roundIndex,
              );
              throw retryErr;
            }
          }

          if (usedRequestOnlyRetry) {
            // Request-only retry prompt_tokens reflects the temporary modified slice, not full `history`.
            lastReportedPromptTokens = 0;
            lastReportedHistoryTokens = 0;
          } else {
            const reportedPrompt = response.tokenUsage?.prompt_tokens ?? 0;
            if (reportedPrompt > 0) {
              lastReportedPromptTokens = reportedPrompt;
              lastReportedHistoryTokens = preCallHistoryTokens;
            }
          }

          this.emit(
            AgentEventType.LLM_CALL_COMPLETED,
            {
              roundIndex,
              model: modelName,
              duration_ms: Math.max(0, performance.now() - llmStartMs),
              success: true,
              finishReason: response.finishReason,
              usage: response.tokenUsage,
            },
            sessionId,
            roundIndex,
          );
        }

        lastResponse = response;
        roundsExecuted += 1;
        totalUsage = addUsage(totalUsage, response.tokenUsage);

        const rawCalls = response.getToolCalls();
        const { calls: sanitizedCalls, unparseable } = sanitizeToolCalls(rawCalls);
        const text = (response.rawText || "").trim();
        const finishReason = (response.finishReason || "").toLowerCase();

        this.emit(
          AgentEventType.LLM_RESPONSE_RECEIVED,
          { textLength: text.length, toolCallCount: sanitizedCalls.length, finishReason },
          sessionId,
          roundIndex,
        );

        // Handle truncation / thinking-only / empty provider hiccups (persist via onIntermediateMessage
        // so history and SqliteSink.historySeqs stay 1:1 synchronized for compaction).
        const isTruncated =
          (TRUNCATION_FINISH_REASONS.has(finishReason) &&
            (unparseable || (!text && sanitizedCalls.length === 0))) ||
          unparseable;
        if (isTruncated && truncRetries < this.config.truncatedMaxRetries) {
          truncRetries += 1;
          await ctx.onIntermediateMessage({ role: "user", content: TRUNCATION_NOTICE }, roundIndex);
          continue;
        }
        if (!text && sanitizedCalls.length === 0) {
          if (response.think) {
            if (truncRetries < this.config.truncatedMaxRetries) {
              truncRetries += 1;
              await ctx.onIntermediateMessage({ role: "user", content: THINK_ONLY_NOTICE }, roundIndex);
              continue;
            }
          } else if (emptyRetries < this.config.emptyResponseMaxRetries) {
            emptyRetries += 1;
            continue;
          }
        }
        emptyRetries = 0;

        const llmAfterCtx: LlmAfterCtx = {
          directive: HookDirective.CONTINUE,
          sessionId,
          roundIndex,
          values: {},
          response,
        };
        await this.hooks.runAsync(HookPoint.LLM_AFTER, llmAfterCtx);
        if (llmAfterCtx.directive === HookDirective.BREAK) {
          finalText = response.rawText;
          captureFinalReasoning(response);
          exitedNormally = true;
          break;
        }

        const hasToolCalls =
          sanitizedCalls.length > 0 &&
          this.toolRegistry !== null &&
          (allowedToolNames === null || allowedToolNames.size > 0);
        const roundDecideCtx: RoundDecideCtx = {
          directive: HookDirective.CONTINUE,
          sessionId,
          roundIndex,
          values: {},
          response,
          hasToolCalls,
        };
        await this.hooks.runAsync(HookPoint.ROUND_DECIDE, roundDecideCtx);
        if (roundDecideCtx.directive === HookDirective.BREAK) {
          finalText = response.rawText;
          captureFinalReasoning(response);
          exitedNormally = true;
          break;
        }

        if (hasToolCalls && roundDecideCtx.directive === HookDirective.SKIP) {
          const skipAsstMsg: LLMMessage = {
            role: "assistant",
            content: response.rawText,
            tool_calls: sanitizedCalls,
          };
          if (response.think) skipAsstMsg.reasoning_content = response.think;
          if (response.thinkingBlocks?.length) skipAsstMsg.thinking_blocks = response.thinkingBlocks;
          if ((response.think || response.thinkingBlocks?.length) && this.config.model) {
            skipAsstMsg._reasoning_model = this.config.model;
          }
          await ctx.onIntermediateMessage(skipAsstMsg, roundIndex);
          const skipOut = roundDecideCtx.toolOutput ?? "[skipped]";
          for (const tc of sanitizedCalls) {
            const toolSeq = await ctx.onIntermediateMessage(
              { role: "tool", tool_call_id: tc.id, name: tc.function.name, content: skipOut },
              roundIndex,
            );
            if (toolSeq > 0) toolSeqByCallId.set(tc.id, toolSeq);
          }
          this.emit(
            AgentEventType.ROUND_COMPLETED,
            { roundIndex, executedToolCount: 0 },
            sessionId,
            roundIndex,
          );
          continue;
        }

        if (!hasToolCalls) {
          notePassStep(text.length > 0, []);
          const completeCtx: CompleteDecideCtx = {
            directive: HookDirective.CONTINUE,
            sessionId,
            roundIndex,
            values: {},
            response,
            finalText: response.rawText,
            reason: "completed",
            fireCount: ++completeDecideFires,
            maxRounds,
            remainingExtraRounds: Math.max(0, maxExtraRounds - grantedExtraRounds),
          };
          await this.hooks.runAsync(HookPoint.COMPLETE_DECIDE, completeCtx);
          if (completeCtx.directive === HookDirective.SHORT_CIRCUIT && completeCtx.inject) {
            await ctx.onIntermediateMessage(
              { role: "assistant", content: response.rawText, _guard_rejected: true },
              roundIndex,
            );
            await ctx.onIntermediateMessage({ role: "user", content: completeCtx.inject }, roundIndex);
            if (completeCtx.extraRounds && completeCtx.extraRounds > 0) {
              const allowed = Math.min(
                completeCtx.extraRounds,
                Math.max(0, maxExtraRounds - grantedExtraRounds),
              );
              grantedExtraRounds += allowed;
              maxRounds += allowed;
            }
            continue;
          }
          finalText = completeCtx.finalText;
          captureFinalReasoning(response);
          this.emit(
            AgentEventType.ROUND_COMPLETED,
            { roundIndex, executedToolCount: 0 },
            sessionId,
            roundIndex,
          );
          exitedNormally = true;
          break;
        }

        // Tool batch execution
        const batchBeforeCtx: ToolsBatchBeforeCtx = {
          directive: HookDirective.CONTINUE,
          sessionId,
          roundIndex,
          values: {},
          toolCalls: sanitizedCalls as unknown as Record<string, unknown>[],
        };
        await this.hooks.runAsync(HookPoint.TOOLS_BATCH_BEFORE, batchBeforeCtx);
        if (batchBeforeCtx.directive === HookDirective.BREAK) {
          finalText = response.rawText;
          captureFinalReasoning(response);
          exitedNormally = true;
          break;
        }
        const effectiveCalls = batchBeforeCtx.toolCalls as unknown as LLMToolCall[];
        truncRetries = 0;

        // Persist intermediate assistant message with tool_calls (+1 message SQL, +0 session_control SQL).
        const assistantMsg: LLMMessage = {
          role: "assistant",
          content: response.rawText,
          tool_calls: effectiveCalls,
        };
        if (response.think) assistantMsg.reasoning_content = response.think;
        if (response.thinkingBlocks?.length) assistantMsg.thinking_blocks = response.thinkingBlocks;
        if ((response.think || response.thinkingBlocks?.length) && this.config.model) {
          assistantMsg._reasoning_model = this.config.model;
        }
        const assistantSeq = await ctx.onIntermediateMessage(assistantMsg, roundIndex);
        persistedAssistantSeq = assistantSeq;
        if (text.length > 0) {
          lastNonEmptyAssistantText = response.rawText;
          lastNonEmptyAssistantSeq = assistantSeq;
        }

        if (batchBeforeCtx.directive === HookDirective.SKIP) {
          const skipOut = batchBeforeCtx.toolOutput ?? "[skipped]";
          for (const tc of effectiveCalls) {
            const toolSeq = await ctx.onIntermediateMessage(
              { role: "tool", tool_call_id: tc.id, name: tc.function.name, content: skipOut },
              roundIndex,
            );
            if (toolSeq > 0) toolSeqByCallId.set(tc.id, toolSeq);
          }
          this.emit(
            AgentEventType.ROUND_COMPLETED,
            { roundIndex, executedToolCount: 0 },
            sessionId,
            roundIndex,
          );
          continue;
        }

        const canRunParallel =
          this.config.parallelToolCalls &&
          effectiveCalls.length > 1 &&
          effectiveCalls.every((tc) => {
            const rt = this.toolRegistry?.get(tc.function.name);
            return asyncCapableFor(rt?.definition, parseToolCallArgs(tc));
          });

        const runToolBefore = async (tc: LLMToolCall): Promise<ToolBeforeCtx> => {
          const toolName = tc.function.name;
          const toolArgs = parseToolCallArgs(tc);
          const beforeCtx: ToolBeforeCtx = {
            directive: HookDirective.CONTINUE,
            sessionId,
            roundIndex,
            values: {},
            toolCallId: tc.id,
            toolName,
            toolArgs,
          };
          await this.hooks.runAsync(HookPoint.TOOL_BEFORE, beforeCtx);
          return beforeCtx;
        };

        const executePrepared = async (
          tc: LLMToolCall,
          beforeCtx: ToolBeforeCtx,
          execSignal: AbortSignal | undefined,
        ): Promise<{
          toolCallId: string;
          toolName: string;
          output: string;
          failed: boolean;
          breakAfter: boolean;
        }> => {
          if (execSignal?.aborted) {
            if (execSignal.reason instanceof SessionLeaseLost) throw execSignal.reason;
            throw new CancellationRequested(String(execSignal.reason ?? "cancelled"));
          }

          let output = "";
          let failed = false;
          if (beforeCtx.directive === HookDirective.SKIP) {
            output = beforeCtx.toolOutput ?? "";
          } else {
            this.emit(
              AgentEventType.TOOL_CALL_STARTED,
              { name: beforeCtx.toolName, toolInput: beforeCtx.toolArgs, toolCallId: tc.id },
              sessionId,
              roundIndex,
            );

            for (let attempt = 0; attempt < 2; attempt++) {
              try {
                if (allowedToolNames !== null && !allowedToolNames.has(beforeCtx.toolName)) {
                  output = `Error: Tool '${beforeCtx.toolName}' is not permitted in this round.`;
                  failed = true;
                  break;
                }
                const effectiveTools =
                  allowedToolNames ?? (this.toolRegistry ? new Set(this.toolRegistry.names()) : null);
                const raw = await runWithToolRuntimeContext(
                  {
                    sessionId,
                    store,
                    sendIndex,
                    assistantSeq,
                    toolCallId: tc.id,
                    ownerEpoch: ctx.ownerEpoch ?? null,
                    cancelSeq: ctx.cancelSeq ?? null,
                    signal: execSignal,
                    runtime: this.runtime,
                    descriptor: this.descriptor,
                    toolRegistry: this.toolRegistry,
                    effectiveTools,
                    role: execRole,
                    config: this.config,
                    hooks: this.hooks,
                    runtimeEnv: this.runtimeEnv,
                    bus: this.bus,
                    messagedTargets: ctx.messagedTargets ?? null,
                  },
                  () => this.toolRegistry!.invokeAsync(beforeCtx.toolName, beforeCtx.toolArgs),
                );
                output = typeof raw === "string" ? raw : JSON.stringify(raw ?? "");
                failed = false;
                break;
              } catch (err) {
                if (err instanceof SessionLeaseLost || err instanceof CancellationRequested) {
                  throw err;
                }
                if (execSignal?.aborted) {
                  if (execSignal.reason instanceof SessionLeaseLost) throw execSignal.reason;
                  throw new CancellationRequested(String(execSignal.reason ?? "cancelled"));
                }
                if (err instanceof ToolNotFound || err instanceof ToolValidationError) {
                  output = `Error: ${err.message}`;
                  failed = true;
                  break;
                }
                const errCtx: ToolErrorCtx = {
                  directive: HookDirective.CONTINUE,
                  sessionId,
                  roundIndex,
                  values: {},
                  toolCallId: tc.id,
                  toolName: beforeCtx.toolName,
                  toolArgs: beforeCtx.toolArgs,
                  error: err,
                };
                await this.hooks.runAsync(HookPoint.TOOL_ERROR, errCtx);
                if (errCtx.directive === HookDirective.SHORT_CIRCUIT && attempt === 0) {
                  continue; // single retry
                }
                if (errCtx.directive === HookDirective.SKIP) {
                  output = errCtx.toolOutput ?? "";
                  failed = false;
                  break;
                }
                output = `Error: ${err instanceof Error ? err.message : String(err)}`;
                failed = true;
                break;
              }
            }
          }

          const afterCtx: ToolAfterCtx = {
            directive: HookDirective.CONTINUE,
            sessionId,
            roundIndex,
            values: {},
            toolCallId: tc.id,
            toolName: beforeCtx.toolName,
            toolArgs: beforeCtx.toolArgs,
            output,
            failed,
          };
          await this.hooks.runAsync(HookPoint.TOOL_AFTER, afterCtx);
          if (afterCtx.failed) {
            this.emit(
              AgentEventType.TOOL_CALL_FAILED,
              { name: afterCtx.toolName, output: afterCtx.output, toolCallId: tc.id },
              sessionId,
              roundIndex,
            );
          }
          this.emit(
            AgentEventType.TOOL_CALL_COMPLETED,
            { name: afterCtx.toolName, output: afterCtx.output, toolCallId: tc.id, failed: afterCtx.failed },
            sessionId,
            roundIndex,
          );
          return {
            toolCallId: tc.id,
            toolName: afterCtx.toolName,
            output: truncateToolOutput(afterCtx.output, this.config.toolResultMaxChars),
            failed: afterCtx.failed,
            breakAfter: afterCtx.directive === HookDirective.BREAK,
          };
        };

        notePassStep(
          text.length > 0,
          effectiveCalls.map((tc) => tc.function.name),
        );

        const batchResults: { toolCallId: string; toolName: string; output: string; failed: boolean }[] = [];
        const abortGraceMs = Math.max(50, Math.trunc((this.config.stopPolicy?.abortToolS ?? 2) * 1000));
        if (canRunParallel) {
          // Run TOOL_BEFORE serially in call order before launching concurrent tool handlers.
          const prepared: { tc: LLMToolCall; beforeCtx: ToolBeforeCtx }[] = [];
          for (const tc of effectiveCalls) {
            prepared.push({ tc, beforeCtx: await runToolBefore(tc) });
          }

          const batchAc = new AbortController();
          let fatalErr: unknown = null;
          let triggerFatal!: () => void;
          const fatalSignal = new Promise<void>((resolve) => {
            triggerFatal = resolve;
          });
          const recordFatal = (reason: unknown): void => {
            if (fatalErr === null) {
              fatalErr = reason;
              batchAc.abort(reason);
              triggerFatal();
            }
          };
          const onOuterAbort = () => {
            const err =
              signal?.reason instanceof SessionLeaseLost
                ? signal.reason
                : new CancellationRequested(String(signal?.reason ?? "cancelled"));
            recordFatal(err);
          };
          if (signal) {
            if (signal.aborted) onOuterAbort();
            else signal.addEventListener("abort", onOuterAbort, { once: true });
          }
          const concurrency = Math.max(1, Math.trunc(this.config.toolBatchConcurrency ?? 4));
          const slots: (
            | Promise<
                PromiseSettledResult<{
                  toolCallId: string;
                  toolName: string;
                  output: string;
                  failed: boolean;
                  breakAfter: boolean;
                }>
              >
            | undefined
          )[] = new Array(prepared.length);
          let breakTriggered = false;
          let nextIdx = 0;

          const worker = async (): Promise<void> => {
            while (true) {
              if (fatalErr !== null || breakTriggered) return;
              const idx = nextIdx++;
              if (idx >= prepared.length) return;
              const item = prepared[idx]!;
              const p = executePrepared(item.tc, item.beforeCtx, batchAc.signal).then(
                (value) => {
                  if (value.breakAfter) {
                    breakTriggered = true;
                  }
                  return { status: "fulfilled" as const, value };
                },
                (reason) => {
                  recordFatal(reason);
                  return { status: "rejected" as const, reason };
                },
              );
              slots[idx] = p;
              await p;
            }
          };

          try {
            const workers = Array.from({ length: Math.min(concurrency, prepared.length) }, () => worker());
            const allDone = Promise.allSettled(workers);
            await Promise.race([allDone, fatalSignal]);
            if (fatalErr !== null) {
              // Ensure all started slot promises settle (bounded by abortToolS) before propagating.
              const started = slots.filter((s): s is NonNullable<(typeof slots)[number]> => s !== undefined);
              if (started.length > 0) {
                let timer: NodeJS.Timeout | undefined;
                try {
                  await Promise.race([
                    Promise.allSettled(started),
                    new Promise<void>((resolve) => {
                      timer = setTimeout(resolve, abortGraceMs);
                      timer.unref?.();
                    }),
                  ]);
                } finally {
                  if (timer !== undefined) clearTimeout(timer);
                }
              }
              throw fatalErr;
            }
            for (let i = 0; i < prepared.length; i++) {
              const slot = slots[i];
              if (!slot) {
                const rem = prepared[i]!.tc;
                const skipMsg = "[skipped: tool.after hook stopped the batch]";
                const skipToolSeq = await ctx.onIntermediateMessage(
                  { role: "tool", tool_call_id: rem.id, name: rem.function.name, content: skipMsg },
                  roundIndex,
                );
                if (skipToolSeq > 0) toolSeqByCallId.set(rem.id, skipToolSeq);
                batchResults.push({
                  toolCallId: rem.id,
                  toolName: rem.function.name,
                  output: skipMsg,
                  failed: false,
                });
                continue;
              }
              const item = await slot;
              if (item.status !== "fulfilled") throw item.reason;
              const res = item.value;
              const toolSeq = await ctx.onIntermediateMessage(
                { role: "tool", tool_call_id: res.toolCallId, name: res.toolName, content: res.output },
                roundIndex,
              );
              if (toolSeq > 0) toolSeqByCallId.set(res.toolCallId, toolSeq);
              batchResults.push({
                toolCallId: res.toolCallId,
                toolName: res.toolName,
                output: res.output,
                failed: res.failed,
              });
              if (res.breakAfter) {
                for (let j = i + 1; j < prepared.length; j++) {
                  const rem = prepared[j]!.tc;
                  const remSlot = slots[j];
                  if (remSlot) {
                    const remSettled = await remSlot;
                    if (remSettled.status === "fulfilled") {
                      const rr = remSettled.value;
                      const rrSeq = await ctx.onIntermediateMessage(
                        { role: "tool", tool_call_id: rr.toolCallId, name: rr.toolName, content: rr.output },
                        roundIndex,
                      );
                      if (rrSeq > 0) toolSeqByCallId.set(rr.toolCallId, rrSeq);
                      batchResults.push({
                        toolCallId: rr.toolCallId,
                        toolName: rr.toolName,
                        output: rr.output,
                        failed: rr.failed,
                      });
                      continue;
                    }
                  }
                  const skipMsg = "[skipped: tool.after hook stopped the batch]";
                  const skipToolSeq = await ctx.onIntermediateMessage(
                    { role: "tool", tool_call_id: rem.id, name: rem.function.name, content: skipMsg },
                    roundIndex,
                  );
                  if (skipToolSeq > 0) toolSeqByCallId.set(rem.id, skipToolSeq);
                  batchResults.push({
                    toolCallId: rem.id,
                    toolName: rem.function.name,
                    output: skipMsg,
                    failed: false,
                  });
                }
                break;
              }
            }
          } finally {
            signal?.removeEventListener("abort", onOuterAbort);
          }
        } else {
          for (let i = 0; i < effectiveCalls.length; i++) {
            const tc = effectiveCalls[i]!;
            if (signal?.aborted) {
              if (signal.reason instanceof SessionLeaseLost) throw signal.reason;
              throw new CancellationRequested(String(signal.reason ?? "cancelled"));
            }
            const beforeCtx = await runToolBefore(tc);
            let res: Awaited<ReturnType<typeof executePrepared>>;
            if (signal) {
              const execPromise = executePrepared(tc, beforeCtx, signal);
              // Prevent unhandled rejection if abortGraceMs elapses before hung tool settles
              execPromise.catch(() => {});
              let graceTimer: NodeJS.Timeout | undefined;
              let onSerialAbort: (() => void) | undefined;
              const abortRace = new Promise<never>((_resolve, reject) => {
                onSerialAbort = () => {
                  const abortErr =
                    signal.reason instanceof SessionLeaseLost
                      ? signal.reason
                      : new CancellationRequested(String(signal.reason ?? "cancelled"));
                  graceTimer = setTimeout(() => reject(abortErr), abortGraceMs);
                  graceTimer.unref?.();
                };
                if (signal.aborted) onSerialAbort();
                else signal.addEventListener("abort", onSerialAbort, { once: true });
              });
              try {
                res = await Promise.race([execPromise, abortRace]);
              } finally {
                if (graceTimer !== undefined) clearTimeout(graceTimer);
                if (onSerialAbort) signal.removeEventListener("abort", onSerialAbort);
              }
            } else {
              res = await executePrepared(tc, beforeCtx, signal);
            }
            const toolSeq = await ctx.onIntermediateMessage(
              { role: "tool", tool_call_id: res.toolCallId, name: res.toolName, content: res.output },
              roundIndex,
            );
            if (toolSeq > 0) toolSeqByCallId.set(res.toolCallId, toolSeq);
            batchResults.push({
              toolCallId: res.toolCallId,
              toolName: res.toolName,
              output: res.output,
              failed: res.failed,
            });
            if (res.breakAfter) {
              // Persist synthetic skipped tool responses for all remaining calls so next round never HTTP 400s!
              for (let j = i + 1; j < effectiveCalls.length; j++) {
                const rem = effectiveCalls[j]!;
                const skipMsg = "[skipped: tool.after hook stopped the batch]";
                const skipToolSeq = await ctx.onIntermediateMessage(
                  { role: "tool", tool_call_id: rem.id, name: rem.function.name, content: skipMsg },
                  roundIndex,
                );
                if (skipToolSeq > 0) toolSeqByCallId.set(rem.id, skipToolSeq);
                batchResults.push({
                  toolCallId: rem.id,
                  toolName: rem.function.name,
                  output: skipMsg,
                  failed: false,
                });
              }
              break;
            }
          }
        }

        const batchAfterCtx: ToolsBatchAfterCtx = {
          directive: HookDirective.CONTINUE,
          sessionId,
          roundIndex,
          values: {},
          toolCalls: effectiveCalls as unknown as Record<string, unknown>[],
          results: batchResults,
        };
        await this.hooks.runAsync(HookPoint.TOOLS_BATCH_AFTER, batchAfterCtx);

        const roundEndCtx: RoundEndCtx = {
          directive: HookDirective.CONTINUE,
          sessionId,
          roundIndex,
          values: {},
          executedToolCount: batchResults.length,
        };
        await this.hooks.runAsync(HookPoint.ROUND_END, roundEndCtx);
        this.emit(
          AgentEventType.ROUND_COMPLETED,
          { roundIndex, executedToolCount: batchResults.length },
          sessionId,
          roundIndex,
        );
        if (passRequested()) {
          const siblingFailed = batchResults.some((r) => r.failed && r.toolName !== "pass_turn");
          const needsStructuredText =
            this.config.responseFormat != null &&
            response.rawText.trim().length === 0 &&
            !lastNonEmptyAssistantText;
          if (siblingFailed || needsStructuredText) {
            clearPassRequest();
            const notice = siblingFailed
              ? "[系统] 本轮有并行的工具调用失败，已忽略 pass_turn，请先处理失败结果。"
              : "[系统] 当前任务要求输出符合 responseFormat 的结构化内容，不能空文本直接 pass_turn。";
            await ctx.onIntermediateMessage({ role: "user", content: notice }, roundIndex);
            continue;
          }
          turnPassed = true;
          finalAssistantPersisted = true;
          if (response.rawText.trim().length > 0) {
            finalText = response.rawText;
          } else if (lastNonEmptyAssistantText) {
            // Design 188 backward scan: recover earlier non-empty assistant answer produced in this turn
            finalText = lastNonEmptyAssistantText;
            if (lastNonEmptyAssistantSeq !== null) {
              persistedAssistantSeq = lastNonEmptyAssistantSeq;
            }
          } else {
            // Also scan current turn's history backwards to the turn's initial user message
            let recovered = "";
            for (let k = history.length - 1; k >= turnHistoryStart; k--) {
              const hm = history[k]!;
              if (
                hm.role === "assistant" &&
                hm._guard_rejected !== true &&
                typeof hm.content === "string" &&
                hm.content.trim().length > 0
              ) {
                recovered = hm.content;
                break;
              }
            }
            finalText = recovered;
          }
          exitedNormally = true;
          break;
        }
        if (
          batchAfterCtx.directive === HookDirective.BREAK ||
          roundEndCtx.directive === HookDirective.BREAK
        ) {
          finalAssistantPersisted = true;
          finalText = response.rawText || lastNonEmptyAssistantText;
          exitedNormally = true;
          break;
        }

        // If this was the final allowed round, consult COMPLETE_DECIDE(reason="hit_round_limit")
        if (roundIndex === maxRounds - 1) {
          const limitCtx: CompleteDecideCtx = {
            directive: HookDirective.CONTINUE,
            sessionId,
            roundIndex,
            values: {},
            response: lastResponse,
            finalText: lastNonEmptyAssistantText,
            reason: "hit_round_limit",
            fireCount: ++completeDecideFires,
            maxRounds,
            remainingExtraRounds: Math.max(0, maxExtraRounds - grantedExtraRounds),
          };
          await this.hooks.runAsync(HookPoint.COMPLETE_DECIDE, limitCtx);
          if (
            limitCtx.directive === HookDirective.SHORT_CIRCUIT &&
            limitCtx.extraRounds &&
            limitCtx.extraRounds > 0
          ) {
            const allowed = Math.min(limitCtx.extraRounds, Math.max(0, maxExtraRounds - grantedExtraRounds));
            if (allowed > 0) {
              grantedExtraRounds += allowed;
              maxRounds += allowed;
              if (limitCtx.inject) {
                await ctx.onIntermediateMessage({ role: "user", content: limitCtx.inject }, roundIndex);
              }
            }
          }
        }
      }

      if (!exitedNormally && status === "completed") {
        status = "failed";
        errorCode = "max_rounds_exceeded";
        error = `Agent exceeded maxRounds (${maxRounds}) without completing`;
        finalText = lastNonEmptyAssistantText;
        finalAssistantPersisted = true;
      }

      if (status === "completed" && !turnPassed && this.config.responseFormat != null) {
        const rf = this.config.responseFormat;
        const rfType = typeof rf.type === "string" ? rf.type : null;
        if (rfType === "json_schema" || rfType === "json_object") {
          const jsBlock =
            rfType === "json_schema" &&
            rf.json_schema &&
            typeof rf.json_schema === "object" &&
            !Array.isArray(rf.json_schema)
              ? (rf.json_schema as Record<string, unknown>)
              : null;
          const schema =
            jsBlock &&
            jsBlock.schema &&
            typeof jsBlock.schema === "object" &&
            !Array.isArray(jsBlock.schema)
              ? (jsBlock.schema as Record<string, unknown>)
              : null;
          try {
            structuredOutput = parseStructured(finalText, { schema });
          } catch (sErr) {
            if (sErr instanceof StructuredOutputError) {
              status = "failed";
              errorCode = "structured_output_invalid";
              error = sErr.message;
              structuredOutput = null;
            } else {
              throw sErr;
            }
          }
        }
      }
    } catch (err) {
      if (err instanceof SessionLeaseLost) {
        leaseLost = true;
        throw err;
      }
      if (signal?.reason instanceof SessionLeaseLost) {
        leaseLost = true;
        throw signal.reason;
      }
      if (err instanceof CancellationRequested || signal?.aborted) {
        const reason =
          err instanceof CancellationRequested
            ? err.message
            : signal?.reason != null
              ? String(signal.reason)
              : err instanceof Error
                ? err.message
                : "cancelled";
        status = "cancelled";
        error = reason;
        errorCode = "cancelled";
        this.emit(AgentEventType.LOOP_CANCELLED, { reason }, sessionId, roundsExecuted);
      } else if (err instanceof CompactionFailed) {
        status = "failed";
        error = err.message;
        errorCode = "context_budget_exceeded";
        this.emit(
          AgentEventType.LLM_DEGRADED,
          { reason: "compaction_failed", error: err.message },
          sessionId,
          roundsExecuted,
        );
      } else if (err instanceof LLMNonRetryable) {
        status = "failed";
        error = err.message;
        errorCode = "non_retryable";
        this.emit(
          AgentEventType.LLM_DEGRADED,
          { reason: "non_retryable", error: err.message },
          sessionId,
          roundsExecuted,
        );
      } else if (err instanceof LLMTimeout) {
        status = "failed";
        error = err.message;
        errorCode = "llm_timeout";
        this.emit(
          AgentEventType.LLM_DEGRADED,
          { reason: "timeout", error: err.message },
          sessionId,
          roundsExecuted,
        );
      } else if (err instanceof LLMRetryExhausted) {
        status = "failed";
        error = err.message;
        errorCode = "llm_retry_exhausted";
        this.emit(
          AgentEventType.LLM_DEGRADED,
          { reason: "retry_exhausted", error: err.message },
          sessionId,
          roundsExecuted,
        );
      } else {
        status = "failed";
        error = err instanceof Error ? err.message : String(err);
        errorCode = "agent_error";
        this.emit(AgentEventType.AGENT_ERROR, { error }, sessionId, roundsExecuted);
      }
    } finally {
      discardQueuedImages(imageQueueKey);
      if (leaseLost) {
        this.emit(
          AgentEventType.SESSION_ENDED,
          { status: "lease_lost", rounds: roundsExecuted, finalTextLength: finalText.length },
          sessionId,
          roundsExecuted,
        );
      } else {
        const endCtx: SessionEndCtx = {
          directive: HookDirective.CONTINUE,
          sessionId,
          roundIndex: roundsExecuted,
          values: {},
          status,
          finalText,
          rounds: roundsExecuted,
        };
        await this.hooks.runAsync(HookPoint.SESSION_END, endCtx);
        if (this.config.memory) {
          try {
            await this.config.memory.remember({
              snapshot: {
                sessionId: sessionId ?? "",
                messages: [...history],
                finalText,
                rounds: roundsExecuted,
                status,
                metadata: {},
              },
              sessionId,
            });
          } catch (err) {
            this.emit(
              AgentEventType.MEMORY_FAILED,
              {
                phase: "remember",
                error_type: err instanceof Error ? err.name : typeof err,
                error_message: (err instanceof Error ? err.message : String(err)).slice(0, 500),
              },
              sessionId,
              roundsExecuted,
            );
          }
        }
        this.emit(
          AgentEventType.SESSION_ENDED,
          { status, rounds: roundsExecuted, finalTextLength: finalText.length },
          sessionId,
          roundsExecuted,
        );
      }
    }

    return {
      status,
      finalText,
      structuredOutput,
      rounds: roundsExecuted,
      usage: totalUsage,
      sendIndex,
      resultSeq: persistedAssistantSeq,
      error,
      errorCode,
      turnPassed,
      passReason: currentPassTurn()?.reason ?? null,
      finalAssistantPersisted,
      foldStatsInvalidated,
      finalReasoningContent,
      finalThinkingBlocks,
      finalReasoningModel,
    };
  }
}
