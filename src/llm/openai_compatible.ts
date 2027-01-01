import { coerceCapabilities, type ModelCapabilities } from "./capabilities.js";
import type { AttachmentReader } from "./multimodal.js";
import { createIdleTimeout, type IdleTimeoutHandle, parseSseStream } from "./sse.js";
import {
  applyOpenAIThinking,
  isThinkingParamRejection,
  markReasonUnsupported,
  normalizeReasoningEffort,
  type ReasoningEffort,
  stripOpenAIThinkingKeys,
} from "./thinking_control.js";
import {
  type LLMCompleteCallbacks,
  LLMNonRetryable,
  type LLMRequest,
  LLMResponse,
  LLMRetryExhausted,
  type LLMService,
  type LLMStreamChunk,
  LLMTimeout,
  type LLMToolCall,
  type OpenAICompatibleChatConfig,
} from "./types.js";
import { emptyUsage, type LLMTokenUsage, normalizeUsage } from "./usage.js";

const RETRYABLE_4XX_STATUSES = new Set([408, 409, 429]);

function isPermanentHttpStatus(status: number): boolean {
  return status >= 400 && status < 500 && !RETRYABLE_4XX_STATUSES.has(status);
}

function parseRetryAfterMs(headers: Headers | undefined): number | null {
  if (!headers) return null;
  const msRaw = headers.get("retry-after-ms");
  if (msRaw) {
    const n = Number(msRaw.trim());
    if (Number.isFinite(n) && n >= 0) return Math.min(30_000, Math.trunc(n));
  }
  const raw = headers.get("retry-after");
  if (!raw) return null;
  const trimmed = raw.trim();
  const secs = Number(trimmed);
  if (Number.isFinite(secs) && secs >= 0) {
    return Math.min(30_000, Math.trunc(secs * 1000));
  }
  const parsedDate = Date.parse(trimmed);
  if (Number.isFinite(parsedDate)) {
    return Math.min(30_000, Math.max(0, parsedDate - Date.now()));
  }
  return null;
}

export class HttpStatusError extends Error {
  readonly status: number;
  readonly body: string;
  readonly retryAfterMs: number | null;

  constructor(status: number, body: string, retryAfterMs: number | null = null) {
    super(`HTTP ${status}: ${body.slice(0, 400)}`);
    this.name = "HttpStatusError";
    this.status = status;
    this.body = body;
    this.retryAfterMs = retryAfterMs;
  }
}

function throwInBandOpenAIError(errObj: unknown, attempt: number): never {
  const rec = errObj && typeof errObj === "object" ? (errObj as Record<string, unknown>) : {};
  const msg = typeof rec.message === "string" ? rec.message : JSON.stringify(errObj);
  const rawCode = rec.code ?? rec.status;
  const numericStatus =
    typeof rawCode === "number" ? rawCode : Number.isFinite(Number(rawCode)) ? Number(rawCode) : null;
  const errType = String(rec.type ?? "").toLowerCase();
  const errCodeStr = String(rec.code ?? "").toLowerCase();
  const httpErr = new HttpStatusError(numericStatus ?? 500, msg);
  if (
    (numericStatus !== null && isPermanentHttpStatus(numericStatus)) ||
    errType === "invalid_request_error" ||
    errType === "authentication_error" ||
    errType === "permission_error" ||
    errCodeStr === "invalid_api_key" ||
    errCodeStr === "insufficient_quota" ||
    errCodeStr === "context_length_exceeded"
  ) {
    throw new LLMNonRetryable({
      attempts: attempt,
      lastError: httpErr,
      statusCode: numericStatus,
    });
  }
  throw httpErr;
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason ?? new Error("aborted"));
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = (): void => {
      clearTimeout(timer);
      reject(signal?.reason ?? new Error("aborted"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

class CallbackError extends Error {
  readonly original: unknown;
  constructor(original: unknown) {
    super("LLM callback error");
    this.name = "CallbackError";
    this.original = original;
  }
}

/**
 * Only treat genuine client-side idle/abort timeouts as `LLMTimeout`.
 * Never misclassify retryable HTTP 408/504/5xx `HttpStatusError` bodies mentioning "timeout"
 * as non-retryable `LLMTimeout`.
 */
function isIdleTimeoutError(err: unknown, idle?: IdleTimeoutHandle): boolean {
  if (err instanceof HttpStatusError) return false;
  if (idle?.signal.aborted) {
    const reason = idle.signal.reason;
    return reason instanceof Error && reason.name === "TimeoutError";
  }
  return err instanceof Error && err.name === "TimeoutError";
}

function normalizeUrl(baseUrl: string, suffix: string): string {
  const clean = baseUrl.replace(/\/+$/, "");
  if (clean.endsWith(suffix)) return clean;
  return `${clean}${suffix}`;
}

function extractReasoningDelta(delta: Record<string, unknown>): string {
  const v = delta.reasoning_content ?? delta.reasoning ?? delta.thinking;
  return typeof v === "string" ? v : "";
}

interface ToolCallAcc {
  id: string;
  type: "function";
  name: string;
  arguments: string;
}

function finalizeToolCalls(acc: Map<number, ToolCallAcc>): LLMToolCall[] {
  return [...acc.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([, tc], idx) => ({
      id: tc.id || `call_${idx}`,
      type: "function" as const,
      function: {
        name: tc.name,
        arguments: tc.arguments,
      },
    }));
}

function hasAnyNumericUsage(u: LLMTokenUsage): boolean {
  for (const v of Object.values(u)) {
    if (typeof v === "number" && Number.isFinite(v)) {
      return true;
    }
  }
  return false;
}

function mergeStreamUsage(prev: LLMTokenUsage | null, rawUsage: unknown): LLMTokenUsage | null {
  if (!rawUsage || typeof rawUsage !== "object" || Array.isArray(rawUsage)) {
    return prev;
  }
  if (Object.keys(rawUsage as Record<string, unknown>).length === 0) {
    return prev;
  }
  const next = normalizeUsage(rawUsage);
  if (!hasAnyNumericUsage(next)) {
    return prev;
  }
  if (prev === null) {
    return next;
  }
  const merged: LLMTokenUsage = { ...prev };
  for (const [k, nv] of Object.entries(next)) {
    const pv = prev[k];
    if (typeof nv === "number" && Number.isFinite(nv)) {
      if (nv > 0 || typeof pv !== "number" || !Number.isFinite(pv) || pv <= 0) {
        merged[k] = nv;
      }
    } else if (nv !== null && nv !== undefined && (pv === null || pv === undefined)) {
      merged[k] = nv;
    }
  }
  if (
    typeof merged.prompt_tokens === "number" &&
    typeof merged.completion_tokens === "number" &&
    (merged.total_tokens === null || merged.total_tokens < merged.prompt_tokens + merged.completion_tokens)
  ) {
    merged.total_tokens = merged.prompt_tokens + merged.completion_tokens;
  }
  return merged;
}

export class OpenAICompatibleChatClient implements LLMService {
  readonly config: Required<
    Pick<
      OpenAICompatibleChatConfig,
      | "baseUrl"
      | "apiKey"
      | "model"
      | "timeoutS"
      | "maxTokens"
      | "temperature"
      | "maxRetries"
      | "retryBaseDelayS"
      | "stream"
    >
  > & {
    requestExtra: Record<string, unknown>;
    reason: boolean | null;
    reasoningEffort: ReasoningEffort | null;
    headers: Record<string, string>;
    attachmentReader: AttachmentReader | null;
  };
  readonly capabilities: ModelCapabilities;
  private readonly fetchImpl: typeof globalThis.fetch;

  constructor(config: OpenAICompatibleChatConfig) {
    this.config = {
      baseUrl: config.baseUrl,
      apiKey: config.apiKey,
      model: config.model,
      timeoutS: config.timeoutS ?? 180.0,
      maxTokens: config.maxTokens ?? 8000,
      temperature: config.temperature ?? 0.0,
      maxRetries: Math.max(0, config.maxRetries ?? 3),
      retryBaseDelayS: config.retryBaseDelayS ?? 0.5,
      stream: config.stream ?? true,
      requestExtra: config.requestExtra ? { ...config.requestExtra } : {},
      reason: config.reason ?? null,
      reasoningEffort: normalizeReasoningEffort(config.reasoningEffort),
      headers: config.headers ? { ...config.headers } : {},
      attachmentReader: config.attachmentReader ?? null,
    };
    this.capabilities = coerceCapabilities(config.capabilities, config.model).forModel(config.model);
    this.fetchImpl = config.fetch ?? globalThis.fetch;
  }

  private async buildPayload(
    request: LLMRequest,
    stream: boolean,
  ): Promise<{
    payload: Record<string, unknown>;
    model: string;
    injectedReason: boolean | null;
    injectedEffort: ReasoningEffort | null;
    injectedReasoningEffort: boolean;
  }> {
    const model = request.model || this.config.model;
    const caps = this.capabilities.forModel(model);
    const prepared = request.withStructuredFallback(caps);
    let payload: Record<string, unknown> = {
      model,
      messages: await prepared.toMessagesAsync(caps, {
        attachmentReader: this.config.attachmentReader,
      }),
      temperature: prepared.temperature ?? this.config.temperature,
      max_tokens: prepared.maxTokens ?? this.config.maxTokens,
      stream,
    };
    if (stream) {
      payload.stream_options = { include_usage: true };
    }
    if (prepared.tools && prepared.tools.length > 0) {
      payload.tools = prepared.tools;
    }
    if (prepared.toolChoice != null) {
      payload.tool_choice = prepared.toolChoice;
    }
    if (prepared.responseFormat != null) {
      payload.response_format = prepared.responseFormat;
    }
    const cfgExtra = this.config.requestExtra ?? {};
    const reqExtra = prepared.extra ?? {};
    const mergedExtra: Record<string, unknown> = { ...cfgExtra, ...reqExtra };
    const cfgBody = cfgExtra.extra_body;
    const reqBody = reqExtra.extra_body;
    if (
      cfgBody &&
      typeof cfgBody === "object" &&
      !Array.isArray(cfgBody) &&
      reqBody &&
      typeof reqBody === "object" &&
      !Array.isArray(reqBody)
    ) {
      mergedExtra.extra_body = {
        ...(cfgBody as Record<string, unknown>),
        ...(reqBody as Record<string, unknown>),
      };
    }
    const RESERVED_TOP = new Set(["messages", "stream"]);
    for (const [k, v] of Object.entries(mergedExtra)) {
      if (k === "extra_body" && v && typeof v === "object" && !Array.isArray(v)) {
        for (const [ek, ev] of Object.entries(v as Record<string, unknown>)) {
          if (!RESERVED_TOP.has(ek)) payload[ek] = ev;
        }
      } else {
        payload[k] = v;
      }
    }
    const reason = prepared.reason !== null ? prepared.reason : this.config.reason;
    const reasoningEffort = prepared.reasoningEffort ?? this.config.reasoningEffort;
    const applied = applyOpenAIThinking(payload, {
      baseUrl: this.config.baseUrl,
      model,
      reason,
      reasoningEffort,
    });
    payload = applied.payload;
    return {
      payload,
      model,
      injectedReason: applied.injectedReason,
      injectedEffort: applied.injectedEffort,
      injectedReasoningEffort: applied.injectedReasoningEffort,
    };
  }

  private async fetchOnce(
    payload: Record<string, unknown>,
    outerSignal?: AbortSignal,
    attempt = 1,
    startedAt = Date.now(),
    deadlineMs = startedAt + Math.max(100, Math.trunc(this.config.timeoutS * 1000)),
  ): Promise<{ resp: Response; idle: IdleTimeoutHandle }> {
    const url = normalizeUrl(this.config.baseUrl, "/chat/completions");
    if (outerSignal?.aborted) {
      throw outerSignal.reason ?? new Error("aborted");
    }
    const remainingMs = deadlineMs - Date.now();
    if (remainingMs <= 0) {
      throw new LLMTimeout({
        elapsedS: (Date.now() - startedAt) / 1000,
        attempts: attempt,
        totalTimeoutS: this.config.timeoutS,
      });
    }
    const idleTimeoutMs = Math.max(100, Math.trunc(this.config.timeoutS * 1000));
    const idle = createIdleTimeout(Math.max(1, remainingMs), idleTimeoutMs, outerSignal);

    try {
      const headers = new Headers({
        "content-type": "application/json",
        authorization: `Bearer ${this.config.apiKey}`,
      });
      for (const [hk, hv] of Object.entries(this.config.headers)) {
        headers.set(hk, hv);
      }
      const resp = await this.fetchImpl(url, {
        method: "POST",
        headers,
        body: JSON.stringify(payload),
        signal: idle.signal,
      });
      if (resp.ok) {
        // Headers arrived: switch from connect/headers budget to per-chunk idle timeout
        idle.touch();
        return { resp, idle };
      }
      const errBody = await resp.text().catch(() => "");
      const retryAfterMs = parseRetryAfterMs(resp.headers);
      idle.dispose();
      const httpErr = new HttpStatusError(resp.status, errBody, retryAfterMs);
      if (isPermanentHttpStatus(resp.status)) {
        throw new LLMNonRetryable({ attempts: attempt, lastError: httpErr, statusCode: resp.status });
      }
      throw httpErr;
    } catch (err) {
      const timedOut = isIdleTimeoutError(err, idle);
      idle.dispose();
      if (err instanceof LLMNonRetryable) throw err;
      if (outerSignal?.aborted) throw err;
      if (timedOut) {
        throw new LLMTimeout({
          elapsedS: (Date.now() - startedAt) / 1000,
          attempts: attempt,
          totalTimeoutS: this.config.timeoutS,
        });
      }
      throw err;
    }
  }

  private async fetchOnceWithThinkingFallback(
    built: {
      payload: Record<string, unknown>;
      model: string;
      injectedReason: boolean | null;
      injectedEffort: ReasoningEffort | null;
      injectedReasoningEffort: boolean;
    },
    outerSignal?: AbortSignal,
    attempt = 1,
    startedAt = Date.now(),
    deadlineMs = startedAt + Math.max(100, Math.trunc(this.config.timeoutS * 1000)),
  ): Promise<{ resp: Response; idle: IdleTimeoutHandle }> {
    try {
      return await this.fetchOnce(built.payload, outerSignal, attempt, startedAt, deadlineMs);
    } catch (err) {
      if (built.injectedReason !== null && err instanceof LLMNonRetryable && isThinkingParamRejection(err)) {
        markReasonUnsupported(this.config.baseUrl, built.model, built.injectedReason, built.injectedEffort);
        const stripped = stripOpenAIThinkingKeys(built.payload, {
          stripReasoningEffort: built.injectedReasoningEffort,
        });
        return await this.fetchOnce(stripped, outerSignal, attempt, startedAt, deadlineMs);
      }
      throw err;
    }
  }

  private async fetchWithThinkingFallback(
    built: {
      payload: Record<string, unknown>;
      model: string;
      injectedReason: boolean | null;
      injectedEffort: ReasoningEffort | null;
      injectedReasoningEffort: boolean;
    },
    outerSignal?: AbortSignal,
    startedAt = Date.now(),
    deadlineMs = startedAt + Math.max(100, Math.trunc(this.config.timeoutS * 1000)),
  ): Promise<{ resp: Response; idle: IdleTimeoutHandle }> {
    try {
      return await this.fetchWithRetry(built.payload, outerSignal, startedAt, deadlineMs);
    } catch (err) {
      if (built.injectedReason !== null && err instanceof LLMNonRetryable && isThinkingParamRejection(err)) {
        markReasonUnsupported(this.config.baseUrl, built.model, built.injectedReason, built.injectedEffort);
        const stripped = stripOpenAIThinkingKeys(built.payload, {
          stripReasoningEffort: built.injectedReasoningEffort,
        });
        return await this.fetchWithRetry(stripped, outerSignal, startedAt, deadlineMs);
      }
      throw err;
    }
  }

  private async fetchWithRetry(
    payload: Record<string, unknown>,
    outerSignal?: AbortSignal,
    startedAt = Date.now(),
    deadlineMs = startedAt + Math.max(100, Math.trunc(this.config.timeoutS * 1000)),
  ): Promise<{ resp: Response; idle: IdleTimeoutHandle }> {
    const maxAttempts = this.config.maxRetries + 1;
    let lastError: unknown;

    for (let attempt = 1; attempt <= maxAttempts; attempt++) {
      try {
        return await this.fetchOnce(payload, outerSignal, attempt, startedAt, deadlineMs);
      } catch (err) {
        if (err instanceof LLMNonRetryable) throw err;
        if (err instanceof LLMTimeout) throw err;
        if (outerSignal?.aborted) throw err;
        if (isIdleTimeoutError(err) || Date.now() >= deadlineMs) {
          throw new LLMTimeout({
            elapsedS: (Date.now() - startedAt) / 1000,
            attempts: attempt,
            totalTimeoutS: this.config.timeoutS,
          });
        }
        lastError = err;
      }

      if (attempt < maxAttempts) {
        const expMs = Math.min(30_000, Math.trunc(this.config.retryBaseDelayS * 1000 * 2 ** (attempt - 1)));
        const jitteredMs = Math.trunc(expMs * (0.75 + 0.5 * Math.random()));
        const retryAfter = lastError instanceof HttpStatusError ? lastError.retryAfterMs : null;
        const delayMs = retryAfter !== null ? Math.max(retryAfter, jitteredMs) : jitteredMs;
        const remainingMs = deadlineMs - Date.now();
        if (remainingMs <= 0 || delayMs >= remainingMs) {
          throw new LLMTimeout({
            elapsedS: (Date.now() - startedAt) / 1000,
            attempts: attempt,
            totalTimeoutS: this.config.timeoutS,
          });
        }
        await sleep(delayMs, outerSignal);
      }
    }

    if (lastError instanceof LLMTimeout) throw lastError;
    throw new LLMRetryExhausted({ attempts: maxAttempts, lastError });
  }

  private async *consumeResponseStream(
    resp: Response,
    idle: IdleTimeoutHandle,
    outerSignal?: AbortSignal,
    startedAt = Date.now(),
  ): AsyncIterable<LLMStreamChunk> {
    const contentType = resp.headers.get("content-type") ?? "";

    // Handle providers returning plain JSON even when stream=true
    if (!contentType.includes("text/event-stream") || !resp.body) {
      try {
        const json = (await resp.json()) as Record<string, unknown>;
        if (json.error) {
          throwInBandOpenAIError(json.error, 1);
        }
        const choices = (json.choices as Record<string, unknown>[] | undefined) ?? [];
        const first = choices[0] ?? {};
        const msg = (first.message as Record<string, unknown> | undefined) ?? {};
        const text = typeof msg.content === "string" ? msg.content : "";
        const think = extractReasoningDelta(msg);
        const rawCalls = Array.isArray(msg.tool_calls) ? (msg.tool_calls as LLMToolCall[]) : [];
        const usage = json.usage ? normalizeUsage(json.usage) : null;
        yield {
          deltaText: text,
          think,
          toolCalls: rawCalls,
          tokenUsage: usage,
          finishReason: typeof first.finish_reason === "string" ? first.finish_reason : null,
          rawEvent: json,
          isFinal: true,
        };
        return;
      } catch (err) {
        if (!outerSignal?.aborted && isIdleTimeoutError(err, idle)) {
          throw new LLMTimeout({
            elapsedS: (Date.now() - startedAt) / 1000,
            attempts: 1,
            totalTimeoutS: this.config.timeoutS,
          });
        }
        throw err;
      } finally {
        idle.dispose();
      }
    }

    const toolAcc = new Map<number, ToolCallAcc>();
    const idToSlotKey = new Map<string, number>();
    const lastSlotForIndex = new Map<number, number>();
    let nextSyntheticIdx = 0;
    let lastAssignedSlot: number | null = null;
    let usage: LLMTokenUsage | null = null;
    let finishReason: string | null = null;
    let sawFinal = false;

    try {
      for await (const ev of parseSseStream(resp.body, idle.signal, () => idle.touch())) {
        const data = ev.data.trim();
        if (!data) continue;
        if (data === "[DONE]") {
          sawFinal = true;
          yield {
            deltaText: "",
            think: "",
            toolCalls: finalizeToolCalls(toolAcc),
            tokenUsage: usage,
            finishReason,
            isFinal: true,
          };
          break;
        }
        let parsed: Record<string, unknown>;
        try {
          parsed = JSON.parse(data) as Record<string, unknown>;
        } catch {
          continue;
        }
        if (parsed.error) {
          throwInBandOpenAIError(parsed.error, 1);
        }
        let usageUpdated = false;
        if (parsed.usage) {
          const mergedUsage = mergeStreamUsage(usage, parsed.usage);
          if (mergedUsage !== usage) {
            usage = mergedUsage;
            usageUpdated = true;
          }
        }
        const choices = (parsed.choices as Record<string, unknown>[] | undefined) ?? [];
        const first = choices[0];
        if (!first) {
          if (usageUpdated && usage) {
            yield {
              deltaText: "",
              think: "",
              toolCalls: finalizeToolCalls(toolAcc),
              tokenUsage: usage,
              finishReason,
              rawEvent: parsed,
              isFinal: false,
            };
          }
          continue;
        }
        if (typeof first.finish_reason === "string" && first.finish_reason) {
          finishReason = first.finish_reason;
        }
        const delta = (first.delta as Record<string, unknown> | undefined) ?? {};
        const deltaText = typeof delta.content === "string" ? delta.content : "";
        const think = extractReasoningDelta(delta);
        const deltaToolCalls = Array.isArray(delta.tool_calls) ? delta.tool_calls : null;
        if (deltaToolCalls) {
          for (const rawTc of deltaToolCalls) {
            if (!rawTc || typeof rawTc !== "object") continue;
            const tc = rawTc as Record<string, unknown>;
            const rawIdx =
              typeof tc.index === "number" && Number.isInteger(tc.index) && tc.index >= 0 ? tc.index : null;
            const rawId = typeof tc.id === "string" && tc.id.length > 0 ? tc.id : null;
            let idx: number;
            if (rawId !== null) {
              const mapped = idToSlotKey.get(rawId);
              if (mapped !== undefined) {
                idx = mapped;
              } else if (rawIdx !== null) {
                const existingAtIdx = toolAcc.get(rawIdx);
                if (!existingAtIdx?.id || existingAtIdx.id === rawId) {
                  idx = rawIdx;
                } else {
                  while (toolAcc.has(nextSyntheticIdx)) nextSyntheticIdx += 1;
                  idx = nextSyntheticIdx++;
                }
                idToSlotKey.set(rawId, idx);
                lastSlotForIndex.set(rawIdx, idx);
              } else {
                while (toolAcc.has(nextSyntheticIdx)) nextSyntheticIdx += 1;
                idx = nextSyntheticIdx++;
                idToSlotKey.set(rawId, idx);
              }
            } else if (rawIdx !== null) {
              idx = lastSlotForIndex.get(rawIdx) ?? rawIdx;
            } else {
              if (lastAssignedSlot !== null) {
                idx = lastAssignedSlot;
              } else {
                while (toolAcc.has(nextSyntheticIdx)) nextSyntheticIdx += 1;
                idx = nextSyntheticIdx++;
              }
            }
            lastAssignedSlot = idx;
            let slot = toolAcc.get(idx);
            if (!slot) {
              slot = { id: "", type: "function", name: "", arguments: "" };
              toolAcc.set(idx, slot);
            }
            if (rawId !== null) slot.id = rawId;
            const fn = tc.function as Record<string, unknown> | undefined;
            if (fn) {
              if (typeof fn.name === "string" && fn.name) {
                // Avoid duplicating full tool name when gateways repeat function.name on each delta
                if (slot.name !== fn.name) {
                  slot.name += fn.name;
                }
              }
              if (typeof fn.arguments === "string") slot.arguments += fn.arguments;
            }
          }
        }
        yield {
          deltaText,
          think,
          deltaToolCalls: deltaToolCalls ?? undefined,
          toolCalls: finalizeToolCalls(toolAcc),
          tokenUsage: usage,
          finishReason,
          rawEvent: parsed,
          isFinal: false,
        };
      }
    } catch (err) {
      if (!outerSignal?.aborted && isIdleTimeoutError(err, idle)) {
        throw new LLMTimeout({
          elapsedS: (Date.now() - startedAt) / 1000,
          attempts: 1,
          totalTimeoutS: this.config.timeoutS,
        });
      }
      throw err;
    } finally {
      idle.dispose();
    }

    if (!sawFinal) {
      if (finishReason === null) {
        throw new Error("OpenAI SSE stream closed prematurely before [DONE] or finish_reason");
      }
      yield {
        deltaText: "",
        think: "",
        toolCalls: finalizeToolCalls(toolAcc),
        tokenUsage: usage,
        finishReason,
        isFinal: true,
      };
    }
  }

  async *stream(request: LLMRequest): AsyncIterable<LLMStreamChunk> {
    const built = await this.buildPayload(request, true);
    const startedAt = Date.now();
    const deadlineMs = startedAt + Math.max(100, Math.trunc(this.config.timeoutS * 1000));
    const { resp, idle } = await this.fetchWithThinkingFallback(built, request.signal, startedAt, deadlineMs);
    yield* this.consumeResponseStream(resp, idle, request.signal, startedAt);
  }

  async complete(request: LLMRequest, callbacks?: LLMCompleteCallbacks): Promise<LLMResponse> {
    const maxAttempts = this.config.maxRetries + 1;
    const startedAt = Date.now();
    const deadlineMs = startedAt + Math.max(100, Math.trunc(this.config.timeoutS * 1000));
    let lastError: unknown;

    for (let attempt = 1; attempt <= maxAttempts; attempt++) {
      if (request.signal?.aborted) {
        throw request.signal.reason ?? new Error("aborted");
      }
      let streamStarted = false;
      let emittedAnyDelta = false;
      try {
        if (!this.config.stream) {
          const built = await this.buildPayload(request, false);
          const { resp, idle } = await this.fetchOnceWithThinkingFallback(
            built,
            request.signal,
            attempt,
            startedAt,
            deadlineMs,
          );
          let json: Record<string, unknown>;
          try {
            json = (await resp.json()) as Record<string, unknown>;
          } catch (err) {
            if (!request.signal?.aborted && isIdleTimeoutError(err, idle)) {
              throw new LLMTimeout({
                elapsedS: (Date.now() - startedAt) / 1000,
                attempts: attempt,
                totalTimeoutS: this.config.timeoutS,
              });
            }
            throw err;
          } finally {
            idle.dispose();
          }
          if (json.error) {
            throwInBandOpenAIError(json.error, attempt);
          }
          const choices = (json.choices as Record<string, unknown>[] | undefined) ?? [];
          const first = choices[0] ?? {};
          const msg = (first.message as Record<string, unknown> | undefined) ?? {};
          const text = typeof msg.content === "string" ? msg.content : "";
          const think = extractReasoningDelta(msg);
          const rawCalls = Array.isArray(msg.tool_calls) ? (msg.tool_calls as LLMToolCall[]) : [];
          const response = new LLMResponse({
            rawText: text,
            think,
            toolCalls: rawCalls,
            tokenUsage: json.usage ? normalizeUsage(json.usage) : emptyUsage(),
            finishReason: typeof first.finish_reason === "string" ? first.finish_reason : null,
            rawCompletion: json,
          });
          try {
            await callbacks?.onStreamEnd?.(response);
          } catch (cbErr) {
            throw new CallbackError(cbErr);
          }
          return response;
        }

        const built = await this.buildPayload(request, true);
        const { resp, idle } = await this.fetchOnceWithThinkingFallback(
          built,
          request.signal,
          attempt,
          startedAt,
          deadlineMs,
        );
        streamStarted = true;
        let text = "";
        let think = "";
        let toolCalls: LLMToolCall[] = [];
        let usage: LLMTokenUsage | null = null;
        let finishReason: string | null = null;

        for await (const chunk of this.consumeResponseStream(resp, idle, request.signal, startedAt)) {
          if (chunk.deltaText) {
            text += chunk.deltaText;
            if (callbacks?.onChunkDeltaText) {
              emittedAnyDelta = true;
              try {
                await callbacks.onChunkDeltaText(chunk.deltaText);
              } catch (cbErr) {
                throw new CallbackError(cbErr);
              }
            }
          }
          if (chunk.think) {
            think += chunk.think;
            if (callbacks?.onChunkThink) {
              emittedAnyDelta = true;
              try {
                await callbacks.onChunkThink(chunk.think);
              } catch (cbErr) {
                throw new CallbackError(cbErr);
              }
            }
          }
          if (chunk.toolCalls.length > 0) {
            toolCalls = chunk.toolCalls;
          }
          if (chunk.tokenUsage) {
            usage = chunk.tokenUsage;
          }
          if (chunk.finishReason) {
            finishReason = chunk.finishReason;
          }
        }

        const response = new LLMResponse({
          rawText: text,
          think,
          toolCalls,
          tokenUsage: usage ?? emptyUsage(),
          finishReason,
        });
        try {
          await callbacks?.onStreamEnd?.(response);
        } catch (cbErr) {
          throw new CallbackError(cbErr);
        }
        return response;
      } catch (err) {
        if (err instanceof CallbackError) throw err.original;
        if (err instanceof LLMNonRetryable) throw err;
        if (err instanceof LLMTimeout) throw err;
        if (request.signal?.aborted) throw err;
        if (isIdleTimeoutError(err) || (!streamStarted && Date.now() >= deadlineMs)) {
          throw new LLMTimeout({
            elapsedS: (Date.now() - startedAt) / 1000,
            attempts: attempt,
            totalTimeoutS: this.config.timeoutS,
          });
        }
        // Never retry once user-visible deltas have already been emitted (avoids duplicated/spliced streams).
        if (emittedAnyDelta) {
          throw new LLMRetryExhausted({ attempts: attempt, lastError: err });
        }
        lastError = err;
      }

      if (attempt < maxAttempts) {
        const expMs = Math.min(30_000, Math.trunc(this.config.retryBaseDelayS * 1000 * 2 ** (attempt - 1)));
        const jitteredMs = Math.trunc(expMs * (0.75 + 0.5 * Math.random()));
        const retryAfter = lastError instanceof HttpStatusError ? lastError.retryAfterMs : null;
        const delayMs = retryAfter !== null ? Math.max(retryAfter, jitteredMs) : jitteredMs;
        const remainingMs = deadlineMs - Date.now();
        if (remainingMs <= 0 || delayMs >= remainingMs) {
          throw new LLMTimeout({
            elapsedS: (Date.now() - startedAt) / 1000,
            attempts: attempt,
            totalTimeoutS: this.config.timeoutS,
          });
        }
        await sleep(delayMs, request.signal);
      }
    }

    if (lastError instanceof LLMTimeout) throw lastError;
    throw new LLMRetryExhausted({ attempts: maxAttempts, lastError });
  }

  async close(): Promise<void> {
    // Native fetch manages connections automatically.
  }
}
