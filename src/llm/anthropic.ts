import { isBrowser } from "#platform";
import { coerceCapabilities, ModelCapabilities } from "./capabilities.js";
import {
  type AttachmentReader,
  type RenderMessageContentOptions,
  renderMessageContentAsync,
} from "./multimodal.js";
import { HttpStatusError } from "./openai_compatible.js";
import { createIdleTimeout, type IdleTimeoutHandle, parseSseStream } from "./sse.js";
import {
  applyAnthropicThinking,
  isThinkingHistoryRejection,
  isThinkingParamRejection,
  markReasonUnsupported,
  normalizeReasoningEffort,
  type ReasoningEffort,
} from "./thinking_control.js";
import {
  type AnthropicChatConfig,
  type LLMCompleteCallbacks,
  LLMNonRetryable,
  type LLMRequest,
  LLMResponse,
  LLMRetryExhausted,
  type LLMService,
  type LLMStreamChunk,
  LLMTimeout,
  type LLMToolCall,
} from "./types.js";
import { emptyUsage, type LLMTokenUsage, normalizeUsage } from "./usage.js";

const RETRYABLE_4XX_STATUSES = new Set([408, 409, 429]);
const PERMANENT_ANTHROPIC_ERR_TYPES = new Set([
  "invalid_request_error",
  "authentication_error",
  "permission_error",
  "not_found_error",
  "request_too_large",
]);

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

function throwAnthropicInBandError(parsed: Record<string, unknown>): never {
  const errObj =
    parsed.error && typeof parsed.error === "object" ? (parsed.error as Record<string, unknown>) : parsed;
  const errType = String(errObj.type ?? "").toLowerCase();
  const msg = typeof errObj.message === "string" ? errObj.message : JSON.stringify(errObj);
  const httpErr = new HttpStatusError(
    PERMANENT_ANTHROPIC_ERR_TYPES.has(errType) ? 400 : 529,
    `${errType}: ${msg}`,
  );
  if (PERMANENT_ANTHROPIC_ERR_TYPES.has(errType)) {
    throw new LLMNonRetryable({ attempts: 1, lastError: httpErr, statusCode: 400 });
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

function isIdleTimeoutError(err: unknown, idle?: IdleTimeoutHandle): boolean {
  if (err instanceof HttpStatusError) return false;
  if (idle?.signal.aborted) {
    const reason = idle.signal.reason;
    return reason instanceof Error && reason.name === "TimeoutError";
  }
  return err instanceof Error && err.name === "TimeoutError";
}

function normalizeMessagesUrl(baseUrl: string): string {
  const clean = baseUrl.replace(/\/+$/, "");
  if (clean.endsWith("/v1/messages") || clean.endsWith("/messages")) return clean;
  if (clean.endsWith("/v1")) return `${clean}/messages`;
  return `${clean}/v1/messages`;
}

const ANTHROPIC_NATIVE_IMAGE_MIMES = new Set(["image/jpeg", "image/png", "image/gif", "image/webp"]);

function normalizeAnthropicImageMime(raw: string): string | null {
  const clean = raw.trim().toLowerCase().split(";")[0]?.trim() ?? "";
  const norm = clean === "image/jpg" ? "image/jpeg" : clean;
  return ANTHROPIC_NATIVE_IMAGE_MIMES.has(norm) ? norm : null;
}

function toAnthropicContentBlocks(content: unknown): Record<string, unknown>[] {
  if (typeof content === "string") {
    return content ? [{ type: "text", text: content }] : [];
  }
  if (!Array.isArray(content)) return [];
  const blocks: Record<string, unknown>[] = [];
  for (const part of content) {
    if (!part || typeof part !== "object") continue;
    const p = part as Record<string, unknown>;
    if (p.type === "text") {
      blocks.push({ type: "text", text: String(p.text ?? "") });
    } else if (p.type === "image_url") {
      const imgUrl = (p.image_url as Record<string, unknown> | undefined)?.url;
      const urlStr = typeof imgUrl === "string" ? imgUrl : "";
      const match = /^data:([^;]+);base64,(.+)$/s.exec(urlStr);
      if (match) {
        const mime = normalizeAnthropicImageMime(match[1] ?? "");
        if (mime) {
          blocks.push({
            type: "image",
            source: { type: "base64", media_type: mime, data: match[2] },
          });
        } else {
          blocks.push({
            type: "text",
            text: `[image omitted: unsupported media_type '${String(match[1] ?? "")}' for Anthropic API]`,
          });
        }
      } else if (/^https:\/\//i.test(urlStr)) {
        blocks.push({ type: "image", source: { type: "url", url: urlStr } });
      } else if (urlStr) {
        blocks.push({
          type: "text",
          text: "[image omitted: only base64 data URLs or https:// image URLs are allowed]",
        });
      }
    } else if (p.type === "image") {
      const src =
        p.source && typeof p.source === "object" && !Array.isArray(p.source)
          ? (p.source as Record<string, unknown>)
          : null;
      if (src?.type === "base64") {
        const mime = normalizeAnthropicImageMime(String(src.media_type ?? ""));
        if (mime && typeof src.data === "string" && src.data.length > 0) {
          blocks.push({
            ...p,
            source: { ...src, media_type: mime },
          });
        } else {
          blocks.push({
            type: "text",
            text: `[image omitted: unsupported base64 image media_type '${String(src.media_type ?? "")}']`,
          });
        }
      } else if (src?.type === "url") {
        const urlStr = typeof src.url === "string" ? src.url : "";
        if (/^https:\/\//i.test(urlStr)) {
          blocks.push(p);
        } else {
          blocks.push({
            type: "text",
            text: "[image omitted: only https:// image URLs are allowed]",
          });
        }
      } else {
        blocks.push({
          type: "text",
          text: "[image omitted: invalid Anthropic image block source]",
        });
      }
    }
  }
  return blocks;
}

async function buildAnthropicMessagesAsync(
  request: LLMRequest,
  caps: ModelCapabilities,
  options?: RenderMessageContentOptions,
): Promise<{ system: string | undefined; messages: Record<string, unknown>[] }> {
  const systemParts: string[] = [];
  if (request.systemPrompt) systemParts.push(request.systemPrompt);
  const out: Record<string, unknown>[] = [];

  let seenNonSystem = false;
  for (const raw of request.messages) {
    if (raw.role === "system") {
      if (!seenNonSystem) {
        if (typeof raw.content === "string" && raw.content) systemParts.push(raw.content);
      } else {
        // Keep tail/mid system context in user messages so Anthropic prompt prefix cache is preserved.
        const prefix =
          typeof raw.name === "string" && raw.name.startsWith("memory_")
            ? "[Recalled Memory]\n"
            : "[System Context]\n";
        const text =
          typeof raw.content === "string"
            ? `${prefix}${raw.content}`
            : `${prefix}${JSON.stringify(raw.content ?? "")}`;
        const prev = out[out.length - 1];
        if (prev && prev.role === "user" && Array.isArray(prev.content)) {
          (prev.content as Record<string, unknown>[]).push({ type: "text", text });
        } else {
          out.push({ role: "user", content: [{ type: "text", text }] });
        }
      }
      continue;
    }
    if (raw.role === "user") {
      seenNonSystem = true;
      const rendered = await renderMessageContentAsync(raw.content, "user", caps, options);
      const blocks = toAnthropicContentBlocks(rendered);
      const prev = out[out.length - 1];
      if (prev && prev.role === "user" && Array.isArray(prev.content)) {
        if (blocks.length > 0) {
          (prev.content as Record<string, unknown>[]).push(...blocks);
        }
      } else {
        out.push({ role: "user", content: blocks.length > 0 ? blocks : [{ type: "text", text: "(empty)" }] });
      }
      continue;
    }
    if (raw.role === "assistant") {
      const thinkingBlocks: Record<string, unknown>[] = [];
      const bodyBlocks: Record<string, unknown>[] = [];
      if (Array.isArray(raw.thinking_blocks) && raw.thinking_blocks.length > 0) {
        for (const tb of raw.thinking_blocks) {
          if (tb && typeof tb === "object") {
            thinkingBlocks.push({ ...tb });
          }
        }
      }
      if (typeof raw.content === "string" && raw.content) {
        bodyBlocks.push({ type: "text", text: raw.content });
      }
      if (Array.isArray(raw.tool_calls)) {
        for (const tc of raw.tool_calls) {
          let inputObj: Record<string, unknown> = {};
          try {
            const parsed = JSON.parse(tc.function.arguments || "{}");
            if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
              inputObj = parsed as Record<string, unknown>;
            }
          } catch {
            inputObj = {};
          }
          bodyBlocks.push({
            type: "tool_use",
            id: tc.id,
            name: tc.function.name,
            input: inputObj,
          });
        }
      }
      const blocks = [...thinkingBlocks, ...bodyBlocks];
      if (blocks.length === 0) {
        // Never emit empty `{ type: "text", text: "" }` blocks (Anthropic HTTP 400).
        continue;
      }
      seenNonSystem = true;
      const prev = out[out.length - 1];
      if (prev && prev.role === "assistant" && Array.isArray(prev.content)) {
        const prevContent = prev.content as Record<string, unknown>[];
        const prevThinking = prevContent.filter(
          (b) => b.type === "thinking" || b.type === "redacted_thinking",
        );
        const prevOther = prevContent.filter((b) => b.type !== "thinking" && b.type !== "redacted_thinking");
        prev.content = [...prevThinking, ...thinkingBlocks, ...prevOther, ...bodyBlocks];
      } else {
        out.push({ role: "assistant", content: blocks });
      }
      continue;
    }
    if (raw.role === "tool") {
      seenNonSystem = true;
      const toolResultBlock: Record<string, unknown> = {
        type: "tool_result",
        tool_use_id: raw.tool_call_id ?? "",
        content: typeof raw.content === "string" ? raw.content : JSON.stringify(raw.content ?? ""),
      };
      const prev = out[out.length - 1];
      if (prev && prev.role === "user" && Array.isArray(prev.content)) {
        (prev.content as Record<string, unknown>[]).push(toolResultBlock);
      } else {
        out.push({ role: "user", content: [toolResultBlock] });
      }
    }
  }

  return {
    system: systemParts.length > 0 ? systemParts.join("\n\n") : undefined,
    messages: out,
  };
}

const ANTHROPIC_PRESERVE_POSITIVE_USAGE_KEYS = new Set([
  "input_tokens",
  "cache_read_input_tokens",
  "cache_creation_input_tokens",
  "output_tokens",
]);

function mergeAnthropicUsage(
  prev: Record<string, unknown>,
  incoming: Record<string, unknown>,
): Record<string, unknown> {
  const merged: Record<string, unknown> = { ...prev };
  for (const [k, v] of Object.entries(incoming)) {
    if (v === null || v === undefined) {
      continue;
    }
    if (ANTHROPIC_PRESERVE_POSITIVE_USAGE_KEYS.has(k)) {
      const prevRaw = prev[k];
      const prevNum =
        typeof prevRaw === "number"
          ? prevRaw
          : typeof prevRaw === "string" && prevRaw.trim() !== ""
            ? Number(prevRaw)
            : Number.NaN;
      const nextNum =
        typeof v === "number" ? v : typeof v === "string" && v.trim() !== "" ? Number(v) : Number.NaN;
      if (Number.isFinite(prevNum) && prevNum > 0 && (!Number.isFinite(nextNum) || nextNum <= 0)) {
        continue;
      }
    }
    merged[k] = v;
  }
  return merged;
}

export class AnthropicChatClient implements LLMService {
  readonly config: Required<
    Pick<
      AnthropicChatConfig,
      | "baseUrl"
      | "apiKey"
      | "model"
      | "timeoutS"
      | "maxTokens"
      | "temperature"
      | "maxRetries"
      | "retryBaseDelayS"
      | "anthropicVersion"
    >
  > & {
    reason: boolean | null;
    reasoningEffort: ReasoningEffort | null;
    thinkingBudgetTokens: number;
    hasExplicitThinkingBudget: boolean;
    headers: Record<string, string>;
    attachmentReader: AttachmentReader | null;
  };
  readonly capabilities: ModelCapabilities;
  private readonly fetchImpl: typeof globalThis.fetch;

  constructor(config: AnthropicChatConfig) {
    this.config = {
      baseUrl: config.baseUrl,
      apiKey: config.apiKey,
      model: config.model,
      timeoutS: config.timeoutS ?? 180.0,
      maxTokens: config.maxTokens ?? 8000,
      temperature: config.temperature ?? 0.0,
      maxRetries: Math.max(0, config.maxRetries ?? 3),
      retryBaseDelayS: config.retryBaseDelayS ?? 0.5,
      anthropicVersion: config.anthropicVersion ?? "2023-06-01",
      reason: config.reason ?? null,
      reasoningEffort: normalizeReasoningEffort(config.reasoningEffort),
      thinkingBudgetTokens: config.thinkingBudgetTokens ?? 2048,
      hasExplicitThinkingBudget: typeof config.thinkingBudgetTokens === "number",
      headers: config.headers ? { ...config.headers } : {},
      attachmentReader: config.attachmentReader ?? null,
    };
    this.capabilities = coerceCapabilities(config.capabilities, config.model).forModel(config.model);
    this.fetchImpl = config.fetch ?? globalThis.fetch;
  }

  private async buildPayload(request: LLMRequest): Promise<{
    payload: Record<string, unknown>;
    model: string;
    injectedReason: boolean | null;
    injectedEffort: ReasoningEffort | null;
    origTemperature: number;
    origMaxTokens: number;
  }> {
    const model = request.model || this.config.model;
    const caps = this.capabilities.forModel(model);
    // Anthropic Messages API does not accept OpenAI `response_format`; always project json_schema into `system`.
    const fallbackCaps = new ModelCapabilities({
      model: caps.model,
      supportsImageInput: caps.supportsImageInput,
      maxImageEdge: caps.maxImageEdge,
      supportsJsonSchema: false,
    });
    const prepared = request.withStructuredFallback(fallbackCaps);
    const { system, messages } = await buildAnthropicMessagesAsync(prepared, caps, {
      attachmentReader: this.config.attachmentReader,
    });
    const origMaxTokens = prepared.maxTokens ?? this.config.maxTokens;
    const origTemperature = prepared.temperature ?? this.config.temperature;
    const basePayload: Record<string, unknown> = {
      model,
      max_tokens: origMaxTokens,
      temperature: origTemperature,
      messages,
      stream: true,
    };
    if (system) basePayload.system = system;
    if (prepared.tools && prepared.tools.length > 0) {
      basePayload.tools = prepared.tools.map((t) => ({
        name: t.function.name,
        description: t.function.description ?? "",
        input_schema: t.function.parameters ?? { type: "object", properties: {} },
      }));
    }
    if (prepared.toolChoice != null) {
      if (typeof prepared.toolChoice === "string") {
        if (prepared.toolChoice === "auto" || prepared.toolChoice === "any") {
          basePayload.tool_choice = { type: prepared.toolChoice };
        } else if (prepared.toolChoice === "required") {
          basePayload.tool_choice = { type: "any" };
        }
      } else if (typeof prepared.toolChoice === "object" && !Array.isArray(prepared.toolChoice)) {
        const tc = prepared.toolChoice as Record<string, unknown>;
        if (tc.type === "function" && tc.function && typeof tc.function === "object") {
          const fnName = (tc.function as Record<string, unknown>).name;
          if (typeof fnName === "string" && fnName) {
            basePayload.tool_choice = { type: "tool", name: fnName };
          }
        } else {
          basePayload.tool_choice = tc;
        }
      }
    }
    if (prepared.extra && Object.keys(prepared.extra).length > 0) {
      for (const [ek, ev] of Object.entries(prepared.extra)) {
        if (ek !== "messages" && ek !== "stream") {
          basePayload[ek] = ev;
        }
      }
    }
    // Anthropic Messages API requires that if `thinking.type === "enabled"`, every assistant message
    // containing `tool_use` AFTER the last pure (non-tool_result) user turn starts with a signed
    // `thinking` or `redacted_thinking` block. Inspect the post-merge Anthropic `messages[]` so
    // trailing user injections merged into `tool_result` do not disguise an active tool loop, while
    // closed historical v2 projected turns remain eligible for extended thinking!
    let lastPureUserIdx = -1;
    for (let i = messages.length - 1; i >= 0; i--) {
      const m = messages[i]!;
      if (m.role !== "user") continue;
      const blocks = Array.isArray(m.content) ? (m.content as Record<string, unknown>[]) : [];
      const hasToolResult = blocks.some((b) => b && typeof b === "object" && b.type === "tool_result");
      if (!hasToolResult) {
        lastPureUserIdx = i;
        break;
      }
    }
    const hasUnsignedCurrentTurnTool = messages.slice(lastPureUserIdx + 1).some((m) => {
      if (m.role !== "assistant" || !Array.isArray(m.content)) return false;
      const blocks = m.content as Record<string, unknown>[];
      const hasToolUse = blocks.some((b) => b && typeof b === "object" && b.type === "tool_use");
      if (!hasToolUse) return false;
      const first = blocks[0];
      return !(first && (first.type === "thinking" || first.type === "redacted_thinking"));
    });
    const rawReason = prepared.reason !== null ? prepared.reason : this.config.reason;
    const rawEffort = prepared.reasoningEffort ?? this.config.reasoningEffort;
    const wantsThinking =
      rawReason === true || (rawReason === null && rawEffort !== null && rawEffort !== "none");
    const effectiveReason = wantsThinking && hasUnsignedCurrentTurnTool ? null : rawReason;
    const effectiveEffort = wantsThinking && hasUnsignedCurrentTurnTool ? null : rawEffort;
    const applied = applyAnthropicThinking(basePayload, {
      baseUrl: this.config.baseUrl,
      model,
      reason: effectiveReason,
      reasoningEffort: effectiveEffort,
      thinkingBudgetTokens:
        this.config.hasExplicitThinkingBudget || !effectiveEffort
          ? this.config.thinkingBudgetTokens
          : undefined,
    });
    return {
      payload: applied.payload,
      model,
      injectedReason: applied.injectedReason,
      injectedEffort: applied.injectedEffort,
      origTemperature,
      origMaxTokens,
    };
  }

  private async fetchOnce(
    payload: Record<string, unknown>,
    outerSignal?: AbortSignal,
    attempt = 1,
    startedAt = Date.now(),
    deadlineMs = startedAt + Math.max(100, Math.trunc(this.config.timeoutS * 1000)),
  ): Promise<{ resp: Response; idle: IdleTimeoutHandle }> {
    const url = normalizeMessagesUrl(this.config.baseUrl);
    if (outerSignal?.aborted) throw outerSignal.reason ?? new Error("aborted");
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
        "x-api-key": this.config.apiKey,
        "anthropic-version": this.config.anthropicVersion,
      });
      if (isBrowser) {
        headers.set("anthropic-dangerous-direct-browser-access", "true");
      }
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

  private stripThinkingBlocksFromPayload(payload: Record<string, unknown>): Record<string, unknown> {
    const rawMsgs = Array.isArray(payload.messages) ? (payload.messages as Record<string, unknown>[]) : [];
    const cleanedMsgs = rawMsgs.map((m) => {
      if (m.role !== "assistant" || !Array.isArray(m.content)) return m;
      const kept = (m.content as Record<string, unknown>[]).filter(
        (b) => !(b && typeof b === "object" && (b.type === "thinking" || b.type === "redacted_thinking")),
      );
      return {
        ...m,
        content: kept.length > 0 ? kept : [{ type: "text", text: "(turn completed)" }],
      };
    });
    return { ...payload, messages: cleanedMsgs };
  }

  private async fetchOnceWithThinkingFallback(
    built: {
      payload: Record<string, unknown>;
      model: string;
      injectedReason: boolean | null;
      injectedEffort: ReasoningEffort | null;
      origTemperature: number;
      origMaxTokens: number;
    },
    outerSignal?: AbortSignal,
    attempt = 1,
    startedAt = Date.now(),
    deadlineMs = startedAt + Math.max(100, Math.trunc(this.config.timeoutS * 1000)),
  ): Promise<{ resp: Response; idle: IdleTimeoutHandle }> {
    try {
      return await this.fetchOnce(built.payload, outerSignal, attempt, startedAt, deadlineMs);
    } catch (err) {
      if (
        built.injectedReason === true &&
        err instanceof LLMNonRetryable &&
        isThinkingHistoryRejection(err)
      ) {
        const retryPayload: Record<string, unknown> = {
          ...this.stripThinkingBlocksFromPayload(built.payload),
          temperature: built.origTemperature,
          max_tokens: built.origMaxTokens,
        };
        delete retryPayload.thinking;
        return await this.fetchOnce(retryPayload, outerSignal, attempt, startedAt, deadlineMs);
      }
      if (built.injectedReason !== null && err instanceof LLMNonRetryable && isThinkingParamRejection(err)) {
        markReasonUnsupported(this.config.baseUrl, built.model, built.injectedReason, built.injectedEffort);
        const retryPayload: Record<string, unknown> = {
          ...built.payload,
          temperature: built.origTemperature,
          max_tokens: built.origMaxTokens,
        };
        delete retryPayload.thinking;
        return await this.fetchOnce(retryPayload, outerSignal, attempt, startedAt, deadlineMs);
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
      origTemperature: number;
      origMaxTokens: number;
    },
    outerSignal?: AbortSignal,
    startedAt = Date.now(),
    deadlineMs = startedAt + Math.max(100, Math.trunc(this.config.timeoutS * 1000)),
  ): Promise<{ resp: Response; idle: IdleTimeoutHandle }> {
    try {
      return await this.fetchWithRetry(built.payload, outerSignal, startedAt, deadlineMs);
    } catch (err) {
      if (
        built.injectedReason === true &&
        err instanceof LLMNonRetryable &&
        isThinkingHistoryRejection(err)
      ) {
        const retryPayload: Record<string, unknown> = {
          ...this.stripThinkingBlocksFromPayload(built.payload),
          temperature: built.origTemperature,
          max_tokens: built.origMaxTokens,
        };
        delete retryPayload.thinking;
        return await this.fetchWithRetry(retryPayload, outerSignal, startedAt, deadlineMs);
      }
      if (built.injectedReason !== null && err instanceof LLMNonRetryable && isThinkingParamRejection(err)) {
        markReasonUnsupported(this.config.baseUrl, built.model, built.injectedReason, built.injectedEffort);
        const retryPayload: Record<string, unknown> = {
          ...built.payload,
          temperature: built.origTemperature,
          max_tokens: built.origMaxTokens,
        };
        delete retryPayload.thinking;
        return await this.fetchWithRetry(retryPayload, outerSignal, startedAt, deadlineMs);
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
    if (!resp.body) {
      idle.dispose();
      throw new Error("Anthropic response missing stream body");
    }

    const toolAcc = new Map<number, { id: string; name: string; arguments: string }>();
    const toToolCalls = (): LLMToolCall[] =>
      [...toolAcc.entries()]
        .sort((a, b) => a[0] - b[0])
        .map(([, tc]) => ({
          id: tc.id,
          type: "function" as const,
          function: { name: tc.name, arguments: tc.arguments || "{}" },
        }));

    let usageRaw: Record<string, unknown> = {};
    let finishReason: string | null = null;
    let sawStop = false;

    const thinkingAcc = new Map<
      number,
      { type: "thinking"; thinking: string; signature: string } | { type: "redacted_thinking"; data: string }
    >();
    const toThinkingBlocks = (): Record<string, unknown>[] => {
      const out: Record<string, unknown>[] = [];
      for (const idx of [...thinkingAcc.keys()].sort((a, b) => a - b)) {
        const blk = thinkingAcc.get(idx)!;
        if (blk.type === "redacted_thinking") {
          out.push({ type: "redacted_thinking", data: blk.data });
        } else if (blk.signature) {
          out.push({ type: "thinking", thinking: blk.thinking, signature: blk.signature });
        }
      }
      return out;
    };

    try {
      for await (const ev of parseSseStream(resp.body, idle.signal, () => idle.touch())) {
        const data = ev.data.trim();
        if (!data) continue;
        let parsed: Record<string, unknown>;
        try {
          parsed = JSON.parse(data) as Record<string, unknown>;
        } catch {
          continue;
        }
        const evType = ev.event || String(parsed.type ?? "");
        if (evType === "error" || parsed.type === "error" || parsed.error) {
          throwAnthropicInBandError(parsed);
        }
        if (evType === "message_start") {
          const msg = (parsed.message as Record<string, unknown> | undefined) ?? {};
          if (msg.usage && typeof msg.usage === "object" && !Array.isArray(msg.usage)) {
            usageRaw = mergeAnthropicUsage(usageRaw, msg.usage as Record<string, unknown>);
          }
          continue;
        }
        if (evType === "content_block_start") {
          const idx = Number(parsed.index ?? 0);
          const cb = (parsed.content_block as Record<string, unknown> | undefined) ?? {};
          if (cb.type === "tool_use") {
            toolAcc.set(idx, {
              id: String(cb.id ?? `toolu_${idx}`),
              name: String(cb.name ?? ""),
              arguments: "",
            });
          } else if (cb.type === "thinking") {
            thinkingAcc.set(idx, {
              type: "thinking",
              thinking: typeof cb.thinking === "string" ? cb.thinking : "",
              signature: typeof cb.signature === "string" ? cb.signature : "",
            });
          } else if (cb.type === "redacted_thinking") {
            thinkingAcc.set(idx, {
              type: "redacted_thinking",
              data: typeof cb.data === "string" ? cb.data : "",
            });
          }
          continue;
        }
        if (evType === "content_block_delta") {
          const idx = Number(parsed.index ?? 0);
          const delta = (parsed.delta as Record<string, unknown> | undefined) ?? {};
          const dType = String(delta.type ?? "");
          let deltaText = "";
          let think = "";
          if (dType === "text_delta") {
            deltaText = String(delta.text ?? "");
          } else if (dType === "thinking_delta") {
            think = String(delta.thinking ?? "");
            const slot = thinkingAcc.get(idx);
            if (slot && slot.type === "thinking") {
              slot.thinking += think;
            }
          } else if (dType === "signature_delta") {
            const sig = String(delta.signature ?? "");
            const slot = thinkingAcc.get(idx);
            if (slot && slot.type === "thinking") {
              slot.signature += sig;
            }
          } else if (dType === "input_json_delta") {
            const slot = toolAcc.get(idx);
            if (slot) slot.arguments += String(delta.partial_json ?? "");
          }
          yield {
            deltaText,
            think,
            toolCalls: toToolCalls(),
            thinkingBlocks: toThinkingBlocks(),
            tokenUsage: Object.keys(usageRaw).length > 0 ? normalizeUsage(usageRaw) : null,
            finishReason,
            rawEvent: parsed,
            isFinal: false,
          };
          continue;
        }
        if (evType === "message_delta") {
          const delta = (parsed.delta as Record<string, unknown> | undefined) ?? {};
          if (typeof delta.stop_reason === "string") {
            finishReason = delta.stop_reason;
          }
          if (parsed.usage && typeof parsed.usage === "object" && !Array.isArray(parsed.usage)) {
            usageRaw = mergeAnthropicUsage(usageRaw, parsed.usage as Record<string, unknown>);
          }
          continue;
        }
        if (evType === "message_stop") {
          sawStop = true;
          yield {
            deltaText: "",
            think: "",
            toolCalls: toToolCalls(),
            thinkingBlocks: toThinkingBlocks(),
            tokenUsage: Object.keys(usageRaw).length > 0 ? normalizeUsage(usageRaw) : null,
            finishReason,
            rawEvent: parsed,
            isFinal: true,
          };
          break;
        }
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

    if (!sawStop) {
      if (finishReason === null) {
        throw new Error("Anthropic SSE stream closed prematurely before message_stop");
      }
      yield {
        deltaText: "",
        think: "",
        toolCalls: toToolCalls(),
        thinkingBlocks: toThinkingBlocks(),
        tokenUsage: Object.keys(usageRaw).length > 0 ? normalizeUsage(usageRaw) : null,
        finishReason,
        isFinal: true,
      };
    }
  }

  async *stream(request: LLMRequest): AsyncIterable<LLMStreamChunk> {
    const built = await this.buildPayload(request);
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
      if (request.signal?.aborted) throw request.signal.reason ?? new Error("aborted");
      let streamStarted = false;
      let emittedAnyDelta = false;
      try {
        const built = await this.buildPayload(request);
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
        let thinkingBlocks: Record<string, unknown>[] = [];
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
          if (chunk.toolCalls.length > 0) toolCalls = chunk.toolCalls;
          if (chunk.thinkingBlocks && chunk.thinkingBlocks.length > 0) thinkingBlocks = chunk.thinkingBlocks;
          if (chunk.tokenUsage) usage = chunk.tokenUsage;
          if (chunk.finishReason) finishReason = chunk.finishReason;
        }

        const response = new LLMResponse({
          rawText: text,
          think,
          toolCalls,
          thinkingBlocks,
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
