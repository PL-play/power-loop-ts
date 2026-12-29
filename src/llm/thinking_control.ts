const MAX_CACHE_ENTRIES = 512;
const UNSUPPORTED_CACHE_TTL_MS = 15 * 60 * 1000;
const UNSUPPORTED_REASON_CACHE = new Map<string, number>();

export const REASONING_EFFORT_LEVELS = ["none", "minimal", "low", "medium", "high", "xhigh"] as const;
export type ReasoningEffort = (typeof REASONING_EFFORT_LEVELS)[number];

export function normalizeReasoningEffort(value: unknown): ReasoningEffort | null {
  if (typeof value !== "string") return null;
  const v = value.trim().toLowerCase();
  return (REASONING_EFFORT_LEVELS as readonly string[]).includes(v) ? (v as ReasoningEffort) : null;
}

const OPENAI_THINKING_KEYS = ["reason", "thinking", "enable_thinking", "reasoning"] as const;

const EXPLICIT_THINKING_MARKERS = [
  "thinking",
  "enable_thinking",
  "reasoning",
  "reasoning_effort",
  "budget_tokens",
] as const;

const NON_THINKING_REJECTION_MARKERS = [
  "api key",
  "invalid_api_key",
  "unauthorized",
  "insufficient",
  "quota",
  "balance",
  "rate limit",
  "context_length_exceeded",
  "maximum context length",
];

function cacheKey(
  baseUrl: string | null | undefined,
  model: string | null | undefined,
  reason: boolean,
  effort?: ReasoningEffort | null,
): string {
  const normUrl = String(baseUrl ?? "")
    .trim()
    .replace(/\/+$/, "")
    .toLowerCase();
  const normModel = String(model ?? "")
    .trim()
    .toLowerCase();
  const normEffort = normalizeReasoningEffort(effort) ?? "";
  return `${normUrl}\0${normModel}\0${reason ? "1" : "0"}\0${normEffort}`;
}

export function isReasonUnsupported(
  baseUrl: string | null | undefined,
  model: string | null | undefined,
  reason: boolean,
  effort?: ReasoningEffort | null,
): boolean {
  const key = cacheKey(baseUrl, model, reason, effort);
  const expiresAt = UNSUPPORTED_REASON_CACHE.get(key);
  if (expiresAt === undefined) return false;
  if (Date.now() > expiresAt) {
    UNSUPPORTED_REASON_CACHE.delete(key);
    return false;
  }
  // Refresh LRU order
  UNSUPPORTED_REASON_CACHE.delete(key);
  UNSUPPORTED_REASON_CACHE.set(key, expiresAt);
  return true;
}

export function markReasonUnsupported(
  baseUrl: string | null | undefined,
  model: string | null | undefined,
  reason: boolean,
  effort?: ReasoningEffort | null,
): void {
  const key = cacheKey(baseUrl, model, reason, effort);
  UNSUPPORTED_REASON_CACHE.delete(key);
  UNSUPPORTED_REASON_CACHE.set(key, Date.now() + UNSUPPORTED_CACHE_TTL_MS);
  while (UNSUPPORTED_REASON_CACHE.size > MAX_CACHE_ENTRIES) {
    const oldest = UNSUPPORTED_REASON_CACHE.keys().next().value;
    if (oldest !== undefined) UNSUPPORTED_REASON_CACHE.delete(oldest);
  }
}

export function clearUnsupportedReasonCache(): void {
  UNSUPPORTED_REASON_CACHE.clear();
}

export function extractLegacyReason(obj: Record<string, unknown> | null | undefined): boolean | null {
  if (!obj || typeof obj !== "object") return null;
  if (typeof obj.enable_thinking === "boolean") return obj.enable_thinking;
  if (obj.reasoning && typeof obj.reasoning === "object" && !Array.isArray(obj.reasoning)) {
    const enabled = (obj.reasoning as Record<string, unknown>).enabled;
    if (typeof enabled === "boolean") return enabled;
  }
  if (obj.thinking && typeof obj.thinking === "object" && !Array.isArray(obj.thinking)) {
    const tType = String((obj.thinking as Record<string, unknown>).type ?? "")
      .trim()
      .toLowerCase();
    if (tType === "enabled") return true;
    if (tType === "disabled") return false;
  }
  if (typeof obj.reason === "boolean") return obj.reason;
  return null;
}

export function stripOpenAIThinkingKeys(
  payload: Record<string, unknown>,
  options: { stripReasoningEffort?: boolean } = {},
): Record<string, unknown> {
  const out: Record<string, unknown> = { ...payload };
  for (const key of OPENAI_THINKING_KEYS) {
    delete out[key];
  }
  if (options.stripReasoningEffort) {
    delete out.reasoning_effort;
  }
  if (out.extra_body && typeof out.extra_body === "object" && !Array.isArray(out.extra_body)) {
    const cleaned: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(out.extra_body as Record<string, unknown>)) {
      if (!(OPENAI_THINKING_KEYS as readonly string[]).includes(k)) {
        cleaned[k] = v;
      }
    }
    if (Object.keys(cleaned).length > 0) {
      out.extra_body = cleaned;
    } else {
      delete out.extra_body;
    }
  }
  return out;
}

function isOpenAIReasoningModel(model: string): boolean {
  const m = model.trim().toLowerCase();
  const leaf = m.includes("/") ? m.slice(m.lastIndexOf("/") + 1) : m;
  return leaf.startsWith("o1") || leaf.startsWith("o3") || leaf.startsWith("o4") || leaf.startsWith("gpt-5");
}

export function applyOpenAIThinking(
  payload: Record<string, unknown>,
  options: {
    baseUrl?: string | null;
    model?: string | null;
    reason?: boolean | null;
    reasoningEffort?: ReasoningEffort | null;
  },
): {
  payload: Record<string, unknown>;
  injectedReason: boolean | null;
  injectedEffort: ReasoningEffort | null;
  injectedReasoningEffort: boolean;
} {
  const legacySource =
    payload.extra_body && typeof payload.extra_body === "object" && !Array.isArray(payload.extra_body)
      ? (payload.extra_body as Record<string, unknown>)
      : payload;
  const rawEffort = normalizeReasoningEffort(options.reasoningEffort);
  let effReason: boolean | null =
    typeof options.reason === "boolean" ? options.reason : extractLegacyReason(legacySource);
  if (effReason === null && rawEffort !== null) {
    effReason = rawEffort !== "none";
  }
  // When reasoning is explicitly turned off (`reason: false`), do not attach an active effort level.
  const activeEffort: ReasoningEffort | null =
    effReason === false ? (rawEffort === "none" ? "none" : null) : rawEffort;

  const out = stripOpenAIThinkingKeys(payload, { stripReasoningEffort: false });
  if (effReason === null && activeEffort === null) {
    return {
      payload: out,
      injectedReason: null,
      injectedEffort: null,
      injectedReasoningEffort: false,
    };
  }
  const effectiveReason = effReason ?? activeEffort !== "none";
  if (isReasonUnsupported(options.baseUrl, options.model, effectiveReason, activeEffort)) {
    delete out.reasoning_effort;
    return {
      payload: out,
      injectedReason: null,
      injectedEffort: null,
      injectedReasoningEffort: false,
    };
  }

  const url = String(options.baseUrl ?? "")
    .trim()
    .toLowerCase();
  const modelName = String(options.model ?? "").trim();

  if (!url || url.includes("api.openai.com")) {
    if (activeEffort !== null) {
      out.reasoning_effort = activeEffort;
      return {
        payload: out,
        injectedReason: effectiveReason,
        injectedEffort: activeEffort,
        injectedReasoningEffort: true,
      };
    }
    if (!isOpenAIReasoningModel(modelName)) {
      if (!effectiveReason) delete out.reasoning_effort;
      return {
        payload: out,
        injectedReason: null,
        injectedEffort: null,
        injectedReasoningEffort: false,
      };
    }
    if (!("reasoning_effort" in out)) {
      out.reasoning_effort = effectiveReason ? "medium" : "low";
      return {
        payload: out,
        injectedReason: effectiveReason,
        injectedEffort: null,
        injectedReasoningEffort: true,
      };
    }
    return {
      payload: out,
      injectedReason: null,
      injectedEffort: null,
      injectedReasoningEffort: false,
    };
  }

  if (url.includes("openrouter.ai")) {
    // OpenRouter accepts unified `reasoning`; drop top-level `reasoning_effort` to avoid conflict.
    delete out.reasoning_effort;
    if (!effectiveReason || activeEffort === "none") {
      out.reasoning = { enabled: false };
    } else if (activeEffort !== null) {
      out.reasoning = { enabled: true, effort: activeEffort };
    } else {
      out.reasoning = { enabled: true };
    }
    return {
      payload: out,
      injectedReason: effectiveReason,
      injectedEffort: activeEffort,
      injectedReasoningEffort: false,
    };
  }

  if (url.includes("api.deepseek.com")) {
    if (!effectiveReason) delete out.reasoning_effort;
    out.thinking = { type: effectiveReason && activeEffort !== "none" ? "enabled" : "disabled" };
    return {
      payload: out,
      injectedReason: effectiveReason,
      injectedEffort: activeEffort,
      injectedReasoningEffort: false,
    };
  }

  if (url.includes("aliyuncs.com") || url.includes("dashscope")) {
    if (!effectiveReason) delete out.reasoning_effort;
    out.enable_thinking = effectiveReason && activeEffort !== "none";
    return {
      payload: out,
      injectedReason: effectiveReason,
      injectedEffort: activeEffort,
      injectedReasoningEffort: false,
    };
  }

  const enabled = effectiveReason && activeEffort !== "none";
  if (!enabled) delete out.reasoning_effort;
  out.thinking = { type: enabled ? "enabled" : "disabled" };
  out.enable_thinking = enabled;
  out.reasoning = enabled && activeEffort !== null ? { enabled: true, effort: activeEffort } : { enabled };
  let injectedReasoningEffort = false;
  if (enabled && activeEffort !== null && !("reasoning_effort" in out)) {
    out.reasoning_effort = activeEffort;
    injectedReasoningEffort = true;
  }
  return {
    payload: out,
    injectedReason: effectiveReason,
    injectedEffort: activeEffort,
    injectedReasoningEffort,
  };
}

const ANTHROPIC_EFFORT_RATIO: Record<Exclude<ReasoningEffort, "none">, number> = {
  minimal: 0.1,
  low: 0.2,
  medium: 0.5,
  high: 0.75,
  xhigh: 0.9,
};

export function applyAnthropicThinking(
  payload: Record<string, unknown>,
  options: {
    baseUrl?: string | null;
    model?: string | null;
    reason?: boolean | null;
    reasoningEffort?: ReasoningEffort | null;
    thinkingBudgetTokens?: number;
  },
): {
  payload: Record<string, unknown>;
  injectedReason: boolean | null;
  injectedEffort: ReasoningEffort | null;
} {
  const out: Record<string, unknown> = { ...payload };
  delete out.reason;
  const rawEffort = normalizeReasoningEffort(options.reasoningEffort);
  let effReason: boolean | null = typeof options.reason === "boolean" ? options.reason : null;
  if (effReason === null && rawEffort !== null) {
    effReason = rawEffort !== "none";
  }
  if (effReason === null) {
    return { payload: out, injectedReason: null, injectedEffort: null };
  }
  const activeEffort: ReasoningEffort | null =
    effReason === false ? (rawEffort === "none" ? "none" : null) : rawEffort;
  const enabled = effReason && activeEffort !== "none";
  if (isReasonUnsupported(options.baseUrl, options.model, enabled, activeEffort)) {
    delete out.thinking;
    return { payload: out, injectedReason: null, injectedEffort: null };
  }

  if (enabled) {
    const tc = out.tool_choice;
    if (tc && typeof tc === "object" && !Array.isArray(tc)) {
      const tType = String((tc as Record<string, unknown>).type ?? "").toLowerCase();
      if (tType === "tool" || tType === "any") {
        return { payload: out, injectedReason: null, injectedEffort: null };
      }
    }
    const maxTok = Number(out.max_tokens ?? 4096) || 4096;
    let budget: number;
    if (maxTok < 1280) {
      budget = 1024;
      out.max_tokens = budget + 512;
    } else if (
      options.thinkingBudgetTokens &&
      options.thinkingBudgetTokens >= 1024 &&
      options.thinkingBudgetTokens < maxTok
    ) {
      budget = options.thinkingBudgetTokens;
    } else if (activeEffort) {
      const ratio = ANTHROPIC_EFFORT_RATIO[activeEffort];
      budget = Math.min(Math.max(1024, Math.floor(maxTok * ratio)), maxTok - 256);
    } else {
      budget = Math.min(Math.max(1024, Math.floor(maxTok / 2)), maxTok - 256);
    }
    out.thinking = { type: "enabled", budget_tokens: budget };
    out.temperature = 1.0;
    return { payload: out, injectedReason: true, injectedEffort: activeEffort };
  }

  out.thinking = { type: "disabled" };
  return { payload: out, injectedReason: false, injectedEffort: activeEffort };
}

function extractHttpStatus(err: unknown): number | null {
  if (!err || typeof err !== "object") return null;
  const e = err as Record<string, unknown>;
  if (typeof e.statusCode === "number") return e.statusCode;
  if (typeof e.status === "number") return e.status;
  if (e.lastError && typeof e.lastError === "object") {
    const inner = e.lastError as Record<string, unknown>;
    if (typeof inner.status === "number") return inner.status;
    if (typeof inner.statusCode === "number") return inner.statusCode;
  }
  const text = String(err).toLowerCase();
  if (text.includes("http 400") || text.includes("status 400") || text.includes("error code: 400"))
    return 400;
  if (text.includes("http 422") || text.includes("status 422") || text.includes("error code: 422"))
    return 422;
  return null;
}

const THINKING_HISTORY_REJECTION_MARKERS = [
  "expected `thinking`",
  "expected 'thinking'",
  "expected thinking",
  "redacted_thinking",
  "must start with a thinking block",
  "invalid signature",
  "signature in thinking block",
] as const;

function collectErrorText(err: unknown): string {
  const parts: string[] = [String(err)];
  if (err && typeof err === "object") {
    const e = err as Record<string, unknown>;
    if (typeof e.body === "string") parts.push(e.body);
    else if (e.body != null) parts.push(JSON.stringify(e.body));
    if (e.lastError && typeof e.lastError === "object") {
      const inner = e.lastError as Record<string, unknown>;
      parts.push(String(inner));
      if (typeof inner.body === "string") parts.push(inner.body);
    }
  }
  return parts.join(" ").toLowerCase();
}

/**
 * Detect per-request thinking history/signature rejections (Anthropic missing signed thinking
 * block or invalid signature) that should trigger a single per-call fallback WITHOUT poisoning
 * the model-wide `UNSUPPORTED_REASON_CACHE`.
 */
export function isThinkingHistoryRejection(err: unknown): boolean {
  const status = extractHttpStatus(err);
  if (status !== 400 && status !== 422) return false;
  const text = collectErrorText(err);
  return THINKING_HISTORY_REJECTION_MARKERS.some((m) => text.includes(m));
}

export function isThinkingParamRejection(err: unknown): boolean {
  const status = extractHttpStatus(err);
  if (status !== 400 && status !== 422) return false;

  const text = collectErrorText(err);

  // Never treat Anthropic message-history / signature structure errors as model-wide unsupported params!
  if (THINKING_HISTORY_REJECTION_MARKERS.some((m) => text.includes(m))) {
    return false;
  }

  // Never treat auth/quota/rate-limit/context-overflow errors as unsupported thinking params.
  if (NON_THINKING_REJECTION_MARKERS.some((m) => text.includes(m))) {
    return false;
  }

  // Require an explicit thinking/reasoning parameter keyword so generic 400/422 errors
  // (e.g. unsupported image/json_schema/tool_choice/top_p or generic "invalid parameter")
  // never poison the model-wide UNSUPPORTED_REASON_CACHE.
  return EXPLICIT_THINKING_MARKERS.some((m) => text.includes(m));
}
