export interface LLMTokenUsage {
  prompt_tokens: number | null;
  completion_tokens: number | null;
  total_tokens: number | null;
  prompt_cached_tokens: number | null;
  prompt_cache_miss_tokens: number | null;
  prompt_cache_write_tokens: number | null;
  completion_reasoning_tokens: number | null;
  cached_tokens: number | null;
  cache_hit_tokens: number | null;
  cache_miss_tokens: number | null;
  cache_write_tokens: number | null;
  cache_creation_tokens: number | null;
  reasoning_tokens: number | null;
  prompt_image_tokens?: number | null;
  image_tokens?: number | null;
  prompt_audio_tokens?: number | null;
  prompt_text_tokens?: number | null;
  completion_audio_tokens?: number | null;
  completion_text_tokens?: number | null;
  completion_image_tokens?: number | null;
  accepted_prediction_tokens?: number | null;
  rejected_prediction_tokens?: number | null;
  accepted_tokens?: number | null;
  rejected_tokens?: number | null;
  [key: string]: unknown;
}

const EXTENDED_NUMERIC_KEYS = [
  "prompt_image_tokens",
  "image_tokens",
  "prompt_audio_tokens",
  "prompt_text_tokens",
  "completion_audio_tokens",
  "completion_text_tokens",
  "completion_image_tokens",
  "accepted_prediction_tokens",
  "rejected_prediction_tokens",
  "accepted_tokens",
  "rejected_tokens",
] as const;

function safeIntOrNull(v: unknown): number | null {
  if (v === null || v === undefined) return null;
  if (typeof v === "boolean") return v ? 1 : 0;
  if (typeof v === "number" && Number.isFinite(v)) return Math.trunc(v);
  if (typeof v === "string") {
    const s = v.trim();
    if (!s) return null;
    const n = Number(s);
    if (Number.isFinite(n)) return Math.trunc(n);
  }
  return null;
}

function pickInt(payload: Record<string, unknown>, keys: readonly string[]): number | null {
  for (const k of keys) {
    if (k in payload) {
      const iv = safeIntOrNull(payload[k]);
      if (iv !== null) return iv;
    }
  }
  return null;
}

function asObj(v: unknown): Record<string, unknown> {
  return v && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : {};
}

export function emptyUsage(): LLMTokenUsage {
  return {
    prompt_tokens: null,
    completion_tokens: null,
    total_tokens: null,
    prompt_cached_tokens: null,
    prompt_cache_miss_tokens: null,
    prompt_cache_write_tokens: null,
    completion_reasoning_tokens: null,
    cached_tokens: null,
    cache_hit_tokens: null,
    cache_miss_tokens: null,
    cache_write_tokens: null,
    cache_creation_tokens: null,
    reasoning_tokens: null,
  };
}

/**
 * Normalize token usage from OpenAI, DeepSeek, Anthropic, Gemini, and compatible provider payloads.
 *
 * Canonical input-token semantics (1:1 Python `power-loop` `llm_metrics.py` + `usage_normalization.py`):
 * - `prompt_tokens`: Total prompt/input tokens INCLUDING cached read and cache creation tokens.
 *   For Anthropic (`input_tokens` + `cache_read_input_tokens` / `cache_creation_input_tokens`),
 *   `prompt_tokens = input_tokens + cache_read_input_tokens + cache_creation_input_tokens`.
 * - `prompt_cached_tokens` / `cached_tokens` / `cache_hit_tokens`: Cache-read tokens.
 * - `prompt_cache_write_tokens` / `cache_write_tokens` / `cache_creation_tokens`: Cache-creation tokens.
 * - `prompt_cache_miss_tokens` / `cache_miss_tokens`: Non-cache-read input tokens
 *   (for Anthropic: `input_tokens + cache_creation_input_tokens`, so downstream pricers split
 *   `plain_uncached = max(0, prompt_cache_miss_tokens - cache_write_tokens)`).
 */
export function normalizeUsage(usage: unknown): LLMTokenUsage {
  if (!usage || typeof usage !== "object" || Array.isArray(usage)) {
    return emptyUsage();
  }
  const raw: Record<string, unknown> = { ...(usage as Record<string, unknown>) };

  const rawPrompt = pickInt(raw, [
    "prompt_tokens",
    "input_tokens",
    "prompt_token_count",
    "promptTokenCount",
    "promptTokens",
    "inputTokenCount",
    "prompt_count",
  ]);
  const completion = pickInt(raw, [
    "completion_tokens",
    "output_tokens",
    "completion_token_count",
    "candidatesTokenCount",
    "completionTokens",
    "outputTokenCount",
    "generated_tokens",
    "candidates_token_count",
  ]);

  const promptDetails = asObj(raw.prompt_tokens_details);
  const inputDetails = asObj(raw.input_tokens_details);
  const completionDetails = asObj(raw.completion_tokens_details);
  const outputDetails = asObj(raw.output_tokens_details);

  const promptCached =
    pickInt(raw, [
      "prompt_cache_hit_tokens",
      "cache_read_input_tokens",
      "cachedContentTokenCount",
      "cached_content_token_count",
      "cached_tokens",
      "cache_hit_tokens",
      "prompt_cached_tokens",
    ]) ??
    pickInt(promptDetails, ["cached_tokens", "cache_hit_tokens", "cacheHitTokens"]) ??
    pickInt(inputDetails, ["cached_tokens", "cache_hit_tokens", "cacheHitTokens"]);

  const cacheWrite =
    pickInt(raw, [
      "cache_creation_input_tokens",
      "prompt_cache_write_tokens",
      "cache_write_tokens",
      "cache_creation_tokens",
    ]) ??
    pickInt(promptDetails, ["cache_write_tokens", "cache_creation_tokens", "cacheCreationTokens"]) ??
    pickInt(inputDetails, ["cache_write_tokens", "cache_creation_tokens", "cacheCreationTokens"]);

  const isAnthropicStyleInput =
    raw.prompt_tokens === undefined &&
    raw.input_tokens !== undefined &&
    (raw.cache_read_input_tokens !== undefined || raw.cache_creation_input_tokens !== undefined);

  const prompt =
    isAnthropicStyleInput && rawPrompt !== null
      ? rawPrompt + (promptCached ?? 0) + (cacheWrite ?? 0)
      : rawPrompt;

  let total = pickInt(raw, [
    "total_tokens",
    "total_token_count",
    "totalTokenCount",
    "totalTokens",
    "token_count",
    "usage_tokens",
  ]);
  if (total === null && prompt !== null && completion !== null) {
    total = prompt + completion;
  }

  const promptCacheMiss =
    isAnthropicStyleInput && rawPrompt !== null
      ? rawPrompt + (cacheWrite ?? 0)
      : (pickInt(raw, ["prompt_cache_miss_tokens", "cache_miss_tokens", "cacheMissTokens"]) ??
        pickInt(promptDetails, ["cache_miss_tokens", "cacheMissTokens"]) ??
        pickInt(inputDetails, ["cache_miss_tokens", "cacheMissTokens"]));

  const completionReasoning =
    pickInt(completionDetails, [
      "reasoning_tokens",
      "reasoningTokenCount",
      "reasoning_token",
      "reasoningTokens",
      "thinking_tokens",
    ]) ??
    pickInt(outputDetails, [
      "reasoning_tokens",
      "reasoningTokenCount",
      "reasoning_token",
      "reasoningTokens",
      "thinking_tokens",
    ]) ??
    pickInt(raw, ["thoughtsTokenCount", "thoughts_token_count"]);

  const reasoning =
    pickInt(raw, [
      "reasoning_tokens",
      "reasoning_token",
      "reasoningTokens",
      "thinking_tokens",
      "thoughtsTokenCount",
      "thoughts_token_count",
    ]) ?? completionReasoning;

  // Multimodal & prediction token promotion (1:1 Python usage_normalization.py)
  const promptImage =
    pickInt(raw, ["prompt_image_tokens", "image_tokens", "imageTokens"]) ??
    pickInt(promptDetails, ["image_tokens", "imageTokenCount"]) ??
    pickInt(inputDetails, ["image_tokens", "imageTokenCount"]);
  const promptAudio =
    pickInt(raw, ["prompt_audio_tokens"]) ??
    pickInt(promptDetails, ["audio_tokens", "audioTokenCount"]) ??
    pickInt(inputDetails, ["audio_tokens", "audioTokenCount"]);
  const promptText =
    pickInt(raw, ["prompt_text_tokens"]) ??
    pickInt(promptDetails, ["text_tokens", "textTokenCount"]) ??
    pickInt(inputDetails, ["text_tokens", "textTokenCount"]);
  const completionAudio =
    pickInt(raw, ["completion_audio_tokens"]) ??
    pickInt(completionDetails, ["audio_tokens", "audioTokenCount"]) ??
    pickInt(outputDetails, ["audio_tokens", "audioTokenCount"]);
  const completionText =
    pickInt(raw, ["completion_text_tokens"]) ??
    pickInt(completionDetails, ["text_tokens", "textTokenCount"]) ??
    pickInt(outputDetails, ["text_tokens", "textTokenCount"]);
  const completionImage =
    pickInt(raw, ["completion_image_tokens"]) ??
    pickInt(completionDetails, ["image_tokens", "imageTokenCount"]) ??
    pickInt(outputDetails, ["image_tokens", "imageTokenCount"]);
  const acceptedPrediction =
    pickInt(raw, ["accepted_prediction_tokens", "accepted_tokens"]) ??
    pickInt(completionDetails, ["accepted_prediction_tokens", "acceptedPredictionTokens"]) ??
    pickInt(outputDetails, ["accepted_prediction_tokens", "acceptedPredictionTokens"]);
  const rejectedPrediction =
    pickInt(raw, ["rejected_prediction_tokens", "rejected_tokens"]) ??
    pickInt(completionDetails, ["rejected_prediction_tokens", "rejectedPredictionTokens"]) ??
    pickInt(outputDetails, ["rejected_prediction_tokens", "rejectedPredictionTokens"]);

  const normalized: LLMTokenUsage = {
    ...raw,
    prompt_tokens: prompt,
    completion_tokens: completion,
    total_tokens: total,
    prompt_cached_tokens: promptCached,
    prompt_cache_miss_tokens: promptCacheMiss,
    prompt_cache_write_tokens: cacheWrite,
    completion_reasoning_tokens: completionReasoning,
    cached_tokens: promptCached,
    cache_hit_tokens: promptCached,
    cache_miss_tokens: promptCacheMiss,
    cache_write_tokens: cacheWrite,
    cache_creation_tokens: cacheWrite,
    reasoning_tokens: reasoning,
  };

  if (promptImage !== null) {
    normalized.prompt_image_tokens = promptImage;
    normalized.image_tokens = promptImage;
  }
  if (promptAudio !== null) normalized.prompt_audio_tokens = promptAudio;
  if (promptText !== null) normalized.prompt_text_tokens = promptText;
  if (completionAudio !== null) normalized.completion_audio_tokens = completionAudio;
  if (completionText !== null) normalized.completion_text_tokens = completionText;
  if (completionImage !== null) normalized.completion_image_tokens = completionImage;
  if (acceptedPrediction !== null) {
    normalized.accepted_prediction_tokens = acceptedPrediction;
    normalized.accepted_tokens = acceptedPrediction;
  }
  if (rejectedPrediction !== null) {
    normalized.rejected_prediction_tokens = rejectedPrediction;
    normalized.rejected_tokens = rejectedPrediction;
  }

  return normalized;
}

export function addUsage(acc: LLMTokenUsage, delta: LLMTokenUsage | null | undefined): LLMTokenUsage {
  if (!delta) return acc;
  const sum = (a: number | null | undefined, b: number | null | undefined): number | null => {
    const av = typeof a === "number" && Number.isFinite(a) ? a : null;
    const bv = typeof b === "number" && Number.isFinite(b) ? b : null;
    return av === null && bv === null ? null : (av ?? 0) + (bv ?? 0);
  };
  const out: LLMTokenUsage = {
    prompt_tokens: sum(acc.prompt_tokens, delta.prompt_tokens),
    completion_tokens: sum(acc.completion_tokens, delta.completion_tokens),
    total_tokens: sum(acc.total_tokens, delta.total_tokens),
    prompt_cached_tokens: sum(acc.prompt_cached_tokens, delta.prompt_cached_tokens),
    prompt_cache_miss_tokens: sum(acc.prompt_cache_miss_tokens, delta.prompt_cache_miss_tokens),
    prompt_cache_write_tokens: sum(acc.prompt_cache_write_tokens, delta.prompt_cache_write_tokens),
    completion_reasoning_tokens: sum(acc.completion_reasoning_tokens, delta.completion_reasoning_tokens),
    cached_tokens: sum(acc.cached_tokens, delta.cached_tokens),
    cache_hit_tokens: sum(acc.cache_hit_tokens, delta.cache_hit_tokens),
    cache_miss_tokens: sum(acc.cache_miss_tokens, delta.cache_miss_tokens),
    cache_write_tokens: sum(acc.cache_write_tokens, delta.cache_write_tokens),
    cache_creation_tokens: sum(acc.cache_creation_tokens, delta.cache_creation_tokens),
    reasoning_tokens: sum(acc.reasoning_tokens, delta.reasoning_tokens),
  };

  for (const key of EXTENDED_NUMERIC_KEYS) {
    const s = sum(acc[key] as number | null | undefined, delta[key] as number | null | undefined);
    if (s !== null) {
      out[key] = s;
    }
  }
  return out;
}
