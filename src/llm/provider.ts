import { AnthropicChatClient } from "./anthropic.js";
import type { ModelCapabilitiesInput } from "./capabilities.js";
import { EchoLLMService } from "./echo.js";
import type { AttachmentReader } from "./multimodal.js";
import { OpenAICompatibleChatClient } from "./openai_compatible.js";
import { normalizeReasoningEffort, type ReasoningEffort } from "./thinking_control.js";
import type { AnthropicChatConfig, LLMService, OpenAICompatibleChatConfig } from "./types.js";

export const DEFAULT_PREFIX = "POWER_LOOP";
export const LEGACY_PREFIX = "OPENAI_COMPAT";

export interface LLMProviderConfigInit {
  baseUrl: string;
  apiKey: string;
  model: string;
  provider?: string;
  timeoutS?: number;
  maxTokens?: number;
  temperature?: number;
  maxRetries?: number;
  extra?: Record<string, unknown>;
  capabilities?: ModelCapabilitiesInput;
  responseExtraction?: Record<string, unknown>;
  reason?: boolean | null;
  reasoningEffort?: ReasoningEffort | null;
  fetch?: typeof globalThis.fetch;
  attachmentReader?: AttachmentReader | null;
}

export class LLMProviderConfig {
  readonly baseUrl: string;
  readonly apiKey: string;
  readonly model: string;
  readonly provider: string;
  readonly timeoutS: number;
  readonly maxTokens: number;
  readonly temperature: number;
  readonly maxRetries: number;
  readonly extra: Record<string, unknown>;
  readonly capabilities: ModelCapabilitiesInput;
  readonly responseExtraction: Record<string, unknown>;
  readonly reason: boolean | null;
  readonly reasoningEffort: ReasoningEffort | null;
  readonly fetch?: typeof globalThis.fetch;
  readonly attachmentReader?: AttachmentReader | null;

  constructor(init: LLMProviderConfigInit) {
    const missing: string[] = [];
    if (!init.baseUrl) missing.push("baseUrl");
    if (!init.apiKey) missing.push("apiKey");
    if (!init.model) missing.push("model");
    if (missing.length > 0) {
      throw new Error(`LLMProviderConfig missing required field(s): ${missing.join(", ")}`);
    }
    this.baseUrl = init.baseUrl;
    this.apiKey = init.apiKey;
    this.model = init.model;
    this.provider = init.provider ?? "openai";
    this.timeoutS = init.timeoutS ?? 180.0;
    this.maxTokens = init.maxTokens ?? 8000;
    this.temperature = init.temperature ?? 0.0;
    this.maxRetries = init.maxRetries ?? 3;
    this.extra = { ...(init.extra ?? {}) };
    this.capabilities = { ...(init.capabilities ?? {}) };
    this.responseExtraction = { ...(init.responseExtraction ?? {}) };
    this.reason = init.reason ?? null;
    this.reasoningEffort = normalizeReasoningEffort(init.reasoningEffort);
    this.fetch = init.fetch;
    this.attachmentReader = init.attachmentReader ?? null;
  }

  get isReady(): boolean {
    return Boolean(this.baseUrl && this.apiKey && this.model);
  }

  withOverrides(patch: Partial<LLMProviderConfigInit>): LLMProviderConfig {
    return new LLMProviderConfig({
      baseUrl: patch.baseUrl ?? this.baseUrl,
      apiKey: patch.apiKey ?? this.apiKey,
      model: patch.model ?? this.model,
      provider: patch.provider ?? this.provider,
      timeoutS: patch.timeoutS ?? this.timeoutS,
      maxTokens: patch.maxTokens ?? this.maxTokens,
      temperature: patch.temperature ?? this.temperature,
      maxRetries: patch.maxRetries ?? this.maxRetries,
      extra: patch.extra ?? this.extra,
      capabilities: patch.capabilities ?? this.capabilities,
      responseExtraction: patch.responseExtraction ?? this.responseExtraction,
      reason: patch.reason !== undefined ? patch.reason : this.reason,
      reasoningEffort: patch.reasoningEffort !== undefined ? patch.reasoningEffort : this.reasoningEffort,
      fetch: patch.fetch ?? this.fetch,
      attachmentReader: patch.attachmentReader !== undefined ? patch.attachmentReader : this.attachmentReader,
    });
  }

  static fromEnv(
    options: {
      prefix?: string;
      fallbackPrefix?: string | null;
      env?: Record<string, string | undefined>;
    } = {},
  ): LLMProviderConfig {
    const prefix = options.prefix ?? DEFAULT_PREFIX;
    const fallbackPrefix = options.fallbackPrefix === undefined ? LEGACY_PREFIX : options.fallbackPrefix;
    const src = options.env ?? process.env;

    const get = (name: string, fallback?: string): string | undefined => {
      const primary = src[`${prefix}_${name}`];
      if (primary) return primary;
      if (fallbackPrefix) {
        const alt = src[`${fallbackPrefix}_${name}`];
        if (alt) return alt;
      }
      return fallback;
    };

    let baseUrl = get("BASE_URL", "") ?? "";
    let apiKey = get("API_KEY", "") ?? "";
    let model = get("MODEL", "") ?? "";
    const provider = get("PROVIDER", "openai") || "openai";
    const timeoutS = Number(get("TIMEOUT_S", "180") || 180);
    const maxTokens = Math.trunc(Number(get("MAX_TOKENS", "8000") || 8000));
    const temperature = Number(get("TEMPERATURE", "0") || 0);
    const maxRetries = Math.trunc(Number(get("MAX_RETRIES", "3") || 3));

    const extra: Record<string, unknown> = {};
    const normProvider = provider.trim().toLowerCase();
    if (normProvider === "echo" || normProvider === "stub") {
      baseUrl = baseUrl || "echo://local";
      apiKey = apiKey || "echo";
      model = model || "echo";
      const reply = get("ECHO_REPLY");
      if (reply !== undefined) extra.echo_reply = reply;
      const sleep = get("ECHO_SLEEP");
      if (sleep !== undefined) extra.echo_sleep_s = Number(sleep);
    }

    return new LLMProviderConfig({
      baseUrl,
      apiKey,
      model,
      provider,
      timeoutS,
      maxTokens,
      temperature,
      maxRetries,
      extra,
    });
  }

  toOpenAICompatible(): OpenAICompatibleChatConfig {
    const requestExtra =
      this.extra.request_extra &&
      typeof this.extra.request_extra === "object" &&
      !Array.isArray(this.extra.request_extra)
        ? { ...(this.extra.request_extra as Record<string, unknown>) }
        : {};
    return {
      baseUrl: this.baseUrl,
      apiKey: this.apiKey,
      model: this.model,
      timeoutS: this.timeoutS,
      maxTokens: this.maxTokens,
      temperature: this.temperature,
      maxRetries: this.maxRetries,
      capabilities: { ...this.capabilities },
      requestExtra,
      reason: this.reason,
      reasoningEffort: this.reasoningEffort,
      fetch: this.fetch,
      attachmentReader: this.attachmentReader,
    };
  }

  toAnthropic(): AnthropicChatConfig {
    return {
      baseUrl: this.baseUrl,
      apiKey: this.apiKey,
      model: this.model,
      timeoutS: this.timeoutS,
      maxTokens: this.maxTokens,
      temperature: this.temperature,
      maxRetries: this.maxRetries,
      capabilities: { ...this.capabilities },
      reason: this.reason,
      reasoningEffort: this.reasoningEffort,
      fetch: this.fetch,
      attachmentReader: this.attachmentReader,
    };
  }
}

export function createLlmServiceFromConfig(cfg: LLMProviderConfig): LLMService {
  const provider = cfg.provider.trim().toLowerCase();
  if (provider === "echo" || provider === "stub") {
    return new EchoLLMService({
      reply: typeof cfg.extra.echo_reply === "string" ? cfg.extra.echo_reply : null,
      prefix: typeof cfg.extra.echo_prefix === "string" ? cfg.extra.echo_prefix : "",
      sleepS: Number(cfg.extra.echo_sleep_s ?? 0) || 0,
    });
  }
  if (provider === "anthropic" || provider === "claude" || provider === "dashscope-anthropic") {
    return new AnthropicChatClient(cfg.toAnthropic());
  }
  return new OpenAICompatibleChatClient(cfg.toOpenAICompatible());
}

export function createLlmServiceFromEnv(
  options: { prefix?: string; fallbackPrefix?: string | null; env?: Record<string, string | undefined> } = {},
): LLMService {
  return createLlmServiceFromConfig(LLMProviderConfig.fromEnv(options));
}
