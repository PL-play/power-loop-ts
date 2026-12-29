import { PowerLoopError } from "../canonical/errors.js";
import { emptyUsage, type LLMTokenUsage, normalizeUsage } from "./usage.js";

const DEFAULT_USAGE_ROOTS = new Set([
  "usage",
  "x_openai_usage",
  "x_usage",
  "usage_metadata",
  "usageMetadata",
  "message",
]);
const DEFAULT_COST_ROOTS = new Set(["usage", "x_openai_usage", "x_usage", "data"]);
const DECIMAL_RE = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;
const ZERO_DECIMAL_RE = /^[+-]?(?:0+(?:\.0*)?|\.0+)(?:[eE][+-]?\d+)?$/;
const CURRENCY_RE = /^[A-Z]{3}$/;
const ALLOWED_USAGE_KEYS = new Set([
  "prompt_tokens",
  "completion_tokens",
  "total_tokens",
  "reasoning_tokens",
  "cached_tokens",
  "prompt_cached_tokens",
  "prompt_cache_miss_tokens",
  "prompt_cache_write_tokens",
  "cache_read_tokens",
  "cache_creation_tokens",
  "cache_write_tokens",
  "prompt_image_tokens",
  "image_tokens",
]);

export class ResponseExtractionError extends PowerLoopError {}

function expandDecimalPlain(raw: string): string {
  const clean = raw.startsWith("+") ? raw.slice(1) : raw;
  const eIdx = clean.search(/[eE]/);
  if (eIdx < 0) {
    if (clean.startsWith(".")) return `0${clean}`;
    if (clean.endsWith(".")) return `${clean}0`;
    return clean;
  }
  const mantissa = clean.slice(0, eIdx);
  const exp = Number(clean.slice(eIdx + 1));
  if (!Number.isInteger(exp) || Math.abs(exp) > 128) {
    throw new ResponseExtractionError("cost must be finite and nonnegative");
  }
  const dot = mantissa.indexOf(".");
  const intPart = dot >= 0 ? mantissa.slice(0, dot) : mantissa;
  const fracPart = dot >= 0 ? mantissa.slice(dot + 1) : "";
  const rawDigits = `${intPart}${fracPart}`;
  const shifted = intPart.length + exp;
  if (shifted <= 0) {
    return `0.${"0".repeat(-shifted)}${rawDigits}`;
  }
  if (shifted >= rawDigits.length) {
    return `${rawDigits}${"0".repeat(shifted - rawDigits.length)}`.replace(/^0+(?=\d)/, "");
  }
  const left = rawDigits.slice(0, shifted).replace(/^0+(?=\d)/, "") || "0";
  const right = rawDigits.slice(shifted);
  return `${left}.${right}`;
}

export function exactAmount(value: unknown): string {
  if (typeof value === "boolean" || (typeof value !== "string" && typeof value !== "number")) {
    throw new ResponseExtractionError("cost is not a decimal number");
  }
  if (typeof value === "number" && !Number.isFinite(value)) {
    throw new ResponseExtractionError("cost must be finite and nonnegative");
  }
  const str = String(value).trim();
  if (!str || str.length > 128 || !DECIMAL_RE.test(str)) {
    throw new ResponseExtractionError("cost is not a decimal number");
  }
  if (str.startsWith("-")) {
    if (!ZERO_DECIMAL_RE.test(str)) {
      throw new ResponseExtractionError("cost must be finite and nonnegative");
    }
    return "0";
  }
  if (ZERO_DECIMAL_RE.test(str)) {
    return "0";
  }
  return expandDecimalPlain(str);
}

export class ProviderCost {
  readonly amount: string;
  readonly currency: string | null;

  constructor(amount: string | number, currency: string | null = null) {
    this.amount = exactAmount(amount);
    if (currency !== null && !CURRENCY_RE.test(currency)) {
      throw new ResponseExtractionError("invalid cost currency");
    }
    this.currency = currency;
    Object.freeze(this);
  }
}

export interface TokenUsageExtractor {
  extract(response: Record<string, unknown>): LLMTokenUsage | null;
}

export interface CostExtractor {
  extract(response: Record<string, unknown>): ProviderCost | null;
}

export function readPath(response: unknown, path: string | null | undefined): unknown {
  if (typeof path !== "string" || !path || path.length > 512) return null;
  const parts = path.replace(/\[/g, ".").replace(/\]/g, "").split(".");
  let current: unknown = response;
  for (const part of parts) {
    if (current === null || current === undefined) return null;
    if (Array.isArray(current)) {
      if (!/^\d+$/.test(part)) return null;
      const idx = Number(part);
      current = idx < current.length ? current[idx] : null;
    } else if (typeof current === "object") {
      const rec = current as Record<string, unknown>;
      current = Object.hasOwn(rec, part) ? rec[part] : null;
    } else {
      return null;
    }
    if (current === null || current === undefined) return null;
  }
  return current;
}

function asNonNegativeInt(value: unknown): number {
  const s = exactAmount(value);
  const n = Number(s);
  if (!Number.isInteger(n) || n < 0 || !Number.isSafeInteger(n)) {
    throw new ResponseExtractionError("token usage must be a nonnegative integer");
  }
  return n;
}

function buildUsage(values: Record<string, unknown>): LLMTokenUsage | null {
  const out: Record<string, number> = {};
  for (const [k, v] of Object.entries(values)) {
    if (ALLOWED_USAGE_KEYS.has(k) && v !== undefined && v !== null) {
      out[k] = asNonNegativeInt(v);
    }
  }
  if (Object.keys(out).length === 0) return null;
  if (
    out.total_tokens === undefined &&
    out.prompt_tokens !== undefined &&
    out.completion_tokens !== undefined
  ) {
    out.total_tokens = out.prompt_tokens + out.completion_tokens;
  }
  const cached = out.cached_tokens ?? out.prompt_cached_tokens ?? out.cache_read_tokens ?? null;
  const cacheWrite =
    out.cache_write_tokens ?? out.prompt_cache_write_tokens ?? out.cache_creation_tokens ?? null;
  const cacheMiss = out.prompt_cache_miss_tokens ?? null;
  const imgTokens = out.prompt_image_tokens ?? out.image_tokens ?? null;
  return {
    ...emptyUsage(),
    prompt_tokens: out.prompt_tokens ?? 0,
    completion_tokens: out.completion_tokens ?? 0,
    total_tokens: out.total_tokens ?? (out.prompt_tokens ?? 0) + (out.completion_tokens ?? 0),
    prompt_cached_tokens: cached,
    prompt_cache_miss_tokens: cacheMiss,
    prompt_cache_write_tokens: cacheWrite,
    cached_tokens: cached,
    cache_hit_tokens: cached,
    cache_miss_tokens: cacheMiss,
    cache_write_tokens: cacheWrite,
    cache_creation_tokens: cacheWrite,
    reasoning_tokens: out.reasoning_tokens ?? null,
    completion_reasoning_tokens: out.reasoning_tokens ?? null,
    ...(out.cache_read_tokens !== undefined ? { cache_read_tokens: out.cache_read_tokens } : {}),
    ...(imgTokens !== null ? { prompt_image_tokens: imgTokens, image_tokens: imgTokens } : {}),
  };
}

export class DefaultTokenUsageExtractor implements TokenUsageExtractor {
  extract(response: Record<string, unknown>): LLMTokenUsage | null {
    for (const path of [
      "usage",
      "x_openai_usage",
      "x_usage",
      "usage_metadata",
      "usageMetadata",
      "message.usage",
    ]) {
      const raw = readPath(response, path);
      if (!raw || typeof raw !== "object" || Array.isArray(raw)) continue;
      const obj = raw as Record<string, unknown>;
      if ("promptTokenCount" in obj || "candidatesTokenCount" in obj) {
        return buildUsage({
          prompt_tokens: obj.promptTokenCount,
          completion_tokens: obj.candidatesTokenCount,
          total_tokens: obj.totalTokenCount,
          prompt_cached_tokens: obj.cachedContentTokenCount,
          reasoning_tokens: obj.thoughtsTokenCount ?? obj.thoughts_token_count,
        });
      }
      const cacheRead = obj.cache_read_input_tokens;
      const cacheCreation = obj.cache_creation_input_tokens;
      if (obj.input_tokens != null && (cacheRead != null || cacheCreation != null)) {
        const inputTokens = asNonNegativeInt(obj.input_tokens);
        const readTokens = cacheRead != null ? asNonNegativeInt(cacheRead) : 0;
        const creationTokens = cacheCreation != null ? asNonNegativeInt(cacheCreation) : 0;
        return buildUsage({
          ...normalizeUsage(obj),
          prompt_tokens: inputTokens + readTokens + creationTokens,
          prompt_cached_tokens: cacheRead != null ? readTokens : undefined,
          prompt_cache_miss_tokens: inputTokens + creationTokens,
          prompt_cache_write_tokens: cacheCreation != null ? creationTokens : undefined,
          cache_read_tokens: cacheRead != null ? readTokens : undefined,
          cache_creation_tokens: cacheCreation != null ? creationTokens : undefined,
          cache_write_tokens: cacheCreation != null ? creationTokens : undefined,
        });
      }
      const norm = normalizeUsage(obj);
      if (norm.prompt_tokens !== null || norm.completion_tokens !== null || norm.total_tokens !== null) {
        return norm;
      }
    }
    return null;
  }
}

export class DefaultCostExtractor implements CostExtractor {
  extract(response: Record<string, unknown>): ProviderCost | null {
    for (const root of ["usage", "x_openai_usage", "x_usage", "data.usage"]) {
      const amount = readPath(response, `${root}.cost`);
      if (amount !== null && amount !== undefined) {
        const cur = readPath(response, `${root}.currency`);
        return new ProviderCost(exactAmount(amount), typeof cur === "string" ? cur : null);
      }
    }
    return null;
  }
}

export class FieldTokenUsageExtractor implements TokenUsageExtractor {
  readonly paths: Record<string, string>;

  constructor(paths: Record<string, string>) {
    for (const key of Object.keys(paths)) {
      if (!ALLOWED_USAGE_KEYS.has(key)) {
        throw new ResponseExtractionError(`unknown usage field: ${key}`);
      }
    }
    this.paths = { ...paths };
  }

  extract(response: Record<string, unknown>): LLMTokenUsage | null {
    const mapped: Record<string, unknown> = {};
    for (const [k, p] of Object.entries(this.paths)) {
      mapped[k] = readPath(response, p);
    }
    return buildUsage(mapped);
  }
}

export class FieldCostExtractor implements CostExtractor {
  readonly amountPath: string;
  readonly currencyPath?: string;
  readonly currency?: string;

  constructor(config: { amount_path: string; currency_path?: string; currency?: string }) {
    this.amountPath = config.amount_path;
    this.currencyPath = config.currency_path;
    this.currency = config.currency;
  }

  extract(response: Record<string, unknown>): ProviderCost | null {
    const value = readPath(response, this.amountPath);
    if (value === null || value === undefined) return null;
    const rawCur = this.currencyPath ? readPath(response, this.currencyPath) : null;
    const cur = typeof rawCur === "string" ? rawCur : (this.currency ?? null);
    return new ProviderCost(exactAmount(value), cur);
  }
}

export interface ResponseExtractionConfig {
  usage?: {
    paths?: Record<string, string>;
    on_error?: "raise" | "continue";
  };
  cost?: {
    amount_path?: string;
    currency_path?: string;
    currency?: string;
    on_error?: "raise" | "continue";
  };
}

export interface MetricsInspectionResult {
  usage: LLMTokenUsage | null;
  cost: { amount: string; currency: string | null } | null;
  errors: { interface: "usage" | "cost"; error: string; message: string; on_error: string }[];
  source: Record<string, unknown>;
  config: ResponseExtractionConfig;
}

function pathRoot(path: string | undefined): string | null {
  if (!path) return null;
  return path.replace(/\[/g, ".").replace(/\]/g, "").split(".")[0] || null;
}

export class ResponseMetrics {
  readonly config: ResponseExtractionConfig;
  readonly usageExtractor?: TokenUsageExtractor;
  readonly costExtractor?: CostExtractor;
  private readonly watchRoots: Set<string> | null;

  constructor(
    config: ResponseExtractionConfig = {},
    options: { usageExtractor?: TokenUsageExtractor; costExtractor?: CostExtractor } = {},
  ) {
    for (const k of Object.keys(config)) {
      if (k !== "usage" && k !== "cost") {
        throw new ResponseExtractionError("invalid extraction configuration");
      }
    }
    for (const rule of [config.usage, config.cost]) {
      if (rule?.on_error && rule.on_error !== "raise" && rule.on_error !== "continue") {
        throw new ResponseExtractionError("invalid extraction error policy");
      }
    }
    this.config = structuredClone(config);
    this.usageExtractor = options.usageExtractor;
    this.costExtractor = options.costExtractor;
    this.watchRoots = this.computeWatchRoots();
  }

  private computeWatchRoots(): Set<string> | null {
    if (this.usageExtractor || this.costExtractor) return null;
    const roots = new Set<string>();
    if (this.config.usage?.paths) {
      for (const p of Object.values(this.config.usage.paths)) {
        const r = pathRoot(p);
        if (r) roots.add(r);
      }
    } else {
      for (const r of DEFAULT_USAGE_ROOTS) roots.add(r);
    }
    if (this.config.cost?.amount_path) {
      const r1 = pathRoot(this.config.cost.amount_path);
      const r2 = pathRoot(this.config.cost.currency_path);
      if (r1) roots.add(r1);
      if (r2) roots.add(r2);
    } else {
      for (const r of DEFAULT_COST_ROOTS) roots.add(r);
    }
    return roots;
  }

  shouldInspect(response: Record<string, unknown>): boolean {
    if (!this.watchRoots) return true;
    for (const root of this.watchRoots) {
      if (response[root] !== undefined && response[root] !== null) return true;
    }
    return false;
  }

  extractUsage(response: Record<string, unknown>): LLMTokenUsage | null {
    const extractor =
      this.usageExtractor ??
      (this.config.usage?.paths
        ? new FieldTokenUsageExtractor(this.config.usage.paths)
        : new DefaultTokenUsageExtractor());
    return extractor.extract(response);
  }

  extractCost(response: Record<string, unknown>): ProviderCost | null {
    const rule = this.config.cost;
    const extractor =
      this.costExtractor ??
      (rule?.amount_path
        ? new FieldCostExtractor({
            amount_path: rule.amount_path,
            currency_path: rule.currency_path,
            currency: rule.currency,
          })
        : new DefaultCostExtractor());
    const val = extractor.extract(response);
    if (val && val.currency === null && rule?.currency) {
      return new ProviderCost(val.amount, rule.currency);
    }
    return val;
  }

  inspect(response: Record<string, unknown>): MetricsInspectionResult {
    const result: MetricsInspectionResult = {
      usage: null,
      cost: null,
      errors: [],
      source: response,
      config: this.config,
    };
    try {
      result.usage = this.extractUsage(response);
    } catch (err) {
      result.errors.push({
        interface: "usage",
        error: err instanceof Error ? err.name : typeof err,
        message: (err instanceof Error ? err.message : String(err)).slice(0, 300),
        on_error: this.config.usage?.on_error ?? "raise",
      });
    }
    try {
      const c = this.extractCost(response);
      result.cost = c ? { amount: c.amount, currency: c.currency } : null;
    } catch (err) {
      result.errors.push({
        interface: "cost",
        error: err instanceof Error ? err.name : typeof err,
        message: (err instanceof Error ? err.message : String(err)).slice(0, 300),
        on_error: this.config.cost?.on_error ?? "raise",
      });
    }
    return result;
  }
}

export function enforceExtractionPolicy(inspection: MetricsInspectionResult): void {
  if (inspection.errors.some((e) => e.on_error === "raise")) {
    throw new ResponseExtractionError("response_metrics_extraction_failed");
  }
}
