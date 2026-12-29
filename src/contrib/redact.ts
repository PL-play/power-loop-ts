export const DEFAULT_REDACT_KEYS: readonly string[] = [
  "api_key",
  "api-key",
  "apikey",
  "authorization",
  "bearer",
  "password",
  "passwd",
  "secret",
  "secret_key",
  "access_key",
  "private_key",
  "access_token",
  "refresh_token",
  "auth_token",
  "id_token",
];

export const REDACTED = "***";

export const DEFAULT_VALUE_PATTERNS: readonly RegExp[] = [
  /\bBearer\s+[A-Za-z0-9._~+/=-]{12,}/gi,
  /\b(?:sk|rk|pk|xoxb|xoxp|ghp|gho|github_pat)[-_][A-Za-z0-9_-]{16,}/g,
  /\bAKIA[0-9A-Z]{16}\b/g,
  /\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+/g,
  /\bAIza[0-9A-Za-z_-]{35}\b/g,
];

export function resolveRedact(redactKeys?: Iterable<string> | null): readonly string[] {
  const keys = redactKeys === undefined || redactKeys === null ? DEFAULT_REDACT_KEYS : [...redactKeys];
  return keys.map((k) => k.toLowerCase());
}

export function scrubValueSecrets(text: string, patterns: readonly RegExp[]): string {
  let out = text;
  for (const pat of patterns) {
    const flags = pat.flags.includes("g") ? pat.flags : `${pat.flags}g`;
    const globalPat = new RegExp(pat.source, flags);
    out = out.replace(globalPat, REDACTED);
  }
  return out;
}

const DEFAULT_MAX_DEPTH = 16;
const DEFAULT_MAX_NODES = 2000;

export function sanitize(
  value: unknown,
  limit: number,
  redactLower: readonly string[],
  options: {
    maxList?: number;
    maxDepth?: number;
    maxNodes?: number;
    valuePatterns?: readonly RegExp[] | null;
  } = {},
  seen: WeakSet<object> = new WeakSet<object>(),
  depth = 0,
  budget: { remaining: number } = { remaining: options.maxNodes ?? DEFAULT_MAX_NODES },
): unknown {
  const maxList = options.maxList ?? 50;
  const maxDepth = options.maxDepth ?? DEFAULT_MAX_DEPTH;
  const valuePatterns = options.valuePatterns ?? null;

  if (typeof value === "string") {
    // Scrub BEFORE truncating so a secret straddling the truncation boundary cannot leak a prefix.
    const text = valuePatterns ? scrubValueSecrets(value, valuePatterns) : value;
    if (limit > 0 && text.length > limit) {
      return `${text.slice(0, limit)}…(+${text.length - limit})`;
    }
    return text;
  }
  if (typeof value === "bigint") {
    return value.toString(10);
  }
  if (value === null || typeof value !== "object") {
    return value;
  }
  if (Buffer.isBuffer(value)) {
    return `[Binary ${value.byteLength} bytes]`;
  }
  if (ArrayBuffer.isView(value)) {
    return `[Binary ${value.byteLength} bytes]`;
  }
  if (value instanceof ArrayBuffer) {
    return `[Binary ${value.byteLength} bytes]`;
  }
  if (value instanceof Date) {
    return Number.isNaN(value.getTime()) ? "Invalid Date" : value.toISOString();
  }
  if (value instanceof RegExp) {
    return value.toString();
  }
  if (seen.has(value)) {
    return "[Circular]";
  }
  if (depth >= maxDepth) {
    return "[MaxDepth]";
  }
  if (budget.remaining <= 0) {
    return "[Truncated]";
  }
  budget.remaining -= 1;
  seen.add(value);
  try {
    if (value instanceof Error) {
      return {
        name: sanitize(value.name, limit, redactLower, options, seen, depth + 1, budget),
        message: sanitize(value.message, limit, redactLower, options, seen, depth + 1, budget),
        ...(value.stack
          ? { stack: sanitize(value.stack, limit, redactLower, options, seen, depth + 1, budget) }
          : {}),
      };
    }
    if (Array.isArray(value)) {
      return value
        .slice(0, maxList)
        .map((v) => sanitize(v, limit, redactLower, options, seen, depth + 1, budget));
    }
    if (value instanceof Set) {
      return [...value]
        .slice(0, maxList)
        .map((v) => sanitize(v, limit, redactLower, options, seen, depth + 1, budget));
    }
    if (value instanceof Map) {
      const out: Record<string, unknown> = Object.create(null);
      let count = 0;
      for (const [k, v] of value.entries()) {
        if (count >= maxList) break;
        count += 1;
        const ks = String(k);
        const kl = ks.toLowerCase();
        out[ks] = redactLower.some((r) => r.length > 0 && kl.includes(r))
          ? REDACTED
          : sanitize(v, limit, redactLower, options, seen, depth + 1, budget);
      }
      return out;
    }
    const out: Record<string, unknown> = Object.create(null);
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      const kl = k.toLowerCase();
      out[k] = redactLower.some((r) => r.length > 0 && kl.includes(r))
        ? REDACTED
        : sanitize(v, limit, redactLower, options, seen, depth + 1, budget);
    }
    return out;
  } finally {
    seen.delete(value);
  }
}
