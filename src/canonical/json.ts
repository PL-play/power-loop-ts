import { createHash } from "node:crypto";
import { RuntimeRequestError } from "./errors.js";

/**
 * Compare two strings by Unicode code point order (matching Python `str < str`
 * and `json.dumps(..., sort_keys=True)`).
 *
 * CRITICAL: JavaScript default `<` / `Array.prototype.sort()` compares UTF-16
 * code units, which diverges for BMP U+E000..U+FFFF vs supplementary U+10000+
 * (e.g. "\uFF00" vs "😀" U+1F600).
 */
export function compareCodePoints(a: string, b: string): number {
  let ia = 0;
  let ib = 0;
  while (ia < a.length && ib < b.length) {
    const ca = a.codePointAt(ia)!;
    const cb = b.codePointAt(ib)!;
    if (ca !== cb) return ca < cb ? -1 : 1;
    ia += ca > 0xffff ? 2 : 1;
    ib += cb > 0xffff ? 2 : 1;
  }
  if (ia < a.length) return 1;
  if (ib < b.length) return -1;
  return 0;
}

function isPlainObject(value: object): boolean {
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function hasLoneSurrogate(s: string): boolean {
  return /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/.test(s);
}

function serializeJson(value: unknown, itemSep: string, kvSep: string, seen: Set<object>): string {
  if (value === null) return "null";
  if (typeof value === "boolean") return value ? "true" : "false";
  if (typeof value === "number") {
    if (!Number.isFinite(value)) {
      throw new RuntimeRequestError("invalid_options", "strict JSON required");
    }
    if (Object.is(value, -0)) return "0";
    const abs = Math.abs(value);
    if (!Number.isInteger(value) && abs > 0 && abs < 1e-4) {
      return value.toExponential().replace(/e-([1-9])$/, "e-0$1");
    }
    return String(value);
  }
  if (typeof value === "string") {
    if (hasLoneSurrogate(value)) {
      throw new RuntimeRequestError("invalid_options", "strict JSON required");
    }
    return JSON.stringify(value);
  }
  const t = typeof value;
  if (t === "undefined" || t === "function" || t === "symbol" || t === "bigint") {
    throw new RuntimeRequestError("invalid_options", "strict JSON required");
  }
  const objRef = value as object;
  if (seen.has(objRef)) {
    throw new RuntimeRequestError("invalid_options", "strict JSON required");
  }
  seen.add(objRef);
  try {
    if (Array.isArray(value)) {
      const parts = value.map((item) => serializeJson(item, itemSep, kvSep, seen));
      return `[${parts.join(itemSep)}]`;
    }
    if (typeof (value as { toPlain?: unknown }).toPlain === "function") {
      return serializeJson((value as { toPlain: () => unknown }).toPlain(), itemSep, kvSep, seen);
    }
    if (value instanceof Map) {
      const obj: Record<string, unknown> = Object.create(null);
      for (const [k, v] of value.entries()) {
        if (typeof k !== "string") {
          throw new RuntimeRequestError("invalid_options", "strict JSON required");
        }
        obj[k] = v;
      }
      return serializeJson(obj, itemSep, kvSep, seen);
    }
    if (!isPlainObject(objRef)) {
      throw new RuntimeRequestError("invalid_options", "strict JSON required");
    }
    const obj = value as Record<string, unknown>;
    const keys = Object.keys(obj).sort(compareCodePoints);
    const entries: string[] = [];
    for (const k of keys) {
      if (hasLoneSurrogate(k)) {
        throw new RuntimeRequestError("invalid_options", "strict JSON required");
      }
      const v = obj[k];
      if (v === undefined) {
        throw new RuntimeRequestError("invalid_options", "strict JSON required");
      }
      entries.push(`${JSON.stringify(k)}${kvSep}${serializeJson(v, itemSep, kvSep, seen)}`);
    }
    return `{${entries.join(itemSep)}}`;
  } finally {
    seen.delete(objRef);
  }
}

export function canonicalJson(value: unknown): string {
  return serializeJson(value, ",", ":", new Set<object>());
}

/**
 * Matches Python `json.dumps(value, ensure_ascii=False, sort_keys=True)` with
 * default separators `(", ", ": ")` (used by `fold_dedup_hash` for non-string keys).
 */
export function pythonDefaultSortedJson(value: unknown): string {
  return serializeJson(value, ", ", ": ", new Set<object>());
}

export function sha256Canonical(value: unknown): string {
  return createHash("sha256").update(canonicalJson(value), "utf8").digest("hex");
}

function deepFreeze<T>(value: T): T {
  if (value !== null && typeof value === "object") {
    Object.freeze(value);
    for (const v of Object.values(value as Record<string, unknown>)) {
      deepFreeze(v);
    }
  }
  return value;
}

export function freezeJson<T>(value: T): T {
  const encoded = canonicalJson(value);
  return deepFreeze(JSON.parse(encoded) as T);
}
