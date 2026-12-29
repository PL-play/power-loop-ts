import { RuntimeRequestError } from "../canonical/errors.js";
import { computeSubId, subtreeEventMessageId } from "../canonical/hashes.js";
import { canonicalJson, compareCodePoints } from "../canonical/json.js";

export const SUB_EVT_ID_PREFIX = "sub_evt:";

export const VALID_SUBSCRIPTION_EVENTS = [
  "spawned",
  "completed",
  "failed",
  "cancelled",
  "waiting",
  "tool_completed",
  "tool_failed",
] as const;

export type SubscriptionEventType = (typeof VALID_SUBSCRIPTION_EVENTS)[number];

export const DEFAULT_SUBSCRIPTION_EVENTS: readonly SubscriptionEventType[] = [
  "spawned",
  "completed",
  "failed",
  "waiting",
];

export const VALID_WAKE_MODES = ["coalesced", "immediate", "passive"] as const;
export type SubscriptionWakeMode = (typeof VALID_WAKE_MODES)[number];

export const VALID_DELIVERIES = ["follow_up", "steer"] as const;
export type SubscriptionDelivery = (typeof VALID_DELIVERIES)[number];

export const DEFAULT_COALESCE_SECONDS = 10;
export const MAX_COALESCE_SECONDS = 300;
export const MAX_SUBSCRIPTIONS_PER_SUBSCRIBER = 8;
export const MAX_SUBSCRIPTIONS_PER_SESSION = MAX_SUBSCRIPTIONS_PER_SUBSCRIBER;
export const MAX_TOTAL_SUBSCRIPTIONS_PER_SESSION = 24;
export const MAX_TOOL_EVENTS_PER_SEND = 10;
export const MAX_TOOLS_WHITELIST = 16;
export const MAX_TTL_SECONDS = 604_800; // 7 days

const VALID_EVENTS_SET = new Set<string>(VALID_SUBSCRIPTION_EVENTS);
const TOOL_EVENTS_SET = new Set<string>(["tool_completed", "tool_failed"]);
const DIRECT_DEDUP_EVENTS = new Set<string>(["spawned", "completed", "failed", "cancelled"]);
const VALID_WAKE_MODES_SET = new Set<string>(VALID_WAKE_MODES);
const VALID_DELIVERIES_SET = new Set<string>(VALID_DELIVERIES);

const ALLOWED_JSON_RULE_KEYS = new Set<string>([
  "depth",
  "definitions",
  "names",
  "events",
  "tools",
  "wake_mode",
  "passive_events",
  "coalesce_seconds",
  "delivery",
  "ttl_seconds",
  "include_future",
]);

const WAKE_MODE_RANK: Record<SubscriptionWakeMode, number> = {
  passive: 0,
  coalesced: 1,
  immediate: 2,
};

const DELIVERY_RANK: Record<SubscriptionDelivery, number> = {
  follow_up: 0,
  steer: 1,
};

const DEPTH_SHORTHAND_RE = /^[Ll](.+)$/;
const TTL_DURATION_RE = /^([0-9]+)([smhSMH])$/;
const WAKE_SECONDS_RE = /^([0-9]+)[sS]$/;

function codePointCompare(a: string, b: string): number {
  return compareCodePoints(a, b);
}

function sortedUnique(items: Iterable<string>): string[] {
  return [...new Set(items)].sort(codePointCompare);
}

export interface EventSubscriptionRecord {
  sub_id: string;
  subscriber_session_id: string;
  subscriber_is_root: boolean;
  origin_depth: number;
  min_depth: number;
  max_depth: number | null;
  definitions: string[];
  names: string[];
  events: SubscriptionEventType[];
  tools: string[];
  wake_mode: SubscriptionWakeMode;
  passive_events: SubscriptionEventType[];
  coalesce_seconds: number;
  delivery: SubscriptionDelivery;
  expires_at_ms: number | null;
  include_future: boolean;
}

export interface SubscriptionRuleInput {
  depth?: number | { min?: number; max?: number | null };
  definitions?: string[];
  names?: string[];
  events?: SubscriptionEventType[];
  tools?: string[];
  wake_mode?: SubscriptionWakeMode;
  passive_events?: SubscriptionEventType[];
  coalesce_seconds?: number;
  delivery?: SubscriptionDelivery;
  ttl_seconds?: number | null;
  include_future?: boolean;
}

export interface AggregatedDelivery {
  subscriberSessionId: string;
  subscriberIsRoot: boolean;
  wakeMode: SubscriptionWakeMode;
  delivery: SubscriptionDelivery;
  coalesceSeconds: number;
  subIds: string[];
  originDepth: number;
}

export interface ActiveSubscriptionSummary {
  sub_id: string;
  subscriber_session_id: string;
  depth: string;
  events: SubscriptionEventType[];
  wake: string;
  include_future: boolean;
  expires_at: string | null;
  definitions?: string[];
  names?: string[];
  tools?: string[];
  passive_events?: SubscriptionEventType[];
}

function normalizeSendIndex(v: unknown): number | null {
  if (typeof v !== "number" || !Number.isInteger(v) || v < 1) return null;
  return v;
}

function singleLine(text: unknown, limit: number): string {
  if (text == null) return "";
  const s = String(text)
    .replace(/[\r\n]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (s.length > limit) return `${s.slice(0, Math.max(0, limit - 1))}…`;
  return s;
}

function utcIso(tsMs?: number): string {
  const d = tsMs !== undefined ? new Date(tsMs) : new Date();
  return d.toISOString().replace(/\.\d{3}Z$/, "Z");
}

const MAX_SUBSCRIPTION_DEPTH = 64;
const MAX_IDENTITY_FILTER_ITEMS = 16;
const MAX_IDENTITY_FILTER_LEN = 128;

function isPlainInteger(v: unknown): v is number {
  return typeof v === "number" && Number.isSafeInteger(v);
}

function parseDepthExpr(expr: string): { relMin: number; relMax: number | null; isL0: boolean } {
  const s = expr.trim();
  if (!s) throw new RuntimeRequestError("invalid_options", "depth expression cannot be empty");
  if (s === "0") return { relMin: 0, relMax: 0, isL0: true };
  if (s.startsWith(">=")) {
    const rest = s.slice(2);
    if (!/^[0-9]+$/.test(rest)) {
      throw new RuntimeRequestError("invalid_options", `invalid depth expression '${expr}'`);
    }
    const n = Number(rest);
    if (!Number.isSafeInteger(n) || n < 1 || n > MAX_SUBSCRIPTION_DEPTH) {
      throw new RuntimeRequestError(
        "invalid_options",
        `depth lower bound must be in 1..${MAX_SUBSCRIPTION_DEPTH} (got '${expr}')`,
      );
    }
    return { relMin: n, relMax: null, isL0: false };
  }
  if (s.endsWith("+")) {
    const rest = s.slice(0, -1);
    if (!/^[0-9]+$/.test(rest)) {
      throw new RuntimeRequestError("invalid_options", `invalid depth expression '${expr}'`);
    }
    const n = Number(rest);
    if (!Number.isSafeInteger(n) || n < 1 || n > MAX_SUBSCRIPTION_DEPTH) {
      throw new RuntimeRequestError(
        "invalid_options",
        `depth lower bound must be in 1..${MAX_SUBSCRIPTION_DEPTH} (got '${expr}')`,
      );
    }
    return { relMin: n, relMax: null, isL0: false };
  }
  if (s.includes("..")) {
    const parts = s.split("..");
    if (parts.length !== 2 || !/^[0-9]+$/.test(parts[0]!) || !/^[0-9]+$/.test(parts[1]!)) {
      throw new RuntimeRequestError("invalid_options", `invalid depth range '${expr}'`);
    }
    const lo = Number(parts[0]!);
    const hi = Number(parts[1]!);
    if (
      !Number.isSafeInteger(lo) ||
      !Number.isSafeInteger(hi) ||
      lo < 1 ||
      hi < lo ||
      hi > MAX_SUBSCRIPTION_DEPTH
    ) {
      throw new RuntimeRequestError(
        "invalid_options",
        `invalid depth range '${expr}' (require 1 <= min <= max <= ${MAX_SUBSCRIPTION_DEPTH})`,
      );
    }
    return { relMin: lo, relMax: hi, isL0: false };
  }
  if (s.includes("-")) {
    const parts = s.split("-");
    if (parts.length !== 2 || !/^[0-9]+$/.test(parts[0]!) || !/^[0-9]+$/.test(parts[1]!)) {
      throw new RuntimeRequestError("invalid_options", `invalid depth range '${expr}'`);
    }
    const lo = Number(parts[0]!);
    const hi = Number(parts[1]!);
    if (
      !Number.isSafeInteger(lo) ||
      !Number.isSafeInteger(hi) ||
      lo < 1 ||
      hi < lo ||
      hi > MAX_SUBSCRIPTION_DEPTH
    ) {
      throw new RuntimeRequestError(
        "invalid_options",
        `invalid depth range '${expr}' (require 1 <= min <= max <= ${MAX_SUBSCRIPTION_DEPTH})`,
      );
    }
    return { relMin: lo, relMax: hi, isL0: false };
  }
  if (/^[0-9]+$/.test(s)) {
    const n = Number(s);
    if (!Number.isSafeInteger(n) || n < 1 || n > MAX_SUBSCRIPTION_DEPTH) {
      throw new RuntimeRequestError(
        "invalid_options",
        `invalid depth '${expr}' (must be in 1..${MAX_SUBSCRIPTION_DEPTH})`,
      );
    }
    return { relMin: n, relMax: n, isL0: false };
  }
  throw new RuntimeRequestError("invalid_options", `invalid depth expression '${expr}'`);
}

function parseCsvIdentifiers(rawVal: string, fieldName: string): string[] {
  if (!rawVal) throw new RuntimeRequestError("invalid_options", `${fieldName} value cannot be empty`);
  const out: string[] = [];
  for (const item of rawVal.split(",")) {
    if (!item) {
      throw new RuntimeRequestError("invalid_options", `${fieldName} contains an empty entry`);
    }
    if (item.includes("*")) {
      throw new RuntimeRequestError(
        "invalid_options",
        `wildcard '*' is forbidden in ${fieldName}; specify exact names`,
      );
    }
    if (/\s/.test(item)) {
      throw new RuntimeRequestError(
        "invalid_options",
        `${fieldName} entry '${item}' cannot contain whitespace in DSL; use JSON SubscriptionRule instead`,
      );
    }
    out.push(item);
  }
  return out;
}

function parseTtlDsl(rawVal: string): number | null {
  const low = rawVal.trim().toLowerCase();
  if (low === "forever" || low === "permanent") return null;
  const m = TTL_DURATION_RE.exec(low);
  if (!m) {
    throw new RuntimeRequestError(
      "invalid_options",
      `invalid ttl '${rawVal}'; expected '<N>s', '<N>m', '<N>h', or 'forever'`,
    );
  }
  const amount = Number(m[1]!);
  const unit = m[2]!.toLowerCase();
  const mult = unit === "s" ? 1 : unit === "m" ? 60 : 3600;
  const seconds = amount * mult;
  if (!Number.isInteger(seconds) || seconds < 1 || seconds > MAX_TTL_SECONDS) {
    throw new RuntimeRequestError(
      "invalid_options",
      `ttl_seconds must be in 1..${MAX_TTL_SECONDS} (got '${rawVal}' = ${seconds}s)`,
    );
  }
  return seconds;
}

function dslClauseToRuleMap(clause: string): Record<string, unknown> {
  const tokens = clause.trim().split(/\s+/).filter(Boolean);
  if (tokens.length === 0) {
    throw new RuntimeRequestError("invalid_options", "empty subscription rule");
  }
  const seen = new Set<string>();
  const rule: Record<string, unknown> = {};
  let wakeSteer = false;

  const claim = (dim: string) => {
    if (seen.has(dim)) {
      throw new RuntimeRequestError("invalid_options", `duplicate subscription clause '${dim}'`);
    }
    seen.add(dim);
  };

  for (const tok of tokens) {
    const colonIdx = tok.indexOf(":");
    if (colonIdx === -1) {
      const m = DEPTH_SHORTHAND_RE.exec(tok);
      if (!m) {
        throw new RuntimeRequestError("invalid_options", `unknown subscription token '${tok}'`);
      }
      claim("depth");
      const { relMin, relMax, isL0 } = parseDepthExpr(m[1]!);
      rule.depth = isL0 ? 0 : { min: relMin, max: relMax };
      continue;
    }

    const key = tok.slice(0, colonIdx).trim().toLowerCase();
    const val = tok.slice(colonIdx + 1).trim();
    if (!key || !val) {
      throw new RuntimeRequestError("invalid_options", `malformed subscription token '${tok}'`);
    }

    if (key === "depth") {
      claim("depth");
      const { relMin, relMax, isL0 } = parseDepthExpr(val);
      rule.depth = isL0 ? 0 : { min: relMin, max: relMax };
    } else if (key === "def" || key === "definition" || key === "definitions") {
      claim("definitions");
      rule.definitions = parseCsvIdentifiers(val, "definitions");
    } else if (key === "name" || key === "names") {
      claim("names");
      rule.names = parseCsvIdentifiers(val, "names");
    } else if (key === "on" || key === "event" || key === "events") {
      claim("events");
      if (val.includes("(") || val.includes(")")) {
        throw new RuntimeRequestError(
          "invalid_options",
          "inline parentheses in 'on:' are not supported; use separate 'tools:...' token",
        );
      }
      rule.events = val.split(",").map((p) => p.trim());
    } else if (key === "tool" || key === "tools") {
      claim("tools");
      rule.tools = parseCsvIdentifiers(val, "tools");
    } else if (key === "passive") {
      claim("passive_events");
      rule.passive_events = val.split(",").map((p) => p.trim());
    } else if (key === "wake") {
      claim("wake");
      const low = val.toLowerCase();
      if (low === "immediate") {
        rule.wake_mode = "immediate";
        rule.coalesce_seconds = 0;
      } else if (low === "passive") {
        rule.wake_mode = "passive";
        rule.coalesce_seconds = 0;
      } else if (low === "steer") {
        rule.wake_mode = "immediate";
        rule.coalesce_seconds = 0;
        wakeSteer = true;
      } else {
        const ms = WAKE_SECONDS_RE.exec(low);
        if (!ms) {
          throw new RuntimeRequestError(
            "invalid_options",
            `invalid wake token '${tok}'; expected '<0..300>s', 'immediate', 'passive', or 'steer'`,
          );
        }
        const secs = Number(ms[1]!);
        if (!Number.isInteger(secs) || secs < 0 || secs > MAX_COALESCE_SECONDS) {
          throw new RuntimeRequestError(
            "invalid_options",
            `subscribe.coalesce_seconds must be in 0..${MAX_COALESCE_SECONDS}`,
          );
        }
        rule.coalesce_seconds = secs;
        rule.wake_mode = secs === 0 ? "immediate" : "coalesced";
      }
    } else if (key === "delivery") {
      claim("delivery");
      rule.delivery = val.toLowerCase();
    } else if (key === "ttl") {
      claim("ttl");
      rule.ttl_seconds = parseTtlDsl(val);
    } else if (key === "future" || key === "inherit") {
      claim("include_future");
      const low = val.toLowerCase();
      if (low === "on" || low === "true") {
        rule.include_future = true;
      } else if (low === "off" || low === "false") {
        rule.include_future = false;
      } else {
        throw new RuntimeRequestError(
          "invalid_options",
          `invalid ${key} value '${val}'; expected 'on'/'off' or 'true'/'false'`,
        );
      }
    } else {
      throw new RuntimeRequestError("invalid_options", `unknown subscription token '${tok}'`);
    }
  }

  if (wakeSteer) {
    if (rule.delivery !== undefined && rule.delivery !== "steer") {
      throw new RuntimeRequestError("invalid_options", "delivery='follow_up' conflicts with wake:steer");
    }
    rule.delivery = "steer";
  }
  return rule;
}

function compileRuleMap(
  rawMap: Record<string, unknown>,
  options: {
    callerSid: string;
    callerIsRoot: boolean;
    callerDepth: number;
    targetDepth: number | null;
    action: "create" | "subscribe" | "unsubscribe";
    subSessionIsAll: boolean;
    defaultCoalesceSeconds: number;
    effNowMs: number;
    fromDsl: boolean;
  },
): EventSubscriptionRecord {
  if (!options.fromDsl) {
    const unknown = Object.keys(rawMap)
      .filter((k) => !ALLOWED_JSON_RULE_KEYS.has(k))
      .sort(codePointCompare);
    if (unknown.length > 0) {
      throw new RuntimeRequestError(
        "invalid_options",
        `unknown subscription rule keys: ${unknown.join(", ")}`,
      );
    }
  }

  // 1. Depth
  const rawDepth = rawMap.depth;
  let isL0 = false;
  let relMin = 1;
  let relMax: number | null = null;
  if (rawDepth === undefined || rawDepth === null) {
    relMin = 1;
    relMax = null;
  } else if (isPlainInteger(rawDepth)) {
    if (rawDepth === 0) {
      isL0 = true;
      relMin = 0;
      relMax = 0;
    } else if (rawDepth >= 1) {
      relMin = rawDepth;
      relMax = rawDepth;
    } else {
      throw new RuntimeRequestError("invalid_options", `invalid depth '${rawDepth}'`);
    }
  } else if (typeof rawDepth === "object" && !Array.isArray(rawDepth)) {
    const dObj = rawDepth as Record<string, unknown>;
    const unknownD = Object.keys(dObj)
      .filter((k) => k !== "min" && k !== "max")
      .sort(codePointCompare);
    if (unknownD.length > 0) {
      throw new RuntimeRequestError(
        "invalid_options",
        `unknown subscribe.depth keys: ${unknownD.join(", ")}`,
      );
    }
    const rMin = dObj.min === undefined ? 1 : dObj.min;
    const rMax = dObj.max === undefined ? null : dObj.max;
    if (!isPlainInteger(rMin) || rMin < 1) {
      throw new RuntimeRequestError("invalid_options", "subscribe.depth.min must be an integer >= 1");
    }
    if (rMax !== null && (!isPlainInteger(rMax) || rMax < rMin)) {
      throw new RuntimeRequestError(
        "invalid_options",
        "subscribe.depth.max must be null or an integer >= min",
      );
    }
    relMin = rMin;
    relMax = rMax;
  } else {
    throw new RuntimeRequestError(
      "invalid_options",
      "subscribe.depth must be an integer or {min, max} object",
    );
  }

  if (!isL0 && (relMin > MAX_SUBSCRIPTION_DEPTH || (relMax !== null && relMax > MAX_SUBSCRIPTION_DEPTH))) {
    throw new RuntimeRequestError(
      "invalid_options",
      `subscribe.depth bounds must be <= ${MAX_SUBSCRIPTION_DEPTH}`,
    );
  }

  let minDepth: number;
  let maxDepth: number | null;
  let hashRelMin: number;
  let hashRelMax: number | null;

  if (isL0) {
    if (
      (options.action !== "subscribe" && options.action !== "unsubscribe") ||
      options.subSessionIsAll ||
      options.targetDepth === null
    ) {
      throw new RuntimeRequestError(
        "invalid_options",
        "L0 / depth=0 is only valid on action='subscribe'/'unsubscribe' with an exact sub_session",
      );
    }
    if (options.targetDepth < options.callerDepth + 1) {
      throw new RuntimeRequestError("invalid_options", "subscription target must be a descendant");
    }
    minDepth = options.targetDepth;
    maxDepth = options.targetDepth;
    hashRelMin = minDepth - options.callerDepth;
    hashRelMax = hashRelMin;
  } else {
    minDepth = options.callerDepth + relMin;
    maxDepth = relMax === null ? null : options.callerDepth + relMax;
    hashRelMin = relMin;
    hashRelMax = relMax;
    if (options.targetDepth !== null && !options.subSessionIsAll) {
      if (options.targetDepth < options.callerDepth + 1) {
        throw new RuntimeRequestError("invalid_options", "subscription target must be a descendant");
      }
      if (options.action === "subscribe" && maxDepth !== null && maxDepth < options.targetDepth) {
        throw new RuntimeRequestError(
          "invalid_options",
          `target session depth (${options.targetDepth}) exceeds rule max_depth (${maxDepth})`,
        );
      }
    }
  }

  // 2. Identity filters
  const cleanStrList = (val: unknown, field: string): string[] => {
    if (val === undefined || val === null) return [];
    if (!Array.isArray(val)) {
      throw new RuntimeRequestError("invalid_options", `subscribe.${field} must be a list of strings`);
    }
    const set = new Set<string>();
    for (const item of val) {
      if (typeof item !== "string" || !item.trim()) {
        throw new RuntimeRequestError(
          "invalid_options",
          `subscribe.${field} entries must be non-empty strings`,
        );
      }
      const s = item.trim();
      if (s.includes("*")) {
        throw new RuntimeRequestError("invalid_options", `wildcard '*' is forbidden in subscribe.${field}`);
      }
      if (s.length > MAX_IDENTITY_FILTER_LEN) {
        throw new RuntimeRequestError(
          "invalid_options",
          `subscribe.${field} entry exceeds max length ${MAX_IDENTITY_FILTER_LEN}`,
        );
      }
      set.add(s);
      if (set.size > MAX_IDENTITY_FILTER_ITEMS) {
        throw new RuntimeRequestError(
          "invalid_options",
          `subscribe.${field} allows at most ${MAX_IDENTITY_FILTER_ITEMS} entries`,
        );
      }
    }
    return sortedUnique(set);
  };

  const definitions = cleanStrList(rawMap.definitions, "definitions");
  const names = cleanStrList(rawMap.names, "names");

  // 3. Events & passive_events
  const evSet = new Set<SubscriptionEventType>();
  if (rawMap.events === undefined || rawMap.events === null) {
    for (const e of DEFAULT_SUBSCRIPTION_EVENTS) evSet.add(e);
  } else {
    if (!Array.isArray(rawMap.events) || rawMap.events.length === 0) {
      throw new RuntimeRequestError("invalid_options", "subscribe.events must be a non-empty list");
    }
    for (const item of rawMap.events) {
      if (typeof item !== "string" || !VALID_EVENTS_SET.has(item.trim())) {
        throw new RuntimeRequestError("invalid_options", `invalid subscribe event '${String(item)}'`);
      }
      evSet.add(item.trim() as SubscriptionEventType);
    }
  }

  const passiveSet = new Set<SubscriptionEventType>();
  if (rawMap.passive_events !== undefined && rawMap.passive_events !== null) {
    if (!Array.isArray(rawMap.passive_events)) {
      throw new RuntimeRequestError("invalid_options", "subscribe.passive_events must be a list");
    }
    for (const item of rawMap.passive_events) {
      if (typeof item !== "string" || !VALID_EVENTS_SET.has(item.trim())) {
        throw new RuntimeRequestError("invalid_options", `invalid passive_events entry '${String(item)}'`);
      }
      const evName = item.trim() as SubscriptionEventType;
      passiveSet.add(evName);
      evSet.add(evName);
    }
  }

  const events = sortedUnique(evSet) as SubscriptionEventType[];
  const passiveEvents = sortedUnique(passiveSet) as SubscriptionEventType[];

  // 4. Tools
  const wantTools = events.some((e) => TOOL_EVENTS_SET.has(e));
  let tools: string[] = [];
  if (wantTools) {
    if (!Array.isArray(rawMap.tools) || rawMap.tools.length === 0) {
      throw new RuntimeRequestError(
        "invalid_options",
        "subscribe.tools must be a non-empty exact whitelist (no '*') when subscribing to tool_completed/tool_failed",
      );
    }
    const tset = new Set<string>();
    for (const item of rawMap.tools) {
      if (typeof item !== "string" || !item.trim()) {
        throw new RuntimeRequestError("invalid_options", "subscribe.tools entries must be non-empty strings");
      }
      const tname = item.trim();
      if (tname.includes("*")) {
        throw new RuntimeRequestError("invalid_options", "wildcard '*' is forbidden in subscribe.tools");
      }
      tset.add(tname);
    }
    if (tset.size > MAX_TOOLS_WHITELIST) {
      throw new RuntimeRequestError(
        "invalid_options",
        `subscribe.tools allows at most ${MAX_TOOLS_WHITELIST} tool names`,
      );
    }
    tools = sortedUnique(tset);
  } else if (rawMap.tools !== undefined && rawMap.tools !== null) {
    if (!Array.isArray(rawMap.tools)) {
      throw new RuntimeRequestError("invalid_options", "subscribe.tools must be a list of strings");
    }
    if (rawMap.tools.length > 0) {
      throw new RuntimeRequestError(
        "invalid_options",
        "subscribe.tools is only allowed when subscribing to tool_completed or tool_failed",
      );
    }
  }

  // 5. Wake mode, coalesce_seconds, delivery
  let wakeMode: SubscriptionWakeMode;
  let coalesceSeconds: number;
  const rawWake = rawMap.wake_mode;
  const rawCs = rawMap.coalesce_seconds;

  const parseCs = (fallback: number): number => {
    const val = rawCs === undefined || rawCs === null ? fallback : rawCs;
    if (!Number.isSafeInteger(val) || (val as number) < 0 || (val as number) > MAX_COALESCE_SECONDS) {
      throw new RuntimeRequestError(
        "invalid_options",
        `subscribe.coalesce_seconds must be an integer in 0..${MAX_COALESCE_SECONDS}`,
      );
    }
    return val as number;
  };

  if (rawWake === undefined || rawWake === null) {
    coalesceSeconds = parseCs(options.defaultCoalesceSeconds);
    wakeMode = coalesceSeconds === 0 ? "immediate" : "coalesced";
  } else {
    if (typeof rawWake !== "string") {
      throw new RuntimeRequestError("invalid_options", "subscribe.wake_mode must be a string");
    }
    const w = rawWake.trim().toLowerCase();
    if (!VALID_WAKE_MODES_SET.has(w)) {
      throw new RuntimeRequestError(
        "invalid_options",
        `subscribe.wake_mode must be one of ${VALID_WAKE_MODES.join(", ")}`,
      );
    }
    wakeMode = w as SubscriptionWakeMode;
    coalesceSeconds = parseCs(
      wakeMode === "immediate" || wakeMode === "passive" ? 0 : options.defaultCoalesceSeconds,
    );
    if (wakeMode === "coalesced" && coalesceSeconds === 0) {
      wakeMode = "immediate";
    }
  }

  let delivery: SubscriptionDelivery = "follow_up";
  if (rawMap.delivery !== undefined && rawMap.delivery !== null) {
    if (
      typeof rawMap.delivery !== "string" ||
      !VALID_DELIVERIES_SET.has(rawMap.delivery.trim().toLowerCase())
    ) {
      throw new RuntimeRequestError(
        "invalid_options",
        `subscribe.delivery must be one of ${VALID_DELIVERIES.join(", ")}`,
      );
    }
    delivery = rawMap.delivery.trim().toLowerCase() as SubscriptionDelivery;
  }
  if (wakeMode === "passive" && delivery === "steer") {
    throw new RuntimeRequestError("invalid_options", "delivery='steer' conflicts with wake_mode='passive'");
  }

  // 6. TTL
  let expiresAtMs: number | null = null;
  if (rawMap.ttl_seconds !== undefined && rawMap.ttl_seconds !== null) {
    if (
      !isPlainInteger(rawMap.ttl_seconds) ||
      rawMap.ttl_seconds < 1 ||
      rawMap.ttl_seconds > MAX_TTL_SECONDS
    ) {
      throw new RuntimeRequestError(
        "invalid_options",
        `ttl_seconds must be an integer in 1..${MAX_TTL_SECONDS}`,
      );
    }
    expiresAtMs = options.effNowMs + rawMap.ttl_seconds * 1000;
  }

  // 7. include_future
  let includeFuture: boolean;
  if (rawMap.include_future === undefined || rawMap.include_future === null) {
    includeFuture = !isL0;
  } else if (typeof rawMap.include_future === "boolean") {
    includeFuture = rawMap.include_future;
  } else {
    throw new RuntimeRequestError("invalid_options", "subscribe.include_future must be a boolean");
  }

  if (isL0 && includeFuture) {
    throw new RuntimeRequestError(
      "invalid_options",
      "L0 / depth=0 single-node watch cannot use future:on / include_future=true",
    );
  }
  if (options.action === "create" && !includeFuture) {
    throw new RuntimeRequestError(
      "invalid_options",
      "future:off / include_future=false is only valid on action='subscribe' " +
        "(use 'L1' on create to watch only the direct child)",
    );
  }

  const subId = computeSubId(options.callerSid, hashRelMin, hashRelMax, definitions, names, events, tools);
  return {
    sub_id: subId,
    subscriber_session_id: options.callerSid,
    subscriber_is_root: options.callerIsRoot,
    origin_depth: options.callerDepth,
    min_depth: minDepth,
    max_depth: maxDepth,
    definitions,
    names,
    events,
    tools,
    wake_mode: wakeMode,
    passive_events: passiveEvents,
    coalesce_seconds: coalesceSeconds,
    delivery,
    expires_at_ms: expiresAtMs,
    include_future: includeFuture,
  };
}

export function parseSubscribeInput(
  raw: unknown,
  options: {
    callerSid: string;
    callerIsRoot: boolean;
    callerDepth: number;
    targetDepth: number | null;
    action?: "create" | "subscribe" | "unsubscribe";
    subSessionIsAll?: boolean;
    defaultCoalesceSeconds?: number;
    nowMs?: number;
  },
): EventSubscriptionRecord[] {
  const action = options.action ?? "create";
  const allowEmpty = action === "create";
  const subSessionIsAll = options.subSessionIsAll ?? false;
  const defaultCoalesceSeconds = options.defaultCoalesceSeconds ?? DEFAULT_COALESCE_SECONDS;
  const effNowMs = options.nowMs ?? Date.now();

  if (raw === null || raw === undefined) {
    if (allowEmpty) return [];
    throw new RuntimeRequestError("invalid_options", "subscribe spec is required");
  }

  const clauses: Array<{ map: Record<string, unknown>; fromDsl: boolean }> = [];
  const collectItem = (item: unknown) => {
    if (typeof item === "string") {
      const trimmed = item.trim();
      if (!trimmed || trimmed.toLowerCase() === "none") return;
      const parts = trimmed
        .split(/[;\n]+/)
        .map((p) => p.trim())
        .filter(Boolean);
      for (const part of parts) {
        if (part.toLowerCase() === "none") {
          throw new RuntimeRequestError(
            "invalid_options",
            "'none' cannot be combined with other subscription rules",
          );
        }
        clauses.push({ map: dslClauseToRuleMap(part), fromDsl: true });
      }
    } else if (item && typeof item === "object" && !Array.isArray(item)) {
      clauses.push({ map: item as Record<string, unknown>, fromDsl: false });
    } else {
      throw new RuntimeRequestError(
        "invalid_options",
        "subscribe must be a DSL string, rule object, or array of rules",
      );
    }
  };

  if (typeof raw === "string") {
    const trimmed = raw.trim();
    if (!trimmed || trimmed.toLowerCase() === "none") {
      if (allowEmpty) return [];
      throw new RuntimeRequestError("invalid_options", "subscribe='none' is only valid on create");
    }
    collectItem(trimmed);
  } else if (Array.isArray(raw)) {
    if (raw.length === 0) {
      if (allowEmpty) return [];
      throw new RuntimeRequestError("invalid_options", "subscribe=[] is only valid on create");
    }
    for (const elem of raw) {
      if (typeof elem === "string" && (!elem.trim() || elem.trim().toLowerCase() === "none")) {
        throw new RuntimeRequestError(
          "invalid_options",
          "'none' or empty string is invalid inside a subscribe array",
        );
      }
      collectItem(elem);
    }
  } else if (typeof raw === "object") {
    collectItem(raw);
  } else {
    throw new RuntimeRequestError(
      "invalid_options",
      "subscribe must be a DSL string, rule object, or array of rules",
    );
  }

  if (clauses.length === 0) {
    if (allowEmpty) return [];
    throw new RuntimeRequestError("invalid_options", "empty subscription rule");
  }
  if (clauses.length > MAX_SUBSCRIPTIONS_PER_SUBSCRIBER) {
    throw new RuntimeRequestError(
      "limit_exceeded",
      `event_subscriptions limit exceeded (${clauses.length}/${MAX_SUBSCRIPTIONS_PER_SUBSCRIBER} per subscriber)`,
    );
  }

  const out: EventSubscriptionRecord[] = [];
  const seenIds = new Set<string>();
  for (const { map, fromDsl } of clauses) {
    const rec = compileRuleMap(map, {
      callerSid: options.callerSid,
      callerIsRoot: options.callerIsRoot,
      callerDepth: options.callerDepth,
      targetDepth: options.targetDepth,
      action,
      subSessionIsAll,
      defaultCoalesceSeconds,
      effNowMs,
      fromDsl,
    });
    if (seenIds.has(rec.sub_id)) {
      throw new RuntimeRequestError(
        "invalid_options",
        `duplicate subscription selector (conflicting rules for same sub_id ${rec.sub_id})`,
      );
    }
    seenIds.add(rec.sub_id);
    out.push(rec);
  }

  if (out.length > MAX_SUBSCRIPTIONS_PER_SUBSCRIBER) {
    throw new RuntimeRequestError(
      "limit_exceeded",
      `event_subscriptions limit exceeded (${out.length}/${MAX_SUBSCRIPTIONS_PER_SUBSCRIBER} per subscriber)`,
    );
  }
  return out;
}

/**
 * Tolerant parser for persisted `descriptor.config.event_subscriptions` (Design 290 P1-3).
 * Accepts V2 entries and legacy V1 entries (defaulting missing new fields, ignoring legacy `scope`,
 * preserving persisted `sub_id`). Never throws.
 */
export function parsePersistedSubscriptions(raw: unknown): EventSubscriptionRecord[] {
  if (!Array.isArray(raw)) return [];
  const out: EventSubscriptionRecord[] = [];
  const seen = new Set<string>();

  for (const item of raw) {
    if (!item || typeof item !== "object" || Array.isArray(item)) continue;
    const obj = item as Record<string, unknown>;
    const subSid = typeof obj.subscriber_session_id === "string" ? obj.subscriber_session_id.trim() : "";
    if (!subSid) continue;
    if (!Array.isArray(obj.events)) continue;
    let events = sortedUnique(
      obj.events
        .filter((e): e is string => typeof e === "string" && VALID_EVENTS_SET.has(e.trim()))
        .map((e) => e.trim()),
    ) as SubscriptionEventType[];
    if (events.length === 0) continue;

    const rawTools = Array.isArray(obj.tools) ? obj.tools : [];
    const tools = sortedUnique(
      rawTools
        .filter((t): t is string => typeof t === "string" && t.trim().length > 0 && !t.includes("*"))
        .map((t) => t.trim()),
    );
    if (events.some((e) => TOOL_EVENTS_SET.has(e)) && tools.length === 0) {
      events = events.filter((e) => !TOOL_EVENTS_SET.has(e));
      if (events.length === 0) continue;
    }

    const definitions = Array.isArray(obj.definitions)
      ? sortedUnique(
          obj.definitions
            .filter((d): d is string => typeof d === "string" && d.trim().length > 0 && !d.includes("*"))
            .map((d) => d.trim()),
        )
      : [];
    const names = Array.isArray(obj.names)
      ? sortedUnique(
          obj.names
            .filter((n): n is string => typeof n === "string" && n.trim().length > 0 && !n.includes("*"))
            .map((n) => n.trim()),
        )
      : [];

    const originDepth = obj.origin_depth;
    const minDepth = obj.min_depth;
    const maxDepth = obj.max_depth;
    if (!isPlainInteger(originDepth) || originDepth < 0 || !isPlainInteger(minDepth) || minDepth < 1) {
      continue;
    }
    if (maxDepth !== null && maxDepth !== undefined && (!isPlainInteger(maxDepth) || maxDepth < minDepth)) {
      continue;
    }

    const wakeStr = String(obj.wake_mode ?? "coalesced")
      .trim()
      .toLowerCase();
    const wakeMode: SubscriptionWakeMode = VALID_WAKE_MODES_SET.has(wakeStr)
      ? (wakeStr as SubscriptionWakeMode)
      : "coalesced";

    const delStr = String(obj.delivery ?? "follow_up")
      .trim()
      .toLowerCase();
    let delivery: SubscriptionDelivery = VALID_DELIVERIES_SET.has(delStr)
      ? (delStr as SubscriptionDelivery)
      : "follow_up";
    if (wakeMode === "passive" && delivery === "steer") {
      delivery = "follow_up";
    }

    const rawCs = obj.coalesce_seconds;
    const coalesceSeconds =
      isPlainInteger(rawCs) && rawCs >= 0 && rawCs <= MAX_COALESCE_SECONDS ? rawCs : DEFAULT_COALESCE_SECONDS;

    const evSet = new Set<string>(events);
    const passiveEvents = Array.isArray(obj.passive_events)
      ? (sortedUnique(
          obj.passive_events
            .filter((p): p is string => typeof p === "string" && evSet.has(p.trim()))
            .map((p) => p.trim()),
        ) as SubscriptionEventType[])
      : [];

    const rawExp = obj.expires_at_ms;
    const expiresAtMs = isPlainInteger(rawExp) && rawExp >= 0 ? rawExp : null;
    // Design 290 P1-9 / Spec §3.2: V1 tolerant reader ignores legacy `scope` and defaults include_future to true.
    const includeFuture = typeof obj.include_future === "boolean" ? obj.include_future : true;

    const relMin = Math.max(1, minDepth - originDepth);
    const relMax = maxDepth == null ? null : Math.max(relMin, maxDepth - originDepth);
    const subId =
      typeof obj.sub_id === "string" && obj.sub_id.trim()
        ? obj.sub_id.trim()
        : computeSubId(subSid, relMin, relMax, definitions, names, events, tools);

    const key = `${subSid}\0${subId}`;
    if (seen.has(key)) continue;
    seen.add(key);

    out.push({
      sub_id: subId,
      subscriber_session_id: subSid,
      subscriber_is_root:
        typeof obj.subscriber_is_root === "boolean" ? obj.subscriber_is_root : originDepth === 0,
      origin_depth: originDepth,
      min_depth: minDepth,
      max_depth: maxDepth == null ? null : maxDepth,
      definitions,
      names,
      events,
      tools,
      wake_mode: wakeMode,
      passive_events: passiveEvents,
      coalesce_seconds: coalesceSeconds,
      delivery,
      expires_at_ms: expiresAtMs,
      include_future: includeFuture,
    });
  }
  return out;
}

export function checkSubscriptionQuotas(records: readonly EventSubscriptionRecord[]): void {
  const bySub = new Map<string, number>();
  for (const rec of records) {
    const cnt = (bySub.get(rec.subscriber_session_id) ?? 0) + 1;
    if (cnt > MAX_SUBSCRIPTIONS_PER_SUBSCRIBER) {
      throw new RuntimeRequestError(
        "limit_exceeded",
        `subscriber ${rec.subscriber_session_id} exceeded max ${MAX_SUBSCRIPTIONS_PER_SUBSCRIBER} event subscriptions per session`,
      );
    }
    bySub.set(rec.subscriber_session_id, cnt);
  }
  if (records.length > MAX_TOTAL_SUBSCRIPTIONS_PER_SESSION) {
    throw new RuntimeRequestError(
      "limit_exceeded",
      `session exceeded max total ${MAX_TOTAL_SUBSCRIPTIONS_PER_SESSION} event subscriptions`,
    );
  }
}

export function enforceSubscriptionQuotasSilently(
  records: readonly EventSubscriptionRecord[],
): EventSubscriptionRecord[] {
  const out: EventSubscriptionRecord[] = [];
  const bySub = new Map<string, number>();
  for (const rec of records) {
    const cnt = (bySub.get(rec.subscriber_session_id) ?? 0) + 1;
    if (cnt > MAX_SUBSCRIPTIONS_PER_SUBSCRIBER) continue;
    if (out.length >= MAX_TOTAL_SUBSCRIPTIONS_PER_SESSION) break;
    bySub.set(rec.subscriber_session_id, cnt);
    out.push(rec);
  }
  return out;
}

export function mergeInheritedSubscriptions(
  parentRaw: unknown,
  newRaw: unknown,
  options: {
    childDepth: number;
    nowMs?: number;
    defaultRaw?: unknown;
    raiseOnLimit?: boolean;
  },
): EventSubscriptionRecord[] {
  const effNow = options.nowMs ?? Date.now();
  const raiseOnLimit = options.raiseOnLimit ?? true;
  const merged = new Map<string, EventSubscriptionRecord>();

  const isActive = (rec: EventSubscriptionRecord): boolean => {
    if (rec.expires_at_ms !== null && effNow >= rec.expires_at_ms) return false;
    if (rec.max_depth !== null && options.childDepth > rec.max_depth) return false;
    return true;
  };

  // 1. Lowest priority: platform default_subscribe
  for (const rec of parsePersistedSubscriptions(options.defaultRaw)) {
    if (isActive(rec)) {
      merged.set(`${rec.subscriber_session_id}\0${rec.sub_id}`, rec);
    }
  }
  // 2. Middle priority: inherited parent rules (requires include_future === true)
  for (const rec of parsePersistedSubscriptions(parentRaw)) {
    if (!rec.include_future) continue;
    if (isActive(rec)) {
      merged.set(`${rec.subscriber_session_id}\0${rec.sub_id}`, rec);
    }
  }
  // 3. Highest priority: explicit args.subscribe on this call
  for (const rec of parsePersistedSubscriptions(newRaw)) {
    if (isActive(rec)) {
      merged.set(`${rec.subscriber_session_id}\0${rec.sub_id}`, rec);
    }
  }

  let records = [...merged.values()];
  if (raiseOnLimit) {
    checkSubscriptionQuotas(records);
  } else {
    records.sort((a, b) =>
      a.origin_depth !== b.origin_depth
        ? a.origin_depth - b.origin_depth
        : a.subscriber_session_id !== b.subscriber_session_id
          ? codePointCompare(a.subscriber_session_id, b.subscriber_session_id)
          : codePointCompare(a.sub_id, b.sub_id),
    );
    const kept: EventSubscriptionRecord[] = [];
    const bySub = new Map<string, number>();
    for (const r of records) {
      if (kept.length >= MAX_TOTAL_SUBSCRIPTIONS_PER_SESSION) break;
      const c = bySub.get(r.subscriber_session_id) ?? 0;
      if (c >= MAX_SUBSCRIPTIONS_PER_SUBSCRIBER) continue;
      bySub.set(r.subscriber_session_id, c + 1);
      kept.push(r);
    }
    records = kept;
  }
  return records;
}

export function shiftSubscriptionsForDepthChange(
  rawSubs: unknown,
  options: {
    allowedSubscribers: ReadonlySet<string>;
    movedSubscribers: ReadonlySet<string>;
    depthDelta: number;
    newNodeDepth: number;
    newRootSid?: string | null;
  },
): { subs: EventSubscriptionRecord[]; changed: boolean } {
  if (!Array.isArray(rawSubs)) return { subs: [], changed: false };
  const parsed = parsePersistedSubscriptions(rawSubs);
  const out: EventSubscriptionRecord[] = [];
  for (const rec of parsed) {
    if (!options.allowedSubscribers.has(rec.subscriber_session_id)) continue;
    if (options.movedSubscribers.has(rec.subscriber_session_id)) {
      // D290-P1-9: drop out-of-bounds shifted rules rather than clamping (preserves sub.v2 relative depth / sub_id invariant).
      const newOrigin = rec.origin_depth + options.depthDelta;
      const newMin = rec.min_depth + options.depthDelta;
      const newMax = rec.max_depth === null ? null : rec.max_depth + options.depthDelta;
      if (
        newOrigin < 0 ||
        newMin < 1 ||
        (newMax !== null && (newMax < newMin || newMax < options.newNodeDepth))
      ) {
        continue;
      }
      const isRoot = newOrigin === 0;
      out.push({
        ...rec,
        subscriber_is_root: isRoot,
        origin_depth: newOrigin,
        min_depth: newMin,
        max_depth: newMax,
      });
    } else {
      // Unmoved shared ancestor: prune ONLY on upper bound (preserve relay nodes < min_depth).
      if (rec.max_depth !== null && options.newNodeDepth > rec.max_depth) continue;
      out.push(rec);
    }
  }
  const changed = canonicalJson(out) !== canonicalJson(rawSubs);
  return { subs: out, changed };
}

export function summarizeActiveSubscriptions(
  raw: unknown,
  options: { nowMs?: number } = {},
): ActiveSubscriptionSummary[] {
  const effNow = options.nowMs ?? Date.now();
  const out: ActiveSubscriptionSummary[] = [];
  for (const rec of parsePersistedSubscriptions(raw)) {
    if (rec.expires_at_ms !== null && effNow >= rec.expires_at_ms) continue;
    const relMin = Math.max(1, rec.min_depth - rec.origin_depth);
    let depthLabel: string;
    if (rec.max_depth === null) {
      depthLabel = `L${relMin}+`;
    } else if (rec.max_depth === rec.min_depth) {
      depthLabel = `L${relMin}`;
    } else {
      const relMax = Math.max(relMin, rec.max_depth - rec.origin_depth);
      depthLabel = `L${relMin}..${relMax}`;
    }
    const wakeLabel =
      rec.delivery === "steer"
        ? "steer"
        : rec.wake_mode === "immediate" || rec.wake_mode === "passive"
          ? rec.wake_mode
          : `${rec.coalesce_seconds}s`;
    const entry: ActiveSubscriptionSummary = {
      sub_id: rec.sub_id,
      subscriber_session_id: rec.subscriber_session_id,
      depth: depthLabel,
      events: [...rec.events],
      wake: wakeLabel,
      include_future: rec.include_future,
      expires_at: rec.expires_at_ms !== null ? utcIso(rec.expires_at_ms) : null,
    };
    if (rec.definitions.length > 0) entry.definitions = [...rec.definitions];
    if (rec.names.length > 0) entry.names = [...rec.names];
    if (rec.tools.length > 0) entry.tools = [...rec.tools];
    if (rec.passive_events.length > 0) entry.passive_events = [...rec.passive_events];
    out.push(entry);
  }
  return out;
}

export function matchesSubscriptionIdentity(
  rec: EventSubscriptionRecord,
  options: {
    sourceDefinition?: string | null;
    sourceDefinitionAliases?: readonly string[] | null;
    sourceName?: string | null;
  },
): boolean {
  if (rec.definitions.length > 0) {
    const candidates = new Set<string>();
    if (typeof options.sourceDefinition === "string" && options.sourceDefinition.trim()) {
      candidates.add(options.sourceDefinition.trim());
    }
    if (options.sourceDefinitionAliases) {
      for (const a of options.sourceDefinitionAliases) {
        if (typeof a === "string" && a.trim()) candidates.add(a.trim());
      }
    }
    if (!rec.definitions.some((d) => candidates.has(d))) return false;
  }
  if (rec.names.length > 0) {
    const sname =
      typeof options.sourceName === "string" && options.sourceName.trim() ? options.sourceName.trim() : null;
    if (sname === null || !rec.names.includes(sname)) return false;
  }
  return true;
}

export function hasMatchingToolSubscriptions(
  raw: unknown,
  currentDepth: number,
  options: {
    currentSid?: string | null;
    sourceDefinition?: string | null;
    sourceDefinitionAliases?: readonly string[] | null;
    sourceName?: string | null;
    nowMs?: number;
  } = {},
): boolean {
  const effNow = options.nowMs ?? Date.now();
  const hasIdentityFilter =
    options.sourceDefinition !== undefined ||
    options.sourceDefinitionAliases !== undefined ||
    options.sourceName !== undefined;
  for (const rec of parsePersistedSubscriptions(raw)) {
    if (options.currentSid != null && rec.subscriber_session_id === options.currentSid) continue;
    if (rec.expires_at_ms !== null && effNow >= rec.expires_at_ms) continue;
    if (rec.min_depth <= currentDepth && (rec.max_depth === null || currentDepth <= rec.max_depth)) {
      if (
        hasIdentityFilter &&
        !matchesSubscriptionIdentity(rec, {
          sourceDefinition: options.sourceDefinition,
          sourceDefinitionAliases: options.sourceDefinitionAliases,
          sourceName: options.sourceName,
        })
      ) {
        continue;
      }
      if (rec.events.some((e) => TOOL_EVENTS_SET.has(e)) && rec.tools.length > 0) {
        return true;
      }
    }
  }
  return false;
}

export function aggregateMatchingRules(
  rawSubscriptions: unknown,
  options: {
    sourceDepth: number;
    sourceParentSid: string | null;
    eventType: SubscriptionEventType;
    sourceSid?: string | null;
    sourceDefinition?: string | null;
    sourceDefinitionAliases?: readonly string[] | null;
    sourceName?: string | null;
    toolName?: string | null;
    messagedTargets?: ReadonlySet<string> | null;
    nowMs?: number;
  },
): Map<string, AggregatedDelivery> {
  if (!VALID_EVENTS_SET.has(options.eventType)) return new Map();
  const effNow = options.nowMs ?? Date.now();

  const bySub = new Map<
    string,
    { rec: EventSubscriptionRecord; effMode: SubscriptionWakeMode; effDelay: number }[]
  >();

  for (const rec of parsePersistedSubscriptions(rawSubscriptions)) {
    if (options.sourceSid != null && rec.subscriber_session_id === options.sourceSid) continue;
    if (rec.expires_at_ms !== null && effNow >= rec.expires_at_ms) continue;
    if (options.sourceDepth < rec.min_depth) continue;
    if (rec.max_depth !== null && options.sourceDepth > rec.max_depth) continue;
    if (
      !matchesSubscriptionIdentity(rec, {
        sourceDefinition: options.sourceDefinition,
        sourceDefinitionAliases: options.sourceDefinitionAliases,
        sourceName: options.sourceName,
      })
    ) {
      continue;
    }
    if (!rec.events.includes(options.eventType)) continue;
    if (TOOL_EVENTS_SET.has(options.eventType)) {
      if (!options.toolName || !rec.tools.includes(options.toolName)) continue;
    }
    // Direct-child deduplication invariant: direct parent already gets agent_result on terminal/spawned.
    if (
      options.sourceParentSid !== null &&
      options.sourceParentSid === rec.subscriber_session_id &&
      DIRECT_DEDUP_EVENTS.has(options.eventType)
    ) {
      continue;
    }
    if (options.eventType === "waiting" && options.messagedTargets?.has(rec.subscriber_session_id)) {
      continue;
    }

    let effMode: SubscriptionWakeMode;
    let effDelay: number;
    if (rec.wake_mode === "passive" || rec.passive_events.includes(options.eventType)) {
      effMode = "passive";
      effDelay = 0;
    } else if (
      rec.wake_mode === "immediate" ||
      rec.delivery === "steer" ||
      options.eventType === "failed" ||
      rec.coalesce_seconds === 0
    ) {
      effMode = "immediate";
      effDelay = 0;
    } else {
      effMode = "coalesced";
      effDelay = rec.coalesce_seconds;
    }

    const list = bySub.get(rec.subscriber_session_id) ?? [];
    list.push({ rec, effMode, effDelay });
    bySub.set(rec.subscriber_session_id, list);
  }

  const out = new Map<string, AggregatedDelivery>();
  for (const [subSid, hits] of bySub.entries()) {
    let bestDelivery: SubscriptionDelivery = "follow_up";
    let bestMode: SubscriptionWakeMode = "passive";
    let isRoot = false;
    let originDepth = hits[0]!.rec.origin_depth;
    const subIdSet = new Set<string>();

    for (const h of hits) {
      if (h.effMode !== "passive" && DELIVERY_RANK[h.rec.delivery] > DELIVERY_RANK[bestDelivery]) {
        bestDelivery = h.rec.delivery;
      }
      if (WAKE_MODE_RANK[h.effMode] > WAKE_MODE_RANK[bestMode]) {
        bestMode = h.effMode;
      }
      if (h.rec.subscriber_is_root) isRoot = true;
      originDepth = Math.min(originDepth, h.rec.origin_depth);
      subIdSet.add(h.rec.sub_id);
    }
    if (bestDelivery === "steer" && bestMode !== "passive") {
      bestMode = "immediate";
    }
    const coalesceSeconds =
      bestMode === "coalesced"
        ? Math.min(...hits.filter((h) => h.effMode === "coalesced").map((h) => h.effDelay))
        : 0;

    out.set(subSid, {
      subscriberSessionId: subSid,
      subscriberIsRoot: isRoot,
      wakeMode: bestMode,
      delivery: bestDelivery,
      coalesceSeconds,
      subIds: sortedUnique(subIdSet),
      originDepth,
    });
  }
  return out;
}

export function formatSubtreeEventEnvelope(params: {
  eventType: SubscriptionEventType;
  sourceSessionId: string;
  sourceDepth: number;
  relDepth: number;
  sourceParentSessionId?: string | null;
  sourceName?: string | null;
  sourceDefinition?: string | null;
  sendIndex?: number | null;
  rounds?: number | null;
  summary?: string | null;
  errorCode?: string | null;
  error?: string | null;
  cancelReason?: string | null;
  waitingReason?: string | null;
  taskPreview?: string | null;
  toolName?: string | null;
  toolCallId?: string | null;
  outputPreview?: string | null;
  timestampMs?: number;
}): string {
  const lines = [
    "[SYSTEM · SUBTREE_EVENT · 子孙任务事件推送]",
    `- event: ${params.eventType}`,
    `- source_session_id: ${params.sourceSessionId}`,
  ];
  if (params.sourceName) lines.push(`- source_name: ${singleLine(params.sourceName, 80)}`);
  if (params.sourceDefinition) lines.push(`- source_definition: ${singleLine(params.sourceDefinition, 80)}`);
  if (params.sourceParentSessionId) lines.push(`- parent_session_id: ${params.sourceParentSessionId}`);
  lines.push(`- agent_depth: ${params.sourceDepth} (rel_depth=+${Math.max(1, params.relDepth)})`);
  const normSi = normalizeSendIndex(params.sendIndex);
  if (normSi !== null) lines.push(`- send_index: ${normSi}`);
  if (typeof params.rounds === "number" && Number.isInteger(params.rounds) && params.rounds >= 0) {
    lines.push(`- rounds: ${params.rounds}`);
  }
  lines.push(`- timestamp_utc: ${utcIso(params.timestampMs)}`);
  if (params.toolName) lines.push(`- tool_name: ${singleLine(params.toolName, 80)}`);
  if (params.toolCallId) lines.push(`- tool_call_id: ${singleLine(params.toolCallId, 120)}`);
  if (params.waitingReason) lines.push(`- waiting_reason: ${singleLine(params.waitingReason, 80)}`);
  if (params.errorCode) lines.push(`- error_code: ${singleLine(params.errorCode, 80)}`);
  if (params.cancelReason) lines.push(`- cancel_reason: ${singleLine(params.cancelReason, 160)}`);
  if (params.taskPreview) lines.push(`- task_preview: ${singleLine(params.taskPreview, 160)}`);
  if (params.summary) lines.push(`- summary: ${singleLine(params.summary, 300)}`);
  if (params.error) lines.push(`- error: ${singleLine(params.error, 300)}`);
  if (params.outputPreview) {
    const label = params.eventType === "tool_failed" ? "error" : "output_preview";
    lines.push(`- ${label}: ${singleLine(params.outputPreview, 200)}`);
  }
  return lines.join("\n");
}

export { subtreeEventMessageId };
