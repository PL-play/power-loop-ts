import { PowerLoopError } from "../canonical/errors.js";
import type { LLMResponse } from "../llm/types.js";

export class StructuredOutputError extends PowerLoopError {
  readonly code = "structured.output_error";
  readonly reason: string;
  readonly rawText: string;
  readonly detail: string;

  constructor(options: { reason: string; rawText: string; detail?: string }) {
    const detail = options.detail ?? "";
    const msg = detail
      ? `structured output rejected (${options.reason}): ${detail}`
      : `structured output rejected (${options.reason})`;
    super(msg);
    this.name = "StructuredOutputError";
    this.reason = options.reason;
    this.rawText = options.rawText.slice(0, 1000);
    this.detail = detail;
  }
}

export interface StructuredOutputSpecInit {
  name: string;
  schema: Record<string, unknown>;
  strict?: boolean;
  description?: string | null;
  examples?: readonly Record<string, unknown>[];
}

export class StructuredOutputSpec {
  readonly name: string;
  readonly schema: Record<string, unknown>;
  readonly strict: boolean;
  readonly description: string | null;
  readonly examples: readonly Record<string, unknown>[];

  constructor(init: StructuredOutputSpecInit) {
    this.name = init.name;
    this.schema = init.schema;
    this.strict = init.strict ?? true;
    this.description = init.description ?? null;
    this.examples = init.examples ? [...init.examples] : [];
  }

  toOpenAIResponseFormat(): Record<string, unknown> {
    const js: Record<string, unknown> = {
      name: this.name,
      schema: this.schema,
    };
    if (this.strict) {
      js.strict = true;
    }
    let description = this.description ?? "";
    if (this.examples.length > 0) {
      const rendered = this.examples.map((ex) => JSON.stringify(ex)).join("\n");
      description = `${description}\n\nExamples:\n${rendered}`.trim();
    }
    if (description) {
      js.description = description;
    }
    return { type: "json_schema", json_schema: js };
  }
}

const FENCE_RE = /^\s*```(?:json|JSON)?\s*\n?|\n?```\s*$/gm;
const FENCED_BLOCK_RE = /```(?:json|JSON)?\s*\r?\n([\s\S]*?)```/g;

function stripMarkdownFences(text: string): string {
  return text.replace(FENCE_RE, "").trim();
}

function extractFencedBlocks(text: string): string[] {
  const blocks: string[] = [];
  for (const m of text.matchAll(FENCED_BLOCK_RE)) {
    const inner = m[1]?.trim();
    if (inner) blocks.push(inner);
  }
  return blocks;
}

/**
 * Find all balanced top-level `{...}` JSON object candidates in `text`.
 * Ignores quotes in prose preamble before `{` so an unbalanced `"` or placeholder `{var}`
 * in prose cannot hide a subsequent real JSON object.
 */
function extractJsonObjects(text: string): string[] {
  const results: string[] = [];
  let i = 0;
  const n = text.length;

  while (i < n) {
    if (text[i] !== "{") {
      i += 1;
      continue;
    }
    let depth = 1;
    let inStr = false;
    let esc = false;
    let j = i + 1;
    while (j < n && depth > 0) {
      const ch = text[j]!;
      if (inStr) {
        if (esc) {
          esc = false;
        } else if (ch === "\\") {
          esc = true;
        } else if (ch === '"') {
          inStr = false;
        }
      } else if (ch === '"') {
        inStr = true;
      } else if (ch === "{") {
        depth += 1;
      } else if (ch === "}") {
        depth -= 1;
      }
      j += 1;
    }
    if (depth === 0) {
      results.push(text.slice(i, j));
      i = j;
    } else {
      i += 1;
    }
  }
  return results;
}

/**
 * String-literal-aware trailing-comma repair: strips `,` before `}` or `]` ONLY outside `"..."` strings.
 */
function tryRepairJson(blob: string): string {
  let out = "";
  let inStr = false;
  let esc = false;
  const n = blob.length;
  for (let i = 0; i < n; i++) {
    const ch = blob[i]!;
    if (inStr) {
      out += ch;
      if (esc) {
        esc = false;
      } else if (ch === "\\") {
        esc = true;
      } else if (ch === '"') {
        inStr = false;
      }
      continue;
    }
    if (ch === '"') {
      inStr = true;
      out += ch;
      continue;
    }
    if (ch === ",") {
      let k = i + 1;
      while (k < n && /\s/.test(blob[k]!)) k += 1;
      if (k < n && (blob[k] === "}" || blob[k] === "]")) {
        continue;
      }
    }
    out += ch;
  }
  return out;
}

function matchesJsonType(value: unknown, expected: string): boolean {
  switch (expected) {
    case "string":
      return typeof value === "string";
    case "number":
      return typeof value === "number" && Number.isFinite(value);
    case "integer":
      return typeof value === "number" && Number.isInteger(value);
    case "boolean":
      return typeof value === "boolean";
    case "null":
      return value === null;
    case "array":
      return Array.isArray(value);
    case "object":
      return value !== null && typeof value === "object" && !Array.isArray(value);
    default:
      return true;
  }
}

function checkTopLevelSchema(
  obj: Record<string, unknown>,
  schema: Record<string, unknown>,
  rawText: string,
): void {
  const expectedType = schema.type;
  if (expectedType !== undefined && expectedType !== null && expectedType !== "object") {
    throw new StructuredOutputError({
      reason: "not_object",
      rawText,
      detail: `schema requires type=${JSON.stringify(expectedType)}`,
    });
  }
  const required = Array.isArray(schema.required) ? schema.required : [];
  for (const fieldName of required) {
    if (typeof fieldName === "string" && !Object.hasOwn(obj, fieldName)) {
      throw new StructuredOutputError({
        reason: `missing_required:${fieldName}`,
        rawText,
      });
    }
  }
  const properties =
    schema.properties && typeof schema.properties === "object" && !Array.isArray(schema.properties)
      ? (schema.properties as Record<string, unknown>)
      : null;
  if (properties) {
    for (const [key, propSchema] of Object.entries(properties)) {
      if (!Object.hasOwn(obj, key)) continue;
      if (!propSchema || typeof propSchema !== "object" || Array.isArray(propSchema)) continue;
      const pType = (propSchema as Record<string, unknown>).type;
      const val = obj[key];
      if (typeof pType === "string") {
        if (!matchesJsonType(val, pType)) {
          throw new StructuredOutputError({
            reason: `invalid_type:${key}`,
            rawText,
            detail: `expected ${pType}`,
          });
        }
      } else if (Array.isArray(pType)) {
        const types = pType.filter((t): t is string => typeof t === "string");
        if (types.length > 0 && !types.some((t) => matchesJsonType(val, t))) {
          throw new StructuredOutputError({
            reason: `invalid_type:${key}`,
            rawText,
            detail: `expected one of ${types.join("|")}`,
          });
        }
      }
    }
    if (schema.additionalProperties === false) {
      for (const key of Object.keys(obj)) {
        if (!Object.hasOwn(properties, key)) {
          throw new StructuredOutputError({
            reason: `unexpected_property:${key}`,
            rawText,
          });
        }
      }
    }
  }
}

export function parseStructured(
  output: LLMResponse | string,
  options: { schema?: Record<string, unknown> | null } = {},
): Record<string, unknown> {
  const text = typeof output === "string" ? output : output.rawText || output.contentText || "";
  const cleaned = stripMarkdownFences(text);

  // Build ordered candidate list: explicit fenced JSON blocks first, then full cleaned text,
  // then all balanced top-level `{...}` blocks (preferring later fenced/valid JSON over prose `{var}`).
  const candidates: string[] = [];
  const fenced = extractFencedBlocks(text);
  for (const blk of fenced) {
    candidates.push(blk);
    for (const objStr of extractJsonObjects(blk)) {
      if (objStr !== blk) candidates.push(objStr);
    }
  }
  if (cleaned) candidates.push(cleaned);
  const allObjects = extractJsonObjects(cleaned);
  for (const objStr of allObjects) {
    candidates.push(objStr);
  }

  let parsed: unknown;
  let succeeded = false;
  for (const candidate of candidates) {
    try {
      const val = JSON.parse(candidate);
      if (val !== null && typeof val === "object" && !Array.isArray(val)) {
        parsed = val;
        succeeded = true;
        break;
      }
      if (!succeeded && candidate === cleaned) {
        parsed = val;
        succeeded = true;
        break;
      }
    } catch {
      try {
        const repaired = tryRepairJson(candidate);
        const val = JSON.parse(repaired);
        if (val !== null && typeof val === "object" && !Array.isArray(val)) {
          parsed = val;
          succeeded = true;
          break;
        }
      } catch {
        // try next candidate
      }
    }
  }

  if (!succeeded) {
    const reason = allObjects.length === 0 && fenced.length === 0 ? "no_json" : "invalid_json";
    throw new StructuredOutputError({ reason, rawText: text });
  }

  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new StructuredOutputError({
      reason: "not_object",
      rawText: text,
      detail: `got ${Array.isArray(parsed) ? "array" : typeof parsed}`,
    });
  }

  const obj = { ...(parsed as Record<string, unknown>) };
  if (options.schema) {
    checkTopLevelSchema(obj, options.schema, text);
  }
  return obj;
}
