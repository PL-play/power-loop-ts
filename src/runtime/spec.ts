import { PowerLoopError, RuntimeRequestError } from "../canonical/errors.js";
import { AgentEventType } from "../core/events.js";
import { type AgentLoopConfig, AgentPipeline } from "../core/pipeline.js";
import { StructuredOutputSpec } from "../core/structured.js";
import { ToolRegistry } from "../core/tools.js";
import type { LLMService } from "../llm/types.js";

export const SUBAGENT_EVENT_SOURCE = "subagent";

export type SubagentLifecycleValue = "ephemeral" | "linked" | "independent";
const VALID_LIFECYCLES = new Set<string>(["ephemeral", "linked", "independent"]);

export class AgentSpecError extends PowerLoopError {}

export function composeSystemPrompt(systemPrompt: string, prefix?: string | null): string {
  const body = String(systemPrompt ?? "").trim();
  const pre = String(prefix ?? "").trim();
  if (!pre) return body;
  if (!body) return pre;
  if (body === pre || body.startsWith(`${pre}\n`)) return body;
  return `${pre}\n\n${body}`;
}

export interface AgentSpecInit {
  name: string;
  system_prompt: string;
  tools?: string[] | null;
  max_rounds?: number;
  max_tokens?: number | null;
  temperature?: number;
  model?: string | null;
  reason?: boolean | null;
  output_schema?: Record<string, unknown> | null;
  lifecycle?: SubagentLifecycleValue;
  metadata?: Record<string, unknown>;
  independent_tools?: boolean;
  skills?: string[] | null;
  note?: string | null;
  system_prompt_prefix?: string | null;
  auto_close?: boolean;
  subscriptions?: Record<string, unknown>[] | null;
}

const ALLOWED_SPEC_FIELDS = new Set<string>([
  "name",
  "system_prompt",
  "tools",
  "max_rounds",
  "max_tokens",
  "temperature",
  "model",
  "reason",
  "output_schema",
  "lifecycle",
  "metadata",
  "independent_tools",
  "skills",
  "note",
  "system_prompt_prefix",
  "auto_close",
  "subscriptions",
]);

export class AgentSpec {
  readonly name: string;
  readonly system_prompt: string;
  readonly tools: readonly string[] | null;
  readonly max_rounds: number;
  readonly max_tokens: number | null;
  readonly temperature: number;
  readonly model: string | null;
  readonly reason: boolean | null;
  readonly output_schema: Record<string, unknown> | null;
  readonly lifecycle: SubagentLifecycleValue;
  readonly metadata: Readonly<Record<string, unknown>>;
  readonly independent_tools: boolean;
  readonly skills: readonly string[] | null;
  readonly note: string | null;
  readonly system_prompt_prefix: string | null;
  readonly auto_close: boolean;
  readonly subscriptions: readonly Record<string, unknown>[] | null;

  constructor(init: AgentSpecInit) {
    if (!init.name || typeof init.name !== "string") {
      throw new AgentSpecError("AgentSpec.name must be a non-empty string");
    }
    if (!init.system_prompt || typeof init.system_prompt !== "string") {
      throw new AgentSpecError("AgentSpec.system_prompt must be a non-empty string");
    }
    if (init.tools !== undefined && init.tools !== null) {
      if (!Array.isArray(init.tools) || !init.tools.every((x) => typeof x === "string")) {
        throw new AgentSpecError("AgentSpec.tools must be a list of strings or null");
      }
    }
    const maxRounds = init.max_rounds ?? 8;
    if (!Number.isInteger(maxRounds) || maxRounds < 1) {
      throw new AgentSpecError("AgentSpec.max_rounds must be >= 1");
    }
    const lifecycle = init.lifecycle ?? "ephemeral";
    if (!VALID_LIFECYCLES.has(lifecycle)) {
      throw new AgentSpecError(`unknown lifecycle: ${String(lifecycle)}`);
    }
    if (init.reason !== undefined && init.reason !== null && typeof init.reason !== "boolean") {
      throw new AgentSpecError("AgentSpec.reason must be a boolean or null");
    }
    if (init.output_schema !== undefined && init.output_schema !== null) {
      if (typeof init.output_schema !== "object" || Array.isArray(init.output_schema)) {
        throw new AgentSpecError("AgentSpec.output_schema must be an object or null");
      }
      if ("strict" in init.output_schema && typeof init.output_schema.strict !== "boolean") {
        throw new AgentSpecError("AgentSpec.output_schema.strict must be a boolean");
      }
    }
    const independentTools = init.independent_tools ?? false;
    if (typeof independentTools !== "boolean") {
      throw new AgentSpecError("AgentSpec.independent_tools must be a boolean");
    }
    if (init.skills !== undefined && init.skills !== null) {
      if (!Array.isArray(init.skills) || !init.skills.every((x) => typeof x === "string")) {
        throw new AgentSpecError("AgentSpec.skills must be a list of strings or null");
      }
    }
    if (init.note !== undefined && init.note !== null && typeof init.note !== "string") {
      throw new AgentSpecError("AgentSpec.note must be a string or null");
    }
    if (
      init.system_prompt_prefix !== undefined &&
      init.system_prompt_prefix !== null &&
      typeof init.system_prompt_prefix !== "string"
    ) {
      throw new AgentSpecError("AgentSpec.system_prompt_prefix must be a string or null");
    }
    const autoClose = init.auto_close ?? false;
    if (typeof autoClose !== "boolean") {
      throw new AgentSpecError("AgentSpec.auto_close must be a boolean");
    }
    if (init.subscriptions !== undefined && init.subscriptions !== null) {
      if (
        !Array.isArray(init.subscriptions) ||
        !init.subscriptions.every((x) => x !== null && typeof x === "object" && !Array.isArray(x))
      ) {
        throw new AgentSpecError("AgentSpec.subscriptions must be a list of objects or null");
      }
    }

    this.name = init.name;
    this.system_prompt = init.system_prompt;
    this.tools = init.tools ? [...init.tools] : null;
    this.max_rounds = maxRounds;
    this.max_tokens = init.max_tokens ?? null;
    this.temperature = init.temperature ?? 0.0;
    this.model = init.model ?? null;
    this.reason = init.reason ?? null;
    this.output_schema = init.output_schema ? { ...init.output_schema } : null;
    this.lifecycle = lifecycle;
    this.metadata = Object.freeze({ ...(init.metadata ?? {}) });
    this.independent_tools = independentTools;
    this.skills = init.skills ? [...init.skills] : null;
    this.note = init.note ?? null;
    this.system_prompt_prefix = init.system_prompt_prefix ?? null;
    this.auto_close = autoClose;
    this.subscriptions = init.subscriptions ? init.subscriptions.map((s) => ({ ...s })) : null;
    Object.freeze(this);
  }

  static fromDict(data: Record<string, unknown>): AgentSpec {
    const unknown = Object.keys(data)
      .filter((k) => !ALLOWED_SPEC_FIELDS.has(k) && k !== "thinking")
      .sort();
    if (unknown.length > 0) {
      throw new AgentSpecError(`unknown AgentSpec field(s): ${JSON.stringify(unknown)}`);
    }
    const payload: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(data)) {
      if (ALLOWED_SPEC_FIELDS.has(k)) {
        payload[k] = v;
      }
    }
    if ("thinking" in data) {
      const thinkingVal = data.thinking;
      if (thinkingVal !== null && thinkingVal !== undefined && typeof thinkingVal !== "boolean") {
        throw new AgentSpecError("AgentSpec.thinking must be a boolean or null");
      }
      if ("reason" in data && data.reason !== null && data.reason !== undefined) {
        if (typeof data.reason !== "boolean") {
          throw new AgentSpecError("AgentSpec.reason must be a boolean or null");
        }
        if (thinkingVal !== null && thinkingVal !== undefined && thinkingVal !== data.reason) {
          throw new AgentSpecError("AgentSpec.thinking and AgentSpec.reason conflict");
        }
      } else if (thinkingVal !== null && thinkingVal !== undefined) {
        payload.reason = thinkingVal;
      }
    }
    return new AgentSpec(payload as unknown as AgentSpecInit);
  }

  static fromJson(payload: string | Record<string, unknown>): AgentSpec {
    let data: unknown;
    if (typeof payload === "string") {
      try {
        data = JSON.parse(payload);
      } catch (err) {
        throw new AgentSpecError(
          `AgentSpec JSON parse error: ${err instanceof Error ? err.message : String(err)}`,
        );
      }
    } else {
      data = { ...payload };
    }
    if (data === null || typeof data !== "object" || Array.isArray(data)) {
      throw new AgentSpecError("AgentSpec payload must decode to an object");
    }
    return AgentSpec.fromDict(data as Record<string, unknown>);
  }
}

const SCHEMA_NAME_RE = /[^A-Za-z0-9_-]/g;

export function normalizeOutputSchema(
  value: unknown,
  options: { defaultName?: string; defaultStrict?: boolean } = {},
): { name: string; schema: Record<string, unknown>; strict: boolean } {
  const defaultName = options.defaultName ?? "Output";
  const defaultStrict = options.defaultStrict ?? true;

  let parsed = value;
  if (typeof parsed === "string") {
    try {
      parsed = JSON.parse(parsed);
    } catch (err) {
      throw new AgentSpecError(
        `output_schema is not valid JSON: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  }
  if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new AgentSpecError("output_schema must be a JSON Schema object");
  }
  const obj = parsed as Record<string, unknown>;
  if (Object.keys(obj).length === 0) {
    throw new AgentSpecError("output_schema must be a non-empty JSON Schema object");
  }

  let rawName: unknown = null;
  let schema: Record<string, unknown>;
  let strict: unknown;
  if (obj.schema !== null && typeof obj.schema === "object" && !Array.isArray(obj.schema)) {
    rawName = obj.name;
    schema = obj.schema as Record<string, unknown>;
    strict = "strict" in obj ? obj.strict : defaultStrict;
  } else {
    schema = obj;
    strict = defaultStrict;
  }

  if (schema.type !== "object") {
    throw new AgentSpecError('output_schema root must be {"type": "object", ...}');
  }
  if (typeof strict !== "boolean") {
    throw new AgentSpecError("output_schema.strict must be a boolean");
  }
  const name =
    String(rawName || defaultName)
      .replace(SCHEMA_NAME_RE, "_")
      .slice(0, 64) || defaultName;
  return { name, schema, strict };
}

export function outputResponseFormat(outputSchema: Record<string, unknown>): Record<string, unknown> {
  const spec = new StructuredOutputSpec({
    name: String(outputSchema.name || "Output"),
    schema:
      outputSchema.schema && typeof outputSchema.schema === "object" && !Array.isArray(outputSchema.schema)
        ? (outputSchema.schema as Record<string, unknown>)
        : outputSchema,
    strict: outputSchema.strict === undefined ? true : Boolean(outputSchema.strict),
  });
  return spec.toOpenAIResponseFormat();
}

export function filteredRegistry(
  parentRegistry: ToolRegistry | null | undefined,
  whitelist: readonly string[] | null | undefined,
): ToolRegistry | null {
  if (!parentRegistry) return null;
  if (whitelist === null || whitelist === undefined) return parentRegistry;
  const sub = new ToolRegistry();
  for (const name of whitelist) {
    const existing = parentRegistry.get(name);
    if (existing) {
      sub.register(existing.definition, existing.handler, { overwrite: true });
    }
  }
  return sub;
}

export interface RunAgentSpecParent {
  readonly llm: LLMService;
  readonly config?: AgentLoopConfig;
  readonly toolRegistry?: ToolRegistry | null;
  readonly eventBus?: {
    publish(event: {
      type: (typeof AgentEventType)[keyof typeof AgentEventType];
      data: Record<string, unknown>;
      sessionId: string | null;
      roundIndex: number | null;
      timestampMs: number;
      source?: string | null;
    }): void;
  };
}

export async function runAgentSpec(
  rawSpec: AgentSpec | string | Record<string, unknown>,
  userInput: string,
  options: {
    parentLoop: RunAgentSpecParent;
    executionRole?: string;
    parentSessionId?: string | null;
    signal?: AbortSignal;
  },
): Promise<{
  status: string;
  finalText: string;
  rounds: number;
  usage: Record<string, unknown>;
  error: string | null;
}> {
  const role = options.executionRole ?? "subagent";
  if (role !== "subagent") {
    throw new RuntimeRequestError("feature_unavailable", "submit workflow nodes through RuntimeClient");
  }
  const spec = rawSpec instanceof AgentSpec ? rawSpec : AgentSpec.fromJson(rawSpec);
  const parentCfg = options.parentLoop.config;
  const childCfg: AgentLoopConfig = {
    systemPrompt: composeSystemPrompt(spec.system_prompt, spec.system_prompt_prefix),
    maxRounds: spec.max_rounds,
    maxTokens: spec.max_tokens ?? parentCfg?.maxTokens ?? 4000,
    temperature: spec.temperature,
    model: spec.model ?? parentCfg?.model ?? null,
    reason: spec.reason !== null ? spec.reason : (parentCfg?.reason ?? null),
    responseFormat: spec.output_schema ? outputResponseFormat(spec.output_schema) : null,
  };
  const childRegistry = filteredRegistry(options.parentLoop.toolRegistry, spec.tools);
  const bus = options.parentLoop.eventBus;
  const parentSid = options.parentSessionId ?? null;

  bus?.publish({
    type: AgentEventType.SUBAGENT_STARTED,
    data: { name: spec.name, maxRounds: spec.max_rounds },
    sessionId: parentSid,
    roundIndex: null,
    timestampMs: Date.now(),
    source: SUBAGENT_EVENT_SOURCE,
  });

  const pipeline = new AgentPipeline({
    llm: options.parentLoop.llm,
    config: childCfg,
    toolRegistry: childRegistry,
  });
  const res = await pipeline.run([{ role: "user", content: userInput }], {
    sessionId: parentSid ? `${parentSid}:sub:${spec.name}` : null,
    signal: options.signal,
  });

  bus?.publish({
    type: res.status === "completed" ? AgentEventType.SUBAGENT_COMPLETED : AgentEventType.SUBAGENT_FAILED,
    data: { name: spec.name, status: res.status, rounds: res.rounds, error: res.error },
    sessionId: parentSid,
    roundIndex: null,
    timestampMs: Date.now(),
    source: SUBAGENT_EVENT_SOURCE,
  });

  return {
    status: res.status,
    finalText: res.finalText,
    rounds: res.rounds,
    usage: res.usage as Record<string, unknown>,
    error: res.error,
  };
}
