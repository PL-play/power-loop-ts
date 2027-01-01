import type { RuntimeDescriptor } from "../canonical/descriptors.js";
import { RuntimeRequestError } from "../canonical/errors.js";
import type { ReasoningEffort } from "../llm/thinking_control.js";
import { AgentSpec, type SubagentLifecycleValue } from "./spec.js";

const FALLBACK_DEF_PROMPT =
  "You are a specialist sub-agent. Complete the delegated task and return your final answer.";

export interface DefinitionLookupContext {
  readonly definition: string;
  readonly loop?: unknown;
  readonly parentDescriptor?: RuntimeDescriptor | null;
  readonly parentSessionId?: string | null;
  readonly childAgentDepth?: number;
  readonly maxAgentDepth?: number;
}

export interface ResolvedAgentDefinitionInit {
  name?: string | null;
  systemPrompt?: string | null;
  systemPromptPrefix?: string | null;
  tools?: readonly string[] | null;
  independentTools?: boolean;
  skills?: readonly string[] | null;
  maxRounds?: number | null;
  maxTokens?: number | null;
  temperature?: number | null;
  model?: string | null;
  reason?: boolean | null;
  reasoningEffort?: ReasoningEffort | null;
  readOnly?: boolean;
  lifecycle?: SubagentLifecycleValue;
  aliases?: readonly string[];
  metadata?: Record<string, unknown>;
  descriptor?: RuntimeDescriptor | null;
}

export class ResolvedAgentDefinition {
  readonly name: string | null;
  readonly systemPrompt: string | null;
  readonly systemPromptPrefix: string | null;
  readonly tools: readonly string[] | null;
  readonly independentTools: boolean;
  readonly skills: readonly string[] | null;
  readonly maxRounds: number | null;
  readonly maxTokens: number | null;
  readonly temperature: number | null;
  readonly model: string | null;
  readonly reason: boolean | null;
  readonly reasoningEffort: ReasoningEffort | null;
  readonly readOnly: boolean;
  readonly lifecycle: SubagentLifecycleValue;
  readonly aliases: readonly string[];
  readonly metadata: Readonly<Record<string, unknown>>;
  readonly descriptor: RuntimeDescriptor | null;

  constructor(init: ResolvedAgentDefinitionInit = {}) {
    this.name = init.name ?? null;
    this.systemPrompt = init.systemPrompt ?? null;
    this.systemPromptPrefix = init.systemPromptPrefix ?? null;
    this.tools = init.tools ? [...init.tools] : null;
    this.independentTools = init.independentTools ?? true;
    this.skills = init.skills ? [...init.skills] : null;
    this.maxRounds = init.maxRounds ?? null;
    this.maxTokens = init.maxTokens ?? null;
    this.temperature = init.temperature ?? null;
    this.model = init.model ?? null;
    this.reason = init.reason ?? null;
    this.reasoningEffort = init.reasoningEffort ?? null;
    this.readOnly = Boolean(init.readOnly);
    this.lifecycle = init.lifecycle ?? "linked";
    this.aliases = Object.freeze(init.aliases ? [...init.aliases] : []);
    this.metadata = Object.freeze({ ...(init.metadata ?? {}) });
    this.descriptor = init.descriptor ?? null;
    Object.freeze(this);
  }
}

export interface SubagentRoleSummary {
  name: string;
  description?: string;
  readOnly?: boolean;
  model?: string | null;
  aliases?: readonly string[];
}

export type CatalogDefinitionLookup = (
  ctx: DefinitionLookupContext,
) =>
  | ResolvedAgentDefinition
  | null
  | undefined
  | Promise<ResolvedAgentDefinition | null | undefined>;

export interface DefinitionCatalog {
  resolve: CatalogDefinitionLookup;
  list?: (ctx: {
    parentDescriptor: RuntimeDescriptor;
    parentSessionId: string;
    allowedDefinitions?: ReadonlySet<string> | null;
  }) => readonly SubagentRoleSummary[] | Promise<readonly SubagentRoleSummary[]>;
  /**
   * Strict 3-state semantics:
   * - `null` / `undefined`: unrestricted (all definitions in catalog permitted)
   * - empty `Set` (`size === 0`): forbids all `--role` pre-defined roles
   * - non-empty `Set`: strict allowlist of permitted role names
   */
  allowedDefinitions?: ReadonlySet<string> | null;
}

export type DefinitionLookup = (
  ctx: DefinitionLookupContext,
) => ResolvedAgentDefinition | Promise<ResolvedAgentDefinition>;

export function resolveDefinitionLookup(
  source: {
    definitionLookup?: DefinitionLookup | null;
    runtime?: { definitionLookup?: DefinitionLookup | null } | null;
  } | null,
  explicit?: DefinitionLookup | null,
): DefinitionLookup | null {
  if (explicit) return explicit;
  if (source?.definitionLookup) return source.definitionLookup;
  if (source?.runtime?.definitionLookup) return source.runtime.definitionLookup;
  return null;
}

export async function invokeDefinitionLookup(
  lookup: DefinitionLookup | null | undefined,
  ctx: DefinitionLookupContext,
): Promise<ResolvedAgentDefinition> {
  if (!lookup) {
    throw new RuntimeRequestError(
      "feature_unavailable",
      `cannot resolve definition ${JSON.stringify(ctx.definition)}: definition_lookup is not configured`,
    );
  }
  const resolved = await lookup(ctx);
  if (!(resolved instanceof ResolvedAgentDefinition)) {
    throw new RuntimeRequestError(
      "definition_unavailable",
      `definition_lookup must return a ResolvedAgentDefinition (got ${typeof resolved})`,
    );
  }
  return resolved;
}

export function mergeResolvedDefinition(
  resolved: ResolvedAgentDefinition,
  options: {
    definitionName: string;
    name?: string | null;
    systemPrompt?: string | null;
    systemPromptPrefix?: string | null;
    tools?: readonly string[] | null;
    skills?: readonly string[] | null;
    maxRounds?: number | null;
    maxTokens?: number | null;
    temperature?: number | null;
    model?: string | null;
    thinking?: boolean | null;
    outputSchema?: Record<string, unknown> | null;
    autoClose?: boolean | null;
    note?: string | null;
    subscriptions?: readonly Record<string, unknown>[] | null;
    extraMetadata?: Record<string, unknown> | null;
  },
): AgentSpec {
  const effName =
    (options.name ?? "").trim() ||
    (resolved.name ?? "").trim() ||
    options.definitionName.trim() ||
    "delegate";

  const resPrefix = (resolved.systemPromptPrefix ?? "").trim() || null;
  const resSp = (resolved.systemPrompt ?? "").trim();
  const callerSp = (options.systemPrompt ?? "").trim();

  let prefix: string | null = null;
  let body: string;

  if (options.systemPromptPrefix !== undefined && options.systemPromptPrefix !== null) {
    if (typeof options.systemPromptPrefix !== "string") {
      throw new RuntimeRequestError("invalid_options", "system_prompt_prefix must be a string");
    }
    const overridePrefix = options.systemPromptPrefix.trim() || null;
    if (resPrefix !== null) {
      prefix =
        overridePrefix !== null && overridePrefix !== resPrefix
          ? `${resPrefix}\n\n${overridePrefix}`
          : resPrefix;
    } else {
      prefix = overridePrefix;
    }
    body = [resSp, callerSp].filter(Boolean).join("\n\n");
    if (!body && prefix !== null) {
      body = prefix;
      prefix = null;
    } else if (!body) {
      body = FALLBACK_DEF_PROMPT;
    }
  } else if (resPrefix !== null) {
    prefix = resPrefix;
    body = [resSp, callerSp].filter(Boolean).join("\n\n");
    if (!body) {
      body = prefix;
      prefix = null;
    }
  } else if (resSp && callerSp) {
    prefix = resSp;
    body = callerSp;
  } else {
    prefix = null;
    body = resSp || callerSp || FALLBACK_DEF_PROMPT;
  }

  let effTools: string[] | null;
  if (options.tools !== undefined && options.tools !== null) {
    if (!Array.isArray(options.tools) || !options.tools.every((t) => typeof t === "string")) {
      throw new RuntimeRequestError("invalid_options", "tools must be a list of strings");
    }
    const callerTools = options.tools.map((t) => t.trim()).filter(Boolean);
    if (resolved.tools !== null) {
      const allowedSet = new Set(resolved.tools);
      const extra = callerTools.filter((t) => !allowedSet.has(t)).sort();
      if (extra.length > 0) {
        throw new RuntimeRequestError(
          "forbidden",
          `caller tools exceed resolved definition tool grant: ${JSON.stringify(extra)}`,
        );
      }
    }
    effTools = callerTools;
  } else {
    effTools = resolved.tools !== null ? [...resolved.tools] : null;
  }

  let effSkills: string[] | null;
  if (options.skills !== undefined && options.skills !== null) {
    if (!Array.isArray(options.skills) || !options.skills.every((s) => typeof s === "string")) {
      throw new RuntimeRequestError("invalid_options", "skills must be a list of strings");
    }
    const callerSkills = options.skills.map((s) => s.trim()).filter(Boolean);
    if (resolved.skills !== null) {
      const allowedSkills = new Set(resolved.skills);
      const extraSk = callerSkills.filter((s) => !allowedSkills.has(s)).sort();
      if (extraSk.length > 0) {
        throw new RuntimeRequestError(
          "forbidden",
          `caller skills exceed resolved definition skill grant: ${JSON.stringify(extraSk)}`,
        );
      }
    }
    effSkills = callerSkills;
  } else {
    effSkills = resolved.skills !== null ? [...resolved.skills] : null;
  }

  if (options.thinking !== undefined && options.thinking !== null && typeof options.thinking !== "boolean") {
    throw new RuntimeRequestError("invalid_options", "thinking must be a boolean");
  }
  if (
    options.autoClose !== undefined &&
    options.autoClose !== null &&
    typeof options.autoClose !== "boolean"
  ) {
    throw new RuntimeRequestError("invalid_options", "auto_close must be a boolean");
  }

  const effMaxRounds =
    options.maxRounds !== undefined && options.maxRounds !== null
      ? Math.trunc(options.maxRounds)
      : resolved.maxRounds !== null
        ? Math.trunc(resolved.maxRounds)
        : 20;
  const effMaxTokens =
    options.maxTokens !== undefined && options.maxTokens !== null
      ? Math.trunc(options.maxTokens)
      : resolved.maxTokens !== null
        ? Math.trunc(resolved.maxTokens)
        : null;
  const effTemperature =
    options.temperature !== undefined && options.temperature !== null
      ? Number(options.temperature)
      : resolved.temperature !== null
        ? Number(resolved.temperature)
        : 0.0;
  const effModel =
    typeof options.model === "string" && options.model.trim()
      ? options.model.trim()
      : typeof resolved.model === "string" && resolved.model.trim()
        ? resolved.model.trim()
        : null;
  const effReason =
    options.thinking !== undefined && options.thinking !== null ? options.thinking : resolved.reason;

  return new AgentSpec({
    name: effName,
    system_prompt: body,
    system_prompt_prefix: prefix,
    tools: effTools,
    independent_tools: Boolean(resolved.independentTools && resolved.tools !== null),
    skills: effSkills,
    max_rounds: effMaxRounds,
    max_tokens: effMaxTokens,
    temperature: effTemperature,
    model: effModel,
    reason: effReason,
    output_schema: options.outputSchema ?? null,
    lifecycle: resolved.lifecycle || "linked",
    auto_close: options.autoClose ?? false,
    note: typeof options.note === "string" && options.note.trim() ? options.note.trim() : null,
    subscriptions: options.subscriptions ? options.subscriptions.map((s) => ({ ...s })) : null,
    metadata: {
      ...resolved.metadata,
      ...(options.extraMetadata ?? {}),
    },
  });
}
