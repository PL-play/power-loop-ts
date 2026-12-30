import { randomBytes } from "node:crypto";
import { type RuntimeDescriptor, validateRuntimeDescriptor } from "../canonical/descriptors.js";
import { RuntimeRequestError, SessionLeaseLost } from "../canonical/errors.js";
import {
  type CancelPropagation,
  createTargetRef,
  createTrustedActor,
  type MessageRef,
} from "../canonical/identifiers.js";
import { canonicalJson, compareCodePoints, sha256Canonical } from "../canonical/json.js";
import { getToolRuntimeContext, type ToolDefinition, type ToolHandler } from "../core/tools.js";
import { asInt, lockSessionRow, nowSql } from "../store/db.js";
import {
  type DefinitionLookup,
  invokeDefinitionLookup,
  mergeResolvedDefinition,
  resolveDefinitionLookup,
} from "./definition_lookup.js";
import {
  DEFAULT_COALESCE_SECONDS,
  type EventSubscriptionRecord,
  MAX_COALESCE_SECONDS,
  parseSubscribeInput,
  summarizeActiveSubscriptions,
} from "./event_subscriptions.js";
import type { Runtime } from "./runtime.js";

export interface SpawnAgentToolOptions {
  runtime: Runtime;
  definitionLookup?: DefinitionLookup | null;
  enableSubscriptions?: boolean;
  maxActiveChildren?: number | null;
  defaultCoalesceSeconds?: number;
  defaultSubscriptions?: unknown;
  defaultSystemPromptPrefix?: string | null;
  allowDefinitionRefOverride?: boolean;
  allowConfigOverride?: boolean;
  defaultDescriptorBuilder?: (
    parentDescriptor: RuntimeDescriptor,
    args: Record<string, unknown>,
  ) => RuntimeDescriptor;
}

export function createSpawnAgentTool(options: SpawnAgentToolOptions): {
  definition: ToolDefinition;
  handler: ToolHandler;
} {
  const { runtime } = options;
  const enableSubscriptions = options.enableSubscriptions !== false;
  const defaultCoalesceSeconds = options.defaultCoalesceSeconds ?? DEFAULT_COALESCE_SECONDS;
  if (
    typeof defaultCoalesceSeconds !== "number" ||
    !Number.isSafeInteger(defaultCoalesceSeconds) ||
    defaultCoalesceSeconds < 0 ||
    defaultCoalesceSeconds > MAX_COALESCE_SECONDS
  ) {
    throw new RuntimeRequestError(
      "invalid_options",
      `defaultCoalesceSeconds must be an integer in 0..${MAX_COALESCE_SECONDS}`,
    );
  }
  const configuredMaxActiveChildren = options.maxActiveChildren ?? null;
  if (
    configuredMaxActiveChildren !== null &&
    (typeof configuredMaxActiveChildren !== "number" ||
      !Number.isSafeInteger(configuredMaxActiveChildren) ||
      configuredMaxActiveChildren < 1)
  ) {
    throw new RuntimeRequestError("invalid_options", "maxActiveChildren must be a positive integer");
  }
  const configuredDefaultSubscriptions = options.defaultSubscriptions;
  const allowDefinitionRefOverride = options.allowDefinitionRefOverride === true;
  const allowConfigOverride = options.allowConfigOverride === true;
  const hostDefaultPrefix =
    typeof options.defaultSystemPromptPrefix === "string" && options.defaultSystemPromptPrefix.trim()
      ? options.defaultSystemPromptPrefix.trim()
      : null;

  const baseProperties: Record<string, unknown> = {
    task: { type: "string", description: "Prompt/task body for the child agent" },
    name: { type: "string", description: "Optional human-readable label for the child agent" },
    definition: {
      type: "string",
      description: "Optional specialist definition name resolved via definitionLookup",
    },
    ...(allowDefinitionRefOverride
      ? { definition_ref: { type: "string", description: "Optional versioned definition_ref override" } }
      : {}),
    system_prompt: { type: "string", description: "Optional system prompt for the child agent" },
    system_prompt_prefix: { type: "string", description: "Optional prefix prepended to system prompt" },
    max_rounds: { type: "integer", description: "Optional max rounds limit for the child agent" },
    thinking: { type: "boolean", description: "Optional thinking/reasoning toggle" },
    output_schema: { type: "object", description: "Optional JSON schema for structured child output" },
    tools: { type: "array", items: { type: "string" }, description: "Optional tool allowlist" },
    skills: { type: "array", items: { type: "string" }, description: "Optional skill allowlist" },
    auto_close: {
      type: "boolean",
      description:
        "Auto-close child leaf session on terminal completion (retains 1 automatic rewake quota if it ended with an unclosed child->parent message_agent)",
    },
    cancel_propagation: { type: "string", enum: ["linked", "independent"] },
    ...(enableSubscriptions
      ? {
          subscribe: {
            description:
              "Optional query DSL string (';' for multi), Rule object, mixed Rule[], or 'none'/[] to suppress default_subscribe",
          },
        }
      : {}),
  };

  const definition: ToolDefinition = {
    name: "spawn_agent",
    description: enableSubscriptions
      ? "Spawn/manage async child agents & descendant subtree. " +
        'subscribe DSL: "<L2|L2+|L2..3> [def:a,b] [name:x] [on:completed,tool_failed] ' +
        "[tools:bash] [passive:spawned] [wake:10s|0s|passive|steer] [ttl:10m|forever] " +
        "[future:on|off]\" (';' for multi), Rule/Rule[] JSON, or 'none'."
      : "Spawn a child agent session to handle a delegated subtask.",
    backgroundAllowed: false,
    allowedRoles: ["main", "subagent"],
    inputSchema: {
      type: "object",
      properties: baseProperties,
      required: ["task"],
    },
    requiredParams: ["task"],
  };

  const handler: ToolHandler = async (args) => {
    const toolCtx = getToolRuntimeContext({ required: true });
    const parentSid = toolCtx.sessionId!;
    const store = toolCtx.store!;
    const parentRow = await store.getSession(parentSid);
    if (!parentRow) throw new RuntimeRequestError("not_found", "parent session");

    const parentDesc = validateRuntimeDescriptor(
      JSON.parse(String(parentRow.descriptor_json)) as Record<string, unknown>,
    );
    const parentDepth = asInt(parentRow.depth);
    const parentCfg = parentDesc.config ?? {};
    const parentAgentDepth = typeof parentCfg.agent_depth === "number" ? parentCfg.agent_depth : parentDepth;
    const parentMaxDepth = typeof parentCfg.max_agent_depth === "number" ? parentCfg.max_agent_depth : 1;

    // Enforce execution role and pure-agent depth guard BEFORE invoking definitionLookup or createChild.
    if ("workflow_node" in parentCfg || parentAgentDepth + 1 > parentMaxDepth) {
      throw new RuntimeRequestError("forbidden", "execution_role_forbids_subagent");
    }

    const task = String(args.task ?? "");
    const RESERVED_CONFIG_KEYS = new Set([
      "workflow_node",
      "workflow",
      "background",
      "agent_depth",
      "max_agent_depth",
      "event_subscriptions",
      "tools",
      "skills",
      "skills_dir",
      "system_prompt",
      "system_prompt_prefix",
      "child_spec",
      "specialist_definition",
      "specialist_definition_aliases",
      "definition",
      "max_active_children",
      "auto_close",
      "model",
      "max_tokens",
      "max_tokens_per_run",
      "temperature",
      "response_format",
      "reason",
      "max_rounds",
      "output_schema",
      "name",
    ]);
    const rawExtraCfg =
      allowConfigOverride &&
      args.config &&
      typeof args.config === "object" &&
      !Array.isArray(args.config)
        ? (args.config as Record<string, unknown>)
        : {};
    const extraCfg: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(rawExtraCfg)) {
      if (!RESERVED_CONFIG_KEYS.has(k)) {
        extraCfg[k] = v;
      }
    }
    const requestedMaxDepth =
      typeof rawExtraCfg.max_agent_depth === "number" && Number.isInteger(rawExtraCfg.max_agent_depth)
        ? Math.min(rawExtraCfg.max_agent_depth, parentMaxDepth)
        : parentMaxDepth;

    const autoClose = args.auto_close === true;
    const cfgAllowedTools = Array.isArray(parentCfg.tools)
      ? new Set(parentCfg.tools.filter((t): t is string => typeof t === "string"))
      : null;
    const ctxAllowedTools = toolCtx.effectiveTools ?? null;
    let parentAllowedTools: Set<string> | null = null;
    if (cfgAllowedTools !== null && ctxAllowedTools !== null) {
      parentAllowedTools = new Set([...cfgAllowedTools].filter((t) => ctxAllowedTools.has(t)));
    } else if (cfgAllowedTools !== null) {
      parentAllowedTools = cfgAllowedTools;
    } else if (ctxAllowedTools !== null) {
      parentAllowedTools = new Set(ctxAllowedTools);
    }
    let rawParentSkills: unknown = parentCfg.skills;
    if (rawParentSkills == null && parentCfg.child_spec && typeof parentCfg.child_spec === "object") {
      rawParentSkills = (parentCfg.child_spec as Record<string, unknown>).skills;
    }
    const parentAllowedSkills = Array.isArray(rawParentSkills)
      ? new Set(
          rawParentSkills
            .filter((s): s is string => typeof s === "string" && s.trim().length > 0)
            .map((s) => s.trim()),
        )
      : null;

    const callerCleanPrefix =
      typeof args.system_prompt_prefix === "string" && args.system_prompt_prefix.trim()
        ? args.system_prompt_prefix.trim()
        : null;
    const effHostAndCallerPrefix =
      hostDefaultPrefix !== null
        ? callerCleanPrefix !== null && callerCleanPrefix !== hostDefaultPrefix
          ? `${hostDefaultPrefix}\n\n${callerCleanPrefix}`
          : hostDefaultPrefix
        : callerCleanPrefix;

    let childDesc: RuntimeDescriptor;
    let effectiveCancelProp: CancelPropagation =
      args.cancel_propagation === "independent" ? "independent" : "linked";
    let effectiveAutoClose = autoClose;

    const hasDefinitionArg =
      Object.hasOwn(args, "definition") && args.definition !== undefined && args.definition !== null;
    if (hasDefinitionArg) {
      if (typeof args.definition !== "string" || !args.definition.trim()) {
        throw new RuntimeRequestError("invalid_options", "definition must be a non-empty string");
      }
      const defName = args.definition.trim();
      const lookup = resolveDefinitionLookup({ runtime }, options.definitionLookup);
      const resolved = await invokeDefinitionLookup(lookup, {
        definition: defName,
        parentDescriptor: parentDesc,
        parentSessionId: parentSid,
        childAgentDepth: parentAgentDepth + 1,
        maxAgentDepth: parentMaxDepth,
      });
      if (resolved.descriptor && resolved.descriptor.kind !== "agent") {
        throw new RuntimeRequestError(
          "invalid_options",
          `definition descriptor must have kind 'agent' (got ${resolved.descriptor.kind})`,
        );
      }
      const merged = mergeResolvedDefinition(resolved, {
        definitionName: defName,
        name: typeof args.name === "string" ? args.name : null,
        systemPrompt: typeof args.system_prompt === "string" ? args.system_prompt : null,
        systemPromptPrefix:
          effHostAndCallerPrefix !== null
            ? effHostAndCallerPrefix
            : typeof args.system_prompt_prefix === "string"
              ? args.system_prompt_prefix
              : null,
        tools: Array.isArray(args.tools) ? (args.tools as string[]) : null,
        skills: Array.isArray(args.skills) ? (args.skills as string[]) : null,
        maxRounds: typeof args.max_rounds === "number" ? args.max_rounds : null,
        thinking: typeof args.thinking === "boolean" ? args.thinking : null,
        outputSchema:
          args.output_schema && typeof args.output_schema === "object" && !Array.isArray(args.output_schema)
            ? (args.output_schema as Record<string, unknown>)
            : null,
        autoClose: typeof args.auto_close === "boolean" ? args.auto_close : null,
      });
      let defTools = merged.tools ? [...merged.tools] : null;
      let defSkills = merged.skills ? [...merged.skills] : null;
      const toolsIndependent = Boolean(resolved.independentTools && resolved.tools !== null);
      const skillsIndependent = Boolean(resolved.independentTools && resolved.skills !== null);
      if (!toolsIndependent) {
        if (defTools !== null && parentAllowedTools !== null) {
          const extra = defTools.filter((t) => !parentAllowedTools.has(t)).sort();
          if (extra.length > 0) {
            throw new RuntimeRequestError(
              "forbidden",
              `definition tools exceed parent tool grant: ${JSON.stringify(extra)}`,
            );
          }
        } else if (defTools === null && parentAllowedTools !== null) {
          defTools = [...parentAllowedTools];
        }
      }
      if (!skillsIndependent) {
        if (defSkills !== null && parentAllowedSkills !== null) {
          const extraSk = defSkills.filter((s) => !parentAllowedSkills.has(s)).sort();
          if (extraSk.length > 0) {
            throw new RuntimeRequestError(
              "forbidden",
              `definition skills exceed parent skill grant: ${JSON.stringify(extraSk)}`,
            );
          }
        } else if (defSkills === null && parentAllowedSkills !== null) {
          defSkills = [...parentAllowedSkills];
        }
      }
      effectiveAutoClose = merged.auto_close;
      // Derive cancel propagation from resolved lifecycle (never let caller widen linked -> independent).
      effectiveCancelProp = merged.lifecycle === "independent" ? "independent" : "linked";
      const baseDesc = resolved.descriptor ?? parentDesc;
      const aliasSet = new Set<string>([defName]);
      if (resolved.name?.trim()) aliasSet.add(resolved.name.trim());
      for (const a of resolved.aliases) {
        if (typeof a === "string" && a.trim()) aliasSet.add(a.trim());
      }
      // Design 290 P0-3: ONLY merge aliases from resolved.descriptor (never leak parentDesc's aliases!).
      if (resolved.descriptor) {
        const resCfg = (resolved.descriptor.config ?? {}) as Record<string, unknown>;
        if (typeof resCfg.specialist_definition === "string" && resCfg.specialist_definition.trim()) {
          aliasSet.add(resCfg.specialist_definition.trim());
        }
        if (Array.isArray(resCfg.specialist_definition_aliases)) {
          for (const a of resCfg.specialist_definition_aliases) {
            if (typeof a === "string" && a.trim()) aliasSet.add(a.trim());
          }
        }
      }
      const nextConfig: Record<string, unknown> = {
        ...extraCfg,
        ...baseDesc.config,
        specialist_definition: defName,
        specialist_definition_aliases: [...aliasSet].sort(compareCodePoints),
        ...(typeof args.name === "string" && args.name.trim()
          ? { name: args.name.trim() }
          : merged.name
            ? { name: merged.name }
            : {}),
        system_prompt: merged.system_prompt,
        ...(merged.system_prompt_prefix ? { system_prompt_prefix: merged.system_prompt_prefix } : {}),
        ...(defTools ? { tools: defTools } : {}),
        ...(defSkills ? { skills: defSkills } : {}),
        max_rounds: merged.max_rounds,
        ...(merged.model ? { model: merged.model } : {}),
        ...(merged.reason !== null ? { reason: merged.reason } : {}),
        ...(merged.output_schema && typeof merged.output_schema === "object" && !Array.isArray(merged.output_schema)
          ? { output_schema: merged.output_schema }
          : {}),
        agent_depth: parentAgentDepth + 1,
        max_agent_depth: requestedMaxDepth,
      };
      if (!resolved.descriptor) {
        delete nextConfig.definition;
        delete nextConfig.child_spec;
      }
      if (effectiveAutoClose) {
        nextConfig.auto_close = true;
      } else {
        delete nextConfig.auto_close;
      }
      delete nextConfig.event_subscriptions;
      // Never allow untrusted args.definition_ref to override definition_ref unless explicitly opted in.
      const effDefRef = resolved.descriptor
        ? resolved.descriptor.definition_ref
        : allowDefinitionRefOverride && typeof args.definition_ref === "string" && args.definition_ref
          ? args.definition_ref
          : baseDesc.definition_ref;
      childDesc = validateRuntimeDescriptor({
        schema_version: 2,
        kind: "agent",
        definition_ref: effDefRef,
        model_profile_ref: baseDesc.model_profile_ref,
        tool_profile_ref: baseDesc.tool_profile_ref,
        hook_profile_ref: baseDesc.hook_profile_ref,
        resource_profile_ref: baseDesc.resource_profile_ref,
        config: nextConfig,
        host_context: baseDesc.host_context,
      });
    } else if (options.defaultDescriptorBuilder) {
      childDesc = options.defaultDescriptorBuilder(parentDesc, args);
    } else {
      const effPrefix = effHostAndCallerPrefix;
      const nextConfig: Record<string, unknown> = {
        ...extraCfg,
        ...(typeof args.name === "string" && args.name.trim() ? { name: args.name.trim() } : {}),
        ...(typeof args.system_prompt === "string" ? { system_prompt: args.system_prompt } : {}),
        ...(effPrefix !== null ? { system_prompt_prefix: effPrefix } : {}),
        ...(typeof args.max_rounds === "number" && Number.isInteger(args.max_rounds) && args.max_rounds > 0
          ? { max_rounds: args.max_rounds }
          : {}),
        ...(typeof args.thinking === "boolean" ? { reason: args.thinking } : {}),
        ...(args.output_schema && typeof args.output_schema === "object" && !Array.isArray(args.output_schema)
          ? { output_schema: args.output_schema }
          : {}),
        agent_depth: parentAgentDepth + 1,
        max_agent_depth: requestedMaxDepth,
      };
      // Validate and enforce caller tools/skills against parent ceiling (inheriting parent ceiling when omitted!).
      if (args.tools !== undefined && args.tools !== null) {
        if (!Array.isArray(args.tools) || !args.tools.every((t) => typeof t === "string")) {
          throw new RuntimeRequestError("invalid_options", "tools must be a list of strings");
        }
        const requestedTools = args.tools.map((t) => t.trim()).filter(Boolean);
        if (parentAllowedTools !== null) {
          const extra = requestedTools.filter((t) => !parentAllowedTools.has(t)).sort();
          if (extra.length > 0) {
            throw new RuntimeRequestError(
              "forbidden",
              `caller tools exceed parent tool grant: ${JSON.stringify(extra)}`,
            );
          }
        }
        nextConfig.tools = requestedTools;
      } else if (parentAllowedTools !== null) {
        nextConfig.tools = [...parentAllowedTools];
      }
      if (args.skills !== undefined && args.skills !== null) {
        if (!Array.isArray(args.skills) || !args.skills.every((s) => typeof s === "string")) {
          throw new RuntimeRequestError("invalid_options", "skills must be a list of strings");
        }
        const requestedSkills = args.skills.map((s) => s.trim()).filter(Boolean);
        if (parentAllowedSkills !== null) {
          const extraSk = requestedSkills.filter((s) => !parentAllowedSkills.has(s)).sort();
          if (extraSk.length > 0) {
            throw new RuntimeRequestError(
              "forbidden",
              `caller skills exceed parent skill grant: ${JSON.stringify(extraSk)}`,
            );
          }
        }
        nextConfig.skills = requestedSkills;
      } else if (parentAllowedSkills !== null) {
        nextConfig.skills = [...parentAllowedSkills];
      }
      if (effectiveAutoClose) {
        nextConfig.auto_close = true;
      } else {
        delete nextConfig.auto_close;
      }
      // Do NOT inherit parent's specialist identity, child_spec, or event_subscriptions into raw descriptor.
      delete nextConfig.child_spec;
      delete nextConfig.specialist_definition;
      delete nextConfig.specialist_definition_aliases;
      delete nextConfig.definition;
      delete nextConfig.event_subscriptions;

      childDesc = validateRuntimeDescriptor({
        schema_version: 2,
        kind: "agent",
        definition_ref:
          allowDefinitionRefOverride && typeof args.definition_ref === "string" && args.definition_ref
            ? args.definition_ref
            : parentDesc.definition_ref,
        model_profile_ref: parentDesc.model_profile_ref,
        tool_profile_ref: parentDesc.tool_profile_ref,
        hook_profile_ref: parentDesc.hook_profile_ref,
        resource_profile_ref: parentDesc.resource_profile_ref,
        config: nextConfig,
        host_context: parentDesc.host_context,
      });
    }

    // Host-configured defaults come strictly from SpawnAgentToolOptions (never untrusted LLM args).
    const hasExplicitSubscribe = args.subscribe !== undefined && args.subscribe !== null;
    const subRecords: EventSubscriptionRecord[] =
      enableSubscriptions && hasExplicitSubscribe
        ? parseSubscribeInput(args.subscribe, {
            callerSid: parentSid,
            callerIsRoot: parentRow.parent_session_id == null,
            callerDepth: parentAgentDepth,
            targetDepth: parentAgentDepth + 1,
            action: "create",
            subSessionIsAll: false,
            defaultCoalesceSeconds,
          })
        : [];
    // Design 290 P1-6 & Note 2: low-priority defaultSubscriptions only apply when args.subscribe is omitted.
    const defaultSubRecords: EventSubscriptionRecord[] =
      enableSubscriptions &&
      !hasExplicitSubscribe &&
      configuredDefaultSubscriptions !== undefined &&
      configuredDefaultSubscriptions !== null
        ? parseSubscribeInput(configuredDefaultSubscriptions, {
            callerSid: parentSid,
            callerIsRoot: parentRow.parent_session_id == null,
            callerDepth: parentAgentDepth,
            targetDepth: parentAgentDepth + 1,
            action: "create",
            subSessionIsAll: false,
            defaultCoalesceSeconds,
          })
        : [];

    const toolCallId = toolCtx.toolCallId ?? `tc_${randomBytes(4).toString("hex")}`;
    const callRef: MessageRef = {
      store_id: store.storeId,
      session_id: parentSid,
      id: toolCtx.assistantSeq ?? 1,
      seq: toolCtx.assistantSeq ?? 1,
      role: "assistant",
      tool_call_id: toolCallId,
      send_index: toolCtx.sendIndex ?? 1,
      round_index: 0,
    };
    const parentTarget = createTargetRef(store.storeId, parentSid);
    const parentActor = createTrustedActor(
      String(parentRow.tenant_id),
      String(parentRow.principal_id),
      parentSid,
      { call_ref: callRef, tool_call_id: toolCallId },
    );

    const created = await runtime.port.createChild(childDesc, {
      parent: parentTarget,
      actor: parentActor,
      callRef,
      toolCallId,
      body: task,
      cancelPropagation: effectiveCancelProp,
      extraSubscriptions: subRecords.length > 0 ? subRecords : undefined,
      defaultSubscriptions: defaultSubRecords.length > 0 ? defaultSubRecords : undefined,
      maxActiveChildren: configuredMaxActiveChildren,
      ownerEpoch: toolCtx.ownerEpoch ?? null,
    });

    if (created.newlyCreated) {
      const childCfg = (created.effectiveDescriptor.config ?? {}) as Record<string, unknown>;
      const sourceName =
        typeof childCfg.name === "string" && childCfg.name.trim() ? childCfg.name.trim() : null;
      // Design 290 P0-3: never fall back to definition_ref when no specialist_definition is set.
      const sourceDefinition =
        typeof childCfg.specialist_definition === "string" && childCfg.specialist_definition.trim()
          ? childCfg.specialist_definition.trim()
          : null;
      const sourceDefinitionAliases = Array.isArray(childCfg.specialist_definition_aliases)
        ? childCfg.specialist_definition_aliases
            .filter((a): a is string => typeof a === "string" && a.trim().length > 0)
            .map((a) => a.trim())
        : [];
      await runtime.worker.emitSubtreeEvent({
        tenantId: String(parentRow.tenant_id),
        principalId: String(parentRow.principal_id),
        sourceSid: created.target.session_id,
        sourceParentSid: parentSid,
        sourceDepth: created.depth,
        sourceName,
        sourceDefinition,
        sourceDefinitionAliases,
        subscriptions: created.effectiveDescriptor.config.event_subscriptions,
        eventType: "spawned",
        taskPreview: task,
      });
      await runtime.wakeTransport.publishWake(created.target.session_id, { reason: "spawn_agent" });
    }

    return {
      session_id: created.target.session_id,
      start_message_id: created.startRef.message_id,
      newly_created: created.newlyCreated,
      auto_close: effectiveAutoClose,
    };
  };

  return { definition, handler };
}

export function createMessageAgentTool(options: { runtime: Runtime; defaultCoalesceSeconds?: number }): {
  definition: ToolDefinition;
  handler: ToolHandler;
} {
  const { runtime } = options;
  const defaultCoalesceSeconds = options.defaultCoalesceSeconds ?? DEFAULT_COALESCE_SECONDS;
  const definition: ToolDefinition = {
    name: "message_agent",
    description:
      "Non-blocking communication, inspection, or query subscription management on parent/child/descendant agent sessions. Supports actions: send (follow_up | steer; never suspends your loop; auto_close=true children ending with an unclosed child->parent message retain 1 automatic rewake quota), inspect, subscribe, unsubscribe.",
    backgroundAllowed: false,
    allowedRoles: ["main", "subagent"],
    inputSchema: {
      type: "object",
      properties: {
        action: { type: "string", enum: ["send", "inspect", "subscribe", "unsubscribe"] },
        target_session_id: {
          type: "string",
          description:
            "Target session_id (or 'all' / omit for action='subscribe'|'unsubscribe'; 'parent' for child->parent send)",
        },
        target: {
          type: "string",
          description: "Backward-compatible alias for target_session_id.",
        },
        message: { type: "string" },
        delivery: { type: "string", enum: ["follow_up", "steer"] },
        subscribe: {
          description:
            "Query DSL string (';' for multi), Rule object, or mixed Rule[] (for action=subscribe or exact-rule action=unsubscribe)",
        },
        sub_id: {
          anyOf: [{ type: "string" }, { type: "array", items: { type: "string" } }],
          description: "Subscription id, array of sub_ids, or '*' (for action=unsubscribe)",
        },
        message_limit: { type: "number" },
      },
      required: [],
    },
    requiredParams: [],
  };

  const handler: ToolHandler = async (args) => {
    const toolCtx = getToolRuntimeContext({ required: true });
    const callerSid = toolCtx.sessionId!;
    const store = toolCtx.store!;
    const callerRow = await store.getSession(callerSid);
    if (!callerRow) throw new RuntimeRequestError("not_found", "caller session");

    const action = String(args.action ?? "send")
      .trim()
      .toLowerCase();
    const rawPrimaryTarget =
      args.target_session_id !== undefined && args.target_session_id !== null
        ? String(args.target_session_id).trim()
        : "";
    const rawAliasTarget =
      args.target !== undefined && args.target !== null ? String(args.target).trim() : "";
    if (rawPrimaryTarget && rawAliasTarget && rawPrimaryTarget !== rawAliasTarget) {
      throw new RuntimeRequestError("invalid_options", "target_session_id and target conflict");
    }
    const rawTargetSid = rawPrimaryTarget || rawAliasTarget;
    const isSubAction = action === "subscribe" || action === "unsubscribe";
    const isAllTarget = isSubAction && (!rawTargetSid || rawTargetSid.toLowerCase() === "all");

    if (!isAllTarget && !rawTargetSid) {
      throw new RuntimeRequestError("invalid_options", "target_session_id");
    }
    const callerParentSid = callerRow.parent_session_id == null ? null : String(callerRow.parent_session_id);
    const isParentAsk =
      action === "send" &&
      callerParentSid !== null &&
      (rawTargetSid === "parent" || rawTargetSid === callerParentSid);
    const targetSid = isAllTarget ? "" : rawTargetSid === "parent" ? (callerParentSid ?? "") : rawTargetSid;
    if (!isAllTarget && !targetSid) {
      throw new RuntimeRequestError("forbidden", "root session has no parent session");
    }
    const targetRef = isAllTarget ? null : createTargetRef(store.storeId, targetSid);
    const actor = createTrustedActor(String(callerRow.tenant_id), String(callerRow.principal_id), callerSid);

    if (action === "send") {
      if (!targetRef) {
        throw new RuntimeRequestError("invalid_options", "target_session_id");
      }
      if (String(callerRow.session_kind) !== "agent") {
        throw new RuntimeRequestError("forbidden", "execution_role_forbids_message_agent");
      }
      try {
        const cDesc = JSON.parse(String(callerRow.descriptor_json ?? "{}")) as {
          config?: Record<string, unknown>;
        };
        if (cDesc.config && "workflow_node" in cDesc.config) {
          throw new RuntimeRequestError("forbidden", "execution_role_forbids_message_agent");
        }
      } catch (err) {
        if (err instanceof RuntimeRequestError) throw err;
      }
      if (targetSid === callerSid) {
        throw new RuntimeRequestError("forbidden", "cannot send message to own session");
      }
      const msg = args.message;
      if (msg === undefined || msg === null || String(msg).trim() === "") {
        throw new RuntimeRequestError("invalid_options", "message is required for action=send");
      }
      const delivery = String(args.delivery ?? "follow_up")
        .trim()
        .toLowerCase();
      if (delivery !== "follow_up" && delivery !== "steer") {
        throw new RuntimeRequestError("invalid_options", "delivery must be 'follow_up' or 'steer'");
      }
      const priority = delivery === "steer" ? "urgent" : "normal";
      const messageId = `ma_${sha256Canonical([
        callerSid,
        toolCtx.assistantSeq ?? 0,
        toolCtx.toolCallId ?? "",
        targetSid,
      ]).slice(0, 24)}`;

      if (isParentAsk) {
        const parentRow = await store.getSession(targetSid);
        if (
          !parentRow ||
          String(parentRow.tenant_id) !== String(callerRow.tenant_id) ||
          String(parentRow.principal_id) !== String(callerRow.principal_id)
        ) {
          throw new RuntimeRequestError("forbidden", "parent session inaccessible");
        }
        const parentLc = String(parentRow.lifecycle);
        if (parentLc === "suspended") {
          throw new RuntimeRequestError("session_suspended", "parent session is suspended");
        }
        if (parentLc !== "open") {
          throw new RuntimeRequestError("session_closed", "parent session is not open");
        }
        if (String(parentRow.session_kind) !== "agent") {
          throw new RuntimeRequestError("forbidden", "cannot message non-agent parent session");
        }
        try {
          const pDesc = JSON.parse(String(parentRow.descriptor_json ?? "{}")) as {
            config?: Record<string, unknown>;
          };
          if (pDesc.config && "workflow_node" in pDesc.config) {
            throw new RuntimeRequestError("forbidden", "cannot message workflow_node parent session");
          }
        } catch (err) {
          if (err instanceof RuntimeRequestError) throw err;
        }
        const hostActor = createTrustedActor(
          String(callerRow.tenant_id),
          String(callerRow.principal_id),
          null,
        );
        const envelope = `[SYSTEM · AGENT_MESSAGE · from=${callerSid}]\n${String(msg)}`;
        const now = nowSql(store.db.dialect);

        // Design 291 Stage A: stamp last_outbound_msg_seq + last_outbound_msg_id BEFORE delivery
        // (eliminating fast-reply races; no has_async_waits / awaiting_reply_send_index).
        let stamped: { messageId: string; prevSeq: unknown; prevId: unknown } | null = null;
        await store.db.transaction(async (tx) => {
          const crow = await lockSessionRow(tx, store.t.sessions, callerSid);
          if (
            !crow ||
            String(crow.execution_state) !== "running" ||
            (toolCtx.ownerEpoch != null && asInt(crow.owner_epoch) !== Math.trunc(toolCtx.ownerEpoch))
          ) {
            throw new SessionLeaseLost(callerSid);
          }
          if (String(crow.lifecycle) !== "open") {
            throw new RuntimeRequestError("session_closed");
          }
          if (crow.result_route_json != null) {
            try {
              const route = JSON.parse(String(crow.result_route_json)) as Record<string, unknown>;
              const prevSeq = route.last_outbound_msg_seq;
              const prevId = route.last_outbound_msg_id;
              const effSeq = Math.max(toolCtx.assistantSeq ?? 0, asInt(crow.next_seq, 1) - 1, 1);
              const prevNum = typeof prevSeq === "number" && Number.isInteger(prevSeq) ? prevSeq : 0;
              route.last_outbound_msg_seq = Math.max(prevNum, effSeq);
              route.last_outbound_msg_id = messageId;
              await tx.execute(
                `UPDATE ${store.t.sessions} SET result_route_json=?,updated_at=${now} WHERE session_id=?`,
                [canonicalJson(route), callerSid],
              );
              stamped = { messageId, prevSeq, prevId };
            } catch {
              // ignore malformed route
            }
          }
        });

        let receipt: Awaited<ReturnType<typeof runtime.client.send>>;
        try {
          receipt = await runtime.client.send(targetRef, envelope, {
            messageId,
            actor: hostActor,
            kind: "system_notice",
            priority,
            wake: true,
          });
        } catch (err) {
          if (err instanceof RuntimeRequestError && stamped !== null) {
            const comp = stamped as { messageId: string; prevSeq: unknown; prevId: unknown };
            await store.db.transaction(async (tx) => {
              const crow = await lockSessionRow(tx, store.t.sessions, callerSid);
              if (
                !crow ||
                String(crow.execution_state) !== "running" ||
                (toolCtx.ownerEpoch != null && asInt(crow.owner_epoch) !== Math.trunc(toolCtx.ownerEpoch)) ||
                crow.result_route_json == null
              ) {
                return;
              }
              try {
                const route = JSON.parse(String(crow.result_route_json)) as Record<string, unknown>;
                if (route.last_outbound_msg_id !== comp.messageId) return;
                if (comp.prevSeq === undefined) {
                  delete route.last_outbound_msg_seq;
                  delete route.last_outbound_msg_id;
                } else {
                  route.last_outbound_msg_seq = comp.prevSeq;
                  if (comp.prevId === undefined) delete route.last_outbound_msg_id;
                  else route.last_outbound_msg_id = comp.prevId;
                }
                await tx.execute(
                  `UPDATE ${store.t.sessions} SET result_route_json=?,updated_at=${now} WHERE session_id=?`,
                  [canonicalJson(route), callerSid],
                );
              } catch {
                // ignore malformed route
              }
            });
          }
          throw err;
        }
        toolCtx.messagedTargets?.add(targetSid);
        return {
          target_session_id: targetSid,
          message_id: receipt.message_id,
          delivery,
          priority,
          state: receipt.state,
        };
      }

      // Parent -> direct child agent adjacency & session-kind authorization.
      const targetRow = await runtime.port.authorizeSession(targetRef!, actor);
      if (
        String(targetRow.parent_session_id ?? "") !== callerSid ||
        String(targetRow.session_kind) !== "agent"
      ) {
        throw new RuntimeRequestError(
          "forbidden",
          "message_agent target_session_id must be 'parent' or a direct agent child session",
        );
      }
      try {
        const tDesc = JSON.parse(String(targetRow.descriptor_json ?? "{}")) as {
          config?: Record<string, unknown>;
        };
        if (tDesc.config && "workflow_node" in tDesc.config) {
          throw new RuntimeRequestError(
            "forbidden",
            "message_agent target_session_id must be 'parent' or a direct agent child session",
          );
        }
      } catch (err) {
        if (err instanceof RuntimeRequestError) throw err;
      }

      const envelope = `[SYSTEM · AGENT_MESSAGE · from=${callerSid}]\n${String(msg)}`;
      let existingRoutesToCaller = false;
      if (typeof targetRow.result_route_json === "string" && targetRow.result_route_json) {
        try {
          const parsedRoute = JSON.parse(targetRow.result_route_json) as {
            target?: { session_id?: string };
          };
          existingRoutesToCaller = parsedRoute.target?.session_id === callerSid;
        } catch {
          existingRoutesToCaller = false;
        }
      }
      const replyRoute = existingRoutesToCaller
        ? undefined
        : {
            target: createTargetRef(store.storeId, callerSid),
            result_kind: "agent_result" as const,
          };

      const receipt = await runtime.client.send(targetRef!, envelope, {
        messageId,
        actor,
        priority,
        wake: true,
        ...(replyRoute ? { replyRoute } : {}),
      });
      // Non-root parent -> child: stamp has_async_waits on caller's result_route_json under epoch fencing.
      if (callerParentSid !== null) {
        const now = nowSql(store.db.dialect);
        await store.db.transaction(async (tx) => {
          const crow = await lockSessionRow(tx, store.t.sessions, callerSid);
          if (
            !crow ||
            String(crow.execution_state) !== "running" ||
            (toolCtx.ownerEpoch != null && asInt(crow.owner_epoch) !== Math.trunc(toolCtx.ownerEpoch))
          ) {
            throw new SessionLeaseLost(callerSid);
          }
          if (typeof crow.result_route_json === "string" && crow.result_route_json) {
            try {
              const route = JSON.parse(crow.result_route_json) as Record<string, unknown>;
              if (!route.has_async_waits) {
                route.has_async_waits = true;
                await tx.execute(
                  `UPDATE ${store.t.sessions} SET result_route_json=?,updated_at=${now} WHERE session_id=?`,
                  [canonicalJson(route), callerSid],
                );
              }
            } catch {
              // ignore malformed route
            }
          }
        });
      }
      toolCtx.messagedTargets?.add(targetSid);
      return {
        target_session_id: targetSid,
        message_id: receipt.message_id,
        delivery,
        priority,
        state: receipt.state,
      };
    }

    if (action === "inspect") {
      // Enforce full subtree authorization (must be self or descendant of callerSid).
      const targetRow = await runtime.port.authorizeSession(targetRef!, actor);
      const todo = await store.getRuntimeState(targetSid, "todo");
      const children = await store.listChildren(targetSid, { limit: 50 });
      const limit =
        typeof args.message_limit === "number" && args.message_limit > 0
          ? Math.min(50, Math.trunc(args.message_limit))
          : 10;
      const msgs = await store.listMessages(targetSid, { limit });
      let subscriptions: unknown[] = [];
      try {
        const parsed = JSON.parse(String(targetRow.descriptor_json ?? "{}")) as {
          config?: Record<string, unknown>;
        };
        subscriptions = summarizeActiveSubscriptions(parsed.config?.event_subscriptions);
      } catch {
        subscriptions = [];
      }
      const extractRewakeRemaining = (rawRoute: unknown): number | null => {
        if (typeof rawRoute !== "string" || !rawRoute) return null;
        try {
          const parsed = JSON.parse(rawRoute) as Record<string, unknown>;
          const rq = parsed.rewake_quota;
          return typeof rq === "number" && Number.isInteger(rq) && rq > 0 ? rq : null;
        } catch {
          return null;
        }
      };
      const targetRewake = extractRewakeRemaining(targetRow.result_route_json);
      return {
        session_id: targetSid,
        lifecycle: String(targetRow.lifecycle),
        execution_state: String(targetRow.execution_state),
        send_index: asInt(targetRow.send_index),
        depth: asInt(targetRow.depth),
        ...(targetRewake !== null ? { rewake_remaining: targetRewake } : {}),
        todo,
        ...(subscriptions.length > 0 ? { subscriptions } : {}),
        children: children.map((c) => {
          const childRewake = extractRewakeRemaining(c.result_route_json);
          return {
            session_id: String(c.session_id),
            lifecycle: String(c.lifecycle),
            execution_state: String(c.execution_state),
            send_index: asInt(c.send_index),
            ...(childRewake !== null ? { rewake_remaining: childRewake } : {}),
          };
        }),
        messages: msgs.items.map((m) => ({
          seq: m.seq,
          role: m.role,
          content: m.content,
          send_index: m.send_index,
        })),
      };
    }

    if (action === "subscribe") {
      if (!isAllTarget && targetRef !== null) {
        if (targetSid === callerSid) {
          throw new RuntimeRequestError("forbidden", "cannot subscribe to self session");
        }
        await runtime.port.authorizeSession(targetRef, actor);
      }
      let compiledRecs: EventSubscriptionRecord[] = [];
      const res = await runtime.port.updateSubtreeSubscriptions(targetRef, {
        actor,
        subscriberSid: callerSid,
        addFactory: ({ callerDepth: cd, callerIsRoot: cir, targetDepth: td }) => {
          const built = parseSubscribeInput(args.subscribe, {
            callerSid,
            callerIsRoot: cir,
            callerDepth: cd,
            targetDepth: td,
            action: "subscribe",
            subSessionIsAll: isAllTarget,
            defaultCoalesceSeconds,
          });
          if (built.length === 0) {
            throw new RuntimeRequestError("invalid_options", "subscribe spec required");
          }
          compiledRecs = built;
          return built;
        },
        ownerEpoch: toolCtx.ownerEpoch ?? null,
      });
      for (const upd of res.updatedDescriptors) {
        runtime.worker.refreshActiveDescriptor(upd.sessionId, upd.descriptor);
      }
      return {
        action: "subscribe",
        sub_session: isAllTarget ? "all" : targetSid,
        sub_id: compiledRecs.length === 1 ? compiledRecs[0]!.sub_id : null,
        sub_ids: compiledRecs.map((r) => r.sub_id),
        rules: summarizeActiveSubscriptions(compiledRecs),
        updated_sessions: res.updatedSessions,
        active_count: res.activeCount,
      };
    }

    if (action === "unsubscribe") {
      let targetDepth: number | null = null;
      if (!isAllTarget && targetRef !== null) {
        if (targetSid === callerSid) {
          throw new RuntimeRequestError(
            "forbidden",
            "cannot unsubscribe self session (use 'all' to clear own rules)",
          );
        }
        const targetRow = await runtime.port.authorizeSession(targetRef, actor);
        targetDepth = asInt(targetRow.depth);
      }
      let removeSubIds: Set<string> | "*" | null = null;
      let explicitWildcard = false;
      if (args.sub_id !== undefined && args.sub_id !== null) {
        if (typeof args.sub_id === "string") {
          const s = args.sub_id.trim();
          if (!s) {
            throw new RuntimeRequestError(
              "invalid_options",
              "sub_id cannot be an empty string (use '*' or omit to clear all)",
            );
          }
          if (s === "*") {
            explicitWildcard = true;
            removeSubIds = "*";
          } else {
            removeSubIds = new Set([s]);
          }
        } else if (Array.isArray(args.sub_id)) {
          if (args.sub_id.length === 0) {
            throw new RuntimeRequestError(
              "invalid_options",
              "sub_id list cannot be empty (use '*' or omit to clear all)",
            );
          }
          const parsed = new Set<string>();
          for (const item of args.sub_id) {
            if (typeof item !== "string" || !item.trim()) {
              throw new RuntimeRequestError("invalid_options", "sub_id entries must be non-empty strings");
            }
            if (item.trim() === "*") {
              explicitWildcard = true;
              removeSubIds = "*";
              break;
            }
            parsed.add(item.trim());
          }
          if (!explicitWildcard) removeSubIds = parsed;
        } else {
          throw new RuntimeRequestError("invalid_options", "sub_id must be a string or array of strings");
        }
      }
      if (args.subscribe !== undefined && args.subscribe !== null) {
        const compiled = parseSubscribeInput(args.subscribe, {
          callerSid,
          callerIsRoot: callerRow.parent_session_id == null,
          callerDepth: asInt(callerRow.depth),
          targetDepth,
          action: "unsubscribe",
          subSessionIsAll: isAllTarget,
          defaultCoalesceSeconds,
        });
        if (!explicitWildcard) {
          const set = removeSubIds instanceof Set ? removeSubIds : new Set<string>();
          for (const r of compiled) set.add(r.sub_id);
          removeSubIds = set;
        }
      }
      if (removeSubIds === null) {
        removeSubIds = "*";
      }

      const res = await runtime.port.updateSubtreeSubscriptions(targetRef, {
        actor,
        subscriberSid: callerSid,
        removeSubIds,
        ownerEpoch: toolCtx.ownerEpoch ?? null,
      });
      for (const upd of res.updatedDescriptors) {
        runtime.worker.refreshActiveDescriptor(upd.sessionId, upd.descriptor);
      }
      if (res.remainingCoalesced === 0) {
        runtime.worker.cancelCoalescedPromote(callerSid);
      }
      return {
        action: "unsubscribe",
        sub_session: isAllTarget ? "all" : targetSid,
        removed_sub_ids: res.removedSubIds,
        removed_rules: res.removedRules,
        updated_sessions: res.updatedSessions,
        voided_pending_events: res.voidedPendingEvents,
        pruned_pending_events: res.prunedPendingEvents,
        remaining_coalesced: res.remainingCoalesced,
        remaining_rules: res.remainingRules,
      };
    }

    throw new RuntimeRequestError("invalid_options", `unknown message_agent action '${action}'`);
  };

  return { definition, handler };
}
