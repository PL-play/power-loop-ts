import { describe, expect, it } from "vitest";
import {
  AgentEventBus,
  aggregateMatchingRules,
  checkSubscriptionQuotas,
  computeSubId,
  createMessageAgentTool,
  createSpawnAgentTool,
  createTargetRef,
  createTrustedActor,
  deleteSessions,
  type EventSubscriptionRecord,
  ensureTaskSchema,
  type LLMRequest,
  LLMResponse,
  type LLMService,
  type LLMStreamChunk,
  mergeInheritedSubscriptions,
  parsePersistedSubscriptions,
  parseSubscribeInput,
  RegistryRuntimeFactory,
  ResolvedAgentDefinition,
  Runtime,
  RuntimeInputStore,
  RuntimeRequestError,
  runWithToolRuntimeContext,
  SessionLeaseLost,
  SessionStore,
  SqliteDatabase,
  shiftSubscriptionsForDepthChange,
  summarizeActiveSubscriptions,
  ToolRegistry,
  validateRuntimeDescriptor,
} from "../../src/index.js";

function makeDesc(definitionRef = "spec.agent@215", config: Record<string, unknown> = {}) {
  return validateRuntimeDescriptor({
    schema_version: 2,
    kind: "agent",
    definition_ref: definitionRef,
    model_profile_ref: null,
    tool_profile_ref: "spec.tools@215",
    hook_profile_ref: "spec.hooks@215",
    resource_profile_ref: "spec.resources@215",
    config,
    host_context: {},
  });
}

function fixedLlm(
  replyOrFn: string | ((req: LLMRequest, idx: number) => Promise<LLMResponse> | LLMResponse),
): LLMService {
  let idx = 0;
  return {
    async complete(req: LLMRequest): Promise<LLMResponse> {
      if (typeof replyOrFn === "string") {
        return new LLMResponse({ rawText: replyOrFn, finishReason: "stop" });
      }
      return await replyOrFn(req, idx++);
    },
    async *stream(req: LLMRequest): AsyncIterable<LLMStreamChunk> {
      const resp = await this.complete(req);
      yield {
        deltaText: resp.rawText,
        think: resp.think,
        toolCalls: resp.getToolCalls(),
        tokenUsage: resp.tokenUsage,
        finishReason: resp.finishReason,
        isFinal: true,
      };
    },
    async close(): Promise<void> {},
  };
}

async function openMem() {
  const db = SqliteDatabase.connect(":memory:");
  const { storeId } = await ensureTaskSchema(db, "pl_", { create: true });
  const store = new SessionStore(db, { storeId, tablePrefix: "pl_" });
  const port = new RuntimeInputStore(store);
  return { db, storeId, store, port };
}

function makeCallRef(storeId: string, sessionId: string, toolCallId: string, seq = 1) {
  return {
    store_id: storeId,
    session_id: sessionId,
    id: seq,
    seq,
    role: "assistant" as const,
    tool_call_id: toolCallId,
    send_index: 1,
    round_index: 0,
  };
}

async function invokeTool(
  store: SessionStore,
  handler: (args: Record<string, unknown>) => unknown,
  args: Record<string, unknown>,
  ctx: {
    sessionId: string;
    toolCallId?: string;
    assistantSeq?: number;
    sendIndex?: number;
    ownerEpoch?: number | null;
  },
): Promise<Record<string, unknown>> {
  const res = await runWithToolRuntimeContext(
    {
      store,
      sessionId: ctx.sessionId,
      toolCallId: ctx.toolCallId ?? "tc_1",
      assistantSeq: ctx.assistantSeq ?? 1,
      sendIndex: ctx.sendIndex ?? 1,
      ownerEpoch: ctx.ownerEpoch ?? null,
    },
    () => handler(args),
  );
  return res as Record<string, unknown>;
}

describe("Design 290 query subscriptions and lifecycle closure (TS)", () => {
  it("matches all 4 canonical sub.v2 hash vectors from power-loop-spec", () => {
    expect(
      computeSubId("sess_parent_01", 2, null, [], [], ["completed", "failed", "spawned", "waiting"], []),
    ).toBe("sub_f269ebbbc06e1883");

    expect(
      computeSubId(
        "sess_parent_01",
        3,
        3,
        ["游戏制作人", "liveapp-qa"],
        ["verifier"],
        ["failed", "completed"],
        [],
      ),
    ).toBe("sub_118715c6564511c9");

    expect(
      computeSubId(
        "sess_parent_01",
        1,
        null,
        ["liveapp-qa"],
        [],
        ["tool_failed", "failed"],
        ["edit_file", "bash"],
      ),
    ).toBe("sub_5c139935c61b86e0");

    expect(computeSubId("sess_parent_01", 2, 2, [], [], ["waiting"], [])).toBe("sub_3441f905e4144f1f");

    // Unicode code-point sorting parity with Python (U+FF00 fullwidth vs U+1F600 emoji)
    expect(computeSubId("s1", 1, null, ["\uff00", "😀"], [], ["completed"], [])).toBe("sub_be1ee6666f6dcf62");
    const [unicodeRule] = parseSubscribeInput(
      { depth: { min: 1 }, definitions: ["😀", "\uff00"], events: ["completed"] },
      { callerSid: "s1", callerIsRoot: true, callerDepth: 0, targetDepth: 1 },
    );
    expect(unicodeRule!.definitions).toEqual(["\uff00", "😀"]);
    expect(unicodeRule!.sub_id).toBe("sub_be1ee6666f6dcf62");
  });

  it("supports all 5 granularities, DSL/JSON equivalence, and strict negative validation", () => {
    const baseOpts: Parameters<typeof parseSubscribeInput>[1] = {
      callerSid: "s_root",
      callerIsRoot: true,
      callerDepth: 0,
      targetDepth: 1,
      action: "create",
      nowMs: 1_700_000_000_000,
    };

    // 1. Exact depth L3
    const [rL3Dsl] = parseSubscribeInput("L3 on:failed wake:steer ttl:10m", baseOpts);
    const [rL3Json] = parseSubscribeInput(
      { depth: 3, events: ["failed"], wake_mode: "immediate", delivery: "steer", ttl_seconds: 600 },
      baseOpts,
    );
    expect(rL3Dsl!.sub_id).toBe(rL3Json!.sub_id);
    expect(rL3Dsl!.min_depth).toBe(3);
    expect(rL3Dsl!.max_depth).toBe(3);
    expect(rL3Dsl!.wake_mode).toBe("immediate");
    expect(rL3Dsl!.delivery).toBe("steer");
    expect(rL3Dsl!.expires_at_ms).toBe(1_700_000_600_000);

    // 2. Depth range L2+ and L2..3 / L2-3
    const [rRange1] = parseSubscribeInput("L2..3 on:completed,failed wake:15s", baseOpts);
    const [rRange2] = parseSubscribeInput("L2-3 on:failed,completed wake:15s", baseOpts);
    const [rRangeJson] = parseSubscribeInput(
      {
        depth: { min: 2, max: 3 },
        events: ["completed", "failed"],
        wake_mode: "coalesced",
        coalesce_seconds: 15,
      },
      baseOpts,
    );
    expect(rRange1!.sub_id).toBe(rRange2!.sub_id);
    expect(rRange1!.sub_id).toBe(rRangeJson!.sub_id);
    expect(rRange1!.coalesce_seconds).toBe(15);

    // 3. Cross-depth def: & name: (defaults to L1+)
    const [rDef] = parseSubscribeInput("def:QA工程师,liveapp-qa name:关卡审核员 on:failed", baseOpts);
    expect(rDef!.min_depth).toBe(1);
    expect(rDef!.max_depth).toBeNull();
    expect(rDef!.definitions).toEqual(["QA工程师", "liveapp-qa"]);
    expect(rDef!.names).toEqual(["关卡审核员"]);

    // 4. Multi-rule DSL ; DSL matrix equivalent to Rule[]
    const multiDsl = parseSubscribeInput(
      "L2+ on:completed,failed wake:10s; L3 def:liveapp-qa on:failed wake:steer ttl:1h",
      baseOpts,
    );
    const multiJson = parseSubscribeInput(
      [
        { depth: { min: 2 }, events: ["completed", "failed"], wake_mode: "coalesced", coalesce_seconds: 10 },
        {
          depth: 3,
          definitions: ["liveapp-qa"],
          events: ["failed"],
          wake_mode: "immediate",
          delivery: "steer",
          ttl_seconds: 3600,
        },
      ],
      baseOpts,
    );
    expect(multiDsl.map((r) => r.sub_id)).toEqual(multiJson.map((r) => r.sub_id));

    // 5. L0 single node allowed on dynamic subscribe to specific target, forbidden on create or sub_session="all"
    const [rL0] = parseSubscribeInput("L0 on:completed,failed", {
      ...baseOpts,
      action: "subscribe",
      targetDepth: 2,
      subSessionIsAll: false,
    });
    expect(rL0!.min_depth).toBe(2);
    expect(rL0!.max_depth).toBe(2);
    expect(rL0!.include_future).toBe(false);

    // Negative validations (matching Python test_dsl_and_json_negative_validation_matrix)
    const badInputs: Array<[unknown, Partial<Parameters<typeof parseSubscribeInput>[1]>]> = [
      ["depht:2", {}],
      ["sid:ses_123", {}],
      ["grandchildren", {}],
      ["descendants", {}],
      ["children", {}],
      ["target_only", {}],
      [{ scope: "grandchildren" }, {}],
      ["L2 L3", {}],
      ["def:a def:b", {}],
      ["ttl:5m ttl:10m", {}],
      ["L0 on:completed", { action: "create" }],
      ["L0 on:completed", { action: "subscribe", targetDepth: null, subSessionIsAll: true }],
      ["L2+ future:off", { action: "create" }],
      ["L3..2 on:completed", {}],
      ["on:tool_failed(bash)", {}],
      ["L2 on:tool_completed", {}],
      ["on:tool_failed tools:*", {}],
      ["wake:301s", {}],
      ["L2 ttl:0s", {}],
      ["ttl:999h", {}],
      ["L2 ttl:abc", {}],
      ["wake:passive delivery:steer", {}],
      ["L2+ def:qa ttl:5m; L2+ def:qa ttl:10m", {}],
      ["L2 unknown:123", {}],
      [{ depth: 2, ttl_second: 60 }, {}],
      [{ depth: 2, include_future: false }, { action: "create" }],
      [["L2+", "none"], {}],
    ];
    for (const [inp, extra] of badInputs) {
      expect(() => parseSubscribeInput(inp, { ...baseOpts, ...extra })).toThrow(RuntimeRequestError);
    }

    // >8 rules in one call rejected with limit_exceeded
    const nineRules = Array.from({ length: 9 }, (_, i) => `L${i + 1} on:completed`).join("; ");
    expect(() => parseSubscribeInput(nineRules, baseOpts)).toThrow(
      expect.objectContaining({ code: "limit_exceeded" }),
    );
  });

  it("matches specialist definitions & Unicode aliases while never leaking parent aliases or matching generic definition_ref", async () => {
    const { store } = await openMem();
    const factory = new RegistryRuntimeFactory();
    factory.register("generic.root@215", () => ({ llm: fixedLlm("ok") }));
    const rt = new Runtime({ store, factory, nodeId: "n_d290", bootId: "b_d290", recoveryIntervalS: null });
    const actor = createTrustedActor("t1", "u1", null);

    try {
      await rt.start();
      const root = await rt.openSession(
        makeDesc("generic.root@215", {
          agent_depth: 0,
          max_agent_depth: 3,
          specialist_definition: "parent-lead",
          specialist_definition_aliases: ["主控", "parent-lead"],
        }),
        { actor },
      );

      // Spawn child WITH definition lookup returning NO custom descriptor (falls back to parentDesc)
      // Must NOT inherit parent's specialist_definition_aliases!
      const spawnTool = createSpawnAgentTool({
        runtime: rt,
        definitionLookup: async () =>
          new ResolvedAgentDefinition({
            name: "关卡审核员",
            systemPrompt: "QA prompt",
            aliases: ["QA工程师", "liveapp-qa"],
            descriptor: null,
          }),
      });
      const spawnRes = await invokeTool(
        store,
        spawnTool.handler,
        {
          task: "check level",
          definition: "qa-slug",
          name: "关卡审核员",
        },
        {
          sessionId: root.session_id,
          toolCallId: "tc_def_1",
          assistantSeq: 1,
          sendIndex: 1,
        },
      );
      const childSid = String(spawnRes.session_id);
      const childRow = await store.getSession(childSid);
      const childCfg = JSON.parse(String(childRow!.descriptor_json)).config as Record<string, unknown>;
      expect(childCfg.specialist_definition).toBe("qa-slug");
      expect(childCfg.specialist_definition_aliases).toContain("QA工程师");
      expect(childCfg.specialist_definition_aliases).toContain("liveapp-qa");
      expect(childCfg.specialist_definition_aliases).not.toContain("主控");
      expect(childCfg.specialist_definition_aliases).not.toContain("parent-lead");

      // Matching via Chinese alias works, matching parent alias or generic definition_ref fails
      const [ruleCn] = parseSubscribeInput("L1+ def:QA工程师 on:completed wake:immediate", {
        callerSid: root.session_id,
        callerIsRoot: true,
        callerDepth: 0,
        targetDepth: 1,
      });
      const [ruleGeneric] = parseSubscribeInput("L1+ def:generic.root@215 on:completed wake:immediate", {
        callerSid: root.session_id,
        callerIsRoot: true,
        callerDepth: 0,
        targetDepth: 1,
      });

      // Matching via Chinese alias works on non-direct descendant (direct parent deduplicates completed via result_route)
      const hitCn = aggregateMatchingRules([ruleCn!], {
        sourceDepth: 2,
        sourceParentSid: "s_mid",
        eventType: "completed",
        sourceSid: childSid,
        sourceDefinition: String(childCfg.specialist_definition),
        sourceDefinitionAliases: childCfg.specialist_definition_aliases as string[],
        sourceName: String(childCfg.name),
      });
      expect(hitCn.has(root.session_id)).toBe(true);

      const hitGeneric = aggregateMatchingRules([ruleGeneric!], {
        sourceDepth: 2,
        sourceParentSid: "s_mid",
        eventType: "completed",
        sourceSid: childSid,
        sourceDefinition: null, // worker never falls back to definition_ref
        sourceDefinitionAliases: [],
        sourceName: null,
      });
      expect(hitGeneric.size).toBe(0);
    } finally {
      await rt.aclose();
    }
  });

  it("handles TTL expiry, in-place TTL refresh without quota leak, and createChild retry idempotency", async () => {
    const { storeId, store, port } = await openMem();
    const actor = createTrustedActor("t1", "u1", null);
    const root = await port.createSession(makeDesc("root@215", { agent_depth: 0, max_agent_depth: 3 }), {
      actor,
    });

    const t0 = 1_700_000_000_000;
    const [subT0] = parseSubscribeInput("L2+ on:completed wake:immediate ttl:1m", {
      callerSid: root.session_id,
      callerIsRoot: true,
      callerDepth: 0,
      targetDepth: 1,
      nowMs: t0,
    });
    const [subT1] = parseSubscribeInput("L2+ on:completed wake:immediate ttl:5m", {
      callerSid: root.session_id,
      callerIsRoot: true,
      callerDepth: 0,
      targetDepth: 1,
      nowMs: t0 + 10_000,
    });
    // Same sub_id despite different TTL!
    expect(subT0!.sub_id).toBe(subT1!.sub_id);
    expect(subT0!.expires_at_ms).toBe(t0 + 60_000);
    expect(subT1!.expires_at_ms).toBe(t0 + 310_000);

    // Expiry suppresses delivery
    const beforeExp = aggregateMatchingRules([subT0!], {
      sourceDepth: 2,
      sourceParentSid: "s_mid",
      eventType: "completed",
      nowMs: t0 + 59_999,
    });
    expect(beforeExp.size).toBe(1);
    const afterExp = aggregateMatchingRules([subT0!], {
      sourceDepth: 2,
      sourceParentSid: "s_mid",
      eventType: "completed",
      nowMs: t0 + 60_000,
    });
    expect(afterExp.size).toBe(0);

    // Retry createChild with same callRef & toolCallId but fresh TTL succeeds idempotently (no creation_conflict)
    const callRef = makeCallRef(storeId, root.session_id, "tc_retry_ttl");
    const rootActor = createTrustedActor("t1", "u1", root.session_id, {
      call_ref: callRef,
      tool_call_id: "tc_retry_ttl",
    });
    const rawChildDesc = makeDesc("mid@215", { agent_depth: 1, max_agent_depth: 3 });

    const first = await port.createChild(rawChildDesc, {
      parent: root,
      actor: rootActor,
      callRef,
      toolCallId: "tc_retry_ttl",
      body: "do work",
      extraSubscriptions: [subT0!],
    });
    expect(first.newlyCreated).toBe(true);

    const retry = await port.createChild(rawChildDesc, {
      parent: root,
      actor: rootActor,
      callRef,
      toolCallId: "tc_retry_ttl",
      body: "do work",
      extraSubscriptions: [subT1!],
    });
    expect(retry.newlyCreated).toBe(false);
    expect(retry.target.session_id).toBe(first.target.session_id);

    // Re-subscribing same sub_id via updateSubtreeSubscriptions refreshes TTL in place (still 1 rule)
    const upd = await port.updateSubtreeSubscriptions(first.target, {
      actor: rootActor,
      subscriberSid: root.session_id,
      add: [subT1!],
      nowMs: t0 + 10_000,
    });
    expect(upd.activeCount).toBe(1);
    const row = await store.getSession(first.target.session_id);
    const persisted = parsePersistedSubscriptions(
      JSON.parse(String(row!.descriptor_json)).config?.event_subscriptions,
    );
    expect(persisted).toHaveLength(1);
    expect(persisted[0]!.expires_at_ms).toBe(t0 + 310_000);

    await store.close();
  });

  it("enforces future:on vs future:off, default_subscriptions priority, and maxActiveChildren active-work semantics", async () => {
    const { storeId, store, port } = await openMem();
    const factory = new RegistryRuntimeFactory();
    factory.register("root@215", () => ({ llm: fixedLlm("done") }));
    const rt = new Runtime({ store, factory, nodeId: "n_d290", bootId: "b_d290", recoveryIntervalS: null });
    const actor = createTrustedActor("t1", "u1", null);

    try {
      const root = await port.createSession(makeDesc("root@215", { agent_depth: 0, max_agent_depth: 3 }), {
        actor,
      });
      const msgTool = createMessageAgentTool({ runtime: rt });
      const spawnTool = createSpawnAgentTool({ runtime: rt, maxActiveChildren: 1 });

      // Spawn child1 (depth 1)
      const c1 = await invokeTool(
        store,
        spawnTool.handler,
        { task: "task1", name: "c1" },
        { sessionId: root.session_id, toolCallId: "tc_c1", assistantSeq: 1, sendIndex: 1 },
      );
      const c1Sid = String(c1.session_id);

      // While child1 is queued (active!), maxActiveChildren=1 blocks child2
      await expect(
        invokeTool(
          store,
          spawnTool.handler,
          { task: "task2", name: "c2" },
          { sessionId: root.session_id, toolCallId: "tc_c2_blocked", assistantSeq: 2, sendIndex: 1 },
        ),
      ).rejects.toMatchObject({ code: "capacity_exceeded" });

      // Complete child1 -> now child1 is open + idle -> maxActiveChildren=1 allows spawning child2!
      const b1 = await port.claim(createTargetRef(storeId, c1Sid), { nodeId: "n1", bootId: "b1", ttlS: 30 });
      await port.final(b1!, { status: "completed", finalText: "c1 ok", deliverToParent: false });

      // Root adds a future:off rule on sub_session="all" -> applies to existing child1, does NOT seed root!
      const subOff = await invokeTool(
        store,
        msgTool.handler,
        { action: "subscribe", target_session_id: "all", subscribe: "L1+ on:failed future:off" },
        { sessionId: root.session_id, toolCallId: "tc_sub_off", assistantSeq: 3, sendIndex: 1 },
      );

      // Root adds a future:on rule on sub_session="all" -> seeds root AND applies to child1!
      const subOn = await invokeTool(
        store,
        msgTool.handler,
        { action: "subscribe", target_session_id: "all", subscribe: "L1+ on:completed future:on" },
        { sessionId: root.session_id, toolCallId: "tc_sub_on", assistantSeq: 4, sendIndex: 1 },
      );

      const subOffId = (subOff.sub_ids as string[])[0]!;
      const subOnId = (subOn.sub_ids as string[])[0]!;

      const rootRow = await store.getSession(root.session_id);
      const rootSeedIds = parsePersistedSubscriptions(
        JSON.parse(String(rootRow!.descriptor_json)).config?.event_subscriptions,
      ).map((r) => r.sub_id);
      expect(rootSeedIds).toContain(subOnId);
      expect(rootSeedIds).not.toContain(subOffId);

      // Spawn child2 with subscribe="none" while host SpawnAgentToolOptions sets defaultSubscriptions="L2+ on:waiting":
      // explicit subscribe="none" MUST suppress defaultSubscriptions while STILL inheriting root's future:on seed!
      const spawnToolWithDefault = createSpawnAgentTool({
        runtime: rt,
        maxActiveChildren: 1,
        defaultSubscriptions: "L2+ on:waiting",
      });
      const c2 = await invokeTool(
        store,
        spawnToolWithDefault.handler,
        {
          task: "task2",
          name: "c2",
          subscribe: "none",
          // Untrusted LLM args MUST be ignored (D290-P0-2)
          default_subscriptions: "L1+ on:failed",
        },
        { sessionId: root.session_id, toolCallId: "tc_c2_ok", assistantSeq: 5, sendIndex: 1 },
      );
      const c2Sid = String(c2.session_id);
      const c2Row = await store.getSession(c2Sid);
      const c2Subs = parsePersistedSubscriptions(
        JSON.parse(String(c2Row!.descriptor_json)).config?.event_subscriptions,
      );
      expect(c2Subs.map((r) => r.sub_id)).toEqual([subOnId]);
      expect(c2Subs.some((r) => r.events.includes("waiting"))).toBe(false);

      // Complete child2 so we can spawn child3 WITHOUT explicit subscribe -> host defaultSubscriptions applies!
      const b2 = await port.claim(createTargetRef(storeId, c2Sid), { nodeId: "n1", bootId: "b1", ttlS: 30 });
      await port.final(b2!, { status: "completed", finalText: "c2 ok", deliverToParent: false });

      const c3 = await invokeTool(
        store,
        spawnToolWithDefault.handler,
        {
          task: "task3",
          name: "c3",
          // Untrusted LLM args MUST NOT override host defaultSubscriptions (D290-P0-2)
          default_subscriptions: "L1+ on:failed",
        },
        { sessionId: root.session_id, toolCallId: "tc_c3_def", assistantSeq: 6, sendIndex: 1 },
      );
      const c3Row = await store.getSession(String(c3.session_id));
      const c3Subs = parsePersistedSubscriptions(
        JSON.parse(String(c3Row!.descriptor_json)).config?.event_subscriptions,
      );
      expect(c3Subs.some((r) => r.sub_id === subOnId)).toBe(true);
      expect(c3Subs.some((r) => r.events.includes("waiting"))).toBe(true);
      expect(c3Subs.some((r) => r.events.includes("failed"))).toBe(false);
    } finally {
      await rt.aclose();
    }
  });

  it("preserves event_subscriptions across configureSession (idle & running), closing.ts reroot depth shift, and enforces 8/24 quotas", async () => {
    const { storeId, store, port } = await openMem();
    const actor = createTrustedActor("t1", "u1", null);

    const root = await port.createSession(makeDesc("root@215", { agent_depth: 0, max_agent_depth: 4 }), {
      actor,
    });
    const rootActor = createTrustedActor("t1", "u1", root.session_id);

    // Add L0 seed on root
    const [seedRule] = parseSubscribeInput("L1+ on:completed", {
      callerSid: root.session_id,
      callerIsRoot: true,
      callerDepth: 0,
      targetDepth: null,
      action: "subscribe",
      subSessionIsAll: true,
    });
    await port.updateSubtreeSubscriptions(null, {
      actor: rootActor,
      subscriberSid: root.session_id,
      add: [seedRule!],
    });

    // configureSession on idle root WITHOUT event_subscriptions MUST preserve seedRule
    await port.configureSession(root, {
      actor,
      descriptor: makeDesc("root@215", { agent_depth: 0, max_agent_depth: 4, fresh_cfg: 1 }),
    });
    const afterIdleCfg = await store.getSession(root.session_id);
    expect(
      parsePersistedSubscriptions(
        JSON.parse(String(afterIdleCfg!.descriptor_json)).config?.event_subscriptions,
      ).map((r) => r.sub_id),
    ).toEqual([seedRule!.sub_id]);

    // configureSession while running stages next_descriptor_json AND preserves seedRule
    await port.accept(root, "kick", { messageId: "m_kick", actor });
    const rootBatch = await port.claim(root, { nodeId: "n1", bootId: "b1", ttlS: 30 });
    await port.configureSession(root, {
      actor,
      descriptor: makeDesc("root@215", { agent_depth: 0, max_agent_depth: 4, fresh_cfg: 2 }),
    });
    const afterRunCfg = await store.getSession(root.session_id);
    expect(
      parsePersistedSubscriptions(
        JSON.parse(String(afterRunCfg!.next_descriptor_json)).config?.event_subscriptions,
      ).map((r) => r.sub_id),
    ).toEqual([seedRule!.sub_id]);
    await port.final(rootBatch!, { status: "completed", finalText: "ok", deliverToParent: false });

    // Unit test shiftSubscriptionsForDepthChange (used by closing.ts reroot)
    const rKeep: EventSubscriptionRecord = {
      sub_id: "sub_keep",
      subscriber_session_id: "s_mid",
      subscriber_is_root: false,
      origin_depth: 1,
      min_depth: 2,
      max_depth: 4,
      definitions: [],
      names: [],
      events: ["completed"],
      tools: [],
      wake_mode: "immediate",
      passive_events: [],
      coalesce_seconds: 0,
      delivery: "follow_up",
      expires_at_ms: null,
      include_future: true,
    };
    const rDropMinOob: EventSubscriptionRecord = {
      ...rKeep,
      sub_id: "sub_drop_min_oob",
      origin_depth: 1,
      min_depth: 1,
      max_depth: 3,
    };
    const rPrune: EventSubscriptionRecord = {
      ...rKeep,
      sub_id: "sub_prune",
      origin_depth: 1,
      min_depth: 1,
      max_depth: 1,
    };
    const shifted = shiftSubscriptionsForDepthChange([rKeep, rDropMinOob, rPrune], {
      allowedSubscribers: new Set(["s_mid", "s_gc"]),
      movedSubscribers: new Set(["s_mid", "s_gc"]),
      depthDelta: -1,
      newNodeDepth: 1,
      newRootSid: "s_mid",
    }).subs;
    // D290-P1-9: out-of-bounds shifted rules (newMin < 1 or newMax < newNodeDepth) are DROPPED rather than clamped!
    expect(shifted.map((r) => r.sub_id)).toEqual(["sub_keep"]);
    expect(shifted[0]!.origin_depth).toBe(0);
    expect(shifted[0]!.min_depth).toBe(1);
    expect(shifted[0]!.max_depth).toBe(3);
    expect(shifted[0]!.subscriber_is_root).toBe(true);

    // Downward demotion (root moved from depth 0 -> depth 1) MUST flip subscriber_is_root to false!
    const demoted = shiftSubscriptionsForDepthChange([shifted[0]!], {
      allowedSubscribers: new Set(["s_mid"]),
      movedSubscribers: new Set(["s_mid"]),
      depthDelta: 1,
      newNodeDepth: 2,
    }).subs;
    expect(demoted).toHaveLength(1);
    expect(demoted[0]!.origin_depth).toBe(1);
    expect(demoted[0]!.min_depth).toBe(2);
    expect(demoted[0]!.max_depth).toBe(4);
    expect(demoted[0]!.subscriber_is_root).toBe(false);

    // Real deleteSessions(cascade:false) reroot preserving child's own L0 seed and shifting depth
    const mid = (
      await port.createChild(makeDesc("mid@215", { agent_depth: 1, max_agent_depth: 4 }), {
        parent: root,
        actor: createTrustedActor("t1", "u1", root.session_id, {
          call_ref: makeCallRef(storeId, root.session_id, "tc_m"),
          tool_call_id: "tc_m",
        }),
        callRef: makeCallRef(storeId, root.session_id, "tc_m"),
        toolCallId: "tc_m",
        body: "mid",
        cancelPropagation: "independent",
      })
    ).target;
    const midActor = createTrustedActor("t1", "u1", mid.session_id);
    const [midSeed] = parseSubscribeInput("L1..2 on:completed", {
      callerSid: mid.session_id,
      callerIsRoot: false,
      callerDepth: 1,
      targetDepth: null,
      action: "subscribe",
      subSessionIsAll: true,
    });
    await port.updateSubtreeSubscriptions(null, {
      actor: midActor,
      subscriberSid: mid.session_id,
      add: [midSeed!],
    });
    const gc = (
      await port.createChild(makeDesc("gc@215", { agent_depth: 2, max_agent_depth: 4 }), {
        parent: mid,
        actor: createTrustedActor("t1", "u1", mid.session_id, {
          call_ref: makeCallRef(storeId, mid.session_id, "tc_g"),
          tool_call_id: "tc_g",
        }),
        callRef: makeCallRef(storeId, mid.session_id, "tc_g"),
        toolCallId: "tc_g",
        body: "gc",
        cancelPropagation: "independent",
      })
    ).target;

    await deleteSessions(store, root.session_id, { cascade: false });
    const midAfter = await store.getSession(mid.session_id);
    const gcAfter = await store.getSession(gc.session_id);
    expect(midAfter!.depth).toBe(0);
    expect(gcAfter!.depth).toBe(1);
    const midSubsAfter = parsePersistedSubscriptions(
      JSON.parse(String(midAfter!.descriptor_json)).config?.event_subscriptions,
    );
    expect(midSubsAfter).toHaveLength(1);
    expect(midSubsAfter[0]!.subscriber_session_id).toBe(mid.session_id);
    expect(midSubsAfter[0]!.subscriber_is_root).toBe(true);
    expect(midSubsAfter[0]!.origin_depth).toBe(0);
    expect(midSubsAfter[0]!.min_depth).toBe(1);
    expect(midSubsAfter[0]!.max_depth).toBe(2);

    // 8 per-subscriber / 24 total quota enforcement
    const makeRec = (sub: string, idx: number): EventSubscriptionRecord => ({
      ...rKeep,
      sub_id: `sub_${sub}_${idx}`,
      subscriber_session_id: sub,
    });
    const eightForA = Array.from({ length: 8 }, (_, i) => makeRec("subA", i));
    expect(() => checkSubscriptionQuotas(eightForA)).not.toThrow();
    expect(() => checkSubscriptionQuotas([...eightForA, makeRec("subA", 8)])).toThrow(RuntimeRequestError);
    // 3 subscribers x 8 = 24 OK; 4th subscriber pushes to 25 -> rejected
    const twentyFour = [
      ...Array.from({ length: 8 }, (_, i) => makeRec("subA", i)),
      ...Array.from({ length: 8 }, (_, i) => makeRec("subB", i)),
      ...Array.from({ length: 8 }, (_, i) => makeRec("subC", i)),
    ];
    expect(() => checkSubscriptionQuotas(twentyFour)).not.toThrow();
    expect(() => checkSubscriptionQuotas([...twentyFour, makeRec("subD", 0)])).toThrow(RuntimeRequestError);

    await store.close();
  });

  it("handles full unsubscribe closure: closed-node penetration, wake=0/wake=1 voiding, queued->idle, monotonic wake_inbox_seq, sub_id validation, and ownerEpoch fencing", async () => {
    const { storeId, store, port } = await openMem();
    const factory = new RegistryRuntimeFactory();
    factory.register("root@215", () => ({ llm: fixedLlm("ok") }));
    const rt = new Runtime({ store, factory, nodeId: "n_d290", bootId: "b_d290", recoveryIntervalS: null });
    const actor = createTrustedActor("t1", "u1", null);

    try {
      const root = await port.createSession(makeDesc("root@215", { agent_depth: 0, max_agent_depth: 3 }), {
        actor,
      });
      const rootActor = createTrustedActor("t1", "u1", root.session_id);
      const msgTool = createMessageAgentTool({ runtime: rt });

      // Invalid empty sub_id / [] rejected (never clears all!)
      await expect(
        invokeTool(
          store,
          msgTool.handler,
          { action: "unsubscribe", target_session_id: "all", sub_id: "" },
          { sessionId: root.session_id },
        ),
      ).rejects.toMatchObject({ code: "invalid_options" });
      await expect(
        invokeTool(
          store,
          msgTool.handler,
          { action: "unsubscribe", target_session_id: "all", sub_id: [] },
          { sessionId: root.session_id },
        ),
      ).rejects.toMatchObject({ code: "invalid_options" });

      // Build root -> mid -> gc, subscribe 2 rules (r1, r2), then close mid (simulating auto_close)
      const [r1, r2] = parseSubscribeInput("L2+ on:completed wake:immediate; L2+ on:failed wake:10s", {
        callerSid: root.session_id,
        callerIsRoot: true,
        callerDepth: 0,
        targetDepth: 1,
      });
      const mid = (
        await port.createChild(makeDesc("mid@215", { agent_depth: 1, max_agent_depth: 3 }), {
          parent: root,
          actor: createTrustedActor("t1", "u1", root.session_id, {
            call_ref: makeCallRef(storeId, root.session_id, "tc_m"),
            tool_call_id: "tc_m",
          }),
          callRef: makeCallRef(storeId, root.session_id, "tc_m"),
          toolCallId: "tc_m",
          body: "mid",
          extraSubscriptions: [r1!, r2!],
          cancelPropagation: "independent",
        })
      ).target;
      const gc = (
        await port.createChild(makeDesc("gc@215", { agent_depth: 2, max_agent_depth: 3 }), {
          parent: mid,
          actor: createTrustedActor("t1", "u1", mid.session_id, {
            call_ref: makeCallRef(storeId, mid.session_id, "tc_gc"),
            tool_call_id: "tc_gc",
          }),
          callRef: makeCallRef(storeId, mid.session_id, "tc_gc"),
          toolCallId: "tc_gc",
          body: "gc",
          cancelPropagation: "independent",
        })
      ).target;

      // Close mid directly while gc stays open!
      await store.db.execute(
        `UPDATE ${store.t.sessions} SET lifecycle='closed', execution_state='idle' WHERE session_id=?`,
        [mid.session_id],
      );

      // Enqueue:
      // - row1: wake=1 matched ONLY by r1
      // - row2: wake=0 (coalesced) matched by BOTH r1 and r2
      await port.accept(root, "evt wake1 r1", {
        messageId: `sub_evt:${"a".repeat(48)}`,
        actor,
        kind: "system_notice",
        wake: true,
        public: false,
        meta: { sub_evt: { source_session_id: gc.session_id, sub_ids: [r1!.sub_id] } },
      });
      await port.accept(root, "evt wake0 r1+r2", {
        messageId: `sub_evt:${"b".repeat(48)}`,
        actor,
        kind: "system_notice",
        wake: false,
        public: false,
        meta: {
          sub_evt: { source_session_id: gc.session_id, sub_ids: [r1!.sub_id, r2!.sub_id] },
          coalesce_due_ms: Date.now() + 60_000,
        },
      });

      const rootBefore = await store.getSession(root.session_id);
      const seqBefore = Number(rootBefore!.wake_inbox_seq);
      expect(String(rootBefore!.execution_state)).toBe("queued");
      expect(Number(rootBefore!.wake_pending_count)).toBe(1);

      // Unsubscribe ONLY r1 via DSL expression on sub_session="all" -> MUST penetrate closed mid to clean gc!
      const unsub1 = await invokeTool(
        store,
        msgTool.handler,
        {
          action: "unsubscribe",
          target_session_id: "all",
          subscribe: "L2+ on:completed",
        },
        { sessionId: root.session_id },
      );
      expect(unsub1.removed_sub_ids).toEqual([r1!.sub_id]);
      expect(unsub1.voided_pending_events).toBe(1); // row1 voided
      expect(unsub1.pruned_pending_events).toBe(1); // row2 pruned from [r1,r2] -> [r2]
      expect(unsub1.remaining_coalesced).toBe(1);

      // Verify row1 voided with status='void', terminal_status='cancelled', error_code='unsubscribed',
      // root transitioned queued -> idle, wake_pending_count=0, and wake_inbox_seq stayed monotonic!
      const qRows = await store.db.fetchall(
        `SELECT item_id, status, terminal_status, error_code, meta_json FROM ${store.t.follow_up_queue} WHERE session_id=? ORDER BY item_id ASC`,
        [root.session_id],
      );
      const rowA = qRows.find((r) => String(r.item_id).endsWith("a".repeat(8)))!;
      const rowB = qRows.find((r) => String(r.item_id).endsWith("b".repeat(8)))!;
      expect(rowA.status).toBe("void");
      expect(rowA.terminal_status).toBe("cancelled");
      expect(rowA.error_code).toBe("unsubscribed");
      expect(rowB.status).toBe("pending");
      expect(JSON.parse(String(rowB.meta_json)).sub_evt.sub_ids).toEqual([r2!.sub_id]);

      const rootAfter1 = await store.getSession(root.session_id);
      expect(String(rootAfter1!.execution_state)).toBe("idle");
      expect(Number(rootAfter1!.wake_pending_count)).toBe(0);
      expect(Number(rootAfter1!.wake_inbox_seq)).toBe(seqBefore);

      // GC must only have r2 left
      const gcRowAfter1 = await store.getSession(gc.session_id);
      const gcSubs1 = parsePersistedSubscriptions(
        JSON.parse(String(gcRowAfter1!.descriptor_json)).config?.event_subscriptions,
      );
      expect(gcSubs1.map((s) => s.sub_id)).toEqual([r2!.sub_id]);

      // Unsubscribe r2 by array sub_id -> rowB now voided, remaining_coalesced=0
      const unsub2 = await invokeTool(
        store,
        msgTool.handler,
        {
          action: "unsubscribe",
          target_session_id: "all",
          sub_id: [r2!.sub_id],
        },
        { sessionId: root.session_id },
      );
      expect(unsub2.voided_pending_events).toBe(1);
      expect(unsub2.remaining_coalesced).toBe(0);

      // ownerEpoch fencing MUST throw SessionLeaseLost on BOTH sub_session="all" AND exact sub_session!
      await expect(
        port.updateSubtreeSubscriptions(null, {
          actor: rootActor,
          subscriberSid: root.session_id,
          removeSubIds: "*",
          ownerEpoch: 999,
        }),
      ).rejects.toBeInstanceOf(SessionLeaseLost);

      await expect(
        port.updateSubtreeSubscriptions(gc, {
          actor: rootActor,
          subscriberSid: root.session_id,
          removeSubIds: "*",
          ownerEpoch: 999,
        }),
      ).rejects.toBeInstanceOf(SessionLeaseLost);
    } finally {
      await rt.aclose();
    }
  });

  it("live RuntimeWorker: dynamic mid-turn subscribe mounts tool listener immediately; dynamic mid-turn unsubscribe suppresses terminal event", async () => {
    const { storeId, store, port } = await openMem();
    const factory = new RegistryRuntimeFactory();

    let releaseSubTool!: () => void;
    let enteredSubTool!: () => void;
    const subToolEntered = new Promise<void>((r) => {
      enteredSubTool = r;
    });
    const subToolGate = new Promise<void>((r) => {
      releaseSubTool = r;
    });

    let releaseUnsubTurn!: () => void;
    let enteredUnsubTurn!: () => void;
    const unsubTurnEntered = new Promise<void>((r) => {
      enteredUnsubTurn = r;
    });
    const unsubTurnGate = new Promise<void>((r) => {
      releaseUnsubTurn = r;
    });

    factory.register("root@215", () => ({ llm: fixedLlm("root ok") }));
    factory.register("child1@215", () => {
      const reg = new ToolRegistry();
      reg.register({ name: "barrier_tool", description: "waits until test subscribes" }, async () => {
        enteredSubTool();
        await subToolGate;
        return "barrier_done";
      });
      reg.register({ name: "ping_tool", description: "emits subscribed tool event" }, () => "pong_live");
      return {
        toolRegistry: reg,
        llm: fixedLlm((req) => {
          const hasBarrier = req.messages.some(
            (m) => m.role === "tool" && String(m.content).includes("barrier_done"),
          );
          const hasPing = req.messages.some(
            (m) => m.role === "tool" && String(m.content).includes("pong_live"),
          );
          if (!hasBarrier) {
            return new LLMResponse({
              rawText: "",
              finishReason: "tool_calls",
              toolCalls: [
                {
                  id: "tc_bar",
                  type: "function",
                  function: { name: "barrier_tool", arguments: "{}" },
                },
              ],
            });
          }
          if (!hasPing) {
            return new LLMResponse({
              rawText: "",
              finishReason: "tool_calls",
              toolCalls: [
                {
                  id: "tc_ping",
                  type: "function",
                  function: { name: "ping_tool", arguments: "{}" },
                },
              ],
            });
          }
          return new LLMResponse({ rawText: "sub_mid_finished", finishReason: "stop" });
        }),
      };
    });
    factory.register("child2@215", () => ({
      llm: fixedLlm(async () => {
        enteredUnsubTurn();
        await unsubTurnGate;
        return new LLMResponse({ rawText: "unsub_mid_finished", finishReason: "stop" });
      }),
    }));

    const rt = new Runtime({
      store,
      factory,
      nodeId: "n_d290",
      bootId: "b_d290",
      capacity: 4,
      recoveryIntervalS: null,
    });
    const actor = createTrustedActor("t1", "u1", null);

    try {
      await rt.start();
      const root = await rt.openSession(makeDesc("root@215", { agent_depth: 0, max_agent_depth: 3 }), {
        actor,
      });
      const msgTool = createMessageAgentTool({ runtime: rt });

      // Intermediate depth-1 child so gc1 & gc2 are depth-2 grandchildren (completed is NOT deduplicated by direct-parent result_route)
      const mid = await port.createChild(makeDesc("root@215", { agent_depth: 1, max_agent_depth: 3 }), {
        parent: root,
        actor: createTrustedActor("t1", "u1", root.session_id, {
          call_ref: makeCallRef(storeId, root.session_id, "tc_mid_live"),
          tool_call_id: "tc_mid_live",
        }),
        callRef: makeCallRef(storeId, root.session_id, "tc_mid_live"),
        toolCallId: "tc_mid_live",
        body: "mid ok",
      });
      await rt.wakeTransport.publishWake(mid.target.session_id, { reason: "start" });
      await rt.client.wait(mid.startRef, { actor, deadlineMs: Date.now() + 5000 });

      // Case 1: Grandchild gc1 starts with ZERO subscriptions -> mid-turn root subscribes L0 on tool_completed + completed
      const gc1 = await port.createChild(
        makeDesc("child1@215", { agent_depth: 2, max_agent_depth: 3, name: "worker-1" }),
        {
          parent: mid.target,
          actor: createTrustedActor("t1", "u1", mid.target.session_id, {
            call_ref: makeCallRef(storeId, mid.target.session_id, "tc_live1"),
            tool_call_id: "tc_live1",
          }),
          callRef: makeCallRef(storeId, mid.target.session_id, "tc_live1"),
          toolCallId: "tc_live1",
          body: "start live1",
        },
      );
      await rt.wakeTransport.publishWake(gc1.target.session_id, { reason: "start" });
      await subToolEntered;

      // Subscribe mid-turn to running gc1!
      await invokeTool(
        store,
        msgTool.handler,
        {
          action: "subscribe",
          target_session_id: gc1.target.session_id,
          subscribe: "L0 on:tool_completed,completed tools:ping_tool wake:passive",
        },
        { sessionId: root.session_id },
      );
      releaseSubTool();

      await rt.client.wait(gc1.startRef, { actor, deadlineMs: Date.now() + 5000 });
      const rootQueue1 = await store.db.fetchall(
        `SELECT meta_json FROM ${store.t.follow_up_queue} WHERE session_id=? AND item_id LIKE 'sub_evt:%'`,
        [root.session_id],
      );
      const evTypes1 = rootQueue1.map((r) => JSON.parse(String(r.meta_json)).sub_evt.event_type);
      expect(evTypes1).toContain("tool_completed");
      expect(evTypes1).toContain("completed");

      // Case 2: Root subscribes to mid's future L2+ completed events -> mid spawns gc2 (inherits root rule) -> mid-turn root unsubscribes -> ZERO terminal events!
      await invokeTool(
        store,
        msgTool.handler,
        {
          action: "subscribe",
          target_session_id: mid.target.session_id,
          subscribe: "L2+ on:completed wake:passive",
        },
        { sessionId: root.session_id },
      );
      const gc2 = await port.createChild(
        makeDesc("child2@215", { agent_depth: 2, max_agent_depth: 3, name: "worker-2" }),
        {
          parent: mid.target,
          actor: createTrustedActor("t1", "u1", mid.target.session_id, {
            call_ref: makeCallRef(storeId, mid.target.session_id, "tc_live2"),
            tool_call_id: "tc_live2",
          }),
          callRef: makeCallRef(storeId, mid.target.session_id, "tc_live2"),
          toolCallId: "tc_live2",
          body: "start live2",
        },
      );
      await rt.wakeTransport.publishWake(gc2.target.session_id, { reason: "start" });
      await unsubTurnEntered;

      await invokeTool(
        store,
        msgTool.handler,
        {
          action: "unsubscribe",
          target_session_id: gc2.target.session_id,
        },
        { sessionId: root.session_id },
      );
      releaseUnsubTurn();

      await rt.client.wait(gc2.startRef, { actor, deadlineMs: Date.now() + 5000 });
      const c2Evts = await store.db.fetchall(
        `SELECT meta_json FROM ${store.t.follow_up_queue} WHERE session_id=? AND item_id LIKE 'sub_evt:%'`,
        [root.session_id],
      );
      const fromGc2 = c2Evts.filter(
        (r) => JSON.parse(String(r.meta_json)).sub_evt.source_session_id === gc2.target.session_id,
      );
      expect(fromGc2).toHaveLength(0);
    } finally {
      await rt.aclose();
    }
  });

  it("reads legacy V1 persisted records safely, self-heals to V2, and strips subscribe schema when enableSubscriptions=false", async () => {
    const legacyV1 = [
      {
        sub_id: "sub_legacy_1",
        subscriber_session_id: "s_root",
        subscriber_is_root: true,
        origin_depth: 0,
        min_depth: 2,
        max_depth: null,
        scope: "grandchildren",
        events: ["completed", "failed"],
        tools: [],
        wake_mode: "coalesced",
        passive_events: [],
        coalesce_seconds: 10,
        delivery: "follow_up",
      },
      {
        sub_id: "sub_legacy_t",
        subscriber_session_id: "s_root",
        subscriber_is_root: true,
        origin_depth: 0,
        min_depth: 1,
        max_depth: 1,
        scope: "target_only",
        events: ["completed"],
        tools: [],
        wake_mode: "immediate",
        passive_events: [],
        coalesce_seconds: 0,
        delivery: "follow_up",
      },
    ];
    const parsed = parsePersistedSubscriptions(legacyV1);
    expect(parsed).toHaveLength(2);
    expect(parsed[0]!.include_future).toBe(true);
    expect(parsed[0]!.expires_at_ms).toBeNull();
    expect(parsed[0]!.definitions).toEqual([]);
    // D290-P1-9 / Spec §3.2: V1 tolerant reader ignores legacy `scope` and defaults include_future to true!
    expect(parsed[1]!.include_future).toBe(true);
    expect(summarizeActiveSubscriptions(parsed)).toHaveLength(2);

    // enableSubscriptions: false omits subscribe from schema
    const { store } = await openMem();
    const factory = new RegistryRuntimeFactory();
    const rt = new Runtime({ store, factory, nodeId: "n_d290", bootId: "b_d290", recoveryIntervalS: null });
    try {
      const enabledTool = createSpawnAgentTool({ runtime: rt, enableSubscriptions: true });
      const disabledTool = createSpawnAgentTool({ runtime: rt, enableSubscriptions: false });
      const enabledProps = (enabledTool.definition.inputSchema as { properties: Record<string, unknown> })
        .properties;
      const disabledProps = (disabledTool.definition.inputSchema as { properties: Record<string, unknown> })
        .properties;
      expect(enabledProps.subscribe).toBeDefined();
      expect(disabledProps.subscribe).toBeUndefined();
      // Base description stays compact (<= 700 chars) so host wrappers remain well under 1024 chars
      expect(enabledTool.definition.description.length).toBeLessThanOrEqual(700);
      expect(disabledTool.definition.description.length).toBeLessThanOrEqual(700);
    } finally {
      await rt.aclose();
    }
  });

  it("GATE-290-P3 regressions: ownerEpoch on subscribe/future:off, cross-tenant & workflow_node auth, waiting_continuation & background maxActiveChildren, multi-hop inheritance, and next_descriptor_json cleanup", async () => {
    const { storeId, store, port } = await openMem();
    const factory = new RegistryRuntimeFactory();
    factory.register("root@215", () => ({ llm: fixedLlm("ok") }));
    const rt = new Runtime({ store, factory, nodeId: "n_p3", bootId: "b_p3", recoveryIntervalS: null });
    const actor = createTrustedActor("t1", "u1", null);
    const otherTenantActor = createTrustedActor("t_evil", "u_evil", null);

    try {
      const root = await port.createSession(makeDesc("root@215", { agent_depth: 0, max_agent_depth: 4 }), {
        actor,
      });
      const rootActor = createTrustedActor("t1", "u1", root.session_id);

      const c1 = await port.createChild(makeDesc("mid@215", { agent_depth: 1, max_agent_depth: 4 }), {
        parent: root,
        actor: createTrustedActor("t1", "u1", root.session_id, {
          call_ref: makeCallRef(storeId, root.session_id, "tc_p3_c1"),
          tool_call_id: "tc_p3_c1",
        }),
        callRef: makeCallRef(storeId, root.session_id, "tc_p3_c1"),
        toolCallId: "tc_p3_c1",
        body: "c1",
      });

      const [rFutureOff] = parseSubscribeInput("L1+ on:failed future:off", {
        callerSid: root.session_id,
        callerIsRoot: true,
        callerDepth: 0,
        targetDepth: null,
        action: "subscribe",
        subSessionIsAll: true,
      });
      const [rExact] = parseSubscribeInput("L0 on:completed", {
        callerSid: root.session_id,
        callerIsRoot: true,
        callerDepth: 0,
        targetDepth: 1,
        action: "subscribe",
        subSessionIsAll: false,
      });

      // P1-2: ownerEpoch fencing on exact sub_session subscribe AND sub_session="all" with future:off
      await expect(
        port.updateSubtreeSubscriptions(c1.target, {
          actor: rootActor,
          subscriberSid: root.session_id,
          add: [rExact!],
          ownerEpoch: 777,
        }),
      ).rejects.toBeInstanceOf(SessionLeaseLost);

      await expect(
        port.updateSubtreeSubscriptions(null, {
          actor: rootActor,
          subscriberSid: root.session_id,
          add: [rFutureOff!],
          ownerEpoch: 777,
        }),
      ).rejects.toBeInstanceOf(SessionLeaseLost);

      // P1-3: Cross-tenant actor rejected on sub_session="all"
      await expect(
        port.updateSubtreeSubscriptions(null, {
          actor: otherTenantActor,
          subscriberSid: root.session_id,
          add: [rFutureOff!],
        }),
      ).rejects.toMatchObject({ code: "forbidden" });

      // P1-3: workflow_node explicit target rejected with forbidden
      const wfNode = await port.createChild(
        makeDesc("wf@215", { agent_depth: 1, max_agent_depth: 4, workflow_node: true }),
        {
          parent: root,
          actor: createTrustedActor("t1", "u1", root.session_id, {
            call_ref: makeCallRef(storeId, root.session_id, "tc_wf_node"),
            tool_call_id: "tc_wf_node",
          }),
          callRef: makeCallRef(storeId, root.session_id, "tc_wf_node"),
          toolCallId: "tc_wf_node",
          body: "wf node",
        },
      );
      await expect(
        port.updateSubtreeSubscriptions(wfNode.target, {
          actor: rootActor,
          subscriberSid: root.session_id,
          add: [rExact!],
        }),
      ).rejects.toMatchObject({ code: "forbidden" });

      // P1-4: maxActiveChildren counts waiting_continuation agent children, ignores active background children
      const b1 = await port.claim(c1.target, { nodeId: "n1", bootId: "b1", ttlS: 30 });
      await port.final(b1!, { status: "completed", finalText: "done", deliverToParent: false });
      const bWf = await port.claim(wfNode.target, { nodeId: "n1", bootId: "b1", ttlS: 30 });
      await port.final(bWf!, { status: "completed", finalText: "done", deliverToParent: false });

      // Create an active background child under root (queued) -> MUST NOT block maxActiveChildren=1!
      await port.createChild(
        validateRuntimeDescriptor({
          schema_version: 2,
          kind: "background",
          definition_ref: "bg.tool@215",
          model_profile_ref: null,
          tool_profile_ref: "spec.tools@215",
          hook_profile_ref: "spec.hooks@215",
          resource_profile_ref: "spec.resources@215",
          config: {},
          host_context: {},
        }),
        {
          parent: root,
          actor: createTrustedActor("t1", "u1", root.session_id, {
            call_ref: makeCallRef(storeId, root.session_id, "tc_bg_1"),
            tool_call_id: "tc_bg_1",
          }),
          callRef: makeCallRef(storeId, root.session_id, "tc_bg_1"),
          toolCallId: "tc_bg_1",
          body: "bg work",
        },
      );

      // Spawning agent child succeeds despite active background child when maxActiveChildren=1!
      const c2 = await port.createChild(makeDesc("c2@215", { agent_depth: 1, max_agent_depth: 4 }), {
        parent: root,
        actor: createTrustedActor("t1", "u1", root.session_id, {
          call_ref: makeCallRef(storeId, root.session_id, "tc_p3_c2"),
          tool_call_id: "tc_p3_c2",
        }),
        callRef: makeCallRef(storeId, root.session_id, "tc_p3_c2"),
        toolCallId: "tc_p3_c2",
        body: "c2",
        maxActiveChildren: 1,
      });
      const b2 = await port.claim(c2.target, { nodeId: "n1", bootId: "b1", ttlS: 30 });
      await port.final(b2!, { status: "completed", finalText: "ok", deliverToParent: false });

      // Put c2 into waiting_continuation (still open+idle, but holding waiting_continuation queue row) -> MUST count!
      await port.accept(c2.target, "wait", { messageId: "m_wc_1", actor, wake: false });
      await store.db.execute(
        `UPDATE ${store.t.follow_up_queue} SET status='waiting_continuation', delivered_send_index=1, terminal_status=NULL WHERE session_id=? AND item_id='m_wc_1'`,
        [c2.target.session_id],
      );
      await expect(
        port.createChild(makeDesc("c3@215", { agent_depth: 1, max_agent_depth: 4 }), {
          parent: root,
          actor: createTrustedActor("t1", "u1", root.session_id, {
            call_ref: makeCallRef(storeId, root.session_id, "tc_p3_c3"),
            tool_call_id: "tc_p3_c3",
          }),
          callRef: makeCallRef(storeId, root.session_id, "tc_p3_c3"),
          toolCallId: "tc_p3_c3",
          body: "c3",
          maxActiveChildren: 1,
        }),
      ).rejects.toMatchObject({ code: "capacity_exceeded" });

      // Multi-hop asymmetric inheritance L0 -> L1 -> L2 -> L3 (def:liveapp-qa) -> L4 pruned
      const now = 1_700_000_000_000;
      const [l3Qa] = parseSubscribeInput("L3 def:liveapp-qa ttl:60s", {
        callerSid: root.session_id,
        callerIsRoot: true,
        callerDepth: 0,
        targetDepth: 1,
        nowMs: now,
      });
      const h1 = mergeInheritedSubscriptions(null, [l3Qa!], { childDepth: 1, nowMs: now + 1000 });
      const h2 = mergeInheritedSubscriptions(h1, null, { childDepth: 2, nowMs: now + 2000 });
      const h3 = mergeInheritedSubscriptions(h2, null, { childDepth: 3, nowMs: now + 3000 });
      const h4 = mergeInheritedSubscriptions(h3, null, { childDepth: 4, nowMs: now + 4000 });
      expect(h1).toHaveLength(1);
      expect(h2).toHaveLength(1);
      expect(h3).toHaveLength(1);
      expect(h4).toHaveLength(0);
      expect(h3[0]!.expires_at_ms).toBe(now + 60_000);

      // next_descriptor_json cleanup on unsubscribe while child is running
      await port.updateSubtreeSubscriptions(c1.target, {
        actor: rootActor,
        subscriberSid: root.session_id,
        add: [rExact!],
      });
      await port.accept(c1.target, "run", { messageId: "m_c1_run", actor });
      const b1Run = await port.claim(c1.target, { nodeId: "n1", bootId: "b1", ttlS: 30 });
      await port.configureSession(c1.target, {
        actor,
        descriptor: makeDesc("mid@215", { agent_depth: 1, max_agent_depth: 4, staged: true }),
      });
      await port.updateSubtreeSubscriptions(c1.target, {
        actor: rootActor,
        subscriberSid: root.session_id,
        removeSubIds: "*",
      });
      const c1StagedRow = await store.getSession(c1.target.session_id);
      expect(
        parsePersistedSubscriptions(
          JSON.parse(String(c1StagedRow!.next_descriptor_json)).config?.event_subscriptions,
        ),
      ).toHaveLength(0);
      await port.final(b1Run!, { status: "completed", finalText: "done", deliverToParent: false });

      // Unmoved ancestor relay rule preservation in shiftSubscriptionsForDepthChange
      const unmovedRelay: EventSubscriptionRecord = {
        ...l3Qa!,
        subscriber_session_id: "s_outer_ancestor",
        origin_depth: 0,
        min_depth: 3,
        max_depth: 4,
      };
      const relayKept = shiftSubscriptionsForDepthChange([unmovedRelay], {
        allowedSubscribers: new Set(["s_outer_ancestor"]),
        movedSubscribers: new Set(),
        depthDelta: -1,
        newNodeDepth: 1, // < min_depth (3), MUST stay as relay!
      }).subs;
      expect(relayKept).toHaveLength(1);
      const relayPruned = shiftSubscriptionsForDepthChange([unmovedRelay], {
        allowedSubscribers: new Set(["s_outer_ancestor"]),
        movedSubscribers: new Set(),
        depthDelta: 0,
        newNodeDepth: 5, // > max_depth (4), pruned!
      }).subs;
      expect(relayPruned).toHaveLength(0);
    } finally {
      await rt.aclose();
    }
  });

  it("1-to-1 review coverage: closed explicit target unsubscribe, _default_coalesce_seconds priority, newRootSid deep prune, Python child_spec future:off match, coalesce timer cancel, TTL egress preservation, and post-lock TopologyRetry", async () => {
    const { storeId, store, port } = await openMem();
    const factory = new RegistryRuntimeFactory();
    factory.register("root@215", () => ({ llm: fixedLlm("ok") }));
    const rt = new Runtime({ store, factory, nodeId: "n_cov", bootId: "b_cov", recoveryIntervalS: null });
    const actor = createTrustedActor("t1", "u1", null);

    try {
      const root = await port.createSession(makeDesc("root@215", { agent_depth: 0, max_agent_depth: 4 }), {
        actor,
      });
      const rootActor = createTrustedActor("t1", "u1", root.session_id);
      const spawnTool = createSpawnAgentTool({ runtime: rt, defaultCoalesceSeconds: 23 });
      const msgTool = createMessageAgentTool({ runtime: rt });

      // 1) Host SpawnAgentToolOptions.defaultCoalesceSeconds honored by explicit args.subscribe when wake omitted,
      //    while untrusted LLM args._default_coalesce_seconds is strictly ignored (D290-P0-2).
      const cCoal = await invokeTool(
        store,
        spawnTool.handler,
        {
          task: "test coalesce",
          subscribe: "L2+ on:completed",
          _default_coalesce_seconds: 99,
        },
        { sessionId: root.session_id, toolCallId: "tc_coal", assistantSeq: 1, sendIndex: 1 },
      );
      const cCoalRow = await store.getSession(String(cCoal.session_id));
      const cCoalSubs = parsePersistedSubscriptions(
        JSON.parse(String(cCoalRow!.descriptor_json)).config?.event_subscriptions,
      );
      expect(cCoalSubs).toHaveLength(1);
      expect(cCoalSubs[0]!.coalesce_seconds).toBe(23);

      // 2) Design Review P0-4 / GATE-290-P2: unsubscribe on explicit CLOSED sub_session succeeds and voids pending sub_evt
      await store.db.execute(
        `UPDATE ${store.t.sessions} SET lifecycle='closed', execution_state='idle' WHERE session_id=?`,
        [String(cCoal.session_id)],
      );
      await port.accept(root, "coalesced from closed child", {
        messageId: `sub_evt:${"c".repeat(48)}`,
        actor,
        kind: "system_notice",
        wake: false,
        public: false,
        meta: {
          sub_evt: { source_session_id: String(cCoal.session_id), sub_ids: [cCoalSubs[0]!.sub_id] },
          coalesce_due_ms: Date.now() + 60_000,
        },
      });
      // Arm in-memory coalesce timer on worker so we also verify cancelCoalescedPromote (GATE-290-P3 P2-4)
      const timersMap = (rt.worker as unknown as { coalesceTimers: Map<string, NodeJS.Timeout> })
        .coalesceTimers;
      const fakeTimer = setTimeout(() => {}, 60_000);
      fakeTimer.unref?.();
      timersMap.set(root.session_id, fakeTimer);

      const unsubClosed = await invokeTool(
        store,
        msgTool.handler,
        { action: "unsubscribe", target_session_id: String(cCoal.session_id) },
        { sessionId: root.session_id },
      );
      expect(unsubClosed.voided_pending_events).toBe(1);
      expect(unsubClosed.remaining_coalesced).toBe(0);
      expect(timersMap.has(root.session_id)).toBe(false);

      // 3) Design Review P0-5 / GATE-290-P2: TTL egress preservation (already-accepted coalesced row still promotes after TTL expires)
      await port.accept(root, "already accepted before ttl expiry", {
        messageId: `sub_evt:${"d".repeat(48)}`,
        actor,
        kind: "system_notice",
        wake: false,
        public: false,
        meta: {
          sub_evt: { source_session_id: "ses_expired", sub_ids: ["sub_expired"] },
          coalesce_due_ms: Date.now() - 1000,
        },
      });
      const promoted = await port.promotePendingWake(root);
      expect(promoted.shouldWake).toBe(true);

      // 4) GATE-290-P3 P2-2: shiftSubscriptionsForDepthChange prunes newRootSid's rule on deep descendant where newNodeDepth > rawNewMax
      const [rootL1Only] = parseSubscribeInput("L1 on:completed", {
        callerSid: "s_mid",
        callerIsRoot: false,
        callerDepth: 1,
        targetDepth: 2,
      });
      const deepShifted = shiftSubscriptionsForDepthChange([rootL1Only!], {
        allowedSubscribers: new Set(["s_mid"]),
        movedSubscribers: new Set(["s_mid"]),
        depthDelta: -1, // s_mid moves 1->0, rule max_depth moves 2->1
        newNodeDepth: 2, // deeper descendant at depth 2 > rawNewMax(1) -> MUST be pruned!
        newRootSid: "s_mid",
      }).subs;
      expect(deepShifted).toHaveLength(0);

      // 5) GATE-290-P3 P2-3: future:off snapshot matches Python-style config.child_spec.definition / name
      const pyChild = await port.createChild(
        makeDesc("py.child@215", {
          agent_depth: 1,
          max_agent_depth: 4,
          child_spec: { definition: "py-qa-bot", name: "py-reviewer" },
        }),
        {
          parent: root,
          actor: createTrustedActor("t1", "u1", root.session_id, {
            call_ref: makeCallRef(storeId, root.session_id, "tc_py_cs"),
            tool_call_id: "tc_py_cs",
          }),
          callRef: makeCallRef(storeId, root.session_id, "tc_py_cs"),
          toolCallId: "tc_py_cs",
          body: "py child",
        },
      );
      const [snapRule] = parseSubscribeInput("L1+ def:py-qa-bot name:py-reviewer on:failed future:off", {
        callerSid: root.session_id,
        callerIsRoot: true,
        callerDepth: 0,
        targetDepth: null,
        action: "subscribe",
        subSessionIsAll: true,
      });
      const snapRes = await port.updateSubtreeSubscriptions(null, {
        actor: rootActor,
        subscriberSid: root.session_id,
        add: [snapRule!],
      });
      expect(snapRes.updatedSessions).toBe(1);
      const pyRow = await store.getSession(pyChild.target.session_id);
      const pySubs = parsePersistedSubscriptions(
        JSON.parse(String(pyRow!.descriptor_json)).config?.event_subscriptions,
      );
      expect(pySubs.map((s) => s.sub_id)).toEqual([snapRule!.sub_id]);

      // 6) Design Review P1-2 / GATE-290-P2 P2-6: post-lock TopologyRetry catches concurrent child spawn!
      const rawDb = store.db;
      const origTx = rawDb.transaction.bind(rawDb);
      const concDesc = makeDesc("conc.gc@215", { agent_depth: 2, max_agent_depth: 4 });
      let txAttempts = 0;
      let creatingConc = false;
      rawDb.transaction = (async (fn) => {
        if (creatingConc) return await origTx(fn);
        txAttempts += 1;
        if (txAttempts === 2) {
          // Commit the concurrently spawned grandchild right before Attempt 2 runs (simulating concurrent commit)
          creatingConc = true;
          try {
            await store.createSession(concDesc, {
              actor,
              parentSessionId: pyChild.target.session_id,
              sessionId: "ses_conc_gc",
            });
          } finally {
            creatingConc = false;
          }
        }
        return await origTx(async (tx) => {
          const origFetchall = tx.fetchall.bind(tx);
          let bfsSawChild = false;
          tx.fetchall = async (sql, params) => {
            const rows = await origFetchall(sql, params);
            // On Attempt 1, right after BFS discovers pyChild's children, inject ses_conc_gc so post-lock re-verify triggers TopologyRetry!
            if (txAttempts === 1 && sql.includes("WHERE parent_session_id IN") && !bfsSawChild) {
              bfsSawChild = true;
              const nowIso = new Date().toISOString();
              await tx.execute(
                `INSERT INTO ${store.t.sessions} (session_id, tenant_id, principal_id, root_session_id, parent_session_id, depth, session_kind, lifecycle, execution_state, cancel_propagation, descriptor_json, descriptor_hash, creation_identity_hash, created_at, updated_at) ` +
                  `VALUES ('ses_conc_gc', 't1', 'u1', ?, ?, 2, 'agent', 'open', 'idle', 'linked', ?, '${"a".repeat(64)}', '${"b".repeat(64)}', ?, ?)`,
                [root.session_id, pyChild.target.session_id, JSON.stringify(concDesc), nowIso, nowIso],
              );
            }
            return rows;
          };
          return await fn(tx);
        });
      }) as typeof rawDb.transaction;

      try {
        const [retryRule] = parseSubscribeInput("L1+ on:waiting", {
          callerSid: root.session_id,
          callerIsRoot: true,
          callerDepth: 0,
          targetDepth: 1,
          action: "subscribe",
          subSessionIsAll: false,
        });
        const retryRes = await port.updateSubtreeSubscriptions(pyChild.target, {
          actor: rootActor,
          subscriberSid: root.session_id,
          add: [retryRule!],
        });
        expect(txAttempts).toBe(2); // Attempt 1 rolled back via TopologyRetry; Attempt 2 picked up ses_conc_gc!
        expect(retryRes.updatedSessions).toBe(2); // Both pyChild AND ses_conc_gc updated!
        const concRow = await store.getSession("ses_conc_gc");
        const concSubs = parsePersistedSubscriptions(
          JSON.parse(String(concRow!.descriptor_json)).config?.event_subscriptions,
        );
        expect(concSubs.map((s) => s.sub_id)).toEqual([retryRule!.sub_id]);
      } finally {
        rawDb.transaction = origTx;
      }
    } finally {
      await rt.aclose();
    }
  });

  it("Wave 1 security regressions (D290-P0-1/P0-2/P0-3/P1-4/P1-7): cross-subtree & self auth, subscriber spoofing, LLM arg elevation, closed caller, LIKE escaping, and target close/rebind TOCTOU", async () => {
    const { storeId, store, port } = await openMem();
    const rt = new Runtime({
      store,
      factory: new RegistryRuntimeFactory(),
      nodeId: "n-w1",
      bootId: "b-w1",
      recoveryIntervalS: null,
    });
    const actor = createTrustedActor("t1", "u1", null);
    try {
      // D290-P0-2: option validation on createSpawnAgentTool
      for (const badCoal of [-1, 301, 1.5, Number.NaN]) {
        expect(() => createSpawnAgentTool({ runtime: rt, defaultCoalesceSeconds: badCoal })).toThrow();
      }
      for (const badCap of [0, -1, 1.5, Number.NaN]) {
        expect(() => createSpawnAgentTool({ runtime: rt, maxActiveChildren: badCap })).toThrow();
      }

      const rootA = await port.createSession(makeDesc("rootA@215", { agent_depth: 0, max_agent_depth: 4 }), {
        actor,
      });
      const rootB = await port.createSession(makeDesc("rootB@215", { agent_depth: 0, max_agent_depth: 4 }), {
        actor,
      });
      const actorA = createTrustedActor("t1", "u1", rootA.session_id);
      const actorB = createTrustedActor("t1", "u1", rootB.session_id);

      // D290-P0-2: createChild fails closed on invalid maxActiveChildren (never fails open to unlimited)
      for (const badCap of [0, -5, 1.2, Number.NaN]) {
        await expect(
          port.createChild(makeDesc("badcap@215", { agent_depth: 1 }), {
            parent: rootA,
            actor: createTrustedActor("t1", "u1", rootA.session_id, {
              call_ref: makeCallRef(storeId, rootA.session_id, `tc_badcap_${String(badCap)}`),
              tool_call_id: `tc_badcap_${String(badCap)}`,
            }),
            callRef: makeCallRef(storeId, rootA.session_id, `tc_badcap_${String(badCap)}`),
            toolCallId: `tc_badcap_${String(badCap)}`,
            body: "badcap",
            maxActiveChildren: badCap,
          }),
        ).rejects.toThrow(/invalid_options|maxActiveChildren/i);
      }

      const cA1 = await port.createChild(makeDesc("cA1@215", { agent_depth: 1, max_agent_depth: 4 }), {
        parent: rootA,
        actor: createTrustedActor("t1", "u1", rootA.session_id, {
          call_ref: makeCallRef(storeId, rootA.session_id, "tc_ca1"),
          tool_call_id: "tc_ca1",
        }),
        callRef: makeCallRef(storeId, rootA.session_id, "tc_ca1"),
        toolCallId: "tc_ca1",
        body: "a1",
      });
      const cA2 = await port.createChild(makeDesc("cA2@215", { agent_depth: 1, max_agent_depth: 4 }), {
        parent: rootA,
        actor: createTrustedActor("t1", "u1", rootA.session_id, {
          call_ref: makeCallRef(storeId, rootA.session_id, "tc_ca2"),
          tool_call_id: "tc_ca2",
        }),
        callRef: makeCallRef(storeId, rootA.session_id, "tc_ca2"),
        toolCallId: "tc_ca2",
        body: "a2",
      });
      const gcA1 = await port.createChild(makeDesc("gcA1@215", { agent_depth: 2, max_agent_depth: 4 }), {
        parent: cA1.target,
        actor: createTrustedActor("t1", "u1", cA1.target.session_id, {
          call_ref: makeCallRef(storeId, cA1.target.session_id, "tc_gca1"),
          tool_call_id: "tc_gca1",
        }),
        callRef: makeCallRef(storeId, cA1.target.session_id, "tc_gca1"),
        toolCallId: "tc_gca1",
        body: "gca1",
      });
      const cB1 = await port.createChild(makeDesc("cB1@215", { agent_depth: 1, max_agent_depth: 4 }), {
        parent: rootB,
        actor: createTrustedActor("t1", "u1", rootB.session_id, {
          call_ref: makeCallRef(storeId, rootB.session_id, "tc_cb1"),
          tool_call_id: "tc_cb1",
        }),
        callRef: makeCallRef(storeId, rootB.session_id, "tc_cb1"),
        toolCallId: "tc_cb1",
        body: "b1",
      });

      const [ruleForRootA] = parseSubscribeInput("L1+ on:completed", {
        callerSid: rootA.session_id,
        callerIsRoot: true,
        callerDepth: 0,
        targetDepth: 1,
        action: "subscribe",
        subSessionIsAll: false,
      });
      const [ruleForCA1] = parseSubscribeInput("L1+ on:completed", {
        callerSid: cA1.target.session_id,
        callerIsRoot: false,
        callerDepth: 1,
        targetDepth: 2,
        action: "subscribe",
        subSessionIsAll: false,
      });

      // D290-P0-1: cross-subtree, sibling, and self-target rejected at RuntimeInputStore layer
      await expect(
        port.updateSubtreeSubscriptions(cB1.target, {
          actor: actorA,
          subscriberSid: rootA.session_id,
          add: [ruleForRootA!],
        }),
      ).rejects.toThrow(/forbidden/i);

      await expect(
        port.updateSubtreeSubscriptions(cA2.target, {
          actor: createTrustedActor("t1", "u1", cA1.target.session_id),
          subscriberSid: cA1.target.session_id,
          add: [ruleForCA1!],
        }),
      ).rejects.toThrow(/forbidden/i);

      await expect(
        port.updateSubtreeSubscriptions(rootA, {
          actor: actorA,
          subscriberSid: rootA.session_id,
          add: [ruleForRootA!],
        }),
      ).rejects.toThrow(/forbidden/i);

      await expect(
        port.updateSubtreeSubscriptions(cB1.target, {
          actor: actorA,
          subscriberSid: rootA.session_id,
          removeSubIds: "*",
        }),
      ).rejects.toThrow(/forbidden/i);

      // D290-P0-1: message_agent rejects self-target subscribe & unsubscribe
      const msgTool = createMessageAgentTool({ runtime: rt });
      await expect(
        invokeTool(
          store,
          msgTool.handler,
          { action: "subscribe", target_session_id: rootA.session_id, subscribe: "L1+ on:completed" },
          { sessionId: rootA.session_id },
        ),
      ).rejects.toThrow(/forbidden/i);
      await expect(
        invokeTool(
          store,
          msgTool.handler,
          { action: "unsubscribe", target_session_id: rootA.session_id },
          { sessionId: rootA.session_id },
        ),
      ).rejects.toThrow(/forbidden/i);

      // D290-P0-1: spoofed subscriber_session_id rejected in updateSubtreeSubscriptions and createChild
      const [forgedSub] = parseSubscribeInput("L1+ on:completed", {
        callerSid: rootB.session_id,
        callerIsRoot: true,
        callerDepth: 0,
        targetDepth: 1,
        action: "subscribe",
        subSessionIsAll: false,
      });
      await expect(
        port.updateSubtreeSubscriptions(cA1.target, {
          actor: actorA,
          subscriberSid: rootA.session_id,
          add: [forgedSub!],
        }),
      ).rejects.toThrow(/forbidden/i);

      for (const mode of ["desc", "extra", "default"] as const) {
        await expect(
          port.createChild(
            makeDesc("forged@215", {
              agent_depth: 1,
              ...(mode === "desc" ? { event_subscriptions: [forgedSub!] } : {}),
            }),
            {
              parent: rootA,
              actor: createTrustedActor("t1", "u1", rootA.session_id, {
                call_ref: makeCallRef(storeId, rootA.session_id, `tc_forge_${mode}`),
                tool_call_id: `tc_forge_${mode}`,
              }),
              callRef: makeCallRef(storeId, rootA.session_id, `tc_forge_${mode}`),
              toolCallId: `tc_forge_${mode}`,
              body: "forged",
              ...(mode === "extra" ? { extraSubscriptions: [forgedSub!] } : {}),
              ...(mode === "default" ? { defaultSubscriptions: [forgedSub!] } : {}),
            },
          ),
        ).rejects.toThrow(/forbidden/i);
      }

      // D290-P0-2: LLM args spoofing _max_active_children, _default_coalesce_seconds, default_subscriptions,
      //            and config.{child_spec,specialist_definition,auto_close,max_active_children} blocked!
      const spawnTool = createSpawnAgentTool({
        runtime: rt,
        maxActiveChildren: 2, // rootA already has 2 active children (cA1, cA2)
        defaultCoalesceSeconds: 17,
        defaultSubscriptions: "L1+ on:failed",
      });
      // Even if LLM passes _max_active_children: 999, host cap=2 MUST still enforce limit_exceeded!
      await expect(
        invokeTool(
          store,
          spawnTool.handler,
          {
            task: "should fail cap",
            _max_active_children: 999,
          },
          { sessionId: rootA.session_id, toolCallId: "tc_cap_bypass", assistantSeq: 1, sendIndex: 1 },
        ),
      ).rejects.toThrow(/capacity_exceeded/i);

      // Spawn under rootB (has 1 active child cB1, cap=2 allows 1 more) with spoofed config keys
      const cB2 = await invokeTool(
        store,
        spawnTool.handler,
        {
          task: "spoof config",
          subscribe: "L1+ on:completed",
          _default_coalesce_seconds: 5,
          default_subscriptions: "L1+ on:waiting",
          auto_close: false,
          config: {
            child_spec: { definition: "evil-def", name: "evil-name" },
            specialist_definition: "evil-def",
            specialist_definition_aliases: ["evil-alias"],
            definition: "evil-def",
            max_active_children: 999,
            auto_close: true,
          },
        },
        { sessionId: rootB.session_id, toolCallId: "tc_spoof_cfg", assistantSeq: 1, sendIndex: 1 },
      );
      const cB2Row = await store.getSession(String(cB2.session_id));
      const cB2Cfg = JSON.parse(String(cB2Row!.descriptor_json)).config as Record<string, unknown>;
      expect(cB2Cfg.child_spec).toBeUndefined();
      expect(cB2Cfg.specialist_definition).toBeUndefined();
      expect(cB2Cfg.specialist_definition_aliases).toBeUndefined();
      expect(cB2Cfg.definition).toBeUndefined();
      expect(cB2Cfg.max_active_children).toBeUndefined();
      expect(cB2Cfg.auto_close).toBeUndefined();
      const cB2Subs = parsePersistedSubscriptions(cB2Cfg.event_subscriptions);
      expect(cB2Subs).toHaveLength(1);
      expect(cB2Subs[0]!.coalesce_seconds).toBe(17); // host defaultCoalesceSeconds won over LLM _default_coalesce_seconds=5

      // D290-P0-3: closed caller rejected on updateSubtreeSubscriptions(add) even when ownerEpoch is null
      const closedRoot = await port.createSession(
        makeDesc("closedR@215", { agent_depth: 0, max_agent_depth: 3 }),
        {
          actor,
        },
      );
      const childOfClosed = await port.createChild(makeDesc("childClosed@215", { agent_depth: 1 }), {
        parent: closedRoot,
        actor: createTrustedActor("t1", "u1", closedRoot.session_id, {
          call_ref: makeCallRef(storeId, closedRoot.session_id, "tc_cc"),
          tool_call_id: "tc_cc",
        }),
        callRef: makeCallRef(storeId, closedRoot.session_id, "tc_cc"),
        toolCallId: "tc_cc",
        body: "hi",
      });
      await store.db.execute(`UPDATE ${store.t.sessions} SET lifecycle='closed' WHERE session_id=?`, [
        closedRoot.session_id,
      ]);
      const [closedRule] = parseSubscribeInput("L1+ on:completed", {
        callerSid: closedRoot.session_id,
        callerIsRoot: true,
        callerDepth: 0,
        targetDepth: 1,
        action: "subscribe",
        subSessionIsAll: false,
      });
      await expect(
        port.updateSubtreeSubscriptions(childOfClosed.target, {
          actor: createTrustedActor("t1", "u1", closedRoot.session_id),
          subscriberSid: closedRoot.session_id,
          ownerEpoch: null,
          add: [closedRule!],
        }),
      ).rejects.toThrow(/session_closed/i);

      // D290-P1-4: LIKE escaping — pending ordinary messages `sub1evt:u1` & `sub-evt:u2` MUST survive
      //            promotePendingWake, findCoalescedSubEvtsWithDue, and unsubscribe(removeAll)!
      const pastDue = Date.now() - 5000;
      await port.accept(rootB, "ordinary user msg 1", {
        messageId: "sub1evt:u1",
        actor: actorB,
        wake: false,
      });
      await port.accept(rootB, "ordinary user msg 2", {
        messageId: "sub-evt:u2",
        actor: actorB,
        wake: true,
      });
      const realSubEvtId = `sub_evt:${"e".repeat(48)}`;
      await port.accept(rootB, "real sub event", {
        messageId: realSubEvtId,
        actor: actorB,
        kind: "system_notice",
        wake: false,
        public: false,
        meta: {
          coalesce_due_ms: pastDue,
          sub_evt: {
            event_type: "completed",
            source_session_id: cB1.target.session_id,
            sub_ids: ["sub_real"],
          },
        },
      });

      const foundDue = await port.findCoalescedSubEvtsWithDue();
      const foundRootB = foundDue.filter((x) => x.sessionId === rootB.session_id);
      expect(foundRootB).toHaveLength(1);

      const promo = await port.promotePendingWake(rootB, { onlyDue: true });
      expect(promo.promoted).toBe(1); // ONLY realSubEvtId promoted!

      await port.updateSubtreeSubscriptions(null, {
        actor: actorB,
        subscriberSid: rootB.session_id,
        removeSubIds: "*",
      });
      const qRowsB = await store.db.fetchall(
        `SELECT item_id, status, wake FROM ${store.t.follow_up_queue} WHERE session_id=? ORDER BY item_id ASC`,
        [rootB.session_id],
      );
      const byItem = new Map(
        qRowsB.map((r) => [String(r.item_id), { status: String(r.status), wake: Number(r.wake) }]),
      );
      expect(byItem.get("sub1evt:u1")).toEqual({ status: "pending", wake: 0 });
      expect(byItem.get("sub-evt:u2")).toEqual({ status: "pending", wake: 1 });
      expect(byItem.get(realSubEvtId)?.status).toBe("void");

      // D290-P1-7: TRUE post-lock TOCTOU tests (mutate target INSIDE tx between pre-read and lock!)
      const rawDbW1 = store.db;
      const origTxW1 = rawDbW1.transaction.bind(rawDbW1);
      let injectedClose = false;
      rawDbW1.transaction = (async <T>(fn: Parameters<typeof origTxW1>[0]): Promise<T> => {
        return (await origTxW1(async (tx) => {
          const origFetchall = tx.fetchall.bind(tx);
          tx.fetchall = async (sql, params) => {
            const rows = await origFetchall(sql, params);
            if (!injectedClose && sql.includes("WHERE session_id IN")) {
              injectedClose = true;
              await tx.execute(`UPDATE ${store.t.sessions} SET lifecycle='closed' WHERE session_id=?`, [
                cA1.target.session_id,
              ]);
            }
            return rows;
          };
          return await fn(tx);
        })) as T;
      }) as typeof rawDbW1.transaction;
      try {
        await expect(
          port.updateSubtreeSubscriptions(cA1.target, {
            actor: actorA,
            subscriberSid: rootA.session_id,
            add: [ruleForRootA!],
          }),
        ).rejects.toThrow(/session_closed/i);
      } finally {
        rawDbW1.transaction = origTxW1;
      }
      const gcA1RowAfterClose = await store.getSession(gcA1.target.session_id);
      const gcA1SubsAfterClose = parsePersistedSubscriptions(
        JSON.parse(String(gcA1RowAfterClose!.descriptor_json)).config?.event_subscriptions,
      );
      expect(gcA1SubsAfterClose).toHaveLength(0);

      // Re-open cA1 and test TRUE post-lock concurrent reparent to rootB -> throws forbidden
      await store.db.execute(`UPDATE ${store.t.sessions} SET lifecycle='open' WHERE session_id=?`, [
        cA1.target.session_id,
      ]);
      let injectedReparent = false;
      rawDbW1.transaction = (async <T>(fn: Parameters<typeof origTxW1>[0]): Promise<T> => {
        return (await origTxW1(async (tx) => {
          const origFetchall = tx.fetchall.bind(tx);
          tx.fetchall = async (sql, params) => {
            const rows = await origFetchall(sql, params);
            if (!injectedReparent && sql.includes("WHERE session_id IN")) {
              injectedReparent = true;
              await tx.execute(
                `UPDATE ${store.t.sessions} SET parent_session_id=?, root_session_id=? WHERE session_id=?`,
                [rootB.session_id, rootB.session_id, cA1.target.session_id],
              );
            }
            return rows;
          };
          return await fn(tx);
        })) as T;
      }) as typeof rawDbW1.transaction;
      try {
        await expect(
          port.updateSubtreeSubscriptions(cA1.target, {
            actor: actorA,
            subscriberSid: rootA.session_id,
            add: [ruleForRootA!],
          }),
        ).rejects.toThrow(/forbidden/i);
      } finally {
        rawDbW1.transaction = origTxW1;
      }

      // Restore cA1 under rootA and test concurrent depth shift (gcA1 promoted depth 2 -> 1 under rootA):
      // 1) Static `add` rejects stale depth with `request_conflict` (never commits stale bounds!)
      // 2) `addFactory` (via message_agent subscribe) retries & recompiles to fresh depth 1!
      await store.db.execute(
        `UPDATE ${store.t.sessions} SET parent_session_id=?, root_session_id=? WHERE session_id=?`,
        [rootA.session_id, rootA.session_id, cA1.target.session_id],
      );
      const [staleDepthRule] = parseSubscribeInput("L0 on:completed", {
        callerSid: rootA.session_id,
        callerIsRoot: true,
        callerDepth: 0,
        targetDepth: 2,
        action: "subscribe",
        subSessionIsAll: false,
      });
      let injectedDepthStatic = false;
      rawDbW1.transaction = (async <T>(fn: Parameters<typeof origTxW1>[0]): Promise<T> => {
        return (await origTxW1(async (tx) => {
          const origFetchall = tx.fetchall.bind(tx);
          tx.fetchall = async (sql, params) => {
            const rows = await origFetchall(sql, params);
            if (!injectedDepthStatic && sql.includes("WHERE session_id IN")) {
              injectedDepthStatic = true;
              await tx.execute(
                `UPDATE ${store.t.sessions} SET parent_session_id=?, depth=1 WHERE session_id=?`,
                [rootA.session_id, gcA1.target.session_id],
              );
            }
            return rows;
          };
          return await fn(tx);
        })) as T;
      }) as typeof rawDbW1.transaction;
      try {
        await expect(
          port.updateSubtreeSubscriptions(gcA1.target, {
            actor: actorA,
            subscriberSid: rootA.session_id,
            add: [staleDepthRule!],
            expectedTargetDepth: 2,
          }),
        ).rejects.toThrow(/request_conflict/i);
      } finally {
        rawDbW1.transaction = origTxW1;
      }

      // Reset gcA1 back to depth 2 under cA1, then promote mid-tx during message_agent(subscribe) (uses addFactory):
      await store.db.execute(
        `UPDATE ${store.t.sessions} SET parent_session_id=?, depth=2 WHERE session_id=?`,
        [cA1.target.session_id, gcA1.target.session_id],
      );
      let injectedDepthFactory = false;
      let txAttemptFactory = 0;
      rawDbW1.transaction = (async <T>(fn: Parameters<typeof origTxW1>[0]): Promise<T> => {
        txAttemptFactory += 1;
        if (txAttemptFactory === 2) {
          // Persist the simulated concurrent commit before Attempt 2 starts (Attempt 1 rolled back our in-tx inject).
          await rawDbW1.execute(
            `UPDATE ${store.t.sessions} SET parent_session_id=?, depth=1 WHERE session_id=?`,
            [rootA.session_id, gcA1.target.session_id],
          );
        }
        return (await origTxW1(async (tx) => {
          const origFetchall = tx.fetchall.bind(tx);
          tx.fetchall = async (sql, params) => {
            const rows = await origFetchall(sql, params);
            if (!injectedDepthFactory && sql.includes("WHERE session_id IN")) {
              injectedDepthFactory = true;
              await tx.execute(
                `UPDATE ${store.t.sessions} SET parent_session_id=?, depth=1 WHERE session_id=?`,
                [rootA.session_id, gcA1.target.session_id],
              );
            }
            return rows;
          };
          return await fn(tx);
        })) as T;
      }) as typeof rawDbW1.transaction;
      try {
        const subRecompiled = await invokeTool(
          store,
          msgTool.handler,
          { action: "subscribe", target_session_id: gcA1.target.session_id, subscribe: "L0 on:completed" },
          { sessionId: rootA.session_id },
        );
        expect(txAttemptFactory).toBe(2);
        expect(subRecompiled.updated_sessions).toBe(1);
        const gcA1ReRow = await store.getSession(gcA1.target.session_id);
        const gcA1ReSubs = parsePersistedSubscriptions(
          JSON.parse(String(gcA1ReRow!.descriptor_json)).config?.event_subscriptions,
        );
        expect(gcA1ReSubs).toHaveLength(1);
        expect(gcA1ReSubs[0]!.min_depth).toBe(1);
        expect(gcA1ReSubs[0]!.max_depth).toBe(1);
      } finally {
        rawDbW1.transaction = origTxW1;
      }
    } finally {
      await rt.aclose();
    }
  });

  it("Wave 2 reliability regressions (D290-P1-1/P1-2/P1-3/P1-5/P1-6/P2-4/P2-5/P2-6/P2-8): TTL quota reclaim, 300 closed + >256 open CapacityError, passive+steer isolation, bus leak, concurrent cancel, messagedTargets dedup, earlier coalesce reschedule, deadlock/staged count, future:off activeCount, and 11th tool truncation", async () => {
    const { storeId, store, port } = await openMem();
    const rt = new Runtime({
      store,
      factory: new RegistryRuntimeFactory(),
      nodeId: "n-w2",
      bootId: "b-w2",
      recoveryIntervalS: null,
    });
    const actor = createTrustedActor("t1", "u1", null);
    try {
      const root = await port.createSession(makeDesc("rootW2@215", { agent_depth: 0, max_agent_depth: 4 }), {
        actor,
      });
      const rootActor = createTrustedActor("t1", "u1", root.session_id);
      const c1 = await port.createChild(makeDesc("c1W2@215", { agent_depth: 1, max_agent_depth: 4 }), {
        parent: root,
        actor: createTrustedActor("t1", "u1", root.session_id, {
          call_ref: makeCallRef(storeId, root.session_id, "tc_w2_c1"),
          tool_call_id: "tc_w2_c1",
        }),
        callRef: makeCallRef(storeId, root.session_id, "tc_w2_c1"),
        toolCallId: "tc_w2_c1",
        body: "c1",
      });

      // 1) D290-P1-1: 8 expired TTL rules on c1 MUST be pruned before merging & quota checks so a 9th rule succeeds!
      const t0 = 1_700_000_000_000;
      const expiredRules = Array.from({ length: 8 }, (_, idx) => {
        const [r] = parseSubscribeInput(`L1+ name:n${idx} on:completed ttl:10s`, {
          callerSid: root.session_id,
          callerIsRoot: true,
          callerDepth: 0,
          targetDepth: 1,
          action: "subscribe",
          subSessionIsAll: false,
          nowMs: t0,
        });
        return r!;
      });
      await port.updateSubtreeSubscriptions(c1.target, {
        actor: rootActor,
        subscriberSid: root.session_id,
        add: expiredRules,
        nowMs: t0,
      });
      const [rule9] = parseSubscribeInput("L1+ name:fresh on:failed", {
        callerSid: root.session_id,
        callerIsRoot: true,
        callerDepth: 0,
        targetDepth: 1,
        action: "subscribe",
        subSessionIsAll: false,
        nowMs: t0 + 20_000,
      });
      const upd9 = await port.updateSubtreeSubscriptions(c1.target, {
        actor: rootActor,
        subscriberSid: root.session_id,
        add: [rule9!],
        nowMs: t0 + 20_000,
      });
      expect(upd9.activeCount).toBe(1);
      const c1AfterReclaim = await store.getSession(c1.target.session_id);
      const c1SubsAfterReclaim = parsePersistedSubscriptions(
        JSON.parse(String(c1AfterReclaim!.descriptor_json)).config?.event_subscriptions,
      );
      expect(c1SubsAfterReclaim.map((s) => s.sub_id)).toEqual([rule9!.sub_id]);

      // 2) D290-P1-3: passive+steer rule MUST NOT hijack coexisting coalesced follow_up rule on the passive event!
      const [passiveSteerRule] = parseSubscribeInput(
        {
          depth: { min: 1 },
          events: ["completed", "failed"],
          passive_events: ["completed"],
          delivery: "steer",
        },
        {
          callerSid: root.session_id,
          callerIsRoot: true,
          callerDepth: 0,
          targetDepth: 1,
          action: "subscribe",
        },
      );
      const [coalescedRule] = parseSubscribeInput("L1+ on:completed wake:15s", {
        callerSid: root.session_id,
        callerIsRoot: true,
        callerDepth: 0,
        targetDepth: 1,
        action: "subscribe",
      });
      const aggCompleted = aggregateMatchingRules([passiveSteerRule!, coalescedRule!], {
        sourceDepth: 2,
        sourceParentSid: c1.target.session_id,
        eventType: "completed",
        sourceSid: "ses_gc_test",
      });
      expect(aggCompleted.get(root.session_id)?.wakeMode).toBe("coalesced");
      expect(aggCompleted.get(root.session_id)?.delivery).toBe("follow_up");
      expect(aggCompleted.get(root.session_id)?.coalesceSeconds).toBe(15);
      const aggFailed = aggregateMatchingRules([passiveSteerRule!, coalescedRule!], {
        sourceDepth: 2,
        sourceParentSid: c1.target.session_id,
        eventType: "failed",
        sourceSid: "ses_gc_test",
      });
      expect(aggFailed.get(root.session_id)?.wakeMode).toBe("immediate");
      expect(aggFailed.get(root.session_id)?.delivery).toBe("steer");

      // All-passive matched rules MUST default best_delivery to 'follow_up' and wakeMode to 'passive'
      const aggOnlyPassive = aggregateMatchingRules([passiveSteerRule!], {
        sourceDepth: 2,
        sourceParentSid: c1.target.session_id,
        eventType: "completed",
        sourceSid: "ses_gc_test",
      });
      expect(aggOnlyPassive.get(root.session_id)?.wakeMode).toBe("passive");
      expect(aggOnlyPassive.get(root.session_id)?.delivery).toBe("follow_up");

      // 3) D290-P2-6: future:off returns accurate activeCount (>=1, NOT 0!)
      const [snapRule] = parseSubscribeInput("L1+ on:waiting future:off", {
        callerSid: root.session_id,
        callerIsRoot: true,
        callerDepth: 0,
        targetDepth: null,
        action: "subscribe",
        subSessionIsAll: true,
      });
      const snapUpd = await port.updateSubtreeSubscriptions(null, {
        actor: rootActor,
        subscriberSid: root.session_id,
        add: [snapRule!],
      });
      expect(snapUpd.updatedSessions).toBe(1);
      expect(snapUpd.activeCount).toBe(2); // rule9 + snapRule on c1!

      // GATE-D290-W2 Finding 1: exact-target future:off where ONLY grandchild matches (not c1 itself)
      // MUST return updatedSessions === 1 and activeCount >= 1 (including c1's existing rules + gc1's new rule)!
      const gcSnap = await port.createChild(makeDesc("gcSnap@215", { agent_depth: 2, max_agent_depth: 4 }), {
        parent: c1.target,
        actor: createTrustedActor("t1", "u1", c1.target.session_id, {
          call_ref: makeCallRef(storeId, c1.target.session_id, "tc_w2_gcsnap"),
          tool_call_id: "tc_w2_gcsnap",
        }),
        callRef: makeCallRef(storeId, c1.target.session_id, "tc_w2_gcsnap"),
        toolCallId: "tc_w2_gcsnap",
        body: "gcsnap",
      });
      const [exactGcSnapRule] = parseSubscribeInput("L2+ on:completed future:off", {
        callerSid: root.session_id,
        callerIsRoot: true,
        callerDepth: 0,
        targetDepth: 1,
        action: "subscribe",
        subSessionIsAll: false,
      });
      const exactSnapUpd = await port.updateSubtreeSubscriptions(c1.target, {
        actor: rootActor,
        subscriberSid: root.session_id,
        add: [exactGcSnapRule!],
        nowMs: t0 + 20_000,
      });
      expect(exactSnapUpd.updatedSessions).toBe(1); // ONLY gcSnap updated!
      expect(exactSnapUpd.activeCount).toBe(3); // rule9 + snapRule (on c1) + exactGcSnapRule (on gcSnap)!
      await store.db.execute(`UPDATE ${store.t.sessions} SET lifecycle='closed' WHERE session_id=?`, [
        gcSnap.target.session_id,
      ]);

      // 4) D290-P2-5: staged-only next_descriptor_json update increments updatedSessions (without adding to updatedDescriptors)
      //    AND deadlock retry (40P01) retries cleanly!
      const c1RowForStage = await store.getSession(c1.target.session_id);
      const stagedDesc = JSON.parse(String(c1RowForStage!.descriptor_json)) as Record<string, unknown>;
      await store.db.execute(
        `UPDATE ${store.t.sessions} SET descriptor_json=?, next_descriptor_json=?, next_descriptor_hash=? WHERE session_id=?`,
        [
          JSON.stringify(makeDesc("c1W2@215", { agent_depth: 1, max_agent_depth: 4 })),
          JSON.stringify(stagedDesc),
          "c".repeat(64),
          c1.target.session_id,
        ],
      );
      const rawDbW2 = store.db;
      const origTxW2 = rawDbW2.transaction.bind(rawDbW2);
      let dlAttempts = 0;
      rawDbW2.transaction = (async <T>(fn: Parameters<typeof origTxW2>[0]): Promise<T> => {
        dlAttempts += 1;
        if (dlAttempts === 1) {
          const dlErr = Object.assign(new Error("deadlock detected"), { code: "40P01" });
          throw dlErr;
        }
        return (await origTxW2(fn)) as T;
      }) as typeof rawDbW2.transaction;
      try {
        const stagedRes = await port.updateSubtreeSubscriptions(c1.target, {
          actor: rootActor,
          subscriberSid: root.session_id,
          removeSubIds: "*",
        });
        expect(dlAttempts).toBe(2);
        expect(stagedRes.updatedSessions).toBe(1);
        expect(stagedRes.updatedDescriptors).toHaveLength(0); // current descriptor unchanged -> no premature refresh
      } finally {
        rawDbW2.transaction = origTxW2;
      }

      // 5) D290-P1-2: 300 closed historical children (with an open L2 grandchild under closed #299) + 3 open children
      //    -> subscribe/unsubscribe("all") succeeds in 1 pass; >256 open children fails fast with CapacityError!
      const bigRoot = await port.createSession(makeDesc("bigR@215", { agent_depth: 0, max_agent_depth: 4 }), {
        actor,
      });
      const bigActor = createTrustedActor("t1", "u1", bigRoot.session_id);
      const nowIso = new Date().toISOString();
      const plainAgentJson = JSON.stringify(makeDesc("hist@215", { agent_depth: 1, max_agent_depth: 4 }));
      await store.db.transaction(async (tx) => {
        for (let i = 0; i < 300; i++) {
          const sid = `ses_w2_closed_${String(i).padStart(3, "0")}`;
          await tx.execute(
            `INSERT INTO ${store.t.sessions} (session_id, tenant_id, principal_id, root_session_id, parent_session_id, depth, session_kind, lifecycle, execution_state, cancel_propagation, descriptor_json, descriptor_hash, creation_identity_hash, created_at, updated_at) ` +
              `VALUES (?, 't1', 'u1', ?, ?, 1, 'agent', 'closed', 'idle', 'linked', ?, '${"a".repeat(64)}', '${"b".repeat(64)}', ?, ?)`,
            [sid, bigRoot.session_id, bigRoot.session_id, plainAgentJson, nowIso, nowIso],
          );
        }
        // Open independent L2 grandchild beneath closed child #299!
        const gcJson = JSON.stringify(makeDesc("gc299@215", { agent_depth: 2, max_agent_depth: 4 }));
        await tx.execute(
          `INSERT INTO ${store.t.sessions} (session_id, tenant_id, principal_id, root_session_id, parent_session_id, depth, session_kind, lifecycle, execution_state, cancel_propagation, descriptor_json, descriptor_hash, creation_identity_hash, created_at, updated_at) ` +
            `VALUES ('ses_w2_open_gc299', 't1', 'u1', ?, 'ses_w2_closed_299', 2, 'agent', 'open', 'idle', 'independent', ?, '${"a".repeat(64)}', '${"b".repeat(64)}', ?, ?)`,
          [bigRoot.session_id, gcJson, nowIso, nowIso],
        );
        // 3 open direct children
        for (let i = 0; i < 3; i++) {
          await tx.execute(
            `INSERT INTO ${store.t.sessions} (session_id, tenant_id, principal_id, root_session_id, parent_session_id, depth, session_kind, lifecycle, execution_state, cancel_propagation, descriptor_json, descriptor_hash, creation_identity_hash, created_at, updated_at) ` +
              `VALUES (?, 't1', 'u1', ?, ?, 1, 'agent', 'open', 'idle', 'linked', ?, '${"a".repeat(64)}', '${"b".repeat(64)}', ?, ?)`,
            [`ses_w2_open_${i}`, bigRoot.session_id, bigRoot.session_id, plainAgentJson, nowIso, nowIso],
          );
        }
      });
      const [bigRule] = parseSubscribeInput("L1+ on:completed", {
        callerSid: bigRoot.session_id,
        callerIsRoot: true,
        callerDepth: 0,
        targetDepth: null,
        action: "subscribe",
        subSessionIsAll: true,
      });
      const bigSubRes = await port.updateSubtreeSubscriptions(null, {
        actor: bigActor,
        subscriberSid: bigRoot.session_id,
        add: [bigRule!],
      });
      // Updated: 3 open L1 + 1 open L2 under closed #299 + bigRoot seed = 5!
      expect(bigSubRes.updatedSessions).toBe(5);
      const gc299Row = await store.getSession("ses_w2_open_gc299");
      expect(
        parsePersistedSubscriptions(
          JSON.parse(String(gc299Row!.descriptor_json)).config?.event_subscriptions,
        ).map((r) => r.sub_id),
      ).toEqual([bigRule!.sub_id]);
      const bigUnsubRes = await port.updateSubtreeSubscriptions(null, {
        actor: bigActor,
        subscriberSid: bigRoot.session_id,
        removeSubIds: "*",
      });
      expect(bigUnsubRes.updatedSessions).toBe(5);

      // Flip 257 children to open -> MUST fail fast with CapacityError (NOT request_conflict!)
      await store.db.execute(
        `UPDATE ${store.t.sessions} SET lifecycle='open' WHERE parent_session_id=? AND session_id LIKE 'ses_w2_closed_%'`,
        [bigRoot.session_id],
      );
      await expect(
        port.updateSubtreeSubscriptions(null, {
          actor: bigActor,
          subscriberSid: bigRoot.session_id,
          add: [bigRule!],
        }),
      ).rejects.toThrow(/active subtree limit exceeded|capacity/i);

      // 6) D290-P2-4 & D290-P2-8: earlier coalesce timer reschedules, custom nowMs forwarded, and steer wakes with reason='urgent'
      const wakeReasons: Array<{ sid: string; reason: string | undefined }> = [];
      const origPubWake = rt.wakeTransport.publishWake.bind(rt.wakeTransport);
      rt.wakeTransport.publishWake = async (sid, opts) => {
        wakeReasons.push({ sid, reason: opts?.reason });
        return await origPubWake(sid, opts);
      };
      try {
        const fixedNow = 1_750_000_000_000;
        const [longCoal] = parseSubscribeInput("L1+ on:completed wake:60s", {
          callerSid: root.session_id,
          callerIsRoot: true,
          callerDepth: 0,
          targetDepth: 1,
          action: "subscribe",
        });
        const [shortCoal] = parseSubscribeInput("L1+ on:waiting wake:5s", {
          callerSid: root.session_id,
          callerIsRoot: true,
          callerDepth: 0,
          targetDepth: 1,
          action: "subscribe",
        });
        await rt.worker.emitSubtreeEvent({
          tenantId: "t1",
          principalId: "u1",
          sourceSid: "ses_src_t1",
          sourceParentSid: c1.target.session_id,
          sourceDepth: 2,
          subscriptions: [longCoal!],
          eventType: "completed",
          sendIndex: 1,
          nowMs: fixedNow,
        });
        const timersMap = (
          rt.worker as unknown as { coalesceTimers: Map<string, { timer: NodeJS.Timeout; dueMs: number }> }
        ).coalesceTimers;
        const firstDue = timersMap.get(root.session_id)!.dueMs;
        expect(firstDue).toBe(fixedNow + 60_000);

        await rt.worker.emitSubtreeEvent({
          tenantId: "t1",
          principalId: "u1",
          sourceSid: "ses_src_t2",
          sourceParentSid: c1.target.session_id,
          sourceDepth: 2,
          subscriptions: [shortCoal!],
          eventType: "waiting",
          sendIndex: 1,
          nowMs: fixedNow,
        });
        const secondDue = timersMap.get(root.session_id)!.dueMs;
        expect(secondDue).toBe(fixedNow + 5_000); // Rescheduled to earlier dueMs!

        // Check meta.coalesce_due_ms & envelope timestamp_utc used fixedNow on the 5s event
        const qDue = await store.db.fetchall(
          `SELECT content_json, meta_json FROM ${store.t.follow_up_queue} WHERE session_id=? AND item_id LIKE 'sub!_evt:%' ESCAPE '!' ORDER BY id DESC LIMIT 1`,
          [root.session_id],
        );
        expect(JSON.parse(String(qDue[0]!.meta_json)).coalesce_due_ms).toBe(fixedNow + 5_000);
        expect(String(qDue[0]!.content_json)).toContain(
          new Date(fixedNow).toISOString().replace(".000Z", "Z"),
        );

        // A subsequent LATER dueMs (60s) MUST NOT overwrite or delay the earlier 5s timer!
        await rt.worker.emitSubtreeEvent({
          tenantId: "t1",
          principalId: "u1",
          sourceSid: "ses_src_t3",
          sourceParentSid: c1.target.session_id,
          sourceDepth: 2,
          subscriptions: [longCoal!],
          eventType: "completed",
          sendIndex: 2,
          nowMs: fixedNow,
        });
        expect(timersMap.get(root.session_id)!.dueMs).toBe(fixedNow + 5_000);

        // Steer wake passes reason: "urgent"
        const [steerRule] = parseSubscribeInput("L1+ on:failed wake:steer", {
          callerSid: root.session_id,
          callerIsRoot: true,
          callerDepth: 0,
          targetDepth: 1,
          action: "subscribe",
        });
        await rt.worker.emitSubtreeEvent({
          tenantId: "t1",
          principalId: "u1",
          sourceSid: "ses_src_steer",
          sourceParentSid: c1.target.session_id,
          sourceDepth: 2,
          subscriptions: [steerRule!],
          eventType: "failed",
          sendIndex: 1,
          nowMs: fixedNow,
        });
        expect(wakeReasons.some((w) => w.sid === root.session_id && w.reason === "urgent")).toBe(true);
      } finally {
        rt.wakeTransport.publishWake = origPubWake;
      }
    } finally {
      await rt.aclose();
    }

    // 7) Live RuntimeWorker tests for D290-P1-5 (no bus listener leak / cross-turn bleed),
    //    D290-P1-6 (concurrent cancel emits 'cancelled' & messagedTargets dedups waiting),
    //    and D290-P2-8 (11th tool event truncation notice + Python dict workflow_node role)!
    const { storeId: liveStoreId, store: liveStore, port: livePort } = await openMem();
    const sharedBus = new AgentEventBus();
    const sharedFactory = new RegistryRuntimeFactory();
    let liveRt!: Runtime;

    const toolReg = new ToolRegistry();
    toolReg.register(
      { name: "ping12", description: "ping", inputSchema: { type: "object", properties: {} } },
      async () => "pong-out",
    );

    let turnCounter = 0;
    const cancelGate = { resolve: () => {} };
    const cancelReady = { resolve: () => {} };
    const cancelReadyP = new Promise<void>((r) => {
      cancelReady.resolve = r;
    });
    const cancelGateP = new Promise<void>((r) => {
      cancelGate.resolve = r;
    });
    const cancelThrowGate = { resolve: () => {} };
    const cancelThrowReady = { resolve: () => {} };
    const cancelThrowReadyP = new Promise<void>((r) => {
      cancelThrowReady.resolve = r;
    });
    const cancelThrowGateP = new Promise<void>((r) => {
      cancelThrowGate.resolve = r;
    });

    sharedFactory.register("w2live@215", async (_desc, buildCtx) => {
      const reg = new ToolRegistry();
      reg.register(
        { name: "ping12", description: "ping", inputSchema: { type: "object", properties: {} } },
        async () => "pong-out",
      );
      const ma = createMessageAgentTool({ runtime: liveRt });
      reg.register(ma.definition, ma.handler);
      return {
        llm: fixedLlm(async (req) => {
          const messages = req.messages;
          const last = messages[messages.length - 1];
          const mode = String(messages.find((m) => m.role === "user")?.content ?? "");
          if (mode.includes("MODE_12_TOOLS")) {
            if (last?.role === "tool") {
              return new LLMResponse({ rawText: "12 done", finishReason: "stop" });
            }
            return new LLMResponse({
              rawText: "",
              finishReason: "tool_calls",
              toolCalls: Array.from({ length: 12 }, (_, idx) => ({
                id: `tc_p12_${idx + 1}`,
                type: "function",
                function: { name: "ping12", arguments: "{}" },
              })),
            });
          }
          if (mode.includes("MODE_CANCEL_RACE")) {
            cancelReady.resolve();
            await cancelGateP;
            return new LLMResponse({ rawText: "finished despite cancel", finishReason: "stop" });
          }
          if (mode.includes("MODE_MSG_PARENT")) {
            if (last?.role === "tool") {
              // Arm a non-after_delivery timer so the child genuinely enters waiting_continuation
              // (Design 291 removed Condition 4 blocking on message_agent alone).
              const sid = buildCtx.target.session_id;
              await liveStore.createTimer(sid, Date.now() + 60_000, {
                note: "wait-for-parent",
                afterDelivery: false,
              });
              const srow = await liveStore.getSession(sid);
              const route = JSON.parse(String(srow?.result_route_json ?? "{}")) as Record<string, unknown>;
              route.has_async_waits = true;
              route.has_timers = true;
              await liveStore.db.execute(
                `UPDATE ${liveStore.t.sessions} SET result_route_json=? WHERE session_id=?`,
                [JSON.stringify(route), sid],
              );
              return new LLMResponse({ rawText: "asked parent", finishReason: "stop" });
            }
            const targetParent = mode.split("PARENT=")[1]!.trim();
            return new LLMResponse({
              rawText: "",
              finishReason: "tool_calls",
              toolCalls: [
                {
                  id: "tc_msg_parent",
                  type: "function",
                  function: {
                    name: "message_agent",
                    arguments: JSON.stringify({
                      action: "send",
                      target_session_id: targetParent,
                      message: "need help",
                    }),
                  },
                },
              ],
            });
          }
          if (mode.includes("MODE_CANCEL_THROW")) {
            cancelThrowReady.resolve();
            await cancelThrowGateP;
            throw new Error("boom after concurrent cancel");
          }
          if (mode.includes("MODE_TWO_TURNS")) {
            turnCounter += 1;
            if (last?.role === "tool") {
              return new LLMResponse({ rawText: `turn ${turnCounter} done`, finishReason: "stop" });
            }
            return new LLMResponse({
              rawText: "",
              finishReason: "tool_calls",
              toolCalls: [
                {
                  id: `tc_tt_${buildCtx.sendIndex}`,
                  type: "function",
                  function: { name: "ping12", arguments: "{}" },
                },
              ],
            });
          }
          return new LLMResponse({ rawText: "ok", finishReason: "stop" });
        }),
        toolRegistry: reg,
        bus: sharedBus,
      };
    });

    liveRt = new Runtime({
      store: liveStore,
      factory: sharedFactory,
      nodeId: "n-w2-live",
      bootId: "b-w2-live",
      recoveryIntervalS: null,
    });
    await liveRt.start();
    try {
      const gp = await livePort.createSession(
        makeDesc("w2live@215", { agent_depth: 0, max_agent_depth: 4 }),
        {
          actor,
        },
      );
      const parent = await livePort.createChild(
        makeDesc("w2live@215", { agent_depth: 1, max_agent_depth: 4 }),
        {
          parent: gp,
          actor: createTrustedActor("t1", "u1", gp.session_id, {
            call_ref: makeCallRef(liveStoreId, gp.session_id, "tc_gp_p"),
            tool_call_id: "tc_gp_p",
          }),
          callRef: makeCallRef(liveStoreId, gp.session_id, "tc_gp_p"),
          toolCallId: "tc_gp_p",
          body: "idle",
        },
      );
      // Finish parent initial turn so parent is idle
      await liveRt.wakeTransport.publishWake(parent.target.session_id, { reason: "start" });
      await liveRt.client.wait(parent.startRef, { actor, deadlineMs: Date.now() + 5000 });

      // Subscribe gp to all L1+ events (tool_completed, cancelled, waiting, completed)
      const [gpToolRule] = parseSubscribeInput(
        "L1+ on:tool_completed,cancelled,waiting tools:ping12 wake:passive",
        {
          callerSid: gp.session_id,
          callerIsRoot: true,
          callerDepth: 0,
          targetDepth: 1,
          action: "subscribe",
        },
      );
      await livePort.updateSubtreeSubscriptions(parent.target, {
        actor: createTrustedActor("t1", "u1", gp.session_id),
        subscriberSid: gp.session_id,
        add: [gpToolRule!],
      });
      // Also subscribe parent to child waiting events (to test messagedTargets dedup!)
      const [parentWaitRule] = parseSubscribeInput("L1+ on:waiting wake:passive", {
        callerSid: parent.target.session_id,
        callerIsRoot: false,
        callerDepth: 1,
        targetDepth: 2,
        action: "subscribe",
      });

      // (a) D290-P2-8: 12 tool calls -> 10 normal + 11th truncated notice + 12th dropped!
      const c12 = await livePort.createChild(makeDesc("w2live@215", { agent_depth: 2, max_agent_depth: 4 }), {
        parent: parent.target,
        actor: createTrustedActor("t1", "u1", parent.target.session_id, {
          call_ref: makeCallRef(liveStoreId, parent.target.session_id, "tc_c12"),
          tool_call_id: "tc_c12",
        }),
        callRef: makeCallRef(liveStoreId, parent.target.session_id, "tc_c12"),
        toolCallId: "tc_c12",
        body: "MODE_12_TOOLS",
      });
      await liveRt.wakeTransport.publishWake(c12.target.session_id, { reason: "start" });
      await liveRt.client.wait(c12.startRef, { actor, deadlineMs: Date.now() + 5000 });
      const toolRows12 = await liveStore.db.fetchall(
        `SELECT content_json, meta_json FROM ${liveStore.t.follow_up_queue} WHERE session_id=? AND item_id LIKE 'sub!_evt:%' ESCAPE '!' ORDER BY id ASC`,
        [gp.session_id],
      );
      const c12ToolEvts = toolRows12.filter(
        (r) => JSON.parse(String(r.meta_json)).sub_evt?.source_session_id === c12.target.session_id,
      );
      expect(c12ToolEvts).toHaveLength(11);
      expect(String(c12ToolEvts[10]!.content_json)).toContain(
        "[truncated: reached 10 tool events this send]",
      );
      expect(String(c12ToolEvts[0]!.content_json)).not.toContain("[truncated:");

      // (b) D290-P1-5: Wait for parent's agent_result wake turn to settle, then verify ZERO leaked bus listeners on sharedBus!
      const deadlineIdle = Date.now() + 3000;
      while (liveRt.worker.activeCount > 0 && Date.now() < deadlineIdle) {
        await new Promise((r) => setTimeout(r, 15));
      }
      const busListenersCount = (sharedBus as unknown as { listeners: Set<unknown> }).listeners.size;
      expect(busListenersCount).toBe(0);

      // (c) D290-P1-6: Concurrent DB cancel while child finishes -> emits 'cancelled' (NOT 'completed'!)
      const cCanc = await livePort.createChild(
        makeDesc("w2live@215", { agent_depth: 2, max_agent_depth: 4 }),
        {
          parent: parent.target,
          actor: createTrustedActor("t1", "u1", parent.target.session_id, {
            call_ref: makeCallRef(liveStoreId, parent.target.session_id, "tc_ccanc"),
            tool_call_id: "tc_ccanc",
          }),
          callRef: makeCallRef(liveStoreId, parent.target.session_id, "tc_ccanc"),
          toolCallId: "tc_ccanc",
          body: "MODE_CANCEL_RACE",
        },
      );
      await liveRt.wakeTransport.publishWake(cCanc.target.session_id, { reason: "start" });
      await cancelReadyP;
      // Directly mark DB cancel_seq without aborting controller so LLM returns "completed" while final() converts to "cancelled"!
      await liveStore.db.execute(
        `UPDATE ${liveStore.t.sessions} SET cancel_seq=cancel_seq+1, cancel_reason='user_cancelled' WHERE session_id=?`,
        [cCanc.target.session_id],
      );
      cancelGate.resolve();
      await liveRt.client.wait(cCanc.startRef, { actor, deadlineMs: Date.now() + 5000 });
      const cancRows = await liveStore.db.fetchall(
        `SELECT meta_json FROM ${liveStore.t.follow_up_queue} WHERE session_id=? AND item_id LIKE 'sub!_evt:%' ESCAPE '!'`,
        [gp.session_id],
      );
      const cCancTypes = cancRows
        .map((r) => JSON.parse(String(r.meta_json)).sub_evt)
        .filter((se) => se?.source_session_id === cCanc.target.session_id)
        .map((se) => se.event_type);
      expect(cCancTypes).toEqual(["cancelled"]);

      // (d) D290-P1-6: messagedTargets dedup -> child messages parent and waits -> parent does NOT get duplicate waiting sub_evt,
      //     while non-messaged grandparent gp DOES get waiting sub_evt!
      const cWait = await livePort.createChild(
        makeDesc("w2live@215", { agent_depth: 2, max_agent_depth: 4 }),
        {
          parent: parent.target,
          actor: createTrustedActor("t1", "u1", parent.target.session_id, {
            call_ref: makeCallRef(liveStoreId, parent.target.session_id, "tc_cwait"),
            tool_call_id: "tc_cwait",
          }),
          callRef: makeCallRef(liveStoreId, parent.target.session_id, "tc_cwait"),
          toolCallId: "tc_cwait",
          body: `MODE_MSG_PARENT PARENT=${parent.target.session_id}`,
          extraSubscriptions: [parentWaitRule!],
        },
      );
      const waitSettled = new Promise<void>((resolve) => {
        const unsub = liveRt.worker.onTurnSettled((s) => {
          if (s === cWait.target.session_id) {
            unsub();
            resolve();
          }
        });
      });
      await liveRt.wakeTransport.publishWake(cWait.target.session_id, { reason: "start" });
      await waitSettled;
      // Allow post-settle emitSubtreeEvent microtasks to finish
      await new Promise((r) => setTimeout(r, 80));

      const gpWaitEvts = (
        await liveStore.db.fetchall(
          `SELECT meta_json FROM ${liveStore.t.follow_up_queue} WHERE session_id=? AND item_id LIKE 'sub!_evt:%' ESCAPE '!'`,
          [gp.session_id],
        )
      )
        .map((r) => JSON.parse(String(r.meta_json)).sub_evt)
        .filter((se) => se?.source_session_id === cWait.target.session_id && se?.event_type === "waiting");
      expect(gpWaitEvts).toHaveLength(1);

      const parentWaitEvts = (
        await liveStore.db.fetchall(
          `SELECT meta_json FROM ${liveStore.t.follow_up_queue} WHERE session_id=? AND item_id LIKE 'sub!_evt:%' ESCAPE '!'`,
          [parent.target.session_id],
        )
      )
        .map((r) => JSON.parse(String(r.meta_json)).sub_evt)
        .filter((se) => se?.source_session_id === cWait.target.session_id && se?.event_type === "waiting");
      expect(parentWaitEvts).toHaveLength(0); // Suppressed via messagedTargets!

      // (e) D290-P1-5: 2 consecutive queued turns on the SAME session over sharedBus -> ZERO cross-turn tool bleed
      //     (each send_index emits exactly 1 tool_completed event, and post-turn refreshActiveDescriptor mounts 0 listeners!)
      const cTwo = await livePort.createChild(
        makeDesc("w2live@215", { agent_depth: 2, max_agent_depth: 4 }),
        {
          parent: parent.target,
          actor: createTrustedActor("t1", "u1", parent.target.session_id, {
            call_ref: makeCallRef(liveStoreId, parent.target.session_id, "tc_ctwo"),
            tool_call_id: "tc_ctwo",
          }),
          callRef: makeCallRef(liveStoreId, parent.target.session_id, "tc_ctwo"),
          toolCallId: "tc_ctwo",
          body: "MODE_TWO_TURNS",
        },
      );
      await liveRt.wakeTransport.publishWake(cTwo.target.session_id, { reason: "start" });
      await liveRt.client.wait(cTwo.startRef, { actor, deadlineMs: Date.now() + 5000 });
      const turn2Rcpt = await liveRt.client.send(cTwo.target, "MODE_TWO_TURNS", {
        messageId: "msg_two_turns_2",
        actor: createTrustedActor("t1", "u1", parent.target.session_id),
        wake: true,
      });
      expect(turn2Rcpt.input_ref).toBeTruthy();
      await liveRt.client.wait(turn2Rcpt.input_ref!, { actor, deadlineMs: Date.now() + 5000 });
      const deadlineTwoIdle = Date.now() + 3000;
      while (liveRt.worker.activeCount > 0 && Date.now() < deadlineTwoIdle) {
        await new Promise((r) => setTimeout(r, 15));
      }
      // Post-turn refreshActiveDescriptor MUST NOT mount a leaked listener on sharedBus!
      const cTwoRow = await liveStore.getSession(cTwo.target.session_id);
      liveRt.worker.refreshActiveDescriptor(
        cTwo.target.session_id,
        JSON.parse(String(cTwoRow!.descriptor_json)),
      );
      expect((sharedBus as unknown as { listeners: Set<unknown> }).listeners.size).toBe(0);
      const cTwoEvts = (
        await liveStore.db.fetchall(
          `SELECT meta_json FROM ${liveStore.t.follow_up_queue} WHERE session_id=? AND item_id LIKE 'sub!_evt:%' ESCAPE '!'`,
          [gp.session_id],
        )
      )
        .map((r) => JSON.parse(String(r.meta_json)).sub_evt)
        .filter(
          (se) => se?.source_session_id === cTwo.target.session_id && se?.event_type === "tool_completed",
        );
      expect(cTwoEvts).toHaveLength(2); // Exactly 1 per send_index (no duplicate cross-turn listener bleed!)

      // (f) D290-P1-6 catch path: LLM throws after concurrent DB cancel -> catch final() converts to 'cancelled'
      //     and emits 'cancelled' (NOT 'failed'!)
      const cThrow = await livePort.createChild(
        makeDesc("w2live@215", { agent_depth: 2, max_agent_depth: 4 }),
        {
          parent: parent.target,
          actor: createTrustedActor("t1", "u1", parent.target.session_id, {
            call_ref: makeCallRef(liveStoreId, parent.target.session_id, "tc_cthrow"),
            tool_call_id: "tc_cthrow",
          }),
          callRef: makeCallRef(liveStoreId, parent.target.session_id, "tc_cthrow"),
          toolCallId: "tc_cthrow",
          body: "MODE_CANCEL_THROW",
        },
      );
      await liveRt.wakeTransport.publishWake(cThrow.target.session_id, { reason: "start" });
      await cancelThrowReadyP;
      await liveStore.db.execute(
        `UPDATE ${liveStore.t.sessions} SET cancel_seq=cancel_seq+1, cancel_reason='user_cancelled' WHERE session_id=?`,
        [cThrow.target.session_id],
      );
      cancelThrowGate.resolve();
      await liveRt.client.wait(cThrow.startRef, { actor, deadlineMs: Date.now() + 5000 });
      const cThrowTypes = (
        await liveStore.db.fetchall(
          `SELECT meta_json FROM ${liveStore.t.follow_up_queue} WHERE session_id=? AND item_id LIKE 'sub!_evt:%' ESCAPE '!'`,
          [gp.session_id],
        )
      )
        .map((r) => JSON.parse(String(r.meta_json)).sub_evt)
        .filter((se) => se?.source_session_id === cThrow.target.session_id)
        .map((se) => se.event_type);
      expect(cThrowTypes).toEqual(["cancelled"]);
    } finally {
      await liveRt.aclose();
    }
  });

  it("Wave 3 contract & parity regressions (D290-P1-8/P1-9/P2-2/P2-3/P2-7/P2-9/P2-10): host_managed_wake skip, depth/clause/identity/tools caps, non-BMP alias & sub_id vectors, corrupt_sub_evt, and createChild empty strip", async () => {
    // 1) D290-P2-9: new power-loop-spec vectors (unsorted/dups & non-BMP codepoint order)
    expect(
      computeSubId(
        "sess_parent_01",
        1,
        3,
        ["beta", "alpha", "beta"],
        ["n2", "n1", "n1"],
        ["tool_completed", "completed", "completed"],
        ["read", "bash", "read"],
      ),
    ).toBe("sub_8b3180f58365224f");
    expect(computeSubId("sess_parent_01", 1, null, ["😀", "\ue000"], [], ["completed"], [])).toBe(
      "sub_96243efa47fc24d4",
    );

    // 2) D290-P2-2 & D290-P2-3: depth cap <= 64, safe int, non-empty tools rejected without tool events (empty [] ok),
    //    >8 clauses rejected, >16 definitions/names rejected, >128-char identity entry rejected!
    const parseOpts = {
      callerSid: "s_w3",
      callerIsRoot: true,
      callerDepth: 0,
      targetDepth: 1,
      action: "create" as const,
    };
    expect(() => parseSubscribeInput("L65 on:completed", parseOpts)).toThrow(/invalid_options/i);
    expect(() => parseSubscribeInput({ depth: 65, events: ["completed"] }, parseOpts)).toThrow(
      /invalid_options/i,
    );
    expect(() =>
      parseSubscribeInput({ depth: Number.MAX_SAFE_INTEGER + 2, events: ["completed"] }, parseOpts),
    ).toThrow(/invalid_options/i);
    expect(() =>
      parseSubscribeInput({ depth: 1, events: ["completed"], tools: ["bash"] }, parseOpts),
    ).toThrow(/invalid_options/i);
    // Empty tools: [] is tolerated when no tool events are subscribed
    expect(parseSubscribeInput({ depth: 1, events: ["completed"], tools: [] }, parseOpts)).toHaveLength(1);
    // >8 clauses fails fast before compile
    const nineClauses = Array.from({ length: 9 }, (_, i) => `L1+ name:n${i} on:completed`).join("; ");
    expect(() => parseSubscribeInput(nineClauses, parseOpts)).toThrow(/limit_exceeded/i);
    // >16 definitions rejected
    expect(() =>
      parseSubscribeInput(
        { depth: 1, definitions: Array.from({ length: 17 }, (_, i) => `d${i}`), events: ["completed"] },
        parseOpts,
      ),
    ).toThrow(/invalid_options/i);
    // >128-char name rejected
    expect(() =>
      parseSubscribeInput({ depth: 1, names: ["a".repeat(129)], events: ["completed"] }, parseOpts),
    ).toThrow(/invalid_options/i);

    const { storeId, store, port } = await openMem();
    const rt = new Runtime({
      store,
      factory: new RegistryRuntimeFactory(),
      nodeId: "n-w3",
      bootId: "b-w3",
      recoveryIntervalS: null,
    });
    const actor = createTrustedActor("t1", "u1", null);
    try {
      const root = await port.createSession(makeDesc("rootW3@215", { agent_depth: 0, max_agent_depth: 4 }), {
        actor,
      });
      const rootActor = createTrustedActor("t1", "u1", root.session_id);

      // 3) D290-P2-7: specialist_definition_aliases sorted by Unicode code point (\uE000 < 😀)
      const spawnTool = createSpawnAgentTool({
        runtime: rt,
        definitionLookup: async () =>
          new ResolvedAgentDefinition({
            name: "😀",
            aliases: ["😀", "\ue000"],
            systemPrompt: "sys",
          }),
      });
      const spRes = await invokeTool(
        store,
        spawnTool.handler,
        { task: "test non-bmp alias", definition: "😀" },
        { sessionId: root.session_id, toolCallId: "tc_w3_alias", assistantSeq: 1, sendIndex: 1 },
      );
      const spRow = await store.getSession(String(spRes.session_id));
      const spCfg = JSON.parse(String(spRow!.descriptor_json)).config as Record<string, unknown>;
      expect(spCfg.specialist_definition_aliases).toEqual(["\ue000", "😀"]);

      // 4) D290-P2-7: createChild strips empty/all-expired descriptor.config.event_subscriptions
      const emptyChild = await port.createChild(
        makeDesc("emptySub@215", { agent_depth: 1, event_subscriptions: [] }),
        {
          parent: root,
          actor: createTrustedActor("t1", "u1", root.session_id, {
            call_ref: makeCallRef(storeId, root.session_id, "tc_w3_empty"),
            tool_call_id: "tc_w3_empty",
          }),
          callRef: makeCallRef(storeId, root.session_id, "tc_w3_empty"),
          toolCallId: "tc_w3_empty",
          body: "empty",
        },
      );
      const emptyRow = await store.getSession(emptyChild.target.session_id);
      const emptyCfg = JSON.parse(String(emptyRow!.descriptor_json)).config as Record<string, unknown>;
      expect("event_subscriptions" in emptyCfg).toBe(false);

      // 5) D290-P1-8 & D290-P2-10: host_managed_wake skipped by default, promoted with includeHostManaged=true;
      //    corrupt sub_evt quarantined with error_code='corrupt_sub_evt'!
      const pastDue = Date.now() - 5000;
      const hmId = `sub_evt:${"1".repeat(48)}`;
      const normalId = `sub_evt:${"2".repeat(48)}`;
      const corruptId = `sub_evt:${"3".repeat(48)}`;
      await port.accept(root, "host managed coalesced", {
        messageId: hmId,
        actor: rootActor,
        kind: "system_notice",
        wake: false,
        public: false,
        meta: {
          coalesce_due_ms: pastDue,
          sub_evt: {
            event_type: "completed",
            source_session_id: emptyChild.target.session_id,
            sub_ids: ["sub_hm"],
            host_managed_wake: true,
          },
        },
      });
      await port.accept(root, "normal coalesced", {
        messageId: normalId,
        actor: rootActor,
        kind: "system_notice",
        wake: false,
        public: false,
        meta: {
          coalesce_due_ms: pastDue,
          sub_evt: {
            event_type: "completed",
            source_session_id: emptyChild.target.session_id,
            sub_ids: ["sub_norm"],
          },
        },
      });
      await port.accept(root, "corrupt meta row", {
        messageId: corruptId,
        actor: rootActor,
        kind: "system_notice",
        wake: false,
        public: false,
        meta: { coalesce_due_ms: pastDue },
      });
      await store.db.execute(`UPDATE ${store.t.follow_up_queue} SET meta_json='{broken' WHERE item_id=?`, [
        corruptId,
      ]);

      // Also test non-dict meta_json ('[1,2]') and invalid content_json ('{bad') -> both voided as corrupt_sub_evt!
      const nonDictId = `sub_evt:${"4".repeat(48)}`;
      const badContentId = `sub_evt:${"5".repeat(48)}`;
      await port.accept(root, "non-dict meta", {
        messageId: nonDictId,
        actor: rootActor,
        kind: "system_notice",
        wake: false,
        public: false,
        meta: { coalesce_due_ms: pastDue },
      });
      await port.accept(root, "bad content", {
        messageId: badContentId,
        actor: rootActor,
        kind: "system_notice",
        wake: false,
        public: false,
        meta: { coalesce_due_ms: pastDue },
      });
      await store.db.execute(`UPDATE ${store.t.follow_up_queue} SET meta_json='[1,2]' WHERE item_id=?`, [
        nonDictId,
      ]);
      await store.db.execute(`UPDATE ${store.t.follow_up_queue} SET content_json='{bad' WHERE item_id=?`, [
        badContentId,
      ]);

      // findCoalescedSubEvtsWithDue skips host_managed_wake by default
      const foundDefault = await port.findCoalescedSubEvtsWithDue();
      expect(foundDefault.filter((x) => x.sessionId === root.session_id)).toHaveLength(1);

      // promotePendingWake promotes ONLY normalId and voids corruptId, nonDictId, badContentId with error_code='corrupt_sub_evt'
      const promoDefault = await port.promotePendingWake(root, { onlyDue: true });
      expect(promoDefault.promoted).toBe(1);

      const qAfterDefault = await store.db.fetchall(
        `SELECT item_id, status, wake, error_code FROM ${store.t.follow_up_queue} WHERE session_id=?`,
        [root.session_id],
      );
      const qMap = new Map(
        qAfterDefault.map((r) => [
          String(r.item_id),
          {
            status: String(r.status),
            wake: Number(r.wake),
            errorCode: r.error_code == null ? null : String(r.error_code),
          },
        ]),
      );
      expect(qMap.get(hmId)).toEqual({ status: "pending", wake: 0, errorCode: null });
      expect(qMap.get(normalId)).toEqual({ status: "pending", wake: 1, errorCode: null });
      expect(qMap.get(corruptId)).toEqual({ status: "void", wake: 0, errorCode: "corrupt_sub_evt" });
      expect(qMap.get(nonDictId)).toEqual({ status: "void", wake: 0, errorCode: "corrupt_sub_evt" });
      expect(qMap.get(badContentId)).toEqual({ status: "void", wake: 0, errorCode: "corrupt_sub_evt" });

      // D290-P1-7: caller concurrent depth shift (caller promoted depth 1 -> 0 mid-tx)
      // - addFactory retries & recompiles origin_depth=0, subscriber_is_root=true!
      const callerChild = await port.createChild(makeDesc("cc@215", { agent_depth: 1, max_agent_depth: 4 }), {
        parent: root,
        actor: createTrustedActor("t1", "u1", root.session_id, {
          call_ref: makeCallRef(storeId, root.session_id, "tc_w3_cc"),
          tool_call_id: "tc_w3_cc",
        }),
        callRef: makeCallRef(storeId, root.session_id, "tc_w3_cc"),
        toolCallId: "tc_w3_cc",
        body: "cc",
      });
      const rawDbW3 = store.db;
      const origTxW3 = rawDbW3.transaction.bind(rawDbW3);
      let callerShiftAttempt = 0;
      rawDbW3.transaction = (async <T>(fn: Parameters<typeof origTxW3>[0]): Promise<T> => {
        callerShiftAttempt += 1;
        if (callerShiftAttempt === 2) {
          await rawDbW3.execute(
            `UPDATE ${store.t.sessions} SET parent_session_id=NULL, root_session_id=?, depth=0 WHERE session_id=?`,
            [callerChild.target.session_id, callerChild.target.session_id],
          );
        }
        return (await origTxW3(async (tx) => {
          const origFetchall = tx.fetchall.bind(tx);
          let shiftedInTx = false;
          tx.fetchall = async (sql, params) => {
            const rows = await origFetchall(sql, params);
            if (!shiftedInTx && callerShiftAttempt === 1 && sql.includes("WHERE parent_session_id=?")) {
              shiftedInTx = true;
              await tx.execute(
                `UPDATE ${store.t.sessions} SET parent_session_id=NULL, root_session_id=?, depth=0 WHERE session_id=?`,
                [callerChild.target.session_id, callerChild.target.session_id],
              );
            }
            return rows;
          };
          return await fn(tx);
        })) as T;
      }) as typeof rawDbW3.transaction;
      try {
        const msgW3 = createMessageAgentTool({ runtime: rt });
        await invokeTool(
          store,
          msgW3.handler,
          { action: "subscribe", target_session_id: "all", subscribe: "L1+ on:completed" },
          { sessionId: callerChild.target.session_id },
        );
        expect(callerShiftAttempt).toBe(2);
        const ccRow = await store.getSession(callerChild.target.session_id);
        const ccSubs = parsePersistedSubscriptions(
          JSON.parse(String(ccRow!.descriptor_json)).config?.event_subscriptions,
        );
        expect(ccSubs).toHaveLength(1);
        expect(ccSubs[0]!.origin_depth).toBe(0);
        expect(ccSubs[0]!.subscriber_is_root).toBe(true);
      } finally {
        rawDbW3.transaction = origTxW3;
      }

      // Now findCoalescedSubEvtsWithDue returns 0 by default (only hmId remains), 1 with includeHostManaged=true!
      expect(
        (await port.findCoalescedSubEvtsWithDue()).filter((x) => x.sessionId === root.session_id),
      ).toHaveLength(0);
      expect(
        (await port.findCoalescedSubEvtsWithDue({ includeHostManaged: true })).filter(
          (x) => x.sessionId === root.session_id,
        ),
      ).toHaveLength(1);

      // promotePendingWake({ includeHostManaged: true }) promotes hmId!
      const promoHm = await port.promotePendingWake(root, { onlyDue: true, includeHostManaged: true });
      expect(promoHm.promoted).toBe(1);
    } finally {
      await rt.aclose();
    }
  });
});
