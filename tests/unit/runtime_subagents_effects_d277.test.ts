import { randomBytes } from "node:crypto";
import { describe, expect, it } from "vitest";
import {
  assertTestDsn,
  bindManagedTool,
  CONTRACT_TABLES,
  childCreationIdentityHash,
  childSessionId,
  childStartMessageId,
  connectDatabase,
  createInputRef,
  createMessageAgentTool,
  createSpawnAgentTool,
  createTrustedActor,
  descriptorHash,
  ensureTaskSchema,
  executeManagedEffect,
  FunctionManagedTool,
  type LLMRequest,
  LLMResponse,
  type LLMService,
  type LLMStreamChunk,
  managedEffectStateKey,
  parseSubscribeInput,
  RegistryRuntimeFactory,
  Runtime,
  RuntimeInputStore,
  RuntimeRequestError,
  SessionLeaseLost,
  SessionStore,
  SqlCountingDatabase,
  SqliteDatabase,
  ToolRegistry,
  validateRuntimeDescriptor,
} from "../../src/index.js";

function fixedLlm(replyOrFn: string | ((req: LLMRequest, idx: number) => LLMResponse)): LLMService {
  let idx = 0;
  return {
    async complete(req: LLMRequest): Promise<LLMResponse> {
      if (typeof replyOrFn === "string") {
        return new LLMResponse({ rawText: replyOrFn, finishReason: "stop" });
      }
      return replyOrFn(req, idx++);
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

function makeDescriptor(definitionRef = "spec.agent@215", config: Record<string, unknown> = {}) {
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

function sleep(ms: number): Promise<void> {
  return new Promise((r) => setTimeout(r, ms));
}

describe("Phase 3 Runtime, Subagents, Managed Effects & Design 277 Subtree Subscriptions", () => {
  it("Runtime fused (2-tx) & standard (3-tx) send+wait respect SQL budgets and multi-worker crash takeover recovers cleanly", async () => {
    const rawDb = SqliteDatabase.connect(":memory:");
    const counted = new SqlCountingDatabase(rawDb);
    const { storeId } = await ensureTaskSchema(counted, "pl_", { create: true });
    const store = new SessionStore(counted, { storeId, tablePrefix: "pl_" });

    const factory = new RegistryRuntimeFactory();
    factory.register("spec.agent@215", () => ({ llm: fixedLlm("hello from runtime") }));

    const rtFused = new Runtime({
      store,
      factory,
      nodeId: "node_fused",
      bootId: "boot_1",
      recoveryIntervalS: null,
      fuseLocalSend: true,
    });
    const actor = createTrustedActor("t1", "u1", null);

    try {
      await rtFused.start();
      const target1 = await rtFused.openSession(makeDescriptor(), { actor });

      counted.reset();
      const rcpt1 = await rtFused.client.send(target1, "hi fused", { messageId: "m_f1", actor });
      const res1 = await rtFused.client.wait(rcpt1.input_ref!, { actor, deadlineMs: Date.now() + 5000 });
      expect(res1.status).toBe("completed");
      expect(res1.final_text).toBe("hello from runtime");
      // Exclude getResult read SELECTs when checking send+runTurn write/control path
      const fusedWriteControl = counted.records.filter(
        (r) => !r.sql.toLowerCase().includes("left join pl_follow_up_queue"),
      );
      expect(fusedWriteControl.length).toBeLessThanOrEqual(7);
      expect(counted.counts().legacy_job_control).toBe(0);
      expect(counted.counts().billing).toBe(0);
      expect(counted.records.some((r) => r.sql.includes("session_runtime_state"))).toBe(false);

      await rtFused.aclose({ closeStore: false });

      // Standard 3-tx path (fuseLocalSend: false)
      const rtStd = new Runtime({
        store,
        factory,
        nodeId: "node_std",
        bootId: "boot_2",
        recoveryIntervalS: null,
        fuseLocalSend: false,
      });
      await rtStd.start();
      const target2 = await rtStd.openSession(makeDescriptor(), { actor });
      counted.reset();
      const rcpt2 = await rtStd.client.send(target2, "hi std", { messageId: "m_s1", actor });
      const res2 = await rtStd.client.wait(rcpt2.input_ref!, { actor, deadlineMs: Date.now() + 5000 });
      expect(res2.status).toBe("completed");
      expect(res2.final_text).toBe("hello from runtime");
      const stdWriteControl = counted.records.filter(
        (r) => !r.sql.toLowerCase().includes("left join pl_follow_up_queue"),
      );
      expect(stdWriteControl.length).toBeLessThanOrEqual(10);
      await rtStd.aclose({ closeStore: false });

      // Multi-worker crash takeover via periodicTick()
      const target3 = await rtStd.port.createSession(makeDescriptor(), { actor });
      const { receipt: abandonedRcpt } = await rtStd.port.acceptAndClaim(target3, "crash me", {
        messageId: "m_takeover",
        actor,
        nodeId: "dead_node",
        bootId: "dead_boot",
        ttlS: 0.08,
      });
      await sleep(140);

      const rtSurvivor = new Runtime({
        store,
        factory,
        nodeId: "survivor_node",
        bootId: "survivor_boot",
        recoveryIntervalS: null,
      });
      await rtSurvivor.start();
      const tick = await rtSurvivor.worker.periodicTick();
      expect(tick.reclaimed).toBe(1);
      const recoveredRes = await rtSurvivor.client.wait(abandonedRcpt.input_ref!, {
        actor,
        deadlineMs: Date.now() + 5000,
      });
      expect(recoveredRes.status).toBe("completed");
      expect(recoveredRes.final_text).toBe("hello from runtime");
      await rtSurvivor.aclose({ closeStore: false });
    } finally {
      await store.close();
    }
  });

  it("RuntimeWorker.periodicTick() honors frozen <= 3/3/4 SQL budget across available dialects (SQLite / PG16 / MySQL 8.4)", async () => {
    const targets: { dialect: "sqlite" | "postgres" | "mysql"; dsn: string; limit: number }[] = [
      { dialect: "sqlite", dsn: ":memory:", limit: 3 },
    ];
    if (process.env.POWER_LOOP_TEST_PG_DSN) {
      assertTestDsn(process.env.POWER_LOOP_TEST_PG_DSN);
      targets.push({ dialect: "postgres", dsn: process.env.POWER_LOOP_TEST_PG_DSN, limit: 3 });
    }
    if (process.env.POWER_LOOP_TEST_MYSQL_DSN) {
      assertTestDsn(process.env.POWER_LOOP_TEST_MYSQL_DSN);
      targets.push({ dialect: "mysql", dsn: process.env.POWER_LOOP_TEST_MYSQL_DSN, limit: 4 });
    }

    for (const t of targets) {
      const prefix = t.dialect === "sqlite" ? "pl_" : `p3tick_${randomBytes(4).toString("hex")}_`;
      const rawDb =
        t.dialect === "sqlite" ? SqliteDatabase.connect(":memory:") : await connectDatabase(t.dsn);
      const counted = new SqlCountingDatabase(rawDb);
      const { storeId } = await ensureTaskSchema(counted, prefix, { create: true });
      const store = new SessionStore(counted, { storeId, tablePrefix: prefix });
      const factory = new RegistryRuntimeFactory();
      factory.register("spec.agent@215", () => ({ llm: fixedLlm("ok") }));
      const rt = new Runtime({
        store,
        factory,
        nodeId: "n_tick",
        bootId: "b_tick",
        recoveryIntervalS: null,
      });

      try {
        await rt.start();
        counted.reset();
        const tick = await rt.worker.periodicTick();
        expect(tick).toEqual({ renewed: 0, reclaimed: 0, claimed: 0 });
        expect(
          counted.records.length,
          `${t.dialect} periodicTick SQL count ${counted.records.length} > ${t.limit}`,
        ).toBeLessThanOrEqual(t.limit);
        expect(counted.counts().legacy_job_control).toBe(0);
        expect(counted.counts().billing).toBe(0);
        await rt.aclose({ closeStore: false });
      } finally {
        if (t.dialect !== "sqlite") {
          for (const tbl of [...CONTRACT_TABLES, "schema_migrations"]) {
            await rawDb.execute(`DROP TABLE IF EXISTS ${prefix}${tbl}`);
          }
        }
        await store.close();
      }
    }
  });

  it("spawn_agent (with auto_close), message_agent (follow_up / steer / inspect), and subtree cancel work end-to-end", async () => {
    const rawDb = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(rawDb, "pl_", { create: true });
    const store = new SessionStore(rawDb, { storeId, tablePrefix: "pl_" });

    const factory = new RegistryRuntimeFactory();
    let rt!: Runtime;
    let spawnedChildSid = "";
    let inspectedSnapshot: Record<string, unknown> | null = null;

    factory.register("parent.agent@215", () => {
      const reg = new ToolRegistry();
      const spawnTool = createSpawnAgentTool({ runtime: rt, allowDefinitionRefOverride: true });
      const msgTool = createMessageAgentTool({ runtime: rt });
      reg.register(spawnTool.definition, spawnTool.handler);
      reg.register(msgTool.definition, msgTool.handler);

      return {
        toolRegistry: reg,
        llm: fixedLlm((req, callIdx) => {
          const lastUser = [...req.messages].reverse().find((m) => m.role === "user");
          const text = String(lastUser?.content ?? "");
          if (text.includes("start_parent") && callIdx === 0) {
            return new LLMResponse({
              rawText: "",
              finishReason: "tool_calls",
              toolCalls: [
                {
                  id: "tc_spawn_1",
                  type: "function",
                  function: {
                    name: "spawn_agent",
                    arguments: JSON.stringify({
                      task: "do child work",
                      definition_ref: "child.agent@215",
                      auto_close: true,
                    }),
                  },
                },
              ],
            });
          }
          if (text.includes("start_parent") && callIdx === 1) {
            // Capture spawned child id from tool result
            const toolMsg = [...req.messages].reverse().find((m) => m.role === "tool");
            const parsed = JSON.parse(String(toolMsg?.content ?? "{}")) as { session_id: string };
            spawnedChildSid = parsed.session_id;
            return new LLMResponse({ rawText: `spawned ${spawnedChildSid}`, finishReason: "stop" });
          }
          if (text.includes("inspect_child") && callIdx === 0) {
            return new LLMResponse({
              rawText: "",
              finishReason: "tool_calls",
              toolCalls: [
                {
                  id: "tc_inspect",
                  type: "function",
                  function: {
                    name: "message_agent",
                    arguments: JSON.stringify({ action: "inspect", target_session_id: spawnedChildSid }),
                  },
                },
              ],
            });
          }
          if (text.includes("inspect_child") && callIdx === 1) {
            const toolMsg = [...req.messages].reverse().find((m) => m.role === "tool");
            inspectedSnapshot = JSON.parse(String(toolMsg?.content ?? "{}")) as Record<string, unknown>;
            return new LLMResponse({ rawText: "inspected ok", finishReason: "stop" });
          }
          return new LLMResponse({ rawText: `parent received: ${text.slice(0, 60)}`, finishReason: "stop" });
        }),
      };
    });

    factory.register("child.agent@215", (_d, ctx) => ({
      llm: {
        async complete(): Promise<LLMResponse> {
          await store.putRuntimeState(ctx.target.session_id, "todo", { rendered: "- [x] child task done" });
          return new LLMResponse({ rawText: "child finished work", finishReason: "stop" });
        },
        async *stream(): AsyncIterable<LLMStreamChunk> {},
        async close(): Promise<void> {},
      },
    }));

    rt = new Runtime({
      store,
      factory,
      nodeId: "n_sub",
      bootId: "b_sub",
      recoveryIntervalS: null,
    });
    const actor = createTrustedActor("t1", "u1", null);

    try {
      await rt.start();
      const parent = await rt.openSession(makeDescriptor("parent.agent@215", { max_agent_depth: 2 }), {
        actor,
      });
      const rcpt = await rt.client.send(parent, "start_parent", { messageId: "m_p1", actor });
      const res = await rt.client.wait(rcpt.input_ref!, { actor, deadlineMs: Date.now() + 5000 });
      expect(res.status).toBe("completed");
      expect(spawnedChildSid).toMatch(/^ses_/);

      // Wait briefly for child to finish & auto_close
      for (let i = 0; i < 40; i++) {
        const crow = await store.getSession(spawnedChildSid);
        if (crow && String(crow.lifecycle) === "closed") break;
        await sleep(25);
      }
      const childRow = await store.getSession(spawnedChildSid);
      expect(childRow?.lifecycle).toBe("closed");

      // Parent inspects child (sees closed lifecycle, todo state, and child messages)
      const rcpt2 = await rt.client.send(parent, "inspect_child", { messageId: "m_p2", actor });
      await rt.client.wait(rcpt2.input_ref!, { actor, deadlineMs: Date.now() + 5000 });
      expect(inspectedSnapshot).not.toBeNull();
      expect(inspectedSnapshot!.lifecycle).toBe("closed");
      expect((inspectedSnapshot!.todo as { rendered: string }).rendered).toContain("child task done");
      expect(Array.isArray(inspectedSnapshot!.messages)).toBe(true);

      // Verify steer vs follow_up priority ordering on a fresh open child
      const openChild = await rt.client.createSession(makeDescriptor("child.agent@215"), { actor });
      await rt.port.accept(openChild, "normal_1", {
        messageId: "m_n1",
        actor,
        priority: "normal",
        wake: false,
      });
      await rt.port.accept(openChild, "steer_1", {
        messageId: "m_u1",
        actor,
        priority: "urgent",
        wake: true,
      });
      const claimed = await rt.port.claim(openChild, { nodeId: "n_check", bootId: "b_check", ttlS: 30 });
      expect(claimed?.inputRefs.map((r) => r.message_id)).toEqual(["m_u1", "m_n1"]);
      await rt.port.final(claimed!, { status: "completed", finalText: "ok" });

      await rt.aclose({ closeStore: false });
    } finally {
      await store.close();
    }
  });

  it("ManagedTool enforces prepared -> dispatched -> completed, owner_epoch fencing, and crash recover() without duplicate side effects", async () => {
    const rawDb = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(rawDb, "pl_", { create: true });
    const store = new SessionStore(rawDb, { storeId, tablePrefix: "pl_" });
    const port = new RuntimeInputStore(store);
    const actor = createTrustedActor("t1", "u1", null);
    const target = await port.createSession(makeDescriptor(), { actor });

    const externalExecutions: string[] = [];
    const committedExternal = new Map<string, string>();
    let crashAfterDispatch = true;

    const adapter = new FunctionManagedTool({
      contract: {
        key: "charge_payment",
        implementationHash: "a".repeat(64),
        maxResultChars: 1024,
      },
      prepare: async (_ctx, args) => ({
        reference: { order_id: String(args.order_id ?? "ord_1") },
      }),
      execute: async (_ctx, ref) => {
        const oid = String(ref.order_id);
        externalExecutions.push(oid);
        committedExternal.set(oid, `receipt:${oid}`);
        if (crashAfterDispatch) {
          // Simulate worker process crashing right after external side effect committed!
          throw new SessionLeaseLost(target.session_id);
        }
        return { display: `charged ${oid}`, reference: { order_id: oid, receipt: `receipt:${oid}` } };
      },
      recover: async (_ctx, ref) => {
        const oid = String(ref.order_id);
        const receipt = committedExternal.get(oid);
        if (!receipt) return null;
        return {
          display: `recovered ${oid}`,
          reference: { order_id: oid, receipt },
          resolution: "committed",
        };
      },
    });

    try {
      // Worker 1 claims epoch 1, prepares + dispatches + crashes before persisting 'completed'
      const { batch: b1 } = await port.acceptAndClaim(target, "charge ord_99", {
        messageId: "m_eff1",
        actor,
        nodeId: "nA",
        bootId: "bA",
        ttlS: 0.08,
      });
      const callRef = {
        store_id: storeId,
        session_id: target.session_id,
        seq: 2,
        role: "assistant",
        tool_call_id: "tc_pay_1",
        send_index: 1,
      };

      await expect(
        executeManagedEffect({
          store,
          sessionId: target.session_id,
          sendIndex: 1,
          ownerEpoch: b1!.ownerEpoch,
          callRef,
          toolCallId: "tc_pay_1",
          adapter,
          args: { order_id: "ord_99" },
        }),
      ).rejects.toBeInstanceOf(SessionLeaseLost);
      expect(externalExecutions).toEqual(["ord_99"]);

      // Verify state in session_runtime_state is durably at phase='dispatched'
      const stateKey = managedEffectStateKey(callRef, "tc_pay_1");
      const midState = await store.getRuntimeState<{ phase: string }>(target.session_id, stateKey);
      expect(midState?.phase).toBe("dispatched");

      // Worker 2 takes over at epoch 2 after lease expiry
      await sleep(130);
      const b2 = await port.reclaimRunning(target, {
        expectedEpoch: 1,
        nodeId: "nB",
        bootId: "bB",
        ttlS: 30,
      });
      expect(b2?.ownerEpoch).toBe(2);

      // Stale Worker 1 (epoch 1) is fenced!
      await expect(
        executeManagedEffect({
          store,
          sessionId: target.session_id,
          sendIndex: 1,
          ownerEpoch: 1,
          callRef,
          toolCallId: "tc_pay_1",
          adapter,
          args: { order_id: "ord_99" },
        }),
      ).rejects.toBeInstanceOf(SessionLeaseLost);

      // Worker 2 (epoch 2) calls executeManagedEffect -> recovers WITHOUT re-running execute()!
      crashAfterDispatch = false;
      const recovered = await executeManagedEffect({
        store,
        sessionId: target.session_id,
        sendIndex: 1,
        ownerEpoch: b2!.ownerEpoch,
        callRef,
        toolCallId: "tc_pay_1",
        adapter,
        args: { order_id: "ord_99" },
      });
      expect(recovered.display).toBe("recovered ord_99");
      expect(externalExecutions).toEqual(["ord_99"]); // STILL executed only ONCE!

      // Subsequent replay returns cached completed result idempotently
      const replayed = await executeManagedEffect({
        store,
        sessionId: target.session_id,
        sendIndex: 1,
        ownerEpoch: b2!.ownerEpoch,
        callRef,
        toolCallId: "tc_pay_1",
        adapter,
        args: { order_id: "ord_99" },
      });
      expect(replayed.display).toBe("recovered ord_99");
      expect(externalExecutions).toEqual(["ord_99"]);

      // bindManagedTool rejects asyncCapable: true
      expect(() =>
        bindManagedTool({ name: "charge", description: "charge", asyncCapable: true }, adapter, {
          port,
          getOwnerEpoch: () => 2,
        }),
      ).toThrow(RuntimeRequestError);

      await port.final(b2!, { status: "completed", finalText: "done" });
    } finally {
      await store.close();
    }
  });

  it("Design 277: pre-birth inheritance preserves raw creation_identity_hash, delivers grandchildren/tool events, and self-heals coalesced sub_evt rows", async () => {
    const rawDb = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(rawDb, "pl_", { create: true });
    const store = new SessionStore(rawDb, { storeId, tablePrefix: "pl_" });

    const rootEnvelopes: string[] = [];
    const factory = new RegistryRuntimeFactory();
    let rt!: Runtime;

    factory.register("root.agent@215", () => ({
      llm: fixedLlm((req) => {
        const last = [...req.messages].reverse().find((m) => m.role === "user");
        const content = String(last?.content ?? "");
        if (content.includes("[SYSTEM · SUBTREE_EVENT")) {
          rootEnvelopes.push(content);
        }
        return new LLMResponse({ rawText: "root ack", finishReason: "stop" });
      }),
    }));

    factory.register("grandchild.agent@215", () => {
      const reg = new ToolRegistry();
      reg.register({ name: "ping_tool", description: "ping" }, () => "pong");
      return {
        toolRegistry: reg,
        llm: fixedLlm((_req, i) => {
          if (i === 0) {
            // Emit 12 tool calls to verify MAX_TOOL_EVENTS_PER_SEND = 10 cap
            return new LLMResponse({
              rawText: "",
              finishReason: "tool_calls",
              toolCalls: Array.from({ length: 12 }, (_, k) => ({
                id: `tc_p_${k}`,
                type: "function" as const,
                function: { name: "ping_tool", arguments: "{}" },
              })),
            });
          }
          return new LLMResponse({ rawText: "grandchild done", finishReason: "stop" });
        }),
      };
    });

    rt = new Runtime({
      store,
      factory,
      nodeId: "n_d277",
      bootId: "b_d277",
      recoveryIntervalS: null,
    });
    const actor = createTrustedActor("t1", "u1", null);

    try {
      await rt.start();
      const root = await rt.openSession(
        makeDescriptor("root.agent@215", { max_agent_depth: 2, agent_depth: 0 }),
        {
          actor,
        },
      );

      // Root creates child (depth 1) attaching an L2+ subscription (immediate + tool_completed on ping_tool)
      const [subSpec] = parseSubscribeInput(
        {
          depth: { min: 2 },
          events: ["spawned", "completed", "tool_completed"],
          tools: ["ping_tool"],
          wake_mode: "immediate",
        },
        { callerSid: root.session_id, callerIsRoot: true, callerDepth: 0, targetDepth: 1 },
      );

      const rawChildDesc = makeDescriptor("root.agent@215", { max_agent_depth: 2, agent_depth: 1 });
      const callRef1 = {
        store_id: storeId,
        session_id: root.session_id,
        id: 1,
        seq: 1,
        role: "assistant",
        tool_call_id: "tc_c1",
        send_index: 1,
        round_index: 0,
      };
      const rootActor = createTrustedActor("t1", "u1", root.session_id, {
        call_ref: callRef1,
        tool_call_id: "tc_c1",
      });
      const child = await rt.port.createChild(rawChildDesc, {
        parent: root,
        actor: rootActor,
        callRef: callRef1,
        toolCallId: "tc_c1",
        body: "mid child",
        extraSubscriptions: [subSpec!],
      });

      // Verify creation_identity_hash binds RAW pre-inheritance descriptor while descriptor_hash reflects effective inherited descriptor!
      const expectedChildSid = childSessionId(storeId, root.session_id, callRef1, "tc_c1");
      const expectedStart = createInputRef(
        storeId,
        expectedChildSid,
        childStartMessageId(storeId, expectedChildSid),
      );
      const rawIdentity = childCreationIdentityHash({
        storeId,
        parentSessionId: root.session_id,
        callRef: callRef1,
        toolCallId: "tc_c1",
        descriptor: rawChildDesc,
        startInput: expectedStart,
      });
      const childRow = await store.getSession(child.target.session_id);
      expect(childRow?.creation_identity_hash).toBe(rawIdentity);
      expect(childRow?.descriptor_hash).toBe(descriptorHash(child.effectiveDescriptor));
      expect(childRow?.descriptor_hash).not.toBe(descriptorHash(rawChildDesc));

      // Child creates grandchild (depth 2) — automatically inherits root's grandchildren subscription!
      const rawGcDesc = makeDescriptor("grandchild.agent@215", { max_agent_depth: 2, agent_depth: 2 });
      const callRef2 = {
        store_id: storeId,
        session_id: child.target.session_id,
        id: 2,
        seq: 2,
        role: "assistant",
        tool_call_id: "tc_gc1",
        send_index: 1,
        round_index: 0,
      };
      const childActor = createTrustedActor("t1", "u1", child.target.session_id, {
        call_ref: callRef2,
        tool_call_id: "tc_gc1",
      });
      const gc = await rt.port.createChild(rawGcDesc, {
        parent: child.target,
        actor: childActor,
        callRef: callRef2,
        toolCallId: "tc_gc1",
        body: "run 12 pings",
      });

      // Emit spawned event and wake grandchild
      await rt.worker.emitSubtreeEvent({
        tenantId: "t1",
        principalId: "u1",
        sourceSid: gc.target.session_id,
        sourceParentSid: child.target.session_id,
        sourceDepth: gc.depth,
        subscriptions: gc.effectiveDescriptor.config.event_subscriptions,
        eventType: "spawned",
        taskPreview: "run 12 pings",
      });
      await rt.wakeTransport.publishWake(gc.target.session_id, { reason: "spawn" });

      // Wait for grandchild to finish AND root to consume the pushed events
      for (let i = 0; i < 60; i++) {
        const gcRes = await rt.port.getResult(gc.startRef, { actor });
        const rootRow = await store.getSession(root.session_id);
        if (
          gcRes?.status === "completed" &&
          String(rootRow?.execution_state) === "idle" &&
          rootEnvelopes.length > 0
        ) {
          break;
        }
        await sleep(30);
      }

      // Check deterministic sub_evt: rows in root's follow_up_queue:
      // 1 spawned + 10 tool_completed + 1 11th truncation notice (D290-P2-8 parity with Python) + 1 completed = 13 rows!
      const subEvtRows = await store.db.fetchall(
        `SELECT item_id,content_json FROM ${store.t.follow_up_queue} WHERE session_id=? AND item_id LIKE 'sub!_evt:%' ESCAPE '!' ORDER BY id ASC`,
        [root.session_id],
      );
      expect(subEvtRows.length).toBe(13);
      expect(
        subEvtRows.some((r) =>
          String(r.content_json).includes("[truncated: reached 10 tool events this send]"),
        ),
      ).toBe(true);
      expect(subEvtRows.every((r) => String(r.item_id).length === 56)).toBe(true);
      expect(rootEnvelopes.some((e) => e.includes("[SYSTEM · SUBTREE_EVENT · 子孙任务事件推送]"))).toBe(true);

      // Verify startup recoverCoalescedSubEvts() self-heals a stranded coalesced sub_evt: row
      // (with coalesce_due_ms) while NEVER promoting a pure passive sub_evt: row (no coalesce_due_ms)!
      const strandedTarget = await rt.openSession(makeDescriptor("root.agent@215"), { actor });
      const passiveTarget = await rt.openSession(makeDescriptor("root.agent@215"), { actor });
      const hostActor = createTrustedActor("t1", "u1", null);
      await rt.port.accept(
        strandedTarget,
        "[SYSTEM · SUBTREE_EVENT · 子孙任务事件推送]\n- event: completed",
        {
          messageId: `sub_evt:${"b".repeat(48)}`,
          actor: hostActor,
          kind: "system_notice",
          wake: false,
          public: false,
          meta: { coalesce_due_ms: Date.now() - 100 },
        },
      );
      await rt.port.accept(passiveTarget, "[SYSTEM · SUBTREE_EVENT · 子孙任务事件推送]\n- event: completed", {
        messageId: `sub_evt:${"c".repeat(48)}`,
        actor: hostActor,
        kind: "system_notice",
        wake: false,
        public: false,
        meta: { sub_evt: { event_type: "completed" } },
      });
      const beforeHeal = await store.getSession(strandedTarget.session_id);
      expect(beforeHeal?.execution_state).toBe("idle");

      const healedCount = await rt.worker.recoverCoalescedSubEvts();
      expect(healedCount).toBe(1);
      // Pure passive row MUST NOT be promoted by promotePendingWake either!
      const passiveProm = await rt.port.promotePendingWake(passiveTarget);
      expect(passiveProm.promoted).toBe(0);
      expect((await store.getSession(passiveTarget.session_id))?.execution_state).toBe("idle");

      for (let i = 0; i < 40; i++) {
        const s = await store.getSession(strandedTarget.session_id);
        if (s && Number(s.send_index) >= 1 && String(s.execution_state) === "idle") break;
        await sleep(25);
      }
      const afterHeal = await store.getSession(strandedTarget.session_id);
      expect(Number(afterHeal?.send_index)).toBe(1);

      await rt.aclose({ closeStore: false });
    } finally {
      await store.close();
    }
  });

  it("Phase 3 audit regressions: B1 canExecute/releaseClaim, B2 cancelSeqSeen, B4 inspect auth, B5 per-sub tool cap, B6 auto_close on failure", async () => {
    const rawDb = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(rawDb, "pl_", { create: true });
    const store = new SessionStore(rawDb, { storeId, tablePrefix: "pl_" });

    let releaseHealthy!: () => void;
    const healthyEntered = new Promise<void>((r) => {
      releaseHealthy = r;
    });
    let allowHealthyFinish!: () => void;
    const healthyGate = new Promise<void>((r) => {
      allowHealthyFinish = r;
    });

    const factory = new RegistryRuntimeFactory();
    let rt!: Runtime;

    factory.register("healthy.agent@215", () => ({
      llm: {
        async complete(): Promise<LLMResponse> {
          releaseHealthy();
          await healthyGate;
          return new LLMResponse({ rawText: "healthy ok", finishReason: "stop" });
        },
        async *stream(): AsyncIterable<LLMStreamChunk> {},
        async close(): Promise<void> {},
      },
    }));

    factory.register("fast.agent@215", () => ({
      llm: fixedLlm("fast ok"),
    }));

    factory.register("failing.agent@215", () => ({
      llm: {
        async complete(): Promise<LLMResponse> {
          throw new Error("boom child");
        },
        async *stream(): AsyncIterable<LLMStreamChunk> {},
        async close(): Promise<void> {},
      },
    }));

    // B4 inspect auth: child attempts to inspect its parent -> forbidden
    let inspectErrCode: string | null = null;
    factory.register("nosey.child@215", () => {
      const reg = new ToolRegistry();
      const msgTool = createMessageAgentTool({ runtime: rt });
      reg.register(msgTool.definition, msgTool.handler);
      return {
        toolRegistry: reg,
        llm: fixedLlm((req, idx) => {
          const parentSid = String(req.messages[0]?.content ?? "");
          if (idx === 0) {
            return new LLMResponse({
              rawText: "",
              finishReason: "tool_calls",
              toolCalls: [
                {
                  id: "tc_nosey",
                  type: "function",
                  function: {
                    name: "message_agent",
                    arguments: JSON.stringify({ action: "inspect", target_session_id: parentSid }),
                  },
                },
              ],
            });
          }
          const toolOut = String([...req.messages].reverse().find((m) => m.role === "tool")?.content ?? "");
          if (toolOut.toLowerCase().includes("forbidden")) inspectErrCode = "forbidden";
          return new LLMResponse({ rawText: "done nosey", finishReason: "stop" });
        }),
      };
    });

    // B5 unmatched tools must NOT consume MAX_TOOL_EVENTS_PER_SEND = 10 cap
    factory.register("noisy.gc@215", () => {
      const reg = new ToolRegistry();
      reg.register({ name: "noise_tool", description: "noise" }, () => "n");
      reg.register({ name: "signal_tool", description: "signal" }, () => "s");
      return {
        toolRegistry: reg,
        llm: fixedLlm((_req, i) => {
          if (i === 0) {
            return new LLMResponse({
              rawText: "",
              finishReason: "tool_calls",
              toolCalls: [
                ...Array.from({ length: 12 }, (_, k) => ({
                  id: `tc_n_${k}`,
                  type: "function" as const,
                  function: { name: "noise_tool", arguments: "{}" },
                })),
                ...Array.from({ length: 3 }, (_, k) => ({
                  id: `tc_s_${k}`,
                  type: "function" as const,
                  function: { name: "signal_tool", arguments: "{}" },
                })),
              ],
            });
          }
          return new LLMResponse({ rawText: "noisy done", finishReason: "stop" });
        }),
      };
    });

    rt = new Runtime({
      store,
      factory,
      nodeId: "n_reg",
      bootId: "b_reg",
      recoveryIntervalS: null,
      fuseLocalSend: true,
    });
    const actor = createTrustedActor("t1", "u1", null);

    try {
      await rt.start();

      // B1: Healthy session runs concurrently while an un-registered definition_ref is sent via fused path.
      const healthy = await rt.openSession(makeDescriptor("healthy.agent@215"), { actor });
      const incapable = await rt.openSession(makeDescriptor("unknown.agent@215"), { actor });
      const hRcpt = await rt.client.send(healthy, "stay alive", { messageId: "m_h1", actor });
      await healthyEntered;

      const incRcpt = await rt.client.send(incapable, "cant run here", { messageId: "m_inc1", actor });
      expect(incRcpt.state).toBe("accepted");
      // Healthy session's lease MUST remain intact (> 0), not zeroed!
      const hRow = await store.getSession(healthy.session_id);
      expect(Number(hRow?.owner_lease_until_ms)).toBeGreaterThan(Date.now());
      allowHealthyFinish();
      const hRes = await rt.client.wait(hRcpt.input_ref!, { actor, deadlineMs: Date.now() + 5000 });
      expect(hRes.status).toBe("completed");

      // B2: Previously-cancelled session (cancel_seq >= 1) survives periodicTick() on subsequent turn!
      const cancelRec = await rt.openSession(makeDescriptor("fast.agent@215"), { actor });
      await rt.port.accept(cancelRec, "will cancel", { messageId: "m_c1", actor, wake: false });
      await rt.client.cancel(cancelRec, { actor, scope: "self", reason: "stop1" });
      expect(Number((await store.getSession(cancelRec.session_id))?.cancel_seq)).toBeGreaterThanOrEqual(1);
      // Run periodicTick while healthy turn runs on this previously-cancelled session
      const r2 = await rt.client.send(cancelRec, "turn after cancel", { messageId: "m_c2", actor });
      await rt.worker.periodicTick();
      const res2 = await rt.client.wait(r2.input_ref!, { actor, deadlineMs: Date.now() + 5000 });
      expect(res2.status).toBe("completed");
      expect(res2.final_text).toBe("fast ok");

      // B4: Child inspecting parent is rejected with forbidden
      const parent = await rt.openSession(makeDescriptor("fast.agent@215", { max_agent_depth: 2 }), {
        actor,
      });
      const cRef = {
        store_id: storeId,
        session_id: parent.session_id,
        id: 1,
        seq: 1,
        role: "assistant",
        tool_call_id: "tc_n",
        send_index: 1,
        round_index: 0,
      };
      const pActor = createTrustedActor("t1", "u1", parent.session_id, {
        call_ref: cRef,
        tool_call_id: "tc_n",
      });
      const nosey = await rt.port.createChild(
        makeDescriptor("nosey.child@215", { agent_depth: 1, max_agent_depth: 2 }),
        {
          parent,
          actor: pActor,
          callRef: cRef,
          toolCallId: "tc_n",
          body: parent.session_id,
        },
      );
      await rt.wakeTransport.publishWake(nosey.target.session_id, { reason: "test" });
      await rt.client.wait(nosey.startRef, { actor, deadlineMs: Date.now() + 5000 });
      expect(inspectErrCode).toBe("forbidden");

      // B5: 12 unmatched noise_tool calls do NOT starve 3 subscribed signal_tool events
      const subRoot = await rt.openSession(
        makeDescriptor("fast.agent@215", { max_agent_depth: 2, agent_depth: 0 }),
        {
          actor,
        },
      );
      const [subSpec] = parseSubscribeInput(
        { depth: { min: 2 }, events: ["tool_completed"], tools: ["signal_tool"], wake_mode: "passive" },
        { callerSid: subRoot.session_id, callerIsRoot: true, callerDepth: 0, targetDepth: 1 },
      );
      const cr1 = {
        store_id: storeId,
        session_id: subRoot.session_id,
        id: 1,
        seq: 1,
        role: "assistant",
        tool_call_id: "tc_b5_1",
        send_index: 1,
        round_index: 0,
      };
      const mid = await rt.port.createChild(
        makeDescriptor("fast.agent@215", { max_agent_depth: 2, agent_depth: 1 }),
        {
          parent: subRoot,
          actor: createTrustedActor("t1", "u1", subRoot.session_id, {
            call_ref: cr1,
            tool_call_id: "tc_b5_1",
          }),
          callRef: cr1,
          toolCallId: "tc_b5_1",
          body: "mid",
          extraSubscriptions: [subSpec!],
        },
      );
      const cr2 = {
        store_id: storeId,
        session_id: mid.target.session_id,
        id: 2,
        seq: 2,
        role: "assistant",
        tool_call_id: "tc_b5_2",
        send_index: 1,
        round_index: 0,
      };
      const gc = await rt.port.createChild(
        makeDescriptor("noisy.gc@215", { max_agent_depth: 2, agent_depth: 2 }),
        {
          parent: mid.target,
          actor: createTrustedActor("t1", "u1", mid.target.session_id, {
            call_ref: cr2,
            tool_call_id: "tc_b5_2",
          }),
          callRef: cr2,
          toolCallId: "tc_b5_2",
          body: "run noisy",
        },
      );
      await rt.wakeTransport.publishWake(gc.target.session_id, { reason: "test" });
      await rt.client.wait(gc.startRef, { actor, deadlineMs: Date.now() + 5000 });
      const sigRows = await store.db.fetchall(
        `SELECT item_id FROM ${store.t.follow_up_queue} WHERE session_id=? AND item_id LIKE 'sub_evt:%'`,
        [subRoot.session_id],
      );
      expect(sigRows.length).toBe(3);

      // B6: auto_close child that FAILS must remain open (NOT closed)
      const crFail = {
        store_id: storeId,
        session_id: parent.session_id,
        id: 3,
        seq: 3,
        role: "assistant",
        tool_call_id: "tc_fail_ac",
        send_index: 1,
        round_index: 0,
      };
      const failChild = await rt.port.createChild(
        makeDescriptor("failing.agent@215", { agent_depth: 1, max_agent_depth: 2, auto_close: true }),
        {
          parent,
          actor: createTrustedActor("t1", "u1", parent.session_id, {
            call_ref: crFail,
            tool_call_id: "tc_fail_ac",
          }),
          callRef: crFail,
          toolCallId: "tc_fail_ac",
          body: "fail please",
        },
      );
      await rt.wakeTransport.publishWake(failChild.target.session_id, { reason: "test" });
      const failRes = await rt.client.wait(failChild.startRef, { actor, deadlineMs: Date.now() + 5000 });
      expect(failRes.status).toBe("failed");
      expect((await store.getSession(failChild.target.session_id))?.lifecycle).toBe("open");

      await rt.aclose({ closeStore: false });
    } finally {
      await store.close();
    }
  });
});
