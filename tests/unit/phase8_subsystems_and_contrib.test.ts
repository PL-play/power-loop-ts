import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
  AgentEventBus,
  AgentEventType,
  AgentHooks,
  AgenticFold,
  AgentPipeline,
  AgentRunner,
  AgentSpec,
  AgentSpecError,
  AnthropicChatClient,
  attachJsonlSink,
  attachLoggingSink,
  attachMetricsSink,
  attachOtelSink,
  BillingReceipt,
  BUILTIN_SECTIONS,
  buildAgentSystemPrompt,
  buildExploreSubagentSystemPrompt,
  buildSkillSection,
  buildSubagentSystemPrompt,
  Charge,
  classifyProbeError,
  clearUnsupportedReasonCache,
  composeSystemPrompt,
  createDefaultToolRegistry,
  createLlmServiceFromConfig,
  createSpawnAgentTool,
  createTrustedActor,
  DEFAULT_STOP_POLICY,
  DEFAULT_VALUE_PATTERNS,
  DefaultCompactor,
  EchoLLMService,
  Estimate,
  emptyUsage,
  enforceExtractionPolicy,
  estimateTokens,
  Free,
  filteredRegistry,
  foldDue,
  getCurrentRunnerContext,
  HookPoint,
  InMemoryMetricsBackend,
  invokeDefinitionLookup,
  isReasonUnsupported,
  JsonlSink,
  LLMProviderConfig,
  LLMRequest,
  LLMResponse,
  type LLMService,
  LLMSummaryFold,
  Money,
  mergeResolvedDefinition,
  normalizeOutputSchema,
  OpenAICompatibleChatClient,
  OtelSpanBridge,
  openStore,
  outputResponseFormat,
  PricedCall,
  PricingError,
  ProjectedRepresentation,
  PrometheusBackend,
  parseStructured,
  portableToolName,
  probeCapabilities,
  RegistryRuntimeFactory,
  ResolvedAgentDefinition,
  ResponseExtractionError,
  ResponseMetrics,
  Runtime,
  RuntimeRequestError,
  registerMcpTools,
  replay,
  runAgentSpec,
  SessionBusy,
  type SessionStore,
  SqliteSink,
  StatefulAgentLoop,
  StatsDBackend,
  StdioMCPClient,
  StopPolicy,
  StructuredOutputError,
  StructuredOutputSpec,
  sanitize,
  ToolRegistry,
  trimHistory,
  twoColourPng,
  validateRuntimeDescriptor,
  verifyContextWindow,
} from "../../src/index.js";

const PG_DSN = process.env.POWER_LOOP_TEST_PG_DSN ?? "";

function makeRootDescriptor(overrides: Record<string, unknown> = {}) {
  return validateRuntimeDescriptor({
    schema_version: 2,
    kind: "agent",
    definition_ref: "agent:p8@215",
    model_profile_ref: "model:p8@215",
    tool_profile_ref: "tools:p8@215",
    hook_profile_ref: "hooks:p8@215",
    resource_profile_ref: "resources:p8@215",
    config: {},
    host_context: {},
    ...overrides,
  });
}

class ScriptedLLM implements LLMService {
  private readonly responses: (LLMResponse | ((req: LLMRequest) => LLMResponse | Promise<LLMResponse>))[];
  readonly requests: LLMRequest[] = [];
  private idx = 0;

  constructor(responses: (LLMResponse | ((req: LLMRequest) => LLMResponse | Promise<LLMResponse>))[]) {
    this.responses = responses;
  }

  async complete(req: LLMRequest): Promise<LLMResponse> {
    this.requests.push(req);
    const item = this.responses[Math.min(this.idx++, this.responses.length - 1)]!;
    return typeof item === "function" ? await item(req) : item;
  }

  async *stream(req: LLMRequest) {
    const resp = await this.complete(req);
    yield {
      deltaText: resp.rawText,
      think: resp.think,
      toolCalls: resp.toolCalls,
      tokenUsage: resp.tokenUsage,
      finishReason: resp.finishReason,
      isFinal: true,
    };
  }

  async close(): Promise<void> {}
}

describe("Phase 8 Step 1 — Store closing & retention", () => {
  const dialects: { name: string; makeStore: () => Promise<SessionStore> }[] = [
    { name: "sqlite", makeStore: () => openStore(":memory:", { tablePrefix: "p8_" }) },
  ];
  if (PG_DSN) {
    dialects.push({
      name: "postgres",
      makeStore: async () => {
        const prefix = `p8_${Math.random().toString(36).slice(2, 8)}_`;
        return openStore(PG_DSN, { tablePrefix: prefix });
      },
    });
  }

  for (const d of dialects) {
    describe(`[${d.name}]`, () => {
      let store: SessionStore;

      beforeEach(async () => {
        store = await d.makeStore();
      });

      afterEach(async () => {
        await store.close();
      });

      it("closeIfIdle rejects busy sessions, closes linked trees, and cancels active timers", async () => {
        const actor = createTrustedActor("t1", "p1");
        const rootSid = await store.createSession(makeRootDescriptor(), { actor });
        const linkedSid = await store.createSession(makeRootDescriptor(), {
          actor,
          parentSessionId: rootSid,
          cancelPropagation: "linked",
        });
        const indepSid = await store.createSession(makeRootDescriptor(), {
          actor,
          parentSessionId: rootSid,
          cancelPropagation: "independent",
        });

        await store.createTimer(linkedSid, Date.now() + 60_000, { note: "ping" });
        // Mark linked child busy -> closeIfIdle must return 'busy'
        await store.db.execute(
          `UPDATE ${store.t.sessions} SET execution_state='running', owner_node_id='n1', owner_boot_id='b1', owner_lease_until_ms=? WHERE session_id=?`,
          [Date.now() + 60_000, linkedSid],
        );
        expect(await store.closeIfIdle([rootSid])).toBe("busy");

        // Return to idle -> closeIfIdle closes root + linked child, cancels timer, leaves independent child open
        await store.db.execute(
          `UPDATE ${store.t.sessions} SET execution_state='idle', owner_node_id=NULL, owner_boot_id=NULL, owner_lease_until_ms=NULL WHERE session_id=?`,
          [linkedSid],
        );
        expect(await store.closeIfIdle([rootSid])).toBe("closed");

        const rRow = await store.getSession(rootSid);
        const lRow = await store.getSession(linkedSid);
        const iRow = await store.getSession(indepSid);
        expect(rRow?.lifecycle).toBe("closing");
        expect(lRow?.lifecycle).toBe("closing");
        expect(iRow?.lifecycle).toBe("open");

        const timers = await store.listTimers(linkedSid, { statuses: ["armed"] });
        expect(timers).toHaveLength(0);
      });

      it("deleteSessions cascades linked tree, unbinds independent child, and throws SessionBusy when busy", async () => {
        const actor = createTrustedActor("t1", "p1");
        const rootSid = await store.createSession(makeRootDescriptor(), { actor });
        const linkedSid = await store.createSession(makeRootDescriptor(), {
          actor,
          parentSessionId: rootSid,
          cancelPropagation: "linked",
        });
        const indepSid = await store.createSession(makeRootDescriptor(), {
          actor,
          parentSessionId: rootSid,
          cancelPropagation: "independent",
        });
        await store.appendMessage(rootSid, { seq: 1, role: "user", content: "hi" });

        await store.db.execute(`UPDATE ${store.t.sessions} SET wake_pending_count=1 WHERE session_id=?`, [
          linkedSid,
        ]);
        await expect(store.deleteSessions(rootSid)).rejects.toBeInstanceOf(SessionBusy);

        await store.db.execute(`UPDATE ${store.t.sessions} SET wake_pending_count=0 WHERE session_id=?`, [
          linkedSid,
        ]);
        const deleted = await store.deleteSessions(rootSid);
        expect(deleted.sort()).toEqual([linkedSid, rootSid].sort());
        expect(await store.getSession(rootSid)).toBeNull();
        expect(await store.getSession(linkedSid)).toBeNull();
        const indepRow = await store.getSession(indepSid);
        expect(indepRow).not.toBeNull();
        expect(indepRow?.parent_session_id).toBeNull();
      });

      it("purgeExpired cleans expired closed sessions, superseded projections, orphan shared:* while protecting workflow_driver start inbox & blackboard:*", async () => {
        const actor = createTrustedActor("t1", "p1");
        const now = Date.now();
        const oldTs = now - 40 * 86_400_000;

        // 1) Expired closed session with message
        const closedSid = await store.createSession(makeRootDescriptor(), { actor });
        await store.appendMessage(closedSid, { seq: 1, role: "user", content: "old msg" });
        await store.db.execute(
          `UPDATE ${store.t.sessions} SET lifecycle='closed', updated_at=? WHERE session_id=?`,
          [oldTs, closedSid],
        );
        await store.db.execute(`UPDATE ${store.t.messages} SET created_at=? WHERE session_id=?`, [
          oldTs,
          closedSid,
        ]);

        // 2) Active open session with superseded projections
        const projSid = await store.createSession(makeRootDescriptor(), { actor });
        await store.db.execute(
          `INSERT INTO ${store.t.project_messages}
             (session_id, send_index, kind, content_json, rendered_text, compact_from_send, compact_to_send, projector_version, created_at)
           VALUES (?, 1, 'user', '{}', 'u1', NULL, NULL, 1, ?)`,
          [projSid, oldTs],
        );
        await store.db.execute(
          `INSERT INTO ${store.t.project_messages}
             (session_id, send_index, kind, content_json, rendered_text, compact_from_send, compact_to_send, projector_version, created_at)
           VALUES (?, 2, 'compact', '{}', 'c1', 1, 1, 1, ?)`,
          [projSid, oldTs],
        );
        await store.db.execute(
          `INSERT INTO ${store.t.project_messages}
             (session_id, send_index, kind, content_json, rendered_text, compact_from_send, compact_to_send, projector_version, created_at)
           VALUES (?, 4, 'compact', '{}', 'c2', 1, 3, 1, ?)`,
          [projSid, now],
        );

        // 3) Open workflow_driver with start_input_message_id protected from inbox purge
        const driverSid = await store.createSession(makeRootDescriptor({ kind: "workflow_driver" }), {
          actor,
          startInputMessageId: "start_msg_1",
        });
        await store.db.execute(
          `INSERT INTO ${store.t.follow_up_queue}
             (session_id, item_id, kind, priority, wake, status, terminal_status, content_json, meta_json, request_hash, delivered_send_index, result_send_index, created_at, delivered_at, completed_at)
           VALUES (?, 'start_msg_1', 'user', 'normal', 1, 'delivered', 'completed', '{"body":"go"}', '{}', ?, 1, 1, ?, ?, ?)`,
          [driverSid, "a".repeat(64), oldTs, oldTs, oldTs],
        );
        await store.db.execute(
          `INSERT INTO ${store.t.follow_up_queue}
             (session_id, item_id, kind, priority, wake, status, terminal_status, content_json, meta_json, request_hash, delivered_send_index, result_send_index, created_at, delivered_at, completed_at)
           VALUES (?, 'other_msg_2', 'user', 'normal', 1, 'delivered', 'completed', '{"body":"old"}', '{}', ?, 1, 1, ?, ?, ?)`,
          [driverSid, "b".repeat(64), oldTs, oldTs, oldTs],
        );

        // 4) Orphan shared:* vs protected blackboard:*
        await store.db.execute(
          `INSERT INTO ${store.t.session_runtime_state} (session_id, state_key, value_json, updated_at)
           VALUES ('ghost_sess', 'shared:foo', '{}', ?), ('blackboard:team1', 'shared:board', '{}', ?)`,
          [oldTs, oldTs],
        );

        const page = await store.purgeExpired(now, { limit: 100 });
        expect(page.deleted.sessions).toBe(1);
        expect(page.deleted.messages).toBe(1);
        expect(page.deleted.projections).toBe(2); // send 1 user + send 2 superseded compact
        expect(page.deleted.inbox).toBe(1); // other_msg_2 deleted, start_msg_1 preserved
        expect(page.deleted.runtime).toBe(1); // ghost_sess shared:foo deleted, blackboard:team1 preserved

        expect(await store.getSession(closedSid)).toBeNull();
        const remainingInbox = await store.db.fetchall(
          `SELECT item_id FROM ${store.t.follow_up_queue} WHERE session_id=?`,
          [driverSid],
        );
        expect(remainingInbox.map((r) => r.item_id)).toEqual(["start_msg_1"]);

        const bbRow = await store.db.fetchone(
          `SELECT state_key FROM ${store.t.session_runtime_state} WHERE session_id='blackboard:team1'`,
        );
        expect(bbRow?.state_key).toBe("shared:board");
      });
    });
  }
});

describe("Phase 8 Step 2 — Budget, Compaction, Fold, Structured Output, StopPolicy & Prompts", () => {
  it("trimHistory preserves system prefix, tail exchanges, and atomic tool groups", () => {
    const msgs = [
      { role: "system" as const, content: "sys" },
      { role: "user" as const, content: "A".repeat(400) },
      {
        role: "assistant" as const,
        content: "",
        tool_calls: [{ id: "tc1", type: "function" as const, function: { name: "bash", arguments: "{}" } }],
      },
      { role: "tool" as const, tool_call_id: "tc1", name: "bash", content: "B".repeat(400) },
      { role: "user" as const, content: "latest question" },
      { role: "assistant" as const, content: "latest answer" },
    ];
    expect(estimateTokens(msgs)).toBeGreaterThan(200);
    const trimmed = trimHistory(msgs, 80, { keepSystem: true, keepLastN: 1 });
    expect(trimmed[0]?.role).toBe("system");
    expect(trimmed.some((m) => m.content === "latest question")).toBe(true);
    // Never leave an orphan tool row without its assistant(tool_calls)
    const hasTool = trimmed.some((m) => m.role === "tool");
    const hasCall = trimmed.some((m) => m.role === "assistant" && (m.tool_calls?.length ?? 0) > 0);
    expect(hasTool).toBe(hasCall);
  });

  it("DefaultCompactor runs inside AgentPipeline with hooks, events, and SqliteSink persistence", async () => {
    const store = await openStore(":memory:", { tablePrefix: "cmp_" });
    try {
      const sid = await store.createSession(makeRootDescriptor(), {
        actor: createTrustedActor("t", "p"),
      });
      const summaryLlm = new ScriptedLLM([
        new LLMResponse({ rawText: "<summary>Condensed decisions and facts</summary>" }),
      ]);
      const mainLlm = new ScriptedLLM([new LLMResponse({ rawText: "done after compact" })]);
      const compactor = new DefaultCompactor({
        keepLastN: 1,
        absoluteThreshold: 50,
        summaryLlm,
      });
      const hooks = new AgentHooks();
      const events: string[] = [];
      const bus = new AgentEventBus();
      bus.subscribe((ev) => events.push(ev.type));
      let hookBeforeCalled = false;
      let hookAfterCalled = false;
      hooks.register(HookPoint.COMPACT_BEFORE, () => {
        hookBeforeCalled = true;
      });
      hooks.register(HookPoint.COMPACT_AFTER, () => {
        hookAfterCalled = true;
      });

      const sink = new SqliteSink(store, sid);
      const seed = [
        { role: "user" as const, content: `Turn 1 ${"x".repeat(300)}` },
        { role: "assistant" as const, content: `Reply 1 ${"y".repeat(300)}` },
        { role: "user" as const, content: "Turn 2 short" },
      ];
      for (const m of seed) {
        await sink.onMessageAppended(m, { roundIndex: 0 });
      }

      const pipeline = new AgentPipeline({
        llm: mainLlm,
        config: { compactor, maxContextTokens: 1000 },
        hooks,
        bus,
      });
      const res = await pipeline.run(seed, {
        sessionId: sid,
        store,
        onCompaction: (plan) => sink.onCompaction(plan),
      });
      expect(res.status).toBe("completed");
      expect(res.finalText).toBe("done after compact");
      expect(hookBeforeCalled).toBe(true);
      expect(hookAfterCalled).toBe(true);
      expect(events).toContain(AgentEventType.COMPACT_APPLIED);
      expect(sink.compactionsApplied).toBe(1);

      const dbRows = await store.loadAllMessages(sid);
      expect(dbRows.filter((r) => r.state === "compacted_out").length).toBe(2);
      const noteRow = dbRows.find((r) => r.name === "compact_note");
      expect(noteRow?.content).toContain("Condensed decisions and facts");
    } finally {
      await store.close();
    }
  });

  it("LLMSummaryFold, AgenticFold, StructuredOutputSpec, StopPolicy, and SystemPromptBuilder work", async () => {
    expect(foldDue(100, 100, 1)).toBe(true);
    expect(foldDue(50, 100, 20, 10)).toBe(true);
    expect(foldDue(50, 100, 5, 10)).toBe(false);

    const foldLlm = new ScriptedLLM([
      new LLMResponse({ rawText: "<summary>Folded state</summary>" }),
      new LLMResponse({
        rawText: "",
        toolCalls: [
          {
            id: "tc_note",
            type: "function",
            function: {
              name: "note",
              arguments: JSON.stringify({ action: "add", content: "remember this", pinned: true }),
            },
          },
        ],
      }),
      new LLMResponse({ rawText: "<summary>Agentic fold</summary>" }),
    ]);
    const projRows = [
      {
        id: 1,
        session_id: "s1",
        send_index: 1,
        kind: "user" as const,
        content: { text: "work item 1" },
        rendered_text: "work item 1",
        source_seq_lo: 1,
        source_seq_hi: 1,
        compact_from_send: null,
        compact_to_send: null,
        completed_through_send_index: 1,
        projector_version: 1,
        representation_kind: "projected",
        token_estimate: 10,
        created_at: 1,
      },
    ];
    const foldCtx = {
      sessionId: "s1",
      roundIndex: 0,
      representation: new ProjectedRepresentation(),
      llm: foldLlm,
    };
    const r1 = await new LLMSummaryFold({ summaryLlm: foldLlm }).fold(projRows, foldCtx);
    expect(r1?.content.summary).toBe("Folded state");
    expect(r1?.foldedToSend).toBe(1);

    const r2 = await new AgenticFold({ summaryLlm: foldLlm }).fold(projRows, foldCtx);
    expect(r2?.content.summary).toBe("Agentic fold");
    expect(r2?.noteOps).toEqual([{ op: "add", content: "remember this", pinned: true, noteId: null }]);

    const spec = new StructuredOutputSpec({
      name: "Card",
      schema: {
        type: "object",
        properties: { answer: { type: "integer" } },
        required: ["answer"],
        additionalProperties: false,
      },
    });
    expect(spec.toOpenAIResponseFormat().type).toBe("json_schema");
    expect(parseStructured('Here it is:\n```json\n{"answer": 42}\n```', { schema: spec.schema })).toEqual({
      answer: 42,
    });
    expect(() => parseStructured('{"answer":"nope"}', { schema: spec.schema })).toThrow(
      StructuredOutputError,
    );

    expect(DEFAULT_STOP_POLICY.shutdownS).toBe(45);
    expect(() => new StopPolicy({ abortToolS: -1 })).toThrow();

    const dir = mkdtempSync(join(tmpdir(), "pl_skills_p8_"));
    try {
      mkdirSync(join(dir, "alpha"), { recursive: true });
      writeFileSync(
        join(dir, "alpha", "SKILL.md"),
        "---\nname: alpha\ndescription: Alpha helper\n---\nDo alpha.\n",
        "utf8",
      );
      const reg = createDefaultToolRegistry({ preset: "full", workspaceDir: dir, skillsDir: dir });
      expect(BUILTIN_SECTIONS.todo_discipline).toBeDefined();
      const skillSec = buildSkillSection(dir, { toolRegistry: reg });
      expect(skillSec).toContain("alpha");
      expect(skillSec).toContain("load_skill");
      const fullPrompt = buildAgentSystemPrompt({ workspaceDir: dir, toolDefinitions: reg }, "Extra rule.");
      expect(fullPrompt).toContain("# Todo Discipline");
      expect(fullPrompt).toContain("Extra rule.");
      expect(buildSubagentSystemPrompt({ workspaceDir: dir })).toContain("coding subagent");
      expect(buildExploreSubagentSystemPrompt({ workspaceDir: dir })).toContain("read-only exploration");
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe("Phase 8 Step 3 — AgentSpec, DefinitionLookup, AgentRunner & StatefulAgentLoop", () => {
  it("AgentSpec validates strictly, detects thinking/reason conflicts, normalizes output schemas, and runs inline", async () => {
    expect(() => AgentSpec.fromDict({ name: "a", system_prompt: "hi", unknown_field: 1 })).toThrow(
      AgentSpecError,
    );
    expect(() =>
      AgentSpec.fromDict({ name: "a", system_prompt: "hi", thinking: true, reason: false }),
    ).toThrow(AgentSpecError);

    const spec = AgentSpec.fromJson({ name: "helper", system_prompt: "Be concise.", thinking: true });
    expect(spec.reason).toBe(true);
    expect(composeSystemPrompt("Body", "Prefix")).toBe("Prefix\n\nBody");
    expect(composeSystemPrompt("Prefix\n\nBody", "Prefix")).toBe("Prefix\n\nBody");

    const norm = normalizeOutputSchema({
      name: "中文 Schema!",
      schema: { type: "object", properties: { ok: { type: "boolean" } } },
    });
    expect(norm.name).toMatch(/^[A-Za-z0-9_-]+$/);
    expect(outputResponseFormat(norm).type).toBe("json_schema");
    expect(() => normalizeOutputSchema({ type: "array" })).toThrow(AgentSpecError);

    const parentReg = new ToolRegistry();
    parentReg.register({ name: "a", description: "a" }, () => "a");
    parentReg.register({ name: "b", description: "b" }, () => "b");
    const subReg = filteredRegistry(parentReg, ["a", "missing"]);
    expect(subReg?.names()).toEqual(["a"]);

    const bus = new AgentEventBus();
    const seen: string[] = [];
    bus.subscribe((ev) => seen.push(`${ev.source ?? ""}:${ev.type}`));
    const res = await runAgentSpec(spec, "hello", {
      parentLoop: {
        llm: new EchoLLMService({ prefix: "sub:" }),
        eventBus: bus,
        toolRegistry: parentReg,
      },
      parentSessionId: "root_1",
    });
    expect(res.status).toBe("completed");
    expect(res.finalText).toBe("sub:hello");
    expect(seen).toContain("subagent:subagent.started");
    expect(seen).toContain("subagent:subagent.completed");

    await expect(
      runAgentSpec(spec, "hello", {
        parentLoop: { llm: new EchoLLMService() },
        executionRole: "workflow_node",
      }),
    ).rejects.toBeInstanceOf(RuntimeRequestError);
  });

  it("DefinitionLookup fails closed, enforces tool/skill ceilings, and wires into spawn_agent", async () => {
    await expect(invokeDefinitionLookup(null, { definition: "coder" })).rejects.toMatchObject({
      code: "feature_unavailable",
    });

    const resolved = new ResolvedAgentDefinition({
      name: "coder",
      systemPrompt: "Base role",
      tools: ["read_file", "grep"],
      skills: ["audit"],
      maxRounds: 6,
    });
    expect(() => mergeResolvedDefinition(resolved, { definitionName: "coder", tools: ["bash"] })).toThrow(
      RuntimeRequestError,
    );
    expect(() => mergeResolvedDefinition(resolved, { definitionName: "coder", skills: ["deploy"] })).toThrow(
      RuntimeRequestError,
    );

    const merged = mergeResolvedDefinition(resolved, {
      definitionName: "coder",
      tools: ["read_file"],
      skills: ["audit"],
      systemPrompt: "Focus on tests",
      thinking: false,
    });
    expect(merged.tools).toEqual(["read_file"]);
    expect(merged.system_prompt_prefix).toBe("Base role");
    expect(merged.system_prompt).toBe("Focus on tests");
    expect(merged.reason).toBe(false);

    // Wire end-to-end into Runtime + spawn_agent
    const store = await openStore(":memory:", { tablePrefix: "dl_" });
    const reg = new ToolRegistry();
    let capturedDefRef: string | null = null;
    const factory = new RegistryRuntimeFactory();
    const parentLlm = new ScriptedLLM([
      new LLMResponse({
        rawText: "",
        toolCalls: [
          {
            id: "tc_spawn",
            type: "function",
            function: {
              name: "spawn_agent",
              arguments: JSON.stringify({
                task: "review PR",
                definition: "reviewer",
                tools: ["read_file"],
              }),
            },
          },
        ],
      }),
      new LLMResponse({ rawText: "spawned reviewer" }),
      new LLMResponse({ rawText: "done after child result" }),
    ]);
    factory.register("agent:p8@215", () => ({
      llm: parentLlm,
      toolRegistry: reg,
    }));
    factory.register("agent:reviewer@215", (desc) => {
      capturedDefRef = desc.definition_ref;
      return { llm: new EchoLLMService({ reply: "LGTM" }) };
    });
    const rt = new Runtime({
      store,
      nodeId: "n1",
      definitionLookup: async (ctx) => {
        if (ctx.definition !== "reviewer") {
          throw new RuntimeRequestError("not_found", ctx.definition);
        }
        return new ResolvedAgentDefinition({
          name: "reviewer",
          systemPrompt: "Review carefully",
          tools: ["read_file"],
          maxRounds: 4,
          descriptor: makeRootDescriptor({ definition_ref: "agent:reviewer@215" }),
        });
      },
      factory,
    });
    const spawnTool = createSpawnAgentTool({ runtime: rt });
    reg.register(spawnTool.definition, spawnTool.handler);
    await rt.start();
    try {
      const actor = createTrustedActor("t1", "p1");
      const root = await rt.openSession(makeRootDescriptor(), { actor });
      const receipt = await rt.client.send(root, "delegate", { actor, messageId: "m_spawn_1" });
      const out = await rt.client.wait(receipt.input_ref!, { actor, deadlineMs: Date.now() + 5000 });
      expect(out.status).toBe("completed");
      // Give child a moment to execute
      await new Promise((r) => setTimeout(r, 150));
      expect(capturedDefRef).toBe("agent:reviewer@215");
    } finally {
      await rt.aclose({ timeoutS: 5 });
    }
  });

  it("AgentRunner isolates AsyncLocalStorage and StatefulAgentLoop serializes sends across loop instances + supports followUp & extendRounds", async () => {
    const r1 = new AgentRunner({ eventBus: new AgentEventBus(), hooks: new AgentHooks() });
    const r2 = new AgentRunner({ eventBus: new AgentEventBus(), hooks: new AgentHooks() });
    const [sid1, sid2] = await Promise.all([
      r1.sessionAsync(
        async () => {
          await new Promise((r) => setTimeout(r, 20));
          return getCurrentRunnerContext()?.sessionId;
        },
        { sessionId: "s1" },
      ),
      r2.sessionAsync(async () => getCurrentRunnerContext()?.sessionId, { sessionId: "s2" }),
    ]);
    expect(sid1).toBe("s1");
    expect(sid2).toBe("s2");

    const store = await openStore(":memory:", { tablePrefix: "st_" });
    try {
      const order: string[] = [];
      let releaseFirst!: () => void;
      const firstGate = new Promise<void>((r) => {
        releaseFirst = r;
      });
      let firstEntered!: () => void;
      const firstEnteredP = new Promise<void>((r) => {
        firstEntered = r;
      });

      const llm1 = new ScriptedLLM([
        async () => {
          order.push("start-1");
          firstEntered();
          await firstGate;
          order.push("end-1");
          return new LLMResponse({ rawText: "reply-1" });
        },
        new LLMResponse({ rawText: "reply-folded" }),
      ]);
      const llm2 = new ScriptedLLM([
        async () => {
          order.push("start-2");
          return new LLMResponse({ rawText: "reply-2" });
        },
      ]);

      const loopA = new StatefulAgentLoop({ llm: llm1, store });
      const loopB = new StatefulAgentLoop({ llm: llm2, store });
      const sid = await loopA.newSession();

      const p1 = loopA.send("hello-1", { sessionId: sid });
      await firstEnteredP;
      expect(loopB.extendRounds(sid, 2)).toBe(true);
      const fu = await loopB.followUp("steering-note", { sessionId: sid });
      expect(fu.mode).toBe("folded");
      const p2 = loopB.send("hello-2", { sessionId: sid });

      releaseFirst();
      const [res1, res2] = await Promise.all([p1, p2]);
      expect(order).toEqual(["start-1", "end-1", "start-2"]);
      expect(res1.finalText).toBe("reply-folded");
      expect(res2.finalText).toBe("reply-2");

      const msgs = await loopA.listMessages(sid);
      expect(msgs.length).toBeGreaterThanOrEqual(4);
      expect(await loopA.closeSession(sid)).toBe(1);
      expect(await store.getSession(sid)).toBeNull();
    } finally {
      await store.close();
    }
  });
});

describe("Phase 8 Step 4 — Thinking Control, Provider, Pricing, Metrics & Probe", () => {
  beforeEach(() => {
    clearUnsupportedReasonCache();
  });

  it("OpenAICompatibleChatClient and AnthropicChatClient translate thinking params and auto-retry once on 400 rejection", async () => {
    const seenOpenAI: Record<string, unknown>[] = [];
    let callNum = 0;
    const mockOpenAIFetch: typeof globalThis.fetch = async (_input, init) => {
      const body = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
      seenOpenAI.push(body);
      callNum += 1;
      if (callNum === 1) {
        return new Response(
          JSON.stringify({ error: { message: "reasoning cannot be disabled for this mandatory model" } }),
          { status: 400, headers: { "content-type": "application/json" } },
        );
      }
      return new Response(
        JSON.stringify({
          choices: [{ message: { content: "ok-after-fallback" }, finish_reason: "stop" }],
          usage: { prompt_tokens: 5, completion_tokens: 2, total_tokens: 7 },
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    };

    const client = new OpenAICompatibleChatClient({
      baseUrl: "https://openrouter.ai/api/v1",
      apiKey: "k",
      model: "z-ai/glm-5.3-flash",
      stream: false,
      reason: false,
      fetch: mockOpenAIFetch,
    });
    const r1 = await client.complete(new LLMRequest({ messages: [{ role: "user", content: "hi" }] }));
    expect(r1.rawText).toBe("ok-after-fallback");
    expect(seenOpenAI).toHaveLength(2);
    expect(seenOpenAI[0]?.reasoning).toEqual({ enabled: false });
    expect(seenOpenAI[1]?.reasoning).toBeUndefined();
    expect(isReasonUnsupported("https://openrouter.ai/api/v1", "z-ai/glm-5.3-flash", false)).toBe(true);

    // Subsequent call uses cache -> sends stripped payload immediately (only 1 HTTP call)
    await client.complete(new LLMRequest({ messages: [{ role: "user", content: "hi 2" }] }));
    expect(seenOpenAI).toHaveLength(3);
    expect(seenOpenAI[2]?.reasoning).toBeUndefined();

    // Anthropic thinking + 400 fallback
    const seenAnthropic: Record<string, unknown>[] = [];
    let aCalls = 0;
    const mockAnthropicFetch: typeof globalThis.fetch = async (_input, init) => {
      seenAnthropic.push(JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>);
      aCalls += 1;
      if (aCalls === 1) {
        return new Response(
          JSON.stringify({ error: { message: "thinking is not supported on this model" } }),
          {
            status: 400,
            headers: { "content-type": "application/json" },
          },
        );
      }
      const sse =
        'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"anth-ok"}}\n\n' +
        'event: message_stop\ndata: {"type":"message_stop"}\n\n';
      return new Response(sse, { status: 200, headers: { "content-type": "text/event-stream" } });
    };
    const anth = new AnthropicChatClient({
      baseUrl: "https://api.anthropic.com",
      apiKey: "k",
      model: "claude-test",
      reason: true,
      fetch: mockAnthropicFetch,
    });
    const ar = await anth.complete(new LLMRequest({ messages: [{ role: "user", content: "hi" }] }));
    expect(ar.rawText).toBe("anth-ok");
    expect(seenAnthropic[0]?.thinking).toBeDefined();
    expect(seenAnthropic[0]?.temperature).toBe(1.0);
    expect(seenAnthropic[1]?.thinking).toBeUndefined();
  });

  it("LLMProviderConfig.fromEnv falls back from POWER_LOOP_* to OPENAI_COMPAT_* and builds EchoLLMService", async () => {
    const legacy = LLMProviderConfig.fromEnv({
      env: {
        OPENAI_COMPAT_BASE_URL: "https://example.invalid/v1",
        OPENAI_COMPAT_API_KEY: "test-key",
        OPENAI_COMPAT_MODEL: "m1",
      },
    });
    expect(legacy.baseUrl).toBe("https://example.invalid/v1");
    expect(legacy.isReady).toBe(true);

    const echoCfg = LLMProviderConfig.fromEnv({
      env: { POWER_LOOP_PROVIDER: "echo", POWER_LOOP_ECHO_REPLY: "pong" },
    });
    const svc = createLlmServiceFromConfig(echoCfg);
    const resp = await svc.complete(new LLMRequest({ messages: [{ role: "user", content: "ping" }] }));
    expect(resp.rawText).toBe("pong");
  });

  it("Pricing contracts validate Money, BillingReceipt 8192-byte cap, and Free rejects paid receipts", () => {
    const m = new Money("0.125", "USD");
    expect(m.isZero()).toBe(false);
    expect(() => new Money("-1", "USD")).toThrow(PricingError);
    expect(() => new Money("1", "usd")).toThrow(PricingError);

    const receipt = new BillingReceipt({
      units: { calls: 1 },
      providerAmount: new Money("0.05", "CNY"),
      providerRequestId: "req_1",
      raw: { ok: true },
    });
    const roundtrip = BillingReceipt.fromDict(receipt.toDict());
    expect(roundtrip.providerAmount?.amount).toBe("0.05");
    expect(() => new BillingReceipt({ raw: { big: "x".repeat(9000) } })).toThrow(PricingError);

    const free = new Free("local_tool");
    const call = new PricedCall({ name: "read_file", arguments: { path: "a" }, role: "main" });
    const est = free.estimate(call);
    expect(est).toBeInstanceOf(Estimate);
    expect(est.maximum?.isZero()).toBe(true);
    const ch = free.settle(call, null, null);
    expect(ch).toBeInstanceOf(Charge);
    expect(ch.quality).toBe("free");
    expect(() => free.settle(call, receipt, null)).toThrow(PricingError);
  });

  it("ResponseMetrics extracts OpenAI, Gemini, Anthropic cache tokens and provider cost", () => {
    const metrics = new ResponseMetrics();
    const gemini = metrics.inspect({
      usageMetadata: {
        promptTokenCount: 100,
        candidatesTokenCount: 25,
        totalTokenCount: 125,
        cachedContentTokenCount: 40,
      },
    });
    expect(gemini.usage?.prompt_tokens).toBe(100);
    expect(gemini.usage?.prompt_cached_tokens).toBe(40);

    const anth = metrics.inspect({
      message: {
        usage: {
          input_tokens: 20,
          output_tokens: 10,
          cache_read_input_tokens: 50,
          cache_creation_input_tokens: 30,
        },
      },
    });
    expect(anth.usage?.prompt_tokens).toBe(100);
    expect(anth.usage?.prompt_cached_tokens).toBe(50);
    expect(anth.usage?.prompt_cache_miss_tokens).toBe(50);

    const custom = new ResponseMetrics({
      cost: { amount_path: "meta.billed", currency: "USD", on_error: "raise" },
    });
    expect(custom.inspect({ meta: { billed: "0.0042" } }).cost).toEqual({
      amount: "0.0042",
      currency: "USD",
    });
    const bad = custom.inspect({ meta: { billed: "not-a-number" } });
    expect(() => enforceExtractionPolicy(bad)).toThrow(ResponseExtractionError);
  });

  it("twoColourPng, classifyProbeError, probeCapabilities, and verifyContextWindow work deterministically", async () => {
    const png = twoColourPng([220, 30, 30], [30, 90, 220], 64);
    expect(png.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))).toBe(
      true,
    );
    expect(png.includes(Buffer.from("IHDR"))).toBe(true);
    expect(png.includes(Buffer.from("IEND"))).toBe(true);

    // 402 balance outranks image text
    const bal = classifyProbeError(
      Object.assign(new Error("402 payment required for image"), { status: 402 }),
      {
        about: ["image"],
      },
    );
    expect(bal.status).toBe("inconclusive");
    expect(bal.errorKind).toBe("balance");

    // OpenRouter 404 naming capability -> no
    const noImg = classifyProbeError(
      Object.assign(new Error("No endpoints found that support image input"), { status: 404 }),
      { about: ["image"], model: "meta-llama/llama-3.2-11b-vision-instruct" },
    );
    expect(noImg.status).toBe("no");
    expect(noImg.errorKind).toBeNull();

    // Model name containing "vision" stripped so plain model-not-found stays model_missing
    const missingModel = classifyProbeError(
      Object.assign(new Error("No endpoints found for llama-3.2-vision-instruct"), { status: 404 }),
      { about: ["image", "vision"], model: "meta/llama-3.2-vision-instruct" },
    );
    expect(missingModel.status).toBe("inconclusive");
    expect(missingModel.errorKind).toBe("model_missing");

    const cfg = new LLMProviderConfig({
      baseUrl: "https://example.invalid/v1",
      apiKey: "sk-secret1234567890",
      model: "probe-model",
    });
    const report = await probeCapabilities(cfg, {
      checks: ["json_schema", "tools", "thinking"],
      serviceFactory: () =>
        new ScriptedLLM([
          (req) => {
            if (req.responseFormat) {
              return new LLMResponse({ rawText: '{"n": 5}' });
            }
            if (req.tools) {
              return new LLMResponse({
                rawText: "",
                toolCalls: [
                  { id: "tc1", type: "function", function: { name: "get_probe_code", arguments: "{}" } },
                ],
              });
            }
            return new LLMResponse({ rawText: "51", think: "17*3 = 51" });
          },
        ]),
    });
    expect(report.checks.json_schema?.status).toBe("yes");
    expect(report.checks.tools?.status).toBe("yes");
    expect(report.checks.thinking?.status).toBe("yes");
    expect(report.capabilities()).toEqual({ supports_json_schema: true });

    let ctxStep = 0;
    const cw = await verifyContextWindow(cfg, 10_000, {
      serviceFactory: () =>
        new ScriptedLLM([
          () => {
            ctxStep += 1;
            return new LLMResponse({
              rawText: "OK",
              tokenUsage: {
                ...emptyUsage(),
                prompt_tokens: ctxStep === 1 ? 1000 : 9500,
                completion_tokens: 1,
                total_tokens: ctxStep === 1 ? 1001 : 9501,
              },
            });
          },
        ]),
    });
    expect(cw.status).toBe("yes");
  });
});

describe("Phase 8 Step 5 — Contrib Sinks, Redaction & Real Stdio MCP", () => {
  it("sanitize redacts secret keys, preserves token counts, and scrubs value secrets before truncating", () => {
    const out = sanitize(
      {
        api_key: "secret-val",
        prompt_tokens: 123,
        total_tokens: 456,
        cmd: "curl -H 'Authorization: Bearer supersecretvalue123456' https://example.com",
      },
      40,
      ["api_key", "authorization"],
      { valuePatterns: DEFAULT_VALUE_PATTERNS },
    ) as Record<string, unknown>;
    expect(out.api_key).toBe("***");
    expect(out.prompt_tokens).toBe(123);
    expect(out.total_tokens).toBe(456);
    expect(String(out.cmd)).not.toContain("supersecretvalue");
    expect(String(out.cmd)).toContain("***");
  });

  it("JsonlSink rotates .1..N, does not truncate when backupCount<=0, and replays oldest->newest", () => {
    const dir = mkdtempSync(join(tmpdir(), "pl_jsonl_p8_"));
    try {
      const logPath = join(dir, "events.jsonl");
      const bus = new AgentEventBus();
      const sink = attachJsonlSink(bus, logPath, { maxBytes: 180, backupCount: 2 });
      for (let i = 1; i <= 5; i++) {
        bus.publish({
          type: AgentEventType.ROUND_STARTED,
          data: { roundIndex: i, pad: "x".repeat(40), api_key: "sk-hidden" },
          sessionId: "s1",
          roundIndex: i,
          timestampMs: 1000 + i,
        });
      }
      sink.close();
      expect(existsSync(`${logPath}.1`)).toBe(true);
      const replayed = [...replay(logPath)];
      expect(replayed.length).toBeGreaterThanOrEqual(3);
      for (let i = 1; i < replayed.length; i++) {
        expect(replayed[i]!.timestampMs).toBeGreaterThan(replayed[i - 1]!.timestampMs);
      }
      expect(replayed[0]!.data.api_key).toBe("***");

      // backupCount <= 0 must NOT truncate history
      const noRotPath = join(dir, "norot.jsonl");
      const noRot = new JsonlSink(noRotPath, { maxBytes: 30, backupCount: 0 });
      noRot.writeLine('{"a":1,"pad":"01234567890123456789"}');
      noRot.writeLine('{"a":2,"pad":"01234567890123456789"}');
      noRot.close();
      expect(readFileSync(noRotPath, "utf8").trim().split("\n")).toHaveLength(2);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("Logging, Metrics (no double-count & error swallowing), and OTel span bridge work", () => {
    const bus = new AgentEventBus();
    const logs: string[] = [];
    attachLoggingSink(bus, { logger: { info: (l) => logs.push(l) } });

    const mem = new InMemoryMetricsBackend();
    const prom = new PrometheusBackend();
    const statsdCalls: string[] = [];
    const statsd = new StatsDBackend({
      client: {
        incr: (n, v) => statsdCalls.push(`c:${n}:${v}`),
        timing: (n, v) => statsdCalls.push(`t:${n}:${v}`),
        gauge: (n, v) => statsdCalls.push(`g:${n}:${v}`),
      },
    });
    const throwingBackend = {
      incr() {
        throw new Error("boom");
      },
      observe() {},
      gauge() {},
    };
    attachMetricsSink(bus, mem);
    attachMetricsSink(bus, prom);
    attachMetricsSink(bus, statsd);
    attachMetricsSink(bus, throwingBackend);

    const startedSpans: { name: string; ended: boolean; error: boolean }[] = [];
    const bridge = attachOtelSink(bus, {
      maxOpenSpans: 2,
      tracer: {
        startSpan(name) {
          const rec = { name, ended: false, error: false };
          startedSpans.push(rec);
          return {
            setStatus: (s) => {
              if (s.code === 2) rec.error = true;
            },
            end: () => {
              rec.ended = true;
            },
          };
        },
      },
    });

    bus.publish({
      type: AgentEventType.SESSION_STARTED,
      data: { sendIndex: 1 },
      sessionId: "s1",
      roundIndex: null,
      timestampMs: 1,
    });
    bus.publish({
      type: AgentEventType.ROUND_STARTED,
      data: { roundIndex: 0 },
      sessionId: "s1",
      roundIndex: 0,
      timestampMs: 2,
    });
    bus.publish({
      type: AgentEventType.TOOL_CALL_STARTED,
      data: { name: "bash", toolCallId: "tc1" },
      sessionId: "s1",
      roundIndex: 0,
      timestampMs: 3,
    });
    // Failed tool emits FAILED then COMPLETED(failed: true) -> must count ONCE as success=false
    bus.publish({
      type: AgentEventType.TOOL_CALL_FAILED,
      data: { name: "bash", toolCallId: "tc1" },
      sessionId: "s1",
      roundIndex: 0,
      timestampMs: 4,
    });
    bus.publish({
      type: AgentEventType.TOOL_CALL_COMPLETED,
      data: { name: "bash", toolCallId: "tc1", failed: true },
      sessionId: "s1",
      roundIndex: 0,
      timestampMs: 5,
    });
    bus.publish({
      type: AgentEventType.SESSION_ENDED,
      data: { status: "completed" },
      sessionId: "s1",
      roundIndex: 1,
      timestampMs: 6,
    });
    bridge.close();

    expect(logs.length).toBe(6);
    expect(mem.counters.get("power_loop_tool_calls{success=false,tool=bash}")).toBe(1);
    expect(mem.counters.get("power_loop_tool_calls{success=true,tool=bash}")).toBeUndefined();
    expect(prom.renderText()).toContain('power_loop_tool_calls{success="false",tool="bash"} 1');
    expect(statsdCalls).toContain("c:power_loop_tool_calls.success_false.tool_bash:1");
    expect(bridge).toBeInstanceOf(OtelSpanBridge);
    expect(startedSpans.every((s) => s.ended)).toBe(true);
    expect(startedSpans.find((s) => s.name === "power_loop.tool_call")?.error).toBe(true);
  });

  it("registerMcpTools enforces pricing/name-collision and StdioMCPClient speaks JSON-RPC 2.0 to a real child process", async () => {
    expect(portableToolName("github.search/issues")).toBe("github_search_issues");

    const collisionSource = {
      async listTools() {
        return [{ name: "a.b" }, { name: "a/b" }];
      },
      async callTool() {
        return "";
      },
    };
    const r = new ToolRegistry();
    await expect(
      registerMcpTools(r, collisionSource, { pricing: {} as Record<string, Free> }),
    ).rejects.toBeInstanceOf(PricingError);
    await expect(registerMcpTools(r, collisionSource, { pricing: new Free("test") })).rejects.toThrow(
      /both map to tool name/,
    );

    // Real stdio JSON-RPC 2.0 mock MCP server subprocess
    const serverCode = `
      const rl = require('readline').createInterface({ input: process.stdin });
      rl.on('line', (line) => {
        if (!line.trim()) return;
        const req = JSON.parse(line);
        if (req.method === 'initialize') {
          process.stdout.write(JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: '2024-11-05', capabilities: {} } }) + '\\n');
        } else if (req.method === 'tools/list') {
          process.stdout.write(JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { tools: [{ name: 'math.add', description: 'Add two numbers', inputSchema: { type: 'object', properties: { a: { type: 'number' }, b: { type: 'number' } }, required: ['a', 'b'] } }] } }) + '\\n');
        } else if (req.method === 'tools/call') {
          const { a, b } = req.params.arguments || {};
          process.stdout.write(JSON.stringify({ jsonrpc: '2.0', id: req.id, result: { content: [{ type: 'text', text: String(Number(a) + Number(b)) }] } }) + '\\n');
        }
      });
    `;
    const client = await new StdioMCPClient(process.execPath, ["-e", serverCode]).connect();
    try {
      const reg = new ToolRegistry();
      const names = await registerMcpTools(reg, client, {
        pricing: new Free("local_math"),
        prefix: "mcp_",
      });
      expect(names).toEqual(["mcp_math_add"]);
      const out = await reg.invokeAsync("mcp_math_add", { a: 19, b: 23 });
      expect(out).toBe("42");
    } finally {
      await client.aclose();
    }
  });

  it("Phase 8 audit regressions: Money zero/underflow, exactAmount, AgenticFold fallback/pin-update, StatefulAgentLoop compaction ord reload, Anthropic temp restore, and spawn_agent security guards", async () => {
    // BLOCKER-4: Money .0 / 0. / -1e-400 underflow
    expect(new Money(".0", "CNY").isZero()).toBe(true);
    expect(new Money("0.", "CNY").isZero()).toBe(true);
    expect(() => new Money("-1e-400", "CNY")).toThrow(PricingError);
    const free = new Free("zero_receipt_test");
    const call = new PricedCall({ name: "t", arguments: {}, role: "main" });
    expect(
      free.settle(call, new BillingReceipt({ providerAmount: new Money(".0", "CNY") }), null).quality,
    ).toBe("free");

    // MINOR-2: ResponseMetrics exactAmount plain decimal + readPath prototype guard + zero usage
    const metrics = new ResponseMetrics({ cost: { amount_path: "usage.cost" } });
    expect(
      metrics.inspect({ usage: { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0, cost: "1e-5" } }),
    ).toMatchObject({
      usage: { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 },
      cost: { amount: "0.00001", currency: null },
    });
    expect(new ResponseMetrics({ cost: { amount_path: "constructor.name" } }).inspect({}).cost).toBeNull();

    // BLOCKER-3: AgenticFold maxRounds=1 tool call + update pin-only + single-call fallback on throw
    const projRows = [
      {
        id: 1,
        session_id: "s1",
        send_index: 1,
        kind: "user" as const,
        content: { text: "alpha" },
        rendered_text: "alpha",
        source_seq_lo: 1,
        source_seq_hi: 1,
        compact_from_send: null,
        compact_to_send: null,
        completed_through_send_index: 1,
        projector_version: 1,
        representation_kind: "projected",
        token_estimate: 5,
        created_at: 1,
      },
    ];
    const foldCtx = { sessionId: "s1", roundIndex: 0, representation: new ProjectedRepresentation() };
    const pinOnlyLlm = new ScriptedLLM([
      new LLMResponse({
        rawText: "",
        toolCalls: [
          {
            id: "tc_u",
            type: "function",
            function: {
              name: "note",
              arguments: JSON.stringify({ action: "update", note_id: 7, pinned: true }),
            },
          },
        ],
      }),
      new LLMResponse({ rawText: "<summary>Pin-only final</summary>" }),
    ]);
    const pinRes = await new AgenticFold({ maxRounds: 1, summaryLlm: pinOnlyLlm }).fold(projRows, foldCtx);
    expect(pinRes?.content.summary).toBe("Pin-only final");
    expect(pinRes?.noteOps).toEqual([{ op: "update", content: null, pinned: true, noteId: 7 }]);

    let throwCalls = 0;
    const throwFallbackLlm = new ScriptedLLM([
      () => {
        throwCalls += 1;
        if (throwCalls === 1) throw new Error("tool call crash");
        return new LLMResponse({ rawText: "<summary>Plain fallback</summary>" });
      },
    ]);
    const fbRes = await new AgenticFold({ summaryLlm: throwFallbackLlm }).fold(projRows, foldCtx);
    expect(fbRes?.content.summary).toBe("Plain fallback");
    expect(fbRes?.noteOps).toEqual([]);

    // MINOR-4: Anthropic thinking fallback restores caller temperature
    clearUnsupportedReasonCache();
    const seenAnth: Record<string, unknown>[] = [];
    let ac = 0;
    const anth = new AnthropicChatClient({
      baseUrl: "https://api.anthropic.com",
      apiKey: "k",
      model: "claude-temp-restore",
      temperature: 0.25,
      reason: true,
      fetch: async (_u, init) => {
        seenAnth.push(JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>);
        ac += 1;
        if (ac === 1) {
          return new Response(JSON.stringify({ error: { message: "thinking unsupported" } }), {
            status: 400,
          });
        }
        return new Response('event: message_stop\ndata: {"type":"message_stop"}\n\n', {
          status: 200,
          headers: { "content-type": "text/event-stream" },
        });
      },
    });
    await anth.complete(new LLMRequest({ messages: [{ role: "user", content: "hi" }] }));
    expect(seenAnth[0]?.temperature).toBe(1.0);
    expect(seenAnth[1]?.temperature).toBe(0.25);

    // BLOCKER-2: StatefulAgentLoop preserves compact_note logical order (meta.ord) and avoids seq collisions
    const store = await openStore(":memory:", { tablePrefix: "ord_" });
    try {
      const observedRequests: {
        systemPrompt: string | null;
        messages: { role: string; name?: string; content: unknown }[];
      }[] = [];
      const sumLlm = new ScriptedLLM([new LLMResponse({ rawText: "<summary>Early summary</summary>" })]);
      const chatLlm = new ScriptedLLM([
        (req) => {
          observedRequests.push({
            systemPrompt: req.systemPrompt,
            messages: req.messages.map((m) => ({ role: m.role, name: m.name, content: m.content })),
          });
          return new LLMResponse({ rawText: "reply-ok" });
        },
      ]);
      const loop = new StatefulAgentLoop({
        llm: chatLlm,
        store,
        config: {
          compactor: new DefaultCompactor({ keepLastN: 1, absoluteThreshold: 40, summaryLlm: sumLlm }),
        },
      });
      const sid = await loop.newSession();
      await loop.send(`Turn 1 ${"x".repeat(250)}`, { sessionId: sid });
      await loop.send("Turn 2 short", { sessionId: sid }); // triggers compaction on Turn 1
      await loop.send("Turn 3 follow", { sessionId: sid }); // reloads compacted history -> compact_note must come FIRST!
      const lastReq = observedRequests[observedRequests.length - 1]!;
      // Because `compact_note` has `meta.ord = 0`, it reloads FIRST and Line 2 collapses leading system into systemPrompt
      expect(lastReq.systemPrompt).toContain("Early summary");
      expect(lastReq.messages.some((m) => m.role === "system")).toBe(false);
      expect(lastReq.messages[lastReq.messages.length - 1]?.content).toBe("Turn 3 follow");
    } finally {
      await store.close();
    }

    // BLOCKER-1: spawn_agent blocks workflow_node config injection and depth/tool escalation
    const s2 = await openStore(":memory:", { tablePrefix: "sec_" });
    const secReg = new ToolRegistry();
    const secFactory = new RegistryRuntimeFactory();
    const secParentLlm = new ScriptedLLM([
      new LLMResponse({
        rawText: "",
        toolCalls: [
          {
            id: "tc_bad_def",
            type: "function",
            function: { name: "spawn_agent", arguments: JSON.stringify({ task: "x", definition: "   " }) },
          },
          {
            id: "tc_bad_tool",
            type: "function",
            function: { name: "spawn_agent", arguments: JSON.stringify({ task: "x", tools: ["bash"] }) },
          },
        ],
      }),
      new LLMResponse({ rawText: "handled" }),
    ]);
    secFactory.register("agent:p8@215", () => ({ llm: secParentLlm, toolRegistry: secReg }));
    const secRt = new Runtime({ store: s2, nodeId: "n_sec", factory: secFactory });
    const sp = createSpawnAgentTool({ runtime: secRt });
    secReg.register(sp.definition, sp.handler);
    await secRt.start();
    try {
      const actor = createTrustedActor("t1", "p1");
      const root = await secRt.openSession(makeRootDescriptor(), { actor });
      const rec = await secRt.client.send(root, "try escalate", { actor, messageId: "m_sec_1" });
      await secRt.client.wait(rec.input_ref!, { actor, deadlineMs: Date.now() + 5000 });
      const msgs = await s2.loadAllMessages(root.session_id);
      const toolOutputs = msgs.filter((m) => m.role === "tool").map((m) => String(m.content));
      expect(toolOutputs.some((t) => t.includes("invalid_options"))).toBe(true);
      expect(toolOutputs.some((t) => t.includes("forbidden"))).toBe(true);
    } finally {
      await secRt.aclose({ timeoutS: 5 });
    }
  });
});
