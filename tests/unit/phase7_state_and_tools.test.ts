import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import {
  AgentEventBus,
  AgentEventType,
  AgentHooks,
  type AgentLoopConfig,
  AgentPipeline,
  type ClaimedBatch,
  createDefaultToolRegistry,
  createInputRef,
  createTargetRef,
  createTrustedActor,
  DEFAULT_TOOL_DEFINITIONS,
  executeBackgroundSession,
  FULL_TOOL_NAMES,
  getToolDefinitions,
  HookDirective,
  HookPoint,
  InMemoryBlackboard,
  type LLMRequest,
  LLMResponse,
  type LLMResponseInit,
  type LLMService,
  type LLMStreamChunk,
  MemoryRecallHook,
  NoteMemory,
  NotesFullError,
  openStore,
  Runtime,
  type RuntimeDescriptor,
  RuntimeEnv,
  type RuntimeFactory,
  RuntimeRequestError,
  registerBlackboardTools,
  registerWorkflowTool,
  registerWorkflowTools,
  renderNotes,
  runBoard,
  runNote,
  runRecallCompacted,
  runRecallSend,
  runScheduleWakeup,
  runTodo,
  runWithRuntimeEnv,
  runWithToolRuntimeContext,
  type SessionStore,
  StoreBlackboard,
  TimerRunner,
  TOOL_CONTEXT_STATE_KEY,
  ToolRegistry,
  validateTodos,
} from "../../src/index.js";

const PG_DSN = process.env.POWER_LOOP_TEST_PG_DSN ?? "";

function makeTempDir(prefix: string): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function makeDescriptor(overrides: Partial<RuntimeDescriptor> = {}): RuntimeDescriptor {
  return {
    schema_version: 2,
    kind: "agent",
    definition_ref: "agent:test@215",
    model_profile_ref: "model:mock@215",
    tool_profile_ref: "tools:default@215",
    hook_profile_ref: "hooks:default@215",
    resource_profile_ref: "res:default@215",
    config: {},
    host_context: {},
    ...overrides,
  };
}

type ScriptedReply = Partial<LLMResponseInit> & {
  thinkingText?: string;
  usage?: Record<string, number>;
};

class ScriptedLLM implements LLMService {
  private idx = 0;
  readonly requests: LLMRequest[] = [];
  private readonly responder: (req: LLMRequest, callIndex: number) => LLMResponse;

  constructor(responder: ((req: LLMRequest, callIndex: number) => ScriptedReply) | readonly ScriptedReply[]) {
    const toResponse = (item: ScriptedReply): LLMResponse =>
      new LLMResponse({
        rawText: item.rawText ?? "",
        think: item.think ?? item.thinkingText ?? "",
        toolCalls: item.toolCalls ?? [],
        finishReason: item.finishReason ?? (item.toolCalls?.length ? "tool_calls" : "stop"),
        tokenUsage: item.tokenUsage ?? undefined,
      });
    if (typeof responder === "function") {
      this.responder = (req, i) => toResponse(responder(req, i));
    } else {
      const list = responder;
      this.responder = (_req, i) => toResponse(list[Math.min(i, list.length - 1)] ?? { rawText: "ok" });
    }
  }

  async complete(req: LLMRequest): Promise<LLMResponse> {
    this.requests.push(req);
    const i = this.idx;
    this.idx += 1;
    return this.responder(req, i);
  }

  async *stream(req: LLMRequest): AsyncIterable<LLMStreamChunk> {
    const res = await this.complete(req);
    yield {
      deltaText: res.rawText,
      think: res.think,
      toolCalls: res.toolCalls,
      tokenUsage: res.tokenUsage,
      finishReason: res.finishReason,
      isFinal: true,
    };
  }

  async close(): Promise<void> {}
}

async function openTestStore(
  dialect: "sqlite" | "postgres",
  prefix = `p7_${Math.random().toString(36).slice(2, 8)}_`,
): Promise<{ store: SessionStore; cleanup: () => Promise<void> }> {
  if (dialect === "postgres") {
    const store = await openStore(PG_DSN, { tablePrefix: prefix });
    return {
      store,
      cleanup: async () => {
        const tables = [
          `${prefix}project_messages`,
          `${prefix}session_runtime_state`,
          `${prefix}messages`,
          `${prefix}follow_up_queue`,
          `${prefix}sessions`,
          `${prefix}schema_migrations`,
        ];
        for (const t of tables) {
          await store.db.execute(`DROP TABLE IF EXISTS ${t} CASCADE`).catch(() => {});
        }
        await store.close();
      },
    };
  }
  const dir = makeTempDir("pl-p7-sqlite-");
  const dbPath = path.join(dir, "test.sqlite");
  const store = await openStore(`sqlite:///${dbPath}`);
  return {
    store,
    cleanup: async () => {
      await store.close();
      fs.rmSync(dir, { recursive: true, force: true });
    },
  };
}

describe("Phase 7: Durable Timers, Notes/Memory, Todos/Board, Recall, Background, Workflow Tools & Presets", () => {
  const cleanups: (() => Promise<unknown> | unknown)[] = [];

  afterEach(async () => {
    while (cleanups.length > 0) {
      const fn = cleanups.pop()!;
      await fn();
    }
  });

  const dialects: ("sqlite" | "postgres")[] = PG_DSN ? ["sqlite", "postgres"] : ["sqlite"];

  for (const dialect of dialects) {
    it(`[${dialect}] durable timers: idempotency, 10-timer cap, workflow_node rejection, TimerRunner firing/hooks/recovery`, async () => {
      const { store, cleanup } = await openTestStore(dialect);
      cleanups.push(cleanup);

      const actor = createTrustedActor("t1", "u1", null);
      const sid = await store.createSession(makeDescriptor(), { actor });
      const wfNodeSid = await store.createSession(makeDescriptor({ config: { workflow_node: true } }), {
        actor,
      });

      // workflow_node sessions cannot create timers
      await expect(store.createTimer(wfNodeSid, Date.now() + 10_000, { note: "forbidden" })).rejects.toThrow(
        RuntimeRequestError,
      );

      // Idempotent creation via operationId
      const t1 = await store.createTimer(sid, Date.now() - 1000, {
        note: "one-shot check",
        operationId: "op-1",
      });
      const t1Dup = await store.createTimer(sid, Date.now() + 99_000, {
        note: "different",
        operationId: "op-1",
      });
      expect(t1Dup.timer_id).toBe(t1.timer_id);
      expect(t1Dup.note).toBe("one-shot check");

      // Recurring timer
      const t2 = await store.createTimer(sid, Date.now() - 500, {
        note: "heartbeat",
        intervalS: 30,
      });
      expect(t2.timer_id).toBe(2);

      // 10-timer cap
      for (let i = 0; i < 8; i++) {
        await store.createTimer(sid, Date.now() + 60_000, { note: `extra-${i}` });
      }
      await expect(store.createTimer(sid, Date.now() + 60_000, { note: "overflow" })).rejects.toMatchObject({
        code: "timer_limit_reached",
      });

      // Cancel extras so only t1 and t2 are due
      for (let id = 3; id <= 10; id++) {
        const ok = await store.transitionTimer(sid, id, { fromStatus: "armed", toStatus: "cancelled" });
        expect(ok).toBe(true);
      }

      // Wire TimerRunner with Runtime + Hooks + EventBus
      const receivedInputs: string[] = [];
      const llm = new ScriptedLLM((req) => {
        const lastUser = [...req.messages].reverse().find((m) => m.role === "user");
        receivedInputs.push(String(lastUser?.content ?? ""));
        return {
          rawText: "acknowledged",
          thinkingText: "",
          toolCalls: [],
          finishReason: "stop",
          usage: { input_tokens: 5, output_tokens: 3, total_tokens: 8 },
        };
      });
      const factory: RuntimeFactory = {
        canExecute: () => true,
        preflight: async () => {},
        build: async () => ({ llm }),
      };
      const hooks = new AgentHooks();
      const bus = new AgentEventBus();
      const firedEvents: Record<string, unknown>[] = [];
      bus.subscribe((ev) => {
        if (ev.type === AgentEventType.TIMER_FIRED) firedEvents.push(ev.data);
      });

      const rt = new Runtime({
        store,
        factory,
        nodeId: "node_t",
        recoveryIntervalS: null,
        hooks,
        eventBus: bus,
      });
      cleanups.push(() => rt.aclose({ closeStore: false }));
      await rt.start();

      const runner = new TimerRunner({ store, client: rt.client, hooks, eventBus: bus });
      const firedCount = await runner.scanOnce();
      expect(firedCount).toBe(2);

      const after1 = await store.getTimer(sid, t1.timer_id);
      expect(after1?.status).toBe("fired");
      expect(after1?.fire_count).toBe(1);

      const after2 = await store.getTimer(sid, t2.timer_id);
      expect(after2?.status).toBe("armed");
      expect(after2?.fire_count).toBe(1);
      expect(after2!.due_at).toBeGreaterThan(Date.now());

      expect(firedEvents).toHaveLength(2);
      expect(firedEvents.map((e) => e.outcome)).toEqual(["accepted", "accepted"]);

      // Wait briefly for worker to process the fired timer wake messages
      await new Promise((r) => setTimeout(r, 150));
      expect(receivedInputs.some((s) => s.includes("<timer id=1>") && s.includes("one-shot check"))).toBe(
        true,
      );

      // Hook SKIP / BREAK / postponeS
      const tSkip = await store.createTimer(sid, Date.now() - 10, { note: "skip me" });
      const tBreak = await store.createTimer(sid, Date.now() - 10, { note: "cancel me" });
      const tPostpone = await store.createTimer(sid, Date.now() - 10, { note: "postpone me" });
      hooks.register(HookPoint.TIMER_FIRE, (ctx) => {
        if (ctx.timerId === tSkip.timer_id) return HookDirective.SKIP;
        if (ctx.timerId === tBreak.timer_id) return HookDirective.BREAK;
        if (ctx.timerId === tPostpone.timer_id) {
          ctx.postponeS = 120;
        }
        return undefined;
      });
      await runner.scanOnce();
      expect((await store.getTimer(sid, tSkip.timer_id))?.status).toBe("fired");
      expect((await store.getTimer(sid, tBreak.timer_id))?.status).toBe("cancelled");
      const postRow = await store.getTimer(sid, tPostpone.timer_id);
      expect(postRow?.status).toBe("armed");
      expect(postRow!.due_at).toBeGreaterThan(Date.now() + 60_000);

      // Inject non-timer runtime state with string updated_at & non-object JSON to ensure guarded SQL never crashes PG/MySQL
      await store.putRuntimeState(sid, "custom:non_timer", { updated_at: "not-an-int", due_at: "bad" });
      await store.putRuntimeState(sid, "custom:array_val", ["a", "b"]);

      // Stale firing recovery: one-shot -> cancelled (never replayed), periodic -> armed + advanced due_at
      const tStaleOnce = await store.createTimer(sid, Date.now() - 1000, { note: "stale once" });
      const tStalePeriodic = await store.createTimer(sid, Date.now() - 1000, {
        note: "stale periodic",
        intervalS: 60,
      });
      await store.transitionTimer(sid, tStaleOnce.timer_id, { fromStatus: "armed", toStatus: "firing" });
      await store.transitionTimer(sid, tStalePeriodic.timer_id, { fromStatus: "armed", toStatus: "firing" });
      await new Promise((r) => setTimeout(r, 5));
      const recovered = await store.recoverStaleFiringTimers({ olderThanMs: 0 });
      expect(recovered).toBeGreaterThanOrEqual(2);
      const afterStaleOnce = await store.getTimer(sid, tStaleOnce.timer_id);
      expect(afterStaleOnce?.status).toBe("cancelled");
      expect(afterStaleOnce?.fire_count).toBe(1);
      const afterStalePeriodic = await store.getTimer(sid, tStalePeriodic.timer_id);
      expect(afterStalePeriodic?.status).toBe("armed");
      expect(afterStalePeriodic?.fire_count).toBe(1);
      expect(afterStalePeriodic!.due_at).toBeGreaterThan(Date.now());

      // StoreTimerBackend.cancel() cancels a currently firing recurring timer
      await store.transitionTimer(sid, tStalePeriodic.timer_id, { fromStatus: "armed", toStatus: "firing" });
      expect(await rt.timerBackend!.cancel({ sessionId: sid }, tStalePeriodic.timer_id)).toBe(true);
      expect((await store.getTimer(sid, tStalePeriodic.timer_id))?.status).toBe("cancelled");

      // finishFiringTimer(unknown=true) preserves prior last_fired_at and pruneTimers removes 'unknown'
      const tUnknown = await store.createTimer(sid, Date.now() - 1000, { note: "uncertain" });
      await store.transitionTimer(sid, tUnknown.timer_id, { fromStatus: "armed", toStatus: "firing" });
      const finishedUnknown = await store.finishFiringTimer(sid, tUnknown.timer_id, { unknown: true });
      expect(finishedUnknown?.status).toBe("unknown");
      expect(finishedUnknown?.last_fired_at).toBeNull();

      // Prune terminal timers (fired, cancelled, unknown)
      const pruned = await store.pruneTimers(sid, {
        olderThanMs: 0,
        nowMs: Math.max(Date.now(), finishedUnknown?.updated_at ?? 0) + 1000,
      });
      expect(pruned).toBeGreaterThanOrEqual(3);
      expect(await store.getTimer(sid, tUnknown.timer_id)).toBeNull();
    });
  }

  it("child agent schedule_wakeup suspends in waiting_continuation until timer fires, then delivers final result to parent", async () => {
    const { store, cleanup } = await openTestStore("sqlite");
    cleanups.push(cleanup);

    let childCalls = 0;
    const childLlm = new ScriptedLLM((req) => {
      childCalls += 1;
      const lastUser = String([...req.messages].reverse().find((m) => m.role === "user")?.content ?? "");
      if (childCalls === 1) {
        return {
          rawText: "",
          thinkingText: "",
          toolCalls: [
            {
              id: "tc_wake",
              type: "function",
              function: {
                name: "schedule_wakeup",
                arguments: JSON.stringify({ delay_seconds: 5, note: "finish report" }),
              },
            },
          ],
          finishReason: "tool_calls",
          usage: { input_tokens: 10, output_tokens: 5, total_tokens: 15 },
        };
      }
      if (childCalls === 2) {
        return {
          rawText: "",
          thinkingText: "",
          toolCalls: [
            {
              id: "tc_pass",
              type: "function",
              function: { name: "pass_turn", arguments: JSON.stringify({ reason: "waiting for timer" }) },
            },
          ],
          finishReason: "tool_calls",
          usage: { input_tokens: 10, output_tokens: 5, total_tokens: 15 },
        };
      }
      return {
        rawText: `Child done after wakeup: ${lastUser.includes("finish report") ? "YES" : "NO"}`,
        thinkingText: "",
        toolCalls: [],
        finishReason: "stop",
        usage: { input_tokens: 10, output_tokens: 5, total_tokens: 15 },
      };
    });

    const registry = createDefaultToolRegistry({ preset: "full" });
    const factory: RuntimeFactory = {
      canExecute: () => true,
      preflight: async () => {},
      build: async () => ({ llm: childLlm, toolRegistry: registry }),
    };

    const rt = new Runtime({ store, factory, nodeId: "node_child_timer", recoveryIntervalS: null });
    cleanups.push(() => rt.aclose({ closeStore: false }));
    await rt.start();

    const hostActor = createTrustedActor("t1", "u1", null);
    const parentTarget = await rt.openSession(makeDescriptor(), { actor: hostActor });
    const parentActor = createTrustedActor("t1", "u1", parentTarget.session_id);
    const childCreated = await rt.port.createChild(makeDescriptor({ config: { agent_depth: 1 } }), {
      parent: parentTarget,
      actor: parentActor,
      callRef: {
        store_id: store.storeId,
        session_id: parentTarget.session_id,
        id: 1,
        seq: 1,
        role: "assistant",
        tool_call_id: "tc_spawn",
        send_index: 1,
        round_index: 0,
      },
      toolCallId: "tc_spawn",
      body: "do delayed work",
    });

    await rt.wakeTransport.publishWake(childCreated.target.session_id, { reason: "spawn" });
    // Wait for child's first turn to suspend in waiting_continuation
    for (let i = 0; i < 40; i++) {
      const qrow = await store.db.fetchone(
        `SELECT status FROM ${store.t.follow_up_queue} WHERE session_id=? AND item_id=?`,
        [childCreated.target.session_id, childCreated.startRef.message_id],
      );
      if (qrow && String(qrow.status) === "waiting_continuation") break;
      await new Promise((r) => setTimeout(r, 25));
    }

    const qSuspended = await store.db.fetchone(
      `SELECT status FROM ${store.t.follow_up_queue} WHERE session_id=? AND item_id=?`,
      [childCreated.target.session_id, childCreated.startRef.message_id],
    );
    expect(String(qSuspended?.status)).toBe("waiting_continuation");
    // Parent should NOT have received an agent_result yet!
    const parentBefore = await store.db.fetchall(
      `SELECT item_id FROM ${store.t.follow_up_queue} WHERE session_id=? AND kind='agent_result'`,
      [parentTarget.session_id],
    );
    expect(parentBefore).toHaveLength(0);

    // Fast-forward timer due_at so TimerRunner fires it immediately
    const timers = await store.listTimers(childCreated.target.session_id);
    expect(timers).toHaveLength(1);
    await store.transitionTimer(childCreated.target.session_id, timers[0]!.timer_id, {
      fromStatus: "armed",
      toStatus: "armed",
      dueAt: Date.now() - 1000,
    });
    const runner = new TimerRunner({ store, client: rt.client });
    expect(await runner.scanOnce()).toBe(1);

    // Now child wakes up, completes, and delivers final agent_result to parent!
    const finalRes = await rt.client.wait(childCreated.startRef, {
      actor: parentActor,
      deadlineMs: Date.now() + 5000,
    });
    expect(finalRes.status).toBe("completed");
    expect(finalRes.final_text).toBe("Child done after wakeup: YES");

    const parentAfter = await store.db.fetchall(
      `SELECT item_id FROM ${store.t.follow_up_queue} WHERE session_id=? AND kind='agent_result'`,
      [parentTarget.session_id],
    );
    expect(parentAfter).toHaveLength(1);
  });

  it("schedule_wakeup tool action inference & validation", async () => {
    const { store, cleanup } = await openTestStore("sqlite");
    cleanups.push(cleanup);
    const actor = createTrustedActor("t1", "u1", null);
    const sid = await store.createSession(makeDescriptor(), { actor });

    await runWithToolRuntimeContext(
      { sessionId: sid, store, sendIndex: 1, assistantSeq: 2, toolCallId: "tc_1" },
      async () => {
        expect(await runScheduleWakeup({})).toBe("No wake-ups scheduled.");
        const res = await runScheduleWakeup({ delay_seconds: 10, note: "check build" });
        expect(res).toContain("Wake-up #1 scheduled in 10s");
        const list = await runScheduleWakeup({});
        expect(list).toContain("#1");
        expect(list).toContain("check build");
        const cancel = await runScheduleWakeup({ timer_id: 1 });
        expect(cancel).toBe("Wake-up #1 cancelled.");
        expect(await runScheduleWakeup({})).toBe("No wake-ups scheduled.");
      },
    );
  });

  it("notes, NoteMemory, MemoryRecallHook (ephemeral tail injection), todos, and board tools", async () => {
    const { store, cleanup } = await openTestStore("sqlite");
    cleanups.push(cleanup);
    const actor = createTrustedActor("t1", "u1", null);
    const sid = await store.createSession(makeDescriptor(), { actor });

    const policy = { maxNotes: 3, maxNoteChars: 200, injectMaxChars: 120, eviction: "fifo" as const };

    await runWithToolRuntimeContext(
      {
        sessionId: sid,
        store,
        sendIndex: 1,
        assistantSeq: 1,
        toolCallId: "tc_n",
        config: { notesPolicy: policy },
      },
      async () => {
        expect(await runNote({ action: "list" })).toContain("no notes yet");
        expect(await runNote({ action: "add", content: "pinned rule", pinned: true, key: "rule" })).toContain(
          "noted as #1 [key=rule]",
        );
        expect(await runNote({ action: "add", content: "first temp fact" })).toContain("noted as #2");
        expect(await runNote({ action: "add", content: "second temp fact" })).toContain("noted as #3");
        // Keyed upsert consumes 0 extra slots
        expect(
          await runNote({ action: "update", key: "rule", content: "pinned rule v2", pinned: true }),
        ).toContain("note #1 [key=rule] updated");
        expect(await store.countNotes(sid)).toBe(3);
        // FIFO eviction drops oldest UNPINNED (#2), keeping pinned #1
        expect(await runNote({ action: "add", content: "third temp fact" })).toContain("noted as #4");
        const listed = await store.listNotes(sid);
        expect(listed.map((n) => n.note_id)).toEqual([1, 3, 4]);

        // Render budget preserves pinned and elides older unpinned
        const rendered = renderNotes(listed, { policy: { ...policy, injectMaxChars: 55 } });
        expect(rendered).toContain("#1 [pinned] [key=rule] pinned rule v2");
        expect(rendered).toContain("hidden by budget");

        // Delete by key
        expect(await runNote({ action: "delete", key: "rule" })).toContain("note #1 [key=rule] deleted");
      },
    );

    // Reject eviction policy throws NotesFullError
    const rejectPolicy = { maxNotes: 2, maxNoteChars: 200, injectMaxChars: 500, eviction: "reject" as const };
    await runWithToolRuntimeContext(
      {
        sessionId: sid,
        store,
        sendIndex: 1,
        assistantSeq: 2,
        toolCallId: "tc_n2",
        config: { notesPolicy: rejectPolicy },
      },
      async () => {
        await expect(runNote({ action: "add", content: "will reject" })).rejects.toThrow(NotesFullError);
      },
    );

    // NoteMemory + MemoryRecallHook injects ephemerally at tail without persisting to pl_messages
    const llm = new ScriptedLLM([{ rawText: "done" }]);
    const bus = new AgentEventBus();
    const memEvents: string[] = [];
    bus.subscribe((ev) => {
      if (ev.type === AgentEventType.MEMORY_RECALLED) memEvents.push(ev.type);
    });
    const config: AgentLoopConfig = { memory: new NoteMemory(store) };
    const pipeline = new AgentPipeline({ llm, config, bus });
    expect(pipeline.hooks.has(MemoryRecallHook.NAME, HookPoint.LLM_BEFORE)).toBe(true);

    const rt = new Runtime({
      store,
      factory: { canExecute: () => true, preflight: async () => {}, build: async () => ({ llm }) },
      nodeId: "node_mem",
      recoveryIntervalS: null,
    });
    cleanups.push(() => rt.aclose({ closeStore: false }));
    const { batch } = await rt.port.acceptAndClaim(createTargetRef(store.storeId, sid), "hello", {
      messageId: "m_mem_1",
      actor,
      nodeId: "node_mem",
      bootId: "b1",
    });
    await pipeline.runTurn(batch!, rt.port);

    expect(memEvents).toEqual([AgentEventType.MEMORY_RECALLED]);
    const sentMsgs = llm.requests[0]!.messages;
    // Line 2 sanitizer converts non-leading `system(memory_notes)` into `[Recalled Memory]` user content
    // and merges adjacent user messages so strict providers never see a mid-conversation `system` role.
    expect(sentMsgs.some((m) => m.role === "system")).toBe(false);
    expect(sentMsgs[sentMsgs.length - 1]?.role).toBe("user");
    expect(String(sentMsgs[sentMsgs.length - 1]?.content)).toContain("[Recalled Memory]");
    expect(String(sentMsgs[sentMsgs.length - 1]?.content)).toContain("third temp fact");
    // Persisted messages must NOT contain memory_notes
    const storedMsgs = await store.loadAllMessages(sid);
    expect(storedMsgs.some((m) => m.name === "memory_notes")).toBe(false);

    // Todos validation & store persistence (1:1 Python `text` field & `delegated` = in_progress non-self only)
    expect(() =>
      validateTodos([
        { text: "a", status: "in_progress", owner: "self" },
        { text: "b", status: "in_progress", owner: "self" },
      ]),
    ).toThrow(/Only one self item/);
    expect(() => validateTodos([{ text: "a", status: "in_progress", owner: "subagent" }])).toThrow(
      /requires a non-empty ref/,
    );
    await runWithToolRuntimeContext(
      { sessionId: sid, store, sendIndex: 1, assistantSeq: 3, toolCallId: "tc_todo" },
      async () => {
        const rendered = await runTodo([
          { text: "setup", status: "completed" },
          { text: "coding", status: "in_progress" },
          { text: "child task", status: "in_progress", owner: "subagent", ref: "sess_child" },
          { text: "queued child", status: "pending", owner: "subagent", ref: "sess_child2" },
        ]);
        expect(rendered).toContain("[x] 1. setup");
        expect(rendered).toContain("[>] 2. coding");
        expect(rendered).toContain("[~ subagent:sess_child] 3. child task");
        expect(rendered).toContain("(1/4 completed)");
      },
    );
    const savedTodo = await store.getRuntimeState<Record<string, unknown>>(sid, "todo");
    expect(savedTodo?.counts).toEqual({ total: 4, completed: 1, delegated: 1 });

    // Blackboard tool (both StoreBlackboard & InMemoryBlackboard)
    const storeBoard = new StoreBlackboard(store);
    const env = new RuntimeEnv({ blackboard: storeBoard, blackboardId: "room_42" });
    await runWithRuntimeEnv(env, async () => {
      expect(await runBoard({ action: "read" })).toBe("Blackboard is empty.");
      expect(await runBoard({ action: "post", text: "API ready", kind: "status", status: "open" })).toContain(
        "Posted #1",
      );
      expect(await runBoard({ action: "update", entry_id: 1, status: "done" })).toContain("Updated #1");
      const text = await runBoard({ action: "read" });
      expect(text).toContain("API ready");
      expect(text).toContain("status·done");
      expect(await runBoard({ action: "remove", entry_id: 1 })).toContain("Removed #1");
    });

    const memBoard = new InMemoryBlackboard();
    const boardReg = new ToolRegistry();
    registerBlackboardTools(boardReg, { blackboard: memBoard, blackboardId: "b_mem" });
    expect(await boardReg.invokeAsync("board", { action: "post", text: "hi mem" })).toContain("Posted #1");
  });

  it("history recall: recall_compacted, recall_send (map/seq/cursor/sub_session/base64 screening/output_file/group_id)", async () => {
    const { store, cleanup } = await openTestStore("sqlite");
    cleanups.push(cleanup);
    const wsDir = makeTempDir("pl-p7-recall-ws-");
    cleanups.push(() => fs.rmSync(wsDir, { recursive: true, force: true }));

    const actor = createTrustedActor("t1", "u1", null);
    const sid = await store.createSession(makeDescriptor(), { actor });
    const childSid = await store.createSession(makeDescriptor(), {
      actor: createTrustedActor("t1", "u1", sid),
      parentSessionId: sid,
    });
    const unrelatedSid = await store.createSession(makeDescriptor(), { actor });

    // Populate compacted_out and active messages on parent + child
    await store.appendMessage(sid, {
      seq: 1,
      role: "user",
      content: "ancient secret keyword alpha",
      state: "compacted_out",
      sendIndex: 1,
    });
    await store.appendMessage(sid, {
      seq: 2,
      role: "assistant",
      content: "older reply beta",
      state: "compacted_out",
      sendIndex: 1,
    });
    await store.appendMessage(sid, {
      seq: 3,
      role: "assistant",
      content: "",
      toolCalls: [
        { id: "call_read", type: "function", function: { name: "read_file", arguments: '{"path":"a.txt"}' } },
      ],
      state: "active",
      sendIndex: 2,
    });
    await store.appendMessage(sid, {
      seq: 4,
      role: "tool",
      name: "read_file",
      toolCallId: "call_read",
      content:
        "hello data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg== world",
      meta: { _assistant_seq: 3 },
      state: "active",
      sendIndex: 2,
    });
    await store.appendMessage(childSid, {
      seq: 1,
      role: "assistant",
      content: "child secret report",
      state: "active",
      sendIndex: 1,
    });

    // Archive group entry in tool_context.v1
    await store.putRuntimeState(sid, TOOL_CONTEXT_STATE_KEY, {
      archive: {
        groups: {
          g_test1: {
            send_index: 2,
            members: [{ send_index: 2, seq: 4, call_id: "call_read", name: "read_file" }],
          },
        },
      },
    });

    const env = new RuntimeEnv({ workspaceDir: wsDir });
    await runWithRuntimeEnv(env, () =>
      runWithToolRuntimeContext(
        { sessionId: sid, store, sendIndex: 3, assistantSeq: 5, toolCallId: "tc_r" },
        async () => {
          // recall_compacted
          const comp = await runRecallCompacted({ query: "alpha" });
          expect(comp).toContain("1 of 1 compacted message(s)");
          expect(comp).toContain("ancient secret keyword alpha");

          // recall_send map listing (base64 screened!)
          const map = await runRecallSend({ send_index: 2 });
          expect(map).toContain("send #2 — 2 message(s)");
          expect(map).toContain("[inline-base64-omitted]");
          expect(map).not.toContain("iVBORw0KGgo");

          // recall_send single row seq (includes original assistant call)
          const single = await runRecallSend({ send_index: 2, seq: 4 });
          expect(single).toContain("[seq 3 · assistant call · read_file]");
          expect(single).toContain('{"path":"a.txt"}');
          expect(single).toContain("[inline-base64-omitted]");

          // recall_send signed cursor paging & tamper rejection
          const page1Raw = await runRecallSend({ limit: 1 });
          const page1 = JSON.parse(page1Raw) as { records: { seq: number }[]; next_cursor: string };
          expect(page1.records).toHaveLength(1);
          expect(page1.next_cursor).toBeTruthy();

          const page2Raw = await runRecallSend({ limit: 1, cursor: page1.next_cursor });
          const page2 = JSON.parse(page2Raw) as { records: { seq: number }[] };
          expect(page2.records[0]?.seq).toBe(2);

          const forgedRaw = await runRecallSend({
            limit: 1,
            cursor: Buffer.from(
              JSON.stringify({ v: 1, s: "messages", si: null, c: 1, m: "badmac" }),
            ).toString("base64url"),
          });
          expect(JSON.parse(forgedRaw).status).toBe("error");

          // sub_session direct child allowed; unrelated session rejected
          const childRes = JSON.parse(await runRecallSend({ sub_session: childSid })) as {
            status: string;
            records: { content: string }[];
          };
          expect(childRes.status).toBe("ok");
          expect(childRes.records[0]?.content).toBe("child secret report");

          const forbiddenRes = JSON.parse(await runRecallSend({ sub_session: unrelatedSid })) as {
            status: string;
            error: string;
          };
          expect(forbiddenRes.status).toBe("error");
          expect(forbiddenRes.error).toContain("access_denied");

          // Nonexistent sub_session returns same access_denied (no existence oracle)
          const missingSub = JSON.parse(await runRecallSend({ sub_session: "sess_does_not_exist" })) as {
            status: string;
            error: string;
          };
          expect(missingSub.status).toBe("error");
          expect(missingSub.error).toContain("access_denied");

          // output_file JSONL export (refuses overwrite on second call)
          const exp = JSON.parse(
            await runRecallSend({ send_index: 2, output_file: "exports/send2.jsonl" }),
          ) as {
            status: string;
            records: number;
          };
          expect(exp.status).toBe("exported");
          expect(exp.records).toBe(2);
          const lines = fs.readFileSync(path.join(wsDir, "exports/send2.jsonl"), "utf8").trim().split("\n");
          expect(lines).toHaveLength(2);
          const expDup = JSON.parse(
            await runRecallSend({ send_index: 2, output_file: "exports/send2.jsonl" }),
          ) as { status: string; error: string };
          expect(expDup.status).toBe("error");
          expect(expDup.error).toContain("already exists");

          // group_id archive recall
          const gList = JSON.parse(await runRecallSend({ send_index: 2, group_id: "g_test1" })) as {
            count: number;
            items: { seq: number }[];
          };
          expect(gList.count).toBe(1);
          expect(gList.items[0]?.seq).toBe(4);
          const gItem = JSON.parse(await runRecallSend({ send_index: 2, group_id: "g_test1", item: 0 })) as {
            representation: string;
            arguments: string;
          };
          expect(gItem.representation).toBe("original");
          expect(gItem.arguments).toBe('{"path":"a.txt"}');
        },
      ),
    );
  });

  it("background_run end-to-end on Runtime (run bash, tool, check/list/wait/cancel, replay & hash guards)", async () => {
    const { store, cleanup } = await openTestStore("sqlite");
    cleanups.push(cleanup);
    const wsDir = makeTempDir("pl-p7-bg-ws-");
    cleanups.push(() => fs.rmSync(wsDir, { recursive: true, force: true }));

    const registry = createDefaultToolRegistry({ preset: "full", workspaceDir: wsDir });
    registry.register(
      {
        name: "async_echo",
        description: "Async-capable echo tool",
        asyncCapable: true,
        inputSchema: { type: "object", properties: { msg: { type: "string" } }, required: ["msg"] },
      },
      async (args) => `echo:${String(args.msg)}`,
    );

    const parentOutputs: string[] = [];
    let parentCall = 0;
    const llm = new ScriptedLLM((req) => {
      parentCall += 1;
      if (parentCall === 1) {
        return {
          rawText: "",
          thinkingText: "",
          toolCalls: [
            {
              id: "tc_bg_1",
              type: "function",
              function: {
                name: "background_run",
                arguments: JSON.stringify({ action: "run", command: "echo hello_from_bg" }),
              },
            },
            {
              id: "tc_bg_2",
              type: "function",
              function: {
                name: "background_run",
                arguments: JSON.stringify({
                  action: "tool",
                  tool: "async_echo",
                  args: { msg: "pong" },
                }),
              },
            },
          ],
          finishReason: "tool_calls",
          usage: { input_tokens: 10, output_tokens: 5, total_tokens: 15 },
        };
      }
      if (parentCall === 2) {
        const toolMsgs = req.messages.filter((m) => m.role === "tool").map((m) => String(m.content));
        parentOutputs.push(...toolMsgs);
        return {
          rawText: "started background tasks",
          thinkingText: "",
          toolCalls: [],
          finishReason: "stop",
          usage: { input_tokens: 10, output_tokens: 5, total_tokens: 15 },
        };
      }
      const lastUser = String([...req.messages].reverse().find((m) => m.role === "user")?.content ?? "");
      parentOutputs.push(lastUser);
      return {
        rawText: "received bg results",
        thinkingText: "",
        toolCalls: [],
        finishReason: "stop",
        usage: { input_tokens: 10, output_tokens: 5, total_tokens: 15 },
      };
    });

    const rt = new Runtime({
      store,
      factory: {
        canExecute: () => true,
        preflight: async () => {},
        build: async () => ({ llm, toolRegistry: registry }),
      },
      nodeId: "node_bg",
      recoveryIntervalS: null,
    });
    cleanups.push(() => rt.aclose({ closeStore: false }));
    await rt.start();

    const hostActor = createTrustedActor("t1", "u1", null);
    const parentTarget = await rt.openSession(makeDescriptor(), { actor: hostActor });
    const receipt = await rt.client.send(parentTarget, "run bg jobs", {
      messageId: "m_bg_start",
      actor: hostActor,
    });
    const res = await rt.client.wait(receipt.input_ref!, { actor: hostActor, deadlineMs: Date.now() + 5000 });
    expect(res.status).toBe("completed");

    // Extract task IDs from the receipts and verify wait/check/list via background_run
    const parsedReceipts = parentOutputs.slice(0, 2).map((s) => JSON.parse(s) as { task_id: string });
    expect(parsedReceipts).toHaveLength(2);

    const checkResult = await runWithToolRuntimeContext(
      {
        sessionId: parentTarget.session_id,
        store,
        sendIndex: 1,
        assistantSeq: 2,
        toolCallId: "tc_wait",
        runtime: rt,
        toolRegistry: registry,
      },
      () =>
        registry.invokeAsync("background_run", {
          action: "wait",
          task_ids: parsedReceipts.map((r) => r.task_id),
          timeout_s: 5,
        }),
    );
    const tasks = (JSON.parse(String(checkResult)) as { tasks: { status: string; result: string }[] }).tasks;
    expect(tasks).toHaveLength(2);
    expect(tasks[0]!.status).toBe("completed");
    expect(tasks[0]!.result).toContain("hello_from_bg");
    expect(tasks[1]!.status).toBe("completed");
    expect(tasks[1]!.result).toBe("echo:pong");

    // Verify background_replay_forbidden & definition_unavailable guards directly
    const dummyBatch: ClaimedBatch = {
      target: createTargetRef(store.storeId, "bg_fake"),
      descriptor: makeDescriptor({
        kind: "background",
        config: { background: { tool: "async_echo", arguments: { msg: "x" }, definition_hash: "wrong" } },
      }),
      sendIndex: 2,
      ownerEpoch: 1,
      ownerNodeId: "node_bg",
      ownerBootId: "boot_bg",
      messageSeq: 1,
      inputRefs: [createInputRef(store.storeId, "bg_fake", "m1")],
      mergedUserText: "",
      cancelSeq: 0,
      resultRoute: null,
      foldStatsJson: null,
      isReclaimed: false,
      parentSessionId: parentTarget.session_id,
      rootSessionId: parentTarget.session_id,
      depth: 1,
      tenantId: "t1",
      principalId: "u1",
      startInputMessageId: "m1",
    };
    const replayRes = await executeBackgroundSession(
      rt,
      dummyBatch,
      { llm, toolRegistry: registry },
      new AbortController().signal,
    );
    expect(replayRes.errorCode).toBe("background_replay_forbidden");

    const hashMismatchRes = await executeBackgroundSession(
      rt,
      { ...dummyBatch, sendIndex: 1 },
      { llm, toolRegistry: registry },
      new AbortController().signal,
    );
    expect(hashMismatchRes.errorCode).toBe("definition_unavailable");
  });

  it("workflow unified LLM tool & registerWorkflowTools bundle end-to-end on Runtime", async () => {
    const { store, cleanup } = await openTestStore("sqlite");
    cleanups.push(cleanup);
    const wsDir = makeTempDir("pl-p7-wf-ws-");
    cleanups.push(() => fs.rmSync(wsDir, { recursive: true, force: true }));

    fs.writeFileSync(
      path.join(wsDir, "demo.yaml"),
      [
        "name: demo-wf",
        "inputs:",
        "  topic:",
        "    default: rockets",
        "jobs:",
        "  step1:",
        ["    prompt: 'Research $", "{{ inputs.topic }}'"].join(""),
        "  step2:",
        "    needs: [step1]",
        "    prompt: 'Summarize research'",
      ].join("\n"),
      "utf8",
    );

    const llm = new ScriptedLLM((req) => {
      const prompt = String(req.messages.find((m) => m.role === "user")?.content ?? "");
      return {
        rawText: `result-for:${prompt.slice(0, 40)}`,
        thinkingText: "",
        toolCalls: [],
        finishReason: "stop",
        usage: { input_tokens: 8, output_tokens: 4, total_tokens: 12 },
      };
    });

    const registry = createDefaultToolRegistry({ preset: "core", workspaceDir: wsDir });
    registerWorkflowTool(registry);
    registerWorkflowTools(registry);

    const rt = new Runtime({
      store,
      factory: {
        canExecute: () => true,
        preflight: async () => {},
        build: async () => ({ llm, toolRegistry: registry }),
      },
      nodeId: "node_wf_tool",
      recoveryIntervalS: null,
    });
    cleanups.push(() => rt.aclose({ closeStore: false }));
    await rt.start();

    const hostActor = createTrustedActor("t1", "u1", null);
    const parentTarget = await rt.openSession(makeDescriptor(), { actor: hostActor });

    const env = new RuntimeEnv({ workspaceDir: wsDir });
    await runWithRuntimeEnv(env, () =>
      runWithToolRuntimeContext(
        {
          sessionId: parentTarget.session_id,
          store,
          sendIndex: 1,
          assistantSeq: 1,
          toolCallId: "tc_wf_1",
          runtime: rt,
          descriptor: makeDescriptor(),
          toolRegistry: registry,
          effectiveTools: new Set(registry.names()),
        },
        async () => {
          // help, view, path, validate
          const help = JSON.parse(String(await registry.invokeAsync("workflow", { action: "help" })));
          expect(help.actions).toContain("create");

          const view = JSON.parse(
            String(await registry.invokeAsync("workflow", { action: "view", file: "demo.yaml" })),
          );
          expect(view.nodes).toHaveLength(2);

          const pRes = JSON.parse(
            String(
              await registry.invokeAsync("workflow", { action: "path", file: "demo.yaml", to_node: "step1" }),
            ),
          );
          expect(pRes.path).toEqual(["step1"]);

          const val = JSON.parse(
            String(
              await registry.invokeAsync("workflow", {
                action: "validate",
                file: "demo.yaml",
                path: ["step1"],
              }),
            ),
          );
          expect(val.status).toBe("valid");

          // create from YAML
          const created = JSON.parse(
            String(
              await registry.invokeAsync("workflow", {
                action: "create",
                file: "demo.yaml",
                args: { topic: "fusion" },
              }),
            ),
          ) as {
            status: string;
            run_id: string;
            input_ref: { store_id: string; session_id: string; message_id: string };
          };
          expect(created.status).toBe("accepted");
          expect(created.run_id).toMatch(/^inp_[a-f0-9]{56}$/);

          // Wait for workflow completion
          const parentActor = createTrustedActor("t1", "u1", parentTarget.session_id);
          const wfFinal = await rt.client.wait(created.input_ref, {
            actor: parentActor,
            deadlineMs: Date.now() + 5000,
          });
          expect(wfFinal.status).toBe("completed");

          // list, status, leaves, logs + export
          const listRes = JSON.parse(String(await registry.invokeAsync("workflow", { action: "list" })));
          expect(listRes.runs).toHaveLength(1);

          const statusRes = JSON.parse(
            String(await registry.invokeAsync("workflow", { action: "status", run_id: created.run_id })),
          );
          expect(statusRes.status).toBe("completed");

          const leavesRes = JSON.parse(
            String(await registry.invokeAsync("workflow", { action: "leaves", run_id: created.run_id })),
          );
          expect(leavesRes.nodes.length).toBeGreaterThanOrEqual(2);

          const logsRes = JSON.parse(
            String(
              await registry.invokeAsync("workflow", {
                action: "logs",
                run_id: created.run_id,
                node: "step1",
              }),
            ),
          );
          expect(logsRes.status).toBe("ok");

          const expLogs = JSON.parse(
            String(
              await registry.invokeAsync("workflow", {
                action: "logs",
                run_id: created.run_id,
                node: "step1",
                output_file: "exports/step1.jsonl",
              }),
            ),
          );
          expect(expLogs.status).toBe("exported");
          expect(fs.existsSync(path.join(wsDir, "exports/step1.jsonl"))).toBe(true);

          // post-completion send (triggers resumeRun)
          const sendRes = JSON.parse(
            String(
              await registry.invokeAsync("workflow", {
                action: "send",
                run_id: created.run_id,
                node: "step2",
                message: "refine summary",
              }),
            ),
          ) as { status: string; input_ref: { store_id: string; session_id: string; message_id: string } };
          expect(sendRes.status).toBe("resumed");
          const resumedFinal = await rt.client.wait(sendRes.input_ref, {
            actor: parentActor,
            deadlineMs: Date.now() + 5000,
          });
          expect(resumedFinal.status).toBe("completed");

          // Compatibility bundle validate_workflow & workflow_status
          const vText = String(
            await registry.invokeAsync("validate_workflow", {
              spec: {
                name: "inline-wf",
                root: {
                  type: "agent",
                  id: "a1",
                  spec: { name: "a1", system_prompt: "hi" },
                },
              },
            }),
          );
          expect(vText).toContain("VALID.");

          const sList = JSON.parse(String(await registry.invokeAsync("workflow_status", {})));
          expect(sList.runs).toHaveLength(1);
        },
      ),
    );
  });

  it("default tool manifest & createDefaultToolRegistry presets (core=8, explore=5, full=16, +board=17)", async () => {
    const wsDir = makeTempDir("pl-p7-preset-ws-");
    cleanups.push(() => fs.rmSync(wsDir, { recursive: true, force: true }));
    fs.writeFileSync(path.join(wsDir, "hello.txt"), "preset world\n", "utf8");

    expect(DEFAULT_TOOL_DEFINITIONS).toHaveLength(16);
    expect(FULL_TOOL_NAMES).toHaveLength(16);

    const core = createDefaultToolRegistry({ preset: "core", workspaceDir: wsDir });
    expect(core.names()).toHaveLength(8);
    // Bound workspaceDir works without manual runWithRuntimeEnv
    expect(await core.invokeAsync("read_file", { path: "hello.txt" })).toContain("preset world");

    const explore = createDefaultToolRegistry({ preset: "explore" });
    expect(explore.names()).toHaveLength(5);

    const full = createDefaultToolRegistry({ preset: "full", workspaceDir: wsDir });
    expect(full.names()).toHaveLength(16);

    const fullWithBoard = createDefaultToolRegistry({
      preset: "full",
      workspaceDir: wsDir,
      blackboard: new InMemoryBlackboard(),
      blackboardId: "shared",
    });
    expect(fullWithBoard.names()).toHaveLength(17);
    expect(fullWithBoard.has("board")).toBe(true);
    expect(await fullWithBoard.invokeAsync("board", { action: "post", text: "bound board ok" })).toContain(
      "Posted #1",
    );

    // include > preset priority (mirrors Python default_manifest.py)
    const onlyRead = getToolDefinitions({ include: ["read_file"] });
    expect(onlyRead.map((d) => d.name)).toEqual(["read_file"]);
    const onlyReadReg = createDefaultToolRegistry({ include: ["read_file"], workspaceDir: wsDir });
    expect(onlyReadReg.names()).toEqual(["read_file"]);
  });

  it("Phase 7 audit regressions: background_run depth independence, subtree cancel zombie timers, TimerRunner pre-send timeout isolation, workflow allowedTools clamping, and note key uniqueness", async () => {
    const { store, cleanup } = await openTestStore("sqlite");
    cleanups.push(cleanup);
    const wsDir = makeTempDir("pl-p7-audit-ws-");
    cleanups.push(() => fs.rmSync(wsDir, { recursive: true, force: true }));

    const seenLeafTools: string[][] = [];
    const llm = new ScriptedLLM((req) => {
      if (req.tools) {
        seenLeafTools.push(req.tools.map((t) => t.function.name).sort());
      }
      return { rawText: "ok" };
    });

    const registry = createDefaultToolRegistry({ preset: "full", workspaceDir: wsDir });
    registerWorkflowTool(registry, {
      ports: {
        allowedToolsFactory: () => ["read_file", "glob"],
      },
    });
    const rt = new Runtime({
      store,
      factory: {
        canExecute: () => true,
        preflight: async () => {},
        build: async () => ({ llm, toolRegistry: registry }),
      },
      nodeId: "node_audit_p7",
      recoveryIntervalS: null,
    });
    cleanups.push(() => rt.aclose({ closeStore: false }));
    await rt.start();

    const hostActor = createTrustedActor("t1", "u1", null);
    // 1. Root agent with explicit agent_depth=0 & workflow_node can both spawn background_run
    const rootTarget = await rt.openSession(
      makeDescriptor({ config: { agent_depth: 0, max_agent_depth: 1 } }),
      { actor: hostActor },
    );
    const bgReceiptStr = await runWithToolRuntimeContext(
      {
        sessionId: rootTarget.session_id,
        store,
        sendIndex: 1,
        assistantSeq: 1,
        toolCallId: "tc_bg_d0",
        runtime: rt,
        descriptor: makeDescriptor({ config: { agent_depth: 0, max_agent_depth: 1 } }),
        toolRegistry: registry,
      },
      () => registry.invokeAsync("background_run", { action: "run", command: "echo depth0_ok" }),
    );
    const bgTaskId = (JSON.parse(String(bgReceiptStr)) as { task_id: string }).task_id;
    const bgWait = await runWithToolRuntimeContext(
      {
        sessionId: rootTarget.session_id,
        store,
        sendIndex: 1,
        assistantSeq: 2,
        toolCallId: "tc_bg_wait",
        runtime: rt,
        toolRegistry: registry,
      },
      () => registry.invokeAsync("background_run", { action: "wait", task_id: bgTaskId, timeout_s: 5 }),
    );
    expect((JSON.parse(String(bgWait)) as { tasks: { result: string }[] }).tasks[0]?.result).toContain(
      "depth0_ok",
    );

    // 2. Subtree cancel cancels armed timers on an IDLE descendant (no zombie timers)
    const idleChildSid = await store.createSession(makeDescriptor(), {
      actor: createTrustedActor("t1", "u1", rootTarget.session_id),
      parentSessionId: rootTarget.session_id,
    });
    const childTimer = await store.createTimer(idleChildSid, Date.now() + 60_000, { note: "zombie check" });
    await rt.client.cancel(rootTarget, { actor: hostActor, scope: "subtree", reason: "stop all" });
    expect((await store.getTimer(idleChildSid, childTimer.timer_id))?.status).toBe("cancelled");

    // 3. TimerRunner pre-send hook timeout does NOT deliver after timing out
    const timerSid = await store.createSession(makeDescriptor(), { actor: hostActor });
    const slowTimer = await store.createTimer(timerSid, Date.now() - 10, { note: "slow hook" });
    const slowHooks = new AgentHooks();
    slowHooks.register(HookPoint.TIMER_FIRE, async () => {
      await new Promise((r) => setTimeout(r, 120));
    });
    const fastTimeoutRunner = new TimerRunner({
      store,
      client: rt.client,
      hooks: slowHooks,
      acceptanceTimeoutS: 0.03,
    });
    expect(await fastTimeoutRunner.scanOnce()).toBe(0);
    // Wait for slow hook to finish; orphaned deliver() must NOT send or mark fired
    await new Promise((r) => setTimeout(r, 180));
    expect((await store.getTimer(timerSid, slowTimer.timer_id))?.status).toBe("armed");
    const inboxRows = await store.db.fetchall(
      `SELECT item_id FROM ${store.t.follow_up_queue} WHERE session_id=?`,
      [timerSid],
    );
    expect(inboxRows).toHaveLength(0);

    // 4. workflow allowedToolsFactory clamps leaf tools at runtime
    const wfRoot = await rt.openSession(makeDescriptor(), { actor: hostActor });
    const wfCreatedStr = await runWithToolRuntimeContext(
      {
        sessionId: wfRoot.session_id,
        store,
        sendIndex: 1,
        assistantSeq: 1,
        toolCallId: "tc_wf_clamp",
        runtime: rt,
        descriptor: makeDescriptor(),
        toolRegistry: registry,
        effectiveTools: new Set(["read_file", "write_file", "glob"]),
      },
      () =>
        registry.invokeAsync("workflow", {
          action: "create",
          spec: {
            name: "clamped",
            root: {
              type: "agent",
              id: "leaf1",
              spec: { name: "leaf1", system_prompt: "do work" },
            },
          },
        }),
    );
    const wfCreated = JSON.parse(String(wfCreatedStr)) as {
      input_ref: { store_id: string; session_id: string; message_id: string };
    };
    const wfRes = await rt.client.wait(wfCreated.input_ref, {
      actor: createTrustedActor("t1", "u1", wfRoot.session_id),
      deadlineMs: Date.now() + 5000,
    });
    expect(wfRes.status).toBe("completed");
    // Leaf tools must be clamped to intersection(effectiveTools, allowedToolsFactory) + auto pass_turn
    expect(seenLeafTools[seenLeafTools.length - 1]).toEqual(["glob", "pass_turn", "read_file"]);

    // 5. Note key validation & duplicate key rejection on updateNote
    const noteSid = await store.createSession(makeDescriptor(), { actor: hostActor });
    const n1 = await store.addNote(noteSid, "first", { key: "k1" });
    const n2 = await store.addNote(noteSid, "second", { key: "k2" });
    await expect(store.updateNote(noteSid, n2.note_id, { key: "k1" })).rejects.toThrow(/already used/);
    await expect(store.addNote(noteSid, "bad key", { key: "line1\nline2" })).rejects.toThrow(/single line/);
    expect(n1.note_id).toBe(1);
  });
});
