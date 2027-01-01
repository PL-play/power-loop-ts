import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import {
  AgentHooks,
  buildWorkflowGraphSummary,
  compileWorkflowYaml,
  createTargetRef,
  createTrustedActor,
  createWorkflowCliTool,
  createWorkflowManager,
  createWorkflowTools,
  executeWorkflowCli,
  HookPoint,
  LLMResponse,
  type LLMService,
  type LLMToolCall,
  openStore,
  parseSubcommandFlags,
  RegistryRuntimeFactory,
  Runtime,
  type RuntimeDescriptor,
  RuntimeEnv,
  type RuntimeRequestError,
  registerWorkflowTool,
  registerWorkflowTools,
  submitWorkflow,
  ToolRegistry,
  tokenizeVirtualCli,
  VirtualCliError,
  WaitTimeout,
  WORKFLOW_CTL_DEFINITION,
  type WorkflowBeforeRunCtx,
  type WorkflowDriverSettledEvent,
  type WorkflowSettledCtx,
  type WorkflowSignaledCtx,
  type WorkflowStartedCtx,
  workflowRunKey,
} from "../../src/index.js";

const tmpDirs: string[] = [];

function makeTempDir(prefix: string): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tmpDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tmpDirs.length > 0) {
    const d = tmpDirs.pop();
    if (d) fs.rmSync(d, { recursive: true, force: true });
  }
});

function tc(id: string, name: string, args: Record<string, unknown>): LLMToolCall {
  return {
    id,
    type: "function",
    function: { name, arguments: JSON.stringify(args) },
  };
}

function baseDescriptor(
  defRef: string,
  config: Record<string, unknown> = {},
  hostContext: Record<string, unknown> = {},
): RuntimeDescriptor {
  return {
    schema_version: 2,
    kind: "agent",
    definition_ref: defRef,
    model_profile_ref: "mock-model@215",
    tool_profile_ref: "mock-tools@215",
    hook_profile_ref: "mock-hooks@215",
    resource_profile_ref: "mock-res@215",
    config,
    host_context: hostContext,
  };
}

function makeMockLlm(
  handler: (
    req: Parameters<LLMService["complete"]>[0],
    callIdx: number,
  ) => Promise<LLMResponse> | LLMResponse,
): LLMService {
  let idx = 0;
  return {
    async complete(req) {
      return await handler(req, ++idx);
    },
    async *stream() {},
    async close() {},
  };
}

const HOST_ACTOR = createTrustedActor("t1", "u1", null);

const PARALLEL_SUM_YAML = `
name: parallel-sum
inputs:
  topic:
    default: rockets
jobs:
  left:
    prompt: "Analyze left side of \${{ inputs.topic }}"
  right:
    prompt: "Analyze right side of \${{ inputs.topic }}"
  synth:
    needs: [left, right]
    prompt: "Combine findings"
`;

describe("Design 299 Wave 1: WorkflowManager, driver sync_wait, hooks & dual shells", () => {
  // ── Scenario 1: Sync run with 0 duplicate parent wake, capacity=1, 0 LLM driver slot & hook ordering ──
  it("1. runs a synchronous parallel+synth workflow via workflow_ctl at capacity=1 with 0 duplicate parent wakes and ordered hooks", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    const order: string[] = [];
    const startedEvents: WorkflowStartedCtx[] = [];
    const settledEvents: WorkflowSettledCtx[] = [];
    const driverSettled: WorkflowDriverSettledEvent[] = [];
    let runtime!: Runtime;
    let manager!: ReturnType<typeof createWorkflowManager>;

    const hooks = new AgentHooks();
    hooks.register(HookPoint.WORKFLOW_BEFORE_RUN, (ctx) => {
      order.push(`before_run:${ctx.source}:${ctx.mode}`);
      ctx.spec = {
        ...ctx.spec,
        metadata: { stamped: "hook-ok" },
      };
    });
    hooks.register(HookPoint.WORKFLOW_STARTED, (ctx) => {
      order.push(`started:${ctx.name}:${ctx.newlyCreated}`);
      startedEvents.push(ctx);
    });
    hooks.register(HookPoint.WORKFLOW_SETTLED, (ctx) => {
      order.push(`settled:${ctx.status}:${ctx.degradedToBg}`);
      settledEvents.push(ctx);
    });

    factory.register("agent.wf1@215", (desc) => {
      const reg = new ToolRegistry();
      const cli = createWorkflowCliTool(manager);
      reg.register(cli.definition, cli.handler);
      const isLeaf = Boolean(desc.config.workflow_node);
      const nodeId = String(desc.config.workflow_node_id ?? "");
      const llm = makeMockLlm(async (req, callIdx) => {
        if (!isLeaf) {
          if (callIdx === 1) {
            return new LLMResponse({
              rawText: "",
              toolCalls: [
                tc("wf1", "workflow_ctl", {
                  command: 'run --arg topic="fusion"',
                  input: PARALLEL_SUM_YAML,
                }),
              ],
            });
          }
          const toolOut = JSON.parse(
            String(req.messages.find((m) => m.role === "tool")?.content ?? "{}"),
          ) as Record<string, unknown>;
          return new LLMResponse({
            rawText: `ROOT_DONE:${String(toolOut.status)}:${String(toolOut.final_text)}`,
          });
        }
        await new Promise((r) => setTimeout(r, 15));
        return new LLMResponse({ rawText: `leaf_${nodeId}_done` });
      });
      return { llm, toolRegistry: reg, hooks };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 1,
      recoveryIntervalS: null,
      timersEnabled: false,
      onWorkflowDriverSettled: (ev) => {
        driverSettled.push(ev);
      },
    });
    manager = createWorkflowManager({ runtime });
    await runtime.start();

    try {
      const root = await runtime.openSession(baseDescriptor("agent.wf1@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      const r = await runtime.client.send(root, "run pipeline", {
        messageId: "m-wf1",
        actor: HOST_ACTOR,
      });
      const res = await runtime.client.wait(r.input_ref!, {
        actor: HOST_ACTOR,
        deadlineMs: Date.now() + 10_000,
      });
      expect(res.status).toBe("completed");
      expect(res.final_text).toBe("ROOT_DONE:completed:leaf_synth_done");

      // Zero duplicate workflow_result wakeups in parent inbox!
      const parentWfResults = await store.db.fetchall(
        `SELECT item_id FROM pl_follow_up_queue WHERE session_id=? AND kind='workflow_result'`,
        [root.session_id],
      );
      expect(parentWfResults).toHaveLength(0);

      // Hook order & graphSummary isomorphism with service.go:BuildWorkflowGraph
      expect(order).toEqual([
        "before_run:inline:sync",
        "started:parallel-sum:true",
        "settled:completed:false",
      ]);
      expect(startedEvents).toHaveLength(1);
      expect(startedEvents[0]!.graphSummary.name).toBe("parallel-sum");
      expect(startedEvents[0]!.graphSummary.root.t).toBe("sequence");
      expect(startedEvents[0]!.graphSummary.root.children?.[0]?.t).toBe("parallel");
      expect(startedEvents[0]!.graphSummary.root.children?.[1]?.id).toBe("synth");

      // onWorkflowDriverSettled fired once cleanly
      expect(driverSettled).toHaveLength(1);
      expect(driverSettled[0]!.status).toBe("completed");
      expect(driverSettled[0]!.isResume).toBe(false);
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 2: Sync timeout smooth promotion to bg + wait(mode="any") also_completed zero loss ──
  it("2. promotes sync timeout smoothly to background and wait(mode=any) captures concurrent sibling completion in also_completed", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    const settledEvents: WorkflowSettledCtx[] = [];
    const driverSettled2: WorkflowDriverSettledEvent[] = [];
    const hooks = new AgentHooks();
    hooks.register(HookPoint.WORKFLOW_SETTLED, (ctx) => {
      settledEvents.push(ctx);
    });

    let runtime!: Runtime;
    let manager!: ReturnType<typeof createWorkflowManager>;
    let releaseSlow!: () => void;
    const slowGate = new Promise<void>((r) => {
      releaseSlow = r;
    });
    let releaseAnyA!: () => void;
    let releaseAnyB!: () => void;
    const anyGateA = new Promise<void>((r) => {
      releaseAnyA = r;
    });
    const anyGateB = new Promise<void>((r) => {
      releaseAnyB = r;
    });

    const cap2: {
      timeoutPayload: Record<string, unknown> | null;
      waitAnyPayload: Record<string, unknown> | null;
    } = { timeoutPayload: null, waitAnyPayload: null };

    const singleYaml = (name: string) => `
name: ${name}
jobs:
  step1:
    prompt: "Execute ${name}"
`;

    factory.register("agent.wf2@215", (desc) => {
      const reg = new ToolRegistry();
      createWorkflowTools(manager).register(reg);
      const isLeaf = Boolean(desc.config.workflow_node);
      const sysPrompt = String(desc.config.system_prompt ?? "");
      const llm = makeMockLlm(async (req, callIdx) => {
        if (!isLeaf) {
          if (callIdx === 1) {
            // Force immediate WaitTimeout on the first sync run to test promotion without waiting 10s
            const origWait = runtime.client.wait.bind(runtime.client);
            let forcedOnce = false;
            runtime.client.wait = async (ref, opts) => {
              if (!forcedOnce && ref.message_id.startsWith("inp_")) {
                forcedOnce = true;
                throw new WaitTimeout("forced test timeout");
              }
              return origWait(ref, opts);
            };
            return new LLMResponse({
              rawText: "",
              toolCalls: [tc("t1", "run_workflow", { yaml: singleYaml("slow-one"), timeout_s: 15 })],
            });
          }
          if (callIdx === 2) {
            cap2.timeoutPayload = JSON.parse(
              String(req.messages.filter((m) => m.role === "tool").pop()?.content ?? "{}"),
            );
            releaseSlow();
            return new LLMResponse({
              rawText: "",
              toolCalls: [
                tc("t2", "manage_workflows", { action: "wait", run_id: String(cap2.timeoutPayload!.run_id) }),
              ],
            });
          }
          if (callIdx === 3) {
            return new LLMResponse({
              rawText: "",
              toolCalls: [
                tc("t3a", "run_workflow", { yaml: singleYaml("any-a"), background: true }),
                tc("t3b", "run_workflow", { yaml: singleYaml("any-b"), background: true }),
              ],
            });
          }
          if (callIdx === 4) {
            const toolMsgs = req.messages.filter((m) => m.role === "tool").slice(-2);
            const runIds = toolMsgs.map((m) => String(JSON.parse(String(m.content)).run_id));
            // Intercept promoteSyncWaitToAsync to wait until sibling finishes before demoting, proving Branch A -> also_completed!
            const origPromote = runtime.port.promoteSyncWaitToAsync.bind(runtime.port);
            runtime.port.promoteSyncWaitToAsync = async (target, opts) => {
              const deadline = Date.now() + 3000;
              while (Date.now() < deadline) {
                const row = await store.db.fetchone(
                  `SELECT terminal_status FROM pl_follow_up_queue WHERE session_id=? AND item_id=?`,
                  [target.session_id, opts.expectedMessageId],
                );
                if (row?.terminal_status != null) break;
                await new Promise((r) => setTimeout(r, 10));
              }
              return origPromote(target, opts);
            };
            setTimeout(() => {
              releaseAnyA();
              releaseAnyB();
            }, 40);
            return new LLMResponse({
              rawText: "",
              toolCalls: [tc("t4", "manage_workflows", { action: "wait", run_id: runIds, mode: "any" })],
            });
          }
          cap2.waitAnyPayload = JSON.parse(
            String(req.messages.filter((m) => m.role === "tool").pop()?.content ?? "{}"),
          );
          return new LLMResponse({ rawText: "SCENARIO_2_DONE" });
        }

        if (sysPrompt.includes("slow-one")) {
          await slowGate;
          return new LLMResponse({ rawText: "slow-finished" });
        }
        if (sysPrompt.includes("any-a")) {
          await anyGateA;
          return new LLMResponse({ rawText: "any-a-finished" });
        }
        if (sysPrompt.includes("any-b")) {
          await anyGateB;
          return new LLMResponse({ rawText: "any-b-finished" });
        }
        return new LLMResponse({ rawText: "leaf-ok" });
      });
      return { llm, toolRegistry: reg, hooks };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 4,
      recoveryIntervalS: null,
      timersEnabled: false,
      onWorkflowDriverSettled: (ev) => {
        driverSettled2.push(ev);
      },
    });
    manager = createWorkflowManager({ runtime });
    await runtime.start();

    try {
      const root = await runtime.openSession(baseDescriptor("agent.wf2@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      const r = await runtime.client.send(root, "go", { messageId: "m-wf2", actor: HOST_ACTOR });
      const res = await runtime.client.wait(r.input_ref!, {
        actor: HOST_ACTOR,
        deadlineMs: Date.now() + 10_000,
      });
      expect(res.status).toBe("completed");
      expect(res.final_text).toBe("SCENARIO_2_DONE");
      expect(cap2.timeoutPayload?.status).toBe("running_in_background");
      expect(settledEvents.some((e) => e.degradedToBg === true && e.status === "running_in_background")).toBe(
        true,
      );
      expect(driverSettled2.some((e) => e.name === "slow-one" && e.status === "completed")).toBe(true);

      const anyCompleted = (cap2.waitAnyPayload?.completed as Record<string, unknown>[]) ?? [];
      const anyAlso = (cap2.waitAnyPayload?.also_completed as Record<string, unknown>[]) ?? [];
      expect(anyCompleted.length + anyAlso.length).toBe(2);
      expect(anyAlso.length).toBeGreaterThanOrEqual(1);
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 3: Failed / cancelled workflow fidelity under attachSyncWait & dynamic result_kind ──
  it("3. attachSyncWait & wait preserve failed/cancelled status despite completed workflow_node_result rows and detect pending workflow_result", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;
    let manager!: ReturnType<typeof createWorkflowManager>;
    let resolveFailSettled!: (ev: WorkflowDriverSettledEvent) => void;
    const failSettledP = new Promise<WorkflowDriverSettledEvent>((r) => {
      resolveFailSettled = r;
    });

    const failYaml = `
name: fail-after-ok
jobs:
  ok_step:
    prompt: "succeed first"
  bad_step:
    needs: [ok_step]
    prompt: "fail second"
    outputs:
      score:
        type: integer
`;

    const cap3: { waitResultJson: Record<string, unknown> | null } = { waitResultJson: null };
    let bgRunId = "";

    factory.register("agent.wf3@215", (desc, buildCtx) => {
      const reg = new ToolRegistry();
      createWorkflowTools(manager).register(reg);
      const isLeaf = Boolean(desc.config.workflow_node);
      const nodeId = String(desc.config.workflow_node_id ?? "");
      const llm = makeMockLlm(async (req, callIdx) => {
        if (!isLeaf) {
          if (buildCtx.sendIndex > 1) {
            return new LLMResponse({ rawText: "ACK_BG_WORKFLOW_RESULT" });
          }
          if (callIdx === 1) {
            return new LLMResponse({
              rawText: "",
              toolCalls: [tc("bg1", "run_workflow", { yaml: failYaml, background: true })],
            });
          }
          if (callIdx === 2) {
            const r1 = JSON.parse(
              String(req.messages.filter((m) => m.role === "tool").pop()?.content ?? "{}"),
            );
            bgRunId = String(r1.run_id);
            // Wait until driver finishes failing in background AND delivers workflow_result into parent inbox
            await failSettledP;
            return new LLMResponse({
              rawText: "",
              toolCalls: [tc("w1", "manage_workflows", { action: "wait", run_id: bgRunId })],
            });
          }
          cap3.waitResultJson = JSON.parse(
            String(req.messages.filter((m) => m.role === "tool").pop()?.content ?? "{}"),
          );
          return new LLMResponse({ rawText: "DONE_3" });
        }
        if (nodeId === "ok_step") {
          return new LLMResponse({ rawText: "step1 ok" });
        }
        // Invalid JSON violates output_schema -> node fails -> workflow fails!
        return new LLMResponse({ rawText: "NOT_VALID_JSON" });
      });
      return { llm, toolRegistry: reg };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 4,
      recoveryIntervalS: null,
      timersEnabled: false,
      onWorkflowDriverSettled: (ev) => {
        if (ev.name === "fail-after-ok") resolveFailSettled(ev);
      },
    });
    manager = createWorkflowManager({ runtime });
    await runtime.start();

    try {
      const root = await runtime.openSession(baseDescriptor("agent.wf3@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      const r = await runtime.client.send(root, "go", { messageId: "m-wf3", actor: HOST_ACTOR });
      const res = await runtime.client.wait(r.input_ref!, {
        actor: HOST_ACTOR,
        deadlineMs: Date.now() + 10_000,
      });
      expect(res.status).toBe("completed");
      expect(res.final_text).toBe("DONE_3");

      const completedList = (cap3.waitResultJson?.completed as Record<string, unknown>[]) ?? [];
      expect(completedList).toHaveLength(1);
      // CRITICAL (Design 299 P0-2): MUST be "failed", NEVER overwritten to "completed" by workflow_node_result!
      expect(completedList[0]!.status).toBe("failed");
      expect(completedList[0]!.already_settled).toBe(true);
      expect(String(completedList[0]!.note ?? "")).toContain("workflow_result");

      // Also verify cancelled workflow driver with completed workflow_node_result rows preserves "cancelled"
      const cancelRow = await store.db.fetchone(
        `SELECT session_id FROM pl_sessions WHERE parent_session_id=? AND start_input_message_id=?`,
        [root.session_id, bgRunId],
      );
      expect(cancelRow).not.toBeNull();
      // Verify follow_up_queue indeed contains a completed workflow_node_result row with higher id than startMid!
      const driverQ = await store.db.fetchall(
        `SELECT id, item_id, kind, terminal_status FROM pl_follow_up_queue WHERE session_id=? ORDER BY id ASC`,
        [String(cancelRow!.session_id)],
      );
      expect(
        driverQ.some(
          (r) => String(r.kind) === "workflow_node_result" && String(r.terminal_status) === "completed",
        ),
      ).toBe(true);
      // Mark start row cancelled and confirm attachSyncWait returns status='cancelled' despite higher-id workflow_node_result!
      await store.db.execute(
        `UPDATE pl_follow_up_queue SET terminal_status='cancelled', cancel_by='user' WHERE session_id=? AND item_id=?`,
        [String(cancelRow!.session_id), bgRunId],
      );
      const attCancelled = await runtime.port.attachSyncWait(
        createTargetRef(store.storeId, String(cancelRow!.session_id)),
        {
          actor: createTrustedActor("t1", "u1", root.session_id),
          parentTarget: root,
          parentOwnerEpoch: 1,
          parentCancelSeq: 0,
        },
      );
      expect(attCancelled.alreadySettled).toBe(true);
      expect(attCancelled.latestResult?.status).toBe("cancelled");
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 4: Dual send semantics + resume_meta + persisted route.input_ref immutability ──
  it("4. supports non-blocking send to running leaf vs sync resume_run on terminal workflow with resume_meta and immutable route.input_ref", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;
    let manager!: ReturnType<typeof createWorkflowManager>;

    const execCounts = { upstream: 0, downstream: 0 };
    const beforeRunEvents: WorkflowBeforeRunCtx[] = [];
    const driverSettled: WorkflowDriverSettledEvent[] = [];
    const signaled: WorkflowSignaledCtx[] = [];

    const hooks = new AgentHooks();
    hooks.register(HookPoint.WORKFLOW_BEFORE_RUN, (ctx) => {
      beforeRunEvents.push(ctx);
      if (ctx.isResume) {
        ctx.resumeMeta = {
          dt_trigger_user_id: "user_B",
          dt_serving_run_id: "srv_resume_2",
        };
      }
    });
    hooks.register(HookPoint.WORKFLOW_SIGNALED, (ctx) => {
      signaled.push(ctx);
    });

    const twoStageYaml = `
name: two-stage
jobs:
  upstream:
    prompt: "Compute upstream fact"
  downstream:
    needs: [upstream]
    prompt: "Format downstream report"
`;

    let runId = "";
    let driverSid = "";
    const cap4: {
      resumeResult: Record<string, unknown> | null;
      bgResumeResult: Record<string, unknown> | null;
    } = { resumeResult: null, bgResumeResult: null };

    // Also test running-leaf send on a separate gated workflow
    let releaseLeaf!: () => void;
    const leafGate = new Promise<void>((r) => {
      releaseLeaf = r;
    });
    let leafStartedResolve!: () => void;
    const leafStarted = new Promise<void>((r) => {
      leafStartedResolve = r;
    });
    let runningTimeoutErr = "";

    const gatedYaml = `
name: gated-run
jobs:
  worker:
    prompt: "Wait for steer"
`;

    let gatedRunId = "";
    factory.register("agent.wf4@215", (desc, buildCtx) => {
      const reg = new ToolRegistry();
      const cli = createWorkflowCliTool(manager);
      reg.register(cli.definition, cli.handler);
      const isLeaf = Boolean(desc.config.workflow_node);
      const nodeId = String(desc.config.workflow_node_id ?? "");
      const llm = makeMockLlm(async (req, callIdx) => {
        if (!isLeaf) {
          if (buildCtx.sendIndex > 1) {
            return new LLMResponse({ rawText: "ACK_BG_RESUME_RESULT" });
          }
          if (callIdx === 1) {
            return new LLMResponse({
              rawText: "",
              toolCalls: [tc("r1", "workflow_ctl", { command: "run", input: twoStageYaml })],
            });
          }
          if (callIdx === 2) {
            const firstOut = JSON.parse(
              String(req.messages.filter((m) => m.role === "tool").pop()?.content ?? "{}"),
            );
            runId = String(firstOut.run_id);
            driverSid = String(firstOut.driver_session_id);
            // Terminal send -> sync resume_run on downstream ONLY (upstream must be reused from journal!)
            return new LLMResponse({
              rawText: "",
              toolCalls: [
                tc("r2", "workflow_ctl", { command: `send ${runId} downstream "Revise format to v2"` }),
              ],
            });
          }
          if (callIdx === 3) {
            cap4.resumeResult = JSON.parse(
              String(req.messages.filter((m) => m.role === "tool").pop()?.content ?? "{}"),
            );
            // Second resume in background -> verify async deliverInputRef does NOT mutate persisted route.input_ref!
            return new LLMResponse({
              rawText: "",
              toolCalls: [
                tc("r3", "workflow_ctl", { command: `send --bg ${runId} downstream "Revise format to v3"` }),
              ],
            });
          }
          if (callIdx === 4) {
            cap4.bgResumeResult = JSON.parse(
              String(req.messages.filter((m) => m.role === "tool").pop()?.content ?? "{}"),
            );
            return new LLMResponse({
              rawText: "",
              toolCalls: [tc("r4", "workflow_ctl", { command: "run --bg", input: gatedYaml })],
            });
          }
          if (callIdx === 5) {
            const gatedOut = JSON.parse(
              String(req.messages.filter((m) => m.role === "tool").pop()?.content ?? "{}"),
            );
            gatedRunId = String(gatedOut.run_id);
            await leafStarted;
            // Passing --timeout on a running workflow send must fail with clear guidance advising wait <run_id>.
            return new LLMResponse({
              rawText: "",
              toolCalls: [
                tc("r5", "workflow_ctl", { command: `send --timeout 10 ${gatedRunId} worker "ping"` }),
              ],
            });
          }
          if (callIdx === 6) {
            runningTimeoutErr = String(req.messages.filter((m) => m.role === "tool").pop()?.content ?? "");
            releaseLeaf();
            return new LLMResponse({
              rawText: "",
              toolCalls: [tc("r6", "workflow_ctl", { command: `wait ${gatedRunId}` })],
            });
          }
          return new LLMResponse({ rawText: "SCENARIO_4_DONE" });
        }

        if (nodeId === "upstream") {
          execCounts.upstream += 1;
          return new LLMResponse({ rawText: `upstream_v${execCounts.upstream}` });
        }
        if (nodeId === "downstream") {
          execCounts.downstream += 1;
          const lastUser = String(req.messages.filter((m) => m.role === "user").pop()?.content ?? "");
          return new LLMResponse({ rawText: `downstream_v${execCounts.downstream}:${lastUser}` });
        }
        if (nodeId === "worker") {
          leafStartedResolve();
          await leafGate;
          return new LLMResponse({ rawText: "worker_done" });
        }
        return new LLMResponse({ rawText: "ok" });
      });
      return { llm, toolRegistry: reg, hooks };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 4,
      recoveryIntervalS: null,
      timersEnabled: false,
      onWorkflowDriverSettled: (ev) => {
        driverSettled.push(ev);
      },
    });
    manager = createWorkflowManager({ runtime });
    await runtime.start();

    try {
      const root = await runtime.openSession(baseDescriptor("agent.wf4@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      const r = await runtime.client.send(root, "run scenario 4", { messageId: "m-wf4", actor: HOST_ACTOR });
      const res = await runtime.client.wait(r.input_ref!, {
        actor: HOST_ACTOR,
        deadlineMs: Date.now() + 10_000,
      });
      expect(res.status).toBe("completed");

      // Wait for background v3 resume to settle as well
      const deadline = Date.now() + 5000;
      while (driverSettled.filter((e) => e.runId === runId).length < 3 && Date.now() < deadline) {
        await new Promise((r2) => setTimeout(r2, 20));
      }

      // Upstream ran ONLY ONCE (reused across both resumes!); downstream ran 3 times (initial + sync resume + bg resume)
      expect(execCounts.upstream).toBe(1);
      expect(execCounts.downstream).toBe(3);
      expect(cap4.resumeResult?.status).toBe("completed");
      expect(String(cap4.resumeResult?.final_text)).toContain("downstream_v2:Revise format to v2");
      expect(cap4.bgResumeResult?.status).toBe("resumed");
      expect(cap4.bgResumeResult?.invalidated_nodes).toEqual(["downstream"]);

      // Running leaf timeout guard verified
      expect(runningTimeoutErr).toContain("Cannot synchronously wait");

      // continuation.resume_meta persisted in workflow:run:<run_id> journal!
      const runDoc = await store.getRuntimeState<Record<string, unknown>>(driverSid, workflowRunKey(runId));
      const cont = runDoc?.continuation as Record<string, unknown> | undefined;
      expect(cont?.resume_meta).toEqual({
        dt_trigger_user_id: "user_B",
        dt_serving_run_id: "srv_resume_2",
      });

      // CRITICAL (Design 299 R2-2): persisted sessions.result_route_json.input_ref MUST still equal original startMid (runId)!
      const driverRow = await store.getSession(driverSid);
      const persistedRoute = JSON.parse(String(driverRow!.result_route_json)) as {
        input_ref?: { message_id?: string };
      };
      expect(persistedRoute.input_ref?.message_id).toBe(runId);

      // onWorkflowDriverSettled saw initial (isResume=false) + 2 resumes (isResume=true)
      const twoStageSettled = driverSettled.filter((e) => e.runId === runId);
      expect(twoStageSettled).toHaveLength(3);
      expect(twoStageSettled.map((e) => e.isResume)).toEqual([false, true, true]);
      expect(beforeRunEvents.some((e) => e.isResume === true && e.source === "resume")).toBe(true);
      expect(signaled.filter((s) => s.action === "resume")).toHaveLength(2);
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 4b: Running-workflow ps + non-blocking send/steer to ACTIVELY RUNNING leaf (GATE-299-W1 P1-1 & P2-2) ──
  it("4b. exposes actively running leaf in ps <run_id>, delivers non-blocking steer to it, and rejects explicit background=false", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;
    let manager!: ReturnType<typeof createWorkflowManager>;
    const signaled: WorkflowSignaledCtx[] = [];
    const hooks = new AgentHooks();
    hooks.register(HookPoint.WORKFLOW_SIGNALED, (ctx) => {
      signaled.push(ctx);
    });

    let releaseStage2!: () => void;
    const stage2Gate = new Promise<void>((r) => {
      releaseStage2 = r;
    });
    let stage2EnteredResolve!: () => void;
    const stage2Entered = new Promise<void>((r) => {
      stage2EnteredResolve = r;
    });
    const cap4b: {
      psRunning: Record<string, unknown> | null;
      sendOut: Record<string, unknown> | null;
      bgFalseErr: string;
    } = { psRunning: null, sendOut: null, bgFalseErr: "" };
    let activeRunId = "";

    const twoStepYaml = `
name: running-steer
jobs:
  step1:
    prompt: "done fast"
  step2:
    needs: [step1]
    prompt: "hold open"
`;

    factory.register("agent.wf4b@215", (desc, buildCtx) => {
      const reg = new ToolRegistry();
      createWorkflowTools(manager).register(reg);
      const isLeaf = Boolean(desc.config.workflow_node);
      const nodeId = String(desc.config.workflow_node_id ?? "");
      const llm = makeMockLlm(async (req, callIdx) => {
        if (!isLeaf) {
          if (buildCtx.sendIndex > 1) {
            return new LLMResponse({ rawText: "ACK_STEER_BG_RESULT" });
          }
          if (callIdx === 1) {
            return new LLMResponse({
              rawText: "",
              toolCalls: [tc("bg", "run_workflow", { yaml: twoStepYaml, background: true })],
            });
          }
          if (callIdx === 2) {
            const r1 = JSON.parse(
              String(req.messages.filter((m) => m.role === "tool").pop()?.content ?? "{}"),
            );
            activeRunId = String(r1.run_id);
            await stage2Entered;
            // Inspect running workflow via ps <run_id> -> step2 MUST be visible with status='running'
            return new LLMResponse({
              rawText: "",
              toolCalls: [tc("ps_live", "manage_workflows", { action: "ps", run_id: activeRunId })],
            });
          }
          if (callIdx === 3) {
            cap4b.psRunning = JSON.parse(
              String(req.messages.filter((m) => m.role === "tool").pop()?.content ?? "{}"),
            );
            // Explicit background=false on running leaf must be rejected with wait guidance (P2-2)
            return new LLMResponse({
              rawText: "",
              toolCalls: [
                tc("st_bad", "message_workflow", {
                  run_id: activeRunId,
                  node: "step2",
                  message: "should reject sync",
                  background: false,
                }),
              ],
            });
          }
          if (callIdx === 4) {
            cap4b.bgFalseErr = String(req.messages.filter((m) => m.role === "tool").pop()?.content ?? "");
            // Steer ACTIVELY RUNNING step2 leaf directly (GATE-299-W1 P1-1)!
            return new LLMResponse({
              rawText: "",
              toolCalls: [
                tc("st", "message_workflow", {
                  run_id: activeRunId,
                  node: "step2",
                  message: "urgent follow-up to active step2",
                  steer: true,
                }),
              ],
            });
          }
          cap4b.sendOut = JSON.parse(
            String(req.messages.filter((m) => m.role === "tool").pop()?.content ?? "{}"),
          );
          releaseStage2();
          return new LLMResponse({ rawText: "STEER_DONE" });
        }
        if (nodeId === "step1") return new LLMResponse({ rawText: "s1_ok" });
        stage2EnteredResolve();
        await stage2Gate;
        return new LLMResponse({ rawText: "s2_ok" });
      });
      return { llm, toolRegistry: reg, hooks };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 4,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    manager = createWorkflowManager({ runtime });
    await runtime.start();

    try {
      const root = await runtime.openSession(baseDescriptor("agent.wf4b@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      const r = await runtime.client.send(root, "go", { messageId: "m-wf4b", actor: HOST_ACTOR });
      const res = await runtime.client.wait(r.input_ref!, {
        actor: HOST_ACTOR,
        deadlineMs: Date.now() + 10_000,
      });
      expect(res.status).toBe("completed");
      const liveNodes =
        (cap4b.psRunning?.nodes as Array<{ node: string; status: string; node_session_id: string }>) ?? [];
      const runningStep2 = liveNodes.find((n) => n.node === "step2");
      expect(runningStep2?.status).toBe("running");
      expect(typeof runningStep2?.node_session_id).toBe("string");
      expect(cap4b.bgFalseErr).toContain("Cannot synchronously wait");
      expect(cap4b.sendOut?.status).toBe("sent_to_leaf");
      expect(cap4b.sendOut?.node).toBe("step2");
      expect(cap4b.sendOut?.node_session_id).toBe(runningStep2?.node_session_id);
      expect(cap4b.sendOut?.delivery).toBe("steer");
      expect(signaled.some((s) => s.action === "steer" && s.node === "step2")).toBe(true);
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 5: onWorkflowDriverSettled listener errors are isolated & never break finalization ──
  it("5. isolates errors thrown inside onWorkflowDriverSettled observers without breaking worker completion", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    const received: WorkflowDriverSettledEvent[] = [];
    let runtime!: Runtime;
    let manager!: ReturnType<typeof createWorkflowManager>;

    factory.register("agent.wf5@215", (desc) => {
      const reg = new ToolRegistry();
      createWorkflowTools(manager).register(reg);
      const isLeaf = Boolean(desc.config.workflow_node);
      const llm = makeMockLlm(async (_req, callIdx) => {
        if (!isLeaf && callIdx === 1) {
          return new LLMResponse({
            rawText: "",
            toolCalls: [tc("r", "run_workflow", { yaml: "name: iso\njobs:\n  a:\n    prompt: hi\n" })],
          });
        }
        return new LLMResponse({ rawText: isLeaf ? "leaf_ok" : "PARENT_OK" });
      });
      return { llm, toolRegistry: reg };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 4,
      recoveryIntervalS: null,
      timersEnabled: false,
      onWorkflowDriverSettled: () => {
        throw new Error("boom observer");
      },
    });
    runtime.worker.onWorkflowDriverSettled((ev) => {
      received.push(ev);
    });
    manager = createWorkflowManager({ runtime });
    await runtime.start();

    try {
      const root = await runtime.openSession(baseDescriptor("agent.wf5@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      const r = await runtime.client.send(root, "go", { messageId: "m-wf5", actor: HOST_ACTOR });
      const res = await runtime.client.wait(r.input_ref!, {
        actor: HOST_ACTOR,
        deadlineMs: Date.now() + 10_000,
      });
      expect(res.status).toBe("completed");
      expect(res.final_text).toBe("PARENT_OK");
      expect(received).toHaveLength(1);
      expect(received[0]!.name).toBe("iso");
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 6: depth+2 guard, workflow_node/leaf tool stripping, and read_only rejection ──
  it("6. enforces parent.depth+2 <= maxSpawnDepth, strips workflowCapability tools on leaves/workflow_node, and hard-rejects read_only parents", async () => {
    // 6a: maxSpawnDepth = 1 must fail at submit time (driver=1, leaf=2 > 1)
    const storeShallow = await openStore(":memory:", { tablePrefix: "pl_", maxSpawnDepth: 1 });
    const factoryShallow = new RegistryRuntimeFactory();
    factoryShallow.register("agent.sh@215", () => ({
      llm: makeMockLlm(() => new LLMResponse({ rawText: "ok" })),
    }));
    const rtShallow = new Runtime({
      store: storeShallow,
      factory: factoryShallow,
      nodeId: "n1",
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    try {
      const root = await rtShallow.openSession(baseDescriptor("agent.sh@215"), { actor: HOST_ACTOR });
      await expect(
        submitWorkflow(
          rtShallow.client,
          root,
          { name: "too-deep", root: { type: "agent", id: "a", spec: { name: "a", system_prompt: "hi" } } },
          { messageId: "m-deep", actor: createTrustedActor("t1", "u1", root.session_id) },
        ),
      ).rejects.toMatchObject({ code: "forbidden" });
    } finally {
      await rtShallow.aclose({ closeStore: true });
    }

    // 6b: workflow_node strips all workflowCapability tools & read_only parent rejected on run
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;
    let manager!: ReturnType<typeof createWorkflowManager>;
    let leafSeenTools: string[] = [];
    let roErrText = "";

    factory.register("agent.guard@215", (desc) => {
      const reg = new ToolRegistry();
      const cli = createWorkflowCliTool(manager);
      reg.register(cli.definition, cli.handler);
      createWorkflowTools(manager).register(reg);
      const isLeaf = Boolean(desc.config.workflow_node);
      const isRo = desc.config.read_only === true;
      const llm = makeMockLlm(async (req, callIdx) => {
        if (isLeaf) {
          leafSeenTools = (req.tools ?? []).map((t) => t.function.name);
          return new LLMResponse({ rawText: `leaf_tools=${leafSeenTools.length}` });
        }
        if (isRo) {
          if (callIdx === 1) {
            return new LLMResponse({
              rawText: "",
              toolCalls: [
                tc("ro1", "workflow_ctl", {
                  command: "run",
                  input: "name: ro\njobs:\n  a:\n    prompt: hi\n",
                }),
              ],
            });
          }
          roErrText = String(req.messages.find((m) => m.role === "tool")?.content ?? "");
          return new LLMResponse({ rawText: "RO_DONE" });
        }
        if (callIdx === 1) {
          return new LLMResponse({
            rawText: "",
            toolCalls: [
              tc("g1", "workflow_ctl", { command: "run", input: "name: g\njobs:\n  a:\n    prompt: hi\n" }),
            ],
          });
        }
        return new LLMResponse({ rawText: "GUARD_OK" });
      });
      return { llm, toolRegistry: reg };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 4,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    manager = createWorkflowManager({ runtime });
    await runtime.start();

    try {
      const root = await runtime.openSession(baseDescriptor("agent.guard@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      const r1 = await runtime.client.send(root, "run", { messageId: "m-g1", actor: HOST_ACTOR });
      await runtime.client.wait(r1.input_ref!, { actor: HOST_ACTOR, deadlineMs: Date.now() + 10_000 });
      // ALL 4 workflow tools stripped on workflow_node (only built-in pass_turn may remain)!
      for (const wfTool of ["workflow_ctl", "run_workflow", "message_workflow", "manage_workflows"]) {
        expect(leafSeenTools).not.toContain(wfTool);
      }

      const roRoot = await runtime.openSession(
        baseDescriptor("agent.guard@215", { max_agent_depth: 1, read_only: true }),
        { actor: HOST_ACTOR },
      );
      const r2 = await runtime.client.send(roRoot, "try ro", { messageId: "m-g2", actor: HOST_ACTOR });
      await runtime.client.wait(r2.input_ref!, { actor: HOST_ACTOR, deadlineMs: Date.now() + 10_000 });
      expect(roErrText).toMatch(/read-only/i);

      // Depth-capped agent (agent_depth >= max_agent_depth) also has ALL workflowCapability tools stripped!
      let cappedSeenTools: string[] = [];
      factory.register("agent.capped@215", () => {
        const reg = new ToolRegistry();
        const cli = createWorkflowCliTool(manager);
        reg.register(cli.definition, cli.handler);
        createWorkflowTools(manager).register(reg);
        return {
          llm: makeMockLlm((req) => {
            cappedSeenTools = (req.tools ?? []).map((t) => t.function.name);
            return new LLMResponse({ rawText: "CAPPED_OK" });
          }),
          toolRegistry: reg,
        };
      });
      const cappedRoot = await runtime.openSession(
        baseDescriptor("agent.capped@215", { agent_depth: 1, max_agent_depth: 1 }),
        { actor: HOST_ACTOR },
      );
      const r3 = await runtime.client.send(cappedRoot, "check capped", {
        messageId: "m-g3",
        actor: HOST_ACTOR,
      });
      await runtime.client.wait(r3.input_ref!, { actor: HOST_ACTOR, deadlineMs: Date.now() + 10_000 });
      for (const wfTool of ["workflow_ctl", "run_workflow", "message_workflow", "manage_workflows"]) {
        expect(cappedSeenTools).not.toContain(wfTool);
      }
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 7: YAML & WorkflowCeiling Fail-Closed guards + aggregated uses: file: diagnostics + allowed_skills ──
  it("7. enforces uses:skill Fail-Closed, 0 fileResolver calls on unsafe paths, @home/symlink blocks, WorkflowCeiling Fail-Closed & allowed_skills clamping", async () => {
    const ws = makeTempDir("pl-wf7-");
    const homeDir = makeTempDir("pl-wf7-home-");
    fs.mkdirSync(path.join(ws, "prompts"), { recursive: true });
    fs.mkdirSync(path.join(homeDir, "logs"), { recursive: true });
    fs.writeFileSync(path.join(ws, "prompts", "ok.md"), "You are a valid markdown charter.", "utf8");
    fs.writeFileSync(path.join(ws, "prompts", "bad.txt"), "Not markdown", "utf8");
    fs.writeFileSync(path.join(ws, "secret.env"), "SECRET=123", "utf8");
    fs.symlinkSync(path.join(ws, "secret.env"), path.join(ws, "prompts", "link_to_env.md"));
    fs.writeFileSync(path.join(homeDir, "logs", "leak.md"), "HOME LEAK", "utf8");

    // GATE-299-W1 P1-2: Direct compileWorkflowYaml MUST call fileResolver 0 times on unsafe paths!
    let unsafeResolverCalls = 0;
    expect(() =>
      compileWorkflowYaml(
        "name: u\njobs:\n  a:\n    uses: file:../escape.md\n  b:\n    uses: file:.git/config.md\n  c:\n    uses: file:@home/logs/leak.md\n",
        {
          fileResolver: () => {
            unsafeResolverCalls += 1;
            return "SHOULD_NEVER_BE_CALLED";
          },
        },
      ),
    ).toThrow(/escapes workspace/);
    expect(unsafeResolverCalls).toBe(0);

    const env = new RuntimeEnv({ workspaceDir: ws, homeDir });
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;

    const results: Record<string, unknown> = {};
    let leafSeenSkills: unknown = null;
    let leafSeenTools: unknown = null;

    const mgrStrict = () =>
      createWorkflowManager({
        runtime,
        runtimeEnv: env,
        templateCatalog: {
          allowedTemplates: new Set<string>(), // empty Set = Fail-Closed!
          resolveRaw: () => "name: secret\njobs:\n  a:\n    prompt: hi\n",
          list: () => [{ name: "secret" }],
        },
        ceiling: {
          inheritParentTools: false,
          tools: null, // Fail-Closed -> empty tool set!
          inheritParentSkills: false,
          skills: null, // Fail-Closed -> empty skill set!
          toolExclude: ["bash"],
        },
      });

    const mgrNoWs = () =>
      createWorkflowManager({
        runtime,
        runtimeEnv: env,
        allowWorkspaceFiles: false,
      });

    const mgrSkills = () =>
      createWorkflowManager({
        runtime,
        runtimeEnv: env,
        ceiling: {
          inheritParentTools: true,
          toolExclude: ["echo"],
          inheritParentSkills: false,
          skills: ["skill_allowed"],
        },
      });

    factory.register("agent.wf7@215", (desc) => {
      const isLeaf = Boolean(desc.config.workflow_node);
      const llm = makeMockLlm(async (_req, callIdx) => {
        if (isLeaf) {
          leafSeenSkills = desc.config.skills;
          leafSeenTools = desc.config.tools;
          return new LLMResponse({ rawText: "leaf_skills_ok" });
        }
        if (callIdx === 1) {
          return new LLMResponse({
            rawText: "",
            toolCalls: [tc("probe", "probe_all", {})],
          });
        }
        return new LLMResponse({ rawText: "PROBING_DONE" });
      });
      const reg = new ToolRegistry();
      reg.register(
        {
          name: "probe_all",
          description: "run policy checks",
          inputSchema: { type: "object", properties: {} },
        },
        async () => {
          const mStrict = mgrStrict();
          const mNoWs = mgrNoWs();
          const mSkills = mgrSkills();

          // 1) uses: skill: rejected (never emits charter:skill:...)
          results.skillUses = await mStrict.check({
            yaml: "name: s\njobs:\n  a:\n    uses: skill:foo\n",
          });

          // 2) Multiple missing uses: file: aggregated in ONE check pass + non-.md + escape + symlink + @home
          results.multiFileErr = await mStrict.check({
            yaml: [
              "name: mf",
              "jobs:",
              "  a:",
              "    uses: file:prompts/missing1.md",
              "  b:",
              "    uses: file:prompts/missing2.md",
              "  c:",
              "    uses: file:prompts/bad.txt",
              "  d:",
              "    uses: file:../escape.md",
              "  e:",
              "    uses: file:prompts/link_to_env.md",
              "  f:",
              "    uses: file:@home/logs/leak.md",
            ].join("\n"),
          });

          // 2b) @home YAML file rejected
          try {
            await mStrict.check({ file: "@home/logs/leak.yaml" });
          } catch (e) {
            results.homeFileCode = (e as RuntimeRequestError).code;
          }

          // 3) allowWorkspaceFiles=false blocks inline uses: file:prompts/ok.md
          results.noWsFile = await mNoWs.check({
            yaml: "name: nows\njobs:\n  a:\n    uses: file:prompts/ok.md\n",
          });

          // 4) inheritParentTools=false && tools=null Fail-Closes explicit tools
          results.emptyToolsFailClosed = await mStrict.check({
            yaml: "name: fc\njobs:\n  a:\n    prompt: hi\n    tools: [echo]\n",
          });

          // 5) inheritParentSkills=false && skills=null Fail-Closes explicit skills
          results.overSkills = await mStrict.check({
            yaml: "name: sk\njobs:\n  a:\n    prompt: hi\n    skills: [skill_forbidden]\n",
          });

          // 6) empty allowedTemplates Set Fail-Closes template list & run
          results.tplList = await mStrict.templates();
          try {
            await mStrict.check({ template: "secret" });
          } catch (e) {
            results.tplForbidden = (e as RuntimeRequestError).code;
          }

          // 7) Valid run with ceiling.skills=["skill_allowed"] & toolExclude=["echo"] clamps leaf!
          results.skillsRun = await mSkills.run({
            yaml: "name: skills-clamp\njobs:\n  a:\n    prompt: hi\n",
          });

          return JSON.stringify({ ok: true });
        },
      );
      return { llm, toolRegistry: reg, runtimeEnv: env };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 4,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    await runtime.start();

    try {
      const root = await runtime.openSession(
        baseDescriptor("agent.wf7@215", {
          max_agent_depth: 1,
          tools: ["probe_all", "echo"],
          skills: ["skill_a", "skill_forbidden"],
        }),
        { actor: HOST_ACTOR },
      );
      const r = await runtime.client.send(root, "check all", { messageId: "m-wf7", actor: HOST_ACTOR });
      const res = await runtime.client.wait(r.input_ref!, {
        actor: HOST_ACTOR,
        deadlineMs: Date.now() + 10_000,
      });
      expect(res.status).toBe("completed");

      const skillUses = results.skillUses as { valid: boolean; problems: string[] };
      expect(skillUses.valid).toBe(false);
      expect(skillUses.problems.join("\n")).toContain("uses: 'skill:foo'");

      const multiFileErr = results.multiFileErr as { valid: boolean; problems: string[] };
      expect(multiFileErr.valid).toBe(false);
      const joinedMf = multiFileErr.problems.join("\n");
      expect(joinedMf).toContain("missing1.md");
      expect(joinedMf).toContain("missing2.md");
      expect(joinedMf).toContain("bad.txt");
      expect(joinedMf).toContain("../escape.md");
      expect(joinedMf).not.toContain("workspace file '../escape.md' not found"); // P1-2: no duplicate fileResolver error!
      expect(joinedMf).toContain("symbolic link"); // P1-3: symlink blocked!
      expect(joinedMf).toContain("@home/logs/leak.md"); // P1-3: @home blocked!
      expect(results.homeFileCode).toBe("forbidden");

      const noWsFile = results.noWsFile as { valid: boolean; problems: string[] };
      expect(noWsFile.valid).toBe(false);
      expect(noWsFile.problems.join("\n")).toContain("allowWorkspaceFiles");

      const fc = results.emptyToolsFailClosed as { valid: boolean; problems: string[] };
      expect(fc.valid).toBe(false);
      expect(fc.problems.join("\n")).toContain("exceeds allowed workflow ceiling");

      const overSkills = results.overSkills as { valid: boolean; problems: string[] };
      expect(overSkills.valid).toBe(false);
      expect(overSkills.problems.join("\n")).toContain("skill_forbidden");

      expect((results.tplList as { templates: unknown[] }).templates).toEqual([]);
      expect(results.tplForbidden).toBe("forbidden");

      expect((results.skillsRun as { status: string }).status).toBe("completed");
      expect(leafSeenSkills).toEqual(["skill_allowed"]);
      expect(leafSeenTools).toContain("probe_all");
      expect(leafSeenTools).not.toContain("echo"); // toolExclude removed 'echo' even when job omitted tools!
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 8: kill on unclaimed queued driver cleans up journal + driverVoided=true (NO onWorkflowDriverSettled bypass) ──
  it("8. kill on unclaimed queued driver updates journal to cancelled, fires WORKFLOW_SIGNALED(driverVoided=true), and does not bypass onWorkflowDriverSettled", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    const signaled: WorkflowSignaledCtx[] = [];
    const driverSettled: WorkflowDriverSettledEvent[] = [];
    const hooks = new AgentHooks();
    hooks.register(HookPoint.WORKFLOW_SIGNALED, (ctx) => {
      signaled.push(ctx);
    });

    let runtime!: Runtime;
    let manager!: ReturnType<typeof createWorkflowManager>;
    const cap8: {
      killOut: Record<string, unknown> | null;
      psActiveAfter: Record<string, unknown> | null;
      psAllAfter: Record<string, unknown> | null;
    } = { killOut: null, psActiveAfter: null, psAllAfter: null };
    let queuedRunId = "";
    let queuedDriverSid = "";

    factory.register("agent.wf8@215", () => {
      const reg = new ToolRegistry();
      reg.register(
        {
          name: "test_kill_queued",
          description: "submit unclaimed & kill",
          inputSchema: { type: "object", properties: {} },
        },
        async () => {
          const parentTarget = createTargetRef(store.storeId, rootSid);
          const handle = await submitWorkflow(
            runtime.client,
            parentTarget,
            {
              name: "queued-never-claimed",
              root: { type: "agent", id: "a", spec: { name: "a", system_prompt: "hi" } },
            },
            {
              messageId: "m-queued-only",
              actor: createTrustedActor("t1", "u1", rootSid),
              deferWake: true, // Keep driver in queued state (never claimed!)
            },
          );
          queuedRunId = handle.runId;
          queuedDriverSid = handle.target.session_id;
          cap8.killOut = await manager.kill({ runId: queuedRunId, reason: "abort before start" });
          cap8.psActiveAfter = await manager.ps({});
          cap8.psAllAfter = await manager.ps({ all: true });
          return "ok";
        },
      );
      return {
        llm: makeMockLlm(async (_req, callIdx) => {
          if (callIdx === 1) {
            return new LLMResponse({ rawText: "", toolCalls: [tc("k1", "test_kill_queued", {})] });
          }
          return new LLMResponse({ rawText: "KILL_DONE" });
        }),
        toolRegistry: reg,
        hooks,
      };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 2,
      recoveryIntervalS: null,
      timersEnabled: false,
      onWorkflowDriverSettled: (ev) => {
        driverSettled.push(ev);
      },
    });
    manager = createWorkflowManager({ runtime });
    await runtime.start();

    let rootSid = "";
    try {
      const root = await runtime.openSession(baseDescriptor("agent.wf8@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      rootSid = root.session_id;
      const r = await runtime.client.send(root, "kill queued", { messageId: "m-wf8", actor: HOST_ACTOR });
      const res = await runtime.client.wait(r.input_ref!, {
        actor: HOST_ACTOR,
        deadlineMs: Date.now() + 10_000,
      });
      expect(res.status).toBe("completed");

      expect(cap8.killOut?.driver_voided).toBe(true);
      const j = await store.getRuntimeState<Record<string, unknown>>(
        queuedDriverSid,
        workflowRunKey(queuedRunId),
      );
      expect(j?.status).toBe("cancelled");
      expect(j?.cancel_by).toBe("user");
      expect(j?.aggregate_delivered).toBe(true);

      // WORKFLOW_SIGNALED(kill, driverVoided=true) fired; onWorkflowDriverSettled NOT bypass-called!
      expect(signaled).toHaveLength(1);
      expect(signaled[0]!.action).toBe("kill");
      expect(signaled[0]!.driverVoided).toBe(true);
      expect(signaled[0]!.name).toBe("queued-never-claimed");
      expect(driverSettled).toHaveLength(0);

      expect((cap8.psActiveAfter?.workflows as unknown[]) ?? []).toHaveLength(0);
      const allList = (cap8.psAllAfter?.workflows as Record<string, unknown>[]) ?? [];
      expect(allList.some((w) => w.run_id === queuedRunId && w.status === "cancelled")).toBe(true);
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 8b (GATE-299-W1 P0-1): kill on ACTIVELY RUNNING driver commits cancelled journal via final() ──
  it("8b. kill on actively running workflow_driver commits cancelled journal (aggregate_delivered=true) via port.final()", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    const signaled: WorkflowSignaledCtx[] = [];
    const driverSettled: WorkflowDriverSettledEvent[] = [];
    let settledResolve!: (ev: WorkflowDriverSettledEvent) => void;
    const settledP = new Promise<WorkflowDriverSettledEvent>((r) => {
      settledResolve = r;
    });
    let leafRunningResolve!: () => void;
    const leafRunningP = new Promise<void>((r) => {
      leafRunningResolve = r;
    });
    const hooks = new AgentHooks();
    hooks.register(HookPoint.WORKFLOW_SIGNALED, (ctx) => {
      signaled.push(ctx);
    });

    let runtime!: Runtime;
    let manager!: ReturnType<typeof createWorkflowManager>;
    const cap8b: {
      runId: string;
      driverSid: string;
      killOut: Record<string, unknown> | null;
      psAll: Record<string, unknown> | null;
      psDetail: Record<string, unknown> | null;
    } = { runId: "", driverSid: "", killOut: null, psAll: null, psDetail: null };

    factory.register("agent.wf8b@215", (desc, buildCtx) => {
      const isLeaf = Boolean(desc.config.workflow_node);
      const reg = new ToolRegistry();
      reg.register(
        {
          name: "kill_running_test",
          description: "start bg wf then kill while running",
          inputSchema: { type: "object", properties: {} },
        },
        async () => {
          const started = await manager.run({
            yaml: "name: kill-running\njobs:\n  slow:\n    prompt: hold forever\n",
            background: true,
          });
          cap8b.runId = String(started.run_id);
          cap8b.driverSid = String(started.driver_session_id);
          await leafRunningP;
          cap8b.killOut = await manager.kill({ runId: cap8b.runId, reason: "stop running workflow" });
          await settledP;
          cap8b.psAll = await manager.ps({ all: true });
          cap8b.psDetail = await manager.ps({ runId: cap8b.runId });
          return "ok";
        },
      );
      return {
        llm: makeMockLlm(async (_req, callIdx) => {
          if (isLeaf) {
            leafRunningResolve();
            await new Promise((r) => setTimeout(r, 400));
            return new LLMResponse({ rawText: "never" });
          }
          if (buildCtx.sendIndex > 1) return new LLMResponse({ rawText: "ACK_CANCEL_RESULT" });
          if (callIdx === 1) {
            return new LLMResponse({ rawText: "", toolCalls: [tc("kr", "kill_running_test", {})] });
          }
          return new LLMResponse({ rawText: "KILL_RUNNING_DONE" });
        }),
        toolRegistry: reg,
        hooks,
      };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 4,
      recoveryIntervalS: null,
      timersEnabled: false,
      onWorkflowDriverSettled: (ev) => {
        driverSettled.push(ev);
        settledResolve(ev);
      },
    });
    manager = createWorkflowManager({ runtime });
    await runtime.start();

    try {
      const root = await runtime.openSession(baseDescriptor("agent.wf8b@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      const r = await runtime.client.send(root, "kill running", { messageId: "m-wf8b", actor: HOST_ACTOR });
      const res = await runtime.client.wait(r.input_ref!, {
        actor: HOST_ACTOR,
        deadlineMs: Date.now() + 10_000,
      });
      expect(res.status).toBe("completed");

      expect(cap8b.killOut?.driver_voided).toBe(false);
      expect(driverSettled).toHaveLength(1);
      expect(driverSettled[0]!.status).toBe("cancelled");
      expect(signaled.some((s) => s.action === "kill" && s.driverVoided === false)).toBe(true);

      // P0-1 critical assertions: journal MUST be updated to cancelled + aggregate_delivered=true!
      const j = await store.getRuntimeState<Record<string, unknown>>(
        cap8b.driverSid,
        workflowRunKey(cap8b.runId),
      );
      expect(j?.status).toBe("cancelled");
      expect(j?.cancel_by).toBe("user");
      expect(j?.aggregate_delivered).toBe(true);

      const allWfs = (cap8b.psAll?.workflows as Array<{ run_id: string; status: string }>) ?? [];
      expect(allWfs.find((w) => w.run_id === cap8b.runId)?.status).toBe("cancelled");
      expect(cap8b.psDetail?.status).toBe("cancelled");
      expect(cap8b.psDetail?.aggregate_delivered).toBe(true);
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 9: 205+ historical closed workflows ps / run_id lookup + multi-instance foreach node_session_id ──
  it("9. handles 205+ closed historical workflows without blindness and exposes per-instance node_session_id on foreach runs", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;
    let manager!: ReturnType<typeof createWorkflowManager>;

    const foreachYaml = `
name: fanout-matrix
jobs:
  item_job:
    strategy:
      matrix:
        item: [alpha, beta]
    prompt: "Process item"
    with:
      val: "\${{ matrix.item }}"
`;

    const cap9: {
      psAllRes: Record<string, unknown> | null;
      psDetailRes: Record<string, unknown> | null;
      disambiguatedLogs: Record<string, unknown> | null;
    } = { psAllRes: null, psDetailRes: null, disambiguatedLogs: null };
    let ambiguousErr = "";
    let newRunId = "";

    factory.register("agent.wf9@215", (desc) => {
      const isLeaf = Boolean(desc.config.workflow_node);
      const reg = new ToolRegistry();
      reg.register(
        {
          name: "run_205_test",
          description: "run foreach after 205 closed rows",
          inputSchema: { type: "object", properties: {} },
        },
        async () => {
          const out = await manager.run({ yaml: foreachYaml });
          newRunId = String(out.run_id);
          cap9.psAllRes = await manager.ps({ all: true });
          cap9.psDetailRes = await manager.ps({ runId: newRunId });
          const nodes = (cap9.psDetailRes.nodes as Array<{ node: string; node_session_id: string }>) ?? [];
          try {
            await manager.logs({ runId: newRunId, node: "item_job-item" });
          } catch (e) {
            ambiguousErr = e instanceof Error ? e.message : String(e);
          }
          cap9.disambiguatedLogs = await manager.logs({
            runId: newRunId,
            node: "item_job-item",
            nodeSessionId: nodes[0]!.node_session_id,
          });
          return "ok";
        },
      );
      return {
        llm: makeMockLlm(async (req, callIdx) => {
          if (isLeaf) {
            const u = String(req.messages.find((m) => m.role === "user")?.content ?? "");
            return new LLMResponse({ rawText: `handled:${u}` });
          }
          if (callIdx === 1) {
            return new LLMResponse({ rawText: "", toolCalls: [tc("m9", "run_205_test", {})] });
          }
          return new LLMResponse({ rawText: "SCENARIO_9_OK" });
        }),
        toolRegistry: reg,
      };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 4,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    manager = createWorkflowManager({ runtime });
    await runtime.start();

    try {
      const root = await runtime.openSession(baseDescriptor("agent.wf9@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      // Seed 205 historical closed workflow_driver rows older than the new run
      const fakeDescHash = "a".repeat(64);
      for (let i = 0; i < 205; i++) {
        const sid = `sess_old_wf_${String(i).padStart(4, "0")}`;
        const rid = `inp_${String(i).padStart(56, "0")}`;
        const fakeIdentHash = String(i).padStart(64, "0");
        await store.db.execute(
          `INSERT INTO pl_sessions (session_id,parent_session_id,created_by_session_id,root_session_id,depth,` +
            `session_kind,descriptor_json,descriptor_hash,creation_identity_hash,start_input_message_id,` +
            `tenant_id,principal_id,cancel_propagation,lifecycle,execution_state,created_at,updated_at) ` +
            `VALUES (?,?,?,?,1,'workflow_driver','{"schema_version":2,"kind":"workflow_driver","definition_ref":"d","model_profile_ref":"m","tool_profile_ref":"t","hook_profile_ref":"h","resource_profile_ref":"r","config":{"workflow":{"spec":{"name":"old"}}},"host_context":{}}',?,?,?,'t1','u1','independent','closed','idle',?,?)`,
          [
            sid,
            root.session_id,
            root.session_id,
            root.session_id,
            fakeDescHash,
            fakeIdentHash,
            rid,
            1000 + i,
            1000 + i,
          ],
        );
      }

      const r = await runtime.client.send(root, "run 205", { messageId: "m-wf9", actor: HOST_ACTOR });
      const res = await runtime.client.wait(r.input_ref!, {
        actor: HOST_ACTOR,
        deadlineMs: Date.now() + 10_000,
      });
      expect(res.status).toBe("completed");

      const allWfs = (cap9.psAllRes?.workflows as Array<{ run_id: string }>) ?? [];
      expect(allWfs.length).toBe(30); // LIMIT 30
      expect(allWfs[0]!.run_id).toBe(newRunId); // Newest DESC first (NOT blind past 200 rows!)

      const detailNodes = (cap9.psDetailRes?.nodes as Array<{ node: string; node_session_id: string }>) ?? [];
      expect(detailNodes).toHaveLength(2);
      expect(detailNodes[0]!.node_session_id).not.toBe(detailNodes[1]!.node_session_id);
      expect(ambiguousErr).toContain("multiple instances");
      expect(cap9.disambiguatedLogs?.node_session_id).toBe(detailNodes[0]!.node_session_id);
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 10: cli_kit splitComma=false, typed --arg, verbatim input, shell-op guard & aliases ──
  it("10. preserves commas in workflow_ctl --arg (while agent_ctl --tools still splits commas), accepts verbatim inline YAML with backticks/&&, and guards bare shell ops", async () => {
    // Direct cli_kit splitComma check
    const wfParsed = parseSubcommandFlags(
      ["--arg", 'items=["a","b"]', "--arg", "note=hello, world", "--path", "a,b"],
      {
        name: "run",
        summary: "run",
        usage: "run",
        flags: [
          { name: "--arg", type: "string", multi: true, splitComma: false },
          { name: "--path", type: "string", multi: true },
        ],
      },
      "workflow_ctl",
    );
    expect(wfParsed.flags["--arg"]).toEqual(['items=["a","b"]', "note=hello, world"]);
    expect(wfParsed.flags["--path"]).toEqual(["a", "b"]);

    // Unquoted shell operators rejected
    expect(() => tokenizeVirtualCli("ps && kill all", { toolName: "workflow_ctl" })).toThrow(VirtualCliError);
    expect(() => tokenizeVirtualCli("ps | grep x", { toolName: "workflow_ctl" })).toThrow(VirtualCliError);
    expect(() => tokenizeVirtualCli("ps; run", { toolName: "workflow_ctl" })).toThrow(VirtualCliError);
    // Quoted shell operators & commas accepted
    expect(tokenizeVirtualCli('run --arg note="a && b, c"', { toolName: "workflow_ctl" })).toEqual([
      "run",
      "--arg",
      "note=a && b, c",
    ]);

    // End-to-end executeWorkflowCli with verbatim backticks/&& in input + alias hints + manage_workflows validation
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;
    let manager!: ReturnType<typeof createWorkflowManager>;
    const cliResults: Record<string, unknown> = {};

    factory.register("agent.wf10@215", () => {
      const reg = new ToolRegistry();
      const toolset = createWorkflowTools(manager);
      reg.register(
        { name: "test_cli", description: "test cli", inputSchema: { type: "object", properties: {} } },
        async () => {
          const tplYaml = [
            "name: tpl-comma",
            "inputs:",
            "  note: {}",
            "  items: {}",
            "  cfg: {}",
            "  count: {}",
            "  flag: {}",
            "jobs:",
            "  a:",
            "    prompt: 'Note=${{ inputs.note }} Items=${{ inputs.items }} Cfg=${{ inputs.cfg }} Count=${{ inputs.count }} Flag=${{ inputs.flag }}'",
          ].join("\n");
          const mgrWithTpl = createWorkflowManager({
            runtime,
            templateCatalog: {
              allowedTemplates: new Set(["tpl-comma"]),
              resolveRaw: (n) => (n === "tpl-comma" ? tplYaml : null),
            },
          });

          cliResults.help = await executeWorkflowCli(["--help"], null, mgrWithTpl);
          cliResults.syntax = await executeWorkflowCli(["syntax"], null, mgrWithTpl);
          cliResults.checkAlias = await executeWorkflowCli(
            tokenizeVirtualCli(
              'validate --tpl tpl-comma --arg items=\'["a","b"]\' --arg cfg=\'{"a":1}\' --arg note="hello, world" --arg count=3 --arg flag=true',
              { toolName: "workflow_ctl" },
            ),
            null,
            mgrWithTpl,
          );
          // P1-4: Verify JSON array & object --arg interpolation does NOT produce "[object Object]" or flatten arrays!
          const compiledDict = compileWorkflowYaml(tplYaml, {
            args: { items: ["a", "b"], cfg: { a: 1 }, note: "hello, world", count: 3, flag: true },
          });
          cliResults.interpolatedPrompt = (
            compiledDict.root as { spec: { system_prompt: string } }
          ).spec.system_prompt;
          const inlineWithBackticks = [
            "name: markdown-inline",
            "jobs:",
            "  code:",
            "    prompt: |",
            "      Run ```bash",
            "      echo a && echo b | cat",
            "      ``` carefully.",
          ].join("\n");
          cliResults.inlineCheck = await executeWorkflowCli(["check"], inlineWithBackticks, mgrWithTpl);

          // Unknown action on manage_workflows -> RuntimeRequestError("invalid_options")
          try {
            await toolset.manage_workflows.handler({ action: "bogus" });
          } catch (e) {
            cliResults.badActionCode = (e as RuntimeRequestError).code;
          }
          // Omitted run_id on wait defaults to "all" -> no_active_workflows
          cliResults.waitDefault = await toolset.manage_workflows.handler({ action: "wait" });
          return "ok";
        },
      );
      return {
        llm: makeMockLlm(async (_req, callIdx) =>
          callIdx === 1
            ? new LLMResponse({ rawText: "", toolCalls: [tc("c10", "test_cli", {})] })
            : new LLMResponse({ rawText: "CLI_OK" }),
        ),
        toolRegistry: reg,
      };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    manager = createWorkflowManager({ runtime });
    await runtime.start();

    try {
      const root = await runtime.openSession(baseDescriptor("agent.wf10@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      const r = await runtime.client.send(root, "cli", { messageId: "m-wf10", actor: HOST_ACTOR });
      await runtime.client.wait(r.input_ref!, { actor: HOST_ACTOR, deadlineMs: Date.now() + 10_000 });

      expect(String(cliResults.help)).toContain("templates");
      expect((cliResults.syntax as { syntax: string }).syntax.split("\n").length).toBeLessThanOrEqual(45);
      const ca = cliResults.checkAlias as { valid: boolean; hints: string[] };
      expect(ca.valid).toBe(true);
      expect(ca.hints.some((h) => h.includes("validate"))).toBe(true);
      expect(ca.hints.some((h) => h.includes("--tpl"))).toBe(true);
      expect(String(cliResults.interpolatedPrompt)).toContain('Items=["a","b"]');
      expect(String(cliResults.interpolatedPrompt)).toContain('Cfg={"a":1}');
      expect(String(cliResults.interpolatedPrompt)).toContain("Note=hello, world");
      expect((cliResults.inlineCheck as { valid: boolean }).valid).toBe(true);
      expect(cliResults.badActionCode).toBe("invalid_options");
      expect((cliResults.waitDefault as { status: string }).status).toBe("no_active_workflows");
      expect(WORKFLOW_CTL_DEFINITION.asyncCapable).toBe(true);
      expect(WORKFLOW_CTL_DEFINITION.workflowCapability).toBe("cli");
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 11: logs --export-file workspace boundary, 0o600 mode, overwrite refusal & read-only guard ──
  it("11. enforces logs --export-file workspace boundary, mode 0o600, workflow_export_path_exists, and read_only block", async () => {
    const ws = makeTempDir("pl-wf11-");
    const env = new RuntimeEnv({ workspaceDir: ws });
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;
    let manager!: ReturnType<typeof createWorkflowManager>;
    const outcomes: Record<string, unknown> = {};

    factory.register("agent.wf11@215", (desc) => {
      const isLeaf = Boolean(desc.config.workflow_node);
      const isRo = desc.config.read_only === true;
      const reg = new ToolRegistry();
      reg.register(
        { name: "test_export", description: "test export", inputSchema: { type: "object", properties: {} } },
        async () => {
          if (isRo) {
            try {
              await manager.logs({
                runId: String(outcomes.runId),
                node: "step1",
                exportFile: "logs/ro.jsonl",
              });
            } catch (e) {
              outcomes.roErr = (e as RuntimeRequestError).code;
            }
            return "ok";
          }
          const runOut = await manager.run({ yaml: "name: exp\njobs:\n  step1:\n    prompt: say hi\n" });
          outcomes.runId = runOut.run_id;
          outcomes.exported = await manager.logs({
            runId: String(runOut.run_id),
            node: "step1",
            exportFile: "logs/step1.jsonl",
          });
          // Overwrite refused
          try {
            await manager.logs({
              runId: String(runOut.run_id),
              node: "step1",
              exportFile: "logs/step1.jsonl",
            });
          } catch (e) {
            outcomes.overwriteCode = (e as RuntimeRequestError).code;
          }
          // Path escape refused
          try {
            await manager.logs({
              runId: String(runOut.run_id),
              node: "step1",
              exportFile: "../outside.jsonl",
            });
          } catch (e) {
            outcomes.escapeCode = (e as RuntimeRequestError).code;
          }
          // @home export path refused (GATE-299-W1 P1-3)
          try {
            await manager.logs({
              runId: String(runOut.run_id),
              node: "step1",
              exportFile: "@home/logs/out.jsonl",
            });
          } catch (e) {
            outcomes.homeExportCode = (e as RuntimeRequestError).code;
          }
          // @workspace/logs/step1.jsonl duplicate refused (GATE-299-W1 P1-3 rawLexical fix)
          try {
            await manager.logs({
              runId: String(runOut.run_id),
              node: "step1",
              exportFile: "@workspace/logs/step1.jsonl",
            });
          } catch (e) {
            outcomes.wsPrefixOverwriteCode = (e as RuntimeRequestError).code;
          }
          return "ok";
        },
      );
      return {
        llm: makeMockLlm(async (_req, callIdx) =>
          isLeaf
            ? new LLMResponse({ rawText: "hello from leaf" })
            : callIdx === 1
              ? new LLMResponse({ rawText: "", toolCalls: [tc("e11", "test_export", {})] })
              : new LLMResponse({ rawText: "EXP_OK" }),
        ),
        toolRegistry: reg,
        runtimeEnv: env,
      };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 4,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    manager = createWorkflowManager({ runtime, runtimeEnv: env });
    await runtime.start();

    try {
      const root = await runtime.openSession(baseDescriptor("agent.wf11@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      const r = await runtime.client.send(root, "export", { messageId: "m-wf11", actor: HOST_ACTOR });
      await runtime.client.wait(r.input_ref!, { actor: HOST_ACTOR, deadlineMs: Date.now() + 10_000 });

      expect((outcomes.exported as { status: string }).status).toBe("exported");
      const exportedPath = path.join(ws, "logs", "step1.jsonl");
      expect(fs.existsSync(exportedPath)).toBe(true);
      expect(fs.statSync(exportedPath).mode & 0o777).toBe(0o600);
      expect(outcomes.overwriteCode).toBe("workflow_export_path_exists");
      expect(outcomes.escapeCode).toBe("forbidden");
      expect(outcomes.homeExportCode).toBe("forbidden");
      expect(outcomes.wsPrefixOverwriteCode).toBe("workflow_export_path_exists");

      // Also verify read_only session blocked on logs --export-file (using same driver owned by roRoot)
      const roRoot = await runtime.openSession(
        baseDescriptor("agent.wf11@215", { max_agent_depth: 1, read_only: true }),
        { actor: HOST_ACTOR },
      );
      // Reparent driver temporarily in SQLite so resolveOwnedDriver succeeds and read_only check triggers
      await store.db.execute(`UPDATE pl_sessions SET parent_session_id=? WHERE start_input_message_id=?`, [
        roRoot.session_id,
        String(outcomes.runId),
      ]);
      const r2 = await runtime.client.send(roRoot, "ro export", {
        messageId: "m-wf11-ro",
        actor: HOST_ACTOR,
      });
      await runtime.client.wait(r2.input_ref!, { actor: HOST_ACTOR, deadlineMs: Date.now() + 10_000 });
      expect(outcomes.roErr).toBe("forbidden");
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 12: Legacy registerWorkflowTool / registerWorkflowTools zero regression ──
  it("12. preserves legacy registerWorkflowTool and registerWorkflowTools exports and behavior untouched", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    const reg1 = new ToolRegistry();
    registerWorkflowTool(reg1);
    expect(reg1.has("workflow")).toBe(true);

    const reg2 = new ToolRegistry();
    registerWorkflowTools(reg2);
    expect(reg2.has("create_workflow")).toBe(true);
    expect(reg2.has("validate_workflow")).toBe(true);
    expect(reg2.has("workflow_status")).toBe(true);

    const cap12: { legacyReceipt: Record<string, unknown> | null } = { legacyReceipt: null };
    factory.register("agent.leg@215", (desc, buildCtx) => {
      const isLeaf = Boolean(desc.config.workflow_node);
      const reg = new ToolRegistry();
      registerWorkflowTool(reg);
      return {
        llm: makeMockLlm(async (req, callIdx) => {
          if (isLeaf) return new LLMResponse({ rawText: "legacy_leaf_ok" });
          if (buildCtx.sendIndex > 1) return new LLMResponse({ rawText: "LEGACY_BG_ACK" });
          if (callIdx === 1) {
            return new LLMResponse({
              rawText: "",
              toolCalls: [
                tc("leg1", "workflow", {
                  action: "create",
                  spec: {
                    name: "legacy-spec",
                    root: { type: "agent", id: "n1", spec: { name: "n1", system_prompt: "hi" } },
                  },
                }),
              ],
            });
          }
          cap12.legacyReceipt = JSON.parse(
            String(req.messages.find((m) => m.role === "tool")?.content ?? "{}"),
          );
          return new LLMResponse({ rawText: "LEGACY_ACCEPTED" });
        }),
        toolRegistry: reg,
      };
    });

    const runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 4,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    await runtime.start();
    try {
      const root = await runtime.openSession(baseDescriptor("agent.leg@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      const r = await runtime.client.send(root, "legacy", { messageId: "m-leg", actor: HOST_ACTOR });
      const res = await runtime.client.wait(r.input_ref!, {
        actor: HOST_ACTOR,
        deadlineMs: Date.now() + 10_000,
      });
      expect(res.status).toBe("completed");
      expect(cap12.legacyReceipt?.status).toBe("accepted");
      expect(typeof cap12.legacyReceipt?.run_id).toBe("string");
      // Check buildWorkflowGraphSummary helper also handles foreach/loop/branch cleanly
      const summary = buildWorkflowGraphSummary(
        (await import("../../src/workflow/spec.js")).WorkflowSpec.fromYaml(
          "name: g-check\njobs:\n  a:\n    prompt: hi\n    outputs:\n      ok: boolean\n  b:\n    needs: [a]\n    prompt: hi2\nloops:\n  lp:\n    jobs: [a, b]\n    until: '${{ needs.a.outputs.ok == true }}'\n    max-iterations: 2\n",
        ),
      );
      expect(summary.root.t).toBe("loop");
      expect(summary.root.max).toBe(2);
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 13 (POST-299-P1-4): stop_at_remaining_pct enforced mid-run + YAML cannot relax ceiling ──
  it("13. enforces stop_at_remaining_pct during active workflow run and prevents YAML from relaxing ceiling pct", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;
    let wave2Calls = 0;
    const cap13: { runOut: Record<string, unknown> | null } = { runOut: null };

    // Ceiling enforces max_tokens=1000 with stop_at_remaining_pct=20 (effective cap = 800 tokens).
    const twoStageYaml = [
      "name: budget-pct-test",
      "jobs:",
      "  step1:",
      "    prompt: 'First stage'",
      "  step2:",
      "    needs: [step1]",
      "    prompt: 'Second stage'",
    ].join("\n");

    factory.register("agent.wf13@215", (desc) => {
      const isLeaf = Boolean(desc.config.workflow_node);
      const nodeId = String(desc.config.workflow_node_id ?? "");
      const reg = new ToolRegistry();
      const mgr = createWorkflowManager({
        runtime,
        ceiling: {
          defaultBudget: { max_tokens: 1000, stop_at_remaining_pct: 20 },
        },
      });
      reg.register(
        { name: "run_budget_wf", description: "run", inputSchema: { type: "object", properties: {} } },
        async () => {
          cap13.runOut = await mgr.run({ yaml: twoStageYaml });
          return "ok";
        },
      );
      return {
        llm: makeMockLlm(async (_req, callIdx) => {
          if (isLeaf) {
            if (nodeId === "step2") wave2Calls += 1;
            // step1 consumes 850 tokens -> >= 800 (1000 * (1 - 20/100)) so step2 MUST fail budget check!
            return new LLMResponse({
              rawText: `done:${nodeId}`,
              tokenUsage: {
                prompt_tokens: 500,
                completion_tokens: 350,
                total_tokens: 850,
                prompt_cached_tokens: null,
                prompt_cache_miss_tokens: null,
                prompt_cache_write_tokens: null,
                completion_reasoning_tokens: null,
                cached_tokens: null,
                cache_hit_tokens: null,
                cache_miss_tokens: null,
                cache_write_tokens: null,
                cache_creation_tokens: null,
                reasoning_tokens: null,
              },
            });
          }
          if (callIdx === 1) {
            return new LLMResponse({ rawText: "", toolCalls: [tc("b1", "run_budget_wf", {})] });
          }
          return new LLMResponse({ rawText: "BUDGET_DONE" });
        }),
        toolRegistry: reg,
      };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 4,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    await runtime.start();
    try {
      const root = await runtime.openSession(baseDescriptor("agent.wf13@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      const r = await runtime.client.send(root, "go", { messageId: "m-wf13", actor: HOST_ACTOR });
      await runtime.client.wait(r.input_ref!, { actor: HOST_ACTOR, deadlineMs: Date.now() + 10_000 });
      expect(wave2Calls).toBe(0);
      expect(cap13.runOut?.status).toBe("failed");
      expect(JSON.stringify(cap13.runOut?.errors ?? [])).toMatch(/max_tokens.*850\/800/i);
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 14 (POST-299-P1-7): co-claimed late workflow_node_result(wake=0) does not swallow workflow_resume ──
  it("14. preserves workflow_resume and exact deliverInputRef when a late wake=0 workflow_node_result is co-claimed", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;
    let leafCalls = 0;
    let resumedSawMsg = "";
    const cap14: { run1: Record<string, unknown> | null; send2: Record<string, unknown> | null } = {
      run1: null,
      send2: null,
    };

    factory.register("agent.wf14@215", (desc) => {
      const isLeaf = Boolean(desc.config.workflow_node);
      const reg = new ToolRegistry();
      const mgr = createWorkflowManager({ runtime });
      reg.register(
        { name: "run_and_late_resume", description: "run", inputSchema: { type: "object", properties: {} } },
        async () => {
          const r1 = await mgr.run({
            yaml: "name: late-res\njobs:\n  n1:\n    prompt: 'Produce text'\n",
          });
          cap14.run1 = r1;
          const driverSid = String(r1.driver_session_id);
          // Inject a pending wake=0 late workflow_node_result into driver's inbox before resume_run!
          await runtime.port.accept(
            createTargetRef(store.storeId, driverSid),
            {
              child_target: createTargetRef(store.storeId, "ses_late_ghost"),
              input_ref: { store_id: store.storeId, session_id: "ses_late_ghost", message_id: "inp_late" },
              status: "completed",
              final_text: "late ghost",
            },
            {
              messageId: "res_late_wake0_noise",
              actor: HOST_ACTOR,
              kind: "workflow_node_result",
              wake: false,
              public: false,
            },
          );
          cap14.send2 = await mgr.send({
            runId: String(r1.run_id),
            node: "n1",
            message: "RECOMPUTE_WITH_THIS_EXACT_TOKEN",
          });
          return "ok";
        },
      );
      return {
        llm: makeMockLlm(async (req, callIdx) => {
          if (isLeaf) {
            leafCalls += 1;
            const lastUser = [...req.messages].reverse().find((m) => m.role === "user")?.content ?? "";
            if (leafCalls === 2) resumedSawMsg = String(lastUser);
            return new LLMResponse({ rawText: `leaf_v${leafCalls}` });
          }
          if (callIdx === 1) {
            return new LLMResponse({ rawText: "", toolCalls: [tc("lr1", "run_and_late_resume", {})] });
          }
          return new LLMResponse({ rawText: "LATE_RESUME_DONE" });
        }),
        toolRegistry: reg,
      };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 4,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    await runtime.start();
    try {
      const root = await runtime.openSession(baseDescriptor("agent.wf14@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      const r = await runtime.client.send(root, "go", { messageId: "m-wf14", actor: HOST_ACTOR });
      await runtime.client.wait(r.input_ref!, { actor: HOST_ACTOR, deadlineMs: Date.now() + 10_000 });
      expect(cap14.run1?.status).toBe("completed");
      expect(cap14.send2?.status).toBe("completed");
      expect(leafCalls).toBe(2);
      expect(resumedSawMsg).toContain("RECOMPUTE_WITH_THIS_EXACT_TOKEN");
      expect(cap14.send2?.final_text).toBe("leaf_v2");
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 15 (POST-299-P1-8): toolExclude enforced on leaf even when effectiveTools is null / tools omitted ──
  it("15. persists tool_exclude on workflow_driver and strips excluded_tools from leaf effectiveRegistry even when tools omitted", async () => {
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;
    let leafSeenToolNames: string[] = [];

    factory.register("agent.wf15@215", (desc) => {
      const isLeaf = Boolean(desc.config.workflow_node);
      const reg = new ToolRegistry();
      reg.register(
        { name: "safe_read", description: "safe", inputSchema: { type: "object", properties: {} } },
        () => "ok",
      );
      reg.register(
        { name: "danger_ssh", description: "danger", inputSchema: { type: "object", properties: {} } },
        () => "nope",
      );
      return {
        llm: makeMockLlm((req) => {
          if (isLeaf) {
            leafSeenToolNames = (req.tools ?? []).map((t) => t.function.name);
            return new LLMResponse({ rawText: "leaf_ok" });
          }
          return new LLMResponse({ rawText: "main_ok" });
        }),
        toolRegistry: reg,
      };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 4,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    await runtime.start();
    try {
      const root = await runtime.openSession(baseDescriptor("agent.wf15@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      // Directly submit with allowedTools=null + toolExclude=["danger_ssh"] (simulating root without effectiveTools)
      const handle = await submitWorkflow(
        runtime.client,
        root,
        {
          name: "exclude-fallback",
          root: { type: "agent", id: "leaf1", spec: { name: "leaf1", system_prompt: "check tools" } },
        },
        {
          messageId: "m-wf15-sub",
          actor: createTrustedActor("t1", "u1", root.session_id),
          allowedTools: null,
          toolExclude: ["danger_ssh"],
        },
      );
      const wfRes = await handle.wait({ deadlineMs: Date.now() + 10_000 });
      expect(wfRes.status).toBe("completed");
      expect(leafSeenToolNames).toContain("safe_read");
      expect(leafSeenToolNames).not.toContain("danger_ssh");
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });

  // ── Scenario 16 (P2-1 / P2-2 / P2-3): subtree cancel atomically closes queued driver journal, @workspace/*.md, --bg=false ──
  it("16. atomically closes queued driver journal on parent subtree cancel, allows @workspace/*.md, and supports --bg=false", async () => {
    const ws = makeTempDir("pl-wf16-");
    fs.mkdirSync(path.join(ws, "prompts"), { recursive: true });
    fs.writeFileSync(path.join(ws, "prompts", "ok.md"), "Valid @workspace charter", "utf8");

    // P2-2 / REAUDIT-299-P1-1: @workspace/*.md MUST actually invoke fileResolver and populate system_prompt!
    let wsResolverCalls = 0;
    const compiledWs = compileWorkflowYaml(
      "name: ws-at\njobs:\n  a:\n    uses: file:@workspace/prompts/ok.md\n",
      {
        fileResolver: (rel) => {
          wsResolverCalls += 1;
          expect(rel).toBe("@workspace/prompts/ok.md");
          return "Valid @workspace charter";
        },
      },
    );
    expect(compiledWs.name).toBe("ws-at");
    expect(wsResolverCalls).toBe(1);
    expect((compiledWs.root as { spec: { system_prompt: string } }).spec.system_prompt).toBe(
      "Valid @workspace charter",
    );
    // Omitting fileResolver for @workspace/*.md MUST fail loudly (never silently emit "")
    expect(() =>
      compileWorkflowYaml("name: ws-no-res\njobs:\n  a:\n    uses: file:@workspace/prompts/ok.md\n"),
    ).toThrow(/fileResolver|requires a workspace fileResolver/i);

    const env = new RuntimeEnv({ workspaceDir: ws });
    const store = await openStore(":memory:", { tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    let runtime!: Runtime;
    let leafSeenAtWsPrompt = "";
    const cap16: {
      bgFalseRes: Record<string, unknown> | null;
      checkAtWs: Record<string, unknown> | null;
      runAtWs: Record<string, unknown> | null;
    } = {
      bgFalseRes: null,
      checkAtWs: null,
      runAtWs: null,
    };

    factory.register("agent.wf16@215", (desc) => {
      const isLeaf = Boolean(desc.config.workflow_node);
      const reg = new ToolRegistry();
      const mgrBgDefault = createWorkflowManager({
        runtime,
        runtimeEnv: env,
        defaultBackground: true,
      });
      reg.register(
        {
          name: "probe_at_ws",
          description: "probe @workspace",
          inputSchema: { type: "object", properties: {} },
        },
        async () => {
          cap16.checkAtWs = await mgrBgDefault.check({
            yaml: "name: at-ws\njobs:\n  a:\n    uses: file:@workspace/prompts/ok.md\n",
          });
          cap16.runAtWs = await mgrBgDefault.run({
            yaml: "name: at-ws-run\njobs:\n  a:\n    uses: file:@workspace/prompts/ok.md\n",
            background: false,
          });
          return "ok";
        },
      );
      reg.register(
        {
          name: "probe_bg_false",
          description: "probe --bg=false",
          inputSchema: { type: "object", properties: {} },
        },
        async () => {
          // P2-3: explicit --bg=false MUST override defaultBackground: true and run synchronously!
          const cliOut = await executeWorkflowCli(
            tokenizeVirtualCli("run --bg=false", { toolName: "workflow_ctl" }),
            "name: bg-false\njobs:\n  a:\n    prompt: 'sync override'\n",
            mgrBgDefault,
          );
          cap16.bgFalseRes = cliOut as Record<string, unknown>;
          return "ok";
        },
      );
      return {
        llm: makeMockLlm(async (req, callIdx) => {
          if (isLeaf) {
            if (req.systemPrompt?.includes("Valid @workspace charter")) {
              leafSeenAtWsPrompt = req.systemPrompt;
            }
            return new LLMResponse({ rawText: "SYNC_OVERRIDE_OK" });
          }
          if (callIdx === 1) {
            return new LLMResponse({
              rawText: "",
              toolCalls: [tc("p2a", "probe_at_ws", {}), tc("p2b", "probe_bg_false", {})],
            });
          }
          return new LLMResponse({ rawText: "P2_DONE" });
        }),
        toolRegistry: reg,
        runtimeEnv: env,
      };
    });

    runtime = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 4,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    await runtime.start();
    try {
      const root = await runtime.openSession(baseDescriptor("agent.wf16@215", { max_agent_depth: 1 }), {
        actor: HOST_ACTOR,
      });
      const r = await runtime.client.send(root, "run p2", { messageId: "m-wf16", actor: HOST_ACTOR });
      await runtime.client.wait(r.input_ref!, { actor: HOST_ACTOR, deadlineMs: Date.now() + 10_000 });

      expect(cap16.checkAtWs?.valid).toBe(true);
      expect(cap16.runAtWs?.status).toBe("completed");
      expect(leafSeenAtWsPrompt).toContain("Valid @workspace charter");
      expect(cap16.bgFalseRes?.status).toBe("completed");
      expect(cap16.bgFalseRes?.final_text).toBe("SYNC_OVERRIDE_OK");

      // P2-1: cancel(parent, { scope: "subtree" }) atomically closes queued child driver journal + strips sync_wait
      const queuedHandle = await submitWorkflow(
        runtime.client,
        root,
        {
          name: "queued-subtree-cancel",
          root: { type: "agent", id: "q1", spec: { name: "q1", system_prompt: "hi" } },
        },
        {
          messageId: "m-wf16-q",
          actor: createTrustedActor("t1", "u1", root.session_id),
          deferWake: true,
          syncWait: { parent_owner_epoch: 1, parent_cancel_seq: 0 },
        },
      );
      const cancelRcpt = await runtime.client.cancel(root, {
        actor: HOST_ACTOR,
        scope: "subtree",
        reason: "parent cancelled",
      });
      expect(cancelRcpt.voided_workflow_driver_ids).toContain(queuedHandle.target.session_id);
      const j = await store.getRuntimeState<Record<string, unknown>>(
        queuedHandle.target.session_id,
        workflowRunKey(queuedHandle.runId),
      );
      expect(j?.status).toBe("cancelled");
      expect(j?.aggregate_delivered).toBe(true);
      const drvRow = await store.getSession(queuedHandle.target.session_id);
      const drvRoute = drvRow?.result_route_json
        ? (JSON.parse(String(drvRow.result_route_json)) as Record<string, unknown>)
        : {};
      expect(drvRoute.sync_wait).toBeUndefined();
    } finally {
      await runtime.aclose({ closeStore: true });
    }
  });
});
