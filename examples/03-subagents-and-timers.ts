/**
 * Example 03: Async subagent spawning, subtree event subscriptions & durable timers.
 *
 * Uses a deterministic offline LLM so the full async lifecycle completes in < 1s:
 *  1. Root agent invokes `spawn_agent` (auto_close=true, subscribe="descendants")
 *     and `schedule_wakeup` (durable SQL timer).
 *  2. Child agent executes asynchronously, returns its result, and auto-closes.
 *  3. The durable timer fires automatically via `Runtime.timers` and wakes the root session.
 *
 * Run:
 *   pnpm exec tsx examples/03-subagents-and-timers.ts
 */
import {
  createDefaultToolRegistry,
  createMessageAgentTool,
  createSpawnAgentTool,
  createTrustedActor,
  type LLMRequest,
  LLMResponse,
  type LLMService,
  type LLMStreamChunk,
  openStore,
  RegistryRuntimeFactory,
  Runtime,
  validateRuntimeDescriptor,
} from "../src/index.js";

const store = await openStore(":memory:", { tablePrefix: "pl_" });
const actor = createTrustedActor("tenant-1", "user-1", null);

let rootCalls = 0;
let childCalls = 0;

const llm: LLMService = {
  async complete(req: LLMRequest): Promise<LLMResponse> {
    const sys = req.systemPrompt ?? "";
    if (sys.includes("CHILD_ANALYST")) {
      childCalls += 1;
      return new LLMResponse({
        rawText: "Child analysis complete: p99 latency dropped from 420ms to 118ms.",
        finishReason: "stop",
      });
    }

    rootCalls += 1;
    if (rootCalls === 1) {
      return new LLMResponse({
        rawText: "",
        toolCalls: [
          {
            id: "tc_spawn_1",
            type: "function",
            function: {
              name: "spawn_agent",
              arguments: JSON.stringify({
                name: "latency-analyst",
                task: "Inspect p99 latency metrics and summarize.",
                system_prompt: "CHILD_ANALYST: analyze latency concisely.",
                auto_close: true,
                subscribe: "descendants",
              }),
            },
          },
          {
            id: "tc_timer_1",
            type: "function",
            function: {
              name: "schedule_wakeup",
              arguments: JSON.stringify({
                delay_seconds: 30,
                note: "verify_followup_status",
              }),
            },
          },
        ],
        finishReason: "tool_calls",
      });
    }
    return new LLMResponse({
      rawText: `Root turn #${rootCalls} acknowledged.`,
      finishReason: "stop",
    });
  },
  async *stream(): AsyncIterable<LLMStreamChunk> {},
  async close(): Promise<void> {},
};

const factory = new RegistryRuntimeFactory();
const runtime = new Runtime({
  store,
  factory,
  nodeId: "node-subagents",
  timersEnabled: true,
  timerScanIntervalS: 0.05,
  recoveryIntervalS: null,
});

factory.register("coordinator/default@215", () => {
  const registry = createDefaultToolRegistry({ preset: "full" });
  const spawnTool = createSpawnAgentTool({ runtime });
  const msgTool = createMessageAgentTool({ runtime });
  registry.register(spawnTool.definition, spawnTool.handler);
  registry.register(msgTool.definition, msgTool.handler);
  return {
    llm,
    toolRegistry: registry,
    config: { systemPrompt: "You coordinate async subagents and scheduled follow-ups." },
  };
});

try {
  await runtime.start();
  const root = await runtime.openSession(
    validateRuntimeDescriptor({
      schema_version: 2,
      kind: "agent",
      definition_ref: "coordinator/default@215",
      model_profile_ref: null,
      tool_profile_ref: "tools/default@215",
      hook_profile_ref: "hooks/default@215",
      resource_profile_ref: "resources/default@215",
      config: { max_agent_depth: 2 },
      host_context: {},
    }),
    { actor },
  );

  const receipt = await runtime.client.send(
    root,
    "Delegate latency analysis to a child agent and schedule a follow-up wakeup.",
    { messageId: "msg-root-1", actor },
  );
  const res = await runtime.client.wait(receipt.input_ref!, { actor, deadlineMs: Date.now() + 5000 });
  console.log(`[root] initial turn finished: ${res.final_text}`);

  // Fast-forward the armed timer so the example finishes immediately
  const timers = await store.listTimers(root.session_id);
  console.log(`[timers] armed durable timers in SQL: ${timers.length}`);
  if (timers[0]) {
    await store.transitionTimer(root.session_id, timers[0].timer_id, {
      fromStatus: "armed",
      toStatus: "armed",
      dueAt: Date.now() - 10,
    });
  }

  // Wait for child completion + timer wakeup turns to settle
  const deadline = Date.now() + 5000;
  while (Date.now() < deadline) {
    const curTimers = await store.listTimers(root.session_id);
    if (childCalls >= 1 && curTimers.every((t) => t.status === "fired") && rootCalls >= 4) {
      break;
    }
    await new Promise((r) => setTimeout(r, 30));
  }

  const children = await store.listChildren(root.session_id);
  const updatedTimers = await store.listTimers(root.session_id);
  console.log(`[subagents] child sessions=${children.length} child_llm_calls=${childCalls}`);
  for (const child of children) {
    console.log(`  - child=${child.session_id} lifecycle=${child.lifecycle} (auto_close=true)`);
  }
  console.log(
    `[timers] timer status after firing: ${updatedTimers.map((t) => `${t.timer_id}=${t.status}`).join(", ")}`,
  );
  console.log(`[root] total LLM turns (initial + child result + timer wakeup): ${rootCalls}`);
} finally {
  await runtime.aclose();
}
