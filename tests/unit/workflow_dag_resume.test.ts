import { describe, expect, it } from "vitest";
import {
  createTrustedActor,
  ensureTaskSchema,
  type LLMRequest,
  LLMResponse,
  type LLMService,
  type LLMStreamChunk,
  planContinuation,
  RegistryRuntimeFactory,
  Runtime,
  readWorkflowJournal,
  resumeRun,
  SessionStore,
  SqliteDatabase,
  validateRuntimeDescriptor,
  WorkflowSpec,
  WorkflowYamlError,
} from "../../src/index.js";

function makeDescriptor() {
  return validateRuntimeDescriptor({
    schema_version: 2,
    kind: "agent",
    definition_ref: "wf.agent@215",
    model_profile_ref: null,
    tool_profile_ref: "spec.tools@215",
    hook_profile_ref: "spec.hooks@215",
    resource_profile_ref: "spec.resources@215",
    config: {},
    host_context: {},
  });
}

describe("Phase 4 YAML Workflow Compiler, DAG Execution & Post-Completion resume_run", () => {
  it("parallel fan-out/fan-in + resume_run on one branch re-runs ONLY that branch and merge (sibling stays untouched)", async () => {
    const rawDb = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(rawDb, "pl_", { create: true });
    const store = new SessionStore(rawDb, { storeId, tablePrefix: "pl_" });

    const yamlText = `
name: fanout_resume_demo
jobs:
  left:
    prompt: LEFT_NODE
  right:
    prompt: RIGHT_NODE
  merge:
    needs: [left, right]
    with:
      l: \${{ needs.left.output }}
      r: \${{ needs.right.output }}
    prompt: MERGE_NODE
`;
    const spec = WorkflowSpec.fromYaml(yamlText, { outputMode: "file" });
    const plan = planContinuation(spec, "left");
    expect(plan.invalidated).toEqual(["left", "merge"]);

    const counts = { left: 0, right: 0, merge: 0 };
    let leftReply = "left_v1";
    const llm: LLMService = {
      async complete(req: LLMRequest): Promise<LLMResponse> {
        const sys = req.systemPrompt ?? "";
        if (sys.includes("LEFT_NODE")) {
          counts.left += 1;
          return new LLMResponse({ rawText: leftReply, finishReason: "stop" });
        }
        if (sys.includes("RIGHT_NODE")) {
          counts.right += 1;
          return new LLMResponse({ rawText: "right_v1", finishReason: "stop" });
        }
        if (sys.includes("MERGE_NODE")) {
          counts.merge += 1;
          return new LLMResponse({ rawText: `merged(${leftReply}+right_v1)`, finishReason: "stop" });
        }
        return new LLMResponse({ rawText: "parent_ack", finishReason: "stop" });
      },
      async *stream(): AsyncIterable<LLMStreamChunk> {},
      async close(): Promise<void> {},
    };

    const factory = new RegistryRuntimeFactory();
    factory.register("wf.agent@215", () => ({ llm }));
    const rt = new Runtime({ store, factory, nodeId: "n_wf1", bootId: "b_wf1", recoveryIntervalS: null });
    const actor = createTrustedActor("t1", "u1", null);

    try {
      await rt.start();
      const parent = await rt.openSession(makeDescriptor(), { actor });
      const handle = await rt.client.workflow(parent, spec, { messageId: "wf_par_1", actor });
      const res1 = await handle.wait({ deadlineMs: Date.now() + 10000 });
      expect(res1.status).toBe("completed");
      expect(counts).toEqual({ left: 1, right: 1, merge: 1 });
      expect(res1.final?.final_text).toBe("merged(left_v1+right_v1)");

      leftReply = "left_v2";
      const resumed = await handle.resume({
        nodeId: "left",
        message: "redo left",
        messageId: "wf_par_resume_1",
      });
      const res2 = await resumed.wait({ deadlineMs: Date.now() + 10000 });
      expect(res2.status).toBe("completed");
      // RIGHT stayed untouched (count === 1), ONLY left & merge re-ran!
      expect(counts).toEqual({ left: 2, right: 1, merge: 2 });
      expect(res2.final?.final_text).toBe("merged(left_v2+right_v1)");

      const journal = await readWorkflowJournal(store, parent.session_id, handle.runId);
      expect(journal?.aggregate_delivered).toBe(true);
      const leftNode = journal?.nodes.find((n) => n.path === "left");
      expect(leftNode).toBeDefined();
      const leftMsgs = await store.listMessages(leftNode!.session_id, { limit: 20 });
      expect(leftMsgs.items.some((m) => m.content?.includes("left_v1"))).toBe(true);
      expect(leftMsgs.items.some((m) => m.content?.includes("left_v2"))).toBe(true);

      await rt.aclose({ closeStore: false });
    } finally {
      await store.close();
    }
  });

  it("evaluates conditional if/when skipping, loop convergence, and fallback on failure", async () => {
    const rawDb = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(rawDb, "pl_", { create: true });
    const store = new SessionStore(rawDb, { storeId, tablePrefix: "pl_" });

    let loopAttempt = 0;
    let skippedRan = false;
    const spec = WorkflowSpec.fromJson({
      name: "cond_loop_fallback",
      root: {
        type: "sequence",
        steps: [
          {
            type: "agent",
            id: "check",
            spec: { name: "check", system_prompt: "CHECK" },
            output_schema: {
              name: "check_out",
              schema: { type: "object", properties: { ok: { type: "boolean" } }, required: ["ok"] },
            },
          },
          {
            type: "agent",
            id: "skipped",
            spec: { name: "skipped", system_prompt: "SKIPPED" },
            inputs_from: ["check"],
            when: { ref: "check.ok", op: "eq", value: true },
          },
          {
            type: "loop",
            id: "refine_loop",
            max_iterations: 4,
            until: { ref: "worker.done", op: "eq", value: true },
            body: {
              type: "agent",
              id: "worker",
              spec: { name: "worker", system_prompt: "WORKER" },
              output_schema: {
                name: "w_out",
                schema: { type: "object", properties: { done: { type: "boolean" } }, required: ["done"] },
              },
            },
          },
          {
            type: "agent",
            id: "risky",
            spec: { name: "risky", system_prompt: "RISKY" },
            fallback: {
              type: "agent",
              id: "safe_fallback",
              spec: { name: "safe_fallback", system_prompt: "FALLBACK" },
            },
          },
        ],
      },
    });

    const llm: LLMService = {
      async complete(req: LLMRequest): Promise<LLMResponse> {
        const sys = req.systemPrompt ?? "";
        if (sys.includes("CHECK")) return new LLMResponse({ rawText: '{"ok": false}', finishReason: "stop" });
        if (sys.includes("SKIPPED")) {
          skippedRan = true;
          return new LLMResponse({ rawText: "should not run", finishReason: "stop" });
        }
        if (sys.includes("WORKER")) {
          loopAttempt += 1;
          return new LLMResponse({
            rawText: JSON.stringify({ done: loopAttempt >= 2 }),
            finishReason: "stop",
          });
        }
        if (sys.includes("RISKY")) throw new Error("risky exploded");
        if (sys.includes("FALLBACK"))
          return new LLMResponse({ rawText: "recovered via fallback", finishReason: "stop" });
        return new LLMResponse({ rawText: "ok", finishReason: "stop" });
      },
      async *stream(): AsyncIterable<LLMStreamChunk> {},
      async close(): Promise<void> {},
    };

    const factory = new RegistryRuntimeFactory();
    factory.register("wf.agent@215", () => ({ llm }));
    const rt = new Runtime({ store, factory, nodeId: "n_wf2", bootId: "b_wf2", recoveryIntervalS: null });
    const actor = createTrustedActor("t1", "u1", null);

    try {
      await rt.start();
      const parent = await rt.openSession(makeDescriptor(), { actor });
      const handle = await rt.client.workflow(parent, spec, { messageId: "wf_clf_1", actor });
      const res = await handle.wait({ deadlineMs: Date.now() + 10000 });
      expect(res.status).toBe("completed");
      expect(skippedRan).toBe(false);
      expect(loopAttempt).toBe(2);
      expect(res.final?.final_text).toBe("recovered via fallback");

      // YAML error aggregates multiple diagnostics in a single pass
      let yamlErr: WorkflowYamlError | null = null;
      try {
        WorkflowSpec.fromYaml("on: [push]\njobs:\n  bad:\n    runs-on: ubuntu-latest\n");
      } catch (e) {
        if (e instanceof WorkflowYamlError) yamlErr = e;
      }
      expect(yamlErr).not.toBeNull();
      expect(yamlErr!.problems.length).toBeGreaterThanOrEqual(3);

      // resumeRun on non-workflow_driver session rejected with not_found
      await expect(
        resumeRun(rt.client, parent, { nodeId: "check", message: "x", messageId: "m_bad", actor }),
      ).rejects.toMatchObject({ code: "not_found" });

      await rt.aclose({ closeStore: false });
    } finally {
      await store.close();
    }
  });

  it("enforces YAML 1.2 Norway string, prototype-key safety, resumeRun idempotency/non-wedging, and fast cancellation", async () => {
    // 1. YAML 1.2 Norway problem: NO stays string "NO", not boolean false
    const norway = WorkflowSpec.fromYaml(
      `name: norway\ninputs:\n  country: NO\njobs:\n  greet:\n    prompt: 'Country is \${{ inputs.country }}.'\n`,
    );
    expect(norway.root.type).toBe("agent");
    if (norway.root.type === "agent") {
      expect(norway.root.spec.system_prompt).toBe("Country is NO.");
    }

    // 2. Prototype keys in YAML rejected cleanly (no [native code] leak)
    let protoErr: WorkflowYamlError | null = null;
    try {
      WorkflowSpec.fromYaml("name: p\ntoString: 1\njobs:\n  a:\n    prompt: hi\n");
    } catch (e) {
      if (e instanceof WorkflowYamlError) protoErr = e;
    }
    expect(protoErr).not.toBeNull();
    expect(protoErr!.message).not.toContain("[native code]");

    // 3. Failed resumeRun (reserved messageId prefix) does NOT wedge journal, and valid retry is idempotent
    const rawDb = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(rawDb, "pl_", { create: true });
    const store = new SessionStore(rawDb, { storeId, tablePrefix: "pl_" });
    let slowRelease: (() => void) | null = null;
    let fallbackCalled = false;

    const llm: LLMService = {
      async complete(req: LLMRequest): Promise<LLMResponse> {
        const sys = req.systemPrompt ?? "";
        if (sys.includes("SLOW_NODE")) {
          await new Promise<void>((resolve) => {
            slowRelease = resolve;
            req.signal?.addEventListener("abort", () => resolve(), { once: true });
          });
          if (req.signal?.aborted) throw new Error("aborted");
          return new LLMResponse({ rawText: "slow_done", finishReason: "stop" });
        }
        if (sys.includes("CANCEL_FALLBACK")) {
          fallbackCalled = true;
          return new LLMResponse({ rawText: "should_not_run", finishReason: "stop" });
        }
        return new LLMResponse({ rawText: "step_ok", finishReason: "stop" });
      },
      async *stream(): AsyncIterable<LLMStreamChunk> {},
      async close(): Promise<void> {},
    };

    const factory = new RegistryRuntimeFactory();
    factory.register("wf.agent@215", () => ({ llm }));
    const rt = new Runtime({ store, factory, nodeId: "n_wf3", bootId: "b_wf3", recoveryIntervalS: null });
    const actor = createTrustedActor("t1", "u1", null);

    try {
      await rt.start();
      const parent = await rt.openSession(makeDescriptor(), { actor });
      const simpleSpec = WorkflowSpec.fromYaml("name: s\njobs:\n  a:\n    prompt: SIMPLE\n");
      const h = await rt.client.workflow(parent, simpleSpec, { messageId: "wf_idem_1", actor });
      const r1 = await h.wait({ deadlineMs: Date.now() + 10000 });
      expect(r1.status).toBe("completed");

      // Reserved prefix fails in port.accept() — journal must stay aggregate_delivered=true (not wedged!)
      await expect(
        h.resume({ nodeId: "a", message: "redo", messageId: "res_forbidden_id" }),
      ).rejects.toMatchObject({ code: "invalid_options" });

      const jAfterFail = await readWorkflowJournal(store, parent.session_id, h.runId);
      expect(jAfterFail?.aggregate_delivered).toBe(true);

      // Valid resume succeeds and re-calling with the same messageId returns idempotent handle
      const rHandle1 = await h.resume({ nodeId: "a", message: "redo", messageId: "wf_resume_idem_1" });
      const rHandle2 = await h.resume({ nodeId: "a", message: "redo", messageId: "wf_resume_idem_1" });
      expect(rHandle2.inputRef.message_id).toBe(rHandle1.inputRef.message_id);
      const r2 = await rHandle1.wait({ deadlineMs: Date.now() + 10000 });
      expect(r2.status).toBe("completed");

      // 4. Cancellation unblocks wait() immediately and does NOT invoke fallback
      const cancelSpec = WorkflowSpec.fromJson({
        name: "cancel_test",
        root: {
          type: "agent",
          id: "slow",
          spec: { name: "slow", system_prompt: "SLOW_NODE" },
          fallback: {
            type: "agent",
            id: "fb",
            spec: { name: "fb", system_prompt: "CANCEL_FALLBACK" },
          },
        },
      });
      const ch = await rt.client.workflow(parent, cancelSpec, { messageId: "wf_cancel_1", actor });
      // Wait briefly until slow leaf is in-flight
      const t0 = Date.now();
      while (!slowRelease && Date.now() - t0 < 3000) {
        await new Promise((r) => setTimeout(r, 15));
      }
      await rt.client.cancel(ch.target, { actor, scope: "subtree", reason: "stop now" });
      const cancelRes = await ch.wait({ deadlineMs: Date.now() + 5000 });
      expect(cancelRes.status).toBe("cancelled");
      expect(fallbackCalled).toBe(false);

      await rt.aclose({ closeStore: false });
    } finally {
      await store.close();
    }
  });
});
