/**
 * Example 04: YAML 1.2 DAG workflow + selective post-completion resume().
 *
 * Runs a 3-node fan-out/fan-in DAG (left + right -> merge), then resumes from
 * 'left' with a revision:
 *   - 'left' and downstream 'merge' re-run (count = 2)
 *   - untouched sibling 'right' is NOT re-run (count stays 1)
 *
 * Run:
 *   pnpm exec tsx examples/04-yaml-workflow-resume.ts
 */
import {
  createTrustedActor,
  type LLMRequest,
  LLMResponse,
  type LLMService,
  type LLMStreamChunk,
  openStore,
  planContinuation,
  RegistryRuntimeFactory,
  Runtime,
  validateRuntimeDescriptor,
  WorkflowSpec,
} from "../src/index.js";

const workflowYaml = `
name: architecture_review
jobs:
  left:
    prompt: LEFT_TRACK Draft API contract notes.
  right:
    prompt: RIGHT_TRACK Audit relational schema constraints.
  merge:
    needs: [left, right]
    with:
      api: \${{ needs.left.output }}
      db: \${{ needs.right.output }}
    prompt: MERGE_TRACK Synthesize both tracks into a final engineering summary.
`;

const spec = WorkflowSpec.fromYaml(workflowYaml, { outputMode: "file" });
const plan = planContinuation(spec, "left");
console.log(`[plan] resuming from 'left' invalidates only: ${JSON.stringify(plan.invalidated)}`);

const runs = { left: 0, right: 0, merge: 0 };
let leftDraft = "API v1 (REST + webhook)";

const llm: LLMService = {
  async complete(req: LLMRequest): Promise<LLMResponse> {
    const sys = req.systemPrompt ?? "";
    if (sys.includes("LEFT_TRACK")) {
      runs.left += 1;
      return new LLMResponse({ rawText: leftDraft, finishReason: "stop" });
    }
    if (sys.includes("RIGHT_TRACK")) {
      runs.right += 1;
      return new LLMResponse({ rawText: "Schema 18 (6 tables, 24 CHECK invariants)", finishReason: "stop" });
    }
    if (sys.includes("MERGE_TRACK")) {
      runs.merge += 1;
      return new LLMResponse({
        rawText: `Summary: [${leftDraft}] + [Schema 18 verified]`,
        finishReason: "stop",
      });
    }
    return new LLMResponse({ rawText: "ok", finishReason: "stop" });
  },
  async *stream(): AsyncIterable<LLMStreamChunk> {},
  async close(): Promise<void> {},
};

const store = await openStore(":memory:", { tablePrefix: "pl_" });
const factory = new RegistryRuntimeFactory();
factory.register("workflow/reviewer@215", () => ({ llm }));

const runtime = new Runtime({
  store,
  factory,
  nodeId: "node-wf",
  recoveryIntervalS: null,
  timersEnabled: false,
});
const actor = createTrustedActor("tenant-1", "user-1", null);

try {
  await runtime.start();
  const parent = await runtime.openSession(
    validateRuntimeDescriptor({
      schema_version: 2,
      kind: "agent",
      definition_ref: "workflow/reviewer@215",
      model_profile_ref: null,
      tool_profile_ref: "tools/default@215",
      hook_profile_ref: "hooks/default@215",
      resource_profile_ref: "resources/default@215",
      config: {},
      host_context: {},
    }),
    { actor },
  );

  // Initial full DAG run
  const handle = await runtime.client.workflow(parent, spec, { messageId: "wf-run-1", actor });
  const first = await handle.wait({ deadlineMs: Date.now() + 10_000 });
  console.log(`[run 1] status=${first.status} counts=${JSON.stringify(runs)}`);
  console.log(`[run 1] output=${first.final?.final_text}`);

  // Selective post-completion resume starting at 'left'
  leftDraft = "API v2 (idempotent endpoints + strict rate limits)";
  const resumed = await handle.resume({
    nodeId: "left",
    message: "Tighten API notes to cover idempotency and rate limits.",
    messageId: "wf-run-1-resume",
  });
  const second = await resumed.wait({ deadlineMs: Date.now() + 10_000 });
  console.log(`[run 2] status=${second.status} counts=${JSON.stringify(runs)}`);
  console.log(`[run 2] output=${second.final?.final_text}`);
  console.log(`[verify] untouched sibling 'right' ran exactly ${runs.right} time(s).`);
} finally {
  await runtime.aclose();
}
