# YAML 1.2 Workflows & Selective Post-Completion `resume()`

`power-loop` includes a deterministic workflow compiler and DAG runner that executes inside the same 6-table Schema 18 store—with zero external workflow daemon and zero LLM slots consumed by the orchestrator itself.

---

## 1. Execution Model

When you submit a workflow via `runtime.client.workflow(parentTarget, spec, { messageId, actor })`:

1. A lightweight **`workflow_driver`** child session is created (`session_kind = 'workflow_driver'`). It consumes **0 LLM slots** and coordinates node scheduling purely from durable database state.
2. Each `agent` leaf node runs as a child `agent` session with its own persisted message history.
3. Progress is recorded in an **`owner_epoch`-fenced workflow journal** inside `{p}session_runtime_state` (`workflow:node:<sha256>`), so worker crashes mid-DAG recover without losing completed nodes.
4. When the workflow finishes, you can inspect the journal (`readWorkflowJournal`) or call **`handle.resume({ nodeId, message, messageId })`** to re-run only the invalidated downstream closure.

---

## 2. Strict YAML 1.2 Grammar

Compile YAML workflows with `WorkflowSpec.fromYaml(yamlText, options)` or `compileWorkflowYaml(yamlText, options)`:

```yaml
name: release_check
timeout-minutes: 15
inputs:
  branch:
    type: string
    default: main

jobs:
  lint:
    prompt: Check code formatting and lint rules on branch ${{ inputs.branch }}.
    outputs:
      passed:
        type: boolean

  tests:
    prompt: Run unit and integration tests and summarize any failures.

  summary:
    needs: [lint, tests]
    if: ${{ needs.lint.outputs.passed == true }}
    with:
      lint_report: ${{ needs.lint.output }}
      test_report: ${{ needs.tests.output }}
    prompt: Write a concise release readiness summary.
```

### Compiler Guarantees

- **Strict YAML 1.2 parsing**: rejects malformed structures and reports all schema problems in a single `WorkflowYamlError`.
- **GitHub Actions false-friend diagnostics**: explicitly rejects GHA-only keys (`runs-on`, `steps`, `run`, `on`, `env`, `container`, `services`, `permissions`, `concurrency`) with actionable error messages.
- **Kahn topological wave layering**: detects cycles at compile time and groups independent jobs into parallel execution waves automatically.
- **File reference slicing (`@@FILEREF:@@`)**: large job outputs written in `outputMode: "file"` can be referenced and sliced cleanly (`@@FILEREF:path[start:end]@@`) without blowing up prompt budgets.
- **Subgraph compilation**: pass `{ path: ["summary"] }` to compile only the dependency-closed subset needed for a target job.

---

## 3. Programmatic 6-Node IR

Under the hood, YAML compiles to a typed 6-node Intermediate Representation (`WorkflowNode`) that you can also construct directly:

| Node Type | Purpose |
|---|---|
| `agent` | Executes a single agent leaf (`spec`, `input`, `inputs_from`, `output_schema`, `when`, `fallback`, `output_file`, `continue_on_error`, `retry`) |
| `sequence` | Runs `steps` sequentially |
| `parallel` | Runs `branches` concurrently with optional `max_concurrency` |
| `foreach` | Iterates over `items` or `items_from` (`parallel` / sequential, `max_concurrency`) |
| `branch` | Routes dynamically based on `on` expression across `cases` and `default` |
| `loop` | Repeats `body` until `until` condition holds (with `max_iterations` and `on_exhausted: "fail" \| "continue"`) |

Conditions (`WhenCondition`) support `eq`, `ne`, `in`, `truthy`, and `falsy`.

---

## 4. Selective Post-Completion `resume()`

Unlike replay-from-scratch workflow engines, `power-loop` preserves every node's session and journal entry after completion.

```ts
import { planContinuation, readWorkflowJournal } from "@power-loop/sdk";

// Inspect which downstream nodes will be invalidated before resuming
const plan = planContinuation(spec, "left");
console.log(plan.invalidated); // ["left", "merge"] — sibling "right" is untouched!

// Resume from "left" with new instructions
const resumed = await handle.resume({
  nodeId: "left",
  message: "Include rate-limiting guarantees in the API section.",
  messageId: "wf-1-resume",
});
const result = await resumed.wait();

// Inspect full journal state
const journal = await readWorkflowJournal(store, parent.session_id, handle.runId);
```

When `left` resumes:
- `left`'s original child session receives the follow-up message with its prior history intact.
- Sibling `right` is **not** re-executed; its cached output feeds directly into `merge`.
- Downstream `merge` re-runs with the updated `left` output and existing `right` output.

See the runnable demonstration in [`examples/04-yaml-workflow-resume.ts`](../examples/04-yaml-workflow-resume.ts).

---

## 5. Model-Facing `workflow` Tool

Agents can also author, validate, launch, inspect, cancel, and message workflow nodes autonomously via the opt-in `workflow` tool (`registerWorkflowTool` / `workflowToolDefinition`), which exposes 11 actions (`help`, `view`, `path`, `validate`, `create`, `status`, `list`, `cancel`, `leaves`, `logs`, `send`).
