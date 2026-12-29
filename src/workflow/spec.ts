import { PowerLoopError } from "../canonical/errors.js";
import { type CompileWorkflowYamlOptions, compileWorkflowYaml } from "./yaml.js";

export class WorkflowSpecError extends PowerLoopError {
  readonly code = "workflow.spec_error";
  readonly problems: readonly string[];

  constructor(messageOrProblems: string | readonly string[]) {
    const list = typeof messageOrProblems === "string" ? [messageOrProblems] : [...messageOrProblems];
    super(list.join("\n"));
    this.name = "WorkflowSpecError";
    this.problems = list;
  }
}

export type WhenOp = "eq" | "ne" | "in" | "truthy" | "falsy";

export interface WhenCondition {
  ref: string;
  op: WhenOp;
  value?: unknown;
}

export interface AgentNodeSpec {
  name: string;
  system_prompt: string;
  model?: string | null;
  tools?: string[] | null;
  skills?: string[] | null;
  role_mode?: string | null;
  reason?: boolean | null;
  system_prompt_prefix?: string | null;
  metadata?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface OutputSchemaSpec {
  name: string;
  schema: Record<string, unknown>;
  strict?: boolean;
}

export interface AgentNode {
  type: "agent";
  id: string;
  spec: AgentNodeSpec;
  input?: string;
  inputs_from?: string[];
  output_schema?: OutputSchemaSpec | null;
  when?: WhenCondition | null;
  fallback?: WorkflowNode | null;
  output_file?: string | null;
  continue_on_error?: boolean;
  retry?: Record<string, unknown> | null;
  continuation?: Record<string, unknown> | null;
}

export interface SequenceNode {
  type: "sequence";
  id?: string;
  steps: WorkflowNode[];
}

export interface ParallelNode {
  type: "parallel";
  id?: string;
  branches: WorkflowNode[];
  max_concurrency?: number;
  concurrency_scope?: "branch" | "leaf";
}

export interface ForeachNode {
  type: "foreach";
  id?: string;
  as: string;
  items?: unknown[];
  items_from?: string;
  body: WorkflowNode;
  parallel?: boolean;
  max_concurrency?: number;
}

export interface BranchNode {
  type: "branch";
  id?: string;
  on: string;
  cases: Record<string, WorkflowNode>;
  default?: WorkflowNode | null;
}

export interface LoopNode {
  type: "loop";
  id: string;
  body: WorkflowNode;
  until: WhenCondition;
  max_iterations?: number;
  continue_nodes?: string[];
  on_exhausted?: "fail" | "continue";
}

export type WorkflowNode = AgentNode | SequenceNode | ParallelNode | ForeachNode | BranchNode | LoopNode;

export interface WorkflowSpecDict {
  name: string;
  input?: string;
  budget?: Record<string, unknown> | null;
  timeout_s?: number | null;
  metadata?: Record<string, unknown>;
  root: WorkflowNode;
}

const VALID_WHEN_OPS = new Set<string>(["eq", "ne", "in", "truthy", "falsy"]);

function validateWhen(raw: unknown, where: string): WhenCondition {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    throw new WorkflowSpecError(`${where}: condition must be an object`);
  }
  const obj = raw as Record<string, unknown>;
  const ref = typeof obj.ref === "string" ? obj.ref.trim() : "";
  if (!ref) throw new WorkflowSpecError(`${where}: condition.ref is required`);
  const op = String(obj.op ?? "truthy") as WhenOp;
  if (!VALID_WHEN_OPS.has(op)) {
    throw new WorkflowSpecError(`${where}: unsupported condition op '${op}'`);
  }
  return "value" in obj ? { ref, op, value: obj.value } : { ref, op };
}

function validateNode(raw: unknown, seenIds: Set<string>): WorkflowNode {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    throw new WorkflowSpecError("workflow node must be an object");
  }
  const obj = raw as Record<string, unknown>;
  const type = String(obj.type ?? "");
  const id = typeof obj.id === "string" && obj.id.trim() ? obj.id.trim() : undefined;
  if (id) {
    if (seenIds.has(id)) {
      throw new WorkflowSpecError(`duplicate workflow node id '${id}'`);
    }
    seenIds.add(id);
  }

  if (type === "agent") {
    if (!id) throw new WorkflowSpecError("agent node requires a non-empty 'id'");
    if (!obj.spec || typeof obj.spec !== "object" || Array.isArray(obj.spec)) {
      throw new WorkflowSpecError(`agent '${id}': 'spec' object is required`);
    }
    const rawSpec = obj.spec as Record<string, unknown>;
    const spec: AgentNodeSpec = {
      ...rawSpec,
      name: String(rawSpec.name ?? id),
      system_prompt: String(rawSpec.system_prompt ?? ""),
    };
    const node: AgentNode = {
      type: "agent",
      id,
      spec,
    };
    if (typeof obj.input === "string") node.input = obj.input;
    if (Array.isArray(obj.inputs_from)) node.inputs_from = obj.inputs_from.map(String);
    if (obj.output_schema != null) {
      if (typeof obj.output_schema !== "object" || Array.isArray(obj.output_schema)) {
        throw new WorkflowSpecError(`agent '${id}'.output_schema must be a plain object`);
      }
      const os = obj.output_schema as Record<string, unknown>;
      if (
        typeof os.name !== "string" ||
        !os.name.trim() ||
        !os.schema ||
        typeof os.schema !== "object" ||
        Array.isArray(os.schema)
      ) {
        throw new WorkflowSpecError(
          `agent '${id}'.output_schema requires 'name' (string) and 'schema' (object)`,
        );
      }
      node.output_schema = obj.output_schema as OutputSchemaSpec;
    }
    if (obj.when != null) node.when = validateWhen(obj.when, `agent '${id}'.when`);
    if (obj.fallback != null) node.fallback = validateNode(obj.fallback, seenIds);
    if (typeof obj.output_file === "string" && obj.output_file) node.output_file = obj.output_file;
    if (typeof obj.continue_on_error === "boolean") node.continue_on_error = obj.continue_on_error;
    if (obj.retry && typeof obj.retry === "object") node.retry = obj.retry as Record<string, unknown>;
    if (obj.continuation && typeof obj.continuation === "object") {
      node.continuation = obj.continuation as Record<string, unknown>;
    }
    return node;
  }

  if (type === "sequence") {
    if (!Array.isArray(obj.steps) || obj.steps.length === 0) {
      throw new WorkflowSpecError("sequence node requires non-empty 'steps'");
    }
    const node: SequenceNode = {
      type: "sequence",
      steps: obj.steps.map((s) => validateNode(s, seenIds)),
    };
    if (id) node.id = id;
    return node;
  }

  if (type === "parallel") {
    if (!Array.isArray(obj.branches) || obj.branches.length === 0) {
      throw new WorkflowSpecError("parallel node requires non-empty 'branches'");
    }
    const node: ParallelNode = {
      type: "parallel",
      branches: obj.branches.map((b) => validateNode(b, seenIds)),
    };
    if (id) node.id = id;
    if (typeof obj.max_concurrency === "number")
      node.max_concurrency = Math.max(1, Math.trunc(obj.max_concurrency));
    if (obj.concurrency_scope !== undefined) {
      if (obj.concurrency_scope !== "branch" && obj.concurrency_scope !== "leaf") {
        throw new WorkflowSpecError(
          `parallel '${id ?? "parallel"}': concurrency_scope must be 'branch' or 'leaf'`,
        );
      }
      node.concurrency_scope = obj.concurrency_scope;
    }
    return node;
  }

  if (type === "foreach") {
    const asVar = typeof obj.as === "string" ? obj.as.trim() : "";
    if (!asVar) throw new WorkflowSpecError("foreach node requires 'as'");
    if (!Array.isArray(obj.items) && typeof obj.items_from !== "string") {
      throw new WorkflowSpecError("foreach node requires 'items' or 'items_from'");
    }
    const node: ForeachNode = {
      type: "foreach",
      as: asVar,
      body: validateNode(obj.body, seenIds),
    };
    if (id) node.id = id;
    if (Array.isArray(obj.items)) node.items = [...obj.items];
    if (typeof obj.items_from === "string") node.items_from = obj.items_from;
    if (typeof obj.parallel === "boolean") node.parallel = obj.parallel;
    if (typeof obj.max_concurrency === "number")
      node.max_concurrency = Math.max(1, Math.trunc(obj.max_concurrency));
    return node;
  }

  if (type === "branch") {
    const on = typeof obj.on === "string" ? obj.on.trim() : "";
    if (!on) throw new WorkflowSpecError("branch node requires 'on'");
    if (!obj.cases || typeof obj.cases !== "object" || Array.isArray(obj.cases)) {
      throw new WorkflowSpecError("branch node requires 'cases' mapping");
    }
    const cases: Record<string, WorkflowNode> = Object.create(null);
    for (const [k, v] of Object.entries(obj.cases as Record<string, unknown>)) {
      cases[k] = validateNode(v, seenIds);
    }
    const node: BranchNode = { type: "branch", on, cases };
    if (id) node.id = id;
    if (obj.default != null) node.default = validateNode(obj.default, seenIds);
    return node;
  }

  if (type === "loop") {
    if (!id) throw new WorkflowSpecError("loop node requires a non-empty 'id'");
    const maxIter = obj.max_iterations === undefined ? 3 : Number(obj.max_iterations);
    if (!Number.isInteger(maxIter) || maxIter < 1 || maxIter > 10) {
      throw new WorkflowSpecError(`loop '${id}': max_iterations must be an integer in 1..10`);
    }
    const rawOnExhausted = obj.on_exhausted === undefined ? "fail" : obj.on_exhausted;
    if (rawOnExhausted !== "fail" && rawOnExhausted !== "continue") {
      throw new WorkflowSpecError(`loop '${id}': on_exhausted must be 'fail' or 'continue'`);
    }
    const onExhausted: "fail" | "continue" = rawOnExhausted;
    const node: LoopNode = {
      type: "loop",
      id,
      body: validateNode(obj.body, seenIds),
      until: validateWhen(obj.until, `loop '${id}'.until`),
      max_iterations: maxIter,
      on_exhausted: onExhausted,
    };
    if (Array.isArray(obj.continue_nodes)) node.continue_nodes = obj.continue_nodes.map(String);
    return node;
  }

  throw new WorkflowSpecError(`unknown workflow node type '${type}'`);
}

export function collectAgentIds(node: WorkflowNode): string[] {
  const out: string[] = [];
  const visit = (n: WorkflowNode): void => {
    if (n.type === "agent") {
      out.push(n.id);
      if (n.fallback) visit(n.fallback);
    } else if (n.type === "sequence") {
      for (const s of n.steps) visit(s);
    } else if (n.type === "parallel") {
      for (const b of n.branches) visit(b);
    } else if (n.type === "foreach" || n.type === "loop") {
      visit(n.body);
    } else if (n.type === "branch") {
      for (const c of Object.values(n.cases)) visit(c);
      if (n.default) visit(n.default);
    }
  };
  visit(node);
  return out;
}

function validateReachability(root: WorkflowNode): void {
  const allProducerIds = new Set<string>(collectAgentIds(root));
  const collectContainerProducers = (n: WorkflowNode): void => {
    if ((n.type === "foreach" || n.type === "loop") && n.id) {
      allProducerIds.add(n.id);
    }
    if (n.type === "agent") {
      if (n.fallback) collectContainerProducers(n.fallback);
    } else if (n.type === "sequence") {
      for (const s of n.steps) collectContainerProducers(s);
    } else if (n.type === "parallel") {
      for (const b of n.branches) collectContainerProducers(b);
    } else if (n.type === "foreach" || n.type === "loop") {
      collectContainerProducers(n.body);
    } else if (n.type === "branch") {
      for (const c of Object.values(n.cases)) collectContainerProducers(c);
      if (n.default) collectContainerProducers(n.default);
    }
  };
  collectContainerProducers(root);

  const foreachBodyIds = new Set<string>();
  const collectForeachBodies = (n: WorkflowNode, insideForeach: boolean): void => {
    if (n.type === "agent") {
      if (insideForeach) foreachBodyIds.add(n.id);
      if (n.fallback) collectForeachBodies(n.fallback, insideForeach);
    } else if (n.type === "sequence") {
      for (const s of n.steps) collectForeachBodies(s, insideForeach);
    } else if (n.type === "parallel") {
      for (const b of n.branches) collectForeachBodies(b, insideForeach);
    } else if (n.type === "foreach") {
      if (insideForeach && n.id) foreachBodyIds.add(n.id);
      collectForeachBodies(n.body, true);
    } else if (n.type === "loop") {
      if (insideForeach && n.id) foreachBodyIds.add(n.id);
      collectForeachBodies(n.body, insideForeach);
    } else if (n.type === "branch") {
      for (const c of Object.values(n.cases)) collectForeachBodies(c, insideForeach);
      if (n.default) collectForeachBodies(n.default, insideForeach);
    }
  };
  collectForeachBodies(root, false);

  const collectLocalIds = (n: WorkflowNode, out: Set<string>): void => {
    if (n.type === "agent") {
      out.add(n.id);
      if (n.fallback) collectLocalIds(n.fallback, out);
    } else if (n.type === "foreach") {
      if (n.id) out.add(n.id);
    } else if (n.type === "loop") {
      out.add(n.id);
      collectLocalIds(n.body, out);
    } else if (n.type === "sequence") {
      for (const s of n.steps) collectLocalIds(s, out);
    } else if (n.type === "parallel") {
      for (const b of n.branches) collectLocalIds(b, out);
    } else if (n.type === "branch") {
      for (const c of Object.values(n.cases)) collectLocalIds(c, out);
      if (n.default) collectLocalIds(n.default, out);
    }
  };

  const checkRef = (
    ref: string,
    available: ReadonlySet<string>,
    localForeachIds: ReadonlySet<string>,
    where: string,
  ): void => {
    const depId = ref.split(".")[0]?.trim() ?? "";
    if (!depId) return;
    if (!allProducerIds.has(depId)) {
      throw new WorkflowSpecError(`${where}: references unknown node '${depId}'`);
    }
    if (!available.has(depId)) {
      if (foreachBodyIds.has(depId) && !localForeachIds.has(depId)) {
        throw new WorkflowSpecError(
          `${where}: cannot reference foreach-body node '${depId}' from outside its foreach`,
        );
      }
      throw new WorkflowSpecError(
        `${where}: node '${depId}' is not reachable (forward, parallel-sibling, or cross-branch reference)`,
      );
    }
  };

  const pass = (
    node: WorkflowNode,
    available: ReadonlySet<string>,
    localForeachIds: ReadonlySet<string>,
  ): Set<string> => {
    const produced = new Set<string>();
    if (node.type === "agent") {
      for (const dep of node.inputs_from ?? []) {
        checkRef(dep, available, localForeachIds, `agent '${node.id}'.inputs_from`);
      }
      if (node.when) {
        checkRef(node.when.ref, available, localForeachIds, `agent '${node.id}'.when`);
      }
      if (node.fallback) {
        // Fallback executes only if primary fails; validate its reachability without exporting its private IDs.
        pass(node.fallback, available, localForeachIds);
      }
      produced.add(node.id);
      return produced;
    }
    if (node.type === "sequence") {
      const cur = new Set<string>(available);
      for (const step of node.steps) {
        const sp = pass(step, cur, localForeachIds);
        for (const p of sp) {
          cur.add(p);
          produced.add(p);
        }
      }
      return produced;
    }
    if (node.type === "parallel") {
      // Parallel branches see ONLY what was available before the parallel block (never siblings!).
      for (const b of node.branches) {
        const bp = pass(b, available, localForeachIds);
        for (const p of bp) produced.add(p);
      }
      return produced;
    }
    if (node.type === "branch") {
      checkRef(node.on, available, localForeachIds, `branch '${node.id ?? "branch"}'.on`);
      for (const c of Object.values(node.cases)) {
        for (const p of pass(c, available, localForeachIds)) produced.add(p);
      }
      if (node.default) {
        for (const p of pass(node.default, available, localForeachIds)) produced.add(p);
      }
      return produced;
    }
    if (node.type === "foreach") {
      if (node.items_from) {
        checkRef(node.items_from, available, localForeachIds, `foreach '${node.id ?? "foreach"}'.items_from`);
      }
      // Body runs inside foreach scope; body IDs are NOT exported outside foreach,
      // while the foreach's own aggregate id IS exported to downstream nodes.
      const bodyLocal = new Set<string>(localForeachIds);
      collectLocalIds(node.body, bodyLocal);
      pass(node.body, available, bodyLocal);
      if (node.id) produced.add(node.id);
      return produced;
    }
    if (node.type === "loop") {
      const bodyProduced = pass(node.body, available, localForeachIds);
      const afterBody = new Set<string>([...available, ...bodyProduced]);
      checkRef(node.until.ref, afterBody, localForeachIds, `loop '${node.id}'.until`);
      for (const p of bodyProduced) produced.add(p);
      produced.add(node.id);
      return produced;
    }
    return produced;
  };

  pass(root, new Set<string>(), new Set<string>());
}

export class WorkflowSpec {
  readonly name: string;
  readonly input: string;
  readonly budget: Record<string, unknown> | null;
  readonly timeoutS: number | null;
  readonly metadata: Record<string, unknown> | null;
  readonly root: WorkflowNode;

  constructor(init: WorkflowSpecDict) {
    this.name = init.name;
    this.input = init.input ?? "";
    this.budget = init.budget ?? null;
    this.timeoutS = init.timeout_s ?? null;
    this.metadata = init.metadata ?? null;
    this.root = init.root;
  }

  static fromJson(raw: WorkflowSpec | Record<string, unknown>): WorkflowSpec {
    if (raw instanceof WorkflowSpec) return raw;
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
      throw new WorkflowSpecError("workflow spec must be a JSON object");
    }
    const obj = raw as Record<string, unknown>;
    const name = typeof obj.name === "string" && obj.name.trim() ? obj.name.trim() : "";
    if (!name) throw new WorkflowSpecError("workflow spec requires a non-empty 'name'");
    const seenIds = new Set<string>();
    const root = validateNode(obj.root, seenIds);
    validateReachability(root);
    return new WorkflowSpec({
      name,
      input: typeof obj.input === "string" ? obj.input : "",
      budget: obj.budget && typeof obj.budget === "object" ? (obj.budget as Record<string, unknown>) : null,
      timeout_s: typeof obj.timeout_s === "number" ? obj.timeout_s : null,
      metadata:
        obj.metadata && typeof obj.metadata === "object" && !Array.isArray(obj.metadata)
          ? (obj.metadata as Record<string, unknown>)
          : undefined,
      root,
    });
  }

  static fromYaml(yamlText: string, options?: CompileWorkflowYamlOptions): WorkflowSpec {
    const dict = compileWorkflowYaml(yamlText, options);
    return WorkflowSpec.fromJson(dict as unknown as Record<string, unknown>);
  }

  toDict(): WorkflowSpecDict {
    const out: WorkflowSpecDict = { name: this.name, root: this.root };
    if (this.input) out.input = this.input;
    if (this.budget !== null) out.budget = this.budget;
    if (this.timeoutS !== null) out.timeout_s = this.timeoutS;
    if (this.metadata !== null) out.metadata = this.metadata;
    return out;
  }

  collectAgentIds(): string[] {
    return collectAgentIds(this.root);
  }
}
