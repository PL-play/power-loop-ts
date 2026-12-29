import * as posixPath from "node:path";
import { PowerLoopError } from "../canonical/errors.js";
import type { WorkflowNode, WorkflowSpec } from "./spec.js";

const TEMPLATE_RE = /\{\{\s*([a-zA-Z_][\w-]*\.[a-zA-Z_]\w*)\s*\}\}/g;
const FILE_RE = /@@FILEREF:([^[\]@]+)(\[[^\]]*\])?@@/g;

export class WorkflowRunError extends PowerLoopError {
  readonly code = "workflow.run_error";

  constructor(message: string) {
    super(message);
    this.name = "WorkflowRunError";
  }
}

export interface ContinuationPlan {
  readonly target: string;
  readonly targetPath: readonly number[];
  readonly affectedPaths: readonly (readonly number[])[];
  readonly invalidated: readonly string[];
  readonly reasons: Readonly<Record<string, readonly string[]>>;
}

function nodeChildren(node: WorkflowNode): WorkflowNode[] {
  if (node.type === "sequence") return [...node.steps];
  if (node.type === "parallel") return [...node.branches];
  if (node.type === "loop" || node.type === "foreach") return [node.body];
  if (node.type === "branch") {
    const out = Object.values(node.cases);
    if (node.default) out.push(node.default);
    return out;
  }
  if (node.type === "agent" && node.fallback) return [node.fallback];
  return [];
}

function pathKey(path: readonly number[]): string {
  return path.join(".");
}

function within(path: readonly number[], ancestor: readonly number[]): boolean {
  if (path.length < ancestor.length) return false;
  for (let i = 0; i < ancestor.length; i++) {
    if (path[i] !== ancestor[i]) return false;
  }
  return true;
}

/**
 * Pure monotone dependency-closure planner for post-completion `resume_run`
 * (exact parity with `power_loop/workflow/continuation.py:plan_continuation`).
 */
export function planContinuation(spec: WorkflowSpec, nodeId: string): ContinuationPlan {
  const nodes = new Map<string, { path: number[]; node: WorkflowNode }>();
  const byId = new Map<string, number[]>();

  const walk = (node: WorkflowNode, path: number[]): void => {
    nodes.set(pathKey(path), { path, node });
    if (node.id) {
      if (byId.has(node.id)) {
        throw new WorkflowRunError(`ambiguous continuation node id ${node.id}`);
      }
      byId.set(node.id, path);
    }
    const kids = nodeChildren(node);
    for (let i = 0; i < kids.length; i++) {
      walk(kids[i]!, [...path, i]);
    }
  };
  walk(spec.root, []);

  const targetPath = byId.get(nodeId);
  if (!targetPath) {
    throw new WorkflowRunError(`unknown continuation agent ${nodeId}`);
  }
  const targetEntry = nodes.get(pathKey(targetPath));
  if (targetEntry?.node.type !== "agent") {
    throw new WorkflowRunError(`unknown continuation agent ${nodeId}`);
  }

  for (let len = 0; len < targetPath.length; len++) {
    const anc = nodes.get(pathKey(targetPath.slice(0, len)))?.node;
    if (anc?.type === "foreach") {
      throw new WorkflowRunError("foreach continuation needs an iteration-specific target");
    }
    if (anc?.type === "agent") {
      throw new WorkflowRunError("fallback continuation needs its owning agent target");
    }
  }

  const edges = new Map<string, { dest: number[]; deep: boolean; reason: string }[]>();
  const addEdge = (from: readonly number[], dest: number[], deep: boolean, reason: string): void => {
    const k = pathKey(from);
    const list = edges.get(k) ?? [];
    list.push({ dest, deep, reason });
    edges.set(k, list);
  };

  const files = new Map<string, number[][]>();
  for (const { path, node } of nodes.values()) {
    if (node.type === "agent" && node.output_file) {
      const norm = posixPath.posix.normalize(node.output_file);
      const list = files.get(norm) ?? [];
      list.push(path);
      files.set(norm, list);
    }
    const kids = nodeChildren(node);
    for (let i = 0; i < kids.length; i++) {
      const childPath = [...path, i];
      addEdge(childPath, path, node.type === "foreach", "aggregate");
      if (node.type === "sequence" && i + 1 < node.steps.length) {
        addEdge(childPath, [...path, i + 1], true, "sequence");
      } else if (node.type === "agent") {
        addEdge(path, childPath, true, "fallback");
      }
    }
  }

  const addRefEdge = (ref: string, consumer: number[], reason: string, deep = true): void => {
    const prodId = ref.split(".", 1)[0] ?? "";
    const prodPath = byId.get(prodId);
    if (prodPath) addEdge(prodPath, consumer, deep, reason);
  };

  for (const { path, node } of nodes.values()) {
    if (node.type === "agent") {
      for (const ref of node.inputs_from ?? []) {
        const prodPath = byId.get(ref);
        if (prodPath) addEdge(prodPath, path, true, "inputs_from");
      }
      if (node.when?.ref) {
        addRefEdge(node.when.ref, path, "when");
      }
      for (const text of [node.input ?? "", node.spec.system_prompt ?? ""]) {
        for (const m of text.matchAll(TEMPLATE_RE)) {
          if (m[1]) addRefEdge(m[1], path, "template");
        }
      }
      for (const m of (node.input ?? "").matchAll(FILE_RE)) {
        if (m[1]) {
          const norm = posixPath.posix.normalize(m[1]);
          for (const prodPath of files.get(norm) ?? []) {
            addEdge(prodPath, path, true, "file");
          }
        }
      }
    } else if (node.type === "branch") {
      addRefEdge(node.on, path, "branch");
    } else if (node.type === "foreach" && node.items_from) {
      addRefEdge(node.items_from, path, "items_from");
    } else if (node.type === "loop") {
      const ref = node.until.ref;
      const prodPath = byId.get(ref.split(".", 1)[0] ?? "");
      addRefEdge(ref, path, "until", !prodPath || !within(prodPath, path));
    }
  }

  const affected = new Set<string>();
  const expanded = new Set<string>();
  const reasonsMap = new Map<string, Set<string>>();
  const queue: { path: number[]; deep: boolean; reason: string }[] = [
    { path: targetPath, deep: false, reason: "target" },
  ];

  while (queue.length > 0) {
    const { path, deep, reason } = queue.shift()!;
    const k = pathKey(path);
    const rset = reasonsMap.get(k) ?? new Set<string>();
    rset.add(reason);
    reasonsMap.set(k, rset);

    if (deep && !expanded.has(k)) {
      expanded.add(k);
      const kids = nodeChildren(nodes.get(k)!.node);
      for (let i = 0; i < kids.length; i++) {
        queue.push({ path: [...path, i], deep: true, reason });
      }
    }
    if (affected.has(k)) continue;
    affected.add(k);
    for (const edge of edges.get(k) ?? []) {
      queue.push({ path: edge.dest, deep: edge.deep, reason: edge.reason });
    }
  }

  const invalidated: string[] = [];
  const affectedPaths: number[][] = [];
  const reasons: Record<string, string[]> = {};

  for (const k of affected) {
    const entry = nodes.get(k)!;
    affectedPaths.push(entry.path);
    if (entry.node.id) {
      invalidated.push(entry.node.id);
      reasons[entry.node.id] = [...(reasonsMap.get(k) ?? [])].sort();
    }
  }
  invalidated.sort();

  return {
    target: nodeId,
    targetPath,
    affectedPaths,
    invalidated,
    reasons,
  };
}
