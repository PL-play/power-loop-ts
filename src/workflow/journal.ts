import { CapacityError, SessionLeaseLost } from "../canonical/errors.js";
import { workflowJournalNodeKey } from "../canonical/hashes.js";
import type { TargetRef } from "../canonical/identifiers.js";
import { asInt, lockSessionRow, type SqlExecutor } from "../store/db.js";
import type { SessionStore } from "../store/session_store.js";

export const WORKFLOW_RUN_PREFIX = "workflow:run:";
export const WORKFLOW_NODE_PREFIX = "workflow:node:";
export const WORKFLOW_ROUTE_KEY = "\x00workflow_route";
export const WORKFLOW_NODE_LIMIT = 10_000;

export interface WorkflowNodeJournalRecord {
  path: string;
  iteration_path?: unknown[];
  session_id: string;
  status: string;
  final_text: string;
  structured_output: unknown;
  attempt: number;
  continuation: number;
  error?: string | null;
  updated_at_ms: number;
}

export interface WorkflowRunJournalRecord {
  version: 1;
  run_id: string;
  driver_target: TargetRef;
  start_input_ref: { store_id: string; session_id: string; message_id: string };
  caller_target: TargetRef;
  definition_ref: { store_id: string; session_id: string; message_id: string };
  created_at_ms: number;
  attempt_started_at_ms: number;
  status: string;
  cancel_by: string | null;
  result: Record<string, unknown> | null;
  result_seq: number | null;
  aggregate_delivered: boolean;
  continuation: Record<string, unknown>;
  execution_revision: number;
  usage?: Record<string, number>;
  note?: string;
}

export function workflowRunKey(runId: string): string {
  return `${WORKFLOW_RUN_PREFIX}${runId}`;
}

export function workflowNodeKey(
  driver: TargetRef,
  runId: string,
  nodePath: readonly unknown[],
  iterationPath: readonly unknown[],
  attempt: number,
  continuation: number,
): string {
  return workflowJournalNodeKey(driver, runId, nodePath, iterationPath, attempt, continuation);
}

export async function putJournalEntry(
  store: SessionStore,
  driverSid: string,
  key: string,
  value: unknown,
  writer: SqlExecutor = store.db,
): Promise<void> {
  await store.putRuntimeState(driverSid, key, value, writer);
}

/**
 * Owner-epoch-fenced journal write: verifies the driver session is still running under
 * `ownerEpoch` inside a single DB transaction before updating `session_runtime_state`.
 */
export async function putFencedJournalEntry(
  store: SessionStore,
  driverSid: string,
  ownerEpoch: number,
  key: string,
  value: unknown,
): Promise<void> {
  await store.db.transaction(async (tx) => {
    const srow = await lockSessionRow(tx, store.t.sessions, driverSid);
    if (!srow || String(srow.execution_state) !== "running" || asInt(srow.owner_epoch) !== ownerEpoch) {
      throw new SessionLeaseLost(driverSid);
    }
    await store.putRuntimeState(driverSid, key, value, tx);
  });
}

export async function getJournalEntry<T = Record<string, unknown>>(
  store: SessionStore,
  driverSid: string,
  key: string,
  reader: SqlExecutor = store.db,
): Promise<T | null> {
  return store.getRuntimeState<T>(driverSid, key, reader);
}

export async function listWorkflowNodeEntries(
  store: SessionStore,
  driverSid: string,
  options: { limit?: number } = {},
  reader: SqlExecutor = store.db,
): Promise<WorkflowNodeJournalRecord[]> {
  const limit = options.limit ?? WORKFLOW_NODE_LIMIT;
  const rows = await reader.fetchall(
    `SELECT state_key,value_json FROM ${store.t.session_runtime_state} ` +
      `WHERE session_id=? AND state_key LIKE '${WORKFLOW_NODE_PREFIX}%' ORDER BY state_key ASC LIMIT ?`,
    [driverSid, limit + 1],
  );
  if (rows.length > limit) {
    throw new CapacityError();
  }
  return rows.map((r) => JSON.parse(String(r.value_json)) as WorkflowNodeJournalRecord);
}

export async function readWorkflowJournal(
  store: SessionStore,
  parentSid: string,
  runId: string,
): Promise<(WorkflowRunJournalRecord & { nodes: WorkflowNodeJournalRecord[] }) | null> {
  const row = await store.db.fetchone(
    `SELECT session_id FROM ${store.t.sessions} ` +
      "WHERE parent_session_id=? AND session_kind='workflow_driver' AND start_input_message_id=?",
    [parentSid, runId],
  );
  if (!row) return null;
  const driverSid = String(row.session_id);
  const runDoc = await getJournalEntry<WorkflowRunJournalRecord>(store, driverSid, workflowRunKey(runId));
  if (!runDoc) return null;
  const nodes = await listWorkflowNodeEntries(store, driverSid);
  return { ...runDoc, nodes };
}
