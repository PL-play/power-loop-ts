import { createHash } from "node:crypto";
import type { RuntimeDescriptor } from "./descriptors.js";
import { RuntimeRequestError } from "./errors.js";
import {
  type InputRef,
  PROTOCOL_VERSION,
  type Priority,
  type ResultKind,
  type TargetRef,
  VALID_RESULT_KINDS,
} from "./identifiers.js";
import { compareCodePoints, pythonDefaultSortedJson, sha256Canonical } from "./json.js";

export function descriptorHash(descriptor: RuntimeDescriptor): string {
  return sha256Canonical(descriptor);
}

export function rootCreationIdentityHash(params: {
  storeId: string;
  parentSessionId: string | null;
  creationCallRef: unknown;
  creationToolCallId: string | null;
  descriptor: RuntimeDescriptor;
  startInputMessageId: string | null;
}): string {
  return sha256Canonical([
    params.storeId,
    params.parentSessionId,
    params.creationCallRef ?? null,
    params.creationToolCallId,
    params.descriptor,
    params.startInputMessageId,
  ]);
}

export function childSessionId(
  storeId: string,
  parentSessionId: string,
  callRef: unknown,
  toolCallId: string,
): string {
  return `ses_${sha256Canonical(["child", storeId, parentSessionId, callRef, toolCallId]).slice(0, 56)}`;
}

export function childStartMessageId(storeId: string, sessionId: string): string {
  return `inp_${sha256Canonical(["child_start", storeId, sessionId]).slice(0, 56)}`;
}

export function childCreationIdentityHash(params: {
  storeId: string;
  parentSessionId: string;
  callRef: unknown;
  toolCallId: string;
  descriptor: RuntimeDescriptor;
  startInput: InputRef;
}): string {
  return sha256Canonical([
    params.storeId,
    params.parentSessionId,
    params.callRef,
    params.toolCallId,
    params.descriptor,
    params.startInput,
  ]);
}

export function workflowDriverSessionId(
  storeId: string,
  callerSessionId: string,
  messageId: string,
  callRef: unknown,
  toolCallId: string | null,
): string {
  return `ses_${sha256Canonical([
    "workflow_driver",
    storeId,
    callerSessionId,
    messageId,
    callRef ?? null,
    toolCallId ?? null,
  ]).slice(0, 56)}`;
}

export function workflowStartMessageId(storeId: string, driverSessionId: string): string {
  return `inp_${sha256Canonical(["workflow_start", storeId, driverSessionId]).slice(0, 56)}`;
}

export function workflowNodeSendMessageId(callRef: unknown, toolCallId: string): string {
  return `inp_${sha256Canonical(["workflow_node_send", callRef, toolCallId]).slice(0, 56)}`;
}

export function requestHash(
  target: TargetRef,
  body: unknown,
  priority: Priority,
  maxRounds: number | null = null,
): string {
  if (maxRounds === null || maxRounds === undefined) {
    return sha256Canonical([PROTOCOL_VERSION, target.store_id, target.session_id, body, priority]);
  }
  return sha256Canonical([
    PROTOCOL_VERSION,
    target.store_id,
    target.session_id,
    body,
    priority,
    { max_rounds: maxRounds },
  ]);
}

export function resultMessageId(
  childTarget: TargetRef,
  startInput: InputRef,
  sendIndex: number | null,
  resultKind: ResultKind,
): string {
  if (childTarget.store_id !== startInput.store_id || childTarget.session_id !== startInput.session_id) {
    throw new RuntimeRequestError("invalid_options", "result target/start mismatch");
  }
  if (!VALID_RESULT_KINDS.has(resultKind)) {
    throw new RuntimeRequestError("invalid_options", "result_kind");
  }
  const executionKey = sendIndex !== null ? `send:${sendIndex}` : `input:${startInput.message_id}`;
  return `res_${sha256Canonical([
    childTarget.store_id,
    childTarget.session_id,
    executionKey,
    resultKind,
  ]).slice(0, 56)}`;
}

export function normalizeSendIndex(sendIndex: unknown): number | null {
  if (typeof sendIndex !== "number" || !Number.isInteger(sendIndex) || sendIndex < 1) {
    return null;
  }
  return sendIndex;
}

export function computeSubId(
  subscriberSid: string,
  relMin: number,
  relMax: number | null,
  definitions: readonly string[],
  names: readonly string[],
  events: readonly string[],
  tools: readonly string[],
): string {
  const norm = (xs: readonly string[]): string[] => [...new Set(xs)].sort(compareCodePoints);
  return `sub_${sha256Canonical([
    "sub.v2",
    subscriberSid,
    Math.trunc(relMin),
    relMax === null ? null : Math.trunc(relMax),
    norm(definitions),
    norm(names),
    norm(events),
    norm(tools),
  ]).slice(0, 16)}`;
}

const TOOL_EVENTS = new Set(["tool_completed", "tool_failed"]);

export function subtreeEventMessageId(params: {
  storeId: string;
  subscriberSid: string;
  sourceSid: string;
  eventType: string;
  sendIndex?: unknown;
  toolCallId?: string | null;
}): string {
  const normSi = normalizeSendIndex(params.sendIndex);
  const parts: unknown[] = TOOL_EVENTS.has(params.eventType)
    ? [
        "sub_evt.v1",
        params.storeId,
        params.subscriberSid,
        params.sourceSid,
        normSi,
        params.toolCallId ?? "",
        params.eventType,
      ]
    : [
        "sub_evt.v1",
        params.storeId,
        params.subscriberSid,
        params.sourceSid,
        params.eventType === "spawned" ? null : normSi,
        params.eventType,
      ];
  return `sub_evt:${sha256Canonical(parts).slice(0, 48)}`;
}

export function workflowJournalNodeKey(
  driver: TargetRef,
  runId: string,
  nodePath: readonly unknown[],
  iterationPath: readonly unknown[],
  attempt: number,
  continuation: number,
): string {
  const identity = sha256Canonical([
    "workflow_journal_node",
    driver.store_id,
    driver.session_id,
    runId,
    nodePath,
    iterationPath,
    attempt,
    continuation,
  ]);
  return `workflow:node:${identity}`;
}

export function foldDedupHash(key: unknown): string {
  const raw = typeof key === "string" ? key : pythonDefaultSortedJson(key);
  return createHash("sha256").update(raw, "utf8").digest("hex").slice(0, 12);
}
