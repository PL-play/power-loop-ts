import { RuntimeRequestError } from "./errors.js";

export const PROTOCOL_VERSION = 43 as const;
export const RESERVED_INPUT_PREFIXES = ["res_", "wfc_", "sys_"] as const;

export type Priority = "normal" | "urgent";
export type SessionKind = "agent" | "workflow_driver" | "background";
export type ExecutionState = "idle" | "queued" | "running";
export type InputState = "pending" | "delivered" | "void" | "waiting_continuation";
export type TerminalStatus = "completed" | "failed" | "cancelled" | "interrupted";
export type ResultKind =
  "agent_result" | "workflow_result" | "workflow_node_result" | "background_result" | "managed_effect_result";
export type CancelPropagation = "linked" | "independent";
export type Lifecycle = "open" | "suspended" | "closing" | "closed";

export const VALID_INPUT_KINDS = new Set([
  "user",
  "system_notice",
  "agent_result",
  "workflow_result",
  "workflow_node_result",
  "background_result",
  "managed_effect_result",
  "workflow_continue",
]);

export const PUBLIC_INPUT_KINDS = new Set(["user", "system_notice"]);

export const VALID_RESULT_KINDS = new Set<ResultKind>([
  "agent_result",
  "workflow_result",
  "workflow_node_result",
  "background_result",
  "managed_effect_result",
]);

// Python `str.isprintable()` rejects Unicode categories Cc, Cf, Cs, Cn, Zl, Zp,
// and any Zs other than ASCII space U+0020 (Co private-use IS printable).
const NON_PRINTABLE_RE = /[\p{Cc}\p{Cf}\p{Cs}\p{Cn}\p{Zl}\p{Zp}]|(?![ ])\p{Zs}/u;

export function isPrintable(value: string): boolean {
  return !NON_PRINTABLE_RE.test(value);
}

export function identifier(value: unknown, limit = 64): string {
  if (typeof value !== "string") {
    throw new RuntimeRequestError("invalid_options", "invalid identifier");
  }
  const codePointLen = [...value].length;
  if (codePointLen === 0 || codePointLen > limit || value !== value.trim() || !isPrintable(value)) {
    throw new RuntimeRequestError("invalid_options", "invalid identifier");
  }
  return value;
}

export function validatePublicMessageId(messageId: unknown): string {
  const id = identifier(messageId, 64);
  for (const prefix of RESERVED_INPUT_PREFIXES) {
    if (id.startsWith(prefix)) {
      throw new RuntimeRequestError("invalid_options", "reserved message_id prefix");
    }
  }
  return id;
}

export interface TargetRef {
  readonly store_id: string;
  readonly session_id: string;
}

export function createTargetRef(storeId: unknown, sessionId: unknown): TargetRef {
  return Object.freeze({
    store_id: identifier(storeId, 255),
    session_id: identifier(sessionId, 255),
  });
}

export interface InputRef {
  readonly store_id: string;
  readonly session_id: string;
  readonly message_id: string;
}

export function createInputRef(storeId: unknown, sessionId: unknown, messageId: unknown): InputRef {
  return Object.freeze({
    store_id: identifier(storeId, 255),
    session_id: identifier(sessionId, 255),
    message_id: identifier(messageId, 64),
  });
}

export interface MessageRef {
  readonly store_id: string;
  readonly session_id: string;
  readonly id: number | null;
  readonly seq: number;
  readonly role: string;
  readonly tool_call_id: string | null;
  readonly send_index: number | null;
  readonly round_index: number | null;
}

export interface TrustedActor {
  readonly tenant_id: string;
  readonly principal_id: string;
  readonly session_id: string | null;
  readonly call_ref?: MessageRef | null;
  readonly tool_call_id?: string | null;
}

export function createTrustedActor(
  tenantId: unknown,
  principalId: unknown,
  sessionId: unknown = null,
  extras?: { call_ref?: MessageRef | null; tool_call_id?: string | null },
): TrustedActor {
  const sid = sessionId === null || sessionId === undefined ? null : identifier(sessionId, 255);
  return Object.freeze({
    tenant_id: identifier(tenantId, 255),
    principal_id: identifier(principalId, 255),
    session_id: sid,
    ...(extras?.call_ref !== undefined ? { call_ref: extras.call_ref } : {}),
    ...(extras?.tool_call_id !== undefined ? { tool_call_id: extras.tool_call_id } : {}),
  });
}
