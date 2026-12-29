import { LLMRetryExhausted } from "../llm/types.js";

export type RequestRepairKind = "context" | "format";

const CONTEXT_MARKERS = [
  "context_length",
  "context window",
  "context length",
  "too many tokens",
  "maximum context",
  "prompt is too long",
  "token limit",
  "request_too_large",
  "上下文超长",
  "上下文长度",
] as const;

const FORMAT_MARKERS = [
  "messages",
  "tool_call",
  "tool_use",
  "tool result",
  "tool_result",
  "reasoning_content",
  "message role",
  "roles must",
  "invalid json",
  "unexpected role",
] as const;

function statusOf(err: unknown): number | null {
  if (!err || typeof err !== "object") return null;
  const e = err as Record<string, unknown>;
  if (typeof e.statusCode === "number" && Number.isInteger(e.statusCode)) return e.statusCode;
  if (typeof e.status === "number" && Number.isInteger(e.status)) return e.status;
  if (e.response && typeof e.response === "object") {
    const r = e.response as Record<string, unknown>;
    if (typeof r.status === "number" && Number.isInteger(r.status)) return r.status;
    if (typeof r.statusCode === "number" && Number.isInteger(r.statusCode)) return r.statusCode;
  }
  return null;
}

function detailOf(err: unknown): string {
  if (err == null) return "";
  const parts: string[] = [err instanceof Error ? err.message : String(err)];
  if (typeof err === "object") {
    const e = err as Record<string, unknown>;
    if (typeof e.code === "string") parts.push(e.code);
    if (typeof e.body === "string") parts.push(e.body);
    else if (e.body != null) {
      try {
        parts.push(JSON.stringify(e.body));
      } catch {
        // ignore
      }
    }
  }
  return parts.join(" ");
}

/**
 * Classify HTTP 400/413/422 provider rejections by status + detail string (Spec 04 §1.4.3).
 */
export function classifyRepairKind(
  statusCode: number | null | undefined,
  detail: string,
): RequestRepairKind | null {
  if (statusCode !== 400 && statusCode !== 413 && statusCode !== 422) {
    return null;
  }
  const low = (detail || "").toLowerCase();
  if (statusCode === 413 || CONTEXT_MARKERS.some((w) => low.includes(w))) {
    return "context";
  }
  if ((statusCode === 400 || statusCode === 422) && FORMAT_MARKERS.some((w) => low.includes(w))) {
    return "format";
  }
  return null;
}

/**
 * Classify an LLM exception (unwrapping `LLMNonRetryable` / `LLMRetryExhausted`) into
 * `"context"`, `"format"`, or `null` (not repairable).
 */
export function requestRepairKind(err: unknown): RequestRepairKind | null {
  let target: unknown = err;
  let outerStatus = statusOf(err);
  if (err instanceof LLMRetryExhausted && err.lastError !== undefined) {
    target = err.lastError;
    outerStatus = statusOf(target) ?? outerStatus;
  }
  const status = statusOf(target) ?? outerStatus;
  const detail = `${detailOf(err)} ${detailOf(target)}`;
  return classifyRepairKind(status, detail);
}
