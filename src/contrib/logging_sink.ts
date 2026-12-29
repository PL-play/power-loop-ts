import type { AgentEvent, AgentEventBus, AgentEventTypeName } from "../core/events.js";
import { DEFAULT_VALUE_PATTERNS, resolveRedact, sanitize } from "./redact.js";

export type LogLevel = "debug" | "info" | "warn" | "error";

export interface StructuredLogger {
  debug?(line: string): void;
  info?(line: string): void;
  warn?(line: string): void;
  error?(line: string): void;
  log?(line: string): void;
}

export function attachLoggingSink(
  bus: AgentEventBus,
  options: {
    logger?: StructuredLogger;
    level?: LogLevel;
    events?: Iterable<AgentEventTypeName> | null;
    maxFieldLen?: number;
    redactKeys?: Iterable<string> | null;
    redactValueSecrets?: boolean;
  } = {},
): () => void {
  const logger: StructuredLogger = options.logger ?? console;
  const level: LogLevel = options.level ?? "info";
  const wanted = options.events ? new Set(options.events) : null;
  const maxFieldLen = options.maxFieldLen ?? 500;
  const redactLower = resolveRedact(options.redactKeys);
  const valuePatterns = options.redactValueSecrets ? DEFAULT_VALUE_PATTERNS : null;

  let seq = 0;

  return bus.subscribe((event: AgentEvent) => {
    if (wanted && !wanted.has(event.type)) return;
    seq += 1;
    const record: Record<string, unknown> = {
      event: event.type,
      seq,
      ts: event.timestampMs,
      session_id: event.sessionId,
    };
    if (event.roundIndex !== null) record.round_index = event.roundIndex;
    if (event.source) record.source = event.source;
    record.payload = sanitize(event.data ?? {}, maxFieldLen, redactLower, { valuePatterns });
    const line = JSON.stringify(record);
    const fn = logger[level] ?? logger.log ?? console.info;
    fn.call(logger, line);
  });
}
