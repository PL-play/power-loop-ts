import {
  closeSync,
  existsSync,
  mkdirSync,
  openSync,
  readFileSync,
  renameSync,
  statSync,
  writeSync,
} from "node:fs";
import { dirname } from "node:path";
import type { AgentEvent, AgentEventBus, AgentEventTypeName } from "../core/events.js";
import { DEFAULT_VALUE_PATTERNS, resolveRedact, sanitize } from "./redact.js";

export interface JsonlSinkOptions {
  maxBytes?: number;
  backupCount?: number;
}

export class JsonlSink {
  readonly path: string;
  readonly maxBytes: number;
  readonly backupCount: number;
  private fd: number | null;
  private currentSize: number;
  private unsubscribeFn: (() => void) | null = null;

  constructor(filePath: string, options: JsonlSinkOptions = {}) {
    this.path = filePath;
    this.maxBytes = Math.trunc(options.maxBytes ?? 10 * 1024 * 1024);
    this.backupCount = Math.trunc(options.backupCount ?? 5);
    mkdirSync(dirname(this.path), { recursive: true });
    this.fd = openSync(this.path, "a");
    this.currentSize = existsSync(this.path) ? statSync(this.path).size : 0;
  }

  /** @internal */
  setUnsubscribe(fn: () => void): void {
    this.unsubscribeFn = fn;
  }

  private backupPath(i: number): string {
    return `${this.path}.${i}`;
  }

  private rotate(): void {
    if (this.fd !== null) {
      closeSync(this.fd);
      this.fd = null;
    }
    if (this.backupCount > 0) {
      for (let i = this.backupCount - 1; i >= 1; i--) {
        const src = this.backupPath(i);
        if (existsSync(src)) {
          renameSync(src, this.backupPath(i + 1));
        }
      }
      if (existsSync(this.path)) {
        renameSync(this.path, this.backupPath(1));
      }
    }
    this.fd = openSync(this.path, "w");
    this.currentSize = 0;
  }

  writeLine(line: string): void {
    if (this.fd === null) return;
    const payload = `${line}\n`;
    const payloadBytes = Buffer.byteLength(payload, "utf8");
    // Only rotate when backups are kept — backupCount <= 0 disables rotation without truncating history.
    if (
      this.maxBytes > 0 &&
      this.backupCount > 0 &&
      this.currentSize > 0 &&
      this.currentSize + payloadBytes > this.maxBytes
    ) {
      this.rotate();
    }
    if (this.fd === null) return;
    writeSync(this.fd, payload, null, "utf8");
    this.currentSize += payloadBytes;
  }

  close(): void {
    const unsub = this.unsubscribeFn;
    this.unsubscribeFn = null;
    if (unsub) unsub();
    if (this.fd !== null) {
      closeSync(this.fd);
      this.fd = null;
    }
  }
}

export function attachJsonlSink(
  bus: AgentEventBus,
  filePath: string,
  options: {
    events?: Iterable<AgentEventTypeName> | null;
    maxBytes?: number;
    backupCount?: number;
    maxFieldLen?: number;
    redactKeys?: Iterable<string> | null;
    redactValueSecrets?: boolean;
  } = {},
): JsonlSink {
  const sink = new JsonlSink(filePath, {
    maxBytes: options.maxBytes,
    backupCount: options.backupCount,
  });
  const wanted = options.events ? new Set(options.events) : null;
  const maxFieldLen = options.maxFieldLen ?? 2000;
  const redactLower = resolveRedact(options.redactKeys);
  const valuePatterns = options.redactValueSecrets ? DEFAULT_VALUE_PATTERNS : null;

  const unsub = bus.subscribe((event) => {
    if (wanted && !wanted.has(event.type)) return;
    try {
      const record: Record<string, unknown> = {
        type: event.type,
        sessionId: event.sessionId,
        roundIndex: event.roundIndex,
        timestampMs: event.timestampMs,
        ...(event.source ? { source: event.source } : {}),
        data: sanitize(event.data ?? {}, maxFieldLen, redactLower, { valuePatterns }),
      };
      sink.writeLine(JSON.stringify(record));
    } catch {
      // Observability I/O or serialization failures must never break the agent loop.
    }
  });
  sink.setUnsubscribe(unsub);
  return sink;
}

export function* replay(filePath: string): Generator<AgentEvent, void, void> {
  const backups: string[] = [];
  let i = 1;
  while (true) {
    const bp = `${filePath}.${i}`;
    if (!existsSync(bp)) break;
    backups.push(bp);
    i += 1;
  }
  backups.reverse();
  if (existsSync(filePath)) backups.push(filePath);

  for (const f of backups) {
    const content = readFileSync(f, "utf8");
    for (const rawLine of content.split(/\r?\n/)) {
      const line = rawLine.trim();
      if (!line) continue;
      try {
        const parsed = JSON.parse(line) as Record<string, unknown>;
        if (typeof parsed.type !== "string") continue;
        yield {
          type: parsed.type as AgentEventTypeName,
          sessionId: typeof parsed.sessionId === "string" ? parsed.sessionId : null,
          roundIndex: typeof parsed.roundIndex === "number" ? parsed.roundIndex : null,
          timestampMs: typeof parsed.timestampMs === "number" ? parsed.timestampMs : 0,
          source: typeof parsed.source === "string" ? parsed.source : undefined,
          data:
            parsed.data && typeof parsed.data === "object" && !Array.isArray(parsed.data)
              ? (parsed.data as Record<string, unknown>)
              : {},
        };
      } catch {
        // skip unparseable lines
      }
    }
  }
}
