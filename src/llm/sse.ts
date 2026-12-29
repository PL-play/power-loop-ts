export const MAX_SSE_BUFFER_CHARS = 16 * 1024 * 1024;

export interface SseEvent {
  event: string | null;
  data: string;
  id: string | null;
}

export interface IdleTimeoutHandle {
  readonly signal: AbortSignal;
  /** Reset the idle watchdog to `nextTimeoutMs` (defaults to configured per-chunk idle window). */
  touch(nextTimeoutMs?: number): void;
  /** Clear pending timer and detach outerSignal listener. Safe to call multiple times. */
  dispose(): void;
}

/**
 * Resettable idle-timeout AbortController matching httpx per-read timeout semantics:
 * - Before response headers arrive, enforces `initialTimeoutMs`.
 * - Once headers/chunks arrive, `touch()` resets the watchdog to `defaultIdleMs` so an
 *   actively streaming LLM response is never killed by a fixed wall-clock cap, while a
 *   genuinely silent socket stalls out cleanly with `TimeoutError`.
 */
export function createIdleTimeout(
  initialTimeoutMs: number,
  defaultIdleMs: number,
  outerSignal?: AbortSignal,
): IdleTimeoutHandle {
  const ac = new AbortController();
  let timer: ReturnType<typeof setTimeout> | null = null;
  let disposed = false;

  const onOuterAbort = () => {
    if (timer !== null) {
      clearTimeout(timer);
      timer = null;
    }
    if (!disposed && !ac.signal.aborted) {
      ac.abort(outerSignal?.reason ?? new Error("aborted"));
    }
  };

  if (outerSignal) {
    if (outerSignal.aborted) {
      ac.abort(outerSignal.reason ?? new Error("aborted"));
    } else {
      outerSignal.addEventListener("abort", onOuterAbort, { once: true });
    }
  }

  const arm = (ms: number) => {
    if (timer !== null) {
      clearTimeout(timer);
      timer = null;
    }
    if (disposed || ac.signal.aborted) return;
    const waitMs = Math.max(1, Math.trunc(ms));
    timer = setTimeout(() => {
      timer = null;
      if (!disposed && !ac.signal.aborted) {
        const err = new Error(`LLM stream idle timeout after ${waitMs}ms`);
        err.name = "TimeoutError";
        ac.abort(err);
      }
    }, waitMs);
    (timer as { unref?: () => void }).unref?.();
  };

  arm(initialTimeoutMs);

  return {
    signal: ac.signal,
    touch(nextTimeoutMs = defaultIdleMs) {
      arm(nextTimeoutMs);
    },
    dispose() {
      disposed = true;
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
      if (outerSignal) {
        outerSignal.removeEventListener("abort", onOuterAbort);
      }
    },
  };
}

type Uint8ReadResult = Awaited<ReturnType<ReadableStreamDefaultReader<Uint8Array>["read"]>>;

async function readChunkWithSignal(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  signal?: AbortSignal,
): Promise<Uint8ReadResult> {
  if (!signal) {
    return await reader.read();
  }
  if (signal.aborted) {
    throw signal.reason ?? new Error("SSE stream aborted");
  }
  return await new Promise<Uint8ReadResult>((resolve, reject) => {
    const onAbort = () => {
      reject(signal.reason ?? new Error("SSE stream aborted"));
    };
    signal.addEventListener("abort", onAbort, { once: true });
    reader.read().then(
      (res) => {
        signal.removeEventListener("abort", onAbort);
        resolve(res);
      },
      (err) => {
        signal.removeEventListener("abort", onAbort);
        reject(err);
      },
    );
  });
}

/**
 * Parse a Server-Sent Events (SSE) byte stream into complete events.
 * Handles arbitrary UTF-8 chunk boundaries, CRLF/LF line endings, comments, and multi-line `data:`.
 */
export async function* parseSseStream(
  body: ReadableStream<Uint8Array>,
  signal?: AbortSignal,
  onChunk?: () => void,
): AsyncGenerator<SseEvent> {
  const reader = body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let scanPos = 0;
  let pendingCr = false;
  let finished = false;
  let eventName: string | null = null;
  let eventId: string | null = null;
  let dataLines: string[] = [];
  let eventDataChars = 0;

  const flush = (): SseEvent | null => {
    if (dataLines.length === 0 && eventName === null) {
      return null;
    }
    const ev: SseEvent = {
      event: eventName,
      data: dataLines.join("\n"),
      id: eventId,
    };
    eventName = null;
    eventId = null;
    dataLines = [];
    eventDataChars = 0;
    return ev;
  };

  const processLine = (line: string): SseEvent | null => {
    if (line === "") {
      return flush();
    }
    if (line.startsWith(":")) {
      return null; // SSE comment / keepalive
    }
    const colon = line.indexOf(":");
    let field: string;
    let value: string;
    if (colon === -1) {
      field = line;
      value = "";
    } else {
      field = line.slice(0, colon);
      value = line.slice(colon + 1);
      if (value.startsWith(" ")) value = value.slice(1);
    }
    if (field === "data") {
      eventDataChars += value.length;
      if (eventDataChars > MAX_SSE_BUFFER_CHARS) {
        throw new Error(`SSE event data exceeded ${MAX_SSE_BUFFER_CHARS} chars`);
      }
      dataLines.push(value);
    } else if (field === "event") {
      eventName = value;
    } else if (field === "id") {
      eventId = value;
    }
    return null;
  };

  try {
    while (true) {
      if (signal?.aborted) {
        throw signal.reason ?? new Error("SSE stream aborted");
      }
      const { value, done } = await readChunkWithSignal(reader, signal);
      if (done) {
        finished = true;
        break;
      }
      onChunk?.();
      let chunk = decoder.decode(value, { stream: true });
      if (!chunk) continue;
      if (pendingCr) {
        pendingCr = false;
        if (chunk.startsWith("\n")) {
          // Consumes the second byte of a CRLF split across chunk boundaries
          chunk = chunk.slice(1);
        }
      }
      if (!chunk) continue;
      buffer += chunk;

      // Incremental O(N) scan for CRLF (\r\n), LF (\n), or bare CR (\r) per WHATWG SSE §9.2.6.
      let lineStart = 0;
      let pos = scanPos;
      while (pos < buffer.length) {
        const crIdx = buffer.indexOf("\r", pos);
        const lfIdx = buffer.indexOf("\n", pos);
        if (crIdx === -1 && lfIdx === -1) break;

        if (crIdx !== -1 && (lfIdx === -1 || crIdx < lfIdx)) {
          if (crIdx === buffer.length - 1) {
            // Trailing \r at end of chunk: emit the line now and defer checking whether next chunk starts with \n.
            const line = buffer.slice(lineStart, crIdx);
            lineStart = crIdx + 1;
            pos = lineStart;
            pendingCr = true;
            const ev = processLine(line);
            if (ev) yield ev;
            break;
          }
          const line = buffer.slice(lineStart, crIdx);
          lineStart = buffer[crIdx + 1] === "\n" ? crIdx + 2 : crIdx + 1;
          pos = lineStart;
          const ev = processLine(line);
          if (ev) yield ev;
        } else {
          const line = buffer.slice(lineStart, lfIdx);
          lineStart = lfIdx + 1;
          pos = lineStart;
          const ev = processLine(line);
          if (ev) yield ev;
        }
      }
      if (lineStart > 0) {
        buffer = buffer.slice(lineStart);
      }
      scanPos = buffer.length;
      if (buffer.length > MAX_SSE_BUFFER_CHARS) {
        throw new Error(`SSE line buffer exceeded ${MAX_SSE_BUFFER_CHARS} chars`);
      }
    }

    // Flush UTF-8 decoder tail; per WHATWG SSE §9.2.6, an incomplete event without a
    // terminating blank line at EOF is NOT dispatched.
    decoder.decode();
  } finally {
    if (!finished) {
      await reader.cancel().catch(() => {});
    }
    reader.releaseLock();
  }
}
