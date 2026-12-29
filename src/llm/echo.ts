import {
  type LLMCompleteCallbacks,
  type LLMRequest,
  LLMResponse,
  type LLMService,
  type LLMStreamChunk,
} from "./types.js";
import { emptyUsage } from "./usage.js";

export interface EchoLLMServiceOptions {
  reply?: string | null;
  prefix?: string;
  sleepS?: number;
}

/**
 * Deterministic, offline LLM service for development and cross-process testing.
 * Returns `reply` if set, otherwise echoes the last user message with optional `prefix`.
 */
export class EchoLLMService implements LLMService {
  readonly reply: string | null;
  readonly prefix: string;
  readonly sleepS: number;

  constructor(options: EchoLLMServiceOptions = {}) {
    this.reply = options.reply ?? null;
    this.prefix = options.prefix ?? "";
    this.sleepS = options.sleepS ?? 0;
  }

  private resolveText(request: LLMRequest): string {
    if (this.reply !== null) return this.reply;
    let last = "";
    for (let i = request.messages.length - 1; i >= 0; i--) {
      const m = request.messages[i]!;
      if (m.role === "user") {
        last = typeof m.content === "string" ? m.content : JSON.stringify(m.content ?? "");
        break;
      }
    }
    return `${this.prefix}${last}`;
  }

  async complete(request: LLMRequest, callbacks?: LLMCompleteCallbacks): Promise<LLMResponse> {
    if (this.sleepS > 0) {
      await new Promise<void>((resolve, reject) => {
        if (request.signal?.aborted) {
          reject(request.signal.reason ?? new Error("aborted"));
          return;
        }
        const onAbort = (): void => {
          clearTimeout(timer);
          reject(request.signal?.reason ?? new Error("aborted"));
        };
        const timer = setTimeout(
          () => {
            request.signal?.removeEventListener("abort", onAbort);
            resolve();
          },
          Math.trunc(this.sleepS * 1000),
        );
        request.signal?.addEventListener("abort", onAbort, { once: true });
      });
    }
    const text = this.resolveText(request);
    if (text) {
      await callbacks?.onChunkDeltaText?.(text);
    }
    const response = new LLMResponse({
      rawText: text,
      contentText: text,
      tokenUsage: { ...emptyUsage(), prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      finishReason: "stop",
    });
    await callbacks?.onStreamEnd?.(response);
    return response;
  }

  async *stream(request: LLMRequest): AsyncIterable<LLMStreamChunk> {
    const text = this.resolveText(request);
    yield {
      deltaText: text,
      think: "",
      toolCalls: [],
      tokenUsage: { ...emptyUsage(), prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      finishReason: "stop",
      isFinal: true,
    };
  }

  async close(): Promise<void> {}
}
