import { PowerLoopError } from "../canonical/errors.js";
import { canonicalJson } from "../canonical/json.js";
import { coerceCapabilities, type ModelCapabilities, type ModelCapabilitiesInput } from "./capabilities.js";
import {
  type AttachmentReader,
  type RenderMessageContentOptions,
  renderMessageContent,
  renderMessageContentAsync,
} from "./multimodal.js";
import type { ReasoningEffort } from "./thinking_control.js";
import { emptyUsage, type LLMTokenUsage } from "./usage.js";

export type LLMRole = "system" | "user" | "assistant" | "tool";
export type LLMContent = string | Record<string, unknown>[];

export interface LLMToolCall {
  id: string;
  type: "function";
  function: {
    name: string;
    arguments: string;
  };
}

export interface LLMMessage {
  role: LLMRole;
  content: LLMContent | null;
  name?: string;
  tool_call_id?: string;
  tool_calls?: LLMToolCall[];
  reasoning_content?: string;
  thinking_blocks?: Record<string, unknown>[];
  [key: string]: unknown;
}

export interface LLMToolFunction {
  name: string;
  description?: string;
  parameters?: Record<string, unknown>;
}

export interface LLMTool {
  type: "function";
  function: LLMToolFunction;
}

// ── Phase 2 Public Error Hierarchy ──

export class LLMTimeout extends PowerLoopError {
  readonly code = "llm.timeout";
  readonly elapsedS: number;
  readonly attempts: number;
  readonly totalTimeoutS: number;

  constructor(options: { elapsedS: number; attempts: number; totalTimeoutS: number }) {
    super(
      `LLM call timed out after ${options.elapsedS.toFixed(2)}s (totalTimeout=${options.totalTimeoutS.toFixed(2)}s, attempts=${options.attempts})`,
    );
    this.name = "LLMTimeout";
    this.elapsedS = options.elapsedS;
    this.attempts = options.attempts;
    this.totalTimeoutS = options.totalTimeoutS;
  }
}

export function formatErrorWithCause(err: unknown, maxDepth = 4): string {
  if (!(err instanceof Error)) {
    return String(err);
  }
  const rawCode = (err as { code?: unknown }).code;
  const code = typeof rawCode === "string" && rawCode.trim() ? rawCode.trim() : null;
  const head = `${err.name}${code ? ` [${code}]` : ""}: ${err.message}`;
  const cause = (err as { cause?: unknown }).cause;
  if (cause !== undefined && cause !== null && cause !== err && maxDepth > 0) {
    const causeText = formatErrorWithCause(cause, maxDepth - 1);
    if (causeText && !head.includes(causeText)) {
      return `${head} (cause: ${causeText})`;
    }
  }
  return head;
}

export class LLMRetryExhausted extends PowerLoopError {
  readonly code: string = "llm.retry_exhausted";
  readonly attempts: number;
  readonly lastError: unknown;

  constructor(options: { attempts: number; lastError: unknown }) {
    const errText = formatErrorWithCause(options.lastError);
    super(`LLM retry exhausted after ${options.attempts} attempt(s); last error: ${errText}`);
    this.cause = options.lastError;
    this.name = "LLMRetryExhausted";
    this.attempts = options.attempts;
    this.lastError = options.lastError;
  }
}

export class LLMNonRetryable extends LLMRetryExhausted {
  override readonly code = "llm.non_retryable";
  readonly statusCode: number | null;

  constructor(options: { attempts: number; lastError: unknown; statusCode?: number | null }) {
    super(options);
    this.name = "LLMNonRetryable";
    this.statusCode = options.statusCode ?? null;
  }
}

export class CompactionFailed extends PowerLoopError {
  readonly code = "compaction.failed";

  constructor(message: string) {
    super(message);
    this.name = "CompactionFailed";
  }
}

export class ToolNotFound extends PowerLoopError {
  readonly code = "tool.not_found";
  readonly toolName: string;

  constructor(toolName: string) {
    super(`tool not found: ${toolName}`);
    this.name = "ToolNotFound";
    this.toolName = toolName;
  }
}

export class ToolValidationError extends PowerLoopError {
  readonly code = "tool.invalid_args";
  readonly toolName: string;
  readonly detail: string;

  constructor(toolName: string, message: string) {
    super(`tool '${toolName}': ${message}`);
    this.name = "ToolValidationError";
    this.toolName = toolName;
    this.detail = message;
  }
}

// ── LLM Request / Chunk / Response ──

export interface LLMRequestInit {
  messages: LLMMessage[];
  systemPrompt?: string | null;
  model?: string | null;
  temperature?: number | null;
  maxTokens?: number | null;
  parseJson?: boolean;
  reason?: boolean | null;
  reasoningEffort?: ReasoningEffort | null;
  tools?: LLMTool[] | null;
  toolChoice?: unknown;
  responseFormat?: Record<string, unknown> | null;
  extra?: Record<string, unknown>;
  signal?: AbortSignal;
}

export class LLMRequest {
  readonly messages: LLMMessage[];
  readonly systemPrompt: string | null;
  readonly model: string | null;
  readonly temperature: number | null;
  readonly maxTokens: number | null;
  readonly parseJson: boolean;
  readonly reason: boolean | null;
  readonly reasoningEffort: ReasoningEffort | null;
  readonly tools: LLMTool[] | null;
  readonly toolChoice: unknown;
  readonly responseFormat: Record<string, unknown> | null;
  readonly extra: Record<string, unknown>;
  readonly signal?: AbortSignal;

  constructor(init: LLMRequestInit) {
    this.messages = init.messages;
    this.systemPrompt = init.systemPrompt ?? null;
    this.model = init.model ?? null;
    this.temperature = init.temperature ?? null;
    this.maxTokens = init.maxTokens ?? null;
    this.parseJson = init.parseJson ?? false;
    this.reason = init.reason ?? null;
    this.reasoningEffort = init.reasoningEffort ?? null;
    this.tools = init.tools ?? null;
    this.toolChoice = init.toolChoice ?? null;
    this.responseFormat = init.responseFormat ?? null;
    this.extra = init.extra ? { ...init.extra } : {};
    this.signal = init.signal;
  }

  static fromPrompt(prompt: string, options: Omit<LLMRequestInit, "messages"> = {}): LLMRequest {
    return new LLMRequest({
      ...options,
      messages: [{ role: "user", content: prompt }],
    });
  }

  /**
   * Drop native `response_format={"type":"json_schema",...}` and move the schema into
   * `# Output format (hard requirement)` in `systemPrompt` unless `capabilities.supportsJsonSchema === true`.
   */
  withStructuredFallback(
    capabilities?: ModelCapabilities | ModelCapabilitiesInput | Record<string, unknown> | null,
  ): LLMRequest {
    const rf = this.responseFormat;
    if (!rf || typeof rf !== "object" || rf.type !== "json_schema") {
      return this;
    }
    const caps = coerceCapabilities(capabilities, this.model ?? "").forModel(this.model);
    if (caps.supportsJsonSchema === true) {
      return this;
    }
    const js =
      rf.json_schema && typeof rf.json_schema === "object" ? (rf.json_schema as Record<string, unknown>) : {};
    const schema = "schema" in js ? js.schema : js;
    let rendered: string;
    try {
      rendered = canonicalJson(schema);
    } catch {
      rendered = String(schema);
    }
    let note =
      "# Output format (hard requirement)\n" +
      "Your final reply must be exactly one JSON object that matches this JSON Schema — " +
      "no other text (a ```json fence is acceptable).\n" +
      `Schema: ${rendered}`;
    if (typeof js.description === "string" && js.description) {
      note += `\nAbout the object: ${js.description}`;
    }
    const systemPrompt = this.systemPrompt ? `${this.systemPrompt}\n\n${note}` : note;
    return new LLMRequest({
      messages: this.messages,
      systemPrompt,
      model: this.model,
      temperature: this.temperature,
      maxTokens: this.maxTokens,
      parseJson: this.parseJson,
      reason: this.reason,
      reasoningEffort: this.reasoningEffort,
      tools: this.tools,
      toolChoice: this.toolChoice,
      responseFormat: null,
      extra: this.extra,
      signal: this.signal,
    });
  }

  /**
   * Normalize messages for OpenAI-compatible wire payloads, applying declared multimodal
   * capability gates and ensuring assistant `tool_calls` always include `type: "function"`.
   */
  toMessages(
    capabilities?: ModelCapabilities | ModelCapabilitiesInput | Record<string, unknown> | null,
  ): Record<string, unknown>[] {
    const caps = coerceCapabilities(capabilities, this.model ?? "").forModel(this.model);
    const out: Record<string, unknown>[] = [];
    if (this.systemPrompt) {
      out.push({ role: "system", content: this.systemPrompt });
    }
    let seenNonSystem = false;
    for (const rawMsg of this.messages) {
      const msg: Record<string, unknown> = { ...rawMsg };
      // Convert non-leading `role: "system"` (e.g. tail MemoryRecallHook or mid-history compact_note)
      // to `role: "user"` on the wire so DeepSeek/Qwen/Mistral/OpenAI never reject with HTTP 400.
      if (msg.role === "system") {
        if (seenNonSystem) {
          msg.role = "user";
          const prefix =
            typeof msg.name === "string" && msg.name.startsWith("memory_")
              ? "[Recalled Memory]\n"
              : "[System Context]\n";
          if (typeof msg.content === "string") {
            msg.content = `${prefix}${msg.content}`;
          } else if (Array.isArray(msg.content)) {
            msg.content = [{ type: "text", text: prefix }, ...msg.content];
          }
        }
      } else {
        seenNonSystem = true;
      }
      // Strip Anthropic-specific thinking_blocks metadata from OpenAI wire payloads
      delete msg.thinking_blocks;
      if ("content" in msg) {
        msg.content = renderMessageContent(msg.content, String(msg.role || "user"), caps);
      }
      if (Array.isArray(msg.tool_calls)) {
        msg.tool_calls = msg.tool_calls.map((c) => {
          if (c && typeof c === "object" && !("type" in c && (c as Record<string, unknown>).type)) {
            return { ...(c as Record<string, unknown>), type: "function" };
          }
          return c;
        });
      }
      out.push(msg);
    }
    return out;
  }

  /**
   * Async counterpart of `toMessages` supporting remote/diskless `AttachmentReader`
   * and `RuntimeEnv.fileBackend` multimodal attachment loading.
   */
  async toMessagesAsync(
    capabilities?: ModelCapabilities | ModelCapabilitiesInput | Record<string, unknown> | null,
    options: RenderMessageContentOptions = {},
  ): Promise<Record<string, unknown>[]> {
    const caps = coerceCapabilities(capabilities, this.model ?? "").forModel(this.model);
    const out: Record<string, unknown>[] = [];
    if (this.systemPrompt) {
      out.push({ role: "system", content: this.systemPrompt });
    }
    let seenNonSystem = false;
    for (const rawMsg of this.messages) {
      const msg: Record<string, unknown> = { ...rawMsg };
      if (msg.role === "system") {
        if (seenNonSystem) {
          msg.role = "user";
          const prefix =
            typeof msg.name === "string" && msg.name.startsWith("memory_")
              ? "[Recalled Memory]\n"
              : "[System Context]\n";
          if (typeof msg.content === "string") {
            msg.content = `${prefix}${msg.content}`;
          } else if (Array.isArray(msg.content)) {
            msg.content = [{ type: "text", text: prefix }, ...msg.content];
          }
        }
      } else {
        seenNonSystem = true;
      }
      delete msg.thinking_blocks;
      if ("content" in msg) {
        msg.content = await renderMessageContentAsync(msg.content, String(msg.role || "user"), caps, options);
      }
      if (Array.isArray(msg.tool_calls)) {
        msg.tool_calls = msg.tool_calls.map((c) => {
          if (c && typeof c === "object" && !("type" in c && (c as Record<string, unknown>).type)) {
            return { ...(c as Record<string, unknown>), type: "function" };
          }
          return c;
        });
      }
      out.push(msg);
    }
    return out;
  }
}

export interface LLMStreamChunk {
  deltaText: string;
  think: string;
  deltaToolCalls?: unknown;
  toolCalls: LLMToolCall[];
  thinkingBlocks?: Record<string, unknown>[];
  tokenUsage: LLMTokenUsage | null;
  finishReason: string | null;
  rawEvent?: unknown;
  isFinal: boolean;
}

export interface LLMResponseInit {
  rawText: string;
  contentText?: string;
  think?: string;
  toolCalls?: LLMToolCall[];
  thinkingBlocks?: Record<string, unknown>[];
  tokenUsage?: LLMTokenUsage | null;
  finishReason?: string | null;
  jsonData?: Record<string, unknown> | null;
  parseError?: string | null;
  rawCompletion?: unknown;
  streamChunks?: LLMStreamChunk[];
}

export class LLMResponse {
  readonly rawText: string;
  readonly contentText: string;
  readonly think: string;
  readonly toolCalls: LLMToolCall[];
  readonly thinkingBlocks: Record<string, unknown>[];
  readonly tokenUsage: LLMTokenUsage;
  readonly finishReason: string | null;
  readonly jsonData: Record<string, unknown> | null;
  readonly parseError: string | null;
  readonly rawCompletion: unknown;
  readonly streamChunks: LLMStreamChunk[];

  constructor(init: LLMResponseInit) {
    this.rawText = init.rawText;
    this.contentText = init.contentText ?? init.rawText;
    this.think = init.think ?? "";
    this.toolCalls = init.toolCalls ?? [];
    this.thinkingBlocks = init.thinkingBlocks ?? [];
    this.tokenUsage = init.tokenUsage ?? emptyUsage();
    this.finishReason = init.finishReason ?? null;
    this.jsonData = init.jsonData ?? null;
    this.parseError = init.parseError ?? null;
    this.rawCompletion = init.rawCompletion ?? null;
    this.streamChunks = init.streamChunks ?? [];
  }

  getToolCalls(): LLMToolCall[] {
    return [...this.toolCalls];
  }
}

export interface LLMCompleteCallbacks {
  onChunkDeltaText?: (delta: string) => void | Promise<void>;
  onChunkThink?: (delta: string) => void | Promise<void>;
  onStreamEnd?: (response: LLMResponse) => void | Promise<void>;
}

export interface LLMService {
  readonly capabilities?: ModelCapabilities;
  complete(request: LLMRequest, callbacks?: LLMCompleteCallbacks): Promise<LLMResponse>;
  stream(request: LLMRequest): AsyncIterable<LLMStreamChunk>;
  close(): Promise<void>;
}

export interface OpenAICompatibleChatConfig {
  baseUrl: string;
  apiKey: string;
  model: string;
  timeoutS?: number;
  maxTokens?: number;
  temperature?: number;
  maxRetries?: number;
  retryBaseDelayS?: number;
  capabilities?: ModelCapabilities | ModelCapabilitiesInput;
  requestExtra?: Record<string, unknown>;
  reason?: boolean | null;
  reasoningEffort?: ReasoningEffort | null;
  stream?: boolean;
  headers?: Record<string, string>;
  fetch?: typeof globalThis.fetch;
  attachmentReader?: AttachmentReader | null;
}

export interface AnthropicChatConfig {
  baseUrl: string;
  apiKey: string;
  model: string;
  timeoutS?: number;
  maxTokens?: number;
  temperature?: number;
  maxRetries?: number;
  retryBaseDelayS?: number;
  capabilities?: ModelCapabilities | ModelCapabilitiesInput;
  reason?: boolean | null;
  reasoningEffort?: ReasoningEffort | null;
  thinkingBudgetTokens?: number;
  anthropicVersion?: string;
  headers?: Record<string, string>;
  fetch?: typeof globalThis.fetch;
  attachmentReader?: AttachmentReader | null;
}
