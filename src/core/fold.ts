import {
  type LLMMessage,
  LLMRequest,
  type LLMResponse,
  type LLMService,
  type LLMTool,
} from "../llm/types.js";
import { type ProjectMessageRow, resolveSendProjections } from "../store/projection_fold.js";
import type { MemoryProvider } from "./memory.js";
import { cpLen, cpSlice, distillMultimodalText, type ProjectedRepresentation } from "./projection.js";
import type { ToolRegistry } from "./tools.js";

export interface NoteOp {
  readonly op: "add" | "update";
  readonly content?: string | null;
  readonly pinned?: boolean | null;
  readonly noteId?: number | null;
}

export interface FoldContext {
  readonly sessionId: string;
  readonly roundIndex: number;
  readonly representation: ProjectedRepresentation;
  readonly llm?: LLMService | null;
  readonly summaryLlm?: LLMService | null;
  readonly toolRegistry?: ToolRegistry | null;
  readonly memory?: MemoryProvider | null;
  readonly maxTokens?: number | null;
  readonly currentTokens?: number | null;
}

export interface FoldResult {
  readonly content: Record<string, unknown>;
  readonly foldedToSend: number;
  readonly renderedText?: string | null;
  readonly noteOps: readonly NoteOp[];
}

export interface FoldStrategy {
  readonly keepLastSends: number;
  readonly triggerRatio: number;
  readonly foldId: string;
  fold(rows: readonly ProjectMessageRow[], context: FoldContext): Promise<FoldResult | null>;
}

export function foldDue(
  tokens: number,
  threshold: number,
  rows: number,
  rowThreshold?: number | null,
): boolean {
  return tokens >= threshold || (rowThreshold != null && rows >= rowThreshold);
}

function foldedSends(rows: readonly ProjectMessageRow[]): number[] {
  return rows
    .filter(
      (r) =>
        r.kind === "user" ||
        r.kind === "project" ||
        r.kind === "repaired" ||
        (r.kind === "seed" && r.send_index > 0),
    )
    .map((r) => r.send_index);
}

function arbitrateRowsForFold(rows: readonly ProjectMessageRow[]): {
  ordered: ProjectMessageRow[];
  sends: number[];
} {
  const { compactRow, bySend } = resolveSendProjections(rows);
  const ordered: ProjectMessageRow[] = compactRow ? [compactRow] : [];
  const sortedSends = [...bySend.keys()].sort((a, b) => a - b);
  for (const si of sortedSends) {
    ordered.push(...(bySend.get(si) ?? []));
  }
  return { ordered, sends: foldedSends(ordered) };
}

function capSummaryText(raw: string, maxCodePoints: number): string {
  if (maxCodePoints <= 0 || cpLen(raw) <= maxCodePoints) return raw;
  return `${cpSlice(raw, maxCodePoints)}…`;
}

/**
 * Render `LLMMessage[]` into a faithful, anti-imitation summarizer transcript preserving
 * tool call names, arguments (capped at 300 code points), and tool results (capped at 600).
 */
export function stringifyMessagesForSummary(messages: readonly LLMMessage[]): string {
  return messages
    .map((m) => {
      const contentText = distillMultimodalText(m.content) ?? "";
      if (m.role === "tool") {
        const label = m.name ? `[tool: ${m.name}]` : "[tool]";
        return `${label}\n${capSummaryText(contentText, 600)}`;
      }
      if (m.role === "assistant") {
        const lines: string[] = [];
        if (contentText.trim()) lines.push(contentText.trim());
        if (Array.isArray(m.tool_calls) && m.tool_calls.length > 0) {
          for (const tc of m.tool_calls) {
            const fnName = tc.function?.name || "tool";
            const argsText = capSummaryText(String(tc.function?.arguments ?? "{}"), 300);
            lines.push(`Called tool "${fnName}" with args: ${argsText}`);
          }
        }
        return `[assistant]\n${lines.join("\n")}`;
      }
      return `[${m.role}${m.name ? `/${m.name}` : ""}]\n${contentText}`;
    })
    .join("\n\n");
}

function stringifyMessages(messages: readonly LLMMessage[]): string {
  return stringifyMessagesForSummary(messages);
}

function stripSummary(raw: string | null | undefined): string | null {
  let text = (raw ?? "").trim();
  if (!text) return null;
  const open = text.indexOf("<summary>");
  const close = open >= 0 ? text.indexOf("</summary>", open + 9) : -1;
  if (open >= 0 && close >= 0) {
    text = text.slice(open + 9, close).trim();
  }
  return text || null;
}

function responseText(resp: LLMResponse): string {
  return (resp.rawText || resp.contentText || "").trim();
}

const SUMMARY_PROMPT =
  "You are a conversation summarizer. Below is a slice of an agent's working transcript that " +
  "needs to be compressed for context-window economy. The slice may include prior compact " +
  "summaries — merge their content so there is at most ONE compact summary. Preserve: " +
  "(1) decisions made, (2) facts established, (3) errors and how they were handled, (4) any " +
  "pending intent the assistant was about to act on. Do NOT call tools. Wrap your summary in " +
  "<summary>…</summary>.\n\n--- transcript slice ---\n";

function validateFoldParams(params: {
  keepLastSends: number;
  triggerRatio: number;
  summaryMaxTokens: number;
}): void {
  if (!Number.isInteger(params.keepLastSends) || params.keepLastSends < 1) {
    throw new Error("keepLastSends must be an integer >= 1");
  }
  if (!Number.isFinite(params.triggerRatio) || params.triggerRatio <= 0 || params.triggerRatio > 1) {
    throw new Error("triggerRatio must be in (0, 1]");
  }
  if (!Number.isInteger(params.summaryMaxTokens) || params.summaryMaxTokens < 64) {
    throw new Error("summaryMaxTokens must be an integer >= 64");
  }
}

export class LLMSummaryFold implements FoldStrategy {
  readonly keepLastSends: number;
  readonly triggerRatio: number;
  readonly summaryMaxTokens: number;
  readonly summaryLlm: LLMService | null;
  readonly foldId: string;

  constructor(
    options: {
      keepLastSends?: number;
      triggerRatio?: number;
      summaryMaxTokens?: number;
      summaryLlm?: LLMService | null;
      foldId?: string;
    } = {},
  ) {
    this.keepLastSends = options.keepLastSends ?? 4;
    this.triggerRatio = options.triggerRatio ?? 0.75;
    this.summaryMaxTokens = options.summaryMaxTokens ?? 5000;
    this.summaryLlm = options.summaryLlm ?? null;
    this.foldId = options.foldId ?? "llm_summary";
    validateFoldParams({
      keepLastSends: this.keepLastSends,
      triggerRatio: this.triggerRatio,
      summaryMaxTokens: this.summaryMaxTokens,
    });
  }

  async fold(rows: readonly ProjectMessageRow[], context: FoldContext): Promise<FoldResult | null> {
    const { ordered, sends } = arbitrateRowsForFold(rows);
    if (sends.length === 0) return null;
    const llm = context.summaryLlm ?? this.summaryLlm ?? context.llm;
    if (!llm) return null;
    const sliceText = stringifyMessages(context.representation.render(ordered));
    try {
      const resp = await llm.complete(
        new LLMRequest({
          messages: [{ role: "user", content: SUMMARY_PROMPT + sliceText }],
          maxTokens: this.summaryMaxTokens,
          temperature: 0.0,
        }),
      );
      const summary = stripSummary(responseText(resp));
      if (!summary) return null;
      return {
        content: { summary },
        foldedToSend: Math.max(...sends),
        noteOps: [],
      };
    } catch {
      return null;
    }
  }
}

export const DEFAULT_FOLD_AGENT_PROMPT =
  "You are the memory & compaction agent for a long-running AI assistant. You are given a SLICE " +
  "of the assistant's working transcript that is about to be REMOVED from the live context " +
  "window to save space. You are NOT answering the user — you are preserving what matters.\n\n" +
  "Do this in order:\n" +
  "1. EXTRACT durable facts worth remembering AFTER this slice leaves context — decisions made, " +
  "stable user preferences/constraints, established facts, unresolved commitments, and hard-won " +
  "fixes to errors — and SAVE each as a concise note via `note(action=add, ...)` (one fact per " +
  "note). Use `note(action=update, ...)` to refine an existing note instead of duplicating.\n" +
  "2. THEN write a faithful, compact summary of the slice for the context window. Merge any prior " +
  "compact content into one coherent summary. Do not invent. Keep it tight.\n\n" +
  "Output the summary LAST, wrapped in <summary>…</summary>, in a message with NO tool calls.";

const CAPTURE_NOTE_TOOLS: LLMTool[] = [
  {
    type: "function",
    function: {
      name: "note",
      description: "Add or update a durable persistent note.",
      parameters: {
        type: "object",
        properties: {
          action: { type: "string", enum: ["add", "update"] },
          note_id: { type: "integer", description: "Required for update." },
          content: { type: "string", description: "The note text." },
          pinned: { type: "boolean", description: "Pin so it is never auto-evicted." },
        },
        required: ["action"],
      },
    },
  },
];

export class AgenticFold implements FoldStrategy {
  readonly keepLastSends: number;
  readonly triggerRatio: number;
  readonly summaryMaxTokens: number;
  readonly maxRounds: number;
  readonly maxNotes: number;
  readonly systemPrompt: string;
  readonly summaryLlm: LLMService | null;
  readonly foldId: string;

  constructor(
    options: {
      keepLastSends?: number;
      triggerRatio?: number;
      summaryMaxTokens?: number;
      maxRounds?: number;
      maxNotes?: number;
      systemPrompt?: string;
      summaryLlm?: LLMService | null;
      foldId?: string;
    } = {},
  ) {
    this.keepLastSends = options.keepLastSends ?? 4;
    this.triggerRatio = options.triggerRatio ?? 0.75;
    this.summaryMaxTokens = options.summaryMaxTokens ?? 5000;
    this.maxRounds = Math.max(1, Math.trunc(options.maxRounds ?? 4));
    this.maxNotes = Math.max(0, Math.trunc(options.maxNotes ?? 10));
    this.systemPrompt = options.systemPrompt ?? DEFAULT_FOLD_AGENT_PROMPT;
    this.summaryLlm = options.summaryLlm ?? null;
    this.foldId = options.foldId ?? "agentic";
    validateFoldParams({
      keepLastSends: this.keepLastSends,
      triggerRatio: this.triggerRatio,
      summaryMaxTokens: this.summaryMaxTokens,
    });
  }

  private async summarizeSingleCall(sliceText: string, llm: LLMService): Promise<string | null> {
    try {
      const resp = await llm.complete(
        new LLMRequest({
          messages: [{ role: "user", content: `${SUMMARY_PROMPT}${sliceText}` }],
          maxTokens: this.summaryMaxTokens,
          temperature: 0.0,
        }),
      );
      return stripSummary(responseText(resp));
    } catch {
      return null;
    }
  }

  async fold(rows: readonly ProjectMessageRow[], context: FoldContext): Promise<FoldResult | null> {
    const { ordered, sends } = arbitrateRowsForFold(rows);
    if (sends.length === 0) return null;
    const llm = context.summaryLlm ?? this.summaryLlm ?? context.llm;
    if (!llm) return null;

    const sliceText = stringifyMessages(context.representation.render(ordered));
    const messages: LLMMessage[] = [{ role: "user", content: `--- transcript slice ---\n${sliceText}` }];
    let captured: NoteOp[] = [];
    let summary: string | null = null;

    try {
      for (let round = 0; round < this.maxRounds; round++) {
        const resp = await llm.complete(
          new LLMRequest({
            messages,
            systemPrompt: this.systemPrompt,
            tools: CAPTURE_NOTE_TOOLS,
            maxTokens: this.summaryMaxTokens,
            temperature: 0.0,
          }),
        );
        const toolCalls = resp.getToolCalls();
        if (toolCalls.length === 0) {
          summary = stripSummary(responseText(resp));
          break;
        }

        messages.push({
          role: "assistant",
          content: resp.rawText || "",
          tool_calls: toolCalls,
        });

        for (const tc of toolCalls) {
          let reply = "captured";
          if (tc.function.name === "note") {
            try {
              const args = JSON.parse(tc.function.arguments || "{}") as Record<string, unknown>;
              const op = args.action === "update" ? "update" : args.action === "add" ? "add" : null;
              const rawContent = typeof args.content === "string" ? args.content.trim() : "";
              const content = rawContent.length > 0 ? rawContent : null;
              const pinned = typeof args.pinned === "boolean" ? args.pinned : null;
              const rawNoteId = args.note_id;
              const noteId =
                typeof rawNoteId === "number" && Number.isInteger(rawNoteId) && rawNoteId > 0
                  ? rawNoteId
                  : null;

              if (!op) {
                reply = "Error: action must be 'add' or 'update'.";
              } else if (op === "add" && content === null) {
                reply = "Error: action='add' requires non-empty content.";
              } else if (op === "update" && noteId === null) {
                reply = "Error: action='update' requires a positive integer note_id.";
              } else if (op === "update" && content === null && pinned === null) {
                reply = "Error: action='update' requires content and/or pinned.";
              } else if (captured.length >= this.maxNotes) {
                reply = `Note cap (${this.maxNotes}) reached; now write <summary>...</summary>.`;
              } else {
                captured.push({
                  op,
                  content,
                  pinned,
                  noteId,
                });
                reply = `Captured note #${captured.length}.`;
              }
            } catch {
              reply = "Error: invalid JSON arguments.";
            }
          } else {
            reply = `Error: unknown fold tool '${tc.function.name}'.`;
          }
          messages.push({
            role: "tool",
            tool_call_id: tc.id,
            name: tc.function.name,
            content: reply,
          });
        }
      }

      // If all tool-enabled rounds emitted tool calls without a final summary, ask once without tools.
      if (!summary && messages.length > 1) {
        messages.push({ role: "user", content: "Now output ONLY the <summary>...</summary>." });
        const finalResp = await llm.complete(
          new LLMRequest({
            messages,
            systemPrompt: this.systemPrompt,
            tools: null,
            maxTokens: this.summaryMaxTokens,
            temperature: 0.0,
          }),
        );
        summary = stripSummary(responseText(finalResp));
      }
    } catch {
      // Discard partial notes on agentic failure and fall back to a plain single-call summary.
      captured = [];
      summary = null;
    }

    if (!summary) {
      summary = await this.summarizeSingleCall(sliceText, llm);
      if (!summary) return null;
    }

    return {
      content: { summary },
      foldedToSend: Math.max(...sends),
      noteOps: captured,
    };
  }
}
