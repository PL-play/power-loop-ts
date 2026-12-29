import { type LLMMessage, LLMRequest, type LLMService } from "../llm/types.js";
import { estimateTokens } from "./budget.js";
import { stringifyMessagesForSummary } from "./fold.js";
import type { MemoryProvider } from "./memory.js";

export interface CompactionContext {
  readonly sessionId?: string | null;
  readonly memory?: MemoryProvider | null;
  readonly roundIndex: number;
  readonly fetchMessages?: (fromSeq: number, toSeq: number) => Promise<LLMMessage[]>;
  readonly currentTokens?: number | null;
}

export interface CompactionPlan {
  readonly foldStartIdx: number;
  readonly foldEndIdx: number;
  readonly summaryText: string;
  readonly beforeTokens: number;
  readonly afterTokens: number;
}

export interface Compactor {
  maybeCompact(
    messages: readonly LLMMessage[],
    options: {
      llm: LLMService;
      maxTokens: number;
      roundIndex: number;
      context?: CompactionContext | null;
    },
  ): Promise<CompactionPlan | null>;
}

const COMPACT_SUMMARY_PROMPT =
  "Summarize the conversation slice below into a concise, factual state checkpoint so the agent " +
  "can continue seamlessly. Merge any prior compact_note. Preserve decisions, facts, errors/fixes, " +
  "and pending intent. Wrap the summary in <summary>...</summary>.\n\n";

function compactNoteMessage(summary: string): LLMMessage {
  return {
    role: "system",
    name: "compact_note",
    content: summary,
  };
}

export class DefaultCompactor implements Compactor {
  readonly triggerRatio: number;
  readonly keepLastN: number;
  readonly summaryMaxTokens: number;
  readonly summaryLlm: LLMService | null;
  readonly absoluteThreshold: number | null;

  constructor(
    options: {
      triggerRatio?: number;
      keepLastN?: number;
      summaryMaxTokens?: number;
      summaryLlm?: LLMService | null;
      absoluteThreshold?: number | null;
    } = {},
  ) {
    this.triggerRatio = options.triggerRatio ?? 0.75;
    this.keepLastN = Math.max(1, Math.trunc(options.keepLastN ?? 4));
    this.summaryMaxTokens = Math.max(128, Math.trunc(options.summaryMaxTokens ?? 5000));
    this.summaryLlm = options.summaryLlm ?? null;
    this.absoluteThreshold = options.absoluteThreshold ?? null;
  }

  async maybeCompact(
    messages: readonly LLMMessage[],
    options: {
      llm: LLMService;
      maxTokens: number;
      roundIndex: number;
      context?: CompactionContext | null;
    },
  ): Promise<CompactionPlan | null> {
    const before =
      options.context?.currentTokens != null ? options.context.currentTokens : estimateTokens(messages);
    if (!this.shouldTrigger(before, options.maxTokens)) {
      return null;
    }
    const span = this.compactableSpan(messages);
    if (!span) return null;
    const [start, end] = span;
    const summary = await this.summarize(messages.slice(start, end + 1), this.summaryLlm ?? options.llm);
    if (!summary) return null;
    const after = estimateTokens([
      ...messages.slice(0, start),
      compactNoteMessage(summary),
      ...messages.slice(end + 1),
    ]);
    return {
      foldStartIdx: start,
      foldEndIdx: end,
      summaryText: summary,
      beforeTokens: before,
      afterTokens: after,
    };
  }

  private shouldTrigger(beforeTokens: number, maxTokens: number): boolean {
    let absolute = this.absoluteThreshold;
    if (absolute === null) {
      const envRaw = process.env.CONTEXT_COMPACT_THRESHOLD;
      if (envRaw?.trim()) {
        const parsed = Number(envRaw.trim());
        if (Number.isInteger(parsed) && parsed > 0) {
          absolute = parsed;
        }
      }
    }
    if (absolute !== null) {
      return beforeTokens >= absolute;
    }
    if (maxTokens <= 0) return false;
    return beforeTokens >= Math.floor(maxTokens * this.triggerRatio);
  }

  compactableSpan(messages: readonly LLMMessage[]): [number, number] | null {
    const n = messages.length;
    if (n === 0) return null;

    let sysEnd = 0;
    if (
      sysEnd < n &&
      messages[sysEnd]!.role === "system" &&
      (messages[sysEnd]!.name ?? "") !== "compact_note"
    ) {
      sysEnd = 1;
      while (sysEnd < n && messages[sysEnd]!.role === "system") {
        const name = messages[sysEnd]!.name ?? "";
        if (name.startsWith("memory_")) {
          sysEnd += 1;
        } else {
          break;
        }
      }
    }

    let exchanges = 0;
    let tailStart = sysEnd;
    let found = false;
    for (let i = n - 1; i >= sysEnd; i--) {
      const m = messages[i]!;
      if (m.role === "user") {
        // Keep a Design 288 read-only History Digest attached to its preceding user turn
        // so compaction never severs `[History digest · ...]` from the prompt that triggered it.
        const isDigestContinuation =
          typeof m.content === "string" && m.content.startsWith("[History digest ·");
        if (isDigestContinuation && i > sysEnd && messages[i - 1]!.role === "user") {
          continue;
        }
        exchanges += 1;
        if (exchanges >= this.keepLastN) {
          tailStart = i;
          found = true;
          break;
        }
      }
    }
    if (!found || tailStart <= sysEnd) return null;

    // Never split an atomic assistant(tool_calls) <-> tool group across the boundary.
    // Roll back within [sysEnd, tailStart) to the assistant declaring the tool_call_id.
    while (tailStart > sysEnd && messages[tailStart]!.role === "tool") {
      const tid = messages[tailStart]!.tool_call_id;
      let ownerIdx = -1;
      for (let j = tailStart - 1; j >= sysEnd; j--) {
        const cand = messages[j]!;
        if (cand.role === "tool") continue;
        if (
          cand.role === "assistant" &&
          Array.isArray(cand.tool_calls) &&
          cand.tool_calls.some((tc) => !tid || tc.id === tid)
        ) {
          ownerIdx = j;
        }
        break;
      }
      if (ownerIdx >= sysEnd) {
        tailStart = ownerIdx;
      } else {
        tailStart -= 1;
      }
    }
    if (tailStart <= sysEnd) return null;

    const end = tailStart - 1;
    if (end < sysEnd) return null;
    return [sysEnd, end];
  }

  private async summarize(slice: readonly LLMMessage[], llm: LLMService): Promise<string | null> {
    const transcript = stringifyMessagesForSummary(slice);
    try {
      const resp = await llm.complete(
        new LLMRequest({
          messages: [{ role: "user", content: COMPACT_SUMMARY_PROMPT + transcript }],
          maxTokens: this.summaryMaxTokens,
          temperature: 0.0,
        }),
      );
      let text = (resp.rawText || resp.contentText || "").trim();
      if (!text) return null;
      const open = text.indexOf("<summary>");
      const close = open >= 0 ? text.indexOf("</summary>", open + 9) : -1;
      if (open >= 0 && close >= 0) {
        text = text.slice(open + 9, close).trim();
      }
      return text || null;
    } catch {
      return null;
    }
  }
}

export function buildCompactNoteMessage(summaryText: string): LLMMessage {
  return compactNoteMessage(summaryText);
}
