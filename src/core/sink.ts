import { SessionLeaseLost } from "../canonical/errors.js";
import type { LLMMessage } from "../llm/types.js";
import { asInt, lockSessionRow } from "../store/db.js";
import type { SessionStore } from "../store/session_store.js";

export interface MessageSink {
  onRoundStarted(roundIndex: number): Promise<void>;
  onMessageAppended(message: LLMMessage, options: { roundIndex: number | null }): Promise<void>;
  onAssistantToolCalls(options: {
    assistantSeq: number;
    toolCalls: Record<string, unknown>[];
    roundIndex: number;
  }): Promise<void>;
  onCompaction(options: {
    foldStartIdx: number;
    foldEndIdx: number;
    summaryText: string;
    beforeTokens: number;
    afterTokens: number;
    roundIndex: number;
    expectedHistoryLen?: number | null;
  }): Promise<void>;
  onRoundEnded(roundIndex: number, options?: { usage?: Record<string, unknown> | null }): Promise<void>;
}

export class NullSink implements MessageSink {
  async onRoundStarted(_roundIndex: number): Promise<void> {}
  async onMessageAppended(_message: LLMMessage, _options: { roundIndex: number | null }): Promise<void> {}
  async onAssistantToolCalls(_options: {
    assistantSeq: number;
    toolCalls: Record<string, unknown>[];
    roundIndex: number;
  }): Promise<void> {}
  async onCompaction(_options: {
    foldStartIdx: number;
    foldEndIdx: number;
    summaryText: string;
    beforeTokens: number;
    afterTokens: number;
    roundIndex: number;
    expectedHistoryLen?: number | null;
  }): Promise<void> {}
  async onRoundEnded(
    _roundIndex: number,
    _options?: { usage?: Record<string, unknown> | null },
  ): Promise<void> {}
}

function encodeContent(content: unknown): { text: string; structured: boolean } {
  if (content === null || content === undefined) return { text: "", structured: false };
  if (typeof content === "string") return { text: content, structured: false };
  return { text: JSON.stringify(content), structured: true };
}

export class SqliteSink implements MessageSink {
  readonly store: SessionStore;
  readonly sessionId: string;
  readonly ownerEpoch: number | null;
  sendIndex: number | null = null;
  compactionsApplied = 0;
  lastAssistantSeq: number | null = null;
  private unresolved = new Set<string>();
  private assistantSeq: number | null = null;
  private historySeqs: (number | null)[] = [];
  private historyOrds: (number | null)[] = [];
  private nextSeq = 1;

  constructor(
    store: SessionStore,
    sessionId: string,
    options: { nextSeq?: number; ownerEpoch?: number | null } = {},
  ) {
    this.store = store;
    this.sessionId = sessionId;
    this.nextSeq = options.nextSeq ?? 1;
    this.ownerEpoch = options.ownerEpoch ?? null;
  }

  get persistedAssistantSeq(): number | null {
    return this.assistantSeq;
  }

  get nextMessageSeq(): number {
    return this.nextSeq;
  }

  initHistorySeqs(seqs: readonly (number | null)[], ords?: readonly (number | null)[]): void {
    this.historySeqs = [...seqs];
    this.historyOrds = ords ? [...ords] : [...seqs];
    const maxSeq = seqs.reduce<number>((acc, s) => (s != null && s > acc ? s : acc), 0);
    if (maxSeq >= this.nextSeq) {
      this.nextSeq = maxSeq + 1;
    }
  }

  async onRoundStarted(_roundIndex: number): Promise<void> {
    // Round index is written with appended messages; avoids unnecessary session_control SQL.
  }

  async onMessageAppended(message: LLMMessage, options: { roundIndex: number | null }): Promise<void> {
    const role = String(message.role || "user");
    const { text, structured } = encodeContent(message.content);
    const meta: Record<string, unknown> = structured ? { content_encoding: "json" } : {};
    const seq = this.nextSeq++;
    if (role === "assistant") {
      if (message.reasoning_content) {
        meta.reasoning_content = message.reasoning_content;
      }
      if (Array.isArray(message.thinking_blocks) && message.thinking_blocks.length > 0) {
        meta.thinking_blocks = message.thinking_blocks;
      }
      if (
        (message.reasoning_content ||
          (Array.isArray(message.thinking_blocks) && message.thinking_blocks.length > 0)) &&
        typeof message._reasoning_model === "string" &&
        message._reasoning_model
      ) {
        meta.reasoning_model = message._reasoning_model;
      }
      if (message._guard_rejected === true) {
        meta._guard_rejected = true;
      }
    }
    if (role === "tool" && message.tool_call_id) {
      const tcId = String(message.tool_call_id);
      if (this.unresolved.has(tcId)) {
        if (this.assistantSeq !== null) meta._assistant_seq = this.assistantSeq;
        this.unresolved.delete(tcId);
        if (this.unresolved.size === 0) this.assistantSeq = null;
      }
    }
    await this.store.appendMessage(this.sessionId, {
      seq,
      role,
      name: message.name ?? null,
      content: text,
      toolCalls: message.tool_calls ? (message.tool_calls as unknown as Record<string, unknown>[]) : null,
      toolCallId: message.tool_call_id ?? null,
      roundIndex: options.roundIndex,
      meta: Object.keys(meta).length > 0 ? meta : null,
      sendIndex: this.sendIndex,
      ownerEpoch: this.ownerEpoch,
    });
    this.historySeqs.push(seq);
    this.historyOrds.push(seq);
    if (role === "assistant") {
      this.lastAssistantSeq = seq;
      if (message.tool_calls && message.tool_calls.length > 0) {
        this.assistantSeq = seq;
        this.unresolved = new Set(
          message.tool_calls
            .map((tc) => String((tc as unknown as Record<string, unknown>).id ?? ""))
            .filter((id) => id.length > 0),
        );
      }
    }
  }

  async onAssistantToolCalls(options: {
    assistantSeq: number;
    toolCalls: Record<string, unknown>[];
    roundIndex: number;
  }): Promise<void> {
    this.unresolved = new Set(
      options.toolCalls.map((tc) => String(tc.id ?? "")).filter((id) => id.length > 0),
    );
    this.assistantSeq = this.assistantSeq ?? options.assistantSeq;
  }

  async onCompaction(options: {
    foldStartIdx: number;
    foldEndIdx: number;
    summaryText: string;
    beforeTokens: number;
    afterTokens: number;
    roundIndex: number;
    expectedHistoryLen?: number | null;
  }): Promise<void> {
    const { foldStartIdx, foldEndIdx, summaryText, beforeTokens, afterTokens, roundIndex } = options;
    if (options.expectedHistoryLen != null && this.historySeqs.length !== options.expectedHistoryLen) {
      return;
    }
    if (foldStartIdx < 0 || foldStartIdx > foldEndIdx || foldEndIdx >= this.historySeqs.length) {
      return;
    }
    const foldSlice = this.historySeqs.slice(foldStartIdx, foldEndIdx + 1);
    const foldSeqs = foldSlice.filter((s): s is number => s !== null);
    if (foldSeqs.length === 0) {
      this.historySeqs.splice(foldStartIdx, foldEndIdx - foldStartIdx + 1, null);
      this.historyOrds.splice(foldStartIdx, foldEndIdx - foldStartIdx + 1, null);
      return;
    }

    const ordSlice = this.historyOrds
      .slice(foldStartIdx, foldEndIdx + 1)
      .filter((o): o is number => o !== null);
    const orderKey = ordSlice.length > 0 ? ordSlice[0]! : Math.min(...foldSeqs);
    const noteSeq = this.nextSeq++;

    await this.store.db.transaction(async (tx) => {
      if (this.ownerEpoch != null) {
        const srow = await lockSessionRow(tx, this.store.t.sessions, this.sessionId);
        if (
          !srow ||
          String(srow.execution_state) !== "running" ||
          asInt(srow.owner_epoch) !== Math.trunc(this.ownerEpoch)
        ) {
          throw new SessionLeaseLost(this.sessionId);
        }
      }
      const placeholders = foldSeqs.map(() => "?").join(", ");
      await tx.execute(
        `UPDATE ${this.store.t.messages}
         SET state = 'compacted_out'
         WHERE session_id = ? AND seq IN (${placeholders})`,
        [this.sessionId, ...foldSeqs],
      );
      await tx.execute(
        `INSERT INTO ${this.store.t.messages}
           (session_id, seq, role, name, content, tool_calls_json, tool_call_id, round_index, state, meta_json, created_at, send_index)
         VALUES (?, ?, 'system', 'compact_note', ?, NULL, NULL, ?, 'active', ?, ?, ?)`,
        [
          this.sessionId,
          noteSeq,
          summaryText,
          roundIndex,
          JSON.stringify({
            ord: orderKey,
            from_seq: Math.min(...foldSeqs),
            to_seq: Math.max(...foldSeqs),
            before_tokens: beforeTokens,
            after_tokens: afterTokens,
          }),
          Date.now(),
          this.sendIndex,
        ],
      );
    });

    this.historySeqs.splice(foldStartIdx, foldEndIdx - foldStartIdx + 1, noteSeq);
    this.historyOrds.splice(foldStartIdx, foldEndIdx - foldStartIdx + 1, orderKey);
    this.compactionsApplied += 1;
  }

  async onRoundEnded(
    _roundIndex: number,
    _options?: { usage?: Record<string, unknown> | null },
  ): Promise<void> {
    // Usage is tracked in-memory and persisted on message/result metadata.
  }
}
