import { randomUUID } from "node:crypto";
import { validateRuntimeDescriptor } from "../canonical/descriptors.js";
import { createTrustedActor, type TerminalStatus } from "../canonical/identifiers.js";
import { AgentEventBus } from "../core/events.js";
import { alignToolCallsWithIndexMap } from "../core/history_sanitize.js";
import { AgentHooks } from "../core/hooks.js";
import { type AgentLoopConfig, AgentPipeline, parseUserContent } from "../core/pipeline.js";
import { decodeStoredMessageContent } from "../core/projection.js";
import { AgentRunner } from "../core/runner.js";
import { SqliteSink } from "../core/sink.js";
import { resolveRuntimeSystemPrompt } from "../core/system_prompt.js";
import { ToolRegistry } from "../core/tools.js";
import type { LLMMessage, LLMService, LLMToolCall } from "../llm/types.js";
import { addUsage, type LLMTokenUsage } from "../llm/usage.js";
import { openStore } from "../store/factory.js";
import type { SessionStore, StoredMessage } from "../store/session_store.js";
import type { DefinitionLookup } from "./definition_lookup.js";

export interface StatefulResult {
  readonly sessionId: string;
  readonly status: TerminalStatus;
  readonly finalText: string;
  readonly rounds: number;
  readonly usage: LLMTokenUsage;
  readonly passed: boolean;
  readonly passReason: string | null;
  readonly resultSeq: number | null;
  readonly error: string | null;
}

interface SessionMutexEntry {
  tail: Promise<void>;
  locked: boolean;
  waiters: number;
  roundBonus: number;
  queuedFollowUps: string[];
}

// Process-wide per-(storeId, sessionId) mutex so multiple StatefulAgentLoop instances over
// the same store + sessionId serialize sends cleanly while distinct stores never collide.
const SESSION_SYNC = new Map<string, SessionMutexEntry>();

function sessionSyncKey(storeId: string | null | undefined, sessionId: string): string {
  return storeId ? `${storeId}\0${sessionId}` : sessionId;
}

function getOrCreateSync(syncKey: string): SessionMutexEntry {
  let entry = SESSION_SYNC.get(syncKey);
  if (!entry) {
    entry = { tail: Promise.resolve(), locked: false, waiters: 0, roundBonus: 0, queuedFollowUps: [] };
    SESSION_SYNC.set(syncKey, entry);
  }
  return entry;
}

export function takeRoundBonus(sessionId: string | null | undefined, storeId?: string | null): number {
  if (!sessionId) return 0;
  const entry = SESSION_SYNC.get(sessionSyncKey(storeId, sessionId));
  if (!entry || entry.roundBonus <= 0) return 0;
  const bonus = entry.roundBonus;
  entry.roundBonus = 0;
  return bonus;
}

async function withSessionLock<T>(syncKey: string, fn: (entry: SessionMutexEntry) => Promise<T>): Promise<T> {
  const entry = getOrCreateSync(syncKey);
  entry.waiters += 1;
  const prev = entry.tail;
  let release!: () => void;
  entry.tail = new Promise<void>((resolve) => {
    release = resolve;
  });
  await prev;
  entry.locked = true;
  try {
    return await fn(entry);
  } finally {
    entry.locked = false;
    entry.waiters -= 1;
    release();
    if (entry.waiters === 0 && !entry.locked && entry.queuedFollowUps.length === 0) {
      SESSION_SYNC.delete(syncKey);
    }
  }
}

export interface StatefulAgentLoopOptions {
  llm: LLMService;
  store?: SessionStore | null;
  dsn?: string | null;
  tablePrefix?: string;
  config?: AgentLoopConfig;
  toolRegistry?: ToolRegistry | null;
  hooks?: AgentHooks | null;
  eventBus?: AgentEventBus | null;
  definitionLookup?: DefinitionLookup | null;
}

/**
 * High-level stateful session wrapper around `AgentPipeline` and `SessionStore`
 * with process-wide per-session serialization, durable message history, and follow-up support.
 */
export class StatefulAgentLoop {
  readonly llm: LLMService;
  readonly config: AgentLoopConfig;
  readonly toolRegistry: ToolRegistry | null;
  readonly definitionLookup: DefinitionLookup | null;
  private storeInstance: SessionStore | null;
  private readonly ownsStore: boolean;
  private readonly dsn: string;
  private readonly tablePrefix: string;
  private storeOpenPromise: Promise<SessionStore> | null = null;
  private readonly runner: AgentRunner;

  constructor(options: StatefulAgentLoopOptions) {
    if (options.store && (options.dsn || options.tablePrefix)) {
      throw new Error("pass EITHER store OR dsn/tablePrefix — not both");
    }
    this.llm = options.llm;
    this.storeInstance = options.store ?? null;
    this.ownsStore = !options.store;
    this.dsn = options.dsn ?? ":memory:";
    this.tablePrefix = options.tablePrefix ?? "pl_";
    this.config = options.config ?? {};
    this.toolRegistry = options.toolRegistry ?? null;
    this.definitionLookup = options.definitionLookup ?? null;
    this.runner = new AgentRunner({
      eventBus: options.eventBus ?? new AgentEventBus(),
      hooks: options.hooks ?? new AgentHooks(),
    });
  }

  get store(): SessionStore | null {
    return this.storeInstance;
  }

  get hooks(): AgentHooks {
    return this.runner.hooks;
  }

  get eventBus(): AgentEventBus {
    return this.runner.eventBus;
  }

  async ensureStore(): Promise<SessionStore> {
    if (this.storeInstance) return this.storeInstance;
    if (!this.storeOpenPromise) {
      this.storeOpenPromise = openStore(this.dsn, { tablePrefix: this.tablePrefix })
        .then((s) => {
          this.storeInstance = s;
          return s;
        })
        .catch((err) => {
          this.storeOpenPromise = null;
          throw err;
        });
    }
    return this.storeOpenPromise;
  }

  resolveSystemPrompt(base?: string | null): string {
    return resolveRuntimeSystemPrompt({
      base: base !== undefined ? base : this.config.systemPrompt,
      injectToolDescriptions: this.config.injectToolDescriptions ?? false,
      toolCatalogHeader: this.config.toolCatalogHeader ?? "# Available Tools",
      toolRegistry: this.toolRegistry,
      skillsDir: this.config.skillsDir,
    });
  }

  extendRounds(sessionId: string, rounds: number): boolean {
    const key = sessionSyncKey(this.storeInstance?.storeId, sessionId);
    const entry = SESSION_SYNC.get(key);
    if (!entry?.locked || Math.trunc(rounds) <= 0) return false;
    entry.roundBonus += Math.trunc(rounds);
    return true;
  }

  async newSession(
    options: { sessionId?: string; metadata?: Record<string, unknown> } = {},
  ): Promise<string> {
    const store = await this.ensureStore();
    const sid = options.sessionId ?? `sess_${randomUUID().replace(/-/g, "").slice(0, 16)}`;
    const desc = validateRuntimeDescriptor({
      schema_version: 2,
      kind: "agent",
      definition_ref: "agent:stateful@215",
      model_profile_ref: "model:default@215",
      tool_profile_ref: "tools:default@215",
      hook_profile_ref: "hooks:default@215",
      resource_profile_ref: "resources:default@215",
      config: options.metadata ?? {},
      host_context: {},
    });
    return store.createSession(desc, {
      actor: createTrustedActor("default", "default"),
      sessionId: sid,
    });
  }

  private resolveRegistry(tools?: readonly string[] | ToolRegistry | null): ToolRegistry | null {
    if (tools === undefined || tools === null) return this.toolRegistry;
    if (tools instanceof ToolRegistry) return tools;
    if (!this.toolRegistry) return null;
    return this.toolRegistry.subset(tools);
  }

  async send(
    userInput: string,
    options: {
      sessionId?: string | null;
      systemPrompt?: string | null;
      maxRounds?: number | null;
      tools?: readonly string[] | ToolRegistry | null;
      responseFormat?: Record<string, unknown> | null;
      signal?: AbortSignal;
    } = {},
  ): Promise<StatefulResult> {
    const store = await this.ensureStore();
    const sid = options.sessionId ?? (await this.newSession());
    const syncKey = sessionSyncKey(store.storeId, sid);
    const takeBonusForStore = (s: string | null): number => takeRoundBonus(s, store.storeId);

    return withSessionLock(syncKey, async (entry) => {
      const existing = await store.getSession(sid);
      if (!existing) {
        await this.newSession({ sessionId: sid });
      }

      const decodeActiveHistory = (
        allRows: readonly StoredMessage[],
      ): { history: LLMMessage[]; seqs: (number | null)[]; ords: (number | null)[]; maxSeq: number } => {
        let maxSeq = 0;
        const active: StoredMessage[] = [];
        for (const r of allRows) {
          if (r.seq > maxSeq) maxSeq = r.seq;
          if (r.state === "active") active.push(r);
        }
        active.sort((a, b) => {
          const oa = typeof a.meta.ord === "number" ? a.meta.ord : a.seq;
          const ob = typeof b.meta.ord === "number" ? b.meta.ord : b.seq;
          return oa !== ob ? oa - ob : a.seq - b.seq;
        });
        const history: LLMMessage[] = [];
        const seqs: (number | null)[] = [];
        const ords: (number | null)[] = [];
        for (const row of active) {
          const content: LLMMessage["content"] = decodeStoredMessageContent(row.content, row.meta);
          const msg: LLMMessage = {
            role: row.role as LLMMessage["role"],
            content,
          };
          if (row.name) msg.name = row.name;
          if (row.tool_call_id) msg.tool_call_id = row.tool_call_id;
          if (row.tool_calls && row.tool_calls.length > 0) {
            msg.tool_calls = row.tool_calls as unknown as LLMToolCall[];
          }
          if (row.role === "assistant") {
            if (typeof row.meta.reasoning_content === "string" && row.meta.reasoning_content) {
              msg.reasoning_content = row.meta.reasoning_content;
            }
            if (Array.isArray(row.meta.thinking_blocks) && row.meta.thinking_blocks.length > 0) {
              msg.thinking_blocks = row.meta.thinking_blocks as Record<string, unknown>[];
            }
            const rModel =
              typeof row.meta.reasoning_model === "string" && row.meta.reasoning_model
                ? row.meta.reasoning_model
                : typeof row.meta._reasoning_model === "string" && row.meta._reasoning_model
                  ? row.meta._reasoning_model
                  : "";
            if (rModel) msg._reasoning_model = rModel;
            if (row.meta._guard_rejected === true) msg._guard_rejected = true;
          }
          history.push(msg);
          seqs.push(row.seq);
          ords.push(typeof row.meta.ord === "number" ? row.meta.ord : row.seq);
        }
        return { history, seqs, ords, maxSeq };
      };

      const healHistory = (decoded: {
        history: LLMMessage[];
        seqs: (number | null)[];
        ords: (number | null)[];
        maxSeq: number;
      }): void => {
        const orig = decoded.history;
        const origSeqs = decoded.seqs;
        const origOrds = decoded.ords;
        const { messages: healed, sourceIndices } = alignToolCallsWithIndexMap(orig);
        const nextSeqs = sourceIndices.map((idx) => (idx === null ? null : (origSeqs[idx] ?? null)));
        const nextOrds = sourceIndices.map((idx) => (idx === null ? null : (origOrds[idx] ?? null)));
        decoded.history.length = 0;
        decoded.history.push(...healed);
        decoded.seqs.length = 0;
        decoded.seqs.push(...nextSeqs);
        decoded.ords.length = 0;
        decoded.ords.push(...nextOrds);
      };

      const allRows = await store.loadAllMessages(sid);
      const initial = decodeActiveHistory(allRows);
      healHistory(initial);
      const sessionNextSeq = Number(existing?.next_seq ?? 1);
      const startNextSeq = Math.max(initial.maxSeq + 1, Number.isFinite(sessionNextSeq) ? sessionNextSeq : 1);

      let currentSendIndex = Number(existing?.send_index ?? 0) + 1;
      const sink = new SqliteSink(store, sid, { nextSeq: startNextSeq });
      sink.sendIndex = currentSendIndex;
      sink.initHistorySeqs(initial.seqs, initial.ords);

      const userContent = parseUserContent(userInput);
      const userMsg: LLMMessage = { role: "user", content: userContent };
      await store.db.transaction(async () => {
        await sink.onMessageAppended(userMsg, { roundIndex: 0 });
        await store.db.execute(
          `UPDATE ${store.t.sessions}
           SET send_index = ?, next_seq = ?, updated_at = ?
           WHERE session_id = ?`,
          [currentSendIndex, sink.nextMessageSeq, Date.now(), sid],
        );
      });
      initial.history.push(userMsg);

      const effectiveConfig: AgentLoopConfig = {
        ...this.config,
        ...(options.systemPrompt !== undefined ? { systemPrompt: options.systemPrompt } : {}),
        ...(options.maxRounds !== undefined && options.maxRounds !== null
          ? { maxRounds: Math.max(1, Math.trunc(options.maxRounds)) }
          : {}),
        ...(options.responseFormat !== undefined ? { responseFormat: options.responseFormat } : {}),
      };
      const effectiveRegistry = this.resolveRegistry(options.tools);

      try {
        let lastRes = await this.runner.sessionAsync(
          async () => {
            const pipeline = new AgentPipeline({
              llm: this.llm,
              config: effectiveConfig,
              toolRegistry: effectiveRegistry,
              hooks: this.runner.hooks,
              bus: this.runner.eventBus,
            });
            const loopRes = await pipeline.run(initial.history, {
              sessionId: sid,
              sendIndex: currentSendIndex,
              store,
              signal: options.signal,
              takeRoundBonus: takeBonusForStore,
              onIntermediateMessage: async (msg, ri) => {
                await sink.onMessageAppended(msg, { roundIndex: ri });
                return sink.nextMessageSeq - 1;
              },
              onCompaction: async (plan) => {
                await sink.onCompaction(plan);
              },
            });

            if (!loopRes.finalAssistantPersisted && (loopRes.finalText || loopRes.status === "completed")) {
              const finalMsg: LLMMessage = { role: "assistant", content: loopRes.finalText };
              if (loopRes.finalReasoningContent) finalMsg.reasoning_content = loopRes.finalReasoningContent;
              if (loopRes.finalThinkingBlocks?.length) finalMsg.thinking_blocks = loopRes.finalThinkingBlocks;
              if (loopRes.finalReasoningModel) finalMsg._reasoning_model = loopRes.finalReasoningModel;
              await sink.onMessageAppended(finalMsg, { roundIndex: loopRes.rounds });
            }

            await store.db.execute(
              `UPDATE ${store.t.sessions}
               SET send_index = ?, next_seq = ?, updated_at = ?
               WHERE session_id = ?`,
              [currentSendIndex, sink.nextMessageSeq, Date.now(), sid],
            );

            return loopRes;
          },
          { sessionId: sid },
        );

        let totalRounds = lastRes.rounds;
        let totalUsage = lastRes.usage;

        // Drain queued follow-ups in a loop so follow-ups arriving during a follow-up turn are not stranded.
        while (entry.queuedFollowUps.length > 0 && lastRes.status === "completed") {
          const mergedFollowUp = entry.queuedFollowUps.splice(0, entry.queuedFollowUps.length).join("\n");
          currentSendIndex += 1;
          sink.sendIndex = currentSendIndex;
          const reloaded = decodeActiveHistory(await store.loadAllMessages(sid));
          healHistory(reloaded);
          sink.initHistorySeqs(reloaded.seqs, reloaded.ords);

          const followUserMsg: LLMMessage = { role: "user", content: parseUserContent(mergedFollowUp) };
          await store.db.transaction(async () => {
            await sink.onMessageAppended(followUserMsg, { roundIndex: 0 });
            await store.db.execute(
              `UPDATE ${store.t.sessions}
               SET send_index = ?, next_seq = ?, updated_at = ?
               WHERE session_id = ?`,
              [currentSendIndex, sink.nextMessageSeq, Date.now(), sid],
            );
          });
          reloaded.history.push(followUserMsg);

          lastRes = await this.runner.sessionAsync(
            async () => {
              const followPipeline = new AgentPipeline({
                llm: this.llm,
                config: effectiveConfig,
                toolRegistry: effectiveRegistry,
                hooks: this.runner.hooks,
                bus: this.runner.eventBus,
              });
              return followPipeline.run(reloaded.history, {
                sessionId: sid,
                sendIndex: currentSendIndex,
                store,
                signal: options.signal,
                takeRoundBonus: takeBonusForStore,
                onIntermediateMessage: async (msg, ri) => {
                  await sink.onMessageAppended(msg, { roundIndex: ri });
                  return sink.nextMessageSeq - 1;
                },
                onCompaction: async (plan) => {
                  await sink.onCompaction(plan);
                },
              });
            },
            { sessionId: sid },
          );
          if (!lastRes.finalAssistantPersisted && (lastRes.finalText || lastRes.status === "completed")) {
            const finalMsg: LLMMessage = { role: "assistant", content: lastRes.finalText };
            if (lastRes.finalReasoningContent) finalMsg.reasoning_content = lastRes.finalReasoningContent;
            if (lastRes.finalThinkingBlocks?.length) finalMsg.thinking_blocks = lastRes.finalThinkingBlocks;
            if (lastRes.finalReasoningModel) finalMsg._reasoning_model = lastRes.finalReasoningModel;
            await sink.onMessageAppended(finalMsg, { roundIndex: lastRes.rounds });
          }
          await store.db.execute(
            `UPDATE ${store.t.sessions}
             SET send_index = ?, next_seq = ?, updated_at = ?
             WHERE session_id = ?`,
            [currentSendIndex, sink.nextMessageSeq, Date.now(), sid],
          );
          totalRounds += lastRes.rounds;
          totalUsage = addUsage(totalUsage, lastRes.usage);
        }

        return {
          sessionId: sid,
          status: lastRes.status,
          finalText: lastRes.finalText,
          rounds: totalRounds,
          usage: totalUsage,
          passed: lastRes.turnPassed,
          passReason: lastRes.passReason ?? null,
          resultSeq: sink.lastAssistantSeq,
          error: lastRes.error,
        };
      } finally {
        // Ensure stranded follow-ups from an error/cancelled turn cannot permanently leak SESSION_SYNC.
        entry.queuedFollowUps.length = 0;
      }
    });
  }

  async followUp(
    userInput: string,
    options: { sessionId: string; signal?: AbortSignal },
  ): Promise<{ mode: "folded"; sessionId: string } | { mode: "sent"; result: StatefulResult }> {
    const store = await this.ensureStore();
    const entry = SESSION_SYNC.get(sessionSyncKey(store.storeId, options.sessionId));
    if (entry?.locked) {
      entry.queuedFollowUps.push(userInput);
      return { mode: "folded", sessionId: options.sessionId };
    }
    const result = await this.send(userInput, {
      sessionId: options.sessionId,
      signal: options.signal,
    });
    return { mode: "sent", result };
  }

  async listMessages(sessionId: string, options: { includeCompacted?: boolean } = {}) {
    const store = await this.ensureStore();
    const rows = await store.loadAllMessages(sessionId);
    return options.includeCompacted ? rows : rows.filter((r) => r.state === "active");
  }

  async closeSession(sessionId: string): Promise<number> {
    const store = await this.ensureStore();
    const deleted = await store.deleteSessions([sessionId]);
    return deleted.length;
  }

  async close(): Promise<void> {
    if (this.ownsStore && this.storeInstance) {
      await this.storeInstance.close();
      this.storeInstance = null;
      this.storeOpenPromise = null;
    }
  }
}
