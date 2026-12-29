export const AgentEventType = {
  SESSION_STARTED: "session.started",
  SESSION_ENDED: "session.ended",
  ROUND_STARTED: "round.started",
  ROUND_COMPLETED: "round.completed",
  LLM_CALL_STARTED: "llm.call_started",
  LLM_CALL_COMPLETED: "llm.call_completed",
  LLM_STREAM_DELTA: "llm.stream_delta",
  LLM_RESPONSE_RECEIVED: "llm.response_received",
  LLM_DEGRADED: "llm.degraded",
  TOOL_CALL_STARTED: "tool.call_started",
  TOOL_CALL_COMPLETED: "tool.call_completed",
  TOOL_CALL_FAILED: "tool.call_failed",
  LOOP_CANCELLED: "loop.cancelled",
  AGENT_ERROR: "agent.error",
  MEMORY_RECALLED: "memory.recalled",
  MEMORY_FAILED: "memory.failed",
  TIMER_FIRED: "timer.fired",
  COMPACT_APPLIED: "compact.applied",
  SUBAGENT_STARTED: "subagent.started",
  SUBAGENT_COMPLETED: "subagent.completed",
  SUBAGENT_FAILED: "subagent.failed",
} as const;

export type AgentEventTypeName = (typeof AgentEventType)[keyof typeof AgentEventType];

export interface AgentEvent {
  type: AgentEventTypeName;
  data: Record<string, unknown>;
  sessionId: string | null;
  roundIndex: number | null;
  timestampMs: number;
  source?: string | null;
}

export type EventListener = (event: AgentEvent) => void;

export interface EventSink {
  onEvent(event: AgentEvent): void;
}

export class AgentEventBus {
  private readonly listeners = new Set<EventListener>();

  subscribe(listener: EventListener): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  addSink(sink: EventSink): () => void {
    return this.subscribe((ev) => sink.onEvent(ev));
  }

  publish(event: AgentEvent): void {
    for (const listener of [...this.listeners]) {
      try {
        listener(event);
      } catch {
        // Observability listeners must never break the agent pipeline.
      }
    }
  }
}
