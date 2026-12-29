import { createRequire } from "node:module";
import { type AgentEvent, type AgentEventBus, AgentEventType } from "../core/events.js";

export interface OtelSpanLike {
  setAttribute?(key: string, value: unknown): void;
  setStatus?(status: { code: number; message?: string }): void;
  end(): void;
}

export interface OtelContextApiLike {
  active(): unknown;
}

export interface OtelTraceApiLike {
  setSpan(ctx: unknown, span: OtelSpanLike): unknown;
}

export interface OtelTracerLike {
  startSpan(
    name: string,
    options?: { attributes?: Record<string, unknown> },
    parentContext?: unknown,
  ): OtelSpanLike;
}

interface OtelApiSubset {
  context?: OtelContextApiLike;
  trace?: OtelTraceApiLike;
}

let cachedOtelApi: OtelApiSubset | null | undefined;

function tryLoadOtelApi(): OtelApiSubset | null {
  if (cachedOtelApi !== undefined) return cachedOtelApi;
  try {
    const req = createRequire(import.meta.url);
    const mod = req("@opentelemetry/api") as OtelApiSubset | undefined;
    cachedOtelApi = mod?.trace && mod?.context ? mod : null;
  } catch {
    cachedOtelApi = null;
  }
  return cachedOtelApi;
}

export interface OtelSpanBridgeOptions {
  maxOpenSpans?: number;
  /** Optional `@opentelemetry/api` `trace` helper (or auto-detected when installed). */
  trace?: OtelTraceApiLike;
  /** Optional `@opentelemetry/api` `context` helper (or auto-detected when installed). */
  context?: OtelContextApiLike;
  /** Explicit mapper converting a parent span into the 3rd arg (`Context`) passed to `tracer.startSpan`. */
  setSpanInContext?: (span: OtelSpanLike) => unknown;
}

export class OtelSpanBridge {
  static readonly MAX_OPEN_SPANS = 1024;

  private readonly tracer: OtelTracerLike;
  private readonly maxOpenSpans: number;
  private readonly traceApi: OtelTraceApiLike | null;
  private readonly contextApi: OtelContextApiLike | null;
  private readonly setSpanInContext?: (span: OtelSpanLike) => unknown;
  private unsubscribeFn: (() => void) | null = null;
  private readonly sessionSpans = new Map<string, OtelSpanLike>();
  private readonly roundSpans = new Map<string, OtelSpanLike>();
  private readonly callSpans = new Map<string, OtelSpanLike>();
  private readonly toolSpans = new Map<string, OtelSpanLike>();

  constructor(tracer: OtelTracerLike, options: OtelSpanBridgeOptions = {}) {
    this.tracer = tracer;
    this.maxOpenSpans = Math.max(1, Math.trunc(options.maxOpenSpans ?? OtelSpanBridge.MAX_OPEN_SPANS));
    const autoApi = options.trace || options.context || options.setSpanInContext ? null : tryLoadOtelApi();
    this.traceApi = options.trace ?? autoApi?.trace ?? null;
    this.contextApi = options.context ?? autoApi?.context ?? null;
    this.setSpanInContext = options.setSpanInContext;
  }

  private startChildSpan(
    name: string,
    attributes: Record<string, unknown>,
    parent: OtelSpanLike | null,
  ): OtelSpanLike {
    if (!parent) {
      return this.tracer.startSpan(name, { attributes });
    }
    let parentCtx: unknown;
    if (this.setSpanInContext) {
      parentCtx = this.setSpanInContext(parent);
    } else if (this.traceApi && this.contextApi) {
      parentCtx = this.traceApi.setSpan(this.contextApi.active(), parent);
    } else {
      // No OTel Context API available: omit 3rd arg rather than passing a raw Span to an
      // OTel Tracer expecting a Context (which would throw `context.getValue is not a function`).
      parentCtx = undefined;
    }
    return parentCtx !== undefined
      ? this.tracer.startSpan(name, { attributes }, parentCtx)
      : this.tracer.startSpan(name, { attributes });
  }

  /** @internal */
  setUnsubscribe(fn: () => void): void {
    this.unsubscribeFn = fn;
  }

  private endSpan(span: OtelSpanLike | undefined): void {
    if (!span) return;
    try {
      span.end();
    } catch {
      // ignore
    }
  }

  private putSpan(store: Map<string, OtelSpanLike>, key: string, span: OtelSpanLike): void {
    const prev = store.get(key);
    if (prev) {
      store.delete(key);
      this.endSpan(prev);
    }
    while (store.size >= this.maxOpenSpans) {
      const oldest = store.keys().next().value;
      if (oldest === undefined) break;
      const s = store.get(oldest);
      store.delete(oldest);
      this.endSpan(s);
    }
    store.set(key, span);
  }

  private endSessionChildren(sidKey: string): void {
    const prefix = `${sidKey}\0`;
    for (const store of [this.callSpans, this.toolSpans, this.roundSpans]) {
      for (const key of [...store.keys()]) {
        if (key.startsWith(prefix)) {
          const s = store.get(key);
          store.delete(key);
          this.endSpan(s);
        }
      }
    }
  }

  handle(event: AgentEvent): void {
    try {
      this.handleInner(event);
    } catch {
      // Tracing hiccups must never break the agent loop.
    }
  }

  private handleInner(event: AgentEvent): void {
    const sid = event.sessionId ?? "";
    const p = event.data ?? {};

    switch (event.type) {
      case AgentEventType.SESSION_STARTED: {
        const span = this.tracer.startSpan("power_loop.session", {
          attributes: { session_id: sid, send_index: p.sendIndex ?? null },
        });
        this.putSpan(this.sessionSpans, sid, span);
        break;
      }
      case AgentEventType.SESSION_ENDED: {
        this.endSessionChildren(sid);
        const span = this.sessionSpans.get(sid);
        this.sessionSpans.delete(sid);
        this.endSpan(span);
        break;
      }
      case AgentEventType.ROUND_STARTED: {
        const ri = Number(p.roundIndex ?? event.roundIndex ?? 0);
        const parent = this.sessionSpans.get(sid) ?? null;
        const span = this.startChildSpan("power_loop.round", { round_index: ri }, parent);
        this.putSpan(this.roundSpans, `${sid}\0${ri}`, span);
        break;
      }
      case AgentEventType.ROUND_COMPLETED: {
        const ri = Number(p.roundIndex ?? event.roundIndex ?? 0);
        const key = `${sid}\0${ri}`;
        const span = this.roundSpans.get(key);
        this.roundSpans.delete(key);
        this.endSpan(span);
        break;
      }
      case AgentEventType.LLM_CALL_STARTED: {
        const ri = Number(p.roundIndex ?? event.roundIndex ?? 0);
        const callId = String(p.call_id ?? ri);
        const parent = this.roundSpans.get(`${sid}\0${ri}`) ?? this.sessionSpans.get(sid) ?? null;
        const span = this.startChildSpan(
          "power_loop.llm_call",
          { model: String(p.model ?? ""), round_index: ri },
          parent,
        );
        this.putSpan(this.callSpans, `${sid}\0${callId}`, span);
        break;
      }
      case AgentEventType.LLM_CALL_COMPLETED: {
        const ri = Number(p.roundIndex ?? event.roundIndex ?? 0);
        const callId = String(p.call_id ?? ri);
        const key = `${sid}\0${callId}`;
        const span = this.callSpans.get(key);
        this.callSpans.delete(key);
        if (span) {
          span.setAttribute?.("duration_ms", Number(p.duration_ms ?? 0) || 0);
          span.setAttribute?.("success", p.success !== false);
          if (p.success === false) {
            span.setStatus?.({ code: 2, message: String(p.error_type ?? "llm_error") });
          }
          this.endSpan(span);
        }
        break;
      }
      case AgentEventType.TOOL_CALL_STARTED: {
        const ri = Number(p.roundIndex ?? event.roundIndex ?? 0);
        const tcId = String(p.toolCallId ?? p.tool_call_id ?? "");
        const parent = this.roundSpans.get(`${sid}\0${ri}`) ?? this.sessionSpans.get(sid) ?? null;
        const span = this.startChildSpan("power_loop.tool_call", { tool: String(p.name ?? "") }, parent);
        this.putSpan(this.toolSpans, `${sid}\0${tcId}`, span);
        break;
      }
      case AgentEventType.TOOL_CALL_COMPLETED:
      case AgentEventType.TOOL_CALL_FAILED: {
        const tcId = String(p.toolCallId ?? p.tool_call_id ?? "");
        const key = `${sid}\0${tcId}`;
        const span = this.toolSpans.get(key);
        this.toolSpans.delete(key);
        if (span) {
          if (event.type === AgentEventType.TOOL_CALL_FAILED) {
            span.setStatus?.({ code: 2, message: "tool_error" });
          }
          this.endSpan(span);
        }
        break;
      }
      default:
        break;
    }
  }

  close(): void {
    const unsub = this.unsubscribeFn;
    this.unsubscribeFn = null;
    if (unsub) unsub();
    for (const store of [this.callSpans, this.toolSpans, this.roundSpans, this.sessionSpans]) {
      for (const span of store.values()) {
        this.endSpan(span);
      }
      store.clear();
    }
  }
}

export function attachOtelSink(
  bus: AgentEventBus,
  options: OtelSpanBridgeOptions & { tracer: OtelTracerLike },
): OtelSpanBridge {
  const bridge = new OtelSpanBridge(options.tracer, options);
  const unsub = bus.subscribe((ev) => bridge.handle(ev));
  bridge.setUnsubscribe(unsub);
  return bridge;
}
