import { createSocket, type Socket } from "node:dgram";
import {
  type AgentEvent,
  type AgentEventBus,
  AgentEventType,
  type AgentEventTypeName,
} from "../core/events.js";

export interface MetricsBackend {
  incr(name: string, value?: number, labels?: Record<string, string>): void;
  observe(name: string, value: number, labels?: Record<string, string>): void;
  gauge(name: string, value: number, labels?: Record<string, string>): void;
}

function metricKey(name: string, labels?: Record<string, string>): string {
  if (!labels || Object.keys(labels).length === 0) return name;
  const parts = Object.keys(labels)
    .sort()
    .map((k) => `${k}=${labels[k]}`);
  return `${name}{${parts.join(",")}}`;
}

export class InMemoryMetricsBackend implements MetricsBackend {
  readonly counters = new Map<string, number>();
  readonly observations = new Map<string, number[]>();
  readonly gauges = new Map<string, number>();

  incr(name: string, value = 1, labels?: Record<string, string>): void {
    const key = metricKey(name, labels);
    this.counters.set(key, (this.counters.get(key) ?? 0) + value);
  }

  observe(name: string, value: number, labels?: Record<string, string>): void {
    const key = metricKey(name, labels);
    const list = this.observations.get(key) ?? [];
    list.push(value);
    this.observations.set(key, list);
  }

  gauge(name: string, value: number, labels?: Record<string, string>): void {
    const key = metricKey(name, labels);
    this.gauges.set(key, value);
  }
}

function promFormatLabels(labels?: Record<string, string>): string {
  if (!labels || Object.keys(labels).length === 0) return "";
  const body = Object.keys(labels)
    .sort()
    .map(
      (k) => `${k}="${String(labels[k]).replace(/\\/g, "\\\\").replace(/"/g, '\\"').replace(/\n/g, "\\n")}"`,
    )
    .join(",");
  return `{${body}}`;
}

function sanitizeStatsdSegment(raw: string): string {
  return raw.replace(/[^A-Za-z0-9_-]/g, "_").slice(0, 64) || "unknown";
}

function normalizeErrorTypeLabel(p: Record<string, unknown>): string {
  const candidate = p.error_type ?? p.error_code;
  if (typeof candidate === "string" && candidate.trim()) {
    return (
      candidate
        .trim()
        .replace(/[^A-Za-z0-9_.-]/g, "_")
        .slice(0, 64) || "unknown"
    );
  }
  return "unknown";
}

interface PromSummarySeries {
  name: string;
  labelStr: string;
  count: number;
  sum: number;
}

/**
 * Dependency-free Prometheus-compatible text-exposition metrics backend.
 * Uses O(1) per-series counters/sums (no unbounded observation arrays) and emits
 * valid `<name>_count{labels}` / `<name>_sum{labels}` exposition lines.
 */
export class PrometheusBackend implements MetricsBackend {
  private readonly counters = new Map<string, number>();
  private readonly summaries = new Map<string, PromSummarySeries>();
  private readonly gauges = new Map<string, number>();

  incr(name: string, value = 1, labels?: Record<string, string>): void {
    const key = `${name}${promFormatLabels(labels)}`;
    this.counters.set(key, (this.counters.get(key) ?? 0) + value);
  }

  observe(name: string, value: number, labels?: Record<string, string>): void {
    if (!Number.isFinite(value)) return;
    const labelStr = promFormatLabels(labels);
    const key = `${name}\0${labelStr}`;
    const existing = this.summaries.get(key);
    if (existing) {
      existing.count += 1;
      existing.sum += value;
    } else {
      this.summaries.set(key, { name, labelStr, count: 1, sum: value });
    }
  }

  gauge(name: string, value: number, labels?: Record<string, string>): void {
    const key = `${name}${promFormatLabels(labels)}`;
    this.gauges.set(key, value);
  }

  renderText(): string {
    const lines: string[] = [];
    for (const [k, v] of this.counters) {
      lines.push(`${k} ${v}`);
    }
    for (const entry of this.summaries.values()) {
      lines.push(`${entry.name}_count${entry.labelStr} ${entry.count}`);
      lines.push(`${entry.name}_sum${entry.labelStr} ${entry.sum}`);
    }
    for (const [k, v] of this.gauges) {
      lines.push(`${k} ${v}`);
    }
    return lines.join("\n");
  }
}

export interface StatsDClientLike {
  incr(name: string, value: number): void;
  timing(name: string, value: number): void;
  gauge(name: string, value: number): void;
}

export class StatsDBackend implements MetricsBackend {
  private readonly client: StatsDClientLike | null;
  private readonly host: string;
  private readonly port: number;
  private socket: Socket | null = null;

  constructor(options: { client?: StatsDClientLike; host?: string; port?: number } = {}) {
    this.client = options.client ?? null;
    this.host = options.host ?? "127.0.0.1";
    this.port = options.port ?? 8125;
  }

  private formatName(name: string, labels?: Record<string, string>): string {
    if (!labels || Object.keys(labels).length === 0) return name;
    const suffix = Object.keys(labels)
      .sort()
      .map((k) => `${sanitizeStatsdSegment(k)}_${sanitizeStatsdSegment(String(labels[k] ?? ""))}`)
      .join(".");
    return `${name}.${suffix}`;
  }

  private sendDatagram(packet: string): void {
    if (!this.socket) {
      const sock = createSocket("udp4");
      sock.on("error", () => {
        // UDP telemetry errors must never surface as uncaught socket events.
      });
      sock.unref();
      this.socket = sock;
    }
    try {
      this.socket.send(Buffer.from(packet, "utf8"), this.port, this.host, () => {
        // Ignore transient UDP send/DNS errors.
      });
    } catch {
      // Ignore closed-socket races.
    }
  }

  incr(name: string, value = 1, labels?: Record<string, string>): void {
    const full = this.formatName(name, labels);
    if (this.client) {
      this.client.incr(full, value);
    } else {
      this.sendDatagram(`${full}:${value}|c`);
    }
  }

  observe(name: string, value: number, labels?: Record<string, string>): void {
    const full = this.formatName(name, labels);
    if (this.client) {
      this.client.timing(full, value);
    } else {
      this.sendDatagram(`${full}:${value}|ms`);
    }
  }

  gauge(name: string, value: number, labels?: Record<string, string>): void {
    const full = this.formatName(name, labels);
    if (this.client) {
      this.client.gauge(full, value);
    } else {
      this.sendDatagram(`${full}:${value}|g`);
    }
  }

  close(): void {
    if (this.socket) {
      try {
        this.socket.close();
      } catch {
        // ignore
      }
      this.socket = null;
    }
  }
}

export function attachMetricsSink(
  bus: AgentEventBus,
  backend: MetricsBackend,
  options: { prefix?: string; events?: Iterable<AgentEventTypeName> | null } = {},
): () => void {
  const prefix = options.prefix ?? "power_loop";
  const wanted = options.events ? new Set(options.events) : null;

  return bus.subscribe((event: AgentEvent) => {
    if (wanted && !wanted.has(event.type)) return;
    try {
      const p = event.data ?? {};
      switch (event.type) {
        case AgentEventType.LLM_CALL_COMPLETED: {
          const labels = {
            model: String(p.model ?? ""),
            success: p.success === false ? "false" : "true",
          };
          backend.incr(`${prefix}_llm_calls`, 1, labels);
          backend.observe(`${prefix}_llm_call_duration_ms`, Number(p.duration_ms ?? 0) || 0, labels);
          const usage = p.usage as Record<string, unknown> | undefined;
          if (usage && typeof usage.total_tokens === "number") {
            backend.observe(`${prefix}_usage_total_tokens`, usage.total_tokens);
          }
          break;
        }
        case AgentEventType.TOOL_CALL_COMPLETED: {
          // Pipeline emits TOOL_CALL_FAILED then TOOL_CALL_COMPLETED for failed calls; avoid double-count.
          if (!p.failed) {
            backend.incr(`${prefix}_tool_calls`, 1, { tool: String(p.name ?? ""), success: "true" });
          }
          break;
        }
        case AgentEventType.TOOL_CALL_FAILED: {
          backend.incr(`${prefix}_tool_calls`, 1, { tool: String(p.name ?? ""), success: "false" });
          break;
        }
        case AgentEventType.ROUND_COMPLETED: {
          backend.incr(`${prefix}_rounds`, 1);
          break;
        }
        case AgentEventType.AGENT_ERROR: {
          backend.incr(`${prefix}_errors`, 1, { error_type: normalizeErrorTypeLabel(p) });
          break;
        }
        default:
          break;
      }
    } catch {
      // Observability must never break the agent loop.
    }
  });
}
