import { type ChildProcessWithoutNullStreams, spawn } from "node:child_process";
import type { ToolRegistry } from "../core/tools.js";
import { isPricingSpec, PricingError, type PricingSpec } from "../llm/pricing.js";
import { sanitizeSubprocessEnv } from "../tools/shell.js";
import { VERSION } from "../version.js";

const INVALID_NAME_CHARS = /[^A-Za-z0-9_-]/g;
const MAX_NAME_LEN = 64;

export function portableToolName(name: string): string {
  return name.replace(INVALID_NAME_CHARS, "_").slice(0, MAX_NAME_LEN) || "_";
}

export interface McpToolSpec {
  readonly name: string;
  readonly description?: string;
  readonly inputSchema?: Record<string, unknown>;
}

export interface MCPToolSource {
  listTools(): Promise<McpToolSpec[]>;
  callTool(name: string, argumentsObj: Record<string, unknown>): Promise<string>;
}

export async function registerMcpTools(
  registry: ToolRegistry,
  source: MCPToolSource,
  options: {
    pricing: PricingSpec | Record<string, PricingSpec>;
    prefix?: string;
    overwrite?: boolean;
  },
): Promise<string[]> {
  const prefix = options.prefix ?? "";
  const overwrite = options.overwrite ?? false;
  const specs = await source.listTools();

  const resolvedPricing = new Map<string, PricingSpec>();
  for (const spec of specs) {
    const candidate = isPricingSpec(options.pricing)
      ? options.pricing
      : Object.hasOwn(options.pricing, spec.name)
        ? (options.pricing as Record<string, unknown>)[spec.name]
        : undefined;
    if (!isPricingSpec(candidate)) {
      throw new PricingError(`tool_pricing_required:${spec.name}`);
    }
    resolvedPricing.set(spec.name, candidate);
  }

  // Pre-validate all portable tool names & collisions BEFORE mutating registry (atomic).
  const planned: {
    spec: McpToolSpec;
    localName: string;
    schema: Record<string, unknown>;
    required: string[];
  }[] = [];
  const origin = new Map<string, string>();

  for (const spec of specs) {
    const schema = spec.inputSchema ?? { type: "object", properties: {} };
    const required = Array.isArray(schema.required)
      ? schema.required.filter((x): x is string => typeof x === "string")
      : [];
    const wanted = `${prefix}${spec.name}`;
    const localName = portableToolName(wanted);
    const existingOrigin = origin.get(localName);
    if (existingOrigin !== undefined) {
      throw new Error(
        `MCP tools ${JSON.stringify(existingOrigin)} and ${JSON.stringify(wanted)} both map to tool name ${JSON.stringify(localName)}; use a prefix or rename one on the server`,
      );
    }
    origin.set(localName, wanted);
    planned.push({ spec, localName, schema, required });
  }

  const registered: string[] = [];
  for (const { spec, localName, schema, required } of planned) {
    const remoteName = spec.name;
    registry.register(
      {
        name: localName,
        pricing: resolvedPricing.get(remoteName),
        description: spec.description || `MCP tool ${remoteName}`,
        inputSchema: schema,
        requiredParams: required,
      },
      async (args) => source.callTool(remoteName, { ...args }),
      { overwrite },
    );
    registered.push(localName);
  }
  return registered;
}

const MAX_INLINE_BINARY_CHARS = 4096;

function contentToText(content: unknown): string {
  if (content === null || content === undefined) return "";
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content
      .map((block) => {
        if (block && typeof block === "object" && !Array.isArray(block)) {
          const obj = block as Record<string, unknown>;
          if (typeof obj.text === "string") return obj.text;
          if (
            (obj.type === "image" || obj.type === "audio" || obj.type === "resource") &&
            typeof obj.data === "string" &&
            obj.data.length > MAX_INLINE_BINARY_CHARS
          ) {
            const mime = typeof obj.mimeType === "string" ? obj.mimeType : String(obj.type);
            return `[${mime} content omitted, ${obj.data.length} chars]`;
          }
          if (typeof obj.data === "string" && obj.data.length > MAX_INLINE_BINARY_CHARS) {
            return `[binary content omitted, ${obj.data.length} chars]`;
          }
        }
        return typeof block === "string" ? block : JSON.stringify(block);
      })
      .join("\n");
  }
  return JSON.stringify(content);
}

interface PendingRpc {
  resolve: (value: unknown) => void;
  reject: (err: Error) => void;
  timer: ReturnType<typeof setTimeout>;
}

/**
 * Zero-dependency MCP stdio JSON-RPC 2.0 client over `node:child_process`.
 * Speaks standard newline-delimited JSON-RPC (`initialize`, `notifications/initialized`,
 * `tools/list`, `tools/call`).
 */
export class StdioMCPClient implements MCPToolSource {
  private readonly command: string;
  private readonly args: readonly string[];
  private readonly env?: NodeJS.ProcessEnv;
  private readonly requestTimeoutMs: number;
  private child: ChildProcessWithoutNullStreams | null = null;
  private nextId = 1;
  private buffer = "";
  private readonly pending = new Map<number, PendingRpc>();

  constructor(
    command: string,
    args: readonly string[] = [],
    options: { env?: NodeJS.ProcessEnv; requestTimeoutMs?: number } = {},
  ) {
    this.command = command;
    this.args = [...args];
    this.env = options.env;
    this.requestTimeoutMs = Math.max(100, options.requestTimeoutMs ?? 30_000);
  }

  async connect(): Promise<this> {
    if (this.child) {
      throw new Error("MCP client is already connected");
    }
    const baseEnv = sanitizeSubprocessEnv(process.env);
    const childEnv = this.env ? { ...baseEnv, ...this.env } : baseEnv;
    const child = spawn(this.command, [...this.args], {
      stdio: ["pipe", "pipe", "pipe"],
      env: childEnv,
      detached: process.platform !== "win32",
    });
    this.child = child;
    child.stdin.on("error", () => {
      // Prevent EPIPE/broken-pipe errors from crashing the host process as uncaught events.
    });
    child.stdout.setEncoding("utf8");
    child.stdout.on("data", (chunk: string) => this.onData(chunk));
    // Drain stderr continuously so a chatty MCP server cannot deadlock on a full 64 KiB pipe buffer.
    child.stderr.resume();
    child.on("exit", (code, signal) => {
      if (this.child === child) this.child = null;
      const err = new Error(`MCP server exited (code=${String(code)}, signal=${String(signal)})`);
      for (const [, p] of this.pending) {
        clearTimeout(p.timer);
        p.reject(err);
      }
      this.pending.clear();
    });
    child.on("error", (err) => {
      if (this.child === child) this.child = null;
      for (const [, p] of this.pending) {
        clearTimeout(p.timer);
        p.reject(err);
      }
      this.pending.clear();
    });

    try {
      await this.request("initialize", {
        protocolVersion: "2024-11-05",
        capabilities: {},
        clientInfo: { name: "@power-loop/sdk", version: VERSION },
      });
      this.notify("notifications/initialized", {});
      return this;
    } catch (err) {
      await this.aclose();
      throw err;
    }
  }

  private onData(chunk: string): void {
    const MAX_MCP_BUFFER_CHARS = 16 * 1024 * 1024;
    this.buffer += chunk;
    if (this.buffer.length > MAX_MCP_BUFFER_CHARS && !this.buffer.includes("\n")) {
      const err = new Error("MCP stdout line exceeded 16 MiB limit");
      this.buffer = "";
      for (const [, p] of this.pending) {
        clearTimeout(p.timer);
        p.reject(err);
      }
      this.pending.clear();
      return;
    }
    let nl = this.buffer.indexOf("\n");
    while (nl >= 0) {
      const line = this.buffer.slice(0, nl).trim();
      this.buffer = this.buffer.slice(nl + 1);
      nl = this.buffer.indexOf("\n");
      if (!line) continue;
      let msg: Record<string, unknown>;
      try {
        msg = JSON.parse(line) as Record<string, unknown>;
      } catch {
        continue;
      }
      // Distinguish server-initiated JSON-RPC requests/notifications (`method` present) from
      // responses to our outgoing requests so a server request with `id: 1` never collides with
      // our pending client request #1.
      if (typeof msg.method === "string") {
        if (msg.id !== undefined && msg.id !== null && this.child && !this.child.stdin.destroyed) {
          const reply = `${JSON.stringify({
            jsonrpc: "2.0",
            id: msg.id,
            error: { code: -32601, message: `Method not supported by client: ${msg.method}` },
          })}\n`;
          try {
            this.child.stdin.write(reply, () => {});
          } catch {
            // ignore broken pipe
          }
        }
        continue;
      }
      if (typeof msg.id === "number") {
        const slot = this.pending.get(msg.id);
        if (!slot) continue;
        this.pending.delete(msg.id);
        clearTimeout(slot.timer);
        if (msg.error && typeof msg.error === "object") {
          const errObj = msg.error as Record<string, unknown>;
          slot.reject(
            new Error(`MCP RPC error ${String(errObj.code ?? "")}: ${String(errObj.message ?? "")}`),
          );
        } else {
          slot.resolve(msg.result);
        }
      }
    }
  }

  private notify(method: string, params: Record<string, unknown>): void {
    if (!this.child) throw new Error("MCP client is not connected");
    this.child.stdin.write(`${JSON.stringify({ jsonrpc: "2.0", method, params })}\n`, () => {});
  }

  private request(method: string, params: Record<string, unknown>): Promise<unknown> {
    if (!this.child) return Promise.reject(new Error("MCP client is not connected"));
    const id = this.nextId++;
    const payload = `${JSON.stringify({ jsonrpc: "2.0", id, method, params })}\n`;
    return new Promise<unknown>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`MCP request ${method} timed out after ${this.requestTimeoutMs}ms`));
      }, this.requestTimeoutMs);
      this.pending.set(id, { resolve, reject, timer });
      this.child!.stdin.write(payload, (err) => {
        if (err) {
          this.pending.delete(id);
          clearTimeout(timer);
          reject(err);
        }
      });
    });
  }

  async listTools(): Promise<McpToolSpec[]> {
    const allTools: McpToolSpec[] = [];
    let cursor: string | undefined;
    const seenCursors = new Set<string>();
    for (let page = 0; page < 50; page++) {
      const params: Record<string, unknown> = cursor ? { cursor } : {};
      const res = (await this.request("tools/list", params)) as Record<string, unknown> | undefined;
      const tools = Array.isArray(res?.tools) ? (res.tools as Record<string, unknown>[]) : [];
      for (const t of tools) {
        allTools.push({
          name: String(t.name ?? ""),
          description: typeof t.description === "string" ? t.description : "",
          inputSchema:
            t.inputSchema && typeof t.inputSchema === "object" && !Array.isArray(t.inputSchema)
              ? (t.inputSchema as Record<string, unknown>)
              : { type: "object", properties: {} },
        });
      }
      const next =
        typeof res?.nextCursor === "string" && res.nextCursor.trim() ? res.nextCursor.trim() : undefined;
      if (!next || seenCursors.has(next)) break;
      seenCursors.add(next);
      cursor = next;
    }
    return allTools;
  }

  async callTool(name: string, argumentsObj: Record<string, unknown>): Promise<string> {
    const res = (await this.request("tools/call", {
      name,
      arguments: argumentsObj,
    })) as Record<string, unknown> | undefined;
    const text = contentToText(res?.content);
    if (res?.isError === true) {
      throw new Error(text || `MCP tool '${name}' returned isError=true`);
    }
    return text;
  }

  async aclose(): Promise<void> {
    const child = this.child;
    this.child = null;
    for (const [, p] of this.pending) {
      clearTimeout(p.timer);
      p.reject(new Error("MCP client closed"));
    }
    this.pending.clear();
    if (!child) return;
    try {
      child.stdin.end();
    } catch {
      // ignore
    }
    const signalTree = (sig: NodeJS.Signals): void => {
      if (process.platform !== "win32" && typeof child.pid === "number" && child.pid > 0) {
        try {
          process.kill(-child.pid, sig);
          return;
        } catch {
          // Process group may already have exited; fall back to direct kill.
        }
      }
      try {
        child.kill(sig);
      } catch {
        // ignore
      }
    };
    if (child.exitCode === null && child.signalCode === null && !child.killed) {
      signalTree("SIGTERM");
      await new Promise<void>((resolve) => {
        const timer = setTimeout(() => {
          if (child.exitCode === null && child.signalCode === null) signalTree("SIGKILL");
          resolve();
        }, 1500);
        child.once("exit", () => {
          clearTimeout(timer);
          resolve();
        });
      });
    }
  }
}
