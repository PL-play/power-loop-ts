import { deflateSync } from "node:zlib";
import { parseStructured, StructuredOutputSpec } from "../core/structured.js";
import { createLlmServiceFromConfig, type LLMProviderConfig } from "./provider.js";
import { LLMRequest, type LLMResponse, type LLMService } from "./types.js";

export const ALL_CHECKS = ["image_input", "json_schema", "tools", "thinking"] as const;
export type ProbeCheckName = (typeof ALL_CHECKS)[number];

export const PROBE_MAX_TOKENS = 2048;
const EVIDENCE_CHARS = 60;

export const ERROR_KINDS = [
  "balance",
  "auth",
  "forbidden",
  "model_missing",
  "rate_limited",
  "server",
  "timeout",
  "network",
  "empty",
  "unknown",
] as const;
export type ProbeErrorKind = (typeof ERROR_KINDS)[number];

export const BLOCKING_ERROR_KINDS: ReadonlySet<ProbeErrorKind> = new Set([
  "balance",
  "auth",
  "forbidden",
  "model_missing",
]);

interface ColourDef {
  readonly zh: string;
  readonly en: readonly string[];
  readonly rgb: readonly [number, number, number];
}

const COLOURS: readonly ColourDef[] = [
  { zh: "红", en: ["red"], rgb: [220, 30, 30] },
  { zh: "绿", en: ["green"], rgb: [30, 160, 60] },
  { zh: "蓝", en: ["blue"], rgb: [30, 90, 220] },
  { zh: "黄", en: ["yellow"], rgb: [240, 200, 20] },
  { zh: "黑", en: ["black"], rgb: [15, 15, 15] },
  { zh: "紫", en: ["purple", "violet"], rgb: [130, 40, 170] },
];

export type CheckStatus = "yes" | "no" | "inconclusive";

export interface CheckResultInit {
  name: string;
  status: CheckStatus;
  evidence?: string;
  latencyMs?: number | null;
  usage?: Record<string, number>;
  errorKind?: ProbeErrorKind | null;
}

export class CheckResult {
  readonly name: string;
  readonly status: CheckStatus;
  readonly evidence: string;
  readonly latencyMs: number | null;
  readonly usage: Record<string, number>;
  readonly errorKind: ProbeErrorKind | null;

  constructor(init: CheckResultInit) {
    this.name = init.name;
    this.status = init.status;
    this.evidence = init.evidence ?? "";
    this.latencyMs = init.latencyMs ?? null;
    this.usage = { ...(init.usage ?? {}) };
    this.errorKind = init.errorKind ?? null;
    Object.freeze(this);
  }

  toDict(): Record<string, unknown> {
    return {
      name: this.name,
      status: this.status,
      evidence: this.evidence,
      latency_ms: this.latencyMs,
      usage: { ...this.usage },
      error_kind: this.errorKind,
    };
  }
}

export class CapabilityReport {
  readonly model: string;
  readonly checks: Record<string, CheckResult>;

  constructor(model: string, checks: Record<string, CheckResult>) {
    this.model = model;
    this.checks = { ...checks };
    Object.freeze(this);
  }

  capabilities(): Record<string, boolean> {
    const out: Record<string, boolean> = {};
    const img = this.checks.image_input;
    if (img && (img.status === "yes" || img.status === "no")) {
      out.supports_image_input = img.status === "yes";
    }
    const js = this.checks.json_schema;
    if (js && (js.status === "yes" || js.status === "no")) {
      out.supports_json_schema = js.status === "yes";
    }
    return out;
  }

  toDict(): Record<string, unknown> {
    const checks: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(this.checks)) {
      checks[k] = v.toDict();
    }
    return { model: this.model, checks };
  }
}

// CRC32 table for pure-Node PNG generation (zero external image dependencies)
const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(buf: Buffer): number {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = CRC_TABLE[(c ^ buf[i]!) & 0xff]! ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(tag: string, data: Buffer): Buffer {
  const tagBuf = Buffer.from(tag, "ascii");
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const crcInput = Buffer.concat([tagBuf, data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(crcInput), 0);
  return Buffer.concat([len, tagBuf, data, crc]);
}

/** Generate a minimal valid 64x64 RGB PNG with `left` colour on the left half and `right` on the right half. */
export function twoColourPng(
  left: readonly [number, number, number],
  right: readonly [number, number, number],
  size = 64,
): Buffer {
  const half = Math.floor(size / 2);
  const rowLen = 1 + size * 3;
  const raw = Buffer.alloc(rowLen * size);
  for (let y = 0; y < size; y++) {
    const rowOff = y * rowLen;
    raw[rowOff] = 0; // filter type None
    for (let x = 0; x < size; x++) {
      const col = x < half ? left : right;
      const off = rowOff + 1 + x * 3;
      raw[off] = col[0];
      raw[off + 1] = col[1];
      raw[off + 2] = col[2];
    }
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(size, 0);
  ihdr.writeUInt32BE(size, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 2; // color type RGB
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    pngChunk("IHDR", ihdr),
    pngChunk("IDAT", deflateSync(raw, { level: 9 })),
    pngChunk("IEND", Buffer.alloc(0)),
  ]);
}

const SECRETISH_RE = /(sk|key|token)[-_][A-Za-z0-9_-]{6,}/gi;

function evidence(text: string, secret = "", limit = EVIDENCE_CHARS): string {
  let out = text.replace(/\s+/g, " ").trim();
  if (secret) {
    out = out.split(secret).join("***");
  }
  return out.replace(SECRETISH_RE, "$1-***").slice(0, limit);
}

function extractUsage(resp: LLMResponse): Record<string, number> {
  const u = resp.tokenUsage;
  const out: Record<string, number> = {};
  if (typeof u.prompt_tokens === "number") out.prompt_tokens = u.prompt_tokens;
  if (typeof u.completion_tokens === "number") out.completion_tokens = u.completion_tokens;
  if (typeof u.total_tokens === "number") out.total_tokens = u.total_tokens;
  return out;
}

const BLOCKING_TEXT: readonly (readonly [ProbeErrorKind, RegExp])[] = [
  [
    "balance",
    /insufficient[ _]balance|insufficient[ _]quota|exceeded your current quota|exceeded[ _]current[ _]quota|billing details|billing[ _]not[ _]active|credit balance|payment required|arrearage|account is in good standing|余额|欠费|billing hard limit/i,
  ],
  [
    "auth",
    /invalid[ _]api[ _]key|incorrect api key|api[ _]key not valid|authentication|unauthorized|invalid token/i,
  ],
  ["forbidden", /permission denied|forbidden|access denied/i],
  [
    "model_missing",
    /model[ _]not[ _]found|model\b(?:[^.\n]|\.(?=\S)){0,80}?does not exist|model[ _]not[ _]exist|no such model|unknown model|model names are[\s\S]*you passed/i,
  ],
];

function extractStatus(err: unknown): number | null {
  if (!err || typeof err !== "object") return null;
  const e = err as Record<string, unknown>;
  if (typeof e.statusCode === "number") return e.statusCode;
  if (typeof e.status === "number") return e.status;
  if (e.lastError && typeof e.lastError === "object") {
    const inner = e.lastError as Record<string, unknown>;
    if (typeof inner.status === "number") return inner.status;
    if (typeof inner.statusCode === "number") return inner.statusCode;
  }
  return null;
}

function providerMessage(err: unknown): string {
  if (err && typeof err === "object") {
    const e = err as Record<string, unknown>;
    const body =
      typeof e.body === "string"
        ? e.body
        : e.lastError && typeof (e.lastError as Record<string, unknown>).body === "string"
          ? String((e.lastError as Record<string, unknown>).body)
          : null;
    if (body) {
      try {
        const parsed = JSON.parse(body) as Record<string, unknown>;
        const inner =
          parsed.error && typeof parsed.error === "object"
            ? (parsed.error as Record<string, unknown>)
            : parsed;
        if (typeof inner.message === "string" && inner.message.trim()) {
          return inner.message.trim();
        }
      } catch {
        // non-JSON body
      }
      return body.trim();
    }
    if (typeof e.message === "string" && e.message.trim()) return e.message.trim();
  }
  return String(err);
}

function withoutModel(text: string, model: string): string {
  let out = text;
  const leaf = model.includes("/") ? model.slice(model.lastIndexOf("/") + 1) : model;
  for (const name of [model, leaf]) {
    if (!name) continue;
    const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    out = out.replace(new RegExp(escaped, "gi"), " ");
  }
  return out;
}

export function classifyProbeError(
  err: unknown,
  options: { about: readonly string[]; secret?: string; model?: string },
): { status: CheckStatus; evidence: string; errorKind: ProbeErrorKind | null } {
  const code = extractStatus(err);
  const msg = providerMessage(err);
  const errName = err instanceof Error ? err.name : typeof err;
  const ev = evidence(`${code ?? errName}: ${msg}`, options.secret ?? "");
  const fullText = `${msg}\n${String(err)}`;

  for (const [kind, pattern] of BLOCKING_TEXT) {
    if (pattern.test(fullText)) {
      return { status: "inconclusive", evidence: ev, errorKind: kind };
    }
  }
  if (code === 402) return { status: "inconclusive", evidence: ev, errorKind: "balance" };
  if (code === 401) return { status: "inconclusive", evidence: ev, errorKind: "auth" };

  if (code !== null && code >= 400 && code < 500 && code !== 408 && code !== 409 && code !== 429) {
    const low = withoutModel(msg, options.model ?? "").toLowerCase();
    if (options.about.some((w) => low.includes(w))) {
      return { status: "no", evidence: ev, errorKind: null };
    }
  }

  if (code === 403) return { status: "inconclusive", evidence: ev, errorKind: "forbidden" };
  if (code === 404) return { status: "inconclusive", evidence: ev, errorKind: "model_missing" };
  if (code === 429) return { status: "inconclusive", evidence: ev, errorKind: "rate_limited" };
  if (code !== null && code >= 500 && code < 600) {
    return { status: "inconclusive", evidence: ev, errorKind: "server" };
  }
  if (
    code === 408 ||
    (err instanceof Error &&
      (err.name === "LLMTimeout" || err.name === "TimeoutError" || /timeout/i.test(err.message)))
  ) {
    return { status: "inconclusive", evidence: ev, errorKind: "timeout" };
  }
  if (err instanceof TypeError || /ECONN|ENOTFOUND|network|fetch failed/i.test(fullText)) {
    return { status: "inconclusive", evidence: ev, errorKind: "network" };
  }
  return { status: "inconclusive", evidence: ev, errorKind: "unknown" };
}

async function callWithTimeout(
  make: (caps: Record<string, boolean>) => LLMService,
  caps: Record<string, boolean>,
  request: LLMRequest,
  timeoutS: number,
): Promise<{ resp: LLMResponse; latencyMs: number }> {
  const svc = make(caps);
  const t0 = Date.now();
  const controller = new AbortController();
  const timeoutMs = Math.max(100, Math.trunc(timeoutS * 1000));
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeoutPromise = new Promise<never>((_resolve, reject) => {
    timer = setTimeout(() => {
      const err = new Error("timeout");
      err.name = "TimeoutError";
      controller.abort(err);
      reject(err);
    }, timeoutMs);
  });
  try {
    const req = new LLMRequest({
      messages: request.messages,
      systemPrompt: request.systemPrompt,
      model: request.model,
      temperature: request.temperature,
      maxTokens: request.maxTokens,
      tools: request.tools,
      responseFormat: request.responseFormat,
      signal: controller.signal,
    });
    const callPromise = svc.complete(req);
    callPromise.catch(() => {});
    const resp = await Promise.race([callPromise, timeoutPromise]);
    return { resp, latencyMs: Date.now() - t0 };
  } finally {
    if (timer !== undefined) clearTimeout(timer);
    await svc.close().catch(() => {});
  }
}

function firstHit(text: string, words: readonly string[]): number {
  let best = -1;
  for (const w of words) {
    const idx = text.indexOf(w);
    if (idx >= 0 && (best < 0 || idx < best)) best = idx;
  }
  return best;
}

export async function probeCapabilities(
  config: LLMProviderConfig,
  options: {
    checks?: readonly ProbeCheckName[];
    timeoutS?: number;
    serviceFactory?: (cfg: LLMProviderConfig) => LLMService;
  } = {},
): Promise<CapabilityReport> {
  const checks = options.checks ?? ALL_CHECKS;
  const unknown = checks.filter((c) => !(ALL_CHECKS as readonly string[]).includes(c));
  if (unknown.length > 0) {
    throw new Error(`unknown probe checks: ${JSON.stringify(unknown)}`);
  }
  const timeoutS = options.timeoutS ?? 30.0;
  const factory = options.serviceFactory ?? createLlmServiceFromConfig;
  const secret = config.apiKey;
  const model = config.model;
  const protocol = config.provider.trim().toLowerCase();

  const make = (caps: Record<string, boolean>): LLMService =>
    factory(
      config.withOverrides({
        capabilities: {
          supportsImageInput: caps.supports_image_input,
          supportsJsonSchema: caps.supports_json_schema,
        },
        maxRetries: 0,
        maxTokens: PROBE_MAX_TOKENS,
        temperature: 0.0,
      }),
    );

  const entries = await Promise.all(
    checks.map(async (check): Promise<[string, CheckResult]> => {
      if (check === "image_input") {
        const idxA = Math.floor(Math.random() * COLOURS.length);
        const idxB = (idxA + 1 + Math.floor(Math.random() * (COLOURS.length - 1))) % COLOURS.length;
        const left = COLOURS[idxA]!;
        const right = COLOURS[idxB]!;
        const dataUrl = `data:image/png;base64,${twoColourPng(left.rgb, right.rgb).toString("base64")}`;
        const req = new LLMRequest({
          messages: [
            {
              role: "user",
              content: [
                {
                  type: "text",
                  text: "这张图的左半边和右半边各是什么颜色？按「左：颜色，右：颜色」回答，只写颜色名。",
                },
                { type: "image_url", image_url: { url: dataUrl } },
              ],
            },
          ],
          maxTokens: PROBE_MAX_TOKENS,
          temperature: 0.0,
        });
        const t0 = Date.now();
        try {
          const { resp, latencyMs } = await callWithTimeout(
            make,
            { supports_image_input: true },
            req,
            timeoutS,
          );
          const ans = (resp.contentText || resp.rawText || "").trim();
          const expected = `（应为 左${left.zh} 右${right.zh}）`;
          if (!ans) {
            return [
              check,
              new CheckResult({
                name: check,
                status: "inconclusive",
                evidence: `empty reply${expected}`,
                latencyMs,
                usage: extractUsage(resp),
                errorKind: "empty",
              }),
            ];
          }
          const lower = ans.toLowerCase();
          const li = firstHit(lower, [left.zh, ...left.en]);
          const ri = firstHit(lower, [right.zh, ...right.en]);
          const status: CheckStatus = li >= 0 && ri > li ? "yes" : "no";
          return [
            check,
            new CheckResult({
              name: check,
              status,
              evidence: evidence(ans, secret) + expected,
              latencyMs,
              usage: extractUsage(resp),
            }),
          ];
        } catch (err) {
          const cls = classifyProbeError(err, {
            about: ["image", "vision", "multimodal", "image_url"],
            secret,
            model,
          });
          return [
            check,
            new CheckResult({
              name: check,
              status: cls.status,
              evidence: cls.evidence,
              latencyMs: Date.now() - t0,
              errorKind: cls.errorKind,
            }),
          ];
        }
      }

      if (check === "json_schema") {
        if (protocol === "anthropic" || protocol === "claude" || protocol === "dashscope-anthropic") {
          return [
            check,
            new CheckResult({
              name: check,
              status: "no",
              evidence: "anthropic protocol has no native json_schema",
            }),
          ];
        }
        const schema = {
          type: "object",
          properties: { n: { type: "integer" } },
          required: ["n"],
          additionalProperties: false,
        };
        const req = new LLMRequest({
          messages: [{ role: "user", content: "What is 2 + 3? Put the result in n." }],
          responseFormat: new StructuredOutputSpec({ name: "Probe", schema }).toOpenAIResponseFormat(),
          maxTokens: PROBE_MAX_TOKENS,
          temperature: 0.0,
        });
        const t0 = Date.now();
        try {
          const { resp, latencyMs } = await callWithTimeout(
            make,
            { supports_json_schema: true },
            req,
            timeoutS,
          );
          const text = (resp.contentText || resp.rawText || "").trim();
          if (!text) {
            return [
              check,
              new CheckResult({
                name: check,
                status: "inconclusive",
                evidence: "empty reply",
                latencyMs,
                usage: extractUsage(resp),
                errorKind: "empty",
              }),
            ];
          }
          let ok = false;
          try {
            const obj = parseStructured(text, { schema });
            ok = Number.isInteger(obj.n);
          } catch {
            ok = false;
          }
          return [
            check,
            new CheckResult({
              name: check,
              status: ok ? "yes" : "no",
              evidence: evidence(text, secret),
              latencyMs,
              usage: extractUsage(resp),
            }),
          ];
        } catch (err) {
          const cls = classifyProbeError(err, {
            about: ["response_format", "json_schema", "json schema", "structured"],
            secret,
            model,
          });
          return [
            check,
            new CheckResult({
              name: check,
              status: cls.status,
              evidence: cls.evidence,
              latencyMs: Date.now() - t0,
              errorKind: cls.errorKind,
            }),
          ];
        }
      }

      if (check === "tools") {
        const req = new LLMRequest({
          messages: [{ role: "user", content: "Call get_probe_code to fetch the probe code." }],
          tools: [
            {
              type: "function",
              function: {
                name: "get_probe_code",
                description: "Return the probe code. Call it whenever the probe code is requested.",
                parameters: { type: "object", properties: {} },
              },
            },
          ],
          maxTokens: PROBE_MAX_TOKENS,
          temperature: 0.0,
        });
        const t0 = Date.now();
        try {
          const { resp, latencyMs } = await callWithTimeout(make, {}, req, timeoutS);
          const calls = resp.getToolCalls();
          if (calls.length > 0) {
            const names = calls.map((c) => c.function.name).join(", ");
            return [
              check,
              new CheckResult({
                name: check,
                status: "yes",
                evidence: evidence(`called ${names}`),
                latencyMs,
                usage: extractUsage(resp),
              }),
            ];
          }
          const text = (resp.contentText || resp.rawText || "").trim();
          if (!text) {
            return [
              check,
              new CheckResult({
                name: check,
                status: "inconclusive",
                evidence: "empty reply",
                latencyMs,
                usage: extractUsage(resp),
                errorKind: "empty",
              }),
            ];
          }
          return [
            check,
            new CheckResult({
              name: check,
              status: "inconclusive",
              evidence: evidence(`no call: ${text}`, secret),
              latencyMs,
              usage: extractUsage(resp),
            }),
          ];
        } catch (err) {
          const cls = classifyProbeError(err, { about: ["tool", "function"], secret, model });
          return [
            check,
            new CheckResult({
              name: check,
              status: cls.status,
              evidence: cls.evidence,
              latencyMs: Date.now() - t0,
              errorKind: cls.errorKind,
            }),
          ];
        }
      }

      // thinking check
      const req = new LLMRequest({
        messages: [{ role: "user", content: "What is 17 * 3? Reply with just the number." }],
        maxTokens: PROBE_MAX_TOKENS,
        temperature: 0.0,
      });
      const t0 = Date.now();
      try {
        const { resp, latencyMs } = await callWithTimeout(make, {}, req, timeoutS);
        const think = (resp.think || "").trim();
        const text = (resp.contentText || resp.rawText || "").trim();
        if (think) {
          return [
            check,
            new CheckResult({
              name: check,
              status: "yes",
              evidence: evidence(`${think.length} chars of reasoning`),
              latencyMs,
              usage: extractUsage(resp),
            }),
          ];
        }
        if (!text) {
          return [
            check,
            new CheckResult({
              name: check,
              status: "inconclusive",
              evidence: "empty reply",
              latencyMs,
              usage: extractUsage(resp),
              errorKind: "empty",
            }),
          ];
        }
        return [
          check,
          new CheckResult({
            name: check,
            status: "no",
            evidence: evidence(text, secret),
            latencyMs,
            usage: extractUsage(resp),
          }),
        ];
      } catch (err) {
        const cls = classifyProbeError(err, { about: [], secret, model });
        return [
          check,
          new CheckResult({
            name: check,
            status: cls.status,
            evidence: cls.evidence,
            latencyMs: Date.now() - t0,
            errorKind: cls.errorKind,
          }),
        ];
      }
    }),
  );

  return new CapabilityReport(model, Object.fromEntries(entries));
}

const CTX_FILL_SHARE = 0.95;
const CTX_ACCEPTED_SHARE = 0.9;
const CTX_CALIBRATION_UNITS = 400;
const CTX_UNIT = "上下文长度验证 context length check 0123456789. ";
const CTX_LENGTH_WORDS = [
  "context",
  "too long",
  "too many tokens",
  "maximum",
  "length",
  "exceed",
  "上下文",
  "超出",
  "过长",
];

export async function verifyContextWindow(
  config: LLMProviderConfig,
  declared: number,
  options: {
    serviceFactory?: (cfg: LLMProviderConfig) => LLMService;
    timeoutS?: number;
  } = {},
): Promise<CheckResult> {
  const factory = options.serviceFactory ?? createLlmServiceFromConfig;
  const cfg = config.withOverrides({
    maxRetries: 0,
    maxTokens: 64,
    temperature: 0.0,
    timeoutS: options.timeoutS ?? 600.0,
  });
  const secret = config.apiKey;
  const model = config.model;
  const usage: Record<string, number> = {};
  const addUsage = (resp: LLMResponse): void => {
    for (const [k, v] of Object.entries(extractUsage(resp))) {
      usage[k] = (usage[k] ?? 0) + v;
    }
  };
  const makeReq = (units: number): LLMRequest =>
    new LLMRequest({
      messages: [{ role: "user", content: `${CTX_UNIT.repeat(units)}\n\n以上是填充文本，只回复 OK。` }],
      maxTokens: 64,
      temperature: 0.0,
    });
  const callOnce = async (req: LLMRequest): Promise<LLMResponse> => {
    const svc = factory(cfg);
    try {
      return await svc.complete(req);
    } finally {
      await svc.close().catch(() => {});
    }
  };

  const target = Math.floor(declared * CTX_FILL_SHARE);
  const t0 = Date.now();
  const done = (status: CheckStatus, ev: string, errorKind: ProbeErrorKind | null = null): CheckResult =>
    new CheckResult({
      name: "context_window",
      status,
      evidence: ev.slice(0, 300),
      latencyMs: Date.now() - t0,
      usage,
      errorKind,
    });

  let stage = "calibration";
  let resp: LLMResponse;
  try {
    const cal = await callOnce(makeReq(CTX_CALIBRATION_UNITS));
    addUsage(cal);
    const measured = cal.tokenUsage.prompt_tokens;
    if (measured === null || !Number.isInteger(measured) || measured <= 0) {
      return done("inconclusive", "provider returned no prompt_tokens during calibration", "empty");
    }
    const units = Math.max(CTX_CALIBRATION_UNITS, Math.floor((CTX_CALIBRATION_UNITS * target) / measured));
    stage = `fill ${declared}`;
    resp = await callOnce(makeReq(units));
    addUsage(resp);
  } catch (err) {
    const cls = classifyProbeError(err, { about: CTX_LENGTH_WORDS, secret, model });
    let status = cls.status;
    let kind = cls.errorKind;
    if (status === "no" && stage === "calibration") {
      status = "inconclusive";
      kind = "unknown";
    }
    return done(status, `${stage}: ${cls.evidence}`, kind);
  }

  const sent = resp.tokenUsage.prompt_tokens;
  if (sent === null || !Number.isInteger(sent) || sent <= 0) {
    return done("inconclusive", "long request accepted but provider returned no prompt_tokens", "empty");
  }
  if (sent < target * CTX_ACCEPTED_SHARE) {
    return done("inconclusive", `target ~${target} tokens, provider counted only ${sent}`, "unknown");
  }
  return done("yes", `declared ${declared}: accepted ${sent} tokens`);
}
