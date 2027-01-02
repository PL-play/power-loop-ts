import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  AnthropicChatClient,
  type AttachmentReader,
  buildSkillSection,
  buildSkillSectionAsync,
  clearFileReadState,
  createAttachmentRef,
  createDefaultToolRegistry,
  createTrustedActor,
  type DirEntry,
  drainQueuedImages,
  ensureTaskSchema,
  type FileBackend,
  type FileStat,
  LLMProviderConfig,
  LLMRequest,
  LLMResponse,
  type LLMService,
  type LLMStreamChunk,
  LocalFileBackend,
  lexicalResolveTarget,
  ModelCapabilities,
  OpenAICompatibleChatClient,
  prepareAttachmentAsync,
  prepareWorkflow,
  RegistryRuntimeFactory,
  type ResolvedFileTarget,
  Runtime,
  RuntimeEnv,
  recall,
  registerSkillTools,
  renderMessageContentAsync,
  runApplyPatch,
  runEdit,
  runGlob,
  runGrep,
  runLoadSkill,
  runRead,
  runViewImage,
  runWithRuntimeEnv,
  runWithToolRuntimeContext,
  runWrite,
  SessionLeaseLost,
  SessionStore,
  SqliteDatabase,
  safePath,
  sha256Canonical,
  ToolRegistry,
  validateRuntimeDescriptor,
} from "../../src/index.js";

const MAX_ATTACHMENT_BYTES = 20 * 1024 * 1024;

/**
 * Pure in-memory diskless FileBackend backed by a Map keyed by `${rootKind}:${relPath}`.
 * Never touches `node:fs`; logical roots point to paths that do NOT exist on disk.
 */
class MemoryFileBackend implements FileBackend {
  readonly files = new Map<string, { data: Buffer; mtimeNs: bigint; mode: number }>();
  readonly dirs = new Set<string>(["workspace:", "skills:", "readonly:"]);
  readonly nonRegular = new Set<string>();
  private tick = 1_000_000_000n;
  public globPushdownCalls = 0;
  public grepPushdownCalls = 0;

  constructor(opts: { enablePushdown?: boolean } = {}) {
    if (!opts.enablePushdown) {
      this.glob = undefined;
      this.grep = undefined;
    }
  }

  private key(target: ResolvedFileTarget): string {
    return `${target.rootKind}:${target.relPath}`;
  }

  private nextMtime(): bigint {
    this.tick += 1_000_000n;
    return this.tick;
  }

  seedFile(rootKind: ResolvedFileTarget["rootKind"], relPath: string, data: string | Buffer): void {
    const clean = relPath.replace(/^\/+|\/+$/g, "");
    const parts = clean.split("/");
    for (let i = 1; i < parts.length; i++) {
      this.dirs.add(`${rootKind}:${parts.slice(0, i).join("/")}`);
    }
    const buf = typeof data === "string" ? Buffer.from(data, "utf8") : Buffer.from(data);
    this.files.set(`${rootKind}:${clean}`, { data: buf, mtimeNs: this.nextMtime(), mode: 0o644 });
  }

  seedNonRegular(rootKind: ResolvedFileTarget["rootKind"], relPath: string): void {
    const clean = relPath.replace(/^\/+|\/+$/g, "");
    this.nonRegular.add(`${rootKind}:${clean}`);
  }

  resolveTarget(rawPath: string, env: RuntimeEnv, access: "read" | "write"): ResolvedFileTarget {
    return lexicalResolveTarget(rawPath, env, access);
  }

  async readBytes(
    target: ResolvedFileTarget,
    opts?: { offset?: number; maxBytes?: number },
  ): Promise<Uint8Array> {
    const entry = this.files.get(this.key(target));
    if (!entry) {
      const err = new Error(`ENOENT: ${target.relPath}`) as NodeJS.ErrnoException;
      err.code = "ENOENT";
      throw err;
    }
    const start = opts?.offset ?? 0;
    const slice = start > 0 ? entry.data.subarray(start) : entry.data;
    if (opts?.maxBytes !== undefined) {
      return Buffer.from(slice.subarray(0, Math.max(0, opts.maxBytes)));
    }
    return Buffer.from(slice);
  }

  async writeBytes(
    target: ResolvedFileTarget,
    data: Uint8Array,
    opts?: { mode?: number; mkdirp?: boolean },
  ): Promise<void> {
    if (target.rootKind === "readonly") {
      throw new Error("read-only target");
    }
    if (opts?.mkdirp !== false) {
      const parts = target.relPath.split("/").filter(Boolean);
      for (let i = 1; i < parts.length; i++) {
        this.dirs.add(`${target.rootKind}:${parts.slice(0, i).join("/")}`);
      }
    }
    this.files.set(this.key(target), {
      data: Buffer.from(data),
      mtimeNs: this.nextMtime(),
      mode: opts?.mode ?? 0o644,
    });
  }

  async appendBytes(
    target: ResolvedFileTarget,
    data: Uint8Array,
    opts?: { mkdirp?: boolean },
  ): Promise<void> {
    const existing = this.files.get(this.key(target));
    const merged = existing ? Buffer.concat([existing.data, Buffer.from(data)]) : Buffer.from(data);
    await this.writeBytes(target, merged, { mkdirp: opts?.mkdirp ?? true });
  }

  async stat(target: ResolvedFileTarget): Promise<FileStat | null> {
    const k = this.key(target);
    if (this.nonRegular.has(k)) {
      return {
        isFile: false,
        isDirectory: false,
        isSymbolicLink: false,
        size: 0,
        mtimeMs: Number(this.tick / 1_000_000n),
        mtimeNs: this.tick,
        mode: 0o010644,
      };
    }
    const f = this.files.get(k);
    if (f) {
      return {
        isFile: true,
        isDirectory: false,
        isSymbolicLink: false,
        size: f.data.length,
        mtimeMs: Number(f.mtimeNs / 1_000_000n),
        mtimeNs: f.mtimeNs,
        mode: f.mode,
      };
    }
    if (this.dirs.has(k)) {
      return {
        isFile: false,
        isDirectory: true,
        isSymbolicLink: false,
        size: 0,
        mtimeMs: Number(this.tick / 1_000_000n),
        mtimeNs: this.tick,
        mode: 0o755,
      };
    }
    return null;
  }

  async lstat(target: ResolvedFileTarget): Promise<FileStat | null> {
    return this.stat(target);
  }

  async readdir(target: ResolvedFileTarget): Promise<DirEntry[]> {
    const prefix = target.relPath ? `${target.relPath}/` : "";
    const rootPrefix = `${target.rootKind}:`;
    const seen = new Map<string, DirEntry>();
    for (const k of this.dirs) {
      if (!k.startsWith(rootPrefix)) continue;
      const rel = k.slice(rootPrefix.length);
      if (!rel || !rel.startsWith(prefix)) continue;
      const rest = rel.slice(prefix.length);
      if (!rest || rest.includes("/")) continue;
      seen.set(rest, { name: rest, isFile: false, isDirectory: true, isSymbolicLink: false });
    }
    for (const k of this.files.keys()) {
      if (!k.startsWith(rootPrefix)) continue;
      const rel = k.slice(rootPrefix.length);
      if (!rel.startsWith(prefix)) continue;
      const rest = rel.slice(prefix.length);
      if (!rest || rest.includes("/")) continue;
      seen.set(rest, { name: rest, isFile: true, isDirectory: false, isSymbolicLink: false });
    }
    return [...seen.values()].sort((a, b) => a.name.localeCompare(b.name));
  }

  async mkdir(target: ResolvedFileTarget): Promise<void> {
    const parts = target.relPath.split("/").filter(Boolean);
    for (let i = 1; i <= parts.length; i++) {
      this.dirs.add(`${target.rootKind}:${parts.slice(0, i).join("/")}`);
    }
  }

  async rm(target: ResolvedFileTarget, opts?: { recursive?: boolean; force?: boolean }): Promise<void> {
    const k = this.key(target);
    this.files.delete(k);
    if (opts?.recursive) {
      const pfx = `${k}/`;
      for (const fk of [...this.files.keys()]) {
        if (fk.startsWith(pfx)) this.files.delete(fk);
      }
      for (const dk of [...this.dirs]) {
        if (dk === k || dk.startsWith(pfx)) this.dirs.delete(dk);
      }
    } else {
      this.dirs.delete(k);
    }
  }

  async chmod(target: ResolvedFileTarget, mode: number): Promise<void> {
    const f = this.files.get(this.key(target));
    if (f) f.mode = mode;
  }

  glob?: FileBackend["glob"] = async (
    base: ResolvedFileTarget,
    opts: { pattern: string; limit?: number },
  ): Promise<string[]> => {
    this.globPushdownCalls += 1;
    const prefix = base.relPath ? `${base.relPath}/` : "";
    const rootPrefix = `${base.rootKind}:`;
    const out: string[] = [];
    for (const k of this.files.keys()) {
      if (!k.startsWith(rootPrefix)) continue;
      const rel = k.slice(rootPrefix.length);
      if (!rel.startsWith(prefix)) continue;
      const sub = rel.slice(prefix.length);
      if (sub.split("/").some((p) => p.startsWith("."))) continue;
      if (opts.pattern === "**/*.ts" && sub.endsWith(".ts")) out.push(sub);
    }
    return out.sort().slice(0, opts.limit ?? 100);
  };

  grep?: FileBackend["grep"] = async (
    base: ResolvedFileTarget,
    opts: {
      pattern: string;
      glob?: string;
      caseInsensitive?: boolean;
      includeHidden?: boolean;
      contextLines?: number;
      maxMatches?: number;
    },
  ): Promise<Array<{ path: string; line: number; text: string }>> => {
    this.grepPushdownCalls += 1;
    const prefix = base.relPath ? `${base.relPath}/` : "";
    const rootPrefix = `${base.rootKind}:`;
    const needle = opts.caseInsensitive ? opts.pattern.toLowerCase() : opts.pattern;
    const matches: Array<{ path: string; line: number; text: string }> = [];
    for (const [k, f] of this.files.entries()) {
      if (!k.startsWith(rootPrefix)) continue;
      const rel = k.slice(rootPrefix.length);
      if (!rel.startsWith(prefix)) continue;
      const sub = rel.slice(prefix.length);
      if (opts.glob === "*.ts" && !sub.endsWith(".ts")) continue;
      const lines = f.data.toString("utf8").split("\n");
      lines.forEach((line, idx) => {
        const hay = opts.caseInsensitive ? line.toLowerCase() : line;
        if (hay.includes(needle)) {
          matches.push({ path: sub, line: idx + 1, text: line });
        }
      });
    }
    return matches.slice(0, opts.maxMatches ?? 50);
  };
}

// Minimal valid 1x1 PNG
const TINY_PNG = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
  "base64",
);

const VIRTUAL_WS = "/virtual/nonexistent-ws-design294";
const VIRTUAL_HOME = "/virtual/nonexistent-home-design294";
const VIRTUAL_SKILLS = "/virtual/nonexistent-skills-design294";
const VIRTUAL_RO = "/virtual/nonexistent-ro-design294";

function makeDesc(
  defRef = "agent@215",
  config: Record<string, unknown> = {},
  kind: "agent" | "background" = "agent",
) {
  return validateRuntimeDescriptor({
    schema_version: 2,
    kind,
    definition_ref: defRef,
    model_profile_ref: null,
    tool_profile_ref: "tools@215",
    hook_profile_ref: "hooks@215",
    resource_profile_ref: "res@215",
    config,
    host_context: {},
  });
}

function scriptedLlm(
  fn: (req: LLMRequest, callIdx: number) => LLMResponse | Promise<LLMResponse>,
): LLMService {
  let n = 0;
  return {
    async complete(req: LLMRequest): Promise<LLMResponse> {
      n += 1;
      return fn(req, n);
    },
    async *stream(): AsyncIterable<LLMStreamChunk> {},
    async close(): Promise<void> {},
  };
}

async function openMemoryStore() {
  const db = SqliteDatabase.connect(":memory:");
  const { storeId } = await ensureTaskSchema(db, "pl_", { create: true });
  return new SessionStore(db, { storeId, tablePrefix: "pl_" });
}

describe("Wave 1 — Diskless FileBackend, Async Attachments & onBeforeFinal", () => {
  it("runs all file, search, skill, and view_image tools strictly via in-memory FileBackend with zero host disk paths", async () => {
    expect(fs.existsSync(VIRTUAL_WS)).toBe(false);
    expect(fs.existsSync(VIRTUAL_SKILLS)).toBe(false);
    expect(fs.existsSync(VIRTUAL_RO)).toBe(false);

    const backend = new MemoryFileBackend({ enablePushdown: false });
    backend.seedFile("readonly", "guide.md", "READONLY_GUIDE_LINE\n");
    backend.seedFile(
      "skills",
      "diskless-skill/SKILL.md",
      "---\ndescription: virtual skill\n---\nDISKLESS_SKILL_BODY\n",
    );
    backend.seedFile("workspace", "assets/icon.png", TINY_PNG);
    backend.seedNonRegular("workspace", "assets/trap.png");

    const env = new RuntimeEnv({
      workspaceDir: VIRTUAL_WS,
      homeDir: VIRTUAL_HOME,
      skillsDir: VIRTUAL_SKILLS,
      readOnlyRoots: [VIRTUAL_RO],
      fileBackend: backend,
    });

    // Lexical safePath allows workspace/readonly/home-allowlist and blocks traversal + readonly writes
    expect(safePath("src/app.ts", "rw", env)).toBe(`${VIRTUAL_WS}/src/app.ts`);
    expect(safePath(`${VIRTUAL_RO}/guide.md`, "r", env)).toBe(`${VIRTUAL_RO}/guide.md`);
    expect(() => safePath(`${VIRTUAL_RO}/guide.md`, "rw", env)).toThrow(/read-only/i);
    expect(() => safePath("../escape.txt", "r", env)).toThrow(/escapes allowed directories/i);

    clearFileReadState();
    await runWithRuntimeEnv(env, async () => {
      // write_file + read_file + dir listing + binary rejection
      expect(await runWrite({ path: "src/app.ts", content: "const x = 1;\nconst y = 2;\n" })).toContain(
        "(new file)",
      );
      expect(await runRead({ path: "src/app.ts" })).toContain("     1|const x = 1;");
      expect(await runRead({ path: "src" })).toContain("f app.ts");
      backend.seedFile("workspace", "raw.bin", Buffer.from([0x00, 0x01, 0x02, 0x03]));
      expect(await runRead({ path: "raw.bin" })).toContain("binary-looking");

      // Readonly root read ok, write rejected
      expect(await runRead({ path: `${VIRTUAL_RO}/guide.md` })).toContain("READONLY_GUIDE_LINE");
      expect(await runWrite({ path: `${VIRTUAL_RO}/guide.md`, content: "hack" })).toContain("read-only");

      // edit_file with mtimeNs external-change stale notice
      backend.seedFile("workspace", "src/app.ts", "const x = 100;\nconst y = 2;\n");
      const editRes = await runEdit({
        path: "src/app.ts",
        old_text: "const y = 2;",
        new_text: "const y = 20;",
      });
      expect(editRes).toContain("Edited src/app.ts (exact, 1 replacement)");
      expect(editRes).toContain("被改动过");

      // apply_patch multi-hunk + atomic rollback on bad hunk
      const badPatch = await runApplyPatch({
        path: "src/app.ts",
        patch: "@@ -1,2 +1,2 @@\n-const NOT_HERE = 0;\n+const x = 99;\n",
      });
      expect(badPatch).toContain("Error:");
      const goodPatch = await runApplyPatch({
        path: "src/app.ts",
        patch: "@@ -1,2 +1,2 @@\n-const x = 100;\n+const x = 200;\n const y = 20;\n",
      });
      expect(goodPatch).toContain("Patched src/app.ts (1 hunk)");
      expect(await runRead({ path: "src/app.ts" })).toContain("const x = 200;");

      // generic walker glob & grep (pushdown disabled)
      backend.seedFile("workspace", "src/.secret.ts", "const hidden = 'NEEDLE';\n");
      backend.seedFile("workspace", "src/other.ts", "const vis = 'NEEDLE';\n");
      const globOut = await runGlob({ pattern: "**/*.ts" });
      expect(globOut).toContain("src/app.ts");
      expect(globOut).toContain("src/other.ts");
      expect(globOut).not.toContain(".secret.ts");
      const grepOut = await runGrep({ pattern: "NEEDLE" });
      expect(grepOut).toContain("src/other.ts:1:");
      expect(grepOut).not.toContain(".secret.ts");

      // load_skill via FileBackend rootKind="skills"
      const skillOut = await runLoadSkill({ name: "diskless-skill" });
      expect(skillOut).toContain("DISKLESS_SKILL_BODY");
      expect(skillOut).toContain(VIRTUAL_SKILLS);

      // view_image via FileBackend stat + non-regular rejection
      await runWithToolRuntimeContext(
        { sessionId: "sess_diskless", store: null, sendIndex: 1, assistantSeq: 1, toolCallId: "tc1" },
        async () => {
          const okImg = await runViewImage({ path: "assets/icon.png" });
          expect(okImg).toContain("Image queued for your next round");
          const trapImg = await runViewImage({ path: "assets/trap.png" });
          expect(trapImg).toContain("not a regular file");
          const { durable } = drainQueuedImages("sess_diskless");
          expect(durable).toHaveLength(1);
          const blocks = durable[0]!.content as Array<{ type: string; attachment?: { path: string } }>;
          const att = blocks.find((b) => b.type === "attachment");
          expect(att?.attachment?.path).toBe(`${VIRTUAL_WS}/assets/icon.png`);
        },
      );
    });

    // Pushdown glob/grep fast path + createDefaultToolRegistry integration
    const pushdownBackend = new MemoryFileBackend({ enablePushdown: true });
    pushdownBackend.seedFile("workspace", "pkg/mod.ts", "export const token = 'PUSHDOWN_HIT';\n");
    const reg = createDefaultToolRegistry({
      include: ["read_file", "write_file", "glob", "grep"],
      workspaceDir: VIRTUAL_WS,
      fileBackend: pushdownBackend,
    });
    const gRes = String(await reg.invokeAsync("glob", { pattern: "**/*.ts" }));
    expect(gRes).toContain("pkg/mod.ts");
    expect(pushdownBackend.globPushdownCalls).toBe(1);
    const rRes = String(await reg.invokeAsync("grep", { pattern: "PUSHDOWN_HIT", include: "*.ts" }));
    expect(rRes).toContain("pkg/mod.ts:1:");
    expect(pushdownBackend.grepPushdownCalls).toBe(1);

    // Confirm zero host directories were ever created
    expect(fs.existsSync(VIRTUAL_WS)).toBe(false);
    expect(fs.existsSync(VIRTUAL_SKILLS)).toBe(false);
  });

  it("reads diskless image attachments asynchronously in prepareAttachmentAsync, OpenAICompatibleChatClient, and AnthropicChatClient", async () => {
    const backend = new MemoryFileBackend();
    backend.seedFile("workspace", "shots/pic.png", TINY_PNG);
    backend.seedFile("workspace", "shots/huge.png", Buffer.alloc(MAX_ATTACHMENT_BYTES + 10, 0x41));

    const env = new RuntimeEnv({
      workspaceDir: VIRTUAL_WS,
      fileBackend: backend,
    });
    const visionCaps = new ModelCapabilities({ model: "vision-test", supportsImageInput: true });
    const expectedB64 = TINY_PNG.toString("base64");

    // 1. Implicit lookup via RuntimeEnv.fileBackend
    await runWithRuntimeEnv(env, async () => {
      const rendered = await renderMessageContentAsync(
        [
          { type: "text", text: "inspect this" },
          {
            type: "attachment",
            attachment: {
              path: `${VIRTUAL_WS}/shots/pic.png`,
              filename: "pic.png",
              mime_type: "image/png",
              kind: "image",
              ref: "cos://shots/pic.png",
            },
          },
        ],
        "user",
        visionCaps,
      );
      expect(Array.isArray(rendered)).toBe(true);
      const parts = rendered as Record<string, unknown>[];
      expect(parts).toHaveLength(2);
      expect((parts[1]!.image_url as Record<string, string>).url).toBe(
        `data:image/png;base64,${expectedB64}`,
      );

      // Oversized attachment degrades explicitly to image-unreadable placeholder
      const huge = await prepareAttachmentAsync(
        {
          path: `${VIRTUAL_WS}/shots/huge.png`,
          filename: "huge.png",
          mime_type: "image/png",
          kind: "image",
          ref: "cos://shots/huge.png",
        },
        visionCaps,
      );
      expect(huge.strategy).toBe("image-unreadable");
    });

    // 2. Explicit attachmentReader injected via OpenAICompatibleChatClient & LLMProviderConfig
    const reader: AttachmentReader = async (ref) => {
      const target = backend.resolveTarget(ref.path, env, "read");
      const raw = await backend.readBytes(target, { maxBytes: MAX_ATTACHMENT_BYTES + 1 });
      if (raw.length > MAX_ATTACHMENT_BYTES) {
        throw new Error(`exceeds ${MAX_ATTACHMENT_BYTES}`);
      }
      return raw;
    };

    const capturedOpenAI: Record<string, unknown>[] = [];
    const openaiClient = new OpenAICompatibleChatClient({
      ...new LLMProviderConfig({
        provider: "openai",
        baseUrl: "https://mock.openai.local/v1",
        apiKey: "test-key",
        model: "gpt-4o",
        capabilities: { supportsImageInput: true },
        attachmentReader: reader,
        fetch: async (_input: string | URL | Request, init?: RequestInit) => {
          capturedOpenAI.push(JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>);
          return new Response(
            JSON.stringify({
              choices: [{ message: { content: "saw image" }, finish_reason: "stop" }],
              usage: { prompt_tokens: 10, completion_tokens: 2, total_tokens: 12 },
            }),
            { status: 200, headers: { "content-type": "application/json" } },
          );
        },
      }).toOpenAICompatible(),
      stream: false,
    });

    const imgReq = new LLMRequest({
      messages: [
        {
          role: "user",
          content: [
            { type: "text", text: "what is in this image?" },
            {
              type: "attachment",
              attachment: {
                path: `${VIRTUAL_WS}/shots/pic.png`,
                filename: "pic.png",
                mime_type: "image/png",
                kind: "image",
                ref: "virtual-ref-1",
              },
            },
          ],
        },
      ],
    });

    const oaResp = await openaiClient.complete(imgReq);
    expect(oaResp.rawText).toBe("saw image");
    expect(capturedOpenAI).toHaveLength(1);
    const oaMsgs = capturedOpenAI[0]!.messages as Array<{ role: string; content: unknown[] }>;
    const oaImgPart = oaMsgs[0]!.content[1] as { type: string; image_url: { url: string } };
    expect(oaImgPart.type).toBe("image_url");
    expect(oaImgPart.image_url.url).toBe(`data:image/png;base64,${expectedB64}`);

    // 3. Explicit attachmentReader injected via AnthropicChatClient & LLMProviderConfig
    const capturedAnthropic: Record<string, unknown>[] = [];
    const anthropicClient = new AnthropicChatClient(
      new LLMProviderConfig({
        provider: "anthropic",
        baseUrl: "https://mock.anthropic.local",
        apiKey: "test-key",
        model: "claude-3-7-sonnet",
        capabilities: { supportsImageInput: true },
        attachmentReader: reader,
        fetch: async (_input: string | URL | Request, init?: RequestInit) => {
          capturedAnthropic.push(JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>);
          const sse = [
            `event: message_start\ndata: ${JSON.stringify({ type: "message_start", message: { usage: { input_tokens: 10 } } })}\n\n`,
            `event: content_block_delta\ndata: ${JSON.stringify({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "saw claude image" } })}\n\n`,
            `event: message_delta\ndata: ${JSON.stringify({ type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 3 } })}\n\n`,
            `event: message_stop\ndata: ${JSON.stringify({ type: "message_stop" })}\n\n`,
          ].join("");
          return new Response(sse, { status: 200, headers: { "content-type": "text/event-stream" } });
        },
      }).toAnthropic(),
    );

    const antResp = await anthropicClient.complete(imgReq);
    expect(antResp.rawText).toBe("saw claude image");
    expect(capturedAnthropic).toHaveLength(1);
    const antMsgs = capturedAnthropic[0]!.messages as Array<{ role: string; content: unknown[] }>;
    const antImgPart = antMsgs[0]!.content[1] as {
      type: string;
      source: { type: string; media_type: string; data: string };
    };
    expect(antImgPart.type).toBe("image");
    expect(antImgPart.source.type).toBe("base64");
    expect(antImgPart.source.media_type).toBe("image/png");
    expect(antImgPart.source.data).toBe(expectedB64);
  });

  it("invokes ExecutionEnvironment.onBeforeFinal strictly before port.final() and before aclose(), and aborts completed commit on failure", async () => {
    const actor = createTrustedActor("t1", "u1", null);

    // Case 1: Normal completion — strict ordering: llm -> onBeforeFinal -> port.final -> aclose
    {
      const store = await openMemoryStore();
      const events: string[] = [];
      const factory = new RegistryRuntimeFactory();
      factory.register("agent@215", () => ({
        llm: scriptedLlm(() => {
          events.push("llm");
          return new LLMResponse({ rawText: "done", finishReason: "stop" });
        }),
        onBeforeFinal: async () => {
          events.push("onBeforeFinal");
        },
        aclose: async () => {
          events.push("aclose");
        },
      }));

      const rt = new Runtime({
        store,
        factory,
        nodeId: "n_obf_ok",
        timersEnabled: false,
        recoveryIntervalS: null,
      });
      const origFinal = rt.port.final.bind(rt.port);
      rt.port.final = async (batch, opts) => {
        events.push(`port.final:${opts?.status ?? ""}`);
        return origFinal(batch, opts);
      };
      await rt.start();
      try {
        const target = await rt.openSession(makeDesc(), { actor });
        const rcpt = await rt.client.send(target, "hi", { messageId: "m_ok", actor });
        const res = await rt.client.wait(rcpt.input_ref!, { actor, deadlineMs: Date.now() + 3000 });
        expect(res.status).toBe("completed");
        expect(res.final_text).toBe("done");
        await new Promise((r) => setTimeout(r, 30));
        expect(events).toEqual(["llm", "onBeforeFinal", "port.final:completed", "aclose"]);
      } finally {
        await rt.aclose();
        await store.db.close();
      }
    }

    // Case 2: onBeforeFinal throws — MUST NOT commit completed, runs only once, surfaces failed, still calls aclose
    {
      const store = await openMemoryStore();
      const events: string[] = [];
      let beforeFinalCount = 0;
      const factory = new RegistryRuntimeFactory();
      factory.register("agent@215", () => ({
        llm: scriptedLlm(() => {
          events.push("llm");
          return new LLMResponse({ rawText: "should_not_commit", finishReason: "stop" });
        }),
        onBeforeFinal: async () => {
          beforeFinalCount += 1;
          events.push("onBeforeFinal_throw");
          throw new Error("dehydrate sync failed: lease_rev conflict");
        },
        aclose: async () => {
          events.push("aclose");
        },
      }));

      const rt = new Runtime({
        store,
        factory,
        nodeId: "n_obf_fail",
        timersEnabled: false,
        recoveryIntervalS: null,
      });
      const origFinal = rt.port.final.bind(rt.port);
      rt.port.final = async (batch, opts) => {
        events.push(`port.final:${opts?.status ?? ""}`);
        return origFinal(batch, opts);
      };
      await rt.start();
      try {
        const target = await rt.openSession(makeDesc(), { actor });
        const rcpt = await rt.client.send(target, "hi", { messageId: "m_fail", actor });
        const res = await rt.client.wait(rcpt.input_ref!, { actor, deadlineMs: Date.now() + 3000 });
        expect(res.status).toBe("failed");
        expect(res.error ?? "").toContain("dehydrate sync failed");
        expect(beforeFinalCount).toBe(1);
        await new Promise((r) => setTimeout(r, 30));
        expect(events).toEqual(["llm", "onBeforeFinal_throw", "port.final:failed", "aclose"]);
      } finally {
        await rt.aclose();
        await store.db.close();
      }
    }

    // Case 3: Background batch — onBeforeFinal runs strictly before port.final and aborts completed on throw
    {
      const store = await openMemoryStore();
      const events: string[] = [];
      const bgTools = new ToolRegistry();
      bgTools.register(
        {
          name: "bg_echo",
          description: "echo",
          inputSchema: { type: "object", properties: { msg: { type: "string" } } },
        },
        async (args) => {
          events.push("bg_tool");
          return `echo:${String(args.msg ?? "")}`;
        },
      );
      const defHash = sha256Canonical({
        type: "function",
        function: {
          name: "bg_echo",
          description: "echo",
          parameters: { type: "object", properties: { msg: { type: "string" } } },
        },
      });
      let failNext = false;
      const factory = new RegistryRuntimeFactory();
      factory.register("parent@215", () => ({
        llm: scriptedLlm(() => new LLMResponse({ rawText: "parent_ack", finishReason: "stop" })),
      }));
      factory.register("bg@215", () => ({
        llm: scriptedLlm(() => new LLMResponse({ rawText: "", finishReason: "stop" })),
        toolRegistry: bgTools,
        onBeforeFinal: async () => {
          events.push(failNext ? "bg_onBeforeFinal_throw" : "bg_onBeforeFinal");
          if (failNext) throw new Error("bg dehydrate failed");
        },
        aclose: async () => {
          events.push("bg_aclose");
        },
      }));

      const rt = new Runtime({
        store,
        factory,
        nodeId: "n_obf_bg",
        timersEnabled: false,
        recoveryIntervalS: null,
      });
      const origFinal = rt.port.final.bind(rt.port);
      rt.port.final = async (batch, opts) => {
        if (batch.descriptor.kind === "background") {
          events.push(`bg_port.final:${opts?.status ?? ""}`);
        }
        return origFinal(batch, opts);
      };
      await rt.start();
      try {
        // Open parent agent session, then spawn background child sessions via port.createChild
        const parentTarget = await rt.openSession(makeDesc("parent@215"), { actor });
        const parentActor = createTrustedActor("t1", "u1", parentTarget.session_id);
        const bg1Desc = makeDesc(
          "bg@215",
          {
            background: {
              tool: "bg_echo",
              arguments: { msg: "ok" },
              definition_hash: defHash,
              call_id: "bgc1",
            },
          },
          "background",
        );
        const bg1 = await rt.port.createChild(bg1Desc, {
          parent: parentTarget,
          actor: parentActor,
          callRef: {
            store_id: parentTarget.store_id,
            session_id: parentTarget.session_id,
            id: 1,
            seq: 1,
            role: "assistant",
            tool_call_id: null,
            send_index: 1,
            round_index: 1,
          },
          toolCallId: "tc_bg_1",
          body: { tool: "bg_echo" },
          resultKind: "background_result",
        });
        await rt.wakeTransport.publishWake(bg1.target.session_id, { reason: "background_run" });
        const w1 = await rt.client.wait(bg1.startRef, { actor, deadlineMs: Date.now() + 3000 });
        expect(w1.status).toBe("completed");
        await new Promise((r) => setTimeout(r, 30));
        expect(events).toEqual(["bg_tool", "bg_onBeforeFinal", "bg_port.final:completed", "bg_aclose"]);

        // Failure path
        events.length = 0;
        failNext = true;
        const bg2Desc = makeDesc(
          "bg@215",
          {
            background: {
              tool: "bg_echo",
              arguments: { msg: "fail" },
              definition_hash: defHash,
              call_id: "bgc2",
            },
          },
          "background",
        );
        const bg2 = await rt.port.createChild(bg2Desc, {
          parent: parentTarget,
          actor: parentActor,
          callRef: {
            store_id: parentTarget.store_id,
            session_id: parentTarget.session_id,
            id: 2,
            seq: 2,
            role: "assistant",
            tool_call_id: null,
            send_index: 1,
            round_index: 1,
          },
          toolCallId: "tc_bg_2",
          body: { tool: "bg_echo" },
          resultKind: "background_result",
        });
        await rt.wakeTransport.publishWake(bg2.target.session_id, { reason: "background_run" });
        const w2 = await rt.client.wait(bg2.startRef, { actor, deadlineMs: Date.now() + 3000 });
        expect(w2.status).toBe("failed");
        expect(w2.error ?? "").toContain("bg dehydrate failed");
        await new Promise((r) => setTimeout(r, 30));
        expect(events).toEqual(["bg_tool", "bg_onBeforeFinal_throw", "bg_port.final:failed", "bg_aclose"]);
      } finally {
        await rt.aclose();
        await store.db.close();
      }
    }
  });

  it("enforces Round 1 security & diskless regressions: ..foo boundary, skills write deny & nesting, NUL/backslash deny, lease-loss onBeforeFinal skip, diskless skills/recall/workflow, @workspace ref & pushdown hidden filter", async () => {
    // 1. W1-P0-1: Nested readOnlyRoot /ws/ro MUST block /ws/ro/..evil write, while workspace ..foo is allowed!
    const nestedRo = `${VIRTUAL_WS}/ro`;
    const backend = new MemoryFileBackend({ enablePushdown: true });
    const envNested = new RuntimeEnv({
      workspaceDir: VIRTUAL_WS,
      homeDir: VIRTUAL_HOME,
      skillsDir: VIRTUAL_SKILLS,
      readOnlyRoots: [nestedRo],
      fileBackend: backend,
    });
    expect(() => lexicalResolveTarget(`${nestedRo}/..evil`, envNested, "write")).toThrow(/read-only/i);
    expect(lexicalResolveTarget(`${nestedRo}/..evil`, envNested, "read").rootKind).toBe("readonly");
    expect(lexicalResolveTarget("..foo", envNested, "write")).toEqual({
      rootKind: "workspace",
      rootPath: VIRTUAL_WS,
      relPath: "..foo",
    });

    // LocalFileBackend parity for ..evil under nested readOnlyRoot and skills write protection
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "pl-w1-r2-"));
    try {
      const wsLocal = path.join(tmp, "ws");
      const roLocal = path.join(wsLocal, "ro");
      const homeLocal = path.join(tmp, "home");
      const skillsLocal = path.join(homeLocal, "skills");
      fs.mkdirSync(roLocal, { recursive: true });
      fs.mkdirSync(skillsLocal, { recursive: true });
      const localEnv = new RuntimeEnv({
        workspaceDir: wsLocal,
        homeDir: homeLocal,
        skillsDir: skillsLocal,
        readOnlyRoots: [roLocal],
      });
      const localBackend = new LocalFileBackend();
      expect(() => localBackend.resolveTarget(path.join(roLocal, "..evil"), localEnv, "write")).toThrow(
        /read-only/i,
      );
      expect(localBackend.resolveTarget(path.join(wsLocal, "..foo"), localEnv, "write").relPath).toBe(
        "..foo",
      );
      // W1-P0-2: skills under homeDir allows read, denies write
      expect(localBackend.resolveTarget("@home/skills/a/SKILL.md", localEnv, "read").rootKind).toBe("skills");
      expect(() => localBackend.resolveTarget("@home/skills/a/SKILL.md", localEnv, "write")).toThrow(
        /skills directory/i,
      );
      expect(() => safePath("@home/skills/a/SKILL.md", "rw", localEnv)).toThrow(/skills directory/i);
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }

    // 2. W1-P0-2: lexical skills write denial + skills nested inside workspace stays workspace
    expect(lexicalResolveTarget(`${VIRTUAL_SKILLS}/s1/SKILL.md`, envNested, "read").rootKind).toBe("skills");
    expect(() => lexicalResolveTarget(`${VIRTUAL_SKILLS}/s1/SKILL.md`, envNested, "write")).toThrow(
      /skills directory/i,
    );
    const sameRootEnv = new RuntimeEnv({
      workspaceDir: VIRTUAL_WS,
      skillsDir: VIRTUAL_WS,
      fileBackend: backend,
    });
    expect(lexicalResolveTarget("app.ts", sameRootEnv, "write").rootKind).toBe("workspace");

    // 3. W1-P1-1: NUL byte & POSIX backslash rejection
    expect(() => lexicalResolveTarget("foo\0bar.txt", envNested, "read")).toThrow(/NUL/i);
    if (path.sep === "/") {
      expect(() => lexicalResolveTarget("sub\\bar.txt", envNested, "read")).toThrow(/backslash/i);
    }

    // 4. P2-3: createAttachmentRef preserves @workspace/... without prepending cwd
    expect(createAttachmentRef("@workspace/assets/shot.png").path).toBe("@workspace/assets/shot.png");

    // 5. P2-4: runGrep pushdown filters hidden files when include_hidden=false
    backend.seedFile("workspace", ".env.ts", "const SECRET = 'HIT_HIDDEN';\n");
    backend.seedFile("workspace", "visible.ts", "const OK = 'HIT_HIDDEN';\n");
    await runWithRuntimeEnv(envNested, async () => {
      const hiddenFiltered = String(await runGrep({ pattern: "HIT_HIDDEN", include_hidden: false }));
      expect(hiddenFiltered).toContain("visible.ts:1:");
      expect(hiddenFiltered).not.toContain(".env.ts");
      const hiddenIncluded = String(await runGrep({ pattern: "HIT_HIDDEN", include_hidden: true }));
      expect(hiddenIncluded).toContain(".env.ts:1:");
    });

    // 6. W1-P1-2: diskless registerSkillTools, buildSkillSection/Async, recall outputFile, workflow YAML + file:
    backend.seedFile(
      "skills",
      "net-skill/SKILL.md",
      "---\ndescription: remote skill desc\n---\nREMOTE_SKILL_CONTENT\n",
    );
    // Register BEFORE entering runWithRuntimeEnv — must NOT touch local disk!
    const skillReg = new ToolRegistry();
    registerSkillTools(skillReg, VIRTUAL_SKILLS);
    await runWithRuntimeEnv(envNested, async () => {
      expect(buildSkillSection(VIRTUAL_SKILLS)).toBe("");
      const asyncSec = await buildSkillSectionAsync(VIRTUAL_SKILLS);
      expect(asyncSec).toContain("net-skill: remote skill desc");
      const loaded = String(await skillReg.invokeAsync("load_skill", { name: "net-skill" }));
      expect(loaded).toContain("REMOTE_SKILL_CONTENT");

      // Diskless workflow YAML + `uses: file:...` prompt resolution
      backend.seedFile("workspace", "prompts/reviewer.md", "Review carefully.\n");
      backend.seedFile(
        "workspace",
        "wf/review.yaml",
        "name: diskless-review\njobs:\n  r1:\n    uses: file:prompts/reviewer.md\n    with:\n      task: check\n",
      );
      const prepared = await prepareWorkflow({ file: "wf/review.yaml" });
      expect(prepared.spec.name).toBe("diskless-review");

      // Diskless recall output_file export via FileBackend
      const memStore = await openMemoryStore();
      try {
        await memStore.createSession(makeDesc(), {
          actor: createTrustedActor("t1", "u1", null),
          sessionId: "s_rec",
        });
        await memStore.appendMessage("s_rec", {
          seq: 1,
          role: "user",
          content: "hello diskless export",
          sendIndex: 1,
        });
        const exp = JSON.parse(await recall(memStore, "s_rec", { outputFile: "exports/hist.jsonl" })) as {
          status: string;
          records: number;
        };
        expect(exp.status).toBe("exported");
        expect(exp.records).toBe(1);
        expect(backend.files.has("workspace:exports/hist.jsonl")).toBe(true);
        // Existing export refuses overwrite
        const expDup = JSON.parse(await recall(memStore, "s_rec", { outputFile: "exports/hist.jsonl" })) as {
          status: string;
          error: string;
        };
        expect(expDup.status).toBe("error");
        expect(expDup.error).toContain("already exists");
      } finally {
        await memStore.db.close();
      }
    });

    // 7. W1-P0-3: lease loss BEFORE onBeforeFinal -> onBeforeFinal MUST be skipped and port.final MUST NOT run!
    {
      const store = await openMemoryStore();
      const actor = createTrustedActor("t1", "u1", null);
      let beforeFinalCalls = 0;
      let finalCalls = 0;
      const factory = new RegistryRuntimeFactory();
      let targetSid = "";
      let workerRef: Runtime["worker"] | null = null;
      factory.register("agent@215", () => ({
        llm: scriptedLlm(async () => {
          // Simulate background lease renewal firing SessionLeaseLost right before turn finishes
          const active = (
            workerRef as unknown as { active: Map<string, { controller: AbortController }> }
          ).active.get(targetSid);
          active?.controller.abort(new SessionLeaseLost(targetSid));
          return new LLMResponse({ rawText: "stale_worker_output", finishReason: "stop" });
        }),
        onBeforeFinal: async () => {
          beforeFinalCalls += 1;
        },
      }));
      const rt = new Runtime({
        store,
        factory,
        nodeId: "n_obf_lost",
        timersEnabled: false,
        recoveryIntervalS: null,
      });
      workerRef = rt.worker;
      const origFinal = rt.port.final.bind(rt.port);
      rt.port.final = async (batch, opts) => {
        finalCalls += 1;
        return origFinal(batch, opts);
      };
      await rt.start();
      try {
        const target = await rt.openSession(makeDesc(), { actor });
        targetSid = target.session_id;
        await rt.client.send(target, "race lease loss", { messageId: "m_lost", actor });
        await new Promise((r) => setTimeout(r, 120));
        expect(beforeFinalCalls).toBe(0);
        expect(finalCalls).toBe(0);
      } finally {
        await rt.aclose();
        await store.db.close();
      }
    }
  });
});
