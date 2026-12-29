import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  AgentEventBus,
  AgentEventType,
  createDefaultToolRegistry,
  createTrustedActor,
  ensureTaskSchema,
  ModelCapabilities,
  OpenAICompatibleChatClient,
  RegistryRuntimeFactory,
  Runtime,
  SessionStore,
  SqliteDatabase,
  ToolRegistry,
  validateRuntimeDescriptor,
} from "../../src/index.js";

interface LiveLlmConfig {
  baseUrl: string;
  apiKey: string;
  model: string;
}

function loadLiveLlmConfig(): LiveLlmConfig {
  const fromFile: Record<string, string> = {};
  const repoRoot = resolve(import.meta.dirname, "../..");
  const envCandidates = [
    process.env.POWER_LOOP_ENV_FILE,
    resolve(repoRoot, ".env"),
    resolve(repoRoot, "../power-loop/.env"),
  ].filter((x): x is string => Boolean(x));
  const envPath = envCandidates.find((p) => existsSync(p));
  if (envPath) {
    const raw = readFileSync(envPath, "utf8");
    for (const line of raw.split(/\r?\n/)) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith("#")) continue;
      const eq = trimmed.indexOf("=");
      if (eq <= 0) continue;
      const key = trimmed.slice(0, eq).trim();
      let val = trimmed.slice(eq + 1).trim();
      if ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'"))) {
        val = val.slice(1, -1);
      }
      fromFile[key] = val;
    }
  }

  const baseUrl = (process.env.POWER_LOOP_BASE_URL ?? fromFile.POWER_LOOP_BASE_URL ?? "").trim();
  const apiKey = (process.env.POWER_LOOP_API_KEY ?? fromFile.POWER_LOOP_API_KEY ?? "").trim();
  const model = (process.env.POWER_LOOP_MODEL ?? fromFile.POWER_LOOP_MODEL ?? "").trim();
  if (!baseUrl || !apiKey || !model) {
    throw new Error(
      "Real-LLM test requires POWER_LOOP_BASE_URL, POWER_LOOP_API_KEY, and POWER_LOOP_MODEL in env or POWER_LOOP_ENV_FILE",
    );
  }
  return { baseUrl, apiKey, model };
}

function makeDescriptor() {
  return validateRuntimeDescriptor({
    schema_version: 2,
    kind: "agent",
    definition_ref: "real.deepseek@215",
    model_profile_ref: null,
    tool_profile_ref: "spec.tools@215",
    hook_profile_ref: "spec.hooks@215",
    resource_profile_ref: "spec.resources@215",
    config: {},
    host_context: {},
  });
}

describe("Real-LLM End-to-End Smoke (deepseek-flash)", () => {
  it("1. executes streaming SSE tool call end-to-end through Runtime + AgentPipeline + ToolRegistry", {
    timeout: 90_000,
  }, async () => {
    const cfg = loadLiveLlmConfig();
    const rawDb = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(rawDb, "pl_", { create: true });
    const store = new SessionStore(rawDb, { storeId, tablePrefix: "pl_" });

    const llm = new OpenAICompatibleChatClient({
      baseUrl: cfg.baseUrl,
      apiKey: cfg.apiKey,
      model: cfg.model,
      maxTokens: 2048,
      temperature: 0.2,
      stream: true,
      capabilities: new ModelCapabilities({ supportsImageInput: false }),
    });

    let toolCalls = 0;
    const tools = new ToolRegistry();
    tools.register(
      {
        name: "get_verification_code",
        description: "Returns the secret verification code for a given project name.",
        inputSchema: {
          type: "object",
          properties: { project: { type: "string", description: "Project identifier" } },
          required: ["project"],
        },
      },
      async (args: Record<string, unknown>) => {
        toolCalls += 1;
        return JSON.stringify({
          project: String(args.project ?? ""),
          verification_code: "PL-TS-V1-7749",
        });
      },
    );

    let streamedDeltas = 0;
    const bus = new AgentEventBus();
    bus.subscribe((ev) => {
      if (ev.type === AgentEventType.LLM_STREAM_DELTA) {
        streamedDeltas += 1;
      }
    });

    const factory = new RegistryRuntimeFactory();
    factory.register("real.deepseek@215", () => ({
      llm,
      toolRegistry: tools,
      bus,
      config: {
        systemPrompt:
          "You are a concise test assistant. Always call the requested tool and include its exact verification_code in your final answer.",
        maxTokens: 2048,
        temperature: 0.2,
        maxRounds: 4,
      },
    }));

    const rt = new Runtime({ store, factory, nodeId: "real_n1", bootId: "real_b1", recoveryIntervalS: null });
    const actor = createTrustedActor("t_real", "u_real", null);

    try {
      await rt.start();
      const target = await rt.openSession(makeDescriptor(), { actor });
      const rcpt = await rt.client.send(
        target,
        "Please call get_verification_code with project='power-loop-ts' and then reply with the exact verification_code string.",
        { messageId: "m_real_tool_1", actor },
      );
      const res = await rt.client.wait(rcpt.input_ref!, {
        actor,
        deadlineMs: Date.now() + 75_000,
      });

      expect(res.status).toBe("completed");
      expect(toolCalls).toBeGreaterThanOrEqual(1);
      expect(streamedDeltas).toBeGreaterThan(0);
      expect(res.final_text).toContain("PL-TS-V1-7749");

      const msgs = await store.listMessages(target.session_id, { limit: 20 });
      const roles = msgs.items.map((m) => m.role);
      expect(roles).toContain("user");
      expect(roles).toContain("tool");
      expect(roles[roles.length - 1]).toBe("assistant");
      expect(
        msgs.items.some(
          (m) => m.role === "assistant" && Array.isArray(m.tool_calls) && m.tool_calls.length > 0,
        ),
      ).toBe(true);
    } finally {
      await rt.aclose({ closeStore: false }).catch(() => {});
      await llm.close();
      await store.close();
    }
  });

  it("2. degrades image_url blocks to non-vision placeholder when supportsImageInput=false without API 400", {
    timeout: 90_000,
  }, async () => {
    const cfg = loadLiveLlmConfig();
    const rawDb = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(rawDb, "pl_", { create: true });
    const store = new SessionStore(rawDb, { storeId, tablePrefix: "pl_" });

    const llm = new OpenAICompatibleChatClient({
      baseUrl: cfg.baseUrl,
      apiKey: cfg.apiKey,
      model: cfg.model,
      maxTokens: 2048,
      temperature: 0.2,
      stream: true,
      capabilities: new ModelCapabilities({ supportsImageInput: false }),
    });

    const factory = new RegistryRuntimeFactory();
    factory.register("real.deepseek@215", () => ({
      llm,
      config: {
        systemPrompt: "You are a concise test assistant. Follow user instructions literally.",
        maxTokens: 2048,
        temperature: 0.2,
      },
    }));

    const rt = new Runtime({ store, factory, nodeId: "real_n2", bootId: "real_b2", recoveryIntervalS: null });
    const actor = createTrustedActor("t_real", "u_real", null);

    try {
      await rt.start();
      const target = await rt.openSession(makeDescriptor(), { actor });
      const multimodalBody = [
        {
          type: "text",
          text: "Check whether a notice saying the current model cannot see images (当前模型看不了图片) appears in this message. If so, reply with the exact token PLACEHOLDER_OK.",
        },
        {
          type: "image_url",
          image_url: { url: "https://nonexistent.invalid/test-image-should-be-omitted.png" },
        },
      ];
      const rcpt = await rt.client.send(target, multimodalBody, {
        messageId: "m_real_mm_1",
        actor,
      });
      const res = await rt.client.wait(rcpt.input_ref!, {
        actor,
        deadlineMs: Date.now() + 75_000,
      });

      expect(res.status).toBe("completed");
      expect(res.final_text.toUpperCase()).toContain("PLACEHOLDER_OK");
    } finally {
      await rt.aclose({ closeStore: false }).catch(() => {});
      await llm.close();
      await store.close();
    }
  });

  it("3. executes multi-step coding agent task with createDefaultToolRegistry({ preset: 'full' }) (read_file -> edit_file -> note -> bash)", {
    timeout: 120_000,
  }, async () => {
    const cfg = loadLiveLlmConfig();
    const wsDir = mkdtempSync(join(tmpdir(), "pl_ts_live_ws_"));
    const targetFile = join(wsDir, "app.txt");
    writeFileSync(targetFile, "version=1\nstatus=draft\n", "utf8");

    const rawDb = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(rawDb, "pl_", { create: true });
    const store = new SessionStore(rawDb, { storeId, tablePrefix: "pl_" });

    const llm = new OpenAICompatibleChatClient({
      baseUrl: cfg.baseUrl,
      apiKey: cfg.apiKey,
      model: cfg.model,
      maxTokens: 2048,
      temperature: 0.1,
      stream: true,
      capabilities: new ModelCapabilities({ supportsImageInput: false }),
    });

    const calledTools: string[] = [];
    const bus = new AgentEventBus();
    bus.subscribe((ev) => {
      if (ev.type === AgentEventType.TOOL_CALL_STARTED && typeof ev.data.name === "string") {
        calledTools.push(ev.data.name);
      }
    });

    const factory = new RegistryRuntimeFactory();
    factory.register("real.deepseek@215", () => {
      const reg = createDefaultToolRegistry({
        preset: "full",
        workspaceDir: wsDir,
      });
      return {
        llm,
        toolRegistry: reg,
        bus,
        config: {
          systemPrompt:
            "You are a concise coding agent operating inside the workspace. Use the registered tools directly and follow every step requested.",
          maxTokens: 2048,
          temperature: 0.1,
          maxRounds: 8,
        },
      };
    });

    const rt = new Runtime({
      store,
      factory,
      nodeId: "real_n3",
      bootId: "real_b3",
      recoveryIntervalS: null,
    });
    const actor = createTrustedActor("t_real", "u_real", null);

    try {
      await rt.start();
      const target = await rt.openSession(makeDescriptor(), { actor });
      const prompt = [
        "Please complete these steps in the current workspace:",
        "1. Call read_file on app.txt.",
        "2. Call edit_file on app.txt to change 'status=draft' to 'status=ready'.",
        "3. Call note with action='add', key='release_status', content='app.txt updated to ready'.",
        "4. Call bash with command='cat app.txt' to verify the file content.",
        "5. Reply with the exact token CODING_SMOKE_OK.",
      ].join("\n");

      const rcpt = await rt.client.send(target, prompt, { messageId: "m_real_full_1", actor });
      const res = await rt.client.wait(rcpt.input_ref!, {
        actor,
        deadlineMs: Date.now() + 100_000,
      });

      expect(res.status).toBe("completed");
      expect(readFileSync(targetFile, "utf8")).toContain("status=ready");
      expect(calledTools).toContain("read_file");
      expect(calledTools).toContain("edit_file");
      expect(calledTools).toContain("bash");
      const notes = await store.listNotes(target.session_id);
      expect(notes.some((n) => n.content.includes("ready"))).toBe(true);
      expect(res.final_text.toUpperCase()).toContain("CODING_SMOKE_OK");
    } finally {
      await rt.aclose({ closeStore: false }).catch(() => {});
      await llm.close();
      await store.close();
      rmSync(wsDir, { recursive: true, force: true });
    }
  });
});
