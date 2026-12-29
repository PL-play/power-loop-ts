import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  AgentHooks,
  AgentPipeline,
  createTrustedActor,
  ensureTaskSchema,
  HookDirective,
  HookPoint,
  type LLMRequest,
  LLMResponse,
  type LLMService,
  type LLMStreamChunk,
  type LLMTool,
  RuntimeInputStore,
  SessionStore,
  SqliteDatabase,
  ToolRegistry,
  VERSION,
  validateRuntimeDescriptor,
} from "../../src/index.js";

function testDescriptor() {
  return validateRuntimeDescriptor({
    schema_version: 2,
    kind: "agent",
    definition_ref: "spec.agent@215",
    model_profile_ref: null,
    tool_profile_ref: "spec.tools@215",
    hook_profile_ref: "spec.hooks@215",
    resource_profile_ref: "spec.resources@215",
    config: {},
    host_context: {},
  });
}

describe("LlmBeforeCtx.tools override", () => {
  it("passes ctx.tools=[] when set by LLM_BEFORE and falls back to toolRegistry.toOpenAITools() when undefined", async () => {
    const pkg = JSON.parse(
      fs.readFileSync(path.resolve(import.meta.dirname, "../../package.json"), "utf8"),
    ) as { version: string };
    expect(VERSION).toBe(pkg.version);

    const db = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(db, "pl_", { create: true });
    const store = new SessionStore(db, { storeId, tablePrefix: "pl_" });
    const port = new RuntimeInputStore(store);
    const actor = createTrustedActor("t1", "u1", null);
    const target = await port.createSession(testDescriptor(), { actor });

    const registry = new ToolRegistry();
    registry.register(
      {
        name: "lookup_item",
        description: "Look up an item by id",
        inputSchema: { type: "object", properties: { id: { type: "string" } }, required: ["id"] },
      },
      async (args) => `item:${String(args.id)}`,
    );

    const seenTools: (LLMTool[] | null)[] = [];
    const llm: LLMService = {
      async complete(req: LLMRequest): Promise<LLMResponse> {
        seenTools.push(req.tools);
        if (seenTools.length === 1) {
          return new LLMResponse({ rawText: "not valid json", finishReason: "stop" });
        }
        return new LLMResponse({ rawText: '{"ok":true}', finishReason: "stop" });
      },
      async *stream(): AsyncIterable<LLMStreamChunk> {},
      async close(): Promise<void> {},
    };

    let repairs = 0;
    const hooks = new AgentHooks();
    hooks.register(HookPoint.LLM_BEFORE, (ctx) => {
      if (repairs > 0) {
        ctx.tools = [];
      }
      // Round 0 intentionally leaves ctx.tools undefined.
    });
    hooks.register(HookPoint.COMPLETE_DECIDE, (ctx) => {
      if (repairs === 0) {
        repairs += 1;
        ctx.inject = "Please respond with valid JSON only.";
        ctx.extraRounds = 1;
        return HookDirective.SHORT_CIRCUIT;
      }
      return HookDirective.CONTINUE;
    });

    try {
      const pipeline = new AgentPipeline({ llm, toolRegistry: registry, hooks });
      const { batch } = await port.acceptAndClaim(target, "run with repair round", {
        messageId: "m_tools_override_1",
        actor,
        nodeId: "n1",
        bootId: "b1",
      });
      const result = await pipeline.runTurn(batch!, port);

      expect(result.status).toBe("completed");
      expect(result.finalText).toBe('{"ok":true}');
      expect(seenTools).toHaveLength(2);
      // Round 0: ctx.tools was undefined -> normal toolRegistry.toOpenAITools()
      expect(seenTools[0]).toEqual(registry.toOpenAITools());
      expect(seenTools[0]?.some((t) => t.function.name === "lookup_item")).toBe(true);
      // Round 1: LLM_BEFORE set ctx.tools = [] -> LLM receives empty tools array
      expect(seenTools[1]).toEqual([]);
    } finally {
      await store.close();
    }
  });
});
