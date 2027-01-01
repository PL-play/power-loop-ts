import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { describe, expect, it } from "vitest";
import {
  AnthropicChatClient,
  commandCategories,
  compileWorkflowYaml,
  createTrustedActor,
  dangerousCommandReason,
  ensureTaskSchema,
  isReasonUnsupported,
  LLMNonRetryable,
  LLMRequest,
  LLMResponse,
  LLMRetryExhausted,
  type LLMService,
  type LLMStreamChunk,
  OpenAICompatibleChatClient,
  parseSseStream,
  RegistryRuntimeFactory,
  Runtime,
  RuntimeEnv,
  runGlob,
  runGrep,
  runWithRuntimeEnv,
  SessionStore,
  SqliteDatabase,
  StdioMCPClient,
  sanitize,
  submitWorkflow,
  validateRuntimeDescriptor,
  WorkflowSpec,
  WorkflowSpecError,
  WorkflowYamlError,
} from "../../src/index.js";
import { utf8SafeSplitIndex } from "../../src/tools/shell.js";

function streamFromChunks(chunks: readonly string[]): ReadableStream<Uint8Array> {
  const enc = new TextEncoder();
  return new ReadableStream<Uint8Array>({
    start(controller) {
      for (const c of chunks) controller.enqueue(enc.encode(c));
      controller.close();
    },
  });
}

function sseResp(chunks: readonly string[]): Response {
  return new Response(streamFromChunks(chunks), {
    status: 200,
    headers: { "content-type": "text/event-stream" },
  });
}

describe("LLM streaming, Anthropic thinking, workflow DAG, tools & contrib regressions", () => {
  it("parseSseStream supports split CRLF, bare CR, and suppresses unterminated EOF lines", async () => {
    const events: string[] = [];
    for await (const ev of parseSseStream(
      streamFromChunks(["data: a\r", "\n\r", "\ndata: b\r\rdata: partial"]),
    )) {
      events.push(ev.data);
    }
    expect(events).toEqual(["a", "b"]);
  });

  it("OpenAI & Anthropic clients retry premature clean SSE EOF, detect HTTP-200 in-band SSE errors, reject HTTP 413 immediately, and merge index-less tool_calls", async () => {
    // 1. OpenAI clean premature EOF retries and exhausts
    let eofCalls = 0;
    const oaiEof = new OpenAICompatibleChatClient({
      baseUrl: "https://mock.local/v1",
      apiKey: "sk",
      model: "m",
      maxRetries: 1,
      retryBaseDelayS: 0.01,
      fetch: async () => {
        eofCalls += 1;
        return sseResp(['data: {"choices":[{"delta":{"content":"half"}}]}\n\n']);
      },
    });
    await expect(oaiEof.complete(LLMRequest.fromPrompt("hi"))).rejects.toBeInstanceOf(LLMRetryExhausted);
    expect(eofCalls).toBe(2);

    // 2. HTTP 413 is permanent LLMNonRetryable (1 call only!)
    let c413 = 0;
    const oai413 = new OpenAICompatibleChatClient({
      baseUrl: "https://mock.local/v1",
      apiKey: "sk",
      model: "m",
      maxRetries: 3,
      retryBaseDelayS: 0.01,
      fetch: async () => {
        c413 += 1;
        return new Response("Payload Too Large", { status: 413 });
      },
    });
    await expect(oai413.complete(LLMRequest.fromPrompt("big"))).rejects.toBeInstanceOf(LLMNonRetryable);
    expect(c413).toBe(1);

    // 3. Index-less streaming delta.tool_calls merges into 1 call
    const oaiTool = new OpenAICompatibleChatClient({
      baseUrl: "https://mock.local/v1",
      apiKey: "sk",
      model: "m",
      fetch: async () =>
        sseResp([
          'data: {"choices":[{"delta":{"tool_calls":[{"id":"c1","function":{"name":"read","arguments":"{\\"a\\":"}}]}}]}\n\n',
          'data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"1}"}}]},"finish_reason":"tool_calls"}]}\n\n',
          "data: [DONE]\n\n",
        ]),
    });
    const tResp = await oaiTool.complete(LLMRequest.fromPrompt("call"));
    expect(tResp.getToolCalls()).toEqual([
      { id: "c1", type: "function", function: { name: "read", arguments: '{"a":1}' } },
    ]);

    // 4. Anthropic HTTP-200 in-band SSE error: overloaded_error retries, invalid_request_error throws LLMNonRetryable
    let antCalls = 0;
    const antRetry = new AnthropicChatClient({
      baseUrl: "https://ant.local",
      apiKey: "ak",
      model: "claude-sonnet-4",
      maxRetries: 1,
      retryBaseDelayS: 0.01,
      fetch: async () => {
        antCalls += 1;
        if (antCalls === 1) {
          return sseResp([
            'event: error\ndata: {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}\n\n',
          ]);
        }
        return sseResp([
          'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}\n\n',
          'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n\n',
          'event: message_stop\ndata: {"type":"message_stop"}\n\n',
        ]);
      },
    });
    const antRes = await antRetry.complete(LLMRequest.fromPrompt("hi"));
    expect(antRes.rawText).toBe("ok");
    expect(antCalls).toBe(2);

    let antBadCalls = 0;
    const antBad = new AnthropicChatClient({
      baseUrl: "https://ant.local",
      apiKey: "ak",
      model: "claude-sonnet-4",
      maxRetries: 2,
      retryBaseDelayS: 0.01,
      fetch: async () => {
        antBadCalls += 1;
        return sseResp([
          'event: error\ndata: {"type":"error","error":{"type":"invalid_request_error","message":"bad req"}}\n\n',
        ]);
      },
    });
    await expect(antBad.complete(LLMRequest.fromPrompt("hi"))).rejects.toBeInstanceOf(LLMNonRetryable);
    expect(antBadCalls).toBe(1);
  });

  it("AnthropicChatClient replays signed thinking_blocks across multi-turn tool calls and omits thinking on unsigned historical turns without poisoning cache", async () => {
    const sentPayloads: Record<string, unknown>[] = [];
    const client = new AnthropicChatClient({
      baseUrl: "https://ant-think.local",
      apiKey: "ak",
      model: "claude-sonnet-4-think-test",
      reason: true,
      fetch: async (_url, init) => {
        const body = JSON.parse(String(init?.body)) as Record<string, unknown>;
        sentPayloads.push(body);
        return sseResp([
          'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":10,"cache_read_input_tokens":90,"cache_creation_input_tokens":5}}}\n\n',
          'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}\n\n',
          'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"step 1"}}\n\n',
          'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_xyz_123"}}\n\n',
          'event: content_block_start\ndata: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"f"}}\n\n',
          'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{}"}}\n\n',
          'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":20}}\n\n',
          'event: message_stop\ndata: {"type":"message_stop"}\n\n',
        ]);
      },
    });

    const r1 = await client.complete(new LLMRequest({ messages: [{ role: "user", content: "go" }] }));
    expect(r1.thinkingBlocks).toEqual([{ type: "thinking", thinking: "step 1", signature: "sig_xyz_123" }]);
    expect(r1.tokenUsage.prompt_tokens).toBe(105);
    expect(r1.tokenUsage.total_tokens).toBe(125);

    // Round 2 with signed thinking_blocks preserved keeps `thinking: { type: "enabled" }` and emits thinking block first
    await client.complete(
      new LLMRequest({
        messages: [
          { role: "user", content: "go" },
          {
            role: "assistant",
            content: "",
            tool_calls: r1.getToolCalls(),
            thinking_blocks: r1.thinkingBlocks,
          },
          { role: "tool", tool_call_id: "toolu_1", name: "f", content: "ok" },
        ],
      }),
    );
    const p2 = sentPayloads[1]!;
    expect(p2.thinking).toEqual({ type: "enabled", budget_tokens: 2048 });
    const asstBlocks = (p2.messages as { role: string; content: Record<string, unknown>[] }[])[1]!.content;
    expect(asstBlocks[0]).toEqual({ type: "thinking", thinking: "step 1", signature: "sig_xyz_123" });

    // Historical unsigned assistant tool turn omits `thinking` cleanly without poisoning UNSUPPORTED_REASON_CACHE
    await client.complete(
      new LLMRequest({
        messages: [
          { role: "user", content: "go" },
          { role: "assistant", content: "", tool_calls: r1.getToolCalls() },
          { role: "tool", tool_call_id: "toolu_1", name: "f", content: "ok" },
        ],
      }),
    );
    expect(sentPayloads[2]!.thinking).toBeUndefined();
    expect(isReasonUnsupported("https://ant-think.local", "claude-sonnet-4-think-test", true)).toBe(false);
  });

  it("Workflow DAG enforces leaf prompt override, output_schema validation, parallel foreach isolation, resume fresh downstream, loop feedback, parallel failure status & spec reachability", async () => {
    // 1. Spec reachability rejects parallel-sibling inputs_from
    expect(() =>
      WorkflowSpec.fromJson({
        name: "bad_par",
        root: {
          type: "parallel",
          branches: [
            { type: "agent", id: "left", spec: { name: "left", system_prompt: "L" } },
            {
              type: "agent",
              id: "right",
              spec: { name: "right", system_prompt: "R" },
              inputs_from: ["left"],
            },
          ],
        },
      }),
    ).toThrow(WorkflowSpecError);

    // 2. YAML rejects undeclared dep.outputs and missing required input
    expect(() =>
      compileWorkflowYaml(
        // biome-ignore lint/suspicious/noTemplateCurlyInString: YAML expression literal
        "name: bad_out\njobs:\n  a:\n    prompt: hi\n  b:\n    needs: a\n    if: ${{ needs.a.outputs.ok }}\n    prompt: go\n",
      ),
    ).toThrow(WorkflowYamlError);
    expect(() =>
      compileWorkflowYaml(
        // biome-ignore lint/suspicious/noTemplateCurlyInString: YAML expression literal
        "name: req_in\ninputs:\n  env:\n    description: required\njobs:\n  a:\n    prompt: ${{ inputs.env }}\n",
      ),
    ).toThrow(WorkflowYamlError);

    // 3. End-to-end runtime workflow checks
    const db = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(db, "pl_", { create: true });
    const store = new SessionStore(db, { storeId, tablePrefix: "pl_" });
    const actor = createTrustedActor("t1", "u1", null);
    const seenSysPrompts = new Map<string, string>();
    const loopPrompts: string[] = [];

    const factory = new RegistryRuntimeFactory();
    factory.register("wf.agent@215", (desc) => {
      const nodeId = String(desc.config.workflow_node_id ?? "");
      return {
        config: { systemPrompt: "PARENT_SHOULD_BE_OVERRIDDEN" },
        llm: {
          async complete(req: LLMRequest): Promise<LLMResponse> {
            seenSysPrompts.set(nodeId, req.systemPrompt ?? "");
            const promptText = String(req.messages[req.messages.length - 1]?.content ?? "");
            if (nodeId === "bad_schema") {
              return new LLMResponse({ rawText: "not json at all", finishReason: "stop" });
            }
            if (nodeId === "dev") {
              loopPrompts.push(promptText);
              return new LLMResponse({ rawText: `code_v${loopPrompts.length}`, finishReason: "stop" });
            }
            if (nodeId === "rev") {
              const pass = loopPrompts.length >= 2;
              return new LLMResponse({
                rawText: JSON.stringify({ approved: pass, note: pass ? "lgtm" : "fix_typo_xyz" }),
                finishReason: "stop",
              });
            }
            if (nodeId === "fail_fast") {
              throw new Error("branch boom");
            }
            if (nodeId === "slow_sib") {
              await new Promise((r) => setTimeout(r, 300));
              return new LLMResponse({ rawText: "slow", finishReason: "stop" });
            }
            return new LLMResponse({
              rawText: `out:${nodeId}:${promptText.slice(0, 30)}`,
              finishReason: "stop",
            });
          },
          async *stream(): AsyncIterable<LLMStreamChunk> {},
          async close(): Promise<void> {},
        } satisfies LLMService,
      };
    });

    const rt = new Runtime({
      store,
      factory,
      nodeId: "n_wf_reg",
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    await rt.start();
    try {
      const caller = await rt.openSession(
        validateRuntimeDescriptor({
          schema_version: 2,
          kind: "agent",
          definition_ref: "wf.agent@215",
          model_profile_ref: null,
          tool_profile_ref: "t@215",
          hook_profile_ref: "h@215",
          resource_profile_ref: "r@215",
          config: {},
          host_context: {},
        }),
        { actor },
      );

      // (a) Leaf prompt + prefix overrides non-empty factory systemPrompt, and resume(A) creates fresh session for B!
      const h1 = await submitWorkflow(
        rt.client,
        caller,
        WorkflowSpec.fromJson({
          name: "ab_resume",
          root: {
            type: "sequence",
            steps: [
              {
                type: "agent",
                id: "A",
                spec: { name: "A", system_prompt: "LEAF_A", system_prompt_prefix: "PRE_A" },
              },
              { type: "agent", id: "B", spec: { name: "B", system_prompt: "LEAF_B" }, inputs_from: ["A"] },
            ],
          },
        }),
        { messageId: "wf_ab_1", actor },
      );
      const r1 = await h1.wait({ deadlineMs: Date.now() + 5000 });
      expect(r1.status).toBe("completed");
      expect(seenSysPrompts.get("A")).toBe("PRE_A\n\nLEAF_A");

      const h1Resumed = await h1.resume({ nodeId: "A", message: "redo A", messageId: "wf_ab_res_1" });
      const r2 = await h1Resumed.wait({ deadlineMs: Date.now() + 5000 });
      expect(r2.status).toBe("completed");
      expect(r2.results.A!.session_id).toBe(r1.results.A!.session_id);
      expect(r2.results.B!.session_id).not.toBe(r1.results.B!.session_id);

      // (b) output_schema violation fails the workflow node instead of silently completing
      const hBad = await submitWorkflow(
        rt.client,
        caller,
        WorkflowSpec.fromJson({
          name: "schema_fail",
          root: {
            type: "agent",
            id: "bad_schema",
            spec: { name: "bad_schema", system_prompt: "Return JSON" },
            output_schema: {
              name: "s",
              schema: { type: "object", properties: { count: { type: "integer" } }, required: ["count"] },
            },
          },
        }),
        { messageId: "wf_bad_1", actor },
      );
      const rBad = await hBad.wait({ deadlineMs: Date.now() + 5000 });
      expect(rBad.status).toBe("failed");

      // (c) LoopNode injects reviewer feedback into continue_nodes on iteration 2
      const hLoop = await submitWorkflow(
        rt.client,
        caller,
        WorkflowSpec.fromJson({
          name: "loop_fb",
          root: {
            type: "loop",
            id: "rev_loop",
            max_iterations: 3,
            continue_nodes: ["dev"],
            until: { ref: "rev.approved", eq: true },
            body: {
              type: "sequence",
              steps: [
                { type: "agent", id: "dev", spec: { name: "dev", system_prompt: "Dev" } },
                {
                  type: "agent",
                  id: "rev",
                  spec: { name: "rev", system_prompt: "Rev" },
                  inputs_from: ["dev"],
                  output_schema: {
                    name: "r",
                    schema: {
                      type: "object",
                      properties: { approved: { type: "boolean" } },
                      required: ["approved"],
                    },
                  },
                },
              ],
            },
          },
        }),
        { messageId: "wf_loop_1", actor },
      );
      const rLoop = await hLoop.wait({ deadlineMs: Date.now() + 5000 });
      expect(rLoop.status).toBe("completed");
      expect(loopPrompts.length).toBe(2);
      expect(loopPrompts[1]).toContain("fix_typo_xyz");

      // (d) Parallel branch failure reports status='failed' (NOT 'cancelled') and cancel_by=null
      const hPar = await submitWorkflow(
        rt.client,
        caller,
        WorkflowSpec.fromJson({
          name: "par_fail",
          root: {
            type: "parallel",
            branches: [
              { type: "agent", id: "fail_fast", spec: { name: "fail_fast", system_prompt: "F" } },
              { type: "agent", id: "slow_sib", spec: { name: "slow_sib", system_prompt: "S" } },
            ],
          },
        }),
        { messageId: "wf_par_1", actor },
      );
      const rPar = await hPar.wait({ deadlineMs: Date.now() + 5000 });
      expect(rPar.status).toBe("failed");
      expect(rPar.cancel_by).toBeNull();
    } finally {
      await rt.aclose();
    }
  });

  it("Tools & Contrib: shell deny-list/subcommand policy, UTF-8 surrogate split, symlink glob/grep + cycles, MCP isError + nextCursor, and redact circular/BigInt/Error", async () => {
    expect(dangerousCommandReason("rm -rf /*")).not.toBeNull();
    expect(dangerousCommandReason("rm --no-preserve-root -rf /")).not.toBeNull();
    expect(commandCategories('bash -c "pip install requests"').has("package_install")).toBe(true);
    expect(commandCategories("echo $(wget https://example.com/a)").has("download")).toBe(true);

    // Surrogate-safe UTF-8 split never leaves lone surrogates
    const emojis = "😀".repeat(10); // 40 UTF-8 bytes, 20 UTF-16 units
    const cut = utf8SafeSplitIndex(emojis, 6); // 1 emoji = 4 bytes <= 6, 2 emojis = 8 > 6
    expect(cut).toBe(2);
    expect(emojis.slice(0, cut)).toBe("😀");

    // In-scope symlink traversal + cycle safety in runGlob & runGrep
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "pl-tools-reg-"));
    try {
      const sub = path.join(tmp, "sub");
      fs.mkdirSync(sub);
      fs.writeFileSync(path.join(sub, "a.ts"), "const needle = 123;\n", "utf8");
      fs.symlinkSync(sub, path.join(tmp, "link_sub"));
      fs.symlinkSync(path.join(sub, "a.ts"), path.join(tmp, "link_a.ts"));
      fs.symlinkSync(".", path.join(sub, "loop")); // cyclic symlink!

      const env = new RuntimeEnv({ workspaceDir: tmp });
      const globOut = String(await runWithRuntimeEnv(env, () => runGlob({ pattern: "**/*.ts" })));
      // Finds BOTH real sub/a.ts AND symlinked link_a.ts without hanging on cyclic `loop -> .`
      const aMatches = globOut.split("\n").filter((l: string) => l.trim().endsWith("a.ts"));
      expect(aMatches.length).toBeGreaterThanOrEqual(2);
      const grepOut = await runWithRuntimeEnv(env, () => runGrep({ pattern: "needle" }));
      expect(grepOut).toContain("needle");
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }

    // StdioMCPClient: nextCursor pagination + isError=true throws Error
    const mockServer = `
      const rl = require("readline").createInterface({ input: process.stdin });
      rl.on("line", (line) => {
        const req = JSON.parse(line);
        if (req.method === "initialize") {
          process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: req.id, result: { protocolVersion: "2024-11-05" } }) + "\\n");
        } else if (req.method === "tools/list") {
          if (!req.params.cursor) {
            process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: req.id, result: { tools: [{ name: "t1" }], nextCursor: "p2" } }) + "\\n");
          } else {
            process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: req.id, result: { tools: [{ name: "t2" }] } }) + "\\n");
          }
        } else if (req.method === "tools/call") {
          process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: req.id, result: { isError: true, content: [{ type: "text", text: "remote mcp failed" }] } }) + "\\n");
        }
      });
    `;
    const mcp = new StdioMCPClient(process.execPath, ["-e", mockServer]);
    await mcp.connect();
    try {
      const tools = await mcp.listTools();
      expect(tools.map((t) => t.name)).toEqual(["t1", "t2"]);
      await expect(mcp.callTool("t1", {})).rejects.toThrow("remote mcp failed");
    } finally {
      await mcp.aclose();
    }

    // redact.ts sanitize handles circular objects, BigInt, and Error instances
    const circ: Record<string, unknown> = { id: 123n, err: new Error("boom"), api_key: "secret" };
    circ.self = circ;
    const cleaned = sanitize(circ, 200, ["api_key"]) as Record<string, unknown>;
    expect(cleaned.id).toBe("123");
    expect(cleaned.api_key).toBe("***");
    expect(cleaned.self).toBe("[Circular]");
    expect((cleaned.err as Record<string, unknown>).message).toBe("boom");
  });
});
