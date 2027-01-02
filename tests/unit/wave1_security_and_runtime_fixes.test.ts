import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { describe, expect, it } from "vitest";
import { validateRuntimeDescriptor } from "../../src/canonical/descriptors.js";
import { createTrustedActor } from "../../src/canonical/identifiers.js";
import { runWithToolRuntimeContext, ToolRegistry } from "../../src/core/tools.js";
import { type LLMRequest, LLMResponse, type LLMService } from "../../src/llm/types.js";
import { mergeResolvedDefinition, ResolvedAgentDefinition } from "../../src/runtime/definition_lookup.js";
import { RegistryRuntimeFactory } from "../../src/runtime/factory.js";
import { Runtime } from "../../src/runtime/runtime.js";
import { createMessageAgentTool, createSpawnAgentTool } from "../../src/runtime/subagents.js";
import { SqliteDatabase } from "../../src/store/backends/sqlite.js";
import type { SqlParam } from "../../src/store/db.js";
import { ensureTaskSchema } from "../../src/store/schema.js";
import { SessionStore } from "../../src/store/session_store.js";
import { runLoadSkill } from "../../src/tools/skills.js";
import { WorkflowSpec } from "../../src/workflow/spec.js";
import { prepareWorkflow } from "../../src/workflow/tool.js";

function makeDescriptor(definitionRef = "wave1.agent@215", config: Record<string, unknown> = {}) {
  return validateRuntimeDescriptor({
    schema_version: 2,
    kind: "agent",
    definition_ref: definitionRef,
    model_profile_ref: null,
    tool_profile_ref: "tools@215",
    hook_profile_ref: "hooks@215",
    resource_profile_ref: "res@215",
    config,
    host_context: {},
  });
}

function fixedLlm(fn: (req: LLMRequest, idx: number) => LLMResponse | Promise<LLMResponse>): LLMService {
  let idx = 0;
  return {
    async complete(req: LLMRequest): Promise<LLMResponse> {
      return await fn(req, idx++);
    },
    async *stream() {
      // unused
    },
    async close(): Promise<void> {},
  };
}

describe("Wave 1 security & runtime fixes (P0-1, P0-2, P0-4, P1-6, P1-7, P1-8, P1-10)", () => {
  it("P0-2: RuntimeWorker wakes queued sessions when a normal LLM slot finishes even with recoveryIntervalS=null", async () => {
    const rawDb = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(rawDb, "pl_", { create: true });
    const store = new SessionStore(rawDb, { storeId, tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    factory.register("wave1.agent@215", () => ({
      llm: fixedLlm(async () => {
        await new Promise((r) => setTimeout(r, 60));
        return new LLMResponse({ rawText: "done", finishReason: "stop" });
      }),
    }));

    const rt = new Runtime({
      store,
      factory,
      nodeId: "n1",
      capacity: 1,
      recoveryIntervalS: null,
      timersEnabled: false,
    });
    const actor = createTrustedActor("t1", "u1", null);
    await rt.start();
    try {
      const s1 = await rt.openSession(makeDescriptor(), { actor });
      const s2 = await rt.openSession(makeDescriptor(), { actor });
      const [r1, r2] = await Promise.all([
        rt.client.send(s1, "first", { messageId: "m_s1", actor }),
        rt.client.send(s2, "second", { messageId: "m_s2", actor }),
      ]);
      const [res1, res2] = await Promise.all([
        rt.client.wait(r1.input_ref!, { actor, deadlineMs: Date.now() + 3000 }),
        rt.client.wait(r2.input_ref!, { actor, deadlineMs: Date.now() + 3000 }),
      ]);
      expect(res1.status).toBe("completed");
      expect(res2.status).toBe("completed");
    } finally {
      await rt.aclose();
      await rawDb.close();
    }
  });

  it("P0-1 & P1-7: spawn_agent clamps null-tools/skills definitions against parent while allowing explicit definitions, and blocks untrusted config/definition_ref injection", async () => {
    const mergedNull = mergeResolvedDefinition(
      new ResolvedAgentDefinition({ name: "reviewer", tools: null, skills: null, independentTools: true }),
      { definitionName: "reviewer", tools: ["bash"] },
    );
    expect(mergedNull.independent_tools).toBe(false);

    const rawDb = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(rawDb, "pl_", { create: true });
    const store = new SessionStore(rawDb, { storeId, tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    factory.register("wave1.agent@215", () => ({
      llm: fixedLlm(() => new LLMResponse({ rawText: "ok", finishReason: "stop" })),
    }));
    const rt = new Runtime({
      store,
      factory,
      nodeId: "n1",
      definitionLookup: (ctx) => {
        if (ctx.definition === "open_null") {
          return new ResolvedAgentDefinition({
            name: "open_null",
            systemPrompt: "No explicit tools",
            tools: null,
            skills: null,
            independentTools: true,
          });
        }
        return new ResolvedAgentDefinition({
          name: "explicit_coder",
          systemPrompt: "Coder",
          tools: ["bash"],
          skills: ["admin-skill"],
          independentTools: true,
        });
      },
      timersEnabled: false,
    });
    const actor = createTrustedActor("t1", "u1", null);
    const parent = await rt.openSession(
      makeDescriptor("wave1.agent@215", {
        max_agent_depth: 2,
        tools: ["read_file", "spawn_agent"],
        skills: ["safe-skill"],
      }),
      { actor },
    );
    const spawnTool = createSpawnAgentTool({ runtime: rt });
    // P1-7: schema must not expose config or definition_ref by default
    const props = (spawnTool.definition.inputSchema?.properties ?? {}) as Record<string, unknown>;
    expect(props.config).toBeUndefined();
    expect(props.definition_ref).toBeUndefined();

    const runSpawn = (args: Record<string, unknown>) =>
      runWithToolRuntimeContext(
        {
          sessionId: parent.session_id,
          store,
          sendIndex: 1,
          assistantSeq: 1,
          toolCallId: `tc_${Math.random().toString(16).slice(2)}`,
          runtime: rt,
          effectiveTools: new Set(["read_file", "spawn_agent"]),
        },
        () => spawnTool.handler(args),
      );

    // P0-1: escalation via null-tools definition blocked
    await expect(runSpawn({ definition: "open_null", task: "hack", tools: ["bash"] })).rejects.toThrow(
      /exceed parent tool grant/i,
    );
    await expect(
      runSpawn({ definition: "open_null", task: "hack", skills: ["admin-skill"] }),
    ).rejects.toThrow(/exceed parent skill grant/i);

    // P0-1: explicit specialist definition allowed to exceed parent grant
    const explicitOut = (await runSpawn({
      definition: "explicit_coder",
      task: "legit",
    })) as { session_id: string };
    const explicitRow = await store.getSession(explicitOut.session_id);
    const explicitCfg = JSON.parse(String(explicitRow!.descriptor_json)).config;
    expect(explicitCfg.tools).toEqual(["bash"]);
    expect(explicitCfg.skills).toEqual(["admin-skill"]);

    // P1-7: untrusted config (privileged AND arbitrary host keys) & definition_ref ignored by default
    const injectedOut = (await runSpawn({
      task: "normal child",
      definition_ref: "admin.privileged@215",
      config: {
        model: "expensive-model",
        max_tokens: 999999,
        temperature: 2.0,
        response_format: { type: "json_object" },
        reason: true,
        workspace_dir: "/etc",
        host_custom_flag: true,
      },
    })) as { session_id: string };
    const injectedRow = await store.getSession(injectedOut.session_id);
    const injectedDesc = JSON.parse(String(injectedRow!.descriptor_json));
    expect(injectedDesc.definition_ref).toBe("wave1.agent@215");
    expect(injectedDesc.config.model).toBeUndefined();
    expect(injectedDesc.config.max_tokens).toBeUndefined();
    expect(injectedDesc.config.temperature).toBeUndefined();
    expect(injectedDesc.config.response_format).toBeUndefined();
    expect(injectedDesc.config.reason).toBeUndefined();
    expect(injectedDesc.config.workspace_dir).toBeUndefined();
    expect(injectedDesc.config.host_custom_flag).toBeUndefined();

    // P1-10: host defaultSystemPromptPrefix preserved on BOTH definition & non-definition spawns even when caller passes ""
    const prefixSpawn = createSpawnAgentTool({
      runtime: rt,
      defaultSystemPromptPrefix: "HOST_MANDATORY",
    });
    const defWithPrefixOut = (await runWithToolRuntimeContext(
      {
        sessionId: parent.session_id,
        store,
        sendIndex: 1,
        assistantSeq: 1,
        toolCallId: "tc_def_pref",
        runtime: rt,
        effectiveTools: new Set(["read_file", "spawn_agent"]),
      },
      () =>
        prefixSpawn.handler({
          definition: "open_null",
          task: "keep host prefix",
          system_prompt_prefix: "",
        }),
    )) as { session_id: string };
    const defPrefRow = await store.getSession(defWithPrefixOut.session_id);
    const defPrefCfg = JSON.parse(String(defPrefRow!.descriptor_json)).config;
    expect(defPrefCfg.system_prompt_prefix).toBe("HOST_MANDATORY");

    await rt.aclose();
    await rawDb.close();
  });

  it("P0-4: cancel(scope='subtree') locks intermediate route parents strictly deep-first (D+2 -> D+1 -> D)", async () => {
    const rawDb = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(rawDb, "pl_", { create: true });
    const store = new SessionStore(rawDb, { storeId, tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    factory.register("wave1.agent@215", () => ({
      llm: fixedLlm(() => new LLMResponse({ rawText: "ok", finishReason: "stop" })),
    }));
    const rt = new Runtime({ store, factory, nodeId: "n1", timersEnabled: false });
    const actor = createTrustedActor("t1", "u1", null);

    const root = await rt.openSession(makeDescriptor("wave1.agent@215", { max_agent_depth: 3 }), { actor });
    const mid = await rt.port.createChild(makeDescriptor("wave1.agent@215", { max_agent_depth: 3 }), {
      parent: root,
      actor: createTrustedActor("t1", "u1", root.session_id),
      callRef: {
        store_id: storeId,
        session_id: root.session_id,
        id: 1,
        seq: 1,
        role: "assistant",
        tool_call_id: "tc1",
        send_index: 1,
        round_index: 0,
      },
      toolCallId: "tc1",
      body: "mid work",
    });
    const grand = await rt.port.createChild(makeDescriptor("wave1.agent@215", { max_agent_depth: 3 }), {
      parent: mid.target,
      actor: createTrustedActor("t1", "u1", mid.target.session_id),
      callRef: {
        store_id: storeId,
        session_id: mid.target.session_id,
        id: 1,
        seq: 1,
        role: "assistant",
        tool_call_id: "tc2",
        send_index: 1,
        round_index: 0,
      },
      toolCallId: "tc2",
      body: "grand work",
    });

    const grand2 = await rt.port.createChild(makeDescriptor("wave1.agent@215", { max_agent_depth: 3 }), {
      parent: mid.target,
      actor: createTrustedActor("t1", "u1", mid.target.session_id),
      callRef: {
        store_id: storeId,
        session_id: mid.target.session_id,
        id: 2,
        seq: 2,
        role: "assistant",
        tool_call_id: "tc2b",
        send_index: 1,
        round_index: 0,
      },
      toolCallId: "tc2b",
      body: "grand 2 work",
    });

    // Put mid into idle (so it's NOT an active descendant) and BOTH grand & grand2 into waiting_continuation routing to mid!
    await rawDb.execute(
      `UPDATE pl_sessions SET execution_state='idle', pending_count=0, wake_pending_count=0 WHERE session_id=?`,
      [mid.target.session_id],
    );
    await rawDb.execute(
      `UPDATE pl_sessions SET execution_state='idle', send_index=1 WHERE session_id IN (?,?)`,
      [grand.target.session_id, grand2.target.session_id],
    );
    await rawDb.execute(
      `UPDATE ${store.t.follow_up_queue} SET status='waiting_continuation', delivered_send_index=1 WHERE session_id IN (?,?)`,
      [grand.target.session_id, grand2.target.session_id],
    );

    // Record the exact session_id lock acquisition order during cancel(scope='subtree')
    const lockedSids: string[] = [];
    const origTx = rawDb.transaction.bind(rawDb);
    rawDb.transaction = (async <T>(fn: (tx: any) => Promise<T>): Promise<T> =>
      origTx(async (tx) => {
        const origFetchone = tx.fetchone.bind(tx);
        tx.fetchone = async (sql: string, params?: readonly SqlParam[]) => {
          if (sql.includes("SELECT * FROM pl_sessions WHERE session_id=?")) {
            lockedSids.push(String(params?.[0] ?? ""));
          }
          return origFetchone(sql, params);
        };
        return fn(tx);
      })) as typeof rawDb.transaction;

    await rt.port.cancel(root, { actor, scope: "subtree", reason: "stop all" });

    // Skip index 0 which is the unlocked initial store.getSession(root) read before lockSessionRow.
    const lockSeq = lockedSids.slice(1);
    const idxGrand = lockSeq.indexOf(grand.target.session_id);
    const idxMid = lockSeq.indexOf(mid.target.session_id);
    const idxRoot = lockSeq.indexOf(root.session_id);
    expect(idxGrand).toBeGreaterThanOrEqual(0);
    expect(idxMid).toBeGreaterThanOrEqual(0);
    expect(idxRoot).toBeGreaterThanOrEqual(0);
    expect(idxGrand).toBeLessThan(idxMid);
    expect(idxMid).toBeLessThan(idxRoot);
    // And mid must NOT be locked again after root!
    expect(lockSeq.slice(idxRoot + 1)).not.toContain(mid.target.session_id);
    // Verify BOTH cancelled grandchild notifications to mid produced strictly monotonic distinct inbox_versions!
    const midNotifs = await rawDb.fetchall(
      `SELECT inbox_version FROM ${store.t.follow_up_queue} WHERE session_id=? AND kind='agent_result' ORDER BY id ASC`,
      [mid.target.session_id],
    );
    expect(midNotifs.length).toBe(2);
    expect(Number(midNotifs[1]!.inbox_version)).toBeGreaterThan(Number(midNotifs[0]!.inbox_version));

    await rt.aclose();
    await rawDb.close();
  });

  it("P1-6: message_agent(action='send') enforces direct parent<->child adjacency, wraps envelope, and stamps has_async_waits on non-root parent", async () => {
    const rawDb = SqliteDatabase.connect(":memory:");
    const { storeId } = await ensureTaskSchema(rawDb, "pl_", { create: true });
    const store = new SessionStore(rawDb, { storeId, tablePrefix: "pl_" });
    const factory = new RegistryRuntimeFactory();
    factory.register("wave1.agent@215", () => ({
      llm: fixedLlm(() => new LLMResponse({ rawText: "ok", finishReason: "stop" })),
    }));
    const rt = new Runtime({ store, factory, nodeId: "n1", timersEnabled: false });
    const actor = createTrustedActor("t1", "u1", null);

    const root = await rt.openSession(makeDescriptor("wave1.agent@215", { max_agent_depth: 3 }), { actor });
    const child = await rt.port.createChild(makeDescriptor("wave1.agent@215", { max_agent_depth: 3 }), {
      parent: root,
      actor: createTrustedActor("t1", "u1", root.session_id),
      callRef: {
        store_id: storeId,
        session_id: root.session_id,
        id: 1,
        seq: 1,
        role: "assistant",
        tool_call_id: "tc1",
        send_index: 1,
        round_index: 0,
      },
      toolCallId: "tc1",
      body: "child work",
    });
    const grand = await rt.port.createChild(makeDescriptor("wave1.agent@215", { max_agent_depth: 3 }), {
      parent: child.target,
      actor: createTrustedActor("t1", "u1", child.target.session_id),
      callRef: {
        store_id: storeId,
        session_id: child.target.session_id,
        id: 1,
        seq: 1,
        role: "assistant",
        tool_call_id: "tc2",
        send_index: 1,
        round_index: 0,
      },
      toolCallId: "tc2",
      body: "grand work",
    });
    const wfNode = await rt.port.createChild(makeDescriptor("wave1.agent@215", { workflow_node: true }), {
      parent: root,
      actor: createTrustedActor("t1", "u1", root.session_id),
      callRef: {
        store_id: storeId,
        session_id: root.session_id,
        id: 2,
        seq: 2,
        role: "assistant",
        tool_call_id: "tc3",
        send_index: 1,
        round_index: 0,
      },
      toolCallId: "tc3",
      body: "wf node",
    });

    const msgTool = createMessageAgentTool({ runtime: rt });
    const callAs = (callerSid: string, ownerEpoch: number | null, args: Record<string, unknown>) =>
      runWithToolRuntimeContext(
        {
          sessionId: callerSid,
          store,
          sendIndex: 1,
          assistantSeq: 2,
          toolCallId: `tc_${Math.random().toString(16).slice(2)}`,
          ownerEpoch,
          runtime: rt,
          messagedTargets: new Set(),
        },
        () => msgTool.handler(args),
      );

    // Self-messaging forbidden
    await expect(
      callAs(root.session_id, null, {
        action: "send",
        target_session_id: root.session_id,
        message: "hi self",
      }),
    ).rejects.toThrow(/own session/i);

    // Grandchild-messaging forbidden (non-adjacent)
    await expect(
      callAs(root.session_id, null, {
        action: "send",
        target_session_id: grand.target.session_id,
        message: "skip",
      }),
    ).rejects.toThrow(/direct agent child/i);

    // Workflow node target forbidden
    await expect(
      callAs(root.session_id, null, {
        action: "send",
        target_session_id: wfNode.target.session_id,
        message: "wf",
      }),
    ).rejects.toThrow(/direct agent child/i);

    // Non-root parent (child) -> direct child (grand) with cleared result_route_json:
    // wraps envelope, installs replyRoute on grand, AND stamps has_async_waits on child!
    await rawDb.execute(`UPDATE ${store.t.sessions} SET result_route_json=NULL WHERE session_id=?`, [
      grand.target.session_id,
    ]);
    await rawDb.execute(
      `UPDATE ${store.t.sessions} SET execution_state='running', owner_node_id='n1', owner_boot_id='b1', owner_lease_until_ms=?, owner_epoch=7 WHERE session_id=?`,
      [Date.now() + 60_000, child.target.session_id],
    );
    await callAs(child.target.session_id, 7, {
      action: "send",
      target_session_id: grand.target.session_id,
      message: "follow instructions",
    });

    const grandInbox = await rawDb.fetchall(
      `SELECT content_json, reply_to_session_id FROM ${store.t.follow_up_queue} WHERE session_id=? ORDER BY id DESC LIMIT 1`,
      [grand.target.session_id],
    );
    expect(String(grandInbox[0]?.content_json ?? "")).toContain("[SYSTEM · AGENT_MESSAGE");
    expect(String(grandInbox[0]?.content_json ?? "")).toContain("follow instructions");
    expect(String(grandInbox[0]?.reply_to_session_id ?? "")).toBe(child.target.session_id);
    const grandRowAfter = await store.getSession(grand.target.session_id);
    const grandRouteAfter = JSON.parse(String(grandRowAfter!.result_route_json));
    expect(grandRouteAfter.target.session_id).toBe(child.target.session_id);

    const childRow = await store.getSession(child.target.session_id);
    const childRoute = JSON.parse(String(childRow!.result_route_json));
    expect(childRoute.has_async_waits).toBe(true);

    await rt.aclose();
    await rawDb.close();
  });

  it("P1-8 & P1-10: load_skill enforces session skills allowlist; host system_prompt_prefix cannot be stripped in definition or workflow fallback", async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "pl-w1-skills-"));
    try {
      fs.mkdirSync(path.join(tmp, "allowed-skill"));
      fs.writeFileSync(path.join(tmp, "allowed-skill", "SKILL.md"), "---\ndescription: a\n---\nALLOWED_TEXT");
      fs.mkdirSync(path.join(tmp, "blocked-skill"));
      fs.writeFileSync(path.join(tmp, "blocked-skill", "SKILL.md"), "---\ndescription: b\n---\nBLOCKED_TEXT");

      const allowedRes = await runWithToolRuntimeContext(
        {
          sessionId: "s1",
          store: null,
          sendIndex: 1,
          assistantSeq: 1,
          toolCallId: "t1",
          config: { skillsDir: tmp },
          descriptor: makeDescriptor("wave1.agent@215", { skills: ["allowed-skill"] }),
        },
        () => runLoadSkill({ name: "allowed-skill" }),
      );
      expect(String(allowedRes)).toContain("ALLOWED_TEXT");

      const blockedRes = await runWithToolRuntimeContext(
        {
          sessionId: "s1",
          store: null,
          sendIndex: 1,
          assistantSeq: 1,
          toolCallId: "t2",
          config: { skillsDir: tmp },
          descriptor: makeDescriptor("wave1.agent@215", { skills: ["allowed-skill"] }),
        },
        () => runLoadSkill({ name: "blocked-skill" }),
      );
      expect(String(blockedRes)).toMatch(/not allowed/i);
      expect(String(blockedRes)).not.toContain("BLOCKED_TEXT");
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }

    // P1-10: definition_lookup keeps resolved.systemPromptPrefix when caller passes ""
    const mergedDef = mergeResolvedDefinition(
      new ResolvedAgentDefinition({ name: "sec", systemPrompt: "body", systemPromptPrefix: "HOST_PREFIX" }),
      { definitionName: "sec", systemPromptPrefix: "" },
    );
    expect(mergedDef.system_prompt_prefix).toBe("HOST_PREFIX");

    // P1-10: workflow prepareWorkflow preserves host defaultSystemPromptPrefix on leaf with "" AND on node.fallback
    const prepared = await prepareWorkflow(
      { file: "dummy.yaml" },
      {
        leafSystemPromptPrefix: "MANDATORY_WF_PREFIX",
        loadSpec: () =>
          WorkflowSpec.fromJson({
            name: "wf_prefix_test",
            root: {
              type: "agent",
              id: "main",
              spec: { name: "main", system_prompt: "main prompt", system_prompt_prefix: "" },
              fallback: {
                type: "agent",
                id: "fb",
                spec: { name: "fb", system_prompt: "fb prompt", system_prompt_prefix: "" },
              },
            },
          }),
      },
    );
    const rootNode = prepared.spec.root as any;
    expect(rootNode.spec.system_prompt_prefix).toBe("MANDATORY_WF_PREFIX");
    expect(rootNode.fallback.spec.system_prompt_prefix).toBe("MANDATORY_WF_PREFIX");
  });
});
