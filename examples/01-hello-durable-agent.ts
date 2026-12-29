/**
 * Example 01: Durable multi-turn agent backed by a local SQLite file.
 *
 * Runs offline with EchoLLMService by default.
 * Set POWER_LOOP_BASE_URL, POWER_LOOP_API_KEY, and POWER_LOOP_MODEL to call a live model.
 *
 * Run:
 *   pnpm exec tsx examples/01-hello-durable-agent.ts
 */
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  createDefaultToolRegistry,
  createLlmServiceFromEnv,
  EchoLLMService,
  StatefulAgentLoop,
} from "../src/index.js";

const dir = mkdtempSync(join(tmpdir(), "power-loop-ex01-"));
const dbPath = join(dir, "agent.db");
const dsn = `sqlite:///${dbPath}`;

const useLiveLlm = Boolean(process.env.POWER_LOOP_API_KEY && process.env.POWER_LOOP_MODEL);
const llm = useLiveLlm ? createLlmServiceFromEnv() : new EchoLLMService({ prefix: "[offline-echo] " });

try {
  // Process 1: start a durable session and complete turn 1
  const agent1 = new StatefulAgentLoop({
    dsn,
    llm,
    toolRegistry: createDefaultToolRegistry({ preset: "core", workspaceDir: process.cwd() }),
    config: { systemPrompt: "You are a concise, durable coding agent." },
  });

  const turn1 = await agent1.send("List the main responsibilities of this repository.");
  console.log(`[turn 1] session=${turn1.sessionId} status=${turn1.status}`);
  console.log(`[turn 1] reply=${turn1.finalText}`);
  await agent1.close();

  // Process 2 (simulated restart): reopen the exact same SQLite database & sessionId
  const agent2 = new StatefulAgentLoop({
    dsn,
    llm,
    toolRegistry: createDefaultToolRegistry({ preset: "core", workspaceDir: process.cwd() }),
    config: { systemPrompt: "You are a concise, durable coding agent." },
  });

  const turn2 = await agent2.send("Now summarize that in one sentence.", {
    sessionId: turn1.sessionId,
  });
  const history = await agent2.listMessages(turn1.sessionId);
  console.log(`[turn 2] session=${turn2.sessionId} status=${turn2.status}`);
  console.log(`[turn 2] reply=${turn2.finalText}`);
  console.log(`[store] persisted active messages across restart: ${history.length}`);

  await agent2.close();
} finally {
  rmSync(dir, { recursive: true, force: true });
}
