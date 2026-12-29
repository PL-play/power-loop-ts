import { AsyncLocalStorage } from "node:async_hooks";
import type { ToolDefinition, ToolHandler, ToolRegistry } from "./tools.js";

export const PASS_TURN_NAME = "pass_turn";
export const PASS_TURN_REASON_MAX = 300;

export const PASS_TURN_DESCRIPTION =
  "这一步的事做完了，结束这一轮（不再继续调用模型）。" +
  "什么时候用：要做的已经做完、结果已经交出去（写出来了或用工具交了），没有别的要做；" +
  "或者在等后台的结果（它好了会叫醒你）。" +
  "只写字、不调工具也会结束这一轮——用它是明确地说「做完了」。reason 写一句为什么结束。";

export const PASS_TURN_TOOL: ToolDefinition = {
  name: PASS_TURN_NAME,
  description: PASS_TURN_DESCRIPTION,
  backgroundAllowed: false,
  inputSchema: {
    type: "object",
    properties: {
      reason: {
        type: "string",
        description: "一句话：为什么结束这一轮（记日志，不展示）。",
      },
    },
    required: ["reason"],
  },
  requiredParams: ["reason"],
};

export interface PassTurnState {
  passed: boolean;
  reason: string | null;
  newInputAfterPass: boolean;
  texts: number;
  workTools: number;
}

const passTurnStorage = new AsyncLocalStorage<PassTurnState>();

export function runWithPassTurnScope<T>(fn: () => T): T {
  return passTurnStorage.run(
    {
      passed: false,
      reason: null,
      newInputAfterPass: false,
      texts: 0,
      workTools: 0,
    },
    fn,
  );
}

export function currentPassTurn(): PassTurnState | null {
  return passTurnStorage.getStore() ?? null;
}

/**
 * Mark the active send as cleanly passed so `AgentPipeline` stops before the next LLM round.
 * Returns `false` when called outside an active send scope.
 */
export function requestPass(reason = ""): boolean {
  const st = passTurnStorage.getStore();
  if (!st) return false;
  st.passed = true;
  st.reason = reason.trim().slice(0, PASS_TURN_REASON_MAX);
  return true;
}

export function notePassStep(wroteText: boolean, toolNames: readonly string[]): void {
  const st = passTurnStorage.getStore();
  if (!st) return;
  if (wroteText) st.texts += 1;
  for (const name of toolNames) {
    if (name !== PASS_TURN_NAME) {
      st.workTools += 1;
    }
  }
}

export function passProgress(): { texts: number; workTools: number } | null {
  const st = passTurnStorage.getStore();
  if (!st) return null;
  return { texts: st.texts, workTools: st.workTools };
}

export function passRequested(): boolean {
  const st = passTurnStorage.getStore();
  return Boolean(st?.passed);
}

export function clearPassRequest(): void {
  const st = passTurnStorage.getStore();
  if (!st) return;
  st.passed = false;
  st.reason = null;
}

export const defaultPassTurnHandler: ToolHandler = (args) => {
  const reason = typeof args.reason === "string" ? args.reason : "";
  if (!requestPass(reason)) {
    return "pass_turn 记下了（当前没有在跑的一轮）。";
  }
  return "这一轮结束了。不用再写别的。";
};

/**
 * Ensure `pass_turn` is present in `registry` without overwriting a host-supplied override.
 */
export function ensurePassTurn(registry: ToolRegistry): ToolRegistry {
  if (!registry.has(PASS_TURN_NAME)) {
    registry.register(PASS_TURN_TOOL, defaultPassTurnHandler);
  }
  return registry;
}
