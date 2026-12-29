import type { LLMMessage } from "../llm/types.js";

export const CHARS_PER_TOKEN = 4;

export interface ContextBudget {
  readonly maxContextTokens: number;
  readonly reserveOutputTokens?: number;
  readonly triggerRatio?: number;
  readonly keepLastN?: number;
}

export function estimateTextTokens(text: string | null | undefined): number {
  if (!text) return 0;
  return Math.max(1, Math.floor(text.length / CHARS_PER_TOKEN));
}

export function estimateMessageTokens(message: LLMMessage | Record<string, unknown>): number {
  const overhead = 4;
  let body: string;
  if (typeof message.content === "string") {
    body = message.content;
  } else if (message.content == null) {
    body = "";
  } else {
    body = JSON.stringify(message.content);
  }
  if (typeof message.reasoning_content === "string") {
    body += message.reasoning_content;
  }
  if (Array.isArray(message.tool_calls) && message.tool_calls.length > 0) {
    body += JSON.stringify(message.tool_calls);
  }
  const name = typeof message.name === "string" ? message.name : "";
  return overhead + estimateTextTokens(body) + estimateTextTokens(name);
}

export function estimateTokens(messages: readonly LLMMessage[]): number {
  let sum = 0;
  for (const m of messages) {
    sum += estimateMessageTokens(m);
  }
  return sum;
}

function assistantToolCallIds(message: LLMMessage): string[] {
  if (message.role !== "assistant" || !Array.isArray(message.tool_calls) || message.tool_calls.length === 0) {
    return [];
  }
  const ids: string[] = [];
  for (const tc of message.tool_calls) {
    if (tc && typeof tc.id === "string" && tc.id.length > 0) {
      ids.push(tc.id);
    }
  }
  return ids;
}

function partitionToolGroups(messages: readonly LLMMessage[]): { unit: LLMMessage[]; valid: boolean }[] {
  const units: { unit: LLMMessage[]; valid: boolean }[] = [];
  let i = 0;
  const n = messages.length;
  while (i < n) {
    const msg = messages[i]!;
    if (msg.role === "tool") {
      // Unattached / orphan tool message is never a valid standalone unit
      units.push({ unit: [msg], valid: false });
      i += 1;
      continue;
    }
    const callIds = assistantToolCallIds(msg);
    if (callIds.length === 0) {
      units.push({ unit: [msg], valid: true });
      i += 1;
      continue;
    }
    const expected = new Set(callIds);
    const answered = new Set<string>();
    let j = i + 1;
    while (j < n) {
      const m = messages[j]!;
      if (m.role !== "tool") break;
      const tid = m.tool_call_id;
      if (typeof tid !== "string" || !expected.has(tid)) break;
      answered.add(tid);
      j += 1;
    }
    let allAnswered = true;
    for (const id of expected) {
      if (!answered.has(id)) {
        allAnswered = false;
        break;
      }
    }
    units.push({ unit: messages.slice(i, j), valid: allAnswered });
    i = j;
  }
  return units;
}

/**
 * Pure middle-trimming preserving leading `system` messages, the last `keepLastN` user exchanges,
 * and atomic `assistant(tool_calls) <-> tool` groups. Returns a new array without mutating input.
 */
export function trimHistory(
  messages: readonly LLMMessage[],
  maxTokens: number,
  options: { keepSystem?: boolean; keepLastN?: number } = {},
): LLMMessage[] {
  const keepSystem = options.keepSystem ?? true;
  const keepLastN = options.keepLastN ?? 2;
  if (messages.length === 0 || maxTokens <= 0) return [];
  if (estimateTokens(messages) <= maxTokens) return [...messages];

  const n = messages.length;
  let sysEnd = 0;
  if (keepSystem) {
    while (sysEnd < n && messages[sysEnd]!.role === "system") {
      sysEnd += 1;
    }
  }

  let exchanges = 0;
  let tailStart = sysEnd;
  let foundTail = false;
  for (let i = n - 1; i >= sysEnd; i--) {
    if (messages[i]!.role === "user") {
      exchanges += 1;
      if (exchanges >= keepLastN) {
        tailStart = i;
        foundTail = true;
        break;
      }
    }
  }
  if (!foundTail) {
    tailStart = sysEnd;
  }

  const systemTokens = estimateTokens(messages.slice(0, sysEnd));
  let tailTokens = estimateTokens(messages.slice(tailStart));

  while (
    tailStart > sysEnd &&
    messages[tailStart - 1]!.role === "tool" &&
    typeof messages[tailStart - 1]!.tool_call_id === "string" &&
    messages[tailStart - 1]!.tool_call_id!.length > 0
  ) {
    const tid = messages[tailStart - 1]!.tool_call_id!;
    let extended = tailStart - 1;
    let matchedIds: string[] = [];
    while (extended > sysEnd) {
      extended -= 1;
      const role = messages[extended]!.role;
      if (role === "tool") continue;
      const callIds = assistantToolCallIds(messages[extended]!);
      if (callIds.length > 0 && callIds.includes(tid)) {
        matchedIds = callIds;
      }
      break;
    }
    if (matchedIds.length === 0) break;
    const expected = new Set(matchedIds);
    const groupSlice = messages.slice(extended, tailStart);
    const answered = new Set<string>();
    let groupValid = true;
    for (const m of groupSlice.slice(1)) {
      if (m.role !== "tool" || typeof m.tool_call_id !== "string" || !expected.has(m.tool_call_id)) {
        groupValid = false;
        break;
      }
      answered.add(m.tool_call_id);
    }
    for (const id of expected) {
      if (!answered.has(id)) {
        groupValid = false;
        break;
      }
    }
    if (!groupValid) break;
    const groupTokens = estimateTokens(groupSlice);
    if (systemTokens + tailTokens <= maxTokens) {
      if (systemTokens + groupTokens + tailTokens > maxTokens) break;
    } else if (groupTokens + tailTokens > maxTokens) {
      break;
    }
    tailStart = extended;
    tailTokens += groupTokens;
  }

  const remaining = maxTokens - tailTokens;
  const bodyBudget = remaining - systemTokens;
  if (bodyBudget < 0) {
    const systemSlice = sysEnd > 0 ? messages.slice(0, sysEnd) : [];
    const tail = messages.slice(tailStart);
    if (tail.length === 0) {
      return systemSlice.length > 0 ? systemSlice : [...messages];
    }
    const reserveSystem = keepSystem && systemSlice.length > 0 && systemTokens < maxTokens;
    const suffixBudget = reserveSystem ? maxTokens - systemTokens : maxTokens;
    const groups = partitionToolGroups(tail);
    const keptUnits: LLMMessage[][] = [];
    let spent = 0;
    for (let i = groups.length - 1; i >= 0; i--) {
      const g = groups[i]!;
      if (!g.valid) continue;
      const cost = estimateTokens(g.unit);
      if (spent + cost > suffixBudget) {
        if (keptUnits.length === 0) {
          // Always retain at least the latest valid unit rather than returning [] for non-empty history.
          keptUnits.push(g.unit);
        }
        break;
      }
      keptUnits.push(g.unit);
      spent += cost;
    }
    keptUnits.reverse();
    while (
      keptUnits.length > 1 &&
      keptUnits[0]?.[0]?.role !== "user" &&
      keptUnits.some((u) => u[0]?.role === "user")
    ) {
      keptUnits.shift();
    }
    const keptFlat = keptUnits.flat();
    return reserveSystem ? [...systemSlice, ...keptFlat] : keptFlat;
  }

  const body: LLMMessage[] = [];
  let spent = systemTokens;
  const limit = maxTokens - tailTokens;
  for (const g of partitionToolGroups(messages.slice(sysEnd, tailStart))) {
    if (!g.valid) continue;
    const cost = estimateTokens(g.unit);
    if (spent + cost > limit) break;
    body.push(...g.unit);
    spent += cost;
  }
  // Drop any orphan tool rows from tail (e.g. if an interleaved durable-image user message sat between assistant(tool_calls) and tool)
  const tailSlice = messages.slice(tailStart);
  const declaredToolIds = new Set<string>();
  for (const m of body) {
    for (const id of assistantToolCallIds(m)) declaredToolIds.add(id);
  }
  const cleanTail: LLMMessage[] = [];
  for (const m of tailSlice) {
    for (const id of assistantToolCallIds(m)) declaredToolIds.add(id);
    if (m.role === "tool" && (typeof m.tool_call_id !== "string" || !declaredToolIds.has(m.tool_call_id))) {
      continue;
    }
    cleanTail.push(m);
  }
  return [...messages.slice(0, sysEnd), ...body, ...cleanTail];
}
