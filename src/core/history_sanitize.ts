import { createHash } from "node:crypto";
import type { LLMContent, LLMMessage, LLMToolCall } from "../llm/types.js";
import {
  canonicalCompactJson,
  cpLen,
  cpSlice,
  sanitizeLoneSurrogates,
  sanitizeToolName,
} from "./projection.js";

const SAFE_ID_RE = /^[A-Za-z0-9_-]{1,40}$/;

function sha256Hex(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  if (!v || typeof v !== "object" || Array.isArray(v)) return false;
  const proto = Object.getPrototypeOf(v);
  return proto === Object.prototype || proto === null;
}

function cloneMessage(msg: LLMMessage): LLMMessage {
  const cloned: LLMMessage = { ...msg };
  if (Array.isArray(msg.tool_calls)) {
    cloned.tool_calls = msg.tool_calls.map((tc) => {
      if (!tc || typeof tc !== "object") return tc;
      const rec = tc as unknown as Record<string, unknown>;
      if (isPlainObject(rec.function)) {
        return { ...tc, function: { ...(rec.function as Record<string, unknown>) } } as LLMToolCall;
      }
      return { ...tc };
    });
  }
  if (Array.isArray(msg.thinking_blocks)) {
    cloned.thinking_blocks = msg.thinking_blocks.map((tb) => (tb && typeof tb === "object" ? { ...tb } : tb));
  }
  return cloned;
}

export function repairJsonArgs(raw: unknown): string {
  if (raw === null || raw === undefined) return "{}";
  if (isPlainObject(raw)) return canonicalCompactJson(raw);
  if (typeof raw === "string") {
    const cleanRaw = sanitizeLoneSurrogates(raw);
    const trimmed = cleanRaw.trim();
    if (!trimmed) return "{}";
    try {
      const parsed: unknown = JSON.parse(trimmed);
      if (isPlainObject(parsed)) return cleanRaw;
      return canonicalCompactJson({ _value: parsed });
    } catch {
      return canonicalCompactJson({ _raw: cleanRaw });
    }
  }
  if (Array.isArray(raw) || typeof raw === "number" || typeof raw === "boolean") {
    return canonicalCompactJson({ _value: raw });
  }
  return "{}";
}

function joinContent(left: LLMContent | null | undefined, right: LLMContent | null | undefined): LLMContent {
  if (!left || (typeof left === "string" && left.length === 0)) {
    return right ?? "";
  }
  if (!right || (typeof right === "string" && right.length === 0)) {
    return left;
  }
  if (typeof left === "string" && typeof right === "string") {
    return `${left}\n\n${right}`;
  }
  const toBlocks = (v: LLMContent): Record<string, unknown>[] =>
    Array.isArray(v) ? v : [{ type: "text", text: v }];
  return [...toBlocks(left), ...toBlocks(right)];
}

export function snippet120(val: unknown): string {
  const s = sanitizeLoneSurrogates(val == null ? "" : String(val))
    .replace(/\n/g, " ")
    .trim();
  if (cpLen(s) <= 120) return s;
  return `${cpSlice(s, 120)}…`;
}

export function formatArchivedToolStep(toolName: string, resultContent: unknown): string {
  return `[Archived history] Earlier step used tool "${toolName}" and got result: ${snippet120(resultContent)}`;
}

export function formatArchivedInterruptedTool(toolName: string): string {
  return `[Archived history] Earlier interrupted tool execution (${toolName}) was closed without a recorded result.`;
}

function createIdAllocator(): (rawId: string, sanitizedName: string, repairedArgs: string) => string {
  const usedIds = new Set<string>();
  const collisionCount = new Map<string, number>();
  const emptyOcc = new Map<string, number>();

  return (rawId: string, sanitizedName: string, repairedArgs: string): string => {
    if (rawId) {
      if (SAFE_ID_RE.test(rawId) && !usedIds.has(rawId)) {
        usedIds.add(rawId);
        collisionCount.set(rawId, (collisionCount.get(rawId) ?? 0) + 1);
        return rawId;
      }
      let k = collisionCount.get(rawId) ?? 0;
      while (true) {
        collisionCount.set(rawId, k + 1);
        const seed = k === 0 ? rawId : `${rawId}#${k}`;
        const cid = `cid_${sha256Hex(seed).slice(0, 16)}`;
        if (!usedIds.has(cid)) {
          usedIds.add(cid);
          return cid;
        }
        k += 1;
      }
    }
    const bucketKey = `${sanitizedName}\0${repairedArgs}`;
    let occ = emptyOcc.get(bucketKey) ?? 0;
    while (true) {
      emptyOcc.set(bucketKey, occ + 1);
      const seed = `empty:${sanitizedName}:${repairedArgs}#${occ}`;
      const cid = `cid_${sha256Hex(seed).slice(0, 16)}`;
      if (!usedIds.has(cid)) {
        usedIds.add(cid);
        return cid;
      }
      occ += 1;
    }
  };
}

/**
 * 0-SQL in-memory tool-call protocol alignment with exact source-index map
 * (`null` for synthetic closure rows) so `StatefulAgentLoop` and `LiveAppAiHost`
 * keep `seqs`/`ords` 1:1 aligned without duplicate-text mis-matching.
 */
export function alignToolCallsWithIndexMap(messages: readonly LLMMessage[]): {
  messages: LLMMessage[];
  sourceIndices: (number | null)[];
} {
  const out: LLMMessage[] = [];
  const sourceIndices: (number | null)[] = [];
  const allocateId = createIdAllocator();

  let pendingRemap = new Map<string, { rewrittenId: string; name: string }[]>();
  let openCalls: { rewrittenId: string; name: string }[] = [];

  const flushDangling = (): void => {
    if (openCalls.length === 0) return;
    for (const entry of openCalls) {
      out.push({
        role: "tool",
        tool_call_id: entry.rewrittenId,
        name: entry.name,
        content: "[interrupted: tool result missing]",
      });
      sourceIndices.push(null);
    }
    openCalls = [];
    pendingRemap = new Map();
  };

  for (let idx = 0; idx < messages.length; idx++) {
    const msg = cloneMessage(messages[idx]!);

    if (msg.role === "tool") {
      const rawTid = typeof msg.tool_call_id === "string" ? msg.tool_call_id.trim() : "";
      const queue = pendingRemap.get(rawTid);
      if (!queue || queue.length === 0) {
        continue;
      }
      const entry = queue.shift()!;
      const openIdx = openCalls.findIndex((c) => c.rewrittenId === entry.rewrittenId);
      if (openIdx >= 0) openCalls.splice(openIdx, 1);
      msg.tool_call_id = entry.rewrittenId;
      msg.name = entry.name;
      out.push(msg);
      sourceIndices.push(idx);
      continue;
    }

    if (openCalls.length > 0) {
      flushDangling();
    } else {
      pendingRemap = new Map();
    }

    if (msg.role === "assistant") {
      let rawCalls: unknown = msg.tool_calls;
      if (typeof rawCalls === "string") {
        try {
          rawCalls = JSON.parse(rawCalls);
        } catch {
          rawCalls = [];
        }
      }
      if (Array.isArray(rawCalls) && rawCalls.length > 0) {
        const nextRemap = new Map<string, { rewrittenId: string; name: string }[]>();
        const nextOpen: { rewrittenId: string; name: string }[] = [];
        const rewrittenCalls: LLMToolCall[] = [];
        for (const rawTc of rawCalls) {
          if (!rawTc || typeof rawTc !== "object") continue;
          const tc = rawTc as Record<string, unknown>;
          const fn = isPlainObject(tc.function) ? tc.function : null;
          const rawName = fn ? fn.name : tc.name;
          const rawArgs = fn ? fn.arguments : tc.arguments;
          const sname = sanitizeToolName(rawName);
          if (sname === null) continue;
          const repairedArgs = repairJsonArgs(rawArgs);
          const rawId = typeof tc.id === "string" ? tc.id.trim() : "";
          const cid = allocateId(rawId, sname, repairedArgs);
          const list = nextRemap.get(rawId) ?? [];
          list.push({ rewrittenId: cid, name: sname });
          nextRemap.set(rawId, list);
          nextOpen.push({ rewrittenId: cid, name: sname });
          rewrittenCalls.push({
            id: cid,
            type: "function",
            function: { name: sname, arguments: repairedArgs },
          });
        }
        if (rewrittenCalls.length > 0) {
          msg.tool_calls = rewrittenCalls;
          out.push(msg);
          sourceIndices.push(idx);
          pendingRemap = nextRemap;
          openCalls = nextOpen;
          continue;
        }
        delete msg.tool_calls;
      }
    }

    out.push(msg);
    sourceIndices.push(idx);
  }

  if (openCalls.length > 0) {
    flushDangling();
  }

  return { messages: out, sourceIndices };
}

export function alignToolCalls(messages: readonly LLMMessage[]): LLMMessage[] {
  return alignToolCallsWithIndexMap(messages).messages;
}

export interface SanitizeRequestOptions {
  strict?: boolean;
  targetModel?: string | null;
  /** Unconditionally strip `reasoning_content` and `thinking_blocks` even when `_reasoning_model` is absent. */
  stripReasoning?: boolean;
}

/**
 * Line 2 normative 5-pass, 13-rule 0-SQL pre-LLM sanitizer (Spec 04 §1.4.2 / Design 288 Rev.3).
 */
export function sanitizeRequestMessagesList(
  messages: readonly LLMMessage[],
  options: SanitizeRequestOptions = {},
): LLMMessage[] {
  const strict = Boolean(options.strict);
  const targetModel = options.targetModel ?? null;
  const stripReasoning = Boolean(options.stripReasoning);

  // Pass 0: metadata & cross-model reasoning strip
  const pass0: LLMMessage[] = [];
  for (const orig of messages) {
    const msg = cloneMessage(orig);
    const rec = msg as Record<string, unknown>;
    const origin = rec._reasoning_model;
    delete rec._reasoning_model;
    if (
      stripReasoning ||
      (targetModel !== null && origin !== undefined && origin !== null && (!origin || origin !== targetModel))
    ) {
      delete msg.reasoning_content;
      delete msg.thinking_blocks;
    }
    for (const k of Object.keys(rec)) {
      if (k.startsWith("_")) {
        delete rec[k];
      }
    }
    pass0.push(msg);
  }

  // Pass 1: role normalization, tool validation & deterministic index-free remap
  const allocateId = createIdAllocator();
  let pendingRemap = new Map<string, { rewrittenId: string; name: string }[]>();
  const pass1: LLMMessage[] = [];
  let seenNonSystem = false;

  for (const msg of pass0) {
    const rec = msg as Record<string, unknown>;
    const role = String(msg.role ?? "");
    const meta = isPlainObject(rec.meta) ? rec.meta : {};
    const isNotice = role === "system_notice" || meta.kind === "system_notice";

    if (isNotice) {
      const rawC = msg.content;
      if (typeof rawC === "string") {
        const text = rawC.trim();
        if (!text) continue;
        const wrapped = text.startsWith("[system_notice") ? text : `[system_notice · ${text}]`;
        pass1.push({ role: "user", content: wrapped });
      } else {
        if (!rawC || (Array.isArray(rawC) && rawC.length === 0)) continue;
        pass1.push({ role: "user", content: joinContent("[system_notice]", rawC) });
      }
      seenNonSystem = true;
      pendingRemap = new Map();
      continue;
    }

    if (role === "system") {
      if (seenNonSystem) {
        const prefix =
          typeof msg.name === "string" && msg.name.startsWith("memory_")
            ? "[Recalled Memory]\n"
            : "[System Context]\n";
        const content: LLMContent =
          typeof msg.content === "string"
            ? `${prefix}${msg.content}`
            : Array.isArray(msg.content)
              ? [{ type: "text", text: prefix }, ...msg.content]
              : `${prefix}${String(msg.content ?? "")}`;
        const outMsg: LLMMessage = { role: "user", content };
        if (msg.name) outMsg.name = msg.name;
        pendingRemap = new Map();
        pass1.push(outMsg);
      } else {
        pass1.push(msg);
      }
      continue;
    }

    if (role === "assistant") {
      let rawCalls: unknown = msg.tool_calls;
      if (typeof rawCalls === "string") {
        try {
          rawCalls = JSON.parse(rawCalls);
        } catch {
          rawCalls = [];
        }
      }
      if (!Array.isArray(rawCalls)) rawCalls = [];
      const calls: LLMToolCall[] = [];
      const turnRemap = new Map<string, { rewrittenId: string; name: string }[]>();
      for (const rawTc of rawCalls as unknown[]) {
        if (!rawTc || typeof rawTc !== "object") continue;
        const tc = rawTc as Record<string, unknown>;
        const fn = isPlainObject(tc.function) ? tc.function : null;
        const rawName = fn ? fn.name : tc.name;
        const rawArgs = fn ? fn.arguments : tc.arguments;
        const sname = sanitizeToolName(rawName);
        if (sname === null) continue;
        const repairedArgs = repairJsonArgs(rawArgs);
        const rawCid = typeof tc.id === "string" ? tc.id.trim() : "";
        const cid = allocateId(rawCid, sname, repairedArgs);
        const q = turnRemap.get(rawCid) ?? [];
        q.push({ rewrittenId: cid, name: sname });
        turnRemap.set(rawCid, q);
        calls.push({
          id: cid,
          type: "function",
          function: { name: sname, arguments: repairedArgs },
        });
      }
      if (calls.length > 0) {
        msg.tool_calls = calls;
        pendingRemap = turnRemap;
        seenNonSystem = true;
        pass1.push(msg);
      } else {
        delete msg.tool_calls;
        const c = msg.content;
        if (
          c === null ||
          c === undefined ||
          (typeof c === "string" && !c.trim()) ||
          (Array.isArray(c) && c.length === 0)
        ) {
          continue;
        }
        pendingRemap = new Map();
        seenNonSystem = true;
        pass1.push(msg);
      }
      continue;
    }

    if (role === "tool") {
      const rawTid = typeof msg.tool_call_id === "string" ? msg.tool_call_id.trim() : "";
      const q = pendingRemap.get(rawTid);
      if (!q || q.length === 0) continue;
      const entry = q.shift()!;
      msg.tool_call_id = entry.rewrittenId;
      msg.name = entry.name;
      seenNonSystem = true;
      pass1.push(msg);
      continue;
    }

    pendingRemap = new Map();
    seenNonSystem = true;
    pass1.push(msg);
  }

  // Pass 2: dangling tool closure
  const pass2: LLMMessage[] = [];
  let openCalls: { id: string; name: string }[] = [];

  const flushOpen = (): void => {
    for (const c of openCalls) {
      pass2.push({
        role: "tool",
        tool_call_id: c.id,
        name: c.name,
        content: "[interrupted: tool result missing]",
      });
    }
    openCalls = [];
  };

  for (const msg of pass1) {
    if (msg.role === "tool") {
      const tid = msg.tool_call_id;
      const matchIdx = openCalls.findIndex((c) => c.id === tid);
      if (matchIdx >= 0) {
        openCalls.splice(matchIdx, 1);
        pass2.push(msg);
      }
      continue;
    }
    if (openCalls.length > 0) flushOpen();
    pass2.push(msg);
    if (msg.role === "assistant" && Array.isArray(msg.tool_calls) && msg.tool_calls.length > 0) {
      openCalls = msg.tool_calls.map((tc) => ({ id: tc.id, name: tc.function.name }));
    }
  }
  if (openCalls.length > 0) flushOpen();

  // Pass 3: strict archival fold (anti-imitation prose, removing tool_calls/name/tool_call_id)
  let pass3: LLMMessage[];
  if (strict) {
    let boundary = 0;
    for (let i = 0; i < pass2.length; i++) {
      const m = pass2[i]!;
      if (m.role === "user" || (Array.isArray(m.tool_calls) && m.tool_calls.length > 0)) {
        boundary = i;
      }
    }
    pass3 = [];
    let i = 0;
    while (i < pass2.length) {
      const m = pass2[i]!;
      if (i < boundary && m.role === "assistant" && Array.isArray(m.tool_calls) && m.tool_calls.length > 0) {
        const callNames = new Map<string, string>();
        for (const tc of m.tool_calls) callNames.set(tc.id, tc.function.name);
        const parts: string[] = [];
        if (typeof m.content === "string" && m.content.trim()) {
          parts.push(m.content.trim());
        }
        let j = i + 1;
        while (j < boundary && pass2[j]!.role === "tool") {
          const tm = pass2[j]!;
          const tname = tm.name || callNames.get(String(tm.tool_call_id ?? "")) || "tool";
          parts.push(formatArchivedToolStep(tname, tm.content));
          j += 1;
        }
        pass3.push({ role: "assistant", content: parts.join("\n") || "[Archived history]" });
        i = j;
        continue;
      }
      if (i < boundary && m.role === "tool") {
        const tname = m.name || "tool";
        pass3.push({ role: "assistant", content: formatArchivedToolStep(tname, m.content) });
        i += 1;
        continue;
      }
      pass3.push(m);
      i += 1;
    }
  } else {
    pass3 = pass2;
  }

  // Pass 4: consecutive same-role merge (system, user, assistant when prev has no tool_calls)
  const out: LLMMessage[] = [];
  for (const msg of pass3) {
    const prev = out[out.length - 1];
    if (
      prev &&
      msg.role === prev.role &&
      (msg.role === "system" || msg.role === "user" || msg.role === "assistant") &&
      !(msg.role === "assistant" && Array.isArray(prev.tool_calls) && prev.tool_calls.length > 0)
    ) {
      prev.content = joinContent(prev.content, msg.content);
      if (msg.tool_calls && msg.tool_calls.length > 0) {
        prev.tool_calls = msg.tool_calls;
      }
      if (msg.reasoning_content) {
        prev.reasoning_content = prev.reasoning_content
          ? `${prev.reasoning_content}\n\n${msg.reasoning_content}`
          : msg.reasoning_content;
      }
      if (msg.thinking_blocks && msg.thinking_blocks.length > 0) {
        prev.thinking_blocks = [...(prev.thinking_blocks ?? []), ...msg.thinking_blocks];
      }
    } else {
      out.push(msg);
    }
  }

  return out;
}

/**
 * 0-SQL pre-LLM wire sanitizer returning `{ messages, systemPrompt }` with leading
 * `role: "system"` collapsed into `systemPrompt` so OpenAI-compat providers never receive
 * duplicate leading system messages.
 */
export function sanitizeRequestMessages(
  messages: readonly LLMMessage[],
  systemPrompt: string,
  options: SanitizeRequestOptions = {},
): { messages: LLMMessage[]; systemPrompt: string } {
  let cleaned = sanitizeRequestMessagesList(messages, options);
  let effectiveSystemPrompt = systemPrompt;
  if (cleaned.length > 0 && cleaned[0]!.role === "system") {
    const leadText =
      typeof cleaned[0]!.content === "string"
        ? cleaned[0]!.content
        : JSON.stringify(cleaned[0]!.content ?? "");
    if (leadText.trim()) {
      effectiveSystemPrompt = effectiveSystemPrompt ? `${effectiveSystemPrompt}\n\n${leadText}` : leadText;
    }
    cleaned = cleaned.slice(1);
  }
  return { messages: cleaned, systemPrompt: effectiveSystemPrompt };
}

function assistantPlainText(content: unknown): string {
  if (typeof content === "string") return content.trim();
  if (Array.isArray(content)) {
    return content
      .map((b) =>
        b && typeof b === "object" && (b as Record<string, unknown>).type === "text"
          ? String((b as Record<string, unknown>).text ?? "").trim()
          : "",
      )
      .filter(Boolean)
      .join("\n");
  }
  return "";
}

/**
 * Line 3 fallback: fold tool rounds into anti-imitation archival text safely.
 */
export function foldOlderToolRoundsForRetry(
  messages: readonly LLMMessage[],
  options: { historicalEndIdx?: number | null } = {},
): { messages: LLMMessage[]; historicalFoldedText: string; currentTurnFoldedText: string } {
  const sanitized = sanitizeRequestMessagesList(messages, { stripReasoning: true });
  let lastUserIdx = -1;
  for (let i = sanitized.length - 1; i >= 0; i--) {
    if (sanitized[i]!.role === "user") {
      lastUserIdx = i;
      break;
    }
  }
  let histBoundary: number;
  if (options.historicalEndIdx != null) {
    const rawHistLen = Math.max(0, Math.min(options.historicalEndIdx, messages.length));
    const sanitizedHistLen =
      rawHistLen > 0
        ? sanitizeRequestMessagesList(messages.slice(0, rawHistLen), { stripReasoning: true }).length
        : 0;
    const cap = lastUserIdx !== -1 ? lastUserIdx : sanitized.length;
    histBoundary = Math.min(sanitizedHistLen, cap);
  } else {
    histBoundary = lastUserIdx !== -1 ? lastUserIdx : 0;
  }

  const fold = (foldActiveTurn: boolean): { result: LLMMessage[]; foldedLines: string[] } => {
    const result: LLMMessage[] = [];
    const foldedLines: string[] = [];
    let i = 0;
    while (i < sanitized.length) {
      const m = sanitized[i]!;
      const isLeadingSys = i === 0 && m.role === "system";
      const inActiveTurn = i >= histBoundary;
      if (isLeadingSys || (!foldActiveTurn && inActiveTurn)) {
        result.push(m);
        i += 1;
        continue;
      }
      if (m.role === "assistant" && Array.isArray(m.tool_calls) && m.tool_calls.length > 0) {
        const callNames = new Map<string, string>();
        for (const tc of m.tool_calls) callNames.set(tc.id, tc.function.name);
        const parts: string[] = [];
        const lead = assistantPlainText(m.content);
        if (lead) parts.push(lead);
        let j = i + 1;
        while (j < sanitized.length && sanitized[j]!.role === "tool") {
          const tm = sanitized[j]!;
          const tname = tm.name || callNames.get(String(tm.tool_call_id ?? "")) || "tool";
          parts.push(formatArchivedToolStep(tname, tm.content));
          j += 1;
        }
        const foldedText = parts.join("\n") || "[Archived history]";
        foldedLines.push(foldedText);
        result.push({ role: "assistant", content: foldedText });
        i = j;
        continue;
      }
      result.push(m);
      i += 1;
    }
    return { result, foldedLines };
  };

  let { result, foldedLines: histFolded } = fold(false);
  let curFolded: string[] = [];
  if (histFolded.length === 0) {
    const activeRes = fold(true);
    result = activeRes.result;
    curFolded = activeRes.foldedLines;
  }
  const cleaned = sanitizeRequestMessagesList(result, { stripReasoning: true });
  return {
    messages: cleaned,
    historicalFoldedText: histFolded.join("\n"),
    currentTurnFoldedText: curFolded.join("\n"),
  };
}

/**
 * Line 3 (per-send_index): fold historical tool rounds attributed to each turn's
 * ORIGINAL `_source_send_index` using anti-imitation archival prose.
 */
export function foldToolRoundsWithMessages(
  messages: readonly LLMMessage[],
  options: { currentSendIndex: number; historicalEndIdx?: number | null },
): {
  messages: LLMMessage[];
  foldedBySend: Map<number, string>;
  foldedMessagesBySend: Map<number, LLMMessage[]>;
  historicalFoldedText: string;
  currentTurnFoldedText: string;
} {
  const hasAnyTagged = messages.some((m) => {
    const rawSi = (m as Record<string, unknown>)._source_send_index;
    return typeof rawSi === "number" && Number.isFinite(rawSi);
  });
  const histBoundary = options.historicalEndIdx ?? 0;
  const assistantPartsBySend = new Map<number, string[]>();
  const turnMessagesBySend = new Map<number, LLMMessage[]>();
  const foldedSends = new Set<number>();
  const out: LLMMessage[] = [];

  let i = 0;
  while (i < messages.length) {
    const m = messages[i]!;
    const rawSi = (m as Record<string, unknown>)._source_send_index;
    const hasRawSi = typeof rawSi === "number" && Number.isFinite(rawSi);
    const inHist = hasAnyTagged ? hasRawSi : i < histBoundary;
    if (inHist) {
      if (m.role === "assistant") {
        const srcSi = hasRawSi ? Math.trunc(rawSi) : Math.max(1, options.currentSendIndex - 1);
        if (Array.isArray(m.tool_calls) && m.tool_calls.length > 0) {
          const callNames = new Map<string, string>();
          for (const tc of m.tool_calls) callNames.set(tc.id, tc.function?.name || "tool");
          const parts: string[] = [];
          const lead = assistantPlainText(m.content);
          if (lead) parts.push(lead);
          let j = i + 1;
          while (j < messages.length && messages[j]!.role === "tool") {
            const tm = messages[j]!;
            const tname = tm.name || callNames.get(String(tm.tool_call_id ?? "")) || "tool";
            parts.push(formatArchivedToolStep(tname, tm.content));
            j += 1;
          }
          const ftxt = parts.join("\n") || "[Archived history]";
          foldedSends.add(srcSi);
          const pList = assistantPartsBySend.get(srcSi) ?? [];
          pList.push(ftxt);
          assistantPartsBySend.set(srcSi, pList);
          const foldedMsg: LLMMessage = {
            role: "assistant",
            content: ftxt,
            _source_send_index: srcSi,
          };
          const mList = turnMessagesBySend.get(srcSi) ?? [];
          mList.push(foldedMsg);
          turnMessagesBySend.set(srcSi, mList);
          out.push(foldedMsg);
          i = j;
          continue;
        }
        const finalPart = assistantPlainText(m.content);
        if (finalPart) {
          const pList = assistantPartsBySend.get(srcSi) ?? [];
          pList.push(finalPart);
          assistantPartsBySend.set(srcSi, pList);
        }
        const mList = turnMessagesBySend.get(srcSi) ?? [];
        mList.push(m);
        turnMessagesBySend.set(srcSi, mList);
      } else if (hasRawSi) {
        const si = Math.trunc(rawSi);
        const mList = turnMessagesBySend.get(si) ?? [];
        mList.push(m);
        turnMessagesBySend.set(si, mList);
      }
    }
    out.push(m);
    i += 1;
  }

  if (foldedSends.size > 0) {
    const cleaned = sanitizeRequestMessagesList(out, { stripReasoning: true });
    const foldedBySend = new Map<number, string>();
    const foldedMessagesBySend = new Map<number, LLMMessage[]>();
    const allFoldedTexts: string[] = [];
    for (const si of [...foldedSends].sort((a, b) => a - b)) {
      const joined = (assistantPartsBySend.get(si) ?? []).join("\n");
      foldedBySend.set(si, joined);
      if (joined) allFoldedTexts.push(joined);
      const tMsgs = turnMessagesBySend.get(si);
      if (tMsgs && tMsgs.length > 0) {
        foldedMessagesBySend.set(si, sanitizeRequestMessagesList(tMsgs, { stripReasoning: true }));
      }
    }
    return {
      messages: cleaned,
      foldedBySend,
      foldedMessagesBySend,
      historicalFoldedText: allFoldedTexts.join("\n"),
      currentTurnFoldedText: "",
    };
  }

  const fallback = foldOlderToolRoundsForRetry(messages, {
    historicalEndIdx: hasAnyTagged ? null : options.historicalEndIdx,
  });
  return {
    messages: fallback.messages,
    foldedBySend: new Map(),
    foldedMessagesBySend: new Map(),
    historicalFoldedText: fallback.historicalFoldedText,
    currentTurnFoldedText: fallback.currentTurnFoldedText,
  };
}
