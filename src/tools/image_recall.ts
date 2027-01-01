import { AsyncLocalStorage } from "node:async_hooks";
import * as path from "node:path";
import { getToolRuntimeContext, type ToolDefinition, type ToolHandler } from "../core/tools.js";
import { createAttachmentRef } from "../llm/multimodal.js";
import type { LLMMessage } from "../llm/types.js";
import { displayPath, getRuntimeEnv } from "./env.js";
import { targetToLogicalPath } from "./file_backend.js";

export const MAX_PENDING_PER_SESSION = 8;
const MAX_PENDING_SESSIONS = 1024;

const IMAGE_EXTENSIONS = new Set([".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"]);

interface QueuedImageEntry {
  message: LLMMessage;
  durable: boolean;
}

const pendingImages = new Map<string, QueuedImageEntry[]>();
const visionCapabilityStorage = new AsyncLocalStorage<boolean | null>();
const imageQueueKeyStorage = new AsyncLocalStorage<string>();

function resolveQueueKey(sessionId: string | null | undefined): string | null {
  if (!sessionId) return null;
  const activeKey = imageQueueKeyStorage.getStore();
  if (activeKey && (activeKey === sessionId || activeKey.endsWith(`\0${sessionId}`))) {
    return activeKey;
  }
  return sessionId;
}

function setPendingEntries(key: string, entries: QueuedImageEntry[]): void {
  pendingImages.delete(key);
  pendingImages.set(key, entries);
  while (pendingImages.size > MAX_PENDING_SESSIONS) {
    const oldest = pendingImages.keys().next().value;
    if (oldest === undefined) break;
    pendingImages.delete(oldest);
  }
}

export function runWithModelVisionCapability<T>(seesImages: boolean | null, fn: () => T): T {
  return visionCapabilityStorage.run(seesImages, fn);
}

export function runWithImageQueueKey<T>(queueKey: string, fn: () => T): T {
  return imageQueueKeyStorage.run(queueKey, fn);
}

export function getImageQueueKey(): string | null {
  return imageQueueKeyStorage.getStore() ?? null;
}

/**
 * Whether the active `AgentPipeline` loop's model declares `supportsImageInput: true` (`true`),
 * explicitly does not (`false`), or is unknown / outside a loop (`null`).
 */
export function currentModelSeesImages(): boolean | null {
  const val = visionCapabilityStorage.getStore();
  return val === undefined ? null : val;
}

export function queueImageForNextRound(
  sessionId: string | null | undefined,
  options: { path: string; note?: string; ref?: string; durable?: boolean },
): boolean {
  const key = resolveQueueKey(sessionId);
  if (!key || !options.path) return false;
  if (currentModelSeesImages() === false) return false;

  const blocks: Record<string, unknown>[] = [];
  if (options.note) {
    blocks.push({ type: "text", text: options.note });
  }
  blocks.push({
    type: "attachment",
    attachment: createAttachmentRef(options.path, { ref: options.ref ?? "" }),
  });

  const q = pendingImages.get(key) ?? [];
  if (q.length >= MAX_PENDING_PER_SESSION) return false;
  q.push({
    message: { role: "user", content: blocks },
    durable: options.durable ?? true,
  });
  setPendingEntries(key, q);
  return true;
}

export function queueImagesForNextRound(
  sessionId: string | null | undefined,
  images: readonly [string, string][],
  options: { note?: string; durable?: boolean } = {},
): number {
  const key = resolveQueueKey(sessionId);
  if (!key || currentModelSeesImages() === false) return 0;
  const blocks: Record<string, unknown>[] = [];
  if (options.note) {
    blocks.push({ type: "text", text: options.note });
  }
  let accepted = 0;
  for (const [imgPath, ref] of images) {
    if (!imgPath) continue;
    blocks.push({
      type: "attachment",
      attachment: createAttachmentRef(imgPath, { ref }),
    });
    accepted += 1;
  }
  if (accepted === 0) return 0;
  const q = pendingImages.get(key) ?? [];
  if (q.length >= MAX_PENDING_PER_SESSION) return 0;
  q.push({
    message: { role: "user", content: blocks },
    durable: options.durable ?? true,
  });
  setPendingEntries(key, q);
  return accepted;
}

export function drainQueuedImages(sessionId: string | null | undefined): {
  durable: LLMMessage[];
  ephemeral: LLMMessage[];
} {
  const key = resolveQueueKey(sessionId);
  if (!key) return { durable: [], ephemeral: [] };
  const items = pendingImages.get(key);
  if (!items || items.length === 0) return { durable: [], ephemeral: [] };
  pendingImages.delete(key);
  const durable: LLMMessage[] = [];
  const ephemeral: LLMMessage[] = [];
  for (const item of items) {
    if (item.durable) durable.push(item.message);
    else ephemeral.push(item.message);
  }
  return { durable, ephemeral };
}

export function discardQueuedImages(sessionId: string | null | undefined): void {
  const key = resolveQueueKey(sessionId);
  if (key) pendingImages.delete(key);
}

// ── current_time ──

export const CURRENT_TIME_DEFINITION: ToolDefinition = {
  name: "current_time",
  description: "Return the current local date, time, weekday, and UTC timestamp.",
  inputSchema: { type: "object", properties: {} },
};

export const runCurrentTime: ToolHandler = () => {
  const now = new Date();
  const weekday = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"][
    now.getDay()
  ]!;
  const pad = (n: number) => String(n).padStart(2, "0");
  const local = `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())} ${pad(now.getHours())}:${pad(now.getMinutes())}:${pad(now.getSeconds())}`;
  return `${local} (${weekday}) | UTC: ${now.toISOString()}`;
};

// ── view_image ──

export const VIEW_IMAGE_DEFINITION: ToolDefinition = {
  name: "view_image",
  description:
    "Attach one workspace image file (png / jpg / webp / gif / bmp) to the next model turn for visual inspection. " +
    "Returns an error if the current model does not support image input.",
  inputSchema: {
    type: "object",
    properties: {
      path: {
        type: "string",
        description: "Workspace-relative path, absolute workspace path, or @workspace/...",
      },
      question: { type: "string", description: "Optional: what to look for — shown with the image." },
    },
    required: ["path"],
  },
  requiredParams: ["path"],
};

export const runViewImage: ToolHandler = async (args) => {
  try {
    const rawPath = String(args.path ?? "").trim();
    if (!rawPath) return "Error: path is required";
    const env = getRuntimeEnv();
    const backend = env.effectiveFileBackend;
    const target = backend.resolveTarget(rawPath, env, "read");
    const fp = targetToLogicalPath(target);
    const st = await backend.stat(target);
    if (!st) return `Error: image file not found: ${displayPath(fp, env)}`;
    if (st.isDirectory) return `Error: path is a directory: ${displayPath(fp, env)}`;
    if (!st.isFile) return `Error: path is not a regular file: ${displayPath(fp, env)}`;
    const ext = path.extname(fp).toLowerCase();
    if (!IMAGE_EXTENSIONS.has(ext)) {
      return `Error: unsupported image type '${ext}' (supported: png, jpg, jpeg, webp, gif, bmp)`;
    }

    if (currentModelSeesImages() === false) {
      return (
        `Cannot show ${displayPath(fp, env)}: the current model does not support image input. ` +
        "Do not guess or describe the image contents; use a vision-capable tool or ask the user to describe it."
      );
    }

    const toolCtx = getToolRuntimeContext();
    const sid = getImageQueueKey() ?? toolCtx?.sessionId;
    if (!sid) {
      return `Error: could not queue image ${displayPath(fp, env)} (no active agent session or run context).`;
    }
    const question = typeof args.question === "string" && args.question.trim() ? args.question.trim() : "";
    const note = question
      ? `[view_image: ${displayPath(fp, env)}] ${question}`
      : `[view_image: ${displayPath(fp, env)}]`;
    const queued = queueImageForNextRound(sid, { path: fp, note, ref: displayPath(fp, env), durable: true });
    if (!queued) {
      return `Error: could not queue image ${displayPath(fp, env)} (pending image queue is full or vision is disabled).`;
    }
    return `Image queued for your next round: ${displayPath(fp, env)}. Inspect it when it arrives.`;
  } catch (err) {
    return `Error: ${err instanceof Error ? err.message : String(err)}`;
  }
};
