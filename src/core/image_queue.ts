import { createContextStore } from "#platform";
import { createAttachmentRef } from "../llm/multimodal.js";
import type { LLMMessage } from "../llm/types.js";

export const MAX_PENDING_PER_SESSION = 8;
const MAX_PENDING_SESSIONS = 1024;

interface QueuedImageEntry {
  message: LLMMessage;
  durable: boolean;
}

const pendingImages = new Map<string, QueuedImageEntry[]>();
const visionCapabilityStorage = createContextStore<boolean | null>();
const imageQueueKeyStorage = createContextStore<string>();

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
