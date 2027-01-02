import { AsyncLocalStorage } from "node:async_hooks";
import { createHash, randomBytes, randomUUID } from "node:crypto";
import * as fs from "node:fs";
import * as path from "node:path";
import { getRuntimeEnv } from "../tools/env.js";
import { isLocalFileBackend, lexicalCanonicalizePath } from "../tools/file_backend.js";
import { loadSkillDescriptionsAsync as loadSkillsAsync, SkillLoader } from "../tools/skills.js";
import type { AttachmentRefLike, ContextStore, PlatformAdapter } from "./types.js";

export const isBrowser = false;

export function createContextStore<T>(): ContextStore<T> {
  return new AsyncLocalStorage<T>();
}

export function sha256Hex(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

export function randomUuid(): string {
  return randomUUID();
}

export function randomHex(byteLength: number): string {
  return randomBytes(byteLength).toString("hex");
}

export function utf8ByteLength(text: string): number {
  return Buffer.byteLength(text, "utf8");
}

export function bytesToBase64(bytes: Uint8Array): string {
  return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString("base64");
}

export function normalizeAttachmentPath(filePath: string): string {
  const trimmed = filePath.trim();
  if (
    trimmed.startsWith("@workspace/") ||
    trimmed === "@workspace" ||
    trimmed.startsWith("@home/") ||
    trimmed === "@home"
  ) {
    return trimmed;
  }
  const env = getRuntimeEnv();
  return isLocalFileBackend(env.fileBackend) ? path.resolve(trimmed) : lexicalCanonicalizePath(trimmed);
}

export function readLocalAttachmentBytesSync(filePath: string, maxBytes: number): Uint8Array {
  // Open non-blocking so named pipes (FIFOs) never hang the event loop before fstatSync rejects them.
  const openFlags = fs.constants.O_RDONLY | (fs.constants.O_NONBLOCK ?? 0);
  const fd = fs.openSync(filePath, openFlags);
  try {
    const st = fs.fstatSync(fd);
    if (!st.isFile()) {
      throw new Error("Attachment path is not a regular file");
    }
    if (st.size > maxBytes) {
      throw new Error(`Attachment exceeds maximum size (${maxBytes} bytes)`);
    }
    const chunks: Buffer[] = [];
    let total = 0;
    const scratch = Buffer.allocUnsafe(64 * 1024);
    while (true) {
      const n = fs.readSync(fd, scratch, 0, scratch.length, null);
      if (n <= 0) break;
      total += n;
      if (total > maxBytes) {
        throw new Error(`Attachment exceeds maximum size (${maxBytes} bytes)`);
      }
      chunks.push(Buffer.from(scratch.subarray(0, n)));
    }
    return total === 0 ? new Uint8Array(0) : Buffer.concat(chunks, total);
  } finally {
    try {
      fs.closeSync(fd);
    } catch {
      // ignore close errors
    }
  }
}

export async function readDefaultAttachmentBytesAsync(
  ref: AttachmentRefLike,
  maxBytes: number,
): Promise<Uint8Array | null> {
  const env = getRuntimeEnv();
  if (!isLocalFileBackend(env.fileBackend)) {
    const backend = env.effectiveFileBackend;
    const target = backend.resolveTarget(ref.path, env, "read");
    const st = await backend.stat(target);
    if (!st || !st.isFile || st.size > maxBytes) {
      return null;
    }
    const raw = await backend.readBytes(target, { maxBytes: maxBytes + 1 });
    if (raw.length > maxBytes) return null;
    return raw;
  }
  return readLocalAttachmentBytesSync(ref.path, maxBytes);
}

export function loadLocalSkillDescriptionsSync(
  skillsDir: string,
): { skillsDir: string; descriptions: string } | null {
  if (!isLocalFileBackend(getRuntimeEnv().fileBackend)) {
    return null;
  }
  const loader = new SkillLoader(skillsDir);
  return { skillsDir: loader.skillsDir, descriptions: loader.getDescriptions() };
}

export async function loadSkillDescriptionsAsync(
  skillsDir: string,
): Promise<{ skillsDir: string; descriptions: string } | null> {
  return loadSkillsAsync(skillsDir);
}

export const platform: PlatformAdapter = {
  isBrowser,
  createContextStore,
  sha256Hex,
  randomUuid,
  randomHex,
  utf8ByteLength,
  bytesToBase64,
  normalizeAttachmentPath,
  readLocalAttachmentBytesSync,
  readDefaultAttachmentBytesAsync,
  loadLocalSkillDescriptionsSync,
  loadSkillDescriptionsAsync,
};
