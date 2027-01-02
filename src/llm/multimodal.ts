import {
  bytesToBase64,
  normalizeAttachmentPath,
  readDefaultAttachmentBytesAsync,
  readLocalAttachmentBytesSync,
} from "#platform";
import type { ModelCapabilities } from "./capabilities.js";

export type AttachmentReader = (ref: AttachmentRef) => Promise<Uint8Array | null>;

export interface RenderMessageContentOptions {
  attachmentReader?: AttachmentReader | null;
}

export interface AttachmentRef {
  path: string;
  filename: string;
  mime_type: string;
  kind: "image" | "pdf" | "other";
  /** Opaque host recall coordinate preserved through distillation and degradation. */
  ref: string;
}

export interface PreparedAttachment {
  ref: AttachmentRef;
  textFallback: string;
  renderedParts: Record<string, unknown>[];
  strategy: "native-image" | "image-unsupported" | "image-unreadable" | "pdf-unreadable" | "unsupported-type";
}

const EXT_MIME_MAP: Record<string, string> = {
  ".webp": "image/webp",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".gif": "image/gif",
  ".bmp": "image/bmp",
  ".tif": "image/tiff",
  ".tiff": "image/tiff",
  ".avif": "image/avif",
  ".heic": "image/heic",
  ".heif": "image/heif",
  ".svg": "image/svg+xml",
  ".pdf": "application/pdf",
  ".txt": "text/plain",
  ".md": "text/markdown",
  ".json": "application/json",
};

const RAW_IMAGE_BLOCK_TYPES = new Set(["image_url", "image", "input_image"]);

export const RAW_IMAGE_PLACEHOLDER =
  "[图片——**当前模型看不了图片，你没有看到它的内容**。不要凭空描述这张图；" +
  "需要知道图里有什么，就用能看图的工具，或请对方用文字说明。]";

function pathBasename(filePath: string): string {
  const normalized = filePath.replaceAll("\\", "/").replace(/\/+$/, "");
  const idx = normalized.lastIndexOf("/");
  return idx >= 0 ? normalized.slice(idx + 1) : normalized;
}

function pathExtname(filePath: string): string {
  const base = pathBasename(filePath);
  const dot = base.lastIndexOf(".");
  return dot > 0 ? base.slice(dot) : "";
}

export function guessMimeType(filePath: string): string {
  const ext = pathExtname(filePath).toLowerCase();
  return EXT_MIME_MAP[ext] ?? "application/octet-stream";
}

export function createAttachmentRef(filePath: string, options: { ref?: string } = {}): AttachmentRef {
  const normalized = normalizeAttachmentPath(filePath);
  const mimeType = guessMimeType(normalized);
  const kind: AttachmentRef["kind"] = mimeType.startsWith("image/")
    ? "image"
    : mimeType === "application/pdf"
      ? "pdf"
      : "other";
  return {
    path: normalized,
    filename: pathBasename(normalized),
    mime_type: mimeType,
    kind,
    ref: options.ref ?? "",
  };
}

export function describeAttachmentRef(ref: AttachmentRef): string {
  return ref.ref ? `${ref.filename} · ${ref.ref}` : ref.filename;
}

export function extractTextFromContent(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return content == null ? "" : String(content);

  const parts: string[] = [];
  for (const block of content) {
    if (typeof block === "string") {
      parts.push(block);
      continue;
    }
    if (!block || typeof block !== "object") {
      parts.push(String(block));
      continue;
    }
    const b = block as Record<string, unknown>;
    if (b.type === "text") {
      parts.push(String(b.text ?? ""));
    } else if (b.type === "attachment") {
      const att = (b.attachment ?? {}) as Record<string, unknown>;
      const filename = String(att.filename || pathBasename(String(att.path || "attachment")));
      parts.push(`[Attached file: ${filename}]`);
    } else if ("text" in b) {
      parts.push(String(b.text ?? ""));
    }
  }
  return parts.filter(Boolean).join("\n\n").trim();
}

const MAX_ATTACHMENT_BYTES = 20 * 1024 * 1024;

const NATIVE_IMAGE_MIME_TYPES = new Set(["image/png", "image/jpeg", "image/jpg", "image/webp", "image/gif"]);

function normalizeImageMime(mimeType: string): string {
  const clean = mimeType.trim().toLowerCase().split(";")[0]?.trim() ?? "";
  return clean === "image/jpg" ? "image/jpeg" : clean;
}

function asciiSlice(buf: Uint8Array, start: number, end: number): string {
  let out = "";
  for (let i = start; i < end; i++) {
    out += String.fromCharCode(buf[i]!);
  }
  return out;
}

/** Read pixel width/height from PNG/GIF/JPEG/WebP headers without native dependencies. */
function readImageDimensions(buf: Uint8Array, mime: string): { width: number; height: number } | null {
  try {
    const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    if (mime === "image/png" && buf.length >= 24 && asciiSlice(buf, 1, 4) === "PNG") {
      return { width: view.getUint32(16, false), height: view.getUint32(20, false) };
    }
    if (mime === "image/gif" && buf.length >= 10 && asciiSlice(buf, 0, 3) === "GIF") {
      return { width: view.getUint16(6, true), height: view.getUint16(8, true) };
    }
    if (mime === "image/jpeg" && buf.length >= 4 && buf[0] === 0xff && buf[1] === 0xd8) {
      let offset = 2;
      while (offset + 2 <= buf.length) {
        if (buf[offset] !== 0xff) break;
        while (offset < buf.length && buf[offset] === 0xff) offset += 1;
        if (offset >= buf.length) break;
        const marker = buf[offset]!;
        offset += 1;
        if (marker === 0xd9 || marker === 0xda) break;
        if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd8)) continue;
        if (offset + 2 > buf.length) break;
        const segLen = view.getUint16(offset, false);
        if (segLen < 2 || offset + segLen > buf.length) break;
        const isSof =
          (marker >= 0xc0 && marker <= 0xc3) ||
          (marker >= 0xc5 && marker <= 0xc7) ||
          (marker >= 0xc9 && marker <= 0xcb) ||
          (marker >= 0xcd && marker <= 0xcf);
        if (isSof && offset + 7 <= buf.length) {
          return { height: view.getUint16(offset + 3, false), width: view.getUint16(offset + 5, false) };
        }
        offset += segLen;
      }
    }
    if (
      mime === "image/webp" &&
      buf.length >= 25 &&
      asciiSlice(buf, 0, 4) === "RIFF" &&
      asciiSlice(buf, 8, 12) === "WEBP"
    ) {
      const chunk = asciiSlice(buf, 12, 16);
      if (chunk === "VP8X" && buf.length >= 30) {
        const w = 1 + (buf[24]! | (buf[25]! << 8) | (buf[26]! << 16));
        const h = 1 + (buf[27]! | (buf[28]! << 8) | (buf[29]! << 16));
        return { width: w, height: h };
      }
      if (chunk === "VP8L" && buf.length >= 25) {
        const bits = view.getUint32(21, true);
        return { width: (bits & 0x3fff) + 1, height: ((bits >> 14) & 0x3fff) + 1 };
      }
      if (chunk === "VP8 " && buf.length >= 30) {
        return { width: view.getUint16(26, true) & 0x3fff, height: view.getUint16(28, true) & 0x3fff };
      }
    }
  } catch {
    return null;
  }
  return null;
}

function renderImageBuffer(
  ref: AttachmentRef,
  normMime: string,
  buf: Uint8Array,
  capabilities: ModelCapabilities,
): PreparedAttachment {
  if (buf.length > MAX_ATTACHMENT_BYTES) {
    const text =
      `[图片 ${describeAttachmentRef(ref)}——**这个文件读不到，你没有看到它的内容**。` +
      "不要凭空描述这张图；需要看就按上面的坐标用视觉工具重新取它。]";
    return {
      ref,
      textFallback: text,
      renderedParts: [{ type: "text", text }],
      strategy: "image-unreadable",
    };
  }
  if (typeof capabilities.maxImageEdge === "number" && capabilities.maxImageEdge > 0) {
    const dims = readImageDimensions(buf, normMime);
    if (dims && Math.max(dims.width, dims.height) > capabilities.maxImageEdge) {
      const text =
        `[图片 ${describeAttachmentRef(ref)}（${dims.width}x${dims.height} 超过模型最大边长限制 ${capabilities.maxImageEdge}px）` +
        "——已降级为文本占位以免请求被上游拒绝；请缩放后再查看。]";
      return {
        ref,
        textFallback: text,
        renderedParts: [{ type: "text", text }],
        strategy: "image-unsupported",
      };
    }
  }
  const url = `data:${normMime};base64,${bytesToBase64(buf)}`;
  return {
    ref,
    textFallback: "",
    renderedParts: [{ type: "image_url", image_url: { url } }],
    strategy: "native-image",
  };
}

function unreadableImageFallback(ref: AttachmentRef): PreparedAttachment {
  const text =
    `[图片 ${describeAttachmentRef(ref)}——**这个文件读不到，你没有看到它的内容**。` +
    "不要凭空描述这张图；需要看就按上面的坐标用视觉工具重新取它。]";
  return {
    ref,
    textFallback: text,
    renderedParts: [{ type: "text", text }],
    strategy: "image-unreadable",
  };
}

function unsupportedImageFallback(ref: AttachmentRef): PreparedAttachment {
  const text =
    `[图片 ${describeAttachmentRef(ref)}——**当前模型看不了该图片（格式不受原生支持或模型不支持图片输入），你没有看到它的内容**。` +
    "不要凭空描述这张图；需要时由可看图的工具或转换格式后按上面的坐标回取原图。]";
  return {
    ref,
    textFallback: text,
    renderedParts: [{ type: "text", text }],
    strategy: "image-unsupported",
  };
}

function renderImageAttachment(ref: AttachmentRef, capabilities: ModelCapabilities): PreparedAttachment {
  const normMime = normalizeImageMime(ref.mime_type);
  if (capabilities.supportsImageInput === true && NATIVE_IMAGE_MIME_TYPES.has(normMime)) {
    try {
      const buf = readLocalAttachmentBytesSync(ref.path, MAX_ATTACHMENT_BYTES);
      return renderImageBuffer(ref, normMime, buf, capabilities);
    } catch {
      return unreadableImageFallback(ref);
    }
  }
  return unsupportedImageFallback(ref);
}

async function renderImageAttachmentAsync(
  ref: AttachmentRef,
  capabilities: ModelCapabilities,
  reader?: AttachmentReader | null,
): Promise<PreparedAttachment> {
  const normMime = normalizeImageMime(ref.mime_type);
  if (capabilities.supportsImageInput === true && NATIVE_IMAGE_MIME_TYPES.has(normMime)) {
    try {
      const raw = reader
        ? await reader(ref)
        : await readDefaultAttachmentBytesAsync(ref, MAX_ATTACHMENT_BYTES);
      if (raw == null) return unreadableImageFallback(ref);
      return renderImageBuffer(ref, normMime, raw, capabilities);
    } catch {
      return unreadableImageFallback(ref);
    }
  }
  return unsupportedImageFallback(ref);
}

function parseAttachmentRefPayload(refPayload: Record<string, unknown>): AttachmentRef {
  const rawPath = String(refPayload.path ?? "");
  return {
    path: rawPath,
    filename: String(refPayload.filename || pathBasename(rawPath || "attachment")),
    mime_type: String(refPayload.mime_type || guessMimeType(rawPath)),
    kind: (refPayload.kind as AttachmentRef["kind"]) || "other",
    ref: String(refPayload.ref ?? ""),
  };
}

function renderNonImageAttachment(ref: AttachmentRef): PreparedAttachment {
  if (ref.kind === "pdf") {
    const text =
      `[PDF ${describeAttachmentRef(ref)}——运行环境没有 PDF 解析库，读不出文字，**你没有读到它的内容**。` +
      "不要凭空描述或猜测里面写了什么；需要的话请对方给文字版，或把页面转成图片后用能看图的方式去看。]";
    return {
      ref,
      textFallback: text,
      renderedParts: [{ type: "text", text }],
      strategy: "pdf-unreadable",
    };
  }
  const text =
    `[附件 ${describeAttachmentRef(ref)}（类型 ${ref.mime_type}）——**这个类型发不进上下文，` +
    "你没有读到它的内容**。不要凭空描述它；需要的话先把它转成图片或可提取文本的 PDF。]";
  return {
    ref,
    textFallback: text,
    renderedParts: [{ type: "text", text }],
    strategy: "unsupported-type",
  };
}

export function prepareAttachment(
  refPayload: Record<string, unknown>,
  capabilities: ModelCapabilities,
): PreparedAttachment {
  const ref = parseAttachmentRefPayload(refPayload);
  if (ref.kind === "image") {
    return renderImageAttachment(ref, capabilities);
  }
  return renderNonImageAttachment(ref);
}

export async function prepareAttachmentAsync(
  refPayload: Record<string, unknown>,
  capabilities: ModelCapabilities,
  options: RenderMessageContentOptions = {},
): Promise<PreparedAttachment> {
  const ref = parseAttachmentRefPayload(refPayload);
  if (ref.kind === "image") {
    return renderImageAttachmentAsync(ref, capabilities, options.attachmentReader);
  }
  return renderNonImageAttachment(ref);
}

function collapseRenderedParts(rendered: Record<string, unknown>[]): unknown {
  const textParts = rendered
    .filter((p) => p.type === "text")
    .map((p) => String(p.text ?? ""))
    .filter(Boolean);
  const nonTextParts = rendered.filter((p) => p.type !== "text");

  const joinedText = textParts.join("\n\n").trim();
  if (nonTextParts.length === 0) {
    return joinedText;
  }
  if (joinedText.length > 0) {
    return [{ type: "text", text: joinedText }, ...nonTextParts];
  }
  return nonTextParts;
}

export function renderMessageContent(
  content: unknown,
  role: string,
  capabilities: ModelCapabilities,
): unknown {
  if (!Array.isArray(content) || role !== "user") {
    return content;
  }

  const rendered: Record<string, unknown>[] = [];
  for (const block of content) {
    if (typeof block === "string") {
      rendered.push({ type: "text", text: block });
      continue;
    }
    if (!block || typeof block !== "object") {
      rendered.push({ type: "text", text: String(block) });
      continue;
    }
    const b = block as Record<string, unknown>;
    const btype = String(b.type ?? "");
    if (btype === "text") {
      const text = String(b.text ?? "");
      if (text) rendered.push({ type: "text", text });
      continue;
    }
    if (btype === "attachment") {
      const prepared = prepareAttachment((b.attachment ?? {}) as Record<string, unknown>, capabilities);
      rendered.push(...prepared.renderedParts);
      continue;
    }
    if (RAW_IMAGE_BLOCK_TYPES.has(btype) && !capabilities.seesImages) {
      rendered.push({ type: "text", text: RAW_IMAGE_PLACEHOLDER });
      continue;
    }
    rendered.push(b);
  }

  return collapseRenderedParts(rendered);
}

export async function renderMessageContentAsync(
  content: unknown,
  role: string,
  capabilities: ModelCapabilities,
  options: RenderMessageContentOptions = {},
): Promise<unknown> {
  if (!Array.isArray(content) || role !== "user") {
    return content;
  }

  const rendered: Record<string, unknown>[] = [];
  for (const block of content) {
    if (typeof block === "string") {
      rendered.push({ type: "text", text: block });
      continue;
    }
    if (!block || typeof block !== "object") {
      rendered.push({ type: "text", text: String(block) });
      continue;
    }
    const b = block as Record<string, unknown>;
    const btype = String(b.type ?? "");
    if (btype === "text") {
      const text = String(b.text ?? "");
      if (text) rendered.push({ type: "text", text });
      continue;
    }
    if (btype === "attachment") {
      const prepared = await prepareAttachmentAsync(
        (b.attachment ?? {}) as Record<string, unknown>,
        capabilities,
        options,
      );
      rendered.push(...prepared.renderedParts);
      continue;
    }
    if (RAW_IMAGE_BLOCK_TYPES.has(btype) && !capabilities.seesImages) {
      rendered.push({ type: "text", text: RAW_IMAGE_PLACEHOLDER });
      continue;
    }
    rendered.push(b);
  }

  return collapseRenderedParts(rendered);
}
