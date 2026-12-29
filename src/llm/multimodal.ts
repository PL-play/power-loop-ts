import * as fs from "node:fs";
import * as path from "node:path";
import type { ModelCapabilities } from "./capabilities.js";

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

export function guessMimeType(filePath: string): string {
  const ext = path.extname(filePath).toLowerCase();
  return EXT_MIME_MAP[ext] ?? "application/octet-stream";
}

export function createAttachmentRef(filePath: string, options: { ref?: string } = {}): AttachmentRef {
  const resolved = path.resolve(filePath);
  const mimeType = guessMimeType(resolved);
  const kind: AttachmentRef["kind"] = mimeType.startsWith("image/")
    ? "image"
    : mimeType === "application/pdf"
      ? "pdf"
      : "other";
  return {
    path: resolved,
    filename: path.basename(resolved),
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
      const filename = String(att.filename || path.basename(String(att.path || "attachment")));
      parts.push(`[Attached file: ${filename}]`);
    } else if ("text" in b) {
      parts.push(String(b.text ?? ""));
    }
  }
  return parts.filter(Boolean).join("\n\n").trim();
}

const MAX_ATTACHMENT_BYTES = 20 * 1024 * 1024;

function fileToDataUrl(filePath: string, mimeType: string): string {
  // Open non-blocking so named pipes (FIFOs) never hang the event loop before fstatSync rejects them.
  const openFlags = fs.constants.O_RDONLY | (fs.constants.O_NONBLOCK ?? 0);
  const fd = fs.openSync(filePath, openFlags);
  try {
    const st = fs.fstatSync(fd);
    if (!st.isFile()) {
      throw new Error("Attachment path is not a regular file");
    }
    if (st.size > MAX_ATTACHMENT_BYTES) {
      throw new Error(`Attachment exceeds maximum size (${MAX_ATTACHMENT_BYTES} bytes)`);
    }
    const chunks: Buffer[] = [];
    let total = 0;
    const scratch = Buffer.allocUnsafe(64 * 1024);
    while (true) {
      const n = fs.readSync(fd, scratch, 0, scratch.length, null);
      if (n <= 0) break;
      total += n;
      if (total > MAX_ATTACHMENT_BYTES) {
        throw new Error(`Attachment exceeds maximum size (${MAX_ATTACHMENT_BYTES} bytes)`);
      }
      chunks.push(Buffer.from(scratch.subarray(0, n)));
    }
    const buf = total === 0 ? Buffer.alloc(0) : Buffer.concat(chunks, total);
    return `data:${mimeType};base64,${buf.toString("base64")}`;
  } finally {
    try {
      fs.closeSync(fd);
    } catch {
      // ignore close errors
    }
  }
}

function renderImageAttachment(ref: AttachmentRef, capabilities: ModelCapabilities): PreparedAttachment {
  if (capabilities.supportsImageInput === true) {
    try {
      const url = fileToDataUrl(ref.path, ref.mime_type);
      return {
        ref,
        textFallback: "",
        renderedParts: [{ type: "image_url", image_url: { url } }],
        strategy: "native-image",
      };
    } catch {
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
  }

  const text =
    `[图片 ${describeAttachmentRef(ref)}——**当前模型看不了图片，你没有看到它的内容**。` +
    "不要凭空描述这张图；需要时由可看图的工具或模型按上面的坐标回取原图。]";
  return {
    ref,
    textFallback: text,
    renderedParts: [{ type: "text", text }],
    strategy: "image-unsupported",
  };
}

export function prepareAttachment(
  refPayload: Record<string, unknown>,
  capabilities: ModelCapabilities,
): PreparedAttachment {
  const rawPath = String(refPayload.path ?? "");
  const ref: AttachmentRef = {
    path: rawPath,
    filename: String(refPayload.filename || path.basename(rawPath || "attachment")),
    mime_type: String(refPayload.mime_type || guessMimeType(rawPath)),
    kind: (refPayload.kind as AttachmentRef["kind"]) || "other",
    ref: String(refPayload.ref ?? ""),
  };

  if (ref.kind === "image") {
    return renderImageAttachment(ref, capabilities);
  }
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
