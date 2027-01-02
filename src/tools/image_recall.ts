import * as path from "node:path";
import {
  currentModelSeesImages,
  discardQueuedImages,
  drainQueuedImages,
  getImageQueueKey,
  MAX_PENDING_PER_SESSION,
  queueImageForNextRound,
  queueImagesForNextRound,
  runWithImageQueueKey,
  runWithModelVisionCapability,
} from "../core/image_queue.js";
import { getToolRuntimeContext, type ToolDefinition, type ToolHandler } from "../core/tools.js";
import { displayPath, getRuntimeEnv } from "./env.js";
import { targetToLogicalPath } from "./file_backend.js";

export {
  currentModelSeesImages,
  discardQueuedImages,
  drainQueuedImages,
  getImageQueueKey,
  MAX_PENDING_PER_SESSION,
  queueImageForNextRound,
  queueImagesForNextRound,
  runWithImageQueueKey,
  runWithModelVisionCapability,
};

const IMAGE_EXTENSIONS = new Set([".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"]);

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
