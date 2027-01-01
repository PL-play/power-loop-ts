import { type ToolHandler, ToolRegistry } from "../core/tools.js";
import { runBackground } from "../runtime/background_execution.js";
import { type BlackboardLike, BOARD_TOOL_DEFINITION, runBoard } from "./blackboard.js";
import type { CommandRules } from "./command_rules.js";
import { DEFAULT_TOOL_DEFINITIONS, getToolDefinitions, type ToolPresetName } from "./default_manifest.js";
import { mergeBoundRuntimeEnv, RuntimeEnv, runWithRuntimeEnv, type ShellBackend } from "./env.js";
import type { FileBackend } from "./file_backend.js";
import { runApplyPatch, runEdit, runGlob, runGrep, runRead, runWrite } from "./filesystem.js";
import { runCurrentTime, runViewImage } from "./image_recall.js";
import { runNote } from "./notes.js";
import { runRecallCompacted, runRecallSend } from "./recall.js";
import { runBash } from "./shell.js";
import { runLoadSkill } from "./skills.js";
import { runScheduleWakeup } from "./timers.js";
import { runTodo } from "./todos.js";

export const DEFAULT_TOOL_HANDLERS: Readonly<Record<string, ToolHandler>> = Object.freeze({
  bash: (args) => runBash(args),
  read_file: (args) => runRead(args),
  write_file: (args) => runWrite(args),
  edit_file: (args) => runEdit(args),
  apply_patch: (args) => runApplyPatch(args),
  glob: (args) => runGlob(args),
  grep: (args) => runGrep(args),
  load_skill: (args) => runLoadSkill(args),
  todo: (args) => runTodo((args.items as Record<string, unknown>[]) ?? []),
  note: (args) => runNote(args as Parameters<typeof runNote>[0]),
  schedule_wakeup: (args) => runScheduleWakeup(args as Parameters<typeof runScheduleWakeup>[0]),
  current_time: (args) => runCurrentTime(args),
  recall_compacted: (args) => runRecallCompacted(args as Parameters<typeof runRecallCompacted>[0]),
  recall_send: (args) => runRecallSend(args as Parameters<typeof runRecallSend>[0]),
  view_image: (args) => runViewImage(args),
  background_run: (args) => runBackground(args as Parameters<typeof runBackground>[0]),
});

export interface CreateDefaultToolRegistryOptions {
  preset?: ToolPresetName;
  include?: Iterable<string>;
  exclude?: Iterable<string>;
  workspaceDir?: string | null;
  homeDir?: string | null;
  readOnlyRoots?: readonly string[];
  skillsDir?: string | null;
  shellBackend?: ShellBackend | null;
  fileBackend?: FileBackend | null;
  commandRules?: CommandRules | null;
  blockedCommandCategories?: Iterable<string>;
  backgroundTimeoutS?: number;
  blackboard?: BlackboardLike | null;
  blackboardId?: string | null;
}

function wrapWithBoundEnv(handler: ToolHandler, boundEnv: RuntimeEnv | null): ToolHandler {
  if (!boundEnv) return handler;
  return (args) => {
    const merged = mergeBoundRuntimeEnv(boundEnv);
    return runWithRuntimeEnv(merged, () => handler(args));
  };
}

/**
 * Create a `ToolRegistry` pre-populated with built-in SDK tools for the chosen preset
 * (`"core"` = 8, `"explore"` = 5, `"full"` = 16; plus `"board"` when `blackboard` is provided
 * or `"board"` is listed in `include`).
 */
export function createDefaultToolRegistry(options: CreateDefaultToolRegistryOptions = {}): ToolRegistry {
  const hasExplicitInclude = options.include !== undefined;
  const includeArr = options.include ? [...options.include] : [];
  const excludeSet = new Set(options.exclude ?? []);
  const wantBoard = !excludeSet.has("board") && (options.blackboard != null || includeArr.includes("board"));
  const builtinInclude = includeArr.filter((n) => n !== "board");

  const defs = getToolDefinitions({
    preset: options.preset ?? "full",
    include: hasExplicitInclude ? builtinInclude : undefined,
    exclude: options.exclude,
  });

  const hasEnvOverrides =
    options.workspaceDir !== undefined ||
    options.homeDir !== undefined ||
    options.readOnlyRoots !== undefined ||
    options.skillsDir !== undefined ||
    options.shellBackend !== undefined ||
    options.fileBackend !== undefined ||
    options.commandRules !== undefined ||
    options.blockedCommandCategories !== undefined ||
    options.backgroundTimeoutS !== undefined ||
    options.blackboard !== undefined ||
    options.blackboardId !== undefined;

  const boundEnv = hasEnvOverrides
    ? new RuntimeEnv({
        workspaceDir: options.workspaceDir ?? null,
        homeDir: options.homeDir ?? null,
        readOnlyRoots: options.readOnlyRoots,
        skillsDir: options.skillsDir ?? null,
        shellBackend: options.shellBackend ?? null,
        fileBackend: options.fileBackend ?? null,
        commandRules: options.commandRules ?? null,
        blockedCommandCategories: options.blockedCommandCategories,
        backgroundTimeoutS: options.backgroundTimeoutS,
        blackboard: options.blackboard ?? null,
        blackboardId: options.blackboardId ?? null,
      })
    : null;

  const registry = new ToolRegistry();
  for (const def of defs) {
    const handler = DEFAULT_TOOL_HANDLERS[def.name];
    if (!handler) {
      throw new Error(`Missing default handler for built-in tool '${def.name}'`);
    }
    registry.register(def, wrapWithBoundEnv(handler, boundEnv));
  }

  if (wantBoard) {
    registry.register(
      BOARD_TOOL_DEFINITION,
      wrapWithBoundEnv(
        (args) =>
          runBoard(args as Parameters<typeof runBoard>[0], {
            blackboard: options.blackboard ?? null,
            blackboardId: options.blackboardId ?? null,
          }),
        boundEnv,
      ),
    );
  }

  return registry;
}

export { DEFAULT_TOOL_DEFINITIONS };
