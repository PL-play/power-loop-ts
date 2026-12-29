import type { ToolDefinition } from "../core/tools.js";
import { BACKGROUND_RUN_DEFINITION } from "../runtime/background_execution.js";
import {
  APPLY_PATCH_DEFINITION,
  EDIT_FILE_DEFINITION,
  GLOB_DEFINITION,
  GREP_DEFINITION,
  READ_FILE_DEFINITION,
  WRITE_FILE_DEFINITION,
} from "./filesystem.js";
import { CURRENT_TIME_DEFINITION, VIEW_IMAGE_DEFINITION } from "./image_recall.js";
import { NOTE_DEFINITION } from "./notes.js";
import { RECALL_COMPACTED_DEFINITION, RECALL_SEND_DEFINITION } from "./recall.js";
import { BASH_TOOL_DEFINITION } from "./shell.js";
import { LOAD_SKILL_DEFINITION } from "./skills.js";
import { SCHEDULE_WAKEUP_DEFINITION } from "./timers.js";
import { TODO_DEFINITION } from "./todos.js";

/**
 * Complete 16 built-in model-facing tool definitions — 1:1 with Python `power-loop` `DEFAULT_TOOL_DEFINITIONS`.
 */
export const DEFAULT_TOOL_DEFINITIONS: readonly ToolDefinition[] = Object.freeze([
  WRITE_FILE_DEFINITION,
  READ_FILE_DEFINITION,
  EDIT_FILE_DEFINITION,
  APPLY_PATCH_DEFINITION,
  BASH_TOOL_DEFINITION,
  GLOB_DEFINITION,
  GREP_DEFINITION,
  LOAD_SKILL_DEFINITION,
  TODO_DEFINITION,
  NOTE_DEFINITION,
  SCHEDULE_WAKEUP_DEFINITION,
  CURRENT_TIME_DEFINITION,
  RECALL_COMPACTED_DEFINITION,
  RECALL_SEND_DEFINITION,
  VIEW_IMAGE_DEFINITION,
  BACKGROUND_RUN_DEFINITION,
]);

export const CORE_TOOL_NAMES: readonly string[] = Object.freeze([
  "bash",
  "read_file",
  "write_file",
  "edit_file",
  "apply_patch",
  "glob",
  "grep",
  "load_skill",
]);

export const EXPLORE_TOOL_NAMES: readonly string[] = Object.freeze([
  "bash",
  "read_file",
  "glob",
  "grep",
  "load_skill",
]);

export const FULL_TOOL_NAMES: readonly string[] = Object.freeze(DEFAULT_TOOL_DEFINITIONS.map((d) => d.name));

export type ToolPresetName = "core" | "explore" | "full";

export const TOOL_PRESETS: Readonly<Record<ToolPresetName, readonly string[]>> = Object.freeze({
  core: CORE_TOOL_NAMES,
  explore: EXPLORE_TOOL_NAMES,
  full: FULL_TOOL_NAMES,
});

const DEFINITIONS_BY_NAME = new Map<string, ToolDefinition>(DEFAULT_TOOL_DEFINITIONS.map((d) => [d.name, d]));

export function getToolDefinitions(
  options: { preset?: ToolPresetName; include?: Iterable<string>; exclude?: Iterable<string> } = {},
): ToolDefinition[] {
  // Mirrors Python default_manifest.py: Priority: include > preset > full
  let selected: Set<string>;
  if (options.include !== undefined) {
    selected = new Set<string>();
    for (const name of options.include) {
      if (!DEFINITIONS_BY_NAME.has(name)) {
        throw new Error(`Unknown built-in tool in include: '${name}'`);
      }
      selected.add(name);
    }
  } else {
    const preset = options.preset ?? "full";
    const baseNames = TOOL_PRESETS[preset];
    if (!baseNames) {
      throw new Error(`Unknown tool preset: '${String(preset)}' (expected 'core', 'explore', or 'full')`);
    }
    selected = new Set<string>(baseNames);
  }
  if (options.exclude) {
    for (const name of options.exclude) {
      selected.delete(name);
    }
  }
  return DEFAULT_TOOL_DEFINITIONS.filter((d) => selected.has(d.name));
}
