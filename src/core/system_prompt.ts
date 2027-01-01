import { getRuntimeEnv } from "../tools/env.js";
import { isLocalFileBackend } from "../tools/file_backend.js";
import { loadSkillDescriptionsAsync, SkillLoader } from "../tools/skills.js";
import type { ToolDefinition, ToolRegistry } from "./tools.js";

export interface SystemPromptContext {
  model?: string;
  workspaceDir?: string;
  agentDir?: string;
  skillsDir?: string;
  skillDescriptions?: string;
  toolNames?: readonly string[];
  toolDefinitions?: readonly ToolDefinition[] | ToolRegistry;
  toolCatalogHeader?: string;
  extra?: string;
}

export type SectionRenderer = (ctx: SystemPromptContext) => string | null | undefined;

export function formatToolCatalog(
  tools: readonly ToolDefinition[] | ToolRegistry,
  header = "# Available Tools",
): string {
  const defs = "definitions" in tools ? tools.definitions() : tools;
  if (defs.length === 0) return "";
  const lines = [header, ""];
  for (const d of defs) {
    lines.push(`- **${d.name}**: ${d.description}`);
  }
  return lines.join("\n");
}

function sectionIdentity(ctx: SystemPromptContext): string {
  const parts = ["You are an interactive coding agent."];
  if (ctx.model) parts.push(`Model: ${ctx.model}`);
  return parts.join("\n");
}

function sectionStyle(): string {
  return [
    "# Tone and Style",
    "- Be concise and direct; use markdown sparingly.",
    "- Prioritize technical accuracy. Respectful correction is more valuable than false agreement.",
    "- Never propose changes to code you haven't read. Always read first, then modify.",
  ].join("\n");
}

function sectionWorkflow(): string {
  return [
    "# Workflow",
    "1. Understand: read relevant files before acting.",
    "2. Plan: for multi-step tasks (3+ steps), create a todo list first.",
    "3. Execute: work through items one at a time and verify after edits.",
  ].join("\n");
}

function sectionSecurity(): string {
  return [
    "# Security",
    "- Never request passwords, tokens, API keys, or secrets via chat.",
    "- Do not simulate interactive password prompts.",
  ].join("\n");
}

function sectionToolGuide(ctx: SystemPromptContext): string | null {
  if (!ctx.toolDefinitions) return null;
  const defs = "definitions" in ctx.toolDefinitions ? ctx.toolDefinitions.definitions() : ctx.toolDefinitions;
  const selected = ctx.toolNames ? new Set(ctx.toolNames) : null;
  const hints = defs.filter((d) => (!selected || selected.has(d.name)) && d.usageHint);
  if (hints.length === 0) return null;
  return ["# Tool Usage", ...hints.map((d) => `- ${d.name}: ${d.usageHint}`)].join("\n");
}

function sectionToolCatalog(ctx: SystemPromptContext): string | null {
  if (!ctx.toolDefinitions) return null;
  const out = formatToolCatalog(ctx.toolDefinitions, ctx.toolCatalogHeader ?? "# Available Tools");
  return out || null;
}

function sectionPaths(ctx: SystemPromptContext): string | null {
  if (!ctx.workspaceDir) return null;
  const lines = ["# Paths", `- Workspace: ${ctx.workspaceDir}`];
  if (ctx.agentDir) lines.push(`- Runtime home: ${ctx.agentDir}`);
  if (ctx.skillsDir) lines.push(`- Skills directory: ${ctx.skillsDir}`);
  return lines.join("\n");
}

function sectionTodoDiscipline(ctx: SystemPromptContext): string | null {
  let instruction = "Keep a task list for any task with 3+ steps.";
  if (ctx.toolDefinitions) {
    const defs =
      "definitions" in ctx.toolDefinitions ? ctx.toolDefinitions.definitions() : ctx.toolDefinitions;
    const selected = ctx.toolNames ? new Set(ctx.toolNames) : null;
    const hasTodo = defs.some((d) => d.name === "todo" && (!selected || selected.has(d.name)));
    if (!hasTodo) return null;
    instruction = "Track tasks with todo for any task with 3+ steps.";
  }
  return [
    "# Todo Discipline",
    `- ${instruction}`,
    "- Mark a todo in_progress BEFORE you start working on it.",
    "- Mark it completed IMMEDIATELY when done — do not batch.",
    "- Only one item should be in_progress at any time.",
  ].join("\n");
}

function sectionSkills(ctx: SystemPromptContext): string | null {
  if (!ctx.skillDescriptions || ctx.skillDescriptions === "(no skills available)") return null;
  const lines = ["# Skills", `Skills directory: ${ctx.skillsDir || "(default)"}`];
  if (ctx.toolDefinitions) {
    const defs =
      "definitions" in ctx.toolDefinitions ? ctx.toolDefinitions.definitions() : ctx.toolDefinitions;
    const selected = ctx.toolNames ? new Set(ctx.toolNames) : null;
    const hasLoadSkill = defs.some((d) => d.name === "load_skill" && (!selected || selected.has(d.name)));
    lines.push(
      hasLoadSkill
        ? "Read skill instructions with load_skill; follow the registered tool schemas."
        : "Consult the skill files when their instructions are needed.",
    );
  }
  lines.push(ctx.skillDescriptions);
  return lines.join("\n");
}

const CONTEXT_PROJECTION_CORE_LINES = [
  "# Context Projection & Memory Recall",
  "- Earlier completed turns (`[#N]`) may be projected to save context:",
  "  - Short-argument tool calls appear as native tool calls with their exact original arguments.",
  "  - Turns with oversized tool arguments appear as a read-only `[History digest · send #N]` block inside `user` context, listing each call's `seq`, concise argument cue, and summary result.",
  '  - During a long turn, older non-exempt tool calls may be compacted in place with `[archived from send #N seq=S]` (while exempt tools such as `todo`, `note`, `load_skill`, and `bash` calls marked `context_policy="keep"` stay intact).',
  "- NEVER imitate `[History digest ...]`, `[archived from ...]`, `[truncated]`, or abbreviated argument cues in your own replies or tool calls. Always pass complete, genuine arguments when invoking tools.",
];

const CONTEXT_PROJECTION_RECALL_LINE =
  "- All original arguments and outputs remain stored verbatim; whenever a cue reminds you of details you need, call `recall_send(send_index=N, seq=S)` (or `recall_send(send_index=N)`) to load the full original call and result.";

export const CONTEXT_PROJECTION_GUIDANCE = [
  ...CONTEXT_PROJECTION_CORE_LINES,
  CONTEXT_PROJECTION_RECALL_LINE,
].join("\n");

function sectionContextProjection(ctx: SystemPromptContext): string {
  let includeRecall = true;
  if (ctx.toolDefinitions) {
    const defs =
      "definitions" in ctx.toolDefinitions ? ctx.toolDefinitions.definitions() : ctx.toolDefinitions;
    const selected = ctx.toolNames ? new Set(ctx.toolNames) : null;
    includeRecall = defs.some((d) => d.name === "recall_send" && (!selected || selected.has(d.name)));
  }
  return includeRecall ? CONTEXT_PROJECTION_GUIDANCE : CONTEXT_PROJECTION_CORE_LINES.join("\n");
}

export const BUILTIN_SECTIONS: Record<string, SectionRenderer> = {
  identity: sectionIdentity,
  style: sectionStyle,
  workflow: sectionWorkflow,
  security: sectionSecurity,
  tool_guide: sectionToolGuide,
  tool_catalog: sectionToolCatalog,
  paths: sectionPaths,
  todo_discipline: sectionTodoDiscipline,
  skills: sectionSkills,
  context_projection: sectionContextProjection,
};

export class SystemPromptBuilder {
  private sections = new Map<string, SectionRenderer>();

  constructor(options: { useDefaults?: boolean } = {}) {
    if (options.useDefaults ?? true) {
      for (const [k, v] of Object.entries(BUILTIN_SECTIONS)) {
        this.sections.set(k, v);
      }
    }
  }

  use(...names: string[]): this {
    const next = new Map<string, SectionRenderer>();
    for (const name of names) {
      const renderer = BUILTIN_SECTIONS[name] ?? this.sections.get(name);
      if (!renderer) {
        throw new Error(`Unknown section '${name}'. Built-in: ${Object.keys(BUILTIN_SECTIONS).join(", ")}`);
      }
      next.set(name, renderer);
    }
    this.sections = next;
    return this;
  }

  add(
    name: string,
    renderer: SectionRenderer | string,
    options: { before?: string; after?: string } = {},
  ): this {
    const fn: SectionRenderer = typeof renderer === "string" ? () => renderer : renderer;
    const anchor = options.before ?? options.after;
    if (!anchor) {
      this.sections.set(name, fn);
      return this;
    }
    const next = new Map<string, SectionRenderer>();
    let inserted = false;
    for (const [k, v] of this.sections.entries()) {
      if (k === name && k !== anchor) continue;
      if (k === anchor && options.before) {
        next.set(name, fn);
        inserted = true;
      }
      if (k === name && k === anchor) {
        next.set(name, fn);
        inserted = true;
      } else {
        next.set(k, v);
      }
      if (k === anchor && options.after) {
        next.set(name, fn);
        inserted = true;
      }
    }
    if (!inserted) next.set(name, fn);
    this.sections = next;
    return this;
  }

  remove(...names: string[]): this {
    for (const name of names) {
      this.sections.delete(name);
    }
    return this;
  }

  sectionNames(): string[] {
    return [...this.sections.keys()];
  }

  clone(): SystemPromptBuilder {
    const copy = new SystemPromptBuilder({ useDefaults: false });
    copy.sections = new Map(this.sections);
    return copy;
  }

  build(ctx: SystemPromptContext = {}): string {
    const parts: string[] = [];
    for (const renderer of this.sections.values()) {
      const text = renderer(ctx);
      if (text?.trim()) {
        parts.push(text.trim());
      }
    }
    if (ctx.extra?.trim()) {
      parts.push(ctx.extra.trim());
    }
    return `${parts.join("\n\n")}\n`;
  }
}

export const DEFAULT_AGENT_SYSTEM_PROMPT = new SystemPromptBuilder().build();

export const DEFAULT_SUBAGENT_SYSTEM_PROMPT = new SystemPromptBuilder({ useDefaults: false })
  .add(
    "identity",
    "You are a coding subagent.\n\n" +
      "Execution mode:\n" +
      "- Complete the assigned task autonomously.\n" +
      "- Keep outputs concise and evidence-based.\n" +
      "- Return key findings with exact file paths and line anchors when possible.",
  )
  .add("paths", sectionPaths)
  .build();

export const DEFAULT_EXPLORE_SUBAGENT_SYSTEM_PROMPT = new SystemPromptBuilder({ useDefaults: false })
  .add(
    "identity",
    "You are a read-only exploration subagent.\n\n" +
      "Execution mode:\n" +
      "- Search and read files only; do not modify code.\n" +
      "- Summarize findings with concrete references.\n" +
      "- Flag uncertainties explicitly.",
  )
  .add("paths", sectionPaths)
  .build();

export function buildSkillSection(
  skillsDir: string | null | undefined,
  options: { toolRegistry?: ToolRegistry | null; skillDescriptions?: string | null } = {},
): string {
  if (options.skillDescriptions && options.skillDescriptions.trim()) {
    const rendered = sectionSkills({
      skillsDir: skillsDir ?? undefined,
      skillDescriptions: options.skillDescriptions,
      toolDefinitions: options.toolRegistry ?? undefined,
    });
    return rendered ?? "";
  }
  if (!skillsDir) return "";
  if (!isLocalFileBackend(getRuntimeEnv().fileBackend)) {
    return "";
  }
  try {
    const loader = new SkillLoader(skillsDir);
    const rendered = sectionSkills({
      skillsDir: loader.skillsDir,
      skillDescriptions: loader.getDescriptions(),
      toolDefinitions: options.toolRegistry ?? undefined,
    });
    return rendered ?? "";
  } catch {
    return "";
  }
}

export async function buildSkillSectionAsync(
  skillsDir: string | null | undefined,
  options: { toolRegistry?: ToolRegistry | null } = {},
): Promise<string> {
  if (!skillsDir) return "";
  try {
    const { skillsDir: resolvedDir, descriptions } = await loadSkillDescriptionsAsync(skillsDir);
    if (!descriptions || descriptions === "(no skills available)") return "";
    const rendered = sectionSkills({
      skillsDir: resolvedDir,
      skillDescriptions: descriptions,
      toolDefinitions: options.toolRegistry ?? undefined,
    });
    return rendered ?? "";
  } catch {
    return "";
  }
}

export function resolveRuntimeSystemPrompt(options: {
  base?: string | null;
  injectToolDescriptions?: boolean;
  toolCatalogHeader?: string;
  toolRegistry?: ToolRegistry | null;
  skillsDir?: string | null;
  skillDescriptions?: string | null;
}): string {
  const hasBase = Boolean(options.base?.trim());
  const defaultPrompt =
    options.toolRegistry && !hasBase
      ? new SystemPromptBuilder().remove("tool_catalog").build({ toolDefinitions: options.toolRegistry })
      : DEFAULT_AGENT_SYSTEM_PROMPT;
  let out = (hasBase ? options.base! : defaultPrompt).trim();
  if (options.injectToolDescriptions && options.toolRegistry) {
    const catalog = formatToolCatalog(options.toolRegistry, options.toolCatalogHeader ?? "# Available Tools");
    if (catalog) {
      out = `${out}\n\n${catalog}`;
    }
  }
  const skillSection = buildSkillSection(options.skillsDir, {
    toolRegistry: options.toolRegistry,
    skillDescriptions: options.skillDescriptions,
  });
  if (skillSection) {
    out = `${out}\n\n${skillSection}`;
  }
  return out;
}

export function buildAgentSystemPrompt(
  ctx: SystemPromptContext,
  extra?: string | null,
  options: { builder?: SystemPromptBuilder | null } = {},
): string {
  const source = options.builder ?? new SystemPromptBuilder();
  if (extra?.trim()) {
    const cloned = source.clone();
    cloned.add("extra", extra.trim());
    return cloned.build(ctx);
  }
  return source.build(ctx);
}

export function buildSubagentSystemPrompt(ctx: SystemPromptContext, extra?: string | null): string {
  const builder = new SystemPromptBuilder({ useDefaults: false })
    .add(
      "identity",
      "You are a coding subagent.\n\n" +
        "- Complete the assigned task autonomously.\n" +
        "- Keep outputs concise and evidence-based.\n" +
        "- Return key findings with exact file paths and line anchors.",
    )
    .add("paths", sectionPaths);
  if (extra?.trim()) {
    builder.add("extra", extra.trim());
  }
  return builder.build(ctx);
}

export function buildExploreSubagentSystemPrompt(ctx: SystemPromptContext, extra?: string | null): string {
  const builder = new SystemPromptBuilder({ useDefaults: false })
    .add(
      "identity",
      "You are a read-only exploration subagent.\n\n" +
        "- Search and read files only; do not modify code.\n" +
        "- Summarize findings with concrete references.\n" +
        "- Flag uncertainties explicitly.",
    )
    .add("tool_guide", sectionToolGuide)
    .add("paths", sectionPaths);
  if (extra?.trim()) {
    builder.add("extra", extra.trim());
  }
  return builder.build(ctx);
}
