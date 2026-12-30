import * as fs from "node:fs";
import * as path from "node:path";
import { parseDocument } from "yaml";
import {
  getToolRuntimeContext,
  type ToolDefinition,
  type ToolHandler,
  type ToolRegistry,
} from "../core/tools.js";
import { canonicalizePath, getRuntimeEnv } from "./env.js";

export const LOAD_SKILL_DEFINITION: ToolDefinition = {
  name: "load_skill",
  usageHint: "load specialized knowledge before tackling unfamiliar domains.",
  description:
    "Load the full content of a skill by name. " +
    "Use this when you need detailed instructions for a specific domain. " +
    "Param: name (string) — the skill name (e.g. 'python-expert').",
  inputSchema: {
    type: "object",
    properties: {
      name: { type: "string", description: "Skill name to load" },
    },
    required: ["name"],
  },
  requiredParams: ["name"],
  asyncCapable: true,
};

export interface SkillEntry {
  readonly name: string;
  readonly meta: Readonly<Record<string, unknown>>;
  readonly body: string;
  readonly path: string;
}

function resolveSkillsDir(explicit?: string | null): string {
  if (explicit?.trim()) {
    const resolved = canonicalizePath(explicit.trim());
    if (fs.existsSync(resolved) && fs.statSync(resolved).isDirectory()) {
      return resolved;
    }
    throw new Error(`Skills directory does not exist: ${resolved}`);
  }
  return getRuntimeEnv().requireSkillsDir();
}

function parseFrontmatter(text: string): { meta: Record<string, unknown>; body: string } {
  const m = /^---\s*\r?\n([\s\S]*?)\r?\n---\s*\r?\n([\s\S]*)$/.exec(text);
  if (!m) {
    return { meta: {}, body: text.trim() };
  }
  const body = m[2]!.trim();
  try {
    const doc = parseDocument(m[1]!, { schema: "core" });
    const parsed = doc.toJS() as unknown;
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      return { meta: parsed as Record<string, unknown>, body };
    }
  } catch {
    // Tolerate malformed frontmatter defensively
  }
  return { meta: {}, body };
}

export class SkillLoader {
  readonly skillsDir: string;
  private readonly skills = new Map<string, SkillEntry>();

  constructor(skillsDir?: string | null) {
    this.skillsDir = resolveSkillsDir(skillsDir);
    this.loadAll();
  }

  reload(): void {
    this.skills.clear();
    this.loadAll();
  }

  private loadAll(): void {
    if (!fs.existsSync(this.skillsDir)) return;
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(this.skillsDir, { withFileTypes: true });
    } catch {
      return;
    }
    entries.sort((a, b) => a.name.localeCompare(b.name));
    for (const entry of entries) {
      const entryPath = path.join(this.skillsDir, entry.name);
      let isDir = entry.isDirectory();
      if (!isDir && entry.isSymbolicLink()) {
        try {
          isDir = fs.statSync(entryPath).isDirectory();
        } catch {
          isDir = false;
        }
      }
      if (!isDir) continue;
      const skillFile = path.join(entryPath, "SKILL.md");
      if (!fs.existsSync(skillFile)) continue;
      try {
        const realSkillFile = fs.realpathSync(skillFile);
        const rel = path.relative(this.skillsDir, realSkillFile);
        if (rel.startsWith("..") || path.isAbsolute(rel)) continue;
        const text = fs.readFileSync(realSkillFile, "utf8");
        const { meta, body } = parseFrontmatter(text);
        this.skills.set(entry.name, {
          name: entry.name,
          meta,
          body,
          path: realSkillFile,
        });
      } catch {
        // Skip unreadable skill files without taking down other skills
      }
    }
  }

  get names(): string[] {
    return [...this.skills.keys()].sort();
  }

  get(name: string): SkillEntry | undefined {
    return this.skills.get(name);
  }

  getDescriptions(): string {
    if (this.skills.size === 0) return "(no skills available)";
    const lines = ["Available skills:"];
    for (const name of this.names) {
      const s = this.skills.get(name)!;
      const desc = typeof s.meta.description === "string" ? s.meta.description : "No description";
      lines.push(`- ${name}: ${desc}`);
    }
    return lines.join("\n");
  }

  buildSystemPromptSection(): string {
    if (this.skills.size === 0) return "";
    return `# Skills\n${this.getDescriptions()}\nUse load_skill(name) when a task matches a skill.`;
  }

  getContent(name: string): string {
    const clean = (name ?? "").trim();
    const skill = this.skills.get(clean);
    if (!skill) {
      const avail = this.names.join(", ") || "(none)";
      return `Error: Unknown skill '${clean}'. Available skills: ${avail}`;
    }
    return (
      `<skill name="${skill.name}" path="${skill.path}">\n` +
      `[Execution Context] skill_dir=${path.dirname(skill.path)}\n\n` +
      `${skill.body}\n` +
      "</skill>"
    );
  }
}

export function getDefaultSkillLoader(): SkillLoader {
  return new SkillLoader();
}

function getSessionAllowedSkills(): Set<string> | null {
  const cfg = getToolRuntimeContext()?.descriptor?.config as Record<string, unknown> | undefined;
  if (!cfg || typeof cfg !== "object") return null;
  let raw = cfg.skills;
  if (raw == null && cfg.child_spec && typeof cfg.child_spec === "object") {
    raw = (cfg.child_spec as Record<string, unknown>).skills;
  }
  if (!Array.isArray(raw)) return null;
  return new Set(raw.filter((s): s is string => typeof s === "string" && s.trim().length > 0).map((s) => s.trim()));
}

export const runLoadSkill: ToolHandler = (args) => {
  try {
    const name = String(args.name ?? "").trim();
    if (!name) return "Error: name is required";
    const allowedSkills = getSessionAllowedSkills();
    if (allowedSkills !== null && !allowedSkills.has(name)) {
      return `Error: Skill '${name}' is not allowed in this session.`;
    }
    const ctxSkillsDir = getToolRuntimeContext()?.config?.skillsDir;
    const loader = ctxSkillsDir ? new SkillLoader(ctxSkillsDir) : getDefaultSkillLoader();
    return loader.getContent(name);
  } catch (err) {
    return `Error: ${err instanceof Error ? err.message : String(err)}`;
  }
};

export function registerSkillTools(registry: ToolRegistry, skillsDir?: string | null): ToolRegistry {
  const loader = skillsDir ? new SkillLoader(skillsDir) : null;
  registry.register(LOAD_SKILL_DEFINITION, (args) => {
    try {
      const name = String(args.name ?? "").trim();
      if (!name) return "Error: name is required";
      const allowedSkills = getSessionAllowedSkills();
      if (allowedSkills !== null && !allowedSkills.has(name)) {
        return `Error: Skill '${name}' is not allowed in this session.`;
      }
      return (loader ?? getDefaultSkillLoader()).getContent(name);
    } catch (err) {
      return `Error: ${err instanceof Error ? err.message : String(err)}`;
    }
  });
  return registry;
}
