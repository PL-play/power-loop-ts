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
import {
  isLocalFileBackend,
  isSubpath,
  type ResolvedFileTarget,
  targetToLogicalPath,
} from "./file_backend.js";

export const LOAD_SKILL_DEFINITION: ToolDefinition = {
  name: "load_skill",
  usageHint: "load a skill's full content by name.",
  description: "Load the full content of a skill by name.",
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
        if (!isSubpath(realSkillFile, this.skillsDir)) continue;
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

async function loadSkillFromRemoteBackend(name: string, explicitSkillsDir?: string | null): Promise<string> {
  const env = getRuntimeEnv();
  const effectiveEnv = explicitSkillsDir ? env.withOverrides({ skillsDir: explicitSkillsDir }) : env;
  const skillsDir = effectiveEnv.requireSkillsDir();
  const backend = effectiveEnv.effectiveFileBackend;
  const clean = name.trim();
  if (
    !clean ||
    clean.includes("\0") ||
    clean.includes("/") ||
    clean.includes("\\") ||
    clean === "." ||
    clean === ".."
  ) {
    return `Error: Unknown skill '${clean}'.`;
  }
  const skillTarget: ResolvedFileTarget = {
    rootKind: "skills",
    rootPath: skillsDir,
    relPath: `${clean}/SKILL.md`,
  };
  const st = await backend.stat(skillTarget);
  if (!st || !st.isFile) {
    let avail = "(none)";
    try {
      const rootTarget: ResolvedFileTarget = { rootKind: "skills", rootPath: skillsDir, relPath: "" };
      const entries = await backend.readdir(rootTarget);
      const dirs = entries
        .filter((e) => e.isDirectory && !e.isSymbolicLink && !e.name.startsWith("."))
        .map((e) => e.name)
        .sort();
      if (dirs.length > 0) avail = dirs.join(", ");
    } catch {
      // ignore listing error
    }
    return `Error: Unknown skill '${clean}'. Available skills: ${avail}`;
  }
  const maxSkillBytes = 2 * 1024 * 1024;
  const bytes = await backend.readBytes(skillTarget, { maxBytes: maxSkillBytes + 1 });
  if (bytes.length > maxSkillBytes) {
    return `Error: Skill '${clean}' exceeds ${maxSkillBytes} byte limit.`;
  }
  const text = Buffer.from(bytes).toString("utf8");
  const { body } = parseFrontmatter(text);
  const logicalSkillPath = targetToLogicalPath(skillTarget);
  return (
    `<skill name="${clean}" path="${logicalSkillPath}">\n` +
    `[Execution Context] skill_dir=${path.dirname(logicalSkillPath)}\n\n` +
    `${body}\n` +
    "</skill>"
  );
}

/**
 * List skill descriptions via an injected remote `FileBackend` (zero host `fs.*` calls).
 */
export async function loadSkillDescriptionsAsync(
  explicitSkillsDir?: string | null,
): Promise<{ skillsDir: string; descriptions: string }> {
  const env = getRuntimeEnv();
  if (isLocalFileBackend(env.fileBackend)) {
    const loader = explicitSkillsDir ? new SkillLoader(explicitSkillsDir) : getDefaultSkillLoader();
    return { skillsDir: loader.skillsDir, descriptions: loader.getDescriptions() };
  }
  const effectiveEnv = explicitSkillsDir ? env.withOverrides({ skillsDir: explicitSkillsDir }) : env;
  const skillsDir = effectiveEnv.requireSkillsDir();
  const backend = effectiveEnv.effectiveFileBackend;
  const rootTarget: ResolvedFileTarget = { rootKind: "skills", rootPath: skillsDir, relPath: "" };
  let entries: Awaited<ReturnType<typeof backend.readdir>>;
  try {
    entries = await backend.readdir(rootTarget);
  } catch {
    return { skillsDir, descriptions: "(no skills available)" };
  }
  const dirs = entries
    .filter((e) => e.isDirectory && !e.isSymbolicLink && !e.name.startsWith("."))
    .map((e) => e.name)
    .sort();
  const lines: string[] = [];
  const maxSkillBytes = 2 * 1024 * 1024;
  for (const name of dirs) {
    const skillTarget: ResolvedFileTarget = {
      rootKind: "skills",
      rootPath: skillsDir,
      relPath: `${name}/SKILL.md`,
    };
    try {
      const st = await backend.lstat(skillTarget);
      if (!st || !st.isFile || st.isSymbolicLink) continue;
      const bytes = await backend.readBytes(skillTarget, { maxBytes: maxSkillBytes + 1 });
      if (bytes.length > maxSkillBytes) continue;
      const { meta } = parseFrontmatter(Buffer.from(bytes).toString("utf8"));
      const desc = typeof meta.description === "string" ? meta.description : "No description";
      lines.push(`- ${name}: ${desc}`);
    } catch {
      continue;
    }
  }
  if (lines.length === 0) return { skillsDir, descriptions: "(no skills available)" };
  return { skillsDir, descriptions: `Available skills:\n${lines.join("\n")}` };
}

export const runLoadSkill: ToolHandler = async (args) => {
  try {
    const name = String(args.name ?? "").trim();
    if (!name) return "Error: name is required";
    const allowedSkills = getSessionAllowedSkills();
    if (allowedSkills !== null && !allowedSkills.has(name)) {
      return `Error: Skill '${name}' is not allowed in this session.`;
    }
    const ctxSkillsDir = getToolRuntimeContext()?.config?.skillsDir;
    const env = getRuntimeEnv();
    if (!isLocalFileBackend(env.fileBackend)) {
      return await loadSkillFromRemoteBackend(name, ctxSkillsDir);
    }
    const loader = ctxSkillsDir ? new SkillLoader(ctxSkillsDir) : getDefaultSkillLoader();
    return loader.getContent(name);
  } catch (err) {
    return `Error: ${err instanceof Error ? err.message : String(err)}`;
  }
};

export function registerSkillTools(registry: ToolRegistry, skillsDir?: string | null): ToolRegistry {
  let cachedLocalLoader: SkillLoader | null = null;
  registry.register(LOAD_SKILL_DEFINITION, async (args) => {
    try {
      const name = String(args.name ?? "").trim();
      if (!name) return "Error: name is required";
      const allowedSkills = getSessionAllowedSkills();
      if (allowedSkills !== null && !allowedSkills.has(name)) {
        return `Error: Skill '${name}' is not allowed in this session.`;
      }
      const env = getRuntimeEnv();
      if (!isLocalFileBackend(env.fileBackend)) {
        return await loadSkillFromRemoteBackend(name, skillsDir);
      }
      if (skillsDir) {
        cachedLocalLoader ??= new SkillLoader(skillsDir);
        return cachedLocalLoader.getContent(name);
      }
      return getDefaultSkillLoader().getContent(name);
    } catch (err) {
      return `Error: ${err instanceof Error ? err.message : String(err)}`;
    }
  });
  return registry;
}
