import type { RuntimeDescriptor } from "../canonical/descriptors.js";
import { RuntimeRequestError } from "../canonical/errors.js";
import type { TargetRef, TrustedActor } from "../canonical/identifiers.js";
import type { AgentEventBus } from "../core/events.js";
import type { AgentHooks } from "../core/hooks.js";
import type { AgentLoopConfig } from "../core/pipeline.js";
import type { ToolRegistry } from "../core/tools.js";
import type { LLMService } from "../llm/types.js";
import type { RuntimeEnv } from "../tools/env.js";
import type { Runtime } from "./runtime.js";

export interface ExecutionEnvironment {
  llm: LLMService;
  toolRegistry?: ToolRegistry | null;
  config?: AgentLoopConfig;
  hooks?: AgentHooks;
  bus?: AgentEventBus;
  /** Active RuntimeEnv (carrying workspaceDir, readOnlyRoots, and FileBackend) for tools in this turn. */
  runtimeEnv?: RuntimeEnv | null;
  /**
   * Optional pre-finalization hook invoked strictly BEFORE `port.final()` commits the turn
   * (and before `aclose()`). Used for durable workspace flush / dehydrate so a flush failure
   * prevents committing a turn as `completed` and surfaces explicitly.
   */
  onBeforeFinal?: () => Promise<void>;
  aclose?: () => Promise<void>;
}

export interface ExecutionContext {
  target: TargetRef;
  sendIndex: number;
  ownerEpoch: number;
  actor: TrustedActor;
  runtime: Runtime;
}

export type DefinitionBuilder = (
  descriptor: RuntimeDescriptor,
  context: ExecutionContext,
) => ExecutionEnvironment | Promise<ExecutionEnvironment>;

export type CanExecutePredicate = (descriptor: RuntimeDescriptor) => boolean;

export interface RuntimeFactory {
  preflight(requiredProfiles: ReadonlySet<string>): Promise<void>;
  canExecute(descriptor: RuntimeDescriptor): boolean;
  build(descriptor: RuntimeDescriptor, context: ExecutionContext): Promise<ExecutionEnvironment>;
}

export class RegistryRuntimeFactory implements RuntimeFactory {
  private readonly builders = new Map<string, DefinitionBuilder>();
  private readonly capabilities = new Map<string, CanExecutePredicate | undefined>();
  private readonly preflights = new Map<string, () => Promise<void> | void>();
  readonly profiles = new Set<string>(["builtin.none@215", "builtin.empty@215"]);

  registerProfile(name: string, options: { preflight?: () => Promise<void> | void } = {}): this {
    if (!name?.includes("@")) {
      throw new Error("a versioned profile name containing '@' is required");
    }
    this.profiles.add(name);
    if (options.preflight) {
      this.preflights.set(name, options.preflight);
    }
    return this;
  }

  register(
    name: string,
    builder: DefinitionBuilder,
    options: { profiles?: readonly string[]; canExecute?: CanExecutePredicate } = {},
  ): this {
    if (!name?.includes("@")) {
      throw new Error("a versioned definition name containing '@' is required");
    }
    if (this.builders.has(name)) {
      throw new Error(`definition already registered: ${name}`);
    }
    this.builders.set(name, builder);
    this.capabilities.set(name, options.canExecute);
    this.profiles.add(name);
    for (const p of options.profiles ?? []) {
      this.profiles.add(p);
    }
    return this;
  }

  canExecute(descriptor: RuntimeDescriptor): boolean {
    if (!this.builders.has(descriptor.definition_ref)) return false;
    const predicate = this.capabilities.get(descriptor.definition_ref);
    return predicate ? predicate(descriptor) : true;
  }

  async preflight(requiredProfiles: ReadonlySet<string>): Promise<void> {
    const missing: string[] = [];
    for (const p of requiredProfiles) {
      if (!this.profiles.has(p)) missing.push(p);
    }
    if (missing.length > 0) {
      missing.sort();
      throw new RuntimeRequestError("capability_unavailable", `missing profiles: ${missing.join(", ")}`);
    }
    for (const check of this.preflights.values()) {
      await check();
    }
  }

  async build(descriptor: RuntimeDescriptor, context: ExecutionContext): Promise<ExecutionEnvironment> {
    const builder = this.builders.get(descriptor.definition_ref);
    if (!builder) {
      throw new RuntimeRequestError("definition_unavailable", descriptor.definition_ref);
    }
    return await builder(descriptor, context);
  }
}
