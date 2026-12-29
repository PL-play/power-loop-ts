# Built-in Tools, Command Policy & Stdio MCP

`@power-loop/sdk` ships **16 built-in model-facing tools** (1:1 parity with the Python SDK), opt-in multi-agent and workflow tools, shell command safety policies, and a zero-dependency Stdio MCP client.

---

## 1. Built-in Tool Presets (`createDefaultToolRegistry`)

```ts
import { createDefaultToolRegistry } from "@power-loop/sdk";

const tools = createDefaultToolRegistry({
  preset: "full", // "explore" (5) | "core" (8) | "full" (16)
  workspaceDir: process.cwd(),
  readOnlyRoots: ["/opt/shared-docs"],
  skillsDir: "./skills",
});
```

| Preset | Count | Included Tools |
|---|---:|---|
| `explore` | 5 | `bash`, `read_file`, `glob`, `grep`, `load_skill` |
| `core` | 8 | `explore` + `write_file`, `edit_file`, `apply_patch` |
| `full` | 16 | `core` + `todo`, `note`, `schedule_wakeup`, `current_time`, `recall_compacted`, `recall_send`, `view_image`, `background_run` |

You can fine-tune any preset with `include` and `exclude`:

```ts
const readOnlyTools = createDefaultToolRegistry({
  preset: "explore",
  exclude: ["bash"],
});
```

### Opt-in & Runtime Tools

- **`board`**: shared key-value blackboard across sessions (enabled automatically when passing `blackboard` to `createDefaultToolRegistry` or adding `"board"` to `include`).
- **`spawn_agent` & `message_agent`**: created via `createSpawnAgentTool({ runtime, definitionLookup })` and `createMessageAgentTool({ runtime })`. Supports `auto_close`, `linked` / `independent` cancellation, fail-closed tool/skill ceiling enforcement, and subtree event subscriptions (`grandchildren`, `descendants`, `children`, `target_only`).
- **`workflow`**: registered via `registerWorkflowTool` for model-driven YAML 1.2 DAG orchestration.
- **`pass_turn`**: allows agents in multi-party rooms to explicitly yield without emitting noise.

---

## 2. Shell Command Safety Policy

The built-in `bash` tool runs a persistent shell bound to `workspaceDir` and validates commands against `command_policy` / `command_rules` before execution:

- **Wrapper-aware AST inspection**: unwraps `env`, `sudo`, `timeout`, `nohup`, `nice`, `command`, `exec`, `stdbuf`, etc., and inspects piped interpreter execution (`curl ... | sh`).
- **Always-blocked & category rules**: blocks destructive or policy-forbidden categories via `blockedCommandCategories` and custom `CommandRules`.

```ts
import { createDefaultToolRegistry } from "@power-loop/sdk";

const tools = createDefaultToolRegistry({
  preset: "core",
  workspaceDir: "/srv/workspace",
  blockedCommandCategories: ["package_install", "network_download"],
});
```

---

## 3. Registering Custom Tools & Per-Round Tool Overrides

```ts
import { ToolRegistry } from "@power-loop/sdk";

const registry = new ToolRegistry();
registry.register(
  {
    name: "lookup_order",
    description: "Look up an order status by ID.",
    inputSchema: {
      type: "object",
      properties: { order_id: { type: "string" } },
      required: ["order_id"],
    },
    requiredParams: ["order_id"],
  },
  async (args) => JSON.stringify({ order_id: args.order_id, status: "shipped" }),
);
```

You can also dynamically swap or filter tools on each LLM round inside an `AgentHooks` `llmBefore` hook via `ctx.tools`.

---

## 4. Zero-Dependency Stdio MCP Client

Connect to any JSON-RPC 2.0 Model Context Protocol (MCP) server over stdio without extra MCP SDK packages:

```ts
import { Free, registerMcpTools, StdioMCPClient, ToolRegistry } from "@power-loop/sdk";

const registry = new ToolRegistry();
const mcp = new StdioMCPClient({
  command: "npx",
  args: ["-y", "@modelcontextprotocol/server-filesystem", process.cwd()],
});

await mcp.connect();
const registered = await registerMcpTools(registry, mcp, {
  prefix: "fs_",
  pricing: new Free("local_mcp"), // explicit pricing contract required per tool
});
console.log("Registered MCP tools:", registered);
```

`registerMcpTools()` validates portable tool names and detects collisions **atomically before mutating the registry**, and enforces explicit `PricingSpec` attachment for every exposed tool.
