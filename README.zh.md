# power-loop（`@power-loop/sdk`）

**基于关系型数据库的嵌入式持久化 Agent 执行内核。**

[![npm version](https://img.shields.io/npm/v/@power-loop/sdk?color=cb3837&label=npm)](https://www.npmjs.com/package/@power-loop/sdk)
[![PyPI version](https://img.shields.io/pypi/v/power-loop?color=3775a9&label=PyPI)](https://pypi.org/project/power-loop/)
[![CI](https://github.com/PL-play/power-loop-ts/actions/workflows/ci.yml/badge.svg)](https://github.com/PL-play/power-loop-ts/actions/workflows/ci.yml)
[![Node.js >= 22](https://img.shields.io/badge/node-%3E%3D22-339933?logo=node.js&logoColor=white)](https://nodejs.org/)
[![Zero Native Addons](https://img.shields.io/badge/SQLite-node%3Asqlite%20(zero%20native%20addons)-003b57)](https://nodejs.org/api/sqlite.html)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[English](README.md) · [可运行示例 (`examples/`)](examples/) · [专题文档 (`docs/`)](docs/) · [语言无关规范 (`power-loop-spec`)](https://github.com/PL-play/power-loop-spec) · [Python SDK (`power-loop`)](https://github.com/PL-play/power-loop)

---

**一套内核，两种尺度。** 既可以按工作区嵌入式挂载单个 SQLite 文件（基于 Node 22 原生 `node:sqlite`，零 C++ 原生编译），也可以直接跑在多 Worker 的 PostgreSQL 16 / MySQL 8.4 集群上并通过 `owner_epoch` 租约围栏防脑裂——共用同一套 **6 张 SQL 表**，无需外部编排集群，不依赖 Redis。

| 核心维度 | 工程保证 |
|---|---|
| **Schema 体量** | **6 张表**（`pl_*`，Schema 18）统一承载会话、子 Agent 树、定时器、工作流、上下文投影与笔记/待办 |
| **每额外工具轮控制面 SQL** | **`+0`** —— 冻结的每轮 SQL 预算在 SQLite / PostgreSQL 16 / MySQL 8.4 三库持续门禁验证 |
| **并发防脑裂** | **`owner_epoch` 租约围栏** —— 节点崩溃接管后，旧节点滞后写入被原子拦死（`SessionLeaseLost`） |
| **跨语言实时互操作** | **TypeScript ↔ Python 同库直连** —— 双语言 Worker 与 Client 直接读写同一份数据库表 |
| **运行时依赖** | **仅 3 个包**（`pg`、`mysql2`、`yaml`）—— 内置 `node:sqlite`，零外部 LLM SDK（纯原生 `fetch` + SSE） |

```mermaid
flowchart LR
  Host["你的 Node.js 进程<br/>(API · CLI · 嵌入式边车)"] --> Kernel["@power-loop/sdk<br/>Client · Worker · Timers · YAML DAG"]
  Kernel -->|"原生 fetch + SSE<br/>(零外部 LLM SDK)"| LLM["OpenAI 兼容<br/>/ Anthropic API"]
  Kernel -->|"16 个内置工具<br/>+ Stdio MCP"| Tools["Shell · 文件 · 笔记<br/>子 Agent · 黑板"]
  Kernel <-->|"6 张表 (pl_*)<br/>owner_epoch 围栏"| DB[("SQLite (node:sqlite)<br/>PostgreSQL 16<br/>MySQL 8.4")]
  Py["Python Worker<br/>(power-loop)"] <-->|"同库实时互操作<br/>(Schema 18 · Protocol 43)"| DB
```

---

## 为什么做 `power-loop`？

当前市面上的 Agent 基础设施断成了两截：

1. **Prompt 与工具胶水框架**（`Vercel AI SDK`、`OpenAI Agents SDK`、`LangChain`）：擅长把大模型和工具串起来，但默认是内存态或弱持久状态。一旦进入真实生产场景——进程崩溃恢复、多实例并发抢占防脑裂、异步子 Agent 树级联取消、跨天持久化定时唤醒、长上下文自动折叠与回溯——业务只能自己从头手搓状态机。
2. **重型分布式工作流集群**（`Temporal`、`Restate`、`Inngest`）：持久化和恢复能力强，但第一天就要部署维护独立的外部编排 Server 集群，而且完全不懂 Agent 原生原语（多轮工具循环、按轮上下文投影折叠、多模态视觉降级、笔记/待办/黑板）。

**`power-loop` 精准卡在中间空白带**：直接嵌入宿主进程，复用你已有的关系型数据库。

| 维度 | `@power-loop/sdk` | Vercel AI SDK / OpenAI Agents SDK | LangGraph | Temporal / Restate |
|---|---|---|---|---|
| **部署形态** | 嵌入宿主进程的库 | 嵌入宿主进程的库 | 库或独立 LangGraph Server | 独立外部集群 |
| **状态后端** | SQLite（`node:sqlite`）/ PostgreSQL 16 / MySQL 8.4 | 以内存或自定义回调为主 | Checkpointer（SQLite / PG） | 引擎托管存储 |
| **多实例防脑裂围栏** | 内置 `owner_epoch` 原子租约围栏 | 需手写 | 需手写或依赖 Server | 内置 |
| **Agent 原生原语** | 工具循环、按轮折叠/回溯、定时唤醒、子 Agent 树、笔记/待办/黑板 | 工具循环、流式输出 | 图状态、工具循环 | 通用工作流（无 Agent 原语） |
| **工作流完成后局部 `resume()`** | 仅重算失效下游闭包，未受影响分支复用落盘结果 | 不支持 | Checkpoint 分叉回放 | 基于历史重放 |
| **TS ↔ Python 同库互操作** | 支持（Schema 18 + Protocol 43 一致性测试背书） | 不支持 | 不支持 | 需经外部集群 RPC |
| **额外外部基础设施** | 零（单 SQLite 文件）或复用现有 SQL 库 | 零 | 可选 Server | 必需独立集群 |

### `power-loop` 刻意**不做**的事情

- **不盲目重放不确定的外部副作用。** 进程在工具调用中途崩溃时，内核绝不静默重跑非幂等外部动作，而是诚实暴露 `interrupted` / `unknown` 状态，并通过 `ManagedTool` 用所有权令牌为副作用加围栏。
- **不做隐式 Schema 自动迁移。** 打开版本不匹配的库会直接抛出 `StoreSchemaError`，不在后台偷偷修改线上表结构。
- **不捆绑托管控制台或前端 UI。** 它是一个克制的内核库，干净地嵌入你的后端服务、Worker 集群或本地 CLI。

---

## 30 秒快速上手

环境要求：**Node.js `>= 22.0.0`**（直接调用内置 `node:sqlite`，无需 `node-gyp` 编译）。

```bash
npm install @power-loop/sdk
# 或
pnpm add @power-loop/sdk
```

### 方式 A：15 行持久化 Agent（`StatefulAgentLoop`）

零样板代码，直接将多轮消息与工具执行持久化到本地 SQLite（或 PostgreSQL / MySQL），底层共用同一套 6 表 Schema：

```ts
import {
  createDefaultToolRegistry,
  createLlmServiceFromEnv,
  StatefulAgentLoop,
} from "@power-loop/sdk";

// 配置 POWER_LOOP_BASE_URL / POWER_LOOP_API_KEY / POWER_LOOP_MODEL，
// 或设置 POWER_LOOP_PROVIDER=echo 在无 API Key 环境下离线试跑。
const agent = new StatefulAgentLoop({
  dsn: "sqlite:///./agent.db",
  llm: createLlmServiceFromEnv(),
  toolRegistry: createDefaultToolRegistry({ preset: "core", workspaceDir: process.cwd() }),
  config: { systemPrompt: "You are a concise, durable coding agent." },
});

const turn1 = await agent.send("List the files in this workspace.");
const turn2 = await agent.send("Summarize README.md in 3 bullets.", { sessionId: turn1.sessionId });
console.log(turn2.finalText);

await agent.close();
```

### 方式 B：完整持久化运行时（`Runtime` + `RegistryRuntimeFactory`）

需要多 Worker `owner_epoch` 租约围栏、崩溃接管、异步子 Agent 树、持久化 `schedule_wakeup` 定时器、YAML 1.2 工作流或 TS ↔ Python 跨语言互操作时，使用 `Runtime`：

```ts
import {
  createDefaultToolRegistry,
  createLlmServiceFromEnv,
  createTrustedActor,
  openStore,
  RegistryRuntimeFactory,
  Runtime,
  validateRuntimeDescriptor,
} from "@power-loop/sdk";

const store = await openStore("sqlite:///./runtime.db", { tablePrefix: "pl_" });
const llm = createLlmServiceFromEnv();

const factory = new RegistryRuntimeFactory();
// Protocol 43 规范要求 profile 引用带 '@215' 版本后缀，确保跨语言 descriptor 哈希一致
factory.register("assistant/default@215", () => ({
  llm,
  toolRegistry: createDefaultToolRegistry({ preset: "full", workspaceDir: process.cwd() }),
  config: { systemPrompt: "You are a concise, durable engineering agent." },
}));

const runtime = new Runtime({ store, factory, nodeId: "node-1", timersEnabled: true });
await runtime.start();

const actor = createTrustedActor("tenant-1", "user-1", null);
const target = await runtime.openSession(
  validateRuntimeDescriptor({
    schema_version: 2,
    kind: "agent",
    definition_ref: "assistant/default@215",
    model_profile_ref: null,
    tool_profile_ref: "tools/default@215",
    hook_profile_ref: "hooks/default@215",
    resource_profile_ref: "resources/default@215",
    config: {},
    host_context: {},
  }),
  { actor },
);

const receipt = await runtime.client.send(target, "Check the workspace and report status.", {
  messageId: "msg-1",
  actor,
});
const result = await runtime.client.wait(receipt.input_ref!, { actor });
console.log(result.final_text);

await runtime.aclose();
```

---

## 核心能力实景

下方 5 个场景均在 [`examples/`](examples/) 中提供可离线直接运行的完整脚本。

### 1. 崩溃恢复与 `owner_epoch` 租约围栏

每个运行中的会话由 `(owner_node_id, owner_boot_id, owner_lease_until_ms)` 三元组和单调递增的 `owner_epoch` 保护。Worker 崩溃后，任意存活节点以 `owner_epoch + 1` 原子接管；若旧节点稍后苏醒并试图回写结果，所有条件写都会被数据库直接拦截并抛出 `SessionLeaseLost`。

```ts
import { RuntimeInputStore, SessionLeaseLost } from "@power-loop/sdk";

const port = new RuntimeInputStore(store);

// Worker A 以 owner_epoch = 1 抢占会话（短租约）
const batchA = await port.claim(target, { nodeId: "worker-a", bootId: "boot-1", ttlS: 0.05 });

// 模拟 Worker A 失联，租约过期后 Worker B 以 owner_epoch = 2 原子接管
await new Promise((r) => setTimeout(r, 80));
const batchB = await port.reclaimRunning(target, { nodeId: "worker-b", bootId: "boot-2", ttlS: 30 });

// 旧节点滞后提交被 owner_epoch 原子拦死
try {
  await port.final(batchA!, { status: "completed", finalText: "stale write" });
} catch (err) {
  console.log(err instanceof SessionLeaseLost); // true
}

// Worker B 正常提交终态
await port.final(batchB!, { status: "completed", finalText: "recovered by worker-b" });
```

完整示例：[`examples/02-crash-and-lease-takeover.ts`](examples/02-crash-and-lease-takeover.ts)

### 2. 异步子 Agent 树、子树事件订阅与持久化定时唤醒

父会话可通过 `spawn_agent` 派生异步子会话（支持 `auto_close`、fail-closed 工具上限、`linked`/`independent` 级联取消）、通过 `message_agent` 与运行中的子孙会话通信，并订阅子树生命周期与工具事件（支持 `coalesced` 合并唤醒、`immediate` 即时唤醒或 `passive` 被动记录）。内置持久化定时器 `schedule_wakeup` 落在 SQL 中，进程重启后依然准时唤醒。

```ts
import {
  createDefaultToolRegistry,
  createMessageAgentTool,
  createSpawnAgentTool,
} from "@power-loop/sdk";

const registry = createDefaultToolRegistry({ preset: "full", workspaceDir: process.cwd() });
const spawnTool = createSpawnAgentTool({ runtime });
const msgTool = createMessageAgentTool({ runtime });
registry.register(spawnTool.definition, spawnTool.handler);
registry.register(msgTool.definition, msgTool.handler);

// 一键级联取消整棵关联子 Agent 树：
await runtime.client.cancel(target, { actor, scope: "subtree", onlyLinked: true });
```

完整示例：[`examples/03-subagents-and-timers.ts`](examples/03-subagents-and-timers.ts)

### 3. YAML 1.2 DAG 工作流与完成后局部 `resume()`

支持严格 YAML 1.2 编译器与 6 种编排节点（`agent` / `sequence` / `parallel` / `foreach` / `branch` / `loop`），由零 LLM 占用的 `workflow_driver` 和 `owner_epoch` 围栏日志驱动。工作流完成后可从任意节点发起 `resume()`：**仅重跑该节点及其下游失效闭包，未受影响的并行分支直接复用历史结果**。

```ts
import { WorkflowSpec } from "@power-loop/sdk";

const spec = WorkflowSpec.fromYaml(
  `
name: fanout_review
jobs:
  left:
    prompt: Draft API design notes.
  right:
    prompt: Audit database schema constraints.
  merge:
    needs: [left, right]
    with:
      api: \${{ needs.left.output }}
      db: \${{ needs.right.output }}
    prompt: Combine both tracks into a final engineering summary.
`,
  { outputMode: "file" },
);

const handle = await runtime.client.workflow(target, spec, { messageId: "wf-1", actor });
const first = await handle.wait();

// 仅修改并重跑 left：right 不会重复执行，只重跑 left 与下游 merge
const resumed = await handle.resume({
  nodeId: "left",
  message: "Tighten the API notes to 3 bullets.",
  messageId: "wf-1-resume",
});
const second = await resumed.wait();
```

完整示例：[`examples/04-yaml-workflow-resume.ts`](examples/04-yaml-workflow-resume.ts) · 专题文档：[`docs/workflows.md`](docs/workflows.md)

### 4. TypeScript ↔ Python 同库实时互操作

TypeScript 与 Python SDK 完整实现同一套 Schema 18 DDL、Protocol 43 Unicode 码点序规范 JSON 哈希、确定性 SHA-256 ID 与 RFC 7693 BLAKE2b-64 建表咨询锁。TypeScript 网关/服务端写入 SQLite / PostgreSQL 16 / MySQL 8.4 的任务，可直接由 Python Worker 抢占、执行并落库（反之亦然），无需额外的跨语言 RPC 胶水层。

完整示例：[`examples/05-ts-python-shared-sqlite.ts`](examples/05-ts-python-shared-sqlite.ts)

### 5. 零外部 SDK 的 LLM 传输层、思考强度控制与十进制精确计费

不依赖 `openai` 或 `@anthropic-ai/sdk`，基于原生 `fetch` + SSE 实现 `OpenAICompatibleChatClient` 与 `AnthropicChatClient`：内置统一 `reasoningEffort`（`none | minimal | low | medium | high | xhigh`）与 HTTP 400/422 自动回退缓存、Anthropic 签名 `thinking_blocks` 多轮原样回放、SSE 断流与假 200 错误检测、模型能力探测（`probeCapabilities` / `verifyContextWindow`），以及十进制精确计费契约（`Money` / `PricingSpec` / `BillingReceipt`）。

专题文档：[`docs/llm-and-reasoning.md`](docs/llm-and-reasoning.md)

---

## 冻结的每轮 SQL 预算

所有热路径均通过 `SqlCountingDatabase` 在 SQLite、PostgreSQL 16 与 MySQL 8.4 上做严格计数门禁：

| 操作 | SQLite | PostgreSQL 16 | MySQL 8.4 |
|---|---:|---:|---:|
| 融合单轮 `send`（2 事务） | `<= 7` | `<= 7` | `<= 8` |
| 标准单轮 `send`（3 事务） | `<= 10` | `<= 10` | `<= 11` |
| 每额外工具轮 `session_control` 增量 | **`+0`** | **`+0`** | **`+0`** |
| `RuntimeWorker.periodicTick()` 稳态巡检 | `<= 3` | `<= 3` | `<= 4` |

---

## 6 表架构总览（Schema 18）

全部核心能力统一落在 **6 张表**（默认前缀 `pl_`），配 **4 个唯一索引**、**15 个二级索引**（PostgreSQL 强制 `text_pattern_ops`）与 **24 条 DDL `CHECK` 约束**，启动时由 `verifyTaskSchema` 自动核验：

| 表名 | 职责 |
|---|---|
| `pl_schema_migrations` | 单行校验表（`id = 1`），锁死 Schema `18`、Protocol `43` 与 `store_id` |
| `pl_sessions` | 会话树、生命周期、描述符哈希、`owner_epoch` 租约三元组、内联 `fold_stats_json` |
| `pl_follow_up_queue` | 幂等收件箱与结果状态机（`pending` → `delivered` / `waiting_continuation` / `void`）、优先级与续跑链 |
| `pl_messages` | 有序追加的消息与工具调用日志（`active` / `compacted`） |
| `pl_session_runtime_state` | 持久化定时器（`timer:*`）、笔记、待办、共享黑板（`shared:*`）、工作流日志与子树订阅 |
| `pl_project_messages` | Send 级上下文投影与折叠摘要（支持 `recall_send` / `recall_compacted` 按需回溯） |

详见：[`docs/architecture.md`](docs/architecture.md)

---

## 内置工具、上下文折叠与生产可观测

- **16 个内置工具 + 可选工具与 Stdio MCP**：提供 `explore`（5）、`core`（8）、`full`（16）预设——含带命令安全策略的持久化 `bash`、文件读写补丁、技能加载、图片查看、定时器、笔记、待办、折叠回溯与后台命令；可选 `board`、`workflow`、`spawn_agent`、`message_agent`、自动 `pass_turn`，以及零依赖 JSON-RPC 2.0 `StdioMCPClient`（`registerMcpTools`）。→ [`docs/tools-and-mcp.md`](docs/tools-and-mcp.md)
- **上下文投影、压缩与修复**：`ContextBudget`、`DefaultCompactor`、`LLMSummaryFold`、`AgenticFold`、无视觉模型占位降级，以及 `RuntimeClient.repair()`（`compact` / `heal_broken` / `fold_tools_to_text` / `transform`）。→ [`docs/architecture.md`](docs/architecture.md)
- **可观测与数据留存**：先脱敏后截断 `sanitize`、滚动 `JsonlSink` + `replay()`、`attachLoggingSink`、`attachMetricsSink`（InMemory / Prometheus / StatsD）、`attachOtelSink`（`OtelSpanBridge`）与游标分页清理 `purgeExpired`。→ [`docs/observability-and-production.md`](docs/observability-and-production.md)

---

## 多语言生态矩阵

| 仓库 | 版本 | 角色与状态 |
|---|---|---|
| **[`PL-play/power-loop-ts`](https://github.com/PL-play/power-loop-ts)**（`@power-loop/sdk`） | **`v2.0.4`** | **旗舰主推 SDK** —— 活跃迭代的 TypeScript 原生内核（Node.js `>= 22`，零原生编译） |
| [`PL-play/power-loop`](https://github.com/PL-play/power-loop)（`power-loop`） | `14.17.x` | Python 参考实现 SDK —— 与 TS 100% 同库实时互操作 |
| [`PL-play/power-loop-spec`](https://github.com/PL-play/power-loop-spec) | `Schema 18 · Protocol 43` | 语言无关 Schema 18 + Protocol 43 规范、三方言 DDL、一致性向量与黑盒互操作测试框架 |

---

## 基准性能与 SQL 预算基线

本机 16 vCPU Linux 实测结果（SQLite WAL，Schema 18 / Protocol 43，零延迟 Stub LLM），均可通过 [`bench/sql_budget_and_throughput.ts`](bench/sql_budget_and_throughput.ts) 与 Python `bench/sql_budget.py` 一键复现：

| 指标 | TypeScript (`@power-loop/sdk`) | Python (`power-loop`) | 强制预算门禁 |
|---|---:|---:|---|
| 标准发送（`accept` + `claim` + `final`） | **9 SQL** / 3 tx | **8 SQL** / 3 tx | `<= 10 SQL, 3 tx, 0 legacy` |
| 融合发送（`acceptAndClaim` + `final`） | **5 SQL** / 2 tx | **6 SQL** / 2 tx | `<= 7 SQL, 2 tx, 0 legacy` |
| 3 轮工具调用控制面 SQL 增量 | **`+0`**（3 → 3） | **`+0`**（4 → 4） | 每工具轮严格 **`+0`** |
| 单会话顺序持久化吞吐（SQLite WAL，200 轮） | `365.2 turns/sec` | `72.3 turns/sec` | — |
| 8 会话并发持久化吞吐（SQLite WAL，200 轮） | `781.7 turns/sec` | `118.8 turns/sec` | — |

一条命令复现基准表或演示真实 OS `SIGKILL` 跨语言崩溃接管：

```bash
pnpm run bench                                        # 输出 Markdown 表格（支持 --json）
pnpm exec tsx examples/06-python-crash-ts-takeover.ts # Python SIGKILL -> TS 接管 owner_epoch + inspect
```

---

## 本地验证与开发

```bash
pnpm install
pnpm run lint
pnpm run typecheck
pnpm run build

# 离线 SQLite 单元、一致性、SQL 预算与工作流测试
pnpm test

# 完整三方言测试（SQLite + PostgreSQL 16 + MySQL 8.4 + TS <-> Python 互操作）
# 非 SQLite 测试库名称必须以 '_test' 结尾（由 assertTestDsn() 强制校验）
POWER_LOOP_TEST_PG_DSN="postgresql://user:pass@127.0.0.1:5432/power_loop_spec_test" \
POWER_LOOP_TEST_MYSQL_DSN="mysql://root:pass@127.0.0.1:33306/power_loop_spec_test" \
pnpm test

# 真实 LLM 冒烟测试（需配置 POWER_LOOP_BASE_URL / POWER_LOOP_API_KEY / POWER_LOOP_MODEL）
pnpm run test:real
```

直接运行离线示例或可复现的 SQL 预算与持久化吞吐基准：

```bash
pnpm exec tsx examples/01-hello-durable-agent.ts

# 真实 OS SIGKILL 杀掉 Python Worker -> TypeScript 接管 owner_epoch + 只读 inspect 演示
pnpm exec tsx examples/06-python-crash-ts-takeover.ts

# 可复现 SQL 语句预算与 SQLite WAL 持久化吞吐基准（输出 Markdown 表格，支持 --json）
pnpm run bench
```

---

## 轻量只读调试 CLI（`power-loop inspect`）

无需部署后台面板，直接在终端检查任意 SQLite / PostgreSQL 16 / MySQL 8.4 存储的会话树、`owner_epoch` 租约、活跃订阅、定时器与待处理队列（严格以 `schema: "verify"` 只读打开，绝不建表或改数）：

```bash
# 总览：会话树、租约剩余/过期状态、已武装定时器与 pending 队列
npx power-loop inspect ./agent.db

# 单会话详情：活跃订阅、定时器、最近消息与用量/折叠统计
npx power-loop inspect ./agent.db --session sess_abc123 --messages 20

# 输出结构化 JSON 供脚本/管道处理
npx power-loop inspect postgresql://user:pass@127.0.0.1:5432/app --prefix pl_ --json
```

---

## 文档与社区

- [架构原理与 6 表 Schema](docs/architecture.md)
- [YAML 1.2 工作流与局部 `resume()`](docs/workflows.md)
- [LLM 客户端、思考控制与计费契约](docs/llm-and-reasoning.md)
- [内置工具、命令安全策略与 Stdio MCP](docs/tools-and-mcp.md)
- [可观测、脱敏与生产部署指南](docs/observability-and-production.md)
- [变更日志](CHANGELOG.md) · [参与贡献](CONTRIBUTING.md) · [安全策略](SECURITY.md)

## 许可证

[MIT](LICENSE)
