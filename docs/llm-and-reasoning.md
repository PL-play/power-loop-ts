# LLM Clients, Reasoning Control & Exact-Decimal Pricing

`@power-loop/sdk` ships a **zero-SDK LLM transport layer** built directly on Node.js native `fetch` and Server-Sent Events (SSE). You do not need to install `openai`, `@anthropic-ai/sdk`, or vendor-specific wrappers.

---

## 1. Configuring Providers

### From Environment Variables

`createLlmServiceFromEnv()` reads `POWER_LOOP_*` (with automatic fallback to `OPENAI_COMPAT_*`):

| Variable | Default | Description |
|---|---|---|
| `POWER_LOOP_PROVIDER` | `openai` | `openai` (any OpenAI-compatible endpoint), `anthropic` / `claude`, or `echo` (offline stub) |
| `POWER_LOOP_BASE_URL` | *(required except `echo`)* | API base URL (e.g. `https://api.openai.com/v1`, OpenRouter, DashScope, vLLM, Anthropic) |
| `POWER_LOOP_API_KEY` | *(required except `echo`)* | Provider API key |
| `POWER_LOOP_MODEL` | *(required except `echo`)* | Model identifier |
| `POWER_LOOP_TIMEOUT_S` | `180` | Request timeout in seconds |
| `POWER_LOOP_MAX_TOKENS` | `8000` | Max completion tokens |
| `POWER_LOOP_TEMPERATURE` | `0` | Sampling temperature |
| `POWER_LOOP_MAX_RETRIES` | `3` | Retry attempts on transient failures |

### Programmatic Configuration

```ts
import { createLlmServiceFromConfig, LLMProviderConfig } from "@power-loop/sdk";

const cfg = new LLMProviderConfig({
  provider: "openai", // or "anthropic" | "echo"
  baseUrl: "https://api.openai.com/v1",
  apiKey: process.env.OPENAI_API_KEY!,
  model: "gpt-5",
  reasoningEffort: "medium",
  timeoutS: 120,
});

const llm = createLlmServiceFromConfig(cfg);
```

For offline unit tests and CI, use `new EchoLLMService({ reply: "...", prefix: "..." })` or `POWER_LOOP_PROVIDER=echo`.

---

## 2. Universal Reasoning & Thinking Control

Different providers expose incompatible thinking/reasoning parameters (`reasoning_effort`, `enable_thinking`, `reasoning: { enabled }`, `thinking: { type, budget_tokens }`). `@power-loop/sdk` unifies them behind two options:

- `reason?: boolean | null` — enable or disable extended thinking
- `reasoningEffort?: "none" | "minimal" | "low" | "medium" | "high" | "xhigh" | null`

### Automatic HTTP 400/422 Fallback

When a vendor endpoint rejects a thinking or `reasoning_effort` field with HTTP `400` or `422` (matching known unsupported-parameter diagnostics while never masking auth/quota/context-length errors):

1. The client strips the rejected parameter and retries cleanly.
2. The `(baseUrl, model, reason, effort)` tuple is recorded in a bounded LRU cache (512 entries) so subsequent requests skip the failed parameter immediately.

### Anthropic `thinking_blocks` Preservation

`AnthropicChatClient` captures signed `thinking` / `redacted_thinking` blocks emitted during streaming or non-streaming turns and replays them verbatim across multi-round tool calls as required by the Anthropic Messages API.

### Streaming Reliability

The SSE parser detects mid-stream drops, malformed frames, and "fake HTTP 200" error payloads returned inside SSE data chunks, surfacing explicit typed errors instead of silently truncating model output.

---

## 3. Capabilities, Vision Degradation & Probing

### Non-Vision Degradation

Declare model capabilities via `ModelCapabilities` (e.g., `{ imageInput: false }`). When a conversation contains image blocks and switches to a text-only model, `power-loop` degrades image parts into explicit text placeholders instead of failing the request.

### Active Probing

Verify what an arbitrary endpoint actually supports before routing production traffic to it:

```ts
import { probeCapabilities, verifyContextWindow } from "@power-loop/sdk";

const capReport = await probeCapabilities(cfg);
// Tests: image_input (generates a real synthetic PNG), json_schema, tools, thinking

const ctxReport = await verifyContextWindow(cfg, { targetTokens: 64_000 });
```

---

## 4. Exact-Decimal Billing & Pricing Contracts

Floating-point arithmetic (`number`) introduces rounding drift in financial accounting. `src/llm/pricing.ts` provides string-backed decimal contracts that never lose precision:

- **`Money(amount, currency)`**: validates strict non-negative decimal strings (rejects `NaN`, negatives, non-ISO-4217 currencies) and freezes the object.
- **`PricedCall` / `PricingSpec` / `Charge` / `Free` / `BillingReceipt`**: attach deterministic, canonical-JSON-hashed (`ruleVersion()`) pricing snapshots to LLM calls and custom/MCP tools.
- **`ResponseMetrics` & Usage Extraction**: extracts prompt, completion, reasoning, and cache-read/cache-write token counts across OpenAI, Anthropic, and Gemini-compatible payloads.
