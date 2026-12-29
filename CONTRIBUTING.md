# Contributing to `@power-loop/sdk`

Thank you for your interest in contributing to `power-loop-ts`!

## Prerequisites

- **Node.js `>= 22.0.0`** (required for built-in `node:sqlite`)
- **pnpm `>= 9`**

## Local Development

```bash
pnpm install
pnpm run lint
pnpm run typecheck
pnpm run build
pnpm test
```

### Running Full 3-Dialect Tests (Optional)

If you have local PostgreSQL 16 and/or MySQL 8.4 instances, create isolated test databases whose names end with `_test` (enforced by `assertTestDsn()`):

```bash
POWER_LOOP_TEST_PG_DSN="postgresql://user:pass@127.0.0.1:5432/power_loop_spec_test" \
POWER_LOOP_TEST_MYSQL_DSN="mysql://root:pass@127.0.0.1:33306/power_loop_spec_test" \
pnpm test
```

## Protocol & Compatibility Rules

1. **Schema 18 + Protocol 43 Conformance**: Any change affecting persistence, canonical JSON hashing, descriptor validation, lease fencing, or workflow journals must preserve full conformance with [`PL-play/power-loop-spec`](https://github.com/PL-play/power-loop-spec) and live TypeScript ↔ Python interoperability.
2. **Frozen SQL Budgets**: Changes on the `send` / `claim` / `final` / `periodicTick` hot paths must not regress the frozen SQL statement budgets (`tests/unit/sql_counter.test.ts`).
3. **Zero Native Addons & Minimal Dependencies**: Keep SQLite on built-in `node:sqlite` and LLM HTTP/SSE on native `fetch`. Avoid adding heavy runtime dependencies without prior discussion in an issue.
4. **Honest Failure Semantics**: Never silently swallow errors or blindly replay non-idempotent external side effects.

## Pull Request Checklist

- [ ] `pnpm run lint` passes (Biome formatting & lint)
- [ ] `pnpm run typecheck` passes (`tsc --noEmit`)
- [ ] `pnpm run build` succeeds
- [ ] `pnpm test` passes cleanly
- [ ] Relevant docs and/or examples updated for user-facing changes
