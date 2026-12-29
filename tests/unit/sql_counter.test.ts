import { describe, expect, it } from "vitest";
import {
  createTrustedActor,
  ensureTaskSchema,
  RuntimeInputStore,
  SessionStore,
  SqlCountingDatabase,
  SqliteDatabase,
  validateRuntimeDescriptor,
} from "../../src/index.js";

describe("SqlCountingDatabase & Phase 1 SQL budgets", () => {
  it("tracks accept/claim/final SQL counts with 0 legacy_job_control, 0 billing, 0 runtime_state writes", async () => {
    const rawDb = SqliteDatabase.connect(":memory:");
    const counted = new SqlCountingDatabase(rawDb);
    const { storeId } = await ensureTaskSchema(counted, "pl_", { create: true });
    const store = new SessionStore(counted, { storeId, tablePrefix: "pl_" });
    const port = new RuntimeInputStore(store);
    const actor = createTrustedActor("t1", "u1", null);
    const desc = validateRuntimeDescriptor({
      schema_version: 2,
      kind: "agent",
      definition_ref: "spec.agent@215",
      model_profile_ref: null,
      tool_profile_ref: "spec.tools@215",
      hook_profile_ref: "spec.hooks@215",
      resource_profile_ref: "spec.resources@215",
      config: {},
      host_context: {},
    });
    const target = await port.createSession(desc, { actor });

    try {
      // Standard 3-tx path: accept + claim + final
      counted.reset();
      await port.accept(target, "hello standard", { messageId: "m_std", actor });
      expect(counted.records.length).toBeLessThanOrEqual(2);
      const batch = await port.claim(target, { nodeId: "n1", bootId: "b1", ttlS: 30 });
      expect(batch).not.toBeNull();
      await port.final(batch!, { status: "completed", finalText: "reply standard" });

      const stdCounts = counted.counts();
      expect(stdCounts.legacy_job_control).toBe(0);
      expect(stdCounts.billing).toBe(0);
      expect(counted.transactionCount).toBe(3);
      expect(counted.records.some((r) => r.sql.includes("session_runtime_state"))).toBe(false);
      expect(counted.records.length).toBeLessThanOrEqual(10);

      // Fused 2-tx path: acceptAndClaim + final
      counted.reset();
      const { batch: fusedBatch } = await port.acceptAndClaim(target, "hello fused", {
        messageId: "m_fused",
        actor,
        nodeId: "n1",
        bootId: "b1",
        ttlS: 30,
      });
      expect(fusedBatch).not.toBeNull();
      await port.final(fusedBatch!, { status: "completed", finalText: "reply fused" });

      const fusedCounts = counted.counts();
      expect(fusedCounts.legacy_job_control).toBe(0);
      expect(fusedCounts.billing).toBe(0);
      expect(counted.transactionCount).toBe(2);
      expect(counted.records.some((r) => r.sql.includes("session_runtime_state"))).toBe(false);
      expect(counted.records.length).toBeLessThanOrEqual(7);
    } finally {
      await store.close();
    }
  });
});
