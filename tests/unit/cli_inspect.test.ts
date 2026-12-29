import { randomBytes } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { describe, expect, it } from "vitest";
import { formatInspection, inspectStoreInstance, runCli } from "../../src/cli.js";
import {
  createTrustedActor,
  openStore,
  parseSubscribeInput,
  RuntimeInputStore,
  validateRuntimeDescriptor,
} from "../../src/index.js";

function makeCallRef(storeId: string, sessionId: string, toolCallId: string) {
  return {
    store_id: storeId,
    session_id: sessionId,
    id: 1,
    seq: 1,
    role: "assistant" as const,
    tool_call_id: toolCallId,
    send_index: 1,
    round_index: 0,
  };
}

function assertTestDsn(dsn: string): void {
  const u = new URL(dsn);
  if (!u.pathname.endsWith("_test")) {
    throw new Error(`unsafe_test_dsn: ${dsn}`);
  }
}

const DIALECTS: Array<{ name: string; dsn: string | null }> = [{ name: "sqlite", dsn: null }];
if (process.env.POWER_LOOP_TEST_PG_DSN) {
  assertTestDsn(process.env.POWER_LOOP_TEST_PG_DSN);
  DIALECTS.push({ name: "postgres", dsn: process.env.POWER_LOOP_TEST_PG_DSN });
}
if (process.env.POWER_LOOP_TEST_MYSQL_DSN) {
  assertTestDsn(process.env.POWER_LOOP_TEST_MYSQL_DSN);
  DIALECTS.push({ name: "mysql", dsn: process.env.POWER_LOOP_TEST_MYSQL_DSN });
}

describe("read-only power-loop inspect CLI", () => {
  for (const dialect of DIALECTS) {
    it(`[${dialect.name}] inspects session tree, leases, active subscriptions, timers, pending inbox, and detail view`, async () => {
      const prefix = dialect.dsn ? `cli_${randomBytes(4).toString("hex")}_` : "pl_";
      const store = await openStore(dialect.dsn ?? ":memory:", { tablePrefix: prefix });
      const port = new RuntimeInputStore(store);
      const actor = createTrustedActor("t-cli", "u-cli", null);
      const nowMs = Date.now();

      const makeDesc = (depth: number) =>
        validateRuntimeDescriptor({
          schema_version: 2,
          kind: "agent",
          definition_ref: "cli.agent@215",
          model_profile_ref: null,
          tool_profile_ref: "spec.tools@215",
          hook_profile_ref: "spec.hooks@215",
          resource_profile_ref: "spec.resources@215",
          config: { agent_depth: depth, max_agent_depth: 3 },
          host_context: {},
        });

      try {
        const root = await port.createSession(makeDesc(0), { actor, sessionId: "cli-ts-root" });
        const [activeRule] = parseSubscribeInput("L1+ on:completed,failed ttl:60s", {
          callerSid: root.session_id,
          callerIsRoot: true,
          callerDepth: 0,
          targetDepth: 1,
          action: "create",
          nowMs,
        });
        const [expiredRule] = parseSubscribeInput("L1+ name:old on:waiting ttl:10s", {
          callerSid: root.session_id,
          callerIsRoot: true,
          callerDepth: 0,
          targetDepth: 1,
          action: "create",
          nowMs: nowMs - 60_000,
        });

        const c1 = await port.createChild(makeDesc(1), {
          parent: root,
          actor: createTrustedActor("t-cli", "u-cli", root.session_id, {
            call_ref: makeCallRef(store.storeId, root.session_id, "tc_c1"),
            tool_call_id: "tc_c1",
          }),
          callRef: makeCallRef(store.storeId, root.session_id, "tc_c1"),
          toolCallId: "tc_c1",
          body: "child task",
          extraSubscriptions: [activeRule!, expiredRule!],
        });
        const cClosed = await port.createChild(makeDesc(1), {
          parent: root,
          actor: createTrustedActor("t-cli", "u-cli", root.session_id, {
            call_ref: makeCallRef(store.storeId, root.session_id, "tc_c2"),
            tool_call_id: "tc_c2",
          }),
          callRef: makeCallRef(store.storeId, root.session_id, "tc_c2"),
          toolCallId: "tc_c2",
          body: "done task",
        });
        await store.db.execute(
          `UPDATE ${store.t.sessions} SET lifecycle='closed', execution_state='idle' WHERE session_id=?`,
          [cClosed.target.session_id],
        );

        await store.createTimer(root.session_id, nowMs + 30_000, { note: "check build status" });
        await store.appendMessage(root.session_id, {
          seq: 1,
          role: "user",
          content: "hello ts cli",
          sendIndex: 1,
        });
        await store.appendMessage(root.session_id, {
          seq: 2,
          role: "assistant",
          content: "world ts cli",
          sendIndex: 1,
        });

        const ov = (await inspectStoreInstance(store, { nowMs })) as {
          mode: string;
          counts: {
            sessions: { total: number; closed: number };
            armed_timers: number;
            pending_inbox: number;
          };
          sessions: Array<{ session_id: string }>;
        };
        expect(ov.mode).toBe("overview");
        expect(ov.counts.sessions.total).toBe(3);
        expect(ov.counts.sessions.closed).toBe(1);
        expect(ov.counts.armed_timers).toBe(1);
        expect(ov.counts.pending_inbox).toBeGreaterThanOrEqual(1);
        expect(ov.sessions.map((s) => s.session_id)).toContain(root.session_id);
        expect(ov.sessions.map((s) => s.session_id)).toContain(c1.target.session_id);
        expect(ov.sessions.map((s) => s.session_id)).not.toContain(cClosed.target.session_id);

        const ovAll = await inspectStoreInstance(store, { includeClosed: true, nowMs });
        expect((ovAll.sessions as unknown[]).length).toBe(3);
        const text = formatInspection(ovAll);
        expect(text).toContain(root.session_id);
        expect(text).toContain("check build status");

        const detailChild = (await inspectStoreInstance(store, {
          sessionId: c1.target.session_id,
          nowMs,
        })) as {
          mode: string;
          session: { active_subscription_count: number; active_subscriptions: Array<{ sub_id: string }> };
        };
        expect(detailChild.mode).toBe("session");
        expect(detailChild.session.active_subscription_count).toBe(1);
        expect(detailChild.session.active_subscriptions[0]!.sub_id).toBe(activeRule!.sub_id);

        const detailRoot = (await inspectStoreInstance(store, {
          sessionId: root.session_id,
          messagesLimit: 5,
          nowMs,
        })) as {
          recent_messages: Array<{ preview: string }>;
          timers: unknown[];
        };
        expect(detailRoot.recent_messages).toHaveLength(2);
        expect(detailRoot.recent_messages[0]!.preview).toBe("hello ts cli");
        expect(detailRoot.timers).toHaveLength(1);
        expect(formatInspection(detailRoot)).toContain("Recent Messages (2):");
      } finally {
        if (dialect.dsn) {
          for (const tbl of [
            store.t.project_messages,
            store.t.session_runtime_state,
            store.t.messages,
            store.t.follow_up_queue,
            store.t.sessions,
            store.t.schema_migrations,
          ]) {
            await store.db.execute(`DROP TABLE IF EXISTS ${tbl}`).catch(() => {});
          }
        }
        await store.close();
      }
    });
  }

  it("runCli enforces read-only safety (never creates missing DBs) and emits valid --json and detail text", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pl-cli-"));
    try {
      const missing = path.join(tmpDir, "missing.db");
      const errs1: string[] = [];
      const rc1 = await runCli(["inspect", missing], { stderr: (s) => errs1.push(s) });
      expect(rc1).toBe(1);
      expect(fs.existsSync(missing)).toBe(false);
      expect(errs1.join("\n").toLowerCase()).toContain("not found");

      const emptyDb = path.join(tmpDir, "uninit.db");
      new DatabaseSync(emptyDb).close();
      const errs2: string[] = [];
      const rc2 = await runCli(["inspect", emptyDb], { stderr: (s) => errs2.push(s) });
      expect(rc2).toBe(1);
      expect(errs2.join("\n").toLowerCase()).toContain("error:");

      const liveDb = path.join(tmpDir, "live.db");
      const store = await openStore(`sqlite:///${liveDb}`);
      try {
        const port = new RuntimeInputStore(store);
        const actor = createTrustedActor("t-cli", "u-cli", null);
        const ref = await port.createSession(
          validateRuntimeDescriptor({
            schema_version: 2,
            kind: "agent",
            definition_ref: "cli.agent@215",
            model_profile_ref: null,
            tool_profile_ref: "spec.tools@215",
            hook_profile_ref: "spec.hooks@215",
            resource_profile_ref: "spec.resources@215",
            config: {},
            host_context: {},
          }),
          { actor, sessionId: "cli-ts-main-1" },
        );
        await store.appendMessage(ref.session_id, {
          seq: 1,
          role: "user",
          content: "ping from ts cli",
          sendIndex: 1,
        });
      } finally {
        await store.close();
      }

      const outJson: string[] = [];
      const rc3 = await runCli(["inspect", liveDb, "--json"], { stdout: (s) => outJson.push(s) });
      expect(rc3).toBe(0);
      const parsed = JSON.parse(outJson.join("\n")) as {
        store: { schema_version: number };
        counts: { sessions: { total: number } };
      };
      expect(parsed.store.schema_version).toBe(18);
      expect(parsed.counts.sessions.total).toBe(1);

      const outDetail: string[] = [];
      const rc4 = await runCli(["inspect", liveDb, "--session", "cli-ts-main-1"], {
        stdout: (s) => outDetail.push(s),
      });
      expect(rc4).toBe(0);
      expect(outDetail.join("\n")).toContain("cli-ts-main-1");
      expect(outDetail.join("\n")).toContain("ping from ts cli");

      const errs5: string[] = [];
      const rc5 = await runCli(["inspect", liveDb, "--session", "no-such-sid"], {
        stderr: (s) => errs5.push(s),
      });
      expect(rc5).toBe(1);
      expect(errs5.join("\n")).toContain("Session not found");
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});
