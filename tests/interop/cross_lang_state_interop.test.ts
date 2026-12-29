import { spawn, spawnSync } from "node:child_process";
import { randomBytes } from "node:crypto";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import * as readline from "node:readline";
import { describe, expect, it } from "vitest";
import {
  AgentEventBus,
  assertTestDsn,
  CONTRACT_TABLES,
  computeSubId,
  connectDatabase,
  createTargetRef,
  createTrustedActor,
  EchoLLMService,
  type LLMMessage,
  LLMResponse,
  NoteMemory,
  openStore,
  ProjectedRepresentation,
  parsePersistedSubscriptions,
  RegistryRuntimeFactory,
  Runtime,
  RuntimeInputStore,
  resolveSendProjections,
  runBoard,
  runNote,
  runRecallCompacted,
  runRecallSend,
  runTodo,
  runWithToolRuntimeContext,
  SqliteSink,
  StatefulAgentLoop,
  StoreBlackboard,
  shiftSubscriptionsForDepthChange,
  TimerRunner,
  ToolRegistry,
  validateRuntimeDescriptor,
} from "../../src/index.js";

const REPO_ROOT = resolve(import.meta.dirname, "../..");
const SIBLING_PY_ROOT = resolve(REPO_ROOT, "../power-loop");
const POWER_LOOP_PY_ROOT =
  process.env.POWER_LOOP_PY_ROOT ?? (existsSync(SIBLING_PY_ROOT) ? SIBLING_PY_ROOT : "");
const PG_DSN = process.env.POWER_LOOP_TEST_PG_DSN ?? "";
const MYSQL_DSN = process.env.POWER_LOOP_TEST_MYSQL_DSN ?? "";

function resolvePythonWithPowerLoop(): string | null {
  const candidates = [
    process.env.POWER_LOOP_PY_BIN,
    resolve(SIBLING_PY_ROOT, ".venv/bin/python"),
    "python3",
  ].filter((x): x is string => Boolean(x));

  const checkCode = POWER_LOOP_PY_ROOT
    ? `import sys; sys.path.insert(0, ${JSON.stringify(POWER_LOOP_PY_ROOT)}); import power_loop`
    : "import power_loop";

  for (const bin of candidates) {
    const res = spawnSync(bin, ["-c", checkCode], { stdio: "ignore" });
    if (res.status === 0) return bin;
  }
  return null;
}

const PY_BIN = resolvePythonWithPowerLoop();

const PY_STATE_BRIDGE = `
import asyncio, json, sys, time
py_root = ${JSON.stringify(POWER_LOOP_PY_ROOT)}
if py_root:
    sys.path.insert(0, py_root)
from power_loop import RuntimeDescriptor, TrustedActor
from power_loop.runtime.blackboard import StoreBlackboard
from power_loop.runtime.store.closing import delete_sessions
from power_loop.runtime.store.factory import open_store

def make_desc():
    return RuntimeDescriptor(
        schema_version=2,
        kind="agent",
        definition_ref="xstate.agent@215",
        model_profile_ref=None,
        tool_profile_ref="spec.tools@215",
        hook_profile_ref="spec.hooks@215",
        resource_profile_ref="spec.resources@215",
        config={},
        host_context={},
    )

async def handle(op, params):
    dsn = params["dsn"]
    prefix = params["table_prefix"]
    actor = TrustedActor("t_xstate", "u_xstate", None)

    if op == "py_seed_all":
        store = await open_store(dsn, table_prefix=prefix, schema="auto_create")
        try:
            sid = await store.create_session(make_desc(), actor=actor)
            due_ms = int(time.time() * 1000) - 5000
            timer = await store.create_timer(sid, due_at=due_ms, note="py_due_timer")
            note = await store.add_note(sid, "py pinned fact", pinned=True, key="py_k1")
            await store.set_runtime_state(
                sid,
                "todo",
                {"items": [{"id": "1", "text": "py task", "status": "in_progress", "owner": "self"}]},
            )
            bb = StoreBlackboard(store)
            bb_entry = await bb.post("team_x", text="py board memo", kind="note", author="py_agent")

            # Seed 3 active messages then compact first 2 via Python record_compaction
            s1 = await store.append_message(sid, role="user", content="py ancient secret alpha", round_index=0, send_index=1)
            s2 = await store.append_message(sid, role="assistant", content="py ancient answer beta", round_index=0, send_index=1)
            await store.append_message(sid, role="user", content="py recent tail", round_index=1, send_index=2)
            _, note_seq = await store.record_compaction(
                sid,
                from_seq=s1,
                to_seq=s2,
                note_content="py compacted summary",
                before_tokens=200,
                after_tokens=40,
                round_index=1,
                fold_seqs=[s1, s2],
                order_key=s1,
            )

            # Seed an expired closed session for TS purgeExpired to clean
            expired_sid = await store.create_session(make_desc(), actor=actor)
            old_ts = int(time.time() * 1000) - 45 * 86_400_000
            await store._db.execute(
                f"UPDATE {store.t.sessions} SET lifecycle='closed', updated_at=? WHERE session_id=?",
                (old_ts, expired_sid),
            )
            return {
                "sid": sid,
                "expired_sid": expired_sid,
                "timer_id": timer.timer_id,
                "note_id": note.note_id,
                "bb_id": bb_entry.id,
                "compact_note_seq": note_seq,
            }
        finally:
            await store.close()

    if op == "py_verify_and_cleanup_ts":
        store = await open_store(dsn, table_prefix=prefix, schema="verify")
        try:
            sid = params["sid"]
            timers = await store.list_timers(sid, statuses=("armed",))
            notes = await store.list_notes(sid)
            todo = await store.get_runtime_state(sid, "todo")
            bb = StoreBlackboard(store)
            bb_entries = await bb.read(params["board_id"])
            msgs = await store.load_all_messages(sid)
            compacted = [m for m in msgs if m.state.value == "compacted_out"]
            compact_notes = [m for m in msgs if m.name == "compact_note"]

            close_res = await store.close_if_idle(sid)
            deleted = await delete_sessions(store, sid)
            return {
                "timer_count": len(timers),
                "timer_note": timers[0].note if timers else None,
                "note_contents": [n.content for n in notes],
                "note_keys": [n.key for n in notes],
                "todo_items": (todo or {}).get("items", []),
                "bb_contents": [e.text for e in bb_entries],
                "compacted_count": len(compacted),
                "compact_note_content": compact_notes[0].content if compact_notes else None,
                "close_res": close_res,
                "deleted": list(deleted),
            }
        finally:
            await store.close()

    if op == "py_seed_phase2_interop":
        from power_loop.agent.follow_up import session_batch_content
        from power_loop.runtime.representation import ProjectedRepresentation, resolve_send_projections
        store = await open_store(dsn, table_prefix=prefix, schema="auto_create")
        try:
            sid = await store.create_session(make_desc(), actor=actor)
            batch_body = session_batch_content([
                {"item_id": "py_m1", "priority": "normal", "kind": "user", "content_json": json.dumps("hello from python batch")},
                {"item_id": "py_m2", "priority": "urgent", "kind": "task_done", "content_json": json.dumps("bg job finished")},
            ])
            await store.append_message(
                sid,
                role="user",
                content=json.dumps(batch_body, ensure_ascii=False),
                round_index=0,
                send_index=1,
                meta={"content_encoding": "json"},
            )
            await store.append_message(
                sid,
                role="assistant",
                content="py reasoned reply",
                round_index=0,
                send_index=1,
                meta={
                    "reasoning_content": "py chain of thought",
                    "thinking_blocks": [{"type": "thinking", "thinking": "py chain of thought", "signature": "sig_py_1"}],
                    "reasoning_model": "claude-sonnet-4",
                },
            )
            await store._db.execute(
                f"UPDATE {store.t.sessions} SET send_index=1, next_seq=3 WHERE session_id=?",
                (sid,),
            )
            # Also seed send 1 projection + superseding repaired row
            await store._db.execute(
                f"INSERT INTO {store.t.project_messages} "
                "(session_id, send_index, kind, content_json, rendered_text, source_seq_lo, source_seq_hi, "
                "completed_through_send_index, projector_version, token_estimate, created_at) "
                "VALUES (?, 1, 'user', ?, NULL, 1, 2, 1, 2, 10, 1)",
                (sid, json.dumps({"input": ["hello from python batch"]})),
            )
            await store._db.execute(
                f"INSERT INTO {store.t.project_messages} "
                "(session_id, send_index, kind, content_json, rendered_text, source_seq_lo, source_seq_hi, "
                "completed_through_send_index, projector_version, token_estimate, created_at) "
                "VALUES (?, 1, 'project', ?, NULL, 1, 2, 1, 2, 20, 2)",
                (sid, json.dumps({"tools": [], "final_text": "PY_STALE_PROJECT"})),
            )
            await store.upsert_repaired_projection(
                sid,
                send_index=1,
                rendered_text="PY_REPAIRED_WINS",
                content={"role": "assistant", "text": "PY_REPAIRED_WINS"},
                projector_version=2,
            )
            py_proj = await store.load_project_messages(sid)
            _, py_by_send = resolve_send_projections(py_proj, before_send_index=10)
            py_rendered = ProjectedRepresentation().render(py_by_send[1])
            return {"sid": sid, "py_rendered": py_rendered}
        finally:
            await store.close()

    if op == "py_seed_design290_interop":
        from dataclasses import replace as _dc_replace
        from power_loop.agent.runtime_store import RuntimeInputStore as _PyRIS
        from power_loop.runtime.event_subscriptions import (
            _compute_sub_id as _py_compute_sub_id,
            parse_persisted_subscriptions as _py_parse_persisted,
            shift_subscriptions_for_depth_change as _py_shift,
            subtree_event_message_id as _py_sub_evt_id,
        )
        store = await open_store(dsn, table_prefix=prefix, schema="auto_create")
        try:
            ris = _PyRIS(store)
            v1_legacy = {
                "sub_id": "sub_v1_scope_test",
                "subscriber_session_id": "d290_py_root",
                "subscriber_is_root": True,
                "origin_depth": 0,
                "min_depth": 1,
                "max_depth": 1,
                "scope": "target_only",
                "events": ["completed"],
                "tools": [],
                "wake_mode": "immediate",
                "passive_events": [],
                "coalesce_seconds": 0,
                "delivery": "follow_up",
            }
            root_ref = await ris.create_session(
                _dc_replace(make_desc(), config={"agent_depth": 0, "max_agent_depth": 4}),
                actor=actor,
                options={"session_id": "d290_py_root"},
            )
            await ris.create_session(
                _dc_replace(make_desc(), config={"agent_depth": 1, "max_agent_depth": 4, "event_subscriptions": [v1_legacy]}),
                actor=actor,
                parent=root_ref,
                options={"session_id": "d290_py_child_v1"},
            )
            # Python dict-shaped workflow_node leaf (D290-P2-8 interop)
            await ris.create_session(
                _dc_replace(make_desc(), config={"agent_depth": 1, "workflow_node": {"node_id": "py_wf_n1"}}),
                actor=actor,
                parent=root_ref,
                options={"session_id": "d290_py_wf_dict"},
            )
            past_due = int(time.time() * 1000) - 5000
            hm_evt = _py_sub_evt_id(store.store_id, "d290_py_root", "d290_py_child_v1", event_type="completed", send_index=1)
            norm_evt = _py_sub_evt_id(store.store_id, "d290_py_root", "d290_py_child_v1", event_type="waiting", send_index=2)
            await ris.accept(
                root_ref, "py host managed wake", message_id=hm_evt, actor=actor, kind="system_notice", wake=False, public=False,
                meta={"coalesce_due_ms": past_due, "sub_evt": {"event_type": "completed", "source_session_id": "d290_py_child_v1", "sub_ids": ["sub_v1_scope_test"], "host_managed_wake": True}},
            )
            await ris.accept(
                root_ref, "py normal coalesced", message_id=norm_evt, actor=actor, kind="system_notice", wake=False, public=False,
                meta={"coalesce_due_ms": past_due, "sub_evt": {"event_type": "waiting", "source_session_id": "d290_py_child_v1", "sub_ids": ["sub_v1_scope_test"]}},
            )
            py_non_bmp_id = _py_compute_sub_id("sess_parent_01", 1, None, ("😀", "\ue000"), (), ("completed",), ())
            py_v1_parsed = [r.to_dict() for r in _py_parse_persisted([v1_legacy])]
            shift_in = [
                {**v1_legacy, "sub_id": "sub_keep", "origin_depth": 1, "min_depth": 2, "max_depth": 4, "subscriber_is_root": False},
                {**v1_legacy, "sub_id": "sub_drop_oob", "origin_depth": 1, "min_depth": 1, "max_depth": 2, "subscriber_is_root": False},
            ]
            py_shifted_up, _ = _py_shift(
                shift_in, allowed_subscribers={"d290_py_root"}, moved_subscribers={"d290_py_root"}, depth_delta=-1, new_node_depth=1, new_root_sid="d290_py_root",
            )
            py_shifted_down, _ = _py_shift(
                py_shifted_up or [], allowed_subscribers={"d290_py_root"}, moved_subscribers={"d290_py_root"}, depth_delta=1, new_node_depth=2,
            )
            return {
                "store_id": store.store_id,
                "hm_evt": hm_evt,
                "norm_evt": norm_evt,
                "py_non_bmp_id": py_non_bmp_id,
                "py_v1_parsed": py_v1_parsed,
                "py_shifted_up": py_shifted_up or [],
                "py_shifted_down": py_shifted_down or [],
                "shift_in": shift_in,
            }
        finally:
            await store.close()

    if op == "py_verify_ts_design290_writes":
        from power_loop.runtime.event_subscriptions import (
            parse_persisted_subscriptions as _py_parse_persisted,
        )
        store = await open_store(dsn, table_prefix=prefix, schema="verify")
        try:
            c_row = await store._db.fetchone(
                f"SELECT descriptor_json FROM {store.t.sessions} WHERE session_id='d290_py_child_v1'",
            )
            subs = [r.to_dict() for r in _py_parse_persisted(json.loads(c_row["descriptor_json"]).get("config", {}).get("event_subscriptions"))]
            q_rows = await store._db.fetchall(
                f"SELECT item_id, status, cancel_by, error_code FROM {store.t.follow_up_queue} WHERE session_id='d290_py_root' ORDER BY id ASC",
            )
            return {
                "subs": subs,
                "queue": [
                    {
                        "item_id": str(r["item_id"]),
                        "status": str(r["status"]),
                        "cancel_by": r["cancel_by"],
                        "error_code": r["error_code"],
                    }
                    for r in q_rows
                ],
            }
        finally:
            await store.close()

    if op == "py_read_ts_reasoning":
        from power_loop.agent.stateful_loop import _row_to_loop_message
        store = await open_store(dsn, table_prefix=prefix, schema="verify")
        try:
            msgs = await store.load_all_messages(params["sid"])
            decoded = [_row_to_loop_message(m) for m in msgs if m.role == "assistant"]
            return {"assistants": decoded}
        finally:
            await store.close()

    raise ValueError(f"unknown op: {op}")

async def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        try:
            res = await handle(req["op"], req["params"])
            sys.stdout.write(json.dumps({"ok": True, "result": res}) + "\\n")
        except Exception as exc:
            sys.stdout.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}) + "\\n")
        sys.stdout.flush()

asyncio.run(main())
`;

async function callPythonBridge(
  op: string,
  params: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  const child = spawn(PY_BIN!, ["-B", "-c", PY_STATE_BRIDGE], {
    stdio: ["pipe", "pipe", "pipe"],
    env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" },
  });
  let stderr = "";
  child.stderr.on("data", (d: Buffer) => {
    stderr += d.toString("utf8");
  });
  const rl = readline.createInterface({ input: child.stdout });
  const nextLine = new Promise<string>((resolve, reject) => {
    let gotLine = false;
    rl.once("line", (line) => {
      gotLine = true;
      resolve(line);
    });
    child.once("error", reject);
    child.once("exit", (code) => {
      if (!gotLine) {
        reject(new Error(`python bridge exited ${String(code)} without output: ${stderr}`));
      }
    });
  });
  child.stdin.write(`${JSON.stringify({ op, params })}\n`);
  child.stdin.end();
  const raw = await nextLine;
  rl.close();
  const parsed = JSON.parse(raw) as { ok: boolean; result?: Record<string, unknown>; error?: string };
  if (!parsed.ok) {
    throw new Error(`Python bridge op '${op}' failed: ${parsed.error}\n${stderr}`);
  }
  return parsed.result!;
}

async function dropPrefixed(dsn: string, prefix: string): Promise<void> {
  const db = await connectDatabase(dsn);
  try {
    for (const table of [...CONTRACT_TABLES, "schema_migrations"]) {
      await db.execute(`DROP TABLE IF EXISTS ${prefix}${table}`);
    }
  } finally {
    await db.close();
  }
}

interface DialectTarget {
  name: string;
  setup: () => { dsn: string; prefix: string; cleanup: () => Promise<void> };
}

function buildDialectTargets(): DialectTarget[] {
  const targets: DialectTarget[] = [
    {
      name: "sqlite",
      setup: () => {
        const dir = mkdtempSync(join(tmpdir(), "pl_xstate_sqlite_"));
        const dsn = `sqlite:///${join(dir, "xstate.db")}`;
        return {
          dsn,
          prefix: "xs_",
          cleanup: async () => {
            rmSync(dir, { recursive: true, force: true });
          },
        };
      },
    },
  ];
  if (PG_DSN) {
    assertTestDsn(PG_DSN);
    targets.push({
      name: "postgres",
      setup: () => {
        const prefix = `xsp_${randomBytes(3).toString("hex")}_`;
        return {
          dsn: PG_DSN,
          prefix,
          cleanup: () => dropPrefixed(PG_DSN, prefix),
        };
      },
    });
  }
  if (MYSQL_DSN) {
    assertTestDsn(MYSQL_DSN);
    targets.push({
      name: "mysql",
      setup: () => {
        const prefix = `xsm_${randomBytes(3).toString("hex")}_`;
        return {
          dsn: MYSQL_DSN,
          prefix,
          cleanup: () => dropPrefixed(MYSQL_DSN, prefix),
        };
      },
    });
  }
  return targets;
}

describe.skipIf(!PY_BIN)(
  "Phase 9 — Bidirectional Python <-> TypeScript State & Tool Interop (3 Dialects)",
  () => {
    for (const target of buildDialectTargets()) {
      it(`[${target.name}] Python writes timers/notes/todos/blackboard/compaction/expired -> TS executes & mutates; TS writes -> Python verifies & deletes`, {
        timeout: 60_000,
      }, async () => {
        const { dsn, prefix, cleanup } = target.setup();
        try {
          // ── Direction 1: Python seeds everything -> TypeScript reads, fires, mutates, recalls, purges ──
          const seeded = await callPythonBridge("py_seed_all", { dsn, table_prefix: prefix });
          const pySid = String(seeded.sid);
          const expiredSid = String(seeded.expired_sid);

          const tsStore = await openStore(dsn, { tablePrefix: prefix, schema: "verify" });
          let rt: Runtime | null = null;
          try {
            // 1) Timer: TS TimerRunner fires Python-created due timer -> delivers [timer #...] into inbox
            const factory = new RegistryRuntimeFactory();
            factory.register("xstate.agent@215", () => ({ llm: new EchoLLMService({ reply: "OK" }) }));
            rt = new Runtime({
              store: tsStore,
              factory,
              nodeId: "ts_xstate_n1",
              recoveryIntervalS: null,
              timersEnabled: false,
            });
            const runner = new TimerRunner({ store: tsStore, client: rt.client });
            const fired = await runner.scanOnce();
            expect(fired).toBeGreaterThanOrEqual(1);
            const firedTimers = await tsStore.listTimers(pySid, { statuses: ["fired"] });
            expect(firedTimers.some((t) => t.note === "py_due_timer")).toBe(true);

            // 2) Notes: TS NoteMemory + runNote reads & updates Python-created note
            const noteMem = new NoteMemory(tsStore);
            const recalledNotes = await noteMem.recall({
              sessionId: pySid,
              messages: [],
              budgetTokens: 500,
            });
            expect(recalledNotes.some((m) => String(m.content).includes("py pinned fact"))).toBe(true);
            await runWithToolRuntimeContext(
              { sessionId: pySid, store: tsStore, sendIndex: 2, assistantSeq: 4, toolCallId: "tc_n1" },
              async () => {
                const listed = await runNote({ action: "list" });
                expect(listed).toContain("py pinned fact");
                await runNote({ action: "add", key: "ts_k2", content: "ts follow-up note" });

                // 3) Todo: TS reads Python todo state & updates via runTodo
                const pyTodoState = (await tsStore.getRuntimeState(pySid, "todo")) as {
                  items?: { text?: string }[];
                } | null;
                expect(pyTodoState?.items?.[0]?.text).toBe("py task");
                const todoUpd = await runTodo([
                  { id: "1", text: "py task", status: "completed", owner: "self" },
                  { id: "2", text: "ts task", status: "in_progress", owner: "self" },
                ]);
                expect(todoUpd).toContain("ts task");

                // 4) Blackboard: TS runBoard reads Python post & posts reply
                const bb = new StoreBlackboard(tsStore);
                const readOut = await runBoard(
                  { action: "read" },
                  { blackboard: bb, blackboardId: "team_x" },
                );
                expect(readOut).toContain("py board memo");
                await runBoard(
                  { action: "post", text: "ts board reply", kind: "decision" },
                  { blackboard: bb, blackboardId: "team_x" },
                );

                // 5) Recall: TS runRecallCompacted reads Python's compacted_out rows
                const recalled = await runRecallCompacted({ query: "ancient secret" });
                expect(recalled).toContain("py ancient secret alpha");
              },
            );

            // 6) Retention: TS purgeExpired cleans Python's expired closed session
            const purged = await tsStore.purgeExpired(Date.now(), { limit: 100 });
            expect(purged.deleted.sessions).toBe(1);
            expect(await tsStore.getSession(expiredSid)).toBeNull();

            // ── Direction 2: TypeScript writes everything -> Python verifies & closes/deletes ──
            const actor = createTrustedActor("t_xstate", "u_xstate");
            const tsSid = await tsStore.createSession(
              validateRuntimeDescriptor({
                schema_version: 2,
                kind: "agent",
                definition_ref: "xstate.agent@215",
                model_profile_ref: null,
                tool_profile_ref: "spec.tools@215",
                hook_profile_ref: "spec.hooks@215",
                resource_profile_ref: "spec.resources@215",
                config: {},
                host_context: {},
              }),
              { actor },
            );
            await tsStore.createTimer(tsSid, Date.now() + 120_000, { note: "ts_future_timer" });
            await runWithToolRuntimeContext(
              { sessionId: tsSid, store: tsStore, sendIndex: 1, assistantSeq: 1, toolCallId: "tc_ts2" },
              async () => {
                await runNote({ action: "add", key: "ts_key", content: "ts written fact", pinned: true });
                await runTodo([{ id: "1", text: "ts canonical todo", status: "pending", owner: "self" }]);
                const bb = new StoreBlackboard(tsStore);
                await runBoard(
                  { action: "post", text: "ts board entry" },
                  { blackboard: bb, blackboardId: "team_y" },
                );
              },
            );
            const sink = new SqliteSink(tsStore, tsSid);
            sink.sendIndex = 1;
            await sink.onMessageAppended({ role: "user", content: "ts old msg 1" }, { roundIndex: 0 });
            await sink.onMessageAppended({ role: "assistant", content: "ts old msg 2" }, { roundIndex: 0 });
            await sink.onMessageAppended({ role: "user", content: "ts live tail" }, { roundIndex: 1 });
            await sink.onCompaction({
              foldStartIdx: 0,
              foldEndIdx: 1,
              summaryText: "ts compacted summary",
              beforeTokens: 120,
              afterTokens: 30,
              roundIndex: 1,
              expectedHistoryLen: 3,
            });
            await rt.aclose({ closeStore: false });
            rt = null;
            await tsStore.close();

            const pyChecked = await callPythonBridge("py_verify_and_cleanup_ts", {
              dsn,
              table_prefix: prefix,
              sid: tsSid,
              board_id: "team_y",
            });
            expect(pyChecked.timer_count).toBe(1);
            expect(pyChecked.timer_note).toBe("ts_future_timer");
            expect(pyChecked.note_contents).toContain("ts written fact");
            expect(pyChecked.note_keys).toContain("ts_key");
            expect(pyChecked.todo_items).toEqual([
              { id: "1", text: "ts canonical todo", status: "pending", owner: "self" },
            ]);
            expect(pyChecked.bb_contents).toContain("ts board entry");
            expect(pyChecked.compacted_count).toBe(2);
            expect(pyChecked.compact_note_content).toBe("ts compacted summary");
            expect(pyChecked.close_res).toBe("closed");
            expect(pyChecked.deleted).toEqual([tsSid]);
          } finally {
            if (rt) await rt.aclose({ closeStore: false }).catch(() => {});
            await tsStore.close().catch(() => {});
          }
        } finally {
          await cleanup();
        }
      });

      it(`[${target.name}] Phase 2 interop: Python batch envelope, bidirectional reasoning_model/thinking_blocks, and repaired-row arbitration parity`, {
        timeout: 60_000,
      }, async () => {
        const { dsn, prefix, cleanup } = target.setup();
        try {
          const seeded = await callPythonBridge("py_seed_phase2_interop", { dsn, table_prefix: prefix });
          const sid = String(seeded.sid);
          const pyRendered = seeded.py_rendered as Record<string, unknown>[];

          const tsStore = await openStore(dsn, { tablePrefix: prefix, schema: "verify" });
          try {
            // 1. Repaired-row arbitration matches Python byte-for-byte
            const tsProj = await tsStore.loadContextProjections(sid, { beforeSendIndex: 10 });
            const { bySend } = resolveSendProjections(tsProj, { beforeSendIndex: 10 });
            const tsRendered = new ProjectedRepresentation().render(bySend.get(1) ?? []);
            expect(tsRendered).toEqual(pyRendered);
            expect(JSON.stringify(tsRendered)).toContain("PY_REPAIRED_WINS");
            expect(JSON.stringify(tsRendered)).not.toContain("PY_STALE_PROJECT");

            // 2. recall_send decodes Python batch envelope cleanly
            const recalled = await runWithToolRuntimeContext(
              { sessionId: sid, store: tsStore, sendIndex: 2, assistantSeq: 3, toolCallId: "tc_r1" },
              () => runRecallSend({ send_index: 1 }),
            );
            expect(recalled).toContain("hello from python batch");
            expect(recalled).toContain("bg job finished");
            expect(recalled).not.toContain("[object Object]");

            // 3. StatefulAgentLoop reads Python batch envelope + thinking_blocks + reasoning_model,
            //    and writes canonical reasoning_model back so Python reads it cleanly!
            const seen: LLMMessage[][] = [];
            const loop = new StatefulAgentLoop({
              store: tsStore,
              config: { model: "claude-sonnet-4" },
              eventBus: new AgentEventBus(),
              llm: {
                async complete(req) {
                  seen.push(req.messages);
                  return new LLMResponse({
                    rawText: "ts reasoned reply",
                    think: "ts chain of thought",
                    thinkingBlocks: [
                      { type: "thinking", thinking: "ts chain of thought", signature: "sig_ts_2" },
                    ],
                    finishReason: "stop",
                  });
                },
                async *stream() {},
                async close() {},
              },
            });
            const res = await loop.send("turn 2 from ts", { sessionId: sid });
            expect(res.status).toBe("completed");
            expect(typeof seen[0]![0]?.content).toBe("string");
            expect(String(seen[0]![0]?.content)).toContain("hello from python batch");
            expect(String(seen[0]![0]?.content)).toContain("bg job finished");
            expect(seen[0]![1]?.thinking_blocks).toEqual([
              { type: "thinking", thinking: "py chain of thought", signature: "sig_py_1" },
            ]);
          } finally {
            await tsStore.close();
          }

          // 4. Python reads TS-written assistant message with canonical `reasoning_model` & `thinking_blocks`
          const pyRead = await callPythonBridge("py_read_ts_reasoning", {
            dsn,
            table_prefix: prefix,
            sid,
          });
          const assistants = pyRead.assistants as Record<string, unknown>[];
          const tsAsst = assistants.find((a) => a.content === "ts reasoned reply");
          expect(tsAsst).toBeDefined();
          expect(tsAsst?._reasoning_model).toBe("claude-sonnet-4");
          expect(tsAsst?.thinking_blocks).toEqual([
            { type: "thinking", thinking: "ts chain of thought", signature: "sig_ts_2" },
          ]);
        } finally {
          await cleanup();
        }
      });

      it(`[${target.name}] Design 290 interop: host_managed_wake, Python workflow_node dict, V1 scope, shift promote/demote/oob, non-BMP sub_id, and cancel_by='removed'`, async () => {
        const { dsn, prefix, cleanup } = target.setup();
        try {
          const seeded = await callPythonBridge("py_seed_design290_interop", {
            dsn,
            table_prefix: prefix,
          });
          const hmEvt = String(seeded.hm_evt);
          const normEvt = String(seeded.norm_evt);

          // 1. Non-BMP sub_id parity (Python vs TS)
          expect(computeSubId("sess_parent_01", 1, null, ["😀", "\ue000"], [], ["completed"], [])).toBe(
            String(seeded.py_non_bmp_id),
          );

          // 2. shift_subscriptions_for_depth_change upward promotion, drop-on-oob, and downward demotion parity
          const tsShiftedUp = shiftSubscriptionsForDepthChange(seeded.shift_in, {
            allowedSubscribers: new Set(["d290_py_root"]),
            movedSubscribers: new Set(["d290_py_root"]),
            depthDelta: -1,
            newNodeDepth: 1,
            newRootSid: "d290_py_root",
          }).subs;
          expect(tsShiftedUp).toEqual(seeded.py_shifted_up);
          expect(tsShiftedUp).toHaveLength(1);
          expect(tsShiftedUp[0]!.subscriber_is_root).toBe(true);

          const tsShiftedDown = shiftSubscriptionsForDepthChange(tsShiftedUp, {
            allowedSubscribers: new Set(["d290_py_root"]),
            movedSubscribers: new Set(["d290_py_root"]),
            depthDelta: 1,
            newNodeDepth: 2,
          }).subs;
          expect(tsShiftedDown).toEqual(seeded.py_shifted_down);
          expect(tsShiftedDown[0]!.subscriber_is_root).toBe(false);

          const tsStore = await openStore(dsn, { tablePrefix: prefix, schema: "verify" });
          try {
            const port = new RuntimeInputStore(tsStore);
            const rootRef = createTargetRef(tsStore.storeId, "d290_py_root");
            const actor = createTrustedActor("t_xstate", "u_xstate", "d290_py_root");

            // 3. V1 scope='target_only' parity (both PY and TS ignore legacy scope and default include_future=true)
            const v1Row = await tsStore.getSession("d290_py_child_v1");
            const tsV1Parsed = parsePersistedSubscriptions(
              JSON.parse(String(v1Row!.descriptor_json)).config?.event_subscriptions,
            );
            expect(tsV1Parsed).toEqual(seeded.py_v1_parsed);
            expect(tsV1Parsed[0]!.include_future).toBe(true);

            // 4. Python host_managed_wake=true skipped by TS promotePendingWake & findCoalescedSubEvtsWithDue
            const promo = await port.promotePendingWake(rootRef, { onlyDue: true });
            expect(promo.promoted).toBe(1); // ONLY normEvt promoted; hmEvt stays wake=0!
            expect(await port.findCoalescedSubEvtsWithDue()).toEqual([]); // hmEvt skipped by default
            const dueWithHm = await port.findCoalescedSubEvtsWithDue({ includeHostManaged: true });
            expect(dueWithHm.map((d) => d.sessionId)).toEqual(["d290_py_root"]);
            const qAfter = await tsStore.db.fetchall(
              `SELECT item_id, wake, status FROM ${tsStore.t.follow_up_queue} WHERE session_id='d290_py_root'`,
            );
            const qMap = new Map(
              qAfter.map((r) => [String(r.item_id), { wake: Number(r.wake), status: String(r.status) }]),
            );
            expect(qMap.get(hmEvt)).toEqual({ wake: 0, status: "pending" });
            expect(qMap.get(normEvt)).toEqual({ wake: 1, status: "pending" });

            // 5. Python dict-shaped workflow_node is rejected by TS subscription target check
            //    AND live TS RuntimeWorker executes it with execRole === "workflow_node" (non-workflow tool stripped)!
            await expect(
              port.updateSubtreeSubscriptions(createTargetRef(tsStore.storeId, "d290_py_wf_dict"), {
                actor,
                subscriberSid: "d290_py_root",
                removeSubIds: "*",
              }),
            ).rejects.toThrow(/forbidden/i);

            const observedToolsBySid = new Map<string, string[]>();
            const wfFactory = new RegistryRuntimeFactory();
            wfFactory.register("xstate.agent@215", (_desc, buildCtx) => {
              const wfReg = new ToolRegistry();
              wfReg.register(
                {
                  name: "subagent_only_tool",
                  description: "blocked on workflow_node",
                  inputSchema: { type: "object", properties: {} },
                  allowedRoles: ["main", "subagent"],
                },
                async () => "nope",
              );
              wfReg.register(
                {
                  name: "wf_only_tool",
                  description: "allowed on workflow_node",
                  inputSchema: { type: "object", properties: {} },
                  allowedRoles: ["workflow_node"],
                },
                async () => "ok",
              );
              return {
                llm: {
                  async complete(req) {
                    observedToolsBySid.set(
                      buildCtx.target.session_id,
                      (req.tools ?? []).map((t) => t.function.name),
                    );
                    return new LLMResponse({ rawText: "wf ok", finishReason: "stop" });
                  },
                  async *stream() {},
                  async close() {},
                },
                toolRegistry: wfReg,
              };
            });
            const wfRt = new Runtime({
              store: tsStore,
              factory: wfFactory,
              nodeId: "ts_wf_interop",
              recoveryIntervalS: null,
              timersEnabled: false,
            });
            await wfRt.start();
            try {
              const wfTarget = createTargetRef(tsStore.storeId, "d290_py_wf_dict");
              const wfRcpt = await wfRt.client.send(wfTarget, "run dict wf node", {
                messageId: "msg_wf_dict_interop",
                actor: createTrustedActor("t_xstate", "u_xstate", null),
                wake: true,
              });
              expect(wfRcpt.input_ref).toBeTruthy();
              await wfRt.client.wait(wfRcpt.input_ref!, {
                actor: createTrustedActor("t_xstate", "u_xstate", null),
                deadlineMs: Date.now() + 5000,
              });
              const wfTools = observedToolsBySid.get("d290_py_wf_dict") ?? [];
              expect(wfTools).not.toContain("subagent_only_tool");
              expect(wfTools).toContain("wf_only_tool"); // proves execRole === "workflow_node" on Python dict workflow_node!
            } finally {
              await wfRt.aclose({ closeStore: false });
            }

            // 6. TS unsubscribe voids Python-written sub_evt with cancel_by='removed', then TS attaches a V2 rule
            await port.updateSubtreeSubscriptions(null, {
              actor,
              subscriberSid: "d290_py_root",
              removeSubIds: "*",
            });
            const tsV2Rule = {
              sub_id: computeSubId("d290_py_root", 1, 2, ["\ue000", "😀"], [], ["completed"], []),
              subscriber_session_id: "d290_py_root",
              subscriber_is_root: true,
              origin_depth: 0,
              min_depth: 1,
              max_depth: 2,
              definitions: ["\ue000", "😀"],
              names: [],
              events: ["completed" as const],
              tools: [],
              wake_mode: "immediate" as const,
              passive_events: [] as "completed"[],
              coalesce_seconds: 0,
              delivery: "follow_up" as const,
              expires_at_ms: null,
              include_future: true,
            };
            await port.updateSubtreeSubscriptions(createTargetRef(tsStore.storeId, "d290_py_child_v1"), {
              actor,
              subscriberSid: "d290_py_root",
              add: [tsV2Rule],
            });
            const qVoid = await tsStore.db.fetchall(
              `SELECT item_id, status, cancel_by, error_code FROM ${tsStore.t.follow_up_queue} WHERE session_id='d290_py_root'`,
            );
            expect(
              qVoid.every(
                (r) => r.status === "void" && r.cancel_by === "removed" && r.error_code === "unsubscribed",
              ),
            ).toBe(true);
          } finally {
            await tsStore.close();
          }

          // 7. Reverse direction (TS -> Python): Python reads TS-written V2 rule & cancel_by='removed' voided rows identically!
          const pyReadBack = await callPythonBridge("py_verify_ts_design290_writes", {
            dsn,
            table_prefix: prefix,
          });
          const pySubsBack = pyReadBack.subs as Array<Record<string, unknown>>;
          expect(pySubsBack).toHaveLength(1);
          expect(pySubsBack[0]!.definitions).toEqual(["\ue000", "😀"]);
          const pyQueueBack = pyReadBack.queue as Array<Record<string, unknown>>;
          expect(pyQueueBack.length).toBeGreaterThanOrEqual(2);
          expect(
            pyQueueBack.every(
              (r) => r.status === "void" && r.cancel_by === "removed" && r.error_code === "unsubscribed",
            ),
          ).toBe(true);
        } finally {
          await cleanup();
        }
      });
    }
  },
);
