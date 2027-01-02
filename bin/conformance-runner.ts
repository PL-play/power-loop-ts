#!/usr/bin/env node
/**
 * Black-box Conformance SUT CLI speaking spec/harness/RUNNER_PROTOCOL.md
 * (JSON Lines over stdin/stdout).
 */
import * as readline from "node:readline";
import {
  AgentPipeline,
  canonicalJson,
  childCreationIdentityHash,
  childSessionId,
  childStartMessageId,
  classifyRepairKind,
  computeProjectionPolicyFingerprint,
  computeSubId,
  createInputRef,
  createTargetRef,
  createTrustedActor,
  descriptorHash,
  foldDedupHash,
  type InputRef,
  identifier,
  type LLMMessage,
  type LLMRequest,
  LLMResponse,
  type LLMService,
  type LLMStreamChunk,
  MemoryMessageTransport,
  type Priority,
  ProjectedRepresentation,
  type ProjectionRenderConfig,
  planContinuation,
  provisionLockKey,
  RegistryRuntimeFactory,
  type ResultKind,
  Runtime,
  type RuntimeDescriptor,
  RuntimeRequestError,
  readWorkflowJournal,
  requestHash,
  resultMessageId,
  resumeRun,
  rootCreationIdentityHash,
  type SendMessageRecord,
  SessionBusy,
  SessionLeaseLost,
  StoreSchemaError,
  sanitizeRequestMessagesList,
  sha256Canonical,
  slimToolArgs,
  submitWorkflow,
  subtreeEventMessageId,
  type TargetRef,
  VERSION,
  validatePublicMessageId,
  validateRuntimeDescriptor,
  validateTransportPacket,
  WorkflowSpec,
  workflowDriverSessionId,
  workflowJournalNodeKey,
  workflowStartMessageId,
} from "../src/index.js";
import {
  asInt,
  assertTestDsn,
  type ClaimedBatch,
  connectDatabase,
  ensureTaskSchema,
  openStore,
  type ProjectMessageRow,
  RuntimeInputStore,
  SessionStore,
  SqlCountingDatabase,
  TASK_PROTOCOL_VERSION,
  TASK_SCHEMA_VERSION,
  updateFoldStats,
  validateTablePrefix,
  verifyTaskSchema,
} from "../src/store/index.js";

const LONE_SURROGATE_MARKER = "__LONE_SURROGATE__";

function expandTestMarkers(obj: unknown): unknown {
  if (typeof obj === "string") {
    return obj.split(LONE_SURROGATE_MARKER).join("\uD800");
  }
  if (Array.isArray(obj)) {
    return obj.map(expandTestMarkers);
  }
  if (obj !== null && typeof obj === "object") {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(obj as Record<string, unknown>)) {
      out[k.split(LONE_SURROGATE_MARKER).join("\uD800")] = expandTestMarkers(v);
    }
    return out;
  }
  return obj;
}

function mapSnakeRenderConfig(raw: unknown): Partial<ProjectionRenderConfig> | undefined {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return undefined;
  const r = raw as Record<string, unknown>;
  const out: Partial<ProjectionRenderConfig> = {};
  if (typeof r.user_tag === "string") out.userTag = r.user_tag;
  if (typeof r.project_tag === "string") out.projectTag = r.project_tag;
  if (typeof r.tools_header === "string") out.toolsHeader = r.tools_header;
  if (typeof r.tool_sep === "string") out.toolSep = r.tool_sep;
  if (typeof r.tool_arg_sep === "string") out.toolArgSep = r.tool_arg_sep;
  if (typeof r.include_tools === "boolean") out.includeTools = r.include_tools;
  if (typeof r.include_final_text === "boolean") out.includeFinalText = r.include_final_text;
  if (typeof r.empty_project === "string") out.emptyProject = r.empty_project;
  if (typeof r.fold_note === "string") out.foldNote = r.fold_note;
  if (typeof r.tool_only_tail === "string") out.toolOnlyTail = r.tool_only_tail;
  return out;
}

function replaceSpecialFloats(obj: unknown): unknown {
  if (obj === "__NAN__") return Number.NaN;
  if (obj === "__INF__") return Number.POSITIVE_INFINITY;
  if (obj === "__NINF__") return Number.NEGATIVE_INFINITY;
  if (Array.isArray(obj)) return obj.map(replaceSpecialFloats);
  if (obj !== null && typeof obj === "object") {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(obj as Record<string, unknown>)) {
      out[k] = replaceSpecialFloats(v);
    }
    return out;
  }
  return obj;
}

function makeDescriptor(config: Record<string, unknown> = {}): RuntimeDescriptor {
  return validateRuntimeDescriptor({
    schema_version: 2,
    kind: "agent",
    definition_ref: "spec.agent@215",
    model_profile_ref: null,
    tool_profile_ref: "spec.tools@215",
    hook_profile_ref: "spec.hooks@215",
    resource_profile_ref: "spec.resources@215",
    config,
    host_context: {},
  });
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function assert(cond: unknown, msg = "assertion failed"): asserts cond {
  if (!cond) throw new Error(msg);
}

class TsConformanceSut {
  private readonly abandoned = new Map<string, { batch: ClaimedBatch; prefix: string }>();

  async handle(op: string, params: Record<string, unknown>): Promise<Record<string, unknown>> {
    switch (op) {
      case "ping":
        return {
          implementation: "power-loop-ts",
          version: VERSION,
          schema_version: TASK_SCHEMA_VERSION,
          protocol_version: TASK_PROTOCOL_VERSION,
        };
      case "canonical_hash":
        return this.opCanonicalHash(params);
      case "table_prefix_check":
        validateTablePrefix(params.prefix);
        return { valid: true };
      case "provision_lock_key": {
        const key = provisionLockKey(String(params.prefix));
        return { pg_lock_int64: key.pgLockInt64Str, mysql_lock_name: key.mysqlLockName };
      }
      case "domain_hash":
        return this.opDomainHash(params);
      case "validate_entity":
        return this.opValidateEntity(params);
      case "fold_stats_case":
        return this.opFoldStatsCase(params);
      case "provision_schema":
        return this.opProvisionSchema(params);
      case "verify_schema":
        return this.opVerifySchema(params);
      case "run_ddl_check_case":
        return this.opRunDdlCheckCase(params);
      case "run_inbox_case":
        return this.opRunInboxCase(params);
      case "run_lease_case":
        return this.opRunLeaseCase(params);
      case "run_projection_case":
        return this.opRunProjectionCase(params);
      case "compile_workflow_yaml":
        return this.opCompileWorkflowYaml(params);
      case "plan_continuation":
        return this.opPlanContinuation(params);
      case "slim_tool_args":
        return this.opSlimToolArgs(params);
      case "projection_policy_fingerprint":
        return this.opProjectionPolicyFingerprint(params);
      case "project_and_render":
        return this.opProjectAndRender(params);
      case "sanitize_request_messages":
        return this.opSanitizeRequestMessages(params);
      case "request_repair_kind":
        return this.opRequestRepairKind(params);
      case "run_workflow_case":
        return this.opRunWorkflowCase(params);
      case "interop_client_submit":
        return this.opInteropClientSubmit(params);
      case "interop_client_wait":
        return this.opInteropClientWait(params);
      case "interop_worker_step":
        return this.opInteropWorkerStep(params);
      case "interop_worker_claim_and_abandon":
        return this.opInteropWorkerClaimAndAbandon(params);
      case "interop_worker_stale_commit":
        return this.opInteropWorkerStaleCommit(params);
      default:
        throw new RuntimeRequestError("invalid_options", `unknown op '${op}'`);
    }
  }

  private opCanonicalHash(params: Record<string, unknown>): Record<string, unknown> {
    if ("special_float" in params) {
      const sf = String(params.special_float);
      const val =
        sf === "NaN" ? Number.NaN : sf === "Infinity" ? Number.POSITIVE_INFINITY : Number.NEGATIVE_INFINITY;
      return { canonical: canonicalJson(val), sha256: sha256Canonical(val) };
    }
    return {
      canonical: canonicalJson(params.input),
      sha256: sha256Canonical(params.input),
    };
  }

  private opDomainHash(params: Record<string, unknown>): Record<string, unknown> {
    const formula = String(params.formula);
    const p = params.params as Record<string, unknown>;
    switch (formula) {
      case "descriptor_hash":
        return { value: descriptorHash(validateRuntimeDescriptor(p.descriptor as Record<string, unknown>)) };
      case "root_creation_identity_hash":
        return {
          value: rootCreationIdentityHash({
            storeId: String(p.store_id),
            parentSessionId: p.parent_session_id == null ? null : String(p.parent_session_id),
            creationCallRef: p.creation_call_ref ?? null,
            creationToolCallId: p.creation_tool_call_id == null ? null : String(p.creation_tool_call_id),
            descriptor: validateRuntimeDescriptor(p.descriptor as Record<string, unknown>),
            startInputMessageId: p.start_input_message_id == null ? null : String(p.start_input_message_id),
          }),
        };
      case "child_session_id":
        return {
          value: childSessionId(
            String(p.store_id),
            String(p.parent_session_id),
            p.call_ref,
            String(p.tool_call_id),
          ),
        };
      case "child_start_message_id":
        return { value: childStartMessageId(String(p.store_id), String(p.session_id)) };
      case "child_creation_identity_hash": {
        const si = p.start_input as Record<string, unknown>;
        return {
          value: childCreationIdentityHash({
            storeId: String(p.store_id),
            parentSessionId: String(p.parent_session_id),
            callRef: p.call_ref,
            toolCallId: String(p.tool_call_id),
            descriptor: validateRuntimeDescriptor(p.descriptor as Record<string, unknown>),
            startInput: createInputRef(si.store_id, si.session_id, si.message_id),
          }),
        };
      }
      case "workflow_driver_session_id":
        return {
          value: workflowDriverSessionId(
            String(p.store_id),
            String(p.caller_session_id),
            String(p.message_id),
            p.call_ref ?? null,
            p.tool_call_id == null ? null : String(p.tool_call_id),
          ),
        };
      case "workflow_start_message_id":
        return { value: workflowStartMessageId(String(p.store_id), String(p.driver_session_id)) };
      case "request_hash": {
        const target = createTargetRef(p.store_id, p.session_id);
        return {
          value: requestHash(
            target,
            p.body,
            String(p.priority) as Priority,
            p.max_rounds == null ? null : Number(p.max_rounds),
          ),
        };
      }
      case "result_message_id": {
        const t = createTargetRef(p.store_id, p.session_id);
        const s = createInputRef(p.store_id, p.session_id, p.start_message_id);
        return {
          value: resultMessageId(
            t,
            s,
            p.send_index == null ? null : Number(p.send_index),
            String(p.result_kind) as ResultKind,
          ),
        };
      }
      case "sub_id":
        return {
          value: computeSubId(
            String(p.subscriber_sid),
            Number(p.rel_min),
            p.rel_max == null ? null : Number(p.rel_max),
            p.definitions as string[],
            p.names as string[],
            p.events as string[],
            p.tools as string[],
          ),
        };
      case "subtree_event_message_id":
        return {
          value: subtreeEventMessageId({
            storeId: String(p.store_id),
            subscriberSid: String(p.subscriber_sid),
            sourceSid: String(p.source_sid),
            eventType: String(p.event_type),
            sendIndex: p.send_index,
            toolCallId: p.tool_call_id == null ? null : String(p.tool_call_id),
          }),
        };
      case "workflow_journal_node_key": {
        const driver = createTargetRef(p.store_id, p.driver_session_id);
        return {
          value: workflowJournalNodeKey(
            driver,
            String(p.run_id),
            p.node_path as unknown[],
            p.iteration_path as unknown[],
            Number(p.attempt),
            Number(p.continuation),
          ),
        };
      }
      case "fold_dedup_hash":
        return { value: foldDedupHash(p.key) };
      default:
        throw new RuntimeRequestError("invalid_options", `unknown formula '${formula}'`);
    }
  }

  private opValidateEntity(params: Record<string, unknown>): Record<string, unknown> {
    const entity = String(params.entity);
    const p = replaceSpecialFloats(params.params) as Record<string, unknown>;
    switch (entity) {
      case "identifier":
        identifier(p.value, p.limit == null ? 64 : Number(p.limit));
        return { valid: true };
      case "target_ref":
        createTargetRef(p.store_id, p.session_id);
        return { valid: true };
      case "input_ref":
        createInputRef(p.store_id, p.session_id, p.message_id);
        return { valid: true };
      case "trusted_actor":
        createTrustedActor(p.tenant_id, p.principal_id, p.session_id);
        return { valid: true };
      case "runtime_descriptor":
        validateRuntimeDescriptor(p);
        return { valid: true };
      case "transport_packet":
        validateTransportPacket(p);
        return { valid: true };
      case "transport_packet_publish": {
        const pkt = validateTransportPacket({
          ...p,
          payload: { pad: "x".repeat(Number(p.payload_padding_bytes)) },
        });
        const tr = new MemoryMessageTransport();
        try {
          tr.publish(pkt);
        } finally {
          tr.aclose();
        }
        return { valid: true };
      }
      case "public_message_id":
        validatePublicMessageId(p.message_id);
        return { valid: true };
      default:
        throw new RuntimeRequestError("invalid_options", `unknown entity '${entity}'`);
    }
  }

  private opFoldStatsCase(params: Record<string, unknown>): Record<string, unknown> {
    const scenario = String(params.scenario);
    if (scenario === "fold_stats_eviction_cap") {
      let state: Record<string, unknown> | null = null;
      const sends = params.sends as {
        send_index: number;
        dedup_keys: unknown[];
        token_delta: number;
        row_delta: number;
      }[];
      for (const step of sends) {
        state = updateFoldStats(state, {
          sendIndex: step.send_index,
          dedupKeys: step.dedup_keys,
          tokenDelta: step.token_delta,
          rowDelta: step.row_delta,
          maxKeys: Number(params.max_keys),
        }) as unknown as Record<string, unknown>;
      }
      assert(state !== null);
      return {
        v: state.v,
        sends: state.sends,
        rows: state.rows,
        tokens: state.tokens,
        maximum: state.maximum,
        dedup_len: Object.keys(state.dedup as Record<string, number>).length,
      };
    }
    if (scenario === "fold_stats_compact_reset") {
      const base = updateFoldStats(null, {
        sendIndex: 1,
        dedupKeys: ["k1", "k2"],
        tokenDelta: 99,
        rowDelta: 2,
      });
      const reset = updateFoldStats(base as unknown as Record<string, unknown>, {
        sendIndex: Number(params.send_index),
        tokenDelta: Number(params.token_delta),
        compactReset: true,
      });
      return {
        v: reset.v,
        sends: reset.sends,
        rows: reset.rows,
        tokens: reset.tokens,
        maximum: reset.maximum,
        compact_to_send: reset.compact_to_send,
        dedup: reset.dedup,
      };
    }
    throw new RuntimeRequestError("invalid_options", `unknown fold_stats scenario '${scenario}'`);
  }

  private async opProvisionSchema(params: Record<string, unknown>): Promise<Record<string, unknown>> {
    const dsn = String(params.dsn);
    const prefix = String(params.table_prefix);
    assertTestDsn(dsn);
    const store = await openStore(dsn, { tablePrefix: prefix, schema: "auto_create" });
    try {
      return {
        version: TASK_SCHEMA_VERSION,
        store_id: store.storeId,
        protocol_version: TASK_PROTOCOL_VERSION,
      };
    } finally {
      await store.close();
    }
  }

  private async opVerifySchema(params: Record<string, unknown>): Promise<Record<string, unknown>> {
    const dsn = String(params.dsn);
    const prefix = String(params.table_prefix);
    assertTestDsn(dsn);
    const store = await openStore(dsn, { tablePrefix: prefix, schema: "verify" });
    try {
      await verifyTaskSchema(store.db, prefix);
      return { verified: true, store_id: store.storeId };
    } finally {
      await store.close();
    }
  }

  private async opRunDdlCheckCase(params: Record<string, unknown>): Promise<Record<string, unknown>> {
    const dsn = String(params.dsn);
    const prefix = String(params.table_prefix);
    const mutation = String(params.mutation);
    assertTestDsn(dsn);
    const store = await openStore(dsn, { tablePrefix: prefix, schema: "auto_create" });
    try {
      const db = store.db;
      const s = store.t.sessions;
      const q = store.t.follow_up_queue;
      const h64 = "a".repeat(64);
      const now = Date.now();
      const baseSid = "sess_ddl_base";
      await db.execute(
        `INSERT INTO ${s} (session_id,root_session_id,session_kind,descriptor_json,descriptor_hash,creation_identity_hash,tenant_id,principal_id,cancel_propagation,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)`,
        [baseSid, baseSid, "agent", "{}", h64, h64, "t", "u", "linked", now, now],
      );
      let rejected = false;
      try {
        switch (mutation) {
          case "insert_short_descriptor_hash":
            await db.execute(
              `INSERT INTO ${s} (session_id,root_session_id,session_kind,descriptor_json,descriptor_hash,creation_identity_hash,tenant_id,principal_id,cancel_propagation,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)`,
              ["s_bad1", "s_bad1", "agent", "{}", "short", h64, "t", "u", "linked", now, now],
            );
            break;
          case "insert_running_without_owner":
            await db.execute(
              `INSERT INTO ${s} (session_id,root_session_id,session_kind,descriptor_json,descriptor_hash,creation_identity_hash,tenant_id,principal_id,cancel_propagation,execution_state,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)`,
              ["s_bad2", "s_bad2", "agent", "{}", h64, h64, "t", "u", "linked", "running", now, now],
            );
            break;
          case "insert_idle_with_owner":
            await db.execute(
              `INSERT INTO ${s} (session_id,root_session_id,session_kind,descriptor_json,descriptor_hash,creation_identity_hash,tenant_id,principal_id,cancel_propagation,execution_state,owner_node_id,owner_boot_id,owner_lease_until_ms,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)`,
              [
                "s_bad3",
                "s_bad3",
                "agent",
                "{}",
                h64,
                h64,
                "t",
                "u",
                "linked",
                "idle",
                "n1",
                "b1",
                now + 1000,
                now,
                now,
              ],
            );
            break;
          case "insert_partial_owner_triad":
            await db.execute(
              `INSERT INTO ${s} (session_id,root_session_id,session_kind,descriptor_json,descriptor_hash,creation_identity_hash,tenant_id,principal_id,cancel_propagation,execution_state,owner_node_id,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)`,
              ["s_bad4", "s_bad4", "agent", "{}", h64, h64, "t", "u", "linked", "running", "n1", now, now],
            );
            break;
          case "insert_bad_session_kind":
            await db.execute(
              `INSERT INTO ${s} (session_id,root_session_id,session_kind,descriptor_json,descriptor_hash,creation_identity_hash,tenant_id,principal_id,cancel_propagation,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)`,
              ["s_bad5", "s_bad5", "invalid_kind", "{}", h64, h64, "t", "u", "linked", now, now],
            );
            break;
          case "insert_next_seq_zero":
            await db.execute(
              `INSERT INTO ${s} (session_id,root_session_id,session_kind,descriptor_json,descriptor_hash,creation_identity_hash,tenant_id,principal_id,cancel_propagation,next_seq,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)`,
              ["s_bad6", "s_bad6", "agent", "{}", h64, h64, "t", "u", "linked", 0, now, now],
            );
            break;
          case "insert_pending_with_delivered_send_index":
            await db.execute(
              `INSERT INTO ${q} (session_id,item_id,status,content_json,meta_json,request_hash,created_at,delivered_send_index) VALUES (?,?,?,?,?,?,?,?)`,
              [baseSid, "q1", "pending", "{}", "{}", h64, now, 1],
            );
            break;
          case "insert_void_without_terminal_status":
            await db.execute(
              `INSERT INTO ${q} (session_id,item_id,status,content_json,meta_json,request_hash,created_at) VALUES (?,?,?,?,?,?,?)`,
              [baseSid, "q2", "void", "{}", "{}", h64, now],
            );
            break;
          case "insert_delivered_without_delivered_send_index":
            await db.execute(
              `INSERT INTO ${q} (session_id,item_id,status,content_json,meta_json,request_hash,created_at) VALUES (?,?,?,?,?,?,?)`,
              [baseSid, "q3", "delivered", "{}", "{}", h64, now],
            );
            break;
          case "insert_delivered_terminal_missing_completed_at":
            await db.execute(
              `INSERT INTO ${q} (session_id,item_id,status,content_json,meta_json,request_hash,created_at,delivered_send_index,terminal_status,result_send_index) VALUES (?,?,?,?,?,?,?,?,?,?)`,
              [baseSid, "q4", "delivered", "{}", "{}", h64, now, 1, "completed", 1],
            );
            break;
          case "insert_waiting_continuation_with_terminal_status":
            await db.execute(
              `INSERT INTO ${q} (session_id,item_id,status,content_json,meta_json,request_hash,created_at,delivered_send_index,terminal_status) VALUES (?,?,?,?,?,?,?,?,?)`,
              [baseSid, "q5", "waiting_continuation", "{}", "{}", h64, now, 1, "completed"],
            );
            break;
          case "insert_half_continuation_pair":
            await db.execute(
              `INSERT INTO ${q} (session_id,item_id,status,content_json,meta_json,request_hash,created_at,continuation_of) VALUES (?,?,?,?,?,?,?,?)`,
              [baseSid, "q6", "pending", "{}", "{}", h64, now, "orig_item"],
            );
            break;
          default:
            throw new RuntimeRequestError("invalid_options", `unknown mutation '${mutation}'`);
        }
      } catch (err) {
        if (err instanceof RuntimeRequestError) throw err;
        rejected = true;
      }
      return { rejected };
    } finally {
      await store.close();
    }
  }

  private async opRunInboxCase(params: Record<string, unknown>): Promise<Record<string, unknown>> {
    const dsn = String(params.dsn);
    const prefix = String(params.table_prefix);
    const scenario = String(params.scenario);
    assertTestDsn(dsn);
    const store = await openStore(dsn, { tablePrefix: prefix, schema: "auto_create" });
    try {
      const port = new RuntimeInputStore(store);
      const actor = createTrustedActor("t1", "u1", null);
      const desc = makeDescriptor();
      const target = await port.createSession(desc, { actor });

      if (scenario === "accept_wake_true") {
        const rcpt = await port.accept(target, "hello", { messageId: "m1", actor, wake: true });
        const s = await store.getSession(target.session_id);
        assert(rcpt.newly_accepted === true);
        assert(s && s.execution_state === "queued");
        assert(
          asInt(s.inbox_version) === 1 && asInt(s.wake_inbox_seq) === 1 && asInt(s.wake_pending_count) === 1,
        );
        assert(asInt(s.pending_count) === 1 && asInt(s.pending_bytes) > 0);
        return { passed: true, details: { execution_state: s.execution_state } };
      }

      if (scenario === "accept_wake_false") {
        const rcpt = await port.accept(target, "passive", { messageId: "m1", actor, wake: false });
        const s = await store.getSession(target.session_id);
        assert(rcpt.newly_accepted === true);
        assert(s && s.execution_state === "idle");
        assert(
          asInt(s.inbox_version) === 1 && asInt(s.wake_inbox_seq) === 0 && asInt(s.wake_pending_count) === 0,
        );
        assert(asInt(s.pending_count) === 1 && asInt(s.pending_bytes) > 0);
        return { passed: true, details: { execution_state: s.execution_state } };
      }

      if (scenario === "accept_idempotent_duplicate") {
        const r1 = await port.accept(target, { k: "v" }, { messageId: "m_dup", actor });
        const r2 = await port.accept(target, { k: "v" }, { messageId: "m_dup", actor });
        const s = await store.getSession(target.session_id);
        assert(r1.newly_accepted === true && r2.newly_accepted === false);
        assert(s && asInt(s.pending_count) === 1);
        return { passed: true, details: { r1: r1.newly_accepted, r2: r2.newly_accepted } };
      }

      if (scenario === "accept_request_conflict") {
        await port.accept(target, "v1", { messageId: "m_conf", actor });
        let gotCode: string | null = null;
        try {
          await port.accept(target, "v2", { messageId: "m_conf", actor });
        } catch (err) {
          if (err instanceof RuntimeRequestError) gotCode = err.code;
        }
        assert(gotCode === "request_conflict", `got ${gotCode}`);
        return { passed: true, details: { error_code: gotCode } };
      }

      if (scenario === "accept_reserved_prefix_rejected") {
        const codes: string[] = [];
        for (const badId of ["res_1", "wfc_1", "sys_1"]) {
          try {
            await port.accept(target, "x", { messageId: badId, actor, public: true });
          } catch (err) {
            if (err instanceof RuntimeRequestError) codes.push(err.code);
          }
        }
        assert(codes.length === 3 && codes.every((c) => c === "invalid_options"), JSON.stringify(codes));
        return { passed: true, details: { codes } };
      }

      if (scenario === "priority_urgent_before_normal") {
        await port.accept(target, "first_normal", { messageId: "m_norm", actor, priority: "normal" });
        await port.accept(target, "second_urgent", { messageId: "m_urg", actor, priority: "urgent" });
        const batch = await port.claim(target, { nodeId: "n1", bootId: "b1", ttlS: 30 });
        assert(batch !== null);
        const ids = batch.inputRefs.map((r) => r.message_id);
        assert(ids[0] === "m_urg" && ids[1] === "m_norm", JSON.stringify(ids));
        return { passed: true, details: { order: ids } };
      }

      if (scenario === "waiting_continuation_roundtrip") {
        const rootDesc = makeDescriptor({ max_agent_depth: 2, agent_depth: 0 });
        const childDesc = makeDescriptor({ max_agent_depth: 2, agent_depth: 1 });
        const gcDesc = makeDescriptor({ max_agent_depth: 2, agent_depth: 2 });
        const deepRoot = await port.createSession(rootDesc, { actor });
        const callRef1 = {
          store_id: store.storeId,
          session_id: deepRoot.session_id,
          id: 1,
          seq: 1,
          role: "assistant",
          tool_call_id: "tc_c1",
          send_index: 1,
          round_index: 0,
        };
        const parentActor = createTrustedActor("t1", "u1", deepRoot.session_id, {
          call_ref: callRef1,
          tool_call_id: "tc_c1",
        });
        const { target: childTarget, startRef: childStart } = await port.createChild(childDesc, {
          parent: deepRoot,
          actor: parentActor,
          callRef: callRef1,
          toolCallId: "tc_c1",
          body: "child task",
        });
        const cbatch = await port.claim(childTarget, { nodeId: "n1", bootId: "b1", ttlS: 30 });
        assert(cbatch !== null);
        const callRef2 = {
          store_id: store.storeId,
          session_id: childTarget.session_id,
          id: 2,
          seq: 1,
          role: "assistant",
          tool_call_id: "tc_gc1",
          send_index: 1,
          round_index: 0,
        };
        const childActor = createTrustedActor("t1", "u1", childTarget.session_id, {
          call_ref: callRef2,
          tool_call_id: "tc_gc1",
        });
        const { target: gcTarget } = await port.createChild(gcDesc, {
          parent: childTarget,
          actor: childActor,
          callRef: callRef2,
          toolCallId: "tc_gc1",
          body: "grandchild task",
        });
        const f1 = await port.final(cbatch, { status: "completed", finalText: "", turnPassed: true });
        assert(f1.awaitingContinuation === true);
        const row = await store.db.fetchone(
          `SELECT status,terminal_status,delivered_send_index FROM ${store.t.follow_up_queue} WHERE session_id=? AND item_id=?`,
          [childTarget.session_id, childStart.message_id],
        );
        const cs = await store.getSession(childTarget.session_id);
        assert(row && row.status === "waiting_continuation" && row.terminal_status === null);
        assert(asInt(row.delivered_send_index) === 1);
        assert(cs && cs.execution_state === "idle");

        const gcbatch = await port.claim(gcTarget, { nodeId: "n1", bootId: "b1", ttlS: 30 });
        assert(gcbatch !== null);
        await port.final(gcbatch, { status: "completed", finalText: "gc done", deliverToParent: true });
        const cbatch2 = await port.claim(childTarget, { nodeId: "n1", bootId: "b1", ttlS: 30 });
        assert(cbatch2 !== null);
        await port.final(cbatch2, {
          status: "completed",
          finalText: "child finished",
          deliverToParent: true,
        });
        const row2 = await store.db.fetchone(
          `SELECT status,terminal_status,completed_at FROM ${store.t.follow_up_queue} WHERE session_id=? AND item_id=?`,
          [childTarget.session_id, childStart.message_id],
        );
        assert(
          row2 &&
            row2.status === "delivered" &&
            row2.terminal_status === "completed" &&
            row2.completed_at != null,
        );
        return { passed: true, details: { final_status: row2.terminal_status } };
      }

      if (scenario === "cancel_voids_pending") {
        await port.accept(target, "queued1", { messageId: "m_c1", actor });
        const rcpt = await port.cancel(target, { actor, scope: "self", reason: "user_stop" });
        const row = await store.db.fetchone(
          `SELECT status,terminal_status,delivered_send_index FROM ${store.t.follow_up_queue} WHERE session_id=? AND item_id=?`,
          [target.session_id, "m_c1"],
        );
        const s = await store.getSession(target.session_id);
        assert(
          row &&
            row.status === "void" &&
            row.terminal_status === "cancelled" &&
            row.delivered_send_index === null,
        );
        assert(s && asInt(s.pending_count) === 0 && s.execution_state === "idle");
        return { passed: true, details: { cancel_state: rcpt.state } };
      }

      if (scenario === "child_to_parent_result_delivery") {
        const callRef = {
          store_id: store.storeId,
          session_id: target.session_id,
          id: 1,
          seq: 1,
          role: "assistant",
          tool_call_id: "tc_1",
          send_index: 1,
          round_index: 0,
        };
        const parentActor = createTrustedActor("t1", "u1", target.session_id, {
          call_ref: callRef,
          tool_call_id: "tc_1",
        });
        const { target: childTarget, startRef } = await port.createChild(desc, {
          parent: target,
          actor: parentActor,
          callRef,
          toolCallId: "tc_1",
          body: "child task",
        });
        const cbatch = await port.claim(childTarget, { nodeId: "n1", bootId: "b1", ttlS: 30 });
        assert(cbatch !== null);
        await port.final(cbatch, { status: "completed", finalText: "child answer", deliverToParent: true });
        const expectedResId = resultMessageId(childTarget, startRef, cbatch.sendIndex, "agent_result");
        const prow = await store.db.fetchone(
          `SELECT item_id,kind,status FROM ${store.t.follow_up_queue} WHERE session_id=? AND item_id=?`,
          [target.session_id, expectedResId],
        );
        assert(prow && prow.kind === "agent_result" && prow.status === "pending");
        return { passed: true, details: { result_item_id: prow.item_id } };
      }

      if (scenario === "close_busy_and_idle") {
        await port.accept(target, "wake_item", { messageId: "m_w1", actor, wake: true });
        let busyRaised = false;
        try {
          await port.close(target, { actor });
        } catch (err) {
          if (err instanceof SessionBusy) busyRaised = true;
        }
        assert(busyRaised === true);
        const b = await port.claim(target, { nodeId: "n1", bootId: "b1", ttlS: 30 });
        assert(b !== null);
        await port.final(b, { status: "completed", finalText: "ok" });
        await port.accept(target, "passive_item", { messageId: "m_p0", actor, wake: false });
        await port.close(target, { actor });
        const s = await store.getSession(target.session_id);
        const qrow = await store.db.fetchone(
          `SELECT status,terminal_status,error_code FROM ${store.t.follow_up_queue} WHERE session_id=? AND item_id=?`,
          [target.session_id, "m_p0"],
        );
        assert(s && s.lifecycle === "closed" && asInt(s.pending_count) === 0);
        assert(
          qrow &&
            qrow.status === "void" &&
            qrow.terminal_status === "cancelled" &&
            qrow.error_code === "session_closed",
        );
        return { passed: true, details: { lifecycle: s.lifecycle, error_code: qrow.error_code } };
      }

      if (scenario === "rewake_quota_reopen_and_exhaust") {
        const callRef = {
          store_id: store.storeId,
          session_id: target.session_id,
          id: 1,
          seq: 1,
          role: "assistant",
          tool_call_id: "tc_rw1",
          send_index: 1,
          round_index: 0,
        };
        const parentActor = createTrustedActor("t1", "u1", target.session_id, {
          call_ref: callRef,
          tool_call_id: "tc_rw1",
        });
        const acDesc = validateRuntimeDescriptor({
          ...desc,
          config: { ...desc.config, child_spec: { auto_close: true } },
        });
        const { target: childTarget, startRef } = await port.createChild(acDesc, {
          parent: target,
          actor: parentActor,
          callRef,
          toolCallId: "tc_rw1",
          body: "child task",
        });
        const cb1 = await port.claim(childTarget, { nodeId: "n1", bootId: "b1", ttlS: 30 });
        assert(cb1 !== null);
        const srow = await store.db.fetchone(
          `SELECT result_route_json, next_seq FROM ${store.t.sessions} WHERE session_id=?`,
          [childTarget.session_id],
        );
        const route = JSON.parse(String(srow!.result_route_json)) as Record<string, unknown>;
        route.last_outbound_msg_seq = Math.max(asInt(srow!.next_seq) - 1, 1);
        route.last_outbound_msg_id = "msg_c2p_1";
        await store.db.execute(`UPDATE ${store.t.sessions} SET result_route_json=? WHERE session_id=?`, [
          canonicalJson(route),
          childTarget.session_id,
        ]);
        const fb1 = await port.final(cb1, {
          status: "completed",
          finalText: "turn1 done",
          deliverToParent: true,
        });
        assert(fb1.autoClosed === true && fb1.unclosedMessageAgent === true && fb1.rewakeRemaining === 1);
        const s1 = await store.db.fetchone(
          `SELECT lifecycle, result_route_json FROM ${store.t.sessions} WHERE session_id=?`,
          [childTarget.session_id],
        );
        const r1 = JSON.parse(String(s1!.result_route_json)) as Record<string, unknown>;
        assert(s1!.lifecycle === "closed" && r1.rewake_quota === 1 && !("last_outbound_msg_seq" in r1));
        const resId1 = resultMessageId(childTarget, startRef, cb1.sendIndex, "agent_result");
        const prow1 = await store.db.fetchone(
          `SELECT content_json FROM ${store.t.follow_up_queue} WHERE session_id=? AND item_id=?`,
          [target.session_id, resId1],
        );
        const p1Body = JSON.parse(String(prow1!.content_json)) as Record<string, unknown>;
        assert(
          p1Body.unclosed_message_agent === true && p1Body.rewake_remaining === 1 && Boolean(p1Body.notice),
        );
        let wakeFalseErr: string | null = null;
        try {
          await port.accept(childTarget, "silent", {
            messageId: "msg_p2c_nowake",
            actor: parentActor,
            wake: false,
          });
        } catch (err) {
          if (err instanceof RuntimeRequestError) wakeFalseErr = err.code;
        }
        assert(wakeFalseErr === "session_closed");
        const rcpt2 = await port.accept(childTarget, "Option A", {
          messageId: "msg_p2c_reopen",
          actor: parentActor,
          wake: true,
        });
        assert(rcpt2.newly_accepted === true);
        const s2 = await store.db.fetchone(
          `SELECT lifecycle, execution_state, result_route_json FROM ${store.t.sessions} WHERE session_id=?`,
          [childTarget.session_id],
        );
        assert(s2!.lifecycle === "open" && s2!.execution_state === "queued");
        assert(!("rewake_quota" in (JSON.parse(String(s2!.result_route_json)) as Record<string, unknown>)));
        const cb2 = await port.claim(childTarget, { nodeId: "n1", bootId: "b1", ttlS: 30 });
        assert(cb2 !== null);
        const fb2 = await port.final(cb2, {
          status: "completed",
          finalText: "turn2 done",
          deliverToParent: true,
        });
        assert(fb2.autoClosed === true && fb2.unclosedMessageAgent === false);
        let closedErr: string | null = null;
        try {
          await port.accept(childTarget, "Another", {
            messageId: "msg_p2c_after",
            actor: parentActor,
            wake: true,
          });
        } catch (err) {
          if (err instanceof RuntimeRequestError) closedErr = err.code;
        }
        assert(closedErr === "session_closed");
        const rcptRetry = await port.accept(childTarget, "Option A", {
          messageId: "msg_p2c_reopen",
          actor: parentActor,
          wake: true,
        });
        assert(rcptRetry.newly_accepted === false);
        return { passed: true, details: { reopened: true, retry_newly_accepted: rcptRetry.newly_accepted } };
      }

      if (scenario === "rewake_quota_cleared_by_close_and_cancel") {
        const acDesc = validateRuntimeDescriptor({
          ...desc,
          config: { ...desc.config, child_spec: { auto_close: true } },
        });
        const callRef1 = {
          store_id: store.storeId,
          session_id: target.session_id,
          id: 1,
          seq: 1,
          role: "assistant",
          tool_call_id: "tc_cl1",
          send_index: 1,
          round_index: 0,
        };
        const parentActor1 = createTrustedActor("t1", "u1", target.session_id, {
          call_ref: callRef1,
          tool_call_id: "tc_cl1",
        });
        const { target: c1 } = await port.createChild(acDesc, {
          parent: target,
          actor: parentActor1,
          callRef: callRef1,
          toolCallId: "tc_cl1",
          body: "task1",
        });
        const b1 = await port.claim(c1, { nodeId: "n1", bootId: "b1", ttlS: 30 });
        assert(b1 !== null);
        const r1 = JSON.parse(
          String(
            (await store.db.fetchone(`SELECT result_route_json FROM ${store.t.sessions} WHERE session_id=?`, [
              c1.session_id,
            ]))!.result_route_json,
          ),
        ) as Record<string, unknown>;
        r1.last_outbound_msg_seq = 1;
        await store.db.execute(`UPDATE ${store.t.sessions} SET result_route_json=? WHERE session_id=?`, [
          canonicalJson(r1),
          c1.session_id,
        ]);
        await port.final(b1, { status: "completed", finalText: "d1", deliverToParent: true });
        await port.close(c1, { actor });
        let err1: string | null = null;
        try {
          await port.accept(c1, "hi", { messageId: "msg_after_close", actor: parentActor1, wake: true });
        } catch (err) {
          if (err instanceof RuntimeRequestError) err1 = err.code;
        }
        assert(err1 === "session_closed");

        const callRef2 = {
          store_id: store.storeId,
          session_id: target.session_id,
          id: 2,
          seq: 2,
          role: "assistant",
          tool_call_id: "tc_cl2",
          send_index: 1,
          round_index: 0,
        };
        const parentActor2 = createTrustedActor("t1", "u1", target.session_id, {
          call_ref: callRef2,
          tool_call_id: "tc_cl2",
        });
        const { target: c2 } = await port.createChild(acDesc, {
          parent: target,
          actor: parentActor2,
          callRef: callRef2,
          toolCallId: "tc_cl2",
          body: "task2",
        });
        const b2 = await port.claim(c2, { nodeId: "n1", bootId: "b1", ttlS: 30 });
        assert(b2 !== null);
        const r2 = JSON.parse(
          String(
            (await store.db.fetchone(`SELECT result_route_json FROM ${store.t.sessions} WHERE session_id=?`, [
              c2.session_id,
            ]))!.result_route_json,
          ),
        ) as Record<string, unknown>;
        r2.last_outbound_msg_seq = 1;
        await store.db.execute(`UPDATE ${store.t.sessions} SET result_route_json=? WHERE session_id=?`, [
          canonicalJson(r2),
          c2.session_id,
        ]);
        await port.final(b2, { status: "completed", finalText: "d2", deliverToParent: true });
        await port.cancel(target, { scope: "subtree", actor, cancelBy: "user", reason: "stop" });
        let err2: string | null = null;
        try {
          await port.accept(c2, "hi2", { messageId: "msg_after_cancel", actor: parentActor2, wake: true });
        } catch (err) {
          if (err instanceof RuntimeRequestError) err2 = err.code;
        }
        assert(err2 === "session_closed");
        return { passed: true, details: { after_close: err1, after_cancel: err2 } };
      }

      if (scenario === "parent_msg_direction_and_non_completed_cleanup") {
        const callRef = {
          store_id: store.storeId,
          session_id: target.session_id,
          id: 1,
          seq: 1,
          role: "assistant",
          tool_call_id: "tc_dir",
          send_index: 1,
          round_index: 0,
        };
        const parentActor = createTrustedActor("t1", "u1", target.session_id, {
          call_ref: callRef,
          tool_call_id: "tc_dir",
        });
        const acDesc = validateRuntimeDescriptor({
          ...desc,
          config: { ...desc.config, child_spec: { auto_close: true } },
        });
        const { target: childTarget } = await port.createChild(acDesc, {
          parent: target,
          actor: parentActor,
          callRef,
          toolCallId: "tc_dir",
          body: "task",
        });
        const cb1 = await port.claim(childTarget, { nodeId: "n1", bootId: "b1", ttlS: 30 });
        assert(cb1 !== null);
        const r = JSON.parse(
          String(
            (await store.db.fetchone(`SELECT result_route_json FROM ${store.t.sessions} WHERE session_id=?`, [
              childTarget.session_id,
            ]))!.result_route_json,
          ),
        ) as Record<string, unknown>;
        r.last_outbound_msg_seq = 1;
        await store.db.execute(`UPDATE ${store.t.sessions} SET result_route_json=? WHERE session_id=?`, [
          canonicalJson(r),
          childTarget.session_id,
        ]);
        const fbFail = await port.final(cb1, {
          status: "failed",
          errorDetail: "boom",
          errorCode: "err",
          deliverToParent: true,
        });
        assert(fbFail.autoClosed === false);
        const rAfterFail = JSON.parse(
          String(
            (await store.db.fetchone(`SELECT result_route_json FROM ${store.t.sessions} WHERE session_id=?`, [
              childTarget.session_id,
            ]))!.result_route_json,
          ),
        ) as Record<string, unknown>;
        assert(!("last_outbound_msg_seq" in rAfterFail));
        await port.accept(childTarget, "grandchild note", {
          messageId: "msg_gc_note",
          actor,
          kind: "system_notice",
          wake: true,
        });
        const cb2 = await port.claim(childTarget, { nodeId: "n1", bootId: "b1", ttlS: 30 });
        assert(cb2 !== null);
        const r2 = JSON.parse(
          String(
            (await store.db.fetchone(`SELECT result_route_json FROM ${store.t.sessions} WHERE session_id=?`, [
              childTarget.session_id,
            ]))!.result_route_json,
          ),
        ) as Record<string, unknown>;
        r2.last_outbound_msg_seq = 1;
        await store.db.execute(`UPDATE ${store.t.sessions} SET result_route_json=? WHERE session_id=?`, [
          canonicalJson(r2),
          childTarget.session_id,
        ]);
        const fb2 = await port.final(cb2, { status: "completed", finalText: "ok", deliverToParent: true });
        assert(fb2.unclosedMessageAgent === true && fb2.rewakeRemaining === 1);
        return { passed: true, details: { unclosed_after_sys_notice: fb2.unclosedMessageAgent } };
      }

      if (scenario === "queued_parent_reply_closes_unclosed_message") {
        const callRef = {
          store_id: store.storeId,
          session_id: target.session_id,
          id: 1,
          seq: 1,
          role: "assistant",
          tool_call_id: "tc_qr",
          send_index: 1,
          round_index: 0,
        };
        const parentActor = createTrustedActor("t1", "u1", target.session_id, {
          call_ref: callRef,
          tool_call_id: "tc_qr",
        });
        const acDesc = validateRuntimeDescriptor({
          ...desc,
          config: { ...desc.config, child_spec: { auto_close: true } },
        });
        const { target: childTarget } = await port.createChild(acDesc, {
          parent: target,
          actor: parentActor,
          callRef,
          toolCallId: "tc_qr",
          body: "task",
        });
        const cb1 = await port.claim(childTarget, { nodeId: "n1", bootId: "b1", ttlS: 30 });
        assert(cb1 !== null);
        const r = JSON.parse(
          String(
            (await store.db.fetchone(`SELECT result_route_json FROM ${store.t.sessions} WHERE session_id=?`, [
              childTarget.session_id,
            ]))!.result_route_json,
          ),
        ) as Record<string, unknown>;
        r.last_outbound_msg_seq = 1;
        await store.db.execute(`UPDATE ${store.t.sessions} SET result_route_json=? WHERE session_id=?`, [
          canonicalJson(r),
          childTarget.session_id,
        ]);
        await port.accept(childTarget, "parent reply in queue", {
          messageId: "ma_p2c_queued",
          actor: parentActor,
          kind: "user",
          wake: true,
        });
        const fb1 = await port.final(cb1, { status: "completed", finalText: "done1", deliverToParent: true });
        assert(fb1.unclosedMessageAgent === false && fb1.executionState === "queued");
        return { passed: true, details: { unclosed: fb1.unclosedMessageAgent, state: fb1.executionState } };
      }

      if (scenario === "auto_close_deferred_on_nonwake_pending") {
        const callRef = {
          store_id: store.storeId,
          session_id: target.session_id,
          id: 1,
          seq: 1,
          role: "assistant",
          tool_call_id: "tc_nw",
          send_index: 1,
          round_index: 0,
        };
        const parentActor = createTrustedActor("t1", "u1", target.session_id, {
          call_ref: callRef,
          tool_call_id: "tc_nw",
        });
        const acDesc = validateRuntimeDescriptor({
          ...desc,
          config: { ...desc.config, child_spec: { auto_close: true } },
        });
        const { target: childTarget } = await port.createChild(acDesc, {
          parent: target,
          actor: parentActor,
          callRef,
          toolCallId: "tc_nw",
          body: "task",
        });
        const cb1 = await port.claim(childTarget, { nodeId: "n1", bootId: "b1", ttlS: 30 });
        assert(cb1 !== null);
        await port.accept(childTarget, "coalesced event", {
          messageId: "m_nw_pending",
          actor: parentActor,
          wake: false,
        });
        const fb1 = await port.final(cb1, { status: "completed", finalText: "done", deliverToParent: true });
        const sAfter = await store.db.fetchone(
          `SELECT lifecycle,execution_state,pending_count,wake_pending_count FROM ${store.t.sessions} WHERE session_id=?`,
          [childTarget.session_id],
        );
        const qAfter = await store.db.fetchone(
          `SELECT status FROM ${store.t.follow_up_queue} WHERE session_id=? AND item_id=?`,
          [childTarget.session_id, "m_nw_pending"],
        );
        assert(fb1.autoClosed === false);
        assert(sAfter && sAfter.lifecycle === "open" && sAfter.execution_state === "idle");
        assert(asInt(sAfter.pending_count) === 1 && asInt(sAfter.wake_pending_count) === 0);
        assert(qAfter && qAfter.status === "pending");
        return {
          passed: true,
          details: { lifecycle: sAfter.lifecycle, pending_count: asInt(sAfter.pending_count) },
        };
      }

      throw new RuntimeRequestError("invalid_options", `unknown inbox scenario '${scenario}'`);
    } finally {
      await store.close();
    }
  }

  private async opRunLeaseCase(params: Record<string, unknown>): Promise<Record<string, unknown>> {
    const dsn = String(params.dsn);
    const prefix = String(params.table_prefix);
    const scenario = String(params.scenario);
    assertTestDsn(dsn);
    const store = await openStore(dsn, { tablePrefix: prefix, schema: "auto_create" });
    try {
      const port = new RuntimeInputStore(store);
      const actor = createTrustedActor("t1", "u1", null);
      const target = await port.createSession(makeDescriptor(), { actor });
      await port.accept(target, "work", { messageId: "m_lease", actor });

      if (scenario === "cold_claim") {
        const b = await port.claim(target, { nodeId: "nodeA", bootId: "bootA", ttlS: 30 });
        assert(b !== null && b.ownerEpoch === 1 && b.isReclaimed === false);
        const s = await store.getSession(target.session_id);
        assert(s && s.execution_state === "running" && asInt(s.owner_epoch) === 1);
        assert(s.owner_node_id === "nodeA" && s.owner_boot_id === "bootA" && s.owner_lease_until_ms != null);
        return { passed: true, details: { owner_epoch: b.ownerEpoch } };
      }

      if (scenario === "concurrent_claim_blocked") {
        const b1 = await port.claim(target, { nodeId: "nodeA", bootId: "bootA", ttlS: 30 });
        const b2 = await port.claim(target, { nodeId: "nodeB", bootId: "bootB", ttlS: 30 });
        assert(b1 !== null && b1.ownerEpoch === 1 && b2 === null);
        return { passed: true, details: { b2: null } };
      }

      if (scenario === "batch_renew_preserves_epoch") {
        const b1 = await port.claim(target, { nodeId: "nodeA", bootId: "bootA", ttlS: 5 });
        assert(b1 !== null);
        const before = await store.getSession(target.session_id);
        const renewed = await port.batchRenew({ nodeId: "nodeA", bootId: "bootA", ttlS: 60 });
        const after = await store.getSession(target.session_id);
        assert(renewed.length === 1 && after && before);
        assert(asInt(after.owner_epoch) === 1);
        assert(asInt(after.owner_lease_until_ms) > asInt(before.owner_lease_until_ms));
        return { passed: true, details: { epoch: asInt(after.owner_epoch) } };
      }

      if (scenario === "expired_lease_takeover") {
        const b1 = await port.claim(target, { nodeId: "nodeA", bootId: "bootA", ttlS: 0.15 });
        assert(b1 !== null && b1.ownerEpoch === 1);
        await sleep(280);
        const expired = await port.discoverExpiredLeases({ limit: 32 });
        assert(expired.some((r) => String(r.session_id) === target.session_id));
        const b2 = await port.reclaimRunning(target, {
          expectedEpoch: 1,
          nodeId: "nodeB",
          bootId: "bootB",
          ttlS: 30,
        });
        assert(b2 !== null && b2.ownerEpoch === 2 && b2.isReclaimed === true && b2.ownerNodeId === "nodeB");
        return { passed: true, details: { epoch: b2.ownerEpoch, is_reclaimed: b2.isReclaimed } };
      }

      if (scenario === "stale_worker_fenced_on_final") {
        const b1 = await port.claim(target, { nodeId: "nodeA", bootId: "bootA", ttlS: 0.15 });
        assert(b1 !== null && b1.ownerEpoch === 1);
        await sleep(280);
        const b2 = await port.reclaimRunning(target, {
          expectedEpoch: 1,
          nodeId: "nodeB",
          bootId: "bootB",
          ttlS: 30,
        });
        assert(b2 !== null && b2.ownerEpoch === 2);
        let fenced = false;
        try {
          await port.final(b1, { status: "completed", finalText: "stale_write" });
        } catch (err) {
          if (err instanceof SessionLeaseLost) fenced = true;
        }
        assert(fenced === true);
        const s = await store.getSession(target.session_id);
        assert(
          s && s.execution_state === "running" && asInt(s.owner_epoch) === 2 && s.owner_node_id === "nodeB",
        );
        return { passed: true, details: { fenced: true } };
      }

      if (scenario === "graceful_release_takeover") {
        const b1 = await port.claim(target, { nodeId: "nodeA", bootId: "bootA", ttlS: 60 });
        assert(b1 !== null && b1.ownerEpoch === 1);
        const released = await port.gracefulRelease({ nodeId: "nodeA", bootId: "bootA" });
        assert(released === 1);
        const b2 = await port.reclaimRunning(target, {
          expectedEpoch: 1,
          nodeId: "nodeB",
          bootId: "bootB",
          ttlS: 30,
        });
        assert(b2 !== null && b2.ownerEpoch === 2 && b2.isReclaimed === true);
        return { passed: true, details: { released, new_epoch: b2.ownerEpoch } };
      }

      throw new RuntimeRequestError("invalid_options", `unknown lease scenario '${scenario}'`);
    } finally {
      await store.close();
    }
  }

  private async opRunProjectionCase(params: Record<string, unknown>): Promise<Record<string, unknown>> {
    const dsn = String(params.dsn);
    const prefix = String(params.table_prefix);
    const dialect = String(params.dialect);
    const scenario = String(params.scenario);
    assertTestDsn(dsn);

    const rawDb = await connectDatabase(dsn);
    const counted = new SqlCountingDatabase(rawDb);
    const { storeId } = await ensureTaskSchema(counted, prefix, { create: true });
    const store = new SessionStore(counted, { storeId, tablePrefix: prefix });
    const port = new RuntimeInputStore(store);
    const actor = createTrustedActor("t1", "u1", null);
    const fixedLlm: LLMService = {
      async complete(_req: LLMRequest): Promise<LLMResponse> {
        return new LLMResponse({ rawText: "projected reply", finishReason: "stop" });
      },
      async *stream(_req: LLMRequest): AsyncIterable<LLMStreamChunk> {
        yield {
          deltaText: "projected reply",
          think: "",
          toolCalls: [],
          tokenUsage: null,
          finishReason: "stop",
          isFinal: true,
        };
      },
      async close(): Promise<void> {},
    };

    try {
      const target = await port.createSession(makeDescriptor(), { actor });
      const pipeline = new AgentPipeline({ llm: fixedLlm });

      if (scenario === "multi_turn_projection_zero_kv") {
        for (const i of [1, 2]) {
          const { batch } = await port.acceptAndClaim(target, `turn ${i}`, {
            messageId: `m_p_${i}`,
            actor,
            nodeId: "n_proj",
            bootId: "b_proj",
            ttlS: 30,
          });
          assert(batch !== null);
          const res = await pipeline.runTurn(batch, port);
          assert(res.status === "completed");
        }
        const prows = await store.db.fetchall(
          `SELECT send_index,kind FROM ${store.t.project_messages} WHERE session_id=? ORDER BY send_index,kind`,
          [target.session_id],
        );
        const pairs = new Set(prows.map((r) => `${asInt(r.send_index)}:${String(r.kind)}`));
        assert(
          pairs.has("1:user") && pairs.has("1:project") && pairs.has("2:user") && pairs.has("2:project"),
          JSON.stringify([...pairs]),
        );
        const srow = await store.getSession(target.session_id);
        assert(srow && srow.fold_stats_json != null);
        const fstats = JSON.parse(String(srow.fold_stats_json)) as Record<string, unknown>;
        assert(fstats.v === 3 && Number(fstats.sends) >= 2, JSON.stringify(fstats));
        const kvCnt = await store.db.fetchone(
          `SELECT COUNT(*) AS c FROM ${store.t.session_runtime_state} WHERE state_key LIKE '__pl_projection_fold%'`,
        );
        assert(asInt(kvCnt?.c) === 0);
        return { passed: true, details: { project_rows: prows.length, fold_v: fstats.v, kv_rows: 0 } };
      }

      if (scenario === "repair_compact_fold") {
        for (const i of [1, 2, 3]) {
          const { batch } = await port.acceptAndClaim(target, `turn ${i}`, {
            messageId: `m_c_${i}`,
            actor,
            nodeId: "n_proj",
            bootId: "b_proj",
            ttlS: 30,
          });
          assert(batch !== null);
          const res = await pipeline.runTurn(batch, port);
          assert(res.status === "completed");
        }
        const rep = await port.repair(target, { mode: "compact", actor });
        assert(rep.mode === "compact" && rep.repairedProjections >= 1);
        const crows = await store.db.fetchall(
          `SELECT kind,compact_from_send,compact_to_send FROM ${store.t.project_messages} WHERE session_id=? AND kind='compact'`,
          [target.session_id],
        );
        assert(crows.length >= 1 && crows[crows.length - 1]!.compact_to_send != null);
        return {
          passed: true,
          details: {
            compact_rows: crows.length,
            compact_to_send: asInt(crows[crows.length - 1]!.compact_to_send),
          },
        };
      }

      if (scenario === "single_turn_sql_budget_fused" || scenario === "single_turn_sql_budget_standard") {
        counted.reset();
        if (scenario === "single_turn_sql_budget_fused") {
          const { batch } = await port.acceptAndClaim(target, "budget check", {
            messageId: "m_bud_1",
            actor,
            nodeId: "n_proj",
            bootId: "b_proj",
            ttlS: 30,
          });
          assert(batch !== null);
          const res = await pipeline.runTurn(batch, port);
          assert(res.status === "completed");
        } else {
          await port.accept(target, "budget check", { messageId: "m_bud_1", actor });
          const batch = await port.claim(target, { nodeId: "n_proj", bootId: "b_proj", ttlS: 30 });
          assert(batch !== null);
          const res = await pipeline.runTurn(batch, port);
          assert(res.status === "completed");
        }
        const counts = counted.counts();
        const kvHits = counted.records.filter((r) => r.sql.toLowerCase().includes("session_runtime_state"));
        const limit =
          scenario === "single_turn_sql_budget_fused"
            ? dialect === "mysql"
              ? 8
              : 7
            : dialect === "mysql"
              ? 11
              : 10;
        assert(counts.legacy_job_control === 0, `legacy_job_control=${counts.legacy_job_control}`);
        assert(counts.billing === 0, `billing=${counts.billing}`);
        assert(kvHits.length === 0, `kvHits=${kvHits.length}`);
        assert(
          counted.records.length <= limit,
          `scenario=${scenario} dialect=${dialect} count=${counted.records.length} > limit=${limit}: ${JSON.stringify(counted.records.map((r) => r.sql))}`,
        );
        return {
          passed: true,
          details: { scenario, sql_count: counted.records.length, limit, kv_sql: 0 },
        };
      }

      throw new RuntimeRequestError("invalid_options", `unknown projection scenario '${scenario}'`);
    } finally {
      await store.close();
    }
  }

  private opCompileWorkflowYaml(params: Record<string, unknown>): Record<string, unknown> {
    try {
      const outputMode = (params.output_mode as "text" | "file" | undefined) ?? "text";
      const spec = WorkflowSpec.fromYaml(String(params.yaml ?? ""), { outputMode });
      const d = spec.toDict();
      const serialized = JSON.stringify(d);
      return {
        name: d.name,
        agent_ids: spec.collectAgentIds(),
        contains_fileref: serialized.includes("@@FILEREF:"),
      };
    } catch (err) {
      throw new RuntimeRequestError("invalid_options", err instanceof Error ? err.message : String(err));
    }
  }

  private opPlanContinuation(params: Record<string, unknown>): Record<string, unknown> {
    try {
      const spec = WorkflowSpec.fromJson(params.spec as Record<string, unknown>);
      const plan = planContinuation(spec, String(params.node_id ?? ""));
      return { invalidated: [...plan.invalidated].sort() };
    } catch (err) {
      throw new RuntimeRequestError("invalid_options", err instanceof Error ? err.message : String(err));
    }
  }

  private opSlimToolArgs(params: Record<string, unknown>): Record<string, unknown> {
    const p = expandTestMarkers(params) as Record<string, unknown>;
    const slimmed = slimToolArgs(p.raw_args, {
      argMaxValueChars: p.arg_max_value_chars == null ? 120 : Number(p.arg_max_value_chars),
      argMaxTotalChars: p.arg_max_total_chars == null ? 240 : Number(p.arg_max_total_chars),
    });
    return { slimmed };
  }

  private opProjectionPolicyFingerprint(params: Record<string, unknown>): Record<string, unknown> {
    const cfg = (params.config ?? {}) as Record<string, unknown>;
    const policy = computeProjectionPolicyFingerprint({
      version: cfg.version == null ? undefined : Number(cfg.version),
      maxChars: cfg.max_chars == null ? undefined : Number(cfg.max_chars),
      argMaxValueChars: cfg.arg_max_value_chars == null ? undefined : Number(cfg.arg_max_value_chars),
      argMaxTotalChars: cfg.arg_max_total_chars == null ? undefined : Number(cfg.arg_max_total_chars),
      maxToolsPerBatch: cfg.max_tools_per_batch == null ? undefined : Number(cfg.max_tools_per_batch),
      recencyAware: cfg.recency_aware == null ? undefined : Boolean(cfg.recency_aware),
      hotWindow: cfg.hot_window == null ? undefined : Number(cfg.hot_window),
      deduplicate: cfg.deduplicate == null ? undefined : Boolean(cfg.deduplicate),
      renderConfig: mapSnakeRenderConfig(cfg.render),
    });
    return { fingerprint: policy.fingerprint, tag: policy.tag };
  }

  private opProjectAndRender(params: Record<string, unknown>): Record<string, unknown> {
    const p = expandTestMarkers(params) as Record<string, unknown>;
    const mode = String(p.mode ?? "");
    if (mode === "accepts_version") {
      const rep = new ProjectedRepresentation({
        version: p.rep_version == null ? 2 : Number(p.rep_version),
      });
      return { accepted: rep.acceptsVersion(Number(p.row_version)) };
    }
    const rep = new ProjectedRepresentation({
      maxChars: p.max_chars == null ? undefined : Number(p.max_chars),
      argMaxValueChars: p.arg_max_value_chars == null ? undefined : Number(p.arg_max_value_chars),
      argMaxTotalChars: p.arg_max_total_chars == null ? undefined : Number(p.arg_max_total_chars),
      maxToolsPerBatch: p.max_tools_per_batch == null ? undefined : Number(p.max_tools_per_batch),
      renderConfig: mapSnakeRenderConfig(p.render_config),
    });
    if (mode === "project_and_render") {
      const sendIndex = Number(p.send_index ?? 1);
      const rawRows = (Array.isArray(p.send_rows) ? p.send_rows : []) as Record<string, unknown>[];
      const sendRows: SendMessageRecord[] = rawRows.map((r, idx) => ({
        seq: r.seq == null ? idx + 1 : Number(r.seq),
        role: String(r.role ?? ""),
        content: r.content,
        toolCalls: Array.isArray(r.tool_calls) ? (r.tool_calls as Record<string, unknown>[]) : null,
        toolCallId: r.tool_call_id == null ? null : String(r.tool_call_id),
        meta:
          r.meta && typeof r.meta === "object" && !Array.isArray(r.meta)
            ? (r.meta as Record<string, unknown>)
            : null,
      }));
      const projected = rep.projectSend(sendRows, { sendIndex });
      const projected_rows = projected.rows.map((r) => ({
        kind: r.kind,
        send_index: sendIndex,
        content: r.content,
        rendered_text: r.renderedText,
      }));
      const msgRows: ProjectMessageRow[] = projected.rows.map((r) => ({
        id: null,
        session_id: "spec",
        send_index: sendIndex,
        kind: r.kind,
        content: r.content,
        rendered_text: r.renderedText,
        source_seq_lo: projected.sourceSeqLo,
        source_seq_hi: projected.sourceSeqHi,
        compact_from_send: null,
        compact_to_send: null,
        completed_through_send_index: sendIndex,
        projector_version: rep.version,
        representation_kind: rep.kind,
        token_estimate: null,
        created_at: 0,
      }));
      return { projected_rows, messages: rep.render(msgRows) };
    }
    if (mode === "render_rows") {
      const rawRows = (Array.isArray(p.rows) ? p.rows : []) as Record<string, unknown>[];
      const msgRows: ProjectMessageRow[] = rawRows.map((r) => ({
        id: r.id == null ? null : Number(r.id),
        session_id: "spec",
        send_index: r.send_index == null ? (null as unknown as number) : Number(r.send_index),
        kind: String(r.kind ?? ""),
        content:
          r.content && typeof r.content === "object" && !Array.isArray(r.content)
            ? (r.content as Record<string, unknown>)
            : {},
        rendered_text: r.rendered_text == null ? null : String(r.rendered_text),
        source_seq_lo: r.source_seq_lo == null ? null : Number(r.source_seq_lo),
        source_seq_hi: r.source_seq_hi == null ? null : Number(r.source_seq_hi),
        compact_from_send: r.compact_from_send == null ? null : Number(r.compact_from_send),
        compact_to_send: r.compact_to_send == null ? null : Number(r.compact_to_send),
        completed_through_send_index:
          r.completed_through_send_index == null ? null : Number(r.completed_through_send_index),
        projector_version: r.projector_version == null ? 2 : Number(r.projector_version),
        representation_kind: "projection",
        token_estimate: null,
        created_at: 0,
      }));
      return { messages: rep.render(msgRows) };
    }
    throw new RuntimeRequestError("invalid_options", `unknown project_and_render mode '${mode}'`);
  }

  private opSanitizeRequestMessages(params: Record<string, unknown>): Record<string, unknown> {
    const p = expandTestMarkers(params) as Record<string, unknown>;
    const messages = sanitizeRequestMessagesList(
      (Array.isArray(p.messages) ? p.messages : []) as LLMMessage[],
      {
        strict: Boolean(p.strict),
        targetModel: p.target_model == null ? null : String(p.target_model),
      },
    );
    return { messages };
  }

  private opRequestRepairKind(params: Record<string, unknown>): Record<string, unknown> {
    const kind = classifyRepairKind(
      params.status_code == null ? null : Number(params.status_code),
      String(params.detail ?? ""),
    );
    return { kind };
  }

  private async opRunWorkflowCase(params: Record<string, unknown>): Promise<Record<string, unknown>> {
    const dsn = String(params.dsn);
    const prefix = String(params.table_prefix);
    const scenario = String(params.scenario);
    assertTestDsn(dsn);

    const store = await openStore(dsn, { tablePrefix: prefix, schema: "auto_create" });
    const actor = createTrustedActor("t1", "u1", null);
    const specDict = {
      name: "wf_3step",
      input: "topic",
      root: {
        type: "sequence",
        steps: [
          { type: "agent", id: "A", spec: { name: "A", system_prompt: "NODE_A" } },
          { type: "agent", id: "B", spec: { name: "B", system_prompt: "NODE_B" }, inputs_from: ["A"] },
          { type: "agent", id: "C", spec: { name: "C", system_prompt: "NODE_C" }, inputs_from: ["B"] },
        ],
      },
    };

    const byPrefix: Record<string, string> = { NODE_A: "out_A", NODE_B: "out_B", NODE_C: "out_C" };
    const calls: string[] = [];
    let markEntered!: () => void;
    const entered = new Promise<void>((r) => {
      markEntered = r;
    });
    let releaseGate!: () => void;
    const gate = new Promise<void>((r) => {
      releaseGate = r;
    });
    const useGate = scenario === "resume_run_while_running_rejected";

    const llm: LLMService = {
      async complete(req: LLMRequest): Promise<LLMResponse> {
        const sys = req.systemPrompt ?? "";
        calls.push(sys);
        if (useGate) {
          markEntered();
          await gate;
        }
        for (const [k, v] of Object.entries(byPrefix)) {
          if (sys.includes(k)) {
            return new LLMResponse({ rawText: v, finishReason: "stop" });
          }
        }
        return new LLMResponse({ rawText: "ok", finishReason: "stop" });
      },
      async *stream(): AsyncIterable<LLMStreamChunk> {},
      async close(): Promise<void> {},
    };

    const factory = new RegistryRuntimeFactory();
    factory.register("spec.agent@215", () => ({ llm }));
    const rt = new Runtime({
      store,
      factory,
      nodeId: "n_wf",
      bootId: "b_wf",
      capacity: 4,
      recoveryIntervalS: null,
      fuseLocalSend: false,
    });

    try {
      await rt.start();
      const parent = await rt.client.createSession(makeDescriptor(), { actor });
      const spec = WorkflowSpec.fromJson(specDict);
      const handle = await submitWorkflow(rt.client, parent, spec, {
        messageId: "wf_run_1",
        actor,
        descriptor: makeDescriptor(),
      });

      if (scenario === "resume_run_while_running_rejected") {
        await entered;
        let gotCode: string | null = null;
        try {
          await resumeRun(rt.client, handle.target, {
            nodeId: "B",
            message: "too early",
            messageId: "wf_resume_early",
            actor,
          });
        } catch (err) {
          if (err instanceof RuntimeRequestError) gotCode = err.code;
        } finally {
          releaseGate();
        }
        await handle.wait({ deadlineMs: Date.now() + 15000 });
        assert(gotCode === "target_not_resumable", `expected target_not_resumable, got ${gotCode}`);
        return { passed: true, details: { error_code: gotCode } };
      }

      const wfRes = await handle.wait({ deadlineMs: Date.now() + 20000 });
      assert(wfRes.status === "completed", `status=${wfRes.status}`);
      const journalDoc = await readWorkflowJournal(store, parent.session_id, handle.inputRef.message_id);
      assert(journalDoc && journalDoc.aggregate_delivered === true && journalDoc.status === "completed");

      if (scenario === "dag_3_node_complete") {
        const prow = await store.db.fetchone(
          `SELECT kind,status FROM ${store.t.follow_up_queue} WHERE session_id=? AND kind='workflow_result'`,
          [parent.session_id],
        );
        assert(prow && prow.kind === "workflow_result");
        return { passed: true, details: { status: journalDoc.status, nodes: journalDoc.nodes.length } };
      }

      if (scenario === "resume_run_mid_node") {
        const aBefore = calls.filter((c) => c.includes("NODE_A")).length;
        const bBefore = calls.filter((c) => c.includes("NODE_B")).length;
        const cBefore = calls.filter((c) => c.includes("NODE_C")).length;
        assert(aBefore === 1 && bBefore === 1 && cBefore === 1, `${aBefore},${bBefore},${cBefore}`);

        byPrefix.NODE_B = "out_B_revised";
        byPrefix.NODE_C = "out_C_revised";
        const resumed = await resumeRun(rt.client, handle.target, {
          nodeId: "B",
          message: "revise B please",
          messageId: "wf_resume_1",
          actor,
        });
        const r2 = await resumed.wait({ deadlineMs: Date.now() + 20000 });
        assert(r2.status === "completed", `resumed status=${r2.status}`);
        const aAfter = calls.filter((c) => c.includes("NODE_A")).length;
        const bAfter = calls.filter((c) => c.includes("NODE_B")).length;
        const cAfter = calls.filter((c) => c.includes("NODE_C")).length;
        assert(aAfter === 1, `Node A should NOT re-run, got ${aAfter}`);
        assert(bAfter === 2 && cAfter === 2, `${aAfter},${bAfter},${cAfter}`);

        const bNode = journalDoc.nodes.find((n) => n.path === "B");
        assert(bNode, "B node missing from journal");
        const bMsgs = await store.listMessages(bNode.session_id, { limit: 50 });
        const contents = bMsgs.items.map((m) => m.content ?? "");
        assert(
          contents.some((x) => x.includes("out_B")) && contents.some((x) => x.includes("out_B_revised")),
          JSON.stringify(contents),
        );
        return {
          passed: true,
          details: { a_runs: aAfter, b_runs: bAfter, c_runs: cAfter, b_msg_count: bMsgs.items.length },
        };
      }

      throw new RuntimeRequestError("invalid_options", `unknown workflow scenario '${scenario}'`);
    } finally {
      await rt.aclose({ timeoutS: 3, cancelRunning: true });
    }
  }

  private async opInteropClientSubmit(params: Record<string, unknown>): Promise<Record<string, unknown>> {
    const dsn = String(params.dsn);
    const prefix = String(params.table_prefix);
    assertTestDsn(dsn);
    const store = await openStore(dsn, { tablePrefix: prefix, schema: "auto_create" });
    try {
      const port = new RuntimeInputStore(store);
      const actor = createTrustedActor(params.tenant_id, params.principal_id, null);
      const sid = params.session_id == null ? null : String(params.session_id);
      let target: TargetRef;
      if (sid) {
        const existing = await store.getSession(sid);
        target = existing
          ? createTargetRef(store.storeId, sid)
          : await port.createSession(makeDescriptor(), { actor, sessionId: sid });
      } else {
        target = await port.createSession(makeDescriptor(), { actor });
      }
      const rcpt = await port.accept(target, params.body, {
        messageId: String(params.message_id),
        actor,
      });
      return {
        store_id: store.storeId,
        session_id: target.session_id,
        message_id: rcpt.message_id,
        newly_accepted: rcpt.newly_accepted,
      };
    } finally {
      await store.close();
    }
  }

  private async opInteropClientWait(params: Record<string, unknown>): Promise<Record<string, unknown>> {
    const dsn = String(params.dsn);
    const prefix = String(params.table_prefix);
    assertTestDsn(dsn);
    const store = await openStore(dsn, { tablePrefix: prefix, schema: "verify" });
    try {
      const port = new RuntimeInputStore(store);
      const actor = createTrustedActor(params.tenant_id, params.principal_id, null);
      const ref: InputRef = createInputRef(store.storeId, params.session_id, params.message_id);
      const deadline = Date.now() + Number(params.timeout_ms ?? 10000);
      while (Date.now() < deadline) {
        const res = await port.getResult(ref, { actor });
        if (res !== null) {
          return {
            status: res.status,
            final_text: res.final_text,
            send_index: res.send_index,
            result_seq: res.result_seq,
          };
        }
        await sleep(50);
      }
      throw new RuntimeRequestError("deadline_expired", "interop_client_wait timed out");
    } finally {
      await store.close();
    }
  }

  private async opInteropWorkerStep(params: Record<string, unknown>): Promise<Record<string, unknown>> {
    const dsn = String(params.dsn);
    const prefix = String(params.table_prefix);
    assertTestDsn(dsn);
    const store = await openStore(dsn, { tablePrefix: prefix, schema: "verify" });
    try {
      const port = new RuntimeInputStore(store);
      const target = createTargetRef(store.storeId, params.session_id);
      const ttlS = Number(params.ttl_s ?? 30);
      let batch = await port.claim(target, {
        nodeId: String(params.node_id),
        bootId: String(params.boot_id),
        ttlS,
      });
      if (batch === null) {
        batch = await port.reclaimRunning(target, {
          nodeId: String(params.node_id),
          bootId: String(params.boot_id),
          ttlS,
        });
      }
      if (batch === null) return { claimed: false };
      const reply = String(params.reply_text);
      await port.final(batch, { status: "completed", finalText: reply });
      return {
        claimed: true,
        owner_epoch: batch.ownerEpoch,
        is_reclaimed: batch.isReclaimed,
        send_index: batch.sendIndex,
        status: "completed",
        final_text: reply,
      };
    } finally {
      await store.close();
    }
  }

  private async opInteropWorkerClaimAndAbandon(
    params: Record<string, unknown>,
  ): Promise<Record<string, unknown>> {
    const dsn = String(params.dsn);
    const prefix = String(params.table_prefix);
    assertTestDsn(dsn);
    const store = await openStore(dsn, { tablePrefix: prefix, schema: "verify" });
    try {
      const port = new RuntimeInputStore(store);
      const target = createTargetRef(store.storeId, params.session_id);
      const batch = await port.claim(target, {
        nodeId: String(params.node_id),
        bootId: String(params.boot_id),
        ttlS: Number(params.ttl_s ?? 0.2),
      });
      if (batch === null) return { claimed: false };
      const token = `ab_${batch.target.session_id}_${batch.ownerEpoch}`;
      this.abandoned.set(token, { batch, prefix });
      return {
        claimed: true,
        owner_epoch: batch.ownerEpoch,
        send_index: batch.sendIndex,
        message_seq: batch.messageSeq,
        abandon_token: token,
      };
    } finally {
      await store.close();
    }
  }

  private async opInteropWorkerStaleCommit(
    params: Record<string, unknown>,
  ): Promise<Record<string, unknown>> {
    const dsn = String(params.dsn);
    const prefix = String(params.table_prefix);
    assertTestDsn(dsn);
    const saved = this.abandoned.get(String(params.abandon_token));
    if (!saved) throw new RuntimeRequestError("not_found", "unknown abandon_token");
    const store = await openStore(dsn, { tablePrefix: prefix, schema: "verify" });
    try {
      const port = new RuntimeInputStore(store);
      try {
        await port.final(saved.batch, { status: "completed", finalText: "stale_should_fail" });
      } catch (err) {
        if (err instanceof SessionLeaseLost) {
          return { fenced: true, error_type: err.name };
        }
        throw err;
      }
      return { fenced: false, error_type: null };
    } finally {
      await store.close();
    }
  }
}

async function main(): Promise<void> {
  const sut = new TsConformanceSut();
  const rl = readline.createInterface({ input: process.stdin, crlfDelay: Number.POSITIVE_INFINITY });

  for await (const rawLine of rl) {
    const line = rawLine.trim();
    if (!line) continue;
    const req = JSON.parse(line) as { id: string; op: string; params?: Record<string, unknown> };
    let resp: Record<string, unknown>;
    try {
      const result = await sut.handle(req.op, req.params ?? {});
      resp = { id: req.id, ok: true, result };
    } catch (err) {
      if (err instanceof RuntimeRequestError) {
        resp = { id: req.id, ok: false, error: { code: err.code, message: err.message } };
      } else if (err instanceof StoreSchemaError) {
        resp = { id: req.id, ok: false, error: { code: "schema_error", message: err.message } };
      } else {
        const code = (err as { code?: string; name?: string })?.code ?? (err as Error)?.name ?? "Error";
        resp = { id: req.id, ok: false, error: { code: String(code), message: String(err) } };
      }
    }
    process.stdout.write(`${JSON.stringify(resp)}\n`);
  }
}

main().catch((err) => {
  process.stderr.write(`${String(err)}\n`);
  process.exit(1);
});
