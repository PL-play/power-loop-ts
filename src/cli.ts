#!/usr/bin/env node
/**
 * Lightweight, strictly read-only operational inspection CLI for @power-loop/sdk SQL stores.
 *
 * Usage:
 *   power-loop inspect ./agent.db
 *   power-loop inspect ./agent.db --session sess_abc123 --messages 20
 *   power-loop inspect postgresql://user:pass@127.0.0.1:5432/app --prefix pl_ --json
 *
 * Opens stores with `schema: "verify"` (`create: false`) and never creates or mutates tables/rows.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { parsePersistedSubscriptions } from "./runtime/event_subscriptions.js";
import { DEFAULT_TABLE_PREFIX } from "./store/ddl.js";
import { openStore } from "./store/factory.js";
import type { SessionStore } from "./store/session_store.js";

export interface InspectOptions {
  tablePrefix?: string;
  sessionId?: string | null;
  includeClosed?: boolean;
  limit?: number;
  messagesLimit?: number;
  nowMs?: number;
}

export interface SessionInspectionSummary {
  session_id: string;
  root_session_id: string;
  parent_session_id: string | null;
  depth: number;
  session_kind: string;
  definition_ref: string;
  tenant_id: string;
  principal_id: string;
  lifecycle: string;
  execution_state: string;
  send_index: number;
  next_seq: number;
  last_compact_seq: number;
  owner_epoch: number;
  owner_node_id: string | null;
  owner_boot_id: string | null;
  owner_lease_until_ms: number | null;
  lease_remaining_ms: number | null;
  pending_count: number;
  wake_pending_count: number;
  cancel_seq: number;
  cancel_reason: string | null;
  rewake_remaining: number | null;
  active_subscriptions: Array<Record<string, unknown>>;
  active_subscription_count: number;
  fold_stats: Record<string, unknown> | null;
  created_at: number;
  updated_at: number;
}

function checkLocalSqliteExists(dsn: string): void {
  const raw = dsn.trim();
  if (!raw || raw === ":memory:" || raw.startsWith("sqlite:///:memory:")) {
    return;
  }
  const lower = raw.toLowerCase();
  if (
    lower.startsWith("postgresql://") ||
    lower.startsWith("postgres://") ||
    lower.startsWith("mysql://") ||
    lower.startsWith("mysql+pymysql://")
  ) {
    return;
  }
  let pathStr = raw;
  if (lower.startsWith("sqlite:///")) {
    pathStr = raw.slice("sqlite:///".length);
  } else if (lower.startsWith("sqlite://")) {
    pathStr = raw.slice("sqlite://".length);
  }
  if (pathStr === ":memory:") {
    return;
  }
  if (pathStr.startsWith("file:")) {
    const rest = pathStr.slice("file:".length);
    const qIdx = rest.indexOf("?");
    const uriBody = qIdx >= 0 ? rest.slice(0, qIdx) : rest;
    const uriQuery = qIdx >= 0 ? rest.slice(qIdx + 1) : "";
    if (uriBody === ":memory:" || uriQuery.toLowerCase().includes("mode=memory")) {
      return;
    }
    pathStr = decodeURIComponent(uriBody);
    if (!pathStr) return;
  }
  if (!fs.existsSync(pathStr) || !fs.statSync(pathStr).isFile()) {
    throw new Error(`SQLite database file not found: ${pathStr}`);
  }
}

function parseJsonSafe(raw: unknown): unknown {
  if (raw == null) return null;
  if (typeof raw === "object") return raw;
  if (typeof raw !== "string" || !raw.trim()) return null;
  try {
    return JSON.parse(raw);
  } catch {
    return null;
  }
}

function formatDeltaMs(deltaMs: number): string {
  const sign = deltaMs >= 0 ? "+" : "-";
  const secs = Math.floor(Math.abs(deltaMs) / 1000);
  if (secs < 60) return `${sign}${secs}s`;
  const mins = Math.floor(secs / 60);
  const remS = secs % 60;
  if (mins < 60) return `${sign}${mins}m${String(remS).padStart(2, "0")}s`;
  const hours = Math.floor(mins / 60);
  const remM = mins % 60;
  return `${sign}${hours}h${String(remM).padStart(2, "0")}m`;
}

function compactPreview(raw: unknown, maxChars = 96): string {
  const parsed = parseJsonSafe(raw);
  let text: string;
  if (
    parsed &&
    typeof parsed === "object" &&
    !Array.isArray(parsed) &&
    Array.isArray((parsed as Record<string, unknown>).items)
  ) {
    const items = (parsed as { items: unknown[] }).items;
    text = items
      .map((item) => {
        if (item && typeof item === "object" && "content" in item) {
          const c = (item as { content: unknown }).content;
          return typeof c === "string" ? c : JSON.stringify(c);
        }
        return String(item);
      })
      .join(" | ");
  } else if (typeof raw === "string") {
    text = raw;
  } else if (raw == null) {
    text = "";
  } else {
    text = JSON.stringify(raw);
  }
  const oneLine = text.replace(/\s+/g, " ").trim();
  if (oneLine.length <= maxChars) return oneLine;
  return `${oneLine.slice(0, maxChars - 1)}…`;
}

function extractSessionSummary(row: Record<string, unknown>, nowMs: number): SessionInspectionSummary {
  const desc = parseJsonSafe(row.descriptor_json);
  const descObj =
    desc && typeof desc === "object" && !Array.isArray(desc) ? (desc as Record<string, unknown>) : {};
  const cfgObj =
    descObj.config && typeof descObj.config === "object" && !Array.isArray(descObj.config)
      ? (descObj.config as Record<string, unknown>)
      : {};
  const parsedSubs = parsePersistedSubscriptions(cfgObj.event_subscriptions);
  const activeSubs = parsedSubs
    .filter((s) => s.expires_at_ms === null || s.expires_at_ms > nowMs)
    .map((s) => ({
      sub_id: s.sub_id,
      subscriber_session_id: s.subscriber_session_id,
      min_depth: s.min_depth,
      max_depth: s.max_depth,
      events: [...s.events],
      wake_mode: s.wake_mode,
      coalesce_seconds: s.coalesce_seconds,
      delivery: s.delivery,
      include_future: s.include_future,
      expires_at_ms: s.expires_at_ms,
    }));
  const leaseUntil = row.owner_lease_until_ms != null ? Number(row.owner_lease_until_ms) : null;
  const foldParsed = parseJsonSafe(row.fold_stats_json);
  const foldStats =
    foldParsed && typeof foldParsed === "object" && !Array.isArray(foldParsed)
      ? (foldParsed as Record<string, unknown>)
      : null;
  const routeParsed = parseJsonSafe(row.result_route_json);
  const rawRq =
    routeParsed && typeof routeParsed === "object" && !Array.isArray(routeParsed)
      ? (routeParsed as Record<string, unknown>).rewake_quota
      : null;
  const rewakeRemaining = typeof rawRq === "number" && Number.isInteger(rawRq) && rawRq > 0 ? rawRq : null;

  return {
    session_id: String(row.session_id),
    root_session_id: String(row.root_session_id),
    parent_session_id: row.parent_session_id != null ? String(row.parent_session_id) : null,
    depth: Number(row.depth ?? 0),
    session_kind: String(row.session_kind ?? "agent"),
    definition_ref: typeof descObj.definition_ref === "string" ? descObj.definition_ref : "",
    tenant_id: String(row.tenant_id ?? ""),
    principal_id: String(row.principal_id ?? ""),
    lifecycle: String(row.lifecycle ?? "open"),
    execution_state: String(row.execution_state ?? "idle"),
    send_index: Number(row.send_index ?? 0),
    next_seq: Number(row.next_seq ?? 1),
    last_compact_seq: Number(row.last_compact_seq ?? 0),
    owner_epoch: Number(row.owner_epoch ?? 0),
    owner_node_id: row.owner_node_id != null ? String(row.owner_node_id) : null,
    owner_boot_id: row.owner_boot_id != null ? String(row.owner_boot_id) : null,
    owner_lease_until_ms: leaseUntil,
    lease_remaining_ms: leaseUntil !== null ? leaseUntil - nowMs : null,
    pending_count: Number(row.pending_count ?? 0),
    wake_pending_count: Number(row.wake_pending_count ?? 0),
    cancel_seq: Number(row.cancel_seq ?? 0),
    cancel_reason: row.cancel_reason != null ? String(row.cancel_reason) : null,
    rewake_remaining: rewakeRemaining,
    active_subscriptions: activeSubs,
    active_subscription_count: activeSubs.length,
    fold_stats: foldStats,
    created_at: Number(row.created_at ?? 0),
    updated_at: Number(row.updated_at ?? 0),
  };
}

export async function inspectStoreInstance(
  store: SessionStore,
  options: Omit<InspectOptions, "tablePrefix"> = {},
): Promise<Record<string, unknown>> {
  const now = options.nowMs ?? Date.now();
  const limit = Math.max(1, options.limit ?? 50);
  const messagesLimit = Math.max(0, options.messagesLimit ?? 10);
  const includeClosed = Boolean(options.includeClosed);
  const db = store.db;
  const t = store.t;

  const mig = await db.fetchone(
    `SELECT version, store_id, protocol_version FROM ${t.schema_migrations} WHERE id=1`,
  );
  const meta = {
    store_id: mig ? String(mig.store_id) : String(store.storeId ?? ""),
    schema_version: mig ? Number(mig.version) : 18,
    protocol_version: mig ? Number(mig.protocol_version) : 43,
    dialect: db.dialect,
    table_prefix: store.tablePrefix,
    inspected_at_ms: now,
  };

  if (options.sessionId) {
    const sid = options.sessionId;
    const row = await db.fetchone(
      `SELECT session_id, root_session_id, parent_session_id, depth, session_kind, tenant_id, principal_id, ` +
        `descriptor_json, lifecycle, execution_state, send_index, next_seq, last_compact_seq, ` +
        `owner_epoch, owner_node_id, owner_boot_id, owner_lease_until_ms, pending_count, wake_pending_count, ` +
        `cancel_seq, cancel_reason, result_route_json, fold_stats_json, created_at, updated_at ` +
        `FROM ${t.sessions} WHERE session_id=?`,
      [sid],
    );
    if (!row) {
      throw new Error(`Session not found: ${sid}`);
    }
    const sess = extractSessionSummary(row, now);

    const childRows = await db.fetchall(
      `SELECT session_id, root_session_id, parent_session_id, depth, session_kind, tenant_id, principal_id, ` +
        `descriptor_json, lifecycle, execution_state, send_index, next_seq, last_compact_seq, ` +
        `owner_epoch, owner_node_id, owner_boot_id, owner_lease_until_ms, pending_count, wake_pending_count, ` +
        `cancel_seq, cancel_reason, result_route_json, fold_stats_json, created_at, updated_at ` +
        `FROM ${t.sessions} WHERE parent_session_id=? ORDER BY created_at ASC, session_id ASC LIMIT ?`,
      [sid, limit],
    );
    const children = childRows.map((r) => extractSessionSummary(r, now));

    const pendingRows = await db.fetchall(
      `SELECT id, session_id, item_id, kind, priority, wake, status, created_at ` +
        `FROM ${t.follow_up_queue} WHERE session_id=? AND status='pending' ORDER BY id ASC LIMIT ?`,
      [sid, limit],
    );
    const pendingInbox = pendingRows.map((r) => ({
      id: Number(r.id),
      session_id: String(r.session_id),
      item_id: String(r.item_id),
      kind: String(r.kind),
      priority: String(r.priority),
      wake: Number(r.wake),
      created_at: Number(r.created_at),
    }));

    const timerRows = await db.fetchall(
      `SELECT state_key, value_json FROM ${t.session_runtime_state} ` +
        `WHERE session_id=? AND state_key LIKE 'timer:%' ORDER BY state_key ASC`,
      [sid],
    );
    const timers: Array<Record<string, unknown>> = [];
    for (const r of timerRows) {
      const val = parseJsonSafe(r.value_json);
      if (!val || typeof val !== "object" || Array.isArray(val)) continue;
      const obj = val as Record<string, unknown>;
      const dueAt = typeof obj.due_at === "number" ? obj.due_at : null;
      timers.push({
        timer_id: String(obj.timer_id ?? String(r.state_key).replace(/^timer:/, "")),
        session_id: sid,
        status: String(obj.status ?? ""),
        due_at_ms: dueAt,
        due_in_ms: dueAt !== null ? dueAt - now : null,
        interval_s: obj.interval_s ?? null,
        fire_count: Number(obj.fire_count ?? 0),
        note: String(obj.note ?? ""),
      });
    }

    const msgRows = await db.fetchall(
      `SELECT seq, send_index, role, state, name, content, created_at FROM ${t.messages} ` +
        `WHERE session_id=? ORDER BY seq DESC LIMIT ?`,
      [sid, messagesLimit],
    );
    const recentMessages = [...msgRows].reverse().map((r) => ({
      seq: Number(r.seq),
      send_index: r.send_index != null ? Number(r.send_index) : null,
      role: String(r.role),
      state: String(r.state),
      name: r.name != null ? String(r.name) : null,
      preview: compactPreview(r.content),
      created_at: Number(r.created_at),
    }));

    const usageRows = await db.fetchall(
      `SELECT value_json FROM ${t.session_runtime_state} WHERE session_id=? AND state_key LIKE 'usage:%'`,
      [sid],
    );
    const usage = { records: 0, prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 };
    for (const r of usageRows) {
      const val = parseJsonSafe(r.value_json);
      if (!val || typeof val !== "object" || Array.isArray(val)) continue;
      const obj = val as Record<string, unknown>;
      usage.records += 1;
      if (typeof obj.prompt_tokens === "number") usage.prompt_tokens += obj.prompt_tokens;
      if (typeof obj.completion_tokens === "number") usage.completion_tokens += obj.completion_tokens;
      if (typeof obj.total_tokens === "number") usage.total_tokens += obj.total_tokens;
    }

    return {
      mode: "session",
      store: meta,
      session: sess,
      children,
      pending_inbox: pendingInbox,
      timers,
      recent_messages: recentMessages,
      usage,
    };
  }

  // Overview mode
  const countRows = await db.fetchall(
    `SELECT lifecycle, execution_state, COUNT(*) AS cnt FROM ${t.sessions} GROUP BY lifecycle, execution_state`,
  );
  const sessionCounts = { total: 0, open: 0, running: 0, queued: 0, closed: 0 };
  for (const r of countRows) {
    const cnt = Number(r.cnt ?? 0);
    const lc = String(r.lifecycle);
    const es = String(r.execution_state);
    sessionCounts.total += cnt;
    if (lc === "open") sessionCounts.open += cnt;
    else if (lc === "closed") sessionCounts.closed += cnt;
    if (es === "running") sessionCounts.running += cnt;
    else if (es === "queued") sessionCounts.queued += cnt;
  }

  const pendingCntRow = await db.fetchone(
    `SELECT COUNT(*) AS cnt FROM ${t.follow_up_queue} WHERE status='pending'`,
  );
  const msgCntRow = await db.fetchone(`SELECT COUNT(*) AS cnt FROM ${t.messages}`);

  const whereClause = includeClosed ? "" : "WHERE lifecycle != 'closed' ";
  const sessRows = await db.fetchall(
    `SELECT session_id, root_session_id, parent_session_id, depth, session_kind, tenant_id, principal_id, ` +
      `descriptor_json, lifecycle, execution_state, send_index, next_seq, last_compact_seq, ` +
      `owner_epoch, owner_node_id, owner_boot_id, owner_lease_until_ms, pending_count, wake_pending_count, ` +
      `cancel_seq, cancel_reason, result_route_json, fold_stats_json, created_at, updated_at ` +
      `FROM ${t.sessions} ${whereClause}` +
      `ORDER BY root_session_id ASC, depth ASC, created_at ASC, session_id ASC LIMIT ?`,
    [limit],
  );
  const sessions = sessRows.map((r) => extractSessionSummary(r, now));

  const statusExpr =
    db.dialect === "postgres"
      ? "(CASE WHEN state_key LIKE 'timer:%' THEN (value_json::jsonb)->>'status' END)"
      : db.dialect === "mysql"
        ? "(CASE WHEN state_key LIKE 'timer:%' THEN JSON_UNQUOTE(JSON_EXTRACT(value_json, '$.status')) END)"
        : "(CASE WHEN state_key LIKE 'timer:%' THEN json_extract(value_json, '$.status') END)";
  const timerRows = await db.fetchall(
    `SELECT session_id, state_key, value_json FROM ${t.session_runtime_state} ` +
      `WHERE state_key LIKE 'timer:%' AND ${statusExpr} IN ('armed', 'firing') ` +
      "ORDER BY session_id ASC, state_key ASC LIMIT 200",
  );
  const activeTimers: Array<Record<string, unknown>> = [];
  for (const r of timerRows) {
    const val = parseJsonSafe(r.value_json);
    if (!val || typeof val !== "object" || Array.isArray(val)) continue;
    const obj = val as Record<string, unknown>;
    const status = String(obj.status ?? "");
    if (status !== "armed" && status !== "firing") continue;
    const dueAt = typeof obj.due_at === "number" ? obj.due_at : null;
    activeTimers.push({
      timer_id: String(obj.timer_id ?? String(r.state_key).replace(/^timer:/, "")),
      session_id: String(r.session_id),
      status,
      due_at_ms: dueAt,
      due_in_ms: dueAt !== null ? dueAt - now : null,
      interval_s: obj.interval_s ?? null,
      fire_count: Number(obj.fire_count ?? 0),
      note: String(obj.note ?? ""),
    });
  }
  activeTimers.sort((a, b) => {
    const da = typeof a.due_at_ms === "number" ? a.due_at_ms : Number.MAX_SAFE_INTEGER;
    const dbv = typeof b.due_at_ms === "number" ? b.due_at_ms : Number.MAX_SAFE_INTEGER;
    return da !== dbv ? da - dbv : String(a.timer_id).localeCompare(String(b.timer_id));
  });

  const pendingRows = await db.fetchall(
    `SELECT id, session_id, item_id, kind, priority, wake, status, created_at ` +
      `FROM ${t.follow_up_queue} WHERE status='pending' ORDER BY id ASC LIMIT 20`,
  );
  const pendingInbox = pendingRows.map((r) => ({
    id: Number(r.id),
    session_id: String(r.session_id),
    item_id: String(r.item_id),
    kind: String(r.kind),
    priority: String(r.priority),
    wake: Number(r.wake),
    created_at: Number(r.created_at),
  }));

  return {
    mode: "overview",
    store: meta,
    counts: {
      sessions: sessionCounts,
      pending_inbox: Number(pendingCntRow?.cnt ?? 0),
      armed_timers: activeTimers.length,
      messages: Number(msgCntRow?.cnt ?? 0),
    },
    sessions,
    active_timers: activeTimers,
    pending_inbox: pendingInbox,
  };
}

export async function inspectStore(
  dsn: string,
  options: InspectOptions = {},
): Promise<Record<string, unknown>> {
  checkLocalSqliteExists(dsn);
  const store = await openStore(dsn, {
    tablePrefix: options.tablePrefix ?? DEFAULT_TABLE_PREFIX,
    schema: "verify",
    readOnly: true,
  });
  try {
    return await inspectStoreInstance(store, options);
  } finally {
    await store.close();
  }
}

function formatSessionLine(s: SessionInspectionSummary): string {
  let leasePart = "";
  if (s.owner_node_id) {
    if (s.lease_remaining_ms !== null && s.lease_remaining_ms < 0) {
      leasePart = ` owner=${s.owner_node_id} lease=EXPIRED(${formatDeltaMs(s.lease_remaining_ms)})`;
    } else if (s.lease_remaining_ms !== null) {
      leasePart = ` owner=${s.owner_node_id} lease=${formatDeltaMs(s.lease_remaining_ms)}`;
    } else {
      leasePart = ` owner=${s.owner_node_id}`;
    }
  }
  const pendPart = s.pending_count ? ` pending=${s.pending_count}` : "";
  const subsPart = s.active_subscription_count ? ` subs=${s.active_subscription_count}` : "";
  const rewakePart = s.rewake_remaining ? ` rewake=${s.rewake_remaining}` : "";
  return (
    `${s.session_id} [${s.session_kind}] ${s.lifecycle}/${s.execution_state} ` +
    `send=#${s.send_index} epoch=${s.owner_epoch}${leasePart}${pendPart}${subsPart}${rewakePart}`
  );
}

export function formatInspection(data: Record<string, unknown>): string {
  const st = data.store as Record<string, unknown>;
  const lines: string[] = [
    `power-loop store ${String(st.store_id)} ` +
      `(schema=${String(st.schema_version)} protocol=${String(st.protocol_version)} ` +
      `dialect=${String(st.dialect)} prefix=${JSON.stringify(st.table_prefix)})`,
  ];

  if (data.mode === "session") {
    const s = data.session as SessionInspectionSummary;
    lines.push("");
    lines.push(`Session: ${formatSessionLine(s)}`);
    lines.push(
      `  root=${s.root_session_id} parent=${s.parent_session_id ?? "-"} ` +
        `depth=${s.depth} def=${s.definition_ref || "-"} ` +
        `seq=${s.next_seq} compact_seq=${s.last_compact_seq}`,
    );
    if (s.cancel_seq) {
      lines.push(`  cancel: seq=${s.cancel_seq} reason=${s.cancel_reason ?? "-"}`);
    }
    const usage = data.usage as Record<string, number> | undefined;
    if (usage?.records) {
      lines.push(
        `  usage: calls=${usage.records} prompt=${usage.prompt_tokens} ` +
          `completion=${usage.completion_tokens} total=${usage.total_tokens}`,
      );
    }
    if (s.fold_stats) {
      lines.push(`  fold_stats: ${JSON.stringify(s.fold_stats)}`);
    }

    const subs = s.active_subscriptions ?? [];
    lines.push(`\nActive Subscriptions (${subs.length}):`);
    if (subs.length === 0) {
      lines.push("  (none)");
    }
    for (const sub of subs) {
      const depthRange =
        sub.max_depth == null
          ? `L${String(sub.min_depth)}+`
          : `L${String(sub.min_depth)}..${String(sub.max_depth)}`;
      lines.push(
        `  - ${String(sub.sub_id)} by=${String(sub.subscriber_session_id)} ${depthRange} ` +
          `on=${(sub.events as string[]).join(",")} wake=${String(sub.wake_mode)}(${String(sub.coalesce_seconds)}s) ` +
          `delivery=${String(sub.delivery)} future=${sub.include_future ? "on" : "off"}`,
      );
    }

    const children = (data.children as SessionInspectionSummary[] | undefined) ?? [];
    if (children.length > 0) {
      lines.push(`\nDirect Children (${children.length}):`);
      children.forEach((child, idx) => {
        const branch = idx === children.length - 1 ? "└─" : "├─";
        lines.push(`  ${branch} ${formatSessionLine(child)}`);
      });
    }

    const timers = (data.timers as Array<Record<string, unknown>> | undefined) ?? [];
    lines.push(`\nTimers (${timers.length}):`);
    if (timers.length === 0) lines.push("  (none)");
    for (const tm of timers) {
      const dueStr = typeof tm.due_in_ms === "number" ? formatDeltaMs(tm.due_in_ms) : "-";
      lines.push(
        `  - ${String(tm.timer_id)} [${String(tm.status)}] due=${dueStr} note=${JSON.stringify(tm.note)}`,
      );
    }

    const pending = (data.pending_inbox as Array<Record<string, unknown>> | undefined) ?? [];
    lines.push(`\nPending Inbox (${pending.length}):`);
    if (pending.length === 0) lines.push("  (none)");
    for (const p of pending) {
      lines.push(
        `  - #${String(p.id)} [${String(p.kind)}/${String(p.priority)}] wake=${String(p.wake)} item_id=${String(p.item_id)}`,
      );
    }

    const msgs = (data.recent_messages as Array<Record<string, unknown>> | undefined) ?? [];
    lines.push(`\nRecent Messages (${msgs.length}):`);
    if (msgs.length === 0) lines.push("  (none)");
    for (const m of msgs) {
      lines.push(
        `  - seq=${String(m.seq)} send=#${String(m.send_index)} ${String(m.role)}(${String(m.state)}): ${String(m.preview)}`,
      );
    }
    return lines.join("\n");
  }

  // Overview rendering
  const counts = data.counts as {
    sessions: { total: number; open: number; running: number; queued: number; closed: number };
    pending_inbox: number;
    armed_timers: number;
    messages: number;
  };
  const sc = counts.sessions;
  lines.push(
    `Summary: sessions=${sc.total} (open=${sc.open}, running=${sc.running}, ` +
      `queued=${sc.queued}, closed=${sc.closed}) | ` +
      `pending_inbox=${counts.pending_inbox} | armed_timers=${counts.armed_timers} | ` +
      `messages=${counts.messages}`,
  );

  const sessions = (data.sessions as SessionInspectionSummary[] | undefined) ?? [];
  lines.push(`\nSessions (${sessions.length} shown):`);
  if (sessions.length === 0) {
    lines.push("  (none)");
  } else {
    const byId = new Map(sessions.map((s) => [s.session_id, s]));
    const childrenMap = new Map<string, SessionInspectionSummary[]>();
    const roots: SessionInspectionSummary[] = [];
    for (const s of sessions) {
      if (s.parent_session_id && byId.has(s.parent_session_id)) {
        const list = childrenMap.get(s.parent_session_id) ?? [];
        list.push(s);
        childrenMap.set(s.parent_session_id, list);
      } else {
        roots.push(s);
      }
    }
    const renderTree = (node: SessionInspectionSummary, prefix: string, isLast: boolean, isRoot: boolean) => {
      let nextPrefix: string;
      if (isRoot) {
        lines.push(`  ${formatSessionLine(node)}`);
        nextPrefix = "  ";
      } else {
        const connector = isLast ? "└─ " : "├─ ";
        lines.push(`${prefix}${connector}${formatSessionLine(node)}`);
        nextPrefix = prefix + (isLast ? "   " : "│  ");
      }
      const kids = childrenMap.get(node.session_id) ?? [];
      for (let idx = 0; idx < kids.length; idx += 1) {
        renderTree(kids[idx]!, nextPrefix, idx === kids.length - 1, false);
      }
    };
    for (let idx = 0; idx < roots.length; idx += 1) {
      renderTree(roots[idx]!, "  ", idx === roots.length - 1, true);
    }
  }

  const timers = (data.active_timers as Array<Record<string, unknown>> | undefined) ?? [];
  lines.push(`\nArmed Timers (${timers.length}):`);
  if (timers.length === 0) lines.push("  (none)");
  for (const tm of timers) {
    const dueStr = typeof tm.due_in_ms === "number" ? formatDeltaMs(tm.due_in_ms) : "-";
    lines.push(
      `  - ${String(tm.timer_id)} session=${String(tm.session_id)} [${String(tm.status)}] due=${dueStr} note=${JSON.stringify(tm.note)}`,
    );
  }

  const pending = (data.pending_inbox as Array<Record<string, unknown>> | undefined) ?? [];
  lines.push(`\nPending Inbox (${pending.length} shown):`);
  if (pending.length === 0) lines.push("  (none)");
  for (const p of pending) {
    lines.push(
      `  - #${String(p.id)} session=${String(p.session_id)} [${String(p.kind)}/${String(p.priority)}] wake=${String(p.wake)} item_id=${String(p.item_id)}`,
    );
  }

  return lines.join("\n");
}

const USAGE = `Usage: power-loop inspect <dsn_or_sqlite_path> [options]

Options:
  --prefix <prefix>   Table prefix (default: pl_)
  --session <id>      Inspect a single session_id in detail
  --include-closed    Include closed sessions in overview
  --limit <n>         Max sessions to display (default: 50)
  --messages <n>      Recent messages in --session mode (default: 10)
  --json              Output structured JSON
  -h, --help          Show help
`;

export async function runCli(
  argv: string[],
  io: { stdout?: (s: string) => void; stderr?: (s: string) => void } = {},
): Promise<number> {
  const stdout = io.stdout ?? ((s: string) => process.stdout.write(`${s}\n`));
  const stderr = io.stderr ?? ((s: string) => process.stderr.write(`${s}\n`));

  if (argv.length === 0 || argv.includes("-h") || argv.includes("--help")) {
    stdout(USAGE.trimEnd());
    return 0;
  }

  const [command, ...rest] = argv;
  if (command !== "inspect") {
    stderr(`error: unknown command '${command}'\n${USAGE}`);
    return 2;
  }

  let parsed: ReturnType<typeof parseArgs>;
  try {
    parsed = parseArgs({
      args: rest,
      allowPositionals: true,
      options: {
        prefix: { type: "string", default: DEFAULT_TABLE_PREFIX },
        session: { type: "string" },
        "include-closed": { type: "boolean", default: false },
        limit: { type: "string", default: "50" },
        messages: { type: "string", default: "10" },
        json: { type: "boolean", default: false },
      },
    });
  } catch (err) {
    stderr(`error: ${err instanceof Error ? err.message : String(err)}`);
    return 2;
  }

  const dsn = parsed.positionals[0];
  if (!dsn) {
    stderr(`error: missing <dsn_or_sqlite_path>\n${USAGE}`);
    return 2;
  }
  const rawLimit = String(parsed.values.limit ?? "50").trim();
  const rawMessages = String(parsed.values.messages ?? "10").trim();
  const limit = /^\d+$/.test(rawLimit) ? Number.parseInt(rawLimit, 10) : Number.NaN;
  const messagesLimit = /^\d+$/.test(rawMessages) ? Number.parseInt(rawMessages, 10) : Number.NaN;
  if (
    !Number.isSafeInteger(limit) ||
    limit < 1 ||
    !Number.isSafeInteger(messagesLimit) ||
    messagesLimit < 0
  ) {
    stderr("error: --limit must be >= 1 and --messages must be >= 0");
    return 2;
  }

  try {
    const data = await inspectStore(dsn, {
      tablePrefix: String(parsed.values.prefix ?? DEFAULT_TABLE_PREFIX),
      sessionId: typeof parsed.values.session === "string" ? parsed.values.session : null,
      includeClosed: Boolean(parsed.values["include-closed"]),
      limit,
      messagesLimit,
    });
    stdout(parsed.values.json ? JSON.stringify(data, null, 2) : formatInspection(data));
    return 0;
  } catch (err) {
    stderr(`error: ${err instanceof Error ? err.message : String(err)}`);
    return 1;
  }
}

function isExecutedDirectly(): boolean {
  const entry = process.argv[1];
  if (!entry) return false;
  try {
    return fs.realpathSync(fileURLToPath(import.meta.url)) === fs.realpathSync(path.resolve(entry));
  } catch {
    return fileURLToPath(import.meta.url) === path.resolve(entry);
  }
}

if (isExecutedDirectly()) {
  runCli(process.argv.slice(2))
    .then((code) => {
      process.exitCode = code;
    })
    .catch((err) => {
      process.stderr.write(`error: ${err instanceof Error ? err.message : String(err)}\n`);
      process.exitCode = 1;
    });
}
