import { validateRuntimeDescriptor } from "../canonical/descriptors.js";
import { SessionBusy } from "../canonical/errors.js";
import { descriptorHash } from "../canonical/hashes.js";
import { canonicalJson } from "../canonical/json.js";
import { shiftSubscriptionsForDepthChange } from "../runtime/event_subscriptions.js";
import { asInt, asNullableInt, nowSql, type Row, type SqlParam, type Transaction } from "./db.js";
import { batchLimit, deleteBatch } from "./retention.js";
import type { SessionStore } from "./session_store.js";

class CloseTreeChanged extends Error {
  constructor() {
    super("session tree changed concurrently");
    this.name = "CloseTreeChanged";
  }
}

export async function isSessionBusy(
  store: SessionStore,
  tx: Transaction,
  sessionId: string,
  stateRow?: Row | null,
): Promise<boolean> {
  const state =
    stateRow !== undefined
      ? stateRow
      : await tx.fetchone(`SELECT * FROM ${store.t.sessions} WHERE session_id=?`, [sessionId]);
  if (state) {
    const leaseUntil = asNullableInt(state.owner_lease_until_ms);
    if (
      String(state.execution_state) !== "idle" ||
      state.pending_tool_seq != null ||
      asInt(state.wake_pending_count) > 0 ||
      (state.owner_node_id != null && leaseUntil !== null && leaseUntil > Date.now())
    ) {
      return true;
    }
  }
  const waiting = await tx.fetchone(
    `SELECT id FROM ${store.t.follow_up_queue} WHERE session_id=? AND status='waiting_continuation' LIMIT 1`,
    [sessionId],
  );
  return waiting !== null;
}

async function discoverLinkedTree(
  store: SessionStore,
  tx: Transaction,
  seedIds: readonly string[],
  cascade: boolean,
): Promise<Map<string, Row>> {
  const discovered = new Map<string, Row>();
  const pending = [...new Set(seedIds)].sort();
  while (pending.length > 0) {
    const sid = pending.pop()!;
    if (discovered.has(sid)) continue;
    const state = await tx.fetchone(`SELECT * FROM ${store.t.sessions} WHERE session_id=?`, [sid]);
    if (!state) continue;
    discovered.set(sid, { ...state });
    if (cascade) {
      const children = await tx.fetchall(
        `SELECT session_id FROM ${store.t.sessions} WHERE parent_session_id=? AND cancel_propagation='linked' ORDER BY session_id ASC`,
        [sid],
      );
      for (let i = children.length - 1; i >= 0; i--) {
        pending.push(String(children[i]!.session_id));
      }
    }
  }
  return discovered;
}

export async function lockSessionsDeepFirst(
  store: SessionStore,
  tx: Transaction,
  sessionIds: string | readonly string[],
  cascade: boolean,
  options: { stopOnBusy?: boolean; lockUnboundChildren?: boolean } = {},
): Promise<Row[] | null> {
  const stopOnBusy = options.stopOnBusy ?? false;
  const lockUnboundChildren = options.lockUnboundChildren ?? true;
  const seeds = typeof sessionIds === "string" ? [sessionIds] : [...sessionIds];
  const discovered = await discoverLinkedTree(store, tx, seeds, cascade);
  if (discovered.size === 0) return [];

  if (stopOnBusy) {
    for (const [sid, row] of discovered.entries()) {
      if (await isSessionBusy(store, tx, sid, row)) {
        return null;
      }
    }
  }

  const unboundChildren = new Map<string, Row>();
  if (lockUnboundChildren) {
    const dIds = [...discovered.keys()].sort();
    const ph = dIds.map(() => "?").join(",");
    const directChildren = await tx.fetchall(
      `SELECT * FROM ${store.t.sessions} WHERE parent_session_id IN (${ph}) ORDER BY session_id ASC`,
      dIds,
    );
    let frontier: string[] = [];
    for (const ch of directChildren) {
      const chSid = String(ch.session_id);
      if (!discovered.has(chSid)) {
        if (cascade && String(ch.cancel_propagation) === "linked") {
          throw new CloseTreeChanged();
        }
        unboundChildren.set(chSid, { ...ch });
        frontier.push(chSid);
      }
    }
    // Also lock all surviving descendants of unbound children in the same deep-first pass so
    // re-rooting grandchildren in deleteSessions never acquires out-of-order locks (AB-BA deadlock).
    while (frontier.length > 0) {
      const fIds = [...frontier].sort();
      const fPh = fIds.map(() => "?").join(",");
      const subRows = await tx.fetchall(
        `SELECT * FROM ${store.t.sessions} WHERE parent_session_id IN (${fPh}) ORDER BY session_id ASC`,
        fIds,
      );
      frontier = [];
      for (const sr of subRows) {
        const sSid = String(sr.session_id);
        if (!discovered.has(sSid) && !unboundChildren.has(sSid)) {
          unboundChildren.set(sSid, { ...sr });
          frontier.push(sSid);
        }
      }
    }
  }

  const allToLock = new Map<string, Row>([...discovered, ...unboundChildren]);
  const byDepth = new Map<number, string[]>();
  for (const [sid, row] of allToLock.entries()) {
    const d = asInt(row.depth);
    const list = byDepth.get(d) ?? [];
    list.push(sid);
    byDepth.set(d, list);
  }

  const suffix = store.db.dialect === "sqlite" ? "" : " FOR UPDATE";
  const locked = new Map<string, Row>();
  const depths = [...byDepth.keys()].sort((a, b) => b - a);
  for (const dVal of depths) {
    const lvlIds = byDepth.get(dVal)!.sort();
    const ph = lvlIds.map(() => "?").join(",");
    const lvlRows = await tx.fetchall(
      `SELECT * FROM ${store.t.sessions} WHERE session_id IN (${ph}) ORDER BY session_id ASC${suffix}`,
      lvlIds,
    );
    for (const st of lvlRows) {
      locked.set(String(st.session_id), { ...st });
    }
  }

  if (locked.size !== allToLock.size) {
    throw new CloseTreeChanged();
  }
  for (const sid of allToLock.keys()) {
    if (!locked.has(sid)) throw new CloseTreeChanged();
  }

  if ((cascade || lockUnboundChildren) && locked.size > 0) {
    for (const [sid, row] of locked.entries()) {
      const orig = allToLock.get(sid)!;
      if (
        asInt(row.depth) !== asInt(orig.depth) ||
        (row.parent_session_id ?? null) !== (orig.parent_session_id ?? null) ||
        String(row.cancel_propagation) !== String(orig.cancel_propagation)
      ) {
        throw new CloseTreeChanged();
      }
    }
    if (cascade) {
      const reachable = new Set<string>(seeds.filter((s) => discovered.has(s)));
      let grew = true;
      while (grew) {
        grew = false;
        for (const sid of discovered.keys()) {
          if (reachable.has(sid)) continue;
          const row = locked.get(sid)!;
          const parentSid = row.parent_session_id == null ? null : String(row.parent_session_id);
          if (parentSid && reachable.has(parentSid) && String(row.cancel_propagation) === "linked") {
            reachable.add(sid);
            grew = true;
          }
        }
      }
      if (reachable.size !== discovered.size) {
        throw new CloseTreeChanged();
      }
    }
    const checkIds = lockUnboundChildren ? [...allToLock.keys()].sort() : [...discovered.keys()].sort();
    const ph = checkIds.map(() => "?").join(",");
    const recheckSql = lockUnboundChildren
      ? `SELECT session_id,parent_session_id,cancel_propagation FROM ${store.t.sessions} WHERE parent_session_id IN (${ph})`
      : `SELECT session_id,parent_session_id,cancel_propagation FROM ${store.t.sessions} WHERE parent_session_id IN (${ph}) AND cancel_propagation='linked'`;
    const recheck = await tx.fetchall(recheckSql, checkIds);
    for (const r of recheck) {
      const rSid = String(r.session_id);
      if (!locked.has(rSid)) throw new CloseTreeChanged();
      const rParent = r.parent_session_id == null ? null : String(r.parent_session_id);
      if (
        cascade &&
        rParent !== null &&
        discovered.has(rParent) &&
        String(r.cancel_propagation) === "linked" &&
        !discovered.has(rSid)
      ) {
        throw new CloseTreeChanged();
      }
    }
  }

  return [...discovered.keys()]
    .map((sid) => locked.get(sid)!)
    .sort((a, b) => {
      const da = asInt(a.depth);
      const db = asInt(b.depth);
      if (da !== db) return da - db;
      const sa = String(a.session_id);
      const sb = String(b.session_id);
      return sa < sb ? -1 : sa > sb ? 1 : 0;
    });
}

function stripRewakeFromRouteJson(rawRoute: unknown): { changed: boolean; nextJson: string | null } {
  if (typeof rawRoute !== "string" || !rawRoute) return { changed: false, nextJson: null };
  try {
    const route = JSON.parse(rawRoute) as Record<string, unknown>;
    if (!route || typeof route !== "object" || Array.isArray(route)) {
      return { changed: false, nextJson: null };
    }
    let changed = false;
    for (const k of [
      "rewake_quota",
      "last_outbound_msg_seq",
      "last_outbound_msg_id",
      "last_inbound_parent_msg_seq",
    ]) {
      if (Object.hasOwn(route, k)) {
        delete route[k];
        changed = true;
      }
    }
    return changed ? { changed: true, nextJson: canonicalJson(route) } : { changed: false, nextJson: null };
  } catch {
    return { changed: false, nextJson: null };
  }
}

export async function markClosing(store: SessionStore, tx: Transaction, row: Row): Promise<number> {
  const now = Date.now();
  const sid = String(row.session_id);
  const stripped = stripRewakeFromRouteJson(row.result_route_json);
  if (String(row.lifecycle) === "closed") {
    if (stripped.changed) {
      await tx.execute(`UPDATE ${store.t.sessions} SET result_route_json=?,updated_at=? WHERE session_id=?`, [
        stripped.nextJson,
        now,
        sid,
      ]);
    }
    return 0;
  }
  const changed = stripped.changed
    ? await tx.execute(
        `UPDATE ${store.t.sessions} SET lifecycle='closing',pending_count=0,pending_bytes=0,result_route_json=?,updated_at=? ` +
          "WHERE session_id=? AND lifecycle IN ('open','suspended')",
        [stripped.nextJson, now, sid],
      )
    : await tx.execute(
        `UPDATE ${store.t.sessions} SET lifecycle='closing',pending_count=0,pending_bytes=0,updated_at=? ` +
          "WHERE session_id=? AND lifecycle IN ('open','suspended')",
        [now, sid],
      );
  if (changed > 0 && asInt(row.pending_count) > 0) {
    await tx.execute(
      `UPDATE ${store.t.follow_up_queue} SET status='void',terminal_status='cancelled',` +
        "cancel_by='removed',error_code='session_closed',completed_at=? " +
        "WHERE session_id=? AND status='pending'",
      [now, sid],
    );
  }
  if (changed > 0) {
    await store.cancelSessionTimersTx(tx, [sid], { keepAfterDelivery: false });
  }
  return changed;
}

export async function closeIfIdle(
  store: SessionStore,
  sessionIds: readonly string[],
  options: { cascade?: boolean; limit?: number; resourceGuard?: (sids: string[]) => boolean } = {},
): Promise<"closed" | "busy" | "cleanup_pending"> {
  let remaining = batchLimit(options.limit ?? 1000);
  const cascade = options.cascade ?? true;
  const seeds = [...new Set(sessionIds)].sort();
  for (let attempt = 0; attempt < 8; attempt++) {
    try {
      return await store.db.transaction(async (tx) => {
        const rows = await lockSessionsDeepFirst(store, tx, seeds, cascade, {
          stopOnBusy: true,
          lockUnboundChildren: false,
        });
        if (rows === null) return "busy";
        for (const row of rows) {
          if (await isSessionBusy(store, tx, String(row.session_id), row)) {
            return "busy";
          }
        }
        if (options.resourceGuard && !options.resourceGuard(rows.map((r) => String(r.session_id)))) {
          return "busy";
        }
        for (const row of rows) {
          const lc = String(row.lifecycle);
          if (lc === "closed") {
            await markClosing(store, tx, row);
            continue;
          }
          if (lc !== "open" && lc !== "suspended") continue;
          if (remaining <= 0) return "cleanup_pending";
          remaining -= await markClosing(store, tx, row);
        }
        return "closed";
      });
    } catch (err) {
      if (err instanceof CloseTreeChanged) continue;
      throw err;
    }
  }
  return "busy";
}

const SESSION_TABLE_KEYS: readonly [string, readonly string[]][] = [
  ["follow_up_queue", ["id"]],
  ["project_messages", ["id"]],
  ["session_runtime_state", ["state_key"]],
  ["messages", ["id"]],
];

export async function deleteSessions(
  store: SessionStore,
  sessionId: string | readonly string[],
  options: { cascade?: boolean; limit?: number; resourceGuard?: (sids: string[]) => boolean } = {},
): Promise<string[]> {
  let remaining = batchLimit(options.limit ?? 1000);
  const cascade = options.cascade ?? true;
  const deleted: string[] = [];

  for (let attempt = 0; attempt < 8; attempt++) {
    try {
      return await store.db.transaction(async (tx) => {
        const rows = await lockSessionsDeepFirst(store, tx, sessionId, cascade, {
          stopOnBusy: true,
          lockUnboundChildren: true,
        });
        if (rows === null) {
          throw new SessionBusy("session or descendant has unfinished work");
        }
        for (const row of rows) {
          if (await isSessionBusy(store, tx, String(row.session_id), row)) {
            throw new SessionBusy("session or descendant has unfinished work");
          }
        }
        if (options.resourceGuard && !options.resourceGuard(rows.map((r) => String(r.session_id)))) {
          throw new SessionBusy("session resources still in use");
        }
        for (const row of rows) {
          const lc = String(row.lifecycle);
          if (lc === "open" || lc === "suspended") {
            if (remaining <= 0) return deleted;
            remaining -= await markClosing(store, tx, row);
          }
        }
        const deletedSet = new Set(rows.map((r) => String(r.session_id)));
        const now = nowSql(store.db.dialect);
        const cleanDescriptorForReroot = (
          rawJson: unknown,
          allowedSubscribers: ReadonlySet<string>,
          depthShift: number,
          newNodeDepth: number,
          newRootSid: string,
        ): { changed: boolean; json: string; hash: string } | null => {
          if (typeof rawJson !== "string" || !rawJson) return null;
          try {
            const desc = validateRuntimeDescriptor(JSON.parse(rawJson) as Record<string, unknown>);
            const nextCfg = { ...desc.config };
            let changed = false;
            if (Array.isArray(desc.config?.event_subscriptions)) {
              const shifted = shiftSubscriptionsForDepthChange(desc.config.event_subscriptions, {
                allowedSubscribers,
                movedSubscribers: allowedSubscribers,
                depthDelta: -depthShift,
                newNodeDepth,
                newRootSid,
              });
              if (shifted.changed) {
                if (shifted.subs.length > 0) nextCfg.event_subscriptions = shifted.subs;
                else delete nextCfg.event_subscriptions;
                changed = true;
              }
            }
            if (
              depthShift > 0 &&
              typeof nextCfg.agent_depth === "number" &&
              Number.isInteger(nextCfg.agent_depth)
            ) {
              const shifted = Math.max(0, nextCfg.agent_depth - depthShift);
              if (shifted !== nextCfg.agent_depth) {
                nextCfg.agent_depth = shifted;
                changed = true;
              }
            }
            if (!changed) return null;
            const nextDesc = validateRuntimeDescriptor({ ...desc, config: nextCfg });
            return { changed: true, json: canonicalJson(nextDesc), hash: descriptorHash(nextDesc) };
          } catch {
            return null;
          }
        };
        const routeTargetsOutsideSubtree = (
          rawRoute: unknown,
          allowedTargets: ReadonlySet<string>,
        ): boolean => {
          if (typeof rawRoute !== "string" || !rawRoute) return false;
          try {
            const route = JSON.parse(rawRoute) as Record<string, unknown>;
            const rtTarget = route.target as { session_id?: unknown } | undefined;
            const targetSid =
              typeof rtTarget?.session_id === "string"
                ? rtTarget.session_id
                : typeof route.target_session_id === "string"
                  ? route.target_session_id
                  : null;
            if (targetSid !== null && (!allowedTargets.has(targetSid) || deletedSet.has(targetSid))) {
              return true;
            }
          } catch {
            // ignore
          }
          return false;
        };

        for (let i = rows.length - 1; i >= 0; i--) {
          const row = rows[i]!;
          const sid = String(row.session_id);
          if (remaining <= 0) break;
          if (cascade) {
            const linkedLeft = await tx.fetchone(
              `SELECT session_id FROM ${store.t.sessions} WHERE parent_session_id=? AND cancel_propagation='linked' LIMIT 1`,
              [sid],
            );
            if (linkedLeft) continue;
          }
          for (const [suffixName, keys] of SESSION_TABLE_KEYS) {
            remaining -= await deleteBatch(
              tx,
              `${store.tablePrefix}${suffixName}`,
              keys,
              "session_id=?",
              [sid] as SqlParam[],
              remaining,
            );
            if (remaining <= 0) return deleted;
          }
          const children = await tx.fetchall(
            `SELECT session_id,root_session_id,depth,descriptor_json,next_descriptor_json,result_route_json ` +
              `FROM ${store.t.sessions} WHERE parent_session_id=? ORDER BY session_id ASC LIMIT ?`,
            [sid, remaining],
          );
          for (const child of children) {
            const childSid = String(child.session_id);
            const oldDepth = asInt(child.depth);
            // Detached child becomes root (depth=0): preserve its own seed rules & shift depths (Design 290 P0-2).
            const rootSelfSubs = new Set<string>([childSid]);
            const descUpd = cleanDescriptorForReroot(
              child.descriptor_json,
              rootSelfSubs,
              oldDepth,
              0,
              childSid,
            );
            const nextDescUpd = cleanDescriptorForReroot(
              child.next_descriptor_json,
              rootSelfSubs,
              oldDepth,
              0,
              childSid,
            );
            const clearRoute = child.result_route_json != null && String(child.result_route_json).length > 0;
            const sets: string[] = [
              "parent_session_id=NULL",
              "root_session_id=?",
              "depth=0",
              `updated_at=${now}`,
            ];
            const params: SqlParam[] = [childSid];
            if (descUpd) {
              sets.push("descriptor_json=?", "descriptor_hash=?");
              params.push(descUpd.json, descUpd.hash);
            }
            if (nextDescUpd) {
              sets.push("next_descriptor_json=?", "next_descriptor_hash=?");
              params.push(nextDescUpd.json, nextDescUpd.hash);
            }
            if (clearRoute) {
              sets.push("result_route_json=NULL");
            }
            params.push(childSid);
            remaining -= await tx.execute(
              `UPDATE ${store.t.sessions} SET ${sets.join(",")} WHERE session_id=?`,
              params,
            );

            // Re-root all surviving descendants under this new root (already locked deep-first above).
            const descList: { row: Row; newDepth: number; ancestors: Set<string> }[] = [];
            const subtreeSids = new Set<string>([childSid]);
            const bfs: { sid: string; depth: number; ancestors: Set<string> }[] = [
              { sid: childSid, depth: 0, ancestors: new Set<string>() },
            ];
            while (bfs.length > 0) {
              const cur = bfs.shift()!;
              const dRows = await tx.fetchall(
                `SELECT session_id,parent_session_id,depth,descriptor_json,next_descriptor_json,result_route_json ` +
                  `FROM ${store.t.sessions} WHERE parent_session_id=? ORDER BY session_id ASC`,
                [cur.sid],
              );
              for (const dRow of dRows) {
                const dSid = String(dRow.session_id);
                if (subtreeSids.has(dSid) || deletedSet.has(dSid)) continue;
                subtreeSids.add(dSid);
                const dAncestors = new Set<string>(cur.ancestors);
                dAncestors.add(cur.sid);
                const newDepth = cur.depth + 1;
                descList.push({ row: dRow, newDepth, ancestors: dAncestors });
                bfs.push({ sid: dSid, depth: newDepth, ancestors: dAncestors });
              }
            }
            for (const item of descList) {
              const dSid = String(item.row.session_id);
              const allowedForD = new Set<string>(item.ancestors);
              allowedForD.add(dSid);
              const dDescUpd = cleanDescriptorForReroot(
                item.row.descriptor_json,
                allowedForD,
                oldDepth,
                item.newDepth,
                childSid,
              );
              const dNextDescUpd = cleanDescriptorForReroot(
                item.row.next_descriptor_json,
                allowedForD,
                oldDepth,
                item.newDepth,
                childSid,
              );
              const dClearRoute = routeTargetsOutsideSubtree(item.row.result_route_json, subtreeSids);
              const dSets: string[] = ["root_session_id=?", "depth=?", `updated_at=${now}`];
              const dParams: SqlParam[] = [childSid, item.newDepth];
              if (dDescUpd) {
                dSets.push("descriptor_json=?", "descriptor_hash=?");
                dParams.push(dDescUpd.json, dDescUpd.hash);
              }
              if (dNextDescUpd) {
                dSets.push("next_descriptor_json=?", "next_descriptor_hash=?");
                dParams.push(dNextDescUpd.json, dNextDescUpd.hash);
              }
              if (dClearRoute) {
                dSets.push("result_route_json=NULL");
              }
              dParams.push(dSid);
              await tx.execute(
                `UPDATE ${store.t.sessions} SET ${dSets.join(",")} WHERE session_id=?`,
                dParams,
              );
            }
          }
          if (remaining < 1) return deleted;
          const count = await tx.execute(`DELETE FROM ${store.t.sessions} WHERE session_id=?`, [sid]);
          remaining -= count;
          if (count > 0) deleted.push(sid);
        }
        return deleted;
      });
    } catch (err) {
      if (err instanceof CloseTreeChanged) continue;
      throw err;
    }
  }
  throw new SessionBusy("session tree changed concurrently");
}
