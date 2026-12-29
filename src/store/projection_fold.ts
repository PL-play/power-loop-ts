import { randomBytes } from "node:crypto";
import { foldDedupHash } from "../canonical/hashes.js";
import { CHARS_PER_TOKEN, estimateMessageTokens, estimateTextTokens } from "../core/budget.js";

export { CHARS_PER_TOKEN, estimateMessageTokens, estimateTextTokens };
export const FOLD_DEDUP_MAX_KEYS = 512;

export interface FoldStats {
  v: 3;
  sends: number;
  rows: number;
  tokens: number;
  maximum: number;
  compact_to_send: number | null;
  dedup: Record<string, number>;
  revision: string;
  policy?: string;
  store_id?: string;
  invalid?: boolean;
}

export interface ProjectMessageRow {
  id: number | null;
  session_id: string;
  send_index: number;
  kind: "user" | "project" | "compact" | "seed" | "repaired" | string;
  content: Record<string, unknown>;
  rendered_text: string | null;
  source_seq_lo: number | null;
  source_seq_hi: number | null;
  compact_from_send: number | null;
  compact_to_send: number | null;
  completed_through_send_index: number | null;
  projector_version: number;
  representation_kind: string;
  token_estimate: number | null;
  created_at: number;
  /** Transient render-only recency distance (never persisted). */
  recency?: number;
  /** Transient render-only cross-send dedup context (never persisted). */
  renderCtx?: { latestKey: Record<string, number>; hotWindow: number };
}

export function parseFoldStats(raw: string | Record<string, unknown> | null | undefined): FoldStats | null {
  if (raw === null || raw === undefined) return null;
  let parsed: unknown = raw;
  if (typeof raw === "string") {
    try {
      parsed = JSON.parse(raw);
    } catch {
      return null;
    }
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return null;
  return parsed as FoldStats;
}

/** Validate `fold_stats_json` per Spec 04 §2.2 (v=3, not invalid, matching store_id, policy, compact_to_send & integer counters). */
export function isValidFoldStats(
  stats: FoldStats | null | undefined,
  options: { storeId?: string; policy?: string; compactToSend?: number | null } = {},
): stats is FoldStats {
  if (!stats || typeof stats !== "object" || Array.isArray(stats)) return false;
  if (stats.v !== 3 || stats.invalid === true) return false;
  if (options.storeId && stats.store_id !== options.storeId) return false;
  if (options.policy && stats.policy !== options.policy) return false;
  if (
    stats.compact_to_send !== null &&
    stats.compact_to_send !== undefined &&
    (typeof stats.compact_to_send !== "number" ||
      !Number.isInteger(stats.compact_to_send) ||
      stats.compact_to_send < 0)
  ) {
    return false;
  }
  if (options.compactToSend !== undefined) {
    const expectedCompact = options.compactToSend === null ? null : Math.trunc(options.compactToSend);
    const actualCompact = stats.compact_to_send == null ? null : stats.compact_to_send;
    if (actualCompact !== expectedCompact) return false;
  }
  if (!stats.dedup || typeof stats.dedup !== "object" || Array.isArray(stats.dedup)) return false;
  for (const k of ["tokens", "rows", "sends", "maximum"] as const) {
    const val = stats[k];
    if (typeof val !== "number" || !Number.isInteger(val) || val < 0) return false;
  }
  return true;
}

export function updateFoldStats(
  existing: Record<string, unknown> | null | undefined,
  options: {
    sendIndex: number;
    dedupKeys?: readonly unknown[];
    tokenDelta?: number;
    rowDelta?: number;
    compactReset?: boolean;
    maxKeys?: number;
    storeId?: string;
    policy?: string;
  },
): FoldStats {
  const sendIndex = Math.trunc(options.sendIndex);
  const tokenDelta = Math.trunc(options.tokenDelta ?? 0);
  const rowDelta = Math.trunc(options.rowDelta ?? 2);
  const maxKeys = options.maxKeys ?? FOLD_DEDUP_MAX_KEYS;
  const revision = randomBytes(8).toString("hex");

  if (options.compactReset) {
    const out: FoldStats = {
      v: 3,
      sends: 0,
      rows: 0,
      tokens: Math.max(0, tokenDelta),
      maximum: sendIndex,
      compact_to_send: sendIndex,
      dedup: {},
      revision,
    };
    if (options.storeId) out.store_id = options.storeId;
    if (options.policy) out.policy = options.policy;
    return out;
  }

  const hasExisting = existing != null && typeof existing === "object";
  const base = hasExisting ? existing : {};
  let drift = false;
  if (hasExisting) {
    if (base.v !== 3 || base.invalid === true) {
      drift = true;
    }
    if (options.storeId && typeof base.store_id === "string" && base.store_id !== options.storeId) {
      drift = true;
    }
    if (options.policy && typeof base.policy === "string" && base.policy !== options.policy) {
      drift = true;
    }
  }
  const dedup: Record<string, number> = {};
  if (base.dedup && typeof base.dedup === "object" && !Array.isArray(base.dedup)) {
    for (const [k, v] of Object.entries(base.dedup as Record<string, unknown>)) {
      dedup[k] = Math.trunc(Number(v));
    }
  }
  for (const key of options.dedupKeys ?? []) {
    if (key) {
      dedup[foldDedupHash(key)] = sendIndex;
    }
  }
  const entries = Object.entries(dedup);
  if (entries.length > maxKeys) {
    entries.sort((a, b) => (a[1] !== b[1] ? a[1] - b[1] : a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
    const kept = entries.slice(entries.length - maxKeys);
    for (const k of Object.keys(dedup)) delete dedup[k];
    for (const [k, v] of kept) dedup[k] = v;
  }

  const out: FoldStats = {
    v: 3,
    sends: Math.trunc(Number(base.sends ?? 0)) + 1,
    rows: Math.trunc(Number(base.rows ?? 0)) + rowDelta,
    tokens: Math.max(0, Math.trunc(Number(base.tokens ?? 0)) + tokenDelta),
    maximum: Math.max(Math.trunc(Number(base.maximum ?? 0)), sendIndex),
    compact_to_send:
      base.compact_to_send === null || base.compact_to_send === undefined
        ? null
        : Math.trunc(Number(base.compact_to_send)),
    dedup,
    revision,
  };
  if (options.policy ?? typeof base.policy === "string") {
    out.policy = options.policy ?? (base.policy as string);
  }
  if (options.storeId ?? typeof base.store_id === "string") {
    out.store_id = options.storeId ?? (base.store_id as string);
  }
  if (drift) {
    out.invalid = true;
  }
  return out;
}

export function invalidFoldStats(): FoldStats {
  return {
    v: 3,
    sends: 0,
    rows: 0,
    tokens: 0,
    maximum: 0,
    compact_to_send: null,
    dedup: {},
    revision: randomBytes(8).toString("hex"),
    invalid: true,
  };
}

/**
 * Arbitrate multi-row projections per `send_index` (Design 217 §7.3).
 * - Latest `compact` row (highest `(send_index, id)` with `compact_to_send != null`)
 *   sets the cutoff; all non-compact rows with `send_index <= compact_to_send` are skipped.
 * - `seed` rows are kept unless superseded by a strictly newer `repaired` row (`rep.id > seed.id`).
 * - Within a send, `repaired` supersedes `project` (or whole turn when `replace_turn` is true
 *   or `messages` contains a `user` message) ONLY when `rep.id > max(user.id, project.id)`.
 */
export function resolveSendProjections(
  rows: readonly ProjectMessageRow[],
  options: { beforeSendIndex?: number | null } = {},
): { compactRow: ProjectMessageRow | null; bySend: Map<number, ProjectMessageRow[]> } {
  const before = options.beforeSendIndex ?? null;
  const bySendRaw = new Map<number, ProjectMessageRow[]>();
  let compactRow: ProjectMessageRow | null = null;

  for (const row of rows) {
    const si = Math.trunc(row.send_index);
    if (before !== null && si >= before) continue;
    if (row.kind === "compact") {
      if (row.compact_to_send !== null) {
        if (
          compactRow === null ||
          si > compactRow.send_index ||
          (si === compactRow.send_index && (row.id ?? 0) >= (compactRow.id ?? 0))
        ) {
          compactRow = row;
        }
      }
      continue;
    }
    const list = bySendRaw.get(si) ?? [];
    list.push(row);
    bySendRaw.set(si, list);
  }

  const cutoff = compactRow?.compact_to_send != null ? Math.trunc(compactRow.compact_to_send) : -1;
  const resolved = new Map<number, ProjectMessageRow[]>();
  const sortedSends = [...bySendRaw.keys()].sort((a, b) => a - b);

  for (const si of sortedSends) {
    if (si <= cutoff) continue;
    const byKind = new Map<string, ProjectMessageRow>();
    for (const r of bySendRaw.get(si) ?? []) {
      const prev = byKind.get(r.kind);
      if (!prev || (r.id ?? 0) >= (prev.id ?? 0)) {
        byKind.set(r.kind, r);
      }
    }

    const seedRow = byKind.get("seed");
    const uRow = byKind.get("user");
    const pRow = byKind.get("project");
    const repRow = byKind.get("repaired");

    if (seedRow && !(repRow && repRow.id !== null && repRow.id > (seedRow.id ?? 0))) {
      resolved.set(si, [seedRow]);
      continue;
    }

    const maxNormalId = Math.max(uRow?.id ?? 0, pRow?.id ?? 0);
    const useRep =
      repRow !== undefined &&
      ((uRow === undefined && pRow === undefined) ||
        (repRow.id !== null && repRow.id > maxNormalId) ||
        (pRow === undefined && uRow !== undefined && repRow.id === null));

    const selected: ProjectMessageRow[] = [];
    if (useRep && repRow) {
      const repContent = repRow.content && typeof repRow.content === "object" ? repRow.content : {};
      const repMsgs = Array.isArray(repContent.messages) ? repContent.messages : [];
      const replaceTurn =
        Boolean(repContent.replace_turn) ||
        repMsgs.some((m) => m && typeof m === "object" && (m as Record<string, unknown>).role === "user");
      if (!replaceTurn && uRow) {
        selected.push(uRow);
      }
      let effectiveRep = repRow;
      if (!replaceTurn && repMsgs.length === 0 && pRow && repContent.folded_on_400 === true) {
        const pContent = pRow.content && typeof pRow.content === "object" ? pRow.content : {};
        const pFinal = pContent.final_text;
        if (typeof pFinal === "string" && pFinal.trim()) {
          const repText = repRow.rendered_text || String(repContent.text ?? "");
          if (!repText.includes(pFinal.trim())) {
            const mergedText = repText ? `${repText}\n${pFinal.trim()}` : pFinal.trim();
            effectiveRep = {
              ...repRow,
              rendered_text: mergedText,
              content: { ...repContent, text: mergedText },
            };
          }
        }
      }
      selected.push(effectiveRep);
    } else {
      if (uRow) selected.push(uRow);
      if (pRow) selected.push(pRow);
    }

    if (selected.length > 0) {
      resolved.set(si, selected);
    }
  }

  return { compactRow, bySend: resolved };
}
