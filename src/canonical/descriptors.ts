import { CapacityError, RuntimeRequestError } from "./errors.js";
import {
  createInputRef,
  createTargetRef,
  type InputRef,
  identifier,
  PROTOCOL_VERSION,
  type SessionKind,
  type TargetRef,
} from "./identifiers.js";
import { canonicalJson, freezeJson } from "./json.js";

const VALID_KINDS = new Set<SessionKind>(["agent", "workflow_driver", "background"]);
const VALID_CHANNELS = new Set(["activation", "work", "control", "output"] as const);
export type TransportChannel = "activation" | "work" | "control" | "output";

export interface RuntimeDescriptor {
  readonly schema_version: 2;
  readonly kind: SessionKind;
  readonly definition_ref: string;
  readonly model_profile_ref: string | null;
  readonly tool_profile_ref: string;
  readonly hook_profile_ref: string;
  readonly resource_profile_ref: string;
  readonly config: Record<string, unknown>;
  readonly host_context: Record<string, unknown>;
}

export function validateRuntimeDescriptor(raw: Record<string, unknown>): RuntimeDescriptor {
  if (raw.schema_version !== 2 || typeof raw.kind !== "string" || !VALID_KINDS.has(raw.kind as SessionKind)) {
    throw new RuntimeRequestError("definition_unavailable");
  }
  const reqRefs = [raw.definition_ref, raw.tool_profile_ref, raw.hook_profile_ref, raw.resource_profile_ref];
  for (const ref of reqRefs) {
    const valid = identifier(ref, 255);
    if (!valid.endsWith("@215")) {
      throw new RuntimeRequestError("definition_unavailable", valid);
    }
  }
  let modelRef: string | null = null;
  if (raw.model_profile_ref !== null && raw.model_profile_ref !== undefined) {
    modelRef = identifier(raw.model_profile_ref, 255);
    if (!modelRef.endsWith("@215")) {
      throw new RuntimeRequestError("definition_unavailable", modelRef);
    }
  }
  if (raw.config === null || typeof raw.config !== "object" || Array.isArray(raw.config)) {
    throw new RuntimeRequestError("invalid_options", "strict JSON required");
  }
  if (raw.host_context === null || typeof raw.host_context !== "object" || Array.isArray(raw.host_context)) {
    throw new RuntimeRequestError("invalid_options", "strict JSON required");
  }
  return Object.freeze({
    schema_version: 2 as const,
    kind: raw.kind as SessionKind,
    definition_ref: raw.definition_ref as string,
    model_profile_ref: modelRef,
    tool_profile_ref: raw.tool_profile_ref as string,
    hook_profile_ref: raw.hook_profile_ref as string,
    resource_profile_ref: raw.resource_profile_ref as string,
    config: freezeJson(raw.config as Record<string, unknown>),
    host_context: freezeJson(raw.host_context as Record<string, unknown>),
  });
}

export interface TransportPacket {
  readonly protocol_version: number;
  readonly namespace: string;
  readonly message_id: string;
  readonly target: TargetRef;
  readonly channel: TransportChannel;
  readonly input_ref: InputRef | null;
  readonly payload: Record<string, unknown> | null;
}

export function validateTransportPacket(raw: Record<string, unknown>): TransportPacket {
  if (raw.protocol_version !== PROTOCOL_VERSION) {
    throw new RuntimeRequestError("invalid_options", "unsupported message protocol");
  }
  if (
    typeof raw.namespace !== "string" ||
    raw.namespace.length === 0 ||
    typeof raw.channel !== "string" ||
    !VALID_CHANNELS.has(raw.channel as TransportChannel)
  ) {
    throw new RuntimeRequestError("invalid_options", "invalid notification binding");
  }
  const rawTarget = raw.target as Record<string, unknown> | null | undefined;
  if (!rawTarget || typeof rawTarget !== "object") {
    throw new RuntimeRequestError("invalid_options", "invalid target");
  }
  const target = createTargetRef(rawTarget.store_id, rawTarget.session_id);
  const rawInputRef = raw.input_ref as Record<string, unknown> | null | undefined;
  const inputRef = rawInputRef
    ? createInputRef(rawInputRef.store_id, rawInputRef.session_id, rawInputRef.message_id)
    : null;
  const payload =
    raw.payload === undefined || raw.payload === null
      ? null
      : freezeJson(raw.payload as Record<string, unknown>);
  return Object.freeze({
    protocol_version: PROTOCOL_VERSION,
    namespace: raw.namespace,
    message_id: String(raw.message_id ?? ""),
    target,
    channel: raw.channel as TransportChannel,
    input_ref: inputRef,
    payload,
  });
}

export interface SubscriptionSpec {
  readonly namespace: string;
  readonly store_id: string;
  readonly channel: TransportChannel;
  readonly node_id: string;
  readonly session_id?: string | null;
  readonly message_id?: string | null;
}

export class MemorySubscription {
  readonly queue: TransportPacket[] = [];
  readonly maxSize: number;
  closed = false;

  constructor(
    private readonly transport: MemoryMessageTransport,
    readonly binding: SubscriptionSpec,
  ) {
    this.maxSize = binding.channel === "output" ? 256 : 1024;
  }

  matches(packet: TransportPacket): boolean {
    const b = this.binding;
    return (
      b.namespace === packet.namespace &&
      b.store_id === packet.target.store_id &&
      b.channel === packet.channel &&
      (b.session_id == null || b.session_id === packet.target.session_id) &&
      (b.message_id == null || b.message_id === packet.message_id)
    );
  }

  offer(packet: TransportPacket): boolean {
    if (this.closed) return false;
    if (this.queue.length >= this.maxSize) {
      if (this.binding.channel !== "output") return false;
      this.queue.length = 0;
      this.queue.push(
        Object.freeze({
          ...packet,
          message_id: this.binding.message_id || "gap",
          input_ref: null,
          payload: Object.freeze({ kind: "gap" }),
        }),
      );
    }
    this.queue.push(packet);
    return true;
  }

  aclose(): void {
    if (this.closed) return;
    this.closed = true;
    this.queue.length = 0;
    this.transport._remove(this);
  }
}

export class MemoryMessageTransport {
  static readonly MAX_BYTES = 1_048_576;
  static readonly MAX_SUBSCRIPTIONS = 4096;

  private readonly subscriptions = new Set<MemorySubscription>();
  private closed = false;
  private activationCursor = 0;

  _remove(sub: MemorySubscription): void {
    this.subscriptions.delete(sub);
  }

  subscribe(binding: SubscriptionSpec): MemorySubscription {
    if (this.closed) throw new RuntimeRequestError("session_closed");
    if (this.subscriptions.size >= MemoryMessageTransport.MAX_SUBSCRIPTIONS) {
      throw new CapacityError();
    }
    const sub = new MemorySubscription(this, binding);
    this.subscriptions.add(sub);
    return sub;
  }

  publish(packet: TransportPacket): { accepted: boolean } {
    if (this.closed) throw new RuntimeRequestError("session_closed");
    if (Buffer.byteLength(canonicalJson(packet), "utf8") > MemoryMessageTransport.MAX_BYTES) {
      throw new CapacityError();
    }
    let subscribers = [...this.subscriptions].filter((s) => s.matches(packet));
    if (packet.channel === "activation" && subscribers.length > 0) {
      const selected = subscribers[this.activationCursor % subscribers.length]!;
      this.activationCursor += 1;
      subscribers = [selected];
    }
    let accepted = true;
    for (const sub of subscribers) {
      accepted = sub.offer(packet) && accepted;
    }
    return { accepted };
  }

  aclose(): void {
    this.closed = true;
    for (const sub of [...this.subscriptions]) {
      sub.aclose();
    }
  }
}
