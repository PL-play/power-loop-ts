import { createHash } from "node:crypto";
import { PowerLoopError } from "../canonical/errors.js";

export class PricingError extends PowerLoopError {}

const DECIMAL_RE = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;
const ZERO_DECIMAL_RE = /^[+-]?(?:0+(?:\.0*)?|\.0+)(?:[eE][+-]?\d+)?$/;
const CURRENCY_RE = /^[A-Z]{3}$/;

function canonicalizePlain(value: unknown): unknown {
  if (value === null || typeof value === "boolean" || typeof value === "string") return value;
  if (typeof value === "number") {
    if (!Number.isFinite(value)) throw new PricingError("pricing_json_invalid");
    return value;
  }
  if (Array.isArray(value)) {
    return value.map((item) => canonicalizePlain(item));
  }
  if (typeof value === "object") {
    const out: Record<string, unknown> = Object.create(null);
    for (const key of Object.keys(value as Record<string, unknown>).sort()) {
      const v = (value as Record<string, unknown>)[key];
      if (v === undefined) continue;
      out[key] = canonicalizePlain(v);
    }
    return out;
  }
  throw new PricingError("pricing_json_invalid");
}

export function canonicalPricingJson(value: unknown): string {
  try {
    return JSON.stringify(canonicalizePlain(value));
  } catch (err) {
    if (err instanceof PricingError) throw err;
    throw new PricingError("pricing_json_invalid");
  }
}

export function ruleVersion(value: Record<string, unknown>): string {
  return createHash("sha256").update(canonicalPricingJson(value), "utf8").digest("hex");
}

function deepFreeze<T>(value: T): T {
  if (value === null || typeof value !== "object") return value;
  if (Array.isArray(value)) {
    for (const item of value) deepFreeze(item);
    return Object.freeze(value);
  }
  for (const val of Object.values(value as Record<string, unknown>)) {
    deepFreeze(val);
  }
  return Object.freeze(value);
}

export function pricingSnapshot(
  value: Record<string, unknown>,
  options: { maxBytes?: number } = {},
): Readonly<Record<string, unknown>> {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new PricingError("pricing_mapping_required");
  }
  const encoded = canonicalPricingJson(value);
  if (options.maxBytes !== undefined && Buffer.byteLength(encoded, "utf8") > options.maxBytes) {
    throw new PricingError("billing_receipt_raw_too_large");
  }
  return deepFreeze(JSON.parse(encoded) as Record<string, unknown>);
}

function normalizeDecimalAmount(raw: string | number | bigint): string {
  if (typeof raw === "bigint") {
    if (raw < 0n) throw new PricingError("pricing_amount_invalid");
    return raw.toString();
  }
  if (typeof raw === "number") {
    if (!Number.isFinite(raw) || raw < 0) throw new PricingError("pricing_amount_invalid");
    return String(raw);
  }
  if (typeof raw !== "string") throw new PricingError("pricing_amount_invalid");
  const trimmed = raw.trim();
  if (!trimmed || trimmed.length > 128 || !DECIMAL_RE.test(trimmed)) {
    throw new PricingError("pricing_amount_invalid");
  }
  if (trimmed.startsWith("-")) {
    // Only allow exact zero (-0, -0.0, -.0, -0e5); reject any non-zero negative including underflow like -1e-400.
    if (!ZERO_DECIMAL_RE.test(trimmed)) {
      throw new PricingError("pricing_amount_invalid");
    }
    return "0";
  }
  return trimmed.startsWith("+") ? trimmed.slice(1) : trimmed;
}

export class Money {
  readonly amount: string;
  readonly currency: string;

  constructor(amount: string | number | bigint, currency: string) {
    this.amount = normalizeDecimalAmount(amount);
    if (typeof currency !== "string" || !CURRENCY_RE.test(currency)) {
      throw new PricingError("pricing_currency_invalid");
    }
    this.currency = currency;
    Object.freeze(this);
  }

  isZero(): boolean {
    return ZERO_DECIMAL_RE.test(this.amount);
  }

  toDict(): { amount: string; currency: string } {
    return { amount: this.amount, currency: this.currency };
  }
}

export class PricedCall {
  readonly name: string;
  readonly arguments: Readonly<Record<string, unknown>>;
  readonly role: string;
  readonly modelBinding: Readonly<Record<string, unknown>>;

  constructor(init: {
    name: string;
    arguments: Record<string, unknown>;
    role: string;
    modelBinding?: Record<string, unknown>;
  }) {
    if (!init.name || !init.role) {
      throw new PricingError("priced_call_identity_missing");
    }
    this.name = init.name;
    this.role = init.role;
    this.arguments = pricingSnapshot(init.arguments);
    this.modelBinding = pricingSnapshot(init.modelBinding ?? {});
    Object.freeze(this);
  }
}

export class Estimate {
  readonly maximum: Money | null;
  readonly bounds: Readonly<Record<string, unknown>>;

  constructor(maximum: Money | null, bounds: Record<string, unknown>) {
    if (maximum !== null && !(maximum instanceof Money)) {
      throw new PricingError("pricing_maximum_invalid");
    }
    this.maximum = maximum;
    this.bounds = pricingSnapshot(bounds);
    Object.freeze(this);
  }
}

export class BillingReceipt {
  readonly units: Readonly<Record<string, unknown>>;
  readonly providerAmount: Money | null;
  readonly providerRequestId: string | null;
  readonly raw: Readonly<Record<string, unknown>>;

  constructor(
    init: {
      units?: Record<string, unknown>;
      providerAmount?: Money | null;
      providerRequestId?: string | null;
      raw?: Record<string, unknown>;
    } = {},
  ) {
    if (
      init.providerAmount !== undefined &&
      init.providerAmount !== null &&
      !(init.providerAmount instanceof Money)
    ) {
      throw new PricingError("billing_provider_amount_invalid");
    }
    if (
      init.providerRequestId !== undefined &&
      init.providerRequestId !== null &&
      (typeof init.providerRequestId !== "string" || !init.providerRequestId)
    ) {
      throw new PricingError("billing_provider_request_id_invalid");
    }
    this.units = pricingSnapshot(init.units ?? {});
    this.providerAmount = init.providerAmount ?? null;
    this.providerRequestId = init.providerRequestId ?? null;
    this.raw = pricingSnapshot(init.raw ?? {}, { maxBytes: 8192 });
    Object.freeze(this);
  }

  toDict(): {
    units: Record<string, unknown>;
    provider_amount: { amount: string; currency: string } | null;
    provider_request_id: string | null;
    raw: Record<string, unknown>;
  } {
    return {
      units: JSON.parse(canonicalPricingJson(this.units)) as Record<string, unknown>,
      provider_amount: this.providerAmount ? this.providerAmount.toDict() : null,
      provider_request_id: this.providerRequestId,
      raw: JSON.parse(canonicalPricingJson(this.raw)) as Record<string, unknown>,
    };
  }

  static fromDict(value: unknown): BillingReceipt {
    if (!value || typeof value !== "object" || Array.isArray(value)) {
      throw new PricingError("billing_receipt_invalid");
    }
    const obj = value as Record<string, unknown>;
    const keys = Object.keys(obj).sort();
    const expected = ["provider_amount", "provider_request_id", "raw", "units"];
    if (keys.length !== expected.length || !keys.every((k, i) => k === expected[i])) {
      throw new PricingError("billing_receipt_invalid");
    }
    let amount: Money | null = null;
    if (obj.provider_amount !== null) {
      if (
        !obj.provider_amount ||
        typeof obj.provider_amount !== "object" ||
        Array.isArray(obj.provider_amount)
      ) {
        throw new PricingError("billing_receipt_amount_invalid");
      }
      const a = obj.provider_amount as Record<string, unknown>;
      const aKeys = Object.keys(a).sort();
      if (
        aKeys.length !== 2 ||
        aKeys[0] !== "amount" ||
        aKeys[1] !== "currency" ||
        typeof a.amount !== "string" ||
        typeof a.currency !== "string"
      ) {
        throw new PricingError("billing_receipt_amount_invalid");
      }
      amount = new Money(a.amount, a.currency);
    }
    return new BillingReceipt({
      units: obj.units as Record<string, unknown>,
      providerAmount: amount,
      providerRequestId: obj.provider_request_id as string | null,
      raw: obj.raw as Record<string, unknown>,
    });
  }
}

export type ChargeQuality = "exact" | "provider_reported" | "rule_estimated" | "free";
const VALID_QUALITIES = new Set<string>(["exact", "provider_reported", "rule_estimated", "free"]);

export class Charge {
  readonly amount: Money;
  readonly quality: ChargeQuality;
  readonly units: Readonly<Record<string, unknown>>;
  readonly ruleId: string;
  readonly ruleVersion: string;

  constructor(init: {
    amount: Money;
    quality: ChargeQuality;
    units: Record<string, unknown>;
    ruleId: string;
    ruleVersion: string;
  }) {
    if (!(init.amount instanceof Money)) {
      throw new PricingError("billing_charge_amount_invalid");
    }
    if (!VALID_QUALITIES.has(init.quality)) {
      throw new PricingError("billing_quality_invalid");
    }
    if (init.quality === "free" && !init.amount.isZero()) {
      throw new PricingError("billing_free_amount_nonzero");
    }
    if (!init.ruleId || !init.ruleVersion) {
      throw new PricingError("billing_rule_identity_missing");
    }
    this.amount = init.amount;
    this.quality = init.quality;
    this.units = pricingSnapshot(init.units);
    this.ruleId = init.ruleId;
    this.ruleVersion = init.ruleVersion;
    Object.freeze(this);
  }
}

export interface PricingSpec {
  readonly ruleId: string;
  version(): string;
  estimate(call: PricedCall): Estimate;
  settle(call: PricedCall, receipt: BillingReceipt | null, error: unknown): Charge;
}

export function isPricingSpec(value: unknown): value is PricingSpec {
  if (!value || typeof value !== "object") return false;
  const v = value as Record<string, unknown>;
  return (
    typeof v.ruleId === "string" &&
    typeof v.version === "function" &&
    typeof v.estimate === "function" &&
    typeof v.settle === "function"
  );
}

export class Free implements PricingSpec {
  readonly ruleId = "free";
  readonly reason: string;
  readonly currency: string;

  constructor(reason: string, currency = "CNY") {
    if (typeof reason !== "string" || !reason.trim()) {
      throw new PricingError("pricing_free_reason_missing");
    }
    new Money(0, currency);
    this.reason = reason;
    this.currency = currency;
    Object.freeze(this);
  }

  version(): string {
    return ruleVersion({ preset: "free", reason: this.reason, currency: this.currency });
  }

  estimate(_call: PricedCall): Estimate {
    return new Estimate(new Money(0, this.currency), { calls: 1 });
  }

  settle(_call: PricedCall, receipt: BillingReceipt | null, _error: unknown): Charge {
    if (receipt?.providerAmount && !receipt.providerAmount.isZero()) {
      throw new PricingError("pricing_free_received_paid_receipt");
    }
    return new Charge({
      amount: new Money(0, this.currency),
      quality: "free",
      units: receipt ? (JSON.parse(canonicalPricingJson(receipt.units)) as Record<string, unknown>) : {},
      ruleId: this.ruleId,
      ruleVersion: this.version(),
    });
  }
}
