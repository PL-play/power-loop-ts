export type RuntimeErrorCode =
  | "ambiguous_target"
  | "budget_exceeded"
  | "cancelled"
  | "capability_unavailable"
  | "capacity_exceeded"
  | "context_budget_exceeded"
  | "creation_conflict"
  | "deadline_expired"
  | "definition_unavailable"
  | "feature_unavailable"
  | "forbidden"
  | "invalid_options"
  | "limit_exceeded"
  | "model_call_purpose_invalid"
  | "not_found"
  | "pending_source_unavailable"
  | "projection_unavailable"
  | "request_conflict"
  | "resource_unavailable"
  | "result_delivery_failed"
  | "schema_error"
  | "session_closed"
  | "session_suspended"
  | "store_commit_unknown"
  | "target_not_resumable"
  | "timer_limit_reached"
  | "unsafe_test_dsn"
  | "workflow_continuation_broken"
  | "workflow_export_path_exists"
  | "workflow_journal_missing"
  | "workflow_origin_missing"
  | "workflow_result_source_not_terminal"
  | "wrong_store";

export class PowerLoopError extends Error {
  constructor(message: string) {
    super(message);
    this.name = new.target.name;
  }
}

export class RuntimeRequestError extends PowerLoopError {
  readonly code: RuntimeErrorCode;
  readonly detail: string;

  constructor(code: RuntimeErrorCode, detail = "") {
    super(detail ? `${code}: ${detail}` : code);
    this.code = code;
    this.detail = detail;
  }
}

export class CapacityError extends RuntimeRequestError {
  constructor(detail = "") {
    super("capacity_exceeded", detail);
  }
}

export class WaitTimeout extends PowerLoopError {
  readonly code = "wait_timeout" as const;

  constructor(message = "wait timed out") {
    super(message);
  }
}

export class StoreError extends PowerLoopError {
  readonly code: RuntimeErrorCode = "store_commit_unknown";
  readonly inputRef: unknown;

  constructor(inputRef: unknown, message = "store_commit_unknown: inspect or retry the original InputRef") {
    super(message);
    this.inputRef = inputRef;
  }
}

export class StoreSchemaError extends PowerLoopError {
  readonly code: RuntimeErrorCode = "schema_error";
  readonly ddl: readonly string[];

  constructor(message: string, ddl: readonly string[] = []) {
    super(message);
    this.ddl = ddl;
  }
}

export class SessionLeaseLost extends PowerLoopError {
  readonly code = "session_lease_lost" as const;
  readonly sessionId: string;

  constructor(sessionId: string) {
    super(`session lease lost: ${sessionId}`);
    this.sessionId = sessionId;
  }
}

export class SessionBusy extends PowerLoopError {
  readonly code = "session_busy" as const;
  readonly sessionId: string;

  constructor(sessionId: string) {
    super(`session busy: ${sessionId}`);
    this.sessionId = sessionId;
  }
}

export class CancellationRequested extends PowerLoopError {
  readonly code = "cancelled" as const;

  constructor(reason = "cancelled") {
    super(reason);
  }
}
