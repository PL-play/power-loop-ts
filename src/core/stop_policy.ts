export interface StopPolicyInit {
  abortToolS?: number;
  finishToolS?: number;
  subtaskS?: number;
  workflowS?: number;
  backgroundTaskS?: number;
  shellTermS?: number;
  shutdownS?: number;
}

export class StopPolicy {
  readonly abortToolS: number;
  readonly finishToolS: number;
  readonly subtaskS: number;
  readonly workflowS: number;
  readonly backgroundTaskS: number;
  readonly shellTermS: number;
  readonly shutdownS: number;

  constructor(init: StopPolicyInit = {}) {
    this.abortToolS = StopPolicy.validate("abortToolS", init.abortToolS ?? 5.0);
    this.finishToolS = StopPolicy.validate("finishToolS", init.finishToolS ?? 30.0);
    this.subtaskS = StopPolicy.validate("subtaskS", init.subtaskS ?? 30.0);
    this.workflowS = StopPolicy.validate("workflowS", init.workflowS ?? 60.0);
    this.backgroundTaskS = StopPolicy.validate("backgroundTaskS", init.backgroundTaskS ?? 10.0);
    this.shellTermS = StopPolicy.validate("shellTermS", init.shellTermS ?? 5.0);
    this.shutdownS = StopPolicy.validate("shutdownS", init.shutdownS ?? 45.0);
    Object.freeze(this);
  }

  private static validate(name: string, value: number): number {
    if (typeof value !== "number" || !Number.isFinite(value) || value < 0) {
      throw new Error(`StopPolicy.${name} must be a finite number >= 0, got ${String(value)}`);
    }
    return value;
  }
}

export const DEFAULT_STOP_POLICY = new StopPolicy();
