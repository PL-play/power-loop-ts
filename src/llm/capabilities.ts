import { PowerLoopError } from "../canonical/errors.js";

export class ModelCapabilityError extends PowerLoopError {
  readonly code = "llm.capability_error";

  constructor(message: string) {
    super(message);
    this.name = "ModelCapabilityError";
  }
}

export interface ModelCapabilitiesInput {
  model?: string;
  supportsImageInput?: boolean | null;
  maxImageEdge?: number | null;
  supportsJsonSchema?: boolean | null;
  // Snake_case compatibility for JSON configs shared with Python
  supports_image_input?: boolean | null;
  max_image_edge?: number | null;
  supports_json_schema?: boolean | null;
}

const KNOWN_CAPABILITY_KEYS = new Set([
  "model",
  "supportsImageInput",
  "maxImageEdge",
  "supportsJsonSchema",
  "supports_image_input",
  "max_image_edge",
  "supports_json_schema",
]);

/**
 * Declared model capabilities — every field is tri-state (`true | false | null`).
 * Undeclared (`null`) is never guessed from the model name and is handled like `false`.
 */
export class ModelCapabilities {
  readonly model: string;
  readonly supportsImageInput: boolean | null;
  readonly maxImageEdge: number | null;
  readonly supportsJsonSchema: boolean | null;

  constructor(
    init: {
      model?: string;
      supportsImageInput?: boolean | null;
      maxImageEdge?: number | null;
      supportsJsonSchema?: boolean | null;
    } = {},
  ) {
    this.model = init.model ?? "";
    this.supportsImageInput = init.supportsImageInput ?? null;
    this.maxImageEdge = init.maxImageEdge ?? null;
    this.supportsJsonSchema = init.supportsJsonSchema ?? null;
    Object.freeze(this);
  }

  /**
   * Return the capability declaration that applies to a request targeting `model`.
   * If `model` differs from `this.model`, returns a blank all-undeclared instance
   * so sub-agents or overrides never silently inherit another model's capabilities.
   */
  forModel(model?: string | null): ModelCapabilities {
    if (!model || !this.model || model === this.model) {
      return this;
    }
    return new ModelCapabilities({ model });
  }

  get seesImages(): boolean {
    return this.supportsImageInput === true;
  }

  requireImageInput(what: string): void {
    if (this.supportsImageInput === true) return;
    const modelName = this.model || "<unnamed model>";
    const reason =
      this.supportsImageInput === false
        ? `model '${modelName}' is declared NOT to support image input`
        : `model '${modelName}' has not declared image support (capabilities are declared, never inferred from the model name)`;
    throw new ModelCapabilityError(
      `Cannot send ${what}: ${reason}. Declare capabilities.supportsImageInput = true or stop sending images to this model.`,
    );
  }
}

export function coerceCapabilities(
  value: ModelCapabilities | ModelCapabilitiesInput | Record<string, unknown> | null | undefined,
  model = "",
): ModelCapabilities {
  if (value instanceof ModelCapabilities) {
    if (value.model || !model) return value;
    return new ModelCapabilities({
      model,
      supportsImageInput: value.supportsImageInput,
      maxImageEdge: value.maxImageEdge,
      supportsJsonSchema: value.supportsJsonSchema,
    });
  }
  if (!value || typeof value !== "object") {
    return new ModelCapabilities({ model });
  }
  const obj = value as Record<string, unknown>;
  const unknown = Object.keys(obj).filter((k) => !KNOWN_CAPABILITY_KEYS.has(k));
  if (unknown.length > 0) {
    unknown.sort();
    throw new Error(
      `Unknown model capability key(s): ${JSON.stringify(unknown)}. ` +
        "Supported keys: 'supportsImageInput' ('supports_image_input'), 'maxImageEdge' ('max_image_edge'), 'supportsJsonSchema' ('supports_json_schema').",
    );
  }
  const supportsImageInput =
    obj.supportsImageInput !== undefined
      ? (obj.supportsImageInput as boolean | null)
      : obj.supports_image_input !== undefined
        ? (obj.supports_image_input as boolean | null)
        : null;
  const maxImageEdge =
    obj.maxImageEdge !== undefined
      ? (obj.maxImageEdge as number | null)
      : obj.max_image_edge !== undefined
        ? (obj.max_image_edge as number | null)
        : null;
  const supportsJsonSchema =
    obj.supportsJsonSchema !== undefined
      ? (obj.supportsJsonSchema as boolean | null)
      : obj.supports_json_schema !== undefined
        ? (obj.supports_json_schema as boolean | null)
        : null;
  const resolvedModel = typeof obj.model === "string" && obj.model ? obj.model : model;
  return new ModelCapabilities({
    model: resolvedModel,
    supportsImageInput,
    maxImageEdge,
    supportsJsonSchema,
  });
}
