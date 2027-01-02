export interface ContextStore<T> {
  getStore(): T | undefined;
  run<R>(store: T, fn: () => R): R;
}

export interface AttachmentRefLike {
  path: string;
  filename: string;
  mime_type: string;
  kind: "image" | "pdf" | "other";
  ref: string;
}

export interface PlatformAdapter {
  readonly isBrowser: boolean;
  createContextStore<T>(): ContextStore<T>;
  sha256Hex(text: string): string;
  randomUuid(): string;
  randomHex(byteLength: number): string;
  utf8ByteLength(text: string): number;
  bytesToBase64(bytes: Uint8Array): string;
  normalizeAttachmentPath(filePath: string): string;
  readLocalAttachmentBytesSync(filePath: string, maxBytes: number): Uint8Array;
  readDefaultAttachmentBytesAsync(ref: AttachmentRefLike, maxBytes: number): Promise<Uint8Array | null>;
  loadLocalSkillDescriptionsSync(skillsDir: string): { skillsDir: string; descriptions: string } | null;
  loadSkillDescriptionsAsync(skillsDir: string): Promise<{ skillsDir: string; descriptions: string } | null>;
}
