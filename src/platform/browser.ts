import type { AttachmentRefLike, ContextStore, PlatformAdapter } from "./types.js";

export const isBrowser = true;

const textEncoder = new TextEncoder();

/**
 * Pure TypeScript FIPS 180-4 SHA-256 (zero Node.js dependencies) so browser bundles
 * stay synchronous and bit-for-bit identical to Node `crypto.createHash("sha256")`.
 */
const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
  0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
  0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
  0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
  0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
  0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
  0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
  0xc67178f2,
]);

export function sha256Hex(text: string): string {
  const bytes = textEncoder.encode(text);
  const bitLenHi = Math.floor((bytes.length * 8) / 0x100000000);
  const bitLenLo = (bytes.length * 8) >>> 0;
  const paddedLen = ((bytes.length + 9 + 63) >> 6) << 6;
  const buf = new Uint8Array(paddedLen);
  buf.set(bytes);
  buf[bytes.length] = 0x80;
  const view = new DataView(buf.buffer);
  view.setUint32(paddedLen - 8, bitLenHi, false);
  view.setUint32(paddedLen - 4, bitLenLo, false);

  let h0 = 0x6a09e667;
  let h1 = 0xbb67ae85;
  let h2 = 0x3c6ef372;
  let h3 = 0xa54ff53a;
  let h4 = 0x510e527f;
  let h5 = 0x9b05688c;
  let h6 = 0x1f83d9ab;
  let h7 = 0x5be0cd19;

  const w = new Uint32Array(64);
  for (let offset = 0; offset < paddedLen; offset += 64) {
    for (let i = 0; i < 16; i++) {
      w[i] = view.getUint32(offset + i * 4, false);
    }
    for (let i = 16; i < 64; i++) {
      const w15 = w[i - 15]!;
      const w2 = w[i - 2]!;
      const s0 = ((w15 >>> 7) | (w15 << 25)) ^ ((w15 >>> 18) | (w15 << 14)) ^ (w15 >>> 3);
      const s1 = ((w2 >>> 17) | (w2 << 15)) ^ ((w2 >>> 19) | (w2 << 13)) ^ (w2 >>> 10);
      w[i] = (w[i - 16]! + s0 + w[i - 7]! + s1) >>> 0;
    }

    let a = h0;
    let b = h1;
    let c = h2;
    let d = h3;
    let e = h4;
    let f = h5;
    let g = h6;
    let h = h7;

    for (let i = 0; i < 64; i++) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const ch = (e & f) ^ (~e & g);
      const temp1 = (h + S1 + ch + SHA256_K[i]! + w[i]!) >>> 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (S0 + maj) >>> 0;

      h = g;
      g = f;
      f = e;
      e = (d + temp1) >>> 0;
      d = c;
      c = b;
      b = a;
      a = (temp1 + temp2) >>> 0;
    }

    h0 = (h0 + a) >>> 0;
    h1 = (h1 + b) >>> 0;
    h2 = (h2 + c) >>> 0;
    h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0;
    h5 = (h5 + f) >>> 0;
    h6 = (h6 + g) >>> 0;
    h7 = (h7 + h) >>> 0;
  }

  return [h0, h1, h2, h3, h4, h5, h6, h7].map((n) => n.toString(16).padStart(8, "0")).join("");
}

export function createContextStore<T>(): ContextStore<T> {
  const stack: T[] = [];
  return {
    getStore(): T | undefined {
      return stack.length > 0 ? stack[stack.length - 1] : undefined;
    },
    run<R>(store: T, fn: () => R): R {
      stack.push(store);
      let popped = false;
      const pop = (): void => {
        if (popped) return;
        popped = true;
        const idx = stack.lastIndexOf(store);
        if (idx >= 0) stack.splice(idx, 1);
      };
      try {
        const result = fn();
        if (
          result !== null &&
          (typeof result === "object" || typeof result === "function") &&
          typeof (result as unknown as PromiseLike<unknown>).then === "function"
        ) {
          return (result as unknown as Promise<unknown>).finally(pop) as unknown as R;
        }
        pop();
        return result;
      } catch (err) {
        pop();
        throw err;
      }
    },
  };
}

export function randomHex(byteLength: number): string {
  const len = Math.max(0, Math.trunc(byteLength));
  const out = new Uint8Array(len);
  const webCrypto = globalThis.crypto;
  if (webCrypto && typeof webCrypto.getRandomValues === "function") {
    webCrypto.getRandomValues(out);
  } else {
    for (let i = 0; i < len; i++) {
      out[i] = Math.floor(Math.random() * 256);
    }
  }
  let hex = "";
  for (let i = 0; i < out.length; i++) {
    hex += out[i]!.toString(16).padStart(2, "0");
  }
  return hex;
}

export function randomUuid(): string {
  const webCrypto = globalThis.crypto;
  if (webCrypto && typeof webCrypto.randomUUID === "function") {
    return webCrypto.randomUUID();
  }
  const bytes = new Uint8Array(16);
  if (webCrypto && typeof webCrypto.getRandomValues === "function") {
    webCrypto.getRandomValues(bytes);
  } else {
    for (let i = 0; i < 16; i++) bytes[i] = Math.floor(Math.random() * 256);
  }
  bytes[6] = (bytes[6]! & 0x0f) | 0x40;
  bytes[8] = (bytes[8]! & 0x3f) | 0x80;
  const h = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
  return `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20)}`;
}

export function utf8ByteLength(text: string): number {
  return textEncoder.encode(text).byteLength;
}

export function bytesToBase64(bytes: Uint8Array): string {
  let binary = "";
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const slice = bytes.subarray(i, Math.min(i + chunkSize, bytes.length));
    binary += String.fromCharCode(...slice);
  }
  return btoa(binary);
}

export function normalizeAttachmentPath(filePath: string): string {
  return filePath.trim().replaceAll("\\", "/").replace(/\/+/g, "/");
}

export function readLocalAttachmentBytesSync(_filePath: string, _maxBytes: number): Uint8Array {
  throw new Error(
    "Local filesystem attachment reads are unavailable in browser environments; supply AttachmentReader or inline image data URLs.",
  );
}

export async function readDefaultAttachmentBytesAsync(
  _ref: AttachmentRefLike,
  _maxBytes: number,
): Promise<Uint8Array | null> {
  return null;
}

export function loadLocalSkillDescriptionsSync(
  _skillsDir: string,
): { skillsDir: string; descriptions: string } | null {
  return null;
}

export async function loadSkillDescriptionsAsync(
  _skillsDir: string,
): Promise<{ skillsDir: string; descriptions: string } | null> {
  return null;
}

export const platform: PlatformAdapter = {
  isBrowser,
  createContextStore,
  sha256Hex,
  randomUuid,
  randomHex,
  utf8ByteLength,
  bytesToBase64,
  normalizeAttachmentPath,
  readLocalAttachmentBytesSync,
  readDefaultAttachmentBytesAsync,
  loadLocalSkillDescriptionsSync,
  loadSkillDescriptionsAsync,
};
