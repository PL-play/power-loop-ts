/**
 * Pure TypeScript RFC 7693 unkeyed BLAKE2b supporting custom digest lengths (1..64).
 *
 * CRITICAL: Node's `crypto.createHash("blake2b512")` fixes digest_length = 64 in the
 * initial parameter block (`IV[0] ^ 0x01010040n`), so truncating blake2b512 to 8 bytes
 * DOES NOT match Python `hashlib.blake2b(data, digest_size=8)` (`IV[0] ^ 0x01010008n`).
 */

const MASK64 = 0xffffffffffffffffn;

const IV: readonly bigint[] = [
  0x6a09e667f3bcc908n,
  0xbb67ae8584caa73bn,
  0x3c6ef372fe94f82bn,
  0xa54ff53a5f1d36f1n,
  0x510e527fade682d1n,
  0x9b05688c2b3e6c1fn,
  0x1f83d9abfb41bd6bn,
  0x5be0cd19137e2179n,
];

const SIGMA: readonly (readonly number[])[] = [
  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
  [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
  [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
  [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
  [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
  [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
  [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
  [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
  [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
  [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
];

function rotr64(x: bigint, n: bigint): bigint {
  return ((x >> n) | ((x << (64n - n)) & MASK64)) & MASK64;
}

function mixG(v: bigint[], a: number, b: number, c: number, d: number, x: bigint, y: bigint): void {
  v[a] = (v[a]! + v[b]! + x) & MASK64;
  v[d] = rotr64(v[d]! ^ v[a]!, 32n);
  v[c] = (v[c]! + v[d]!) & MASK64;
  v[b] = rotr64(v[b]! ^ v[c]!, 24n);
  v[a] = (v[a]! + v[b]! + y) & MASK64;
  v[d] = rotr64(v[d]! ^ v[a]!, 16n);
  v[c] = (v[c]! + v[d]!) & MASK64;
  v[b] = rotr64(v[b]! ^ v[c]!, 63n);
}

function compress(h: bigint[], block: Uint8Array, tLow: bigint, tHigh: bigint, isLast: boolean): void {
  const view = new DataView(block.buffer, block.byteOffset, 128);
  const m: bigint[] = new Array<bigint>(16);
  for (let i = 0; i < 16; i++) {
    m[i] = view.getBigUint64(i * 8, true);
  }
  const v: bigint[] = [...h, ...IV];
  v[12] = v[12]! ^ tLow;
  v[13] = v[13]! ^ tHigh;
  if (isLast) {
    v[14] = v[14]! ^ MASK64;
  }
  for (let round = 0; round < 12; round++) {
    const s = SIGMA[round % 10]!;
    mixG(v, 0, 4, 8, 12, m[s[0]!]!, m[s[1]!]!);
    mixG(v, 1, 5, 9, 13, m[s[2]!]!, m[s[3]!]!);
    mixG(v, 2, 6, 10, 14, m[s[4]!]!, m[s[5]!]!);
    mixG(v, 3, 7, 11, 15, m[s[6]!]!, m[s[7]!]!);
    mixG(v, 0, 5, 10, 15, m[s[8]!]!, m[s[9]!]!);
    mixG(v, 1, 6, 11, 12, m[s[10]!]!, m[s[11]!]!);
    mixG(v, 2, 7, 8, 13, m[s[12]!]!, m[s[13]!]!);
    mixG(v, 3, 4, 9, 14, m[s[14]!]!, m[s[15]!]!);
  }
  for (let i = 0; i < 8; i++) {
    h[i] = h[i]! ^ v[i]! ^ v[i + 8]!;
  }
}

export function blake2b(input: Uint8Array, digestSize = 8): Uint8Array {
  if (!Number.isInteger(digestSize) || digestSize < 1 || digestSize > 64) {
    throw new RangeError(`blake2b digestSize must be 1..64, got ${digestSize}`);
  }
  const h: bigint[] = [...IV];
  h[0] = h[0]! ^ BigInt(0x01010000 ^ digestSize);

  const block = new Uint8Array(128);
  let offset = 0;
  let total = 0n;

  if (input.length === 0) {
    compress(h, block, 0n, 0n, true);
  } else {
    while (offset + 128 < input.length) {
      block.set(input.subarray(offset, offset + 128));
      offset += 128;
      total += 128n;
      compress(h, block, total & MASK64, total >> 64n, false);
    }
    block.fill(0);
    const remaining = input.subarray(offset);
    block.set(remaining);
    total += BigInt(remaining.length);
    compress(h, block, total & MASK64, total >> 64n, true);
  }

  const out = new Uint8Array(64);
  const outView = new DataView(out.buffer);
  for (let i = 0; i < 8; i++) {
    outView.setBigUint64(i * 8, h[i]!, true);
  }
  return out.slice(0, digestSize);
}

export interface ProvisionLockKey {
  pgLockInt64: bigint;
  pgLockInt64Str: string;
  mysqlLockName: string;
}

export function provisionLockKey(prefix: string): ProvisionLockKey {
  const bytes = Buffer.from(`power_loop:provision:${prefix}`, "utf8");
  const digest = blake2b(bytes, 8);
  const view = new DataView(digest.buffer, digest.byteOffset, 8);
  const pgLockInt64 = view.getBigInt64(0, false);
  const low32 = Number(pgLockInt64 & 0xffffffffn) >>> 0;
  const mysqlLockName = `plprov_${low32.toString(16).padStart(8, "0")}`;
  return {
    pgLockInt64,
    pgLockInt64Str: pgLockInt64.toString(10),
    mysqlLockName,
  };
}
