// Canonical JSON (RFC 8785) and the hashes used in traces. See docs/TRACES.md and
// spe/traces/canonical.py: this must produce the same bytes as the Python definition.
import { createHash } from "node:crypto";
import canonicalize from "canonicalize";

/** Canonical JSON text of a plain JSON value. Throws on values JSON cannot represent. */
export function canonicalJson(value: unknown): string {
  const out = canonicalize(value);
  if (out === undefined) throw new TypeError("value cannot be canonicalised");
  return out;
}

export function sha256Text(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

export function sha256Bytes(bytes: Uint8Array | string): string {
  return createHash("sha256").update(bytes).digest("hex");
}

/** Lowercase hex SHA-256 of the canonical JSON of `value`. */
export function sha256Canonical(value: unknown): string {
  return sha256Text(canonicalJson(value));
}

/** Deep copy of plain JSON data (drops `undefined` members like JSON.stringify does). */
export function plainCopy<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

/**
 * Remove Anthropic prompt-cache markers (`cache_control` members) from a history. Cache markers
 * are transport hints, not conversation content: `history_sha256` is computed without them.
 */
export function stripCacheMarkers<T>(value: T): T {
  if (Array.isArray(value)) return value.map((v) => stripCacheMarkers(v)) as T;
  if (value !== null && typeof value === "object") {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      if (k === "cache_control") continue;
      out[k] = stripCacheMarkers(v);
    }
    return out as T;
  }
  return value;
}

/** History hash as written in `model_call.history_sha256`. */
export function historySha256(history: readonly unknown[]): string {
  return sha256Canonical(stripCacheMarkers(history));
}

/** Path of the first difference between two JSON values (for error messages), or null. */
export function firstDifference(a: unknown, b: unknown, path = "$"): string | null {
  if (a === b) return null;
  if (Array.isArray(a) && Array.isArray(b)) {
    const n = Math.min(a.length, b.length);
    for (let i = 0; i < n; i++) {
      const d = firstDifference(a[i], b[i], `${path}[${i}]`);
      if (d) return d;
    }
    return a.length === b.length ? null : `${path} (length ${a.length} vs ${b.length})`;
  }
  if (a && b && typeof a === "object" && typeof b === "object" && !Array.isArray(a) && !Array.isArray(b)) {
    const ka = Object.keys(a as object);
    const kb = Object.keys(b as object);
    for (const k of [...new Set([...ka, ...kb])].sort()) {
      const d = firstDifference((a as Record<string, unknown>)[k], (b as Record<string, unknown>)[k], `${path}.${k}`);
      if (d) return d;
    }
    return null;
  }
  return canonicalJson(a ?? null) === canonicalJson(b ?? null) ? null : path;
}
