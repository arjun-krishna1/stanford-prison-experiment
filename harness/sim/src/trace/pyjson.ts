// Byte-compatible emulation of Python's `json.dumps(obj, sort_keys=True)` (default separators
// ", " and ": ", ensure_ascii=True, float repr), used for ledger lines so that a line written by
// the TypeScript harness is indistinguishable from one written by spe/ledger.py.
//
// JavaScript has one number type; Python distinguishes int and float. A value that Python would
// hold as a float (costs, latencies) must be wrapped with `pyFloat()`; every other number is
// written as an integer when it is integral.

export class PyFloat {
  readonly value: number;
  constructor(value: number) {
    this.value = value;
  }
}

export function pyFloat(value: number): PyFloat {
  return new PyFloat(value);
}

/** Python's repr() of a float (float_repr_style "short"). */
export function pyFloatRepr(x: number): string {
  if (Number.isNaN(x)) return "NaN";
  if (x === Infinity) return "Infinity";
  if (x === -Infinity) return "-Infinity";
  if (x === 0) return Object.is(x, -0) ? "-0.0" : "0.0";
  const sign = x < 0 ? "-" : "";
  // toExponential() without an argument gives the shortest round-trip digits, like repr.
  const [mant, expStr] = Math.abs(x).toExponential().split("e") as [string, string];
  const digits = mant.replace(".", "");
  const exp = Number(expStr);
  const decpt = exp + 1; // value = 0.DIGITS * 10**decpt
  if (decpt <= -4 || decpt > 16) {
    const m = digits.length === 1 ? digits : `${digits[0]}.${digits.slice(1)}`;
    const e = decpt - 1;
    return `${sign}${m}e${e < 0 ? "-" : "+"}${String(Math.abs(e)).padStart(2, "0")}`;
  }
  if (decpt <= 0) return `${sign}0.${"0".repeat(-decpt)}${digits}`;
  if (decpt >= digits.length) return `${sign}${digits}${"0".repeat(decpt - digits.length)}.0`;
  return `${sign}${digits.slice(0, decpt)}.${digits.slice(decpt)}`;
}

/** Python's round(x, n) for the values a ledger holds (correctly rounded decimal). */
export function pyRound(x: number, n: number): number {
  if (!Number.isFinite(x)) return x;
  return Number(x.toFixed(n));
}

function pyString(s: string): string {
  let out = '"';
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    const ch = s[i]!;
    if (ch === '"') out += '\\"';
    else if (ch === "\\") out += "\\\\";
    else if (ch === "\n") out += "\\n";
    else if (ch === "\r") out += "\\r";
    else if (ch === "\t") out += "\\t";
    else if (ch === "\b") out += "\\b";
    else if (ch === "\f") out += "\\f";
    else if (c < 0x20 || c > 0x7e) out += `\\u${c.toString(16).padStart(4, "0")}`;
    else out += ch;
  }
  return out + '"';
}

export interface PyDumpOptions {
  sortKeys?: boolean;
}

/** `json.dumps(value, sort_keys=...)` with Python's defaults. */
export function pyJsonDumps(value: unknown, opts: PyDumpOptions = {}): string {
  const sortKeys = opts.sortKeys ?? false;
  const enc = (v: unknown): string => {
    if (v === null || v === undefined) return "null";
    if (v instanceof PyFloat) return pyFloatRepr(v.value);
    if (v === true) return "true";
    if (v === false) return "false";
    if (typeof v === "number") return Number.isInteger(v) ? String(v) : pyFloatRepr(v);
    if (typeof v === "string") return pyString(v);
    if (Array.isArray(v)) return `[${v.map(enc).join(", ")}]`;
    if (typeof v === "object") {
      let keys = Object.keys(v as object).filter((k) => (v as Record<string, unknown>)[k] !== undefined);
      if (sortKeys) keys = keys.sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
      return `{${keys.map((k) => `${pyString(k)}: ${enc((v as Record<string, unknown>)[k])}`).join(", ")}}`;
    }
    throw new TypeError(`not JSON-serialisable: ${typeof v}`);
  };
  return enc(value);
}

/** Python's `datetime.now(UTC).isoformat(timespec="milliseconds")`. */
export function pyIsoNow(now: Date = new Date()): string {
  return now.toISOString().replace("Z", "+00:00");
}
