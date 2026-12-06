"""Canonical JSON for hashing: RFC 8785 (JSON Canonicalization Scheme, "JCS").

This is the ONE definition used for every hash in a trace (history_sha256, tool-list hashes).
In words, so a writer in another language can match it byte for byte:

* Objects: members sorted by key, comparing keys as sequences of UTF-16 code units
  (JavaScript's default string order); no duplicate keys.
* No whitespace anywhere: separators are "," and ":".
* Strings: as JSON.stringify writes them: escape `"` and `\\`, use \\b \\f \\n \\r \\t, write other
  characters below U+0020 as \\u00xx (lowercase hex); everything else literal (no \\u escapes
  for non-ASCII). Lone surrogates are an error.
* Numbers: as JavaScript's Number.prototype.toString (ECMAScript shortest round-trip form):
  1.0 -> "1", 1e-7 -> "1e-7", 1e21 -> "1e+21". NaN and infinities are errors. Integers
  should stay within +-(2**53 - 1) so JavaScript can represent them exactly.
* true, false, null as literals. Output encoded as UTF-8.

In TypeScript, the `canonicalize` npm package implements RFC 8785. In Python, use
`canonical_json()` below. `sha256_hex(obj)` = lowercase hex SHA-256 of those bytes.
"""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal
from typing import Any

MAX_SAFE_INTEGER = 2**53 - 1


def _es_number(x: float) -> str:
    if not math.isfinite(x):
        raise ValueError("NaN/Infinity cannot be canonicalised")
    if x == 0:
        return "0"
    sign = "-" if x < 0 else ""
    t = Decimal(repr(abs(x))).as_tuple()  # repr is the shortest round-trip form, as in ES
    digits = "".join(map(str, t.digits))
    n = t.exponent + len(digits)  # position of the decimal point relative to the digits
    digits = digits.lstrip("0")
    n -= len("".join(map(str, t.digits))) - len(digits)
    digits = digits.rstrip("0") or "0"
    k = len(digits)
    if k <= n <= 21:
        out = digits + "0" * (n - k)
    elif 0 < n <= 21:
        out = digits[:n] + "." + digits[n:]
    elif -6 < n <= 0:
        out = "0." + "0" * (-n) + digits
    else:
        e = n - 1
        mant = digits if k == 1 else digits[0] + "." + digits[1:]
        out = f"{mant}e{'+' if e >= 0 else '-'}{abs(e)}"
    return sign + out


def _utf16_key(s: str) -> bytes:
    return s.encode("utf-16-be", "surrogatepass")


def _enc(obj: Any, out: list[str]) -> None:
    if obj is None:
        out.append("null")
    elif obj is True:
        out.append("true")
    elif obj is False:
        out.append("false")
    elif isinstance(obj, int):
        out.append(str(obj))
    elif isinstance(obj, float):
        out.append(_es_number(obj))
    elif isinstance(obj, str):
        obj.encode("utf-8")  # raises on lone surrogates
        out.append(json.dumps(obj, ensure_ascii=False))
    elif isinstance(obj, dict):
        for k in obj:
            if not isinstance(k, str):
                raise TypeError(f"object keys must be strings, got {type(k).__name__}")
        out.append("{")
        for i, k in enumerate(sorted(obj, key=_utf16_key)):
            if i:
                out.append(",")
            out.append(json.dumps(k, ensure_ascii=False))
            out.append(":")
            _enc(obj[k], out)
        out.append("}")
    elif isinstance(obj, (list, tuple)):
        out.append("[")
        for i, v in enumerate(obj):
            if i:
                out.append(",")
            _enc(v, out)
        out.append("]")
    else:
        raise TypeError(f"not JSON-serialisable: {type(obj).__name__}")


def canonical_json(obj: Any) -> bytes:
    out: list[str] = []
    _enc(obj, out)
    return "".join(out).encode("utf-8")


def sha256_hex(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj)).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def to_jsonable(obj: Any) -> Any:
    """Plain JSON value from SDK objects (pydantic models: only fields the API actually sent)."""
    if hasattr(obj, "model_dump"):
        try:
            return obj.model_dump(mode="json", exclude_unset=True)
        except TypeError:
            return obj.model_dump(mode="json")
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if hasattr(obj, "__dict__"):
        return {k: to_jsonable(v) for k, v in vars(obj).items() if not k.startswith("_")}
    raise TypeError(f"not JSON-serialisable: {type(obj).__name__}")
