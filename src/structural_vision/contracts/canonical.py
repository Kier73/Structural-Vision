"""Canonical, immutable JSON values for versioned Structural Vision contracts."""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

Q16_SHIFT: int = 16
Q16_SCALE: int = 1 << Q16_SHIFT
_Q16_MIN: int = -(1 << 31)
_Q16_MAX: int = (1 << 31) - 1


class ContractError(ValueError):
    """A contract payload is malformed or outside its declared schema."""


def quantize_q16_tie_even(value: int | float | Fraction) -> int:
    """Quantize a finite scalar to signed int32 Q16.16 using exact round-half-to-even."""
    if isinstance(value, bool):
        raise ContractError("boolean cannot be quantized to Q16.16")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ContractError(f"non-finite float rejected at Q16.16 boundary: {value!r}")
        frac = Fraction(value)
    elif isinstance(value, (int, Fraction)):
        frac = Fraction(value)
    else:
        raise ContractError(f"unsupported Q16.16 boundary type: {type(value).__name__}")
    scaled = frac * Q16_SCALE
    num, den = scaled.numerator, scaled.denominator
    neg = num < 0
    anum = -num if neg else num
    q, rem = divmod(anum, den)
    twice_rem = rem * 2
    if twice_rem > den or (twice_rem == den and (q & 1) == 1):
        q += 1
    out = -q if neg else q
    if out < _Q16_MIN or out > _Q16_MAX:
        raise ContractError(f"Q16.16 value {out} overflows int32 range")
    return out


def contains_float(value: Any) -> bool:
    """Return True iff `value` recursively contains any floating-point value."""
    if type(value) is float:
        return True
    if isinstance(value, Mapping):
        return any(contains_float(k) or contains_float(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return any(contains_float(item) for item in value)
    return False


def quantize_boundary_q16(value: Any, path: str = "$") -> Any:
    """Recursively quantize all floats in a Structural Vision boundary payload to Q16.16 ints."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float or isinstance(value, Fraction):
        return quantize_q16_tie_even(value)
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if type(key) is not str or not key:
                raise ContractError(f"{path} mapping keys must be non-empty strings")
            out[key] = quantize_boundary_q16(item, f"{path}.{key}")
        return out
    if isinstance(value, (list, tuple)):
        return [quantize_boundary_q16(item, f"{path}[{idx}]") for idx, item in enumerate(value)]
    raise ContractError(f"{path} contains unsupported value type {type(value).__name__}")


def zero_float_canonical_bytes(value: Any, *, quantize_floats: bool = True) -> bytes:
    """Serialize a Structural Vision payload on a zero-float Phase-0 boundary."""
    payload = quantize_boundary_q16(value) if quantize_floats else value
    if contains_float(payload):
        raise ContractError("floating-point values are forbidden on zero-float canonical boundaries")
    return canonical_bytes(payload)


def _freeze_json(value: Any, path: str = "$") -> Any:
    """Validate a JSON value and recursively freeze its mappings and sequences."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ContractError(f"{path} must contain finite numbers")
        return value
    if isinstance(value, Mapping):
        items: dict[str, Any] = {}
        for key, item in value.items():
            if type(key) is not str or not key:
                raise ContractError(f"{path} mapping keys must be non-empty strings")
            items[key] = _freeze_json(item, f"{path}.{key}")
        return MappingProxyType(dict(sorted(items.items())))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item, f"{path}[{index}]") for index, item in enumerate(value))
    raise ContractError(f"{path} contains unsupported value type {type(value).__name__}")


def thaw_json(value: Any) -> Any:
    """Return a detached JSON-compatible value from an immutable contract value."""
    if isinstance(value, Mapping):
        return {key: thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw_json(item) for item in value]
    return value


def canonical_bytes(value: Any) -> bytes:
    """Serialize JSON values with sorted keys, compact separators, and UTF-8."""
    frozen = _freeze_json(value)
    return json.dumps(
        thaw_json(frozen),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_digest(domain: str, value: Any) -> str:
    """Compute a domain-separated SHA-256 digest of a canonical JSON value."""
    if type(domain) is not str or not domain.strip():
        raise ContractError("digest domain must be a non-empty string")
    return hashlib.sha256(domain.encode("utf-8") + b"\x00" + canonical_bytes(value)).hexdigest()


def require_text(value: str, name: str) -> str:
    if type(value) is not str or not value.strip():
        raise ContractError(f"{name} must be a non-empty string")
    return value


def require_digest(value: str, name: str = "digest") -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ContractError(f"{name} must be a lowercase SHA-256 hexadecimal digest")
    return value


def freeze_mapping(value: Mapping[str, Any] | None, name: str) -> Mapping[str, Any]:
    if value is None:
        value = {}
    if not isinstance(value, Mapping):
        raise ContractError(f"{name} must be a mapping")
    frozen = _freeze_json(value, name)
    assert isinstance(frozen, Mapping)
    return frozen
