# -*- coding: utf-8 -*-

"""Normalisation of user-supplied column dtypes (str, Python, NumPy, pandas, PyArrow, Polars).

No third-party package is imported: dtype objects are recognised by their module and text form.
"""

import re
from collections.abc import Iterable, Mapping
from typing import Any

#: Canonical dtype names understood by the Rust core.
CANONICAL_DTYPES = frozenset(
    {
        "float64", "float32",
        "int64", "int32", "int16", "int8",
        "uint64", "uint32", "uint16", "uint8",
        "utf8", "large_utf8", "bool", "category",
        "date32", "timestamp_s", "timestamp_ms", "timestamp_us", "timestamp_ns",
    },
)

_ALIASES = {
    "float": "float64", "double": "float64", "float64": "float64",
    "float32": "float32", "single": "float32",
    "int": "int64", "int64": "int64", "int32": "int32", "int16": "int16", "int8": "int8",
    "uint64": "uint64", "uint32": "uint32", "uint16": "uint16", "uint8": "uint8",
    "str": "utf8", "string": "utf8", "utf8": "utf8", "object": "utf8", "large_string": "large_utf8",
    "large_utf8": "large_utf8", "string[python]": "utf8", "string[pyarrow]": "utf8",
    "str_": "utf8", "object_": "utf8",
    "bool": "bool", "boolean": "bool", "bool_": "bool",
    "category": "category", "categorical": "category", "dictionary": "category", "enum": "category",
    "date": "date32", "date32": "date32", "date32[day]": "date32",
    "timestamp": "timestamp_us", "datetime": "timestamp_us", "datetime64": "timestamp_ns",
}
_UNITS = {"s": "s", "ms": "ms", "us": "us", "μs": "us", "ns": "ns"}
_DECIMAL_RE = re.compile(r"^decimal(?:128)?\(\s*(?:precision=)?(\d+)\s*,\s*(?:scale=)?(-?\d+)\s*\)$")
_TS_RE = re.compile(r"^(?:datetime64|timestamp)\[(\w+)\]$")
_POLARS_TS_RE = re.compile(r"^datetime\(time_unit='(\w+)'(?:,\s*time_zone=(none|'[^']*'))?\)$")


def normalize_dtype(dtype: Any) -> str:
    """Return the canonical dtype name for ``dtype``.

    Accepts canonical names (``"float32"``, ``"category"``, ``"decimal(10,2)"``, ...), Python types
    (``float``, ``int``, ``str``, ``bool``), NumPy dtypes/scalar types, pandas dtypes
    (``"category"``, ``"string"``, ``"Int64"``, ``"datetime64[ns]"``), PyArrow and Polars data types.
    """
    if isinstance(dtype, type):
        module = getattr(dtype, "__module__", "")
        if module == "builtins":
            text = dtype.__name__
        elif module.startswith("numpy"):
            text = dtype.__name__
        else:
            text = str(dtype)
    else:
        module = type(dtype).__module__
        text = str(dtype)
        if module.startswith("pyarrow"):
            # PyArrow spells float32 "float" and float64 "double".
            if text == "float":
                return "float32"
            if text.startswith("dictionary<"):
                return "category"
            if text.startswith("timestamp[") and "tz=" in text:
                raise ValueError(f"timezone-aware timestamps are not supported: {dtype!r}")
        elif module.startswith("numpy"):
            text = getattr(dtype, "name", text)

    key = text.strip().lower()
    if key in _ALIASES:
        return _ALIASES[key]
    if key in CANONICAL_DTYPES:
        return key
    if key.startswith(("categorical(", "enum(")):  # polars Categorical(...) / Enum([...])
        return "category"
    if m := _DECIMAL_RE.match(key):
        return f"decimal({m.group(1)},{m.group(2)})"
    if (m := _TS_RE.match(key)) and m.group(1) in _UNITS:
        return f"timestamp_{_UNITS[m.group(1)]}"
    if m := _POLARS_TS_RE.match(key):
        if m.group(2) not in (None, "none"):
            raise ValueError(f"timezone-aware timestamps are not supported: {dtype!r}")
        if m.group(1) in _UNITS:
            return f"timestamp_{_UNITS[m.group(1)]}"
    raise ValueError(f"unsupported dtype: {dtype!r}")


def normalize_columns(columns: Mapping[str, Any] | Iterable[tuple[str, Any]] | None) -> list[tuple[str, str]]:
    """Normalise a ``{name: dtype}`` mapping or ``[(name, dtype), ...]`` sequence."""
    if columns is None:
        return []
    items = columns.items() if isinstance(columns, Mapping) else columns
    out: list[tuple[str, str]] = []
    for item in items:
        try:
            name, dtype = item
        except (TypeError, ValueError):
            raise TypeError(f"columns entries must be (name, dtype) pairs, got {item!r}") from None
        if not isinstance(name, str):
            raise TypeError(f"column names must be str, got {name!r}")
        out.append((name, normalize_dtype(dtype)))
    return out
