# -*- coding: utf-8 -*-

from pathlib import Path

import pytest

from xz_to_parquet import default_output_path, normalize_dtype
from xz_to_parquet._dtypes import normalize_columns


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [
        ("float64", "float64"), ("Float32", "float32"), (float, "float64"), (int, "int64"), (str, "utf8"),
        (bool, "bool"), ("object", "utf8"), ("string", "utf8"), ("Int64", "int64"), ("category", "category"),
        ("datetime64[ns]", "timestamp_ns"), ("timestamp[ms]", "timestamp_ms"), ("decimal(10, 2)", "decimal(10,2)"),
        ("date", "date32"), ("Categorical(ordering='physical')", "category"), ("Enum(['a', 'b'])", "category"),
    ],
)
def test_plain(dtype, expected):
    assert normalize_dtype(dtype) == expected


def test_numpy():
    np = pytest.importorskip("numpy")
    assert normalize_dtype(np.float32) == "float32"
    assert normalize_dtype(np.dtype("float64")) == "float64"
    assert normalize_dtype(np.dtype("int16")) == "int16"
    assert normalize_dtype(np.dtype("datetime64[ms]")) == "timestamp_ms"
    assert normalize_dtype(np.bool_) == "bool"


def test_pyarrow():
    pa = pytest.importorskip("pyarrow")
    assert normalize_dtype(pa.float32()) == "float32"  # pyarrow calls it "float"
    assert normalize_dtype(pa.float64()) == "float64"
    assert normalize_dtype(pa.string()) == "utf8"
    assert normalize_dtype(pa.large_string()) == "large_utf8"
    assert normalize_dtype(pa.dictionary(pa.int32(), pa.string())) == "category"
    assert normalize_dtype(pa.timestamp("us")) == "timestamp_us"
    assert normalize_dtype(pa.decimal128(12, 3)) == "decimal(12,3)"
    assert normalize_dtype(pa.date32()) == "date32"
    with pytest.raises(ValueError, match="timezone"):
        normalize_dtype(pa.timestamp("us", tz="UTC"))


def test_polars():
    pl = pytest.importorskip("polars")
    assert normalize_dtype(pl.Float32) == "float32"
    assert normalize_dtype(pl.Utf8) == "utf8"
    assert normalize_dtype(pl.Categorical) == "category"
    assert normalize_dtype(pl.Categorical()) == "category"
    assert normalize_dtype(pl.Datetime("ms")) == "timestamp_ms"
    assert normalize_dtype(pl.Date) == "date32"
    assert normalize_dtype(pl.Decimal(10, 2)) == "decimal(10,2)"
    assert normalize_dtype(pl.UInt16) == "uint16"
    with pytest.raises(ValueError, match="timezone"):
        normalize_dtype(pl.Datetime("us", "UTC"))


def test_unsupported():
    with pytest.raises(ValueError, match="unsupported dtype"):
        normalize_dtype("complex128")


def test_columns():
    assert normalize_columns(None) == []
    assert normalize_columns({"a": float}) == [("a", "float64")]
    assert normalize_columns([("a", "int32")]) == [("a", "int32")]
    with pytest.raises(TypeError):
        normalize_columns(["a"])
    with pytest.raises(TypeError):
        normalize_columns([(1, "int32")])


@pytest.mark.parametrize(
    ("name", "expected"),
    [("data.csv.xz", "data.parquet"), ("data.xz", "data.parquet"), ("d.tsv.lzma", "d.parquet"), ("x.lz", "x.parquet")],
)
def test_default_output_path(name, expected):
    assert default_output_path(Path("data") / name) == Path("data") / expected
