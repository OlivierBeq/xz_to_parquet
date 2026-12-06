# -*- coding: utf-8 -*-

import io
import lzma
import random

import polars as pl
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import pytest

import xz_to_parquet as x2p
from tests.conftest import leftovers, make_wide_csv, write_xz

SMALL = {"csv_chunk_mb": 0.002, "row_group_mb": 0.02, "threads": 4, "parse_threads": 3}


def _random_table_csv(n: int, seed: int = 1) -> str:
    rng = random.Random(seed)
    out = io.StringIO()
    out.write("f64,f32,i64,i32,cat,txt,flag\n")
    for i in range(n):
        f64 = "" if i % 97 == 0 else repr(rng.gauss(0, 1e6))
        f32 = f"{rng.uniform(-10, 10):.3f}"
        i64 = "" if i % 89 == 0 else str(rng.randint(-(2**62), 2**62))
        i32 = str(i)
        cat = rng.choice(["alpha", "beta", "gamma", ""])
        txt = rng.choice(['plain', '"with, comma"', '"multi\nline"', '"quote "" inside"', ""])
        flag = rng.choice(["true", "false"])
        out.write(f"{f64},{f32},{i64},{i32},{cat},{txt},{flag}\n")
    return out.getvalue()


COLUMNS = {
    "f64": "float64",
    "f32": "float32",
    "i64": "int64",
    "i32": "int32",
    "cat": "category",
    "txt": "utf8",
    "flag": "bool",
}


def test_roundtrip_matches_pyarrow(tmp_path, xz_writer):
    text = _random_table_csv(5000)
    src = xz_writer("data.csv.xz", text)
    dst = tmp_path / "data.parquet"
    stats = x2p.convert(src, dst, COLUMNS, **SMALL)

    assert stats["rows_written"] == 5000
    assert stats["row_groups"] > 1
    assert stats["decompressed_bytes"] == len(text.encode())
    assert stats["compressed_bytes_read"] == src.stat().st_size
    assert stats["threads"] == 4 and stats["parse_threads"] == 3
    for key in ("decompress_sec", "decompress_wait_sec", "split_sec", "parse_sec", "encode_sec", "encode_cpu_sec"):
        assert 0 <= stats[key] <= stats["elapsed_sec"] * max(3, stats["threads"])

    pa_types = {
        "f64": pa.float64(), "f32": pa.float32(), "i64": pa.int64(), "i32": pa.int32(),
        "cat": pa.string(), "txt": pa.string(), "flag": pa.bool_(),
    }
    expected = pacsv.read_csv(
        io.BytesIO(text.encode()),
        convert_options=pacsv.ConvertOptions(column_types=pa_types, strings_can_be_null=False),
        parse_options=pacsv.ParseOptions(newlines_in_values=True),
    )
    got = pq.read_table(dst)
    assert got.num_rows == expected.num_rows
    for name in COLUMNS:
        got_col = got.column(name).combine_chunks()
        if pa.types.is_dictionary(got_col.type):
            got_col = got_col.cast(pa.string())
        exp_col = expected.column(name).combine_chunks()
        if name in ("cat", "txt"):
            # arrow-csv reads empty strings as null by default
            exp_col = pa.array([None if v == "" else v for v in exp_col.to_pylist()], pa.string())
        assert got_col.to_pylist() == exp_col.to_pylist(), name


def _encodings(path):
    md = pq.ParquetFile(path).metadata
    rg = md.row_group(0)
    return md, {rg.column(i).path_in_schema: rg.column(i) for i in range(rg.num_columns)}


def test_parquet_layout_defaults(tmp_path, xz_writer):
    src = xz_writer("data.csv.xz", _random_table_csv(2000))
    dst = tmp_path / "out.parquet"
    stats = x2p.convert(src, dst, COLUMNS)
    md, by_name = _encodings(dst)
    for col in by_name.values():
        assert col.compression == "ZSTD"
        assert not col.is_stats_set  # statistics="none"
        assert not col.has_offset_index  # write_page_index=False
    # dictionary_encoding="auto": dictionary for repeated values only
    assert sorted(stats["dictionary_columns"]) == ["cat", "txt"]
    assert any("DICTIONARY" in e for e in by_name["cat"].encodings)
    assert any("DICTIONARY" in e for e in by_name["txt"].encodings)  # 5 distinct strings
    assert not any("DICTIONARY" in e for e in by_name["f64"].encodings)  # unique floats
    for name in ("f64", "f32"):  # byte_stream_split="auto": reported choice = what was written
        assert (name in stats["byte_stream_split_columns"]) == ("BYTE_STREAM_SPLIT" in by_name[name].encodings)
    assert "DELTA_BINARY_PACKED" in by_name["i64"].encodings  # unique ints
    assert md.format_version == "2.6"
    assert b"ARROW:schema" not in (md.metadata or {})


def test_layout_options(tmp_path, xz_writer):
    src = xz_writer("data.csv.xz", _random_table_csv(500))
    dst = tmp_path / "out.parquet"
    x2p.convert(
        src, dst, COLUMNS,
        zstd_level=1, writer_version="v1", statistics="chunk", write_page_index=True,
        byte_stream_split=["f32"], delta_encoding=False, categorical_cols=["txt"],
        dictionary_encoding=["i32"], store_arrow_schema=True,
    )
    md = pq.ParquetFile(dst).metadata
    rg = md.row_group(0)
    by_name = {rg.column(i).path_in_schema: rg.column(i) for i in range(rg.num_columns)}
    assert by_name["f64"].is_stats_set
    assert "BYTE_STREAM_SPLIT" not in by_name["f64"].encodings
    assert "BYTE_STREAM_SPLIT" in by_name["f32"].encodings
    assert "DELTA_BINARY_PACKED" not in by_name["i64"].encodings
    assert any("DICTIONARY" in e for e in by_name["txt"].encodings)
    assert any("DICTIONARY" in e for e in by_name["i32"].encodings)
    assert not any("DICTIONARY" in e for e in by_name["f64"].encodings)
    assert by_name["f64"].has_offset_index
    df = pl.read_parquet(dst)
    assert df.schema["cat"] == pl.Categorical  # restored thanks to store_arrow_schema


def test_bom_comments_multiline_nulls_reorder_projection(tmp_path, xz_writer):
    text = (
        "﻿# generated by sensor v2\n"
        "\n"
        "extra_ignored,f_val,cat,notes\n"
        'ignore1,1.25,A,"line1\nline2"\n'
        '# a comment between rows\n'
        'ignore2,NA,B,"say ""hi"""\n'
    )
    src = xz_writer("sample.csv.xz", text)
    dst = tmp_path / "sample.parquet"
    header = x2p.inspect_header(src, comment="#")
    assert header["columns"] == ["extra_ignored", "f_val", "cat", "notes"]
    assert header["header_line"] == 3
    assert header["format"] == "xz" and header["xz_blocks"] == 1

    stats = x2p.convert(
        src, dst, [("cat", "category"), ("f_val", float), ("notes", str)],
        comment="#", allow_extra_columns=True, null_values=["NA", "N/A"],
    )
    assert stats["rows_written"] == 2
    df = pl.read_parquet(dst)
    assert df.columns == ["cat", "f_val", "notes"]
    assert df.to_dict(as_series=False) == {
        "cat": ["A", "B"],
        "f_val": [1.25, None],
        "notes": ["line1\nline2", 'say "hi"'],
    }


def test_missing_column_fails_cleanly(tmp_path, xz_writer):
    src = xz_writer("bad.csv.xz", "a,b\n1,2\n")
    dst = tmp_path / "bad.parquet"
    with pytest.raises(x2p.SchemaError, match="missing required column 'missing_col'"):
        x2p.convert(src, dst, {"a": "int64", "missing_col": "float64"})
    assert not dst.exists()
    assert leftovers(tmp_path) == []


def test_extra_column_rejected(tmp_path, xz_writer):
    src = xz_writer("x.csv.xz", "a,b\n1,2\n")
    with pytest.raises(x2p.SchemaError, match="unexpected CSV column 'b'"):
        x2p.convert(src, tmp_path / "x.parquet", {"a": "int64"})


def test_default_dtype_wide_file(tmp_path, xz_writer):
    n_cols = 3000
    text = make_wide_csv(60, n_cols)
    src = xz_writer("wide.csv.xz", text)
    dst = tmp_path / "wide.parquet"
    stats = x2p.convert(src, dst, {"id": "category"}, default_dtype="float32", **SMALL)
    assert stats["columns"] == n_cols + 1
    assert stats["row_groups"] > 1
    df = pl.read_parquet(dst)
    assert df.shape == (60, n_cols + 1)
    assert df.schema["c0"] == pl.Float32
    first = text.splitlines()[1].split(",")
    assert df.row(0)[0] == first[0]
    assert df.row(0)[n_cols] == pytest.approx(float(first[n_cols]), rel=1e-6)


def test_no_header(tmp_path, xz_writer):
    src = xz_writer("nh.csv.xz", "1,a\n2,b\n3,c")  # no trailing newline
    dst = tmp_path / "nh.parquet"
    x2p.convert(src, dst, [("n", "int32"), ("s", "utf8")], has_header=False)
    assert pl.read_parquet(dst).to_dict(as_series=False) == {"n": [1, 2, 3], "s": ["a", "b", "c"]}
    with pytest.raises(ValueError, match="default_dtype requires has_header"):
        x2p.convert(src, dst, [("n", "int32")], has_header=False, default_dtype="int32")


def test_types(tmp_path, xz_writer):
    text = (
        "d,ts,dec,u8,b,big\n"
        "2024-02-29,2024-02-29T12:34:56.789,12.34,255,true,abc\n"
        "1970-01-01,1970-01-01T00:00:00,-0.50,0,false,\n"
    )
    src = xz_writer("t.csv.xz", text)
    dst = tmp_path / "t.parquet"
    x2p.convert(
        src, dst,
        {"d": "date32", "ts": "timestamp_ms", "dec": "decimal(10,2)", "u8": "uint8", "b": "bool", "big": "large_utf8"},
    )
    t = pq.read_table(dst)
    assert str(t.column("d")[0]) == "2024-02-29"
    assert t.column("ts").type == pa.timestamp("ms")
    assert str(t.column("dec")[1]) == "-0.50"
    assert t.column("u8").to_pylist() == [255, 0]
    assert t.column("b").to_pylist() == [True, False]


