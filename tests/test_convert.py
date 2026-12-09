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


def test_dictionary_falls_back_to_column_encoding(tmp_path, xz_writer):
    src = xz_writer("data.csv.xz", _random_table_csv(2000))
    dst = tmp_path / "out.parquet"
    # 4 KiB dictionary pages: the unique float/int columns overflow and fall back
    x2p.convert(src, dst, COLUMNS, dict_page_kb=4, dictionary_encoding=True)
    _, by_name = _encodings(dst)
    assert "BYTE_STREAM_SPLIT" in by_name["f64"].encodings
    assert "DELTA_BINARY_PACKED" in by_name["i64"].encodings
    # 5 distinct strings: the dictionary never overflows, so no fallback is needed
    assert by_name["txt"].encodings == ("PLAIN", "RLE", "RLE_DICTIONARY")
    assert pl.read_parquet(dst).height == 2000


def test_dictionary_disabled(tmp_path, xz_writer):
    src = xz_writer("data.csv.xz", _random_table_csv(2000))
    dst = tmp_path / "out.parquet"
    x2p.convert(src, dst, COLUMNS, dictionary_encoding=False, byte_stream_split=True)
    _, by_name = _encodings(dst)
    assert "BYTE_STREAM_SPLIT" in by_name["f64"].encodings
    assert "BYTE_STREAM_SPLIT" in by_name["f32"].encodings
    assert not any("DICTIONARY" in e for e in by_name["f64"].encodings)
    assert "DELTA_BINARY_PACKED" in by_name["i64"].encodings
    assert "DELTA_BYTE_ARRAY" in by_name["txt"].encodings
    assert any("DICTIONARY" in e for e in by_name["cat"].encodings)  # categorical: always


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


@pytest.mark.parametrize(
    ("text", "kwargs", "expected"),
    [
        ('a;b\n1;"x;y"\n', {"delimiter": ";"}, ["x;y"]),
        ('a,b\r\n1,"x\r\ny"\r\n2,z\r\n', {}, ["x\r\ny", "z"]),
        ('a,b\n1,"esc \\" q"\n', {"escape": "\\"}, ['esc " q']),
        ('a,b\n1,5" screen\n2,ok\n', {}, ['5" screen', "ok"]),
        ("a\tb\n1\tz\n", {"delimiter": "\t"}, ["z"]),
        ("a,b\n1,'q,r'\n", {"quote": "'"}, ["q,r"]),
    ],
)
def test_dialects(tmp_path, xz_writer, text, kwargs, expected):
    src = xz_writer("d.csv.xz", text)
    dst = tmp_path / "d.parquet"
    x2p.convert(src, dst, {"a": "int64", "b": "utf8"}, **kwargs)
    assert pl.read_parquet(dst)["b"].to_list() == expected


def test_latin1_encoding(tmp_path, xz_writer):
    src = xz_writer("l1.csv.xz", "nom,v\ncafé,1\nnaïve,2\n", encoding="latin-1")
    dst = tmp_path / "l1.parquet"
    with pytest.raises(x2p.CsvParseError, match="UTF-8"):
        x2p.convert(src, dst, {"nom": "utf8", "v": "int8"})
    x2p.convert(src, dst, {"nom": "utf8", "v": "int8"}, encoding="latin-1")
    assert pl.read_parquet(dst)["nom"].to_list() == ["café", "naïve"]


def test_concatenated_streams_and_legacy_lzma(tmp_path):
    part1 = lzma.compress(b"a,b\n1,x\n")
    part2 = lzma.compress(b"2,y\n")
    src = tmp_path / "multi.csv.xz"
    src.write_bytes(part1 + part2)
    dst = tmp_path / "multi.parquet"
    x2p.convert(src, dst, {"a": "int64", "b": "utf8"})
    assert pl.read_parquet(dst)["a"].to_list() == [1, 2]
    assert x2p.inspect_header(src)["xz_streams"] == 2

    legacy = write_xz(tmp_path / "legacy.csv.lzma", "a,b\n3,z\n", format=lzma.FORMAT_ALONE)
    x2p.convert(legacy, dst, {"a": "int64", "b": "utf8"})
    assert pl.read_parquet(dst)["a"].to_list() == [3]
    assert x2p.inspect_header(legacy)["format"] == "lzma/lzip"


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


def test_bad_row_error_reports_exact_line(tmp_path, xz_writer):
    lines = ["a,b"] + [f'{i},"t\n{i}"' for i in range(300)] + ["oops,x"] + [f"{i},z" for i in range(300)]
    src = xz_writer("bad.csv.xz", "\n".join(lines) + "\n")
    dst = tmp_path / "bad.parquet"
    # Each of the 300 rows spans 2 physical lines: header (1) + 600 lines -> bad row on line 602.
    with pytest.raises(x2p.CsvParseError, match=r"at line 602: .*record: oops,x"):
        x2p.convert(src, dst, {"a": "int64", "b": "utf8"}, csv_chunk_mb=0.001, parse_threads=4)
    assert not dst.exists()
    assert leftovers(tmp_path) == []


def test_skip_bad_rows(tmp_path, xz_writer):
    text = "a,b\n1,x\nbad,y\n3,z\n4,too,many\n5,w\n"
    src = xz_writer("skip.csv.xz", text)
    dst = tmp_path / "skip.parquet"
    stats = x2p.convert(src, dst, {"a": "int64", "b": "utf8"}, on_bad_rows="skip")
    assert stats["bad_rows"] == 2
    assert stats["bad_row_lines"] == [3, 5]
    assert "record: bad,y" in stats["bad_row_samples"][0]
    assert pl.read_parquet(dst)["a"].to_list() == [1, 3, 5]
    with pytest.raises(x2p.CsvParseError, match="max_bad_rows=1"):
        x2p.convert(src, dst, {"a": "int64", "b": "utf8"}, on_bad_rows="skip", max_bad_rows=1)


def test_truncated_rows(tmp_path, xz_writer):
    src = xz_writer("tr.csv.xz", "a,b,c\n1,2,3\n4\n")
    dst = tmp_path / "tr.parquet"
    cols = {"a": "int64", "b": "int64", "c": "int64"}
    with pytest.raises(x2p.CsvParseError, match="line 3"):
        x2p.convert(src, dst, cols)
    x2p.convert(src, dst, cols, allow_truncated_rows=True)
    assert pl.read_parquet(dst)["c"].to_list() == [3, None]


def test_truncate_zero_decimals(tmp_path, xz_writer):
    rows = [f"{i}{'.0' if i % 7 == 3 else ''},x" for i in range(5000)] + ["-12.000,y", ",z", "NA,w"]
    src = xz_writer("zd.csv.xz", "n,s\n" + "\n".join(rows) + "\n")
    dst = tmp_path / "zd.parquet"
    cols = {"n": "int32", "s": "str"}
    # Several chunks fail in parallel; any of them may be the one reported.
    with pytest.raises(x2p.CsvParseError, match=r"line \d+.*'\d+\.0'"):
        x2p.convert(src, dst, cols, null_values=["NA"], **SMALL)
    stats = x2p.convert(src, dst, cols, null_values=["NA"], truncate_zero_decimals=True, **SMALL)
    assert stats["bad_rows"] == 0
    table = pq.read_table(dst)
    assert table.schema.field("n").type == pa.int32()
    assert table["n"].to_pylist() == [*range(5000), -12, None, None]


def test_truncate_zero_decimals_rejects_other_decimals(tmp_path, xz_writer):
    src = xz_writer("zd2.csv.xz", "n\n1\n2.0\n3.5\n4\n")
    dst = tmp_path / "zd2.parquet"
    with pytest.raises(x2p.CsvParseError, match=r"line 4.*non-zero decimals"):
        x2p.convert(src, dst, {"n": "int64"}, truncate_zero_decimals=True)
    stats = x2p.convert(src, dst, {"n": "int64"}, truncate_zero_decimals=True, on_bad_rows="skip")
    assert stats["bad_row_lines"] == [4]
    assert pl.read_parquet(dst)["n"].to_list() == [1, 2, 4]


def test_truncate_zero_decimals_leaves_floats_alone(tmp_path, xz_writer):
    src = xz_writer("zd3.csv.xz", "n,f,g\n1.0,2.5,159.0\n2,0.75,-3.00\n")
    dst = tmp_path / "zd3.parquet"
    cols = {"n": "int64", "f": "float64", "g": "float32"}
    x2p.convert(src, dst, cols, truncate_zero_decimals=True)
    table = pq.read_table(dst)
    assert table.schema.field("f").type == pa.float64() and table.schema.field("g").type == pa.float32()
    assert table["n"].to_pylist() == [1, 2]
    assert table["f"].to_pylist() == [2.5, 0.75]
    assert table["g"].to_pylist() == [159.0, -3.0]
    # Decimals in the int column are still rejected while the float columns keep theirs.
    bad = xz_writer("zd4.csv.xz", "n,f,g\n2.5,2.5,1.0\n")
    with pytest.raises(x2p.CsvParseError, match="non-zero decimals"):
        x2p.convert(bad, dst, cols, truncate_zero_decimals=True)


def test_null_regex(tmp_path, xz_writer):
    src = xz_writer("n.csv.xz", "a\n1.5\n-\nnan\n\n")
    dst = tmp_path / "n.parquet"
    x2p.convert(src, dst, {"a": "float64"}, null_regex=r"^(?:-|)$")
    vals = pl.read_parquet(dst)["a"].to_list()
    assert vals[0] == 1.5 and vals[1] is None and vals[2] != vals[2]  # NaN stays NaN


def test_unclosed_quote_at_eof(tmp_path, xz_writer):
    src = xz_writer("uq.csv.xz", 'a,b\n1,ok\n2,"never closed\n3,x\n')
    with pytest.raises(x2p.CsvParseError, match="opened at line 3"):
        x2p.convert(src, tmp_path / "uq.parquet", {"a": "int64", "b": "utf8"})
    assert leftovers(tmp_path) == []


def test_unclosed_quote_hits_record_cap(tmp_path, xz_writer):
    body = "".join(f"{i},row {i}\n" for i in range(50_000))
    src = xz_writer("cap.csv.xz", 'a,b\n1,"oops\n' + body)
    with pytest.raises(x2p.CsvParseError, match="max_record_mb.*unclosed quote opened at line 2"):
        x2p.convert(src, tmp_path / "cap.parquet", {"a": "int64", "b": "utf8"}, max_record_mb=0.1, csv_chunk_mb=0.01)


def test_decoder_memlimit(tmp_path, xz_writer):
    src = xz_writer("big_dict.csv.xz", "a\n1\n", preset=9)  # 64 MiB dictionary
    with pytest.raises(x2p.DecompressionError, match="memory limit"):
        x2p.convert(src, tmp_path / "m.parquet", {"a": "int64"}, xz_memlimit_mb=8)


def test_corrupt_and_truncated_input(tmp_path, xz_writer):
    src = xz_writer("c.csv.xz", "a\n" + "1\n" * 10_000)
    data = src.read_bytes()
    trunc = tmp_path / "trunc.csv.xz"
    trunc.write_bytes(data[: len(data) // 2])
    with pytest.raises(x2p.DecompressionError):
        x2p.convert(trunc, tmp_path / "t.parquet", {"a": "int64"})
    junk = tmp_path / "junk.csv.xz"
    junk.write_bytes(b"definitely not xz data")
    with pytest.raises(x2p.DecompressionError):
        x2p.convert(junk, tmp_path / "j.parquet", {"a": "int64"})
    assert leftovers(tmp_path) == []


def test_empty_and_header_only(tmp_path, xz_writer):
    empty = xz_writer("empty.csv.xz", "")
    with pytest.raises(x2p.CsvParseError, match="no CSV header"):
        x2p.convert(empty, tmp_path / "e.parquet", {"a": "int64"})
    header_only = xz_writer("ho.csv.xz", "a,b")
    dst = tmp_path / "ho.parquet"
    stats = x2p.convert(header_only, dst, {"a": "int64", "b": "utf8"})
    assert stats["rows_written"] == 0
    t = pq.read_table(dst)
    assert t.num_rows == 0 and t.column_names == ["a", "b"]


def test_sort_by(tmp_path, xz_writer):
    rows = [f"{c},{v}" for v, c in enumerate("cabcab")]
    src = xz_writer("s.csv.xz", "k,v\n" + "\n".join(rows) + "\n")
    dst = tmp_path / "s.parquet"
    x2p.convert(src, dst, {"k": "utf8", "v": "int64"}, sort_by=["k", "v"])
    assert pl.read_parquet(dst)["k"].to_list() == list("aabbcc")
    with pytest.raises(x2p.SchemaError, match="sort_by"):
        x2p.convert(src, dst, {"k": "utf8", "v": "int64"}, sort_by=["nope"])


def test_max_row_group_rows_exact(tmp_path, xz_writer):
    src = xz_writer("r.csv.xz", "a\n" + "".join(f"{i}\n" for i in range(1000)))
    dst = tmp_path / "r.parquet"
    stats = x2p.convert(src, dst, {"a": "int32"}, max_row_group_rows=300, csv_batch_rows=128)
    md = pq.ParquetFile(dst).metadata
    assert stats["row_groups"] == md.num_row_groups == 4
    assert [md.row_group(i).num_rows for i in range(4)] == [300, 300, 300, 100]
    assert pl.read_parquet(dst)["a"].to_list() == list(range(1000))


def test_overwrite_and_paths(tmp_path, xz_writer):
    src = xz_writer("p.csv.xz", "a\n1\n")
    stats = x2p.convert(src, None, {"a": "int8"})
    default = tmp_path / "p.parquet"
    assert default.exists() and stats["rows_written"] == 1
    with pytest.raises(FileExistsError):
        x2p.convert(src, default, {"a": "int8"}, overwrite=False)
    with pytest.raises(FileNotFoundError):
        x2p.convert(tmp_path / "missing.xz", default, {"a": "int8"})
    with pytest.raises(FileNotFoundError):
        x2p.convert(src, tmp_path / "no_dir" / "x.parquet", {"a": "int8"})
    with pytest.raises(ValueError, match="must differ"):
        x2p.convert(src, src, {"a": "int8"})
    with pytest.raises(FileNotFoundError):
        x2p.inspect_header(tmp_path / "missing.xz")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"zstd_level": 23}, "zstd_level"),
        ({"statistics": "all"}, "statistics"),
        ({"writer_version": "v3"}, "writer_version"),
        ({"delimiter": ";;"}, "delimiter"),
        ({"on_bad_rows": "ignore"}, "on_bad_rows"),
        ({"encoding": "klingon"}, "encoding"),
        ({"null_regex": "("}, "null_regex"),
        ({"default_dtype": "complex"}, "unsupported dtype"),
        ({"max_row_group_rows": 0}, "max_row_group_rows"),
    ],
)
def test_invalid_options(tmp_path, xz_writer, kwargs, match):
    src = xz_writer("o.csv.xz", "a\n1\n")
    with pytest.raises(ValueError, match=match):
        x2p.convert(src, tmp_path / "o.parquet", {"a": "int8"}, **kwargs)
    assert not (tmp_path / "o.parquet").exists()


def test_unknown_dictionary_column(tmp_path, xz_writer):
    src = xz_writer("u.csv.xz", "a\n1\n")
    with pytest.raises(x2p.SchemaError, match="dictionary_encoding column 'nope'"):
        x2p.convert(src, tmp_path / "u.parquet", {"a": "int8"}, dictionary_encoding=["nope"])


def test_dictionary_auto_sees_repeats(tmp_path, xz_writer):
    # floats with few distinct values get a dictionary, unique ones do not
    text = "rep,uni\n" + "".join(f"{i % 7}.5,{i}.25\n" for i in range(5000))
    src = xz_writer("r.csv.xz", text)
    stats = x2p.convert(src, tmp_path / "r.parquet", {"rep": "float64", "uni": "float64"})
    assert stats["dictionary_columns"] == ["rep"]


def test_dictionary_encoding_rejects_other_strings(tmp_path, xz_writer):
    src = xz_writer("s.csv.xz", "a\n1\n")
    with pytest.raises(ValueError, match="dictionary_encoding"):
        x2p.convert(src, tmp_path / "s.parquet", {"a": "int8"}, dictionary_encoding="always")


def test_byte_stream_split_disabled(tmp_path, xz_writer):
    src = xz_writer("b.csv.xz", "x\n" + "".join(f"{i * 0.37}\n" for i in range(2000)))
    stats = x2p.convert(src, tmp_path / "b.parquet", {"x": "float64"}, byte_stream_split=False)
    assert stats["byte_stream_split_columns"] == []


def test_byte_stream_split_rejects_non_list(tmp_path, xz_writer):
    src = xz_writer("n.csv.xz", "a\n1.5\n")
    with pytest.raises(TypeError, match="byte_stream_split"):
        x2p.convert(src, tmp_path / "n.parquet", {"a": "float64"}, byte_stream_split=1)


def test_dictionary_encoding_rejects_non_list(tmp_path, xz_writer):
    src = xz_writer("n.csv.xz", "a\n1\n")
    with pytest.raises(TypeError, match="dictionary_encoding"):
        x2p.convert(src, tmp_path / "n.parquet", {"a": "int8"}, dictionary_encoding=1)


def test_byte_stream_split_auto_follows_the_data(tmp_path, xz_writer):
    # Both columns are unique (no dictionary). "walk": a random walk printed with 4 decimals,
    # which compresses better plain. "noise": constant leading bytes and random low mantissa
    # bytes, which compresses better split into byte streams.
    rng = random.Random(5)
    walk, lines = 0.0, ["walk,noise"]
    for _ in range(20_000):
        walk += rng.gauss(0, 0.5)
        lines.append(f"{walk:.4f},{1000 + rng.random()!r}")
    src = xz_writer("b.csv.xz", "\n".join(lines) + "\n")
    dst = tmp_path / "b.parquet"
    stats = x2p.convert(src, dst, {"walk": "float64", "noise": "float64"})
    assert stats["dictionary_columns"] == []
    assert stats["byte_stream_split_columns"] == ["noise"]
    _, by_name = _encodings(dst)
    assert "BYTE_STREAM_SPLIT" in by_name["noise"].encodings
    assert "BYTE_STREAM_SPLIT" not in by_name["walk"].encodings
    with pytest.raises(ValueError, match="byte_stream_split"):
        x2p.convert(src, dst, {"walk": "float64", "noise": "float64"}, byte_stream_split="sometimes")


def test_missing_columns(tmp_path, xz_writer):
    src = xz_writer("m.csv.xz", "a,b\n1,x\n2,y\n")
    dst = tmp_path / "m.parquet"
    cols = {"a": "int16", "gone": "float32", "b": "category", "also_gone": "str"}
    with pytest.raises(x2p.SchemaError, match="missing required column 'gone'"):
        x2p.convert(src, dst, cols)
    stats = x2p.convert(src, dst, cols, missing_columns="ignore", categorical_cols=["gone"])
    assert stats["missing_columns"] == ["gone", "also_gone"]
    table = pq.read_table(dst)
    assert table.column_names == ["a", "b"]
    assert table.schema.field("a").type == pa.int16()
    assert table["b"].to_pylist() == ["x", "y"]
    # With default_dtype, the output follows the header; skipped names do not matter.
    stats = x2p.convert(src, dst, {"gone": "int8"}, default_dtype="str", missing_columns="ignore")
    assert stats["missing_columns"] == ["gone"] and pq.read_table(dst).column_names == ["a", "b"]
    # Without misses the list is empty; sorting by a missing column is still an error.
    assert x2p.convert(src, dst, {"a": "int8", "b": "str"}, missing_columns="ignore")["missing_columns"] == []
    with pytest.raises(x2p.SchemaError, match="sort_by column 'gone'"):
        x2p.convert(src, dst, cols, missing_columns="ignore", sort_by=["gone"])
    with pytest.raises(ValueError, match="missing_columns"):
        x2p.convert(src, dst, cols, missing_columns="skip")


def test_large_column_compressed_in_pieces(tmp_path):
    # One text column of ~30 MB in memory: compressed in pieces by several workers, joined into
    # one column chunk per row group.
    rows = 400_000
    expected = [f"value {i * 7919 % 100_003} of row {i}, long enough to make a large column" for i in range(rows)]
    text = "id,txt\n" + "".join(f"{i},\"{v}\"\n" for i, v in enumerate(expected))
    src = tmp_path / "big.csv.xz"
    src.write_bytes(lzma.compress(text.encode(), preset=0))
    dst = tmp_path / "big.parquet"
    stats = x2p.convert(src, dst, {"id": "int64", "txt": "str"}, zstd_level=1, threads=4, column_piece_mb=8)
    assert stats["split_column_chunks"] >= 1
    table = pq.read_table(dst)
    assert table.num_rows == rows
    assert table["id"].to_pylist() == list(range(rows))
    assert table["txt"].to_pylist() == expected
    assert pl.read_parquet(dst)["txt"].to_list() == expected
    md = pq.ParquetFile(dst).metadata
    assert md.num_row_groups == stats["row_groups"]
    assert md.row_group(0).column(1).num_values == md.row_group(0).num_rows
