# -*- coding: utf-8 -*-

"""The compiled bindings: their own argument checks, defaults and error classes."""

import polars as pl
import pytest

import xz_to_parquet as x2p
from tests.conftest import leftovers
from xz_to_parquet import _core


def test_core_defaults(tmp_path, xz_writer):
    # Only the required arguments: every keyword falls back to the binding's own default.
    src = xz_writer("d.csv.xz", "a,b\n1,x\n2,x\n")
    dst = tmp_path / "d.parquet"
    stats = _core.convert(str(src), str(dst), [("a", "int64"), ("b", "utf8")])
    assert stats["rows_written"] == 2 and stats["threads"] == 4
    assert stats["missing_columns"] == []
    assert pl.read_parquet(dst).to_dict(as_series=False) == {"a": [1, 2], "b": ["x", "x"]}


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"on_bad_rows": "ignore"}, "on_bad_rows must be 'error' or 'skip', got \"ignore\""),
        ({"missing_columns": "skip"}, "missing_columns must be 'error' or 'ignore'"),
        ({"zstd_level": 0}, "zstd_level must be between 1 and 22"),
        ({"delimiter": ";;"}, "delimiter must be a single ASCII character, got \";;\""),
        ({"quote": "é"}, "quote must be a single ASCII character"),
        ({"escape": ""}, "escape must be a single ASCII character"),
        ({"comment": "//"}, "comment must be a single ASCII character"),
    ],
)
def test_core_rejects_invalid_choices(tmp_path, xz_writer, kwargs, match):
    src = xz_writer("c.csv.xz", "a\n1\n")
    with pytest.raises(ValueError, match=match):
        _core.convert(str(src), str(tmp_path / "c.parquet"), [("a", "int64")], **kwargs)
    assert list(tmp_path.iterdir()) == [src]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"xz_memlimit_mb": 0}, "xz_memlimit_mb must be > 0"),
        ({"csv_batch_rows": 0}, "csv_batch_rows / data_page_rows must be > 0"),
        ({"data_page_rows": 0}, "csv_batch_rows / data_page_rows must be > 0"),
        ({"row_group_mb": 0}, "row_group_mb must be > 0"),
        ({"row_group_mb": float("nan")}, "row_group_mb must be > 0"),
        ({"parse_memory_mb": float("inf")}, "parse_memory_mb must be > 0"),
        ({"csv_chunk_mb": -1}, "csv_chunk_mb must be > 0"),
        ({"max_record_mb": 0}, "max_record_mb must be > 0"),
        ({"column_piece_mb": -2}, "column_piece_mb must be > 0"),
        ({"encode_row_groups": 0}, "encode_row_groups must be >= 1"),
    ],
)
def test_numeric_option_limits(tmp_path, xz_writer, kwargs, match):
    src = xz_writer("n.csv.xz", "a\n1\n")
    with pytest.raises(ValueError, match=match):
        x2p.convert(src, tmp_path / "n.parquet", {"a": "int64"}, **kwargs)
    assert not (tmp_path / "n.parquet").exists()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"delimiter": ";;"}, "delimiter must be a single ASCII character"),
        ({"quote": "«"}, "quote must be a single ASCII character"),
        ({"escape": "ab"}, "escape must be a single ASCII character"),
        ({"comment": ""}, "comment must be a single ASCII character"),
        ({"encoding": "klingon"}, "encoding"),
    ],
)
def test_inspect_header_rejects_invalid_dialect(xz_writer, kwargs, match):
    src = xz_writer("h.csv.xz", "a,b\n1,2\n")
    with pytest.raises(ValueError, match=match):
        x2p.inspect_header(src, **kwargs)


def test_inspect_header_edge_cases(tmp_path, xz_writer):
    # BOM, comments and blank lines before a header that ends the file without a line end.
    src = xz_writer("e.csv.xz", "﻿# note\n\nx;y")
    header = x2p.inspect_header(src, delimiter=";", comment="#")
    assert header["columns"] == ["x", "y"] and header["header_line"] == 3
    assert header["format"] == "xz" and header["uncompressed_size"] == len("﻿# note\n\nx;y".encode())
    for name, text in [("empty.csv.xz", ""), ("comments.csv.xz", "# a\n# b\n"), ("quote.csv.xz", '"a,b\n')]:
        with pytest.raises(x2p.CsvParseError, match="contains no CSV header"):
            x2p.inspect_header(xz_writer(name, text), comment="#")
    junk = tmp_path / "junk.csv.xz"
    junk.write_bytes(b"not compressed")
    with pytest.raises(x2p.DecompressionError, match="junk.csv.xz"):
        x2p.inspect_header(junk)


def test_cancel_token_repr():
    token = x2p.CancelToken()
    assert repr(token) == "CancelToken(cancelled=False)"
    token.cancel()
    assert repr(token) == "CancelToken(cancelled=True)"


def test_output_folder_is_not_replaced(tmp_path, xz_writer):
    src = xz_writer("o.csv.xz", "a\n1\n")
    dst = tmp_path / "o.parquet"
    dst.mkdir()
    with pytest.raises(x2p.XzParquetError, match="cannot move") as info:
        x2p.convert(src, dst, {"a": "int64"})
    assert type(info.value) is x2p.XzParquetError
    assert dst.is_dir() and leftovers(tmp_path) == []


def test_core_keeps_existing_output(tmp_path, xz_writer):
    src = xz_writer("k.csv.xz", "a\n1\n")
    dst = tmp_path / "k.parquet"
    dst.write_bytes(b"keep me")
    with pytest.raises(x2p.XzParquetError, match="already exists"):
        _core.convert(str(src), str(dst), [("a", "int64")], overwrite=False)
    assert dst.read_bytes() == b"keep me"


def test_null_values_including_empty_string(tmp_path, xz_writer):
    src = xz_writer("nv.csv.xz", "a,b\n1.5,x\nNA,\n,NA\n")
    dst = tmp_path / "nv.parquet"
    x2p.convert(src, dst, {"a": "float64", "b": "str"}, null_values=["", "NA"])
    assert pl.read_parquet(dst).to_dict(as_series=False) == {"a": [1.5, None, None], "b": ["x", None, None]}


def test_skip_bad_rows_without_limit(tmp_path, xz_writer):
    src = xz_writer("s.csv.xz", "a\n" + "".join(f"{i}\nbad{i}\n" for i in range(20)))
    dst = tmp_path / "s.parquet"
    stats = x2p.convert(src, dst, {"a": "int64"}, on_bad_rows="skip", max_bad_rows=None)
    assert stats["rows_written"] == 20 and stats["bad_rows"] == 20
    assert stats["bad_row_lines"] == list(range(3, 43, 2))
    assert len(stats["bad_row_samples"]) == 10 and stats["bad_row_samples"][0].startswith("line 3:")
    assert pl.read_parquet(dst)["a"].to_list() == list(range(20))


def test_column_pieces_disabled(tmp_path, xz_writer):
    src = xz_writer("p.csv.xz", "t\n" + "".join(f"text {i}\n" for i in range(150_000)))
    dst = tmp_path / "p.parquet"
    split = x2p.convert(src, dst, {"t": "str"}, zstd_level=1, column_piece_mb=1, threads=4)
    assert split["split_column_chunks"] >= 1
    whole = x2p.convert(src, dst, {"t": "str"}, zstd_level=1, column_piece_mb=0, threads=4)
    assert whole["split_column_chunks"] == 0
    assert pl.read_parquet(dst)["t"].to_list() == [f"text {i}" for i in range(150_000)]
