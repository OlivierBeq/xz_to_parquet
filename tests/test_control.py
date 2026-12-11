# -*- coding: utf-8 -*-

"""Cancellation, progress reporting, Ctrl+C and multi-file conversion."""

import _thread
import lzma
import os
import threading
import time
from pathlib import Path

import polars as pl
import pytest

import xz_to_parquet as x2p
from tests.conftest import leftovers, make_wide_csv, write_xz

SLOW = {"zstd_level": 19, "threads": 1, "parse_threads": 1, "csv_chunk_mb": 0.05, "row_group_mb": 0.5}


@pytest.fixture(scope="module")
def slow_file(tmp_path_factory) -> Path:
    """A file whose conversion with ``SLOW`` takes seconds: the tests interrupt it after 0.3-0.5 s and
    expect it to be still running (160,000 rows; the generated rows are repeated to keep this fixture fast)."""
    header, rows = make_wide_csv(20_000, 60, seed=3).split("\n", 1)
    path = tmp_path_factory.mktemp("slow") / "slow.csv.xz"
    return write_xz(path, header + "\n" + rows * 8, preset=0)


def test_progress_callback(tmp_path, xz_writer):
    src = xz_writer("p.csv.xz", make_wide_csv(2000, 5))
    calls = []
    x2p.convert(src, tmp_path / "p.parquet", {"id": "utf8"}, default_dtype="float64",
                progress=calls.append, progress_interval=0)
    assert calls and calls[-1]["done"] is True
    assert calls[-1]["rows"] == 2000
    assert calls[-1]["compressed_bytes_read"] == calls[-1]["compressed_bytes_total"] == src.stat().st_size
    assert all(not c["done"] for c in calls[:-1])


def test_progress_callback_exception_aborts(tmp_path, slow_file):
    class StopError(Exception):
        pass

    def boom(info):
        raise StopError("stop now")

    dst = tmp_path / "p.parquet"
    with pytest.raises(StopError, match="stop now"):
        x2p.convert(slow_file, dst, {"id": "utf8"}, default_dtype="float64", progress=boom, progress_interval=0)
    assert not dst.exists()
    assert leftovers(tmp_path) == []


def test_cancel_token(tmp_path, slow_file):
    token = x2p.CancelToken()
    assert not token.cancelled
    timer = threading.Timer(0.3, token.cancel)
    timer.start()
    dst = tmp_path / "c.parquet"
    t0 = time.monotonic()
    with pytest.raises(x2p.ConversionCancelledError):
        x2p.convert(slow_file, dst, {"id": "utf8"}, default_dtype="float64", cancel_token=token, **SLOW)
    assert time.monotonic() - t0 < 10
    assert token.cancelled
    assert not dst.exists()
    assert leftovers(tmp_path) == []


def test_ctrl_c_interrupts_convert(tmp_path, slow_file):
    timer = threading.Timer(0.3, _thread.interrupt_main)
    timer.start()
    dst = tmp_path / "k.parquet"
    with pytest.raises(KeyboardInterrupt):
        x2p.convert(slow_file, dst, {"id": "utf8"}, default_dtype="float64", **SLOW)
    timer.join()
    assert not dst.exists()
    assert leftovers(tmp_path) == []


def test_ctrl_c_interrupts_convert_many(tmp_path, slow_file):
    jobs = [(slow_file, tmp_path / f"o{i}.parquet") for i in range(3)]
    timer = threading.Timer(0.5, _thread.interrupt_main)
    timer.start()
    t0 = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        x2p.convert_many(jobs, {"id": "utf8"}, default_dtype="float64", max_workers=3, **SLOW)
    timer.join()
    assert time.monotonic() - t0 < 10
    assert not any(dst.exists() for _, dst in jobs)
    assert leftovers(tmp_path) == []


def test_convert_many(tmp_path):
    srcs = []
    for i in range(4):
        srcs.append(write_xz(tmp_path / f"f{i}.csv.xz", f"a,b\n{i},x\n{i + 10},y\n"))
    seen = set()
    results = x2p.convert_many(srcs, {"a": "int64", "b": "utf8"}, max_workers=2,
                               progress=lambda i, info: seen.add(i), progress_interval=0)
    assert [r.ok for r in results] == [True] * 4
    assert [r.output_path.name for r in results] == [f"f{i}.parquet" for i in range(4)]
    assert seen == {0, 1, 2, 3}
    for i, r in enumerate(results):
        assert pl.read_parquet(r.output_path)["a"].to_list() == [i, i + 10]


def test_convert_many_errors(tmp_path):
    good = write_xz(tmp_path / "good.csv.xz", "a\n1\n")
    bad = write_xz(tmp_path / "bad.csv.xz", "a\nnope\n")
    results = x2p.convert_many([good, bad], {"a": "int64"}, raise_on_error=False)
    assert results[0].ok and not results[1].ok
    assert isinstance(results[1].error, x2p.CsvParseError)
    with pytest.raises(x2p.CsvParseError):
        x2p.convert_many([good, bad], {"a": "int64"})
    with pytest.raises(ValueError, match="same output"):
        x2p.convert_many([(good, tmp_path / "o.parquet"), (bad, tmp_path / "o.parquet")], {"a": "int64"})
    with pytest.raises(TypeError, match="output_path"):
        x2p.convert_many([good], {"a": "int64"}, output_path=tmp_path / "x.parquet")
    assert x2p.convert_many([], {"a": "int64"}) == []


def test_high_zstd_oversubscription_warning(tmp_path):
    srcs = [write_xz(tmp_path / f"w{i}.csv.xz", "a\n1\n") for i in range(2)]
    with pytest.warns(ResourceWarning, match="worker threads"):
        x2p.convert_many(srcs, {"a": "int64"}, max_workers=2, threads=(os.cpu_count() or 1) + 1)


def test_raising_final_progress_leaves_no_output(tmp_path, xz_writer):
    # On a tiny file the only progress call is the final one (done=True); it runs before the
    # atomic rename, so raising from it must not leave the output behind.
    src = xz_writer("tiny.csv.xz", "a\n1\n")
    dst = tmp_path / "tiny.parquet"

    def boom(info):
        raise RuntimeError("nope")

    with pytest.raises(RuntimeError, match="nope"):
        x2p.convert(src, dst, {"a": "int64"}, progress=boom, progress_interval=60)
    assert not dst.exists()
    assert leftovers(tmp_path) == []


def test_progress_interval_limits_calls(tmp_path, slow_file):
    # Progress is checked every 100 ms, but the callback only runs once per interval.
    token = x2p.CancelToken()
    timer = threading.Timer(0.3, token.cancel)
    timer.start()
    calls = []
    with pytest.raises(x2p.ConversionCancelledError):
        x2p.convert(slow_file, tmp_path / "i.parquet", {"id": "utf8"}, default_dtype="float64",
                    cancel_token=token, progress=calls.append, progress_interval=60, **SLOW)
    timer.join()
    assert len(calls) == 1 and calls[0]["done"] is False
    assert leftovers(tmp_path) == []


def test_progress_exception_while_reading_rows(tmp_path):
    # 110 MB of rows, and row groups too large to fill: the exception is raised while rows are
    # being read, before any row group is complete.
    text = "".join(f"{i},{i * 0.5}\n" for i in range(50_000)).encode()
    src = tmp_path / "rows.csv.xz"
    src.write_bytes(lzma.compress(b"a,b\n") + lzma.compress(text, preset=0) * 160)
    seen = []

    def stop_after_first_rows(info):
        seen.append(info)
        if info["rows"] > 0:
            raise LookupError("enough rows")

    dst = tmp_path / "r.parquet"
    with pytest.raises(LookupError, match="enough rows"):
        x2p.convert(src, dst, {"a": "int64", "b": "float64"}, progress=stop_after_first_rows, progress_interval=0,
                    threads=1, parse_threads=1, csv_chunk_mb=0.05, row_group_mb=4096)
    last = seen[-1]
    assert last["rows"] > 0 and last["row_groups"] == 0 and not last["done"]
    assert last["decompressed_bytes"] < 160 * len(text)
    assert not dst.exists() and leftovers(tmp_path) == []
