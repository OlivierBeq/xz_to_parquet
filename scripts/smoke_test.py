#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Convert a small generated file with the installed xz_to_parquet, using only the standard library.

Used by the release workflow where the test dependencies (pyarrow, polars) have no wheels, such as
Alpine Linux (musl) and Windows on Arm, and after publishing, on a wheel installed from PyPI.

    python scripts/smoke_test.py
"""

import lzma
import platform
import sys
import tempfile
from pathlib import Path

import xz_to_parquet as x2p

ROWS = 20_000


def main() -> None:
    """Convert a CSV with text, integer, float and categorical columns, and check the result."""
    lines = ["id,name,count,value,group"]
    lines += [f"{i},name {i},{i % 97},{i / 7:.4f},g{i % 5}" for i in range(ROWS)]
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "table.csv.xz"
        dst = Path(tmp) / "table.parquet"
        src.write_bytes(lzma.compress(("\n".join(lines) + "\n").encode()))
        stats = x2p.convert(
            src,
            dst,
            {"id": "int64", "name": "str", "count": "int32", "value": "float64", "group": "category"},
            zstd_level=3,
        )
        data = dst.read_bytes()
    if stats["rows_written"] != ROWS or stats["columns"] != 5:
        sys.exit(f"wrong result: {stats}")
    if data[:4] != b"PAR1" or data[-4:] != b"PAR1":
        sys.exit("the output is not a Parquet file")
    print(  # noqa: T201 - reports what was tested
        f"ok: xz_to_parquet {x2p.__version__}, {ROWS} rows, {len(data)} bytes, "
        f"{platform.machine()} {platform.system()}, Python {platform.python_version()}",
    )


if __name__ == "__main__":
    main()
