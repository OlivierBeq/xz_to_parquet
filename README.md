<div align="center">

  # 🗜️ xz-to-parquet

  [![PyPI version](https://img.shields.io/pypi/v/xz-to-parquet.svg)](https://pypi.org/project/xz-to-parquet/)
  [![Supported Python versions](https://img.shields.io/pypi/pyversions/xz-to-parquet.svg)](https://pypi.org/project/xz-to-parquet/)
  [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
  [![Tests](https://github.com/OlivierBeq/xz_to_parquet/actions/workflows/ci.yml/badge.svg)](https://github.com/OlivierBeq/xz_to_parquet/actions/workflows/ci.yml)
  [![Rust 1.89+](https://img.shields.io/badge/Rust-1.89%2B-orange.svg)](https://www.rust-lang.org)
  [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
</div>

Convert large **`.xz`**-compressed CSV and TSV files to **ZSTD-compressed Parquet** in a single pass, from Python.
Decompression, parsing and compression run in parallel in a Rust extension: no temporary files, no pandas, and no
memory spent on the whole table. It is built for very wide tables, up to tens of thousands of columns.

## 📦 Installation

```bash
pip install xz-to-parquet
```

Wheels are provided for CPython 3.11 and later on Linux (x86-64 and ARM64, glibc and musl), macOS (Apple Silicon
and Intel) and Windows (x64 and ARM64).

<details>
<summary><strong>⚠️ <code>pip</code> tries to compile the package</strong></summary>

When no wheel matches your platform, pip builds `xz-to-parquet` from source. This needs a Rust toolchain (1.89 or
newer, from [rustup.rs](https://rustup.rs)) and a C compiler (the Visual Studio Build Tools on Windows). Install
them, then run `pip install xz-to-parquet` again.
</details>

## 🛠️ Requirements

- Python 3.11+ (no other Python dependency)

Reading the Parquet files back needs a Parquet reader, such as [Polars](https://pola.rs),
[pandas](https://pandas.pydata.org) or [PyArrow](https://arrow.apache.org/docs/python/).

## 💡 Usage

### Quickstart

```python
import xz_to_parquet as x2p

stats = x2p.convert(
    "measurements.csv.xz",
    "measurements.parquet",
    columns={"sample_id": "category", "run": "int32"},  # the columns that need a specific type
    default_dtype="float32",                             # the type of all the other columns
    null_values=["NA", "NULL"],
)
print(stats["rows_written"], stats["elapsed_sec"])
```

### Column types

`columns` maps column names to types: `{"name": dtype}` or `[("name", dtype), ...]`. A type can be:

- a name: `float64`, `float32`, `int64` to `int8`, `uint64` to `uint8`, `utf8` (or `str`), `bool`, `category`,
  `date32`, `timestamp_s` / `_ms` / `_us` / `_ns` or `decimal(p,s)`;
- a Python type (`float`, `int`, `str`, `bool`);
- a NumPy, pandas, PyArrow or Polars type.

Which columns are written:

- **With `default_dtype`**: every column of the file, in file order.
- **Without `default_dtype`**: only the listed columns, in the order given. Other columns of the file raise a
  `SchemaError`, unless `allow_extra_columns=True`, which skips them.
- **Listed columns that are not in the file** raise a `SchemaError`.
- **Files without a header**: pass `has_header=False`; `columns` then gives the columns in file order.

To see the columns of a file without decompressing it:

```python
>>> x2p.inspect_header("measurements.csv.xz")
{'columns': ['sample_id', 'run', 'f0', ...], 'header_line': 1, 'format': 'xz',
 'xz_streams': 1, 'xz_blocks': 1, 'uncompressed_size': 21474836480}
```

### Many files

```python
from pathlib import Path

results = x2p.convert_many(
    sorted(Path("data").glob("*.csv.xz")),  # each file is written next to it, as <name>.parquet
    columns={"sample_id": "category"},
    default_dtype="float32",
    max_workers=4,                          # files converted at the same time
)
failed = [r for r in results if not r.ok]
```

Decompressing one `.xz` file uses one core, so converting several files at once is the best way to use a
machine with many cores. `convert_many` shares the cores and memory between the files.

### Stopping a conversion

Ctrl+C stops every running conversion within a fraction of a second and leaves no partial file. From another
thread, use a `CancelToken`:

```python
token = x2p.CancelToken()
# in another thread: token.cancel()
x2p.convert("a.csv.xz", "a.parquet", columns, cancel_token=token)  # raises ConversionCancelledError
```

To follow a long conversion, pass `progress=callback`. The callback receives a dictionary with the rows written
and the bytes read so far, about once a second (`progress_interval`).

<details>
<summary><strong>Messy CSV</strong></summary>

| Situation | Option |
| --- | --- |
| Tab-separated or other delimiters | `delimiter="\t"` |
| Quoted fields containing delimiters, newlines or `""` | Always handled |
| Backslash escapes (`\"`) | `escape="\\"` |
| Comment lines (`# ...`) | `comment="#"` |
| UTF-8 byte order mark, Windows line endings | Always handled |
| Null values such as `NA` or `NULL` | `null_values=["NA", "NULL"]` or `null_regex=...` (empty fields are always null) |
| Latin-1 or Windows-1252 text | `encoding="latin-1"` or `encoding="cp1252"` |
| Rows with missing fields at the end | `allow_truncated_rows=True` (the missing fields are null) |
| A few malformed rows | `on_bad_rows="skip"` (up to `max_bad_rows`; listed in the result) |
| Malformed rows (default) | A `CsvParseError` giving the line number and the row |
| A quote that is never closed | A `CsvParseError` giving the line where it opened |
| Corrupt or truncated `.xz` | A `DecompressionError` |

`.xz` files made of several streams or blocks are supported, as are the older `.lzma` and `.lz` formats.
</details>

## 📄 License

This project is licensed under the [MIT License](LICENSE).
