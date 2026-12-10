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

## ✨ Features

- 🚀 **Fast**: every stage runs at the same time on its own threads, and every column is compressed in parallel.
  A 39 GB table (750 MB as `.xz`) converts in under a minute and a half.
- 🗜️ **Small files**: ZSTD level 19 by default, with the best Parquet encoding chosen for each column.
- 📐 **Built for wide tables**: give the type of a few columns and a default for all the others.
- 🧹 **Robust with messy CSV**: quoted fields spanning lines, comment lines, custom null values, Latin-1 text,
  and malformed rows reported with their exact line number, or skipped.
- 🛡️ **Safe**: the output appears only once it is complete. Ctrl+C or an error leaves no partial file behind.
- 📚 **Many files at once**: `convert_many` converts a whole folder, sharing the cores between files.
- 📦 **Easy to install**: precompiled wheels for Linux, macOS and Windows, no dependency.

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

`convert` returns a dictionary describing the conversion (see [What `convert` returns](#-what-convert-returns)).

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
- **Listed columns that are not in the file** raise a `SchemaError`. With `missing_columns="ignore"`, they are
  skipped and listed in the result, so one mapping can serve several files.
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
| Integers written as `159.0` | `truncate_zero_decimals=True` (`159.5` is still an error) |
| A few malformed rows | `on_bad_rows="skip"` (up to `max_bad_rows`; listed in the result) |
| Malformed rows (default) | A `CsvParseError` giving the line number and the row |
| A quote that is never closed | A `CsvParseError` giving the line where it opened |
| Corrupt or truncated `.xz` | A `DecompressionError` |

`.xz` files made of several streams or blocks are supported, as are the older `.lzma` and `.lz` formats.
</details>

## ⚙️ Tuning

The defaults give the smallest files. The settings that matter most:

| Setting | Default | What it does |
| --- | --- | --- |
| `zstd_level` | `19` | Compression level, 1 to 22. Lower is faster and larger (see [Performance](#-performance)). Level 22 is no smaller than 19, only slower. |
| `row_group_mb` | `512` | Size of the row groups, before compression. Larger row groups compress better. |
| `dictionary_encoding` | `"auto"` | Dictionary encoding for the columns whose values repeat, chosen from a sample. `True` tries every column, `False` only categorical ones, or pass a list of columns. |
| `byte_stream_split` | `"auto"` | An encoding that helps some float columns, chosen from a sample. `True` or `False` forces it on or off. |
| `delta_encoding` | `True` | Delta encodings for integers, dates and strings. |
| `writer_version` | `"v2"` | Use `"v1"` and `delta_encoding=False` for old Parquet readers (Spark before 3.4, fastparquet). |
| `statistics` | `"none"` | Use `"chunk"` or `"page"` if you filter the files on column values. |
| `sort_by` | – | Sort the rows of each row group by these columns. Can shrink files a lot; row order is not kept. |
| `store_arrow_schema` | `False` | Store the Arrow schema, so that `category` columns are read back as categorical. |
| `threads` | cores − 3 | Worker threads, which parse and compress. Three cores are left for decompression, splitting the text into chunks, and headroom. |

<details>
<summary><strong>More settings: threads and memory</strong></summary>

Each conversion runs one thread that decompresses, one that cuts the text into chunks of whole rows, and
`threads` workers. A worker parses a chunk as soon as one is waiting, so that decompression never stalls, and
compresses columns the rest of the time.

| Setting | Default | What it does |
| --- | --- | --- |
| `parse_threads` | half of `threads` | Most workers parsing at the same time. |
| `parse_memory_mb` | 10% of RAM | Memory for the chunks being parsed. |
| `csv_chunk_mb` | 2 to 32 MiB | Size of the chunks, from the number of columns. |
| `encode_row_groups` | 2 to 8 | Most row groups compressed at the same time, from the available memory. |
| `column_piece_mb` | 16 data pages | Large columns are compressed in pieces by several workers. The file is slightly larger (about 1%); `0` turns this off. |
| `xz_threads` | `1` | Decompression threads. Helps only for `.xz` files made of several blocks (`xz -T0`): see `inspect_header()["xz_blocks"]`. |
| `xz_memlimit_mb` | `512` | Memory limit of the decompressor. |

Memory use is about 1.5 × `row_group_mb` for each row group being compressed, plus two more row groups being
prepared, plus `parse_memory_mb`. At ZSTD level 19 and above, each column being compressed also needs 50 to 90 MB.
</details>

## 📊 Performance

Intel Core i9-13950HX (32 threads), 11 GB of RAM, default settings (ZSTD level 19):

| Table (rows × columns) | `.xz` | CSV | Parquet | Time |
| --- | ---: | ---: | ---: | ---: |
| 647,776 × 32, text | 57 MB | 513 MB | 75 MB | 13 s |
| 1,360,526 × 2,049, integers | 100 MB | 5.6 GB | 128 MB | 12 s |
| 7,296 × 25,378, floats | 435 MB | 1.5 GB | 1,026 MB | 16 s |
| 59,103,083 × 32, text | 750 MB | 39 GB | 428 MB | 83 s |
| 1,360,526 × 778, floats | 1,549 MB | 5.5 GB | 1,924 MB | 71 s |
| 1,360,526 × 1,614, floats | 3,167 MB | 12.6 GB | 3,003 MB | 122 s |

Most tables convert in about the time it takes to decompress them: the other stages keep up. Text-heavy tables
are limited by the compression: for the 39 GB table, ZSTD level 3 takes 35 s for a 574 MB file, level 19 83 s for
428 MB.

## 📋 What `convert` returns

| Key | Meaning |
| --- | --- |
| `rows_written`, `columns`, `row_groups` | Size of the Parquet file |
| `parquet_bytes_out`, `compressed_bytes_read`, `decompressed_bytes` | Bytes written and read |
| `bad_rows`, `bad_row_lines`, `bad_row_samples` | Rows skipped with `on_bad_rows="skip"`: count, first 100 line numbers, first 10 rows |
| `missing_columns` | Listed columns not in the file, with `missing_columns="ignore"` |
| `dictionary_columns`, `byte_stream_split_columns` | Columns given these encodings |
| `elapsed_sec` | Total time |
| `decompress_sec`, `decompress_wait_sec` | Time spent decompressing, and waiting for the other stages |
| `split_sec`, `parse_sec`, `encode_sec`, `encode_cpu_sec` | Time spent in the other stages |
| `threads`, `parse_threads`, `split_column_chunks` | Threads used, and columns compressed in pieces |

A large `decompress_wait_sec` means that parsing or compression is the slowest stage; otherwise, decompression is.

Errors: `SchemaError`, `CsvParseError`, `DecompressionError` and `ConversionCancelledError` all derive from
`XzParquetError`. Invalid arguments raise `ValueError` or `TypeError`, and path problems `FileNotFoundError` or
`FileExistsError`.

## 🤝 Contributing

Bug reports and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) to set up a development
environment and run the tests.

## 📄 License

This project is licensed under the [MIT License](LICENSE).
