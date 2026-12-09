# -*- coding: utf-8 -*-

"""Public Python API of xz_to_parquet."""

import os
import sys
import threading
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from . import _core
from ._core import CancelToken
from ._dtypes import normalize_columns, normalize_dtype

PathLike = str | os.PathLike[str]
ColumnsLike = Mapping[str, Any] | Iterable[tuple[str, Any]] | None
ProgressCallback = Callable[[dict[str, Any]], Any]

_COMPRESSED_SUFFIXES = (".xz", ".lzma", ".lz", ".txz")
_TEXT_SUFFIXES = (".csv", ".tsv", ".txt", ".dat")


def _total_memory() -> int:
    """Installed RAM in bytes (8 GiB if it cannot be determined)."""
    try:
        if sys.platform == "win32":
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [  # noqa: RUF012 - ctypes layout
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemStatus()
            status.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys)
        else:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        pass
    return 8 << 30


def _auto_encode_row_groups(row_group_mb: float, memory_share: float = 1.0) -> int:
    """Row groups compressed at once: as many as fit in 25% of RAM, each using 1.5 x its size."""
    if not row_group_mb > 0:
        return 2  # the invalid size is reported by the core
    budget = 0.25 * memory_share * _total_memory()
    per_row_group = 1.5 * row_group_mb * (1 << 20)
    return max(2, min(8, int(budget // per_row_group)))


def _cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))  # respects cgroup/taskset CPU limits on Linux
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def _auto_threads(total: int) -> int:
    """Worker threads for one file: three cores are left for the decoder, the splitter and headroom."""
    return max(1, total - 3)


def _auto_parse_memory_mb(memory_share: float = 1.0) -> float:
    """Memory for CSV chunks in flight: about 10% of RAM (times ``memory_share``), >= 256 MiB."""
    return max(256.0, 0.10 * memory_share * _total_memory() / (1 << 20))


def default_output_path(input_path: PathLike) -> Path:
    """Return the default Parquet path for an input file: ``data.csv.xz`` -> ``data.parquet``."""
    p = Path(input_path)
    name = p.name
    for suffix in _COMPRESSED_SUFFIXES:
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
            break
    for suffix in _TEXT_SUFFIXES:
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
            break
    return p.with_name(name + ".parquet")


def _single_char(value: str | None, name: str) -> str | None:
    if value is not None and (not isinstance(value, str) or len(value) != 1):
        raise ValueError(f"{name} must be a single character, got {value!r}")
    return value


def convert(
    input_path: PathLike,
    output_path: PathLike | None = None,
    columns: ColumnsLike = None,
    *,
    default_dtype: Any = None,
    categorical_cols: Sequence[str] = (),
    dictionary_encoding: Literal["auto"] | bool | Sequence[str] = "auto",
    byte_stream_split: Literal["auto"] | bool | Sequence[str] = "auto",
    delta_encoding: bool = True,
    delimiter: str = ",",
    quote: str = '"',
    escape: str | None = None,
    comment: str | None = None,
    has_header: bool = True,
    allow_extra_columns: bool = False,
    allow_truncated_rows: bool = False,
    missing_columns: Literal["error", "ignore"] = "error",
    truncate_zero_decimals: bool = False,
    null_values: Sequence[str] | None = None,
    null_regex: str | None = None,
    encoding: str | None = None,
    on_bad_rows: Literal["error", "skip"] = "error",
    max_bad_rows: int | None = 1000,
    zstd_level: int = 19,
    writer_version: Literal["v1", "v2"] = "v2",
    statistics: Literal["none", "chunk", "page"] = "none",
    write_page_index: bool = False,
    store_arrow_schema: bool = False,
    sort_by: Sequence[str] = (),
    row_group_mb: float = 512,
    max_row_group_rows: int | None = None,
    encode_row_groups: int | None = None,
    data_page_kb: int = 4096,
    data_page_rows: int | None = None,
    dict_page_kb: int = 4096,
    xz_threads: int = 1,
    xz_memlimit_mb: int = 512,
    threads: int | None = None,
    column_piece_mb: float | None = None,
    parse_threads: int | None = None,
    parse_memory_mb: float | None = None,
    csv_chunk_mb: float | None = None,
    csv_batch_rows: int | None = None,
    max_record_mb: float | None = None,
    overwrite: bool = True,
    cancel_token: CancelToken | None = None,
    progress: ProgressCallback | None = None,
    progress_interval: float = 1.0,
) -> dict[str, Any]:
    r"""Convert an XZ-compressed CSV file to a ZSTD-compressed Parquet file, in a single pass.

    Decompression, parsing and compression run in parallel, outside the GIL. The output is
    written to a temporary file and renamed once complete, so a failed or cancelled conversion
    leaves no file behind.

    Args:
        input_path: the ``.xz``, ``.lzma`` or ``.lz`` file.
        output_path: the Parquet file (default: next to the input, see
            :func:`default_output_path`).
        columns: column types, as ``{name: dtype}`` or ``[(name, dtype), ...]``. A type is a
            name (``float64``, ``float32``, ``int64`` to ``int8``, ``uint64`` to ``uint8``,
            ``utf8``, ``large_utf8``, ``bool``, ``category``, ``date32``,
            ``timestamp_s``/``_ms``/``_us``/``_ns``, ``decimal(p,s)``), a Python type, or a NumPy,
            pandas, PyArrow or Polars type. Without ``default_dtype``, only these columns are
            written, in this order.

    Schema
        default_dtype: type of the columns not listed in ``columns``. All the columns of the
            file are then written, in file order.
        categorical_cols: columns that are always dictionary-encoded.
        allow_extra_columns: skip the columns of the file that are not in ``columns`` instead of
            raising ``SchemaError``.
        missing_columns: ``"error"`` (default) raises ``SchemaError`` when a listed column is not
            in the file; ``"ignore"`` skips it and lists it in the result.

    CSV format
        delimiter, quote, escape, comment: single characters. ``comment`` lines are skipped.
        has_header: whether the first line holds the column names. Without a header,
            ``columns`` gives the columns in file order.
        null_values: strings read as null, such as ``["NA", "NULL"]``. Empty fields are always
            null. ``null_regex`` takes a regular expression instead.
        encoding: text encoding, such as ``"latin-1"`` or ``"cp1252"`` (default UTF-8).
        allow_truncated_rows: accept rows with missing fields at the end (they are null).
        truncate_zero_decimals: accept ``159.0`` in integer columns. Other decimals, such as
            ``159.5``, are still an error.
        on_bad_rows: ``"error"`` (default) raises ``CsvParseError`` with the line number;
            ``"skip"`` skips malformed rows, up to ``max_bad_rows``.

    Parquet file
        zstd_level: compression level, 1 to 22 (default 19). Lower is faster and larger.
        writer_version: ``"v2"`` (default) or ``"v1"`` for old Parquet readers.
        dictionary_encoding: ``"auto"`` (default) uses a dictionary for the columns whose values
            repeat, chosen from a sample. ``True`` tries every column, ``False`` only the
            categorical ones; or a list of columns.
        byte_stream_split: ``"auto"`` (default) uses BYTE_STREAM_SPLIT for the float columns it
            makes smaller, chosen from a sample. ``True``, ``False``, or a list of columns.
        delta_encoding: delta encodings for integers, dates and strings (default True).
        statistics: ``"none"`` (default), ``"chunk"`` or ``"page"``.
        write_page_index: write the page index (default False).
        store_arrow_schema: store the Arrow schema, so that ``category`` columns are read back
            as categorical.
        sort_by: sort the rows of each row group by these columns.
        row_group_mb: size of a row group before compression, in MiB (default 512).
        max_row_group_rows: most rows in a row group.
        data_page_kb, data_page_rows, dict_page_kb: page size limits.

    Speed and memory
        threads: worker threads, which parse and compress (default: cores minus 3).
        parse_threads: most workers parsing at once (default: half of ``threads``).
        parse_memory_mb: memory for the chunks being parsed (default: 10% of RAM).
        encode_row_groups: most row groups compressed at once (default: 2 to 8, from RAM).
        column_piece_mb: large columns are compressed in pieces of this size by several
            workers (default: 16 data pages). ``0`` turns this off.
        xz_threads: decompression threads; helps only for ``.xz`` files made of several
            blocks. ``0`` means one per core.
        xz_memlimit_mb: memory limit of the decompressor.
        csv_chunk_mb: size of the chunks handed to the workers (default: from the column count).
        csv_batch_rows: rows per parsed batch (default: from the column count).
        max_record_mb: largest allowed row. Reaching it usually means a quote is never closed.

    Control
        overwrite: replace an existing output file (default True).
        cancel_token: a :class:`CancelToken`; ``cancel()`` stops the conversion.
        progress: function called every ``progress_interval`` seconds with a dict (``rows``,
            ``row_groups``, ``compressed_bytes_read``, ``compressed_bytes_total``,
            ``decompressed_bytes``, ``done``). An exception raised by it stops the conversion.

    Returns:
        A dict describing the conversion: ``rows_written``, ``columns``, ``row_groups``,
        ``bad_rows``, byte counts, ``elapsed_sec``, the time spent in each stage, and the
        threads used.

    Raises:
        FileNotFoundError, FileExistsError, ValueError, TypeError, SchemaError, CsvParseError,
        DecompressionError, ConversionCancelledError.
    """
    src = Path(input_path)
    if not src.is_file():
        raise FileNotFoundError(f"input file not found: {src}")
    dst = Path(output_path) if output_path is not None else default_output_path(src)
    if not dst.parent.is_dir():
        raise FileNotFoundError(f"output directory does not exist: {dst.parent}")
    if dst.exists() and not overwrite:
        raise FileExistsError(f"output file exists (pass overwrite=True to replace it): {dst}")
    if dst.resolve() == src.resolve():
        raise ValueError("output_path must differ from input_path")

    for value, name in ((delimiter, "delimiter"), (quote, "quote"), (escape, "escape"), (comment, "comment")):
        _single_char(value, name)
    if on_bad_rows not in ("error", "skip"):
        raise ValueError(f"on_bad_rows must be 'error' or 'skip', got {on_bad_rows!r}")

    dictionary_auto = False
    if isinstance(dictionary_encoding, str):
        if dictionary_encoding != "auto":
            raise ValueError(f"dictionary_encoding must be 'auto', a bool or column names, got {dictionary_encoding!r}")
        dictionary_cols: list[str] | None = None
        dictionary_auto = True
    elif dictionary_encoding is True:
        dictionary_cols = None
    elif dictionary_encoding is False:
        dictionary_cols = []
    elif isinstance(dictionary_encoding, Iterable):
        dictionary_cols = list(dictionary_encoding)
    else:
        raise TypeError(f"dictionary_encoding must be 'auto', a bool or column names, got {dictionary_encoding!r}")
    if encode_row_groups is None:
        encode_row_groups = _auto_encode_row_groups(row_group_mb)

    bss_auto = False
    if isinstance(byte_stream_split, str):
        if byte_stream_split != "auto":
            raise ValueError(f"byte_stream_split must be 'auto', a bool or column names, got {byte_stream_split!r}")
        bss: list[str] | None = None
        bss_auto = True
    elif byte_stream_split is True:
        bss = None
    elif byte_stream_split is False:
        bss = []
    elif isinstance(byte_stream_split, Iterable):
        bss = list(byte_stream_split)
    else:
        raise TypeError(f"byte_stream_split must be 'auto', a bool or column names, got {byte_stream_split!r}")

    if threads is None:
        threads = _auto_threads(_cpu_count())
    if parse_memory_mb is None:
        parse_memory_mb = _auto_parse_memory_mb()
    return _core.convert(
        os.fspath(src),
        os.fspath(dst),
        normalize_columns(columns),
        default_dtype=normalize_dtype(default_dtype) if default_dtype is not None else None,
        categorical_cols=list(categorical_cols),
        dictionary_cols=dictionary_cols,
        dictionary_auto=dictionary_auto,
        byte_stream_split_cols=bss,
        byte_stream_split_auto=bss_auto,
        delta_encoding=delta_encoding,
        delimiter=delimiter,
        quote=quote,
        escape=escape,
        comment=comment,
        has_header=has_header,
        allow_extra_columns=allow_extra_columns,
        allow_truncated_rows=allow_truncated_rows,
        missing_columns=missing_columns,
        truncate_zero_decimals=truncate_zero_decimals,
        null_regex=null_regex,
        null_values=list(null_values or ()),
        encoding=encoding,
        on_bad_rows=on_bad_rows,
        max_bad_rows=max_bad_rows,
        zstd_level=zstd_level,
        writer_version=writer_version,
        statistics=statistics,
        write_page_index=write_page_index,
        store_arrow_schema=store_arrow_schema,
        sort_by=list(sort_by),
        row_group_mb=float(row_group_mb),
        max_row_group_rows=max_row_group_rows,
        encode_row_groups=encode_row_groups,
        data_page_kb=data_page_kb,
        data_page_rows=data_page_rows,
        dict_page_kb=dict_page_kb,
        xz_threads=xz_threads,
        xz_memlimit_mb=xz_memlimit_mb,
        threads=threads,
        column_piece_mb=None if column_piece_mb is None else float(column_piece_mb),
        parse_threads=parse_threads,
        parse_memory_mb=float(parse_memory_mb),
        csv_chunk_mb=float(csv_chunk_mb) if csv_chunk_mb is not None else None,
        csv_batch_rows=csv_batch_rows,
        max_record_mb=float(max_record_mb) if max_record_mb is not None else None,
        overwrite=overwrite,
        cancel_token=cancel_token,
        progress_callback=progress,
        progress_interval=progress_interval,
    )


def inspect_header(
    input_path: PathLike,
    *,
    delimiter: str = ",",
    quote: str = '"',
    escape: str | None = None,
    comment: str | None = None,
    encoding: str | None = None,
    xz_memlimit_mb: int = 512,
) -> dict[str, Any]:
    """Read only the header of a compressed CSV file.

    Returns a dict with ``columns`` (the column names), ``header_line``, ``format`` and, for
    ``.xz`` files, ``xz_streams``, ``xz_blocks`` and ``uncompressed_size``. With more than one
    block, ``xz_threads`` can speed up decompression.
    """
    src = Path(input_path)
    if not src.is_file():
        raise FileNotFoundError(f"input file not found: {src}")
    return _core.inspect_header(
        os.fspath(src),
        delimiter=delimiter,
        quote=quote,
        escape=escape,
        comment=comment,
        encoding=encoding,
        xz_memlimit_mb=xz_memlimit_mb,
    )


@dataclass
class ConversionResult:
    """Outcome of one file in :func:`convert_many`."""

    input_path: Path
    output_path: Path
    stats: dict[str, Any] | None = None
    error: BaseException | None = field(default=None, repr=False)

    @property
    def ok(self) -> bool:
        """Whether the conversion succeeded."""
        return self.error is None and self.stats is not None


JobLike = PathLike | tuple[PathLike, PathLike]


def convert_many(
    jobs: Iterable[JobLike],
    columns: ColumnsLike = None,
    *,
    max_workers: int | None = None,
    threads_per_file: int | None = None,
    raise_on_error: bool = True,
    cancel_token: CancelToken | None = None,
    progress: Callable[[int, dict[str, Any]], Any] | None = None,
    **kwargs: Any,
) -> list[ConversionResult]:
    """Convert several files at the same time, sharing the cores and memory between them.

    Args:
        jobs: input paths (output defaults to :func:`default_output_path`) and/or
            ``(input, output)`` pairs.
        columns: as in :func:`convert`, shared by all files.
        max_workers: files converted at the same time (default: one per 4 cores).
        threads_per_file: threads for each file, decoder and splitter included (default: the
            cores divided between the files, at least 5). A ``threads`` argument overrides it.
        raise_on_error: stop the other files and raise the first error (default). When False,
            errors are reported in the results.
        cancel_token: a :class:`CancelToken` to stop every file from another thread.
        progress: ``progress(job_index, info)``, as in :func:`convert`. Called from other
            threads.
        **kwargs: any other argument of :func:`convert`, applied to every file.

    Ctrl+C stops every running conversion and raises ``KeyboardInterrupt``.

    Returns:
        One :class:`ConversionResult` per job, in input order.
    """
    pairs: list[tuple[Path, Path]] = []
    for job in jobs:
        if isinstance(job, tuple):
            src, dst = job
            pairs.append((Path(src), Path(dst)))
        else:
            pairs.append((Path(job), default_output_path(job)))
    if not pairs:
        return []
    outputs = [dst.resolve() for _, dst in pairs]
    if len(set(outputs)) != len(outputs):
        raise ValueError("several jobs write to the same output file")
    for forbidden in ("input_path", "output_path"):
        if forbidden in kwargs:
            raise TypeError(f"convert_many() got an unexpected keyword argument {forbidden!r}")

    cores = _cpu_count()
    workers = max_workers or max(1, min(len(pairs), cores // 4 or 1))
    workers = max(1, min(workers, len(pairs)))
    per_file = threads_per_file or max(5, cores // workers)
    kwargs.setdefault("threads", _auto_threads(per_file))
    # Files converted at once share the memory budgets.
    kwargs.setdefault("encode_row_groups", _auto_encode_row_groups(kwargs.get("row_group_mb", 512), 1 / workers))
    kwargs.setdefault("parse_memory_mb", _auto_parse_memory_mb(1 / workers))

    if kwargs.get("zstd_level", 19) >= 19 and workers * kwargs["threads"] > cores:
        warnings.warn(
            f"{workers} files x {kwargs['threads']} worker threads exceeds {cores} cores at "
            "zstd_level >= 19, which uses tens of MB per thread: consider fewer workers",
            ResourceWarning,
            stacklevel=2,
        )

    token = cancel_token if cancel_token is not None else CancelToken()
    results = [ConversionResult(src, dst) for src, dst in pairs]
    lock = threading.Lock()

    def run(index: int) -> dict[str, Any]:
        src, dst = pairs[index]
        cb = None
        if progress is not None:

            def cb(info: dict[str, Any], _i: int = index) -> Any:
                return progress(_i, info)

        return convert(src, dst, columns, cancel_token=token, progress=cb, **kwargs)

    first_error: BaseException | None = None
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="xz2pq-file") as pool:
        futures: dict[Future[dict[str, Any]], int] = {pool.submit(run, i): i for i in range(len(pairs))}
        remaining = set(futures)
        try:
            while remaining:
                # Short timeouts keep the main thread responsive to Ctrl+C.
                done, remaining = wait(remaining, timeout=0.25, return_when=FIRST_COMPLETED)
                for fut in done:
                    i = futures[fut]
                    try:
                        results[i].stats = fut.result()
                    except BaseException as exc:  # noqa: BLE001 - collected and reported
                        with lock:
                            results[i].error = exc
                            if first_error is None and not isinstance(exc, _core.ConversionCancelledError):
                                first_error = exc
                        if raise_on_error:
                            token.cancel()
        except KeyboardInterrupt:
            token.cancel()
            for fut in remaining:
                fut.cancel()
            raise

    if raise_on_error and first_error is not None:
        raise first_error
    return results
