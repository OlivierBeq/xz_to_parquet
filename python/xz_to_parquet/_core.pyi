# -*- coding: utf-8 -*-

"""Type stubs for the Rust extension module (see ``xz_to_parquet.convert`` for documentation)."""

from collections.abc import Callable
from typing import Any

__version__: str

class XzParquetError(RuntimeError): ...
class SchemaError(XzParquetError): ...
class CsvParseError(XzParquetError): ...
class DecompressionError(XzParquetError): ...
class ConversionCancelledError(XzParquetError): ...

class CancelToken:
    """Thread-safe cancellation flag shared with running conversions."""

    def __init__(self) -> None: ...
    def cancel(self) -> None:
        """Ask the conversions using this token to stop."""

    @property
    def cancelled(self) -> bool:
        """Whether cancellation was requested."""

def convert(
    input_path: str,
    output_path: str,
    columns: list[tuple[str, str]],
    *,
    default_dtype: str | None = None,
    categorical_cols: list[str] = ...,
    dictionary_cols: list[str] | None = None,
    dictionary_auto: bool = True,
    byte_stream_split_cols: list[str] | None = None,
    byte_stream_split_auto: bool = True,
    delta_encoding: bool = True,
    delimiter: str = ",",
    quote: str = '"',
    escape: str | None = None,
    comment: str | None = None,
    has_header: bool = True,
    allow_extra_columns: bool = False,
    allow_truncated_rows: bool = False,
    missing_columns: str = "error",
    truncate_zero_decimals: bool = False,
    null_regex: str | None = None,
    null_values: list[str] = ...,
    encoding: str | None = None,
    on_bad_rows: str = "error",
    max_bad_rows: int | None = None,
    zstd_level: int = 19,
    writer_version: str = "v2",
    statistics: str = "none",
    write_page_index: bool = False,
    store_arrow_schema: bool = False,
    sort_by: list[str] = ...,
    row_group_mb: float = 512.0,
    max_row_group_rows: int | None = None,
    encode_row_groups: int = 2,
    data_page_kb: int = 4096,
    data_page_rows: int | None = None,
    dict_page_kb: int = 4096,
    xz_threads: int = 1,
    xz_memlimit_mb: int = 512,
    threads: int = 4,
    column_piece_mb: float | None = None,
    parse_threads: int | None = None,
    parse_memory_mb: float = 1024.0,
    csv_chunk_mb: float | None = None,
    csv_batch_rows: int | None = None,
    max_record_mb: float | None = None,
    overwrite: bool = True,
    cancel_token: CancelToken | None = None,
    progress_callback: Callable[[dict[str, Any]], Any] | None = None,
    progress_interval: float = 1.0,
) -> dict[str, Any]: ...
def inspect_header(
    input_path: str,
    *,
    delimiter: str = ",",
    quote: str = '"',
    escape: str | None = None,
    comment: str | None = None,
    encoding: str | None = None,
    xz_memlimit_mb: int = 512,
) -> dict[str, Any]: ...
def build_info() -> dict[str, Any]:
    """Build details: version, architecture, compiled-in CPU features, allocator, build mode."""
