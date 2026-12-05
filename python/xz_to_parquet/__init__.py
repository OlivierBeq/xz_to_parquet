# -*- coding: utf-8 -*-

"""Fast streaming conversion of XZ/LZMA-compressed CSV files to ZSTD Parquet.

Example:
    >>> import xz_to_parquet as x2p
    >>> x2p.convert("data.csv.xz", "data.parquet",
    ...             columns={"sample_id": "category"}, default_dtype="float32")  # doctest: +SKIP
"""

from ._api import ConversionResult, convert, convert_many, default_output_path, inspect_header
from ._core import (
    CancelToken,
    ConversionCancelledError,
    CsvParseError,
    DecompressionError,
    SchemaError,
    XzParquetError,
    __version__,
    build_info,
)
from ._dtypes import normalize_dtype

__all__ = [
    "CancelToken",
    "ConversionCancelledError",
    "ConversionResult",
    "CsvParseError",
    "DecompressionError",
    "SchemaError",
    "XzParquetError",
    "__version__",
    "build_info",
    "convert",
    "convert_many",
    "default_output_path",
    "inspect_header",
    "normalize_dtype",
]
