//! PyO3 bindings: `xz_to_parquet._core`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use pyo3::create_exception;
use pyo3::exceptions::{PyImportError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::decode::{xz_layout, DecodeOptions};
use crate::error::{ConvError, ErrorKind};
use crate::pipeline::{self, ConvertConfig, Progress};
use crate::splitter::Dialect;
use crate::write::WriteOptions;

create_exception!(
    _core,
    XzParquetError,
    PyRuntimeError,
    "Base class of conversion errors."
);
create_exception!(
    _core,
    SchemaError,
    XzParquetError,
    "CSV header does not match the requested columns."
);
create_exception!(
    _core,
    CsvParseError,
    XzParquetError,
    "Malformed CSV content."
);
create_exception!(
    _core,
    DecompressionError,
    XzParquetError,
    "Corrupt/truncated input or decoder memory limit hit."
);
create_exception!(
    _core,
    ConversionCancelledError,
    XzParquetError,
    "The conversion was cancelled."
);

fn to_pyerr(e: ConvError) -> PyErr {
    match e.kind {
        ErrorKind::Config => PyValueError::new_err(e.msg),
        ErrorKind::Schema => SchemaError::new_err(e.msg),
        ErrorKind::Parse => CsvParseError::new_err(e.msg),
        ErrorKind::Decompress => DecompressionError::new_err(e.msg),
        ErrorKind::Cancelled => ConversionCancelledError::new_err(e.msg),
        ErrorKind::Io | ErrorKind::Parquet | ErrorKind::Internal => XzParquetError::new_err(e.msg),
    }
}

fn single_byte(s: &str, name: &str) -> PyResult<u8> {
    match s.as_bytes() {
        [b] if b.is_ascii() => Ok(*b),
        _ => Err(PyValueError::new_err(format!(
            "{name} must be a single ASCII character, got {s:?}"
        ))),
    }
}

fn opt_byte(s: Option<&str>, name: &str) -> PyResult<Option<u8>> {
    s.map(|v| single_byte(v, name)).transpose()
}

fn mb_to_bytes(mb: f64, name: &str, min_bytes: usize) -> PyResult<usize> {
    if !mb.is_finite() || mb <= 0.0 {
        return Err(PyValueError::new_err(format!("{name} must be > 0")));
    }
    Ok(((mb * 1024.0 * 1024.0) as usize).max(min_bytes))
}

/// Thread-safe cancellation flag shared with running conversions.
#[pyclass(frozen, module = "xz_to_parquet._core")]
struct CancelToken {
    flag: Arc<AtomicBool>,
}

#[pymethods]
impl CancelToken {
    #[new]
    fn new() -> Self {
        Self {
            flag: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Requests cancellation; running conversions stop shortly after.
    fn cancel(&self) {
        self.flag.store(true, Ordering::Relaxed);
    }

    #[getter]
    fn cancelled(&self) -> bool {
        self.flag.load(Ordering::Relaxed)
    }

    fn __repr__(&self) -> String {
        let state = if self.cancelled() { "True" } else { "False" };
        format!("CancelToken(cancelled={state})")
    }
}

#[pyfunction]
#[pyo3(signature = (
    input_path,
    output_path,
    columns,
    *,
    default_dtype = None,
    categorical_cols = Vec::new(),
    dictionary_cols = None,
    dictionary_auto = true,
    byte_stream_split_cols = None,
    byte_stream_split_auto = true,
    delta_encoding = true,
    delimiter = ",",
    quote = "\"",
    escape = None,
    comment = None,
    has_header = true,
    allow_extra_columns = false,
    allow_truncated_rows = false,
    missing_columns = "error",
    truncate_zero_decimals = false,
    null_regex = None,
    null_values = Vec::new(),
    encoding = None,
    on_bad_rows = "error",
    max_bad_rows = None,
    zstd_level = 19,
    writer_version = "v2",
    statistics = "none",
    write_page_index = false,
    store_arrow_schema = false,
    sort_by = Vec::new(),
    row_group_mb = 512.0,
    max_row_group_rows = None,
    encode_row_groups = 2,
    data_page_kb = 4096,
    data_page_rows = None,
    dict_page_kb = 4096,
    xz_threads = 1,
    xz_memlimit_mb = 512,
    threads = 4,
    column_piece_mb = None,
    parse_threads = None,
    parse_memory_mb = 1024.0,
    csv_chunk_mb = None,
    csv_batch_rows = None,
    max_record_mb = None,
    overwrite = true,
    cancel_token = None,
    progress_callback = None,
    progress_interval = 1.0,
))]
#[allow(clippy::too_many_arguments)]
fn convert(
    py: Python<'_>,
    input_path: String,
    output_path: String,
    columns: Vec<(String, String)>,
    default_dtype: Option<String>,
    categorical_cols: Vec<String>,
    dictionary_cols: Option<Vec<String>>,
    dictionary_auto: bool,
    byte_stream_split_cols: Option<Vec<String>>,
    byte_stream_split_auto: bool,
    delta_encoding: bool,
    delimiter: &str,
    quote: &str,
    escape: Option<&str>,
    comment: Option<&str>,
    has_header: bool,
    allow_extra_columns: bool,
    allow_truncated_rows: bool,
    missing_columns: &str,
    truncate_zero_decimals: bool,
    null_regex: Option<String>,
    null_values: Vec<String>,
    encoding: Option<String>,
    on_bad_rows: &str,
    max_bad_rows: Option<u64>,
    zstd_level: i32,
    writer_version: &str,
    statistics: &str,
    write_page_index: bool,
    store_arrow_schema: bool,
    sort_by: Vec<String>,
    row_group_mb: f64,
    max_row_group_rows: Option<usize>,
    encode_row_groups: usize,
    data_page_kb: usize,
    data_page_rows: Option<usize>,
    dict_page_kb: usize,
    xz_threads: usize,
    xz_memlimit_mb: u64,
    threads: usize,
    column_piece_mb: Option<f64>,
    parse_threads: Option<usize>,
    parse_memory_mb: f64,
    csv_chunk_mb: Option<f64>,
    csv_batch_rows: Option<usize>,
    max_record_mb: Option<f64>,
    overwrite: bool,
    cancel_token: Option<PyRef<'_, CancelToken>>,
    progress_callback: Option<Py<PyAny>>,
    progress_interval: f64,
) -> PyResult<Py<PyDict>> {
    let skip_bad_rows = match on_bad_rows {
        "error" => false,
        "skip" => true,
        other => {
            return Err(PyValueError::new_err(format!(
                "on_bad_rows must be 'error' or 'skip', got {other:?}"
            )))
        }
    };
    let ignore_missing_columns = match missing_columns {
        "error" => false,
        "ignore" => true,
        other => {
            return Err(PyValueError::new_err(format!(
                "missing_columns must be 'error' or 'ignore', got {other:?}"
            )))
        }
    };
    if !(1..=22).contains(&zstd_level) {
        return Err(PyValueError::new_err("zstd_level must be between 1 and 22"));
    }
    if xz_memlimit_mb == 0 {
        return Err(PyValueError::new_err("xz_memlimit_mb must be > 0"));
    }
    if csv_batch_rows == Some(0) || data_page_rows == Some(0) {
        return Err(PyValueError::new_err(
            "csv_batch_rows / data_page_rows must be > 0",
        ));
    }

    let cfg = ConvertConfig {
        input_path,
        output_path,
        columns,
        default_dtype,
        dialect: Dialect {
            delimiter: single_byte(delimiter, "delimiter")?,
            quote: single_byte(quote, "quote")?,
            escape: opt_byte(escape, "escape")?,
            comment: opt_byte(comment, "comment")?,
        },
        has_header,
        allow_extra_columns,
        allow_truncated_rows,
        ignore_missing_columns,
        truncate_zero_decimals,
        null_regex,
        null_values,
        encoding,
        skip_bad_rows,
        max_bad_rows,
        decode: DecodeOptions {
            threads: xz_threads,
            memlimit_bytes: xz_memlimit_mb.saturating_mul(1 << 20),
        },
        threads: threads.max(1),
        parse_threads: parse_threads.map(|p| p.max(1)),
        parse_memory_bytes: mb_to_bytes(parse_memory_mb, "parse_memory_mb", 1 << 20)?,
        csv_chunk_bytes: csv_chunk_mb
            .map(|m| mb_to_bytes(m, "csv_chunk_mb", 1024))
            .transpose()?,
        csv_batch_rows,
        max_record_bytes: max_record_mb
            .map(|m| mb_to_bytes(m, "max_record_mb", 1024))
            .transpose()?,
        column_piece_bytes: match column_piece_mb {
            Some(0.0) => Some(0),
            Some(m) => Some(mb_to_bytes(m, "column_piece_mb", 1 << 20)?),
            None => None,
        },
        row_group_bytes: mb_to_bytes(row_group_mb, "row_group_mb", 1024)?,
        max_row_group_rows,
        encode_row_groups,
        write: WriteOptions {
            zstd_level,
            writer_version: writer_version.to_string(),
            statistics: statistics.to_string(),
            write_page_index,
            data_page_bytes: data_page_kb.max(4) * 1024,
            data_page_rows,
            dict_page_bytes: dict_page_kb.max(4) * 1024,
            categorical_cols,
            dictionary_cols,
            dictionary_auto,
            byte_stream_split_cols,
            byte_stream_split_auto,
            delta_encoding,
            store_arrow_schema,
            sort_by,
        },
        overwrite,
    };
    let cancel = cancel_token.map(|t| Arc::clone(&t.flag));
    let total_compressed = std::fs::metadata(&cfg.input_path)
        .map(|m| m.len())
        .unwrap_or(0);
    let interval = Duration::from_secs_f64(progress_interval.max(0.0));

    // Python exception raised by Ctrl+C or by the progress callback, re-raised as-is.
    let mut py_error: Option<PyErr> = None;
    let result = py.detach(|| {
        let mut last_cb: Option<Instant> = None;
        let mut on_progress = |p: &Progress| -> Result<(), ConvError> {
            Python::attach(|py| {
                // Ctrl+C is only seen on the main thread; elsewhere this check does nothing.
                if let Err(e) = py.check_signals() {
                    py_error = Some(e);
                    return Err(ConvError::cancelled("interrupted"));
                }
                let Some(cb) = &progress_callback else {
                    return Ok(());
                };
                if !p.done && last_cb.is_some_and(|t| t.elapsed() < interval) {
                    return Ok(());
                }
                last_cb = Some(Instant::now());
                let info = PyDict::new(py);
                let filled = info
                    .set_item("rows", p.rows)
                    .and_then(|_| info.set_item("row_groups", p.row_groups))
                    .and_then(|_| info.set_item("compressed_bytes_read", p.compressed_bytes_read))
                    .and_then(|_| info.set_item("compressed_bytes_total", total_compressed))
                    .and_then(|_| info.set_item("decompressed_bytes", p.decompressed_bytes))
                    .and_then(|_| info.set_item("done", p.done));
                match filled.and_then(|_| cb.call1(py, (info,))) {
                    Ok(_) => Ok(()),
                    Err(e) => {
                        py_error = Some(e);
                        Err(ConvError::cancelled(
                            "progress_callback raised an exception",
                        ))
                    }
                }
            })
        };
        pipeline::convert(&cfg, cancel, &mut on_progress)
    });

    let stats = match result {
        Ok(s) => s,
        Err(e) => {
            if let Some(pe) = py_error {
                return Err(pe);
            }
            return Err(to_pyerr(e));
        }
    };

    let d = PyDict::new(py);
    d.set_item("rows_written", stats.rows_written)?;
    d.set_item("row_groups", stats.row_groups)?;
    d.set_item("columns", stats.columns)?;
    d.set_item("bad_rows", stats.bad_rows)?;
    d.set_item("bad_row_lines", stats.bad_row_lines)?;
    d.set_item("bad_row_samples", stats.bad_row_samples)?;
    d.set_item("compressed_bytes_read", stats.compressed_bytes_read)?;
    d.set_item("decompressed_bytes", stats.decompressed_bytes)?;
    d.set_item("parquet_bytes_out", stats.parquet_bytes_out)?;
    d.set_item("elapsed_sec", stats.elapsed_sec)?;
    d.set_item("threads", stats.threads)?;
    d.set_item("parse_threads", stats.parse_threads)?;
    d.set_item("split_column_chunks", stats.split_column_chunks)?;
    d.set_item(
        "csv_chunk_mb",
        stats.csv_chunk_bytes as f64 / (1 << 20) as f64,
    )?;
    d.set_item("dictionary_columns", stats.dictionary_columns)?;
    d.set_item("byte_stream_split_columns", stats.byte_stream_split_columns)?;
    d.set_item("missing_columns", stats.missing_columns)?;
    d.set_item("decompress_sec", stats.decompress_sec)?;
    d.set_item("decompress_wait_sec", stats.decompress_wait_sec)?;
    d.set_item("split_sec", stats.split_sec)?;
    d.set_item("parse_sec", stats.parse_sec)?;
    d.set_item("encode_sec", stats.encode_sec)?;
    d.set_item("encode_cpu_sec", stats.encode_cpu_sec)?;
    Ok(d.unbind())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (input_path, *, delimiter = ",", quote = "\"", escape = None, comment = None, encoding = None, xz_memlimit_mb = 512))]
fn inspect_header(
    py: Python<'_>,
    input_path: String,
    delimiter: &str,
    quote: &str,
    escape: Option<&str>,
    comment: Option<&str>,
    encoding: Option<String>,
    xz_memlimit_mb: u64,
) -> PyResult<Py<PyDict>> {
    let dialect = Dialect {
        delimiter: single_byte(delimiter, "delimiter")?,
        quote: single_byte(quote, "quote")?,
        escape: opt_byte(escape, "escape")?,
        comment: opt_byte(comment, "comment")?,
    };
    let decode = DecodeOptions {
        threads: 1,
        memlimit_bytes: xz_memlimit_mb.saturating_mul(1 << 20),
    };
    let (info, layout) = py
        .detach(|| {
            let info = pipeline::inspect_header(&input_path, dialect, encoding.as_deref(), decode)?;
            Ok::<_, ConvError>((info, xz_layout(&input_path)))
        })
        .map_err(to_pyerr)?;
    let d = PyDict::new(py);
    d.set_item("columns", info.columns)?;
    d.set_item("header_line", info.header_line)?;
    match layout {
        Some(l) => {
            d.set_item("format", "xz")?;
            d.set_item("xz_streams", l.streams)?;
            d.set_item("xz_blocks", l.blocks)?;
            d.set_item("uncompressed_size", l.uncompressed_size)?;
        }
        None => {
            d.set_item("format", "lzma/lzip")?;
            d.set_item("xz_streams", py.None())?;
            d.set_item("xz_blocks", py.None())?;
            d.set_item("uncompressed_size", py.None())?;
        }
    }
    Ok(d.unbind())
}

/// Build details: version, architecture, compiled-in CPU features, allocator, build mode.
#[pyfunction]
fn build_info(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let (compiled, _) = crate::cpu_features();
    let d = PyDict::new(py);
    d.set_item("version", env!("CARGO_PKG_VERSION"))?;
    d.set_item("arch", std::env::consts::ARCH)?;
    d.set_item("os", std::env::consts::OS)?;
    d.set_item("target_features", compiled)?;
    d.set_item("build_mode", env!("XZ_PARQUET_BUILD_MODE"))?;
    d.set_item("rustflags", env!("XZ_PARQUET_RUSTFLAGS"))?;
    d.set_item("profile", env!("XZ_PARQUET_PROFILE"))?;
    d.set_item(
        "allocator",
        if cfg!(feature = "mimalloc") {
            "mimalloc"
        } else {
            "system"
        },
    )?;
    d.set_item(
        "cpu_count",
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
    )?;
    Ok(d.unbind())
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Refuse to load a binary built for a newer CPU (e.g. a `target-cpu=native` build copied
    // to an older machine): it would crash with an "illegal instruction" error.
    let (_, missing) = crate::cpu_features();
    if !missing.is_empty() {
        return Err(PyImportError::new_err(format!(
            "xz_to_parquet was compiled for a CPU with [{}], which this CPU lacks (built with \
             `-C target-cpu=...` in RUSTFLAGS). Reinstall it without CPU-specific flags: \
             pip install --force-reinstall xz-to-parquet",
            missing.join(", ")
        )));
    }
    let py = m.py();
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(convert, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_header, m)?)?;
    m.add_function(wrap_pyfunction!(build_info, m)?)?;
    m.add_class::<CancelToken>()?;
    m.add("XzParquetError", py.get_type::<XzParquetError>())?;
    m.add("SchemaError", py.get_type::<SchemaError>())?;
    m.add("CsvParseError", py.get_type::<CsvParseError>())?;
    m.add("DecompressionError", py.get_type::<DecompressionError>())?;
    m.add(
        "ConversionCancelledError",
        py.get_type::<ConversionCancelledError>(),
    )?;
    Ok(())
}
