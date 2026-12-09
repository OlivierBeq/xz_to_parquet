//! The conversion pipeline.
//!
//! ```text
//!  decoder --> splitter --> workers --> caller thread --> encoder --> file
//!  XZ decode   cut chunks   parse CSV   reorder chunks,   cut column tasks,
//!              at record    chunks      build row         append row groups
//!              ends                     groups
//!                           compress columns <---------- column tasks
//! ```
//!
//! * The decoder thread only decompresses: XZ decoding is sequential and sets the overall speed.
//! * One pool of workers parses chunks and compresses columns. Parsing comes first, so the
//!   decoder is not held up.
//! * Large columns can be compressed in pieces by several workers, then joined.
//! * Each chunk holds a permit until the caller thread takes it in order, which bounds memory.
//! * A shared stop flag (error, cancel token, Ctrl+C, progress callback) is checked by every
//!   stage, and no stage blocks forever on a channel.
//! * Output goes to a temporary file that is renamed into place only on success.

use std::any::Any;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use arrow_array::{ArrayRef, RecordBatch};
use arrow_schema::SchemaRef;
use crossbeam_channel::{
    bounded, never, select, unbounded, Receiver, RecvTimeoutError, SendTimeoutError, Sender,
    TryRecvError,
};
use parquet::arrow::arrow_writer::ArrowColumnWriter;
use regex::Regex;

use crate::decode::{map_decode_error, open_decompressor, DecodeOptions};
use crate::error::{ConvError, Result};
use crate::parse::{resolve_encoding, transcode, ChunkParser, CsvChunk, ParseOptions, ParsedChunk};
use crate::schema::{parse_header_names, split_missing, ReadPlan};
use crate::splitter::{count_lines, Dialect, Splitter};
use crate::write::{
    append_row_group, build_properties, choose_byte_stream_split_columns,
    choose_dictionary_columns, create_writer, encode_task, merge_pieces, piece_writer,
    sort_row_group, splittable, without_columns, ColumnTask, Encoded, FileWriter, Piece,
    ReadyColumn, WriteOptions,
};
use parquet::arrow::arrow_writer::ArrowRowGroupWriterFactory;
use parquet::schema::types::ColumnPath;

const BOM: &[u8] = b"\xEF\xBB\xBF";
const POLL: Duration = Duration::from_millis(50);
const TICK: Duration = Duration::from_millis(100);
/// Default piece size for splitting large columns: 16 data pages, at least 32 MiB. Pieces are
/// not smaller because each one ends with a partial page, which compresses worse.
const PIECE_PAGES: usize = 16;
const MIN_PIECE_BYTES: usize = 32 << 20;
/// Decoder output buffer size and count (recycled, so they are zero-filled only once).
const DECODE_BUF: usize = 4 << 20;
const DECODE_BUFS: usize = 6;

/// Options of one conversion.
#[derive(Debug, Clone)]
pub struct ConvertConfig {
    pub input_path: String,
    pub output_path: String,
    pub columns: Vec<(String, String)>,
    pub default_dtype: Option<String>,
    pub dialect: Dialect,
    pub has_header: bool,
    pub allow_extra_columns: bool,
    pub allow_truncated_rows: bool,
    /// Skip entries of `columns` (and column options naming them) that are not in the header
    /// instead of failing.
    pub ignore_missing_columns: bool,
    /// Integer columns accept values with only zero decimals (`159.0`) and truncate them.
    pub truncate_zero_decimals: bool,
    pub null_regex: Option<String>,
    pub null_values: Vec<String>,
    pub encoding: Option<String>,
    pub skip_bad_rows: bool,
    pub max_bad_rows: Option<u64>,
    pub decode: DecodeOptions,
    /// Worker threads (>= 1): they parse CSV chunks and compress columns.
    pub threads: usize,
    /// Maximum workers parsing at once; None: half the workers (as `parse_memory_bytes` allows).
    pub parse_threads: Option<usize>,
    /// Memory for CSV chunks in flight (their text and parsed batches), which bounds how many
    /// chunks are queued and parsed at once.
    pub parse_memory_bytes: usize,
    /// Size of the record-aligned chunks given to parser threads; None: automatic from the
    /// column count (see `auto_chunk_bytes`).
    pub csv_chunk_bytes: Option<usize>,
    /// Rows per parsed batch; None: automatic (about 4M fields per batch, 128..=65536 rows).
    pub csv_batch_rows: Option<usize>,
    /// Maximum size of a single record; None: max(256 MiB, 4 × chunk).
    pub max_record_bytes: Option<usize>,
    pub row_group_bytes: usize,
    /// Columns larger than this are compressed in pieces of about this size (None: automatic,
    /// 16 data pages and at least 32 MiB; 0: never).
    pub column_piece_bytes: Option<usize>,
    pub max_row_group_rows: Option<usize>,
    /// Row groups compressed at the same time (>= 1). More keeps workers busy while the slow
    /// columns of one row group finish, at the cost of memory.
    pub encode_row_groups: usize,
    pub write: WriteOptions,
    pub overwrite: bool,
}

/// Counters and timings of a finished conversion.
#[derive(Debug, Clone, Default)]
pub struct ConvertStats {
    pub rows_written: u64,
    pub row_groups: u64,
    pub columns: usize,
    pub bad_rows: u64,
    pub bad_row_lines: Vec<u64>,
    pub bad_row_samples: Vec<String>,
    pub compressed_bytes_read: u64,
    pub decompressed_bytes: u64,
    pub parquet_bytes_out: u64,
    pub elapsed_sec: f64,
    pub threads: usize,
    /// Maximum workers parsing at once.
    pub parse_threads: usize,
    pub csv_chunk_bytes: usize,
    /// Column chunks compressed in several pieces by different workers.
    pub split_column_chunks: u64,
    /// Columns written with dictionary encoding.
    pub dictionary_columns: Vec<String>,
    /// Float columns encoded with BYTE_STREAM_SPLIT (as main or fallback encoding).
    pub byte_stream_split_columns: Vec<String>,
    /// Entries of `columns` not found in the header (skipped with `ignore_missing_columns`).
    pub missing_columns: Vec<String>,
    /// Decoder thread: time spent decoding / blocked because downstream stages were full.
    pub decompress_sec: f64,
    pub decompress_wait_sec: f64,
    /// Splitter thread: time spent finding record boundaries and cutting chunks.
    pub split_sec: f64,
    /// Workers: time spent parsing, summed over workers.
    pub parse_sec: f64,
    /// Encoder: wall time with at least one row group being encoded or written.
    pub encode_sec: f64,
    /// Encoder: CPU time summed over all column encodings.
    pub encode_cpu_sec: f64,
}

/// Progress report passed to the `on_progress` callback of [`convert`].
#[derive(Debug, Clone, Copy)]
pub struct Progress {
    /// True for the final call after a successful conversion.
    pub done: bool,
    pub rows: u64,
    pub row_groups: u64,
    pub compressed_bytes_read: u64,
    pub decompressed_bytes: u64,
}

struct Shared {
    stop: AtomicBool,
    /// Set by the splitter once the whole input was read and every chunk handed over.
    input_complete: AtomicBool,
    chunks_sent: AtomicUsize,
    /// Chunk size in use (reported in the stats).
    chunk_bytes: AtomicUsize,
    /// Columns written with dictionary encoding (reported in the stats).
    dictionary_columns: Mutex<Option<Vec<String>>>,
    /// Columns written with (or falling back to) BYTE_STREAM_SPLIT (reported in the stats).
    bss_columns: Mutex<Option<Vec<String>>>,
    user_cancel: Option<Arc<AtomicBool>>,
    error: Mutex<Option<ConvError>>,
    compressed: Arc<AtomicU64>,
    decompressed: AtomicU64,
    decompress_ns: AtomicU64,
    decompress_wait_ns: AtomicU64,
    split_ns: AtomicU64,
    parse_ns: AtomicU64,
    encode_ns: AtomicU64,
    encode_cpu_ns: AtomicU64,
    split_column_chunks: AtomicU64,
}

impl Shared {
    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
            || self
                .user_cancel
                .as_ref()
                .is_some_and(|c| c.load(Ordering::Relaxed))
    }

    fn fail(&self, e: ConvError) {
        let mut slot = self.error.lock().unwrap_or_else(|p| p.into_inner());
        if slot.is_none() {
            *slot = Some(e);
        }
        drop(slot);
        self.stop.store(true, Ordering::Relaxed);
    }

    fn take_error(&self) -> Option<ConvError> {
        self.error.lock().unwrap_or_else(|p| p.into_inner()).take()
    }

    fn add_time(counter: &AtomicU64, since: Instant) {
        counter.fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

fn panic_message(stage: &str, payload: Box<dyn Any + Send>) -> ConvError {
    let detail = payload
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".to_string());
    ConvError::internal(format!("internal error in {stage} thread: {detail}"))
}

fn build_null_regex(pattern: Option<&str>, values: &[String]) -> Result<Option<Regex>> {
    let mut alts: Vec<String> = Vec::new();
    if let Some(p) = pattern {
        alts.push(format!("(?:{p})"));
    }
    if !values.is_empty() {
        let mut v: Vec<String> = values.iter().map(|s| regex::escape(s)).collect();
        if !values.iter().any(String::is_empty) {
            v.push(String::new()); // empty fields stay null
        }
        alts.push(format!("^(?:{})$", v.join("|")));
    }
    if alts.is_empty() {
        return Ok(None);
    }
    let full = alts.join("|");
    Regex::new(&full)
        .map(Some)
        .map_err(|e| ConvError::config(format!("invalid null_regex/null_values pattern: {e}")))
}

/// Default chunk size: about 256 rows at an estimated 8 bytes per field, within 2..=32 MiB.
/// Small chunks fit in a core's caches and let more workers parse within the parse memory.
fn auto_chunk_bytes(ncols: usize) -> usize {
    ncols.saturating_mul(2 * 1024).clamp(2 << 20, 32 << 20)
}

/// Rows per parsed batch: about 4M fields, so a parser's buffers (8 bytes per field) stay
/// around 32 MiB whatever the width.
fn auto_batch_rows(n_cols: usize) -> usize {
    (4_000_000 / n_cols.max(1)).clamp(128, 65_536)
}

/// Memory counted per chunk in flight: its text plus its parsed batches, which can be several
/// times larger than the text (a 1-character integer field becomes 8 bytes).
const CHUNK_MEMORY_FACTOR: usize = 5;

fn tmp_path_for(output: &str) -> String {
    format!("{output}.{}.tmp", std::process::id())
}

/// Removes the temporary file when dropped unless disarmed.
struct TmpGuard {
    path: String,
    armed: bool,
}

impl Drop for TmpGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Runs a conversion. `on_progress` is called from the calling thread roughly every 100 ms
/// (and once more with `done = true` at the end); returning an error aborts the conversion.
pub fn convert(
    cfg: &ConvertConfig,
    user_cancel: Option<Arc<AtomicBool>>,
    on_progress: &mut dyn FnMut(&Progress) -> Result<()>,
) -> Result<ConvertStats> {
    let start = Instant::now();

    // ---- Validation (fail fast, before touching the filesystem) -----------------------------
    if cfg.threads == 0 || cfg.parse_threads == Some(0) {
        return Err(ConvError::config("threads and parse_threads must be >= 1"));
    }
    if cfg.default_dtype.is_some() && !cfg.has_header {
        return Err(ConvError::config("default_dtype requires has_header=True"));
    }
    if cfg.encode_row_groups == 0 {
        return Err(ConvError::config("encode_row_groups must be >= 1"));
    }
    if cfg.max_row_group_rows == Some(0) {
        return Err(ConvError::config("max_row_group_rows must be > 0"));
    }
    if Path::new(&cfg.output_path).exists() && !cfg.overwrite {
        return Err(ConvError::io(format!(
            "output '{}' already exists (pass overwrite=True to replace it)",
            cfg.output_path
        )));
    }
    if !Path::new(&cfg.input_path).is_file() {
        return Err(ConvError::io(format!(
            "input '{}' does not exist or is not a file",
            cfg.input_path
        )));
    }
    let null_regex = build_null_regex(cfg.null_regex.as_deref(), &cfg.null_values)?;
    let encoding = resolve_encoding(cfg.encoding.as_deref())?;
    // Validate writer options early (zstd level, statistics, version) on a dummy schema.
    build_properties(
        &Arc::new(arrow_schema::Schema::empty()),
        &WriteOptions {
            categorical_cols: vec![],
            dictionary_cols: None,
            byte_stream_split_cols: None,
            sort_by: vec![],
            ..cfg.write.clone()
        },
    )?;
    let shared = Shared {
        stop: AtomicBool::new(false),
        input_complete: AtomicBool::new(false),
        chunks_sent: AtomicUsize::new(0),
        chunk_bytes: AtomicUsize::new(0),
        dictionary_columns: Mutex::new(None),
        bss_columns: Mutex::new(None),
        user_cancel,
        error: Mutex::new(None),
        compressed: Arc::new(AtomicU64::new(0)),
        decompressed: AtomicU64::new(0),
        decompress_ns: AtomicU64::new(0),
        decompress_wait_ns: AtomicU64::new(0),
        split_ns: AtomicU64::new(0),
        parse_ns: AtomicU64::new(0),
        encode_ns: AtomicU64::new(0),
        encode_cpu_ns: AtomicU64::new(0),
        split_column_chunks: AtomicU64::new(0),
    };

    // Permits (chunks in flight) are handed out once the header gives the chunk size.
    let max_permits = cfg.threads * 2 + 2;
    let (permit_tx, permit_rx) = bounded::<()>(max_permits);
    let (plan_tx, plan_rx) = bounded::<ReadPlan>(1);
    let (chunk_tx, chunk_rx) = unbounded::<CsvChunk>();
    let (batch_tx, batch_rx) = unbounded::<ParsedChunk>();
    let (rg_tx, rg_rx) = bounded::<Vec<RecordBatch>>(1);

    let tmp_path = tmp_path_for(&cfg.output_path);
    let mut guard = TmpGuard {
        path: tmp_path.clone(),
        armed: false,
    };
    let mut stats = ConvertStats::default();
    let mut file_writer: Option<FileWriter> = None;

    std::thread::scope(|scope| {
        let shared = &shared;

        // ---- Decoder: nothing but decompression on this thread ---------------------------------
        let (data_tx, data_rx) = unbounded::<Decoded>();
        let (pool_tx, pool_rx) = bounded::<Vec<u8>>(DECODE_BUFS);
        for _ in 0..DECODE_BUFS {
            pool_tx
                .send(vec![0u8; DECODE_BUF])
                .expect("buffer pool has capacity");
        }
        let decoder = std::thread::Builder::new()
            .name("xz2pq-decompress".into())
            .spawn_scoped(scope, move || {
                match catch_unwind(AssertUnwindSafe(|| {
                    decode_thread(cfg, shared, &data_tx, &pool_rx)
                })) {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => shared.fail(e),
                    Err(p) => shared.fail(panic_message("decompression", p)),
                }
            })
            .expect("spawn decompress thread");

        // ---- Splitter: BOM / comments / header / record-aligned chunks -------------------------
        let stage1 = std::thread::Builder::new()
            .name("xz2pq-split".into())
            .spawn_scoped(scope, move || {
                let t = Instant::now();
                let mut input = ChannelReader {
                    rx: data_rx,
                    pool: pool_tx,
                    cur: None,
                    eof: false,
                };
                let res = catch_unwind(AssertUnwindSafe(|| {
                    stage1(
                        cfg, shared, encoding, &mut input, plan_tx, chunk_tx, permit_rx,
                    )
                }));
                drop(input); // releases the decoder if it is waiting for a buffer
                let busy = (t.elapsed().as_nanos() as u64)
                    .saturating_sub(shared.split_ns.load(Ordering::Relaxed));
                shared.split_ns.store(busy, Ordering::Relaxed);
                match res {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => shared.fail(e),
                    Err(p) => shared.fail(panic_message("CSV splitter", p)),
                }
            })
            .expect("spawn splitter thread");

        // Wait for the read plan (header parsed) or a failure.
        let plan = loop {
            match plan_rx.recv_timeout(POLL) {
                Ok(p) => break Some(p),
                Err(RecvTimeoutError::Timeout) => {
                    if shared.stopped() {
                        break None;
                    }
                    if let Err(e) = on_progress(&progress(shared, 0, 0)) {
                        shared.fail(e);
                        break None;
                    }
                }
                Err(RecvTimeoutError::Disconnected) => break None,
            }
        };
        let Some(plan) = plan else {
            drop(chunk_rx);
            let _ = stage1.join();
            let _ = decoder.join();
            return;
        };
        let plan = Arc::new(plan);
        let schema: SchemaRef = Arc::clone(&plan.target_schema);
        stats.columns = schema.fields().len();
        stats.missing_columns = plan.missing_columns.clone();
        // Per-column encoding options naming a skipped column are dropped with it (`sort_by`
        // is not: sorting by a column the file lacks stays an error).
        let write = without_columns(&cfg.write, &plan.missing_columns);

        // ---- Output writer ---------------------------------------------------------------------
        // The encoder creates the writer from the first row group (to choose dictionary
        // columns); options are checked and the file created here, to fail early.
        let writer_setup = (|| -> Result<_> {
            build_properties(&schema, &write)?;
            let file = File::create(&tmp_path)
                .map_err(|e| ConvError::io(format!("cannot create '{tmp_path}': {e}")))?;
            guard.armed = true;
            Ok(file)
        })();
        let file = match writer_setup {
            Ok(v) => v,
            Err(e) => {
                shared.fail(e);
                drop(chunk_rx);
                let _ = stage1.join();
                let _ = decoder.join();
                return;
            }
        };

        // ---- Chunks in flight and parsers ------------------------------------------------------
        // The splitter has stored the chunk size before sending the plan.
        let chunk_bytes = shared.chunk_bytes.load(Ordering::Relaxed).max(1);
        let permits = (cfg.parse_memory_bytes / (CHUNK_MEMORY_FACTOR * chunk_bytes))
            .clamp(4, max_permits)
            .max(cfg.parse_threads.map_or(0, |p| (p + 2).min(max_permits)));
        for _ in 0..permits {
            let _ = permit_tx.send(());
        }
        // Half the workers by default: more parsers at once compete for memory bandwidth,
        // which slows each of them and the decoder.
        let max_parsers = cfg
            .parse_threads
            .unwrap_or(cfg.threads.div_ceil(2))
            .min(cfg.threads)
            .min(permits.saturating_sub(2).max(1));
        stats.parse_threads = max_parsers;
        // Parser tokens: a worker needs one to parse (None: create its parser on first use).
        let (token_tx, token_rx) = bounded::<Option<ChunkParser>>(max_parsers);
        for _ in 0..max_parsers {
            let _ = token_tx.send(None);
        }

        // ---- Encoder ---------------------------------------------------------------------------
        let (task_tx, task_rx) = unbounded::<ColumnTask>();
        let (done_tx, done_rx) = unbounded::<TaskDone>();
        let enc_schema = Arc::clone(&schema);
        let sort_by = cfg.write.sort_by.clone();
        let encoder = std::thread::Builder::new()
            .name("xz2pq-write".into())
            .spawn_scoped(scope, move || -> Option<FileWriter> {
                let res = catch_unwind(AssertUnwindSafe(|| {
                    encode_thread(
                        file,
                        &write,
                        &enc_schema,
                        &sort_by,
                        rg_rx,
                        task_tx,
                        done_rx,
                        cfg.threads,
                        cfg.encode_row_groups,
                        cfg.column_piece_bytes,
                        shared,
                    )
                }));
                match res {
                    Ok(Ok(fw)) => Some(fw),
                    Ok(Err(e)) => {
                        shared.fail(e);
                        None
                    }
                    Err(p) => {
                        shared.fail(panic_message("parquet encoder", p));
                        None
                    }
                }
            })
            .expect("spawn writer thread");

        // ---- Workers ---------------------------------------------------------------------------
        let parse_opts = Arc::new(ParseOptions {
            dialect: cfg.dialect,
            batch_rows: cfg
                .csv_batch_rows
                .unwrap_or_else(|| auto_batch_rows(plan.csv_schema.fields().len())),
            null_regex,
            truncated_rows: cfg.allow_truncated_rows,
            encoding,
            skip_bad_rows: cfg.skip_bad_rows,
            truncate_zero_decimals: cfg.truncate_zero_decimals,
        });
        let mut workers = Vec::with_capacity(cfg.threads);
        for i in 0..cfg.threads {
            let ctx = WorkerContext {
                shared,
                plan: Arc::clone(&plan),
                parse_opts: Arc::clone(&parse_opts),
                chunk_rx: chunk_rx.clone(),
                batch_tx: batch_tx.clone(),
                token_tx: token_tx.clone(),
                token_rx: token_rx.clone(),
                task_rx: task_rx.clone(),
                done_tx: done_tx.clone(),
                schema: Arc::clone(&schema),
            };
            workers.push(
                std::thread::Builder::new()
                    .name(format!("xz2pq-work-{i}"))
                    .spawn_scoped(scope, move || ctx.run())
                    .expect("spawn worker thread"),
            );
        }
        drop((chunk_rx, batch_tx, token_tx, token_rx, task_rx, done_tx));

        // ---- This thread: reorder parsed chunks and build row groups ---------------------------
        let row_group_cap_rows = cfg.max_row_group_rows.unwrap_or(usize::MAX);
        let mut pending: BTreeMap<usize, ParsedChunk> = BTreeMap::new();
        let mut next_id = 0usize;
        let mut rg_batches: Vec<RecordBatch> = Vec::new();
        let (mut rg_bytes, mut rg_rows) = (0usize, 0usize);
        let mut last_tick = Instant::now();

        'outer: loop {
            if shared.stopped() {
                break;
            }
            match batch_rx.recv_timeout(POLL) {
                Ok(pc) => {
                    pending.insert(pc.id, pc);
                    while let Some(pc) = pending.remove(&next_id) {
                        next_id += 1;
                        let _ = permit_tx.try_send(());

                        if !pc.bad_lines.is_empty() {
                            stats.bad_rows += pc.bad_lines.len() as u64;
                            let room = 100usize.saturating_sub(stats.bad_row_lines.len());
                            stats.bad_row_lines.extend(pc.bad_lines.iter().take(room));
                            let room = 10usize.saturating_sub(stats.bad_row_samples.len());
                            stats
                                .bad_row_samples
                                .extend(pc.bad_samples.into_iter().take(room));
                            if let Some(max) = cfg.max_bad_rows {
                                if stats.bad_rows > max {
                                    shared.fail(ConvError::parse(format!(
                                        "more than max_bad_rows={max} malformed rows; first ones: {}",
                                        stats.bad_row_samples.join(" || ")
                                    )));
                                    break 'outer;
                                }
                            }
                        }

                        for batch in pc.batches {
                            let mut rest = Some(batch);
                            while let Some(b) = rest.take() {
                                let room = row_group_cap_rows - rg_rows;
                                let head = if b.num_rows() > room {
                                    rest = Some(b.slice(room, b.num_rows() - room));
                                    b.slice(0, room)
                                } else {
                                    b
                                };
                                if head.num_rows() > 0 {
                                    stats.rows_written += head.num_rows() as u64;
                                    rg_rows += head.num_rows();
                                    rg_bytes += head.get_array_memory_size();
                                    rg_batches.push(head);
                                }
                                if rg_rows >= row_group_cap_rows || rg_bytes >= cfg.row_group_bytes
                                {
                                    if !send_rg(
                                        &rg_tx,
                                        std::mem::take(&mut rg_batches),
                                        &mut stats,
                                        shared,
                                        on_progress,
                                    ) {
                                        break 'outer;
                                    }
                                    rg_rows = 0;
                                    rg_bytes = 0;
                                }
                            }
                        }
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
            // Workers outlive the parsing (they go on compressing), so the end of the input is
            // detected from the chunk count rather than from the batch channel closing.
            if shared.input_complete.load(Ordering::SeqCst)
                && next_id == shared.chunks_sent.load(Ordering::SeqCst)
            {
                break;
            }
            if last_tick.elapsed() >= TICK {
                last_tick = Instant::now();
                if let Err(e) = on_progress(&progress(shared, stats.rows_written, stats.row_groups))
                {
                    shared.fail(e);
                    break;
                }
            }
        }

        // Producers are finished (or stopping): join them before validating completeness.
        let _ = stage1.join();
        let _ = decoder.join();
        if !shared.stopped() {
            let sent = shared.chunks_sent.load(Ordering::SeqCst);
            if !shared.input_complete.load(Ordering::SeqCst)
                || !pending.is_empty()
                || sent != next_id
            {
                // Never write a silently truncated file.
                shared.fail(ConvError::internal(format!(
                    "pipeline ended early: {next_id} of {sent} chunks consumed"
                )));
            } else if !rg_batches.is_empty() {
                send_rg(
                    &rg_tx,
                    std::mem::take(&mut rg_batches),
                    &mut stats,
                    shared,
                    on_progress,
                );
            }
        }
        drop(rg_tx);
        drop(batch_rx);
        drop(permit_tx);
        file_writer = encoder.join().unwrap_or(None);
        // The encoder closed the task queue on its way out: the workers end now.
        for w in workers {
            let _ = w.join();
        }
    });

    // ---- Outcome ------------------------------------------------------------------------------
    if let Some(e) = shared.take_error() {
        return Err(e);
    }
    if shared.stopped() {
        return Err(ConvError::cancelled("conversion cancelled"));
    }
    let Some(mut fw) = file_writer else {
        return Err(ConvError::internal("writer thread ended without a result"));
    };
    fw.finish()
        .map_err(|e| ConvError::parquet(format!("cannot finalize parquet file: {e}")))?;
    drop(fw);

    // Final progress report happens before the rename: if it aborts, no output is left behind.
    let mut p = progress(&shared, stats.rows_written, stats.row_groups);
    p.done = true;
    on_progress(&p)?;

    fs::rename(&tmp_path, &cfg.output_path).map_err(|e| {
        ConvError::io(format!(
            "cannot move '{tmp_path}' to '{}': {e}",
            cfg.output_path
        ))
    })?;
    guard.armed = false;

    stats.compressed_bytes_read = p.compressed_bytes_read;
    stats.decompressed_bytes = p.decompressed_bytes;
    stats.parquet_bytes_out = fs::metadata(&cfg.output_path).map(|m| m.len()).unwrap_or(0);
    stats.elapsed_sec = start.elapsed().as_secs_f64();
    let sec = |c: &AtomicU64| c.load(Ordering::Relaxed) as f64 / 1e9;
    stats.threads = cfg.threads;
    stats.split_column_chunks = shared.split_column_chunks.load(Ordering::Relaxed);
    stats.csv_chunk_bytes = shared.chunk_bytes.load(Ordering::Relaxed);
    stats.dictionary_columns = shared
        .dictionary_columns
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .take()
        .unwrap_or_default();
    stats.byte_stream_split_columns = shared
        .bss_columns
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .take()
        .unwrap_or_default();
    stats.decompress_sec = sec(&shared.decompress_ns);
    stats.decompress_wait_sec = sec(&shared.decompress_wait_ns);
    stats.split_sec = sec(&shared.split_ns);
    stats.parse_sec = sec(&shared.parse_ns);
    stats.encode_sec = sec(&shared.encode_ns);
    stats.encode_cpu_sec = sec(&shared.encode_cpu_ns);
    Ok(stats)
}

/// Sends a row group to the encoder without blocking signal / cancel handling.
/// Returns false if the pipeline is shutting down.
fn send_rg(
    rg_tx: &Sender<Vec<RecordBatch>>,
    batches: Vec<RecordBatch>,
    stats: &mut ConvertStats,
    shared: &Shared,
    on_progress: &mut dyn FnMut(&Progress) -> Result<()>,
) -> bool {
    let mut msg = batches;
    loop {
        match rg_tx.send_timeout(msg, TICK) {
            Ok(()) => {
                stats.row_groups += 1;
                return true;
            }
            Err(SendTimeoutError::Timeout(m)) => {
                msg = m;
                if shared.stopped() {
                    return false;
                }
                if let Err(e) = on_progress(&progress(shared, stats.rows_written, stats.row_groups))
                {
                    shared.fail(e);
                    return false;
                }
            }
            Err(SendTimeoutError::Disconnected(_)) => return false,
        }
    }
}

fn progress(shared: &Shared, rows: u64, row_groups: u64) -> Progress {
    Progress {
        done: false,
        rows,
        row_groups,
        compressed_bytes_read: shared.compressed.load(Ordering::Relaxed),
        decompressed_bytes: shared.decompressed.load(Ordering::Relaxed),
    }
}

/// Splitter thread: strips the BOM, skips comments, reads the header and cuts the decoded text
/// into record-aligned chunks.
fn stage1(
    cfg: &ConvertConfig,
    shared: &Shared,
    encoding: Option<&'static encoding_rs::Encoding>,
    input: &mut ChannelReader,
    plan_tx: Sender<ReadPlan>,
    chunk_tx: Sender<CsvChunk>,
    permit_rx: Receiver<()>,
) -> Result<()> {
    // Chunk size: given, or decided once the column count is known (until then, 4 MiB reads).
    let sizes = |chunk: usize| {
        let max_record = cfg.max_record_bytes.unwrap_or((256 << 20).max(4 * chunk));
        (chunk, chunk.clamp(1024, 4 << 20), max_record)
    };
    let (mut chunk_bytes, mut read_size, mut max_record) =
        sizes(cfg.csv_chunk_bytes.map_or(4 << 20, |c| c.max(1024)));
    let fixed_chunk = cfg.csv_chunk_bytes.map(|c| c.max(1024));
    let sizes_for_width =
        |ncols: usize| sizes(fixed_chunk.unwrap_or_else(|| auto_chunk_bytes(ncols)));
    let mut pending: Vec<u8> = Vec::with_capacity(8 << 20);
    let mut sp = Splitter::new(cfg.dialect);
    let mut next_line: u64 = 1;
    let mut bom_checked = false;
    let mut header_done = !cfg.has_header;
    let mut chunk_id = 0usize;

    if !cfg.has_header {
        let plan = ReadPlan::without_header(&cfg.columns)?;
        (chunk_bytes, read_size, max_record) = sizes_for_width(plan.csv_schema.fields().len());
        shared.chunk_bytes.store(chunk_bytes, Ordering::Relaxed);
        if plan_tx.send(plan).is_err() {
            return Ok(());
        }
    }

    // Returns Ok(false) if the pipeline is shutting down.
    let mut send_chunk = |bytes: Vec<u8>, next_line: &mut u64| -> Result<bool> {
        let t = Instant::now();
        loop {
            match permit_rx.recv_timeout(POLL) {
                Ok(()) => break,
                Err(RecvTimeoutError::Timeout) if !shared.stopped() => continue,
                Err(_) => return Ok(false),
            }
        }
        Shared::add_time(&shared.split_ns, t); // waiting time, subtracted later
        let start_line = *next_line;
        *next_line += count_lines(&bytes);
        let ok = chunk_tx
            .send(CsvChunk {
                id: chunk_id,
                start_line,
                bytes,
            })
            .is_ok();
        chunk_id += 1;
        shared.chunks_sent.store(chunk_id, Ordering::SeqCst);
        Ok(ok)
    };

    loop {
        if shared.stopped() {
            return Ok(());
        }
        // Appends decoded bytes straight from the decoder's buffers (no zero-fill).
        let t = Instant::now();
        let Some(n) = input.append_to(&mut pending, read_size, shared) else {
            return Ok(()); // decoder stopped (error already recorded) or cancelled
        };
        Shared::add_time(&shared.split_ns, t); // waiting time, subtracted later
        let eof = n == 0;

        if !bom_checked {
            if pending.len() < BOM.len() && !eof {
                continue;
            }
            if pending.starts_with(BOM) {
                pending.drain(..BOM.len());
            }
            bom_checked = true;
        }

        if !header_done {
            while let Some(le) = sp.scan(&pending, true) {
                let n_line = le.end + 1;
                let skip = le.comment || le.is_blank(&pending);
                if !skip {
                    let header = transcode(pending[..n_line].to_vec(), encoding);
                    let plan = plan_from_header(cfg, &header)?;
                    (chunk_bytes, read_size, max_record) =
                        sizes_for_width(plan.csv_schema.fields().len());
                    shared.chunk_bytes.store(chunk_bytes, Ordering::Relaxed);
                    if plan_tx.send(plan).is_err() {
                        return Ok(());
                    }
                    header_done = true;
                }
                next_line += count_lines(&pending[..n_line]);
                pending.drain(..n_line);
                sp.consume(n_line);
                if header_done {
                    break;
                }
            }
            if !header_done {
                if eof {
                    let rest = pending.trim_ascii();
                    if sp.in_quotes() {
                        return Err(ConvError::parse("unclosed quote in the CSV header"));
                    }
                    if rest.is_empty() || cfg.dialect.comment == rest.first().copied() {
                        return Err(ConvError::parse(format!(
                            "'{}' contains no CSV header (empty file?)",
                            cfg.input_path
                        )));
                    }
                    let header = transcode(pending.clone(), encoding);
                    let plan = plan_from_header(cfg, &header)?;
                    if plan_tx.send(plan).is_ok() {
                        shared.input_complete.store(true, Ordering::SeqCst);
                    }
                    return Ok(());
                }
                if pending.len() > max_record {
                    return Err(ConvError::parse(format!(
                        "CSV header exceeds {} MiB without a line end (unclosed quote or wrong delimiter?)",
                        max_record >> 20
                    )));
                }
                continue;
            }
        }

        sp.scan(&pending, false);

        if eof {
            if sp.in_quotes() {
                let line = next_line + count_lines(&pending[..sp.quote_open_pos()]);
                return Err(ConvError::parse(format!(
                    "unclosed quote: the quoted field opened at line {line} never ends"
                )));
            }
            if !pending.trim_ascii().is_empty() {
                if pending.last() != Some(&b'\n') {
                    pending.push(b'\n');
                }
                if !send_chunk(std::mem::take(&mut pending), &mut next_line)? {
                    return Ok(());
                }
            }
            shared.input_complete.store(true, Ordering::SeqCst);
            return Ok(());
        }

        if pending.len() >= chunk_bytes {
            if let Some(e) = sp.last_line_end() {
                let n_take = e + 1;
                let mut next = Vec::with_capacity(chunk_bytes + read_size);
                next.extend_from_slice(&pending[n_take..]);
                pending.truncate(n_take);
                let chunk = std::mem::replace(&mut pending, next);
                sp.consume(n_take);
                if !send_chunk(chunk, &mut next_line)? {
                    return Ok(());
                }
                continue;
            }
        }
        if pending.len() > max_record && sp.last_line_end().is_none() {
            let detail = if sp.in_quotes() {
                let line = next_line + count_lines(&pending[..sp.quote_open_pos()]);
                format!("likely an unclosed quote opened at line {line}")
            } else {
                format!("starting at line {next_line}")
            };
            return Err(ConvError::parse(format!(
                "a single CSV record exceeds max_record_mb={} MiB ({detail})",
                max_record >> 20
            )));
        }
    }
}

/// Messages from the decoder thread.
enum Decoded {
    Data(Vec<u8>, usize),
    Eof,
}

/// Decoder thread: decompresses into recycled buffers and nothing else.
fn decode_thread(
    cfg: &ConvertConfig,
    shared: &Shared,
    data_tx: &Sender<Decoded>,
    pool_rx: &Receiver<Vec<u8>>,
) -> Result<()> {
    let mut rdr = open_decompressor(&cfg.input_path, cfg.decode, Arc::clone(&shared.compressed))?;
    loop {
        // Wait for a free buffer (= downstream is behind).
        let t = Instant::now();
        let mut buf = loop {
            match pool_rx.recv_timeout(POLL) {
                Ok(b) => break b,
                Err(RecvTimeoutError::Timeout) if !shared.stopped() => continue,
                Err(_) => return Ok(()),
            }
        };
        Shared::add_time(&shared.decompress_wait_ns, t);

        let t = Instant::now();
        let mut filled = 0;
        while filled < buf.len() {
            match rdr.read(&mut buf[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => {
                    return Err(map_decode_error(
                        e,
                        &cfg.input_path,
                        cfg.decode.memlimit_bytes,
                    ))
                }
            }
        }
        Shared::add_time(&shared.decompress_ns, t);
        shared
            .decompressed
            .fetch_add(filled as u64, Ordering::Relaxed);

        let at_eof = filled < buf.len();
        if filled > 0 && data_tx.send(Decoded::Data(buf, filled)).is_err() {
            return Ok(());
        }
        if at_eof {
            let _ = data_tx.send(Decoded::Eof);
            return Ok(());
        }
    }
}

/// Splitter-side view of the decoder output.
struct ChannelReader {
    rx: Receiver<Decoded>,
    pool: Sender<Vec<u8>>,
    /// Current buffer, its valid length and read position.
    cur: Option<(Vec<u8>, usize, usize)>,
    eof: bool,
}

impl ChannelReader {
    /// Appends up to `max` decoded bytes to `out`. Returns Some(0) at end of input and None when
    /// the decoder ended without reaching the end (error or cancellation).
    fn append_to(&mut self, out: &mut Vec<u8>, max: usize, shared: &Shared) -> Option<usize> {
        loop {
            if let Some((buf, len, pos)) = &mut self.cur {
                let n = (*len - *pos).min(max);
                out.extend_from_slice(&buf[*pos..*pos + n]);
                *pos += n;
                if *pos == *len {
                    let (buf, _, _) = self.cur.take().expect("current buffer");
                    let _ = self.pool.try_send(buf);
                }
                return Some(n);
            }
            if self.eof {
                return Some(0);
            }
            match self.rx.recv_timeout(POLL) {
                Ok(Decoded::Data(buf, len)) => self.cur = Some((buf, len, 0)),
                Ok(Decoded::Eof) => self.eof = true,
                Err(RecvTimeoutError::Timeout) if !shared.stopped() => {}
                Err(_) => return None,
            }
        }
    }
}

/// Outcome of a column task: (row group, column, piece, result).
type TaskDone = (usize, usize, usize, Result<Encoded>);

/// What one worker thread needs.
struct WorkerContext<'a> {
    shared: &'a Shared,
    plan: Arc<ReadPlan>,
    parse_opts: Arc<ParseOptions>,
    chunk_rx: Receiver<CsvChunk>,
    batch_tx: Sender<ParsedChunk>,
    token_tx: Sender<Option<ChunkParser>>,
    token_rx: Receiver<Option<ChunkParser>>,
    task_rx: Receiver<ColumnTask>,
    done_tx: Sender<TaskDone>,
    schema: SchemaRef,
}

impl WorkerContext<'_> {
    /// Parses chunks whenever one is waiting and a parser token is free, compresses columns
    /// otherwise. Ends when the encoder closes the task queue (or on stop).
    fn run(self) {
        let never_chunks = never::<CsvChunk>();
        let mut parse_open = true;
        loop {
            if self.shared.stopped() {
                return;
            }
            let mut token = match parse_open {
                true => self.token_rx.try_recv().ok(),
                false => None,
            };
            // 1. A waiting chunk comes first: parsing is what keeps the decoder going.
            if let Some(t) = token.take() {
                match self.chunk_rx.try_recv() {
                    Ok(chunk) => {
                        let t = self.parse(t, chunk);
                        let _ = self.token_tx.send(t);
                        continue;
                    }
                    Err(e) => {
                        parse_open = !e.is_disconnected();
                        token = Some(t);
                    }
                }
            }
            // 2. Then a queued column.
            match self.task_rx.try_recv() {
                Ok(task) => {
                    if let Some(t) = token.take() {
                        let _ = self.token_tx.send(t);
                    }
                    self.encode(task);
                    continue;
                }
                Err(TryRecvError::Disconnected) => return,
                Err(TryRecvError::Empty) => {}
            }
            // 3. Wait for either (only a token holder waits for chunks).
            let chunks = match (&token, parse_open) {
                (Some(_), true) => &self.chunk_rx,
                _ => &never_chunks,
            };
            select! {
                recv(chunks) -> msg => {
                    let t = token.take().expect("waits for chunks only with a token");
                    let t = match msg {
                        Ok(chunk) => self.parse(t, chunk),
                        Err(_) => {
                            parse_open = false;
                            t
                        }
                    };
                    let _ = self.token_tx.send(t);
                },
                recv(self.task_rx) -> msg => {
                    if let Some(t) = token.take() {
                        let _ = self.token_tx.send(t);
                    }
                    match msg {
                        Ok(task) => self.encode(task),
                        Err(_) => return,
                    }
                },
                default(POLL) => {
                    if let Some(t) = token.take() {
                        let _ = self.token_tx.send(t);
                    }
                }
            }
        }
    }

    /// Parses one chunk; returns the parser for reuse (None after a panic: rebuilt on next use).
    fn parse(&self, parser: Option<ChunkParser>, chunk: CsvChunk) -> Option<ChunkParser> {
        let mut parser = parser.unwrap_or_else(|| {
            ChunkParser::new(Arc::clone(&self.plan), Arc::clone(&self.parse_opts))
        });
        let t = Instant::now();
        let res = catch_unwind(AssertUnwindSafe(|| parser.parse(chunk)));
        Shared::add_time(&self.shared.parse_ns, t);
        match res {
            Ok(Ok(pc)) => {
                let _ = self.batch_tx.send(pc);
                Some(parser)
            }
            Ok(Err(e)) => {
                self.shared.fail(e);
                Some(parser)
            }
            Err(p) => {
                self.shared.fail(panic_message("CSV parser", p));
                None
            }
        }
    }

    fn encode(&self, task: ColumnTask) {
        let (rg, col, piece) = (task.row_group, task.col, task.piece);
        let stop = || self.shared.stopped();
        let res = catch_unwind(AssertUnwindSafe(|| {
            encode_task(task, &self.schema, &stop, &self.shared.encode_cpu_ns)
        }))
        .unwrap_or_else(|p| Err(panic_message("parquet encoder", p)));
        let _ = self.done_tx.send((rg, col, piece, res));
    }
}

/// Encoder bookkeeping of one row group in flight.
struct RowGroupSlots {
    columns: Vec<Option<ReadyColumn>>,
    /// Pieces of split columns (empty for whole columns).
    pieces: Vec<Vec<Option<Piece>>>,
    /// Tasks not finished yet.
    left: usize,
}

/// The columns of `arrays` (one per batch) restricted to rows `start..end` of their
/// concatenation (zero-copy slices).
fn slice_rows(arrays: &[ArrayRef], start: usize, end: usize) -> Vec<ArrayRef> {
    let mut out = Vec::new();
    let mut offset = 0;
    for a in arrays {
        let (lo, hi) = (start.max(offset), end.min(offset + a.len()));
        if lo < hi {
            out.push(a.slice(lo - offset, hi - lo));
        }
        offset += a.len();
        if offset >= end {
            break;
        }
    }
    out
}

/// Cuts a row group into column tasks, largest first: whole columns, and pieces of rows for
/// large columns that can be joined afterwards (see [`splittable`]).
fn plan_tasks(
    writer: &(FileWriter, ArrowRowGroupWriterFactory),
    schema: &SchemaRef,
    row_group: usize,
    batches: &[RecordBatch],
    threads: usize,
    piece_bytes: usize,
    shared: &Shared,
) -> Result<(Vec<ColumnTask>, RowGroupSlots)> {
    let (fw, factory) = writer;
    let ncols = schema.fields().len();
    let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    let mut writers: Vec<Option<ArrowColumnWriter>> = factory
        .create_column_writers(row_group)
        .map_err(|e| ConvError::parquet(format!("create column writers: {e}")))?
        .into_iter()
        .map(Some)
        .collect();
    let mut slots = RowGroupSlots {
        columns: (0..ncols).map(|_| None).collect(),
        pieces: (0..ncols).map(|_| Vec::new()).collect(),
        left: 0,
    };
    let mut tasks = Vec::with_capacity(ncols);
    for col in 0..ncols {
        let arrays: Vec<ArrayRef> = batches.iter().map(|b| Arc::clone(b.column(col))).collect();
        let bytes: usize = arrays.iter().map(|a| a.get_array_memory_size()).sum();
        let pieces = if piece_bytes > 0
            && bytes > piece_bytes
            && rows > 1
            && splittable(fw.properties(), schema, col)
        {
            bytes.div_ceil(piece_bytes).min(threads).min(rows)
        } else {
            1
        };
        if pieces == 1 {
            let writer = writers[col].take().expect("one writer per column");
            tasks.push(ColumnTask {
                row_group,
                col,
                piece: 0,
                writer,
                arrays,
                capture: None,
                bytes,
            });
            continue;
        }
        shared.split_column_chunks.fetch_add(1, Ordering::Relaxed);
        slots.pieces[col] = (0..pieces).map(|_| None).collect();
        let mut start = 0;
        for piece in 0..pieces {
            let end = rows * (piece + 1) / pieces;
            let (writer, capture) = piece_writer(fw, schema, row_group, col)?;
            tasks.push(ColumnTask {
                row_group,
                col,
                piece,
                writer,
                arrays: slice_rows(&arrays, start, end),
                capture: Some(capture),
                bytes: bytes / pieces,
            });
            start = end;
        }
    }
    // Largest first: the slowest tasks start early instead of finishing a row group late.
    tasks.sort_by_key(|t| std::cmp::Reverse(t.bytes));
    slots.left = tasks.len();
    Ok((tasks, slots))
}

/// Encoder thread: cuts row groups into column tasks for the workers, joins the pieces of split
/// columns and appends finished row groups in order.
///
/// A further row group is accepted while workers would otherwise run out of columns, i.e.
/// while fewer tasks are queued or running than there are workers, up to `max_in_flight`
/// row groups.
#[allow(clippy::too_many_arguments)]
fn encode_thread(
    file: File,
    write: &WriteOptions,
    schema: &SchemaRef,
    sort_by: &[String],
    rg_rx: Receiver<Vec<RecordBatch>>,
    task_tx: Sender<ColumnTask>,
    done_rx: Receiver<TaskDone>,
    threads: usize,
    max_in_flight: usize,
    piece_bytes: Option<usize>,
    shared: &Shared,
) -> Result<FileWriter> {
    // Writer, created from the first row group (or at the end for an input without rows).
    let mut file = Some(file);
    let mut open = |sample: &[RecordBatch]| -> Result<(FileWriter, ArrowRowGroupWriterFactory)> {
        let mut opts = write.clone();
        if opts.dictionary_auto {
            opts.dictionary_cols = Some(choose_dictionary_columns(
                schema,
                sample,
                opts.dict_page_bytes,
            ));
        }
        if opts.byte_stream_split_auto {
            // Candidates: float columns not dictionary-encoded (BYTE_STREAM_SPLIT would only be
            // their fallback encoding otherwise).
            let dict: Option<std::collections::HashSet<&str>> = opts
                .dictionary_cols
                .as_ref()
                .map(|v| v.iter().map(String::as_str).collect());
            let candidates: Vec<String> = schema
                .fields()
                .iter()
                .filter(|f| {
                    matches!(
                        f.data_type(),
                        arrow_schema::DataType::Float32 | arrow_schema::DataType::Float64
                    )
                })
                .filter(|f| {
                    dict.as_ref()
                        .is_some_and(|d| !d.contains(f.name().as_str()))
                })
                .map(|f| f.name().clone())
                .collect();
            let mut chosen = choose_byte_stream_split_columns(schema, sample, &candidates);
            // Dictionary-encoded float columns keep BYTE_STREAM_SPLIT as their fallback.
            chosen.extend(
                schema
                    .fields()
                    .iter()
                    .filter(|f| {
                        matches!(
                            f.data_type(),
                            arrow_schema::DataType::Float32 | arrow_schema::DataType::Float64
                        )
                    })
                    .filter(|f| !candidates.contains(f.name()))
                    .map(|f| f.name().clone()),
            );
            opts.byte_stream_split_cols = Some(chosen);
        }
        let props = build_properties(schema, &opts)?;
        *shared
            .dictionary_columns
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Some(
            schema
                .fields()
                .iter()
                .filter(|f| props.dictionary_enabled(&ColumnPath::from(vec![f.name().clone()])))
                .map(|f| f.name().clone())
                .collect(),
        );
        *shared.bss_columns.lock().unwrap_or_else(|p| p.into_inner()) = Some(
            schema
                .fields()
                .iter()
                .filter(|f| {
                    props.encoding(&ColumnPath::from(vec![f.name().clone()]))
                        == Some(parquet::basic::Encoding::BYTE_STREAM_SPLIT)
                })
                .map(|f| f.name().clone())
                .collect(),
        );
        let file = file.take().expect("writer opened once");
        create_writer(file, schema, props, opts.store_arrow_schema)
    };
    let mut writer: Option<(FileWriter, ArrowRowGroupWriterFactory)> = None;
    let piece_bytes =
        piece_bytes.unwrap_or_else(|| (PIECE_PAGES * write.data_page_bytes).max(MIN_PIECE_BYTES));
    let never_rgs = never::<Vec<RecordBatch>>();
    let mut slots: BTreeMap<usize, RowGroupSlots> = BTreeMap::new();
    let (mut next_index, mut next_write) = (0usize, 0usize);
    let mut unfinished = 0usize; // tasks queued or running
    let mut input_open = true;
    let mut busy_since: Option<Instant> = None;
    // The workers leave as soon as the conversion stops (cancelled, or failed elsewhere, whose
    // error is recorded first): their closed channels then mean "stopping", not a fault here.
    let workers_gone = || {
        if shared.stopped() {
            ConvError::cancelled("conversion cancelled")
        } else {
            ConvError::internal("workers ended early")
        }
    };

    while input_open || !slots.is_empty() {
        if shared.stopped() {
            return Err(ConvError::cancelled("conversion cancelled"));
        }
        let accept = input_open
            && (slots.is_empty() || (slots.len() < max_in_flight && unfinished < threads));
        let rgs = if accept { &rg_rx } else { &never_rgs };
        select! {
            recv(rgs) -> msg => match msg {
                Ok(batches) => {
                    if writer.is_none() {
                        writer = Some(open(&batches)?);
                    }
                    let batches = sort_row_group(schema, batches, sort_by)?;
                    let w = writer.as_ref().expect("writer");
                    let (tasks, rg_slots) =
                        plan_tasks(w, schema, next_index, &batches, threads, piece_bytes, shared)?;
                    drop(batches);
                    busy_since.get_or_insert_with(Instant::now);
                    unfinished += tasks.len();
                    slots.insert(next_index, rg_slots);
                    for task in tasks {
                        task_tx.send(task).map_err(|_| workers_gone())?;
                    }
                    next_index += 1;
                }
                Err(_) => input_open = false,
            },
            recv(done_rx) -> msg => {
                let (rg, col, piece, res) = msg.map_err(|_| workers_gone())?;
                unfinished -= 1;
                let encoded = res?;
                let slot = slots.get_mut(&rg).expect("row group in flight");
                slot.left -= 1;
                match encoded {
                    Encoded::Whole(chunk) => slot.columns[col] = Some(ReadyColumn::Whole(chunk)),
                    Encoded::Piece(part) => {
                        let parts = &mut slot.pieces[col];
                        parts[piece] = Some(part);
                        if parts.iter().all(Option::is_some) {
                            let parts = std::mem::take(parts).into_iter().flatten().collect();
                            slot.columns[col] = Some(merge_pieces(parts)?);
                        }
                    }
                }
                let (fw, _) = writer.as_mut().expect("writer exists once a task is done");
                while slots.get(&next_write).is_some_and(|s| s.left == 0) {
                    let done = slots.remove(&next_write).expect("checked");
                    let columns = done.columns.into_iter().map(|c| c.expect("all columns done"));
                    append_row_group(fw, columns.collect())?;
                    next_write += 1;
                }
                if slots.is_empty() {
                    if let Some(t) = busy_since.take() {
                        Shared::add_time(&shared.encode_ns, t);
                    }
                }
            },
            default(POLL) => {}
        }
    }
    drop(task_tx);
    match writer {
        Some((fw, _)) => Ok(fw),
        None => Ok(open(&[])?.0),
    }
}

fn plan_from_header(cfg: &ConvertConfig, header: &[u8]) -> Result<ReadPlan> {
    let names = parse_header_names(header, cfg.dialect)?;
    if !cfg.ignore_missing_columns {
        return ReadPlan::from_header(
            &names,
            &cfg.columns,
            cfg.default_dtype.as_deref(),
            cfg.allow_extra_columns,
        );
    }
    let (kept, missing) = split_missing(&names, &cfg.columns);
    let mut plan = ReadPlan::from_header(
        &names,
        &kept,
        cfg.default_dtype.as_deref(),
        cfg.allow_extra_columns,
    )?;
    plan.missing_columns = missing;
    Ok(plan)
}

/// Header inspection result.
#[derive(Debug, Clone)]
pub struct HeaderInfo {
    pub columns: Vec<String>,
    /// Physical line number of the header.
    pub header_line: u64,
}

/// Reads only as much of the file as needed to return the header's column names.
pub fn inspect_header(
    path: &str,
    dialect: Dialect,
    encoding: Option<&str>,
    decode: DecodeOptions,
) -> Result<HeaderInfo> {
    let encoding = resolve_encoding(encoding)?;
    let mut rdr = open_decompressor(path, decode, Arc::new(AtomicU64::new(0)))?;
    let mut pending = Vec::new();
    let mut buf = vec![0u8; 64 << 10];
    let mut sp = Splitter::new(dialect);
    let mut line: u64 = 1;
    let mut bom_checked = false;
    loop {
        let n = rdr
            .read(&mut buf)
            .map_err(|e| map_decode_error(e, path, decode.memlimit_bytes))?;
        pending.extend_from_slice(&buf[..n]);
        if !bom_checked && (pending.len() >= BOM.len() || n == 0) {
            if pending.starts_with(BOM) {
                pending.drain(..BOM.len());
            }
            bom_checked = true;
        }
        if bom_checked {
            while let Some(le) = sp.scan(&pending, true) {
                let n_line = le.end + 1;
                if !(le.comment || le.is_blank(&pending)) {
                    let header = transcode(pending[..n_line].to_vec(), encoding);
                    let columns = parse_header_names(&header, dialect)?;
                    return Ok(HeaderInfo {
                        columns,
                        header_line: line,
                    });
                }
                line += count_lines(&pending[..n_line]);
                pending.drain(..n_line);
                sp.consume(n_line);
            }
        }
        if n == 0 {
            if pending.trim_ascii().is_empty() || sp.in_quotes() {
                return Err(ConvError::parse(format!("'{path}' contains no CSV header")));
            }
            let header = transcode(pending, encoding);
            let columns = parse_header_names(&header, dialect)?;
            return Ok(HeaderInfo {
                columns,
                header_line: line,
            });
        }
        if pending.len() > (256 << 20) {
            return Err(ConvError::parse(
                "CSV header exceeds 256 MiB without a line end",
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorKind;
    use arrow_schema::DataType;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    fn temp_path(name: &str) -> String {
        let dir = std::env::temp_dir().join(format!("xz2pq-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir.join(name).to_string_lossy().into_owned()
    }

    fn config(input: &str, output: &str) -> ConvertConfig {
        ConvertConfig {
            input_path: input.to_string(),
            output_path: output.to_string(),
            columns: vec![("id".into(), "int64".into())],
            default_dtype: Some("float64".into()),
            dialect: Dialect::default(),
            has_header: true,
            allow_extra_columns: false,
            allow_truncated_rows: false,
            ignore_missing_columns: false,
            truncate_zero_decimals: false,
            null_regex: None,
            null_values: vec![],
            encoding: None,
            skip_bad_rows: false,
            max_bad_rows: None,
            decode: DecodeOptions {
                threads: 4,
                memlimit_bytes: 512 << 20,
            },
            threads: 4,
            parse_threads: Some(3),
            parse_memory_bytes: 64 << 20,
            csv_chunk_bytes: Some(4096),
            csv_batch_rows: Some(100),
            max_record_bytes: None,
            row_group_bytes: 64 << 10,
            column_piece_bytes: None,
            max_row_group_rows: None,
            encode_row_groups: 2,
            write: WriteOptions {
                zstd_level: 3,
                writer_version: "v2".into(),
                statistics: "none".into(),
                write_page_index: false,
                data_page_bytes: 1 << 20,
                data_page_rows: None,
                dict_page_bytes: 1 << 20,
                categorical_cols: vec![],
                dictionary_cols: None,
                dictionary_auto: true,
                byte_stream_split_cols: None,
                byte_stream_split_auto: true,
                delta_encoding: true,
                store_arrow_schema: false,
                sort_by: vec![],
            },
            overwrite: true,
        }
    }

    fn write_multiblock_xz(path: &str, rows: usize) {
        let mut csv = String::from("id,a,b\n");
        for i in 0..rows {
            csv.push_str(&format!("{i},{}.5,{}\n", i * 2, i as f64 / 3.0));
        }
        let opts = xz_native::EncoderOptions::preset(1)
            .unwrap()
            .threads(2)
            .block_size(16 << 10);
        let data = xz_native::compress_with_options(csv.as_bytes(), &opts).unwrap();
        let layout_blocks = {
            fs::write(path, &data).unwrap();
            crate::decode::xz_layout(path).unwrap().blocks
        };
        assert!(layout_blocks > 1, "test input must be multi-block");
    }

    #[test]
    fn multiblock_input_with_threaded_decoder() {
        let input = temp_path("mb.csv.xz");
        let output = temp_path("mb.parquet");
        write_multiblock_xz(&input, 20_000);
        let mut ticks = 0;
        let stats = convert(&config(&input, &output), None, &mut |_| {
            ticks += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(stats.rows_written, 20_000);
        assert!(stats.row_groups > 1);
        assert!(ticks >= 1);

        let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(&output).unwrap())
            .unwrap()
            .build()
            .unwrap();
        let mut expected = 0i64;
        for batch in reader {
            let batch = batch.unwrap();
            let ids = batch
                .column(0)
                .as_any()
                .downcast_ref::<arrow_array::Int64Array>()
                .unwrap();
            for v in ids.values() {
                assert_eq!(*v, expected);
                expected += 1;
            }
        }
        assert_eq!(expected, 20_000);
        let _ = fs::remove_file(&input);
        let _ = fs::remove_file(&output);
    }

    /// All values of a file, column by column, as strings.
    fn read_columns(path: &str) -> Vec<Vec<String>> {
        let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(path).unwrap())
            .unwrap()
            .build()
            .unwrap();
        let mut cols: Vec<Vec<String>> = Vec::new();
        for batch in reader {
            let batch = batch.unwrap();
            cols.resize(batch.num_columns(), Vec::new());
            for (c, out) in batch.columns().iter().zip(cols.iter_mut()) {
                let fmt =
                    arrow_cast::display::ArrayFormatter::try_new(c.as_ref(), &Default::default())
                        .unwrap();
                out.extend((0..c.len()).map(|i| fmt.value(i).to_string()));
            }
        }
        cols
    }

    #[test]
    fn large_columns_are_split_and_joined() {
        let input = temp_path("split.csv.xz");
        let mut csv = String::from("id,txt,cat,x,n\n");
        for i in 0..30_000u64 {
            let x = (i * 2654435761 % 1000003) as f64 / 7.0;
            let n = if i % 11 == 0 {
                String::new()
            } else {
                (i * 3).to_string()
            };
            csv.push_str(&format!(
                "{i},row {i} text {},c{},{x},{n}\n",
                i * 7919 % 10007,
                i % 5
            ));
        }
        let data = xz_native::compress_with_options(
            csv.as_bytes(),
            &xz_native::EncoderOptions::preset(1).unwrap(),
        )
        .unwrap();
        fs::write(&input, data).unwrap();

        let run = |name: &str, piece: Option<usize>, statistics: &str| {
            let output = temp_path(name);
            let mut cfg = config(&input, &output);
            cfg.columns = vec![
                ("id".into(), "int64".into()),
                ("txt".into(), "utf8".into()),
                ("cat".into(), "utf8".into()),
                ("x".into(), "float64".into()),
                ("n".into(), "int32".into()),
            ];
            cfg.default_dtype = None;
            cfg.row_group_bytes = 2 << 20;
            cfg.column_piece_bytes = piece;
            cfg.write.data_page_bytes = 16 << 10;
            cfg.write.statistics = statistics.into();
            let stats = convert(&cfg, None, &mut |_| Ok(())).unwrap();
            assert_eq!(stats.rows_written, 30_000);
            (stats, read_columns(&output), output)
        };
        let (whole, expected, out1) = run("whole.parquet", None, "none");
        assert_eq!(whole.split_column_chunks, 0);
        let (split, got, out2) = run("split.parquet", Some(64 << 10), "none");
        assert!(split.split_column_chunks > 0, "{split:?}");
        assert!(split.row_groups > 1);
        assert_eq!(got, expected);
        assert_eq!(got[0][29_999], "29999");
        assert_eq!(got[4][0], ""); // nulls survive the join

        // With statistics, columns are not split (their statistics would need merging).
        let (stats, got, out3) = run("stats.parquet", Some(64 << 10), "chunk");
        assert_eq!(stats.split_column_chunks, 0);
        assert_eq!(got, expected);
        for p in [input, out1, out2, out3] {
            let _ = fs::remove_file(p);
        }
    }

    #[test]
    fn cancelled_before_start_leaves_nothing() {
        let input = temp_path("cancel.csv.xz");
        let output = temp_path("cancel.parquet");
        write_multiblock_xz(&input, 5_000);
        let flag = Arc::new(AtomicBool::new(true));
        let err = convert(&config(&input, &output), Some(flag), &mut |_| Ok(())).unwrap_err();
        assert!(err.is_cancelled(), "{err}");
        assert!(!Path::new(&output).exists());
        assert!(!Path::new(&tmp_path_for(&output)).exists());
        let _ = fs::remove_file(&input);
    }

    #[test]
    fn progress_error_aborts() {
        let input = temp_path("prog.csv.xz");
        let output = temp_path("prog.parquet");
        write_multiblock_xz(&input, 5_000);
        let err = convert(&config(&input, &output), None, &mut |_| {
            Err(ConvError::cancelled("stop"))
        })
        .unwrap_err();
        assert!(err.is_cancelled());
        assert!(!Path::new(&output).exists());
        assert!(!Path::new(&tmp_path_for(&output)).exists());
        let _ = fs::remove_file(&input);
    }

    fn write_xz(path: &str, data: &[u8]) {
        let opts = xz_native::EncoderOptions::preset(0).unwrap();
        fs::write(path, xz_native::compress_with_options(data, &opts).unwrap()).unwrap();
    }

    /// Converts `data` with `edit` applied to the default test config; removes the files.
    fn run(id: &str, data: &[u8], edit: impl FnOnce(&mut ConvertConfig)) -> Result<ConvertStats> {
        let opts = xz_native::EncoderOptions::preset(0).unwrap();
        let xz = xz_native::compress_with_options(data, &opts).unwrap();
        convert_xz(id, &xz, edit).0
    }

    /// Converts the compressed input `xz`; returns the outcome and the values written.
    fn convert_xz(
        id: &str,
        xz: &[u8],
        edit: impl FnOnce(&mut ConvertConfig),
    ) -> (Result<ConvertStats>, Vec<Vec<String>>) {
        let input = temp_path(&format!("{id}.csv.xz"));
        let output = temp_path(&format!("{id}.parquet"));
        fs::write(&input, xz).unwrap();
        let mut cfg = config(&input, &output);
        edit(&mut cfg);
        let res = convert(&cfg, None, &mut |_| Ok(()));
        assert!(!Path::new(&tmp_path_for(&cfg.output_path)).exists());
        let values = match res.is_ok() {
            true => read_columns(&cfg.output_path),
            false => vec![],
        };
        let _ = fs::remove_file(&input);
        let _ = fs::remove_file(&cfg.output_path);
        (res, values)
    }

    fn assert_err(res: Result<ConvertStats>, kind: ErrorKind, needle: &str) {
        let err = res.unwrap_err();
        assert_eq!(err.kind, kind, "{err}");
        assert!(err.msg.contains(needle), "{err}");
    }

    #[test]
    fn panic_message_names_stage_and_payload() {
        let msg = |p: Box<dyn Any + Send>| panic_message("CSV parser", p).msg;
        assert_eq!(
            msg(Box::new("boom")),
            "internal error in CSV parser thread: boom"
        );
        assert_eq!(
            msg(Box::new(String::from("bang"))),
            "internal error in CSV parser thread: bang"
        );
        assert_eq!(
            msg(Box::new(42)),
            "internal error in CSV parser thread: unknown panic"
        );
        assert_eq!(panic_message("x", Box::new("y")).kind, ErrorKind::Internal);
    }

    #[test]
    fn null_regex_combines_pattern_and_values() {
        assert!(build_null_regex(None, &[]).unwrap().is_none());
        let re = build_null_regex(None, &["NA".into(), "a.b".into()])
            .unwrap()
            .unwrap();
        assert!(re.is_match("NA") && re.is_match("a.b") && re.is_match(""));
        assert!(!re.is_match("axb") && !re.is_match("NAN"));
        // An empty entry is not added twice.
        let re = build_null_regex(Some("^-$"), &["".into(), "NA".into()])
            .unwrap()
            .unwrap();
        assert_eq!(re.as_str(), "(?:^-$)|^(?:|NA)$");
        assert!(re.is_match("-") && re.is_match("") && !re.is_match("x"));
        let err = build_null_regex(Some("("), &[]).unwrap_err();
        assert!(err.msg.contains("invalid null_regex"), "{err}");
    }

    #[test]
    fn invalid_options_fail_before_reading() {
        let data = b"id\n1\n";
        type Edit = fn(&mut ConvertConfig);
        let cases: [(Edit, &str); 5] = [
            (|c| c.threads = 0, "threads and parse_threads must be >= 1"),
            (
                |c| c.parse_threads = Some(0),
                "threads and parse_threads must be >= 1",
            ),
            (
                |c| c.has_header = false,
                "default_dtype requires has_header=True",
            ),
            (
                |c| c.encode_row_groups = 0,
                "encode_row_groups must be >= 1",
            ),
            (
                |c| c.max_row_group_rows = Some(0),
                "max_row_group_rows must be > 0",
            ),
        ];
        for (i, (edit, needle)) in cases.into_iter().enumerate() {
            assert_err(
                run(&format!("opt{i}"), data, edit),
                ErrorKind::Config,
                needle,
            );
        }
    }

    #[test]
    fn existing_output_kept_without_overwrite() {
        let input = temp_path("keep.csv.xz");
        let output = temp_path("keep.parquet");
        write_xz(&input, b"id\n1\n");
        fs::write(&output, b"old").unwrap();
        let mut cfg = config(&input, &output);
        cfg.overwrite = false;
        let err = convert(&cfg, None, &mut |_| Ok(())).unwrap_err();
        assert_eq!(err.kind, ErrorKind::Io);
        assert!(
            err.msg.contains("already exists (pass overwrite=True"),
            "{err}"
        );
        assert_eq!(fs::read(&output).unwrap(), b"old");
        cfg.overwrite = true;
        assert_eq!(
            convert(&cfg, None, &mut |_| Ok(())).unwrap().rows_written,
            1
        );
        let _ = fs::remove_file(&input);
        let _ = fs::remove_file(&output);
    }

    #[test]
    fn missing_input_or_output_folder() {
        let missing = temp_path("does-not-exist.csv.xz");
        let output = temp_path("never.parquet");
        let err = convert(&config(&missing, &output), None, &mut |_| Ok(())).unwrap_err();
        assert_eq!(err.kind, ErrorKind::Io);
        assert!(err.msg.contains("does not exist or is not a file"), "{err}");
        // A folder is not a file either.
        let dir = temp_path("");
        let err = convert(&config(&dir, &output), None, &mut |_| Ok(())).unwrap_err();
        assert!(err.msg.contains("is not a file"), "{err}");

        let res = run("nodir", b"id\n1\n", |c| {
            c.output_path = temp_path("no-such-folder/out.parquet");
        });
        assert_err(res, ErrorKind::Io, "cannot create");
    }

    #[test]
    fn output_that_is_a_folder_is_not_replaced() {
        let out_dir = temp_path("out-is-a-dir.parquet");
        fs::create_dir_all(&out_dir).unwrap();
        let res = run("outdir", b"id\n1\n", |c| c.output_path = out_dir.clone());
        assert_err(res, ErrorKind::Io, "cannot move");
        assert!(Path::new(&out_dir).is_dir());
        let _ = fs::remove_dir(&out_dir);
    }

    #[test]
    fn tiny_inputs_without_rows() {
        // Shorter than a BOM: the splitter waits for more bytes before checking for one.
        let stats = run("tiny1", b"id", |_| {}).unwrap();
        assert_eq!((stats.rows_written, stats.columns), (0, 1));
        let stats = run("tiny2", b"\xEF\xBB\xBFid", |_| {}).unwrap();
        assert_eq!((stats.rows_written, stats.columns), (0, 1));
    }

    #[test]
    fn header_errors() {
        let res = run("hq", b"\"id,b\n", |_| {});
        assert_err(res, ErrorKind::Parse, "unclosed quote in the CSV header");
        let res = run("hc", b"#only a comment\n\n", |c| {
            c.dialect.comment = Some(b'#')
        });
        assert_err(res, ErrorKind::Parse, "contains no CSV header");
        let long_header = format!("id,{}\n1,2\n", "x".repeat(5000));
        let res = run("hl", long_header.as_bytes(), |c| {
            c.csv_chunk_bytes = Some(1024);
            c.max_record_bytes = Some(2048);
        });
        assert_err(
            res,
            ErrorKind::Parse,
            "CSV header exceeds 0 MiB without a line end",
        );
    }

    #[test]
    fn record_longer_than_max_record() {
        let data = format!("id,s\n1,a\n2,{}\n3,c\n", "y".repeat(5000));
        let res = run("rec", data.as_bytes(), |c| {
            c.csv_chunk_bytes = Some(1024);
            c.max_record_bytes = Some(2048);
            c.default_dtype = Some("utf8".into());
        });
        assert_err(
            res,
            ErrorKind::Parse,
            "exceeds max_record_mb=0 MiB (starting at line 3)",
        );
        // The same record fits a larger limit.
        let stats = run("rec2", data.as_bytes(), |c| {
            c.csv_chunk_bytes = Some(1024);
            c.max_record_bytes = Some(8192);
            c.default_dtype = Some("utf8".into());
        })
        .unwrap();
        assert_eq!(stats.rows_written, 3);
    }

    #[test]
    fn skipped_rows_without_limit() {
        let data = b"id\n1\nx\n2\ny\n3\n";
        let stats = run("skip", data, |c| {
            c.skip_bad_rows = true;
            c.max_bad_rows = None;
        })
        .unwrap();
        assert_eq!((stats.rows_written, stats.bad_rows), (3, 2));
        assert_eq!(stats.bad_row_lines, vec![3, 5]);
        let res = run("skip1", data, |c| {
            c.skip_bad_rows = true;
            c.max_bad_rows = Some(1);
        });
        assert_err(res, ErrorKind::Parse, "more than max_bad_rows=1");
    }

    #[test]
    fn inspect_header_cases() {
        let inspect = |name: &str, data: &[u8], comment: Option<u8>| {
            let path = temp_path(name);
            write_xz(&path, data);
            let dialect = Dialect {
                comment,
                ..Dialect::default()
            };
            let decode = DecodeOptions {
                threads: 1,
                memlimit_bytes: 64 << 20,
            };
            let res = inspect_header(&path, dialect, None, decode);
            let _ = fs::remove_file(&path);
            res
        };
        let info = inspect(
            "ih1",
            b"\xEF\xBB\xBF#c\n\n#d\na,\"b\nc\"\n1,2\n",
            Some(b'#'),
        )
        .unwrap();
        assert_eq!(info.columns, ["a", "b\nc"]);
        assert_eq!(info.header_line, 4);
        // Header at the end of the file, without line end, shorter than a BOM.
        let info = inspect("ih2", b"\n\nx", None).unwrap();
        assert_eq!((info.columns, info.header_line), (vec!["x".to_string()], 3));
        let info = inspect("ih3", b"q", None).unwrap();
        assert_eq!((info.columns, info.header_line), (vec!["q".to_string()], 1));
        // A header spread over several reads.
        let wide: Vec<String> = (0..20_000).map(|i| format!("column_{i}")).collect();
        let info = inspect("ih4", wide.join(",").as_bytes(), None).unwrap();
        assert_eq!(info.columns, wide);
        for (name, data, comment) in [
            ("ih5", &b""[..], None),
            ("ih6", b"\n#x\n  ", Some(b'#')),
            ("ih7", b"\"a,b\n", None),
        ] {
            let err = inspect(name, data, comment).unwrap_err();
            assert_eq!(err.kind, ErrorKind::Parse);
            assert!(err.msg.contains("contains no CSV header"), "{err}");
        }
        let path = temp_path("ih8");
        fs::write(&path, b"not compressed at all").unwrap();
        let decode = DecodeOptions {
            threads: 1,
            memlimit_bytes: 64 << 20,
        };
        let err = inspect_header(&path, Dialect::default(), None, decode).unwrap_err();
        assert_eq!(err.kind, ErrorKind::Decompress, "{err}");
        let err = inspect_header(&path, Dialect::default(), Some("klingon"), decode).unwrap_err();
        assert_eq!(err.kind, ErrorKind::Config, "{err}");
        let _ = fs::remove_file(&path);
    }

    /// An XZ file made of `copies` concatenated streams of `body` after a `header` stream.
    fn write_repeated_xz(path: &str, header: &[u8], body: &[u8], copies: usize) {
        let opts = xz_native::EncoderOptions::preset(0).unwrap();
        let mut data = xz_native::compress_with_options(header, &opts).unwrap();
        let body = xz_native::compress_with_options(body, &opts).unwrap();
        for _ in 0..copies {
            data.extend_from_slice(&body);
        }
        fs::write(path, data).unwrap();
    }

    fn crc32(data: &[u8]) -> u32 {
        let mut crc = !0u32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
            }
        }
        !crc
    }

    /// An XZ file holding `data` stored (uncompressed LZMA2 chunks, no check): quick to build
    /// for large incompressible inputs.
    fn stored_xz(data: &[u8], dict_prop: u8) -> Vec<u8> {
        let varint = |mut n: usize, out: &mut Vec<u8>| {
            while n >= 0x80 {
                out.push(n as u8 | 0x80);
                n >>= 7;
            }
            out.push(n as u8);
        };
        let pad4 = |out: &mut Vec<u8>, from: usize| {
            while !(out.len() - from).is_multiple_of(4) {
                out.push(0);
            }
        };
        let mut out = vec![0xFD, b'7', b'z', b'X', b'Z', 0, 0, 0];
        out.extend(crc32(&[0, 0]).to_le_bytes());
        // Block header: 12 bytes, one filter (LZMA2; dictionary size from `dict_prop`).
        let header = [0x02, 0x00, 0x21, 0x01, dict_prop, 0, 0, 0];
        let block_start = out.len();
        out.extend(header);
        out.extend(crc32(&header).to_le_bytes());
        for (i, part) in data.chunks(1 << 16).enumerate() {
            out.push(if i == 0 { 0x01 } else { 0x02 });
            out.extend(((part.len() - 1) as u16).to_be_bytes());
            out.extend(part);
        }
        out.push(0x00);
        let unpadded = out.len() - block_start;
        pad4(&mut out, block_start);
        let index_start = out.len();
        out.extend([0x00, 0x01]);
        varint(unpadded, &mut out);
        varint(data.len(), &mut out);
        pad4(&mut out, index_start);
        out.extend(crc32(&out[index_start..]).to_le_bytes());
        let mut footer = (((out.len() - index_start) / 4 - 1) as u32)
            .to_le_bytes()
            .to_vec();
        footer.extend([0, 0]);
        out.extend(crc32(&footer).to_le_bytes());
        out.extend(footer);
        out.extend(b"YZ");
        out
    }

    #[test]
    fn progress_while_waiting_for_a_busy_encoder() {
        // The first row group holds 8 MiB of random letters (16 columns), which zstd level 19
        // compresses in well over 100 ms; the next two are tiny. All three come from one
        // chunk, so sending the third waits for the encoder, and progress is reported meanwhile.
        let input = temp_path("busy.csv.xz");
        let ncols = 16;
        let names: Vec<String> = (0..ncols).map(|i| format!("c{i}")).collect();
        let mut csv = names.join(",").into_bytes();
        csv.push(b'\n');
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..128 {
            for c in 0..ncols {
                for _ in 0..4096 {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    csv.push(b'a' + (x % 26) as u8);
                }
                csv.push(if c + 1 == ncols { b'\n' } else { b',' });
            }
        }
        csv.extend(
            format!("{}\n", vec!["a"; ncols].join(","))
                .repeat(256)
                .as_bytes(),
        );
        fs::write(&input, stored_xz(&csv, 0x08)).unwrap();
        let flag = Arc::new(AtomicBool::new(false));
        let attempt = |name: &str, on_wait: &dyn Fn() -> Result<()>| {
            let output = temp_path(name);
            let mut cfg = config(&input, &output);
            cfg.columns = vec![];
            cfg.default_dtype = Some("utf8".into());
            cfg.threads = 1;
            cfg.encode_row_groups = 1;
            cfg.csv_chunk_bytes = Some(64 << 20);
            cfg.csv_batch_rows = None;
            cfg.max_row_group_rows = Some(128);
            cfg.row_group_bytes = 1 << 30;
            cfg.column_piece_bytes = Some(0);
            cfg.write.zstd_level = 19;
            cfg.write.dictionary_auto = false;
            cfg.write.dictionary_cols = Some(vec![]);
            flag.store(false, Ordering::Relaxed);
            let mut waits = 0;
            let res = convert(&cfg, Some(Arc::clone(&flag)), &mut |p| {
                if p.rows == 0 || p.done {
                    return Ok(());
                }
                waits += 1;
                on_wait()
            });
            assert!(!Path::new(&tmp_path_for(&output)).exists());
            let written = Path::new(&output).exists();
            let _ = fs::remove_file(&output);
            (res, waits, written)
        };

        let (res, waits, written) = attempt("busy-err.parquet", &|| {
            Err(ConvError::cancelled("stop while waiting"))
        });
        assert_eq!(res.unwrap_err().msg, "stop while waiting");
        assert!(waits == 1 && !written);

        // Cancelled while waiting: the encoder leaves, which ends the wait.
        let (res, waits, written) = attempt("busy-cancel.parquet", &|| {
            flag.store(true, Ordering::Relaxed);
            Ok(())
        });
        assert!(res.unwrap_err().is_cancelled() && !written);
        assert_eq!(waits, 1);
        let _ = fs::remove_file(&input);
    }

    #[test]
    fn decoder_waits_for_a_stalled_consumer() {
        // 256 MiB of rows; the first progress call blocks the caller thread for 0.5 s, so no
        // chunk is consumed meanwhile: the decoder stops once its buffers are full instead of
        // decoding everything ahead.
        let input = temp_path("stall.csv.xz");
        write_repeated_xz(&input, b"id\n", &b"1\n".repeat(1 << 19), 256);
        let output = temp_path("stall.parquet");
        let mut cfg = config(&input, &output);
        cfg.threads = 1;
        cfg.decode.threads = 1;
        let mut calls = 0;
        let mut decoded = 0;
        let err = convert(&cfg, None, &mut |p| {
            calls += 1;
            if calls == 1 {
                std::thread::sleep(Duration::from_millis(500));
                return Ok(());
            }
            decoded = p.decompressed_bytes;
            Err(ConvError::cancelled("seen enough"))
        })
        .unwrap_err();
        assert_eq!(err.msg, "seen enough");
        assert!(decoded > 0 && decoded < 128 << 20, "{decoded}");
        assert!(!Path::new(&output).exists());
        assert!(!Path::new(&tmp_path_for(&output)).exists());
        let _ = fs::remove_file(&input);
    }

    #[test]
    fn inspect_header_gives_up_on_a_huge_first_line() {
        let path = temp_path("huge-header.csv.xz");
        write_repeated_xz(&path, b"a,", &[b'x'; 1 << 20], 257);
        let decode = DecodeOptions {
            threads: 1,
            memlimit_bytes: 64 << 20,
        };
        let err = inspect_header(&path, Dialect::default(), None, decode).unwrap_err();
        assert_eq!(err.kind, ErrorKind::Parse);
        assert_eq!(err.msg, "CSV header exceeds 256 MiB without a line end");
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn no_header_and_automatic_chunk_size() {
        let (res, values) = convert_xz("nohead", &stored_xz(b"1,x\n2,y\n3,z", 0x08), |c| {
            c.has_header = false;
            c.columns = vec![("id".into(), "int64".into()), ("s".into(), "utf8".into())];
            c.default_dtype = None;
            c.csv_chunk_bytes = None;
        });
        let stats = res.unwrap();
        assert_eq!(stats.csv_chunk_bytes, auto_chunk_bytes(2));
        assert_eq!(stats.csv_chunk_bytes, 2 << 20);
        assert_eq!(values, [["1", "2", "3"], ["x", "y", "z"]]);
    }

    #[test]
    fn unclosed_quote_in_rows() {
        let res = run("uq-eof", b"id,s\n1,ok\n2,\"open\n3,x\n", |c| {
            c.default_dtype = Some("utf8".into());
        });
        assert_err(
            res,
            ErrorKind::Parse,
            "quoted field opened at line 3 never ends",
        );
        let data = format!("id,s\n1,ok\n2,\"{}\n", "line\n".repeat(2000));
        let res = run("uq-cap", data.as_bytes(), |c| {
            c.default_dtype = Some("utf8".into());
            c.csv_chunk_bytes = Some(1024);
            c.max_record_bytes = Some(4096);
        });
        let needle = "exceeds max_record_mb=0 MiB (likely an unclosed quote opened at line 3)";
        assert_err(res, ErrorKind::Parse, needle);
    }

    #[test]
    fn dialect_options_reach_the_parser() {
        let data = b"id;s\n# comment\n1;\"a\\\"b\"\n2;NA\n3;\n";
        let (res, values) = convert_xz("dialect", &stored_xz(data, 0x08), |c| {
            c.dialect = Dialect {
                delimiter: b';',
                quote: b'"',
                escape: Some(b'\\'),
                comment: Some(b'#'),
            };
            c.default_dtype = Some("utf8".into());
            c.null_values = vec!["NA".into()];
            c.encoding = Some("latin-1".into()); // ASCII input: no conversion needed
        });
        assert_eq!(res.unwrap().rows_written, 3);
        assert_eq!(values, [["1", "2", "3"], ["a\"b", "", ""]]);
    }

    #[test]
    fn bad_rows_within_the_limit() {
        let stats = run("skip-limit", b"id\n1\nx\n2\ny\n3\n", |c| {
            c.skip_bad_rows = true;
            c.max_bad_rows = Some(2);
        })
        .unwrap();
        assert_eq!((stats.rows_written, stats.bad_rows), (3, 2));
        assert_eq!(stats.bad_row_samples.len(), 2);
        assert!(
            stats.bad_row_samples[0].starts_with("line 3: "),
            "{stats:?}"
        );
    }

    #[test]
    fn missing_columns_are_skipped_with_their_options() {
        let data = b"id,x,y\n1,0.5,a\n2,1.5,b\n";
        let (res, values) = convert_xz("skipcols", &stored_xz(data, 0x08), |c| {
            c.ignore_missing_columns = true;
            c.default_dtype = None;
            c.columns = vec![
                ("id".into(), "int64".into()),
                ("gone".into(), "utf8".into()),
                ("x".into(), "float64".into()),
            ];
            c.allow_extra_columns = true;
            c.write.categorical_cols = vec!["gone".into()];
            c.write.dictionary_auto = false;
            c.write.dictionary_cols = Some(vec!["gone".into()]);
            c.write.byte_stream_split_auto = false;
            c.write.byte_stream_split_cols = Some(vec!["gone".into(), "x".into()]);
        });
        let stats = res.unwrap();
        assert_eq!(stats.missing_columns, ["gone"]);
        assert_eq!(stats.columns, 2);
        assert!(stats.dictionary_columns.is_empty(), "{stats:?}");
        assert_eq!(stats.byte_stream_split_columns, ["x"]);
        assert_eq!(values, [["1", "2"], ["0.5", "1.5"]]);
        // Without per-column options, only the column list changes.
        let (res, values) = convert_xz("skipcols2", &stored_xz(data, 0x08), |c| {
            c.ignore_missing_columns = true;
            c.default_dtype = None;
            c.columns = vec![("gone".into(), "utf8".into()), ("y".into(), "utf8".into())];
            c.allow_extra_columns = true;
        });
        assert_eq!(res.unwrap().missing_columns, ["gone"]);
        assert_eq!(values, [["a", "b"]]);
    }

    #[test]
    fn dictionary_float_column_keeps_byte_stream_split_fallback() {
        let data = b"x,y\n0.5,1.25\n0.5,2.5\n";
        let (res, values) = convert_xz("dictfloat", &stored_xz(data, 0x08), |c| {
            c.columns = vec![];
            c.write.dictionary_auto = false;
            c.write.dictionary_cols = Some(vec!["x".into()]);
        });
        let stats = res.unwrap();
        assert_eq!(stats.dictionary_columns, ["x"]);
        assert!(
            stats.byte_stream_split_columns.contains(&"x".to_string()),
            "{stats:?}"
        );
        assert_eq!(values, [["0.5", "0.5"], ["1.25", "2.5"]]);
    }

    #[test]
    fn large_utf8_column() {
        let input = temp_path("large.csv.xz");
        let output = temp_path("large.parquet");
        fs::write(&input, stored_xz(b"id,s\n1,abc\n2,\n", 0x08)).unwrap();
        let mut cfg = config(&input, &output);
        cfg.columns = vec![("s".into(), "large_utf8".into())];
        cfg.write.store_arrow_schema = true;
        convert(&cfg, None, &mut |_| Ok(())).unwrap();
        let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(&output).unwrap());
        let schema = Arc::clone(builder.unwrap().schema());
        assert_eq!(
            schema.field_with_name("s").unwrap().data_type(),
            &DataType::LargeUtf8
        );
        assert_eq!(read_columns(&output)[1], ["abc", ""]);
        let _ = fs::remove_file(&input);
        let _ = fs::remove_file(&output);
    }

    #[test]
    fn damaged_input_after_the_header() {
        let mut csv = b"id,s\n".to_vec();
        for i in 0..20_000 {
            csv.extend(format!("{i},row {i}\n").as_bytes());
        }
        let xz = stored_xz(&csv, 0x08);
        let (res, _) = convert_xz("trunc", &xz[..xz.len() / 2], |c| {
            c.default_dtype = Some("utf8".into());
        });
        assert_err(res, ErrorKind::Decompress, "compressed data is truncated");
        // An LZMA2 control byte that is not valid.
        let mut bad = xz.clone();
        bad[24 + 65_536 + 3] = 0xFF;
        let (res, _) = convert_xz("corrupt", &bad, |c| c.default_dtype = Some("utf8".into()));
        assert_err(res, ErrorKind::Decompress, "decompression failed");
    }

    #[test]
    fn dictionary_larger_than_the_memory_limit() {
        // 256 MiB dictionary declared in the block header, 8 MiB allowed.
        let (res, _) = convert_xz("memlimit", &stored_xz(b"id\n1\n", 0x20), |c| {
            c.decode.memlimit_bytes = 8 << 20;
        });
        assert_err(res, ErrorKind::Decompress, "memory limit (8 MiB) exceeded");
    }
}
