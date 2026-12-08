//! Parquet writer configuration and parallel (per-column) row-group encoding.

use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::BufWriter;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use arrow_array::{ArrayRef, RecordBatch};
use arrow_ord::sort::{lexsort_to_indices, SortColumn};
use arrow_schema::{DataType, SchemaRef};
use arrow_select::concat::concat_batches;
use arrow_select::take::take_record_batch;
use bytes::Bytes;
use parquet::arrow::arrow_writer::{
    compute_leaves, ArrowColumnChunk, ArrowColumnWriter, ArrowRowGroupWriterFactory,
    ArrowWriterOptions, InMemoryPageStore, PageKey, PageStore, PageStoreArgs, PageStoreFactory,
};
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, Encoding, EncodingMask, ZstdLevel};
use parquet::column::writer::ColumnCloseResult;
use parquet::file::metadata::{ColumnChunkMetaData, LevelHistogram, PageEncodingStats};
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::types::ColumnPath;
use rayon::prelude::*;

use crate::error::{ConvError, Result};

/// Parquet layout / encoding options.
#[derive(Debug, Clone)]
pub struct WriteOptions {
    pub zstd_level: i32,
    /// "v1" or "v2".
    pub writer_version: String,
    /// "none", "chunk" or "page".
    pub statistics: String,
    pub write_page_index: bool,
    pub data_page_bytes: usize,
    pub data_page_rows: Option<usize>,
    pub dict_page_bytes: usize,
    pub categorical_cols: Vec<String>,
    /// Columns that try dictionary encoding first (falling back to their regular encoding when
    /// the dictionary grows past `dict_page_bytes`). `None`: every column.
    pub dictionary_cols: Option<Vec<String>>,
    /// Choose `dictionary_cols` from a sample of the first row group (overrides the above).
    pub dictionary_auto: bool,
    /// `None`: every float column (that is not categorical); `Some(list)`: only these.
    pub byte_stream_split_cols: Option<Vec<String>>,
    /// Choose `byte_stream_split_cols` by trial compression of the first row group.
    pub byte_stream_split_auto: bool,
    pub delta_encoding: bool,
    pub store_arrow_schema: bool,
    pub sort_by: Vec<String>,
}

fn parse_stats(s: &str) -> Result<EnabledStatistics> {
    match s.trim().to_ascii_lowercase().as_str() {
        "none" => Ok(EnabledStatistics::None),
        "chunk" => Ok(EnabledStatistics::Chunk),
        "page" => Ok(EnabledStatistics::Page),
        other => Err(ConvError::config(format!(
            "statistics must be 'none', 'chunk' or 'page', got '{other}'"
        ))),
    }
}

fn parse_version(s: &str) -> Result<WriterVersion> {
    match s.trim().to_ascii_lowercase().as_str() {
        "v1" | "1" | "1.0" => Ok(WriterVersion::PARQUET_1_0),
        "v2" | "2" | "2.0" => Ok(WriterVersion::PARQUET_2_0),
        other => Err(ConvError::config(format!(
            "writer_version must be 'v1' or 'v2', got '{other}'"
        ))),
    }
}

fn is_float(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Float16 | DataType::Float32 | DataType::Float64
    )
}

fn is_delta_int(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Date32
            | DataType::Timestamp(_, _)
    )
}

/// `o` without the per-column encoding options naming one of `skipped` (columns that were
/// listed but are not in the file). `sort_by` is kept: sorting needs the column.
pub fn without_columns(o: &WriteOptions, skipped: &[String]) -> WriteOptions {
    let mut o = o.clone();
    if skipped.is_empty() {
        return o;
    }
    let keep = |cols: &mut Vec<String>| cols.retain(|c| !skipped.contains(c));
    keep(&mut o.categorical_cols);
    if let Some(d) = o.dictionary_cols.as_mut() {
        keep(d);
    }
    if let Some(b) = o.byte_stream_split_cols.as_mut() {
        keep(b);
    }
    o
}

/// Builds tuned writer properties for `schema`.
pub fn build_properties(schema: &SchemaRef, o: &WriteOptions) -> Result<WriterProperties> {
    let zstd = ZstdLevel::try_new(o.zstd_level)
        .map_err(|e| ConvError::config(format!("invalid zstd_level {}: {e}", o.zstd_level)))?;
    let stats = parse_stats(&o.statistics)?;

    let names: HashSet<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
    let check_cols = |what: &str, cols: &[String]| -> Result<()> {
        match cols.iter().find(|c| !names.contains(c.as_str())) {
            Some(c) => Err(ConvError::schema(format!(
                "{what} column '{c}' is not an output column"
            ))),
            None => Ok(()),
        }
    };
    check_cols("categorical_cols", &o.categorical_cols)?;
    if let Some(d) = &o.dictionary_cols {
        check_cols("dictionary_encoding", d)?;
    }
    if let Some(b) = &o.byte_stream_split_cols {
        check_cols("byte_stream_split", b)?;
    }
    check_cols("sort_by", &o.sort_by)?;

    let cat_set: HashSet<&str> = o.categorical_cols.iter().map(String::as_str).collect();
    let dict_set: Option<HashSet<&str>> = o
        .dictionary_cols
        .as_ref()
        .map(|v| v.iter().map(String::as_str).collect());
    let bss_set: Option<HashSet<&str>> = o
        .byte_stream_split_cols
        .as_ref()
        .map(|v| v.iter().map(String::as_str).collect());

    let mut b = WriterProperties::builder()
        .set_writer_version(parse_version(&o.writer_version)?)
        .set_compression(Compression::ZSTD(zstd))
        .set_statistics_enabled(stats)
        .set_offset_index_disabled(!o.write_page_index)
        .set_data_page_size_limit(o.data_page_bytes)
        .set_data_page_row_count_limit(o.data_page_rows.unwrap_or(usize::MAX))
        .set_dictionary_page_size_limit(o.dict_page_bytes)
        // Row groups are cut by the pipeline itself.
        .set_max_row_group_row_count(None)
        .set_created_by(format!("xz_to_parquet {}", env!("CARGO_PKG_VERSION")));
    if !o.write_page_index && stats == EnabledStatistics::Page {
        // Page statistics without a page index are only useful in page headers.
        b = b.set_write_page_header_statistics(true);
    }

    for field in schema.fields() {
        let name = field.name().as_str();
        let path = ColumnPath::from(vec![name.to_string()]);
        let dt = field.data_type();
        let categorical = cat_set.contains(name) || matches!(dt, DataType::Dictionary(_, _));

        if categorical {
            b = b.set_column_dictionary_enabled(path, true);
            continue;
        }
        // Repeated values compress better as dictionary indices. If the dictionary outgrows
        // `dict_page_bytes`, the writer falls back to the encoding set below.
        let dictionary = match &dict_set {
            None => true,
            Some(s) => s.contains(name),
        };
        b = b.set_column_dictionary_enabled(path.clone(), dictionary);
        if is_float(dt) {
            let bss = match &bss_set {
                None => true,
                Some(s) => s.contains(name),
            };
            if bss {
                b = b.set_column_encoding(path, Encoding::BYTE_STREAM_SPLIT);
            }
        } else if o.delta_encoding && is_delta_int(dt) {
            b = b.set_column_encoding(path, Encoding::DELTA_BINARY_PACKED);
        } else if o.delta_encoding && matches!(dt, DataType::Utf8 | DataType::LargeUtf8) {
            b = b.set_column_encoding(path, Encoding::DELTA_BYTE_ARRAY);
        }
    }
    Ok(b.build())
}

pub type FileWriter = SerializedFileWriter<BufWriter<File>>;

/// Creates the serialized file writer and the per-row-group column writer factory.
pub fn create_writer(
    file: File,
    schema: &SchemaRef,
    props: WriterProperties,
    store_arrow_schema: bool,
) -> Result<(FileWriter, ArrowRowGroupWriterFactory)> {
    let out = BufWriter::with_capacity(8 << 20, file);
    let options = ArrowWriterOptions::new()
        .with_properties(props)
        .with_skip_arrow_metadata(!store_arrow_schema);
    ArrowWriter::try_new_with_options(out, Arc::clone(schema), options)
        .and_then(ArrowWriter::into_serialized_writer)
        .map_err(|e| ConvError::parquet(format!("cannot create parquet writer: {e}")))
}

/// Values per column sampled to decide on dictionary encoding.
const DICT_SAMPLE: usize = 20_000;
/// Dictionary encoding is chosen only if at most this share of sampled values is distinct.
const DICT_MAX_DISTINCT: f64 = 0.5;

/// `dictionary_encoding="auto"`: picks the columns worth dictionary-encoding from a sample of
/// the first row group. A column qualifies if at most half of its sampled values are distinct
/// and its estimated row-group dictionary fits in one dictionary page. A dictionary of mostly
/// unique values only wastes time and space before the writer falls back. Booleans never qualify.
pub fn choose_dictionary_columns(
    schema: &SchemaRef,
    batches: &[RecordBatch],
    dict_page_bytes: usize,
) -> Vec<String> {
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    (0..schema.fields().len())
        .into_par_iter()
        .filter_map(|i| {
            let field = schema.field(i);
            if matches!(field.data_type(), DataType::Boolean) {
                return None;
            }
            let (distinct, sampled, value_bytes) = sample_cardinality(batches, i);
            let keep = if sampled == 0 {
                true // all null so far: a dictionary costs nothing
            } else {
                let ratio = distinct as f64 / sampled as f64;
                let avg = value_bytes as f64 / sampled as f64;
                let est_dict = ratio * total_rows as f64 * avg;
                ratio <= DICT_MAX_DISTINCT && est_dict <= dict_page_bytes as f64
            };
            keep.then(|| field.name().clone())
        })
        .collect()
}

/// Float values per column trial-compressed by `choose_byte_stream_split_columns`.
const BSS_SAMPLE_BYTES: usize = 256 << 10;
/// zstd level of the trial (cheap even when the file is written at level 19).
const BSS_TRIAL_LEVEL: i32 = 3;

/// `byte_stream_split="auto"`: for each float column among `candidates`, compresses a sample of
/// the first row group as plain values and as BYTE_STREAM_SPLIT, and keeps BYTE_STREAM_SPLIT
/// only if it is at least 2% smaller. Which one wins depends on the data: BYTE_STREAM_SPLIT
/// tends to win on noisy measurements, plain on values with few decimals.
pub fn choose_byte_stream_split_columns(
    schema: &SchemaRef,
    batches: &[RecordBatch],
    candidates: &[String],
) -> Vec<String> {
    use arrow_array::Array;
    candidates
        .par_iter()
        .filter(|name| {
            let Ok(idx) = schema.index_of(name) else {
                return false;
            };
            let Some(width) = schema.field(idx).data_type().primitive_width() else {
                return false;
            };
            // Non-null values, as raw little-endian bytes, up to the sample size.
            let mut plain: Vec<u8> = Vec::with_capacity(BSS_SAMPLE_BYTES);
            'outer: for batch in batches {
                let arr = batch.column(idx);
                let data = arr.to_data();
                let Some(buf) = data.buffers().first() else {
                    continue;
                };
                let values = &buf.as_slice()[data.offset() * width..];
                for i in 0..arr.len() {
                    if !arr.is_null(i) {
                        plain.extend_from_slice(&values[i * width..(i + 1) * width]);
                        if plain.len() >= BSS_SAMPLE_BYTES {
                            break 'outer;
                        }
                    }
                }
            }
            let n = plain.len() / width;
            if n < 64 {
                return true; // too little data to judge: keep BYTE_STREAM_SPLIT
            }
            let mut split = vec![0u8; n * width];
            for (i, value) in plain.chunks_exact(width).enumerate() {
                for (b, &byte) in value.iter().enumerate() {
                    split[b * n + i] = byte;
                }
            }
            let size =
                |d: &[u8]| zstd::bulk::compress(d, BSS_TRIAL_LEVEL).map_or(usize::MAX, |c| c.len());
            (size(&split) as f64) < 0.98 * size(&plain) as f64
        })
        .cloned()
        .collect()
}

/// Identity hasher for already-mixed 64-bit keys.
#[derive(Default)]
struct PreHashed(u64);
impl std::hash::Hasher for PreHashed {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("only u64 keys")
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = v;
    }
}

fn hash_bytes(b: &[u8]) -> u64 {
    // FNV-1a, then a final mix: plenty for a cardinality estimate.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in b {
        h = (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^ (h >> 33)
}

/// (distinct values, sampled non-null values, their total bytes) over up to DICT_SAMPLE values.
fn sample_cardinality(batches: &[RecordBatch], col: usize) -> (usize, usize, usize) {
    use arrow_array::cast::AsArray;
    use arrow_array::Array;
    let mut seen: HashSet<u64, std::hash::BuildHasherDefault<PreHashed>> = HashSet::default();
    let (mut sampled, mut bytes) = (0usize, 0usize);
    'outer: for batch in batches {
        let arr = batch.column(col);
        match arr.data_type() {
            DataType::Utf8 | DataType::LargeUtf8 => {
                let values: Box<dyn Iterator<Item = &str>> =
                    if let Some(a) = arr.as_string_opt::<i32>() {
                        Box::new(a.iter().flatten())
                    } else if let Some(a) = arr.as_string_opt::<i64>() {
                        Box::new(a.iter().flatten())
                    } else {
                        continue;
                    };
                for v in values {
                    seen.insert(hash_bytes(v.as_bytes()));
                    sampled += 1;
                    bytes += v.len();
                    if sampled >= DICT_SAMPLE {
                        break 'outer;
                    }
                }
            }
            dt => {
                let Some(width) = dt.primitive_width() else {
                    return (0, 0, 0); // other types: no estimate, keep the default
                };
                let data = arr.to_data();
                let Some(buf) = data.buffers().first() else {
                    return (0, 0, 0);
                };
                let values = &buf.as_slice()[data.offset() * width..];
                for i in 0..arr.len() {
                    if arr.is_null(i) {
                        continue;
                    }
                    seen.insert(hash_bytes(&values[i * width..(i + 1) * width]));
                    sampled += 1;
                    bytes += width;
                    if sampled >= DICT_SAMPLE {
                        break 'outer;
                    }
                }
            }
        }
    }
    (seen.len(), sampled, bytes)
}

/// Sorts all rows of a row group by `sort_by` (lexicographically, nulls first).
pub fn sort_row_group(
    schema: &SchemaRef,
    batches: Vec<RecordBatch>,
    sort_by: &[String],
) -> Result<Vec<RecordBatch>> {
    if sort_by.is_empty() || batches.is_empty() {
        return Ok(batches);
    }
    let merged = concat_batches(schema, &batches)
        .map_err(|e| ConvError::internal(format!("concat: {e}")))?;
    drop(batches);
    let keys: Vec<SortColumn> = sort_by
        .iter()
        .map(|name| {
            let idx = schema
                .index_of(name)
                .map_err(|e| ConvError::schema(e.to_string()))?;
            Ok(SortColumn {
                values: Arc::clone(merged.column(idx)),
                options: None,
            })
        })
        .collect::<Result<_>>()?;
    let indices =
        lexsort_to_indices(&keys, None).map_err(|e| ConvError::internal(format!("sort: {e}")))?;
    let sorted = take_record_batch(&merged, &indices)
        .map_err(|e| ConvError::internal(format!("take: {e}")))?;
    Ok(vec![sorted])
}

/// Pages of one piece of a split column, captured as the column writer produces them.
pub type PageCapture = Arc<Mutex<Vec<Bytes>>>;

/// Page store that keeps a reference to every page it is given, so the pieces of a split
/// column can be joined into one column chunk (the writer's own buffers are private).
struct CaptureStore {
    pages: PageCapture,
}

impl PageStore for CaptureStore {
    fn put(&mut self, value: Bytes) -> parquet::errors::Result<PageKey> {
        let mut pages = self.pages.lock().unwrap_or_else(|p| p.into_inner());
        pages.push(value);
        Ok(PageKey::new(pages.len() as u64 - 1))
    }

    fn take(&mut self, key: PageKey) -> parquet::errors::Result<Bytes> {
        let pages = self.pages.lock().unwrap_or_else(|p| p.into_inner());
        Ok(pages[key.get() as usize].clone())
    }

    fn memory_size(&self) -> usize {
        let pages = self.pages.lock().unwrap_or_else(|p| p.into_inner());
        pages.iter().map(Bytes::len).sum()
    }
}

/// Captures the pages of column `col`; other columns (whose writers are not used) get the
/// default in-memory store.
#[derive(Debug)]
struct CaptureFactory {
    col: usize,
    pages: PageCapture,
}

impl PageStoreFactory for CaptureFactory {
    fn create(&self, args: &PageStoreArgs<'_>) -> parquet::errors::Result<Box<dyn PageStore>> {
        if args.column_index() == self.col {
            Ok(Box::new(CaptureStore {
                pages: Arc::clone(&self.pages),
            }))
        } else {
            Ok(Box::new(InMemoryPageStore::default()))
        }
    }
}

/// A writer for one piece (a contiguous range of rows) of column `col` of row group
/// `row_group`, whose pages are captured for [`merge_pieces`].
pub fn piece_writer(
    file_writer: &FileWriter,
    schema: &SchemaRef,
    row_group: usize,
    col: usize,
) -> Result<(ArrowColumnWriter, PageCapture)> {
    let pages: PageCapture = Arc::default();
    let factory = ArrowRowGroupWriterFactory::try_new(file_writer, Arc::clone(schema))
        .map_err(|e| ConvError::parquet(format!("create column writers: {e}")))?
        .with_page_store_factory(Arc::new(CaptureFactory {
            col,
            pages: Arc::clone(&pages),
        }));
    let mut writers = factory
        .create_column_writers(row_group)
        .map_err(|e| ConvError::parquet(format!("create column writers: {e}")))?;
    Ok((writers.swap_remove(col), pages))
}

/// Whether the pieces of column `col` can be encoded separately and joined: its pages must not
/// share anything (no dictionary) and the chunk must carry nothing that would need merging
/// (statistics, page index, bloom filter).
pub fn splittable(props: &WriterProperties, schema: &SchemaRef, col: usize) -> bool {
    let path = ColumnPath::from(vec![schema.field(col).name().clone()]);
    !props.dictionary_enabled(&path)
        && props.statistics_enabled(&path) == EnabledStatistics::None
        && props.bloom_filter_properties(&path).is_none()
        && props.offset_index_disabled()
}

/// One unit of encoding work: a whole column of a row group, or one piece of it.
pub struct ColumnTask {
    pub row_group: usize,
    pub col: usize,
    pub piece: usize,
    pub writer: ArrowColumnWriter,
    pub arrays: Vec<ArrayRef>,
    /// Set for a piece of a split column.
    pub capture: Option<PageCapture>,
    /// In-memory size of `arrays` (tasks are queued largest first).
    pub bytes: usize,
}

/// An encoded piece of a split column: its chunk metadata and its pages.
pub type Piece = (ColumnCloseResult, Vec<Bytes>);

/// Result of a [`ColumnTask`].
pub enum Encoded {
    Whole(ArrowColumnChunk),
    Piece(Piece),
}

/// Encodes and ZSTD-compresses one column (or piece of column).
pub fn encode_task(
    task: ColumnTask,
    schema: &SchemaRef,
    should_stop: &dyn Fn() -> bool,
    cpu_ns: &AtomicU64,
) -> Result<Encoded> {
    if should_stop() {
        return Err(ConvError::cancelled("conversion cancelled"));
    }
    let t = Instant::now();
    let ColumnTask {
        col,
        mut writer,
        arrays,
        capture,
        ..
    } = task;
    let field = schema.field(col);
    let err = |e| ConvError::parquet(format!("column '{}': {e}", field.name()));
    for array in &arrays {
        for leaf in compute_leaves(field, array).map_err(err)? {
            writer.write(&leaf).map_err(err)?;
        }
    }
    drop(arrays);
    let chunk = writer.close().map_err(err)?;
    let out = match capture {
        None => Encoded::Whole(chunk),
        Some(pages) => {
            let close = chunk.close().clone();
            drop(chunk);
            let pages = std::mem::take(&mut *pages.lock().unwrap_or_else(|p| p.into_inner()));
            Encoded::Piece((close, pages))
        }
    };
    cpu_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    Ok(out)
}

/// A column chunk ready to be appended to its row group.
pub enum ReadyColumn {
    Whole(ArrowColumnChunk),
    Merged(Bytes, ColumnCloseResult),
}

/// Joins the separately encoded pieces of a column (in row order) into one column chunk:
/// the pages are concatenated and the chunk metadata summed.
pub fn merge_pieces(pieces: Vec<Piece>) -> Result<ReadyColumn> {
    let bad = |what: &str| ConvError::internal(format!("cannot join column pieces: {what}"));
    let first = &pieces.first().ok_or_else(|| bad("no pieces"))?.0.metadata;
    let (mut compressed, mut uncompressed, mut values) = (0i64, 0i64, 0i64);
    let (mut bytes_written, mut rows_written) = (0u64, 0u64);
    let mut mask = 0i32;
    let mut unencoded: Option<i64> = None;
    let mut def_hist: Option<LevelHistogram> = None;
    let mut rep_hist: Option<LevelHistogram> = None;
    let mut enc_stats: BTreeMap<String, PageEncodingStats> = BTreeMap::new();
    let mut have_stats = true;
    let mut len = 0usize;
    for (close, pages) in &pieces {
        let m = &close.metadata;
        if m.dictionary_page_offset().is_some()
            || m.statistics().is_some()
            || close.offset_index.is_some()
            || close.column_index.is_some()
            || close.bloom_filter.is_some()
        {
            return Err(bad("a piece has a dictionary, statistics or an index"));
        }
        if m.data_page_offset() != 0 {
            return Err(bad("unexpected page offset"));
        }
        compressed += m.compressed_size();
        uncompressed += m.uncompressed_size();
        values += m.num_values();
        bytes_written += close.bytes_written;
        rows_written += close.rows_written;
        mask |= m.encodings_mask().as_i32();
        if let Some(u) = m.unencoded_byte_array_data_bytes() {
            unencoded = Some(unencoded.unwrap_or(0) + u);
        }
        for (acc, h) in [
            (&mut def_hist, m.definition_level_histogram()),
            (&mut rep_hist, m.repetition_level_histogram()),
        ] {
            if let Some(h) = h {
                match acc {
                    Some(a) => a.add(h),
                    None => *acc = Some(h.clone()),
                }
            }
        }
        match m.page_encoding_stats() {
            Some(stats) => {
                for st in stats {
                    enc_stats
                        .entry(format!("{:?}/{:?}", st.page_type, st.encoding))
                        .and_modify(|e| e.count += st.count)
                        .or_insert_with(|| st.clone());
                }
            }
            None => have_stats = false,
        }
        len += pages.iter().map(Bytes::len).sum::<usize>();
    }
    if len as i64 != compressed {
        return Err(bad("captured pages do not match the chunk size"));
    }
    let mut data = Vec::with_capacity(len);
    for (_, pages) in &pieces {
        for p in pages {
            data.extend_from_slice(p);
        }
    }
    let mut builder = ColumnChunkMetaData::builder(first.column_descr_ptr())
        .set_compression_codec(first.compression_codec())
        .set_encodings_mask(EncodingMask::try_new(mask).map_err(|e| bad(&e.to_string()))?)
        .set_total_compressed_size(compressed)
        .set_total_uncompressed_size(uncompressed)
        .set_num_values(values)
        .set_data_page_offset(0)
        .set_unencoded_byte_array_data_bytes(unencoded)
        .set_definition_level_histogram(def_hist)
        .set_repetition_level_histogram(rep_hist);
    if have_stats {
        builder = builder.set_page_encoding_stats(enc_stats.into_values().collect());
    }
    let metadata = builder.build().map_err(|e| bad(&e.to_string()))?;
    let close = ColumnCloseResult {
        bytes_written,
        rows_written,
        metadata,
        bloom_filter: None,
        column_index: None,
        offset_index: None,
    };
    Ok(ReadyColumn::Merged(Bytes::from(data), close))
}

/// Appends finished column chunks to the file as the next row group.
pub fn append_row_group(file_writer: &mut FileWriter, columns: Vec<ReadyColumn>) -> Result<()> {
    let mut rg = file_writer
        .next_row_group()
        .map_err(|e| ConvError::parquet(format!("next row group: {e}")))?;
    for column in columns {
        match column {
            ReadyColumn::Whole(chunk) => chunk.append_to_row_group(&mut rg),
            ReadyColumn::Merged(data, close) => rg.append_column(&data, close),
        }
        .map_err(|e| ConvError::parquet(format!("append column chunk: {e}")))?;
    }
    rg.close()
        .map_err(|e| ConvError::parquet(format!("close row group: {e}")))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorKind;
    use arrow_array::cast::AsArray;
    use arrow_array::types::{Int32Type, Int64Type};
    use arrow_array::{
        Array, BooleanArray, Float32Array, Float64Array, Int32Array, Int64Array, LargeStringArray,
        StringArray,
    };
    use arrow_schema::{Field, Schema, TimeUnit};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    fn opts() -> WriteOptions {
        WriteOptions {
            zstd_level: 3,
            writer_version: "v2".into(),
            statistics: "none".into(),
            write_page_index: false,
            data_page_bytes: 1 << 20,
            data_page_rows: None,
            dict_page_bytes: 1 << 20,
            categorical_cols: vec![],
            dictionary_cols: None,
            dictionary_auto: false,
            byte_stream_split_cols: None,
            byte_stream_split_auto: false,
            delta_encoding: false,
            store_arrow_schema: false,
            sort_by: vec![],
        }
    }

    fn names(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    fn schema(fields: &[(&str, DataType)]) -> SchemaRef {
        let fields: Vec<Field> = fields
            .iter()
            .map(|(n, t)| Field::new(*n, t.clone(), true))
            .collect();
        Arc::new(Schema::new(fields))
    }

    fn path(col: &str) -> ColumnPath {
        ColumnPath::from(vec![col.to_string()])
    }

    fn temp_file(name: &str) -> (std::path::PathBuf, File) {
        let dir = std::env::temp_dir().join(format!("xz2pq-write-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(name);
        let f = File::create(&p).unwrap();
        (p, f)
    }

    fn read_back(p: &std::path::Path) -> Vec<RecordBatch> {
        ParquetRecordBatchReaderBuilder::try_new(File::open(p).unwrap())
            .unwrap()
            .build()
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap()
    }

    #[test]
    fn statistics_levels() {
        assert_eq!(parse_stats("none").unwrap(), EnabledStatistics::None);
        assert_eq!(parse_stats(" Chunk ").unwrap(), EnabledStatistics::Chunk);
        assert_eq!(parse_stats("PAGE").unwrap(), EnabledStatistics::Page);
        let e = parse_stats("full").unwrap_err();
        assert_eq!(e.kind, ErrorKind::Config);
        assert!(e.msg.contains("got 'full'"), "{}", e.msg);
    }

    #[test]
    fn writer_version_aliases() {
        for v in ["v1", "1", "1.0", " V1 "] {
            assert_eq!(parse_version(v).unwrap(), WriterVersion::PARQUET_1_0);
        }
        for v in ["v2", "2", "2.0"] {
            assert_eq!(parse_version(v).unwrap(), WriterVersion::PARQUET_2_0);
        }
        let e = parse_version("v3").unwrap_err();
        assert_eq!(e.kind, ErrorKind::Config);
    }

    #[test]
    fn without_columns_drops_skipped_names() {
        let mut o = opts();
        o.categorical_cols = names(&["a", "gone"]);
        o.dictionary_cols = Some(names(&["gone", "b"]));
        o.byte_stream_split_cols = Some(names(&["c", "gone"]));
        o.sort_by = names(&["gone"]);
        let kept = without_columns(&o, &names(&["gone"]));
        assert_eq!(kept.categorical_cols, names(&["a"]));
        assert_eq!(kept.dictionary_cols, Some(names(&["b"])));
        assert_eq!(kept.byte_stream_split_cols, Some(names(&["c"])));
        assert_eq!(kept.sort_by, names(&["gone"]));
        let same = without_columns(&o, &[]);
        assert_eq!(same.categorical_cols, o.categorical_cols);
    }

    #[test]
    fn invalid_zstd_level_is_rejected() {
        let s = schema(&[("a", DataType::Int32)]);
        let mut o = opts();
        o.zstd_level = 100;
        let e = build_properties(&s, &o).unwrap_err();
        assert_eq!(e.kind, ErrorKind::Config);
        assert!(e.msg.contains("invalid zstd_level 100"), "{}", e.msg);
    }

    #[test]
    fn unknown_option_columns_are_rejected() {
        let s = schema(&[("a", DataType::Int32)]);
        type Set = fn(&mut WriteOptions);
        let cases: [(&str, Set); 4] = [
            ("categorical_cols", |o| o.categorical_cols = names(&["x"])),
            ("dictionary_encoding", |o| {
                o.dictionary_cols = Some(names(&["x"]))
            }),
            ("byte_stream_split", |o| {
                o.byte_stream_split_cols = Some(names(&["x"]))
            }),
            ("sort_by", |o| o.sort_by = names(&["x"])),
        ];
        for (what, set) in cases {
            let mut o = opts();
            set(&mut o);
            let e = build_properties(&s, &o).unwrap_err();
            assert_eq!(e.kind, ErrorKind::Schema);
            assert!(
                e.msg.starts_with(&format!("{what} column 'x'")),
                "{}",
                e.msg
            );
        }
    }

    #[test]
    fn general_writer_settings() {
        let s = schema(&[("a", DataType::Int32)]);
        let mut o = opts();
        o.writer_version = "v1".into();
        o.statistics = "chunk".into();
        o.data_page_bytes = 4096;
        o.data_page_rows = Some(500);
        o.dict_page_bytes = 8192;
        let p = build_properties(&s, &o).unwrap();
        assert_eq!(p.writer_version(), WriterVersion::PARQUET_1_0);
        assert_eq!(p.statistics_enabled(&path("a")), EnabledStatistics::Chunk);
        assert_eq!(p.data_page_size_limit(), 4096);
        assert_eq!(p.data_page_row_count_limit(), 500);
        assert_eq!(p.dictionary_page_size_limit(), 8192);
        assert_eq!(p.max_row_group_row_count(), None);
        assert!(p.offset_index_disabled());
        assert!(p.created_by().starts_with("xz_to_parquet "));
        assert!(!p.write_page_header_statistics(&path("a")));

        o.data_page_rows = None;
        let p = build_properties(&s, &o).unwrap();
        assert_eq!(p.data_page_row_count_limit(), usize::MAX);
    }

    #[test]
    fn page_statistics_without_page_index_go_to_page_headers() {
        let s = schema(&[("a", DataType::Int32)]);
        let mut o = opts();
        o.statistics = "page".into();
        let p = build_properties(&s, &o).unwrap();
        assert!(p.write_page_header_statistics(&path("a")));
        o.write_page_index = true;
        let p = build_properties(&s, &o).unwrap();
        assert!(!p.write_page_header_statistics(&path("a")));
        assert!(!p.offset_index_disabled());
    }

    fn all_types() -> SchemaRef {
        let dict = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
        schema(&[
            ("f", DataType::Float64),
            ("g", DataType::Float32),
            ("i", DataType::Int32),
            ("u", DataType::UInt64),
            ("d", DataType::Date32),
            ("t", DataType::Timestamp(TimeUnit::Microsecond, None)),
            ("s", DataType::Utf8),
            ("l", DataType::LargeUtf8),
            ("b", DataType::Boolean),
            ("m", DataType::Decimal128(10, 2)),
            ("c", dict),
            ("cat", DataType::Utf8),
        ])
    }

    #[test]
    fn encodings_follow_column_types_and_lists() {
        let s = all_types();
        let mut o = opts();
        o.delta_encoding = true;
        o.categorical_cols = names(&["cat"]);
        o.dictionary_cols = Some(names(&["i", "s"]));
        o.byte_stream_split_cols = Some(names(&["g"]));
        let p = build_properties(&s, &o).unwrap();
        let expected = [
            ("f", None, false),
            ("g", Some(Encoding::BYTE_STREAM_SPLIT), false),
            ("i", Some(Encoding::DELTA_BINARY_PACKED), true),
            ("u", Some(Encoding::DELTA_BINARY_PACKED), false),
            ("d", Some(Encoding::DELTA_BINARY_PACKED), false),
            ("t", Some(Encoding::DELTA_BINARY_PACKED), false),
            ("s", Some(Encoding::DELTA_BYTE_ARRAY), true),
            ("l", Some(Encoding::DELTA_BYTE_ARRAY), false),
            ("b", None, false),
            ("m", None, false),
            ("c", None, true),
            ("cat", None, true),
        ];
        for (col, enc, dict) in expected {
            assert_eq!(p.encoding(&path(col)), enc, "{col}");
            assert_eq!(p.dictionary_enabled(&path(col)), dict, "{col}");
        }
    }

    #[test]
    fn default_encodings_without_delta() {
        let s = all_types();
        let p = build_properties(&s, &opts()).unwrap();
        for col in ["f", "g"] {
            assert_eq!(p.encoding(&path(col)), Some(Encoding::BYTE_STREAM_SPLIT));
        }
        for col in ["i", "u", "d", "t", "s", "l", "b", "m", "c", "cat"] {
            assert_eq!(p.encoding(&path(col)), None, "{col}");
        }
        for f in s.fields() {
            assert!(p.dictionary_enabled(&path(f.name())), "{}", f.name());
        }
    }

    #[test]
    fn dictionary_choice_by_cardinality() {
        let dict = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
        let s = schema(&[
            ("few", DataType::Utf8),
            ("unique", DataType::Utf8),
            ("large_few", DataType::LargeUtf8),
            ("int_few", DataType::Int64),
            ("int_unique", DataType::Int64),
            ("flag", DataType::Boolean),
            ("empty", DataType::Float64),
            ("cat", dict.clone()),
        ]);
        let n = 1000;
        let few: Vec<String> = (0..n).map(|i| format!("v{}", i % 7)).collect();
        let unique: Vec<String> = (0..n).map(|i| format!("u{i}")).collect();
        let cat = arrow_cast::cast(&StringArray::from(few.clone()), &dict).unwrap();
        let cols: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from(few.clone())),
            Arc::new(StringArray::from(unique)),
            Arc::new(LargeStringArray::from(few)),
            Arc::new(Int64Array::from_iter_values((0..n).map(|i| i % 3))),
            Arc::new(Int64Array::from_iter_values(0..n)),
            Arc::new(BooleanArray::from_iter((0..n).map(|i| Some(i % 2 == 0)))),
            Arc::new(Float64Array::from(vec![None; n as usize])),
            cat,
        ];
        let batch = RecordBatch::try_new(Arc::clone(&s), cols).unwrap();
        let mut chosen = choose_dictionary_columns(&s, std::slice::from_ref(&batch), 1 << 20);
        chosen.sort();
        assert_eq!(
            chosen,
            names(&["cat", "empty", "few", "int_few", "large_few"])
        );
        // A dictionary estimated larger than one dictionary page is not chosen.
        let mut chosen = choose_dictionary_columns(&s, &[batch], 10);
        chosen.sort();
        assert_eq!(chosen, names(&["cat", "empty"]));
    }

    /// Floats in [1, 2) with random mantissas.
    fn noisy(n: usize) -> Vec<f64> {
        let mut x: u64 = 0x2545_f491_4f6c_dd1d;
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                f64::from_bits(0x3ff0_0000_0000_0000 | (x >> 12))
            })
            .collect()
    }

    #[test]
    fn byte_stream_split_choice_by_trial() {
        let s = schema(&[
            ("noisy", DataType::Float64),
            ("noisy32", DataType::Float32),
            ("repeats", DataType::Float64),
            ("small", DataType::Float64),
            ("text", DataType::Utf8),
        ]);
        let n = 40_000;
        let values = noisy(n);
        let cols: Vec<ArrayRef> = vec![
            Arc::new(Float64Array::from(values.clone())),
            Arc::new(Float32Array::from_iter_values(
                values.iter().map(|&v| v as f32),
            )),
            // 16 distinct values in random order: plain values compress better.
            Arc::new(Float64Array::from_iter_values(
                (0..n).map(|i| values[(values[i].to_bits() % 16) as usize]),
            )),
            // Too few non-null values to judge: kept.
            Arc::new(Float64Array::from_iter(
                (0..n).map(|i| (i < 10).then_some(values[i])),
            )),
            Arc::new(StringArray::from_iter_values((0..n).map(|i| i.to_string()))),
        ];
        let batch = RecordBatch::try_new(Arc::clone(&s), cols).unwrap();
        let candidates = names(&["noisy", "noisy32", "repeats", "small", "text", "missing"]);
        let chosen = choose_byte_stream_split_columns(&s, &[batch], &candidates);
        assert_eq!(chosen, names(&["noisy", "noisy32", "small"]));
    }

    fn sort_input() -> (SchemaRef, Vec<RecordBatch>) {
        let s = schema(&[("k", DataType::Int32), ("v", DataType::Utf8)]);
        let b1 = RecordBatch::try_new(
            Arc::clone(&s),
            vec![
                Arc::new(Int32Array::from(vec![Some(2), None, Some(1)])),
                Arc::new(StringArray::from(vec!["b", "n", "z"])),
            ],
        )
        .unwrap();
        let b2 = RecordBatch::try_new(
            Arc::clone(&s),
            vec![
                Arc::new(Int32Array::from(vec![Some(1), Some(2)])),
                Arc::new(StringArray::from(vec!["a", "a"])),
            ],
        )
        .unwrap();
        (s, vec![b1, b2])
    }

    #[test]
    fn sort_row_group_by_several_keys() {
        let (s, batches) = sort_input();
        let sorted = sort_row_group(&s, batches, &names(&["k", "v"])).unwrap();
        assert_eq!(sorted.len(), 1);
        let k: Vec<Option<i32>> = sorted[0]
            .column(0)
            .as_primitive::<Int32Type>()
            .iter()
            .collect();
        let v: Vec<&str> = sorted[0]
            .column(1)
            .as_string::<i32>()
            .iter()
            .flatten()
            .collect();
        assert_eq!(k, vec![None, Some(1), Some(1), Some(2), Some(2)]);
        assert_eq!(v, vec!["n", "a", "z", "a", "b"]);
    }

    #[test]
    fn sort_row_group_without_keys_or_rows() {
        let (s, batches) = sort_input();
        assert_eq!(sort_row_group(&s, batches, &[]).unwrap().len(), 2);
        assert!(sort_row_group(&s, vec![], &names(&["k"]))
            .unwrap()
            .is_empty());
        let (s, batches) = sort_input();
        let e = sort_row_group(&s, batches, &names(&["nope"])).unwrap_err();
        assert_eq!(e.kind, ErrorKind::Schema);
        assert!(e.msg.contains("nope"), "{}", e.msg);
    }

    fn split_props(s: &SchemaRef, statistics: &str, data_page_rows: usize) -> WriterProperties {
        let mut o = opts();
        o.dictionary_cols = Some(vec![]);
        o.statistics = statistics.into();
        o.data_page_rows = Some(data_page_rows);
        build_properties(s, &o).unwrap()
    }

    #[test]
    fn splittable_needs_plain_pages_without_statistics() {
        let s = schema(&[("x", DataType::Int64), ("y", DataType::Int64)]);
        assert!(splittable(&split_props(&s, "none", 100), &s, 0));
        assert!(!splittable(&split_props(&s, "chunk", 100), &s, 0));
        assert!(!splittable(&build_properties(&s, &opts()).unwrap(), &s, 1));
        let mut o = opts();
        o.dictionary_cols = Some(vec![]);
        o.write_page_index = true;
        assert!(!splittable(&build_properties(&s, &o).unwrap(), &s, 0));
    }

    fn x_values(n: i64) -> Int64Array {
        Int64Array::from_iter((0..n).map(|i| (i % 5 != 0).then_some(i)))
    }

    fn encode_piece(fw: &FileWriter, s: &SchemaRef, array: ArrayRef) -> Piece {
        let (writer, capture) = piece_writer(fw, s, 0, 0).unwrap();
        let task = ColumnTask {
            row_group: 0,
            col: 0,
            piece: 0,
            writer,
            arrays: vec![array],
            capture: Some(capture),
            bytes: 0,
        };
        let e = encode_task(task, s, &|| false, &AtomicU64::new(0)).unwrap();
        let Encoded::Piece(piece) = e else { panic!() };
        piece
    }

    #[test]
    fn split_column_round_trip() {
        use {Encoded::Whole, ReadyColumn::Merged};
        let s = schema(&[("x", DataType::Int64), ("s", DataType::Utf8)]);
        let props = split_props(&s, "none", 100);
        let (p, file) = temp_file("split.parquet");
        let (mut fw, factory) = create_writer(file, &s, props, true).unwrap();
        let n = 1000;
        let x: ArrayRef = Arc::new(x_values(n));
        let pieces = vec![
            encode_piece(&fw, &s, x.slice(0, 400)),
            encode_piece(&fw, &s, x.slice(400, 600)),
        ];
        assert!(pieces.iter().all(|(_, pages)| pages.len() > 1));
        let merged = merge_pieces(pieces).unwrap();
        let Merged(_, close) = &merged else { panic!() };
        assert_eq!(close.rows_written, n as u64);
        assert_eq!(close.metadata.num_values(), n);
        assert!(close.metadata.page_encoding_stats().is_some());

        let strings: ArrayRef = Arc::new(StringArray::from_iter_values(
            (0..n).map(|i| format!("s{i}")),
        ));
        let task = ColumnTask {
            row_group: 0,
            col: 1,
            piece: 0,
            writer: factory.create_column_writers(0).unwrap().swap_remove(1),
            arrays: vec![strings.slice(0, 500), strings.slice(500, 500)],
            capture: None,
            bytes: 0,
        };
        let cpu = AtomicU64::new(0);
        let encoded = encode_task(task, &s, &|| false, &cpu).unwrap();
        let Whole(chunk) = encoded else { panic!() };
        assert!(cpu.load(Ordering::Relaxed) > 0);
        append_row_group(&mut fw, vec![merged, ReadyColumn::Whole(chunk)]).unwrap();
        fw.close().unwrap();

        let batches = read_back(&p);
        let out = concat_batches(&batches[0].schema(), &batches).unwrap();
        assert_eq!(out.column(0).as_primitive::<Int64Type>(), &x_values(n));
        assert_eq!(out.column(1).as_ref(), strings.as_ref());
    }

    #[test]
    fn captured_piece_can_also_be_appended_directly() {
        let s = schema(&[("x", DataType::Int64)]);
        let props = split_props(&s, "none", 50);
        let (p, file) = temp_file("direct.parquet");
        let (mut fw, _) = create_writer(file, &s, props, false).unwrap();
        let (mut writer, capture) = piece_writer(&fw, &s, 0, 0).unwrap();
        let x: ArrayRef = Arc::new(x_values(5000));
        for leaf in compute_leaves(s.field(0), &x).unwrap() {
            writer.write(&leaf).unwrap();
        }
        let captured: usize = capture.lock().unwrap().iter().map(Bytes::len).sum();
        assert!(captured > 0);
        assert!(writer.memory_size() >= captured);
        let chunk = writer.close().unwrap();
        let mut rg = fw.next_row_group().unwrap();
        chunk.append_to_row_group(&mut rg).unwrap();
        rg.close().unwrap();
        fw.close().unwrap();
        let batches = read_back(&p);
        let out = concat_batches(&batches[0].schema(), &batches).unwrap();
        assert_eq!(out.column(0).as_primitive::<Int64Type>(), &x_values(5000));
    }

    #[test]
    fn merge_rejects_pieces_with_statistics() {
        let s = schema(&[("x", DataType::Int64)]);
        let (_, file) = temp_file("stats.parquet");
        let (fw, _) = create_writer(file, &s, split_props(&s, "chunk", 100), false).unwrap();
        let x: ArrayRef = Arc::new(x_values(200));
        let pieces = vec![
            encode_piece(&fw, &s, x.slice(0, 100)),
            encode_piece(&fw, &s, x.slice(100, 100)),
        ];
        let e = merge_pieces(pieces).err().expect("pieces with statistics");
        assert_eq!(e.kind, ErrorKind::Internal);
        assert!(e.msg.contains("statistics"), "{}", e.msg);
        let e = merge_pieces(vec![]).err().expect("no pieces");
        assert!(e.msg.contains("no pieces"), "{}", e.msg);
    }

    #[test]
    fn cancelled_task_is_not_encoded() {
        let s = schema(&[("x", DataType::Float64)]);
        let (_, file) = temp_file("cancel.parquet");
        let props = build_properties(&s, &opts()).unwrap();
        let (_fw, factory) = create_writer(file, &s, props, false).unwrap();
        let task = ColumnTask {
            row_group: 0,
            col: 0,
            piece: 0,
            writer: factory.create_column_writers(0).unwrap().swap_remove(0),
            arrays: vec![Arc::new(Float64Array::from(vec![1.0]))],
            capture: None,
            bytes: 8,
        };
        let cpu = AtomicU64::new(0);
        let e = encode_task(task, &s, &|| true, &cpu)
            .err()
            .expect("cancelled");
        assert!(e.is_cancelled());
        assert_eq!(cpu.load(Ordering::Relaxed), 0);
    }
}
