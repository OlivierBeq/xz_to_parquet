//! Parsing of newline-aligned CSV chunks into Arrow record batches.
//!
//! Each parser thread reuses one `arrow_csv` [`Decoder`] across chunks to avoid reallocating
//! its buffers. A chunk that fails to parse is split in halves on record boundaries until the
//! bad records are found, to report their line numbers or skip them (`on_bad_rows`).
//!
//! With `truncate_zero_decimals`, integer columns also accept values like `159.0`. A chunk is
//! first parsed normally and, only if that fails, again with integer columns read as text.

use std::sync::{Arc, OnceLock};

use arrow_array::cast::AsArray;
use arrow_array::types::{
    Int16Type, Int32Type, Int64Type, Int8Type, UInt16Type, UInt32Type, UInt64Type, UInt8Type,
};
use arrow_array::{ArrayRef, ArrowPrimitiveType, PrimitiveArray, RecordBatch, StringArray};
use arrow_cast::parse::Parser;
use arrow_csv::reader::Decoder;
use arrow_csv::ReaderBuilder;
use arrow_schema::{ArrowError, DataType, Field, Schema, SchemaRef};
use encoding_rs::Encoding;
use regex::Regex;

use crate::error::{ConvError, Result};
use crate::schema::ReadPlan;
use crate::splitter::{count_lines, line_ends, Dialect, LineEnd};

/// A newline-aligned piece of decompressed CSV data.
#[derive(Debug)]
pub struct CsvChunk {
    pub id: usize,
    /// 1-based line number (in the decompressed file) of the chunk's first byte.
    pub start_line: u64,
    pub bytes: Vec<u8>,
}

/// The result of parsing one chunk.
#[derive(Debug)]
pub struct ParsedChunk {
    pub id: usize,
    pub batches: Vec<RecordBatch>,
    pub bad_lines: Vec<u64>,
    pub bad_samples: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct ParseOptions {
    pub dialect: Dialect,
    pub batch_rows: usize,
    pub null_regex: Option<Regex>,
    pub truncated_rows: bool,
    /// Source text encoding (None: UTF-8, no transcoding).
    pub encoding: Option<&'static Encoding>,
    pub skip_bad_rows: bool,
    /// Integer columns accept values whose decimals are all zeros (`159.0`, `-3.00`) and
    /// truncate them; any other decimals are still a parse error.
    pub truncate_zero_decimals: bool,
}

/// Resolves an encoding label ("utf-8", "latin-1", "cp1252", "utf-16le", ...).
pub fn resolve_encoding(label: Option<&str>) -> Result<Option<&'static Encoding>> {
    let Some(label) = label else { return Ok(None) };
    let norm = label.trim().to_ascii_lowercase().replace('_', "-");
    let lookup = match norm.as_str() {
        "latin1" | "latin-1" => "iso-8859-1",
        other => other,
    };
    let enc = Encoding::for_label(lookup.as_bytes())
        .ok_or_else(|| ConvError::config(format!("unknown encoding '{label}'")))?;
    if enc == encoding_rs::UTF_16LE || enc == encoding_rs::UTF_16BE {
        return Err(ConvError::config(
            "UTF-16 input is not supported (newline/quote bytes are not ASCII-aligned)",
        ));
    }
    Ok(if enc == encoding_rs::UTF_8 {
        None
    } else {
        Some(enc)
    })
}

/// Converts `bytes` to UTF-8 if a non-UTF-8 source encoding is configured.
pub fn transcode(bytes: Vec<u8>, enc: Option<&'static Encoding>) -> Vec<u8> {
    match enc {
        None => bytes,
        Some(enc) => match enc.decode_without_bom_handling(&bytes).0 {
            std::borrow::Cow::Borrowed(_) => bytes, // pure ASCII: already valid UTF-8
            std::borrow::Cow::Owned(s) => s.into_bytes(),
        },
    }
}

fn build_decoder(
    csv_schema: &SchemaRef,
    projection: Option<&Vec<usize>>,
    o: &ParseOptions,
) -> Decoder {
    let mut b = ReaderBuilder::new(Arc::clone(csv_schema))
        .with_header(false)
        .with_delimiter(o.dialect.delimiter)
        .with_quote(o.dialect.quote)
        .with_batch_size(o.batch_rows)
        .with_truncated_rows(o.truncated_rows);
    if let Some(e) = o.dialect.escape {
        b = b.with_escape(e);
    }
    if let Some(c) = o.dialect.comment {
        b = b.with_comment(c);
    }
    if let Some(re) = &o.null_regex {
        b = b.with_null_regex(re.clone());
    }
    if let Some(p) = projection {
        b = b.with_projection(p.clone());
    }
    b.build_decoder()
}

fn is_int(t: &DataType) -> bool {
    matches!(
        t,
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
    )
}

/// Integer part of `s` if its decimals are all zeros (`"159.0"` → `"159"`); `s` itself if it
/// has no decimal point; None if it has other decimals.
fn strip_zero_decimals(s: &str) -> Option<&str> {
    match s.split_once('.') {
        None => Some(s),
        Some((int, frac)) => {
            let digits = int.strip_prefix(['-', '+']).unwrap_or(int);
            (!digits.is_empty() && !frac.is_empty() && frac.bytes().all(|b| b == b'0'))
                .then_some(int)
        }
    }
}

fn parse_ints<T: ArrowPrimitiveType + Parser>(
    text: &StringArray,
    column: &str,
) -> std::result::Result<ArrayRef, ArrowError> {
    text.iter()
        .map(|v| {
            let Some(s) = v else { return Ok(None) };
            let int = strip_zero_decimals(s).ok_or_else(|| {
                ArrowError::ParseError(format!(
                    "value '{s}' of integer column '{column}' ({}) has non-zero decimals",
                    T::DATA_TYPE
                ))
            })?;
            T::parse(int).map(Some).ok_or_else(|| {
                ArrowError::ParseError(format!(
                    "Error while parsing value '{s}' as type '{}' for column '{column}'",
                    T::DATA_TYPE
                ))
            })
        })
        .collect::<std::result::Result<PrimitiveArray<T>, ArrowError>>()
        .map(|a| Arc::new(a) as ArrayRef)
}

/// Second decoder of a parser thread for `truncate_zero_decimals`: integer columns are read as
/// text and converted by [`parse_ints`].
struct ZeroDecimalDecoder {
    csv_schema: SchemaRef,
    /// Schema of the batches the regular decoder produces (projected file schema).
    out_schema: SchemaRef,
    decoder: Decoder,
}

impl ZeroDecimalDecoder {
    /// None if no parsed column is an integer column.
    fn new(plan: &ReadPlan, o: &ParseOptions) -> Option<Self> {
        let out_schema = Arc::new(match &plan.projection {
            Some(p) => plan.csv_schema.project(p).expect("valid projection"),
            None => plan.csv_schema.as_ref().clone(),
        });
        if !out_schema.fields().iter().any(|f| is_int(f.data_type())) {
            return None;
        }
        let csv_schema = Arc::new(Schema::new(
            plan.csv_schema
                .fields()
                .iter()
                .map(|f| match is_int(f.data_type()) {
                    true => Field::new(f.name(), DataType::Utf8, f.is_nullable()),
                    false => f.as_ref().clone(),
                })
                .collect::<Vec<_>>(),
        ));
        let decoder = build_decoder(&csv_schema, plan.projection.as_ref(), o);
        Some(Self {
            csv_schema,
            out_schema,
            decoder,
        })
    }

    fn reset(&mut self, plan: &ReadPlan, o: &ParseOptions) {
        self.decoder = build_decoder(&self.csv_schema, plan.projection.as_ref(), o);
    }

    fn decode(&mut self, buf: &[u8]) -> std::result::Result<Vec<RecordBatch>, ArrowError> {
        decode_all(&mut self.decoder, buf)?
            .into_iter()
            .map(|b| {
                let cols = b
                    .columns()
                    .iter()
                    .zip(self.out_schema.fields())
                    .map(|(c, f)| {
                        let name = f.name();
                        match f.data_type() {
                            DataType::Int8 => parse_ints::<Int8Type>(c.as_string(), name),
                            DataType::Int16 => parse_ints::<Int16Type>(c.as_string(), name),
                            DataType::Int32 => parse_ints::<Int32Type>(c.as_string(), name),
                            DataType::Int64 => parse_ints::<Int64Type>(c.as_string(), name),
                            DataType::UInt8 => parse_ints::<UInt8Type>(c.as_string(), name),
                            DataType::UInt16 => parse_ints::<UInt16Type>(c.as_string(), name),
                            DataType::UInt32 => parse_ints::<UInt32Type>(c.as_string(), name),
                            DataType::UInt64 => parse_ints::<UInt64Type>(c.as_string(), name),
                            _ => Ok(Arc::clone(c)),
                        }
                    })
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                RecordBatch::try_new(Arc::clone(&self.out_schema), cols)
            })
            .collect()
    }
}

/// After a chunk needs the zero-decimal decoder, later chunks try it first (pandas writes `.0`
/// in integer columns with missing values); every this many chunks, the regular one goes first.
const STRICT_PROBE: usize = 16;

/// Decodes a buffer that holds only complete, `\n`-terminated records.
fn decode_all(dec: &mut Decoder, buf: &[u8]) -> std::result::Result<Vec<RecordBatch>, ArrowError> {
    let mut out = Vec::new();
    let mut off = 0;
    while off < buf.len() {
        let n = dec.decode(&buf[off..])?;
        off += n;
        if dec.capacity() == 0 {
            if let Some(b) = dec.flush()? {
                out.push(b);
            }
        } else if n == 0 {
            break;
        }
    }
    if let Some(b) = dec.flush()? {
        out.push(b);
    }
    Ok(out)
}

/// Removes arrow-csv's chunk-relative "line N" references, which are meaningless to users.
fn clean_arrow_message(e: &ArrowError) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"\s*(?:at|for) line \d+").expect("valid regex"));
    re.replace_all(&e.to_string(), "").into_owned()
}

fn snippet(bytes: &[u8]) -> String {
    const MAX: usize = 200;
    let body = bytes.strip_suffix(b"\n").unwrap_or(bytes);
    let body = body.strip_suffix(b"\r").unwrap_or(body);
    let mut s = String::from_utf8_lossy(&body[..body.len().min(MAX)]).into_owned();
    if body.len() > MAX {
        s.push('…');
    }
    s
}

pub struct ChunkParser {
    plan: Arc<ReadPlan>,
    opts: Arc<ParseOptions>,
    decoder: Decoder,
    zero_decimals: Option<ZeroDecimalDecoder>,
    /// The last chunk needed `zero_decimals` (try it first).
    prefer_zero_decimals: bool,
    chunks: usize,
}

impl ChunkParser {
    pub fn new(plan: Arc<ReadPlan>, opts: Arc<ParseOptions>) -> Self {
        let decoder = build_decoder(&plan.csv_schema, plan.projection.as_ref(), &opts);
        let zero_decimals = match opts.truncate_zero_decimals {
            true => ZeroDecimalDecoder::new(&plan, &opts),
            false => None,
        };
        Self {
            plan,
            opts,
            decoder,
            zero_decimals,
            prefer_zero_decimals: false,
            chunks: 0,
        }
    }

    fn reset_decoder(&mut self) {
        self.decoder = build_decoder(
            &self.plan.csv_schema,
            self.plan.projection.as_ref(),
            &self.opts,
        );
    }

    /// Decodes `buf` with the regular decoder, then with the zero-decimal one if enabled and
    /// needed; `zero_first` skips the regular attempt. The returned flag tells whether the
    /// zero-decimal decoder produced the result.
    fn decode(
        &mut self,
        buf: &[u8],
        zero_first: bool,
    ) -> (std::result::Result<Vec<RecordBatch>, ArrowError>, bool) {
        if !zero_first || self.zero_decimals.is_none() {
            match decode_all(&mut self.decoder, buf) {
                Ok(b) => return (Ok(b), false),
                Err(e) => {
                    self.reset_decoder();
                    if self.zero_decimals.is_none() {
                        return (Err(e), false);
                    }
                }
            }
        }
        let z = self.zero_decimals.as_mut().expect("checked above");
        let res = z.decode(buf);
        if res.is_err() {
            z.reset(&self.plan, &self.opts);
        }
        (res, true)
    }

    pub fn parse(&mut self, chunk: CsvChunk) -> Result<ParsedChunk> {
        let CsvChunk {
            id,
            start_line,
            bytes,
        } = chunk;
        let mut bytes = transcode(bytes, self.opts.encoding);
        if bytes.last().is_some_and(|&b| b != b'\n') {
            bytes.push(b'\n');
        }

        self.chunks += 1;
        let zero_first = self.prefer_zero_decimals && !self.chunks.is_multiple_of(STRICT_PROBE);
        let (res, used_zero) = self.decode(&bytes, zero_first);
        let (batches, bad_lines, bad_samples) = match res {
            Ok(b) => {
                self.prefer_zero_decimals = used_zero;
                (b, Vec::new(), Vec::new())
            }
            Err(first_err) => self.recover(&bytes, start_line, first_err)?,
        };
        let batches = batches
            .into_iter()
            .map(|b| self.plan.reorder_batch(b))
            .collect::<Result<Vec<_>>>()?;
        Ok(ParsedChunk {
            id,
            batches,
            bad_lines,
            bad_samples,
        })
    }

    /// Bisects a failing chunk on record boundaries.
    #[allow(clippy::type_complexity)]
    fn recover(
        &mut self,
        bytes: &[u8],
        start_line: u64,
        first_err: ArrowError,
    ) -> Result<(Vec<RecordBatch>, Vec<u64>, Vec<String>)> {
        let ends = line_ends(bytes, self.opts.dialect);
        let mut out = Vec::new();
        let mut bad: Vec<(usize, ArrowError)> = Vec::new();
        self.bisect(bytes, &ends, 0, ends.len(), &mut out, &mut bad);

        if bad.is_empty() {
            if self.opts.skip_bad_rows {
                // Every record parses on its own: the failure is not attributable to a row.
                return Ok((out, Vec::new(), Vec::new()));
            }
            return Err(ConvError::parse(format!(
                "CSV parse error in chunk starting at line {start_line}: {}",
                clean_arrow_message(&first_err)
            )));
        }

        // Global line numbers: count physical lines incrementally (bad records are in order).
        let mut line = start_line;
        let mut counted_to = 0usize;
        let mut lines = Vec::with_capacity(bad.len());
        let mut samples = Vec::new();
        for (idx, err) in &bad {
            let le: LineEnd = ends[*idx];
            line += count_lines(&bytes[counted_to..le.start]);
            counted_to = le.start;
            let rec = &bytes[le.start..(le.end + 1).min(bytes.len())];
            if !self.opts.skip_bad_rows {
                return Err(ConvError::parse(format!(
                    "CSV parse error at line {line}: {} | record: {}",
                    clean_arrow_message(err),
                    snippet(rec)
                )));
            }
            lines.push(line);
            if samples.len() < 10 {
                samples.push(format!(
                    "line {line}: {} | record: {}",
                    clean_arrow_message(err),
                    snippet(rec)
                ));
            }
        }
        Ok((out, lines, samples))
    }

    fn bisect(
        &mut self,
        bytes: &[u8],
        ends: &[LineEnd],
        lo: usize,
        hi: usize,
        out: &mut Vec<RecordBatch>,
        bad: &mut Vec<(usize, ArrowError)>,
    ) {
        if lo >= hi || (!self.opts.skip_bad_rows && !bad.is_empty()) {
            return;
        }
        let start = ends[lo].start;
        let end = (ends[hi - 1].end + 1).min(bytes.len());
        match self.decode(&bytes[start..end], false).0 {
            Ok(b) => out.extend(b),
            Err(e) => {
                if hi - lo == 1 {
                    bad.push((lo, e));
                } else {
                    let mid = lo + (hi - lo) / 2;
                    self.bisect(bytes, ends, lo, mid, out, bad);
                    self.bisect(bytes, ends, mid, hi, out, bad);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::types::Float64Type;

    fn parser_with(a_type: &str, skip: bool, zero_decimals: bool) -> ChunkParser {
        let plan = ReadPlan::without_header(&[
            ("a".to_string(), a_type.to_string()),
            ("s".to_string(), "utf8".to_string()),
        ])
        .unwrap();
        let opts = ParseOptions {
            dialect: Dialect::default(),
            batch_rows: 2,
            null_regex: None,
            truncated_rows: false,
            encoding: None,
            skip_bad_rows: skip,
            truncate_zero_decimals: zero_decimals,
        };
        ChunkParser::new(Arc::new(plan), Arc::new(opts))
    }

    fn parser(skip: bool) -> ChunkParser {
        parser_with("float64", skip, false)
    }

    fn chunk(id: usize, bytes: &[u8]) -> CsvChunk {
        CsvChunk {
            id,
            start_line: 1,
            bytes: bytes.to_vec(),
        }
    }

    fn ints(p: &ParsedChunk) -> Vec<Option<i32>> {
        p.batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_primitive::<Int32Type>()
                    .iter()
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    #[test]
    fn strip_zero_decimals_rules() {
        assert_eq!(strip_zero_decimals("159"), Some("159"));
        assert_eq!(strip_zero_decimals("159.0"), Some("159"));
        assert_eq!(strip_zero_decimals("-3.000"), Some("-3"));
        assert_eq!(strip_zero_decimals("159.5"), None);
        assert_eq!(strip_zero_decimals("159.05"), None);
        assert_eq!(strip_zero_decimals("159."), None);
        assert_eq!(strip_zero_decimals(".0"), None);
        assert_eq!(strip_zero_decimals("-.0"), None);
    }

    #[test]
    fn zero_decimals_are_truncated_when_enabled() {
        let data = b"1,a\n159.0,b\n,c\n-3.00,d\n";
        let mut p = parser_with("int32", false, true);
        let c = p.parse(chunk(0, data)).unwrap();
        assert_eq!(ints(&c), vec![Some(1), Some(159), None, Some(-3)]);
        assert_eq!(c.batches[0].schema().field(0).data_type(), &DataType::Int32);
        // The parser then prefers the zero-decimal decoder; clean chunks still parse.
        assert!(p.prefer_zero_decimals);
        let c = p.parse(chunk(1, b"7,e\n")).unwrap();
        assert_eq!(ints(&c), vec![Some(7)]);

        let e = parser_with("int32", false, false)
            .parse(chunk(0, data))
            .unwrap_err();
        assert!(e.msg.contains("at line 2"), "{}", e.msg);
    }

    #[test]
    fn non_zero_decimals_stay_errors() {
        let mut p = parser_with("int32", false, true);
        let e = p.parse(chunk(0, b"1,a\n2.0,b\n159.5,c\n")).unwrap_err();
        assert!(e.msg.contains("at line 3"), "{}", e.msg);
        assert!(e.msg.contains("non-zero decimals"), "{}", e.msg);

        let mut p = parser_with("int32", true, true);
        let c = p.parse(chunk(0, b"1,a\n2.0,b\n159.5,c\n4,d\n")).unwrap();
        assert_eq!(c.bad_lines, vec![3]);
        assert_eq!(ints(&c), vec![Some(1), Some(2), Some(4)]);
        // Out of range after truncation is an error too.
        let e = parser_with("int8", false, true)
            .parse(chunk(0, b"300.0,a\n"))
            .unwrap_err();
        assert!(e.msg.contains("300.0"), "{}", e.msg);
    }

    fn rows(p: &ParsedChunk) -> usize {
        p.batches.iter().map(|b| b.num_rows()).sum()
    }

    #[test]
    fn decoder_is_reusable_across_chunks() {
        let mut p = parser(false);
        let c1 = p
            .parse(CsvChunk {
                id: 0,
                start_line: 1,
                bytes: b"1,x\n2,\"y\nz\"\n3,w\n".to_vec(),
            })
            .unwrap();
        let c2 = p
            .parse(CsvChunk {
                id: 1,
                start_line: 5,
                bytes: b"4,v".to_vec(),
            })
            .unwrap();
        assert_eq!(rows(&c1), 3);
        assert_eq!(rows(&c2), 1);
        let v = c2.batches[0]
            .column(0)
            .as_primitive::<Float64Type>()
            .value(0);
        assert_eq!(v, 4.0);
    }

    #[test]
    fn error_reports_global_line() {
        let mut p = parser(false);
        let e = p
            .parse(CsvChunk {
                id: 3,
                start_line: 100,
                bytes: b"1,x\n2,\"multi\nline\"\nbad,y\n4,z\n".to_vec(),
            })
            .unwrap_err();
        assert!(e.msg.contains("at line 103"), "{}", e.msg);
        assert!(e.msg.contains("record: bad,y"), "{}", e.msg);
    }

    #[test]
    fn skip_bad_rows_keeps_order() {
        let mut p = parser(true);
        let c = p
            .parse(CsvChunk {
                id: 0,
                start_line: 10,
                bytes: b"1,a\nx,b\n3,c\n4,d,extra\n5,e\n".to_vec(),
            })
            .unwrap();
        assert_eq!(c.bad_lines, vec![11, 13]);
        let vals: Vec<f64> = c
            .batches
            .iter()
            .flat_map(|b| b.column(0).as_primitive::<Float64Type>().values().to_vec())
            .collect();
        assert_eq!(vals, vec![1.0, 3.0, 5.0]);
    }

    fn as_i64(p: &ParsedChunk, col: usize) -> Vec<Option<i64>> {
        p.batches
            .iter()
            .flat_map(|b| {
                let c = arrow_cast::cast(b.column(col), &DataType::Int64).unwrap();
                c.as_primitive::<Int64Type>().iter().collect::<Vec<_>>()
            })
            .collect()
    }

    #[test]
    fn zero_decimals_for_every_int_width() {
        let widths = [
            "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
        ];
        for dtype in widths {
            let mut p = parser_with(dtype, false, true);
            let c = p.parse(chunk(0, b"5.0,a\n,b\n12,c\n")).unwrap();
            let expected = crate::schema::parse_dtype(dtype).unwrap();
            assert_eq!(c.batches[0].schema().field(0).data_type(), &expected);
            assert_eq!(as_i64(&c, 0), vec![Some(5), None, Some(12)], "{dtype}");
        }
        let e = parser_with("uint16", false, true)
            .parse(chunk(0, b"1.0,a\n-1.0,b\n"))
            .unwrap_err();
        assert!(
            e.msg.contains("'-1.0'") && e.msg.contains("at line 2"),
            "{}",
            e.msg
        );
    }

    #[test]
    fn zero_decimals_need_an_int_column() {
        let mut p = parser_with("float64", false, true);
        assert!(p.zero_decimals.is_none());
        let c = p.parse(chunk(0, b"1.0,a\n")).unwrap();
        assert_eq!(rows(&c), 1);
        assert!(!p.prefer_zero_decimals);
    }

    #[test]
    fn zero_decimals_with_projected_columns() {
        let header: Vec<String> = ["x", "a", "s"].iter().map(|s| s.to_string()).collect();
        let columns = [
            ("s".to_string(), "utf8".to_string()),
            ("a".to_string(), "int16".to_string()),
        ];
        let plan = ReadPlan::from_header(&header, &columns, None, true).unwrap();
        assert!(plan.projection.is_some());
        let opts = ParseOptions {
            dialect: Dialect::default(),
            batch_rows: 8,
            null_regex: None,
            truncated_rows: false,
            encoding: None,
            skip_bad_rows: false,
            truncate_zero_decimals: true,
        };
        let mut p = ChunkParser::new(Arc::new(plan), Arc::new(opts));
        let c = p.parse(chunk(0, b"skip,7.0,t\nskip,-2,u\n")).unwrap();
        let b = &c.batches[0];
        assert_eq!(b.schema().field(0).name(), "s");
        assert_eq!(b.column(0).as_string::<i32>().value(1), "u");
        assert_eq!(as_i64(&c, 1), vec![Some(7), Some(-2)]);
    }

    #[test]
    fn snippet_trims_line_end_and_long_records() {
        assert_eq!(snippet(b"a,b\r\n"), "a,b");
        assert_eq!(snippet(b"a,b"), "a,b");
        let long = snippet(&[b'x'; 300]);
        assert_eq!(long.chars().count(), 201);
        assert!(long.ends_with("x…"));
    }

    #[test]
    fn long_bad_record_is_shortened_in_error() {
        let mut data = b"1,a\nbad,".to_vec();
        data.extend_from_slice(&[b'y'; 400]);
        let e = parser(false).parse(chunk(0, &data)).unwrap_err();
        assert!(e.msg.contains("at line 2"), "{}", e.msg);
        let record = e.msg.split("record: ").nth(1).unwrap();
        assert_eq!(record.chars().count(), 201);
        assert!(record.ends_with('…'));
    }

    #[test]
    fn bad_samples_are_capped_at_ten() {
        let data: String = (0..12).map(|i| format!("x{i},a\n")).collect();
        let c = parser(true).parse(chunk(0, data.as_bytes())).unwrap();
        assert_eq!(c.bad_lines, (1..=12).collect::<Vec<u64>>());
        assert_eq!(c.bad_samples.len(), 10);
        assert!(
            c.bad_samples[0].starts_with("line 1: "),
            "{}",
            c.bad_samples[0]
        );
        assert!(
            c.bad_samples[9].ends_with("record: x9,a"),
            "{}",
            c.bad_samples[9]
        );
        assert_eq!(rows(&c), 0);
    }

    #[test]
    fn latin1_transcoding() {
        let enc = resolve_encoding(Some("latin-1")).unwrap();
        assert_eq!(transcode(vec![b'c', 0xE9], enc), "c\u{e9}".as_bytes());
        assert!(resolve_encoding(Some("utf-8")).unwrap().is_none());
        assert!(resolve_encoding(Some("utf-16")).is_err());
    }
}
