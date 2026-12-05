//! Parsing of newline-aligned CSV chunks into Arrow record batches.
//!
//! Each parser thread reuses one `arrow_csv` [`Decoder`] across chunks to avoid reallocating
//! its buffers. A chunk that fails to parse is split in halves on record boundaries until the
//! bad records are found, to report their line numbers or skip them (`on_bad_rows`).

use std::sync::{Arc, OnceLock};

use arrow_array::RecordBatch;
use arrow_csv::reader::Decoder;
use arrow_csv::ReaderBuilder;
use arrow_schema::{ArrowError, SchemaRef};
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
}

impl ChunkParser {
    pub fn new(plan: Arc<ReadPlan>, opts: Arc<ParseOptions>) -> Self {
        let decoder = build_decoder(&plan.csv_schema, plan.projection.as_ref(), &opts);
        Self {
            plan,
            opts,
            decoder,
        }
    }

    fn reset_decoder(&mut self) {
        self.decoder = build_decoder(
            &self.plan.csv_schema,
            self.plan.projection.as_ref(),
            &self.opts,
        );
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

        let (batches, bad_lines, bad_samples) = match decode_all(&mut self.decoder, &bytes) {
            Ok(b) => (b, Vec::new(), Vec::new()),
            Err(first_err) => {
                self.reset_decoder();
                self.recover(&bytes, start_line, first_err)?
            }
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
        match decode_all(&mut self.decoder, &bytes[start..end]) {
            Ok(b) => out.extend(b),
            Err(e) => {
                self.reset_decoder();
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
    use arrow_array::cast::AsArray;
    use arrow_array::types::Float64Type;

    fn parser(skip: bool) -> ChunkParser {
        let plan = ReadPlan::without_header(&[
            ("a".to_string(), "float64".to_string()),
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
        };
        ChunkParser::new(Arc::new(plan), Arc::new(opts))
    }

    fn chunk(id: usize, bytes: &[u8]) -> CsvChunk {
        CsvChunk {
            id,
            start_line: 1,
            bytes: bytes.to_vec(),
        }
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
