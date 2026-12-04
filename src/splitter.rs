//! Quote-aware CSV line scanner. It cuts the decompressed stream into chunks that end on a
//! record boundary, so each chunk can be parsed on its own, in parallel.
//!
//! Quotes are handled like `csv-core` (the parser behind `arrow-csv`):
//! * a quote opens a quoted field only at the start of a field; elsewhere (`5"`) it is literal;
//! * inside quotes, `""` is an escaped quote;
//! * the optional escape byte (e.g. `\`) escapes the next byte, inside quotes only;
//! * the optional comment byte at the start of a line makes the whole line a comment.

use memchr::{memchr, memchr2, memchr3};

/// CSV dialect bytes shared by the splitter and the parser.
#[derive(Debug, Clone, Copy)]
pub struct Dialect {
    pub delimiter: u8,
    pub quote: u8,
    pub escape: Option<u8>,
    pub comment: Option<u8>,
}

impl Default for Dialect {
    fn default() -> Self {
        Self {
            delimiter: b',',
            quote: b'"',
            escape: None,
            comment: None,
        }
    }
}

/// A complete record, ended by an unquoted `\n` (byte indices into the scanned buffer).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LineEnd {
    /// Index of the first byte of the record.
    pub start: usize,
    /// Index of the terminating `\n`.
    pub end: usize,
    /// Whether the line is a comment line.
    pub comment: bool,
}

impl LineEnd {
    /// True for an empty line (`\n` or `\r\n`).
    pub fn is_blank(&self, buf: &[u8]) -> bool {
        let body = &buf[self.start..self.end];
        body.is_empty() || body == b"\r"
    }
}

/// Scanner state. All positions are indices into the caller's buffer; call [`Splitter::consume`]
/// after removing bytes from the front of the buffer.
#[derive(Debug, Clone)]
pub struct Splitter {
    d: Dialect,
    in_quotes: bool,
    escaped: bool,
    in_comment: bool,
    at_line_start: bool,
    scan_pos: usize,
    line_start: usize,
    /// Index of the most recent closing quote (to recognise `""`).
    last_close: Option<usize>,
    /// Index of the quote that opened the current quoted field (for error messages).
    quote_open: usize,
    /// Index of the `\n` ending the last complete line seen.
    last_line_end: Option<usize>,
}

impl Splitter {
    pub fn new(d: Dialect) -> Self {
        Self {
            d,
            in_quotes: false,
            escaped: false,
            in_comment: false,
            at_line_start: true,
            scan_pos: 0,
            line_start: 0,
            last_close: None,
            quote_open: 0,
            last_line_end: None,
        }
    }

    pub fn in_quotes(&self) -> bool {
        self.in_quotes
    }

    /// Index of the quote that opened the still-open quoted field.
    pub fn quote_open_pos(&self) -> usize {
        self.quote_open
    }

    /// Index of the `\n` ending the last complete line, if any.
    pub fn last_line_end(&self) -> Option<usize> {
        self.last_line_end
    }

    /// Scans the part of `buf` not scanned yet. With `stop_at_line_end`, returns as soon as one
    /// complete line has been found (the rest stays unscanned); otherwise scans everything and
    /// returns `None` (use [`Self::last_line_end`]).
    pub fn scan(&mut self, buf: &[u8], stop_at_line_end: bool) -> Option<LineEnd> {
        let len = buf.len();
        let q = self.d.quote;
        let esc = self.d.escape.filter(|&e| e != q);

        while self.scan_pos < len {
            if self.in_comment {
                match memchr(b'\n', &buf[self.scan_pos..]) {
                    Some(off) => {
                        self.in_comment = false;
                        let le = self.finish_line(self.scan_pos + off, true);
                        if stop_at_line_end {
                            return Some(le);
                        }
                        continue;
                    }
                    None => {
                        self.scan_pos = len;
                        break;
                    }
                }
            }
            if self.escaped {
                self.escaped = false;
                self.scan_pos += 1;
                continue;
            }
            if self.at_line_start {
                self.at_line_start = false;
                if self.d.comment == Some(buf[self.scan_pos]) {
                    self.in_comment = true;
                    self.scan_pos += 1;
                    continue;
                }
            }

            let slice = &buf[self.scan_pos..];
            let found = if self.in_quotes {
                match esc {
                    Some(e) => memchr2(q, e, slice),
                    None => memchr(q, slice),
                }
            } else if self.d.comment.is_some() {
                // csv-core also ends a record on a bare `\r`; a comment may start after it.
                memchr3(b'\n', b'\r', q, slice)
            } else {
                memchr2(b'\n', q, slice)
            };
            let Some(off) = found else {
                self.scan_pos = len;
                break;
            };
            let pos = self.scan_pos + off;
            let b = buf[pos];

            if self.in_quotes {
                if Some(b) == esc {
                    self.escaped = true;
                } else {
                    self.in_quotes = false;
                    self.last_close = Some(pos);
                }
                self.scan_pos = pos + 1;
            } else if b == b'\r' {
                self.at_line_start = true;
                self.scan_pos = pos + 1;
            } else if b == q {
                let opens = pos == self.line_start
                    || buf[pos - 1] == self.d.delimiter
                    // csv-core also ends a record on a bare `\r`
                    || buf[pos - 1] == b'\r'
                    || self.last_close == Some(pos - 1);
                if opens {
                    self.in_quotes = true;
                    self.quote_open = pos;
                }
                self.scan_pos = pos + 1;
            } else {
                let le = self.finish_line(pos, false);
                if stop_at_line_end {
                    return Some(le);
                }
            }
        }
        None
    }

    fn finish_line(&mut self, pos: usize, comment: bool) -> LineEnd {
        let le = LineEnd {
            start: self.line_start,
            end: pos,
            comment,
        };
        self.last_line_end = Some(pos);
        self.line_start = pos + 1;
        self.at_line_start = true;
        self.scan_pos = pos + 1;
        le
    }

    /// Informs the scanner that the first `n` bytes were removed from the buffer.
    /// `n` must lie on a line boundary at or before the scan position.
    pub fn consume(&mut self, n: usize) {
        debug_assert!(n <= self.scan_pos && n <= self.line_start);
        self.scan_pos -= n;
        self.line_start -= n;
        self.last_close = self.last_close.and_then(|c| c.checked_sub(n));
        self.last_line_end = self.last_line_end.filter(|&e| e >= n).map(|e| e - n);
        if self.in_quotes {
            self.quote_open -= n;
        }
    }
}

/// Number of `\n` bytes (physical lines) in `buf`.
pub fn count_lines(buf: &[u8]) -> u64 {
    memchr::memchr_iter(b'\n', buf).count() as u64
}

/// Splits a buffer that starts on a record boundary into complete lines.
/// The returned ends are indices of the terminating `\n`; a trailing unterminated line is
/// reported with `end == buf.len()`.
pub fn line_ends(buf: &[u8], d: Dialect) -> Vec<LineEnd> {
    let mut sp = Splitter::new(d);
    let mut out = Vec::new();
    while let Some(le) = sp.scan(buf, true) {
        out.push(le);
    }
    if sp.line_start < buf.len() {
        out.push(LineEnd {
            start: sp.line_start,
            end: buf.len(),
            comment: false,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};

    fn d() -> Dialect {
        Dialect::default()
    }

    fn records_by_csv_crate(data: &[u8], dialect: Dialect) -> Vec<Vec<String>> {
        let mut rdr = csv::ReaderBuilder::new()
            .has_headers(false)
            .flexible(true)
            .delimiter(dialect.delimiter)
            .quote(dialect.quote)
            .escape(dialect.escape)
            .comment(dialect.comment)
            .from_reader(data);
        rdr.records()
            .map(|r| r.unwrap().iter().map(str::to_string).collect())
            .collect()
    }

    /// Cuts `data` into chunks of random sizes with the splitter and checks that parsing the
    /// chunks one by one gives the same records as parsing the whole input.
    fn check_chunking_equivalence(data: &[u8], dialect: Dialect, seed: u64) {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let mut sp = Splitter::new(dialect);
        let mut pending: Vec<u8> = Vec::new();
        let mut chunks: Vec<Vec<u8>> = Vec::new();
        let mut pos = 0;
        while pos < data.len() {
            let n = rng.random_range(1..=17).min(data.len() - pos);
            pending.extend_from_slice(&data[pos..pos + n]);
            pos += n;
            sp.scan(&pending, false);
            let target = rng.random_range(1..=40);
            if pending.len() >= target {
                if let Some(e) = sp.last_line_end() {
                    let tail = pending.split_off(e + 1);
                    chunks.push(std::mem::replace(&mut pending, tail));
                    sp.consume(e + 1);
                }
            }
        }
        if !pending.is_empty() {
            chunks.push(pending);
        }
        let mut chunked = Vec::new();
        for c in &chunks {
            chunked.extend(records_by_csv_crate(c, dialect));
        }
        assert_eq!(
            chunked,
            records_by_csv_crate(data, dialect),
            "seed {seed}, data {:?}",
            String::from_utf8_lossy(data)
        );
    }

    #[test]
    fn multiline_doubled_quotes_and_comments() {
        let data = b"a,\"x\ny\",1\n# c \"not a quote\nb,\"say \"\"hi\"\"\n!\",2\n\"\"\"\",z,3\n";
        let dialect = Dialect {
            comment: Some(b'#'),
            ..d()
        };
        for seed in 0..200 {
            check_chunking_equivalence(data, dialect, seed);
        }
    }

    #[test]
    fn mid_field_quote_is_literal() {
        // `5"` is a literal quote (csv-core semantics): the newline after it ends the record.
        let data = b"size,5\" screen\nnext,ok\n";
        let mut sp = Splitter::new(d());
        let first = sp.scan(data, true).unwrap();
        assert_eq!(first.end, 14);
        assert!(!sp.in_quotes());
        for seed in 0..50 {
            check_chunking_equivalence(data, d(), seed);
        }
    }

    #[test]
    fn backslash_escape() {
        let data = b"1,\"a \\\" b\nc\",x\n2,\"\\\\\",y\n";
        let dialect = Dialect {
            escape: Some(b'\\'),
            ..d()
        };
        for seed in 0..200 {
            check_chunking_equivalence(data, dialect, seed);
        }
    }

    #[test]
    fn crlf_and_semicolon() {
        let data = b"a;\"b\r\nc\";d\r\ne;f;g\r\n";
        let dialect = Dialect {
            delimiter: b';',
            ..d()
        };
        for seed in 0..100 {
            check_chunking_equivalence(data, dialect, seed);
        }
    }

    #[test]
    fn never_splits_inside_multiline_record() {
        let mut sp = Splitter::new(d());
        let mut buf = b"1,\"first\nstill inside\n".to_vec();
        sp.scan(&buf, false);
        assert!(sp.in_quotes());
        assert_eq!(sp.last_line_end(), None);
        assert_eq!(sp.quote_open_pos(), 2);
        buf.extend_from_slice(b"done\"\n2,ok\n");
        sp.scan(&buf, false);
        assert_eq!(sp.last_line_end(), Some(buf.len() - 1));
    }

    #[test]
    fn consume_before_last_line_keeps_it_shifted() {
        let mut sp = Splitter::new(d());
        let mut buf = b"ab\ncd\nef".to_vec();
        sp.scan(&buf, false);
        assert_eq!(sp.last_line_end(), Some(5));
        // Remove only the first line: the second line end moves down by 3 bytes.
        buf.drain(..3);
        sp.consume(3);
        assert_eq!(sp.last_line_end(), Some(2));
        buf.extend_from_slice(b"\n");
        let le = sp.scan(&buf, true).unwrap();
        assert_eq!((le.start, le.end), (3, 5));
        assert_eq!(&buf[le.start..le.end], b"ef");
    }

    #[test]
    fn line_ends_reports_comments_and_trailing() {
        let buf = b"#c\na,b\n\nx";
        let dialect = Dialect {
            comment: Some(b'#'),
            ..d()
        };
        let ends = line_ends(buf, dialect);
        assert_eq!(ends.len(), 4);
        assert!(ends[0].comment);
        assert!(ends[2].is_blank(buf));
        assert_eq!(
            ends[3],
            LineEnd {
                start: 8,
                end: 9,
                comment: false
            }
        );
    }

    #[test]
    fn random_fuzz_against_csv_crate() {
        let alphabet: &[u8] = b"ab,\"\n\n,1#\\\r";
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        for seed in 0..400u64 {
            let len = rng.random_range(0..120);
            let mut data: Vec<u8> = (0..len)
                .map(|_| alphabet[rng.random_range(0..alphabet.len())])
                .collect();
            // Balance quotes so the input is complete (unclosed quotes are an error path).
            let mut sp = Splitter::new(d());
            sp.scan(&data, false);
            if sp.in_quotes() {
                data.push(b'"');
            }
            data.push(b'\n');
            check_chunking_equivalence(&data, d(), seed);
            let dialect = Dialect {
                comment: Some(b'#'),
                ..d()
            };
            let mut sp = Splitter::new(dialect);
            sp.scan(&data, false);
            if !sp.in_quotes() {
                check_chunking_equivalence(&data, dialect, seed);
            }
        }
    }
}
