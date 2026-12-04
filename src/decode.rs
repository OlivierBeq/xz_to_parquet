//! Opens the compressed input: `.xz`, legacy `.lzma` and `.lz`, detected from the file's
//! first bytes.

use std::fs::File;
use std::io::{self, Read};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use blazing_xz::{FileInput, Reader, ReaderOptions};

use crate::error::{ConvError, Result};

/// Counts compressed bytes read from the underlying file.
pub struct CountingReader<R> {
    inner: R,
    count: Arc<AtomicU64>,
}

impl<R: Read> Read for CountingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.count.fetch_add(n as u64, Ordering::Relaxed);
        Ok(n)
    }
}

/// Reader of the decompressed input. The decoder runs on its own background threads.
pub type Decompressor = Reader;

#[derive(Debug, Clone, Copy)]
pub struct DecodeOptions {
    /// Decoder threads (1 = single-threaded, 0 = one per CPU). Extra threads only help `.xz`
    /// files made of several independently compressed parts.
    pub threads: usize,
    /// Memory limit for one decoder, in bytes; stops a corrupt header from forcing a huge
    /// allocation. Each decoder thread gets up to this much.
    pub memlimit_bytes: u64,
}

pub fn open_decompressor(
    path: &str,
    o: DecodeOptions,
    counter: Arc<AtomicU64>,
) -> Result<Decompressor> {
    let file = File::open(path).map_err(|e| ConvError::io(format!("cannot open '{path}': {e}")))?;
    let counting = CountingReader {
        inner: file,
        count: counter,
    };
    let opts = ReaderOptions {
        threads: o.threads,
        memlimit_bytes: o.memlimit_bytes,
        ..ReaderOptions::default()
    };
    Ok(Reader::new(counting, opts))
}

/// Maps decoder I/O errors to user-facing messages.
pub fn map_decode_error(e: io::Error, path: &str, memlimit_bytes: u64) -> ConvError {
    match e.kind() {
        io::ErrorKind::OutOfMemory => ConvError::decompress(format!(
            "'{path}': decompressor memory limit ({} MiB) exceeded — the file needs a larger LZMA \
             dictionary or its header is corrupt (raise xz_memlimit_mb if the file is trusted)",
            memlimit_bytes >> 20
        )),
        io::ErrorKind::UnexpectedEof => {
            ConvError::decompress(format!("'{path}': compressed data is truncated: {e}"))
        }
        _ => ConvError::decompress(format!("'{path}': decompression failed: {e}")),
    }
}

/// Stream and block counts of an `.xz` file.
#[derive(Debug, Clone, Copy)]
pub struct XzLayout {
    pub streams: usize,
    pub blocks: usize,
    pub uncompressed_size: u64,
}

/// Reads the layout of an `.xz` file; `None` for `.lzma` / `.lz` or an unreadable index.
pub fn xz_layout(path: &str) -> Option<XzLayout> {
    let layout = blazing_xz::read_layout(&FileInput::open(path).ok()?).ok()?;
    Some(XzLayout {
        streams: layout.streams,
        blocks: layout.blocks.len(),
        uncompressed_size: layout.uncompressed_size(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorKind;

    fn missing_path() -> String {
        let dir =
            std::env::temp_dir().join(format!("xz_to_parquet_missing_{}", std::process::id()));
        dir.join("absent.csv.xz").to_string_lossy().into_owned()
    }

    #[test]
    fn open_missing_file_is_io_error() {
        let path = missing_path();
        let o = DecodeOptions {
            threads: 1,
            memlimit_bytes: 1 << 20,
        };
        let e = open_decompressor(&path, o, Arc::new(AtomicU64::new(0)))
            .err()
            .expect("opening a missing file must fail");
        assert_eq!(e.kind, ErrorKind::Io);
        assert!(
            e.msg.starts_with(&format!("cannot open '{path}': ")),
            "{}",
            e.msg
        );
    }

    #[test]
    fn xz_layout_of_missing_file_is_none() {
        assert!(xz_layout(&missing_path()).is_none());
    }
}
