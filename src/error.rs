//! Error type shared by every pipeline stage.

use std::fmt;

/// Category of a conversion failure; mapped to a dedicated Python exception class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    /// Invalid arguments (bad dtype, bad option value, ...).
    Config,
    /// Header / target schema mismatch (missing, duplicate, unexpected columns).
    Schema,
    /// Malformed CSV content (unparseable value, wrong field count, unclosed quote, ...).
    Parse,
    /// Corrupt or truncated compressed input, or decoder memory limit exceeded.
    Decompress,
    /// Filesystem errors.
    Io,
    /// Parquet encoding / writing errors.
    Parquet,
    /// Cancelled through a `CancelToken`, a progress callback, or Ctrl+C.
    Cancelled,
    /// Internal invariant violated (a bug).
    Internal,
}

#[derive(Debug, Clone)]
pub struct ConvError {
    pub kind: ErrorKind,
    pub msg: String,
}

impl ConvError {
    pub fn new(kind: ErrorKind, msg: impl Into<String>) -> Self {
        Self {
            kind,
            msg: msg.into(),
        }
    }
    pub fn config(msg: impl Into<String>) -> Self {
        Self::new(ErrorKind::Config, msg)
    }
    pub fn schema(msg: impl Into<String>) -> Self {
        Self::new(ErrorKind::Schema, msg)
    }
    pub fn parse(msg: impl Into<String>) -> Self {
        Self::new(ErrorKind::Parse, msg)
    }
    pub fn decompress(msg: impl Into<String>) -> Self {
        Self::new(ErrorKind::Decompress, msg)
    }
    pub fn io(msg: impl Into<String>) -> Self {
        Self::new(ErrorKind::Io, msg)
    }
    pub fn parquet(msg: impl Into<String>) -> Self {
        Self::new(ErrorKind::Parquet, msg)
    }
    pub fn cancelled(msg: impl Into<String>) -> Self {
        Self::new(ErrorKind::Cancelled, msg)
    }
    pub fn internal(msg: impl Into<String>) -> Self {
        Self::new(ErrorKind::Internal, msg)
    }
    pub fn is_cancelled(&self) -> bool {
        self.kind == ErrorKind::Cancelled
    }
}

impl fmt::Display for ConvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.msg)
    }
}

impl std::error::Error for ConvError {}

pub type Result<T> = std::result::Result<T, ConvError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructors_set_kind_and_message() {
        let cases = [
            (ConvError::config("c"), ErrorKind::Config),
            (ConvError::schema("s"), ErrorKind::Schema),
            (ConvError::parse("p"), ErrorKind::Parse),
            (ConvError::decompress("d"), ErrorKind::Decompress),
            (ConvError::io("i"), ErrorKind::Io),
            (ConvError::parquet("q"), ErrorKind::Parquet),
            (ConvError::cancelled("x"), ErrorKind::Cancelled),
            (ConvError::internal("n"), ErrorKind::Internal),
        ];
        for (e, kind) in cases {
            assert_eq!(e.kind, kind);
            assert_eq!(e.msg.len(), 1);
            assert_eq!(e.is_cancelled(), kind == ErrorKind::Cancelled);
        }
    }

    #[test]
    fn display_is_the_message() {
        let e = ConvError::io(String::from("cannot open 'a.xz'"));
        assert_eq!(e.to_string(), "cannot open 'a.xz'");
        let boxed: Box<dyn std::error::Error> = Box::new(e);
        assert_eq!(format!("{boxed}"), "cannot open 'a.xz'");
    }
}
