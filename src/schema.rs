//! Target schema construction, CSV header parsing and the column projection / reorder plan.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch};
use arrow_cast::cast;
use arrow_schema::{DataType, Field, Schema, SchemaRef, TimeUnit};

use crate::error::{ConvError, Result};
use crate::splitter::Dialect;

/// Parses a dtype name into an Arrow type.
pub fn parse_dtype(s: &str) -> Result<DataType> {
    let norm = s.trim().to_ascii_lowercase();
    if let Some(inner) = norm
        .strip_prefix("decimal(")
        .or_else(|| norm.strip_prefix("decimal128("))
        .and_then(|v| v.strip_suffix(')'))
    {
        let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
        if parts.len() == 2 {
            let p: u8 = parts[0]
                .parse()
                .map_err(|_| ConvError::config(format!("invalid decimal precision in '{s}'")))?;
            let sc: i8 = parts[1]
                .parse()
                .map_err(|_| ConvError::config(format!("invalid decimal scale in '{s}'")))?;
            if p == 0 || p > 38 {
                return Err(ConvError::config(format!(
                    "decimal precision must be 1..=38 in '{s}'"
                )));
            }
            return Ok(DataType::Decimal128(p, sc));
        }
        return Err(ConvError::config(format!(
            "expected decimal(precision, scale), got '{s}'"
        )));
    }

    Ok(match norm.as_str() {
        "float64" | "double" | "float" => DataType::Float64,
        "float32" => DataType::Float32,
        "int64" => DataType::Int64,
        "int32" => DataType::Int32,
        "int16" => DataType::Int16,
        "int8" => DataType::Int8,
        "uint64" => DataType::UInt64,
        "uint32" => DataType::UInt32,
        "uint16" => DataType::UInt16,
        "uint8" => DataType::UInt8,
        "utf8" | "string" | "str" => DataType::Utf8,
        "large_utf8" | "large_string" => DataType::LargeUtf8,
        "bool" | "boolean" => DataType::Boolean,
        "date32" | "date" => DataType::Date32,
        "timestamp_s" => DataType::Timestamp(TimeUnit::Second, None),
        "timestamp_ms" => DataType::Timestamp(TimeUnit::Millisecond, None),
        "timestamp_us" | "timestamp" => DataType::Timestamp(TimeUnit::Microsecond, None),
        "timestamp_ns" => DataType::Timestamp(TimeUnit::Nanosecond, None),
        "category" | "categorical" | "dictionary" => {
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8))
        }
        _ => return Err(ConvError::config(format!("unsupported dtype '{s}'"))),
    })
}

/// Parses the raw header line (possibly with multiline quoted names) into column names.
pub fn parse_header_names(header: &[u8], d: Dialect) -> Result<Vec<String>> {
    let mut rdr = csv::ReaderBuilder::new()
        .has_headers(false)
        .flexible(true)
        .delimiter(d.delimiter)
        .quote(d.quote)
        .escape(d.escape)
        .from_reader(header);
    let mut rec = csv::ByteRecord::new();
    let ok = rdr
        .read_byte_record(&mut rec)
        .map_err(|e| ConvError::parse(format!("cannot parse CSV header: {e}")))?;
    if !ok {
        return Err(ConvError::parse("CSV header is empty"));
    }
    rec.iter()
        .enumerate()
        .map(|(i, f)| {
            String::from_utf8(f.to_vec()).map_err(|_| {
                ConvError::parse(format!(
                    "CSV header field {i} is not valid UTF-8 (set `encoding` for non-UTF-8 files)"
                ))
            })
        })
        .collect()
}

/// How the parsed CSV columns map onto the Parquet schema.
#[derive(Debug, Clone)]
pub struct ReadPlan {
    /// Schema in the CSV file's physical column order (given to `arrow_csv`).
    pub csv_schema: SchemaRef,
    /// File column indices to parse, ascending (None: parse all).
    pub projection: Option<Vec<usize>>,
    /// For each target column, its index in the parsed batch (None: identity).
    pub reorder: Option<Vec<usize>>,
    /// Final schema written to Parquet.
    pub target_schema: SchemaRef,
    /// Listed columns absent from the header, skipped with `missing_columns="ignore"`.
    pub missing_columns: Vec<String>,
}

/// Splits `columns` into those present in `header` and the names of those that are not.
pub fn split_missing(
    header: &[String],
    columns: &[(String, String)],
) -> (Vec<(String, String)>, Vec<String>) {
    let present: HashSet<&str> = header.iter().map(String::as_str).collect();
    let (kept, missing): (Vec<_>, Vec<_>) = columns
        .iter()
        .cloned()
        .partition(|(n, _)| present.contains(n.as_str()));
    (kept, missing.into_iter().map(|(n, _)| n).collect())
}

/// Type `arrow_csv` parses a column into; columns whose target type it cannot produce
/// directly are parsed as a compatible type and cast afterwards.
fn parse_field(f: &Field) -> Field {
    match f.data_type() {
        DataType::LargeUtf8 => f.clone().with_data_type(DataType::Utf8),
        _ => f.clone(),
    }
}

fn parse_schema(target: &Schema) -> SchemaRef {
    Arc::new(Schema::new(
        target
            .fields()
            .iter()
            .map(|f| parse_field(f))
            .collect::<Vec<_>>(),
    ))
}

fn build_fields(columns: &[(String, String)]) -> Result<Vec<Field>> {
    let mut seen = HashSet::with_capacity(columns.len());
    columns
        .iter()
        .map(|(name, dt)| {
            if !seen.insert(name.as_str()) {
                return Err(ConvError::schema(format!(
                    "duplicate column '{name}' in `columns`"
                )));
            }
            Ok(Field::new(name, parse_dtype(dt)?, true))
        })
        .collect()
}

impl ReadPlan {
    /// Plan for headerless files: `columns` is the physical column order.
    pub fn without_header(columns: &[(String, String)]) -> Result<Self> {
        if columns.is_empty() {
            return Err(ConvError::schema(
                "`columns` is required when has_header=False",
            ));
        }
        let schema = Arc::new(Schema::new(build_fields(columns)?));
        Ok(Self {
            csv_schema: parse_schema(&schema),
            projection: None,
            reorder: None,
            target_schema: schema,
            missing_columns: Vec::new(),
        })
    }

    /// Plan from the file header.
    ///
    /// * `default_dtype = None`: the output has exactly `columns`, in that order; header columns
    ///   not listed are an error unless `allow_extra_columns`.
    /// * `default_dtype = Some(dt)`: the output has every header column in file order; listed
    ///   columns use their dtype, others use `dt`.
    pub fn from_header(
        header: &[String],
        columns: &[(String, String)],
        default_dtype: Option<&str>,
        allow_extra_columns: bool,
    ) -> Result<Self> {
        let mut header_pos: HashMap<&str, usize> = HashMap::with_capacity(header.len());
        let mut dup_names: HashSet<&str> = HashSet::new();
        for (idx, name) in header.iter().enumerate() {
            if header_pos.insert(name.as_str(), idx).is_some() {
                dup_names.insert(name.as_str());
            }
        }

        let target_fields: Vec<Field> = match default_dtype {
            Some(default) => {
                let default_dt = parse_dtype(default)?;
                let listed = build_fields(columns)?;
                let mut by_name: HashMap<&str, &Field> =
                    listed.iter().map(|f| (f.name().as_str(), f)).collect();
                if let Some(d) = dup_names.iter().next() {
                    return Err(ConvError::schema(format!(
                        "duplicate column '{d}' in CSV header"
                    )));
                }
                let fields: Vec<Field> = header
                    .iter()
                    .map(|h| match by_name.remove(h.as_str()) {
                        Some(f) => f.clone(),
                        None => Field::new(h, default_dt.clone(), true),
                    })
                    .collect();
                if let Some(missing) = columns
                    .iter()
                    .find(|(n, _)| by_name.contains_key(n.as_str()))
                {
                    return Err(ConvError::schema(format!(
                        "missing required column '{}' in CSV header",
                        missing.0
                    )));
                }
                fields
            }
            None => {
                if columns.is_empty() {
                    return Err(ConvError::schema(
                        "no output columns: pass `columns` and/or `default_dtype`",
                    ));
                }
                build_fields(columns)?
            }
        };
        let target_schema = Arc::new(Schema::new(target_fields));

        // Fast path: the header is exactly the target schema.
        if header.len() == target_schema.fields().len()
            && header
                .iter()
                .zip(target_schema.fields())
                .all(|(h, f)| h == f.name())
        {
            return Ok(Self {
                csv_schema: parse_schema(&target_schema),
                projection: None,
                reorder: None,
                target_schema,
                missing_columns: Vec::new(),
            });
        }

        let target_map: HashMap<&str, &Field> = target_schema
            .fields()
            .iter()
            .map(|f| (f.name().as_str(), f.as_ref()))
            .collect();

        // Schema in file order: unused columns are declared Utf8 and skipped by the projection.
        let csv_fields: Vec<Field> = header
            .iter()
            .map(|h| match target_map.get(h.as_str()) {
                Some(f) => parse_field(f),
                None => Field::new(h, DataType::Utf8, true),
            })
            .collect();
        let csv_schema = Arc::new(Schema::new(csv_fields));

        let mut needed: Vec<(usize, usize)> = Vec::with_capacity(target_schema.fields().len());
        for (target_idx, field) in target_schema.fields().iter().enumerate() {
            let name = field.name().as_str();
            if dup_names.contains(name) {
                return Err(ConvError::schema(format!(
                    "duplicate column '{name}' in CSV header"
                )));
            }
            let Some(&csv_idx) = header_pos.get(name) else {
                return Err(ConvError::schema(format!(
                    "missing required column '{name}' in CSV header"
                )));
            };
            needed.push((csv_idx, target_idx));
        }

        if !allow_extra_columns {
            if let Some(h) = header.iter().find(|h| !target_map.contains_key(h.as_str())) {
                return Err(ConvError::schema(format!(
                    "unexpected CSV column '{h}' (pass allow_extra_columns=True to ignore it)"
                )));
            }
        }
        needed.sort_unstable_by_key(|&(csv_idx, _)| csv_idx);
        let projection: Vec<usize> = needed.iter().map(|&(c, _)| c).collect();

        let mut pos_in_batch = vec![0usize; needed.len()];
        let mut ordered = true;
        for (batch_idx, &(_, target_idx)) in needed.iter().enumerate() {
            pos_in_batch[target_idx] = batch_idx;
            ordered &= batch_idx == target_idx;
        }
        let full = projection.len() == header.len();

        Ok(Self {
            csv_schema,
            projection: if full { None } else { Some(projection) },
            reorder: if ordered { None } else { Some(pos_in_batch) },
            target_schema,
            missing_columns: Vec::new(),
        })
    }

    /// Reorders a parsed batch into the target column order (zero-copy) and casts columns
    /// parsed with a stand-in type (e.g. Utf8 -> LargeUtf8).
    pub fn reorder_batch(&self, batch: RecordBatch) -> Result<RecordBatch> {
        let cols: Vec<ArrayRef> = match &self.reorder {
            None => batch.columns().to_vec(),
            Some(idx) => idx.iter().map(|&i| Arc::clone(batch.column(i))).collect(),
        };
        let cols = cols
            .into_iter()
            .zip(self.target_schema.fields())
            .map(|(c, f)| {
                if c.data_type() == f.data_type() {
                    Ok(c)
                } else {
                    cast(&c, f.data_type()).map_err(|e| {
                        ConvError::internal(format!("cannot cast column '{}': {e}", f.name()))
                    })
                }
            })
            .collect::<Result<Vec<_>>>()?;
        RecordBatch::try_new(Arc::clone(&self.target_schema), cols)
            .map_err(|e| ConvError::internal(format!("batch reorder error: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorKind;

    fn cols(v: &[(&str, &str)]) -> Vec<(String, String)> {
        v.iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect()
    }

    fn names(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn dtypes() {
        assert_eq!(parse_dtype(" Float32 ").unwrap(), DataType::Float32);
        assert_eq!(
            parse_dtype("decimal(10, 2)").unwrap(),
            DataType::Decimal128(10, 2)
        );
        assert!(matches!(
            parse_dtype("category").unwrap(),
            DataType::Dictionary(_, _)
        ));
        assert!(parse_dtype("complex128").is_err());
        assert!(parse_dtype("decimal(0,1)").is_err());
    }

    #[test]
    fn every_dtype_name() {
        let ts = |u| DataType::Timestamp(u, None);
        let cases = [
            ("float64", DataType::Float64),
            ("double", DataType::Float64),
            ("float", DataType::Float64),
            ("float32", DataType::Float32),
            ("int64", DataType::Int64),
            ("int32", DataType::Int32),
            ("int16", DataType::Int16),
            ("int8", DataType::Int8),
            ("uint64", DataType::UInt64),
            ("uint32", DataType::UInt32),
            ("uint16", DataType::UInt16),
            ("uint8", DataType::UInt8),
            ("utf8", DataType::Utf8),
            ("string", DataType::Utf8),
            ("str", DataType::Utf8),
            ("large_utf8", DataType::LargeUtf8),
            ("large_string", DataType::LargeUtf8),
            ("bool", DataType::Boolean),
            ("boolean", DataType::Boolean),
            ("date32", DataType::Date32),
            ("date", DataType::Date32),
            ("timestamp_s", ts(TimeUnit::Second)),
            ("timestamp_ms", ts(TimeUnit::Millisecond)),
            ("timestamp_us", ts(TimeUnit::Microsecond)),
            ("timestamp", ts(TimeUnit::Microsecond)),
            ("TIMESTAMP_NS", ts(TimeUnit::Nanosecond)),
            ("decimal128(38,-2)", DataType::Decimal128(38, -2)),
        ];
        for (name, dt) in cases {
            assert_eq!(parse_dtype(name).unwrap(), dt, "{name}");
        }
        let dict = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
        for name in ["category", "categorical", "dictionary"] {
            assert_eq!(parse_dtype(name).unwrap(), dict, "{name}");
        }
    }

    #[test]
    fn invalid_decimals() {
        let msg = |s| {
            let e = parse_dtype(s).unwrap_err();
            assert_eq!(e.kind, ErrorKind::Config);
            e.msg
        };
        assert_eq!(
            msg("decimal(x,2)"),
            "invalid decimal precision in 'decimal(x,2)'"
        );
        assert_eq!(
            msg("decimal(300,2)"),
            "invalid decimal precision in 'decimal(300,2)'"
        );
        assert_eq!(
            msg("decimal(10,y)"),
            "invalid decimal scale in 'decimal(10,y)'"
        );
        assert_eq!(
            msg("decimal(39,0)"),
            "decimal precision must be 1..=38 in 'decimal(39,0)'"
        );
        assert_eq!(
            msg("decimal(10)"),
            "expected decimal(precision, scale), got 'decimal(10)'"
        );
        assert_eq!(
            msg("decimal(1,2,3)"),
            "expected decimal(precision, scale), got 'decimal(1,2,3)'"
        );
        assert_eq!(msg("decimal(10,2"), "unsupported dtype 'decimal(10,2'");
    }

    #[test]
    fn empty_header_is_parse_error() {
        let e = parse_header_names(b"", Dialect::default()).unwrap_err();
        assert_eq!(e.kind, ErrorKind::Parse);
        assert_eq!(e.msg, "CSV header is empty");
    }

    #[test]
    fn non_utf8_header_names_the_field() {
        let e = parse_header_names(b"ok,caf\xe9\n", Dialect::default()).unwrap_err();
        assert_eq!(e.kind, ErrorKind::Parse);
        assert!(
            e.msg.starts_with("CSV header field 1 is not valid UTF-8"),
            "{}",
            e.msg
        );
    }

    #[test]
    fn header_uses_dialect() {
        let d = Dialect {
            delimiter: b';',
            quote: b'\'',
            ..Dialect::default()
        };
        assert_eq!(
            parse_header_names(b"a;'b;c'\n", d).unwrap(),
            names(&["a", "b;c"])
        );
    }

    #[test]
    fn duplicate_listed_column() {
        let c = cols(&[("a", "int64"), ("a", "utf8")]);
        for e in [
            ReadPlan::without_header(&c).unwrap_err(),
            ReadPlan::from_header(&names(&["a"]), &c, None, false).unwrap_err(),
            ReadPlan::from_header(&names(&["a"]), &c, Some("utf8"), false).unwrap_err(),
        ] {
            assert_eq!(e.kind, ErrorKind::Schema);
            assert_eq!(e.msg, "duplicate column 'a' in `columns`");
        }
    }

    #[test]
    fn bad_dtype_in_columns_or_default() {
        let bad = cols(&[("a", "complex")]);
        let h = names(&["a"]);
        for e in [
            ReadPlan::without_header(&bad).unwrap_err(),
            ReadPlan::from_header(&h, &bad, None, false).unwrap_err(),
            ReadPlan::from_header(&h, &bad, Some("utf8"), false).unwrap_err(),
        ] {
            assert_eq!(e.kind, ErrorKind::Config);
            assert_eq!(e.msg, "unsupported dtype 'complex'");
        }
        let e = ReadPlan::from_header(&h, &[], Some("nope"), false).unwrap_err();
        assert_eq!(e.msg, "unsupported dtype 'nope'");
    }

    #[test]
    fn without_header_requires_columns() {
        let e = ReadPlan::without_header(&[]).unwrap_err();
        assert_eq!(e.kind, ErrorKind::Schema);
        assert_eq!(e.msg, "`columns` is required when has_header=False");
    }

    #[test]
    fn without_header_keeps_column_order() {
        let p = ReadPlan::without_header(&cols(&[("b", "large_utf8"), ("a", "int8")])).unwrap();
        assert!(p.projection.is_none() && p.reorder.is_none());
        let t = p.target_schema.fields();
        assert_eq!((t[0].name().as_str(), t[1].name().as_str()), ("b", "a"));
        assert_eq!(t[0].data_type(), &DataType::LargeUtf8);
        // LargeUtf8 is parsed as Utf8 and cast afterwards.
        assert_eq!(p.csv_schema.field(0).data_type(), &DataType::Utf8);
    }

    #[test]
    fn no_output_columns() {
        let e = ReadPlan::from_header(&names(&["a"]), &[], None, true).unwrap_err();
        assert_eq!(e.kind, ErrorKind::Schema);
        assert_eq!(
            e.msg,
            "no output columns: pass `columns` and/or `default_dtype`"
        );
    }

    #[test]
    fn default_dtype_rejects_duplicate_header() {
        let e =
            ReadPlan::from_header(&names(&["a", "b", "a"]), &[], Some("utf8"), true).unwrap_err();
        assert_eq!(e.kind, ErrorKind::Schema);
        assert_eq!(e.msg, "duplicate column 'a' in CSV header");
    }

    #[test]
    fn default_dtype_missing_listed_column() {
        let c = cols(&[("a", "int64"), ("m", "float32")]);
        let e = ReadPlan::from_header(&names(&["a", "b"]), &c, Some("utf8"), true).unwrap_err();
        assert_eq!(e.kind, ErrorKind::Schema);
        assert_eq!(e.msg, "missing required column 'm' in CSV header");
    }

    #[test]
    fn full_reorder_without_extra_columns() {
        let p = ReadPlan::from_header(
            &names(&["b", "a"]),
            &cols(&[("a", "int64"), ("b", "utf8")]),
            None,
            false,
        )
        .unwrap();
        // Every header column is used, so no projection, only a reorder.
        assert_eq!(p.projection, None);
        assert_eq!(p.reorder, Some(vec![1, 0]));
        assert_eq!(p.csv_schema.field(0).data_type(), &DataType::Utf8);
        assert_eq!(p.csv_schema.field(1).data_type(), &DataType::Int64);
    }

    #[test]
    fn header_with_multiline_name_and_bom_free() {
        let d = Dialect::default();
        assert_eq!(
            parse_header_names(b"a,\"b\nc\",d\r\n", d).unwrap(),
            names(&["a", "b\nc", "d"])
        );
    }

    #[test]
    fn exact_match_is_identity() {
        let p = ReadPlan::from_header(
            &names(&["a", "b"]),
            &cols(&[("a", "int64"), ("b", "utf8")]),
            None,
            false,
        )
        .unwrap();
        assert!(p.projection.is_none() && p.reorder.is_none());
    }

    #[test]
    fn reorder_and_projection() {
        let p = ReadPlan::from_header(
            &names(&["x", "b", "a"]),
            &cols(&[("a", "int64"), ("b", "utf8")]),
            None,
            true,
        )
        .unwrap();
        assert_eq!(p.projection, Some(vec![1, 2]));
        assert_eq!(p.reorder, Some(vec![1, 0]));
    }

    #[test]
    fn extra_column_rejected_by_default() {
        let e = ReadPlan::from_header(&names(&["a", "x"]), &cols(&[("a", "int64")]), None, false)
            .unwrap_err();
        assert!(e.msg.contains("unexpected CSV column 'x'"));
    }

    #[test]
    fn missing_column() {
        let e = ReadPlan::from_header(
            &names(&["a"]),
            &cols(&[("a", "int64"), ("m", "float32")]),
            None,
            true,
        )
        .unwrap_err();
        assert!(e.msg.contains("missing required column 'm'"));
    }

    #[test]
    fn split_missing_keeps_order() {
        let (kept, missing) = split_missing(
            &names(&["a", "b", "c"]),
            &cols(&[
                ("c", "int64"),
                ("x", "utf8"),
                ("a", "float32"),
                ("y", "utf8"),
            ]),
        );
        assert_eq!(kept, cols(&[("c", "int64"), ("a", "float32")]));
        assert_eq!(missing, vec!["x".to_string(), "y".to_string()]);
    }

    #[test]
    fn default_dtype_follows_header() {
        let p = ReadPlan::from_header(
            &names(&["id", "f1", "f2"]),
            &cols(&[("id", "category")]),
            Some("float32"),
            false,
        )
        .unwrap();
        let f = p.target_schema.fields();
        assert_eq!(f.len(), 3);
        assert!(matches!(f[0].data_type(), DataType::Dictionary(_, _)));
        assert_eq!(f[2].data_type(), &DataType::Float32);
        assert!(p.projection.is_none() && p.reorder.is_none());
    }

    #[test]
    fn duplicate_header_only_matters_if_used() {
        let p = ReadPlan::from_header(
            &names(&["a", "x", "x"]),
            &cols(&[("a", "int64")]),
            None,
            true,
        );
        assert!(p.is_ok());
        let e = ReadPlan::from_header(&names(&["a", "a"]), &cols(&[("a", "int64")]), None, true)
            .unwrap_err();
        assert!(e.msg.contains("duplicate"));
    }
}
