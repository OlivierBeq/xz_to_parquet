//! `xz_to_parquet`: streaming conversion of XZ/LZMA-compressed CSV files to ZSTD Parquet.
//!
//! The pure-Rust core (`pipeline`, `splitter`, `schema`, `parse`, `write`, `decode`) has no Python
//! dependency; the PyO3 bindings live in `python` (feature `python`, on by default).

#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

pub mod decode;
pub mod error;
pub mod parse;
pub mod pipeline;
pub mod schema;
pub mod splitter;
pub mod write;

#[cfg(feature = "python")]
mod python;

/// CPU features this binary was compiled to require (via `-C target-cpu=...`), and those of
/// them missing on the running CPU.
pub fn cpu_features() -> (Vec<&'static str>, Vec<&'static str>) {
    #[allow(unused_mut)]
    let mut compiled: Vec<&'static str> = Vec::new();
    #[allow(unused_mut)]
    let mut missing: Vec<&'static str> = Vec::new();

    #[cfg(target_arch = "x86_64")]
    {
        macro_rules! check {
            ($($f:tt),*) => {$(
                if cfg!(target_feature = $f) {
                    compiled.push($f);
                    if !std::arch::is_x86_feature_detected!($f) {
                        missing.push($f);
                    }
                }
            )*};
        }
        check!(
            "sse4.2", "popcnt", "avx", "avx2", "fma", "bmi1", "bmi2", "lzcnt", "avx512f",
            "avx512bw", "avx512vl"
        );
    }
    #[cfg(target_arch = "aarch64")]
    {
        macro_rules! check {
            ($($f:tt),*) => {$(
                if cfg!(target_feature = $f) {
                    compiled.push($f);
                    if !std::arch::is_aarch64_feature_detected!($f) {
                        missing.push($f);
                    }
                }
            )*};
        }
        check!("neon", "crc", "aes", "sha2", "sve", "sve2");
    }
    (compiled, missing)
}

#[cfg(test)]
mod tests {
    #[test]
    fn no_compiled_cpu_feature_is_missing() {
        // This test binary is running, so the CPU has every feature it was compiled for.
        let (compiled, missing) = super::cpu_features();
        assert!(
            missing.is_empty(),
            "compiled for {compiled:?}, missing {missing:?}"
        );
    }
}
