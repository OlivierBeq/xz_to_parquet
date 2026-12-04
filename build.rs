//! Records how the extension was built so `xz_to_parquet.build_info()` can report it.

fn main() {
    println!("cargo:rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    println!("cargo:rerun-if-env-changed=RUSTFLAGS");

    let rustflags = std::env::var("CARGO_ENCODED_RUSTFLAGS")
        .map(|f| f.split('\x1f').collect::<Vec<_>>().join(" "))
        .unwrap_or_default();
    let compact = rustflags.replace(' ', "");
    let mode = if compact.contains("target-cpu=native") {
        "native"
    } else if compact.contains("target-cpu=") {
        "custom"
    } else {
        "portable"
    };
    let profile = std::env::var("PROFILE").unwrap_or_default();

    println!("cargo:rustc-env=XZ_PARQUET_BUILD_MODE={mode}");
    println!("cargo:rustc-env=XZ_PARQUET_RUSTFLAGS={rustflags}");
    println!("cargo:rustc-env=XZ_PARQUET_PROFILE={profile}");
}
