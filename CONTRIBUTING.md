# Contributing to xz_to_parquet

Bug reports, files that convert wrongly, and pull requests are welcome.

## How the code is organised

This is a mixed Rust/Python project built with [maturin](https://www.maturin.rs):

- `src/`: the Rust core and the PyO3 bindings (`src/python.rs`).
  - `decode.rs`: opens the compressed file and decompresses it.
  - `splitter.rs`: cuts the CSV text into record-aligned chunks.
  - `parse.rs`: parses chunks into Arrow batches.
  - `write.rs`: Parquet writer settings and column encoding.
  - `pipeline.rs`: the threads, channels and row-group assembly.
  - `schema.rs`: dtypes and the header.
- `python/xz_to_parquet/`: the Python API (`convert`, `convert_many`, `inspect_header`, dtype normalisation).
- `tests/`: the Python test suite. The Rust unit tests are next to the code they test.
- `scripts/smoke_test.py`: a standard-library-only check of an installed package, used by the release workflow.

## Setting up

You need Rust 1.89 or newer and Python 3.11 or newer.

```bash
git clone https://github.com/OlivierBeq/xz_to_parquet
cd xz_to_parquet
python -m venv .venv && . .venv/bin/activate
pip install maturin tox
maturin develop --release
pip install -e ".[testing]"
```

## Before opening a pull request

```bash
tox -e rust      # cargo fmt --check, clippy (warnings are errors), Rust unit tests
tox -e ruff      # Python lint
tox -e pyroma    # packaging metadata
tox -e tests     # builds the extension, then runs the Python tests (coverage must reach 95%)
```

`tox` alone runs them all. The Rust unit tests run without the Python bindings
(`cargo test --no-default-features --features mimalloc`), so they need no libpython.

Both test suites must cover at least 95% of the lines of their code. The Python tests measure it
themselves (`tox -e tests`). For the Rust tests, install
[cargo-llvm-cov](https://github.com/taiki-e/cargo-llvm-cov) and run:

```bash
cargo llvm-cov --no-default-features --features mimalloc --fail-under-lines 95
```

The Python bindings (`src/python.rs`) are only compiled into the Python extension, so they are
tested by the Python tests and are not part of the Rust measurement.

- New behaviour needs a test.
- A change to the pipeline must not make conversions slower. Time a few real files before and after, and give
  the numbers in the pull request.

## Publishing a release

1. Set the new `version` in `Cargo.toml`. It is the only place the version is written: the Python package and
   `xz_to_parquet.__version__` take it from there. Run `cargo check` so that `Cargo.lock` follows; the release
   is built with `--locked`.
2. Publish a GitHub release whose tag is `v` followed by that version, such as `v0.2.0`. The `Release` workflow:
   - checks that the tag matches the version;
   - builds the wheels and the source distribution, and checks the wheel tags;
   - installs each wheel on its own platform and runs the tests, and installs from the source distribution;
   - publishes to PyPI through trusted publishing (the `pypi` environment), then attaches the files to the
     GitHub release and checks that `pip install` from PyPI works.

The workflow can also be started by hand (`workflow_dispatch`): it then builds and tests without publishing.
