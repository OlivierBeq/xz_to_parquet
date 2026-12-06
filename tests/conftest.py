# -*- coding: utf-8 -*-

import lzma
import random
from pathlib import Path

import pytest


def write_xz(path: Path, data: str | bytes, *, encoding: str = "utf-8", **lzma_kwargs) -> Path:
    raw = data.encode(encoding) if isinstance(data, str) else data
    path.write_bytes(lzma.compress(raw, **lzma_kwargs))
    return path


def leftovers(directory: Path) -> list[Path]:
    """Temporary files left behind by a conversion."""
    return sorted(directory.glob("*.tmp"))


def make_wide_csv(n_rows: int, n_cols: int, seed: int = 0) -> str:
    rng = random.Random(seed)
    header = "id," + ",".join(f"c{i}" for i in range(n_cols))
    lines = [header]
    for r in range(n_rows):
        vals = [f"{rng.uniform(-1e3, 1e3):.4f}" for _ in range(n_cols)]
        lines.append(f"g{r % 7}," + ",".join(vals))
    return "\n".join(lines) + "\n"


@pytest.fixture
def xz_writer(tmp_path: Path):
    def _write(name: str, data: str | bytes, **kwargs) -> Path:
        return write_xz(tmp_path / name, data, **kwargs)

    return _write
