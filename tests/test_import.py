# -*- coding: utf-8 -*-

import xz_to_parquet


def test_version():
    assert isinstance(xz_to_parquet.__version__, str)


def test_build_info():
    info = xz_to_parquet.build_info()
    assert info["version"] == xz_to_parquet.__version__
    assert info["allocator"] in ("mimalloc", "system")
    assert isinstance(info["target_features"], list)
