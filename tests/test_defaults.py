# -*- coding: utf-8 -*-

"""Defaults derived from the machine: memory, CPU count, threads."""

import ctypes
import os
import sys

import pytest

from xz_to_parquet import _api


@pytest.mark.skipif(not hasattr(os, "sysconf"), reason="POSIX only")
def test_total_memory_on_posix():
    assert _api._total_memory() == os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def test_total_memory_on_windows(monkeypatch):
    class Kernel32:
        @staticmethod
        def GlobalMemoryStatusEx(ref):  # noqa: N802 - Windows API name
            ref._obj.ullTotalPhys = 16 << 30
            return 1

    class WinDLL:
        kernel32 = Kernel32

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", WinDLL, raising=False)
    assert _api._total_memory() == 16 << 30


def test_total_memory_falls_back_to_8_gib(monkeypatch):
    def fail(name):
        raise OSError(name)

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "sysconf", fail, raising=False)
    assert _api._total_memory() == 8 << 30


def test_cpu_count_without_affinity(monkeypatch):
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 6)
    assert _api._cpu_count() == 6
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert _api._cpu_count() == 1


def test_thread_and_memory_defaults(monkeypatch):
    assert _api._auto_threads(32) == 29
    assert _api._auto_threads(2) == 1
    monkeypatch.setattr(_api, "_total_memory", lambda: 64 << 30)
    assert _api._auto_parse_memory_mb() == 0.10 * 64 * 1024
    assert _api._auto_parse_memory_mb(memory_share=0.01) == 256.0
    assert _api._auto_encode_row_groups(512) == 8
    assert _api._auto_encode_row_groups(512, memory_share=0.1) == 2
    assert _api._auto_encode_row_groups(0) == 2
