# Copyright (c) 2026 FlagMega Contributors.
# SPDX-License-Identifier: Apache-2.0

import shutil

import pytest

import flagmega.codegen.cpp.build


def test_compiler_path(monkeypatch):
    cxx = shutil.which("c++")
    if cxx is None:
        pytest.skip("c++ not found")
    monkeypatch.setenv("FLAGMEGA_CPU_CXX", "c++")
    actual = str(
        flagmega.codegen.cpp.build.resolve_toolchain("cpu-aarch64").compiler
    )
    assert actual == cxx and actual.startswith("/")
