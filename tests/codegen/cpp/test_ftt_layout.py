# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from flagmega.compiler.core.codegen.cpp.build import FTT_INCLUDE_DIR


def test_native_headers_belong_to_their_architecture():
    ftt = Path(FTT_INCLUDE_DIR) / "ftt"
    cpu = ftt / "arch" / "cpu"
    assert (cpu / "ukernels_neon.h").is_file()
    assert (cpu / "ukernels_i8mm.h").is_file()
    assert not (ftt / "ukernels" / "u_quant_neon.h").exists()
    assert not (ftt / "ukernels" / "u_quant_i8mm.h").exists()
    assert not (ftt / "detail" / "k3_binding_cache.h").exists()
    assert not (ftt / "arch" / "hexagon" / "map_window.h").exists()


def test_cpp_root_keeps_build_and_layout_helpers_in_subpackages():
    cpp = Path(FTT_INCLUDE_DIR).parents[1]
    assert len(list(cpp.glob("*.py"))) <= 16


def test_vendor_plugins_fit_ftt_v2_header_budgets():
    arch = Path(FTT_INCLUDE_DIR) / "ftt" / "arch"
    for vendor, budget in (("hexagon", 4500), ("spacemit", 3000)):
        headers = {path.name: len(path.read_text().splitlines()) for path in (arch / vendor).glob("*.h")}
        assert headers
        assert max(headers.values()) <= 600, headers
        assert sum(headers.values()) <= budget, headers
