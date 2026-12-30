# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise the portable GGUF capability contract without a GPU."""

import ast

import pytest

from flagmega import ir as fm
from flagmega.compiler.core.codegen.triton import render_triton_package
from flagmega.compiler import Compiler
from flagmega.ir.formats.block_formats import require_block_format_trait
from flagmega.compiler.core.options import CompileOptions


AMD = "amd-gfx1100"
NVIDIA_INSTRUCTIONS = (
    "redux.sync", "shfl.sync", "dp4a", "fma.rn.ftz",
    "tanh.approx", "div.approx.ftz", "rcp.approx.ftz", "prefetch.global.L2", "tl.float8e4nv",
)


def assert_rdna_source(source):
    assert not {instruction for instruction in NVIDIA_INSTRUCTIONS if instruction in source}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "inline_asm_elementwise":
            assert isinstance(node.args[0], ast.Constant)
            assert node.args[0].value.split()[0] in {"v_perm_b32", "v_readfirstlane_b32"}


@pytest.mark.parametrize("encoding", ("IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0"))
def test_gguf_uses_portable_packed_matmul(tmp_path, encoding):
    from flagmega.ir.ops.core import construction_scope

    k, n = 1024, 32
    trait = require_block_format_trait(encoding)
    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    x = builder.var("x", fm.tensor_type("float32", (1, k)))
    weight = builder.var("weight", fm.tensor_type("uint8", (n, trait.row_bytes(k))))
    with construction_scope(builder):
        packed = fm.F.tensors.quantize(weight, encoding=encoding.lower(), native_encoding=encoding,
                                       logical_dtype="float32", logical_width=k)
        y = fm.F.math.matmul(x, packed, transpose_b=True, name="projection")
    builder.function("main", (x, weight), (y,))
    compiler = Compiler(CompileOptions(target=AMD))
    proposed = compiler.compile(builder.build(entry="main"), stop_after="fuse-regions").module
    point = next(point for point in proposed.selection_points if point.owner == "projection")
    assert proposed.selection_map[point.id].candidate_id == "tir.quantized_matmul.portable"
    assert not any(candidate.facts.get("requires") for candidate in point.candidates)
    from flagmega.compiler.core.codegen.triton.tests._program_sources import program_source_paths

    final = compiler.compile(proposed).module
    package = render_triton_package(final, tmp_path)
    paths = program_source_paths(tmp_path, package)
    assert paths
    for path in paths:
        source = path.read_text()
        compile(source, str(path), "exec")
        assert_rdna_source(source)
