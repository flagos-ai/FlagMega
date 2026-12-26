# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast

import pytest

from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
from flagmega.targets.nvidia.sm120.target import NvidiaSm120Machine


@pytest.mark.parametrize("variant", ("add", "div", "mul", "cast", "silu", "sigmoid", "exp"))
def test_elementwise_variants_share_a_source_template(variant):
    registry = TritonTemplateRegistry()
    spec = KernelTemplateSpec("elementwise", variant, "nvidia", "sm120")
    rendered = registry.render_kernel(spec, {"elementwise_block": 128})
    assert not (registry.root / rendered.template).is_file()
    assert (registry.root / "families/templates/elementwise.py.jinja").is_file()
    tree = ast.parse(rendered.source)
    assert [fn.name for fn in tree.body if isinstance(fn, ast.FunctionDef)] == [
        "_flagmega_elementwise_packed_offsets",
        f"_flagmega_elementwise_{variant}",
    ]
    assert "tl.arange(0, 128)" in rendered.source


def test_sm120_qkv_default_keeps_register_headroom_and_the_packed_k_layout():
    model = NvidiaSm120Machine().triton_implementation_model()
    legacy = model.implementation("tir.qkv_parallel_linear.packed_fused_gemv_tn256")
    bounded = model.implementation("tir.qkv_parallel_linear.packed_layout_gemv_bounded")
    assert legacy.parameters["tile_n"] == 256
    assert bounded.parameters == {**legacy.parameters, "tile_n": 128}
    assert bounded.contract == legacy.contract
    assert model.choose_default("qkv_parallel_linear", (legacy.id, bounded.id)) == bounded.id
