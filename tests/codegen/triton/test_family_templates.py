# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast

import pytest

from flagmega.compiler.core.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry


@pytest.mark.parametrize("variant", ("add", "div", "mul", "cast", "silu", "sigmoid", "exp"))
def test_elementwise_variants_share_a_source_template(variant):
    registry = TritonTemplateRegistry()
    spec = KernelTemplateSpec("elementwise", variant, "nvidia", "sm120")
    rendered = registry.render_kernel(spec, {"elementwise_block": 128})
    assert not (registry.root / rendered.template).is_file()
    assert (
        registry.root.parents[2]
        / "ops/elementwise/codegen/triton/templates/_synthesized/elementwise.py.jinja"
    ).is_file()
    tree = ast.parse(rendered.source)
    assert [fn.name for fn in tree.body if isinstance(fn, ast.FunctionDef)] == [
        "_flagmega_elementwise_packed_offsets",
        f"_flagmega_elementwise_{variant}",
    ]
    assert "tl.arange(0, 128)" in rendered.source


@pytest.mark.parametrize(("platform", "architecture", "helper"), [
    ("amd", "gfx1151", "_flagmega_amd_iq4_nl_lookup"),
    ("nvidia", "sm120", "prmt.b32"),
    ("ascend", "c220", "scale_high_lo"),
])
def test_embedding_platforms_share_the_row_and_format_loads(platform, architecture, helper):
    registry = TritonTemplateRegistry()
    spec = KernelTemplateSpec("embedding", "decode", platform, architecture)
    result = registry.render_kernel(spec, {"mesh_size": 1})
    assert result.template == "kernels/embedding/embedding/decode.py.jinja"
    assert helper in result.source
    definitions = {node.name for node in ast.parse(result.source).body if isinstance(node, ast.FunctionDef)}
    assert {"_flagmega_embedding", "_flagmega_iq4_xs_embedding", "_flagmega_q8_0_embedding"} <= definitions
