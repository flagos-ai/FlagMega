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


@pytest.mark.parametrize(("platform", "architecture", "expected_module", "helper_source_module", "helper"), [
    (
        "amd",
        "gfx1151",
        "flagmega.compiler.ops.embedding.codegen.triton.kernels.platforms.amd.dequant",
        "flagmega.compiler.ops.embedding.codegen.triton.kernels.platforms.amd.dequant",
        "_flagmega_amd_iq4_nl_lookup",
    ),
    (
        "nvidia",
        "sm120",
        "flagmega.compiler.ops.embedding.codegen.triton.kernels.platforms.nvidia.dequant",
        "flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.common.iq4_codebook",
        "prmt.b32",
    ),
    (
        "ascend",
        "c220",
        "flagmega.compiler.ops.embedding.codegen.triton.kernels.portable.dequant",
        "flagmega.compiler.ops.embedding.codegen.triton.kernels.portable.dequant",
        "scale_high_lo",
    ),
])
def test_embedding_platforms_share_the_row_and_format_loads(
    platform, architecture, expected_module, helper_source_module, helper,
):
    import importlib
    import inspect

    registry = TritonTemplateRegistry()
    spec = KernelTemplateSpec("embedding", "decode", platform, architecture)
    result = registry.render_kernel(spec, {"mesh_size": 1})
    assert result.template == "kernels/embedding/embedding/decode.py.jinja"
    assert f"from {expected_module} import iq4_xs_embedding as _flagmega_iq4_xs_embedding" in result.source
    helper_source = inspect.getsource(importlib.import_module(helper_source_module))
    assert helper in helper_source
    tree = ast.parse(result.source)
    bound_names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            bound_names.update(alias.asname or alias.name for alias in node.names)
    assert {"_flagmega_embedding", "_flagmega_iq4_xs_embedding", "_flagmega_q8_0_embedding"} <= bound_names
