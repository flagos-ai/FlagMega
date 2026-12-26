# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast

import pytest

from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry


@pytest.mark.parametrize("family", ["q8_1_prepare", "iq4_q8_glu", "iq4_q8_interleaved", "iq4_q8_projection"])
def test_retained_iq4_template_imports_resolve(family):
    variant = "q8_r003_v2"
    pointers = ("q8", "weight0", "weight1", "out0", "out1")
    call = dict(
        family=family, variant=variant, symbol="test_kernel", pointers=pointers,
        signature=", ".join(pointers), constexprs={"ROWS": 2},
    )
    rendered = TritonTemplateRegistry().render_kernel(
        KernelTemplateSpec(family, variant), {"render_calls": [call]},
    )
    tree = ast.parse(rendered.source, filename=rendered.template)
    assert [node.name for node in tree.body if isinstance(node, ast.FunctionDef)] == ["test_kernel"]
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)]
    assert imports
    exec(compile(ast.Module(body=imports, type_ignores=[]), rendered.template, "exec"), {})
