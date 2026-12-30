# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tile expressions inline within, not across, an op's role boundary."""

import ast

import pytest

from flagmega.compiler.core.codegen.triton.tir_package import describe_tir_package, render_tir_package

from flagmega.compiler.core.codegen.triton.tests.pipelines.conftest import _AUX_PIPELINE, _PIPELINE, _compile_pipeline_module


@pytest.mark.parametrize("implementation", [_PIPELINE, _AUX_PIPELINE])
def test_tile_helper_inline_and_op_roles_noinline(implementation):
    module = _compile_pipeline_module(reusable=False, implementation=implementation)
    package = describe_tir_package(module)
    tree = ast.parse(render_tir_package(package, "unit"))
    definitions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    for role in ("producer", "consumer"):
        operation, = (node for name, node in definitions.items() if name.endswith(f"_projection__{role}"))
        driver = definitions[f"flagmega_main__{role}"]
        assert ast.unparse(operation.decorator_list[0]) == "triton.jit(noinline=True)"
        assert ast.unparse(driver.decorator_list[0]) == "triton.jit"
        assert any(isinstance(node, ast.Call) and ast.unparse(node.func) == operation.name
                   for node in ast.walk(driver))
