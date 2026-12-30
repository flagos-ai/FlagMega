# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""An aligned alias offset also requires an aligned arena base."""

import ast
import pytest
from flagmega.compiler.core.codegen.triton import describe_tir_package, render_tir_package
from flagmega.compiler.core.codegen.triton.tests.pipelines.conftest import _AUX_PIPELINE, _PIPELINE, _compile_pipeline_module


@pytest.mark.parametrize("implementation", [_PIPELINE, _AUX_PIPELINE])
def test_shared_arena_base_preserves_all_workspace_alignments(implementation):
    module = _compile_pipeline_module(reusable=False, implementation=implementation)
    package = describe_tir_package(module)
    schedule = package["pipeline_schedule"]
    expected = max(value.alignment_bytes for definition in module.kernel_definitions
                   for value in definition.dispatch.microkernel.shared_workspaces)
    assert expected >= 128
    assert schedule["shared_arena_alignment_bytes"] >= expected
    tree = ast.parse(render_tir_package(package, "unit"))
    arena = next(node.value for node in ast.walk(tree) if isinstance(node, ast.Assign) and any(
        isinstance(value, ast.Name) and value.id == "_flagmega_shared_arena" for value in node.targets))
    assert next(ast.literal_eval(value.value) for value in arena.keywords if value.arg == "alignment_bytes") == schedule["shared_arena_alignment_bytes"]
