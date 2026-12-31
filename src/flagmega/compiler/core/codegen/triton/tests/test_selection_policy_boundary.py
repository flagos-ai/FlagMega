# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega import ir as fm
from flagmega.compiler.core.codegen.triton.selection import TritonTirSelectionPolicy
from flagmega.compiler.targets import NvidiaSm90Target


def _silu_module() -> fm.IRModule:
    builder = fm.IRBuilder(dialect="high_level", stage="distribute")
    kind = fm.tensor_type("float32", (16,))
    lhs = builder.var("lhs", kind, id="lhs")
    result = builder.call("math.silu", (lhs,), kind, id="result")
    builder.function("main", (lhs,), (result,))
    return builder.build(entry="main")


def test_triton_selector_receives_target_workspace_policy_by_injection():
    calls = []

    def annotate(node, candidates, module, *, mesh_hierarchy):
        calls.append((node.id, mesh_hierarchy))
        return candidates

    target = NvidiaSm90Target(tir_selection_policy=TritonTirSelectionPolicy(annotate))
    target.tir_selection_policy.propose(_silu_module(), target)

    assert calls == [("result", (8, 16))]
