# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega import ir as fm
from flagmega.compiler.core.rewrite import pattern_match as pm
from flagmega.ir.ops.math.matmul import MatMul


class ProjectionPatternModule(fm.Module):

    def forward(self):
        value = self.input("value", fm.tensor_type("bfloat16", (1, 32)))
        weight = self.weight("weight", fm.tensor_type("bfloat16", (64, 32)), source="memory", key="weight")
        projection = fm.F.math.matmul(value, weight, transpose_b=True, name="projection")
        none = fm.F.builtin.none(name="none")
        pair = fm.F.builtin.tuple(projection, none, name="pair")
        self.function("main", (value,), (pair,))


def test_projection_pattern_uses_named_parameter_info():
    module = ProjectionPatternModule(dialect="high_level", stage="imported", entry="main").build()
    weight = pm.wildcard("weight")
    pattern = pm.F.math.is_matmul(rhs=weight, transpose_b=True, call_name="projection")
    match = pm.try_match_root(module.node_map["projection"], pattern, module)
    assert match is not None
    assert match["weight"].id == module.node_map["projection"].inputs[1]
    assert pattern[MatMul.rhs] is weight


def test_none_and_variadic_tuple_patterns_are_first_class():
    module = ProjectionPatternModule(dialect="high_level", stage="imported", entry="main").build()
    none = pm.F.builtin.is_none(call_name="none")
    pattern = pm.F.builtin.is_tuple(pm.wildcard("projection"), none)
    match = pm.try_match_root(module.node_map["pair"], pattern, module)
    assert match is not None
    assert match["projection"].id == "projection"
    assert match["none"].id == "none"
