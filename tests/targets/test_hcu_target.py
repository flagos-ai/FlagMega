# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""HCU pure-Triton POC target: register, filter catalog, reach propose-tir."""

from flagmega import ir as fm
from flagmega.compiler import Compiler
from flagmega.options import CompileOptions
from flagmega.targets import get_target, target_names


def _bf16_matmul_module() -> fm.IRModule:
    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    value_type = fm.tensor_type("bfloat16", (1, 128))
    weight_type = fm.tensor_type("bfloat16", (128, 128))
    value = builder.var("value", value_type, id="value")
    weight = builder.weight("weight", weight_type, source="memory", key="weight", id="weight")
    projection = builder.call(
        "math.matmul",
        (value, weight),
        value_type,
        id="projection",
        attrs={"transpose_a": False, "transpose_b": True},
    )
    builder.function("main", (value,), (projection,))
    return builder.build(entry="main")


def test_hcu_target_registered():
    assert "hcu" in target_names()


def test_hcu_catalog_follows_capability_and_caps():
    target = get_target("hcu")
    model = target.triton_implementation_model
    assert model.implementations
    assert all(target.capability.supports(impl.requires) for impl in model.implementations)
    assert all(not impl.facts.get("internal_grid_barriers") for impl in model.implementations)
    assert any(impl.id == "tir.greedy_sample.local_argmax" for impl in model.implementations)
    for impl in model.implementations:
        warps = impl.parameters.get("compute_num_warps")
        if warps is not None:
            assert warps <= 4
        for key, limit in (("vocab_tile", 32), ("elements_per_program", 16), ("token_tile", 16)):
            value = impl.parameters.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                assert value <= limit, (impl.id, key, value)


def test_hcu_bf16_matmul_reaches_propose_tir():
    module = Compiler(CompileOptions(target="hcu")).compile(
        _bf16_matmul_module(), stop_after="propose-tir"
    ).module
    assert module.stage == "selected_tir_variants"
    assert module.selection_points
    for point in module.selection_points:
        assert point.candidates
