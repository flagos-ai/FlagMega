# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
from dataclasses import replace

import pytest

from flagmega import ir
from flagmega.compiler.core.codegen.triton.program_emitter import ExecutionProgram, GridAxis, KernelLaunch, emit_program
from flagmega.compiler.core.codegen.triton.scheduler import NumericalFidelity, ScheduleConfig, TritonScheduler
from flagmega.compiler.core.codegen.triton.synthesizer import synthesize_fused_region
from flagmega.compiler.core.codegen.triton.traits.quant_dequant import quant_dequant_trait
from flagmega.contracts.hardware_model import CostCalibration
from flagmega.ir.core.region import InlineRegion, Region
from flagmega.compiler.core.passes.schedule.solver import ScheduleProblem
from flagmega.compiler.core.targets.hardware_model import load_hardware_model


@pytest.mark.parametrize("target", ["nvidia-sm120", "nvidia-sm90", "amd-gfx1151", "ascend-910"])
@pytest.mark.parametrize("n,k", [(2560, 6912), (3584, 9216)])
def test_unseen_ragged_projection(target, n, k):
    scheduler = TritonScheduler(load_hardware_model(target))
    for tokens in (1, 3, 17, 65, 137):
        problem = ScheduleProblem("matmul", tokens=tokens, n=n, k=k)
        config, score = scheduler.solve(problem, fidelity=NumericalFidelity(exact_k_order=True))
        assert score.feasible and score.total_us >= score.roofline_us > 0
        assert config.split_k == 1
        assert config.fidelity.exact_k_order
        assert ScheduleConfig.from_data(config.to_data()) == config
        assert scheduler.evaluate(problem, config) == score


def test_scheduler_filters_numerical_fidelity_and_applies_calibration():
    hw = load_hardware_model("nvidia-sm90")
    scheduler = TritonScheduler(hw, CostCalibration(launch_overhead_us=4, dependent_launch_overhead_us=1))
    problem = ScheduleProblem("matmul", n=2560, k=6912, fusion_role="matmul_epilogue")
    ordered = ScheduleConfig("ordered_reduction", 1, 32, 32, fidelity=NumericalFidelity(exact_k_order=True))
    pdl = replace(ordered, use_pdl=True)
    lossy = replace(pdl, fidelity=NumericalFidelity(exact_k_order=True, lossy_act_quant=True))
    low_precision = replace(pdl, fidelity=NumericalFidelity(exact_k_order=True, fp32_accum=False))
    split = replace(pdl, split_k=2)
    strict = NumericalFidelity.for_rounding("exact")

    assert scheduler.solve(problem, [lossy, low_precision, split, ordered, pdl], fidelity=strict)[0] == pdl
    assert scheduler.evaluate(problem, ordered).launch_overhead_us == 4
    assert scheduler.evaluate(problem, pdl).launch_overhead_us == 1
    for disallowed in (lossy, low_precision, split):
        assert not scheduler.evaluate(problem, disallowed, fidelity=strict).feasible
    assert scheduler.evaluate(problem, lossy, fidelity=NumericalFidelity.for_rounding("relaxed")).feasible
    assert scheduler.solve(problem, [ordered, pdl], allow_pdl=False)[0] == ordered


def _region(pattern, tokens):
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    shape = ir.tensor_type("float32", (tokens, 96))
    x = builder.var("x", shape, id="x")
    operand_type = {
        "matmul_epilogue": ir.tensor_type("float32", (96, 96)),
        "norm_quant": ir.tensor_type("float32", (96,)),
        "elementwise_chain": shape,
    }[pattern]
    w = builder.var("w", operand_type, id="w")

    def call(op, inputs, attrs):
        prepared = ir.get_definition(op).prepare(inputs, attrs)
        return builder.call(op, inputs, prepared.result_type, attrs=prepared.attrs)

    if pattern == "matmul_epilogue":
        matmul = call("math.matmul", (x, w), {"transpose_b": True})
        y = call("math.silu", (matmul,), {})
    elif pattern == "norm_quant":
        rms = call("nn.rms_norm", (x, w), {"epsilon": 1e-5, "weight_bias": 0.0})
        y = call("tensors.quantize", (rms,), {"encoding": "q8_1"})
    else:
        added = call("math.add", (x, w), {})
        y = call("math.mul", (added, added), {})
    scope = Region("body", (x.id, w.id), (y.id,))
    builder.function("body", (x, w), (y,))
    block = InlineRegion(scope, builder.build(entry="body").nodes)
    return call("builtin.fused_region", (x, w), {"region": block, "pattern": pattern})


@pytest.mark.parametrize(("pattern", "expected"), [
    ("matmul_epilogue", ("acc + a", "tl.sigmoid", "row < dim_tokens")),
    ("norm_quant", ("tl.rsqrt", "tl.int8", "live_group")),
    ("elementwise_chain", ("value_0 + value_1", "value_2 * value_2", "col < 96")),
])
def test_synthesizer_consumes_fused_region_ssa(pattern, expected):
    node = _region(pattern, ir.DimVar("tokens", 1, 137))
    algorithm = "ordered_reduction" if pattern == "matmul_epilogue" else "pointwise"
    fidelity = NumericalFidelity(exact_k_order=pattern == "matmul_epilogue")
    config = ScheduleConfig(algorithm, 2, 32, 32, fidelity=fidelity)
    result = synthesize_fused_region(node, config)
    ast.parse(result.source)
    assert result.launch.arguments == ("arg_0", "arg_1", "output", "dim_tokens")
    assert result.launch.grid[0] == GridAxis("dim_tokens", 2 if pattern == "matmul_epilogue" else 1)
    assert all(fragment in result.source for fragment in expected)
    assert result.launch.enable_fp_fusion is False


@pytest.mark.parametrize("encoding", ["q4_0", "q4_k", "q5_k", "q6_k", "iq4_xs", "q8_1", "nvfp4", "block_fp8", "int4"])
def test_quant_dequant_trait_is_ast_valid(encoding):
    trait = quant_dequant_trait(encoding)
    assert ast.parse(trait.definition()).body[0].name == trait.helper
    assert trait.load("weights", "row", "k", "mask", 256).startswith(trait.helper)


class _RecordedKernel:
    def __init__(self, name, launches):
        self.name = name
        self.launches = launches

    def __getitem__(self, grid):
        return lambda *arguments, **options: self.launches.append((self.name, grid, arguments, options))


@pytest.mark.parametrize("mode", ["sequential", "pdl_chained", "persistent_megakernel"])
def test_execution_program_round_trip_and_launch(mode):
    hardware = load_hardware_model("nvidia-sm90")
    hardware = replace(hardware, features=hardware.features | {"cooperative_grid"})
    if mode == "sequential":
        kernels = (KernelLaunch("first", ("output",), (GridAxis("dim_tokens", 16),)),)
    elif mode == "pdl_chained":
        kernels = (
            KernelLaunch("first", ("output",), (GridAxis(2),), releases_successor=True),
            KernelLaunch("second", ("output",), (GridAxis(3),), waits_for_predecessor=True),
        )
    else:
        kernels = (KernelLaunch("first", ("output",), (GridAxis(2),), persistent=True),)
    program = ExecutionProgram(mode, ("output", "dim_tokens"), kernels, (1, 1) if kernels[0].persistent else None)
    launches = []
    env = {kernel.kernel: _RecordedKernel(kernel.kernel, launches) for kernel in kernels}
    assert ExecutionProgram.from_data(program.to_data()) == program
    exec(emit_program(program, hardware), env)
    env["launch"]("buffer", 17)

    assert [launch[0] for launch in launches] == [kernel.kernel for kernel in kernels]
    assert launches[0][1:3] == ((2,), ("buffer",))
    if mode == "sequential":
        env["launch"]("buffer", 0)
        assert len(launches) == 1
    elif mode == "pdl_chained":
        assert launches[1][3]["launch_pdl"] is True
        with pytest.raises(ValueError, match="does not support dependent launches"):
            emit_program(program, load_hardware_model("amd-gfx1151"))
    else:
        assert launches[0][3]["launch_cooperative_grid"] is True
        with pytest.raises(ValueError, match="single-token bucket"):
            replace(program, token_bounds=(1, 3))
