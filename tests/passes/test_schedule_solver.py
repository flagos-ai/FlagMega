# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from flagmega.contracts.hardware_model import CostCalibration, MemoryTierSpec
from flagmega.passes.schedule import ScheduleCandidate, ScheduleProblem, ScheduleSolver
from flagmega.targets.core.hardware_model import load_hardware_model


@pytest.mark.parametrize("target", [
    "nvidia-sm120", "nvidia-sm90", "amd-gfx1151", "hexagon-v81", "spacemit-k3", "cpu-aarch64",
])
@pytest.mark.parametrize("n,k", [(2560, 6912), (3584, 9216)])
def test_solver_ranks_unseen_ragged_shapes(target, n, k):
    solver = ScheduleSolver(load_hardware_model(target))
    for tokens in (1, 3, 17, 65, 137):
        problem = ScheduleProblem("matmul", m=tokens, n=n, k=k)
        candidate, score = solver.solve(problem)
        assert score == solver.evaluate(problem, candidate)
        assert score.feasible and score.total_us >= score.roofline_us > 0
        assert 0 < score.wave_efficiency <= 1
        assert 0 < score.occupancy <= 1
        assert score.total_us <= min(
            solver.evaluate(problem, other).total_us for other in solver.candidates(problem)
        )


def test_resources_cache_and_launch_calibration():
    hardware = load_hardware_model("nvidia-sm90")
    problem = ScheduleProblem("matmul", m=65, n=1024, k=512, alignment=16)
    candidate = ScheduleCandidate(16, 32, 32, num_warps=4, vector_width=4)
    solver = ScheduleSolver(hardware, CostCalibration(launch_overhead_us=3))
    baseline = solver.evaluate(problem, candidate)
    assert baseline.feasible and baseline.launch_overhead_us == 3
    assert not solver.evaluate(problem, replace(candidate, num_warps=128)).feasible
    assert not solver.evaluate(problem, replace(candidate, num_stages=128)).feasible
    assert not solver.evaluate(problem, replace(candidate, vector_width=3)).feasible
    assert solver.evaluate(problem, replace(candidate, split_k=2)).launch_overhead_us == 6
    cached = ScheduleSolver(replace(hardware, memory_hierarchy=(
        *hardware.memory_hierarchy, MemoryTierSpec("l2", 1 << 25, 10_000, 64),
    )), solver.calibration).evaluate(problem, candidate)
    assert cached.l2_penalty < baseline.l2_penalty
    assert cached.roofline_us <= baseline.roofline_us
    epilogue = replace(problem, fusion_role="matmul_epilogue", fused_ops=2, intermediate_bytes=4096)
    assert solver.evaluate(epilogue, candidate).launch_overhead_us == 3
    assert solver.evaluate(epilogue, candidate).roofline_us <= baseline.roofline_us


def test_attention_problem_and_unsupported_encodings():
    solver = ScheduleSolver(load_hardware_model("amd-gfx1151"))
    problem = ScheduleProblem("paged_attention", tokens=17, heads=6, head_dim=80, n=137)
    candidate, score = solver.solve(problem)
    assert score.feasible and candidate.split_k == 1 and not candidate.use_pdl
    assert not solver.evaluate(replace(problem, weight_encoding="nvfp4"), candidate).feasible


def test_register_pressure_and_calibrated_dependent_launch():
    hardware = load_hardware_model("nvidia-sm90")
    problem = ScheduleProblem("matmul", m=17, n=256, k=128, fusion_role="matmul_epilogue")
    direct = ScheduleCandidate(16, 32, 16, num_warps=4)
    dependent = replace(direct, use_pdl=True)
    solver = ScheduleSolver(hardware, CostCalibration(launch_overhead_us=3, dependent_launch_overhead_us=1))
    winner, score = solver.solve(problem, (direct, dependent))
    assert winner == dependent
    assert score.total_us == solver.evaluate(problem, direct).total_us - 2
    limited = replace(hardware, compute=replace(hardware.compute, registers_per_unit=128))
    assert not ScheduleSolver(limited).evaluate(problem, direct).feasible


def test_quantized_reduction_tiles_respect_the_encoding_group():
    solver = ScheduleSolver(load_hardware_model("hexagon-v81"))
    problem = ScheduleProblem("matmul", m=3, n=2560, k=6912, weight_encoding="q4_0")
    candidate, score = solver.solve(problem)
    assert score.feasible and candidate.tile_k % problem.reduction_group == 0
    assert not solver.evaluate(problem, replace(candidate, tile_k=problem.reduction_group - 1)).feasible
