# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from flagmega.compiler.core.codegen.triton.scheduler import NumericalFidelity, TritonScheduler, score_catalog_op
from flagmega.contracts.hardware_model import CostCalibration, MemoryTierSpec
from flagmega.ir.types.data_type import DType
from flagmega.compiler.core.passes.schedule import (
    SCHEDULE_TUNING_SCHEMA,
    TUNING_FILE_ENV,
    ScheduleCandidate,
    ScheduleProblem,
    ScheduleSolver,
    ScheduleTuningRule,
    ScheduleTuningTable,
    default_tuning_table,
)
from flagmega.compiler.core.targets.hardware_model import load_hardware_model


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


def test_heuristic_pruning_and_layer_memoization():
    hw = load_hardware_model("nvidia-sm90")
    heuristic = ScheduleSolver(hw, mode="heuristic")
    exhaustive = ScheduleSolver(hw, mode="exhaustive")
    problem = ScheduleProblem("matmul", m=17, n=2560, k=6912)
    h_count = sum(1 for _ in heuristic.candidates(problem))
    e_count = sum(1 for _ in exhaustive.candidates(problem))
    assert h_count * 10 < e_count

    h_cand, h_score = heuristic.solve(problem)
    _, e_score = exhaustive.solve(problem)
    assert h_score.feasible
    assert h_score.total_us <= e_score.total_us * 1.25

    # Repeated transformer layers hit O(1) cache instead of re-solving.
    for _ in range(64):
        cand, score = heuristic.solve(problem)
        assert cand == h_cand and score == h_score
    assert heuristic.cache_hits == 64

    # Pointwise problems also solve cleanly under heuristic mode.
    pw = ScheduleProblem("pointwise", m=1, n=4096, k=1)
    pw_cand, pw_score = heuristic.solve(pw)
    assert pw_score.feasible and pw_cand.split_k == 1 and pw_cand.tile_k == 1


def test_schedule_tuning_table_toml_json_and_fallback(tmp_path, monkeypatch):
    toml_path = tmp_path / "tuning.toml"
    toml_path.write_text(
        f'schema = "{SCHEDULE_TUNING_SCHEMA}"\n\n'
        '[[rules]]\n'
        'target = "nvidia-sm90"\n'
        'op_kind = "matmul"\n'
        'm_range = [1, 8]\n'
        'tile_m = 1\ntile_n = 64\ntile_k = 32\nsplit_k = 2\nnum_warps = 4\nnum_stages = 1\nvector_width = 1\n'
        'rationale = "generic decode rule"\n\n'
        '[[rules]]\n'
        'target = "nvidia-sm90"\n'
        'op_kind = "matmul"\n'
        'm_range = [1, 1]\n'
        'n_range = [2560, 2560]\n'
        'tile_m = 1\ntile_n = 128\ntile_k = 32\nsplit_k = 4\nnum_warps = 4\nnum_stages = 1\nvector_width = 1\n'
        'rationale = "exact decode override"\n',
        encoding="utf-8",
    )
    table = ScheduleTuningTable.load(toml_path)
    json_path = tmp_path / "tuning.json"
    json_path.write_text(json.dumps(table.to_data()), encoding="utf-8")
    assert ScheduleTuningTable.load(json_path) == table

    hw = load_hardware_model("nvidia-sm90")
    solver = ScheduleSolver(hw, tuning=table)
    exact_problem = ScheduleProblem("matmul", m=1, n=2560, k=6912)
    cand, score = solver.solve(exact_problem)
    assert score.feasible and (cand.tile_n, cand.split_k) == (128, 4)
    assert solver.tuning_hits == 1

    # Infeasible override (num_warps=128) safely falls back to the heuristic solver.
    bad_table = ScheduleTuningTable(rules=(
        ScheduleTuningRule(ScheduleCandidate(1, 64, 32, num_warps=128), target="nvidia-sm90", op_kind="matmul"),
    ))
    fallback_solver = ScheduleSolver(hw, tuning=bad_table)
    fb_cand, fb_score = fallback_solver.solve(exact_problem)
    assert fb_score.feasible and fb_cand.num_warps < 128 and fallback_solver.tuning_hits == 0

    # TritonScheduler respects fidelity when evaluating config overrides.
    triton_sched = TritonScheduler(hw, tuning=table)
    cfg, t_score = triton_sched.solve(exact_problem, fidelity=NumericalFidelity(exact_k_order=False))
    assert t_score.feasible and cfg.block_n == 128 and cfg.split_k == 4 and triton_sched.tuning_hits == 1
    strict_cfg, strict_score = triton_sched.solve(exact_problem, fidelity=NumericalFidelity(exact_k_order=True))
    assert strict_score.feasible and strict_cfg.split_k == 1

    # Environment variable loader picks up the configured file.
    monkeypatch.setenv(TUNING_FILE_ENV, str(json_path))
    assert default_tuning_table() == table


def test_score_catalog_op_covers_matmul_attention_and_pointwise():
    hw = load_hardware_model("nvidia-sm120")
    dtypes = (DType.BFLOAT16, DType.BFLOAT16, DType.BFLOAT16)
    assert score_catalog_op(hw, "math.matmul", (1, 2560, 6912), dtypes, {"block_k": 64, "tile_n": 32}, None) > 0
    assert score_catalog_op(hw, "nn.paged_attention", (1, 128, 128), dtypes, {"tile_n": 32}, None) > 0
    assert score_catalog_op(hw, "math.silu", (1, 4096, 1), dtypes, {"elements_per_program": 128}, None) > 0


def test_hardware_toml_builtin_schedule_rules_and_external_precedence(tmp_path):
    from pathlib import Path

    base_toml = (Path(__file__).resolve().parents[7] / "src/flagmega/compiler/targets/nvidia/sm90.toml").read_text("utf-8")
    custom_toml = tmp_path / "sm90_custom.toml"
    custom_toml.write_text(
        base_toml
        + "\n[[schedule_rules]]\n"
        + 'op_kind = "matmul"\n'
        + "m_range = [1, 4]\n"
        + "tile_m = 1\ntile_n = 64\ntile_k = 32\nsplit_k = 2\nnum_warps = 4\nnum_stages = 1\nvector_width = 1\n"
        + 'rationale = "bundled decode rule"\n',
        encoding="utf-8",
    )
    hw = load_hardware_model(custom_toml)
    assert len(hw.schedule_rules) == 1
    assert hw.schedule_rules[0].target == "nvidia-sm90"

    problem = ScheduleProblem("matmul", m=1, n=2560, k=6912)
    solver = ScheduleSolver(hw)
    cand, score = solver.solve(problem)
    assert score.feasible and (cand.tile_n, cand.split_k) == (64, 2) and solver.tuning_hits == 1

    # External tuning table takes precedence over bundled [[schedule_rules]].
    ext = ScheduleTuningTable(rules=(
        ScheduleTuningRule(ScheduleCandidate(1, 128, 32, split_k=4, num_warps=4), target="nvidia-sm90", op_kind="matmul"),
    ))
    ext_solver = ScheduleSolver(hw, tuning=ext)
    ext_cand, ext_score = ext_solver.solve(problem)
    assert ext_score.feasible and (ext_cand.tile_n, ext_cand.split_k) == (128, 4) and ext_solver.tuning_hits == 1

    triton_sched = TritonScheduler(hw)
    t_cfg, t_score = triton_sched.solve(problem)
    assert t_score.feasible and (t_cfg.block_n, t_cfg.split_k) == (64, 2) and triton_sched.tuning_hits == 1
