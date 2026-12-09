# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import runpy

import pytest

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/02-qwen3-1.7b-bf16"
gate = runpy.run_path(str(EXAMPLE / "performance_gate.py"))
compare_latency = gate["compare_latency"]


def test_uses_local_checkpoint(tmp_path):
    for filename in gate["CHECKPOINT_FILES"]:
        (tmp_path / filename).touch()
    assert gate["resolve_checkpoint"](tmp_path) == (tmp_path, str(tmp_path))


def test_reports_missing_checkpoint_shards(tmp_path):
    with pytest.raises(ValueError, match=r"model-00002-of-00002\.safetensors"):
        gate["resolve_checkpoint"](tmp_path)


def test_compares_medians_against_baseline():
    baseline = [1.0, 1.2]
    assert compare_latency(baseline, [1.2, 1.0]) == (0, False)
    assert compare_latency(baseline, [1.25, 1.15])[1] is False
    assert compare_latency(baseline, [1.35, 1.15])[1] is True


def test_slowdown_at_the_limit_passes():
    slowdown, regressed = compare_latency([1.0, 1.0], [1.1, 1.1])
    assert slowdown == pytest.approx(0.1)
    assert not regressed


@pytest.mark.parametrize("invalid", [[1.0], [1.0, float("nan")], [float("inf"), 1.0], [1.0, 0.0], [-1.0, 1.0]])
def test_rejects_missing_or_invalid_measurements(invalid):
    with pytest.raises(ValueError):
        compare_latency([1.0, 1.0], invalid)
