# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
import runpy

import pytest

from .helpers import config, tensor_specs

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/02-qwen3-1.7b-bf16"
gate = runpy.run_path(str(EXAMPLE / "performance_gate.py"))
compare_latency = gate["compare_latency"]


def test_generates_reproducible_bf16_checkpoint(tmp_path):
    import torch
    from flagmega.importer import DirectoryCheckpoint

    first = tmp_path / "first"
    second = tmp_path / "second"
    model_config = config()
    for path in (first, second):
        gate["generate_checkpoint"](path, model_config)

    base = DirectoryCheckpoint(first)
    repeat = DirectoryCheckpoint(second)
    assert json.loads((first / "config.json").read_text()) == model_config
    assert set(base.keys) == set(tensor_specs())
    for key, shape in tensor_specs().items():
        tensor = base.load_tensor(key)
        assert tensor.shape == shape
        assert tensor.dtype == torch.bfloat16
        assert torch.isfinite(tensor).all()
        assert torch.equal(tensor, repeat.load_tensor(key))

    weights = base.load_tensor("model.embed_tokens.weight")
    assert weights.min() < 0 < weights.max()


def test_compares_medians_against_baseline():
    baseline = [1.0, 1.2, 1.1, 1.2, 1.1]
    assert compare_latency(baseline, [1.2, 1.0, 1.1, 1.2, 1.1]) == (0, False)
    assert compare_latency(baseline, [1.25, 1.15, 1.2, 1.1, 1.15])[1] is False
    assert compare_latency(baseline, [1.35, 1.25, 1.3, 1.2, 1.25])[1] is True


def test_ignores_one_transient_latency_spike_per_revision():
    slowdown, regressed = compare_latency([1.0, 1.0, 1.0, 1.0, 5.0], [1.0, 1.0, 1.0, 1.0, 5.0])
    assert slowdown == pytest.approx(0)
    assert not regressed


def test_slowdown_at_the_limit_passes():
    slowdown, regressed = compare_latency([1.0] * 5, [1.1] * 5)
    assert slowdown == pytest.approx(0.1)
    assert not regressed


@pytest.mark.parametrize("invalid", [[1.0] * 4, [1.0] * 4 + [float("nan")], [float("inf")] + [1.0] * 4,
                                     [1.0] * 4 + [0.0], [-1.0] + [1.0] * 4])
def test_rejects_missing_or_invalid_measurements(invalid):
    with pytest.raises(ValueError):
        compare_latency([1.0] * 5, invalid)
