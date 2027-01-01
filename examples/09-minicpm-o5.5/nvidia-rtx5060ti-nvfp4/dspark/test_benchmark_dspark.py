# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for FlagMega's DSpark benchmark reporting."""

from contextlib import contextmanager
import json
from types import SimpleNamespace

import pytest

from benchmark_dspark import add_expert_cache_metrics, check_reset_parity, reporting


@pytest.mark.parametrize("tokens, matches", [([1, 2], True), ([1, 3], False)])
def test_post_256k_reset_records_conv_parity(tmp_path, monkeypatch, tokens, matches):
    output = tmp_path / "output.json"
    output.write_text(json.dumps({"numerics": "pass", "peak_vram_mib": 15000}))
    references = tmp_path / "references.json"
    references.write_text(json.dumps({"conv": [1, 2]}))
    args = SimpleNamespace(output=output, post_reset_reference_tokens=references, gen_len=2)

    @contextmanager
    def track_vram(device):
        assert device == "GPU-test"
        yield [14000]

    def run(prompt, *, warmup):
        assert prompt and warmup is False
        return {"token_ids": tokens}

    monkeypatch.setattr(reporting, "track_vram", track_vram)
    if matches:
        check_reset_parity(args, run, 10, "GPU-test")
    else:
        with pytest.raises(RuntimeError, match="Post-256K reset"):
            check_reset_parity(args, run, 10, "GPU-test")
    result = json.loads(output.read_text())
    assert result["post_256k_reset"]["reference_exact_match"] is matches
    assert result["numerics"] == ("pass" if matches else "fail")
    assert result["peak_vram_mib"] == 15000


def test_expert_cache_metrics_record_counter_deltas():
    result = {}
    add_expert_cache_metrics(result, (100, 200), (103, 201))
    assert result == {"gpu_cache_hits": 3, "gpu_cache_misses": 1, "gpu_cache_hit_pct": 75.0}
