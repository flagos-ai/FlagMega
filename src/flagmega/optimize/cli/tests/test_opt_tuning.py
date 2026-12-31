# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for `flagmega opt tuning` validate and export subcommands."""

from __future__ import annotations

import json
from pathlib import Path

from flagmega.cli import main
from flagmega.contracts.schedule_tuning import SCHEDULE_TUNING_SCHEMA, ScheduleTuningTable


def test_opt_tuning_validate_all_builtin_target_tomls(capsys):
    targets_root = Path(__file__).resolve().parents[5] / "src/flagmega/compiler/targets"
    tomls = sorted(targets_root.glob("*/*.toml"))
    assert len(tomls) == 17
    assert any(path.name == "tx81.toml" for path in tomls)
    for toml_path in tomls:
        rc = main(["opt", "tuning", "validate", "--file", str(toml_path), "--json"])
        payload = json.loads(capsys.readouterr().out)
        assert rc == 0, payload
        assert payload["ok"] is True
        assert payload["pass"] is True
        assert payload["errors"] == []


def test_opt_tuning_export_and_validate_roundtrip(tmp_path, capsys):
    out_toml = tmp_path / "rules.toml"
    rc = main([
        "opt", "tuning", "export",
        "--target", "nvidia-sm120",
        "--op-kind", "matmul",
        "--variant", "custom_nvfp4",
        "--weight-encoding", "nvfp4",
        "--m-range", "1",
        "--k-range", "256,1024",
        "--tile-m", "1",
        "--tile-n", "4",
        "--tile-k", "256",
        "--num-warps", "4",
        "--maxnreg", "64",
        "--extra-param", "packed_bytes_per_thread=16",
        "--rationale", "measured 1.24x speedup on RTX 5060 Ti",
        "--output", str(out_toml),
        "--json",
    ])
    exported = json.loads(capsys.readouterr().out)
    assert rc == 0, exported
    assert exported["ok"] is True
    assert Path(exported["written"]) == out_toml

    table = ScheduleTuningTable.load(out_toml)
    assert table.schema == SCHEDULE_TUNING_SCHEMA
    assert len(table.rules) == 1
    rule = table.rules[0]
    assert rule.target == "nvidia-sm120"
    assert rule.variant == "custom_nvfp4"
    assert rule.candidate.maxnreg == 64
    assert rule.extra_param("packed_bytes_per_thread") == 16

    rc = main(["opt", "tuning", "validate", "--file", str(out_toml), "--json"])
    validated = json.loads(capsys.readouterr().out)
    assert rc == 0, validated
    assert validated["pass"] is True and validated["checked"] == 1


def test_opt_tuning_rejects_infeasible_rule_on_export_and_validate(tmp_path, capsys):
    rc = main([
        "opt", "tuning", "export",
        "--target", "enflame-gcu400",
        "--op-kind", "matmul",
        "--tile-m", "1",
        "--tile-n", "16",
        "--tile-k", "64",
        "--num-warps", "8",
        "--rationale", "exceeds gcu400 max_warps_per_block=4",
        "--json",
    ])
    payload = json.loads(capsys.readouterr().out)
    assert rc != 0
    assert payload["ok"] is False
    assert "warp cap" in payload["error"]["message"]

    bad_json = tmp_path / "bad.json"
    bad_json.write_text(json.dumps({
        "schema": SCHEDULE_TUNING_SCHEMA,
        "rules": [{
            "target": "nvidia-sm90",
            "op_kind": "matmul",
            "weight_encoding": "nvfp4",
            "tile_m": 1,
            "tile_n": 16,
            "tile_k": 32,
            "num_warps": 4,
            "rationale": "sm90 does not support nvfp4",
        }],
    }), encoding="utf-8")
    rc = main(["opt", "tuning", "validate", "--file", str(bad_json), "--json"])
    validated = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert validated["pass"] is False
    assert len(validated["errors"]) == 1
    assert "Unsupported quantization encoding" in validated["errors"][0]["error"]


def test_opt_tuning_export_fusion_and_validate_roundtrip(tmp_path, capsys):
    from flagmega.contracts.fusion_policy import FUSION_TUNING_SCHEMA, FusionTuningTable

    out_toml = tmp_path / "fusion.toml"
    rc = main([
        "opt", "tuning", "export-fusion",
        "--target", "nvidia-sm120",
        "--pattern", "norm_quant",
        "--action", "prefer",
        "--weight-encoding", "q8_0",
        "--m-range", "1,8",
        "--max-region-ops", "4",
        "--rationale", "measured decode win on RTX 5060 Ti",
        "--output", str(out_toml),
        "--json",
    ])
    exported = json.loads(capsys.readouterr().out)
    assert rc == 0, exported
    assert exported["ok"] is True

    table = FusionTuningTable.load(out_toml)
    assert table.schema == FUSION_TUNING_SCHEMA and len(table.rules) == 1
    assert table.rules[0].pattern == "norm_quant" and table.rules[0].action == "prefer"

    rc = main(["opt", "tuning", "validate", "--file", str(out_toml), "--json"])
    validated = json.loads(capsys.readouterr().out)
    assert rc == 0 and validated["pass"] is True and validated["checked_fusion"] == 1

    # Unsupported quant encoding on sm90 is rejected at export time.
    rc = main([
        "opt", "tuning", "export-fusion",
        "--target", "nvidia-sm90",
        "--pattern", "norm_quant",
        "--action", "prefer",
        "--weight-encoding", "nvfp4",
        "--rationale", "invalid encoding",
        "--json",
    ])
    rejected = json.loads(capsys.readouterr().out)
    assert rc != 0 and rejected["ok"] is False and "Unsupported quantization encoding" in rejected["error"]["message"]
