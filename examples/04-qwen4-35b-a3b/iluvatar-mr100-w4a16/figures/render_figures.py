#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Render provenance-bound LF SVG benchmark figures for Qwen4-35B-A3B W4A16 on MR100."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from flagmega.optimize.render.workspace import render, sha, template_binding, validate

EXAMPLE_DIR = Path(__file__).resolve().parents[1]
BENCH_PATH = EXAMPLE_DIR / "benchmark" / "mr100-qwen4-w4a16-bench.json"
SOURCE_DIR = EXAMPLE_DIR / "figures" / "sources"
FIGURE_DIR = EXAMPLE_DIR / "figures"


def _warm_median(rows: list[dict], key: str) -> float:
    warm = [float(r[key]) for r in rows if r.get("phase") == "warm"]
    return statistics.median(warm)


def build_decode_figure_source(bench: dict) -> dict:
    runs = bench["runs"]
    b1_4096_tg = _warm_median(runs["b1_4096"], "decode_tokens_per_second")
    b1_r32_tg = _warm_median(runs["b1_reading32"], "decode_tokens_per_second")
    b2_tg = _warm_median(runs["b2_pair"], "tg_tok_s")
    non_mma_tg = float(runs["b1_default_non_mma"][0]["decode_tokens_per_second"])
    hist_vllm_tg = float(bench["historical_references"]["vllm_fl_r57_b1"]["decode_tokens_per_second"])

    rel_bench = "../../benchmark/mr100-qwen4-w4a16-bench.json"
    return {
        "schema_version": 1,
        "synthetic": False,
        "title": "Qwen4-35B-A3B W4A16 on Iluvatar MR100 — Decode Throughput (4096+1024)",
        "kind": "bar",
        "group_by": "scenario",
        "metric": "Decode throughput",
        "unit": "tokens/s",
        "cohort": (
            "Iluvatar MR-V100 32 GiB (CoreX 5.0.0, PyTorch 2.10.0+corex.5.0.0, FlagTree 0.7.1a2+iluvatar3.6); "
            "pure-Jinja 14-library MMA bundle, warm median over 3 repeats (1023 decode steps/seq, greedy, finite logits)"
        ),
        "x_axis": "scenario",
        "uncertainty_method": (
            "Each bar is the warm median (runs 1-3) for MMA workloads or single smoke run for default non-MMA; "
            "vLLM-FL R57 is labeled as a historical reference"
        ),
        "provenance": [
            {"path": rel_bench, "sha256": sha(BENCH_PATH)},
        ],
        "template_binding": template_binding("backends"),
        "scenarios": [
            "B=1 4096-1 (4096+1024)",
            "B=1 reading32 (4096+1024)",
            "True B=2 pair (2x(4096+1024))",
        ],
        "frameworks": [
            "FlagMega pure-Jinja MMA",
            "FlagMega default non-MMA (4096+16 smoke)",
            "vLLM-FL R57 (historical B=1 ref)",
        ],
        "rows": [
            {
                "scenario": "B=1 4096-1 (4096+1024)",
                "label": "FlagMega pure-Jinja MMA",
                "value": round(b1_4096_tg, 2),
                "status": "measured",
                "measurement_ids": ["b1_4096.run1", "b1_4096.run2", "b1_4096.run3"],
            },
            {
                "scenario": "B=1 4096-1 (4096+1024)",
                "label": "FlagMega default non-MMA (4096+16 smoke)",
                "value": round(non_mma_tg, 2),
                "status": "measured",
                "measurement_ids": ["b1_default_non_mma.run0"],
            },
            {
                "scenario": "B=1 4096-1 (4096+1024)",
                "label": "vLLM-FL R57 (historical B=1 ref)",
                "value": round(hist_vllm_tg, 2),
                "status": "measured",
                "measurement_ids": ["historical_references.vllm_fl_r57_b1"],
            },
            {
                "scenario": "B=1 reading32 (4096+1024)",
                "label": "FlagMega pure-Jinja MMA",
                "value": round(b1_r32_tg, 2),
                "status": "measured",
                "measurement_ids": ["b1_reading32.run1", "b1_reading32.run2", "b1_reading32.run3"],
            },
            {
                "scenario": "B=1 reading32 (4096+1024)",
                "label": "FlagMega default non-MMA (4096+16 smoke)",
                "value": None,
                "reason": "Default non-MMA smoke ran on 4096-1 only",
            },
            {
                "scenario": "B=1 reading32 (4096+1024)",
                "label": "vLLM-FL R57 (historical B=1 ref)",
                "value": None,
                "reason": "Historical vLLM-FL R57 reference recorded on 4096-1 only",
            },
            {
                "scenario": "True B=2 pair (2x(4096+1024))",
                "label": "FlagMega pure-Jinja MMA",
                "value": round(b2_tg, 2),
                "status": "measured",
                "measurement_ids": ["b2_pair.run1", "b2_pair.run2", "b2_pair.run3"],
            },
            {
                "scenario": "True B=2 pair (2x(4096+1024))",
                "label": "FlagMega default non-MMA (4096+16 smoke)",
                "value": None,
                "reason": "True B=2 runner targets the opt-in MMA bundle",
            },
            {
                "scenario": "True B=2 pair (2x(4096+1024))",
                "label": "vLLM-FL R57 (historical B=1 ref)",
                "value": None,
                "reason": "Historical vLLM-FL R57 reference is B=1 only",
            },
        ],
    }


def main() -> None:
    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    src = build_decode_figure_source(bench)
    src_path = SOURCE_DIR / "mr100-qwen4-throughput.json"
    src_path.write_text(json.dumps(src, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    validate(src, src_path)
    svg = render(src)
    svg_path = FIGURE_DIR / "mr100-qwen4-throughput.svg"
    svg_path.write_text(svg.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
    print(f"Rendered {svg_path}")


if __name__ == "__main__":
    main()
