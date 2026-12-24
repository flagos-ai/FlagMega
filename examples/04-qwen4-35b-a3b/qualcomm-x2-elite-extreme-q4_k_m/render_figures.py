# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Render the Snapdragon X2 Elite Extreme Qwen4-35B-A3B benchmark figures from pinned raw JSON."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from flagmega.optimize.render.workspace import template_binding

EXAMPLE = Path(__file__).resolve().parent
REPO = EXAMPLE.parents[2]
FIGURES = EXAMPLE / "figures"
DATA_PATH = EXAMPLE / "benchmark" / "qwen4-x2ee-bench.json"

FLAGMEGA_LABEL = "FlagMega 1fe9ab6 (FlagOS:Hexagon:0)"
LLAMA_LABEL = "llama.cpp 18e1bd7 (HTP0)"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _case_key(entry: dict) -> str:
    n_p = int(entry["n_prompt"])
    n_g = int(entry["n_gen"])
    if n_p > 0 and n_g == 0:
        return f"pp{n_p}"
    if n_p == 0 and n_g > 0:
        return f"tg{n_g}"
    return f"pp{n_p}+tg{n_g}"


def _build_source(
    data: dict,
    data_sha: str,
    *,
    title: str,
    metric: str,
    cases: list[tuple[str, str]],
) -> dict:
    fm_map = {_case_key(item): item for item in data["raw_runs"]["flagmega"]}
    ll_map = {_case_key(item): item for item in data["raw_runs"]["llama_cpp"]}
    rows = []
    scenarios = []
    for key, scenario in cases:
        scenarios.append(scenario)
        for label, side, lookup in (
            (FLAGMEGA_LABEL, "flagmega", fm_map),
            (LLAMA_LABEL, "llama_cpp", ll_map),
        ):
            item = lookup[key]
            samples = [float(v) for v in item["samples_ts"]]
            mean_val = round(float(item["avg_ts"]), 2)
            rows.append({
                "scenario": scenario,
                "label": label,
                "value": mean_val,
                "low": round(min(samples), 2),
                "high": round(max(samples), 2),
                "status": "measured",
                "measurement_ids": [f"{side}-{key}-r1", f"{side}-{key}-r2"],
            })
    return {
        "schema_version": 1,
        "synthetic": False,
        "title": title,
        "kind": "bar",
        "group_by": "scenario",
        "metric": metric,
        "unit": "tokens/s",
        "cohort": (
            f"Qwen4-35B-A3B Q4_K_M on Snapdragon X2 Elite Extreme (Hexagon v81, 48 GB, Win11 ARM64); "
            f"compiled FlagMega {data['revisions']['flagmega_compiled_library']} + ggml-flagos "
            f"{data['revisions']['ggml_flagos']} + llama.cpp {data['revisions']['llama_cpp_flagmega']} "
            f"vs llama.cpp {data['revisions']['llama_cpp_baseline']} HTP0; <= 2,048-token QSA budget, "
            f"measured 2026-12-23."
        ),
        "x_axis": "workload (<= 2,048-token QSA budget)",
        "uncertainty_method": "llama-bench -r 2 repetitions; bar = 2-run mean (avg_ts), ticks = [min, max] samples_ts.",
        "provenance": [{"path": "../../benchmark/qwen4-x2ee-bench.json", "sha256": data_sha}],
        "scenarios": scenarios,
        "frameworks": [FLAGMEGA_LABEL, LLAMA_LABEL],
        "rows": rows,
        "template_binding": template_binding("backends"),
    }


def _render(source_path: Path, output_path: Path) -> None:
    subprocess.run(
        [sys.executable, "-m", "flagmega.optimize.render.workspace", str(source_path), "--output", str(output_path)],
        check=True,
        cwd=REPO,
    )


def main() -> int:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    data_sha = sha256(DATA_PATH)
    sources_dir = FIGURES / "sources"
    sources_dir.mkdir(parents=True, exist_ok=True)

    specs = {
        "qwen4-x2ee-prefill-mixed": _build_source(
            data,
            data_sha,
            title="Qwen4-35B-A3B Q4_K_M prefill & mixed throughput (FlagMega 1fe9ab6, Hexagon v81)",
            metric="Mean throughput (higher is better)",
            cases=[
                ("pp512", "pp512 (prefill)"),
                ("pp1024", "pp1024 (prefill)"),
                ("pp1024+tg128", "pp1024+tg128 (mixed)"),
            ],
        ),
        "qwen4-x2ee-decode": _build_source(
            data,
            data_sha,
            title="Qwen4-35B-A3B Q4_K_M decode throughput tg128 (FlagMega 1fe9ab6, Hexagon v81)",
            metric="Mean decode throughput (higher is better)",
            cases=[("tg128", "tg128 (decode)")],
        ),
    }
    for name, payload in specs.items():
        src_path = sources_dir / f"{name}.json"
        src_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
        _render(src_path, FIGURES / f"{name}.svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
