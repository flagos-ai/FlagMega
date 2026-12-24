#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reproducible benchmark harness and SVG figure renderer for Qwen4-35B-A3B on AMD Ryzen AI Max+ 395 (gfx1151)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from html import escape
import json
from pathlib import Path
import platform
import shlex
import statistics
import subprocess
import sys
import time

DEFAULT_RENDER_CMD = (
    "python3 examples/04-qwen4-35b-a3b/amd-ryzen-ai-max-395-int4-gs32/benchmark/benchmark.py "
    "--render-svg "
    "--input examples/04-qwen4-35b-a3b/amd-ryzen-ai-max-395-int4-gs32/figures/benchmark-results.json "
    "--output examples/04-qwen4-35b-a3b/amd-ryzen-ai-max-395-int4-gs32/figures/comparison.svg"
)

AMD_DAY0_BLOG_URL = (
    "https://www.amd.com/en/developer/resources/technical-articles/2026/"
    "day-0-qwen4-35b-a3b-on-amd-ryzen-ai-max.html"
)


def _git_head() -> str:
    import flagmega

    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=8", "HEAD"],
            cwd=Path(flagmega.__file__).resolve().parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _run_benchmark(
    artifact_dir: Path,
    *,
    device: str,
    runs: int,
    compiled_revision: str,
) -> dict[str, object]:
    import torch
    from flagmega.serving.backend import ArtifactBackend

    manifest = json.loads((artifact_dir / "artifact.json").read_text(encoding="utf-8"))
    backend = ArtifactBackend.load(artifact_dir, device=device)
    try:
        prompt_16 = [151644, 872, 198, 9707, 11, 1265, 374, 264, 1296, 13, 151645, 198, 151644, 77091, 198, 198]
        prompt_300 = [151644, 872, 198] + ([9707, 11, 1265, 374, 264, 1296] * 49)[:292] + [151645, 198, 151644, 77091, 198]

        def checked_decode(prompt, steps):
            backend.reset()
            backend.prefill(prompt)
            tokens = []
            for step in range(steps + 1):
                if not bool(torch.isfinite(backend.logits).all().item()):
                    raise RuntimeError(f"Non-finite logits for prompt length {len(prompt)} at step {step}.")
                tokens.append(int(backend.sample()))
                if step < steps:
                    backend.append(tokens[-1])
            return tokens

        # Capture and check greedy replay outside the timed regions.
        for prompt, steps in ((prompt_16, 128), (prompt_300, 127)):
            if checked_decode(prompt, steps) != checked_decode(prompt, steps):
                raise RuntimeError(f"Greedy replay mismatch after reset for prompt length {len(prompt)}.")

        decode_runs = []
        for idx in range(1, runs + 1):
            backend.reset()
            backend.prefill(prompt_16)
            tok = backend.sample()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            step_ms = []
            for _ in range(128):
                ts = time.perf_counter()
                backend.append(tok)
                tok = backend.sample()
                torch.cuda.synchronize()
                step_ms.append((time.perf_counter() - ts) * 1e3)
            dt = time.perf_counter() - t0
            if not bool(torch.isfinite(backend.logits).all().item()):
                raise RuntimeError(f"Non-finite logits during decode run {idx}.")
            sorted_ms = sorted(step_ms)
            p50 = sorted_ms[len(sorted_ms) // 2]
            p95 = sorted_ms[int(len(sorted_ms) * 0.95)]
            decode_runs.append({
                "run": idx,
                "elapsed_s": round(dt, 4),
                "ms_per_tok": round(dt * 1e3 / 128.0, 2),
                "p50_ms_per_tok": round(p50, 2),
                "p95_ms_per_tok": round(p95, 2),
                "tok_per_s": round(128.0 / dt, 2),
            })

        # WMMA smoke check (300-token prompt exercising s256 + s1 decode).
        backend.reset()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        backend.prefill(prompt_300)
        tok = backend.sample()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        if not bool(torch.isfinite(backend.logits).all().item()):
            raise RuntimeError("Non-finite logits during 300-token WMMA smoke check.")
        out_tokens = [int(tok)]
        for _ in range(127):
            backend.append(out_tokens[-1])
            out_tokens.append(int(backend.sample()))
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        wmma_smoke = {
            "prompt_tokens": len(prompt_300),
            "decode_tokens": 127,
            "ttft_ms": round((t1 - t0) * 1e3, 1),
            "decode_tok_per_s": round(127.0 / (t2 - t1), 2),
            "decode_ms_per_tok": round((t2 - t1) * 1e3 / 127.0, 2),
            "finite_logits": True,
            "first_tokens": out_tokens[:8],
        }

        ttft_results = {}
        for key, n_tok in (("ttft_16k", 16384), ("ttft_32k", 32768)):
            prompt = ([9707, 11, 1265, 374, 264, 1296, 315, 279] * (n_tok // 8))[:n_tok]
            entries = []
            for idx in range(1, runs + 1):
                backend.reset()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                backend.prefill(prompt)
                tok = backend.sample()
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                if not bool(torch.isfinite(backend.logits).all().item()):
                    raise RuntimeError(f"Non-finite logits during {key} run {idx}.")
                entries.append({
                    "run": idx,
                    "prompt_tokens": n_tok,
                    "ttft_s": round(dt, 3),
                    "tok_per_s": round(n_tok / dt, 1),
                    "first_token": int(tok),
                    "finite_logits": True,
                })
            ttft_results[key] = {
                "prompt_tokens": n_tok,
                "runs": entries,
                "median_ttft_s": round(statistics.median(e["ttft_s"] for e in entries), 3),
                "median_tok_per_s": round(statistics.median(e["tok_per_s"] for e in entries), 1),
            }
    finally:
        backend.close()

    return {
        "schema": "flagmega.example-benchmark/v1",
        "measured_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "compiled_flagmega_revision": compiled_revision,
        "runtime_flagmega_revision": _git_head(),
        "artifact_semantic_hash": manifest.get("artifact_semantic_hash"),
        "programs": [p["id"] for p in manifest.get("programs", ())],
        "device": device,
        "decode_preflight": {"finite_logits_each_step": True, "greedy_reset_replay": True},
        "checkpoint": {
            "repo": "amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32",
            "hf_revision": "ddd740721c058a6cb261f39b37251c7f224fc874",
            "genai_config_sha256": "a095e872ca5f5191d1da0269c89846e214cc27af9bcf21682eaf03527cfc4ab8",
        },
        "hardware": {
            "device": "AMD Ryzen AI Max+ 395 (Radeon 8060S, gfx1151)",
            "target": "amd-gfx1151",
            "compute_units": 40,
            "workgroup_processors": 20,
            "memory": "96.0 GiB HIP pool on 128 GiB unified LPDDR5X",
        },
        "software": {
            "os": f"{platform.system()} {platform.release()}",
            "rocm_hip": getattr(torch.version, "hip", "unknown"),
            "pytorch": torch.__version__,
            "python": platform.python_version(),
        },
        "measurement_boundary": (
            "Host-visible batch-1 greedy timing on the compiled 4-bucket pure-FlagMega C++ HIP serve-bundle "
            "(s1, s256, s1024, s4096 sharing 19.035 GiB leading weights via MappedReadonlyPool, exact per-row QSA, "
            "no MTP/DFlash, zero env vars) on Linux ROCm 7.2, excluding model load and warmup."
        ),
        "flagmega": {
            "decode_128": {
                "prompt_tokens": 16,
                "decode_tokens": 128,
                "runs": decode_runs,
                "median_tok_per_s": round(statistics.median(e["tok_per_s"] for e in decode_runs), 2),
                "median_ms_per_tok": round(statistics.median(e["ms_per_tok"] for e in decode_runs), 2),
            },
            "wmma_smoke_300": wmma_smoke,
            **ttft_results,
        },
        "published_reference": {
            "name": "AMD HIP EP v0.5.4 (Windows Day-0 blog reference)",
            "source_url": AMD_DAY0_BLOG_URL,
            "boundary": "Separate OS/runtime boundary: Windows ONNX Runtime HIP EP v0.5.4 (cross-OS speedup omitted)",
            "decode_tok_per_s": 63.8,
            "ttft_32k_s": 14.54,
        },
    }


def render_comparison_svg(source_json: Path, output_svg: Path) -> None:
    raw_bytes = source_json.read_bytes().replace(b"\r\n", b"\n")
    data = json.loads(raw_bytes.decode("utf-8"))
    source_sha = hashlib.sha256(raw_bytes).hexdigest()
    meta = {
        "schema_version": 1,
        "synthetic": False,
        "provenance": [{"path": source_json.name, "sha256": source_sha}],
        "compiled_flagmega_revision": data.get("compiled_flagmega_revision"),
        "runtime_flagmega_revision": data.get("runtime_flagmega_revision"),
        "artifact_semantic_hash": data.get("artifact_semantic_hash"),
        "render_command": DEFAULT_RENDER_CMD,
    }

    fm_decode = float(data["flagmega"]["decode_128"]["median_tok_per_s"])
    fm_ms = float(data["flagmega"]["decode_128"]["median_ms_per_tok"])
    ref_decode = float(data["published_reference"]["decode_tok_per_s"])
    fm_16k = float(data["flagmega"]["ttft_16k"]["median_ttft_s"])
    fm_16k_tps = float(data["flagmega"]["ttft_16k"]["median_tok_per_s"])
    fm_32k = float(data["flagmega"]["ttft_32k"]["median_ttft_s"])
    fm_32k_tps = float(data["flagmega"]["ttft_32k"]["median_tok_per_s"])
    ref_32k = float(data["published_reference"]["ttft_32k_s"])

    # Layout constants
    width, height = 1200, 460
    bar_bottom = 355.0
    bar_max_h = 190.0

    dec_max = max(fm_decode, ref_decode, 100.0) * 1.15
    ttft_max = max(fm_16k, fm_32k, ref_32k, 16.0) * 1.15

    def bar_rect(x: float, w: float, val: float, vmax: float, color: str, label: str, sub: str, title: str) -> str:
        h = max(4.0, (val / vmax) * bar_max_h)
        y = bar_bottom - h
        return (
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="4" fill="{color}">'
            f"<title>{escape(title)}</title></rect>"
            f'<text x="{x + w / 2:.1f}" y="{y - 8:.1f}" font-size="13" font-weight="600" '
            f'fill="#0f172a" text-anchor="middle">{escape(label)}</text>'
            f'<text x="{x + w / 2:.1f}" y="{bar_bottom + 20:.1f}" font-size="12" '
            f'fill="#334155" text-anchor="middle">{escape(sub)}</text>'
        )

    runs = len(data["flagmega"]["decode_128"]["runs"])
    device = f", {data['device']}" if "device" in data else ""
    subtitle = (
        f"Qwen4-35B-A3B INT4-gs32 on AMD Ryzen AI Max+ 395 (Radeon 8060S, gfx1151{device}) | "
        f"FlagMega compiled rev {data.get('compiled_flagmega_revision')} / runtime rev "
        f"{data.get('runtime_flagmega_revision')} (Linux ROCm 7.2, {runs}-run median, exact QSA, no MTP)"
    )
    footnote = (
        f"Separate OS/runtime boundaries: FlagMega runs on Linux ROCm 7.2 (source {source_json.name} "
        f"sha256:{source_sha[:12]}); AMD HIP EP v0.5.4 values are published Windows Day-0 blog figures "
        "(cross-OS speedup omitted)."
    )

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f"<metadata>{escape(json.dumps(meta, sort_keys=True))}</metadata>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<g font-family="Inter,DejaVu Sans,sans-serif">',
        '<text x="28" y="34" font-size="20" font-weight="700" fill="#0f172a">'
        "Qwen4-35B-A3B INT4-gs32 on AMD Ryzen AI Max+ 395 (gfx1151)</text>",
        f'<text x="28" y="57" font-size="12" fill="#475569">{escape(subtitle)}</text>',
        # Legend
        '<rect x="28" y="74" width="12" height="12" rx="2" fill="#0072b2"/>',
        f'<text x="46" y="84" font-size="12" fill="#334155">FlagMega C++ HIP (Linux ROCm 7.2, {runs}-run median)</text>',
        '<rect x="370" y="74" width="12" height="12" rx="2" fill="#64748b"/>',
        '<text x="388" y="84" font-size="12" fill="#334155">'
        "AMD HIP EP v0.5.4 (Windows Day-0 blog, separate boundary)</text>",
        # Panel 1: Decode
        '<rect x="28" y="102" width="520" height="300" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>',
        '<text x="48" y="128" font-size="15" font-weight="600" fill="#0f172a">'
        "Batch-1 Decode Throughput (tok/s, higher is better)</text>",
        f'<line x1="68" y1="{bar_bottom:.1f}" x2="520" y2="{bar_bottom:.1f}" stroke="#94a3b8" stroke-width="1"/>',
        bar_rect(
            135, 110, fm_decode, dec_max, "#0072b2",
            f"{fm_decode:.2f} tok/s", f"FlagMega ({fm_ms:.2f} ms/tok)",
            f"FlagMega Linux ROCm 7.2 decode {runs}-run median: {fm_decode:.2f} tok/s ({fm_ms:.2f} ms/tok)",
        ),
        bar_rect(
            335, 110, ref_decode, dec_max, "#64748b",
            f"{ref_decode:.1f} tok/s", "AMD HIP EP (Win ref)",
            f"Published AMD Day-0 Windows HIP EP v0.5.4 decode: {ref_decode:.1f} tok/s (separate boundary)",
        ),
        # Panel 2: TTFT
        '<rect x="572" y="102" width="600" height="300" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>',
        '<text x="592" y="128" font-size="15" font-weight="600" fill="#0f172a">'
        "Long-Context Prefill TTFT (seconds, lower is better)</text>",
        f'<line x1="612" y1="{bar_bottom:.1f}" x2="1144" y2="{bar_bottom:.1f}" stroke="#94a3b8" stroke-width="1"/>',
        bar_rect(
            640, 115, fm_16k, ttft_max, "#0284c7",
            f"{fm_16k:.3f} s", f"FlagMega 16K ({fm_16k_tps:.0f} t/s)",
            f"FlagMega Linux ROCm 7.2 16K TTFT {runs}-run median: {fm_16k:.3f} s ({fm_16k_tps:.1f} tok/s)",
        ),
        bar_rect(
            815, 115, fm_32k, ttft_max, "#0072b2",
            f"{fm_32k:.3f} s", f"FlagMega 32K ({fm_32k_tps:.0f} t/s)",
            f"FlagMega Linux ROCm 7.2 32K TTFT {runs}-run median: {fm_32k:.3f} s ({fm_32k_tps:.1f} tok/s)",
        ),
        bar_rect(
            990, 115, ref_32k, ttft_max, "#64748b",
            f"{ref_32k:.2f} s", "AMD HIP EP 32K (Win ref)",
            f"Published AMD Day-0 Windows HIP EP v0.5.4 32K TTFT: {ref_32k:.2f} s (separate boundary)",
        ),
        # Footnote
        f'<text x="28" y="434" font-size="11" fill="#475569">{escape(footnote)}</text>',
        "</g></svg>\n",
    ]
    output_svg.parent.mkdir(parents=True, exist_ok=True)
    output_svg.write_text("".join(parts), encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", nargs="?", type=Path, help="Path to verified 4-bucket serve-bundle directory")
    parser.add_argument("--device", default="cuda:0", help="ROCm/HIP device string (default: cuda:0)")
    parser.add_argument("--runs", type=int, default=3, help="Measured repetitions per workload (default: 3)")
    parser.add_argument("--compiled-revision", help="FlagMega revision that compiled the bundle (required for timing)")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON path (or SVG path with --render-svg)")
    parser.add_argument("--svg", type=Path, help="Optional SVG figure path to render from the recorded JSON")
    parser.add_argument("--render-svg", action="store_true", help="Render SVG deterministically from --input JSON")
    parser.add_argument("--input", type=Path, help="Source benchmark JSON path for --render-svg")
    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.render_svg:
        if args.input is None:
            raise SystemExit("--render-svg requires --input <benchmark-results.json>.")
        render_comparison_svg(args.input, args.output)
        print(f"Rendered {args.output} from {args.input}")
        return 0

    if args.artifact is None:
        raise SystemExit("Provide a serve-bundle directory or pass --render-svg --input <json>.")
    if not args.compiled_revision:
        parser.error("--compiled-revision is required when measuring a serve bundle")
    result = _run_benchmark(
        args.artifact,
        device=args.device,
        runs=args.runs,
        compiled_revision=args.compiled_revision,
    )
    command = [
        "python3", sys.argv[0], str(args.artifact), "--device", args.device, "--runs", str(args.runs),
        "--compiled-revision", args.compiled_revision, "--output", str(args.output),
    ]
    if args.svg is not None:
        command.extend(["--svg", str(args.svg)])
    result["command"] = shlex.join(command)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {args.output}")
    if args.svg is not None:
        render_comparison_svg(args.output, args.svg)
        print(f"Rendered {args.svg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
