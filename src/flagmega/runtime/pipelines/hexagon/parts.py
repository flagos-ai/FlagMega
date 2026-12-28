# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Wire and submit compiled pipeline parts."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_PRESTAGE_POOL: ThreadPoolExecutor | None = None


def _wire_session_chains(chain):
    """Group consecutive parts sharing a HexagonSession into zero-copy chained runs.

    For adjacent parts (prev, nxt) in the same session, aliases nxt's input hidden
    buffer directly to prev's output hidden buffer and marks it device-only so
    intermediate hidden states never cross CPU cache or FastRPC boundaries."""
    runs = []
    prev_all = None
    for part in chain:
        aliased = False
        if prev_all is not None and prev_all.session is part.session and len(prev_all.results) == 1:
            out_name = prev_all.results[0]
            in_name = part.first_name
            if (prev_all.views[out_name].shape == part.views[in_name].shape
                    and prev_all.views[out_name].dtype == part.views[in_name].dtype):
                out_buf = prev_all.buffer(out_name)
                old_in_buf = part.buffer(in_name)
                in_idx = part._signature.index(in_name)
                part.arguments[in_idx] = (out_buf, 0)
                part.views[in_name] = prev_all.views[out_name]
                part._aliased_input = True
                if old_in_buf is not out_buf:
                    part.session.free(old_in_buf)
                part.session.set_host_access(out_buf, False)
                aliased = True
        can_chain = (
            aliased
            and runs
            and runs[-1][-1] is prev_all
            and getattr(part, "_overflow_slot", None) is None
            and getattr(prev_all, "_overflow_slot", None) is None
        )
        if can_chain:
            runs[-1].append(part)
            # Ping-pong reuse of dead intermediate hidden buffers across sequential parts
            # (p2.out reuses p0.out while reading p1.out), saving (N-2) hidden dmabufs.
            if (len(runs[-1]) >= 3 and part is not chain[-1] and len(part.results) == 1):
                prev2 = runs[-1][-3]
                p_out = part.results[0]
                p2_out = prev2.results[0]
                out_buf = prev_all.buffer(prev_all.results[0])
                if (prev2.views[p2_out].shape == part.views[p_out].shape
                        and prev2.views[p2_out].dtype == part.views[p_out].dtype):
                    reuse_buf = prev2.buffer(p2_out)
                    old_out_buf = part.buffer(p_out)
                    if reuse_buf is not out_buf and old_out_buf is not reuse_buf:
                        out_idx = part._signature.index(p_out)
                        part.arguments[out_idx] = (reuse_buf, 0)
                        part.views[p_out] = prev2.views[p2_out]
                        part.session.free(old_out_buf)
        else:
            runs.append([part])
        prev_all = part
    return runs


def _is_skippable_suffix(part, is_last_run: bool, flags: int) -> bool:
    return (
        is_last_run
        and (int(flags) & 1) != 0
        and part.metadata.get("model_part") == "suffix"
        and int(part.metadata.get("num_hidden_layers", -1)) == 0
    )

def _maybe_start_prestage(target_part, is_last_run: bool, flags: int):
    """Kick off async background prestaging into target_part's shared overflow slot."""
    global _PRESTAGE_POOL
    slot = getattr(target_part, "_overflow_slot", None)
    if (
        slot is None
        or slot.get("inflight") is not None
        or slot["resident"] == target_part._overflow_id
        or (target_part._overflow_id, target_part.program) not in slot["warmed_programs"]
        or _is_skippable_suffix(target_part, is_last_run, flags)
        or os.environ.get("FLAGMEGA_HEXAGON_OVERFLOW_DIRECT", "1") != "1"
        or os.environ.get("FLAGMEGA_HEXAGON_OVERFLOW_PRESTAGE", "1") == "0"
        or target_part._overflow_nbytes < (64 << 20)
    ):
        return None
    if _PRESTAGE_POOL is None:
        _PRESTAGE_POOL = ThreadPoolExecutor(max_workers=1)
    pw_env = os.environ.get("FLAGMEGA_HEXAGON_PRESTAGE_WORKERS", "").strip()
    pw = int(pw_env) if pw_env else None
    fut = _PRESTAGE_POOL.submit(target_part._stage_overflow_in, max_workers=pw, from_bg=True)
    slot["inflight"] = fut
    return fut

def _run_pipeline_chain(runs, first, flags=0, valid=None, ple_rows=None):
    """Execute a chain of HexagonPart runs, using session.launch_chain for multi-part runs."""
    value = first
    rest = ()
    n_runs = len(runs)
    ov_indices = [
        i for i, r in enumerate(runs)
        if len(r) == 1 and getattr(r[0], "_overflow_slot", None) is not None
    ]
    first_ov = runs[ov_indices[0]][0] if len(ov_indices) >= 2 else None
    last_ov_idx = ov_indices[-1] if len(ov_indices) >= 2 else -1
    for run_idx, run in enumerate(runs):
        if len(run) == 1:
            part = run[0]
            if _is_skippable_suffix(part, run_idx == n_runs - 1, flags):
                part.dsp_us = 0.0
                part.host_us = 0.0
                outputs = [part.views[name] for name in part.results]
                value, *rest = outputs
                continue
            value, *rest = part.run(value, flags, valid=valid, ple_rows=ple_rows)
            # On non-final prefill chunks (flags & 1: host suffix skipped), start prestaging the
            # first overflow part right after the last overflow part finishes (overlaps p17 + next
            # use 100% of CPU DRAM bandwidth solo, then prestage during Chain 1 / Chain 2.
            if run_idx == last_ov_idx and first_ov is not None and (int(flags) & 1) != 0:
                _maybe_start_prestage(first_ov, False, flags)
            continue
        p0 = run[0]
        if not getattr(p0, "_aliased_input", False):
            p0.views[p0.first_name].copy_(value.reshape(p0.views[p0.first_name].shape))
        segments = []
        for p in run:
            if ple_rows is not None and "ple_rows" in p.views:
                p.views["ple_rows"].copy_(ple_rows.reshape(p.views["ple_rows"].shape))
            rows = int(p.metadata.get("tokens_per_call", 1))
            p_flags = int(flags)
            if valid is not None and valid != rows:
                if not 0 < valid < rows or valid > 0x3ff:
                    raise ValueError(f"{valid} valid rows of a {rows}-row call.")
                p_flags |= int(valid) << 4
            if "last_row" in p.views:
                p.views["last_row"].fill_((rows if valid is None else int(valid)) - 1)
            segments.append((p.arguments, p.program | (p_flags << 16)))
        # Overlap CPU memcpy of the next overflow part while the DSP runs this non-overflow chain.
        if run_idx + 1 < n_runs and len(runs[run_idx + 1]) == 1:
            _maybe_start_prestage(runs[run_idx + 1][0], run_idx + 1 == n_runs - 1, flags)
        status, dsp_us, host_us = p0.session.launch_chain(segments)
        if status:
            raise RuntimeError(f"Hexagon chained entry returned {status}.")
        for p in run:
            p.dsp_us = 0.0
            p.host_us = 0.0
        p0.dsp_us, p0.host_us = dsp_us, host_us
        last = run[-1]
        outputs = [last.views[name] for name in last.results]
        value, *rest = outputs
    return value, rest

def _artifact_target(artifact) -> str:
    return str(json.loads((Path(artifact) / "artifact.json").read_text(encoding="utf-8")).get("target", ""))
