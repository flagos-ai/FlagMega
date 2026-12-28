# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Synchronous per-kernel fault and NaN/Inf isolation trace for executable artifacts."""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from flagmega.errors import FlagMegaError

TRACE_SCHEMA = "flagmega.analysis-trace/v1"


@dataclass(frozen=True)
class KernelLaunchRecord:
    index: int
    entry_symbol: str
    grid: tuple[int, ...] | None
    elapsed_ms: float
    bucket_id: str | None = None
    invocation_symbol: str | None = None
    calls: tuple[str, ...] = ()
    call_path: tuple[str, ...] = ()
    program_source: str | None = None
    nonfinite_arg_indices: tuple[int, ...] = ()

    def to_data(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "entry_symbol": self.entry_symbol,
            "grid": list(self.grid) if self.grid is not None else None,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "bucket_id": self.bucket_id,
            "invocation_symbol": self.invocation_symbol,
            "calls": list(self.calls),
            "call_path": list(self.call_path),
            "program_source": self.program_source,
            "nonfinite_arg_indices": list(self.nonfinite_arg_indices),
        }


@dataclass(frozen=True)
class TraceFault:
    call_index: int | None
    entry_symbol: str | None
    error_type: str
    error_message: str
    bucket_id: str | None = None
    invocation_symbol: str | None = None
    calls: tuple[str, ...] = ()
    call_path: tuple[str, ...] = ()
    program_source: str | None = None
    grid: tuple[int, ...] | None = None

    def to_data(self) -> dict[str, Any]:
        return {
            "call_index": self.call_index,
            "entry_symbol": self.entry_symbol,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "bucket_id": self.bucket_id,
            "invocation_symbol": self.invocation_symbol,
            "calls": list(self.calls),
            "call_path": list(self.call_path),
            "program_source": self.program_source,
            "grid": list(self.grid) if self.grid is not None else None,
        }


@dataclass(frozen=True)
class TraceDocument:
    artifact: str
    device: str
    status: str
    total_launches: int
    check_nan: bool
    launches: tuple[KernelLaunchRecord, ...] = ()
    fault: TraceFault | None = None
    first_nonfinite: KernelLaunchRecord | None = None
    outputs_summary: dict[str, Any] = field(default_factory=dict)

    def to_data(self) -> dict[str, Any]:
        return {
            "schema": TRACE_SCHEMA,
            "artifact": self.artifact,
            "device": self.device,
            "status": self.status,
            "total_launches": self.total_launches,
            "check_nan": self.check_nan,
            "fault": self.fault.to_data() if self.fault is not None else None,
            "first_nonfinite": self.first_nonfinite.to_data() if self.first_nonfinite is not None else None,
            "outputs_summary": dict(self.outputs_summary),
            "launches": [record.to_data() for record in self.launches],
        }


def _index_artifact_kernels(
    artifact_dir: Path,
) -> tuple[dict[tuple[str | None, str], list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Map (bucket_id, entry_symbol) and entry_symbol -> ordered invocation metadata."""
    manifest_path = artifact_dir / "artifact.json"
    if not manifest_path.is_file():
        return {}, {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_bucket: dict[tuple[str | None, str], list[dict[str, Any]]] = {}
    by_symbol: dict[str, list[dict[str, Any]]] = {}
    buckets = manifest.get("buckets")
    if isinstance(buckets, list):
        bucket_specs = [(b.get("id"), b.get("codegen", {}), b.get("sections", ())) for b in buckets]
    else:
        bucket_specs = [(None, manifest.get("codegen", {}), manifest.get("sections", ()))]
    for bucket_id, codegen, sections in bucket_specs:
        section_paths = {
            sec["name"]: sec["path"]
            for sec in sections
            if isinstance(sec, Mapping) and "name" in sec and "path" in sec
        }
        for spec in codegen.get("kernels", ()):
            entry_symbol = spec.get("entry_symbol") or spec.get("symbol")
            if not entry_symbol:
                continue
            item = {
                "bucket_id": bucket_id,
                "invocation_symbol": spec.get("symbol"),
                "calls": tuple(spec.get("calls", ())),
                "call_path": tuple(spec.get("call_path", ())),
                "program_source": section_paths.get(f"codegen.program.{entry_symbol}"),
            }
            by_bucket.setdefault((bucket_id, entry_symbol), []).append(item)
            by_symbol.setdefault(entry_symbol, []).append(item)
    return by_bucket, by_symbol


def _kernel_symbol(prepared_kernel: Any) -> str:
    compiled = getattr(prepared_kernel, "compiled_kernel", None)
    name = getattr(compiled, "name", None)
    if name:
        return str(name)
    meta = getattr(compiled, "metadata", None)
    meta_name = getattr(meta, "name", None)
    if meta_name:
        return str(meta_name)
    return str(getattr(prepared_kernel, "symbol", None) or type(prepared_kernel).__name__)


def _scan_nonfinite_args(torch_mod: Any, arguments: Sequence[object]) -> tuple[int, ...]:
    bad: list[int] = []
    for idx, arg in enumerate(arguments):
        if (
            isinstance(arg, torch_mod.Tensor)
            and arg.is_floating_point()
            and not bool(torch_mod.isfinite(arg).all().item())
        ):
            bad.append(idx)
    return tuple(bad)


class _MaxCallsReachedError(Exception):
    """Internal control-flow signal when --max-calls limit is hit."""


@contextmanager
def _trace_prepared_launches(
    *,
    runtime: Any,
    torch_mod: Any,
    device: str,
    kernel_index: tuple[
        Mapping[tuple[str | None, str], list[dict[str, Any]]],
        Mapping[str, list[dict[str, Any]]],
    ],
    synchronize_fn: Any,
    check_nan: bool,
    max_calls: int | None,
    records: list[KernelLaunchRecord],
    state: dict[str, Any],
):
    from flagmega.runtime.backends.triton.prepared import PreparedKernel

    original_launch = PreparedKernel._launch
    by_bucket, by_symbol = kernel_index
    seen_per_key: dict[tuple[str | None, str], int] = {}

    def traced_launch(self, arguments, *, stream, grid):
        call_idx = len(records) + 1
        if max_calls is not None and call_idx > max_calls:
            raise _MaxCallsReachedError()
        entry_symbol = _kernel_symbol(self)
        active_bucket = getattr(runtime, "last_bucket_id", None)
        meta_list = by_bucket.get((active_bucket, entry_symbol))
        key = (active_bucket, entry_symbol) if meta_list else (None, entry_symbol)
        if not meta_list:
            meta_list = by_symbol.get(entry_symbol, ())
        used = seen_per_key.get(key, 0)
        seen_per_key[key] = used + 1
        meta = meta_list[min(used, len(meta_list) - 1)] if meta_list else {}
        norm_grid = tuple(int(v) for v in (grid or getattr(self, "grid", ()))) or None
        state["active"] = (call_idx, entry_symbol, norm_grid, meta)
        t0 = time.perf_counter()
        result = original_launch(self, arguments, stream=stream, grid=grid)
        synchronize_fn(torch_mod, device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        bad_args = _scan_nonfinite_args(torch_mod, arguments) if check_nan else ()
        record = KernelLaunchRecord(
            index=call_idx,
            entry_symbol=entry_symbol,
            grid=norm_grid,
            elapsed_ms=elapsed_ms,
            bucket_id=meta.get("bucket_id"),
            invocation_symbol=meta.get("invocation_symbol"),
            calls=meta.get("calls", ()),
            call_path=meta.get("call_path", ()),
            program_source=meta.get("program_source"),
            nonfinite_arg_indices=bad_args,
        )
        records.append(record)
        if bad_args and state.get("first_nonfinite") is None:
            state["first_nonfinite"] = record
        state["active"] = None
        return result

    PreparedKernel._launch = traced_launch
    try:
        yield
    finally:
        PreparedKernel._launch = original_launch


def _resolve_prompt_tokens(
    *,
    prompt_tokens: str | None,
    prompt_file: str | Path | None,
    workload: str | None,
    prompt_len: int | None,
) -> list[int] | None:
    if prompt_tokens:
        try:
            return [int(tok.strip()) for tok in prompt_tokens.split(",") if tok.strip()]
        except ValueError as error:
            raise FlagMegaError(f"Invalid --prompt-tokens value: {error}") from error
    if prompt_file is not None:
        raw = json.loads(Path(prompt_file).read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [int(v) for v in raw]
        if isinstance(raw, Mapping):
            selected = raw.get(workload) if workload else next(iter(raw.values()), None)
            if isinstance(selected, Mapping) and "tokens" in selected:
                selected = selected["tokens"]
            if isinstance(selected, list):
                return [int(v) for v in selected]
        raise FlagMegaError(f"Cannot extract token list from --prompt-file {prompt_file}.")
    if prompt_len is not None:
        if prompt_len <= 0:
            raise FlagMegaError("--prompt-len must be a positive integer.")
        return [1] * int(prompt_len)
    return None


def _execute_traced_runtime(
    runtime: Any,
    torch_mod: Any,
    device: str,
    *,
    input_paths: Sequence[str],
    prompt_ids: list[int] | None,
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    if hasattr(runtime, "prefill_into") and hasattr(runtime, "create_outputs"):
        tokens = prompt_ids if prompt_ids is not None else [1] * 8
        state = runtime.create_state()
        logits, token = runtime.create_outputs()
        runtime.prefill_into(logits, token, tokens, state, require_logits=True)
        finite = bool(torch_mod.isfinite(logits).all().item())
        summary["prompt_len"] = len(tokens)
        summary["logits_finite"] = finite
        if finite and logits.numel() > 0:
            flat = logits.reshape(-1)
            topv, topi = torch_mod.topk(flat, min(5, flat.numel()))
            summary["top5"] = [
                {"token": int(i), "logit": round(float(v), 4)}
                for i, v in zip(topi.tolist(), topv.tolist(), strict=True)
            ]
        return summary
    if not input_paths:
        raise FlagMegaError("analyze trace requires --input FILE.pt for non-LLM artifacts.")
    loaded = [torch_mod.load(path, map_location=device, weights_only=True) for path in input_paths]
    outputs = runtime(*loaded)
    if isinstance(outputs, torch_mod.Tensor):
        outputs = (outputs,)
    if isinstance(outputs, Iterable):
        summary["outputs"] = [
            {
                "shape": list(t.shape),
                "dtype": str(t.dtype),
                "finite": bool(torch_mod.isfinite(t).all().item()) if t.is_floating_point() else True,
            }
            for t in outputs
            if isinstance(t, torch_mod.Tensor)
        ]
    return summary


def run_trace_analysis(
    artifact: str | Path,
    *,
    device: str = "cuda:0",
    input_paths: Sequence[str] = (),
    prompt_tokens: str | None = None,
    prompt_file: str | Path | None = None,
    workload: str | None = None,
    prompt_len: int | None = None,
    check_nan: bool = False,
    max_calls: int | None = None,
    trust_verified: bool = False,
) -> TraceDocument:
    """Execute one step/prefill synchronously per kernel and isolate faults or NaNs."""
    import torch

    from flagmega.runtime import load
    from flagmega.runtime.hal import synchronize_device

    artifact_path = Path(artifact).resolve()
    kernel_index = _index_artifact_kernels(artifact_path)
    prompt_ids = _resolve_prompt_tokens(
        prompt_tokens=prompt_tokens, prompt_file=prompt_file, workload=workload, prompt_len=prompt_len,
    )
    records: list[KernelLaunchRecord] = []
    state: dict[str, Any] = {"active": None, "first_nonfinite": None}
    fault: TraceFault | None = None
    outputs_summary: dict[str, Any] = {}
    runtime = None
    try:
        runtime = load(artifact_path, device=device, trust_verified=trust_verified)
        with _trace_prepared_launches(
            runtime=runtime,
            torch_mod=torch,
            device=device,
            kernel_index=kernel_index,
            synchronize_fn=synchronize_device,
            check_nan=check_nan,
            max_calls=max_calls,
            records=records,
            state=state,
        ):
            outputs_summary = _execute_traced_runtime(
                runtime, torch, device, input_paths=input_paths, prompt_ids=prompt_ids,
            )
    except _MaxCallsReachedError:
        pass
    except Exception as error:
        active = state.get("active")
        if active is not None:
            call_idx, entry_symbol, norm_grid, meta = active
            fault = TraceFault(
                call_index=call_idx,
                entry_symbol=entry_symbol,
                error_type=type(error).__name__,
                error_message=str(error),
                bucket_id=meta.get("bucket_id"),
                invocation_symbol=meta.get("invocation_symbol"),
                calls=meta.get("calls", ()),
                call_path=meta.get("call_path", ()),
                program_source=meta.get("program_source"),
                grid=norm_grid,
            )
        else:
            fault = TraceFault(
                call_index=None,
                entry_symbol=None,
                error_type=type(error).__name__,
                error_message=str(error),
            )
    finally:
        if runtime is not None:
            with suppress(Exception):
                runtime.close(synchronize=fault is None)

    first_nonfinite = state.get("first_nonfinite")
    status = "fault" if fault is not None else ("nonfinite" if first_nonfinite is not None else "ok")
    return TraceDocument(
        artifact=str(artifact_path),
        device=device,
        status=status,
        total_launches=len(records),
        check_nan=check_nan,
        launches=tuple(records),
        fault=fault,
        first_nonfinite=first_nonfinite,
        outputs_summary=outputs_summary,
    )


def render_trace_report(document: TraceDocument) -> str:
    """Render a concise Markdown fault/NaN trace report."""
    lines = [
        "# FlagMega Kernel Trace Report",
        "",
        f"- **Artifact**: `{document.artifact}`",
        f"- **Device**: `{document.device}`",
        f"- **Status**: `{document.status}`",
        f"- **Completed launches**: `{document.total_launches}`",
        f"- **Check NaN/Inf**: `{document.check_nan}`",
    ]
    if document.fault is not None:
        f = document.fault
        lines.extend([
            "",
            "## Fault",
            f"- **Call index**: `{f.call_index}`",
            f"- **Kernel**: `{f.entry_symbol}` (bucket=`{f.bucket_id}`, invocation=`{f.invocation_symbol}`)",
            f"- **IR calls**: `{list(f.calls)}` (path=`{list(f.call_path)}`)",
            f"- **Source**: `{f.program_source}`",
            f"- **Grid**: `{list(f.grid) if f.grid else None}`",
            f"- **Error**: `{f.error_type}: {f.error_message}`",
        ])
    if document.first_nonfinite is not None:
        nf = document.first_nonfinite
        lines.extend([
            "",
            "## First Non-Finite Launch",
            f"- **Call index**: `{nf.index}` (`{nf.entry_symbol}`)",
            f"- **IR calls**: `{list(nf.calls)}` (arg indices `{list(nf.nonfinite_arg_indices)}`)",
            f"- **Source**: `{nf.program_source}`",
        ])
    if document.outputs_summary:
        lines.extend(["", "## Output Summary", f"```json\n{json.dumps(document.outputs_summary, indent=2)}\n```"])
    if document.launches:
        total_ms = sum(r.elapsed_ms for r in document.launches)
        grouped: dict[tuple[str | None, str], list[KernelLaunchRecord]] = {}
        for rec in document.launches:
            grouped.setdefault((rec.bucket_id, rec.entry_symbol), []).append(rec)
        by_total = sorted(
            grouped.items(),
            key=lambda item: sum(r.elapsed_ms for r in item[1]),
            reverse=True,
        )[:15]
        lines.extend([
            "",
            f"## Top Kernels by Total Time (Sum = {total_ms:.1f} ms)",
            "| Kernel | Bucket | Calls | Total (ms) | Mean (ms) | Grid | Sample IR Calls |",
            "| :--- | :--- | ---: | ---: | ---: | :--- | :--- |",
        ])
        for (bucket_id, sym), items in by_total:
            tot = sum(r.elapsed_ms for r in items)
            sample = items[0]
            calls_text = ", ".join(sample.calls[:3]) + ("..." if len(sample.calls) > 3 else "")
            lines.append(
                f"| `{sym}` | `{bucket_id}` | {len(items)} | {tot:.2f} | {tot / len(items):.2f} "
                f"| `{list(sample.grid) if sample.grid else None}` | `{calls_text}` |"
            )
        slowest = sorted(document.launches, key=lambda r: r.elapsed_ms, reverse=True)[:10]
        lines.extend([
            "",
            "## Top Slowest Launches (Sync Wall Time)",
            "| # | Kernel | Bucket | IR Calls | Grid | Time (ms) |",
            "| ---: | :--- | :--- | :--- | :--- | ---: |",
        ])
        for rec in slowest:
            calls_text = ", ".join(rec.calls[:3]) + ("..." if len(rec.calls) > 3 else "")
            lines.append(
                f"| {rec.index} | `{rec.entry_symbol}` | `{rec.bucket_id}` | `{calls_text}` "
                f"| `{list(rec.grid) if rec.grid else None}` | {rec.elapsed_ms:.3f} |"
            )
    return "\n".join(lines) + "\n"


__all__ = [
    "TRACE_SCHEMA",
    "KernelLaunchRecord",
    "TraceDocument",
    "TraceFault",
    "render_trace_report",
    "run_trace_analysis",
]
