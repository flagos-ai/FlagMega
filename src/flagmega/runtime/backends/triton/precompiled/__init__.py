# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable precompiled kernel binary bundle for zero-JIT, Triton-free startup."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from flagmega.runtime.backends.triton.precompiled.bundle import (
    PrecompileCaptureSummary as PrecompileCaptureSummary,
)
from flagmega.runtime.backends.triton.precompiled.bundle import (
    PrecompiledCubinBundle as PrecompiledCubinBundle,
)
from flagmega.runtime.backends.triton.precompiled.identity import _STATE
from flagmega.runtime.backends.triton.precompiled.identity import CUBIN_BLOB_NAME as CUBIN_BLOB_NAME
from flagmega.runtime.backends.triton.precompiled.identity import CUBIN_DIR_REL as CUBIN_DIR_REL
from flagmega.runtime.backends.triton.precompiled.identity import (
    CUBIN_MANIFEST_NAME as CUBIN_MANIFEST_NAME,
)
from flagmega.runtime.backends.triton.precompiled.identity import (
    HELPER_BUCKET_NAMESPACE as HELPER_BUCKET_NAMESPACE,
)
from flagmega.runtime.backends.triton.precompiled.identity import (
    PRECOMPILED_CUBIN_SCHEMA as PRECOMPILED_CUBIN_SCHEMA,
)
from flagmega.runtime.backends.triton.precompiled.identity import (
    DirectCubinKernelProxy as DirectCubinKernelProxy,
)
from flagmega.runtime.backends.triton.precompiled.identity import (
    _direct_preconditions_met as _direct_preconditions_met,
)
from flagmega.runtime.backends.triton.precompiled.identity import (
    active_cubin_recorder as active_cubin_recorder,
)
from flagmega.runtime.backends.triton.precompiled.identity import (
    artifact_semantic_hash_of as artifact_semantic_hash_of,
)
from flagmega.runtime.backends.triton.precompiled.identity import (
    canonical_function_offset_sha256 as canonical_function_offset_sha256,
)
from flagmega.runtime.backends.triton.precompiled.identity import (
    compute_direct_key as compute_direct_key,
)
from flagmega.runtime.backends.triton.precompiled.identity import cubin_bundle_dir as cubin_bundle_dir
from flagmega.runtime.backends.triton.precompiled.recorder import (
    PrecompiledCubinRecorder as PrecompiledCubinRecorder,
)


def active_cubin_bundle() -> PrecompiledCubinBundle | None:
    return getattr(_STATE, "bundle", None)


@contextmanager
def bind_cubin_bundle(bundle: PrecompiledCubinBundle | None) -> Iterator[PrecompiledCubinBundle | None]:
    """Bind an already-loaded precompiled cubin bundle to the current thread without reloading."""
    if active_cubin_recorder() is not None:
        yield None
        return
    previous = getattr(_STATE, "bundle", None)
    if bundle is not None:
        _STATE.bundle = bundle
    try:
        yield active_cubin_bundle()
    finally:
        _STATE.bundle = previous


def launch_helper_kernel(
    symbol: str,
    kernel_loader: Callable[[], Any],
    grid: tuple[int, ...],
    arguments: Sequence[object],
    launch_options: Mapping[str, object] | None = None,
    *,
    device: object = None,
    bundle: PrecompiledCubinBundle | None = None,
    namespace: str = HELPER_BUCKET_NAMESPACE,
) -> Any:
    """Launch a runtime helper kernel via direct binary if bundled, else Triton (recording if active)."""
    options = dict(launch_options or {})
    recorder = active_cubin_recorder()
    active = None if recorder is not None else (bundle or active_cubin_bundle())
    if active is not None and active.launch_direct_helper(
        symbol, grid, arguments, options, namespace=namespace, device=device,
    ):
        return None
    kernel = kernel_loader()
    compiled = kernel[grid](*arguments, **options)
    if recorder is not None:
        recorder.record_helper(namespace, symbol, kernel, arguments, options, compiled)
    return compiled


@contextmanager
def use_precompiled_cubins(
    artifact: str | Path | None,
    *,
    bucket_semantic_hash: str = "",
) -> Iterator[PrecompiledCubinBundle | None]:
    """Attach an artifact's precompiled binary bundle (or bucket context) to the current thread."""
    previous_bucket = getattr(_STATE, "bucket_semantic_hash", "")
    _STATE.bucket_semantic_hash = str(bucket_semantic_hash)
    if active_cubin_recorder() is not None:
        try:
            yield None
        finally:
            _STATE.bucket_semantic_hash = previous_bucket
        return
    previous = getattr(_STATE, "bundle", None)
    bundle = PrecompiledCubinBundle.load_if_present(artifact)
    _STATE.bundle = bundle
    try:
        yield bundle
    finally:
        if bundle is not None:
            bundle.close()
        _STATE.bundle = previous
        _STATE.bucket_semantic_hash = previous_bucket


@contextmanager
def capture_precompiled_cubins(artifact: str | Path) -> Iterator[PrecompiledCubinRecorder]:
    """Capture every Triton kernel compiled while preparing/warming an artifact."""
    previous_recorder = getattr(_STATE, "recorder", None)
    previous_bundle = getattr(_STATE, "bundle", None)
    recorder = PrecompiledCubinRecorder(artifact)
    _STATE.recorder = recorder
    _STATE.bundle = None
    try:
        yield recorder
    finally:
        _STATE.recorder = previous_recorder
        _STATE.bundle = previous_bundle


__all__ = [
    "CUBIN_BLOB_NAME",
    "CUBIN_DIR_REL",
    "CUBIN_MANIFEST_NAME",
    "HELPER_BUCKET_NAMESPACE",
    "PRECOMPILED_CUBIN_SCHEMA",
    "DirectCubinKernelProxy",
    "PrecompileCaptureSummary",
    "PrecompiledCubinBundle",
    "PrecompiledCubinRecorder",
    "active_cubin_bundle",
    "active_cubin_recorder",
    "artifact_semantic_hash_of",
    "bind_cubin_bundle",
    "canonical_function_offset_sha256",
    "capture_precompiled_cubins",
    "compute_direct_key",
    "cubin_bundle_dir",
    "launch_helper_kernel",
    "use_precompiled_cubins",
]
