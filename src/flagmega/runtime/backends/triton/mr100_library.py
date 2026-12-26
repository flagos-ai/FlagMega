# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Mr100 library."""

from __future__ import annotations

import ctypes
from collections.abc import Mapping
from pathlib import Path

from flagmega.runtime.backends.triton.mr100_contracts import _PROGRAM_SHA256, _NativeLibrary

from .mr100_adapters.batched_decode import MR100BatchedDecodeRunner as MR100BatchedDecodeRunner


def _resolve_cuda_device(torch, device):
    try:
        resolved = torch.device(device)
    except Exception:
        return None
    if resolved.type != "cuda" or not torch.cuda.is_available():
        return None
    if resolved.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return resolved


def _load_library(
    path: Path,
    *,
    dense: bool,
    moe: bool,
    qsa_decode: bool = False,
    hc_decode: bool = False,
    mma_dense_path: Path | None = None,
    mma_moe_path: Path | None = None,
    mma_dense_cfg: int | Mapping[tuple[int, int], int] | None = None,
    inplace_fl_packed: bool = False,
    bf16_routed_moe: bool = False,
) -> _NativeLibrary:
    cdll = ctypes.CDLL(str(path))
    mma_dense_cdll = ctypes.CDLL(str(mma_dense_path)) if mma_dense_path is not None else None
    mma_moe_cdll = ctypes.CDLL(str(mma_moe_path)) if mma_moe_path is not None else None
    dense_src = mma_dense_cdll if mma_dense_cdll is not None else cdll
    moe_src = mma_moe_cdll if mma_moe_cdll is not None else cdll

    fm_dense = None
    if dense:
        fm_dense = dense_src.fm_dense
        fm_dense.argtypes = (
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        )
        fm_dense.restype = ctypes.c_int
    fm_group = None
    fm_gate = None
    fm_gate_direct = None
    fm_down = None
    fm_pack_gate = None
    fm_pack_down = None
    if moe:
        fm_group = moe_src.fm_group
        fm_group.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
        fm_group.restype = ctypes.c_int
        fm_gate = moe_src.fm_gate
        fm_gate.argtypes = (
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        )
        fm_gate.restype = ctypes.c_int
        fm_gate_direct = getattr(moe_src, "fm_gate_direct", None)
        if fm_gate_direct is not None:
            fm_gate_direct.argtypes = (
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            )
            fm_gate_direct.restype = ctypes.c_int
        if mma_moe_cdll is not None and inplace_fl_packed:
            fm_down = moe_src.fm_down_bf16 if bf16_routed_moe else moe_src.fm_down_fp32
        else:
            fm_down = moe_src.fm_down
        fm_down.argtypes = (
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        )
        fm_down.restype = ctypes.c_int
        if mma_moe_cdll is not None and not inplace_fl_packed:
            fm_pack_gate = moe_src.fm_pack_gate
            fm_pack_gate.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
            fm_pack_gate.restype = ctypes.c_int
            fm_pack_down = moe_src.fm_pack_down
            fm_pack_down.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
            fm_pack_down.restype = ctypes.c_int
    q4_idx = None
    q4_pv = None
    if qsa_decode:
        from .mr100_qsa import bind_qsa_decode_library

        qsa_lib = bind_qsa_decode_library(cdll, path)
        q4_idx, q4_pv = qsa_lib.q4_idx, qsa_lib.q4_pv
    q4_dhc_sigmoid_mix4 = None
    q4_dhc_mlp_prep = None
    if hc_decode:
        from .mr100_hc import bind_hc_decode_library

        hc_lib = bind_hc_decode_library(cdll, path)
        q4_dhc_sigmoid_mix4 = hc_lib.q4_dhc_sigmoid_mix4
        q4_dhc_mlp_prep = hc_lib.q4_dhc_mlp_prep
    return _NativeLibrary(
        cdll=cdll,
        fm_dense=fm_dense,
        fm_group=fm_group,
        fm_gate=fm_gate,
        fm_down=fm_down,
        q4_idx=q4_idx,
        q4_pv=q4_pv,
        q4_dhc_sigmoid_mix4=q4_dhc_sigmoid_mix4,
        q4_dhc_mlp_prep=q4_dhc_mlp_prep,
        fm_gate_direct=fm_gate_direct,
        fm_pack_gate=fm_pack_gate,
        fm_pack_down=fm_pack_down,
        mma_dense_cdll=mma_dense_cdll,
        mma_moe_cdll=mma_moe_cdll,
        mma_dense_cfg=mma_dense_cfg if mma_dense_cdll is not None else None,
    )


def _resolve_cuda_stream(torch, device, stream) -> int:
    if stream is None:
        return int(torch.cuda.current_stream(device).cuda_stream)
    cuda_stream = getattr(stream, "cuda_stream", None)
    if cuda_stream is not None:
        return int(cuda_stream)
    return int(stream)


def _is_compatible_platform(runtime) -> bool:
    from flagmega.runtime.backends.triton.mr100_contracts import _EXPECTED_PLATFORM

    manifest = getattr(runtime, "manifest", None)
    if not isinstance(manifest, Mapping):
        return False
    target = manifest.get("target")
    platform = manifest.get("platform")
    if target is not None and target != _EXPECTED_PLATFORM:
        return False
    if platform is not None and platform != _EXPECTED_PLATFORM:
        return False
    return target == _EXPECTED_PLATFORM or platform == _EXPECTED_PLATFORM


def _device_and_manifest_skip_reason(runtime, torch, resolved_device) -> str | None:
    from flagmega.runtime.backends.triton.mr100_contracts import (
        _EXPECTED_DEVICE_PREFIX,
        _EXPECTED_KERNEL_COUNT,
        _EXPECTED_SCHEMA,
    )

    if getattr(runtime, "_frozen_native", None) is not None:
        return "frozen_native_active"
    if getattr(runtime, "_diagnostic_resources", None) is not None:
        return "diagnostic_resources_active"
    if getattr(runtime, "_expert_bank", None) is not None:
        return "expert_bank_active"
    manifest = runtime.manifest
    if manifest.get("world_size", 1) != 1:
        return "unsupported_world_size"
    device_name = str(torch.cuda.get_device_name(resolved_device))
    if not device_name.startswith(_EXPECTED_DEVICE_PREFIX):
        return "unexpected_device_name"
    codegen = runtime.codegen
    if not isinstance(codegen, Mapping):
        return "invalid_codegen"
    if codegen.get("kernel_program_schema") != _EXPECTED_SCHEMA:
        return "unexpected_kernel_program_schema"
    if len(runtime.kernels) != _EXPECTED_KERNEL_COUNT:
        return "unexpected_kernel_count"
    raw_kernels = codegen.get("kernels")
    if raw_kernels is not None and len(raw_kernels) != _EXPECTED_KERNEL_COUNT:
        return "unexpected_codegen_kernel_count"
    return None


def _verify_program_sources(
    codegen: Mapping[str, object],
    expected_hashes: Mapping[str, str] = _PROGRAM_SHA256,
) -> bool:
    program_sources = codegen.get("program_sources")
    if not isinstance(program_sources, list):
        return False
    source_hashes: dict[str, str] = {}
    for entry in program_sources:
        if not isinstance(entry, Mapping):
            return False
        symbol = entry.get("symbol")
        digest = entry.get("source_sha256")
        if not isinstance(symbol, str):
            continue
        if not isinstance(digest, str):
            if symbol in expected_hashes:
                return False
            continue
        if symbol in source_hashes and source_hashes[symbol] != digest:
            return False
        source_hashes[symbol] = digest
    return all(source_hashes.get(symbol) == expected_sha256 for symbol, expected_sha256 in expected_hashes.items())
