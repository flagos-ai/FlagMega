# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Mr100."""

from __future__ import annotations

import ctypes
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from os import PathLike
from pathlib import Path

from flagmega.contracts import legacy_decode
from flagmega.runtime.entries.tensor_abi import _torch

from .mr100_adapters.batched_decode import MR100BatchedDecodeRunner as MR100BatchedDecodeRunner
from .mr100_contracts import (
    _DENSE_SPECS,
    _EXPECTED_CALLS,
    _EXPECTED_DEVICE_PREFIX,
    _EXPECTED_KERNEL_COUNT,
    _EXPECTED_LINEAR_SYMBOLS,
    _EXPECTED_PLATFORM,
    _EXPECTED_QSA_SYMBOLS,
    _EXPECTED_SCHEMA,
    _INT64_BYTES,
    _LINEAR_LAYERS,
    _LINEAR_MOE,
    _MIN_OFFSET_TABLE_LEN,
    _MOE_DISPATCH_PROGRAM_SHA256,
    _MOE_IDS_BYTES,
    _MOE_IDS_COL,
    _MOE_RAW_X_BYTES,
    _MOE_RAW_X_COL,
    _PREFILL_TOKENS,
    _PROGRAM_SHA256,
    _QSA_BASE_BYTES,
    _QSA_LAYERS,
    _QSA_MOE,
    _QSA_WORKSPACE_FRAME,
    _RDATA_ROOT_INDEX,
    _TOKENS_ROOT_INDEX,
    _WORKSPACE_ROOT_INDEX,
    NativePrefillStats,
    _BufferBounds,
    _MoeLayerSpec,
    _NativeLibrary,
    _NativePrefillConfig,
    _PinnedBuffers,
)
from .mr100_launch import (
    _Mr100NativePrefillAdapter,
    _NativeLaunchPeer,
)
from .mr100_library import (
    _is_compatible_platform,
    _resolve_cuda_device,
    _verify_program_sources,
)
from .mr100_projection_bindings import (
    _resolve_moe_direct_raw_x_ptr,
)
from .mr100_projection_plan import (
    _build_op_plan,
    _check_bounds,
    _DenseOp,
    _extract_offset_table,
    _extract_token_arg_pos,
    _is_plain_int,
    _MoeDownOp,
    _MoeGateOp,
    _ranges_overlap,
)

_ACTIVE_CONFIG: ContextVar[_NativePrefillConfig | None] = ContextVar(
    "flagmega_mr100_native_prefill",
    default=None,
)


@contextmanager
def native_prefill(
    path: str | PathLike[str],
    *,
    dense: bool = True,
    moe: bool = True,
    qsa_decode: bool = False,
    hc_decode: bool = False,
    attention: bool = False,
    extra_libs_dir: str | PathLike[str] | None = None,
    mma: bool = False,
    bf16_routed_moe: bool = True,
    mma_dense_lib: str | PathLike[str] | None = None,
    mma_moe_lib: str | PathLike[str] | None = None,
    mma_dense_cfg: int | Mapping[tuple[int, int], int] | None = None,
) -> Iterator[NativePrefillStats]:
    """Enable opt-in MR-V100 native C++ prefill (and optional QSA/HC decode, extra groups, and MMA) dispatch."""
    from flagmega.runtime.backends.triton.mr100_contracts import _MMA_DENSE_BEST_CFG, _NativePrefillConfig

    if (
        not isinstance(dense, bool)
        or not isinstance(moe, bool)
        or not isinstance(qsa_decode, bool)
        or not isinstance(hc_decode, bool)
        or not isinstance(attention, bool)
        or not isinstance(mma, bool)
        or not isinstance(bf16_routed_moe, bool)
    ):
        raise TypeError("dense, moe, qsa_decode, hc_decode, attention, mma, and bf16_routed_moe must be bool values.")
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"MR100 native library not found: {resolved}")
    resolved_extra_dir = Path(extra_libs_dir).resolve() if extra_libs_dir is not None else None
    resolved_mma_dense: Path | None = None
    resolved_mma_moe: Path | None = None
    if mma:
        base_dir = resolved_extra_dir if resolved_extra_dir is not None else resolved.parent
        d_cand = Path(mma_dense_lib).resolve() if mma_dense_lib is not None else (base_dir / "dense_mma.so")
        m_cand = Path(mma_moe_lib).resolve() if mma_moe_lib is not None else (base_dir / "moe_mma.so")
        if dense:
            if not d_cand.is_file():
                raise FileNotFoundError(f"MR100 MMA requested but dense_mma.so not found: {d_cand}")
            resolved_mma_dense = d_cand
        if moe:
            if not m_cand.is_file():
                raise FileNotFoundError(f"MR100 MMA requested but moe_mma.so not found: {m_cand}")
            resolved_mma_moe = m_cand
        if resolved_mma_dense is None and resolved_mma_moe is None:
            raise FileNotFoundError(
                f"MR100 MMA requested but neither dense_mma.so ({d_cand}) nor moe_mma.so ({m_cand}) found."
            )
    qsa_stats = None
    if qsa_decode:
        from .mr100_qsa import NativeQsaDecodeStats

        qsa_stats = NativeQsaDecodeStats()
    hc_stats = None
    if hc_decode:
        from .mr100_hc import NativeHcDecodeStats

        hc_stats = NativeHcDecodeStats()
    use_bf16_routed_moe = False
    if mma and moe and bf16_routed_moe and resolved_extra_dir is not None and resolved_mma_moe is not None:
        pf_turbo_cand = resolved_extra_dir / "prefill_turbo.so"
        if not pf_turbo_cand.is_file():
            raise FileNotFoundError(f"MR100 MMA bundle missing required prefill_turbo.so: {pf_turbo_cand}")
        use_bf16_routed_moe = True
    extra_groups = None
    extra_stats = None
    if resolved_extra_dir is not None:
        from .mr100_groups import create_extra_groups

        if mma:
            from .mr100_adapters.bindings import validate_tuned_library

            validate_tuned_library(resolved)
            if (
                resolved_mma_dense not in (None, resolved_extra_dir / "dense_mma.so")
                or resolved_mma_moe not in (None, resolved_extra_dir / "moe_mma.so")
            ):
                raise ValueError("MR100 MMA overrides must use the verified bundle")
        extra_groups = create_extra_groups(resolved_extra_dir, mma=mma, bf16_routed_moe=use_bf16_routed_moe)
        extra_stats = extra_groups.stats
    numerical_contract = (
        legacy_decode.BF16_ROUTED
        if use_bf16_routed_moe
        else legacy_decode.FP32_ROUTED if mma and moe and extra_groups is not None else legacy_decode.REFERENCE
    )
    stats = NativePrefillStats(
        qsa_decode=qsa_stats,
        hc_decode=hc_stats,
        extra_groups=extra_stats,
        numerical_contract=numerical_contract,
    )
    if attention:
        from .mr100_attention import NativeAttentionStats

        stats.attention = NativeAttentionStats()
    config = _NativePrefillConfig(
        path=resolved,
        dense=dense,
        moe=moe,
        qsa_decode=qsa_decode,
        hc_decode=hc_decode,
        extra_groups=extra_groups,
        mma=mma,
        bf16_routed_moe=use_bf16_routed_moe,
        mma_dense_path=resolved_mma_dense,
        mma_moe_path=resolved_mma_moe,
        mma_dense_cfg=(_MMA_DENSE_BEST_CFG if mma_dense_cfg is None else mma_dense_cfg),
        extra_libs_dir=resolved_extra_dir,
        stats=stats,
    )
    token = _ACTIVE_CONFIG.set(config)
    try:
        yield stats
    finally:
        _ACTIVE_CONFIG.reset(token)
        if extra_groups is not None:
            extra_groups.uninstall()


def _record_prepare_skip(stats: NativePrefillStats, reason: str) -> None:
    stats.prepare_skips += 1
    stats.skip_reason = reason


def _validate_prefill_contract(
    runtime,
    specs: Sequence[Mapping[str, object]],
    arguments: Sequence[object],
    config: _NativePrefillConfig,
    torch,
    resolved_device,
) -> tuple[
    tuple[int, object, object, dict[int, _DenseOp | _MoeGateOp | _MoeDownOp]] | None,
    str | None,
]:
    from flagmega.runtime.backends.triton.mr100_launch import _validate_root_buffers
    from flagmega.runtime.backends.triton.mr100_library import (
        _device_and_manifest_skip_reason,
        _verify_program_sources,
    )
    from flagmega.runtime.backends.triton.mr100_projection_plan import (
        _build_op_plan,
        _extract_offset_table,
        _extract_token_arg_pos,
    )

    reason = _device_and_manifest_skip_reason(runtime, torch, resolved_device)
    if reason is not None:
        return None, reason
    codegen = runtime.codegen
    if not _verify_program_sources(codegen):
        return None, "program_source_hash_mismatch"
    table = _extract_offset_table(codegen)
    if table is None:
        return None, "invalid_offset_table"
    token_arg_pos = _extract_token_arg_pos(codegen)
    if token_arg_pos is None:
        return None, "invalid_token_arg_pos"
    validated = _validate_root_buffers(torch, arguments, resolved_device)
    if validated is None:
        return None, "invalid_root_buffers"
    rdata, workspace, bounds = validated
    ops = _build_op_plan(specs, config, table[0], table[1], bounds)
    if not ops:
        return None, "op_plan_validation_failed"
    return (token_arg_pos, rdata, workspace, ops), None


def _try_prepare_decode(
    runtime,
    specs: Sequence[Mapping[str, object]],
    arguments: Sequence[object],
    config: _NativePrefillConfig,
    device,
) -> tuple[bool, object | None]:
    from flagmega.runtime.backends.triton.mr100_contracts import _PREFILL_TOKENS

    want_qsa = config.qsa_decode and config.stats.qsa_decode is not None
    want_hc = config.hc_decode and config.stats.hc_decode is not None
    want_extra = config.extra_groups is not None
    if not want_qsa and not want_hc and not want_extra:
        return False, None
    if not isinstance(specs, Sequence) or isinstance(specs, (str, bytes)):
        return False, None
    from .mr100_qsa import QSA_DECODE_KERNEL_COUNT

    if len(specs) != QSA_DECODE_KERNEL_COUNT:
        return False, None
    adapter: object | None = None
    if want_qsa:
        from .mr100_qsa import prepare_native_qsa_decode

        adapter = prepare_native_qsa_decode(
            runtime,
            specs,
            arguments,
            device=device,
            library=config.load_qsa_library,
            stats=config.stats.qsa_decode,
            base_adapter=adapter,
        )
    if want_hc:
        from .mr100_hc import prepare_native_hc_decode

        skip_mix = bool(config.extra_groups is not None and getattr(config.extra_groups, "has_hc_up_mix4", False))
        hc_kwargs: dict[str, object] = {
            "device": device,
            "library": config.load_hc_library,
            "stats": config.stats.hc_decode,
            "base_adapter": adapter,
        }
        if skip_mix:
            hc_kwargs["skip_fused_mix"] = True
        adapter = prepare_native_hc_decode(runtime, specs, arguments, **hc_kwargs)
    if want_extra:
        adapter = config.extra_groups.prepare(
            runtime,
            specs,
            arguments,
            device=device,
            base_adapter=adapter,
        )
        if getattr(config.extra_groups, "inplace_fl_packed", False):
            adapter.required_prefill_chunk_size = _PREFILL_TOKENS
    return True, adapter


def _resolve_mma_attention_libs(config: _NativePrefillConfig) -> tuple[Path | None, Path | None]:
    if not config.mma:
        return None, None
    search_dirs: list[Path] = []
    if config.extra_libs_dir is not None:
        search_dirs.append(config.extra_libs_dir)
    if config.mma_dense_path is not None and config.mma_dense_path.parent not in search_dirs:
        search_dirs.append(config.mma_dense_path.parent)
    qsa_mma_path = next((d / "qsa_prefill_mma.so" for d in search_dirs if (d / "qsa_prefill_mma.so").is_file()), None)
    gdn_mma_path = next((d / "gdn_prefill_mma.so" for d in search_dirs if (d / "gdn_prefill_mma.so").is_file()), None)
    if config.extra_libs_dir is not None:
        if qsa_mma_path is None:
            raise FileNotFoundError(
                f"MR100 MMA attention missing required qsa_prefill_mma.so in {config.extra_libs_dir}"
            )
        if gdn_mma_path is None:
            raise FileNotFoundError(
                f"MR100 MMA attention missing required gdn_prefill_mma.so in {config.extra_libs_dir}"
            )
    return qsa_mma_path, gdn_mma_path


def prepare_native_prefill(
    runtime,
    specs: Sequence[Mapping[str, object]],
    arguments: Sequence[object],
    *,
    device,
) -> object | None:
    """Validate MR-V100 R39 prefill/decode contract and return an adapter when opted in."""

    config = _ACTIVE_CONFIG.get()
    if config is None:
        return None
    handled, decode_adapter = _try_prepare_decode(runtime, specs, arguments, config, device)
    if handled:
        return decode_adapter
    adapter = None
    if config.dense or config.moe:
        adapter = _prepare_projections(runtime, specs, arguments, device, config)
    if (
        len(specs) == _EXPECTED_KERNEL_COUNT
        and getattr(config.extra_groups, "inplace_fl_packed", False)
        and (not config.moe or adapter is None)
    ):
        raise RuntimeError("MR100 packed prefill requires a compatible MoE projection adapter")
    if config.stats.attention is not None:
        from .mr100_attention import prepare_native_attention

        qsa_mma_path, gdn_mma_path = _resolve_mma_attention_libs(config)
        attn_kwargs: dict[str, object] = {
            "device": device,
            "path": config._shared_cdll() or config.path,
            "stats": config.stats.attention,
            "base_adapter": adapter,
        }
        if qsa_mma_path is not None:
            attn_kwargs["qsa_lib_path"] = qsa_mma_path
        if gdn_mma_path is not None:
            attn_kwargs["gdn_lib_path"] = gdn_mma_path
        adapter = prepare_native_attention(runtime, specs, arguments, **attn_kwargs)
    if config.extra_groups is not None:
        adapter = config.extra_groups.prepare(
            runtime,
            specs,
            arguments,
            device=device,
            base_adapter=adapter,
        )
    return adapter


def _prepare_projections(runtime, specs, arguments, device, config):
    from flagmega.runtime.backends.triton.mr100_contracts import (
        _MOE_WEIGHT_BYTES,
        _SCRATCH_ELEMENTS,
        _PinnedBuffers,
    )
    from flagmega.runtime.backends.triton.mr100_launch import _Mr100NativePrefillAdapter, _validate_root_buffers
    from flagmega.runtime.backends.triton.mr100_library import _is_compatible_platform, _resolve_cuda_device
    from flagmega.runtime.backends.triton.mr100_projection_bindings import _plan_moe_direct_ops
    from flagmega.runtime.backends.triton.mr100_projection_plan import _extract_offset_table, _MoeDispatchSkipOp

    if len(specs) != _EXPECTED_KERNEL_COUNT or not _is_compatible_platform(runtime):
        return None
    torch = _torch()
    resolved_device = _resolve_cuda_device(torch, device)
    if resolved_device is None:
        _record_prepare_skip(config.stats, "cuda_device_unavailable")
        return None
    contract, skip_reason = _validate_prefill_contract(
        runtime,
        specs,
        arguments,
        config,
        torch,
        resolved_device,
    )
    if contract is None:
        _record_prepare_skip(config.stats, skip_reason or "contract_validation_failed")
        return None
    token_arg_pos, rdata, workspace, ops = contract
    library = config.load_library()
    scratch = torch.empty(_SCRATCH_ELEMENTS, dtype=torch.int32, device=resolved_device)
    if not scratch.is_contiguous():
        _record_prepare_skip(config.stats, "non_contiguous_scratch")
        return None
    scratch_addr = int(scratch.data_ptr())
    scratch_nbytes = int(scratch.numel()) * int(scratch.element_size())
    dispatch_skips: dict[int, _MoeDispatchSkipOp] = {}
    if config.moe and library.fm_gate_direct is not None:
        table = _extract_offset_table(runtime.codegen)
        validated = _validate_root_buffers(torch, arguments, resolved_device)
        if table is not None and validated is not None:
            direct_plan = _plan_moe_direct_ops(
                runtime.codegen,
                specs,
                ops,
                table[0],
                table[1],
                validated[2],
                scratch_bounds=(scratch_addr, scratch_nbytes),
            )
            if direct_plan is not None:
                ops, dispatch_skips = direct_plan
    pack0 = None
    pack1 = None
    pack0_ptr = None
    pack1_ptr = None
    if library.fm_pack_gate is not None or library.fm_pack_down is not None:
        pack0 = torch.empty(_MOE_WEIGHT_BYTES, dtype=torch.uint8, device=resolved_device)
        pack1 = torch.empty(_MOE_WEIGHT_BYTES, dtype=torch.uint8, device=resolved_device)
        pack0_ptr = ctypes.c_void_p(int(pack0.data_ptr()))
        pack1_ptr = ctypes.c_void_p(int(pack1.data_ptr()))
    config.stats.skip_reason = None
    pinned = _PinnedBuffers(
        rdata=rdata,
        workspace=workspace,
        scratch=scratch,
        scratch_ptr=ctypes.c_void_p(scratch_addr),
        pack0=pack0,
        pack1=pack1,
        pack0_ptr=pack0_ptr,
        pack1_ptr=pack1_ptr,
    )
    use_cublas_dense = False
    if config.mma and config.extra_groups is not None and getattr(config.extra_groups, "inplace_dense_unpacked", False):
        use_cublas_dense = bool(
            config.extra_groups.ensure_inplace_dense_unpacked(
                runtime, len(specs), arguments, resolved_device
            )
        )
    return _Mr100NativePrefillAdapter(
        torch=torch,
        device=resolved_device,
        library=library,
        stats=config.stats,
        token_arg_pos=token_arg_pos,
        pinned=pinned,
        ops=ops,
        dispatch_skips=dispatch_skips,
        use_cublas_dense=use_cublas_dense,
        packed_weights=bool(getattr(config.extra_groups, "inplace_fl_packed", False)),
    )


__all__ = [
    'MR100BatchedDecodeRunner', 'NativePrefillStats', '_BufferBounds',
    '_DENSE_SPECS', '_DenseOp', '_EXPECTED_CALLS',
    '_EXPECTED_DEVICE_PREFIX', '_EXPECTED_KERNEL_COUNT', '_EXPECTED_LINEAR_SYMBOLS',
    '_EXPECTED_PLATFORM', '_EXPECTED_QSA_SYMBOLS', '_EXPECTED_SCHEMA',
    '_INT64_BYTES', '_LINEAR_LAYERS', '_LINEAR_MOE',
    '_MIN_OFFSET_TABLE_LEN', '_MOE_DISPATCH_PROGRAM_SHA256', '_MOE_IDS_BYTES',
    '_MOE_IDS_COL', '_MOE_RAW_X_BYTES', '_MOE_RAW_X_COL',
    '_MoeDownOp', '_MoeGateOp', '_MoeLayerSpec',
    '_Mr100NativePrefillAdapter', '_NativeLaunchPeer', '_NativeLibrary',
    '_NativePrefillConfig', '_PREFILL_TOKENS', '_PROGRAM_SHA256',
    '_PinnedBuffers', '_QSA_BASE_BYTES', '_QSA_LAYERS',
    '_QSA_MOE', '_QSA_WORKSPACE_FRAME', '_RDATA_ROOT_INDEX',
    '_TOKENS_ROOT_INDEX', '_WORKSPACE_ROOT_INDEX', '_build_op_plan',
    '_check_bounds', '_extract_offset_table', '_extract_token_arg_pos',
    '_is_compatible_platform', '_is_plain_int', '_ranges_overlap',
    '_resolve_cuda_device', '_resolve_moe_direct_raw_x_ptr', '_verify_program_sources',
    'native_prefill', 'prepare_native_prefill',
]
