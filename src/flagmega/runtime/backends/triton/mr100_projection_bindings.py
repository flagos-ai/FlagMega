# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Mr100 projection bindings."""

from __future__ import annotations

import ctypes
from collections.abc import Mapping, Sequence

from flagmega.runtime.backends.triton.mr100_contracts import _BufferBounds, _MoeLayerSpec
from flagmega.runtime.backends.triton.mr100_projection_plan import (
    _DenseOp,
    _MoeDispatchSkipOp,
    _MoeDownOp,
    _MoeGateOp,
)

from .mr100_adapters.batched_decode import MR100BatchedDecodeRunner as MR100BatchedDecodeRunner


def _binding_root_index(binding: Mapping[str, object]) -> int | None:
    from flagmega.runtime.backends.triton.mr100_projection_plan import _is_plain_int

    kind = binding.get("kind")
    if kind == "immediate":
        return None
    root_index = binding.get("root_index")
    if _is_plain_int(root_index):
        return root_index
    if (
        isinstance(kind, str)
        and "offset" not in kind
        and ("root" in kind or "arg" in kind or kind in ("input", "tensor", "buffer"))
    ):
        for key in ("argument_index", "index"):
            idx = binding.get(key)
            if _is_plain_int(idx):
                return idx
    return None


def _normalize_binding(binding: Mapping[str, object]) -> dict[str, object]:
    from flagmega.runtime.backends.triton.mr100_contracts import _POSITIONAL_BINDING_KEYS

    return {k: v for k, v in binding.items() if k not in _POSITIONAL_BINDING_KEYS}


def _normalize_immediate_binding(binding: Mapping[str, object]) -> dict[str, object]:
    normalized = _normalize_binding(binding)
    if normalized.get("kind") is None:
        normalized["kind"] = "immediate"
    return normalized


def _validate_dispatch_gate_bindings(
    dispatch_spec: Mapping[str, object],
    gate_spec: Mapping[str, object],
    expected_layer: int,
) -> bool:
    from flagmega.runtime.backends.triton.mr100_contracts import (
        _MATCHED_SPEC_METADATA_KEYS,
        _SEMANTIC_BINDING_NAMES,
        _TOKENS_ROOT_INDEX,
        _WORKSPACE_ROOT_INDEX,
    )
    from flagmega.runtime.backends.triton.mr100_projection_plan import _extract_offset_index

    dispatch_bindings = dispatch_spec.get("argument_bindings")
    gate_bindings = gate_spec.get("argument_bindings")
    if (
        not isinstance(dispatch_bindings, Sequence)
        or isinstance(dispatch_bindings, (str, bytes))
        or not dispatch_bindings
    ):
        return False
    if not isinstance(gate_bindings, Sequence) or isinstance(gate_bindings, (str, bytes)) or not gate_bindings:
        return False
    if not all(isinstance(b, Mapping) for b in dispatch_bindings):
        return False
    if not all(isinstance(b, Mapping) for b in gate_bindings):
        return False

    dispatch_layer = _extract_offset_index(dispatch_spec)
    gate_layer = _extract_offset_index(gate_spec)
    if dispatch_layer is None or gate_layer is None:
        return False
    if dispatch_layer != expected_layer or gate_layer != expected_layer:
        return False
    if _normalize_immediate_binding(dispatch_bindings[-1]) != _normalize_immediate_binding(gate_bindings[-1]):
        return False

    for root_idx in (_WORKSPACE_ROOT_INDEX, _TOKENS_ROOT_INDEX):
        dispatch_matches = [_normalize_binding(b) for b in dispatch_bindings[:-1] if _binding_root_index(b) == root_idx]
        gate_matches = [_normalize_binding(b) for b in gate_bindings[:-1] if _binding_root_index(b) == root_idx]
        if dispatch_matches != gate_matches:
            return False

    dispatch_named: dict[str, list[dict[str, object]]] = {}
    for b in dispatch_bindings[:-1]:
        name = b.get("name")
        if isinstance(name, str) and name in _SEMANTIC_BINDING_NAMES:
            dispatch_named.setdefault(name, []).append(_normalize_binding(b))
    gate_named: dict[str, list[dict[str, object]]] = {}
    for b in gate_bindings[:-1]:
        name = b.get("name")
        if isinstance(name, str) and name in _SEMANTIC_BINDING_NAMES:
            gate_named.setdefault(name, []).append(_normalize_binding(b))
    for name in dispatch_named.keys() & gate_named.keys():
        if dispatch_named[name] != gate_named[name]:
            return False

    return all(dispatch_spec.get(key) == gate_spec.get(key) for key in _MATCHED_SPEC_METADATA_KEYS)


def _resolve_moe_direct_raw_x_ptr(
    moe_spec: _MoeLayerSpec,
    frame: tuple[int, int, int],
    buffers: _BufferBounds,
    *,
    scratch_bounds: tuple[int, int] | None = None,
) -> ctypes.c_void_p | None:
    from flagmega.runtime.backends.triton.mr100_contracts import (
        _BF16_BYTES,
        _FP32_BYTES,
        _INT64_BYTES,
        _MOE_DOWN_Y_BYTES,
        _MOE_GATE_X_BYTES,
        _MOE_GATE_Y_BYTES,
        _MOE_IDS_BYTES,
        _MOE_IDS_COL,
        _MOE_RAW_X_BYTES,
        _MOE_RAW_X_COL,
        _PREFILL_TOKENS,
    )
    from flagmega.runtime.backends.triton.mr100_projection_plan import _check_bounds, _ranges_overlap

    _, workspace_frame, _ = frame
    base = workspace_frame + moe_spec.base_bytes
    raw_x_offset = base + _PREFILL_TOKENS * _BF16_BYTES * _MOE_RAW_X_COL
    if not _check_bounds(raw_x_offset, _MOE_RAW_X_BYTES, buffers.workspace_nbytes, _BF16_BYTES):
        return None
    raw_x_addr = buffers.workspace_ptr + raw_x_offset
    if (raw_x_addr % _BF16_BYTES) != 0:
        return None
    ids_offset = base + _PREFILL_TOKENS * _MOE_IDS_COL * _INT64_BYTES
    x_offset = base + _PREFILL_TOKENS * _BF16_BYTES * moe_spec.gate_x_col
    y_offset = base + _PREFILL_TOKENS * _BF16_BYTES * moe_spec.gate_y_col
    down_y_offset = base + _PREFILL_TOKENS * _FP32_BYTES * moe_spec.down_y_col
    if _ranges_overlap(raw_x_offset, _MOE_RAW_X_BYTES, ids_offset, _MOE_IDS_BYTES):
        return None
    if _ranges_overlap(raw_x_offset, _MOE_RAW_X_BYTES, x_offset, _MOE_GATE_X_BYTES):
        return None
    if _ranges_overlap(raw_x_offset, _MOE_RAW_X_BYTES, y_offset, _MOE_GATE_Y_BYTES):
        return None
    if _ranges_overlap(raw_x_offset, _MOE_RAW_X_BYTES, down_y_offset, _MOE_DOWN_Y_BYTES):
        return None
    if scratch_bounds is not None:
        scratch_addr, scratch_nbytes = scratch_bounds
        if scratch_addr <= 0 or scratch_nbytes <= 0:
            return None
        if _ranges_overlap(raw_x_addr, _MOE_RAW_X_BYTES, scratch_addr, scratch_nbytes):
            return None
    return ctypes.c_void_p(raw_x_addr)


def _direct_pair(specs, gate_index, op, dispatch_signatures):
    """Check that the preceding dispatch expands precisely this Gate/Up input."""
    from flagmega.runtime.backends.triton.mr100_contracts import _MOE_DISPATCH_FOR_GATE, _MOE_GATE_SPECS

    dispatch_index = gate_index - 1
    gate_spec = specs[gate_index]
    dispatch_spec = specs[dispatch_index]
    if not isinstance(gate_spec, Mapping) or not isinstance(dispatch_spec, Mapping):
        return None

    gate_symbol = gate_spec.get("entry_symbol")
    dispatch_symbol = dispatch_spec.get("entry_symbol")
    if not isinstance(gate_symbol, str) or not isinstance(dispatch_symbol, str):
        return None
    expected_dispatch_symbol = _MOE_DISPATCH_FOR_GATE.get(gate_symbol)
    if expected_dispatch_symbol is None or dispatch_symbol != expected_dispatch_symbol:
        return None
    moe_spec = _MOE_GATE_SPECS.get(gate_symbol)
    if moe_spec is None or moe_spec.layer_kind != op.layer_kind:
        return None

    if not _validate_dispatch_gate_bindings(dispatch_spec, gate_spec, op.layer):
        return None

    dispatch_bindings = dispatch_spec["argument_bindings"]
    last_idx = len(dispatch_bindings) - 1
    signature = (
        len(dispatch_bindings),
        tuple(
            "immediate" if i == last_idx and b.get("kind") is None else b.get("kind")
            for i, b in enumerate(dispatch_bindings)
        ),
    )
    prev_signature = dispatch_signatures.get(dispatch_symbol)
    if prev_signature is None:
        dispatch_signatures[dispatch_symbol] = signature
    elif prev_signature != signature:
        return None

    return dispatch_symbol, moe_spec


def _plan_moe_direct_ops(
    codegen: Mapping[str, object],
    specs: Sequence[Mapping[str, object]],
    ops: Mapping[int, _DenseOp | _MoeGateOp | _MoeDownOp],
    values: Sequence[int],
    strides: Sequence[int],
    buffers: _BufferBounds,
    *,
    scratch_bounds: tuple[int, int] | None = None,
) -> tuple[dict[int, _DenseOp | _MoeGateOp | _MoeDownOp], dict[int, _MoeDispatchSkipOp]] | None:
    from flagmega.runtime.backends.triton.mr100_contracts import (
        _BF16_BYTES,
        _EXPECTED_DISPATCH_CALLS,
        _INT64_BYTES,
        _LINEAR_LAYERS,
        _MOE_DISPATCH_PROGRAM_SHA256,
        _MOE_GATE_FOR_DISPATCH,
        _MOE_IDS_COL,
        _PREFILL_TOKENS,
        _QSA_LAYERS,
    )
    from flagmega.runtime.backends.triton.mr100_library import _verify_program_sources
    from flagmega.runtime.backends.triton.mr100_projection_plan import _frame_offsets

    if not _verify_program_sources(codegen, _MOE_DISPATCH_PROGRAM_SHA256):
        return None

    all_dispatch_indices: set[int] = set()
    for index, spec in enumerate(specs):
        if not isinstance(spec, Mapping):
            continue
        symbol = spec.get("entry_symbol")
        if isinstance(symbol, str) and symbol in _MOE_GATE_FOR_DISPATCH:
            all_dispatch_indices.add(index)

    upgraded_ops: dict[int, _DenseOp | _MoeGateOp | _MoeDownOp] = dict(ops)
    dispatch_skips: dict[int, _MoeDispatchSkipOp] = {}
    seen_dispatch_calls: set[tuple[str, int]] = set()
    dispatch_signatures: dict[str, tuple[int, tuple[object, ...]]] = {}
    linear_pairs = 0
    qsa_pairs = 0

    for gate_index, op in ops.items():
        if not isinstance(op, _MoeGateOp):
            continue
        if gate_index <= 0 or gate_index >= len(specs):
            return None
        dispatch_index = gate_index - 1
        if dispatch_index in ops or dispatch_index in dispatch_skips:
            return None
        pair = _direct_pair(specs, gate_index, op, dispatch_signatures)
        if pair is None:
            return None
        dispatch_symbol, moe_spec = pair
        dispatch_key = (dispatch_symbol, op.layer)
        if dispatch_key not in _EXPECTED_DISPATCH_CALLS or dispatch_key in seen_dispatch_calls:
            return None
        seen_dispatch_calls.add(dispatch_key)

        frame = _frame_offsets(moe_spec.layer_kind, op.layer, values, strides)
        if frame is None:
            return None
        expected_base = buffers.workspace_ptr + frame[1] + moe_spec.base_bytes
        expected_x_ptr = expected_base + _PREFILL_TOKENS * _BF16_BYTES * moe_spec.gate_x_col
        expected_y_ptr = expected_base + _PREFILL_TOKENS * _BF16_BYTES * moe_spec.gate_y_col
        expected_ids_ptr = expected_base + _PREFILL_TOKENS * _MOE_IDS_COL * _INT64_BYTES
        if op.x_ptr.value != expected_x_ptr or op.y_ptr.value != expected_y_ptr or op.ids_ptr.value != expected_ids_ptr:
            return None

        raw_x_ptr = _resolve_moe_direct_raw_x_ptr(
            moe_spec,
            frame,
            buffers,
            scratch_bounds=scratch_bounds,
        )
        if raw_x_ptr is None:
            return None

        upgraded_ops[gate_index] = _MoeGateOp(
            layer_kind=op.layer_kind,
            layer=op.layer,
            ids_ptr=op.ids_ptr,
            x_ptr=op.x_ptr,
            gate_w_ptr=op.gate_w_ptr,
            up_w_ptr=op.up_w_ptr,
            y_ptr=op.y_ptr,
            raw_x_ptr=raw_x_ptr,
        )
        dispatch_skips[dispatch_index] = _MoeDispatchSkipOp(
            layer_kind=op.layer_kind,
            layer=op.layer,
            gate_index=gate_index,
        )
        if moe_spec.layer_kind == "linear":
            linear_pairs += 1
        elif moe_spec.layer_kind == "qsa":
            qsa_pairs += 1
        else:
            return None

    if (
        linear_pairs != len(_LINEAR_LAYERS)
        or qsa_pairs != len(_QSA_LAYERS)
        or seen_dispatch_calls != _EXPECTED_DISPATCH_CALLS
        or set(dispatch_skips.keys()) != all_dispatch_indices
    ):
        return None
    return upgraded_ops, dispatch_skips
