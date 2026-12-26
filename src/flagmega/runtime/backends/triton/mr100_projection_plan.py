# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Mr100 projection plan."""

from __future__ import annotations

import ctypes
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from flagmega.runtime.backends.triton.mr100_contracts import (
    _BufferBounds,
    _DenseSpec,
    _MoeLayerSpec,
    _NativePrefillConfig,
)

from .mr100_adapters.batched_decode import MR100BatchedDecodeRunner as MR100BatchedDecodeRunner


@dataclass(frozen=True)
class _DenseOp:
    cfg: int
    k: int
    n: int
    x_ptr: ctypes.c_void_p
    w_ptr: ctypes.c_void_p
    y_ptr: ctypes.c_void_p
    can_cublas: bool = False


@dataclass(frozen=True)
class _MoeGateOp:
    layer_kind: str
    layer: int
    ids_ptr: ctypes.c_void_p
    x_ptr: ctypes.c_void_p
    gate_w_ptr: ctypes.c_void_p
    up_w_ptr: ctypes.c_void_p
    y_ptr: ctypes.c_void_p
    raw_x_ptr: ctypes.c_void_p | None = None


@dataclass(frozen=True)
class _MoeDispatchSkipOp:
    layer_kind: str
    layer: int
    gate_index: int


@dataclass(frozen=True)
class _MoeDownOp:
    layer_kind: str
    layer: int
    ids_ptr: ctypes.c_void_p
    x_ptr: ctypes.c_void_p
    down_w_ptr: ctypes.c_void_p
    y_ptr: ctypes.c_void_p


def _is_plain_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_bounds(offset: int, size: int, limit: int, alignment: int) -> bool:
    return offset >= 0 and size > 0 and offset + size <= limit and (alignment <= 1 or (offset % alignment) == 0)


def _ranges_overlap(start_a: int, size_a: int, start_b: int, size_b: int) -> bool:
    return start_a < start_b + size_b and start_b < start_a + size_a


def _extract_offset_table(codegen: Mapping[str, object]) -> tuple[Sequence[int], Sequence[int]] | None:
    from flagmega.runtime.backends.triton.mr100_contracts import _MIN_OFFSET_TABLE_LEN

    tables = codegen.get("function_offset_tables")
    if not isinstance(tables, Sequence) or isinstance(tables, (str, bytes)) or not tables:
        return None
    table = tables[0]
    if not isinstance(table, Mapping):
        return None
    values = table.get("values")
    strides = table.get("linear_strides")
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        return None
    if not isinstance(strides, Sequence) or isinstance(strides, (str, bytes)):
        return None
    if len(values) < _MIN_OFFSET_TABLE_LEN or len(strides) < _MIN_OFFSET_TABLE_LEN:
        return None
    for idx in range(_MIN_OFFSET_TABLE_LEN):
        if not _is_plain_int(values[idx]) or not _is_plain_int(strides[idx]):
            return None
    return values, strides


def _extract_token_arg_pos(codegen: Mapping[str, object]) -> int | None:
    from flagmega.runtime.backends.triton.mr100_contracts import (
        _RDATA_ROOT_INDEX,
        _TOKENS_ROOT_INDEX,
        _WORKSPACE_ROOT_INDEX,
    )

    raw_dynamic = codegen.get("dynamic_argument_indices")
    if not isinstance(raw_dynamic, Sequence) or isinstance(raw_dynamic, (str, bytes)):
        return None
    root_dynamic: list[int] = []
    for item in raw_dynamic:
        if not _is_plain_int(item):
            return None
        root_dynamic.append(item)
    if _RDATA_ROOT_INDEX in root_dynamic or _WORKSPACE_ROOT_INDEX in root_dynamic:
        return None
    if root_dynamic.count(_TOKENS_ROOT_INDEX) != 1:
        return None
    return root_dynamic.index(_TOKENS_ROOT_INDEX)


def _extract_offset_index(spec: Mapping[str, object]) -> int | None:
    bindings = spec.get("argument_bindings")
    if not isinstance(bindings, Sequence) or isinstance(bindings, (str, bytes)) or not bindings:
        return None
    last = bindings[-1]
    if not isinstance(last, Mapping):
        return None
    kind = last.get("kind")
    if kind is not None and kind != "immediate":
        return None
    value = last.get("value")
    if not _is_plain_int(value):
        return None
    return value


def _frame_offsets(
    layer_kind: str,
    layer: int,
    values: Sequence[int],
    strides: Sequence[int],
) -> tuple[int, int, int] | None:
    from flagmega.runtime.backends.triton.mr100_contracts import (
        _LINEAR_BASE_BYTES,
        _LINEAR_LAYERS,
        _PREFILL_TOKENS,
        _QSA_BASE_BYTES,
        _QSA_LAYERS,
        _QSA_WEIGHTS_BASE,
        _QSA_WEIGHTS_STRIDE,
        _QSA_WORKSPACE_FRAME,
    )

    if layer_kind == "linear":
        if layer not in _LINEAR_LAYERS:
            return None
        weights_idx = layer + 1
        workspace_idx = layer + 4
        weights_frame = values[weights_idx] + _PREFILL_TOKENS * strides[weights_idx]
        workspace_frame = values[workspace_idx] + _PREFILL_TOKENS * strides[workspace_idx]
        if weights_frame < 0 or workspace_frame < 0:
            return None
        return weights_frame, workspace_frame, _LINEAR_BASE_BYTES
    if layer_kind == "qsa":
        if layer not in _QSA_LAYERS:
            return None
        weights_frame = _QSA_WEIGHTS_BASE + ((layer - 150) // 2) * _QSA_WEIGHTS_STRIDE
        return weights_frame, _QSA_WORKSPACE_FRAME, _QSA_BASE_BYTES
    return None


def _build_dense_op(
    dense_spec: _DenseSpec,
    frame: tuple[int, int, int],
    buffers: _BufferBounds,
) -> _DenseOp | None:
    from flagmega.runtime.backends.triton.mr100_contracts import _BF16_BYTES, _PREFILL_TOKENS

    weights_frame, workspace_frame, base_bytes = frame
    x_offset = workspace_frame + base_bytes + (_PREFILL_TOKENS * dense_spec.sx) * _BF16_BYTES
    y_offset = workspace_frame + base_bytes + (_PREFILL_TOKENS * dense_spec.sy) * _BF16_BYTES
    w_offset = weights_frame + dense_spec.delta_bytes
    x_bytes = _PREFILL_TOKENS * dense_spec.k * _BF16_BYTES
    y_bytes = _PREFILL_TOKENS * dense_spec.n * _BF16_BYTES
    w_bytes = dense_spec.k * dense_spec.n * _BF16_BYTES
    if not _check_bounds(x_offset, x_bytes, buffers.workspace_nbytes, _BF16_BYTES):
        return None
    if not _check_bounds(y_offset, y_bytes, buffers.workspace_nbytes, _BF16_BYTES):
        return None
    if not _check_bounds(w_offset, w_bytes, buffers.rdata_nbytes, _BF16_BYTES):
        return None
    return _DenseOp(
        cfg=dense_spec.cfg,
        k=dense_spec.k,
        n=dense_spec.n,
        x_ptr=ctypes.c_void_p(buffers.workspace_ptr + x_offset),
        w_ptr=ctypes.c_void_p(buffers.rdata_ptr + w_offset),
        y_ptr=ctypes.c_void_p(buffers.workspace_ptr + y_offset),
        can_cublas=dense_spec.can_cublas,
    )


def _build_moe_gate_op(
    moe_spec: _MoeLayerSpec,
    layer: int,
    frame: tuple[int, int, int],
    buffers: _BufferBounds,
) -> _MoeGateOp | None:
    from flagmega.runtime.backends.triton.mr100_contracts import (
        _BF16_BYTES,
        _INT64_BYTES,
        _MOE_GATE_X_BYTES,
        _MOE_GATE_Y_BYTES,
        _MOE_IDS_BYTES,
        _MOE_IDS_COL,
        _MOE_WEIGHT_BYTES,
        _PREFILL_TOKENS,
    )

    weights_frame, workspace_frame, _ = frame
    ids_offset = workspace_frame + moe_spec.base_bytes + _PREFILL_TOKENS * _MOE_IDS_COL * _INT64_BYTES
    x_offset = workspace_frame + moe_spec.base_bytes + _PREFILL_TOKENS * _BF16_BYTES * moe_spec.gate_x_col
    y_offset = workspace_frame + moe_spec.base_bytes + _PREFILL_TOKENS * _BF16_BYTES * moe_spec.gate_y_col
    gate_w_offset = weights_frame + moe_spec.gate_delta
    up_w_offset = weights_frame + moe_spec.up_delta
    if not _check_bounds(ids_offset, _MOE_IDS_BYTES, buffers.workspace_nbytes, _INT64_BYTES):
        return None
    if not _check_bounds(x_offset, _MOE_GATE_X_BYTES, buffers.workspace_nbytes, _BF16_BYTES):
        return None
    if not _check_bounds(y_offset, _MOE_GATE_Y_BYTES, buffers.workspace_nbytes, _BF16_BYTES):
        return None
    if not _check_bounds(gate_w_offset, _MOE_WEIGHT_BYTES, buffers.rdata_nbytes, 1):
        return None
    if not _check_bounds(up_w_offset, _MOE_WEIGHT_BYTES, buffers.rdata_nbytes, 1):
        return None
    return _MoeGateOp(
        layer_kind=moe_spec.layer_kind,
        layer=layer,
        ids_ptr=ctypes.c_void_p(buffers.workspace_ptr + ids_offset),
        x_ptr=ctypes.c_void_p(buffers.workspace_ptr + x_offset),
        gate_w_ptr=ctypes.c_void_p(buffers.rdata_ptr + gate_w_offset),
        up_w_ptr=ctypes.c_void_p(buffers.rdata_ptr + up_w_offset),
        y_ptr=ctypes.c_void_p(buffers.workspace_ptr + y_offset),
    )


def _build_moe_down_op(
    moe_spec: _MoeLayerSpec,
    layer: int,
    frame: tuple[int, int, int],
    buffers: _BufferBounds,
) -> _MoeDownOp | None:
    from flagmega.runtime.backends.triton.mr100_contracts import (
        _BF16_BYTES,
        _FP32_BYTES,
        _INT64_BYTES,
        _MOE_DOWN_X_BYTES,
        _MOE_DOWN_Y_BYTES,
        _MOE_IDS_BYTES,
        _MOE_IDS_COL,
        _MOE_WEIGHT_BYTES,
        _PREFILL_TOKENS,
    )

    weights_frame, workspace_frame, _ = frame
    ids_offset = workspace_frame + moe_spec.base_bytes + _PREFILL_TOKENS * _MOE_IDS_COL * _INT64_BYTES
    x_offset = workspace_frame + moe_spec.base_bytes + _PREFILL_TOKENS * _BF16_BYTES * moe_spec.gate_y_col
    y_offset = workspace_frame + moe_spec.base_bytes + _PREFILL_TOKENS * _FP32_BYTES * moe_spec.down_y_col
    down_w_offset = weights_frame
    if not _check_bounds(ids_offset, _MOE_IDS_BYTES, buffers.workspace_nbytes, _INT64_BYTES):
        return None
    if not _check_bounds(x_offset, _MOE_DOWN_X_BYTES, buffers.workspace_nbytes, _BF16_BYTES):
        return None
    if not _check_bounds(y_offset, _MOE_DOWN_Y_BYTES, buffers.workspace_nbytes, _FP32_BYTES):
        return None
    if not _check_bounds(down_w_offset, _MOE_WEIGHT_BYTES, buffers.rdata_nbytes, 1):
        return None
    return _MoeDownOp(
        layer_kind=moe_spec.layer_kind,
        layer=layer,
        ids_ptr=ctypes.c_void_p(buffers.workspace_ptr + ids_offset),
        x_ptr=ctypes.c_void_p(buffers.workspace_ptr + x_offset),
        down_w_ptr=ctypes.c_void_p(buffers.rdata_ptr + down_w_offset),
        y_ptr=ctypes.c_void_p(buffers.workspace_ptr + y_offset),
    )


def _plan_dense_entry(
    dense_spec: _DenseSpec,
    layer: int,
    config: _NativePrefillConfig,
    values: Sequence[int],
    strides: Sequence[int],
    buffers: _BufferBounds,
) -> tuple[_DenseOp | None] | None:
    frame = _frame_offsets(dense_spec.layer_kind, layer, values, strides)
    if frame is None:
        return None
    if not config.dense:
        return (None,)
    op = _build_dense_op(dense_spec, frame, buffers)
    if op is None:
        return None
    return (op,)


def _plan_moe_entry(
    entry_symbol: str,
    layer: int,
    config: _NativePrefillConfig,
    values: Sequence[int],
    strides: Sequence[int],
    buffers: _BufferBounds,
    pending_moe_layer: tuple[str, int] | None,
) -> tuple[_MoeGateOp | _MoeDownOp | None, tuple[str, int] | None] | None:
    from flagmega.runtime.backends.triton.mr100_contracts import _MOE_DOWN_SPECS, _MOE_GATE_SPECS

    is_gate = entry_symbol in _MOE_GATE_SPECS
    if is_gate:
        moe_spec = _MOE_GATE_SPECS[entry_symbol]
    elif entry_symbol in _MOE_DOWN_SPECS:
        moe_spec = _MOE_DOWN_SPECS[entry_symbol]
    else:
        return None
    expected_pending = None if is_gate else (moe_spec.layer_kind, layer)
    if pending_moe_layer != expected_pending:
        return None
    frame = _frame_offsets(moe_spec.layer_kind, layer, values, strides)
    if frame is None:
        return None
    next_pending = (moe_spec.layer_kind, layer) if is_gate else None
    if not config.moe:
        return None, next_pending
    op = (
        _build_moe_gate_op(moe_spec, layer, frame, buffers)
        if is_gate
        else _build_moe_down_op(moe_spec, layer, frame, buffers)
    )
    if op is None:
        return None
    return op, next_pending


def _build_op_plan(
    specs: Sequence[Mapping[str, object]],
    config: _NativePrefillConfig,
    values: Sequence[int],
    strides: Sequence[int],
    buffers: _BufferBounds,
) -> dict[int, _DenseOp | _MoeGateOp | _MoeDownOp] | None:
    from flagmega.runtime.backends.triton.mr100_contracts import _DENSE_SPECS, _EXPECTED_CALLS, _PROGRAM_SHA256

    seen_calls: set[tuple[str, int]] = set()
    pending_moe_layer: tuple[str, int] | None = None
    ops: dict[int, _DenseOp | _MoeGateOp | _MoeDownOp] = {}

    for index, spec in enumerate(specs):
        entry_symbol = spec.get("entry_symbol")
        if not isinstance(entry_symbol, str) or entry_symbol not in _PROGRAM_SHA256:
            continue
        layer = _extract_offset_index(spec)
        if layer is None:
            return None
        call_key = (entry_symbol, layer)
        if call_key not in _EXPECTED_CALLS or call_key in seen_calls:
            return None
        seen_calls.add(call_key)

        if entry_symbol in _DENSE_SPECS:
            planned_dense = _plan_dense_entry(
                _DENSE_SPECS[entry_symbol],
                layer,
                config,
                values,
                strides,
                buffers,
            )
            if planned_dense is None:
                return None
            op: _DenseOp | _MoeGateOp | _MoeDownOp | None = planned_dense[0]
        else:
            planned_moe = _plan_moe_entry(
                entry_symbol,
                layer,
                config,
                values,
                strides,
                buffers,
                pending_moe_layer,
            )
            if planned_moe is None:
                return None
            op, pending_moe_layer = planned_moe

        if op is not None:
            ops[index] = op

    if seen_calls != _EXPECTED_CALLS or pending_moe_layer is not None:
        return None
    return ops
