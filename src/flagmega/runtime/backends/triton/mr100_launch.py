# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Mr100 launch."""

from __future__ import annotations

import ctypes
from collections.abc import Mapping, Sequence

from flagmega.runtime.backends.triton.mr100_contracts import (
    NativePrefillStats,
    _BufferBounds,
    _NativeLibrary,
    _PinnedBuffers,
)
from flagmega.runtime.backends.triton.mr100_projection_plan import (
    _DenseOp,
    _MoeDispatchSkipOp,
    _MoeDownOp,
    _MoeGateOp,
)

from .mr100_adapters.batched_decode import MR100BatchedDecodeRunner as MR100BatchedDecodeRunner


class _NativeLaunchPeer:
    """Launch peer wrapping a BoundProgram for MR-V100 native 2048-token prefill."""

    def __init__(
        self,
        wrapped: object,
        adapter: _Mr100NativePrefillAdapter,
        op: _DenseOp | _MoeGateOp | _MoeDownOp,
    ) -> None:
        self._wrapped = wrapped
        self._adapter = adapter
        self._op = op

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)

    def launch(self, *args, stream=None, **kwargs) -> None:
        from flagmega.runtime.backends.triton.mr100_contracts import _PREFILL_TOKENS
        from flagmega.runtime.backends.triton.mr100_projection_plan import _is_plain_int

        adapter = self._adapter
        token_pos = adapter.token_arg_pos
        if adapter.packed_weights and (
            token_pos >= len(args) or not _is_plain_int(args[token_pos]) or args[token_pos] != _PREFILL_TOKENS
        ):
            raise RuntimeError("Packed MR100 projections require a full prefill chunk")
        if token_pos >= len(args):
            adapter.stats.fallbacks += 1
            self._wrapped.launch(*args, stream=stream, **kwargs)
            return
        tokens = args[token_pos]
        if not _is_plain_int(tokens) or tokens != _PREFILL_TOKENS:
            adapter.stats.fallbacks += 1
            self._wrapped.launch(*args, stream=stream, **kwargs)
            return
        adapter.launch_op(self._op, stream)


class _NativeDispatchSkipPeer:
    """No-op launch peer skipping confirmed MoE dispatch when direct gate is active."""

    def __init__(
        self,
        wrapped: object,
        adapter: _Mr100NativePrefillAdapter,
        op: _MoeDispatchSkipOp,
    ) -> None:
        self._wrapped = wrapped
        self._adapter = adapter
        self._op = op

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)

    def launch(self, *args, stream=None, **kwargs) -> None:
        from flagmega.runtime.backends.triton.mr100_contracts import _PREFILL_TOKENS
        from flagmega.runtime.backends.triton.mr100_projection_plan import _is_plain_int

        adapter = self._adapter
        token_pos = adapter.token_arg_pos
        if token_pos >= len(args):
            self._wrapped.launch(*args, stream=stream, **kwargs)
            return
        tokens = args[token_pos]
        if not _is_plain_int(tokens) or tokens != _PREFILL_TOKENS:
            self._wrapped.launch(*args, stream=stream, **kwargs)
            return
        if not adapter.try_skip_moe_dispatch(self._op):
            self._wrapped.launch(*args, stream=stream, **kwargs)


class _Mr100NativePrefillAdapter:
    """Per-runtime MR-V100 native prefill bindings and pre-allocated scratch."""

    def __init__(
        self,
        *,
        torch,
        device,
        library: _NativeLibrary,
        stats: NativePrefillStats,
        token_arg_pos: int,
        pinned: _PinnedBuffers,
        ops: dict[int, _DenseOp | _MoeGateOp | _MoeDownOp],
        dispatch_skips: dict[int, _MoeDispatchSkipOp] | None = None,
        use_cublas_dense: bool = False,
        packed_weights: bool = False,
    ) -> None:
        self._torch = torch
        self._device = device
        self._library = library
        self.stats = stats
        self.token_arg_pos = token_arg_pos
        self._pinned = pinned
        self._ops = ops
        self._dispatch_skips = dispatch_skips or {}
        self._use_cublas_dense = use_cublas_dense
        self.packed_weights = packed_weights
        self._wrapped_direct_gates: set[int] = set()
        self._last_group_key: tuple[str, int, int] | None = None

    def wrap(self, index: int, program: object) -> object:
        from flagmega.runtime.backends.triton.mr100_projection_plan import _DenseOp, _MoeGateOp

        op = self._ops.get(index)
        if op is not None:
            self.stats.registered += 1
            if isinstance(op, _DenseOp):
                self.stats.dense_registered += 1
            else:
                self.stats.moe_registered += 1
                if isinstance(op, _MoeGateOp) and op.raw_x_ptr is not None:
                    self._wrapped_direct_gates.add(index)
            return _NativeLaunchPeer(program, self, op)
        skip_op = self._dispatch_skips.get(index)
        if skip_op is not None:
            return _NativeDispatchSkipPeer(program, self, skip_op)
        return program

    def try_skip_moe_dispatch(self, op: _MoeDispatchSkipOp) -> bool:
        from flagmega.runtime.backends.triton.mr100_projection_plan import _MoeGateOp

        if self._library.fm_gate_direct is None:
            return False
        if op.gate_index not in self._wrapped_direct_gates:
            return False
        gate_op = self._ops.get(op.gate_index)
        if (
            not isinstance(gate_op, _MoeGateOp)
            or gate_op.layer_kind != op.layer_kind
            or gate_op.layer != op.layer
            or gate_op.raw_x_ptr is None
        ):
            return False
        self.stats.moe_dispatch_skips += 1
        return True

    def _launch_dense_op(self, op: _DenseOp, stream_arg: ctypes.c_void_p) -> None:
        if self._use_cublas_dense:
            cfg = 100 if op.can_cublas else 101
        else:
            mcfg = self._library.mma_dense_cfg
            if isinstance(mcfg, Mapping):
                cfg = int(mcfg.get((op.k, op.n), 0))
            elif mcfg is not None:
                cfg = int(mcfg)
            else:
                cfg = op.cfg
        rc = self._library.fm_dense(cfg, op.k, op.n, op.x_ptr, op.w_ptr, op.y_ptr, stream_arg)
        if rc != 0:
            raise RuntimeError(f"MR100 fm_dense failed with status {rc}")
        self.stats.launched += 1
        self.stats.dense_launched += 1

    def _launch_moe_gate_op(
        self,
        op: _MoeGateOp,
        stream_handle: int,
        stream_arg: ctypes.c_void_p,
        scratch_ptr: ctypes.c_void_p,
    ) -> None:
        gate_w_ptr = op.gate_w_ptr
        up_w_ptr = op.up_w_ptr
        if self._library.fm_pack_gate is not None:
            gate_w_ptr = self._pinned.pack0_ptr
            up_w_ptr = self._pinned.pack1_ptr
            rc = self._library.fm_pack_gate(op.gate_w_ptr, gate_w_ptr, stream_arg)
            if rc != 0:
                raise RuntimeError(f"MR100 fm_pack_gate(gate) failed with status {rc}")
            rc = self._library.fm_pack_gate(op.up_w_ptr, up_w_ptr, stream_arg)
            if rc != 0:
                raise RuntimeError(f"MR100 fm_pack_gate(up) failed with status {rc}")
        rc = self._library.fm_group(op.ids_ptr, scratch_ptr, stream_arg)
        if rc != 0:
            raise RuntimeError(f"MR100 fm_group failed with status {rc}")
        if op.raw_x_ptr is not None and self._library.fm_gate_direct is not None:
            rc = self._library.fm_gate_direct(
                op.raw_x_ptr, gate_w_ptr, up_w_ptr, scratch_ptr, op.y_ptr, stream_arg
            )
            if rc != 0:
                raise RuntimeError(f"MR100 fm_gate_direct failed with status {rc}")
            self.stats.moe_direct_launched += 1
        else:
            rc = self._library.fm_gate(op.x_ptr, gate_w_ptr, up_w_ptr, scratch_ptr, op.y_ptr, stream_arg)
            if rc != 0:
                raise RuntimeError(f"MR100 fm_gate failed with status {rc}")
        self._last_group_key = (op.layer_kind, op.layer, stream_handle)
        self.stats.launched += 1
        self.stats.moe_launched += 1

    def launch_op(self, op: _DenseOp | _MoeGateOp | _MoeDownOp, stream) -> None:
        from flagmega.runtime.backends.triton.mr100_library import _resolve_cuda_stream

        stream_handle = _resolve_cuda_stream(self._torch, self._device, stream)
        stream_arg = ctypes.c_void_p(stream_handle)
        scratch_ptr = self._pinned.scratch_ptr
        if isinstance(op, _DenseOp):
            self._launch_dense_op(op, stream_arg)
            return
        if isinstance(op, _MoeGateOp):
            self._launch_moe_gate_op(op, stream_handle, stream_arg, scratch_ptr)
            return
        group_key = (op.layer_kind, op.layer, stream_handle)
        if self._last_group_key != group_key:
            rc = self._library.fm_group(op.ids_ptr, scratch_ptr, stream_arg)
            if rc != 0:
                raise RuntimeError(f"MR100 fm_group failed with status {rc}")
        self._last_group_key = None
        down_w_ptr = op.down_w_ptr
        if self._library.fm_pack_down is not None:
            down_w_ptr = self._pinned.pack0_ptr
            rc = self._library.fm_pack_down(op.down_w_ptr, down_w_ptr, stream_arg)
            if rc != 0:
                raise RuntimeError(f"MR100 fm_pack_down failed with status {rc}")
        rc = self._library.fm_down(op.x_ptr, down_w_ptr, scratch_ptr, op.y_ptr, stream_arg)
        if rc != 0:
            raise RuntimeError(f"MR100 fm_down failed with status {rc}")
        self.stats.launched += 1
        self.stats.moe_launched += 1


def _validate_root_buffers(
    torch,
    arguments: Sequence[object],
    resolved_device,
) -> tuple[object, object, _BufferBounds] | None:
    from flagmega.runtime.backends.triton.mr100_contracts import (
        _RDATA_ROOT_INDEX,
        _TOKENS_ROOT_INDEX,
        _WORKSPACE_ROOT_INDEX,
    )

    if len(arguments) <= max(_RDATA_ROOT_INDEX, _WORKSPACE_ROOT_INDEX, _TOKENS_ROOT_INDEX):
        return None
    rdata = arguments[_RDATA_ROOT_INDEX]
    workspace = arguments[_WORKSPACE_ROOT_INDEX]
    if not isinstance(rdata, torch.Tensor) or not isinstance(workspace, torch.Tensor):
        return None
    if not rdata.is_cuda or not workspace.is_cuda:
        return None
    if not rdata.is_contiguous() or not workspace.is_contiguous():
        return None
    if rdata.device != resolved_device or workspace.device != resolved_device:
        return None
    rdata_ptr = int(rdata.data_ptr())
    rdata_nbytes = int(rdata.numel()) * int(rdata.element_size())
    workspace_ptr = int(workspace.data_ptr())
    workspace_nbytes = int(workspace.numel()) * int(workspace.element_size())
    if rdata_ptr <= 0 or rdata_nbytes <= 0 or workspace_ptr <= 0 or workspace_nbytes <= 0:
        return None
    bounds = _BufferBounds(
        rdata_ptr=rdata_ptr,
        rdata_nbytes=rdata_nbytes,
        workspace_ptr=workspace_ptr,
        workspace_nbytes=workspace_nbytes,
    )
    return rdata, workspace, bounds
