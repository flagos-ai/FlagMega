# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for tir operators."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.compiler.core.evaluator.providers.registry import register_evaluator
from flagmega.errors import EvaluationError
from flagmega.ir.ops.nn.norm.norm_common import norm_stats_value, normalize_axis, unpack_default_vector
from flagmega.ir.tir.kernels.native_contracts import native_kernel_contract
from flagmega.ir.types.distributed_inference import tensor_of


@register_evaluator("tir.kernel")
def evaluate_native_kernel(cls, node, arguments, context):
    contract = native_kernel_contract(node.attrs["semantic_op"])
    if contract is None or contract.evaluate is None:
        raise EvaluationError("Torch evaluator does not support op 'tir.kernel'.", node_id=node.id)
    return contract.evaluate(node, arguments, context)


@register_evaluator('tir.buffer_subspan')
def evaluate_buffer_subspan(cls, node, arguments, context):
    value = cls.value.read(arguments)
    slices = tuple(
        slice(start, start + size) for start, size in zip(node.attrs["offsets"], node.attrs["shape"], strict=False)
    )
    return value[slices]


@register_evaluator('tir.buffer_view')
def evaluate_buffer_view(cls, node, arguments, context):
    return cls.value.read(arguments)


@register_evaluator('tir.ref_slice')
def evaluate_ref_slice(cls, node, arguments, context):
    value = cls.value.read(arguments)
    index = int(cls.index.read(arguments).item())
    length = int(node.attrs["length"])
    method = getattr(value, "__flagmega_ref_slice__", None)
    if method is not None:
        return method(index, length)
    if isinstance(value, Mapping):
        passthrough = frozenset(node.attrs.get("passthrough_fields", ()))
        if any(not 0 <= index <= field.shape[0] - length for name, field in value.items() if name not in passthrough):
            raise EvaluationError("RefSlice index is outside the reference extent.")
        return {name: field if name in passthrough else field[index:index + length] for name, field in value.items()}
    raise EvaluationError("Reference backing must implement __flagmega_ref_slice__ or expose a field mapping.")


@register_evaluator("nn.norm_stats")
def evaluate_norm_stats(cls, node, arguments, context):
    from flagmega.ir.ops.compute_profile import require_host_reference

    require_host_reference(node)
    value_type = tensor_of(context.types[cls.value.read(node.inputs)])
    value = unpack_default_vector(cls.value.read(arguments), value_type)
    group = node.attrs.get("reduction_group_size", 1)
    if group > 1 or node.attrs.get("reduction_order", "unspecified") != "unspecified":
        torch = context.torch
        axis = normalize_axis(int(node.attrs["axis"]), value.ndim)
        outer = value.shape[:axis]
        if node.attrs.get("reduction_order") == "tile_fma":
            from flagmega.compiler.core.evaluator.math_ref.fp_emulation.norm import tiled_squares

            square, total = tiled_squares(
                value.float(),
                axis=axis,
                group=group,
                block=node.attrs["reduction_block_size"],
                torch=torch,
                traversal=node.attrs.get("reduction_block_traversal", "forward"),
            )
            grouped = None
        elif node.attrs.get("reduction_order") == "group_fma":
            from flagmega.compiler.core.evaluator.math_ref.fp_emulation.norm import grouped_squares

            square, total = grouped_squares(
                value.float(),
                axis=axis,
                group=group,
                seed=node.attrs.get("reduction_group_seed_index", 0),
                torch=torch,
            )
        else:
            grouped = value.float().reshape(*outer, -1, group)
            square = torch.zeros_like(grouped[..., 0])
            total = torch.zeros_like(square)
            for column in range(group):
                square = square + grouped[..., column].square()
                if node.attrs["use_mean"]:
                    total = total + grouped[..., column]
        count = square.shape[-1]
        tile = 1 << (count - 1).bit_length()
        square = torch.nn.functional.pad(square, (0, tile - count))
        total = torch.nn.functional.pad(total, (0, tile - count))
        tree_group = node.attrs.get("reduction_tree_group_size")
        if tree_group is not None:
            square = square.reshape(*outer, -1, tree_group)
            total = total.reshape(*outer, -1, tree_group)
            local_lanes = torch.arange(tree_group, device=value.device)
            local_mask = tree_group // 2
            while local_mask:
                square = square + square.index_select(-1, local_lanes ^ local_mask)
                total = total + total.index_select(-1, local_lanes ^ local_mask)
                local_mask //= 2
            square, total = square[..., 0], total[..., 0]
            tile //= tree_group
        lanes = torch.arange(tile, device=value.device)
        mask = tile // 2
        while mask:
            square = square + square.index_select(-1, lanes ^ mask)
            total = total + total.index_select(-1, lanes ^ mask)
            mask //= 2
        shape = (1, *outer, *((1,) * (value.ndim - axis)))
        square = square[..., :1].reshape(shape)
        return torch.cat((total[..., :1].reshape(shape), square), dim=0) if node.attrs["use_mean"] else square
    return norm_stats_value(
        value,
        axis=int(node.attrs["axis"]),
        use_mean=bool(node.attrs["use_mean"]),
    )
