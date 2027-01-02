# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for tensors operators."""

from __future__ import annotations

from dataclasses import replace

from flagmega.compiler.core.evaluator.providers.quantized_tensor import (
    QuantizedValue,
    bind_preencoded,
    reference_quantize,
)
from flagmega.compiler.core.evaluator.providers.registry import register_evaluator, weight_transform
from flagmega.ir.formats.weight_storage import (
    q4_0_to_planar,
    swap_nibbles,
    swizzle_block_scale,
    unswizzle_block_scale,
)
from flagmega.ir.ops.tensors.broadcast_to import _input_physical_shape
from flagmega.ir.types import DType, VectorType
from flagmega.ir.types.axis import normalize_axis
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.tensor_geometry import pack_physical as pack_physical
from flagmega.ir.types.tensor_geometry import unpack_physical as unpack_physical
from flagmega.ir.types.vector_storage import _pack_axes, _unpack_axes


@register_evaluator('tensors.bitcast')
def evaluate_bitcast(cls, node, arguments, context):
    value = cls.value.read(arguments).contiguous()
    source = tensor_of(context.types[cls.value.read(node.inputs)])
    target = tensor_of(node.type)
    target_dtype = context.torch_dtype(target.dtype)
    reinterpreted = value.view(target_dtype)

    source_outer = tuple(int(value.shape[index]) for index in range(source.rank))
    if source.rank == 0:
        target_outer = () if target.rank == 0 else (
            source.dtype.itemsize // target.dtype.itemsize,
        )
    else:
        target_outer = list(source_outer)
        target_outer[-1] = (
            target_outer[-1]
            * source.dtype.itemsize
            // target.dtype.itemsize
        )
        target_outer = tuple(target_outer)
    lanes = target.dtype.lanes if isinstance(target.dtype, VectorType) else ()
    return reinterpreted.reshape((*target_outer, *lanes))


@register_evaluator('tensors.broadcast_to')
def evaluate_broadcast_to(cls, node, arguments, context):
    value = cls.value.read(arguments)
    tensor = tensor_of(node.type)
    lanes = getattr(tensor.dtype, "lanes", ())
    source = tensor_of(context.types[cls.value.read(node.inputs)])
    shape = tuple(dim.fixed_value if dim.is_fixed else dim.evaluate(context.dimension_bindings)
                  for dim in tensor.shape)
    dtype = tensor.dtype.elem_type if lanes else tensor.dtype
    return (value.to(context.torch_dtype(dtype))
            .reshape(_input_physical_shape(value.shape, source, tensor)).expand((*shape, *lanes)).contiguous())


@register_evaluator('tensors.cast')
def evaluate_cast(cls, node, arguments, context):
    return cls.value.read(arguments).to(
        dtype=context.torch_dtype(tensor_of(node.type).dtype)
    )


@register_evaluator('tensors.concat')
def evaluate_concat(cls, node, arguments, context):
    axis = normalize_axis(node.attrs["axis"], tensor_of(node.type).rank)
    return context.torch.cat(tuple(arguments), dim=axis).contiguous()


def evaluate_weight_storage_recipe(cls, node, arguments, context):
    transform = node.attrs["transform"]
    if transform == "packed_rows":
        return arguments[0][list(node.attrs["options"]["row_indices"])]
    if transform == "iq4xs_rows":
        from flagmega.ir.formats.matrix_rows import requantize_rows

        weight, = arguments
        result = requantize_rows(weight.detach().cpu().numpy(), **node.attrs["options"])
        return context.torch.from_numpy(result).to(weight.device)
    if transform == "swap_nibbles":
        return swap_nibbles(arguments[0])
    if transform == "unswizzle_block_scale":
        value = arguments[0].contiguous().view(context.torch.uint8)
        return unswizzle_block_scale(value, **node.attrs["options"]).contiguous()
    if transform == "swizzle_block_scale":
        value = arguments[0].contiguous().view(context.torch.uint8)
        return swizzle_block_scale(value, **node.attrs["options"]).contiguous()
    if transform == "dequantize_nvfp4":
        from flagmega.compiler.core.evaluator.providers.tensor_helpers import dequantize_e2m1

        options = node.attrs["options"]
        return dequantize_e2m1(*arguments, swizzled=options["swizzled"],
                               dtype=context.torch_dtype(DType(options["dtype"])))
    if transform == "u8_as_f16":
        return arguments[0].to(context.torch_dtype(DType.FLOAT16)).add_(256)
    if transform == "q4_0_planar":
        return q4_0_to_planar(arguments[0], **node.attrs.get("options", {}))
    return weight_transform(transform)(cls, node, arguments, context)


@register_evaluator('tensors.gather')
def evaluate_gather(cls, node, arguments, context):
    value = cls.value.read(arguments)
    indices = cls.indices.read(arguments)
    axis = int(node.attrs["axis"])
    if indices.dtype in (context.torch_dtype(DType.INT32), ):
        indices = indices.to(context.torch_dtype(DType.INT64))
    if axis in (0, -value.ndim) and indices.ndim == 1 and value.ndim > 1:
        return value.index_select(0, indices)
    return value.gather(axis, indices)


def evaluate_pack(cls, node, arguments, context):
    value = arguments[0]
    input_type = tensor_of(context.types[node.inputs[0]])
    lanes = tuple(int(item) for item in node.attrs["lanes"])
    axes = _pack_axes(node.attrs, len(lanes), input_type.rank)
    old_lanes = input_type.dtype.lanes if isinstance(input_type.dtype, VectorType) else ()
    return pack_physical(value, input_type.rank, lanes, axes, old_lanes)


@register_evaluator('tensors.pad')
def evaluate_pad(cls, node, arguments, context):
    value = cls.value.read(arguments)
    value_type = tensor_of(context.types[cls.value.read(node.inputs)])
    pads = tuple(int(item) for item in node.attrs["pad_end"])
    output_shape = list(value.shape)
    for axis, pad in enumerate(pads):
        output_shape[axis] += pad
    output = value.new_full(tuple(output_shape), node.attrs["pad_value"])
    slices = tuple(slice(0, int(value.shape[axis])) for axis in range(value_type.rank))
    output[slices] = value
    return output


@register_evaluator('tensors.permute')
def evaluate_permute(cls, node, arguments, context):
    value = cls.value.read(arguments)
    outer_axes = tuple(int(axis) for axis in node.attrs["axes"])
    # VectorType lanes are physical trailing dimensions, not logical
    # tensor axes named by this op.  Preserve them after permuting only the
    # outer tensor rank.
    lane_axes = tuple(range(len(outer_axes), value.ndim))
    return value.permute(*outer_axes, *lane_axes).contiguous()


@register_evaluator('tensors.reshape')
def evaluate_reshape(cls, node, arguments, context):
    value = cls.value.read(arguments)
    input_type = tensor_of(context.types[cls.value.read(node.inputs)])
    output_type = tensor_of(node.type)
    shape = tuple(dimension.evaluate(context.dimension_bindings) for dimension in output_type.shape)
    lane_shape = (
        tuple(int(lane) for lane in input_type.dtype.lanes)
        if hasattr(input_type.dtype, "lanes")
        else ()
    )
    return value.reshape((*shape, *lane_shape)).contiguous()


@register_evaluator('tensors.slice')
def evaluate_slice(cls, node, arguments, context):
    value = cls.value.read(arguments)
    tensor = tensor_of(context.types[cls.value.read(node.inputs)])
    for axis in cls.dynamic_last_axes(tensor, node.attrs):
        value = value.narrow(axis, value.shape[axis] - 1, 1)
    for axis, indices in cls.ranges(tensor, node.attrs):
        index = context.torch.tensor(list(indices), dtype=context.torch.int64, device=value.device)
        value = value.index_select(axis, index)
    return value.contiguous()


@register_evaluator('tensors.slice_to_shape')
def evaluate_slice_to_shape(cls, node, arguments, context):
    value = cls.value.read(arguments)
    value_type = tensor_of(context.types[cls.value.read(node.inputs)])
    shape = tuple(int(item) for item in node.attrs["shape"])
    slices = tuple(slice(0, extent) for extent in shape)
    slices += tuple(slice(None) for _ in range(value.ndim - value_type.rank))
    return value[slices].contiguous()


@register_evaluator('tensors.top_k')
def evaluate_top_k(cls, node, arguments, context):
    value = cls.value.read(arguments)
    axis = int(node.attrs["axis"])
    # A sorted result also satisfies sorted=False's unspecified ordering.
    # Stable sort implements ONNX/nncase's lower-index tie rule explicitly;
    # torch.topk alone does not guarantee it.
    order = context.torch.argsort(value, dim=axis, descending=node.attrs["largest"], stable=True)
    indices = order.narrow(axis, 0, node.attrs["k"])
    if axis in (0, -value.ndim) and indices.ndim == 1 and value.ndim > 1:
        return value.index_select(0, indices)
    return value.gather(axis, indices), indices.to(context.torch_dtype(DType(node.attrs["index_dtype"])))


def evaluate_unpack(cls, node, arguments, context):
    value = arguments[0]
    input_type = tensor_of(context.types[node.inputs[0]])
    assert isinstance(input_type.dtype, VectorType)
    axes = _unpack_axes(node.attrs, input_type)
    return unpack_physical(value, input_type.rank, input_type.dtype.lanes, axes)


@register_evaluator('tensors.quantize')
def evaluate_quantize(cls, node, arguments, context):
    if "logical_width" in node.attrs:
        return bind_preencoded(
            context.torch, arguments[0], arguments[1] if len(arguments) >= 2 else None, node.type, node.attrs,
            tensor_scale=arguments[2] if len(arguments) == 3 else None,
        )
    return reference_quantize(context.torch, arguments[0], node.type)


@register_evaluator('tensors.dequantize')
def evaluate_dequantize(cls, node, arguments, context):
    return arguments[0].data.to(context.torch_dtype(node.type.dtype))


@register_evaluator('tensors.repack')
def evaluate_repack(cls, node, arguments, context):
    if "transform" in node.attrs:
        return evaluate_weight_storage_recipe(cls, node, arguments, context)
    if "dtype" in node.attrs:
        from flagmega.ir.ops.tensors.bitcast import Bitcast

        return evaluate_bitcast(Bitcast, node, arguments, context)
    if "lanes" in node.attrs:
        return evaluate_pack(cls, node, arguments, context)
    if "axes" in node.attrs or "axis" in node.attrs:
        return evaluate_unpack(cls, node, arguments, context)
    value = arguments[0]
    if isinstance(value, QuantizedValue):
        return replace(value, type=node.type)
    if node.type.layout.storage.kind == "col_major" and value.ndim >= 2:
        order = tuple(reversed(range(node.type.rank))) + tuple(range(node.type.rank, value.ndim))
        inverse = tuple(order.index(i) for i in range(value.ndim))
        return value.permute(order).contiguous().permute(inverse)
    return value.contiguous()
