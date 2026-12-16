# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gate a shared contribution and inject the merged residual into streams."""

from math import isfinite

from flagmega.ir.ops.core import OpCostFactors, _local_cost_type, tensor_elements, tensor_nbytes
from flagmega.errors import IRSchemaError, NumpyMaterializationUnsupported
from flagmega.ir.distributed_inference import all_broadcast, placement_of, tensor_of
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition, variadic_input_parameter
from flagmega.ir.ops.math.matmul import matmul_value
from flagmega.ir.type_pattern import has_rank, is_tensor
from flagmega.ir.types import DType


@op_definition("nn.gated_residual_inject", namespace="nn", functional_name="gated_residual_inject",
               display_name="NN.GatedResidualInject")
class GatedResidualInject(OpDefinition):
    streams = input_parameter(is_tensor() & has_rank(2))
    activation = input_parameter(is_tensor() & has_rank(2))
    gate_weight = input_parameter(is_tensor() & has_rank(2))
    shared_down = input_parameter(is_tensor() & has_rank(2))
    routed_out = input_parameter(is_tensor() & has_rank(2))
    inject_gate = input_parameter(is_tensor() & has_rank(2))
    route_scores = variadic_input_parameter(is_tensor() & has_rank(2))
    inject_offset = attribute_parameter(default=0)
    apply_inject_scale = attribute_parameter(default=False)
    inject_pre_scale = attribute_parameter(default=0.25)
    inject_post_scale = attribute_parameter(default=2.0)
    gate_reduction = attribute_parameter(default="sum")
    round_output_bf16 = attribute_parameter(default=False)
    supports_broadcast_lifting = False
    const_evaluable = False
    numpy_materializable = True

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        if (type(attrs["inject_offset"]) is not int or attrs["inject_offset"] < 0
                or type(attrs["apply_inject_scale"]) is not bool or attrs["gate_reduction"] not in ("sum", "matmul")):
            raise IRSchemaError("Invalid gated residual injection offset, scaling flag or gate reduction.")
        for name in ("inject_pre_scale", "inject_post_scale"):
            value = attrs[name]
            if type(value) not in (float, int) or not isfinite(value):
                raise IRSchemaError(f"GatedResidualInject {name} must be finite.")
            attrs[name] = float(value)
        if type(attrs["round_output_bf16"]) is not bool:
            raise IRSchemaError("GatedResidualInject round_output_bf16 must be boolean.")
        if not attrs["round_output_bf16"]:
            del attrs["round_output_bf16"]
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        types = tuple(node.type for node in inputs)
        if placement_of(*types) is not None and not all(map(all_broadcast, types)):
            raise IRSchemaError("GatedResidualInject requires replicated operands.")
        tensors = tuple(map(tensor_of, types))
        if len(tensors) not in (6, 7) or any(
                (t.dtype != DType.FLOAT32 and (i != 2 or t.dtype != DType.BFLOAT16))
                or not all(d.is_fixed and d.fixed_value >= 1 for d in t.shape)
                or i != 4 and t.shape[0].fixed_value != 1 for i, t in enumerate(tensors)):
            raise IRSchemaError("GatedResidualInject requires static FP32 rows with FP32 or BF16 gate weights.")
        streams, activation, weight, shared, routed, injection = (t.shape[1].fixed_value for t in tensors[:6])
        routes = tensors[4].shape[0].fixed_value
        if routes != (tensors[6].shape[1].fixed_value if len(tensors) == 7 else 1):
            raise IRSchemaError("GatedResidualInject requires one score per routed expert.")
        gates, leftover = divmod(streams, shared)
        if activation != weight or shared != routed or leftover or attrs["inject_offset"] + gates > injection:
            raise IRSchemaError("GatedResidualInject requires matching projection widths and one gate per stream.")
        return types[0]

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        tensors = tuple(_local_cost_type(node.type) for node in inputs)
        reads = tuple(tensor_nbytes(tensor) for tensor in tensors)
        output = _local_cost_type(return_type)
        elements, written = tensor_elements(output), tensor_nbytes(output)
        width, projection = tensors[3].shape[1].value, tensors[1].shape[1].value
        if None in (*reads, elements, written, width, projection) or not width:
            return None
        gates = elements // width
        gate_ops = 5 * gates if attrs.get("apply_inject_scale", False) else 0
        route_ops = (2 * tensors[4].shape[0].fixed_value - 1) * elements if len(tensors) == 7 else 0
        return OpCostFactors(
            simt_fma_operations=projection,
            elementwise_operations=2 * elements + 2 * width + gate_ops + route_ops + 4,
            chip_global_memory_load_bytes=sum(reads),
            chip_global_memory_store_bytes=written,
        )

    @classmethod
    def evaluate(cls, node, arguments, context):
        streams, activation, weight, shared, routed, injection, *scores = arguments
        weight = weight.float()
        if scores:
            routed = _reduce_routes(routed, scores[0])
        if node.attrs["gate_reduction"] == "matmul":
            logit = matmul_value(activation, weight.transpose(-2, -1), None, context)
        else:
            logit = (activation * weight).sum(dim=-1, keepdim=True)
        count = streams.shape[1] // shared.shape[1]
        start = node.attrs["inject_offset"]
        gate = injection[:, start:start + count]
        if node.attrs["apply_inject_scale"]:
            gate = (gate * node.attrs["inject_pre_scale"]).sigmoid() * node.attrs["inject_post_scale"]
        merged = routed + shared * logit.sigmoid()
        result = streams + (merged[:, None, :] * gate[:, :, None]).reshape(streams.shape)
        return result.bfloat16().float() if node.attrs.get("round_output_bf16") else result

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        if node.attrs.get("round_output_bf16"):
            raise NumpyMaterializationUnsupported("BF16 residual rounding uses the PyTorch evaluator.")
        np = context.numpy
        streams, activation, weight, shared, routed, injection, *scores = arguments
        weight = weight.astype(np.float32, copy=False)
        if scores:
            routed = _reduce_routes(routed, scores[0])
        logit = (activation @ weight.T if node.attrs["gate_reduction"] == "matmul"
                 else np.sum(activation * weight, axis=-1, keepdims=True))
        count = streams.shape[1] // shared.shape[1]
        start = node.attrs["inject_offset"]
        gate = injection[:, start:start + count]
        if node.attrs["apply_inject_scale"]:
            gate = node.attrs["inject_post_scale"] / (1.0 + np.exp(-gate * node.attrs["inject_pre_scale"]))
        merged = routed + shared * (1.0 / (1.0 + np.exp(-logit)))
        return streams + (merged[:, None, :] * gate[:, :, None]).reshape(streams.shape)


def _reduce_routes(parts, scores):
    routed = parts[0:1] * scores[0, 0]
    for i in range(1, parts.shape[0]):
        routed = routed + parts[i:i + 1] * scores[0, i]
    return routed
