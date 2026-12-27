# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""State update and gated-value stage of decomposed Gated DeltaNet."""

import math
from collections.abc import Mapping, Sequence

from flagmega.errors import IRSchemaError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import (
    PURE,
    SBP,
    DistributedType,
    Effect,
    IRType,
    Node,
    RefType,
    TupleType,
    effect,
    tensor_type,
)
from flagmega.ir.formats.quantized import matrix_width
from flagmega.ir.ops.core import (
    OpCost,
    OpCostFactors,
    OpDefinition,
    _local_cost_type,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_nbytes,
    variadic_input_parameter,
)
from flagmega.ir.ops.nn.recurrent.gdn_convolution import _has_replicated_physical_blocks, gdn_partial_work
from flagmega.ir.schemas.states.gdn import GDN_UPDATES_REF, gdn_state_config_from_type, is_ragged_gdn_type
from flagmega.ir.types.distributed_inference import all_broadcast, placement_of, tensor_of
from flagmega.ir.types.distributed_type import SBPBroadCast, SBPSplit
from flagmega.ir.types.type_pattern import has_rank, is_ref, is_tensor


@op_definition(
    "nn.gated_delta_net",
    namespace="nn",
    functional_name="gated_delta_net",
    display_name="NN.GatedDeltaNet",
)
class GatedDeltaNet(OpDefinition):
    """Update recurrent state and produce the local gated value activation."""
    standalone_task_domain = True
    blocks_ordinary_dense_decode = True
    functional_optional_operand = "state_out"


    state = input_parameter(
        is_ref() | is_tensor(), memory_effect=MemoryEffect.for_fields(recurrent=MemoryEffect.READ_WRITE),
    )
    qkv = input_parameter(is_tensor() & has_rank(2))
    z = input_parameter(is_tensor() & has_rank(2))
    projection_input = input_parameter(is_tensor() & has_rank(2))
    b_weight = input_parameter(is_tensor() & has_rank(2))
    a_weight = input_parameter(is_tensor() & has_rank(2))
    a_log = input_parameter(is_tensor())
    dt_bias = input_parameter(is_tensor())
    norm_weight = input_parameter(is_tensor())
    state_out = variadic_input_parameter(is_ref(), memory_effect=MemoryEffect.for_fields(
        recurrent=MemoryEffect.WRITE))
    variant = attribute_parameter(default="gdn")
    lower_bound = attribute_parameter(default=None)
    num_key_heads = attribute_parameter()
    num_value_heads = attribute_parameter()
    key_head_dim = attribute_parameter()
    value_head_dim = attribute_parameter()
    epsilon = attribute_parameter()
    qk_norm_mode = attribute_parameter(default="clamp")
    qk_norm_epsilon = attribute_parameter(default=1e-12)
    round_normalized_qk = attribute_parameter(default=False)
    round_beta = attribute_parameter(default=True)
    round_core = attribute_parameter(default=False)
    gate_math_mode = attribute_parameter(default="accurate")
    norm_math_mode = attribute_parameter(default="fast")
    output_gate = attribute_parameter(default="silu")
    b_weight_encoding = attribute_parameter(default=None)
    a_weight_encoding = attribute_parameter(default=None)
    projection_activation_quantization = attribute_parameter(default=None)
    value_head_order = attribute_parameter(default="grouped")
    packed_projection_q8_1 = attribute_parameter(default=False)
    preprojected_gates = attribute_parameter(default=False)
    phase_plan = attribute_parameter(default=None)
    # Verify steps: state_out is a GatedDeltaNetUpdates ref. The state first takes the updates kept
    # there, and this step's own updates are left there instead of being applied to the state.
    deferred_updates = attribute_parameter(default=False)

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        values = {
            "num_key_heads": int(attrs["num_key_heads"]),
            "num_value_heads": int(attrs["num_value_heads"]),
            "key_head_dim": int(attrs["key_head_dim"]),
            "value_head_dim": int(attrs["value_head_dim"]),
            "epsilon": float(attrs["epsilon"]),
            "qk_norm_mode": attrs["qk_norm_mode"],
            "qk_norm_epsilon": float(attrs["qk_norm_epsilon"]),
            "round_normalized_qk": attrs["round_normalized_qk"],
            "round_beta": attrs["round_beta"],
            "round_core": attrs["round_core"],
        }
        if any(values[name] <= 0 for name in ("num_key_heads", "num_value_heads", "key_head_dim", "value_head_dim")):
            raise IRSchemaError("GatedDeltaNet dimensions must be positive.")
        if values["num_value_heads"] % values["num_key_heads"]:
            raise IRSchemaError("GatedDeltaNet value heads must divide by key heads.")
        if values["epsilon"] <= 0:
            raise IRSchemaError("GatedDeltaNet epsilon must be positive.")
        if values["qk_norm_mode"] not in ("clamp", "add"):
            raise IRSchemaError("GatedDeltaNet qk_norm_mode must be clamp or add.")
        if not math.isfinite(values["qk_norm_epsilon"]) or values["qk_norm_epsilon"] <= 0:
            raise IRSchemaError("GatedDeltaNet qk_norm_epsilon must be finite and positive.")
        if attrs["variant"] == "kda":
            return _normalize_kda(attrs, values)
        if attrs["variant"] != "gdn" or attrs["lower_bound"] is not None:
            raise IRSchemaError("Unsupported GatedDeltaNet variant or decay bound.")
        _verify_gdn_rounding_flags(values)
        if attrs["gate_math_mode"] not in ("accurate", "fast"):
            raise IRSchemaError("GatedDeltaNet gate_math_mode must be accurate or fast.")
        if attrs["gate_math_mode"] != "accurate":
            values["gate_math_mode"] = attrs["gate_math_mode"]
        if attrs["norm_math_mode"] not in ("fast", "accurate"):
            raise IRSchemaError("GatedDeltaNet norm_math_mode must be fast or accurate.")
        if attrs["norm_math_mode"] != "fast":
            values["norm_math_mode"] = attrs["norm_math_mode"]
        if attrs["output_gate"] not in ("silu", "sigmoid"):
            raise IRSchemaError("GDN output_gate must be silu or sigmoid.")
        if attrs["output_gate"] != "silu":
            values["output_gate"] = attrs["output_gate"]
        _verify_gdn_gate_weight_encodings(attrs, values)
        _normalize_native_gdn_projection(attrs, values)
        _normalize_head_layout(attrs, values)
        _normalize_gdn_projection(attrs, values)
        if not isinstance(attrs.get("deferred_updates", False), bool):
            raise IRSchemaError("GatedDeltaNet deferred_updates must be boolean.")
        if attrs.get("deferred_updates"):
            values["deferred_updates"] = True
        return values

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        qkv_type = cls.qkv.type_of(inputs)
        z_type = cls.z.type_of(inputs)
        state_type = cls.state.type_of(inputs)
        output_types = cls.state_out.type_of(inputs)
        rows = tensor_of(qkv_type).shape[0]
        if attrs.get("variant") == "kda":
            return _infer_kda(state_type, qkv_type, z_type, output_types, rows, attrs)
        _verify_state_outputs(state_type, output_types, rows, attrs)
        z_tensor = tensor_of(z_type)
        projection = tensor_of(cls.projection_input.type_of(inputs))
        if is_ragged_gdn_type(state_type):
            _verify_ragged_recurrence(cls, inputs, attrs, state_type, qkv_type, z_tensor, projection)
        for parameter, attribute in ((cls.b_weight, "b_weight_encoding"), (cls.a_weight, "a_weight_encoding")):
            encoding = attrs.get(attribute)
            if attrs.get("preprojected_gates"):
                gate = tensor_of(parameter.type_of(inputs))
                expected = tensor_type(projection.dtype, (projection.shape[0], int(attrs["num_value_heads"])))
                if gate.dtype != expected.dtype or gate.shape != expected.shape:
                    raise IRSchemaError("Preprojected GDN gates must match the token and value-head dimensions.")
            if encoding is not None:
                weight = tensor_of(parameter.type_of(inputs))
                if (matrix_width(weight, encoding) != projection.shape[1]
                        or weight.shape[0] != tensor_type(projection.dtype, (int(attrs["num_value_heads"]),)).shape[0]):
                    raise IRSchemaError("Native recurrent weights must match projection K and value heads.")
        output = tensor_type(
            z_tensor.dtype,
            (z_tensor.shape[0], int(attrs["num_value_heads"]) * int(attrs["value_head_dim"])),
        )
        placement = placement_of(*(parameter.type_of(inputs) for parameter in cls.input_parameters[1:-1]))
        if placement is None:
            return TupleType((output, state_type))
        tensor_inputs = tuple(
            parameter.type_of(inputs)
            for parameter in cls.input_parameters[1:-1]
        )
        if not all(isinstance(value, DistributedType) for value in tensor_inputs):
            raise IRSchemaError(
                "Distributed GatedDeltaNet requires every tensor input to name its placement."
            )
        assert isinstance(qkv_type, DistributedType) and isinstance(z_type, DistributedType)
        if not all_broadcast(qkv_type):
            raise IRSchemaError("GatedDeltaNet QKV must be replicated.")
        for parameter in (
            cls.projection_input, cls.b_weight, cls.a_weight,
            cls.a_log, cls.dt_bias, cls.norm_weight,
        ):
            if not all_broadcast(parameter.type_of(inputs)):
                raise IRSchemaError(
                    f"GatedDeltaNet {parameter.name} must be replicated."
                )
        if not all_broadcast(z_type):
            head_axes = _materialized_or_partial_axes(z_type, 1)
        if z_type.partial is None:
            # State rows and the gated result share Z's existing owner map;
            # neither recurrence nor full-head normalization needs a new map.
            return TupleType((DistributedType(output, z_type.axis_policies, placement), state_type))
        return TupleType((_split_on(output, 1, placement, head_axes), state_type))

    @classmethod
    def input_memory_effect(cls, parameter, value_type):
        if parameter is cls.state and not isinstance(value_type, RefType):
            return MemoryEffect.READ
        if parameter is cls.state and "gdn_trace_k" in dict(value_type.fields):
            return MemoryEffect.for_fields(recurrent=MemoryEffect.READ_WRITE, gdn_trace_k=MemoryEffect.WRITE,
                                           gdn_trace_delta=MemoryEffect.WRITE, gdn_trace_decay=MemoryEffect.WRITE)
        if parameter is cls.state and is_ragged_gdn_type(value_type):
            return MemoryEffect.for_fields(
                recurrent=MemoryEffect.READ_WRITE, query_start_loc=MemoryEffect.READ, state_slots=MemoryEffect.READ,
            )
        if parameter is cls.state_out and isinstance(value_type, RefType) and value_type.name == GDN_UPDATES_REF:
            return MemoryEffect.for_fields(recurrent=MemoryEffect.READ_WRITE)
        return super().input_memory_effect(parameter, value_type)

    @classmethod
    def infer_effect(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> Effect:
        if attrs.get("variant") == "kda":
            return PURE
        del inputs, attrs
        return effect("read_write", "gated_delta_net_state")



    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        if attrs.get("variant") == "kda":
            return None
        output_type = return_type.fields[0]
        output = _local_cost_type(output_type)
        state = dict(inputs[0].type.fields).get("recurrent")
        state_shape = () if state is None else tensor_of(state).shape
        dimensions = tuple(dim.value for dim in state_shape[-3:]) if len(state_shape) >= 3 else (None,) * 3
        heads, key_width, value_width = (
            attrs.get(name, fallback) for name, fallback in
            zip(("num_value_heads", "key_head_dim", "value_head_dim"), dimensions, strict=True)
        )
        tokens, local_value = (dim.value for dim in output.shape)
        global_value = tensor_of(output_type).shape[1].value
        projection = _local_cost_type(inputs[3].type)
        projection_width = matrix_width(
            tensor_of(inputs[4].type), attrs.get("b_weight_encoding")
        ).value if attrs.get("packed_projection_q8_1") else projection.shape[-1].value
        if attrs.get("preprojected_gates"):
            projection_width = 0
        reads = tuple(tensor_nbytes(_local_cost_type(value.type)) for value in inputs[1:9])
        output_bytes = tensor_nbytes(output)
        if None in (heads, key_width, value_width, tokens, local_value, global_value,
                    projection_width, output_bytes, *reads) or not global_value:
            return None
        local_heads = (heads * local_value + global_value - 1) // global_value
        state_bytes = local_heads * key_width * value_width * 4
        fan_in, remote = gdn_partial_work(inputs[2].type, output_type)
        return OpCostFactors(
            simt_fma_operations=tokens * local_heads * (3 * key_width * value_width + 2 * projection_width),
            elementwise_operations=tokens
            * local_heads
            * (6 * value_width + 4 * key_width + (fan_in - 1) * value_width),
            chip_global_memory_load_bytes=state_bytes + sum(reads) + reads[1] * (fan_in - 1),
            chip_global_memory_store_bytes=state_bytes + output_bytes,
            grid_synchronizations=int(fan_in > 1 or _has_replicated_physical_blocks(output_type)),
            **remote,
        )

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        return OpCost(
            flops=None,
            bytes_read=None,
            bytes_written=None,
            notes=("stateful-rank1-update",),
        )




def _normalize_head_layout(attrs, values):
    head_order = attrs.get("value_head_order", "grouped")
    if head_order not in ("grouped", "tiled"):
        raise IRSchemaError("GatedDeltaNet value_head_order must be grouped or tiled.")
    if head_order != "grouped":
        values["value_head_order"] = head_order
    if type(attrs["packed_projection_q8_1"]) is not bool:
        raise IRSchemaError("GDN packed_projection_q8_1 must be a boolean.")
    if attrs["packed_projection_q8_1"]:
        values["packed_projection_q8_1"] = True


def _verify_state_outputs(state_type, output_types, rows, attrs):
    if not isinstance(state_type, RefType):
        raise IRSchemaError("GDN requires a recurrent state reference.")
    if attrs.get("deferred_updates"):
        if is_ragged_gdn_type(state_type):
            raise IRSchemaError("GatedDeltaNet deferred_updates is unsupported on ragged GDN state.")
        record = int(attrs["key_head_dim"]) + int(attrs["value_head_dim"]) + 4
        field = dict(output_types[0].fields).get("recurrent") if len(output_types) == 1 else None
        if (field is None or output_types[0].name != GDN_UPDATES_REF or not rows.is_fixed or field.rank != 4
                or not field.shape[0].is_fixed or not field.shape[1].is_fixed
                or field.shape[0].fixed_value != 1 or field.shape[1].fixed_value < rows.fixed_value
                or field != tensor_type("float32", (*field.shape[:2], int(attrs["num_value_heads"]), record))):
            raise IRSchemaError("GatedDeltaNet deferred_updates needs one layer of updates "
                                "with room for every token.")
    elif output_types not in ((), (state_type,)):
        raise IRSchemaError("GDN accepts at most one state_out with the same type as state.")

def _normalize_kda(attrs, values):
    lower_bound = attrs["lower_bound"]
    if (lower_bound is None or not math.isfinite(lower_bound) or lower_bound >= 0
            or values["num_key_heads"] != values["num_value_heads"]
            or values["key_head_dim"] != values["value_head_dim"]):
        raise IRSchemaError("KDA requires equal head geometry and a finite negative decay bound.")
    return {**values, "variant": "kda", "lower_bound": float(lower_bound)}


def _infer_kda(state_type, qkv_type, z_type, output_types, rows, attrs):
    heads, key_dim, value_dim = (attrs[key] for key in ("num_value_heads", "key_head_dim", "value_head_dim"))
    state_tensor, qkv, z = map(tensor_of, (state_type, qkv_type, z_type))
    if (output_types or state_tensor.shape[-3:] != tensor_type("float32", (heads, key_dim, value_dim)).shape
            or qkv.shape != tensor_type(qkv.dtype, (rows, heads * (2 * key_dim + value_dim))).shape
            or z.shape != tensor_type(z.dtype, (rows, heads * value_dim)).shape):
        raise IRSchemaError("KDA state, QKV and output-gate geometry must agree.")
    return TupleType((z_type, state_type))

def _verify_ragged_recurrence(cls, inputs, attrs, state_type, qkv_type, z_tensor, projection):
    config = gdn_state_config_from_type(state_type)
    geometry = ("num_key_heads", "num_value_heads", "key_head_dim", "value_head_dim")
    qkv = tensor_of(qkv_type)
    value_width = config.num_value_heads * config.value_head_dim
    if (any(attrs[name] != getattr(config, name) for name in geometry)
            or qkv.shape[0] != z_tensor.shape[0] or projection.shape[0] != qkv.shape[0]
            or qkv.shape[1].fixed_value != config.conv_dim or z_tensor.shape[1].fixed_value != value_width
            or projection.shape[1].fixed_value != config.hidden_size):
        raise IRSchemaError("Ragged GDN recurrent inputs must match token and state pool geometry.")
    for parameter in (cls.a_log, cls.dt_bias):
        if tensor_of(parameter.type_of(inputs)).shape != tensor_type(
                config.activation_dtype, (config.num_value_heads,)).shape:
            raise IRSchemaError("Ragged GDN gate coefficients require one value per value head.")
    if not attrs.get("preprojected_gates"):
        for parameter, encoding in ((cls.b_weight, "b_weight_encoding"), (cls.a_weight, "a_weight_encoding")):
            if attrs.get(encoding) is None:
                weight = tensor_of(parameter.type_of(inputs))
                if weight.shape != tensor_type(config.activation_dtype,
                                               (config.num_value_heads, config.hidden_size)).shape:
                    raise IRSchemaError("Ragged GDN gate weights must match the projection and value heads.")


def _normalize_native_gdn_projection(attrs, values):
    quantization = attrs.get("projection_activation_quantization")
    if quantization is not None:
        from flagmega.ir.formats.block_scaled import NATIVE_ACTIVATION_QUANTIZATIONS
        if (quantization not in NATIVE_ACTIVATION_QUANTIZATIONS
                or values.get("b_weight_encoding") is None or values.get("a_weight_encoding") is None):
            raise IRSchemaError(
                "GatedDeltaNet projection_activation_quantization requires "
                "native a/b weights and a native activation quantization."
            )
        values["projection_activation_quantization"] = quantization


def _normalize_gdn_projection(attrs, values):
    if type(attrs["preprojected_gates"]) is not bool:
        raise IRSchemaError("GDN preprojected_gates must be a boolean.")
    if attrs["preprojected_gates"]:
        if any(key in values for key in ("b_weight_encoding", "a_weight_encoding", "packed_projection_q8_1")):
            raise IRSchemaError("Preprojected GDN gates require unencoded activations.")
        values["preprojected_gates"] = True
    if attrs.get("phase_plan") is not None:
        raise IRSchemaError("GDN recurrent core requires an ordinary dispatch contract.")


def _verify_gdn_rounding_flags(values):
    for name in ("round_normalized_qk", "round_beta", "round_core"):
        if not isinstance(values[name], bool):
            raise IRSchemaError(f"GatedDeltaNet {name} must be boolean.")


def _verify_gdn_gate_weight_encodings(attrs, values):
    for name in ("b_weight_encoding", "a_weight_encoding"):
        value = attrs.get(name)
        if value is not None and not isinstance(value, str):
            raise IRSchemaError(f"GatedDeltaNet {name} must be a string or None.")
        if value is not None:
            values[name] = value


def _materialized_or_partial_axes(value: DistributedType, tensor_axis: int) -> tuple[int, ...]:
    placement_axes = set(range(value.placement.rank))
    split = value.axis_policies[tensor_axis]
    split_axes = set(split.hierarchy_axes) if isinstance(split, SBPSplit) else set()
    if any(
        not isinstance(policy, SBPBroadCast)
        for index, policy in enumerate(value.axis_policies)
        if index != tensor_axis
    ):
        raise IRSchemaError("GatedDeltaNet supports only value distribution.")
    if value.partial is None:
        if not isinstance(split, SBPSplit) or split_axes != placement_axes:
            raise IRSchemaError(
                "GatedDeltaNet materialized Z values must cover the placement."
            )
        return tuple(sorted(split_axes))
    partial_axes = set(value.partial.axes)
    if split_axes & partial_axes or split_axes | partial_axes != placement_axes:
        raise IRSchemaError(
            "GatedDeltaNet partial Z must partition all placement axes."
        )
    return tuple(range(value.placement.rank))


def _split_on(tensor, tensor_axis: int, placement, axes: tuple[int, ...]) -> DistributedType:
    policies = [SBP.broadcast() for _ in tensor.shape]
    policies[tensor_axis] = SBP.split_contiguous(axes)
    return DistributedType(tensor, tuple(policies), placement)


__all__ = ["GatedDeltaNet"]
