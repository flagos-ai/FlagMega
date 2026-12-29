# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Structured fusion with the semantics of its closed SSA body."""

from collections.abc import Mapping

from flagmega.errors import IRSchemaError, IRVerificationError
from flagmega.ir.core.model import TupleType
from flagmega.ir.core.region import InlineRegion, combine_effects
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, op_definition, variadic_input_parameter
from flagmega.ir.types.type_pattern import is_ir_type

_PATTERNS = frozenset({
    "matmul_epilogue", "conv_epilogue", "norm_quant", "norm_epilogue", "norm_rope",
    "residual_norm", "elementwise_chain", "routed_moe_mlp",
    "attention_epilogue", "residual_stream_mix", "custom_dag",
})


@op_definition("builtin.fused_region", namespace="builtin", functional_name="fused_region")
class FusedRegion(OpDefinition):
    supports_broadcast_lifting = False
    cross_device_domain = True
    operands = variadic_input_parameter(is_ir_type())
    region = attribute_parameter()
    pattern = attribute_parameter(default="custom_dag")
    schedule_hint = attribute_parameter(default=None)
    rounding_contract = attribute_parameter(default="exact")

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        body = attrs["region"]
        if isinstance(body, Mapping):
            body = InlineRegion.from_data(body)
        if not isinstance(body, InlineRegion):
            raise IRSchemaError("A fused region requires an inline SSA body.")
        attrs["region"] = body
        if attrs["pattern"] not in _PATTERNS:
            raise IRSchemaError(f"Unknown fusion pattern {attrs['pattern']!r}.")
        if attrs["rounding_contract"] not in {"exact", "ggml_ordered", "relaxed"}:
            raise IRSchemaError("Unknown fused region rounding contract.")
        if attrs["schedule_hint"] is not None and not isinstance(attrs["schedule_hint"], Mapping):
            raise IRSchemaError("A fused region schedule hint must be a mapping.")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        from flagmega.ir.core.graph_walk import function_nodes
        from flagmega.ir.core.verify import verify_module

        body = attrs["region"]
        try:
            verify_module(body.module)
        except IRVerificationError as error:
            raise IRSchemaError(f"Invalid fused region body: {error}") from error
        graph = body.module.node_map
        parameters = body.region.parameters
        if any(node.op == "builtin.var" and node.id not in parameters for node in body.nodes):
            raise IRSchemaError("Fused region cannot capture an unbound variable.")
        if set(graph) != {node.id for node in function_nodes(body.module, body.region)}:
            raise IRSchemaError("Every fused region node must belong to the SSA body.")
        if tuple(node.type for node in inputs) != tuple(graph[value].type for value in parameters):
            raise IRSchemaError("Fused region operands must match its block arguments.")
        outputs = tuple(graph[value].type for value in body.region.outputs)
        return outputs[0] if len(outputs) == 1 else TupleType(outputs)

    @classmethod
    def infer_effect(cls, inputs, attrs):
        return combine_effects(node.effect for node in attrs["region"].nodes)
