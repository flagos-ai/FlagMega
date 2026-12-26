# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FTT AutoPacking candidate generation and selected-layout application."""

from __future__ import annotations

from dataclasses import replace
from functools import cache

from flagmega.ir import (
    Candidate,
    DType,
    IRModule,
    Node,
    NoneType,
    SelectionPoint,
    TensorType,
    TupleType,
    VectorType,
    tensor_type,
    try_div_exactly,
)
from flagmega.ir.ops.tensors.k_major import k_major_layout_name
from flagmega.passes.functions import (
    absorb_bank_parameter_transforms,
    lift_parameter_constant_transforms,
)
from flagmega.passes.functions.lift_constant_expressions import _constant_values
from flagmega.passes.vectorize.packing_dense import (
    _norm_consumer_predicate,
    _packed_matmul_default_selector,
    _parameter_transform_origin,
    _supports_packed_projection,
    pack_dense_glu,
    pack_dense_matmul,
)
from flagmega.rules import DataflowRewriter, RewriteResult, RewriteRule
from flagmega.rules.neutral.helpers.utility import make_node


class FttPackingPolicy:
    op_names = frozenset({
        "math.block_scaled_matmul",
        "math.matmul",
        "nn.dense_matmul_glu",
        "nn.matmul_glu",
    })

    def __init__(
        self,
        *,
        vector_bytes: int,
        k_pack: int,
    ) -> None:
        if any(value <= 0 for value in (vector_bytes, k_pack)):
            raise ValueError("FTT packing geometry must contain positive integers.")
        self.vector_bytes = vector_bytes
        self.k_pack = k_pack

    @property
    def identity(self) -> str:
        """Readable PyFTT rule registration, with no machine identity."""

        return ("pyftt-auto-packing/v2("
                f"vector_bytes={self.vector_bytes},"
                f"k_pack={self.k_pack})")

    def propose(self, module: IRModule, target) -> IRModule:
        capability = getattr(target, "capability", None)
        prefer_logical_matmul = (
            capability is not None
            and (capability.supports(("wmma",)) or capability.supports(("gcu_gemm",)))
        )
        points = self.candidate_points(module, prefer_logical_matmul=prefer_logical_matmul, target=target)
        return target.add_default_selections(
            module,
            points,
            "Select a byte-preserving physical layout from semantic shape and dtype facts.",
            policy_version=self.identity,
        )

    def candidate_points(
        self,
        module: IRModule,
        *,
        prefer_logical_matmul: bool = False,
        target=None,
    ) -> tuple[SelectionPoint, ...]:
        """Enumerate only the candidates registered by portable PyFTT rules."""

        constant_values = cache(lambda: _constant_values(module))
        users: dict[str, list[Node]] = {}
        for consumer in module.nodes:
            for input_id in consumer.inputs:
                users.setdefault(input_id, []).append(consumer)

        feeds_norm = _norm_consumer_predicate(users)

        matmul_default = _packed_matmul_default_selector(module, prefer_logical_matmul, feeds_norm)

        existing = {point.id for point in module.selection_points}
        points: list[SelectionPoint] = []
        for node in module.nodes:
            point_id = f"packing.{node.id}"
            if point_id in existing:
                continue
            if ((node.op == "math.matmul" and self._can_pack_dense_matmul(node, module))
                    or (node.op == "nn.dense_matmul_glu" and self._can_pack_dense_glu(node, module))):
                dense = self._dense_k_major_parameters(module.node_map[node.inputs[1]].type.dtype)
                assert dense is not None
                candidates = (Candidate("packing.logical", {"layout": "logical"}, {"requires_offline_pack": False}),)
                default = "packing.logical"
                if (node.metadata.get("kernel_program_kind") != "ordinary"
                        and _supports_packed_projection(node, module, target, dense["layout"], constant_values)):
                    packed = f"packing.{dense['layout']}"
                    candidates += (Candidate(
                        packed, dense, {"requires_offline_pack": True, "byte_count_preserving": True,
                                        "constant_recipe": ("reshape", "permute", "reshape")},
                    ),)
                    default = matmul_default(node, packed)
                points.append(SelectionPoint(
                    id=point_id, kind="packing", candidates=candidates, default_candidate=default, owner=node.id,
                ))
                continue
            if node.op not in {"math.block_scaled_matmul", "nn.matmul_glu"} or not self._can_pack(node, module):
                continue
            points.append(
                SelectionPoint(
                    id=point_id,
                    kind="packing",
                    candidates=(
                        Candidate("packing.logical", {"layout": "logical"}, {"requires_offline_pack": False}),
                        Candidate(
                            "packing.n_major_k_packed",
                            {
                                "layout": "n_major_k_packed",
                                "vector_bytes": self.vector_bytes,
                                "k_pack": self.k_pack,
                            },
                            {"requires_offline_pack": False, "byte_preserving_view": True},
                        ),
                    ),
                    default_candidate="packing.n_major_k_packed",
                    owner=node.id,
                ))
        return tuple(points)

    def apply(self, module: IRModule, target) -> IRModule:
        selected = module.selection_map
        points = {point.id: point for point in module.selection_points}
        points_by_owner = {point.owner: point for point in module.selection_points if point.kind == "packing"}

        def matches(node: Node, _module: IRModule) -> bool:
            point = points_by_owner.get(node.id)
            record = None if point is None else selected.get(point.id)
            if node.op not in self.op_names or record is None:
                return False
            point = points.get(record.point_id)
            if point is None:
                return False
            candidate = next(
                (value for value in point.candidates if value.id == record.candidate_id),
                None,
            )
            return (candidate is not None and candidate.parameters.get("layout", "logical") != "logical")

        def rewrite(node: Node, current: IRModule) -> RewriteResult:
            point = points_by_owner[node.id]
            candidate = next(value for value in point.candidates if value.id == selected[point.id].candidate_id)
            if node.op == "nn.dense_matmul_glu":
                return pack_dense_glu(node, current, candidate)
            if node.op == "math.matmul":
                return pack_dense_matmul(node, current, candidate)
            k_pack = int(candidate.parameters["k_pack"])
            weight_ids = ((node.inputs[1], ) if node.op == "math.block_scaled_matmul" else
                          (node.inputs[1], node.inputs[2]))
            helpers: list[Node] = []
            replacements: dict[str, str] = {}
            k_vector = 0
            for input_id in weight_ids:
                weight = current.node_map[input_id]
                assert isinstance(weight.type, TensorType) and isinstance(weight.type.dtype, DType)
                k_vector = int(candidate.parameters["vector_bytes"]) // weight.type.dtype.itemsize
                lanes = (k_pack, k_vector)
                packed_k = try_div_exactly(weight.type.shape[1], _product(lanes))
                assert packed_k is not None
                packed_type = tensor_type(
                    VectorType(weight.type.dtype, lanes),
                    (weight.type.shape[0], packed_k),
                    layout=weight.type.layout,
                )
                packed_id = f"{input_id}.packed_for.{node.id}"
                helpers.append(
                    Node(
                        id=packed_id,
                        op="tensors.pack",
                        inputs=(input_id, ),
                        type=packed_type,
                        attrs={"lanes": lanes, "axes": (1, 1)},
                        metadata={
                            "packed_from": input_id,
                            "packed_for": node.id,
                            "packed_layout": "n_major_k_packed",
                        },
                    ))
                replacements[input_id] = packed_id
            inputs = tuple(replacements.get(input_id, input_id) for input_id in node.inputs)
            packed_op = ("math.packed_block_scaled_matmul"
                         if node.op == "math.block_scaled_matmul" else "nn.packed_matmul_glu")
            packed_attrs = {
                **dict(node.attrs),
                "k_pack": k_pack,
                "k_vector": k_vector,
                "packed_layout": "n_major_k_packed",
            }
            return RewriteResult(
                replace(
                    node,
                    op=packed_op,
                    inputs=inputs,
                    attrs=packed_attrs,
                    metadata={
                        **dict(node.metadata),
                        "packed_from": node.op,
                        "packing_candidate": candidate.id,
                    },
                ), tuple(helpers))

        packed = DataflowRewriter((
            RewriteRule("ftt-auto-packing", matches, rewrite),
            RewriteRule("DecomposeLogicalQKV", _can_decompose_qkv, _decompose_logical_qkv,
                        root_ops=("nn.qkv_parallel_linear",)),
        )).rewrite(module)
        vector_weights = {}
        for node in packed.nodes:
            if node.op != "math.vectorized_matmul":
                continue
            rhs = packed.node_map[node.inputs[1]]
            if rhs.op != "tensors.pack":
                continue
            source = _parameter_transform_origin(rhs, packed)
            if source.metadata.get("offline_vector_rhs"):
                vector_weights[rhs.id] = replace(
                    rhs,
                    metadata={**dict(rhs.metadata), "packed_from": source.id, "packed_layout": "output_axis"},
                )
        if vector_weights:
            packed = replace(packed, nodes=tuple(vector_weights.get(node.id, node) for node in packed.nodes))
        return absorb_bank_parameter_transforms(lift_parameter_constant_transforms(packed))


    def _can_pack_dense_matmul(self, node: Node, module: IRModule) -> bool:
        if (node.attrs.get("round_product") or bool(node.attrs.get("transpose_a", False))
                or not bool(node.attrs.get("transpose_b", False))):
            return False
        value = module.node_map[node.inputs[1]]
        value_type = value.type
        if not isinstance(value_type, TensorType) or value_type.dtype not in (DType.BFLOAT16, DType.FLOAT16):
            return False
        dense = self._dense_k_major_parameters(value_type.dtype)
        return dense is not None and (value.op in {"builtin.weight", "builtin.var"} and
                                      (value.op == "builtin.weight" or "function_parameter" in value.metadata)
                                      and isinstance(value_type, TensorType) and value_type.rank == 2
                                      and try_div_exactly(value_type.shape[0], int(dense["n_lane"])) is not None
                                      and try_div_exactly(value_type.shape[1], int(dense["k_lane"])) is not None)


    def _can_pack_dense_glu(self, node: Node, module: IRModule) -> bool:
        dtype = module.node_map[node.inputs[1]].type.dtype
        if dtype not in (DType.BFLOAT16, DType.FLOAT16):
            return False
        dense = self._dense_k_major_parameters(dtype)
        if dense is None:
            return False
        for input_id in node.inputs[1:3]:
            value = module.node_map[input_id]
            value_type = value.type
            if (value.op not in {"builtin.weight", "builtin.var"}
                    or (value.op == "builtin.var" and "function_parameter" not in value.metadata)
                    or not isinstance(value_type, TensorType) or value_type.rank != 2
                    or value_type.dtype != dtype
                    or try_div_exactly(value_type.shape[0], int(dense["n_lane"])) is None
                    or try_div_exactly(value_type.shape[1], int(dense["k_lane"])) is None):
                return False
        return True

    def _can_pack(self, node: Node, module: IRModule) -> bool:
        # GGUF IQ/Q weights are already physically packed.  Treating their
        # logical FLOAT8 view as an offline FP8 vector layout would invoke
        # tensors.pack/unpack and destroy the byte-preserving representation;
        # native quantized kernels consume the ordinary row-major byte range.
        if node.attrs.get("weight_encoding") is not None or (node.attrs.get("gate_weight_encoding") is not None
                                                             or node.attrs.get("up_weight_encoding") is not None):
            return False
        weight_ids = (node.inputs[1], ) if node.op == "math.block_scaled_matmul" else (node.inputs[1], node.inputs[2])
        for input_id in weight_ids:
            value_type = module.node_map[input_id].type
            if (not isinstance(value_type, TensorType) or value_type.rank != 2
                    or value_type.dtype != DType.FLOAT8_E4M3FN):
                return False
            if self.vector_bytes % value_type.dtype.itemsize:
                return False
            k_vector = self.vector_bytes // value_type.dtype.itemsize
            if try_div_exactly(value_type.shape[1], self.k_pack * k_vector) is None:
                return False
        return True

    def _dense_k_major_parameters(self, dtype: DType):
        if self.vector_bytes % dtype.itemsize:
            return None
        vector_lane = self.vector_bytes // dtype.itemsize
        n_lane = vector_lane
        k_lane = self.k_pack * vector_lane
        return {
            "layout": k_major_layout_name(n_lane, k_lane),
            "n_lane": n_lane,
            "k_lane": k_lane,
            "payload_groups": self.k_pack,
            "payload_width": n_lane * vector_lane,
        }


def _can_decompose_qkv(node, module):
    return node.op == "nn.qkv_parallel_linear" and all(
        isinstance(module.node_map[value].type, NoneType) for value in node.inputs[7:]
    )


def _decompose_logical_qkv(node, module):
    lhs, *operands = (module.node_map[value] for value in node.inputs[:7])
    weights, biases = operands[:3], operands[3:]
    assert isinstance(node.type, TupleType)
    helpers, outputs = [], []
    for role, weight, bias, result in zip("qkv", weights, biases, node.type.fields, strict=True):
        prefix = f"{node.id}.{role}"
        transpose_b = weight.op == "tensors.permute" and tuple(weight.attrs["axes"]) == (1, 0)
        if transpose_b:
            weight = module.node_map[weight.inputs[0]]
        projected = make_node("math.matmul", prefix, (lhs, weight), {
            "transpose_b": transpose_b, "reduction_order": node.attrs.get("reduction_order", "relaxed"),
        }, node.metadata)
        helpers.append(projected)
        if not isinstance(bias.type, NoneType):
            if bias.type.dtype != lhs.type.dtype:
                bias = make_node("tensors.cast", f"{prefix}.bias_cast", (bias,),
                                 {"dtype": lhs.type.dtype}, node.metadata)
                helpers.append(bias)
            bias = make_node("tensors.broadcast_to", f"{prefix}.bias_broadcast", (bias,),
                             {"shape": projected.type.shape}, node.metadata)
            helpers.append(bias)
            projected = make_node("math.add", f"{prefix}.biased", (projected, bias), {}, node.metadata)
            helpers.append(projected)
        if projected.type.dtype != result.dtype:
            projected = make_node(
                "tensors.cast", f"{prefix}.cast", (projected,), {"dtype": result.dtype}, node.metadata
            )
            helpers.append(projected)
        outputs.append(projected)
    return RewriteResult(make_node("builtin.tuple", node.id, outputs, {}, node.metadata), tuple(helpers))


def _product(values: tuple[int, ...]) -> int:
    result = 1
    for value in values:
        result *= value
    return result


def _parameter_transform_source(weight: Node, module: IRModule) -> str:
    """Trace an imported [N,K] transpose back to a reusable formal.

    That transpose is part of the offline physical-weight recipe.  Using the
    formal as the transform source lets LiftParameterConstantTransforms move
    transpose and packing together to each call actual.
    """

    current = _parameter_transform_origin(weight, module)
    if current.op == "builtin.var" and "function_parameter" in current.metadata:
        return current.id
    return weight.id


__all__ = ["FttPackingPolicy"]
