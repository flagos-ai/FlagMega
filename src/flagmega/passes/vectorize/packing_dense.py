# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FTT AutoPacking candidate generation and selected-layout application."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from math import prod

from flagmega.ir import (
    Candidate,
    DType,
    IRModule,
    Node,
    TensorType,
    get_definition,
)
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh
from flagmega.ir.tir.pipeline.transfer_pipeline_validation import transfer_dtype_mismatch
from flagmega.rules import RewriteResult


def pack_dense_matmul(
    node: Node,
    module: IRModule,
    candidate: Candidate,
) -> RewriteResult:
    n_lane = int(candidate.parameters["n_lane"])
    k_lane = int(candidate.parameters["k_lane"])
    payload_groups = int(candidate.parameters["payload_groups"])
    payload_width = int(candidate.parameters["payload_width"])
    packed_layout = str(candidate.parameters["layout"])
    weight = module.node_map[node.inputs[1]]
    assert isinstance(weight.type, TensorType)
    n = weight.type.shape[0].fixed_value
    k = weight.type.shape[1].fixed_value
    assert n is not None and k is not None
    helpers: list[Node] = []

    def append(suffix: str, op: str, input_node: Node, attrs, *, metadata=None) -> Node:
        definition = get_definition(op)
        prepared = definition.prepare((input_node, ), attrs)
        helper = Node(
            id=f"{node.id}.{weight.id}_pack.{suffix}",
            op=op,
            inputs=tuple(value.id for value in prepared.inputs),
            type=prepared.result_type,
            effect=prepared.effect,
            attrs=prepared.attrs,
            metadata={} if metadata is None else metadata,
        )
        helpers.append(helper)
        return helper

    split = append(
        "split_lanes",
        "tensors.reshape",
        weight,
        {"shape": (n // n_lane, n_lane, k // k_lane, k_lane)},
    )
    lane_major = append(
        "lane_major",
        "tensors.permute",
        split,
        {"axes": (2, 0, 1, 3)},
    )
    metadata = {
        "packed_from": weight.id,
        "packed_for": node.id,
        "packed_layout": packed_layout,
    }
    if "rdata_group" in weight.metadata:
        metadata["rdata_group"] = weight.metadata["rdata_group"]
    physical = append(
        "physical",
        "tensors.reshape",
        lane_major,
        {"shape": (k // k_lane, n // n_lane, payload_groups, payload_width)},
        metadata=metadata,
    )
    definition = get_definition("math.packed_dense_matmul")
    prepared = definition.prepare(
        (module.node_map[node.inputs[0]], physical),
        {
            "packed_layout": packed_layout, "logical_n": None,
            **({"output_data_type": node.attrs["output_data_type"]} if "output_data_type" in node.attrs else {}),
            **({"reduction_order": node.attrs["reduction_order"]} if "reduction_order" in node.attrs else {})
        },
    )
    replacement = replace(
        node,
        op="math.packed_dense_matmul",
        inputs=tuple(value.id for value in prepared.inputs),
        type=prepared.result_type,
        effect=prepared.effect,
        attrs=prepared.attrs,
        metadata={
            **dict(node.metadata),
            "packed_from": node.op,
            "packing_candidate": candidate.id,
        },
    )
    return RewriteResult(replacement, tuple(helpers))



def pack_dense_glu(
    node: Node,
    module: IRModule,
    candidate: Candidate,
) -> RewriteResult:
    n_lane = int(candidate.parameters["n_lane"])
    k_lane = int(candidate.parameters["k_lane"])
    payload_groups = int(candidate.parameters["payload_groups"])
    payload_width = int(candidate.parameters["payload_width"])
    packed_layout = str(candidate.parameters["layout"])
    helpers: list[Node] = []
    packed_weights: list[Node] = []

    def append(
        source_name: str,
        suffix: str,
        op: str,
        inputs: tuple[Node, ...],
        attrs: Mapping[str, object],
        *,
        metadata: Mapping[str, object] | None = None,
    ) -> Node:
        definition = get_definition(op)
        prepared = definition.prepare(inputs, attrs)
        helper = Node(
            id=f"{node.id}.{source_name}_pack.{suffix}",
            op=op,
            inputs=tuple(value.id for value in prepared.inputs),
            type=prepared.result_type,
            effect=prepared.effect,
            attrs=prepared.attrs,
            metadata={} if metadata is None else metadata,
        )
        helpers.append(helper)
        return helper

    for input_id in node.inputs[1:3]:
        weight = module.node_map[input_id]
        assert isinstance(weight.type, TensorType)
        n = weight.type.shape[0].fixed_value
        k = weight.type.shape[1].fixed_value
        assert n is not None and k is not None
        split = append(
            input_id,
            "split_lanes",
            "tensors.reshape",
            (weight, ),
            {"shape": (n // n_lane, n_lane, k // k_lane, k_lane)},
        )
        lane_major = append(
            input_id,
            "lane_major",
            "tensors.permute",
            (split, ),
            {"axes": (2, 0, 1, 3)},
        )
        metadata = {
            "packed_from": input_id,
            "packed_for": node.id,
            "packed_layout": packed_layout,
        }
        if "rdata_group" in weight.metadata:
            metadata["rdata_group"] = weight.metadata["rdata_group"]
        packed_weights.append(
            append(
                input_id,
                "physical",
                "tensors.reshape",
                (lane_major, ),
                {"shape": (k // k_lane, n // n_lane, payload_groups, payload_width)},
                metadata=metadata,
            ))

    inputs = (module.node_map[node.inputs[0]], packed_weights[0], packed_weights[1])
    definition = get_definition("nn.packed_dense_matmul_glu")
    prepared = definition.prepare(
        inputs, {
            "activation": node.attrs["activation"],
            "round_activation": node.attrs.get("round_activation", True),
            "gate_clamp_max": node.attrs.get("gate_clamp_max"),
            "up_clamp": node.attrs.get("up_clamp"),
            "packed_layout": packed_layout,
            "reduction_order": node.attrs.get("reduction_order", "relaxed"),
        })
    replacement = replace(
        node,
        op="nn.packed_dense_matmul_glu",
        inputs=tuple(value.id for value in prepared.inputs),
        type=prepared.result_type,
        effect=prepared.effect,
        attrs=prepared.attrs,
        metadata={
            **dict(node.metadata),
            "packed_from": node.op,
            "packing_candidate": candidate.id,
        },
    )
    return RewriteResult(replacement, tuple(helpers))



def _matmul_leading_rows(node: Node, module: IRModule) -> int | None:
    """Product of the matmul LHS non-reduction extents (the GEMM M), or None."""

    lhs = module.node_map[node.inputs[0]].type
    shape = getattr(getattr(lhs, "tensor", lhs), "shape", None)
    if not shape or any(not dimension.is_fixed for dimension in shape[:-1]):
        return None
    return prod(dimension.fixed_value for dimension in shape[:-1])


def _norm_consumer_predicate(users):
    def feeds_norm(node: Node) -> bool:
        # A projection feeding a residual add + RMS-norm epilogue keeps its
        # packed layout: it either fuses into the packed matmul_norm_stats
        # microkernel or stays a packed gemv whose residual add is loop
        # carried to a later norm (that add may be a function output with no
        # in-function consumer, so treat a residual math.add as norm-bound).
        # A logical (tensor-core) layout cannot satisfy that partial. Walk a
        # few hops through boxing/reshard adapters; lm_head feeds a cast (no
        # residual add) and still flips to the WMMA path.
        frontier = [node.id]
        for _ in range(4):
            nxt: list[str] = []
            for value_id in frontier:
                for consumer in users.get(value_id, ()):
                    if ("norm" in consumer.op or consumer.op in {"math.add", "math.vectorized_binary"}):
                        return True
                    nxt.append(consumer.id)
            frontier = nxt
        return False
    return feeds_norm


def _packed_matmul_default_selector(module, prefer_logical_matmul, feeds_norm):
    def matmul_default(node: Node, packed_layout: str) -> str:
        # M==1 is gemv (packed k-major floods CUs via split-K); M>1 is GEMM,
        # where a logical layout exposes a tensor-core tl.dot kernel. Only
        # prefer logical when the target can do WMMA and the matmul does not
        # feed a norm-stats fused epilogue (which needs the packed layout).
        if (
            module.metadata.get("single_gpu_ordinary_decode")
            and node.metadata.get("kernel_program_kind") == "ordinary"
        ):
            return "packing.logical"
        if node.attrs.get("reduction_order", "relaxed") != "relaxed":
            return packed_layout
        if not prefer_logical_matmul:
            return packed_layout
        rows = _matmul_leading_rows(node, module)
        if rows is None or rows <= 1 or (rows < 16 and feeds_norm(node)):
            return packed_layout
        return "packing.logical"
    return matmul_default


def _supports_packed_projection(node, module, target, layout, constant_values):
    if effective_execution_mesh(module, node) == ExecutionMesh.dynamic():
        return False
    catalog = getattr(target, "triton_implementation_model", None)
    if catalog is None:
        return True
    arguments = tuple(module.node_map[value].type for value in node.inputs)
    program_kind = node.metadata.get("kernel_program_kind", module.metadata.get("kernel_program_kind"))
    rows = _matmul_leading_rows(node, module)
    glu = node.op == "nn.dense_matmul_glu"
    family = "dense_matmul_glu" if glu else "dense_matmul"
    contract = {"fusion": "none"} if glu else {"epilogue": "none"}
    implementations = catalog.find(family, input_kind="packed", packed_layout=layout, **contract)
    weights, outputs = arguments[1:3] if glu else arguments[1:2], (node.type,)
    transfer_arguments = arguments
    # Keep the configurable packing geometry for existing BF16 rules.
    # FP16 can only use layouts with a matching target implementation.
    if not implementations and all(
            getattr(value.dtype, "elem_type", value.dtype) != DType.FLOAT16 for value in weights):
        return True
    if any(
            getattr(value.dtype, "elem_type", value.dtype) == DType.FLOAT16
            and (origin := _parameter_transform_origin(module.node_map[name], module)).op == "builtin.var"
            and origin.id not in constant_values()
            for name, value in zip(node.inputs[1:1 + len(weights)], weights, strict=True)):
        return False
    return any(
        target.capability.supports(impl.requires)
        and not impl.contract.get("requires_dynamic_mesh")
        and (program_kind != "ordinary"
             or not {"cooperative_grid", "grid_sync"}.intersection(impl.requires)
             and not impl.facts.get("internal_grid_barriers"))
        and impl.contract.get("required_local_rows", rows) == rows
        and (rows == 1 or impl.transfer_pipeline is None
             or impl.contract.get("supports_local_row_loop") or impl.contract.get("supports_local_row_tile"))
        and (node.attrs.get("reduction_order", "relaxed") == "relaxed" or impl.facts.get("ordered_mma_accumulation"))
        and impl.supports_projection_dtypes(arguments[0], weights, outputs)
        and transfer_dtype_mismatch(impl, transfer_arguments) is None
        for impl in implementations
    )


def _parameter_transform_origin(weight: Node, module: IRModule) -> Node:
    current = weight
    seen: set[str] = set()
    while (current.id not in seen and current.op in {
            "tensors.pack",
            "tensors.pad",
            "tensors.permute",
            "tensors.reshape",
            "tensors.slice",
            "tensors.slice_to_shape",
            "tensors.unpack",
    } and len(current.inputs) == 1 and current.effect.is_pure):
        seen.add(current.id)
        current = module.node_map[current.inputs[0]]
    return current
