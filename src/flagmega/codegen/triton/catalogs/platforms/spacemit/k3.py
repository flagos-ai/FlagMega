# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Typed call contracts for native K3 CPU calls and buffer planning."""

from dataclasses import replace

from flagmega.abi.package.vectorization import configured_vector_schedule, vectorization_contract
from flagmega.codegen.triton.implementation import TritonImplementation, TritonImplementationModel
from flagmega.errors import CodegenError
from flagmega.ir import Candidate, QuantizedTensorType, SelectionPoint

_PLANNED_OPS = frozenset({
    'math.add',
    'math.div',
    'math.matmul',
    'math.mul',
    'math.reduce_sum',
    'math.sigmoid',
    'math.silu',
    'math.sub',
    'math.vectorized_binary',
    'math.vectorized_unary',
    'nn.embedding',
    'nn.gdn_convolution',
    'nn.greedy_sample',
    'nn.update_paged_attention_kv_cache',
    'nn.rms_norm',
    'nn.rotary_embedding',
    'tensors.broadcast_to',
    'tensors.cast',
    'tensors.concat',
    'tensors.reshape',
    'tensors.slice',
})


def _implementation_id(op):
    return f"tir.{op}.buffer_plan"


def bootstrap_catalog():
    return TritonImplementationModel(tuple(
        TritonImplementation(_implementation_id(op), "buffer_plan", op.split(".")[-1],
                             facts={"buffer_plan_only": True})
        for op in sorted(_PLANNED_OPS)
    ), name="spacemit-k3-native-abi/v1")


class K3BufferPlanningSelection:
    """Select only explicitly cataloged typed ABI contracts."""

    def propose(self, module, target):
        catalog = target.implementation_catalog()
        existing = {point.id for point in module.selection_points}
        points = []
        planned = set()
        for node in module.nodes:
            point_id = f"tir.{node.id}"
            if node.op not in _PLANNED_OPS or point_id in existing:
                continue
            impl = catalog.implementation(_implementation_id(node.op))
            if impl is None:
                continue
            schedule = configured_vector_schedule(vectorization_contract(node), lowering="buffer_plan")
            parameters = {"family": impl.family, "variant": impl.variant, "vector_schedule": schedule}
            if node.op == "math.matmul":
                weight = module.node_map[node.inputs[1]]
                if isinstance(weight.type, QuantizedTensorType):
                    encoding = weight.attrs.get("native_encoding")
                    mode = node.attrs.get("activation_quantization", "none")
                    if (encoding != "Q8_0" or mode != "q8_0_rne_f32"
                            or node.attrs["transpose_a"] or not node.attrs["transpose_b"]):
                        raise CodegenError("Unsupported SpacemiT K3 packed matmul contract.", node_id=node.id)
                    parameters["weight_encoding"] = encoding
            candidate = Candidate(impl.id, parameters, impl.facts)
            points.append(SelectionPoint(point_id, "tir", (candidate,), candidate.id, owner=node.id))
            planned.add(node.id)
        module = replace(module, nodes=tuple(
            replace(node, metadata={**node.metadata, "kernel_num_warps": 1}) if node.id in planned else node
            for node in module.nodes
        ))
        return target.add_default_selections(module, tuple(points), "Plan typed K3 calls for bufferization.",
                                             policy_version=target.policy_version)
