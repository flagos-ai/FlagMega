# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Small semantic candidate providers over a target-owned implementation catalog."""

from __future__ import annotations

from flagmega.codegen.triton.vectorization import (
    ELEMENTWISE_OP_NAMES,
    configured_vector_schedule,
    vectorization_contract,
)
from flagmega.errors import CodegenError
from flagmega.ir import Candidate, DistributedType, DType, Node, TensorType, TupleType, VectorType
from flagmega.ir.distributed_inference import tensor_of
from flagmega.ir.distributed_type import is_fully_sharded_across_placement
from flagmega.ir.ops.math._block_scaled import (
    block_scaled_mma_supports_precision,
    block_scaled_precision_supports_target,
)

from .core import TritonCandidateContext, TritonCandidateProposal


def _proposal(
    candidates: tuple[Candidate, ...],
    default: str | None = None,
) -> TritonCandidateProposal:
    return TritonCandidateProposal(candidates, default or candidates[0].id)


def _default_proposal(context, node, family, candidates):
    if not candidates:
        return None
    default = context.choose_default(family, candidates, node=node, portable_fallback=candidates[0].id)
    return TritonCandidateProposal(candidates, default)


class ElementwiseCandidateProvider:
    op_names = ELEMENTWISE_OP_NAMES

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        contract = vectorization_contract(node)
        semantic_op = _elementwise_semantic_op(node)
        from flagmega.ir.execution_mesh import effective_execution_mesh, ExecutionMeshKind
        mesh = effective_execution_mesh(context.module, node)
        dynamic = mesh is not None and mesh.kind is ExecutionMeshKind.DYNAMIC
        candidates = tuple(
            context.configure_implementation(
                implementation,
                semantic_parameters={
                    "vector_schedule": _elementwise_vector_schedule(
                        contract, implementation.parameters
                    ),
                    **({'task_mapping': {
                        'schema': 'flagmega.independent-linear-tiles/v1',
                        'program_kind': node.metadata.get('kernel_program_kind', 'ordinary'),
                        'max_ctas': node.metadata.get('kernel_max_ctas'),
                        'ctas_per_sm': node.metadata.get('kernel_ctas_per_sm', 1),
                    }} if dynamic else {}),
                },
            )
            for implementation in context.implementations(
                "elementwise",
                semantic_op=semantic_op,
                vectorization_kind=contract["kind"],
            )
        )
        return _default_proposal(context, node, "elementwise", candidates)


def _elementwise_semantic_op(node: Node) -> str:
    if node.op == "math.vectorized_binary":
        return f"math.{node.attrs['binary_op']}"
    if node.op == "math.vectorized_unary":
        return f"math.{node.attrs['unary_op']}"
    if node.op == 'ftt.vectorized_cast':
        return "tensors.cast"
    return node.op


def _is_gguf_block_scaled(attrs):
    return any(attrs.get(key) is not None for key in (
        "weight_encoding", "gate_weight_encoding", "up_weight_encoding",
    ))


def _matches_block_scaled_storage(implementation, gguf, target):
    storage = implementation.contract.get("weight_storage")
    if not gguf:
        return storage != "gguf"
    if implementation.variant != "simt":
        return False
    # Preserve explicit NVIDIA plans written against the former shared SIMT
    # identity. Portable targets use the dedicated software-dequantized entry.
    return storage != "fp8" or getattr(target, "codegen_platform", None) == "nvidia"


class BlockFp8CandidateProvider:
    op_names = frozenset({
        "math.block_scaled_matmul",
        "math.packed_block_scaled_matmul",
    })

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        gguf = _is_gguf_block_scaled(node.attrs)
        if not block_scaled_precision_supports_target(
                node.attrs, getattr(context.target, "codegen_platform", None),
                getattr(context.target, "codegen_architecture", None)):
            raise CodegenError("SM90 reciprocal activation quantization requires the NVIDIA SM90 target.")
        value_dtype = tensor_of(context.module.node_map[node.inputs[0]].type).dtype
        mma_legal = block_scaled_mma_supports_precision(node.attrs, value_dtype,
                                                       block_k=int(node.attrs["weight_block_k"]))
        candidates = tuple(
            context.configure_implementation(
                implementation,
                facts={"explicit_only": True} if gguf and implementation.contract.get("weight_storage") == "fp8" else None,
            )
            for implementation in context.implementations("block_fp8")
            if _matches_block_scaled_storage(implementation, gguf, context.target)
            and (implementation.variant != "mma" or mma_legal)
            and (not implementation.parameters.get("iq4_xs_dp4a")
                 or _supports_iq4_xs_dp4a(node, context, implementation.parameters))
            and (not implementation.parameters.get("q6_k_dp4a") or _supports_q6_k_dp4a(node, context))
            and (not implementation.parameters.get("prequantize_q8_1")
                 or _supports_prepared_q6_k(node, context))
            and (not implementation.parameters.get("q5_k_dp4a")
                 or _supports_q5_k_dp4a(node, context, implementation.parameters["dp4a_tile_n"]))
            and (not implementation.parameters.get("q5_k_dp4a_v2")
                 or _supports_q5_k_dp4a_v2(node, context, implementation.parameters["dp4a_tile_n"]))
            and (not implementation.parameters.get("q5_k_dp4a_v3")
                 or _supports_q5_k_dp4a_v3(node, context, implementation.parameters["dp4a_tile_n"]))
            and (not implementation.parameters.get("q5_k_dp4a_v4")
                 or _supports_q5_k_dp4a_v4(node, context, implementation.parameters))
            and (not implementation.contract.get("requires_chip_projection_blocks", False)
                 or _supports_chip_projection_blocks(node, context)))
        if not candidates:
            return None
        return _proposal(candidates, context.choose_default("block_fp8", candidates, node=node))


class GatedBlockFp8CandidateProvider:
    op_names = frozenset({"nn.gated_block_scaled_matmul"})

    def propose(self, node, context):
        candidates = tuple(context.configure_implementation(implementation)
                           for implementation in context.implementations("gated_block_fp8")
                           if not implementation.parameters.get("iq4_xs_dp4a")
                           or _supports_iq4_xs_dp4a(node, context, implementation.parameters))
        return _default_proposal(context, node, "gated_block_fp8", candidates)


class HcPreCandidateProvider:
    op_names = frozenset({"nn.hc_pre_norm", "nn.hc_pre_down_gate", "nn.hc_pre_collapse"})

    def propose(self, node, context):
        from flagmega.ir.execution_mesh import ExecutionMesh, effective_execution_mesh
        from flagmega.ir.launch_recipe import TaskLaunchRecipe

        tokens = None
        if (node.op != "nn.hc_pre_down_gate"
                and effective_execution_mesh(context.module, node) == ExecutionMesh.dynamic()):
            streams = tensor_of(context.module.node_map[node.inputs[0]].type)
            rows, packed = streams.shape
            tokens = rows.fixed_value if rows.is_fixed else context.module.metadata.get("tokens_per_call")
            count = int(node.attrs["hc_count"])
            width = packed.fixed_value // count

        candidates = []
        for impl in context.implementations(node.op.removeprefix("nn.")):
            semantic = {}
            if type(tokens) is int and tokens > 0:
                tile = int(impl.parameters["elements_per_program"])
                tasks_per_token = count if node.op == "nn.hc_pre_norm" else (width + tile - 1) // tile
                recipe = TaskLaunchRecipe(tokens * tasks_per_token, 1, "ordinary")
                semantic["task_mapping"] = recipe.to_data()
            candidates.append(context.configure_implementation(impl, semantic_parameters=semantic))
        return _default_proposal(context, node, node.op.removeprefix("nn."), tuple(candidates))


class HyperInjectCandidateProvider:
    op_names = frozenset({"nn.hyper_inject"})

    def propose(self, node, context):
        candidates = tuple(context.configure_implementation(impl) for impl in context.implementations("hyper_inject"))
        return _default_proposal(context, node, "hyper_inject", candidates)


def _supports_iq4_xs_dp4a(node, context, parameters):
    from flagmega.ir.execution_mesh import effective_execution_mesh

    if (node.attrs.get("weight_encoding") != "IQ4_XS"
            or node.attrs.get("activation_quantization") != "ggml_q8_1_fp32"
            or node.metadata.get("kernel_program_kind") not in (None, "ordinary")):
        return False
    mesh = effective_execution_mesh(context.module, node)
    if mesh is None or mesh.fixed_size != 1 or mesh.mapping != "row_major":
        return False
    value, weight = (tensor_of(context.module.node_map[i].type) for i in node.inputs[:2])
    if any(len(t.shape) != 2 or not all(d.is_fixed for d in t.shape) for t in (value, weight)):
        return False
    rows, k = (dim.fixed_value for dim in value.shape)
    width = weight.shape[0].fixed_value
    tile = parameters["dp4a_tile_n"]
    if rows != 1 or value.dtype != DType.FLOAT32 or width <= tile or width % tile:
        return False
    from flagmega.codegen.triton.kernel_programs import iq4_schedule_supports_k

    if node.attrs.get("weight_block_k") != 256 or not iq4_schedule_supports_k(parameters, k):
        return False

    if node.op == "nn.interleaved_projection":
        return (k == 2048 and isinstance(node.type, TupleType)
                and node.attrs.get("output_data_type") == "float32"
                and len(node.attrs["feature_shape"]) == 2
                and node.attrs["feature_shape"][-1] % tile == 0)
    result = tensor_of(node.type)
    dtype = result.dtype
    if parameters.get("iq4_schedule") and isinstance(dtype, VectorType):
        dtype = dtype.elem_type
    return len(result.shape) == 2 and all(d.is_fixed for d in result.shape) and dtype == DType.FLOAT32


def _supports_q6_k_dp4a(node, context):
    from flagmega.ir.execution_mesh import effective_execution_mesh

    if (node.attrs.get("weight_encoding") != "Q6_K"
            or node.attrs.get("activation_quantization") != "ggml_q8_1"
            or node.metadata.get("kernel_program_kind") not in (None, "ordinary")):
        return False
    mesh = effective_execution_mesh(context.module, node)
    if mesh is None or mesh.fixed_size != 1 or mesh.mapping != "row_major":
        return False
    value = tensor_of(context.module.node_map[node.inputs[0]].type)
    result = tensor_of(node.type)
    if any(len(tensor.shape) != 2 or not all(dim.is_fixed for dim in tensor.shape)
           for tensor in (value, result)):
        return False
    rows, width = (dim.fixed_value for dim in result.shape)
    return (rows == value.shape[0].fixed_value == 1 and width > 8 and width % 8 == 0
            and value.shape[1].fixed_value % 512 == 0)


def _supports_prepared_q6_k(node, context):
    from flagmega.ir.distributed_inference import all_broadcast
    from flagmega.ir.model import DistributedType

    source = context.module.node_map[node.inputs[0]].type
    value = tensor_of(source)
    return (value.dtype == tensor_of(node.type).dtype == DType.FLOAT32
            and value.shape[1].fixed_value > 0
            and (not isinstance(source, DistributedType) or all_broadcast(source)))


def _supports_q5_k_dp4a(node, context, tile, *, allow_packed=False):
    from flagmega.ir.execution_mesh import effective_execution_mesh

    if (node.attrs.get("weight_encoding") != "Q5_K"
            or node.attrs.get("activation_quantization") != "ggml_q8_1_ds4"
            or node.attrs.get("weight_block_k") != 256
            or node.metadata.get("kernel_program_kind") not in (None, "ordinary")):
        return False
    mesh = effective_execution_mesh(context.module, node)
    if mesh is None or mesh.fixed_size != 1 or mesh.mapping != "row_major":
        return False
    value = tensor_of(context.module.node_map[node.inputs[0]].type)
    result = tensor_of(node.type)
    dtype = result.dtype
    lanes = 1
    if allow_packed and isinstance(dtype, VectorType):
        lanes = dtype.lane_count
        dtype = dtype.elem_type
    if dtype != DType.FLOAT32 or any(
            len(t.shape) != 2 or not all(d.is_fixed for d in t.shape) for t in (value, result)):
        return False
    rows, width = (d.fixed_value for d in result.shape)
    _, k = (d.fixed_value for d in value.shape)
    width *= lanes
    return rows == value.shape[0].fixed_value == 1 and width > tile and width % tile == 0 and k > 0 and k % 256 == 0


def _supports_q5_k_dp4a_v2(node, context, tile):
    return (_supports_q5_k_dp4a(node, context, tile)
            and tensor_of(context.module.node_map[node.inputs[0]].type).shape[1].fixed_value % 512 == 0)


def _supports_q5_k_dp4a_v3(node, context, tile):
    return (_supports_q5_k_dp4a(node, context, tile)
            and tensor_of(context.module.node_map[node.inputs[0]].type).shape[1].fixed_value in (512, 2048))


def _supports_q5_k_dp4a_v4(node, context, parameters):
    from flagmega.codegen.triton.kernel_programs import q5_v4_geometry_supports_k

    tile = parameters["dp4a_tile_n"]
    allow_packed = tile == 4 and node.metadata.get("kernel_program_kind") == "ordinary"
    return (_supports_q5_k_dp4a(node, context, tile, allow_packed=allow_packed)
            and q5_v4_geometry_supports_k(parameters, tensor_of(
                context.module.node_map[node.inputs[0]].type).shape[1].fixed_value))


def _supports_chip_projection_blocks(node, context):
    from flagmega.codegen.triton.block_fp8_geometry import cooperative_block_geometry

    return cooperative_block_geometry(dict(zip(
        ("value", "weight", "weight_scale"),
        (context.module.node_map[value].type for value in node.inputs), strict=True,
    )), node.type, node.attrs) is not None


class MatmulGluCandidateProvider:
    op_names = frozenset({"nn.matmul_glu", "nn.packed_matmul_glu"})

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        if not block_scaled_precision_supports_target(
                node.attrs, getattr(context.target, "codegen_platform", None),
                getattr(context.target, "codegen_architecture", None)):
            raise CodegenError("SM90 reciprocal activation quantization requires the NVIDIA SM90 target.")
        gguf = _is_gguf_block_scaled(node.attrs)
        candidates = tuple(
            context.configure_implementation(
                implementation,
                facts={"explicit_only": True} if gguf and implementation.contract.get("weight_storage") == "fp8" else None,
            )
            for implementation in context.implementations("matmul_glu")
            if _matches_block_scaled_storage(implementation, gguf, context.target)
            and (not implementation.contract.get("requires_chip_glu_blocks", False)
                 or _supports_chip_glu_blocks(node, context)))
        if not candidates:
            return None
        return _proposal(candidates, context.choose_default("matmul_glu", candidates, node=node))


def _supports_chip_glu_blocks(node, context):
    from flagmega.codegen.triton.matmul_glu_geometry import cooperative_glu_geometry
    from flagmega.ir.ops.core import get_definition

    return cooperative_glu_geometry({
        parameter.name: context.module.node_map[node.inputs[index]].type
        for index, parameter in enumerate(get_definition(node.op).input_parameters)
    }, node.type, node.attrs) is not None


class EmbeddingCandidateProvider:
    op_names = frozenset({"nn.embedding"})

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        candidates = tuple(
            context.configure_implementation(implementation)
            for implementation in context.implementations("embedding", mode="decode")
        )
        return _default_proposal(context, node, "embedding", candidates)


class GreedySampleCandidateProvider:
    op_names = frozenset({"nn.greedy_sample"})

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        from .. import greedy_sample_sm120
        from flagmega.ir.execution_mesh import effective_execution_mesh

        mesh = effective_execution_mesh(context.module, node)
        local = mesh is not None and mesh.fixed_size == 1 and mesh.mapping == "row_major"
        implementations = context.implementations("greedy_sample", tie_break="lowest_index")
        single_owner = tuple(impl for impl in implementations if impl.contract.get("single_owner"))
        implementations = single_owner if local and single_owner else tuple(
            impl for impl in implementations if not impl.contract.get("single_owner")
        )
        candidates = tuple(
            context.configure_implementation(
                implementation,
                semantic_parameters={"tie_break": "lowest_index"},
            )
            for implementation in implementations
            if implementation.variant != greedy_sample_sm120.VARIANT or greedy_sample_sm120.applicable(node, context)
        )
        if not candidates:
            return None
        return _proposal(
            candidates, context.choose_default("greedy_sample", candidates, node=node)
        )


class RmsNormCandidateProvider:
    op_names = frozenset({"nn.rms_norm"})

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        contract = vectorization_contract(node)
        candidates = tuple(
            context.configure_implementation(
                implementation,
                semantic_parameters={
                    "vector_schedule": _rms_vector_schedule(
                        contract, implementation.parameters
                    ),
                },
                facts={"local_shard_reduction": True},
            )
            for implementation in context.implementations(
                "rms_norm",
                schedule="local",
                fuse_consumer=False,
            )
        )
        return _default_proposal(context, node, "rms_norm", candidates)


def _elementwise_vector_schedule(contract, parameters):
    if contract["kind"] == "scalar":
        elements = int(parameters["elements_per_program"])
    else:
        elements = int(contract["lane_count"]) * int(parameters["vector_groups"])
        # Triton tensor ranges require a power-of-two scalar tile. The lane
        # representation itself need not have a power-of-two payload; address
        # each scalar using its full lane coordinate and mask the final tile.
        elements = 1 << (elements - 1).bit_length()
    return configured_vector_schedule(
        contract,
        lowering="packed_axes",
        elements_per_program=elements,
    )


def _rms_vector_schedule(contract, parameters):
    return configured_vector_schedule(
        contract,
        lowering="local_reduction",
        block_size=int(parameters["block_size"]),
    )


class GdnCandidateProvider:
    op_names = frozenset({
        "nn.gdn_convolution",
        "nn.gdn_recurrent_core",
    })

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        family = {
            "nn.gdn_convolution": "gdn_convolution",
            "nn.gdn_recurrent_core": "gdn_recurrent",
        }[node.op]
        from . import gdn_head_cta
        if family == "gdn_recurrent" and node.metadata.get(gdn_head_cta.OPT_IN) is True:
            implementation = context.implementation_model.implementation(gdn_head_cta.SM120_IMPLEMENTATION.id)
            if implementation is None or not gdn_head_cta.applicable(node, context):
                raise CodegenError("Whole-head GDN CTAs require the strict SM120 decode-one recurrence ABI.",
                                   node_id=node.id)
            return _proposal((context.configure_implementation(implementation),))
        candidates = tuple(
            _configure_gdn(implementation, node, context)
            for implementation in context.implementations(family, node=node)
            if implementation.id != gdn_head_cta.SM120_IMPLEMENTATION.id
            and _gdn_applicable(node, context, implementation)
        )
        if not candidates:
            return None
        return _proposal(candidates, context.choose_default(family, candidates, node=node))


def _configure_gdn(implementation, node, context):
    from flagmega.targets.nvidia.gdn import SM90_WHOLE_HEAD_IMPLEMENTATIONS, sm90_value_tile

    if implementation not in SM90_WHOLE_HEAD_IMPLEMENTATIONS:
        return context.configure_implementation(implementation)
    attrs = node.attrs
    value_heads, value_dim = attrs["num_value_heads"], attrs["value_head_dim"]
    tile = sm90_value_tile(implementation, value_dim)
    params = {"tile_state": (attrs["key_head_dim"], tile)}
    if implementation.facts.get("phased_whole_head"):
        params["prep_grid"] = 2 * value_heads + 2 * attrs["num_key_heads"]
    return context.configure_implementation(
        implementation, semantic_parameters=params, facts={"tasks_per_owner": value_heads * (value_dim // tile)},
    )


def _gdn_applicable(node, context, implementation):
    from . import gdn_sm120
    if implementation.variant in gdn_sm120.VARIANTS:
        return gdn_sm120.applicable(node, context, implementation.variant)

    from flagmega.targets.nvidia.gdn import SM90_WHOLE_HEAD_IMPLEMENTATIONS, matches_sm90_direct_kernel

    if implementation in SM90_WHOLE_HEAD_IMPLEMENTATIONS:
        if context.codegen_backend != "triton" or not matches_sm90_direct_kernel(node, context.module, implementation):
            return False
        output = node.type.fields[0]
        return (isinstance(output, DistributedType) and output.partial is None and output.exclusive is None
                and output.placement.hierarchy == (1,) and output.placement.hierarchy_levels == "b")
    if implementation.contract.get("scalar_head_gates"):
        from .gdn_head_gates import applicable
        return applicable(node, context)
    if node.op == "nn.gdn_recurrent_core" and node.attrs.get("b_weight_encoding") is not None:
        # The native packed projection helper is implemented by the persistent
        # recurrent kernel; the state-pipeline variant still assumes dense rows.
        if implementation.variant != "persistent":
            return False
    if (node.op == "nn.gdn_recurrent_core"
            and int(node.attrs["key_head_dim"]) > implementation.parameters["tile_state"][0]):
        return False
    if not implementation.contract.get("owner_row_state_snapshot"):
        return True
    output = node.type.fields[0]
    if (not isinstance(output, DistributedType) or output.partial is not None or output.exclusive is not None
            or not is_fully_sharded_across_placement(output) or not isinstance(output.tensor.dtype, DType)
            or output.tensor.dtype.value != implementation.contract["required_activation_dtype"]
            or not output.tensor.shape[0].is_fixed or output.tensor.shape[0].fixed_value != 1):
        return False
    if context.module.node_map[node.inputs[2]].type != output:
        return False
    for index in (1, 2, 3, 4, 5):
        tensor = tensor_of(context.module.node_map[node.inputs[index]].type)
        if (not isinstance(tensor.dtype, DType)
                or tensor.dtype.value != implementation.contract["required_activation_dtype"]):
            return False
    key_dim = int(node.attrs["key_head_dim"])
    if key_dim <= 0 or key_dim % 4:
        return False
    state = context.module.node_map[node.inputs[0]].type
    partition = implementation.transfer_pipeline.channels[0].inplace_partition
    _, leaf = partition.source_leaf(state)
    shape = leaf.shape
    return (isinstance(leaf, TensorType) and leaf.dtype == VectorType(DType.FLOAT32, (4, )) and len(shape) == 4
            and all(value.is_fixed for value in shape) and tuple(value.fixed_value for value in shape)
            == (1, int(node.attrs["num_value_heads"]), int(node.attrs["value_head_dim"]), key_dim // 4))


__all__ = [
    "BlockFp8CandidateProvider",
    "ElementwiseCandidateProvider",
    "EmbeddingCandidateProvider",
    "GdnCandidateProvider",
    "GreedySampleCandidateProvider",
    "MatmulGluCandidateProvider",
    "RmsNormCandidateProvider",
]
