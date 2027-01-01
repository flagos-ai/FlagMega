# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from math import prod
from typing import TYPE_CHECKING

from flagmega.compiler.core.codegen.triton.families.selection.core import register_triton_candidate_provider
from flagmega.compiler.core.codegen.triton.layout.single_owner import corex_g32_diagnostic, corex_gdn_recipe
from flagmega.ir import DistributedType, DType, Node, RefType, TensorType, VectorType
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.schemas.states.gdn import gdn_state_config_from_type, is_ragged_gdn_type, is_singleton_ragged_gdn
from flagmega.ir.types.distributed_inference import all_broadcast, tensor_of
from flagmega.ir.types.distributed_type import SBPSplit

if TYPE_CHECKING:
    from flagmega.compiler.core.codegen.triton.families.selection.core import (
        TritonCandidateContext,
        TritonCandidateProposal,
    )


def _conv_l2_schedule_params(impl, hardware) -> dict[str, object]:
    if "tile_channels" in impl.parameters or hardware is None:
        return {}
    from flagmega.contracts.schedule_solver import ScheduleProblem
    from flagmega.contracts.schedule_tuning import lookup_schedule_rule

    rule = lookup_schedule_rule(hardware, ScheduleProblem("recurrent", m=1, n=128), variant=impl.variant)
    if rule is None:
        return {}
    out: dict[str, object] = {"tile_channels": rule.candidate.tile_n, "num_warps": rule.candidate.num_warps}
    if rule.candidate.maxnreg is not None:
        out["maxnreg"] = rule.candidate.maxnreg
    return out


def _gdn_persistent_task_mapping(node, context, impl, *, ragged: bool, hardware) -> dict[str, object]:
    out_t = node.type.fields[0]
    if (
        context.codegen_backend not in (None, "triton")
        or impl.variant != "persistent"
        or ragged
        or hardware is None
        or hardware.execution_model == "simd"
        or len(node.inputs) != 3
        or node.metadata.get("kernel_program_kind") not in (None, "ordinary")
        or (isinstance(out_t, DistributedType) and out_t.placement.physical_level_size("b") != 1)
        or effective_execution_mesh(context.module, node)
        not in (None, ExecutionMesh.fixed((1,)), ExecutionMesh.dynamic())
        or not all_broadcast(out_t)
    ):
        return {}
    channels = tensor_of(node.type.fields[0]).shape[1].fixed_value
    tile_ch = int(impl.parameters.get("tile_channels", 128))
    if channels is None or channels < tile_ch:
        return {}
    return {"task_mapping": TaskLaunchRecipe(channels, tile_ch, "ordinary").to_data()}


@register_triton_candidate_provider
class GdnCandidateProvider:
    op_names = frozenset({"nn.dynamic_conv", "nn.gdn_convolution", "nn.gated_delta_net"})

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        if node.op == "nn.dynamic_conv":
            return self._propose_dynamic_conv(node, context)
        if node.op == "nn.gated_delta_net":
            return self._propose_delta_net(node, context)
        return self._propose_gdn_convolution(node, context)

    def _propose_gdn_convolution(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        from flagmega.compiler.core.codegen.triton.families.selection.core import _proposal, propose_ragged
        from flagmega.contracts.tir_backend import default_tir_backend

        family = "gdn_convolution"
        state = context.module.node_map[node.inputs[1]].type
        if not isinstance(state, RefType) or "history" in dict(state.fields):
            if not all_broadcast(node.type.fields[0]):
                return None
            channels = tensor_of(node.type.fields[0]).shape[1].fixed_value
            return propose_ragged(node, context, "depthwise_state_convolution", (channels + 63) // 64)
        if corex_g32_diagnostic(context) and len(node.inputs) == 3:
            impl = context.implementation_model.implementation("tir.gdn_convolution.corex_tiles")
            recipe = corex_gdn_recipe(family, node.type.fields[0], state, node.attrs)
            if impl is not None and recipe is not None:
                return _proposal((context.configure_implementation(
                    impl, semantic_parameters={"task_mapping": recipe.to_data()},
                ),))
        tok_dim = tensor_of(node.type.fields[0]).shape[0]
        if effective_execution_mesh(context.module, node) == ExecutionMesh.dynamic() or not tok_dim.is_fixed:
            prefill = context.implementations(family, node=node, multi_token_task=True)
            if prefill and (work := gdn_prefill_work(node, context.module)):
                return _propose_multi_token_task(node, context, family, prefill, work)
        ragged = is_ragged_gdn_type(state)
        singleton = is_singleton_ragged_gdn(state, tensor_of(node.type.fields[0]).shape[0])
        if ragged and (not singleton or len(node.inputs) == 4 or context.module.metadata.get("pinned_readonly")):
            config = gdn_state_config_from_type(state)
            return propose_ragged(node, context, "ragged_gdn_convolution",
                                  config.num_seqs * ((config.conv_dim + 63) // 64))
        hardware = getattr(context.target, "hardware", None)
        candidates = []
        for impl in context.implementations(family, node=node):
            if impl.parameters.get("corex_gdn_tiles") or impl.contract.get("multi_token_task"):
                continue
            if ragged and impl.variant != "persistent":
                continue
            if impl.variant == "contiguous" and not _contiguous_gdn_applicable(
                node, context, impl.parameters["tile_channels"],
            ):
                continue
            sem_params = {}
            if impl.contract.get("kernel_scheme") == "conv_l2":
                if not default_tir_backend().launch_geometries("gdn-conv-l2", node, context, impl.variant):
                    continue
                sem_params = _conv_l2_schedule_params(impl, hardware)
            if impl.variant == "prefill_tiles":
                rows = _gdn_sequence_rows(node, context)
                if rows is None or rows < 16 or node.metadata.get("kernel_program_kind") != "ordinary":
                    continue
            sem_params.update(_gdn_persistent_task_mapping(node, context, impl, ragged=ragged, hardware=hardware))
            candidates.append(context.configure_implementation(impl, semantic_parameters=sem_params or None))
        if candidates:
            return _proposal(tuple(candidates), context.choose_default(family, tuple(candidates), node=node))
        return None


    @staticmethod
    def _propose_dynamic_conv(node, context):
        from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged
        from flagmega.compiler.core.codegen.triton.families.selection.dispatch import is_portable_variant

        value = tensor_of(context.module.node_map[node.inputs[0]].type)
        tokens, hidden_dim = value.shape
        hidden = hidden_dim.fixed_value
        kernel_size = int(node.attrs["kernel_size"])
        candidates = context.implementations("dynamic_conv", node=node)
        fast = tuple(
            impl for impl in candidates
            if impl.variant == "sm120_fast" and kernel_size == 2 and hidden % 256 == 0
        )
        if fast:
            block = int(fast[0].parameters.get("tile_channels", 256))
            return propose_ragged(
                node, context, "dynamic_conv", tokens * -(-hidden // block),
                implementations=fast, semantic_parameters={"tile_channels": block},
            )
        portable = tuple(impl for impl in candidates if is_portable_variant(impl.variant)) or candidates
        block = int(portable[0].parameters.get("tile_channels", 128))
        return propose_ragged(
            node, context, "dynamic_conv", tokens * -(-hidden // block),
            implementations=portable, semantic_parameters={"tile_channels": block},
        )

    @staticmethod
    def _propose_delta_net(node, context):
        from flagmega.compiler.core.codegen.triton.families.selection.core import _proposal, propose_ragged
        from flagmega.compiler.core.codegen.triton.families.selection.dispatch import (
            is_portable_variant,
            select_scheduled_implementation,
        )
        from flagmega.contracts.schedule_solver import ScheduleProblem
        from flagmega.ir.schemas.states.speculative_verify import is_transactional_verify

        attrs = node.attrs
        if attrs.get("variant") != "kda" and not attrs.get("preprojected_gates"):
            return None
        if not all_broadcast(node.type.fields[0]):
            return None
        state = context.module.node_map[node.inputs[0]].type
        ragged = is_ragged_gdn_type(state)
        sequences = gdn_state_config_from_type(state).num_seqs if ragged else 1
        work = sequences * attrs["num_value_heads"]
        candidates = context.implementations("gated_delta_net", node=node)
        hardware = getattr(context.target, "hardware", None)
        if (
            hardware is not None
            and attrs.get("variant") != "kda"
            and not attrs.get("deferred_updates", False)
            and int(attrs["key_head_dim"]) <= 128
            and int(attrs["value_head_dim"]) <= 128
        ):
            tokens_dim = tensor_of(node.type.fields[0]).shape[0]
            m_max = tokens_dim.fixed_value if tokens_dim.is_fixed else (tokens_dim.maximum or 1)
            out_dtype = tensor_of(node.type.fields[0]).dtype
            dk, dv = int(attrs["key_head_dim"]), int(attrs["value_head_dim"])
            transactional = is_transactional_verify(context.module.metadata)
            problem = ScheduleProblem("recurrent", m=m_max, n=dv, k=dk, dtype=out_dtype)
            if not ragged and dk == 128 and dv == 128:
                schemes = ("sm120_verify_scan",) if transactional else ("sm120_chunked_wy", "chunked_wy")
                impl, rule = select_scheduled_implementation(
                    hardware, candidates, problem,
                    predicate=lambda c: c.contract.get("kernel_scheme") in schemes,
                )
                if impl is not None and rule is not None and not is_portable_variant(impl.variant):
                    scheme = impl.contract.get("kernel_scheme")
                    params = {
                        "chunk_size": int(rule.candidate.tile_m),
                        "compute_num_warps": int(rule.candidate.num_warps),
                    }
                    if scheme == "sm120_verify_scan" and context.module.metadata.get("sm120_lazy_gdn_commit"):
                        params["lazy_gdn_commit"] = True
                    if scheme == "sm120_chunked_wy":
                        params["wy_invert"] = params["chunk_size"] == 64
                        return _proposal((context.configure_implementation(impl, semantic_parameters=params),))
                    return propose_ragged(
                        node, context, "gated_delta_net", work, implementations=(impl,), semantic_parameters=params,
                    )
            impl, rule = select_scheduled_implementation(
                hardware, candidates, problem,
                predicate=lambda c: c.contract.get("kernel_scheme") == "chunked_wy",
            )
            if impl is not None and rule is not None and not is_portable_variant(impl.variant):
                params = {
                    "chunk_size": int(rule.candidate.tile_m),
                    "compute_num_warps": int(rule.candidate.num_warps),
                }
                return propose_ragged(
                    node, context, "gated_delta_net", work, implementations=(impl,), semantic_parameters=params,
                )
        portable = tuple(impl for impl in candidates if is_portable_variant(impl.variant)) or candidates
        return propose_ragged(node, context, "gated_delta_net", work, implementations=portable)


def _propose_multi_token_task(node, context, family, implementations, work):
    from flagmega.compiler.core.codegen.triton.families.selection.core import _proposal, propose_ragged
    from flagmega.ir.schemas.states.speculative_verify import is_transactional_verify
    from flagmega.ir.types.dim_expr import ceil_div

    tokens = tensor_of(node.type.fields[0]).shape[0]
    if family != "gdn_recurrent":
        parameters = {}
        tasks = work[0]
        if not is_transactional_verify(context.module.metadata):
            if not tokens.is_fixed and tokens.maximum >= 8192:
                parameters["conv_inplace"] = True
            else:
                parameters["conv_parallel_rows"] = 32
                tasks *= ceil_div(tokens, parameters["conv_parallel_rows"])
        return propose_ragged(
            node, context, family, tasks, tile=work[1], implementations=implementations,
            semantic_parameters=parameters,
        )
    mapping = {"task_mapping": TaskLaunchRecipe(work[0], work[1], "ordinary").to_data()}
    chunk_recipe = TaskLaunchRecipe(ceil_div(tokens, 32) * 32, 1, "ordinary")
    wy = {"wy_chunk_recipe": chunk_recipe.to_data(), "wy_shared_qk": True}
    if (not tokens.is_fixed and tokens.maximum >= 8192
            and not is_transactional_verify(context.module.metadata)):
        wy.update(wy_subchunk_tokens=1024, wy_rows=tokens.to_data(), wy_dedup_prepare=True)
    return _proposal(tuple(context.configure_implementation(
        impl, semantic_parameters=mapping | (wy if impl.variant.endswith("_chunked_wy") else {}),
    ) for impl in implementations))


def gdn_prefill_work(node, module):
    convolution = node.op == "nn.gdn_convolution"
    state = module.node_map[node.inputs[int(convolution)]].type
    _, width = tensor_of(node.type.fields[0]).shape
    if (is_ragged_gdn_type(state) or len(node.inputs) != (3 if convolution else 9)):
        return None
    attrs = node.attrs
    fields = dict(state.fields)
    if convolution:
        if (width.fixed_value != 8192 or attrs["conv_kernel_size"] != 4
                or tuple(d.fixed_value for d in fields["convolution"].shape[-2:]) != (1024, 3)
                or fields["convolution"].dtype not in (
                    VectorType(DType.FLOAT32, (8,)), VectorType(DType.BFLOAT16, (8,)),
                )):
            return None
        work = 8192 // 64
    else:
        if (width.fixed_value != 4096 or tuple(d.fixed_value for d in fields["recurrent"].shape[-3:]) != (32, 128, 32)
                or fields["recurrent"].dtype != VectorType(DType.FLOAT32, (4,))
                or attrs.get("phase_plan") is not None
                or attrs.get("gate_math_mode", "accurate") != "accurate"
                or not all(attrs.get(key) == value for key, value in {
                    "num_key_heads": 16, "num_value_heads": 32, "key_head_dim": 128,
                    "value_head_dim": 128, "qk_norm_mode": "add", "output_gate": "sigmoid",
                    "norm_math_mode": "accurate", "preprojected_gates": True,
                }.items())):
            return None
        work = 32
    return work, 1


def _gdn_sequence_rows(node, context):
    output = node.type.fields[0]
    tensor = output.tensor if isinstance(output, DistributedType) else output
    if not all(dim.is_fixed for dim in tensor.shape) or tensor.rank != 2:
        return None
    return tensor.shape[0].fixed_value


def _contiguous_gdn_applicable(node, context, tile):
    if (context.codegen_backend not in (None, "triton") or context.module.metadata.get("mtp_state_snapshots")
            or tile < 8 or tile % 8 or tile & (tile - 1)):
        return False
    qkv, state, weight = (context.module.node_map[value].type for value in node.inputs[:3])
    convolution = dict(state.fields).get("convolution") if isinstance(state, RefType) else None
    if (not isinstance(convolution, TensorType) or convolution.rank != 3
            or not isinstance(convolution.dtype, VectorType) or convolution.dtype.lanes != (8,)
            or tensor_of(qkv).rank != 2 or tensor_of(weight).rank not in (2, 3)):
        return False
    output = node.type.fields[0]
    channels = tensor_of(output).shape[1]
    if not channels.is_fixed or channels.fixed_value % 8:
        return False
    if isinstance(output, DistributedType):
        split = output.axis_policies[1]
        if isinstance(split, SBPSplit):
            shards = prod(output.placement.hierarchy[axis] for axis in split.hierarchy_axes)
            if shards > 1:
                if not split.is_contiguous or channels.fixed_value % (8 * shards):
                    return False
                # Explicit widths can introduce partial groups even when the
                # evenly divided logical shape would have no tails.
                extent = channels.fixed_value
                for stage in split.stages:
                    extent //= prod(output.placement.hierarchy[axis] for axis in stage.hierarchy_axes)
                    granularity = stage.distribution.granularity
                    if granularity is not None and granularity.value != extent:
                        return False
    return True


from flagmega.compiler.core.codegen.triton.implementation import (  # noqa: E402
    register_prefill_work_calculator,
)


@register_prefill_work_calculator("gdn_convolution", "gdn_recurrent")
def _gdn_prefill_task_work(_impl, node, module):
    return gdn_prefill_work(node, module)


from flagmega.compiler.core.codegen.triton.families.selection.workspaces import (  # noqa: E402
    register_workspace_calculator,
)


@register_workspace_calculator("gated_delta_net")
def _reserve_gated_delta_net_workspaces(*, variant, node, candidate, workspace, **_):
    if variant != "sm120_chunked_wy":
        return
    from flagmega.ir import DType
    from flagmega.ir.types.distributed_inference import tensor_of

    tok_dim = tensor_of(node.type.fields[0]).shape[0]
    m_max = tok_dim.fixed_value if tok_dim.is_fixed else (tok_dim.maximum or 1)
    chunk = int(candidate.parameters.get("chunk_size", 32))
    max_chunks = max(1, -(-m_max // chunk))
    heads = int(node.attrs["num_value_heads"])
    key_heads = int(node.attrs["num_key_heads"])
    workspace("wy", DType.FLOAT16, (max_chunks, heads, chunk, 2 * chunk + 4), 128)
    workspace("wy_qk", DType.FLOAT16, (max_chunks, key_heads, chunk, 256), 128)
    workspace("wy_core", DType.FLOAT32, (tok_dim, heads * 128), 128)
