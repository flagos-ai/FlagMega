# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 profile for RTX 5060 Ti native quantized kernels."""

from copy import copy
from dataclasses import dataclass, replace
from typing import ClassVar

from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.ir import Placement, tensor_type
from flagmega.targets.nvidia.capability import Sm90Capability
from flagmega.targets.nvidia.machine import NvidiaSm90Machine
from flagmega.targets.ftt import FttTarget
from flagmega.targets.ftt_options import FttTargetOptions
from flagmega.targets.ntt_options import NttTargetOptions
from flagmega.targets.pyftt import PyFttTarget
from flagmega.targets.pyntt import PyNttTarget


@dataclass(frozen=True)
class Sm120Capability(Sm90Capability):
    compute_major: ClassVar[int] = 12
    schema: ClassVar[str] = "flagmega.nvidia-sm120-capability/v1"
    compute_capability: tuple[int, int] = (12, 0)
    max_threads_per_sm: int = 1536
    max_shared_memory_bytes: int = 101376
    supports_tma: bool = True
    supports_warp_specialize: bool = True
    # WGMMA is sm_90a-only; sm_120 has no Hopper MMA v3.
    supports_mma_v3: bool = False


def _bound_bf16_projection_pipeline(implementation: TritonImplementation) -> TritonImplementation:
    pipeline = implementation.transfer_pipeline
    if (implementation.family != "dense_matmul" or pipeline is None or pipeline.capacity != 4
            or implementation.parameters.get("block_k") != 1024 or implementation.parameters.get("tile_n") != 16
            or "accumulation_mode" in implementation.parameters or len(implementation.shared_workspaces) != 1):
        return implementation
    workspace, = implementation.shared_workspaces
    if workspace.name != "weight_stage" or workspace.maximum_nbytes != 131072:
        return implementation
    # Keep the SIMT reduction geometry and shrink the ring from four K1024 ×
    # N16 BF16 tiles to two. The descriptor for an individual tile is identical.
    depth = 2
    workspace = replace(workspace, type=tensor_type(workspace.type.dtype, (depth, *workspace.type.shape[1:]),
                                                   layout=workspace.type.layout))
    return replace(implementation, parameters={**implementation.parameters, "num_stages": depth},
                   shared_workspaces=(workspace,), transfer_pipeline=replace(pipeline, capacity=depth))


class NvidiaSm120Machine(NvidiaSm90Machine):
    """Reuse portable NVIDIA services with SM120 resource limits."""

    name = "nvidia-sm120"
    policy_version = "nvidia-sm120-machine/v1"
    codegen_architecture = "sm120"

    def __init__(self, capability=None, *, implementation_model=None, backend: str = "ntt"):
        super().__init__(capability or Sm120Capability(), implementation_model=implementation_model, backend=backend)

    def triton_implementation_model(self, supplied=None):
        if supplied is not None or self._implementation_model is not None:
            return super().triton_implementation_model(supplied)
        from flagmega.codegen.triton.sparse_experts.routed import implementations
        from flagmega.codegen.triton.candidates.fp32_router_logits import SM120_IMPLEMENTATION
        from flagmega.codegen.triton.candidates.gdn_head_cta import SM120_IMPLEMENTATION as GDN_HEAD_CTA

        from flagmega.codegen.triton.iq4_q8_sm120 import implementations as iq4_q8
        from flagmega.codegen.triton.gdn_fused_q8_metadata import (
            SM120_GDN_FUSED_Q8_IMPLEMENTATION, SM120_GDN_FUSED_Q8_MULTIROW_IMPLEMENTATION,
        )
        from flagmega.codegen.triton.gqa_decode_attn_metadata import (
            SM120_GQA_DECODE_IMPLEMENTATION, SM120_GQA_DECODE_MULTIROW_IMPLEMENTATION,
        )
        from flagmega.codegen.triton.norm_q8_sm120_metadata import IMPLEMENTATIONS as NORM_Q8
        from flagmega.codegen.triton.greedy_sample_sm120 import IMPLEMENTATION as GREEDY_SAMPLE
        from flagmega.targets.nvidia.gdn import gdn_sm120_implementations

        base = super().triton_implementation_model()
        bounded = tuple(_bound_bf16_projection_pipeline(value) for value in base.implementations)
        bounded = tuple(
            replace(value, parameters={**value.parameters, "elements_per_program": 1024})
            if value.id == "tir.embedding.decode" else value for value in bounded
        )
        gdn = tuple(gdn_sm120_implementations())
        return replace(
            base, name="nvidia-sm120",
            preferences={
                **base.preferences,
                "gdn_convolution": (gdn[0].id, *base.preferences["gdn_convolution"]),
                "gdn_recurrent": (*(impl.id for impl in gdn[1:]), *base.preferences["gdn_recurrent"]),
                "gdn_fused_q8": (SM120_GDN_FUSED_Q8_IMPLEMENTATION.id,
                                 SM120_GDN_FUSED_Q8_MULTIROW_IMPLEMENTATION.id),
                "greedy_sample": (GREEDY_SAMPLE.id, *base.preferences["greedy_sample"]),
            },
            implementations=(*bounded, *implementations(), SM120_IMPLEMENTATION, GDN_HEAD_CTA,
                             *iq4_q8(), *gdn, SM120_GQA_DECODE_IMPLEMENTATION, SM120_GQA_DECODE_MULTIROW_IMPLEMENTATION,
                             SM120_GDN_FUSED_Q8_IMPLEMENTATION,
                             SM120_GDN_FUSED_Q8_MULTIROW_IMPLEMENTATION,
                             GREEDY_SAMPLE, *NORM_Q8),
        )

    def default_ftt_options(self):
        # Keep the persistent grid within the 36-SM RTX 5060 Ti's capacity.
        return FttTargetOptions(
            placements=(Placement((4, 8), "yx", "bb"), ),
            vector_lane_bytes=16,
            vector_max_axes=1,
            packing_vector_bytes=16,
            packing_k_pack=2,
        )

    def default_ntt_options(self):
        # Keep the persistent grid within the 36-SM RTX 5060 Ti's capacity.
        return NttTargetOptions(
            placements=(Placement((4, 8), "yx", "bb"), ),
            vector_lane_bytes=16,
            vector_max_axes=1,
            packing_vector_bytes=16,
            packing_k_pack=2,
        )


class NvidiaSm120TargetFtt(PyFttTarget):
    name = "nvidia-sm120"
    policy_version = "pyftt-nvidia-sm120/v1"
    codegen_platform = "nvidia"
    codegen_architecture = "sm120"

    def __init__(self, capability=None, *, options=None, **policies):
        super().__init__(
            NvidiaSm120Machine(capability, backend="ftt"),
            target_name=self.name,
            policy_version=self.policy_version,
            options=options,
            **policies,
        )

    def with_placement(self, placement: Placement) -> "NvidiaSm120Target":
        """Reconfigure distribution before proposal, retaining installed kernels.

        The local TIR registry and other independent policy overrides belong
        to this target. Reconstructing them from defaults would lose explicit
        recipe providers. Distribution is rebuilt for the new placement.
        """
        if not isinstance(placement, Placement):
            raise TypeError("placement must be a Placement")
        return type(self)(
            self.machine.capability,
            options=replace(self.options, placements=(placement,)),
            vectorization_policy=self.vectorization_policy,
            selection_policy=self.selection_policy,
            bufferization_policy=self.bufferization_policy,
            packing_policy=self.packing_policy,
            tir_selection_policy=self.tir_selection_policy,
            tir_lowering_policy=self.tir_lowering_policy,
            microkernel_selection_policy=self.microkernel_selection_policy,
            triton_implementation_model=self.triton_implementation_model,
        )

class NvidiaSm120Target(PyNttTarget):
    name = "nvidia-sm120"
    policy_version = "pyntt-nvidia-sm120/v1"
    codegen_platform = "nvidia"
    codegen_architecture = "sm120"

    def __init__(self, capability=None, *, options=None, **policies):
        super().__init__(
            NvidiaSm120Machine(capability),
            target_name=self.name,
            policy_version=self.policy_version,
            options=options,
            **policies,
        )

    ordinary_decode = False

    def for_module(self, module):
        from flagmega.codegen.triton.candidates import default_triton_candidate_registry
        from flagmega.codegen.triton.gdn_fused_q8_metadata import GdnFusedQ8CandidateProvider
        from flagmega.codegen.triton.gqa_decode_attn_metadata import GqaDecodeCandidateProvider
        from flagmega.codegen.triton.iq4_q8_sm120 import Sm120Iq4Q8CandidateProvider
        from flagmega.codegen.triton.norm_q8_sm120_metadata import (
            Sm120NormApplyCandidateProvider,
            Sm120NormQ8CandidateProvider,
            Sm120NormStatsCandidateProvider,
        )
        from flagmega.codegen.triton.selection import TritonTirSelectionPolicy

        metadata = module.metadata
        shared_projection = (metadata.get("iq4_q8_share_same_source") is True
                             or metadata.get("iq4_q8_insertion", {}).get("sharing") == "same-source")
        scope_mode = (metadata.get("scope"), metadata.get("mode"))
        rows = metadata.get("tokens_per_call")
        ordinary = (metadata.get("model_type") == "qwen3_5" and metadata.get("hidden_size") == 5120
                    and not metadata.get("kernel_program_partition")
                    and (scope_mode == ("text-decoder", "decode-1") and rows in range(1, 7)
                         or scope_mode[0] == "mtp-draft" and scope_mode[1] in ("mtp-1", "mtp-kv-sync")
                         and rows in range(1, 7)))
        has_gdn_fused = any(node.op == "nn.gdn_fused_q8" for node in module.nodes)
        if (getattr(self, "codegen_backend", None) not in (None, "triton")
                or self.options.placements != (Placement((1,), "x", "b"),)
                or not (ordinary or has_gdn_fused or shared_projection or any(
                    node.op == "math.q8_1_prepare" for node in module.nodes))):
            return self
        target = copy(self)
        target.ordinary_decode = ordinary
        target.enable_iq4_q8_preparation = not any(
            node.op in {"math.q8_1_prepare", "nn.gdn_fused_q8"} for node in module.nodes)
        if ordinary or has_gdn_fused or not shared_projection:
            registry = default_triton_candidate_registry(
                add_norm_stats_provider=Sm120NormQ8CandidateProvider() if ordinary else None,
                norm_stats_provider=Sm120NormStatsCandidateProvider() if ordinary else None,
                norm_apply_provider=Sm120NormApplyCandidateProvider() if ordinary else None,
            )
            registry.add(Sm120Iq4Q8CandidateProvider())
            if ordinary:
                registry.add(GqaDecodeCandidateProvider())
            if ordinary or has_gdn_fused:
                registry.add(GdnFusedQ8CandidateProvider())
            target.tir_selection_policy = TritonTirSelectionPolicy(self.machine.annotate_workspaces, registry)
        return target

    def register_auto_distributed_candidate_providers(self, registry):
        from flagmega.codegen.triton.iq4_q8_warp_row_renderer import register_distribution
        from flagmega.ir.ops.math._iq4_q8 import OPS
        from flagmega.passes.auto_distributed.providers import BroadcastCandidateProvider

        super().register_auto_distributed_candidate_providers(registry)
        if self.options.placements != (Placement((1,), "x", "b"),):
            return
        if self.ordinary_decode or self.tir_selection_policy.registry.provider_for("nn.gdn_fused_q8") is not None:
            from flagmega.codegen.triton.gdn_fused_q8_metadata import distributed_provider
            registry.add(distributed_provider())
        if self.ordinary_decode or any(self.tir_selection_policy.registry.provider_for(op) is not None for op in OPS):
            if self.ordinary_decode:
                from flagmega.codegen.triton.gqa_decode_attn_metadata import distributed_provider
                from flagmega.codegen.triton.norm_q8_sm120_metadata import FUSED_OPS

                registry.add(distributed_provider())
                registry.add(BroadcastCandidateProvider(frozenset(FUSED_OPS)))
            unregistered = frozenset(op for op in OPS if registry.try_get(op) is None)
            if unregistered:
                registry.add(BroadcastCandidateProvider(unregistered))
        else:
            register_distribution(registry)
            remaining = frozenset(op for op in OPS if registry.try_get(op) is None)
            if remaining:
                registry.add(BroadcastCandidateProvider(remaining))

    def launch_geometry_candidates(self, module, node, candidates, default_candidate):
        from flagmega.codegen.triton.iq4_q8_warp_row_renderer import launch_geometries

        return (*FttTarget.launch_geometry_candidates(self, module, node, candidates, default_candidate),
                *(geometry for candidate in candidates for geometry in launch_geometries(candidate)))

    def with_placement(self, placement: Placement) -> "NvidiaSm120Target":
        """Reconfigure distribution before proposal, retaining installed kernels.

        The local TIR registry and other independent policy overrides belong
        to this target. Reconstructing them from defaults would lose explicit
        recipe providers. Distribution is rebuilt for the new placement.
        """
        if not isinstance(placement, Placement):
            raise TypeError("placement must be a Placement")
        return type(self)(
            self.machine.capability,
            options=replace(self.options, placements=(placement,)),
            vectorization_policy=self.vectorization_policy,
            selection_policy=self.selection_policy,
            bufferization_policy=self.bufferization_policy,
            packing_policy=self.packing_policy,
            tir_selection_policy=self.tir_selection_policy,
            tir_lowering_policy=self.tir_lowering_policy,
            microkernel_selection_policy=self.microkernel_selection_policy,
            triton_implementation_model=self.triton_implementation_model,
        )
