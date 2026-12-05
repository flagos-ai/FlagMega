# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 profile for RTX 5060 Ti native quantized kernels."""

from dataclasses import dataclass, replace
from typing import ClassVar

from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.ir import Placement, tensor_type
from flagmega.targets.nvidia.capability import Sm90Capability
from flagmega.targets.nvidia.machine import NvidiaSm90Machine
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

        base = super().triton_implementation_model()
        bounded = tuple(_bound_bf16_projection_pipeline(value) for value in base.implementations)
        from flagmega.targets.portable_triton_implementations import without_untemplated_fp8_mma

        model = replace(base, implementations=(*bounded, *implementations(), SM120_IMPLEMENTATION, GDN_HEAD_CTA),
                        name="nvidia-sm120")
        return without_untemplated_fp8_mma(model, self.codegen_platform, self.codegen_architecture)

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
