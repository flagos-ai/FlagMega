# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 profile for RTX 5060 Ti native quantized kernels."""

from dataclasses import dataclass, replace
from typing import ClassVar

from flagmega.contracts.tir_backend import default_tir_backend
from flagmega.ir import Placement
from flagmega.targets.core.plugin import ConfiguredTarget
from flagmega.targets.core.topology import (
    RTX_5060TI_36SM,
    DeviceTopologyProfile,
    _reconfigure_topology_target,
    resolve_device_topology,
)
from flagmega.targets.nvidia.capability import Sm90Capability
from flagmega.targets.nvidia.machine import NvidiaSm90Machine


@dataclass(frozen=True)
class Sm120Capability(Sm90Capability):
    compute_major: ClassVar[int] = 12
    # The target declares its source-level option ABI for offline compilation.
    # Runtime preparation checks the installed NVIDIA compiler separately.
    supported_program_compile_options: ClassVar[frozenset[str]] = (
        Sm90Capability.supported_program_compile_options | {"enable_static_shared", "num_stages"}
    )
    schema: ClassVar[str] = "flagmega.nvidia-sm120-capability/v1"
    compute_capability: tuple[int, int] = (12, 0)
    max_threads_per_sm: int = 1536
    max_shared_memory_bytes: int = 101376
    supports_tma: bool = True
    supports_warp_specialize: bool = True
    # WGMMA is sm_90a-only; sm_120 has no Hopper MMA v3.
    supports_mma_v3: bool = False


class NvidiaSm120Machine(NvidiaSm90Machine):
    """Reuse portable NVIDIA services with SM120 resource limits."""

    name = "nvidia-sm120"
    policy_version = "nvidia-sm120-machine/v1"
    codegen_architecture = "sm120"
    enable_verify_row_tasks = True

    def __init__(
        self, capability=None, *, topology: DeviceTopologyProfile | str | None = None,
        implementation_model=None,
    ):
        super().__init__(
            capability or Sm120Capability(),
            topology=resolve_device_topology(topology, default=RTX_5060TI_36SM, expected_platform="nvidia"),
            implementation_model=implementation_model,
        )

    def triton_implementation_model(self, supplied=None):
        base = super().triton_implementation_model(supplied)
        if supplied is not None or self._implementation_model is not None:
            return base
        return default_tir_backend().catalog("nvidia-sm120", base, self.capability)


class NvidiaSm120Target(ConfiguredTarget):
    name = "nvidia-sm120"
    policy_version = "pyftt-nvidia-sm120/v1"
    codegen_platform = "nvidia"
    codegen_architecture = "sm120"
    enable_verify_row_tasks = True

    def __init__(
        self, capability=None, *, topology: DeviceTopologyProfile | str | None = None, options=None,
        module_profile=None, explicit_placement=None, ordinary_decode=None, **policies,
    ):
        self._explicit_placement = options is not None if explicit_placement is None else explicit_placement
        machine = NvidiaSm120Machine(capability, topology=topology)
        active_options = options or machine.default_ftt_options()
        sb = module_profile.metadata_flags.get("shape_bucket", {}) if module_profile is not None else {}
        binding = module_profile.metadata_flags.get("shape_bucket_binding", {}) if module_profile is not None else {}
        is_prefill_bucket = (
            str(sb.get("bucket") or "").startswith("prefill")
            or binding.get("is_static_point") is False
            or binding.get("role") == "speculative_verify"
        )
        if (
            module_profile is not None
            and not self._explicit_placement
            and policies.get("codegen_backend") in (None, "triton")
            and self._prefers_single_owner_programs(module_profile, is_prefill_bucket)
        ):
            active_options = replace(active_options, placements=(Placement((1,), "x", "b"),))
        self._ordinary_decode_override = ordinary_decode
        ordinary = False
        if (module_profile is not None
                and policies.get("codegen_backend") in (None, "triton")
                and active_options.placements == (Placement((1,), "x", "b"),)):
            ordinary, selection = self._decode_configuration(module_profile, machine)
            if selection is not None:
                policies = {**policies, "tir_selection_policy": selection}
        self.ordinary_decode = ordinary if ordinary_decode is None else ordinary_decode
        self.symbolic_prefill = (
            module_profile is not None
            and active_options.placements == (Placement((1,), "x", "b"),)
            and policies.get("codegen_backend") in (None, "triton")
            and is_prefill_bucket
        )
        from flagmega.ir.schemas.states.speculative_verify import is_transactional_verify

        self.transactional_verify = (
            module_profile is not None and is_transactional_verify(module_profile.module.metadata)
        )
        self.fp32_residual_fusions = (
            (self.ordinary_decode or self.symbolic_prefill) and module_profile is not None
            and module_profile.metadata_flags.get("fp32_residual_fusions") is True
        )
        super().__init__(
            machine,
            target_name=self.name,
            policy_version=self.policy_version,
            options=active_options,
            **policies,
        )

    def for_profile(self, profile):
        return type(self)(
            self.capability, topology=self.machine.topology, options=self.options,
            module_profile=profile, explicit_placement=self._explicit_placement,
            ordinary_decode=self._ordinary_decode_override,
            **self._configured_policies(),
        )

    @staticmethod
    def _prefers_single_owner_programs(profile, is_prefill_bucket: bool) -> bool:
        from flagmega.targets.nvidia.sm120.decode_policy import supports_sm120_ordinary_decode

        if (
            is_prefill_bucket
            or "nn.quantized_matmul" in profile.ops
            or bool(profile.metadata_flags.get("shape_bucket"))
        ):
            return True
        return not profile.has_kernel_program_partition and supports_sm120_ordinary_decode(profile.module)

    @staticmethod
    def _decode_configuration(profile, machine):
        from flagmega.targets.nvidia.sm120.decode_policy import supports_sm120_ordinary_decode

        ordinary = not profile.has_kernel_program_partition and supports_sm120_ordinary_decode(profile.module)
        has_gqa = "nn.gqa_decode_attn" in profile.ops
        selection = None
        if ordinary or has_gqa:
            selection = default_tir_backend().selection_policy(
                "nvidia-sm120",
                machine.annotate_workspaces, ordinary=ordinary, has_gqa=has_gqa,
            )
        return ordinary, selection

    def rewrite_lowered_tir(self, module):
        if self.codegen_backend in (None, "triton"):
            from flagmega.passes.tir.lowering.lower_nvfp4 import lower_nvfp4_activations

            module = lower_nvfp4_activations(
                module,
                self.hardware,
                fused_variant="sm120_nvfp4_mma",
                w4a4_variant="sm120_nvfp4_mma_w4a4",
                quant_variant="sm120_dynamic",
                policy_version=self.policy_version,
            )
        return module

    def prepare_pre_vectorize(self, module):
        module = replace(module, nodes=tuple(
            replace(node, metadata={**node.metadata, "kernel_program_kind": "ordinary"})
            if self.prefer_scalar_vectorization(node, module)
            and node.metadata.get("kernel_program_kind") is None else node
            for node in module.nodes
        ))
        return module

    def prefer_scalar_vectorization(self, node, module):
        from flagmega.ir.fusion.contracts import ELEMENTWISE_OP_NAMES
        from flagmega.ir.ops.core import tensor_nbytes
        from flagmega.ir.types.distributed_inference import tensor_of

        if self.codegen_backend not in (None, "triton"):
            return False
        if node.op in ELEMENTWISE_OP_NAMES:
            nbytes = tensor_nbytes(tensor_of(node.type))
            if nbytes is not None and nbytes >= 32_768:
                # Triton elementwise kernels emit wide coalesced vector loads directly on
                # large multi-CTA scalar tensors; VectorType packing adds repack copies.
                return True
            if nbytes is not None and nbytes >= 1024:
                boundary_ops = ELEMENTWISE_OP_NAMES | {
                    "builtin.var", "builtin.weight", "builtin.constant",
                    "builtin.scalar_const", "builtin.tensor_const",
                }
                inputs_scalar = any(
                    module.node_map[inp].op not in boundary_ops
                    for inp in node.inputs
                    if inp in module.node_map
                )
                if inputs_scalar or any(
                    consumer.op not in boundary_ops and node.id in consumer.inputs
                    for consumer in module.nodes
                ):
                    return True
        catalog = self.implementation_catalog()
        return (
            node.op == "math.matmul"
            and catalog is not None
            and catalog.implementation("tir.dense_matmul.sm120_contiguous") is not None
            and default_tir_backend().launch_geometries("contiguous-matmul", node, module) is not None
        )


    def register_auto_distributed_candidate_providers(self, registry):
        from flagmega.targets.nvidia.distributed_providers import GqaDecodeDistribution

        super().register_auto_distributed_candidate_providers(registry)
        if (self.options.placements == (Placement((1,), "x", "b"),)
                and self.tir_selection_policy.registry.provider_for("nn.gqa_decode_attn") is not None):
            registry.add(GqaDecodeDistribution(frozenset({"nn.gqa_decode_attn"})))

    def with_placement(self, placement: Placement) -> "NvidiaSm120Target":
        """Reconfigure distribution before proposal, retaining installed kernels."""
        if not isinstance(placement, Placement):
            raise TypeError("placement must be a Placement")
        return _reconfigure_topology_target(self, self.machine.topology, placement=placement)

    def with_topology(self, topology: DeviceTopologyProfile | str) -> "NvidiaSm120Target":
        return _reconfigure_topology_target(self, topology)
