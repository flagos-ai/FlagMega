# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility facade for PyFTT configured with an SM90 machine."""

from __future__ import annotations

from dataclasses import replace

from flagmega.compiler.core.targets.base import register_builtin_target
from flagmega.compiler.core.targets.options import FttTargetOptions
from flagmega.compiler.core.targets.plugin import ConfiguredTarget
from flagmega.compiler.core.targets.topology import (
    DeviceTopologyProfile,
    _rebind_tir_selection_policy,
    _reconfigure_topology_target,
)
from flagmega.compiler.targets.nvidia import Sm90Capability
from flagmega.compiler.targets.nvidia.machine import NvidiaSm90Machine
from flagmega.ir import Placement
from flagmega.ir.fusion.contracts import ELEMENTWISE_OP_NAMES
from flagmega.ir.schemas.decode_geometry import is_exact_single_token
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, node_execution_mesh, with_execution_mesh


@register_builtin_target
class NvidiaSm90Target(ConfiguredTarget):
    """Legacy target spelling; graph policies are owned by :class:`ConfiguredTarget`."""

    name = "nvidia-sm90"
    policy_version = "pyftt-nvidia-sm90/v31"
    codegen_platform = "nvidia"
    codegen_architecture = "sm90"

    def __init__(
        self,
        capability: Sm90Capability | None = None,
        *,
        topology: DeviceTopologyProfile | str | None = None,
        options: FttTargetOptions | None = None,
        vectorization_policy=None,
        distribution_policy=None,
        selection_policy=None,
        bufferization_policy=None,
        packing_policy=None,
        tir_selection_policy=None,
        tir_lowering_policy=None,
        microkernel_selection_policy=None,
        triton_implementation_model=None,
        codegen_backend=None,
        bufferize_opt_level=None,
        explicit_placement=None,
    ) -> None:
        self._explicit_placement = options is not None if explicit_placement is None else explicit_placement
        machine = NvidiaSm90Machine(
            capability,
            topology=topology,
            implementation_model=triton_implementation_model,
        )
        active_options = options or machine.default_ftt_options()
        super().__init__(
            machine,
            target_name=self.name,
            policy_version=self.policy_version,
            options=active_options,
            vectorization_policy=vectorization_policy,
            distribution_policy=distribution_policy,
            selection_policy=selection_policy,
            bufferization_policy=bufferization_policy,
            packing_policy=packing_policy,
            tir_selection_policy=tir_selection_policy,
            tir_lowering_policy=tir_lowering_policy,
            microkernel_selection_policy=microkernel_selection_policy,
            triton_implementation_model=triton_implementation_model,
            codegen_backend=codegen_backend,
            bufferize_opt_level=bufferize_opt_level,
        )


    def with_placement(self, placement: Placement) -> NvidiaSm90Target:
        """Return the same SM90 policy with one explicit physical placement.

        Placement is a target configuration, so it is applied before
        distribution proposal and participates in candidate identities.  The
        target is rebuilt instead of mutating its distribution policy after
        the pipeline has started.
        """
        if not isinstance(placement, Placement):
            raise TypeError("placement must be a Placement")
        options = replace(self.options, placements=(placement,))
        configured = type(self)(
            self.machine.capability,
            topology=self.machine.topology,
            options=options,
            triton_implementation_model=self.triton_implementation_model,
        )
        return _rebind_tir_selection_policy(self, configured)

    def with_topology(self, topology: DeviceTopologyProfile | str) -> NvidiaSm90Target:
        return _reconfigure_topology_target(self, topology)

    def register_graph_rewrites(self, registry):
        super().register_graph_rewrites(registry)
        registry.add(
            "prepare_distribution_domains", self.execution_domain_policy.prepare_cooperative_distribution_domains,
        )

    def prepare_pre_vectorize(self, module):
        module = super().prepare_pre_vectorize(module)
        if self.codegen_backend not in (None, "triton"):
            return module
        catalog = self.implementation_catalog()
        if catalog is None:
            return module
        supported = catalog.supported_fusion_kinds(self.hardware)
        if "iq4_xs_swiglu" in supported:
            from flagmega.compiler.ops.fused.gated.fuse_iq4_xs_swiglu import preserve_iq4_xs_swiglu

            module = preserve_iq4_xs_swiglu(module)
        if "routed_bank_gate_up" in supported:
            from flagmega.compiler.ops.fused.routed.fuse_packed import preserve_packed_routed_gate_up

            module = preserve_packed_routed_gate_up(module)
        if not self._explicit_placement and {"routed_bank_gate_up_q8", "routed_bank_down_q8"} <= supported:
            from flagmega.compiler.ops.fused.routed.fuse_q8 import preserve_q8_routed_regions

            module = preserve_q8_routed_regions(module)
        if "hc_stream_collapse" in supported:
            from flagmega.compiler.ops.fused.hyper.fuse_stream_collapse import mark_hc_stream_collapse_operands

            module = mark_hc_stream_collapse_operands(module)
        if "packed_hc_down_gate" in supported:
            from flagmega.compiler.ops.fused.hyper.fuse_packed_down_gate import preserve_packed_down_gate

            module = preserve_packed_down_gate(module)
        if "mixed_stream_residual" in supported:
            from flagmega.compiler.ops.fused.hyper.fuse_mixed_stream_residual import preserve_mixed_stream_residual

            module = preserve_mixed_stream_residual(module)
        if "injected_stream_rms" in supported:
            from flagmega.compiler.ops.fused.hyper.fuse_injected_rms import preserve_injected_rms

            module = preserve_injected_rms(module)
        return module

    def prepare_before_hoist(self, module):
        module = super().prepare_before_hoist(module)
        if not (
            self.codegen_backend in (None, "triton")
            and module.metadata.get("scope") == "text-decoder"
            and is_exact_single_token(module)
        ):
            return module

        from flagmega.compiler.ops.attention.fuse_rope import fuse_rotary_blocks
        from flagmega.compiler.ops.fused.fuse_regions import FusionPolicy
        from flagmega.compiler.ops.fused.norm.fuse_norm_regions import norm_rope_chains

        module = fuse_rotary_blocks(module, fuse_repeated_fp32=True)
        policy = FusionPolicy.from_hardware(self.hardware)
        owner = ExecutionMesh.fixed(1)
        nodes = {
            node.id
            for chain in norm_rope_chains(module)
            if policy.evaluate("norm_rope", chain, self.hardware).feasible
            and all(node_execution_mesh(node) in (None, owner)
                    and node.metadata.get("kernel_program_kind") in (None, "ordinary") for node in chain)
            for node in chain
        }
        if not nodes:
            return module
        return replace(module, nodes=tuple(
            with_execution_mesh(replace(node, metadata={**node.metadata, "kernel_program_kind": "ordinary"}), owner)
            if node.id in nodes else node
            for node in module.nodes
        ))

    def prefer_scalar_vectorization(self, node, module):
        if (
            node.op in ELEMENTWISE_OP_NAMES
            and module.metadata.get("numerical_contract") == "vllm-493bd8323-inductor-level3"
            and is_exact_single_token(module)
        ):
            return True
        if any(node.metadata.get(kind) for kind in (
            "dense_projection_residual_candidate",
            "rms_dense_logits_argmax_candidate",
            "paired_dense_glu_candidate", "packed_routed_gate_up_candidate",
            "hc_stream_collapse_operand", "gated_rms_candidate", "packed_down_gate_candidate",
            "iq4_xs_swiglu_candidate", "q8_routed_candidate", "mixed_stream_candidate",
        )):
            return True
        return super().prefer_scalar_vectorization(node, module)

    def allow_scalar_boundary_repack_avoidance(self, module):
        return self.execution_domain_policy.supports_iq4_xs_decode(module) or (
            module.metadata.get("single_gpu_ordinary_decode") is True and module.metadata.get("nvidia_pdl") is True
        )

    def prepare_distribution_search(self, module):
        return self.execution_domain_policy.prepare_quantized_decode_owners(module)

    @property
    def execution_domain_policy(self):
        from flagmega.compiler.targets.nvidia.sm90.decode_policy import Sm90ExecutionDomainPolicy

        return Sm90ExecutionDomainPolicy(self)
