# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Declarative hardware plugins and backend policy composition."""

from __future__ import annotations

from dataclasses import replace

from flagmega.contracts.hardware_model import CostCalibration, HardwareModel
from flagmega.contracts.target import ImplementationCatalog, TargetPlugin
from flagmega.contracts.tir_backend import default_tir_backend
from flagmega.ir import IRModule, Placement, SelectionPoint, StorageLayout, verify_module
from flagmega.passes.distributed import DistributedCandidateProviderRegistry
from flagmega.passes.distributed.materialize.realization import (
    DistributedReshardRealizationPolicy,
    PyFttDistributedReshardRealizationPolicy,
)
from flagmega.passes.distributed.policy import FttDistributionPolicy
from flagmega.passes.tir.bufferize import FttBufferizationPolicy
from flagmega.passes.vectorize.packing import FttPackingPolicy
from flagmega.passes.vectorize.rules.policy import FttVectorizationPolicy
from flagmega.rules.vectorize import VectorizeRuleRegistry
from flagmega.targets.core.hardware_model import load_hardware_model
from flagmega.targets.core.launch_geometry import launch_geometry_candidates
from flagmega.targets.core.machine import FttTargetMachine
from flagmega.targets.core.options import FttTargetOptions, PyFttTargetOptions
from flagmega.targets.core.split_candidates import PyFttDistributedSplitCandidateProvider


class BaseTargetPlugin(TargetPlugin):
    def __init__(self, hardware: HardwareModel | str):
        self._hardware = load_hardware_model(hardware) if isinstance(hardware, str) else hardware

    @property
    def hardware(self) -> HardwareModel:
        return self._hardware

    def supported_quant_encodings(self) -> frozenset[str]:
        return self.hardware.quant_encodings

    def preferred_weight_layout(self, encoding: str, op_kind: str, shape: tuple[int, ...]) -> StorageLayout:
        return StorageLayout("row_major", alignment_bytes=self.hardware.memory_hierarchy[0].alignment_bytes)

    def register_graph_rewrites(self, registry) -> None:
        """Register target-specific graph rewrites in subclasses."""

    def register_fusion_policies(self, registry) -> None:
        """Register target-specific fusion policies in subclasses."""

    def register_schedule_rules(self, registry) -> None:
        """Register target-specific scheduling rules in subclasses."""

    def cost_calibration(self) -> CostCalibration:
        return self.hardware.calibration

    def verify_ir(self, module: IRModule) -> None:
        verify_module(module)


class ConfiguredTarget(BaseTargetPlugin):
    """Bind the backend policies of a built-in hardware profile."""

    backend_name = "pyftt"
    supports_symbolic_checkpoints = True
    specializes_buckets_before_fusion = False
    launch_geometry_candidates = launch_geometry_candidates

    def __init__(
        self,
        machine: FttTargetMachine,
        *,
        target_name: str | None = None,
        policy_version: str | None = None,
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
        hardware: HardwareModel | None = None,
    ) -> None:
        self.machine = machine
        self.machine_name = machine.name
        self.machine_policy_version = machine.policy_version
        self.name = target_name or f"{self.backend_name}:{machine.name}"
        self.policy_version = policy_version or (f"{self.backend_name}/v1+{machine.policy_version}")
        self.codegen_platform = machine.codegen_platform
        self.codegen_architecture = machine.codegen_architecture
        options = PyFttTargetOptions.from_ftt_options(options or machine.default_ftt_options())
        packing_policy = packing_policy or FttPackingPolicy(
            vector_bytes=options.packing_vector_bytes,
            k_pack=options.packing_k_pack,
        )
        # Resolve the implementation model through the machine so backend
        # invariants (e.g. the RDNA cooperative compute_num_warps cap) apply --
        # but hand the machine any caller-supplied model so explicit injection is
        # preserved (the machine applies its constraints to it) rather than
        # silently replaced by the machine default.
        implementation_model = machine.triton_implementation_model(triton_implementation_model)
        split_candidate_provider = PyFttDistributedSplitCandidateProvider(options.block_cyclic_block_bytes)
        split_provider_factory = getattr(machine, "distributed_split_candidate_provider", None)
        if split_provider_factory is not None:
            split_candidate_provider = split_provider_factory(options, split_candidate_provider)
        bufferization_options = machine.bufferization_options()
        chip_sharded_rdata = any(extent > 1 and level in {"c", "d"}
                                 for placement in options.placements
                                 for extent, level in zip(placement.hierarchy, placement.hierarchy_levels, strict=True))
        bufferization_options = replace(
            bufferization_options,
            rdata_chip_sharding=chip_sharded_rdata,
        )
        realization_policy = getattr(machine, "distributed_reshard_realization_policy",
                                     PyFttDistributedReshardRealizationPolicy)
        backend = default_tir_backend()
        profile_name = target_name or f"{self.codegen_platform}/{self.codegen_architecture}"
        profile = hardware if hardware is not None else load_hardware_model(profile_name)
        super().__init__(replace(profile, backend_capability=machine.capability))
        self.options = options
        self.launch_planner = machine.plan_launch
        self.package_planner = machine.plan_codegen_package
        self.vectorization_policy = vectorization_policy or FttVectorizationPolicy(
            lane_bytes=options.vector_lane_bytes, max_axes=options.vector_max_axes,
        )
        self.distribution_policy = distribution_policy or FttDistributionPolicy(
            options.placements, split_candidate_provider, realization_policy(),
        )
        self.reshard_cost_model = machine.distributed_reshard_cost_model()
        self.operation_cost_model = machine.distributed_operation_cost_model()
        self.selection_policy = selection_policy or machine.selection_policy(options)
        self.bufferization_policy = bufferization_policy or FttBufferizationPolicy(
            bufferization_options, synchronization_protocol_provider=getattr(
                machine, "memory_synchronization_protocol", lambda module: None),
        )
        if bufferize_opt_level is not None:
            self.bufferization_policy = self.bufferization_policy.with_optimization_level(bufferize_opt_level)
        self.packing_policy = packing_policy
        self.tir_selection_policy = tir_selection_policy or backend.selection(machine.annotate_workspaces)
        self.tir_lowering_policy = tir_lowering_policy or backend.lowering()
        self.microkernel_selection_policy = microkernel_selection_policy or backend.microkernel_selection()
        self.triton_implementation_model = implementation_model
        self.codegen_backend = codegen_backend

    @property
    def capability(self):
        """Backend ABI descriptor for this configured device."""
        return self.hardware.backend_capability

    def register_graph_rewrites(self, registry):
        for name in (
            "prepare_before_hoist",
            "prepare_pre_vectorize",
            "prepare_distribution_search", "prepare_tir_lowering",
        ):
            registry.add(name, getattr(self, name))
        registry.add_rewrites("post_decompose", self.register_post_decompose_passes)
        rewrite = getattr(self.machine, "pre_vectorization_rewrite", None)
        if rewrite is not None:
            registry.add("pre_vectorization", rewrite)

    def register_fusion_policies(self, registry):
        registry.add("fusion_rules", self.pre_post_ops_rules)
        registry.add("prepare_constant_cse", self.prepare_constant_cse)
        registry.add("form_fused_regions", self.form_fused_regions)

    def register_schedule_rules(self, registry):
        registry.add("canonicalize_tir_weights", self.canonicalize_tir_weights)
        registry.add("tiling_policy", self.microkernel_selection_policy)
        registry.add("packing_policy", self.packing_policy)
        registry.add("tir_selection", self.tir_selection_policy)
        registry.add("tir_lowering", self.tir_lowering_policy)
        registry.add("buffer_policy", self.bufferization_policy)

    def prepare_distribution_search(self, module):
        return module

    def prepare_tir_lowering(self, module):
        return module

    def form_fused_regions(self, module):
        """Form explicit verified builtin.fused_region nodes for catalog-supported Tier-1 fusions."""
        if self.codegen_backend not in (None, "triton"):
            return module
        catalog = self.implementation_catalog()
        if catalog is None:
            return module
        supported: set[str] = set()
        if catalog.find("conv2d"):
            supported.add("conv_epilogue")
        if catalog.find("rms_norm"):
            supported.update(("rms_norm_silu", "rms_norm_cast", "l2_norm_scale_mul"))
        if catalog.find("norm_rope"):
            supported.add("norm_rope")
        if catalog.find("swiglu"):
            supported.add("swiglu")
        if catalog.find("gated_residual_add"):
            supported.add("gated_residual_add")
        if catalog.find("gated_residual_norm"):
            supported.add("gated_residual_norm")
        if (
            self.hardware.supports("dp4a")
            and any(impl.variant.endswith("_q8_glu") for impl in catalog.find("quantized_matmul"))
            and catalog.find("quantize_q8_1")
        ):
            supported.add("paired_glu")
        if not supported:
            return module
        from flagmega.passes.graph.tensor.fuse_regions import FusionPolicy
        from flagmega.rules.neutral.fusion import form_structured_fused_regions

        policy = FusionPolicy.from_hardware(self.hardware)
        return form_structured_fused_regions(
            module,
            policy_evaluator=lambda pattern, chain: policy.evaluate(pattern, chain, self.hardware).feasible,
            supported_kinds=supported,
        )

    def rewrite_lowered_tir(self, module):
        if self.codegen_backend not in (None, "triton"):
            return module
        catalog = self.implementation_catalog()
        if catalog is None:
            return module
        qmm = catalog.find("quantized_matmul")
        if self.hardware.supports("fp4_mma"):
            q_nvfp4 = catalog.find("quantize_nvfp4")
            w4a4 = next((impl for impl in qmm if impl.variant.endswith("_nvfp4_mma_w4a4")), None)
            w4a16 = next((impl for impl in qmm if impl.variant.endswith("_nvfp4_mma")), None)
            if q_nvfp4 and w4a4 and w4a16:
                from flagmega.passes.tir.lowering.lower_nvfp4 import lower_nvfp4_activations

                module = lower_nvfp4_activations(
                    module,
                    self.hardware,
                    fused_variant=w4a16.variant,
                    w4a4_variant=w4a4.variant,
                    quant_variant=q_nvfp4[0].variant,
                    policy_version=self.policy_version,
                )
        if self.hardware.supports("dp4a"):
            q_q8 = catalog.find("quantize_q8_1")
            dp4a = next((impl for impl in qmm if impl.variant.endswith("_dp4a")), None)
            q8_mm = next((impl for impl in qmm if impl.variant.endswith("_dp4a_q8")), None)
            q8_glu = next((impl for impl in qmm if impl.variant.endswith("_dp4a_q8_glu")), None)
            if q_q8 and dp4a and q8_mm:
                from flagmega.passes.tir.lowering.lower_q8_1 import lower_q8_1_activations

                dyn_q = next((i.variant for i in q_q8 if "rms_norm" not in i.variant), q_q8[0].variant)
                rms_q = next(
                    (i.variant for i in q_q8 if i.variant.endswith("_rms_norm_q8") and "add_" not in i.variant),
                    None,
                )
                add_rms_q = next((i.variant for i in q_q8 if i.variant.endswith("_add_rms_norm_q8")), None)
                module = lower_q8_1_activations(
                    module,
                    self.hardware,
                    dp4a_variant=dp4a.variant,
                    q8_variant=q8_mm.variant,
                    glu_variant=q8_glu.variant if q8_glu else "",
                    quant_variant=dyn_q,
                    rms_q8_variant=rms_q,
                    add_rms_q8_variant=add_rms_q,
                    policy_version=self.policy_version,
                )
        return module

    def prepare_before_hoist(self, module):
        if self.codegen_backend in (None, "triton"):
            catalog = self.implementation_catalog()
            if catalog is not None and catalog.find("rope"):
                from flagmega.passes.graph.attention.fuse_rope import fuse_rotary_blocks

                module = fuse_rotary_blocks(module)
        return module

    def prepare_pre_vectorize(self, module):
        return module

    def prefer_scalar_vectorization(self, node, module) -> bool:
        """Honor target TOML [policy_thresholds] for scalar elementwise lowering."""
        from flagmega.ir.fusion.contracts import ELEMENTWISE_OP_NAMES
        from flagmega.ir.ops.core import tensor_nbytes
        from flagmega.ir.types.distributed_inference import tensor_of

        if getattr(self, "codegen_backend", None) not in (None, "triton"):
            return False
        if node.op not in ELEMENTWISE_OP_NAMES:
            return False
        hardware = getattr(self, "hardware", None)
        thresholds = getattr(hardware, "policy_thresholds", None)
        if thresholds is None:
            return False
        nbytes = tensor_nbytes(tensor_of(node.type))
        if nbytes is None:
            return False
        if thresholds.scalar_vectorize_min_bytes is not None and nbytes >= thresholds.scalar_vectorize_min_bytes:
            return True
        if thresholds.repack_avoid_min_bytes is not None and nbytes >= thresholds.repack_avoid_min_bytes:
            boundary_ops = ELEMENTWISE_OP_NAMES | {
                "builtin.var", "builtin.weight", "builtin.constant",
                "builtin.scalar_const", "builtin.tensor_const",
            }
            if any(
                module.node_map[inp].op not in boundary_ops
                for inp in node.inputs
                if inp in module.node_map
            ):
                return True
            if any(
                consumer.op not in boundary_ops and node.id in consumer.inputs
                for consumer in module.nodes
            ):
                return True
        return False

    def prepare_constant_cse(self, module):
        return module


    def canonicalize_tir_weights(self, module, *, final=False):
        return module

    def implementation_catalog(self, backend_name: str | None = None) -> ImplementationCatalog | None:
        catalog = self.triton_implementation_model
        if catalog is None:
            return None
        selected = self.codegen_backend if backend_name is None else backend_name
        return catalog if selected in (None, catalog.backend_name) else None

    @property
    def execution_domain_policy(self):
        from flagmega.targets.core.graph_policies import FttExecutionDomainPolicy

        return FttExecutionDomainPolicy(self)

    def register_auto_vectorize_rules(self, registry: VectorizeRuleRegistry) -> None:
        self.vectorization_policy.register_rules(registry)

    def register_pack_propagation_rules(self, registry: VectorizeRuleRegistry) -> None:
        self.vectorization_policy.register_propagation_rules(registry)

    def distributed_placements(self, module: IRModule) -> tuple[Placement, ...]:
        return self.distribution_policy.placements(module)

    def register_auto_distributed_candidate_providers(
        self,
        registry: DistributedCandidateProviderRegistry,
    ) -> None:
        self.distribution_policy.register_candidate_providers(registry)

    def distributed_reshard_realization_policy(self, ) -> DistributedReshardRealizationPolicy:
        return self.distribution_policy.reshard_realization_policy()

    def distributed_reshard_cost_model(self):
        return self.reshard_cost_model

    def distributed_operation_cost_model(self):
        return self.operation_cost_model

    def register_post_decompose_passes(self, registry) -> None:
        del registry

    def plan_launch(self, module: IRModule, kernel_nodes) -> dict[str, object]:
        return dict(self.launch_planner(module, tuple(kernel_nodes)))

    def plan_codegen_package(self, module, kernel_nodes):
        return dict(self.package_planner(module, tuple(kernel_nodes), self.options))

    def add_default_selections(
        self,
        module: IRModule,
        points: tuple[SelectionPoint, ...],
        rationale: str,
        *,
        policy_version: str | None = None,
    ) -> IRModule:
        return self.selection_policy.add_defaults(
            module,
            points,
            rationale,
            capability=self.capability,
            target_name=self.name,
            policy_version=policy_version or self.policy_version,
        )

    def pre_post_ops_rules(self):
        return default_tir_backend().fusion_rules()

    def _configured_policies(self):
        return dict(
            codegen_backend=self.codegen_backend,
            vectorization_policy=self.vectorization_policy,
            distribution_policy=self.distribution_policy,
            selection_policy=self.selection_policy,
            bufferization_policy=self.bufferization_policy,
            packing_policy=self.packing_policy,
            tir_selection_policy=self.tir_selection_policy,
            tir_lowering_policy=self.tir_lowering_policy,
            microkernel_selection_policy=self.microkernel_selection_policy,
            triton_implementation_model=self.triton_implementation_model,
        )

    def plan_execution_programs(self, module, kernels):
        from flagmega.targets.core.execution_programs import plan_execution_programs


        return plan_execution_programs(module, self, kernels)

    def verify_ir(self, module) -> None:
        self.machine.verify(
            module,
            target_name=self.name,
            target_backend=self.backend_name,
            policy_version=self.policy_version,
            target_options=self.options,
            implementation_model=self.triton_implementation_model,
        )
