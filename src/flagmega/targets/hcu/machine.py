# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hygon HCU physical target-machine profile.

AMD-shaped T0 machine: portable Triton catalog, warp/tile caps, NVIDIA planner
stubs. Policy is two layers only:

1. ``HcuCapability`` — what the chip does not support (no cooperative / TMA / …).
2. ``plan_launch`` — ordinary single-CTA launch (HCU has no cooperative TLE).

Catalog admission is ``capability.supports(requires)`` plus dropping kernels
that embed grid barriers. Warp/tile caps are correctness clamps, not a third
"plain Triton" switch.
"""

from __future__ import annotations

from dataclasses import replace

from flagmega.errors import IRVerificationError
from flagmega.ir import IRModule, Placement
from flagmega.passes.distributed.cost.operation_cost import DistributedOperationCostModel
from flagmega.passes.distributed.materialize.realization import SameChipParameterViewReshardRealizationPolicy
from flagmega.passes.distributed.cost.reshard_cost import DistributedReshardCostModel
from flagmega.targets.ftt.options import FttTargetOptions
from flagmega.targets.hcu.capability import HcuCapability
from flagmega.targets.nvidia.launch import sm90_launch_parameters as _placeholder_launch_parameters
from flagmega.targets.nvidia.memory import sm90_bufferization_options as _placeholder_bufferization_options
from flagmega.targets.nvidia.package import sm90_codegen_package_plan as _placeholder_codegen_package_plan
from flagmega.targets.nvidia.shared_layout import verify_shared_workspaces
from flagmega.targets.nvidia.verifier import verify_sm90_module as _placeholder_verify_module
from flagmega.targets.nvidia.workspaces import attach_workspace_requirements
from flagmega.targets.core.selection import CapabilitySelectionPolicy
from flagmega.targets.core.topology import DeviceTopologyProfile, bound_transfer_pipeline_to_shared_memory

# AMD-style warp cap: 4 * wave64 = 256 threads / CTA.
_MAX_WARPS = 4

# Keep portable tiles from overshooting tiny decode shapes.
_TILE_CAPS = {
    "vocab_tile": 32,
    "elements_per_program": 16,
    "token_tile": 16,
}

_ORDINARY_PREFERENCES = {
    "greedy_sample": ("tir.greedy_sample.local_argmax",),
    "update_paged_attention_kv_cache": ("tir.update_paged_attention_kv_cache.decode_local",),
    "update_paged_attention_kv_cache_pair": ("tir.update_paged_attention_kv_cache_pair.decode_local",),
    "paged_attention_partial": ("tir.paged_attention_partial.decode_t16",),
}

# Combine kernels tag cooperative only for megakernel fusion; under ordinary
# host-serialized launches they need no TLE. Strip that tag so capability admits them.
_ORDINARY_COMBINE_IDS = frozenset({
    "tir.paged_attention_combine.decode",
    "tir.paged_attention_gated_combine.decode",
    "tir.paged_attention_gated_combine.decode_t32",
    "tir.paged_attention_gated_combine.decode_t64",
})


def _cap_parameters(impl):
    params = dict(impl.parameters)
    changed = False
    warps = params.get("compute_num_warps")
    if warps is not None and warps > _MAX_WARPS:
        params["compute_num_warps"] = _MAX_WARPS
        changed = True
    for key, limit in _TILE_CAPS.items():
        value = params.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value > limit:
            params[key] = limit
            changed = True
    return replace(impl, parameters=params) if changed else impl


def _for_ordinary_launch(impl):
    """Drop mesh gates that only apply to cooperative / 1-CTA-mesh selection."""

    requires = tuple(impl.requires)
    if impl.id in _ORDINARY_COMBINE_IDS:
        requires = tuple(r for r in requires if r not in {"cooperative_grid", "grid_sync"})
        impl = replace(impl, requires=requires)
    drop = ()
    if impl.id == "tir.greedy_sample.local_argmax":
        drop = ("single_owner",)
    elif impl.contract.get("single_owner_ordinary"):
        drop = ("single_owner_ordinary",)
    if drop:
        impl = replace(impl, contract={k: v for k, v in impl.contract.items() if k not in drop})
    return impl


def _admit(impl, capability: HcuCapability) -> bool:
    if impl.facts.get("explicit_only"):
        return False
    if impl.facts.get("required_codegen_backend") not in (None, "triton"):
        return False
    if impl.facts.get("internal_grid_barriers"):
        return False
    if impl.variant == "packed_k_major_threaded_fma":
        return False
    return capability.supports(impl.requires)


def hcu_portable_triton_implementation_model(capability: HcuCapability | None = None):
    """Ordinary-decode portable catalog admitted by ``HcuCapability``."""

    from flagmega.codegen.triton.catalogs.platforms.nvidia.common import _ordinary_portable_model

    capability = capability or HcuCapability()
    base = _ordinary_portable_model()
    kept = []
    for impl in base.implementations:
        impl = _for_ordinary_launch(impl)
        if not _admit(impl, capability):
            continue
        kept.append(bound_transfer_pipeline_to_shared_memory(_cap_parameters(impl), capability))
    kept_ids = {impl.id for impl in kept}
    preferences = {
        family: tuple(candidate_id for candidate_id in ids if candidate_id in kept_ids)
        for family, ids in base.preferences.items()
    }
    preferences = {family: ids for family, ids in preferences.items() if ids}
    by_family: dict[str, list[str]] = {}
    for impl in kept:
        by_family.setdefault(impl.family, []).append(impl.id)
    for family, ids in by_family.items():
        preferences.setdefault(family, tuple(ids))
    for family, preferred in _ORDINARY_PREFERENCES.items():
        if family not in preferences:
            continue
        ordered = tuple(pid for pid in preferred if pid in kept_ids)
        preferences[family] = ordered + tuple(pid for pid in preferences[family] if pid not in ordered)
    return replace(
        base,
        name="hcu-portable/v0",
        implementations=tuple(kept),
        preferences=preferences,
        use_cost_model=False,
        _cost_model_preferences=None,
    )


class HcuMachine:
    """HCU physical services: capability-gated catalog + ordinary launch."""

    name = "hcu"
    policy_version = "hcu-machine/v0"
    codegen_platform = "hcu"
    codegen_architecture = "generic"
    forms_interleaved_projection = False

    def __init__(self, capability: HcuCapability | None = None, *, implementation_model=None) -> None:
        self.capability = capability or HcuCapability()
        self.codegen_architecture = self.capability.arch
        if implementation_model is not None:
            verify_shared_workspaces(implementation_model)
        self._implementation_model = implementation_model

    @property
    def topology(self) -> DeviceTopologyProfile:
        return self.roofline_topology

    @property
    def roofline_topology(self) -> DeviceTopologyProfile:
        return DeviceTopologyProfile("hcu-poc-reference", 64, 64 << 20, 800, 2000)

    def default_ftt_options(self) -> FttTargetOptions:
        return FttTargetOptions(
            placements=(Placement((1,), "x", "b"),),
            vector_lane_bytes=16,
            vector_max_axes=1,
            packing_vector_bytes=16,
            packing_k_pack=2,
        )

    def distributed_reshard_realization_policy(self):
        return SameChipParameterViewReshardRealizationPolicy()

    def triton_implementation_model(self, supplied=None):
        if supplied is None and self._implementation_model is None:
            return hcu_portable_triton_implementation_model(self.capability)
        model = supplied if supplied is not None else self._implementation_model
        kept = []
        for impl in model.implementations:
            impl = _for_ordinary_launch(impl)
            if not _admit(impl, self.capability):
                continue
            kept.append(bound_transfer_pipeline_to_shared_memory(_cap_parameters(impl), self.capability))
        return replace(model, implementations=tuple(kept))

    def bufferization_options(self):
        return _placeholder_bufferization_options(self.capability)

    def distributed_reshard_cost_model(self):
        operation_cost = self.distributed_operation_cost_model()
        return DistributedReshardCostModel(
            grid_synchronization_cost=operation_cost.grid_synchronization_cycles,
            operation_cost_model=operation_cost,
        )

    def distributed_operation_cost_model(self):
        return DistributedOperationCostModel(
            block_local_read_bytes_per_cycle=1024,
            block_local_write_bytes_per_cycle=1024,
            block_local_latency_cycles=20,
            elementwise_elements_per_cycle=64,
            simt_fma_per_cycle=32,
            tensor_core_mac_per_cycle=512,
            dp4a_mac_per_cycle=128,
            inter_chip_read_bytes_per_cycle=13,
            inter_chip_write_bytes_per_cycle=13,
            inter_chip_collective_latency_cycles=37500,
            chip_global_read_bytes_per_cycle=1024,
            chip_global_write_bytes_per_cycle=1024,
            chip_global_latency_cycles=300,
            block_synchronization_cycles=25,
            grid_synchronization_cycles=2200,
            identity="hcu.poc-target-op-cost/v0",
        )

    def selection_policy(self, options: FttTargetOptions):
        del options
        return CapabilitySelectionPolicy()

    def annotate_workspaces(self, node, candidates, module, *, mesh_hierarchy):
        return attach_workspace_requirements(
            node, candidates, module, mesh_hierarchy=mesh_hierarchy
        )

    def plan_launch(self, module, kernel_nodes) -> dict[str, object]:
        launch = _placeholder_launch_parameters(module, kernel_nodes)
        return {
            **launch,
            "num_warps": min(int(launch["num_warps"]), _MAX_WARPS),
            "cooperative_grid": False,
            "ordinary_launch_allowed": True,
        }

    def plan_codegen_package(self, module, kernel_nodes, options: FttTargetOptions) -> dict[str, object]:
        # ``plan_launch`` already cleared cooperative on the module launch_contract.
        plan = _placeholder_codegen_package_plan(module, kernel_nodes, self.capability, options)
        package_launch = dict(plan["launch"])
        package_launch["cooperative_grid"] = False
        package_launch["grid"] = (1, 1, 1)
        package_launch["num_warps"] = min(int(package_launch.get("num_warps", _MAX_WARPS)), _MAX_WARPS)
        return {**plan, "launch": package_launch}

    def verify(
        self,
        module: IRModule,
        *,
        target_name: str,
        target_backend: str,
        policy_version: str,
        target_options: FttTargetOptions,
        implementation_model,
    ) -> None:
        if module.stage in {
            "selected_tir",
            "canonicalized_tir",
            "microkernel_candidates",
            "selected_microkernels",
            "packaged_tir",
            "memory_placed_tir",
            "allocated_tir",
            "scheduled_tir",
            "synchronized_tir",
            "bufferized_tir",
        }:
            expected = {
                "target_backend": target_backend,
                "target_machine": self.name,
                "target_machine_policy": self.policy_version,
            }
            mismatches = {
                name: (value, module.metadata.get(name))
                for name, value in expected.items()
                if module.metadata.get(name) != value
            }
            if mismatches:
                raise IRVerificationError(
                    f"HCU module metadata mismatches machine identity: {mismatches}.",
                    stage=module.stage,
                )
        _placeholder_verify_module(
            module,
            self.capability,
            target_name=target_name,
            policy_version=policy_version,
            target_options=target_options,
            implementation_model=implementation_model,
        )


__all__ = ["HcuMachine", "hcu_portable_triton_implementation_model"]
