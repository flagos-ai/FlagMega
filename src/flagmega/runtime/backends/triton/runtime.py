# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton JIT preparation, launch and resource admission."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping

from flagmega.errors import ArtifactError
from flagmega.runtime.backends.triton.prepared import _BASE_PREPARED_LAUNCH, PreparedKernel
from flagmega.runtime.backends.triton.staged_launch import _replay_dense_segment as _replay_dense_segment
from flagmega.runtime.core.tensor_abi import _torch
from flagmega.runtime.hal import builtin_device_hal
from flagmega.runtime.hal.base import BaseDeviceHal
from flagmega.runtime.offload.stager import (
    ColdExpertPrefillStager,
    cold_stage_enabled,
    cold_stage_groups,
)
from flagmega.runtime.programs.call_graph_runtime import BaseCallGraphRuntime
from flagmega.runtime.programs.function_offsets import verify_function_offset_source


def _requires_grid_wide_sync(ir_module) -> bool:
    launch_contract = ir_module.metadata.get("launch_contract")
    if not isinstance(launch_contract, Mapping):
        return False
    return bool(launch_contract.get("cooperative_grid", False))

def _resource_contract(codegen, target, *, requires_grid_wide_sync=False, device=None,
                       diagnostic_resources=None):
    target = str(target or "")
    return builtin_device_hal(target).build_resource_contract(
        codegen, target, requires_grid_wide_sync=requires_grid_wide_sync,
        device=device, diagnostic_resources=diagnostic_resources,
    )

def _target_shared_memory_capacity_bytes(target: str) -> int:
    return builtin_device_hal(target).shared_memory_capacity(target)

def _triton_readonly_device_pool(pool, codegen, module):
    """Transform a freshly verified pool once, before preparation or capture."""
    contract = codegen.get("triton_readonly_device_layout")
    if contract is None:
        return pool
    if codegen.get("triton_readonly_layout") is not None:
        from flagmega.abi.memory.readonly_layout import validate_layout_data
        validate_layout_data(codegen, module_semantic_hash=module.semantic_hash)
    from flagmega.abi.memory.readonly_layout import apply_readonly_layout
    return apply_readonly_layout(pool, contract, module)

class TritonCallGraphRuntime(BaseCallGraphRuntime):
    """Prepare JIT entries and submit their verified serial or DAG schedule."""

    from flagmega.runtime.backends.triton.triton_preparation import (
        _kernel_launch_specs as _kernel_launch_specs,
    )
    from flagmega.runtime.backends.triton.triton_preparation import (
        _prepare_backend as _prepare_backend,
    )
    from flagmega.runtime.backends.triton.triton_preparation import (
        _prepare_staged_variants as _prepare_staged_variants,
    )
    from flagmega.runtime.backends.triton.triton_preparation import (
        _runtime_grid_function as _runtime_grid_function,
    )
    from flagmega.runtime.backends.triton.triton_submission import (
        _cold_prefill_graphs as _cold_prefill_graphs,
    )
    from flagmega.runtime.backends.triton.triton_submission import (
        _launch_cold_staged as _launch_cold_staged,
    )
    from flagmega.runtime.backends.triton.triton_submission import (
        _launch_prepared as _launch_prepared,
    )
    from flagmega.runtime.backends.triton.triton_submission import (
        _launch_prepared_gather as _launch_prepared_gather,
    )
    from flagmega.runtime.backends.triton.triton_submission import (
        _step_graph_kernel_compatible as _step_graph_kernel_compatible,
    )

    def __init__(self, artifact, manifest, ir_module, kernel, *, hal=None, package_descriptor=None,
                 trust_verified=False):
        super().__init__(
            artifact, manifest, ir_module, hal=hal, package_descriptor=package_descriptor,
            trust_verified=trust_verified,
        )
        # `kernel` is either a single JITFunction (the only shape every
        # existing caller/artifact uses today) or a tuple of JITFunctions:
        # a sequence launched in order on one stream, replacing in-kernel
        # grid barriers with launch boundaries for targets that opt in via
        # `codegen["kernels"]` (see perf-iteration/ITERATION.md Trial
        # 31-32). `self.kernel` stays a single JITFunction for backward
        # compatibility with every reader of that attribute.
        self.kernels: tuple = kernel if isinstance(kernel, tuple) else (kernel,)
        self.kernel = self.kernels[0]
        expected = self.runtime_binding["signature"]
        descriptor_names = tuple(spec["name"] for spec in self._descriptor_specs)
        for entry_kernel in self.kernels:
            verify_function_offset_source(
                entry_kernel, self._function_offset_specs,
                existing_names=(*expected, *(view["name"] for view in self._source_root_views),
                                "device_dptr", *self._context_argument_names,
                                *self._counter_argument_names, *descriptor_names),
            )


    @property
    def resource_report(self):
        # Single-kernel case (every artifact today): identical to before --
        # the first (only) prepared kernel's report, same dict shape every
        # existing caller depends on (e.g. report["spill_bytes"]).
        # Multi-kernel case: no artifact exercises this yet; reporting a
        # tuple of per-kernel reports here rather than silently picking one
        # is the safer default until a real caller defines what "the"
        # resource report of a kernel sequence should mean.
        if self._prepared is None:
            return None
        if len(self._prepared) == 1:
            return self._prepared[0].resource_report
        return tuple(prepared.resource_report for prepared in self._prepared)


    def sequence_programs(self):
        """Resolve the compiler's per-invocation ABI in verified launch order."""
        from flagmega.abi.programs.sequence_launch import SequenceLaunchPlan

        plan = SequenceLaunchPlan.verified(self.codegen)
        programs = tuple(zip(plan.entries, self._prepared, strict=True))
        pools = {root.buffer: self._pool_values[root.buffer] for root in plan.roots
                 if root.role in ("workspace", "readonly")}
        return plan, programs, pools


    def bind_diagnostic_resources(self, context) -> None:
        from flagmega.runtime.profiling.diagnostic_resources import BoundDiagnosticResourceContract
        if (type(context) is not BoundDiagnosticResourceContract
                or context.artifact != str(self.artifact.resolve())
                or self._diagnostic_resources is not None or self._prepared is not None):
            raise ArtifactError("Diagnostic context must bind its exact artifact before preparation.")
        context.verify_artifact(self.artifact, self.manifest, self.codegen)
        # Check every entry now; selecting one must never leave partial coverage.
        symbols = ([spec["symbol"] for spec in self.codegen["kernels"]]
                   if self.codegen.get("kernels") is not None else [self.codegen["symbol"]])
        for symbol in symbols:
            context.for_entry(symbol).require_bound()
        self._diagnostic_resources = context

    def bind_frozen_native(self, context) -> None:
        from flagmega.runtime.backends.triton.precompiled.frozen_native import BoundFrozenNative
        if type(context) is not BoundFrozenNative:
            raise ArtifactError("Frozen native selection requires a verified per-artifact binding.")
        context.verify_artifact(self.artifact, self.manifest, self.codegen)
        context.validate_kernels(self.kernels)
        self._frozen_native = context

    def _triton_hal_method(self, name):
        method = getattr(self._device_hal, name, None)
        if method is not None:
            return method
        # Device HALs registered before the per-program hooks use the base defaults.
        return getattr(BaseDeviceHal, name).__get__(self._device_hal)


    def _create_cold_stager(self, specs):
        bank = getattr(self, "_expert_bank", None)
        if (bank is None or bank.nvfp4 is None or not bank.cold_bytes
                or not self._device_hal.supports_cold_expert_staging(self.manifest.get("target", ""))
                or not cold_stage_enabled()
                or getattr(self, "_frozen_native", None) is not None or self._diagnostic_resources is not None):
            return None
        mapped = next(self._pool_values[pool["name"]] for pool in self.runtime_binding["pools"]
                      if pool["storage"] == "cold_mapped_base")
        expert_offsets = next((self._pool_values[pool["name"]] for pool in self.runtime_binding["pools"]
                               if pool["storage"] == "expert_offsets"), None)
        resident_base = next((self._pool_values[pool["name"]] for pool in self.runtime_binding["pools"]
                              if pool["storage"] == "resident_base"), None)
        layer_desc = next((self._pool_values[pool["name"]] for pool in self.runtime_binding["pools"]
                           if pool["storage"] == "layer_desc"), None)
        groups = cold_stage_groups(self.kernels, specs, mapped.cold_slot_sources, bank.nvfp4.num_experts)
        if not groups:
            return None
        first_group = min(groups)
        fixed_tokens = specs[first_group + 2]["grid"][0] if first_group + 2 < len(specs) else None
        torch = _torch()
        borrowed = getattr(self, "_borrowed_cold_staging", None)
        allocation = {}
        if borrowed is not None:
            staging_buffer, num_banks, stage_slots = borrowed
            allocation.update(staging_buffer=staging_buffer, num_banks=num_banks, stage_slots=stage_slots)
        try:
            return ColdExpertPrefillStager(
                torch, self._device, mapped, bank.nvfp4, groups,
                expert_offsets=expert_offsets, fixed_tokens=fixed_tokens,
                resident_base=resident_base, layer_desc=layer_desc,
                original_cold_bytes=bank.cold_bytes, **allocation,
            )
        except torch.OutOfMemoryError:
            return None


    def _release_backend(self):
        self._cold_dense_graphs = OrderedDict()
        stager = getattr(self, "_cold_stager", None)
        if stager is not None:
            stager.close()
        self._cold_stager = None


    def _can_capture_backend(self) -> bool:
        return PreparedKernel.launch is _BASE_PREPARED_LAUNCH

    def _has_readonly_device_layout(self) -> bool:
        return self.codegen.get("triton_readonly_device_layout") is not None

    def _transform_readonly_pool(self, pool):
        return _triton_readonly_device_pool(pool, self.codegen, self.ir_module)

def create_triton_tir_runtime(artifact, manifest, ir_module, kernel, *, hal=None, package_descriptor=None,
                              trust_verified=False):
    from flagmega.runtime.entries.entry_adapters import tir_runtime_type

    adapter = tir_runtime_type(ir_module)
    if hal is None and package_descriptor is None and not trust_verified:
        return adapter(artifact, manifest, ir_module, kernel)
    options = {"hal": hal, "package_descriptor": package_descriptor}
    if trust_verified:
        options["trust_verified"] = True
    return adapter(artifact, manifest, ir_module, kernel, **options)
