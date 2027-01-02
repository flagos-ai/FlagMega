# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepare verified Triton launches and bind staged variants."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager

from flagmega.errors import ArtifactError
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.runtime.backends.triton.kernel_programs import verified_kernel_programs
from flagmega.runtime.backends.triton.prepared import prepare_jit_kernel
from flagmega.runtime.backends.triton.staged_launch import _DynamicWeightStagedProgram
from flagmega.runtime.core.tensor_abi import _device_core_count, _torch


@contextmanager
def _describe_jit_failure(spec, grid, default_symbol):
    try:
        yield
    except Exception as error:
        if hasattr(error, "add_note"):
            symbol = spec.get("symbol", default_symbol)
            entry = spec.get("entry_symbol", symbol)
            calls = ", ".join(spec.get("calls") or ())
            error.add_note(f"Triton launch {symbol!r} (entry {entry!r}, grid {grid}, calls [{calls}]).")
        raise


def _kernel_launch_specs(self) -> tuple[dict[str, object], ...]:
    """Per-kernel (dynamic_argument_indices, grid) for each entry in
    self.kernels, in launch order.

    Single-kernel artifacts (every one today) have no `codegen["kernels"]`
    key: this returns exactly the one spec built from the existing
    top-level `codegen["dynamic_argument_indices"]`/`["grid"]`, unchanged
    from before this method existed. Multi-kernel artifacts (opt-in via
    `codegen["kernels"]`, see ITERATION.md Trial 31-32) get one spec per
    list entry instead.
    """
    if getattr(self.ir_module, "is_serve_artifact", False):
        raw_kernels = self.codegen.get("kernels")
        if raw_kernels is not None:
            return tuple(dict(spec) for spec in raw_kernels)
        return (
            {
                "dynamic_argument_indices": tuple(
                    int(value) for value in self.codegen["dynamic_argument_indices"]
                ),
                "grid": tuple(int(value) for value in self.codegen["grid"]),
            },
        )
    if "kernel_program_schema" in self.codegen:
        return verified_kernel_programs(
            self.codegen, self.kernels, self.ir_module,
            package=self.package_descriptor, trust_verified=self._trust_verified,
        )
    raw_kernels = self.codegen.get("kernels")
    if raw_kernels is None:
        if len(self.kernels) != 1:
            raise ArtifactError(
                "Runtime module has multiple kernels but the manifest's "
                "codegen has no 'kernels' list describing them."
            )
        return (
            {
                "dynamic_argument_indices": tuple(
                    int(value) for value in self.codegen["dynamic_argument_indices"]
                ),
                "grid": tuple(int(value) for value in self.codegen["grid"]),
            },
        )
    if any(set(spec) & {"enable_static_shared", "maxnreg", "launch_pdl"} for spec in raw_kernels):
        raise ArtifactError("Per-entry compile options require a verified kernel program schema.")
    if len(raw_kernels) != len(self.kernels):
        raise ArtifactError(
            f"Manifest describes {len(raw_kernels)} kernel(s) but "
            f"{len(self.kernels)} were resolved from the generated source."
        )
    return tuple(
        {
            "dynamic_argument_indices": tuple(
                int(value) for value in spec["dynamic_argument_indices"]
            ),
            "grid": tuple(int(value) for value in spec["grid"]),
        }
        for spec in raw_kernels
    )

def _prepare_backend(self, external_arguments: tuple[object, ...]) -> None:
    from flagmega.runtime.backends.triton.runtime import _requires_grid_wide_sync

    self._clear_step_graphs()
    self._step_graph_compatible = False
    context = getattr(self, "_diagnostic_resources", None)
    if context is not None:
        context.verify_artifact(self.artifact, self.manifest, self.codegen)
    frozen = getattr(self, "_frozen_native", None)
    if frozen is not None:
        frozen.verify_artifact(self.artifact, self.manifest, self.codegen)
    arguments = self._prepare_runtime_arguments(external_arguments)
    cross=self.codegen.get('continuous_stream_contract',{})
    if cross.get('pointer_table_arguments'):
        root_names=self.runtime_binding['signature']
        pointers=[arguments[root_names.index(name)].data_ptr() for name in cross['pointer_table_arguments']]
        if getattr(self,'_cross_pointer_values',None)!=pointers:
            table=_torch().tensor(pointers,dtype=_torch().int64)
            begin=cross['pointer_table_base']
            self._pool_values['workspace'][begin:begin+8*len(pointers)].view(_torch().int64).copy_(table,non_blocking=False)
            self._cross_pointer_values=pointers
    specs = getattr(self, "_bank_launch_specs", None) or self._kernel_launch_specs()
    target = self.manifest.get("target", "")
    stager = self._create_cold_stager(specs)
    staged_entries = stager.entry_variants() if stager is not None else {}
    is_serve_artifact = getattr(self.ir_module, "is_serve_artifact", False)
    program_context = (
        None if is_serve_artifact else self._triton_hal_method("triton_program_context")(self.ir_module)
    )
    from flagmega.runtime.backends.triton.precompiled import (
        active_cubin_recorder,
        use_precompiled_cubins,
    )

    bucket_hash = str(self.manifest.get("semantic_hash") or "")
    recorder = active_cubin_recorder()
    if recorder is not None:
        recorder.record_bucket_metadata(self.manifest, self._function_offset_specs, self.kernels)

    with self._device_hal.compilation_knobs(target), use_precompiled_cubins(
        self.artifact, bucket_semantic_hash=bucket_hash,
    ):
        prepared, grid_functions = [], []
        for index, (kernel, spec) in enumerate(zip(self.kernels, specs, strict=True)):
            grid = spec['grid']
            grid_function = None
            if "launch_recipe" in spec:
                recipe = TaskLaunchRecipe.from_data(spec["launch_recipe"])
                cores = _device_core_count(_torch(), self._device)
                if "dynamic_grid_expressions" in spec:
                    grid_function = self._runtime_grid_function(kernel, spec, recipe, cores)
                else:
                    grid = recipe.resolve(sm_count=cores)
            grid_functions.append(grid_function)
            partition = spec.get("task_owner_partition", {})
            grid = self._triton_hal_method("triton_program_grid")(grid, partition, self._device)
            context = getattr(self, "_diagnostic_resources", None)
            if context is not None:
                symbol = (self.codegen["kernels"][index]["symbol"]
                          if self.codegen.get("kernels") is not None else self.codegen["symbol"])
                context = context.for_entry(symbol)
            contract = self._device_hal.build_resource_contract(
                {**self.codegen, "num_warps": spec.get("num_warps", self.codegen["num_warps"])},
                self.manifest.get("target"),
                requires_grid_wide_sync=spec.get(
                    "requires_grid_wide_sync", _requires_grid_wide_sync(self.ir_module)
                ),
                device=self._device,
                capability_snapshot=self._capability_snapshot, diagnostic_resources=context,
            )
            if is_serve_artifact and "resolved_launch_options" in spec:
                from dataclasses import replace

                contract = replace(
                    contract,
                    resident_blocks_per_sm=int(spec.get("resolved_resident_blocks_per_sm", 1)),
                    registers_per_thread_limit=int(
                        spec.get("resolved_registers_per_thread_limit", contract.registers_per_thread_limit)
                    ),
                )
                options = dict(spec["resolved_launch_options"])
            else:
                contract, options = self._triton_hal_method("triton_program_options")(
                    self.ir_module, target, self._device, spec, grid, contract, program_context,
                )
            from flagmega.runtime.backends.triton.program_arguments import BoundProgram, project_arguments
            bindings = spec.get("argument_bindings")
            bound_arguments = arguments if bindings is None else project_arguments(bindings, arguments)
            stream_contract=spec.get('continuous_stream_contract', {})
            if stream_contract.get('q8_aligned'):
                cores = _device_core_count(_torch(), self._device)
                if grid[0] > stream_contract.get("resident_ctas_per_sm", 6) * cores:
                    raise ArtifactError(f'Q8 polling grid {grid[0]} exceeds six-CTA resident capacity')
            if frozen is None:
                with _describe_jit_failure(spec, grid, self.codegen.get("symbol")):
                    instance = prepare_jit_kernel(
                        kernel,
                        bound_arguments,
                        spec["dynamic_argument_indices"],
                        grid=grid,
                        contract=contract,
                        allocation_device=self._device,
                        device_hal=getattr(self, "_device_hal", None),
                        **options,
                    )
            else:
                instance = frozen.prepare(
                    kernel,
                    bound_arguments,
                    spec["dynamic_argument_indices"],
                    grid=grid,
                    contract=contract,
                    allocation_device=self._device,
                    **options,
                )
            if not is_serve_artifact:
                self._triton_hal_method("verify_triton_program_resources")(spec, instance, program_context)
            static_roots = (
                None
                if bindings is None
                else {
                    bindings[idx]["source"]: arguments[bindings[idx]["source"]]
                    for idx in spec["dynamic_argument_indices"]
                    if bindings[idx]["kind"] != "immediate"
                    and bindings[idx]["source"] not in self.codegen["dynamic_argument_indices"]
                }
            )
            entry = (
                instance
                if bindings is None
                else BoundProgram(
                    instance, bindings, spec['dynamic_argument_indices'],
                    self.codegen['dynamic_argument_indices'], static_roots=static_roots,
                )
            )
            prepared.append(entry)
            if index in staged_entries:
                staged_entries[index] = self._prepare_staged_variants(
                    stager, staged_entries[index], spec, bound_arguments, bindings,
                    grid, contract, options, program_context, static_roots=static_roots,
                )
        if getattr(self, "_expert_bank", None) is None and self.codegen.get("kernel_program_schema") in {
            "flagmega.kernel-programs/v2-dag", "flagmega.kernel-programs/v3-dag-completion",
            "flagmega.kernel-programs/v4-functions",
            "flagmega.kernel-programs/v7-mesh-dag",
        }:
            from flagmega.runtime.programs.program_dag import ProgramDAG

            self._program_dag = ProgramDAG(
                specs, tuple(prepared), device=self._device, target=self.manifest.get("target"),
                hal=self._device_hal,
            )
        self._runtime_grids = tuple(grid_functions)
        self._prepared = tuple(prepared)
        self._release_backend()
        self._cold_stager = stager
        if stager is not None:
            stager.bind_prepared(staged_entries)
        self._step_graph_compatible = (
            stager is None and (not self.runtime_binding.get("runtime_dim_symbols")
                                or self._fixed_graph_stream is not None)
            and self._triton_hal_method("supports_device_graph")(self._device)
            and self._program_dag is None and not self._needs_device_dptr
            and (len(prepared) > 1 or self._fixed_graph_stream is not None)
            and all(self._step_graph_kernel_compatible(kernel) for kernel in prepared)
        )

    self.prepare_count += 1
    self._mark_prepared()

def _prepare_staged_variants(
    self, stager, entry, spec, arguments, bindings, grid, contract, options, program_context,
    *, static_roots=None,
):
    from flagmega.runtime.backends.triton.program_arguments import BoundProgram

    phase, variants = entry
    stage_grid = stager.phase_grid(phase, grid, stager.experts)

    if phase == 1:
        kernels = ((variants[0], (stager.snapshot,), False),)
    else:
        resident, cold = variants
        bank_args = [(mapping,) for mapping in stager.stage_map]
        dynamic_weights = phase in (4, 6)
        if dynamic_weights:
            bank_args = [(*args, weights, stager.slot_bytes)
                         for args, weights in zip(bank_args, stager.staging, strict=True)]
        kernels = (
            (resident, bank_args[0], False),
            *((cold, args, dynamic_weights) for args in bank_args),
        )

    prepared = []
    cold_base = None
    for variant, stage_args, dynamic_weights in kernels:
        dyn_indices = (
            (*spec["dynamic_argument_indices"], len(arguments) + 1)
            if dynamic_weights
            else spec["dynamic_argument_indices"]
        )
        if phase != 1 and variant is cold and cold_base is not None:
            dyn_set = set(dyn_indices)
            replacements = {
                len(arguments) + offset: value
                for offset, value in enumerate(stage_args)
                if (len(arguments) + offset) not in dyn_set
            }
            alternative = cold_base.with_static_arguments(replacements)
        else:
            alternative = prepare_jit_kernel(
                variant, (*arguments, *stage_args), dyn_indices,
                grid=getattr(variant, "flagmega_stage_grid", stage_grid), contract=contract,
                allocation_device=self._device, device_hal=getattr(self, "_device_hal", None), **options,
            )
            if not getattr(self.ir_module, "is_serve_artifact", False):
                self._triton_hal_method("verify_triton_program_resources")(spec, alternative, program_context)
            if phase != 1 and variant is cold:
                cold_base = alternative
        if dynamic_weights:
            prepared.append(_DynamicWeightStagedProgram(
                alternative, bindings, spec["dynamic_argument_indices"],
                self.codegen["dynamic_argument_indices"], static_roots=static_roots,
            ))
        else:
            prepared.append(alternative if bindings is None else BoundProgram(
                alternative, bindings, spec["dynamic_argument_indices"],
                self.codegen["dynamic_argument_indices"], static_roots=static_roots,
            ))
    return tuple(prepared)

def _runtime_grid_function(self, kernel, spec, recipe, cores):
    if recipe.program_kind.value == "ordinary":
        if getattr(kernel, "is_direct_cubin_proxy", False):
            from flagmega.ir.types.dim_expr import Dimension, evaluate_dim

            axes = tuple(
                Dimension.from_data(axis) if isinstance(axis, Mapping) else int(axis)
                for axis in spec["dynamic_grid_expressions"]
            )

            def resolve(dims):
                return tuple(
                    evaluate_dim(axis, dims) if isinstance(axis, Dimension) else axis
                    for axis in axes
                )

            return resolve
        name = f"_flagmega_grid_{spec['symbol']}"
        function = getattr(getattr(kernel, "fn", kernel), "__globals__", {}).get(name)
        if not callable(function):
            raise ArtifactError(f"Missing verified runtime grid function {name!r}.")

        def resolve(dims):
            return function(*(dims[symbol] for symbol in self._runtime_dim_names))
    else:
        def resolve(dims):
            return recipe.resolve(sm_count=cores, runtime_dims=dims)
    return resolve

