# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build and verify the physical buffer plan for each function."""

from __future__ import annotations

from dataclasses import replace

from flagmega.compiler.core.passes.tir.bufferize.allocation_session import AllocationSession
from flagmega.compiler.core.passes.tir.bufferize.allocators.arena import ArenaAllocator as ArenaAllocator
from flagmega.compiler.core.passes.tir.bufferize.allocators.arena import _component_nbytes as _component_nbytes
from flagmega.compiler.core.passes.tir.bufferize.allocators.arena import _component_shape as _component_shape
from flagmega.compiler.core.passes.tir.bufferize.allocators.arena import _dense_strides as _dense_strides
from flagmega.compiler.core.passes.tir.bufferize.allocators.arena import _is_scalar_constant as _is_scalar_constant
from flagmega.compiler.core.passes.tir.bufferize.allocators.arena import _physical_nbytes as _physical_nbytes
from flagmega.compiler.core.passes.tir.bufferize.analysis.alias_analysis import AliasAnalysis
from flagmega.compiler.core.passes.tir.bufferize.analysis.alias_solver import AliasSolver as AliasSolver
from flagmega.compiler.core.passes.tir.bufferize.analysis.alignment import transfer_source_alignment_requirements
from flagmega.compiler.core.passes.tir.bufferize.analysis.call_input_ownership import non_consumable_parameters
from flagmega.compiler.core.passes.tir.bufferize.analysis.call_storage import canonical_call_storage_values
from flagmega.compiler.core.passes.tir.bufferize.analysis.graph import callee_first_functions
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import BufferLiveness as BufferLiveness
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import (
    _canonical_global_values as _canonical_global_values,
)
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import (
    _descriptor_matches_type as _descriptor_matches_type,
)
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import (
    _distributed_storage_kind as _distributed_storage_kind,
)
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import _field_binding as _field_binding
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import (
    _function_argument_leaf_requirements as _function_argument_leaf_requirements,
)
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import _leaf_types as _leaf_types
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import _maximum_shape as _maximum_shape
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import (
    _metadata_only_structural_values as _metadata_only_structural_values,
)
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import _tensor_type as _tensor_type
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import (
    _top_level_leaf_indices as _top_level_leaf_indices,
)
from flagmega.compiler.core.passes.tir.bufferize.planning.banks import ExpertBankPlanning
from flagmega.compiler.core.passes.tir.bufferize.planning.banks import _is_parameter_bank as _is_parameter_bank
from flagmega.compiler.core.passes.tir.bufferize.planning.calls import CallPlanning
from flagmega.compiler.core.passes.tir.bufferize.planning.functions import FunctionPlanning
from flagmega.compiler.core.passes.tir.bufferize.planning.options import BufferizationOptions as BufferizationOptions
from flagmega.compiler.core.passes.tir.bufferize.planning.readonly import ReadonlyPlanning
from flagmega.compiler.core.passes.tir.bufferize.planning.results import CallResultPlanning
from flagmega.compiler.core.passes.tir.bufferize.planning.storage import ParameterStorage
from flagmega.compiler.core.passes.tir.bufferize.planning.values import ValuePlanning
from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization import (
    AllocationStrategy,
    BufferDescriptor,
    BufferPlan,
    FunctionBufferPlan,
    MemoryAllocationScope,
    MemorySpace,
    PhysicalBuffer,
)
from flagmega.ir.bufferization.memory_pool import ExpertBank
from flagmega.ir.core.model import IRModule
from flagmega.ir.schemas.pinned_readonly import PinnedReadonlyPlan as PinnedReadonlyPlan
from flagmega.ir.schemas.pinned_readonly import extract_pinned_readonly_plan as extract_pinned_readonly_plan
from flagmega.ir.schemas.pinned_readonly import readonly_plan
from flagmega.ir.types.distributed_type import launch_chip_count


class BufferPlanner(
    ReadonlyPlanning,
    FunctionPlanning,
    ParameterStorage,
    CallPlanning,
    ValuePlanning,
    ExpertBankPlanning,
    CallResultPlanning,
    AliasSolver,
    ArenaAllocator,
    BufferLiveness,
):
    """Build a MemSpan-based buffer plan without mutating semantic TIR nodes."""

    def __init__(
        self,
        module: IRModule,
        options: BufferizationOptions,
        *,
        reuse_preferences=None,
        allocation_session=None,
        completion_ends=None,
    ) -> None:
        self.module = module
        from flagmega.ir.tir import auxiliary_workspace_memory_space, kernel_dispatch_of

        existing_names = set(options.memory_space_map)
        extra_spaces = []
        for function in module.kernel_callable_map.values():
            dispatch = kernel_dispatch_of(function)
            if dispatch is None:
                continue
            for workspace in dispatch.workspaces:
                name = workspace.memory_space
                if name in existing_names:
                    continue
                auxiliary = auxiliary_workspace_memory_space(name)
                if auxiliary is not None:
                    extra_spaces.append(auxiliary)
                    existing_names.add(name)
        if extra_spaces:
            options = replace(options, memory_spaces=(*options.memory_spaces, *extra_spaces))
        self.options = options
        self.reuse_preferences = reuse_preferences or {}
        self.completion_ends = completion_ends or {}
        spaces = options.memory_space_map
        try:
            self.workspace_space = spaces[options.workspace]
            self.rdata_space = spaces[options.readonly_data]
        except KeyError as error:
            raise IRVerificationError(f"Missing required buffer memory space {error.args[0]!r}.") from error
        if not self.workspace_space.supports_lifetime_reuse:
            raise IRVerificationError("Workspace memory must support lifetime reuse.")
        if self.rdata_space.strategy is not AllocationStrategy.LINEAR:
            raise IRVerificationError("Readonly data memory must use linear allocation.")
        self.function_pool_spaces = {
            value.name: value
            for value in options.memory_spaces
            if value.supports_lifetime_reuse
            and value.allocation_scope is MemoryAllocationScope.FUNCTION
            and value.kind != "shared"
        }
        if self.workspace_space.name not in self.function_pool_spaces:
            raise IRVerificationError("Default workspace must be a non-shared function-scoped lifetime pool.")
        self.allocator = allocation_session or AllocationSession(options)
        if (
            self.allocator.optimization_level != options.optimization_level
            or self.allocator.solver_time_seconds != options.solver_time_seconds
        ):
            raise IRVerificationError("Allocation session does not match bufferization options.")
        self.allocation_records = []
        self.shared_space = spaces.get("shared")
        self.alias_analysis = AliasAnalysis()
        self.full_value_reads = {value for function in module.functions for value in function.outputs}
        self.full_value_reads.update(
            value for node in module.nodes if node.op != "builtin.get_item" for value in node.inputs
        )
        self.non_consumable_parameters = non_consumable_parameters(module)
        from flagmega.ir.schemas.program_order import program_ancestors

        self.concurrent_programs = program_ancestors(module.metadata.get("kernel_program_partition")) is not None
        self.non_consumable_physical_buffers: set[str] = set()
        self.required_alignments = transfer_source_alignment_requirements(module)
        self.descriptors: dict[str, BufferDescriptor] = {}
        self.bindings: dict[str, tuple[str, ...]] = {}
        self.physical_buffers: dict[str, PhysicalBuffer] = {}
        bank = module.metadata.get("expert_bank")
        self.expert_bank = None if bank is None else ExpertBank.from_data(bank)
        self.bank_spaces = ()
        self.bank_roots = {} if self.expert_bank is None else self.expert_bank.roots
        if self.bank_roots:
            if set(spaces).intersection(self.bank_roots):
                raise IRVerificationError("Expert bank root names collide with target memory spaces.")
            self.bank_spaces = tuple(
                MemorySpace(
                    root.name,
                    root.provenance,
                    root.alignment,
                    root.nbytes,
                    AllocationStrategy.LINEAR,
                    allocation_scope=MemoryAllocationScope.MODULE,
                )
                for root in self.bank_roots.values()
            )
            self.physical_buffers.update(
                {
                    f"expert_bank:{root.name}": PhysicalBuffer(
                        f"expert_bank:{root.name}",
                        root.name,
                        root.nbytes,
                        root.alignment,
                        role="expert_bank",
                    )
                    for root in self.bank_roots.values()
                }
            )
        self.function_plans: dict[str, FunctionBufferPlan] = {}
        self.persistent_workspace_spaces: dict[str, set[str]] = {}
        self.readonly_result_views: dict[str, frozenset[tuple[str, str]]] = {}
        self.rdata_offset = 0
        self._physical_serial = 0
        # Tensor-descriptor transfers address a module-global tensor map.  A
        # chip-local component cannot be passed to those kernels because the
        # descriptor's base/stride contract is canonical.  Compute this from
        # selected-kernel capabilities and propagate it through graph-call
        # boundaries so both the formal parameter and its rdata source keep
        # the same physical representation.
        self.canonical_global_values = canonical_call_storage_values(module, _canonical_global_values(module))
        # A module-scoped readonly pool is loaded once per process.  When the
        # launch mesh has device/node axes, rdata descriptors use one segment
        # per chip and retain only block-owner components in each segment.
        self.rdata_chip_sharding = bool(options.rdata_chip_sharding or launch_chip_count(module) > 1)

    def _is_function_pool_storage(self, storage: str) -> bool:
        return storage in self.function_pool_spaces

    def _temporary_memory_space(self, node) -> MemorySpace | None:
        raw = node.metadata.get("bufferization.memory_space")
        if raw is None:
            return None
        name = str(raw)
        try:
            return self.function_pool_spaces[name]
        except KeyError as error:
            raise IRVerificationError(
                f"Node {node.id!r} requests invalid function memory space {name!r}.",
                stage=self.module.stage,
                node_id=node.id,
            ) from error

    def run(self) -> BufferPlan:
        self._plan_prim_function_shared_workspaces()
        self._plan_rdata()
        pinned = self.options.pinned_readonly_plan
        if pinned is not None:
            pinned.verify_matches(readonly_plan(
                self.module, self.descriptors.values(),
                segment_nbytes=pinned.segment_nbytes, alignment=self.rdata_space.granularity,
            ), stage=self.module.stage)
        for function in callee_first_functions(self.module):
            self._plan_function(function)
        entry_plan = self.function_plans[self.module.entry]
        entry_workspace = entry_plan.memory_pool_map[self.workspace_space.name]
        entry = self.module.function_map[self.module.entry]
        plan = BufferPlan(
            buffers=tuple(self.descriptors.values()),
            physical_buffers=tuple(self.physical_buffers.values()),
            memory_spaces=(*self.options.memory_spaces, *self.bank_spaces),
            functions=tuple(self.function_plans[value.name] for value in self.module.functions),
            workspace_bytes=entry_workspace.scope_bytes,
            rdata_bytes=(pinned.segment_nbytes if pinned is not None
                         else self.rdata_space.allocation_bytes(self.rdata_offset)),
            alignment=entry_workspace.alignment,
            entry_inputs=tuple((node_id, self.bindings[node_id]) for node_id in entry.parameters),
            entry_outputs=tuple((node_id, self.bindings[node_id]) for node_id in entry.outputs),
            allocator=self.allocator.name,
            default_workspace=self.workspace_space.name,
            optimization_level=self.options.optimization_level,
            allocation_records=tuple(self.allocation_records),
            expert_bank=self.expert_bank,
        )
        if self.expert_bank is not None:
            from flagmega.compiler.core.passes.tir.bufferize.analysis.completion_lifetimes import expert_bank_epochs

            plan = replace(plan, expert_bank_epochs=expert_bank_epochs(self.module, plan))
        return plan































def plan_buffers(
    module: IRModule,
    *,
    alignment: int = 256,
    options: BufferizationOptions | None = None,
    allocation_session: AllocationSession | None = None,
) -> BufferPlan:
    from flagmega.compiler.core.passes.tir.bufferize.allocators.reuse_preferences import (
        collect_reuse_preferences,
        dominates_memory_schedule,
    )

    resolved_options = options or BufferizationOptions.generic(alignment=alignment)
    session = allocation_session or AllocationSession(resolved_options)
    baseline = BufferPlanner(module, resolved_options, allocation_session=session).run()
    if resolved_options.optimization_level == "fast":
        return baseline
    from flagmega.compiler.core.passes.tir.bufferize.analysis.completion_lifetimes import (
        CompletionCapacityUnavailableError,
        completion_lifetime_ends,
    )

    best = baseline
    completion_ends = {}
    seen = []
    for include_chip_local in (False, True):
        proposed_ends = completion_lifetime_ends(module, baseline, include_chip_local=include_chip_local)
        if not proposed_ends or proposed_ends in seen:
            continue
        seen.append(proposed_ends)
        try:
            proposal = BufferPlanner(
                module, resolved_options, allocation_session=session, completion_ends=proposed_ends
            ).run()
        except CompletionCapacityUnavailableError as error:
            import logging

            logging.getLogger(__name__).debug("Completion-lifetime proposal not generated: %s", error)
        else:
            if dominates_memory_schedule(
                module, proposal, best, pool_baseline=baseline, bytes_budget=resolved_options.barrier_bytes_budget
            ):
                best = proposal
                completion_ends = proposed_ends
    preferences = collect_reuse_preferences(module, best)
    if not preferences:
        return best
    # Always include the zero-spend placement. A positive local SAT budget can
    # expose new hazards or compound through callee frames; rejecting that
    # proposal must not discard an already feasible synchronization improvement.
    budget = resolved_options.barrier_bytes_budget
    local_budgets = tuple(dict.fromkeys((0, budget, budget // 2, budget // 4)))
    for _ in range(resolved_options.barrier_fixpoint_rounds):
        changed = False
        for local_budget in local_budgets:
            candidate = BufferPlanner(
                module,
                replace(resolved_options, barrier_bytes_budget=local_budget),
                reuse_preferences=preferences,
                allocation_session=session,
                completion_ends=completion_ends,
            ).run()
            # The original pool sizes define an absolute cap across all rounds.
            # Compare actual entry rendezvous, including composed callee costs;
            # allocation preferences alone are not a synchronization proof.
            if dominates_memory_schedule(
                module,
                candidate,
                best,
                bytes_budget=budget,
                pool_baseline=baseline,
            ):
                best = candidate
            # Even a rejected layout is a counterexample: relocation can expose
            # a different real reuse hazard. Retain its pairs for the next solve
            # while retaining only verified, globally feasible improvements.
            collected = collect_reuse_preferences(module, candidate)
            updated = {
                key: tuple(sorted(set(preferences.get(key, ())) | set(collected.get(key, ()))))
                for key in sorted(preferences.keys() | collected.keys())
            }
            changed |= updated != preferences
            preferences = updated
        if not changed:
            break
    return best
