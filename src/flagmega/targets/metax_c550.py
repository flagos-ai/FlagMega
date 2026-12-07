# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""C550 single-device profile: native ordinary entries ordered on one stream."""
from dataclasses import asdict, dataclass, replace

from flagmega.codegen.triton.kernel_dispatch import selected_kernel_nodes
from flagmega.errors import IRSchemaError, IRVerificationError, StageError
from flagmega.ir import Placement, kernel_dispatch_of
from flagmega.ir.program_execution import (
    CallInvocation, FunctionProgramExecution, ProgramExecution, ProgramInvocation, loop_invocation,
)
from flagmega.passes.auto_distributed.operation_cost import DistributedOperationCostModel
from flagmega.passes.auto_distributed.reshard_cost import DistributedReshardCostModel
from flagmega.passes.functions import function_nodes
from flagmega.targets.ftt_options import FttTargetOptions
from flagmega.targets.metax.options import (
    FAST_FLAGS, REGIONS_FLAG, MetaxC550Options, MetaxC550TilePreferences,
    apply_metax_c550_tile_preferences, parse_cli_options, reject_retired_metadata,
)
# Reuse only structural planning/verification helpers; never the SM90 machine,
# feature set, implementation defaults, or launch policy.
from flagmega.targets.nvidia.memory import sm90_bufferization_options
from flagmega.targets.nvidia.package import sm90_codegen_package_plan
from flagmega.targets.nvidia.verifier import verify_sm90_module
from flagmega.targets.nvidia.workspaces import attach_workspace_requirements
from flagmega.targets.portable_triton_implementations import portable_triton_implementation_model
from flagmega.targets.pyftt import PyFttTarget
from flagmega.targets.selection import CapabilitySelectionPolicy


# Exact portable implementations whose device-wide requirements are discharged by
# checked host phase boundaries, not by an expanded hardware capability.
_HOST_PHASES = {
    'tir.greedy_sample.distributed_argmax': 1,
    'tir.qkv_rope_with_cache.decode': 1,
    'tir.gather_reduce_qkv_rope_with_cache.decode': 1,
    'tir.paged_attention_combine.decode': 0,
    'tir.distributed_boxing.gather_reduce_scatter': 0,
}


@dataclass(frozen=True)
class MetaxC550Capability:
    """Compiler support, not the set of features the silicon might expose."""

    warp_size: int = 64
    max_threads_per_block: int = 1024
    max_threads_per_sm: int = 2048
    max_registers_per_sm: int = 131072
    max_shared_memory_bytes: int = 65536
    supports_async_copy = supports_tensor_descriptor = supports_tma = False
    supports_cooperative_grid = supports_grid_sync = supports_warp_specialize = False
    supports_mma_v3 = supports_fp8 = supports_fp8_mma = False
    features = frozenset()
    package_profile = 'metax-c550'
    supported_program_compile_options = frozenset()

    def __post_init__(self):
        if tuple(asdict(self).values()) != (64, 1024, 2048, 131072, 65536) or any(
                type(v) is not int for v in asdict(self).values()):
            raise IRSchemaError('C550 capability geometry is fixed for this profile.')

    def missing(self, requirements):
        return tuple(sorted(set(requirements) - self.features))

    def supports(self, requirements):
        return not self.missing(requirements)

    def to_data(self):
        return {'schema': 'flagmega.metax-c550-capability/v1', **asdict(self),
                'grid_synchronization': 'kernel-launch-boundaries'}

    @classmethod
    def from_data(cls, data):
        result = cls()
        if dict(data) != result.to_data() or any(type(data[k]) is not int for k in asdict(result)):
            raise IRSchemaError('Invalid ordinary C550 capability snapshot.')
        return result


class MetaxC550Machine:
    name = 'metax-c550'
    policy_version = 'metax-c550-ordinary-machine/v1'
    codegen_platform = 'metax'
    codegen_architecture = 'c550'

    def __init__(self, capability=None, *, tile_preferences=None):
        if capability is not None and type(capability) is not MetaxC550Capability:
            raise TypeError('C550 requires its own capability profile.')
        if tile_preferences is not None and not isinstance(tile_preferences, MetaxC550TilePreferences):
            raise TypeError('tile_preferences must be a MetaxC550TilePreferences or None.')
        self.capability = capability or MetaxC550Capability()
        self.tile_preferences = tile_preferences

    def default_ftt_options(self):
        return FttTargetOptions(placements=(Placement((4, 8), 'yx', 'bb'),), vector_lane_bytes=16,
                                vector_max_axes=1, packing_vector_bytes=16, packing_k_pack=2)

    def triton_implementation_model(self, supplied=None):
        portable = portable_triton_implementation_model()
        model = supplied if supplied is not None else portable
        known = portable.variants
        # Catalog entries are not capability evidence. Use reviewed portable
        # contracts only, and exclude transports / in-kernel grid protocols.
        allowed = []
        for impl in model.implementations:
            stock = portable.implementation(impl.id)
            if impl.id not in known or impl != stock:
                raise IRVerificationError(f'Unreviewed C550 implementation {impl.id!r}.')
            phase = _HOST_PHASES.get(impl.id)
            if phase is not None:
                if impl.facts.get('internal_grid_barriers', 0) != phase:
                    raise IRVerificationError(f'Invalid C550 host-phase wait contract for {impl.id!r}.')
                impl = replace(impl, requires=tuple(x for x in impl.requires if x not in ('cooperative_grid', 'grid_sync')))
            if (not self.capability.supports(impl.requires) or impl.transfer_pipeline is not None
                    or impl.shared_workspaces or (impl.facts.get('internal_grid_barriers') and phase != 1)
                    or impl.facts.get('portable_triton') is False
                    or impl.parameters.get('compute_num_warps', 1) > 4
                    or impl.parameters.get('descriptor_kind') is not None):
                continue
            allowed.append(impl)
        ids = {i.id for i in allowed}
        prefs = {family: tuple(x for x in order if x in ids) for family, order in model.preferences.items()}
        base_model = replace(model, name='metax-c550-ordinary-pointer/v1', implementations=tuple(allowed),
                             preferences={name: order for name, order in prefs.items() if order})
        if self.tile_preferences is not None and self.tile_preferences.active:
            return apply_metax_c550_tile_preferences(base_model, self.tile_preferences)
        return base_model

    def bufferization_options(self):
        # Device workspace remains live across kernel boundaries. Reuse the
        # structural pool definitions, not persistent block-private allocation.
        return replace(sm90_bufferization_options(self.capability), block_local='workspace')

    def distributed_operation_cost_model(self):
        # Provisional C550 selector heuristics, not performance predictions.
        return DistributedOperationCostModel(block_local_read_bytes_per_cycle=14,
            block_local_write_bytes_per_cycle=27, block_local_latency_cycles=49,
            elementwise_elements_per_cycle=49, simt_fma_per_cycle=48,
            chip_global_read_bytes_per_cycle=1152, chip_global_write_bytes_per_cycle=1152,
            chip_global_latency_cycles=426, block_synchronization_cycles=24,
            grid_synchronization_cycles=2741, identity='metax.c550-ordinary-provisional/v1')

    def distributed_reshard_cost_model(self):
        model = self.distributed_operation_cost_model()
        return DistributedReshardCostModel(grid_synchronization_cost=model.grid_synchronization_cycles,
                                            operation_cost_model=model)

    def selection_policy(self, options):
        return CapabilitySelectionPolicy()

    def annotate_workspaces(self, node, candidates, module, *, mesh_hierarchy):
        return attach_workspace_requirements(node, candidates, module, mesh_hierarchy=mesh_hierarchy)

    def plan_launch(self, module, kernel_nodes):
        for node in kernel_nodes:
            warps = node.attrs.get('parameters', {}).get('compute_num_warps', 1)
            if type(warps) is not int or warps not in (1, 2, 4):
                raise IRVerificationError('C550 selected compute geometry exceeds four waves.', stage=module.stage)
        return {'num_warps': 4, 'ordinary_launch_allowed': True}

    def plan_codegen_package(self, module, kernel_nodes, options):
        return sm90_codegen_package_plan(module, kernel_nodes, self.capability, options)

    def verify(self, module, *, target_name, target_backend, policy_version, target_options, implementation_model):
        verify_sm90_module(module, self.capability, target_name=target_name, policy_version=policy_version,
                          target_options=target_options, implementation_model=implementation_model)
        md = module.metadata
        if md.get('launch_contract') is not None:
            for key, value in (('target_backend', target_backend), ('target_machine', self.name),
                               ('target_machine_policy', self.policy_version)):
                if md.get(key) != value:
                    raise IRVerificationError(f'C550 checkpoint {key} differs from the active machine.', stage=module.stage)
            for definition in module.kernel_callable_map.values():
                dispatch = kernel_dispatch_of(definition)
                selected = dispatch.microkernel if dispatch else None
                if selected and (selected.transfer_pipeline or selected.shared_workspaces
                                 or dispatch.resolved_facts.get('internal_grid_barriers', 0)
                                  != _HOST_PHASES.get(selected.implementation, 0)):
                    raise IRVerificationError('C550 ordinary dispatch contains an unsupported in-kernel protocol.',
                                              stage=module.stage)
        if module.stage == 'bufferized_tir':
            from flagmega.ir.program_execution import verify_program_execution
            partition = md.get('kernel_program_partition')
            if ('kernel_program_execution' not in md or not partition
                    or any(set(p) != {'symbol', 'calls', 'num_warps', 'function'} or p['num_warps'] != 4
                           for p in partition)):
                raise IRVerificationError('C550 requires the ordered ordinary program ABI.', stage=module.stage)
            verify_program_execution(module)
            # A chip-local stream boundary cannot publish peer-device state.
            if any(e.get('scope') == 'device' for e in md['memory_synchronization']['events']):
                raise IRVerificationError('C550 ordinary scheduling cannot discharge a device-scope dependency.',
                                          stage=module.stage)
            launch = md['launch_contract']
            if launch.get('ordinary_launch_allowed') is not True or launch.get('num_warps') != 4:
                raise IRVerificationError('C550 ordinary launch contract changed.', stage=module.stage)


class MetaxC550Target(PyFttTarget):
    name = 'metax-c550'
    policy_version = 'pyftt-metax-c550-ordinary/v1'
    # No reviewed ordinary kernel for the optional combined statistics gather
    # + normalization. Keep their typed same-stream publication edge.
    fuse_partial_norm_apply = False

    verify_terminal_resume = True

    def __init__(self, capability=None, *, options=None, triton_implementation_model=None,
                 recipe=None, tile_preferences=None):
        self.validate_target_options(recipe)
        if recipe is not None and tile_preferences is not None:
            raise TypeError('C550 ordinary-fast owns its tile preferences.')
        self.recipe = recipe
        self._tile_preferences = tile_preferences
        self._supplied_model = triton_implementation_model
        machine = MetaxC550Machine(capability, tile_preferences=(
            MetaxC550TilePreferences(64, 64) if recipe is not None else tile_preferences))
        active = options or machine.default_ftt_options()
        if any(level != 'b' for p in active.placements for level in p.hierarchy_levels):
            raise ValueError('C550 ordinary port supports only a single device and block mesh.')
        super().__init__(machine, target_name=self.name, policy_version=self.policy_version,
                         options=active, triton_implementation_model=triton_implementation_model)

    @staticmethod
    def validate_target_options(options):
        if options is not None and type(options) is not MetaxC550Options:
            raise TypeError('metax-c550 target_options must be MetaxC550Options.')

    target_options_from_cli = staticmethod(parse_cli_options)

    def with_target_options(self, options):
        return type(self)(self.capability, options=self.options, recipe=options,
                          triton_implementation_model=self._supplied_model)

    def with_placement(self, placement):
        if not isinstance(placement, Placement):
            raise TypeError('placement must be a Placement.')
        return type(self)(self.capability, options=replace(self.options, placements=(placement,)),
                          triton_implementation_model=self._supplied_model, recipe=self.recipe,
                          tile_preferences=self._tile_preferences)

    def verify(self, module):
        md = module.metadata
        reject_retired_metadata(md)
        if self.recipe is not None:
            self.recipe.verify_strict(module)
        super().verify(module)
        if module.stage != 'bufferized_tir':
            return
        expected = set(FAST_FLAGS) if self.recipe is not None else set()
        if self.recipe is not None and self.recipe.requires_regions:
            expected.add(REGIONS_FLAG)
        saved = {key for key in (*FAST_FLAGS, REGIONS_FLAG) if key in md}
        if saved != expected or any(md[key] is not True for key in saved):
            raise StageError('Saved final C550 plan differs from the requested preset or launch mode; '
                             'resume from synchronized_tir or earlier to change the plan.', stage=module.stage)
        if self.recipe is not None:
            from flagmega.codegen.triton.tir_package import describe_tir_package

            if not any(len(p['calls']) > 1 for p in md['kernel_program_partition']):
                raise IRVerificationError('C550 ordinary-fast has no proved block-local grouping.', stage=module.stage)
            describe_tir_package(module, specialize_readonly_layout=True)

    def select_microkernels(self, module):
        module = super().select_microkernels(module)
        programs, functions = [], []
        for function in module.functions:
            steps = []
            for node in function_nodes(module, function):
                if node.op == 'control.for':
                    steps.append(loop_invocation(module, node))
                elif node.op == 'tir.call':
                    callee = node.attrs['callee']
                    if callee in module.function_map:
                        steps.append(CallInvocation(node.id, callee))
                    else:
                        symbol = f'flagmega_metax_program_{len(programs)}'
                        programs.append(dict(symbol=symbol, calls=(node.id,), num_warps=4, function=function.name))
                        steps.append(ProgramInvocation(symbol))
            functions.append(FunctionProgramExecution(function.name, tuple(steps)))
        execution = ProgramExecution(module.entry, tuple(functions))
        return replace(module, metadata={**module.metadata, 'kernel_program_partition': tuple(programs),
                                         'kernel_program_execution': execution.to_data()})

    def finalize_bufferized_module(self, module):
        reject_retired_metadata(module.metadata)
        if self.recipe is None:
            return module
        self.recipe.verify_strict(module)
        if any(key in module.metadata for key in (*FAST_FLAGS, REGIONS_FLAG)):
            raise StageError('C550 recipe metadata is allowed only on final IR.', stage=module.stage)
        from flagmega.passes.tir.metax_local_regions import group_block_local_regions

        grouped = group_block_local_regions(module, enabled=True)
        metadata = {**grouped.metadata, **dict.fromkeys(FAST_FLAGS, True),
                    'codegen_package_plan': self.plan_codegen_package(grouped, selected_kernel_nodes(grouped))}
        if self.recipe.requires_regions:
            metadata[REGIONS_FLAG] = True
        return replace(grouped, metadata=metadata)
