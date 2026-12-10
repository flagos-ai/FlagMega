# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility checks for existing native residency and phase packages."""

from collections.abc import Mapping
from dataclasses import replace

from flagmega.errors import ArtifactError, IRSchemaError, RuntimeContractError
from flagmega.runtime.program_arguments import BoundProgram


def initialize_phase_binding(self, binding):
    self._phase_binding = binding.get("schema") in ("r004.gdn.column-register/v4", "r004.gdn.column-register/v6")
    self._phase_static_roots = ()
    self._phase_stream = None
    self._phase_next_entry = 0
    self._phase_roots = ()
    self._phase_call_indices = ()
    self._phase_selector_identity = None
    if getattr(self, "_phase_binding", False):
        from flagmega.rules.ntt.r004_gdn_phase_bindings import verify_phase_runtime_binding
        try:
            verify_phase_runtime_binding(binding)
        except IRSchemaError as error:
            raise ArtifactError(str(error)) from error


class LegacyPhaseBinding:
    def bind_shared_phase_pool(self, pool):
        """Bind one caller-owned H004 arena before prepare, with serial completion.

        CUDA same-stream ordering completes the previous Y before another layer
        may overwrite any field; no per-call copy/allocation or host sync is added.
        """
        from flagmega.runtime.r004_phase_pool import SharedGdnPhasePool
        if (type(pool) is not SharedGdnPhasePool or not self._phase_binding
                or self.runtime_binding['phase_plan']['module'] != 'r004_T_full_p5_v5'
                or self._prepared):
            raise RuntimeContractError('Shared phase arena is an unprepared H004-only binding.')
        if 'phase_pool' not in self._pool_values or pool.tensor.device != self._pool_values['phase_pool'].device:
            raise RuntimeContractError('Load H004 on the shared arena device before binding it.')
        self._pool_values['phase_pool'] = pool.tensor
        self._shared_phase_pool = pool
        return self

    def _phase_launch_roots(self, dynamic):
        from flagmega.rules.ntt.r004_gdn_phase_bindings import verify_phase_external_arguments, DYNAMIC_ROOTS
        DYNAMIC_ROOTS=self.runtime_binding['root_dynamic_indices']
        if len(dynamic)!=len(DYNAMIC_ROOTS) or not self._phase_roots:
            raise RuntimeContractError('Phase launch requires the prepared eight-root dynamic projection.')
        roots=list(self._phase_roots)
        for index,value in zip(DYNAMIC_ROOTS,dynamic,strict=True):
            roots[index]=value
        verify_phase_external_arguments(self.runtime_binding,roots)
        if len(roots)==16:
            selector=roots[12]
            if (selector.data_ptr(),selector._version)!=self._phase_selector_identity:
                raise RuntimeContractError('GDN selector must retain its prepared immutable initialization epoch.')
        return tuple(roots)


def select_phase_variant(self, external_arguments, stream, scenario, token_position):
    shared_pool = getattr(self, '_shared_phase_pool', None)
    if shared_pool is not None:
        shared_pool.check_stream(stream)
    from flagmega.rules.ntt.r004_gdn_phase_bindings import phase_variant
    self._require_prepared()
    if len(external_arguments)!=len(self.runtime_binding['root_dynamic_indices']):
        raise RuntimeContractError('Phase launch requires dynamic roots [0,1,2,3,4,5,12,13].')
    variant=(phase_variant(scenario,token_position,external_arguments[7])
             if len(self.runtime_binding['signature'])==16 else 'T_COMPLETE')
    self._phase_launch_roots(external_arguments)
    identity=getattr(stream,'cuda_stream',stream)
    if identity is not None and self._phase_stream is not None and identity!=self._phase_stream:
        raise RuntimeContractError('Phase pool instance is bound to one caller stream.')
    if self._phase_call_indices:
        raise RuntimeContractError('Previous full P5 call has not finished enqueueing Y.')
    self._phase_call_indices=tuple(self.runtime_binding['phase_plan']['variants'][variant]['entry_indices'])
    self._phase_next_entry=self._phase_call_indices[0]


def verified_legacy_programs(self):
    if (self.ir_module.metadata.get("r004_native_model_request") is not None
            or self.codegen.get("kernel_program_schema") in (
                "flagmega.kernel-programs/v9-native-model", "flagmega.kernel-programs/v10-native-model-v6", "flagmega.kernel-programs/v11-native-model-r031")):
        from flagmega.runtime.r004_native_model import verified_model_programs
        return verified_model_programs(self.codegen, self.kernels, self.ir_module)
    if self.codegen.get("kernel_program_schema") == "flagmega.kernel-programs/v8-phase-serial":
        from flagmega.codegen.triton.kernel_programs import verified_phase_programs
        return verified_phase_programs(self.codegen, self.kernels, self.ir_module)


def project_phase_arguments(self, external_arguments, pool_arguments):
    from flagmega.rules.ntt.r004_gdn_phase_bindings import verify_phase_external_arguments, project_phase_roots
    arguments=project_phase_roots(self.runtime_binding,external_arguments,pool_arguments[0])
    verify_phase_external_arguments(self.runtime_binding, arguments, check_payload=True)
    return arguments


def four_row_calls(ir_module):
    from flagmega.codegen.triton.iq4_q8_four_rows_renderer import V2

    return {call["call"] for call in ir_module.metadata.get("codegen_package_plan", {}).get("calls", ())
            if call.get("variant") == V2}


def residency_contract(self, spec, target, grid, contract, v2_calls):
    from flagmega.codegen.triton.iq4_q8_four_rows_renderer import (
        V2_MIN_CTAS_PER_SM, V2_STATIC_SHARED_BYTES, v2_parameters,
    )
    from flagmega.rules.ntt.mtp4_gdn_cooperative import REQUEST_KEY, RESIDENT_GRID

    cooperative_gdn = spec.get("entry_symbol") == REQUEST_KEY
    if cooperative_gdn:
        if (target != "nvidia-sm120" or REQUEST_KEY not in self.ir_module.metadata
                or spec.get("requires_grid_wide_sync") is not True
                or spec.get("launch_recipe") != RESIDENT_GRID.to_data()
                or not contract.cooperative_launch_admission):
            raise ArtifactError("Invalid SM120 cooperative GDN launch admission.")
        from flagmega.targets.nvidia_sm120 import Sm120Capability
        contract = replace(contract, resident_blocks_per_sm=RESIDENT_GRID.ctas_per_sm,
                           shared_memory_capacity_bytes=Sm120Capability().max_shared_memory_bytes)
    declared_occupancy = spec.get("compile_options", {})
    if v2_calls.intersection(spec.get('calls', ())):
        params = v2_parameters('iq4_q8_projection')
        if (target != 'nvidia-sm120' or contract.requires_grid_wide_sync
                or tuple(grid) != (5120, 1, 1)
                or any(declared_occupancy.get(key) != params[key]
                       for key in ('num_warps', 'num_ctas', 'maxnreg', 'ptx_options'))):
            raise ArtifactError('Invalid four-row v2 residency contract.')
        from flagmega.targets.nvidia_sm120 import Sm120Capability
        # The cubin owns the inline PTX allocation, which is absent from
        # Triton's shared-memory metadata. Budget it before prepare.
        contract = replace(contract, resident_blocks_per_sm=V2_MIN_CTAS_PER_SM,
                           shared_memory_capacity_bytes=Sm120Capability().max_shared_memory_bytes)
        if V2_STATIC_SHARED_BYTES * V2_MIN_CTAS_PER_SM > contract.shared_memory_capacity_bytes:
            raise ArtifactError('Four-row v2 static shared memory exceeds SM capacity.')
    if declared_occupancy.get("ptx_options") == "--minnctapersm=6":
        recipe = spec.get("launch_recipe", {})
        native_four_rows = declared_occupancy.get('consumer_barrier_abi') == 'H003ConsumerPartial-f32-4x4x32/native-four-rows/v1'
        if native_four_rows:
            if (target != 'nvidia-sm120' or declared_occupancy.get('num_warps') != 4
                    or declared_occupancy.get('num_ctas') != 1
                    or declared_occupancy.get('maxnreg') != 80
                    or self.ir_module.metadata.get('tokens_per_call') != 4
                    or recipe.get('schema') != 'flagmega.independent-linear-tiles/v1'
                    or recipe.get('tile_size') != 2
                    or recipe.get('work_size') not in (5120, 6144, 10240, 248320)):
                raise ArtifactError('Invalid native four-row residency contract.')
            contract = replace(contract, resident_blocks_per_sm=6,
                               registers_per_thread_limit=80)
        elif (target != "nvidia-sm120"
            or declared_occupancy.get("consumer_barrier_abi") not in ("H003ConsumerPartial-f32-3x32/bar3-count128/v4-compact-padding", "H003ConsumerPartial-f32-3x32/bar3-count128/v5-producer64-padding2", "H003ConsumerPartial-f32-3x32/bar3-count128/v6-dual-independent", "H003ConsumerPartial-f32-3x32/bar5-count128/v7-named-transport160")
            or declared_occupancy.get("num_warps") != 4
            or declared_occupancy.get("num_ctas") != 1
            or recipe.get("schema") != "flagmega.r006-glu-transport-row/v1"
            or recipe.get("ctas_per_sm") != (recipe.get("max_ctas",0)+35)//36
            or recipe.get("max_ctas") not in (216,432,864,1728,3456,8640,17408)
            or recipe.get("capacity") not in (1, 2)):
            raise ArtifactError("Invalid compact six-CTA residency contract.")
        if not native_four_rows:
            contract = replace(contract, resident_blocks_per_sm=6,
                               registers_per_thread_limit=40,
                               shared_memory_capacity_bytes=101376)
    return contract, cooperative_gdn


def register_limit(spec, contract):
    # R27: v26-global-pf2 transport kernel is warp-specialized (total-num-warps=8,
    # num-warps=4). With the tle.static_shared single-CTA relaxation, it compiles
    # without register limiting and uses 255 registers.  Raise the contract limit
    # to match; the per-SM occupancy arithmetic uses the actual warp count (4).
    _co = spec.get('compile_options')
    if (isinstance(_co, Mapping) and
            _co.get('consumer_barrier_abi') == \
            'H003ConsumerPartial-f32-3x32/bar3-count128/v26-global-pf2'):
        contract = replace(contract, registers_per_thread_limit=256)
    return contract


def apply_program_compile_options(self, spec, target, options):
    if 'compile_options' in spec:
        declared = spec['compile_options']
        allowed = {'num_warps', 'num_ctas', 'num_stages', 'maxnreg',
                   'enable_fp_fusion', 'enable_static_shared', 'ptx_options'}
        if isinstance(declared, Mapping) and declared.get('cross_layer_registers') is True:
            allowed.add('cross_layer_registers')
        if isinstance(declared, Mapping) and 'consumer_barrier_abi' in declared:
            from flagmega.codegen.triton.iq4_q8_persistent_renderer import MULTIROW_ABI
            recipe = spec.get('launch_recipe', {})
            multirow_abi = (declared['consumer_barrier_abi'] == MULTIROW_ABI
                and recipe.get('identity') == 'r006_glu_persistent_v1'
                and type(recipe.get('token_rows')) is int and recipe['token_rows'] > 1)
            from flagmega.codegen.triton.iq4_q8_global_prefetch_renderer import ABI as global_prefetch_abi, PTX_OPTIONS
            static_global = (declared['consumer_barrier_abi'] == global_prefetch_abi
                and recipe.get('identity') == 'r038_glu_global_prefetch_v1'
                and type(recipe.get('token_rows')) is int and 2 <= recipe['token_rows'] <= 5)
            if static_global:
                from flagmega.ir.launch_recipe import StaticGlobalPrefetchLaunchRecipe
                StaticGlobalPrefetchLaunchRecipe.from_data(recipe)
                if declared.get('maxnreg') != 56 or declared.get('ptx_options') != PTX_OPTIONS:
                    raise ArtifactError('Static global-prefetch compile options mismatch.')
                options['ptx_options'] = PTX_OPTIONS
            consumer_prefetch = recipe.get('identity') in ('r049_glu_consumer_prefetch_v1', 'r050_projection_consumer_prefetch_v1')
            native_four_rows = (declared['consumer_barrier_abi'] == 'H003ConsumerPartial-f32-4x4x32/native-four-rows/v1'
                               and declared.get('ptx_options') == '--minnctapersm=6')
            if native_four_rows:
                options['ptx_options'] = '--minnctapersm=6'
            if consumer_prefetch:
                from flagmega.ir.launch_recipe import ConsumerPrefetchRowLaunchRecipe
                from flagmega.codegen.triton.iq4_q8_consumer_prefetch_renderer import PTX_OPTIONS as consumer_ptx_options
                if recipe['identity'] == 'r050_projection_consumer_prefetch_v1':
                    from flagmega.ir.launch_recipe import ProjectionConsumerPrefetchLaunchRecipe
                    from flagmega.codegen.triton.iq4_q8_projection_consumer_renderer import PTX_OPTIONS as consumer_ptx_options
                    consumer_recipe = ProjectionConsumerPrefetchLaunchRecipe.from_data(recipe)
                else:
                    consumer_recipe = ConsumerPrefetchRowLaunchRecipe.from_data(recipe)
                if (target != 'nvidia-sm120' or declared.get('consumer_barrier_abi') != ''
                        or declared.get('maxnreg') != consumer_recipe.register_budget
                        or declared.get('num_stages') != 1
                        or declared.get('num_warps') != consumer_recipe.cta_warps
                        or declared.get('ptx_options') != consumer_ptx_options
                        or tuple(spec.get('grid', ())) != (consumer_recipe.max_ctas, 1, 1)
                        or self.ir_module.metadata.get('tokens_per_call') != consumer_recipe.token_rows):
                    raise ArtifactError('R049 consumer prefetch compile/launch recipe mismatch.')
                options['ptx_options'] = consumer_ptx_options
            static_staging = recipe.get('identity') == 'r046_glu_staging_v1'
            occupancy_staging = recipe.get('identity') in ('r047_glu_occupancy_v1', 'r048_glu_larger_tiles_v1')
            dynamic_occupancy = False
            if occupancy_staging:
                from flagmega.ir.launch_recipe import OccupancyStagingRowLaunchRecipe
                from flagmega.codegen.triton.iq4_q8_occupancy_renderer import barrier_abi, PTX_OPTIONS as occupancy_ptx_options
                if recipe.get('identity') == 'r048_glu_larger_tiles_v1':
                    from flagmega.ir.launch_recipe import LargerTileStagingRowLaunchRecipe
                    occupancy_recipe = LargerTileStagingRowLaunchRecipe.from_data(recipe)
                    expected_barrier_abi = ''
                    compile_warps = occupancy_recipe.cta_warps
                else:
                    occupancy_recipe = OccupancyStagingRowLaunchRecipe.from_data(recipe)
                    dynamic_occupancy = occupancy_recipe.explicit_split
                    expected_barrier_abi = barrier_abi(occupancy_recipe.cta_warps, explicit_split=dynamic_occupancy)
                    compile_warps = occupancy_recipe.compile_warps
                if (target != 'nvidia-sm120' or declared['consumer_barrier_abi'] != expected_barrier_abi
                        or declared.get('maxnreg') != occupancy_recipe.register_budget
                        or declared.get('num_stages') != occupancy_recipe.capacity
                        or declared.get('num_warps') != compile_warps
                        or declared.get('ptx_options') != occupancy_ptx_options
                        or tuple(spec.get('grid', ())) != (occupancy_recipe.max_ctas, 1, 1)
                        or self.ir_module.metadata.get('tokens_per_call') != occupancy_recipe.token_rows):
                    raise ArtifactError('R047 occupancy compile/launch recipe mismatch.')
                options['ptx_options'] = occupancy_ptx_options
            if static_staging:
                from flagmega.ir.launch_recipe import StagingRowLaunchRecipe
                from flagmega.codegen.triton.iq4_q8_staging_renderer import ABI as staging_abi, PTX_OPTIONS as staging_ptx_options
                staging_recipe = StagingRowLaunchRecipe.from_data(recipe)
                if (target != 'nvidia-sm120' or declared['consumer_barrier_abi'] != staging_abi
                        or declared.get('maxnreg') != staging_recipe.register_budget
                        or declared.get('num_stages') != staging_recipe.capacity
                        or declared.get('ptx_options') != staging_ptx_options
                        or tuple(spec.get('grid', ())) != (staging_recipe.max_ctas, 1, 1)
                        or self.ir_module.metadata.get('tokens_per_call') != 2):
                    raise ArtifactError('R046 staging compile/launch recipe mismatch.')
                options['ptx_options'] = staging_ptx_options
            if ((declared['consumer_barrier_abi'] not in ('H003ConsumerPartial-f32-3x32/bar5-count128/v2', 'H003ConsumerPartial-f32-3x32/bar3-count128/v9-continuous-stream', 'H003ConsumerPartial-f32-3x32/bar3-count128/v26-global-pf2', 'H003ConsumerPartial-f32-3x32/bar3-count128/v10-bounded-prefetch', 'H003ConsumerPartial-f32-3x32/bar3-count128/v11-bounded-continuous', 'H003ConsumerPartial-f32-3x32/bar3-count128/v26-global-pf2', 'H003ConsumerPartial-f32-3x32/bar3-count128/v13-q8-work-queue', 'H003ConsumerPartial-f32-3x32/bar3-count128/v8-padding-prefetch', 'H003ConsumerPartial-f32-3x32/bar3-count128/v4-compact-padding', 'H003ConsumerPartial-f32-3x32/bar3-count128/v5-producer64-padding2', 'H003ConsumerPartial-f32-3x32/bar3-count128/v6-dual-independent', 'H003ConsumerPartial-f32-3x32/bar5-count128/v7-named-transport160', 'H003ConsumerPartial-f32-3x32/bar5-count128/v3-persistent-recycle') and not multirow_abi and not static_global and not static_staging and not occupancy_staging and not consumer_prefetch and not native_four_rows)
                or declared.get('enable_static_shared') is not (not dynamic_occupancy)
                or (declared.get('num_warps') != 4 and not occupancy_staging and not consumer_prefetch) or declared.get('num_ctas') != 1):
                raise ArtifactError('Invalid consumer barrier ABI declaration.')
            allowed.add('consumer_barrier_abi')
        if not isinstance(declared, Mapping) or set(declared) != allowed:
            raise ArtifactError('Invalid checked program compile options.')
        for key, value in declared.items():
            if key in options and (type(options[key]) is not type(value) or options[key] != value):
                if not (key == 'ptx_options' and declared.get('consumer_barrier_abi') == 'H003ConsumerPartial-f32-3x32/bar3-count128/v26-global-pf2'):
                    raise ArtifactError(f'Program compile option conflicts with normal prepare: {key}.')
            options[key] = value


def verify_prepared_residency(spec, instance, cooperative_gdn):
    declared_occupancy = spec.get("compile_options", {})
    if cooperative_gdn and not getattr(instance.compiled_kernel.metadata, "launch_cooperative_grid", False):
        raise ArtifactError("SM120 cooperative GDN requires the CUDA cooperative launcher.")
    if spec.get('launch_recipe', {}).get('identity') in ('r050_projection_consumer_prefetch_v1', 'r049_glu_consumer_prefetch_v1', 'r047_glu_occupancy_v1', 'r048_glu_larger_tiles_v1'):
        metadata = instance.compiled_kernel.metadata
        if metadata.ptxas_spill_store_bytes or metadata.ptxas_spill_load_bytes:
            raise ArtifactError('R047 occupancy requires zero ptxas spill bytes.')
        from flagmega.runtime.nvidia_function_config import configure_joint_shared_carveout
        instance.compiled_kernel._init_handles()
        if spec.get('launch_recipe', {}).get('identity') != 'r050_projection_consumer_prefetch_v1':
            configure_joint_shared_carveout((instance,), 102400, 102400)
    if declared_occupancy.get("consumer_barrier_abi") == "H003ConsumerPartial-f32-3x32/bar3-count128/v26-global-pf2":
        from flagmega.runtime.nvidia_function_config import configure_joint_shared_carveout
        instance.compiled_kernel._init_handles()
        configure_joint_shared_carveout((instance,),32768,102400)


def bind_phase_program(self, instance, bindings, spec, index):
    if bindings is None:
        raise ArtifactError('Phase entry requires explicit native argument bindings.')
    return _PhaseBoundProgram(instance, bindings, spec['dynamic_argument_indices'],
                    self.codegen['dynamic_argument_indices'], owner=self, index=index)


def remember_phase_roots(self, arguments):
    self._phase_roots = arguments
    if len(arguments)==16:
        selector=arguments[12]
        self._phase_selector_identity=(selector.data_ptr(),selector._version)


def enqueue_phase(self, external_arguments, stream, torch_factory):
    self._phase_launch_roots(external_arguments)
    if stream is None:
        stream = torch_factory().cuda.current_stream(self._device).cuda_stream
    stream_identity = getattr(stream, 'cuda_stream', stream)
    if self._phase_stream is not None and stream_identity != self._phase_stream:
        raise RuntimeContractError('Phase pool instance is bound to one caller stream.')
    self._phase_stream = stream_identity
    for index in tuple(self._phase_call_indices):
        self._prepared[index].launch(*external_arguments,stream=stream_identity)


class _PhaseBoundProgram(BoundProgram):
    """Normal BoundProgram with the phase ABI/DAG guard at its launch boundary."""

    def __init__(self, *args, owner, index):
        super().__init__(*args)
        self._phase_owner=owner
        self._phase_index=index

    def launch(self, *arguments, stream=None):
        from flagmega.runtime.module import _torch

        owner=self._phase_owner
        owner._require_prepared()
        roots=owner._phase_launch_roots(arguments)
        if not owner._phase_call_indices or self._phase_index!=owner._phase_next_entry:
            raise RuntimeContractError('Phase BoundProgram launch violates the serial dependency DAG.')
        if stream is None:
            stream=_torch().cuda.current_stream(owner._device).cuda_stream
        identity=getattr(stream,'cuda_stream',stream)
        if owner._phase_stream is not None and identity!=owner._phase_stream:
            raise RuntimeContractError('Phase pool instance is bound to one caller stream.')
        owner._phase_stream=identity
        if str(owner._device).startswith('cuda'):
            torch=_torch()
            caller_stream=torch.cuda.ExternalStream(identity,device=owner._device)
            for value in roots:
                if isinstance(value,torch.Tensor):
                    value.record_stream(caller_stream)
        super().launch(*arguments,stream=identity)
        remaining=owner._phase_call_indices[1:]
        owner._phase_call_indices=remaining
        owner._phase_next_entry=remaining[0] if remaining else None



def needs_trace_workspace(codegen):
    return codegen.get("no_shared_trace") is True and any(
        spec.get("compile_options", {}).get("consumer_barrier_abi")
        == "H003ConsumerPartial-f32-3x32/bar3-count128/v26-global-pf2"
        for spec in codegen.get("kernels", ())
    )
