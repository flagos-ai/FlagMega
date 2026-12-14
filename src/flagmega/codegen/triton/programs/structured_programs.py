# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Lower typed structured control to shared code and physical invocations.

The invocation trace is a backend lowering of constant bounded control, not an
IR rewrite. Address recipes come from the verified physical function ABI; source
expressions are used only by ordinary device codegen, never parsed by runtime.
"""
import json
import re
from itertools import takewhile
from math import prod

from flagmega.codegen.triton.abi.function_pool_abi import CALL_RECORD, OFFSET_TABLE, ROW_INDEX, pool_parameter
from flagmega.codegen.triton.programs.function_programs import _constant
from flagmega.codegen.triton.programs.kernel_programs import _describe_program_partition, _entry_item_id
from flagmega.codegen.triton.programs.loop_carry import loop_copy
from flagmega.codegen.triton.renderers.norm.norm_q8_sm120_metadata import native_norm_entry
from flagmega.codegen.triton.package_plan import plain_package_value
from flagmega.codegen.triton.layout.physical_access import emit_triton_scalar_type
from flagmega.codegen.triton.abi.runtime_binding import (
    DEVICE_CONTEXT_ARGUMENTS, DEVICE_CONTEXT_HANDLES, DEVICE_CONTEXT_MODE, describe_function_runtime_binding,
)
from flagmega.errors import CodegenError
from flagmega.ir import For, synchronization_scope_name
from flagmega.ir.program_execution import CallInvocation, LoopInvocation, ProgramInvocation, verify_program_execution
from flagmega.ir.tir.visitor import iter_tir_children

KERNEL_PROGRAM_STRUCTURED_SCHEMA = 'flagmega.kernel-programs/v6-structured'


def _walk(statement):
    yield statement
    for child in iter_tir_children(statement):
        yield from _walk(child)


def _pointer(base, dtype, offset=0, stride=0):
    if base['kind'] not in {'argument', 'pointer'}:
        raise CodegenError('Structured pointer bindings require a physical root allocation.')
    previous = base.get('scope_stride_bytes', 0)
    if previous and stride and previous != stride:
        raise CodegenError('Structured frames have incompatible physical scope strides.')
    return dict(kind='pointer', source=base['source'], dtype=dtype,
                byte_offset=base.get('byte_offset', 0)+offset, scope_stride_bytes=previous or stride)


def _compose(binding, environment):
    if binding['kind'] == 'immediate':
        return dict(binding)
    base = environment[binding['source']]
    if binding['kind'] == 'argument':
        return dict(base)
    if binding['kind'] == 'pointer':
        return _pointer(base, binding['dtype'], binding['byte_offset'], binding['scope_stride_bytes'])
    if binding['kind'] == 'scalar_argument':
        if base['kind'] == 'immediate':
            return {**base, 'value': base['value']+binding['add'] if binding['add'] else base['value']}
        return dict(kind='scalar_argument', source=base['source'], dtype=binding['dtype'],
                    add=base.get('add', 0)+binding['add'])
    raise CodegenError('Unknown typed structured argument binding.')


class _StructuredPrograms:
    def __init__(self, module, descriptor):
        self.module, self.descriptor = module, descriptor
        self.plan = verify_program_execution(module)
        self.functions = {f.function: f for f in self.plan.functions}
        self.bindings = {name: describe_function_runtime_binding(module, function_name=name)
                         for name in self.functions}
        self.definitions = {d['function']: d for d in descriptor['device_functions']}
        self.programs, self.launches = [], []
        self.templates, self.variants, self.utilities = {}, {}, {}
        self.norm_entries = {}
        self.native_entries = {}
        self.rematerialized = {}
        self.symbols = {p['symbol'] for p in module.metadata['kernel_program_partition']}
        self.controls, self.program_controls, self.trailing_controls = {}, {}, {}
        self.loops = {name: {v.call_id: v for v in _walk(module.execution_function_map[name].body)
                             if isinstance(v, For)} for name in self.functions}
        self.dynamic = set(descriptor['dynamic_argument_indices'])
        self.root_environment = {name: dict(kind='argument', source=i)
                                 for i, name in enumerate(descriptor['signature_arguments'])}

    def fresh_symbol(self, prefix):
        index = 0
        while f'{prefix}{index}' in self.symbols:
            index += 1
        symbol = f'{prefix}{index}'
        self.symbols.add(symbol)
        return symbol

    def function_descriptor(self, name):
        if name == self.module.entry:
            return self.descriptor
        definition = self.definitions[name]
        names = []
        for value in definition['signature_arguments']:
            context = DEVICE_CONTEXT_ARGUMENTS if self.descriptor['device_context_abi'] == 'runtime-handles/v2' else DEVICE_CONTEXT_HANDLES
            names.extend(context if value == 'device_dptr' else (value,))
        scalars = {v['name']: v['scalar_dtype'] for v in self.bindings[name]['arguments']
                   if v.get('runtime_value_kind') == 'scalar' and v['name'] in names}
        scalars.update({key: 'int64' for key in (CALL_RECORD, ROW_INDEX, *DEVICE_CONTEXT_HANDLES) if key in names})
        typed = [f'{value}: {emit_triton_scalar_type(scalars[value])}' if value in scalars else
                 f'{value}: tl.constexpr' if value == DEVICE_CONTEXT_MODE else value for value in names]
        schedule = definition['schedule']
        return {**self.descriptor, 'signature_arguments': names, 'typed_signature_arguments': typed,
                'signature': ',\n    '.join(typed), 'scalar_arguments': list(scalars),
                'runtime_binding': self.bindings[name], 'entry_events': schedule['consumer_events'],
                'pipeline_schedule': schedule if schedule['stages'] else None}

    def prepare_definitions(self, requests):
        for name in self.functions:
            local = [plain_package_value(p) for p in requests if p['function'] == name]
            descriptor = self.function_descriptor(name)
            owned = {value for p in local for value in p['calls']}
            from flagmega.codegen.triton.candidates.recurrent.gdn_sm120 import VARIANTS
            split_calls = {call["call"] for call in descriptor["render_calls"]
                           if call["variant"] in (*VARIANTS, "sm120_two_pass")
                           or call["family"] in {"gqa_decode_attn", "gdn_fused_q8"}
                           or native_norm_entry(call)}
            independent_entries = {
                p['calls'][0]: p['symbol'] for p in local
                if p.get('execution_mesh', {}).get('kind') == 'dynamic'
                or (len(p['calls']) == 1 and p['calls'][0] in split_calls)
                or (len(p['calls']) == 1 and p.get('tasks_per_owner', 1) > 1 and p['program_kind'] == 'ordinary')
            }
            projected_events, pending = [], []
            for event in descriptor['entry_events']:
                if event['kind'] in {'barrier', 'drain', 'handoff', 'pipe_close'}:
                    pending.append(event)
                    continue
                identity = _entry_item_id(event, name)
                if identity in owned:
                    # A first-call rendezvous is an incoming boundary, rather
                    # than part of the independent dynamic task algorithm.
                    # Preserve true peer completion as its own device entry.
                    if identity in independent_entries and all(e['kind'] == 'barrier' for e in pending):
                        self.program_controls[name, independent_entries[identity]] = tuple(pending)
                        pending = []
                    projected_events.extend((*pending, event))
                else:
                    self.controls[name, identity] = tuple(pending)
                pending = []
            self.trailing_controls[name] = tuple(pending)
            if not local:
                continue
            if pending and not (local[-1]['symbol'] in independent_entries.values()
                                and all(e['kind'] == 'barrier' for e in pending)):
                projected_events.extend(pending)
                self.trailing_controls[name] = ()
            native = self.definitions.get(name, {}).get('native_program_schedules')
            projections = []
            if native is not None:
                for request in local:
                    schedule = native[request['symbol']]
                    events = schedule['consumer_events']
                    if request['symbol'] in independent_entries.values():
                        incoming = tuple(takewhile(lambda event: event['kind'] == 'barrier', events))
                        self.program_controls[name, request['symbol']] = incoming
                        events = events[len(incoming):]
                        schedule = {**schedule, 'consumer_events': events}
                    projections.append(
                        _describe_program_partition(
                            self.module, [request], {
                                **descriptor, 'entry_events': events, 'pipeline_schedule':
                                schedule if schedule['stages'] else None
                            }, function_name=name, complete_scope=True))
            else:
                projections.append(_describe_program_partition(self.module, local,
                    {**descriptor, 'entry_events': projected_events}, function_name=name,
                    complete_scope=not any(n == name for n, _ in self.controls)))
            for projected in projections:
                for program, launch in zip(projected['programs'], projected['kernels'], strict=True):
                    if (descriptor["platform"], descriptor["target_architecture"]) == ("metax", "c550"):
                        base = {**program, **{key: descriptor[key] for key in (
                            'signature_arguments', 'typed_signature_arguments', 'signature', 'scalar_arguments')}}
                        if (descriptor['platform'], descriptor['target_architecture']) == ('metax', 'c550'):
                            from flagmega.codegen.triton.programs.kernel_phases import physical_kernel_phases
                            phases = physical_kernel_phases(base, launch, platform='metax')
                        else:
                            phases = ((base, launch),)
                        if (descriptor['platform'], descriptor['target_architecture']) == ('metax', 'c550') and (
                                self.module.metadata.get('metax_sparse_owner_grid') is True and len(phases) == 1):
                            from flagmega.codegen.triton.programs.metax_sparse_owner import project_combine
                            sparse = project_combine(self.module, name, *phases[0])
                            if sparse is not None:
                                phases = (sparse,)
                        if (descriptor['platform'], descriptor['target_architecture']) == ('metax', 'c550') and len(phases) == 1:
                            from flagmega.codegen.triton.programs.metax_dense_tasks import project_wide_dense
                            phases = (project_wide_dense(self.module, *phases[0]),)
                            from flagmega.codegen.triton.programs.metax_register_edge import project_register_edge
                            phases = (project_register_edge(self.module, name, *phases[0]),)
                        self.templates[program['symbol']] = phases
                        self.symbols.update(p['symbol'] for p, _ in phases)
                    else:
                        parent = program.get('phased_parent', program['symbol'])
                        if program['symbol'] != parent:
                            if program['symbol'] in self.symbols:
                                raise CodegenError('Phased whole-head GDN entry symbol collides with another program.')
                            self.symbols.add(program['symbol'])
                        self.templates.setdefault(parent, []).append(({
                            **program, **{key: descriptor[key] for key in (
                                'signature_arguments', 'typed_signature_arguments', 'signature', 'scalar_arguments')}}, launch))

    def edge_value(self, edge, environment, induction):
        kind, abi = edge['actual_runtime_value_kind'], edge['actual_abi']
        if edge['actual'] in induction:
            return dict(kind='immediate', dtype=edge['formal_abi']['scalar_dtype'], value=induction[edge['actual']])
        if kind == 'immediate':
            return dict(kind='immediate', dtype=edge['formal_abi']['scalar_dtype'],
                        value=_constant(self.module, edge['actual']))
        base = environment[edge['actual_runtime_argument']]
        if kind == 'scalar':
            return _compose(dict(kind='scalar_argument', source=edge['actual_runtime_argument'],
                                 dtype=edge['formal_abi']['scalar_dtype'], add=0), environment)
        if 'view_byte_offset' in abi:
            raise CodegenError('Structured entries require a typed root-addressable view offset.')
        return _pointer(base, abi['scalar_dtype'], int(abi.get('pool_byte_offset', 0)),
                        int(abi.get('pool_scope_stride_bytes', 0)))

    def call_environment(self, caller, call, environment, induction):
        parent, callee = self.bindings[caller], self.bindings[call.callee]
        physical = next(e for e in parent['call_abi']['events']
                        if e['kind'] == 'function_call' and e['call'] == call.call)
        edges = {e['formal']: e for e in (*physical['arguments'], *physical['results'])}
        actuals = {argument['name']: self.edge_value(edges[argument['buffer']], environment, induction)
                   for argument in callee['arguments']}
        pools = {p['storage']: p for p in parent['pools']}
        frames = {f['memory_space']: f for f in physical['memory_pools']}
        for pool in callee['pools']:
            frame = frames.get(pool['storage'])
            parent_pool = pools[pool['storage']]
            stride = int(parent_pool.get('scope_nbytes', 0)) if int(parent_pool.get('scope_count', 1)) > 1 else 0
            actuals[pool['name']] = _pointer(environment[parent_pool['name']], 'uint8',
                                            int(frame['offset']) if frame else 0, stride)
        definition = self.definitions[call.callee]
        abi = definition['function_pool_abi']
        if abi is not None:
            for pool in abi['pools']:
                actuals[pool_parameter(pool['storage'])] = dict(environment[pools[pool['storage']]['name']])
            if abi['record_width']:
                row = next(r for r in abi['calls'] if r['caller'] == caller and r['call'] == call.call)
                actuals[CALL_RECORD] = dict(kind='immediate', dtype='int64', value=row['record_offset'])
        if ROW_INDEX in definition['signature_arguments']:
            if ROW_INDEX in environment:
                actuals[ROW_INDEX] = dict(environment[ROW_INDEX])
            elif induction:
                actuals[ROW_INDEX] = dict(kind='immediate', dtype='int64', value=next(iter(induction.values())))
            else:
                raise CodegenError('A structured parameter-bank call requires its typed loop induction value.')
        for name in (OFFSET_TABLE, *DEVICE_CONTEXT_ARGUMENTS):
            if name in environment:
                actuals[name] = dict(environment[name])
        # Descriptors remain actual typed resource projections, rather than
        # parsed function_call.argument_expressions.
        def events(values):
            for event in values:
                yield event
                if event['kind'] == 'loop':
                    yield from events(event['events'])
        source_events = self.function_descriptor(caller)['entry_events']
        event = next(e for e in events(source_events) if e['kind'] == 'function_call' and e['call'] == call.call)
        actuals.update({key: _compose(value, environment)
                        for key, value in event['descriptor_argument_bindings'].items()})
        return actuals

    def invoke(self, name, program, launch, environment, *, kind='program', transfer=None, path=()):
        if launch.get('kernel_phase') == 'advance':
            condition = program['render_calls'][0].get('advance_sequence')
            binding = environment.get(condition) if isinstance(condition, str) else None
            if binding is not None and binding.get('kind') == 'immediate' and binding.get('value') is False:
                return
        bindings = [dict(environment[value]) for value in program['signature_arguments']]
        scoped = tuple((value, b['scope_stride_bytes'], b['dtype'])
                       for value, b in zip(program['signature_arguments'], bindings, strict=True)
                       if program.get('tasks_per_owner', 1) == 1 and name != self.module.entry
                       and b['kind'] == 'pointer' and b['scope_stride_bytes'])
        if scoped and 'metax_compact_ordinary_region' in program:
            raise CodegenError('Compact ordinary regions cannot address CTA-scoped caller arguments.')
        if scoped and 'metax_sparse_owner_projection' in program:
            from flagmega.codegen.triton.programs.metax_sparse_owner import KEY
            program = {k: v for k, v in program.items() if k != KEY}
            y, x = launch[KEY]['logical_shape']
            launch = {**launch, 'grid': [x*y, 1, 1]}
            del launch[KEY]
        key = (program['symbol'], scoped)
        symbol = self.variants.get(key)
        if symbol is None:
            index = sum(k[0] == program['symbol'] for k in self.variants)
            symbol = program['symbol'] if not index else self.fresh_symbol(f"{program['symbol']}_abi")
            self.variants[key] = symbol
            self.programs.append({**program, 'symbol': symbol, 'owning_function': name,
                'scoped_entry_arguments': [dict(name=v, stride=s, dtype=emit_triton_scalar_type(d), scalar_dtype=d) for v, s, d in scoped]})
        dynamic = [i for i, binding in enumerate(bindings)
                   if binding['kind'] != 'immediate' and binding['source'] in self.dynamic]
        prefix = (f"flagmega_{self.module.entry}_invocation_" if self.module.metadata.get("sm120_ordinary_decode")
                  else "flagmega_invocation_")
        self.launches.append({**launch, 'symbol': self.fresh_symbol(prefix),
            'entry_symbol': symbol, 'argument_bindings': bindings, 'dynamic_argument_indices': dynamic,
            'invocation_kind': kind, 'call_path': list(path),
            **({'transfer': list(transfer)} if transfer else {})})

    def copy(self, name, carry, source_field, result_field, environment, path):
        from flagmega.codegen.triton.tir_package import _mesh_context
        buffers = self.bindings[name]['call_abi']['loop_buffers']
        source, result = (buffers[getattr(carry, field)] for field in (source_field, result_field))
        actuals = {}
        formal = []
        for parameter, value in zip(('_fm_loop_src', '_fm_loop_dst'), (source, result), strict=True):
            edge = {'actual': value['actual'], 'actual_abi': value['abi'], 'formal_abi': value['abi'],
                    'actual_runtime_argument': value['runtime_argument'],
                    'actual_runtime_value_kind': value['runtime_value_kind']}
            actuals[parameter] = self.edge_value(edge, environment, {})
            abi = dict(value['abi'])
            for key in ('view_byte_offset', 'pool_scope_stride_bytes', 'pool_scope_index'):
                if key == 'view_byte_offset' and key in abi:
                    raise CodegenError('Structured loop copies require a physical root-addressable view.')
                abi.pop(key, None)
            abi.update(pool_byte_offset=0, pool_scope_count=1)
            formal.append({**value, 'abi': abi, 'runtime_argument': parameter,
                           'runtime_value_kind': 'scalar' if value['runtime_value_kind'] == 'immediate' else value['runtime_value_kind']})
        event = loop_copy(*formal)
        distributed = result['abi'].get('distributed_type')
        placement = distributed['placement'] if distributed else {'hierarchy': [1], 'name': 'x', 'hierarchy_levels': 'b'}
        mesh = {**_mesh_context(placement), 'distributed_entry': True, 'use_tle': True, 'dynamic_execution': False}
        key = json.dumps([event, mesh], sort_keys=True)
        if key not in self.utilities:
            symbol = self.fresh_symbol('flagmega_loop_transfer_')
            names = ['_fm_loop_src', '_fm_loop_dst']
            dtype = result['abi']['scalar_dtype']
            scalars = ['_fm_loop_src'] if formal[0]['runtime_value_kind'] in {'scalar', 'immediate'} else []
            typed = [f'{v}: {emit_triton_scalar_type(dtype)}' if v in scalars else v for v in names]
            for v in DEVICE_CONTEXT_ARGUMENTS:
                if v in self.root_environment and mesh.get('mesh_requires_device_dptr'):
                    names.append(v)
                    typed.append(f'{v}: tl.constexpr' if v == DEVICE_CONTEXT_MODE else f'{v}: tl.int64')
                    if v != DEVICE_CONTEXT_MODE:
                        scalars.append(v)
            program = dict(symbol=symbol, num_warps=4, entry_events=[event], render_calls=[], device_functions=[],
                           pipeline_schedule=None, mesh_context=mesh, signature_arguments=names,
                           typed_signature_arguments=typed, signature=',\n    '.join(typed), scalar_arguments=scalars,
                           device_context_abi=self.descriptor['device_context_abi']
                           if mesh.get('mesh_requires_device_dptr') else None)
            grid = [prod(v for v, level in zip(placement['hierarchy'], placement['hierarchy_levels'], strict=True)
                         if level == 'b'), 1, 1]
            launch = dict(symbol=symbol, num_warps=4, grid=grid, requires_grid_wide_sync=False, calls=[])
            self.utilities[key] = (program, launch)
        program, launch = self.utilities[key]
        actuals.update({v: environment[v] for v in program['signature_arguments'] if v in environment})
        self.invoke(None, program, launch, actuals, kind='loop_copy', transfer=(source_field, result_field), path=path)

    def device_completion(self, environment, path, event):
        """A true peer rendezvous cannot be replaced by one chip's stream."""
        from flagmega.codegen.triton.tir_package import _mesh_context
        key = json.dumps(['device_completion', event], sort_keys=True)
        if key not in self.utilities:
            names = [v for v in DEVICE_CONTEXT_ARGUMENTS if v in self.root_environment]
            typed = [f'{v}: tl.constexpr' if v == DEVICE_CONTEXT_MODE else f'{v}: tl.int64' for v in names]
            placement = self.module.metadata['launch_contract']['grid_mesh']
            mesh = {**_mesh_context(placement), 'distributed_entry': True, 'use_tle': True,
                    'dynamic_execution': False}
            program = dict(symbol=self.fresh_symbol('flagmega_structured_device_completion_'), num_warps=4,
                           entry_events=[dict(event)], render_calls=[], device_functions=[],
                           pipeline_schedule=None, mesh_context=mesh, signature_arguments=names,
                           typed_signature_arguments=typed, signature=',\n    '.join(typed),
                           scalar_arguments=[v for v in names if v != DEVICE_CONTEXT_MODE])
            grid = [prod(v for v, level in zip(placement['hierarchy'], placement['hierarchy_levels'], strict=True)
                         if level == 'b'), 1, 1]
            launch = dict(symbol=program['symbol'], num_warps=4, grid=grid,
                          requires_grid_wide_sync=True, calls=[])
            self.utilities[key] = program, launch
        program, launch = self.utilities[key]
        self.invoke(self.module.entry, program, launch, environment, kind='device_completion', path=path)

    def control(self, events, environment, path):
        for event in events:
            if event['kind'] != 'barrier':
                raise CodegenError('Structured kernel boundaries require a complete pipe/handoff lifetime ABI.')
            if event['scope'] == 'device':
                self.device_completion(environment, path, event)
            elif event['scope'] not in {'block', 'grid'}:
                raise CodegenError('Unsupported structured boundary synchronization scope.')
            # Every preceding launch completes on the same caller stream.
            # This orders chip/global writes without an in-kernel grid wait.

    def invoke_program(self, name, program, launch, environment, path):
        from flagmega.codegen.triton.candidates.recurrent.gdn_sm120 import CONVOLUTION, RECURRENT, VARIANTS
        calls = [call for call in program["render_calls"] if call["variant"] in (*VARIANTS, "sm120_two_pass")
                 or call["family"] in {"gqa_decode_attn", "gdn_fused_q8"}
                 or native_norm_entry(call)]
        if not calls:
            self.invoke(name, program, launch, environment, path=path)
            return

        # The coarse call retains its physical buffers and invocation lifetime.
        # Its phase entries run serially on the same stream.
        from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
        if (len(calls) != 1 or len(program["render_calls"]) != 1 or program["pipeline_schedule"] is not None
                or len(program["entry_events"]) != 1 or program["device_functions"]
                or launch["requires_grid_wide_sync"] or launch["grid"] != [1, 1, 1]
                or self.descriptor["target_architecture"] != "sm120"):
            raise CodegenError("SM120 native phases require one isolated, complete data owner.")
        call, = calls
        norm_entry = native_norm_entry(call)
        if norm_entry:
            if program["symbol"] not in self.norm_entries:
                # The representative linear layer owns the canonical S2 trace entry.
                canonical_linear_rms = name == "decode_linear_0" and call["family"] == "add_rms_norm_q8"
                if name != self.module.entry and not canonical_linear_rms:
                    norm_entry += "_" + re.sub(r"\W", "_", name)
                # Multiple same-family calls in one function each own an ABI.
                if norm_entry in self.symbols:
                    norm_entry = self.fresh_symbol(norm_entry + "_")
                else:
                    self.symbols.add(norm_entry)
                self.norm_entries[program["symbol"]] = norm_entry
            norm_entry = self.norm_entries[program["symbol"]]
            params = call["parameters"]
            warps, width, rows = params["num_warps"], params["hidden_size"], call["rows"]
            if call["family"] == "norm_apply_q8":
                grid = (width // (warps * 32 * call["groups_per_warp"]), 1 if call["col_share"] else rows, 1)
            elif call["family"] == "dual_rms_norm_q8":
                grid = (rows, 2, 1)
            elif call["family"] == "norm_apply":
                tile = params["tile"]
                grid = ((width + tile - 1) // tile, rows, 1)
            else:
                grid = (rows, 1, 1)
            compile_options = dict(num_warps=warps, num_ctas=1, num_stages=call["num_stages"],
                                   maxnreg=None, enable_fp_fusion=False, enable_static_shared=False,
                                   ptx_options="--minnctapersm=1")
            self.invoke(name, {**program, "symbol": norm_entry},
                        {**launch, "grid": list(grid), "compile_options": compile_options}, environment, path=path)
            return
        tile = call.get("value_tile")
        warps = launch["num_warps"]
        default_cap = (
            None if call["family"] == "gqa_decode_attn" or call["variant"] == "sm120_two_pass"
            else 80 if call["variant"] == RECURRENT and (tile, warps) == (16, 2)
            else call["parameters"]["maxnreg"]
        )
        maxnreg = launch.get("maxnreg", default_cap)
        if call["family"] == "gqa_decode_attn":
            rows = call.get("rows", 1)
            if rows == 1:
                phases = [("gqa_decode_attn_fused", (call["num_q_heads"], 1, 1), warps, None)]
            else:
                parameters = call["parameters"]
                heads, row_tile = parameters["heads_per_cta"], parameters["rows_per_cta"]
                grid = (call["num_q_heads"] // heads, (rows + row_tile - 1) // row_tile, 1)
                cap = launch.get("maxnreg", parameters["maxnreg"])
                phases = [("gqa_decode_attn_fused_m", grid, parameters["num_warps"], cap)]
            advance = environment.get(call["advance"])
            if not (advance and advance["kind"] == "immediate" and not advance["value"]):
                phases.append(("gqa_advance_seq", (1, 1, 1), 1, None))
        elif call["family"] == "gdn_fused_q8":
            parameters = call["parameters"]
            prep_grid = call["prep_grid"]
            prep_warps = parameters.get("prep_num_warps", 4)
            prep_cap = parameters.get("prep_maxnreg", 64)
            phases = (("program_6_prep_fused", (prep_grid, 1, 1), prep_warps, prep_cap),
                      ("program_6_core_fused", (call["num_value_heads"], call["value_dim"] // tile, 1), warps, maxnreg))
        elif call["variant"] == "sm120_two_pass":
            phases = (("partials", (call["partials"], call["batch"], 1), warps, None),
                      ("finalize", (call["batch"], 1, 1), 4, None))
        elif call["variant"] == CONVOLUTION:
            phases = (("conv", (80, 1, 1), warps, maxnreg),)
        else:
            phases = (("prep", (128, 1, 1), 4, 64),
                      ("core", (48, 128 // tile, 1), warps, maxnreg),
                      ("rms", (48, 1, 1), 1, 64))
        template = TritonTemplateRegistry().resolve(
            KernelTemplateSpec(call["family"], call["variant"], "nvidia", "sm120"))
        for phase, grid, num_warps, cap in phases:
            if call["family"] in {"gdn_fused_q8", "gqa_decode_attn"}:
                key = (program["symbol"], phase)
                if key not in self.native_entries:
                    canonical = f"flagmega_{self.module.entry}_{phase}"
                    if canonical in self.symbols:
                        canonical = self.fresh_symbol(canonical + "_")
                    else:
                        self.symbols.add(canonical)
                    self.native_entries[key] = canonical
                symbol = self.native_entries[key]
            else:
                symbol = f"{program['symbol']}_{phase}"
            phase_program = {**program, "symbol": symbol, "num_warps": num_warps,
                             "render_calls": [{**call, "native_phase": phase}],
                             "kernel_templates": (template,)}
            phase_launch = {**launch, "grid": list(grid), "num_warps": num_warps,
                            **({"maxnreg": cap} if cap is not None else {}), "program_kind": "ordinary"}
            if call["family"] == "gdn_fused_q8" and cap is None:
                phase_launch.pop("maxnreg", None)
            self.invoke(name, phase_program, phase_launch, environment, path=path)

    def execute(self, name, environment, path=()):
        steps = self.functions[name].steps
        skip = False
        erased, replacements = getattr(self, 'rope_kv', (set(), {}))
        for i, step in enumerate(steps):
            if skip:
                skip = False
                continue
            if isinstance(step, ProgramInvocation) and step.symbol in erased:
                continue
            if isinstance(step, ProgramInvocation) and step.symbol in replacements:
                self.invoke(name, *replacements[step.symbol], environment, path=path)
                continue
            if isinstance(step, ProgramInvocation) and i+1 < len(steps) and isinstance(steps[i+1], ProgramInvocation):
                nxt = steps[i+1]
                proof = self.rematerialized.get((step.symbol,nxt.symbol))
                if proof is not None:
                    for st in (step,nxt):
                        self.control(self.program_controls.get((name, st.symbol), ()), environment,
                                     (*path, st.symbol, 'incoming'))
                    self.invoke(name, *proof, environment, path=path)
                    skip = True
                    continue
            if isinstance(step, ProgramInvocation):
                self.control(self.program_controls.get((name, step.symbol), ()), environment,
                             (*path, step.symbol, 'incoming'))
                for program, launch in self.templates[step.symbol]:
                    self.invoke_program(name, program, launch, environment, path)
            elif isinstance(step, CallInvocation):
                self.control(self.controls.get((name, step.call), ()), environment, path)
                self.execute(step.callee, self.call_environment(name, step, environment, {}), (*path, step.call))
            elif isinstance(step, LoopInvocation):
                loop = self.loops[name][step.call]
                self.control(self.controls.get((name, f'{name}.{loop.loop_var.name}'), ()), environment, path)
                carry_controls = (dict(kind='barrier', scope=synchronization_scope_name(loop.carry_scope)),) if loop.carry_bindings else ()
                for carry in loop.carry_bindings:
                    self.copy(name, carry, 'initial', 'current', environment, (*path, step.call, 'initial'))
                self.control(carry_controls, environment, (*path, step.call, 'initialized'))
                for iteration in range(step.start, step.stop, step.step):
                    induction = {loop.loop_var.name: iteration}
                    # Physical argument edges use the body induction buffer id.
                    induction[self.module.function_map[step.callee].parameters[0]] = iteration
                    self.execute(step.callee, self.call_environment(name, step, environment, induction),
                                 (*path, step.call, str(iteration)))
                    self.control(carry_controls, environment, (*path, step.call, str(iteration), 'yield_ready'))
                    for carry in loop.carry_bindings:
                        self.copy(name, carry, 'yielded', 'staging', environment, (*path, step.call, str(iteration), 'stage'))
                    self.control(carry_controls, environment, (*path, step.call, str(iteration), 'staged'))
                    for carry in loop.carry_bindings:
                        self.copy(name, carry, 'staging', 'current', environment, (*path, step.call, str(iteration), 'commit'))
                    self.control(carry_controls, environment, (*path, step.call, str(iteration), 'committed'))
                for carry in loop.carry_bindings:
                    self.copy(name, carry, 'current', 'result', environment, (*path, step.call, 'result'))
                self.control(carry_controls, environment, (*path, step.call, 'published'))
        self.control(self.trailing_controls[name], environment, path)


def describe_structured_programs(module, plan, descriptor):
    requests = plan.get('programs')
    if plain_package_value(requests) != plain_package_value(module.metadata['kernel_program_partition']):
        raise CodegenError('Structured program plan differs from its typed partition.')
    builder = _StructuredPrograms(module, descriptor)
    builder.prepare_definitions(requests)
    from flagmega.codegen.triton.programs.metax_scalar_rematerialization import select
    builder.rematerialized = select(module, requests, builder.templates)
    from flagmega.codegen.triton.programs.metax_compact_regions import select_compact
    compact = select_compact(module, requests, builder.templates)
    from flagmega.codegen.triton.programs.metax_routed_pair import select_routed_pairs
    pairs = select_routed_pairs(module, builder)
    from flagmega.codegen.triton.programs.metax_prepare_fuse import select_prepare_fusions
    fusions = select_prepare_fusions(module, builder)
    if set(pairs) & set(fusions):
        raise CodegenError("Overlapping routed and prepare projections.")
    pairs.update(fusions)
    if set(pairs) & set(compact):
        raise CodegenError("Overlapping routed and compact projections.")
    compact.update(pairs)
    used = [symbol for pair in (*builder.rematerialized, *compact) for symbol in pair]
    if len(used) != len(set(used)):
        raise CodegenError('Overlapping C550 host region projections.')
    for pair in compact:
        if any(symbol == sym and events for (_, symbol), events in builder.program_controls.items() for sym in pair):
            raise CodegenError('Compact ordinary region cannot cross external host controls.')
    from flagmega.codegen.triton.programs.metax_rope_kv import select_rope_writes
    builder.rope_kv = select_rope_writes(module, builder, set(used))
    builder.rematerialized.update(compact)
    builder.execute(module.entry, builder.root_environment)
    if 'metax_cross_frame_scalar' in module.metadata:
        from flagmega.codegen.triton.programs.metax_cross_frame_scalar import project
        project(builder, descriptor)
    return {'kernel_program_schema': KERNEL_PROGRAM_STRUCTURED_SCHEMA,
            'program_execution': plain_package_value(module.metadata['kernel_program_execution']),
            'kernels': builder.launches, 'programs': builder.programs}



def project_independent_launches(module, descriptor):
    """Overlay independent scalar-grid calls via topological ready-set clustering.

    Build a dependency DAG over instantiated caller byte ranges (including
    private callee arenas). Crossing a direct-call boundary requires an exact
    physical ABI rebind; unmodelled scopes and multi-phase calls are barriers.
    """
    from flagmega.ir import verify_buffer_plan
    from flagmega.ir.memory_effect import MemoryAccessMode as Mode
    from flagmega.codegen.triton.programs.metax_routed_pair import _independent, _node_accesses, _overlap, CallAccessResolver

    plan = verify_buffer_plan(module)
    resolver = CallAccessResolver(module, plan, _node_accesses)
    table = {p['symbol']: p for p in descriptor['programs']}
    launches = descriptor['kernels']
    combined = {}
    output = []
    function_values = {name: dict(f.values) for name, f in plan.function_map.items()}
    cross_frames = module.metadata.get('metax_cross_frame_regions') is True
    identifiers = re.compile(r'(?<![.\w])[A-Za-z_]\w*')
    eligible = {
        'ggml_matvec_batch', 'ggml_matvec', 'ggml_routed_matvec_batch', 'ggml_routed_matvec',
        'ggml_prepare_activation', 'decode_hc_low_prepare_batch', 'decode_router_batch',
        'decode_qsa_pool_score_batch', 'decode_qsa_pool_select_batch', 'decode_qsa_all_visible_pools',
        'concat', 'broadcast_to', 'decode_grouped_rms', 'ggml_gather_rows', 'elementwise',
        'decode_swiglu_prepare_batch', 'decode_ple_gate', 'decode_hc_add_batch',
        'decode_moe_combine_batch', 'decode_hc_collapse_prepare_batch',
        'decode_hc_up_collapse_prepare_batch', 'decode_gdn_gated_rms_prepare_batch',
    }
    # Only reviewed small leaves with explicit memory effects. Across a
    # launch boundary every reference is still checked by the concrete span
    # DAG; effectful kernels remain in original order relative to each other.
    small_decode = {'decode_control_read', 'decode_speculative_seed', 'decode_ngram_hash_ring',
                    'decode_qsa_cache_write_batch', 'decode_qsa_sparse_attend_gate_batch'}
    bounded_recipe = module.metadata.get('metax_soa_panel16') is True
    disjoint_ctas = (bounded_recipe and cross_frames
                     and module.metadata.get('metax_long_ready_window') is True)
    if disjoint_ctas:
        small_decode.update({'decode_speculative_commit', 'decode_speculative_feedback'})
    region_limit = 160 if bounded_recipe and module.metadata.get('metax_q5_dense_siblings') is True else 96
    if bounded_recipe and module.metadata.get('metax_long_ready_window') is True:
        # Keep a hard bound on the quadratic span/provenance DAG. For the
        # decoder this avoids splitting a physical layer at an arbitrary cut.
        region_limit = 1024
    LDS_LIMIT = 20_480
    MAX_GROUP = 6

    def register_compatible(group, extra):
        if bounded_recipe:
            grids = [launch['grid'][0] for launch, _ in (*group, extra)]
            if min(grids) <= 256 and max(grids) >= 2048:
                return False
        calls = [c[2] for _, c in (*group, extra)]
        families = [call['family'] for call in calls]
        root_cluster = disjoint_ctas and not any(l['call_path'] for l, _ in (*group, extra))
        if 'decode_router_batch' in families and (root_cluster or any(
                c['family'] == 'decode_router_batch' and c['leaf'].get('emit_expert_table') for c in calls)):
            if disjoint_ctas:
                # Preserve the router-first dispatch and only admit the exact
                # verified shared-expert readers. The ready set proves freedom
                # from RAW/WAR/WAW for every CTA interval.
                router_first = families[0] == 'decode_router_batch' and grids[0] == 1
                draft_shared = root_cluster and router_first and 2 <= len(calls) <= 3 and all(
                    c['family'] == 'ggml_matvec_batch' and c.get('metax_dense_xpose')
                    and c.get('metax_soa_panel16') and not c.get('second_routed')
                    and (c['leaf']['encoding'], c['leaf']['k'], c['leaf']['n'], c['leaf'].get('batch'))
                    == ('Q5_K', 2048, 512, 1) and c['leaf'].get('compact_q8k_elements') == 2048
                    for c in calls[1:]) and all(g == 32 for g in grids[1:])
                return draft_shared or (router_first and len(calls) == 2 and grids[1] == 64
                        and calls[1]['family'] == 'ggml_matvec_batch'
                        and calls[1].get('metax_q8_xpose_pair') is True)
            if module.metadata.get('metax_router_critical_first') is True:
                return False
        if module.metadata.get('metax_soa_panel16') is True:
            matrix = [call for call in calls if call['family'].startswith(('ggml_matvec', 'ggml_routed_matvec'))]
            q5 = [call for call in matrix if call['leaf']['encoding'] == 'Q5_K']
            if len(q5) > 1:
                # Draft gate/up and down siblings use the bounded wide Q5
                # reader. Only these specific stage-1 CTA geometries qualify.
                if root_cluster and len(calls) == len(q5) == 2 and all(
                        l.get('num_stages') == 1 and c.get('metax_soa_integer')
                        and c['leaf'].get('batch') == 1 for (l, _), c in zip((*group, extra), calls)):
                    if (grids == [512, 512] and all(c['family'] == 'ggml_routed_matvec_batch'
                            and (c['leaf']['k'], c['leaf']['n']) == (2048, 512) for c in calls)
                            and all(calls[0]['operands'][k] == calls[1]['operands'][k] for k in ('x', 'ids'))):
                        return True
                    if (sorted(grids) == [128, 1024] and set(families) == {'ggml_matvec_batch', 'ggml_routed_matvec_batch'}
                            and all((c['leaf']['k'], c['leaf']['n']) == (512, 2048) for c in calls)):
                        return True
                compact_kv_pair = (disjoint_ctas and len(calls) == len(q5) == 2 and all(
                    c['family'] == 'ggml_matvec_batch' and c.get('metax_dense_xpose')
                    and not c.get('second_routed') and c['leaf']['k'] == 2048 and c['leaf']['n'] == 512
                    and c['leaf'].get('batch') == 2 and c['leaf'].get('compact_q8k_elements') == 2048
                    and c.get('metax_soa_panel16') for c in q5)
                    and not any(launch['call_path'] for launch, _ in (*group, extra))
                    and len({c['operands']['x'] for c in q5}) == 1)
                if compact_kv_pair:
                    return True
                # Only the dense NextN siblings on the same compact RHS.
                # Routed/legacy Q5 pairs previously exceeded 100 registers.
                if (module.metadata.get('metax_q5_dense_siblings') is not True
                        or len(calls) > 3 or len(q5) != len(calls)
                        or any(launch['call_path'] for launch, _ in (*group, extra))
                        or any(c['family'] != 'ggml_matvec_batch' or not c.get('metax_dense_xpose')
                               or c.get('second_routed') or c['leaf']['k'] != 2048
                               or c['leaf']['n'] not in (512, 8192) or c['leaf'].get('batch') not in (1, 2)
                               or not c['leaf'].get('compact_q8k_elements') for c in q5)
                        or len({c['operands']['x'] for c in q5}) != 1
                        # The two-row, 512-output catch-up K/V pair hit 98 regs.
                        or all(c['leaf'].get('batch') == 2 and c['leaf']['n'] == 512 for c in q5)):
                    return False
            if 'decode_swiglu_prepare_batch' in families and matrix:
                return False
            if len(matrix) > 1:
                def fast(c):
                    return any(c.get(flag) for flag in (
                        'metax_dense_xpose', 'metax_grouped_xpose', 'metax_q8_xpose_pair', 'metax_wide_q5_xpose'))
                def single_dense(c, encoding):
                    return (c['family'] == 'ggml_matvec_batch' and c['leaf']['encoding'] == encoding
                            and not c.get('second_routed'))
                ffn_scalar_pair = (len(matrix) == 2 and all(single_dense(c, 'F32') for c in matrix)
                        and sorted((c['leaf']['n'], c['leaf']['k']) for c in matrix) == [(1, 2048), (256, 2048)])
                gdn_sibling_pair = (len(matrix) == 2 and any(fast(c) and single_dense(c, 'Q5_K')
                        and (c['leaf']['n'], c['leaf']['k']) == (12288, 2048) for c in matrix)
                        and any(single_dense(c, 'Q8_0') and c.get('metax_soa_q8_fast')
                            and (c['leaf']['n'], c['leaf']['k']) == (64, 2048) for c in matrix))
                qsa_siblings = (sum(single_dense(c, 'BF16') and (c['leaf']['n'], c['leaf']['k']) == (128, 2048)
                                    for c in matrix) == 1 and all(
                    single_dense(c, 'BF16') or single_dense(c, 'Q8_0') and c.get('metax_dense_xpose')
                    and (c['leaf']['n'], c['leaf']['k']) in ((512, 2048), (8192, 2048)) for c in matrix))
                if not (ffn_scalar_pair or gdn_sibling_pair or qsa_siblings or all(fast(c) for c in matrix)):
                    return False
        if families.count('concat') > 2:
            return False
        if not root_cluster and families.count('decode_grouped_rms') > 1:
            return False
        # Full-width resident vector reductions and copies already consume
        # most of a C550 wave's register budget. Keep small sibling leaves only.
        expensive = {'concat', 'decode_grouped_rms', 'ggml_prepare_activation'}
        if families.count('decode_grouped_rms') and all(f in expensive for f in families):
            return len(families) <= 2
        return True

    def lds_bound(call):
        family, leaf = call['family'], call.get('leaf', {})
        if call.get('metax_router_fp32_projection'):
            return 4096
        if call.get('metax_nextn_eh_matrix') and call.get('metax_soa_panel16'):
            return 18_688
        if family in {'concat', 'broadcast_to', 'elementwise', 'ggml_gather_rows',
                      'decode_qsa_all_visible_pools', 'decode_hc_add_batch', 'decode_moe_combine_batch'}:
            return 0
        if not family.startswith('ggml_matvec') and not family.startswith('ggml_routed_matvec'):
            return 1024  # includes subgroup reductions and the 32-id router table
        k, batch = leaf['k'], leaf.get('batch', 1)
        if call.get('metax_soa_mma') or call.get('metax_q5_mtile'):
            return 16_384
        if call.get('metax_soa_q8_fast'):
            if leaf['n'] <= 512 and k >= 4096 and k % 4096 == 0:
                return 1024
            return 1024 + (1 << (batch - 1).bit_length()) * min(2048, k & -k) * 17 // 16
        if call.get('metax_soa_weights'):
            return 1024 + (1 << (batch - 1).bit_length()) * k * 9 // 8
        return 8192  # leave room for a native row tile and compiler reductions

    def launch_spans(launch):
        p = table[launch['entry_symbol']]
        path = launch['call_path']
        name = p['owning_function']
        if not launch.get('calls'):
            return None, False
        spans = []
        pure = True
        for cid in launch['calls']:
            node = module.node_map.get(cid)
            if node is None:
                return None, False
            if not node.effect.is_pure:
                pure = False
            s = resolver.accesses(name, node, function_values[name])
            if name != module.entry:
                frame = plan.call_map.get(path[0]) if path else None
                if frame is None or frame.callee != name or frame.caller != module.entry:
                    return None, False
                s = resolver.instantiate(frame.caller, module.node_map[frame.call], s)
            spans.extend(s)
        return tuple(spans), pure

    def candidate(launch, spans, pure):
        if spans is None:
            return None
        p = table[launch['entry_symbol']]
        path = launch['call_path']
        local_pair = (disjoint_ctas and launch.get('metax_cta_local_pair') and len(p['render_calls']) == 2
                      and tuple(c['family'] for c in p['render_calls']) in (
                          ('ggml_gather_rows', 'decode_grouped_rms'),
                          ('decode_ngram_hash_ring', 'decode_history_advance_ring')))
        if local_pair:
            # Bind both ordered events of this proven local leaf as a unit.
            return p, tuple(p['entry_events']), p['render_calls'][0], spans, 1024
        if (len(path) > 1 or launch['invocation_kind'] != 'program' or launch['requires_grid_wide_sync']
                or launch['num_warps'] != 4 or launch['grid'][1:] != [1, 1] or launch.get('kernel_phase')
                or len(p['render_calls']) != 1 or len(p['entry_events']) != 1
                or p.get('device_functions') or p.get('pipeline_schedule') or p.get('scoped_entry_arguments')
                or p.get('distributed_entry')):
            return None
        event, call = p['entry_events'][0], p['render_calls'][0]
        small = bounded_recipe and call['family'] in small_decode and launch['grid'][0] <= 64
        if (not (pure and call['family'] in eligible or small)
                or event.get('barrier_before') or event.get('trace_site') is not None
                or event.get('participation_active') != 'True' or event.get('metax_reg_out')
                or any(call.get(k) for k in ('metax_persistent_head', 'metax_persistent_finalize'))):
            return None
        return p, event, call, spans, lds_bound(call)

    def bind_group(group_items):
        # Namespace each referenced formal with its actual host argument. Two
        # callee-local names are not interchangeable merely because they have
        # the same spelling; share only identical physical bindings and types.
        sources, typed, flags, event_arguments = [], [], [], []
        by_binding = {}
        for launch, (prog, event, _, _, _) in group_items:
            rename = {}
            events = event if isinstance(event, tuple) else (event,)
            uses = {tok for e in events if 'arguments' in e for tok in identifiers.findall(e['arguments'])}
            for idx, (name, type_decl, binding) in enumerate(zip(prog['signature_arguments'],
                    prog['typed_signature_arguments'], launch['argument_bindings'], strict=True)):
                if name not in uses:
                    continue
                suffix = type_decl.removeprefix(name)
                key = suffix, json.dumps(binding, sort_keys=True), idx in launch['dynamic_argument_indices']
                if key not in by_binding:
                    i = len(sources)
                    formal = f'_fm_cluster_arg{i}'
                    by_binding[key] = formal
                    sources.append(binding)
                    typed.append(formal + suffix)
                    flags.append(idx in launch['dynamic_argument_indices'])
                rename[name] = by_binding[key]
            def bind(e):
                return ({**e, 'arguments': identifiers.sub(lambda m: rename.get(m[0], m[0]), e['arguments'])}
                        if 'arguments' in e else e)
            event_arguments.append(tuple(bind(e) for e in events) if isinstance(event, tuple)
                                   else bind(event)['arguments'])
        names = list(by_binding.values())
        return names, typed, sources, [i for i, dynamic in enumerate(flags) if dynamic], event_arguments

    def emit_group(group_items):
        if len(group_items) == 1:
            output.append(group_items[0][0])
            return
        first = group_items[0][0]
        cands = [item[1] for item in group_items]
        grids = [item[0]['grid'][0] for item in group_items]
        same_frame = all(item[0]['call_path'] == first['call_path'] for item in group_items)
        base = cands[0][0]
        rebound = not same_frame or any(c[0]['signature_arguments'] != base['signature_arguments']
                        or l['argument_bindings'] != first['argument_bindings'] for l, c in group_items)
        multiple_events = any(isinstance(c[1], tuple) for c in cands)
        if rebound or bounded_recipe:
            names, typed, bindings, dynamic, args = bind_group(group_items)
            rebound = rebound or multiple_events or len(names) < len(base['signature_arguments'])
        if rebound:
            base = {**base, 'signature_arguments': names, 'typed_signature_arguments': typed,
                    'signature': ',\n    '.join(typed),
                    'scalar_arguments': [p for p, t in zip(names, typed, strict=True) if p != t]}
            first = {**first, 'argument_bindings': bindings, 'dynamic_argument_indices': dynamic}
        else:
            typed, args = base['typed_signature_arguments'], [c[1]['arguments'] for c in cands]
        key = tuple(c[0]['symbol'] for c in cands), tuple(grids), tuple(typed), json.dumps(args, sort_keys=True)
        one_wave_swiglu = (disjoint_ctas and grids == [48,12] and len(cands) == 2
            and all(c[2]['family'] == 'decode_swiglu_prepare_batch' and c[2]['leaf'].get('width') == 512 for c in cands)
            and cands[0][2]['leaf'].get('compact_q8k_elements') == 512
            and cands[1][2]['leaf'].get('compact_q8_elements') == 512)
        intervals = []
        if disjoint_ctas:
            offset = 0
            for c, g, arg in zip(cands, grids, args, strict=True):
                if isinstance(c[1], tuple):
                    intervals.append({'cta_begin': offset, 'cta_end': offset + g, 'local_events': arg})
                else:
                    intervals.append({**c[1], 'arguments': arg, 'cta_begin': offset, 'cta_end': offset + g})
                offset += g
        if key not in combined:
            symbol = f'flagmega_independent_{len(combined)}'
            assert symbol not in table
            combined[key] = symbol
            program = {**base, 'symbol': symbol, 'render_calls': [call for c in cands for call in (c[0]['render_calls'] if isinstance(c[1], tuple) else (c[2],))],
                       'entry_events': intervals or [
                           {**c[1], 'arguments': arg, 'participation_active': f'tl.program_id(0) < {g}'}
                           for c, g, arg in zip(cands, grids, args, strict=True)]}
            if one_wave_swiglu:
                ks, ss = program['render_calls']
                program.update(num_warps=1, render_calls=[
                    {**ks, 'leaf':{**ks['leaf'],'compact_q8k_ieee':True}},
                    {**ss, 'leaf':{**ss['leaf'],'q8_tile128_single_wave':True}}])
            descriptor['programs'].append(program)
        lds_est = max(c[4] for c in cands)
        explicit_stage = {'num_stages': 1} if bounded_recipe and any(
            launch.get('num_stages') == 1 for launch, _ in group_items) else {}
        output.append({**{k: v for k, v in first.items() if k != 'metax_cta_local_pair'}, **explicit_stage,
                       'entry_symbol': combined[key],
                       **({'num_warps':1} if one_wave_swiglu else {}),
                       'grid': [sum(grids) if intervals else max(grids), 1, 1],
                       'calls': [cid for item in group_items for cid in item[0]['calls']],
                       'metax_independent_launch_proof': {
                           'symbols': [item[0]['entry_symbol'] for item in group_items],
                           'grids': grids,
                           **({'cta_intervals': [[e['cta_begin'], e['cta_end']] for e in intervals]}
                              if intervals else {}),
                           'lds_estimate_bytes': lds_est,
                           **({'call_paths': [l['call_path'] for l, _ in group_items]} if not same_frame else {}),
                       }})

    def emit_local_pair(first, second, *more):
        # These fixed native templates have identical CTA ownership. The
        # producer publishes only that CTA's data to the second operation.
        if (any(l['call_path'] or l['invocation_kind'] != 'program' or l['requires_grid_wide_sync']
                or l.get('kernel_phase') for l in (first, second, *more))
                or first['grid'] != second['grid'] or first['num_warps'] != second['num_warps']
                or first.get('num_stages') != second.get('num_stages')):
            return False
        pair = []
        for l in (first, second, *more):
            p = table[l['entry_symbol']]
            if (len(p['render_calls']) != 1 or len(p['entry_events']) != 1 or any(p.get(k) for k in (
                    'device_functions', 'pipeline_schedule', 'scoped_entry_arguments', 'distributed_entry'))):
                return False
            c, = p['render_calls']
            e, = p['entry_events']
            if (e.get('participation_active') != 'True' or e.get('barrier_before') or e.get('metax_reg_out')
                    or e.get('trace_site') is not None):
                return False
            pair.append((l, (p, e, c, (), 0)))
        ca, cb = (item[1][2] for item in pair[:2])
        a, b = ca.get('operands', {}), cb.get('operands', {})
        family = ca['family'], cb['family']
        if family == ('decode_ngram_hash_ring', 'decode_history_advance_ring'):
            if (first['grid'] != [1, 1, 1] or any(a[k] != b[k] for k in ('token','history_0','committed_slot'))
                    or any(ca['leaf'][k] != cb['leaf'][k] for k in ('row','slots'))):
                return False
            if more:
                if not disjoint_ctas or len(more) != 2 or any(l['grid'] != [1, 1, 1] or l['num_warps'] != 4 for l in more):
                    return False
                ha, ad = (item[1][2] for item in pair[2:])
                if ((ha['family'], ad['family']) != family
                        or any(ha['operands'][k] != ad['operands'][k] for k in ('token', 'history_0', 'committed_slot'))
                        or any(ha['leaf'][k] != ad['leaf'][k] for k in ('row', 'slots'))
                        or any(c['leaf']['heads'] != 16 or c['leaf']['block'] != 16
                               or len(c['leaf']['head_sizes']) != 16
                               or not all(256 <= size <= 1 << 24 for size in c['leaf']['head_sizes'])
                               for c in (ca, ha))):
                    return False
                pair = [(l, (p, e, {**c, 'metax_compact_ring_hash': True}, sp, ld))
                        if c['family'] == 'decode_ngram_hash_ring' else (l, (p, e, c, sp, ld))
                        for l, (p, e, c, sp, ld) in pair]
        elif family == ('ggml_gather_rows', 'decode_grouped_rms'):
            if first['grid'][0] > 4 or ca['leaf']['k'] != 2048 or cb['leaf']['width'] != 2048 or a['result'] != b['x']:
                return False
        elif disjoint_ctas and family == ('decode_dilated_conv_ring', 'decode_dilated_conv_ring'):
            if first['grid'] != [32, 1, 1] or any(l['grid'] != first['grid'] or l['num_warps'] != first['num_warps']
                    for l in more) or any(c['family'] != 'decode_dilated_conv_ring' or
                        (c['leaf']['width'], c['leaf']['taps'], c['leaf']['dilation'], c['leaf']['slots'])
                        != (8192, 4, 3, 4) for _, (_, _, c, _, _) in pair):
                return False
            # All state accesses are [slot][history][pid*256 + lane].
            # Only that identified state may overlap across these leaves.
            owner = ca['outputs'][1]['buffers'][0]
            previous = ca['leaf']['row'] - 1
            all_spans = []
            for launch, (_, _, c, _, _) in pair:
                out = c['outputs'][1]['buffers'][0]
                if (out['actual'] != owner['actual']
                        or tuple(out['abi']['logical_shape']) != (4, 9, 8192)
                        or tuple(out['abi']['scalar_storage_strides']) != (73728, 8192, 1)
                        or out['abi'].get('view_byte_offset')
                        or c['operands']['state'] != a['state']
                        or c['operands']['committed_slot'] != a['committed_slot']
                        or c['leaf']['row'] != previous + 1):
                    return False
                previous += 1
                spans, _ = launch_spans(launch)
                for current in all_spans:
                    conf = [(u, v) for u in current for v in spans if _overlap(u, v)
                            and (u.effect.physical_mode | v.effect.physical_mode) & Mode.WRITE]
                    if not conf or any(u.physical_id != owner['abi']['physical_buffer'] or v.physical_id != u.physical_id
                                       for u, v in conf):
                        return False
                all_spans.append(spans)
        elif disjoint_ctas and family == ('elementwise', 'elementwise'):
            if any(c.get('fusion_lines') or not c.get('local_capacity') for c in (ca, cb)):
                return False
            abi = ca['outputs'][0]['buffers'][0]['abi']
            reader = next((role for role in ('lhs', 'rhs') if ca['result'] == cb.get(role)
                           and ca['result_offset'] == cb.get(f'{role}_offset')
                           and cb.get(f'{role}_read_active') == 'True'), None)
            if (reader is None or first['grid'] != [abi.get('owner_count'), 1, 1]
                    or abi['storage_kind'] != 'compact_per_owner'
                    or abi['component_stride_scalar_elements'] != ca['local_capacity']
                    or ca['local_capacity'] != cb['local_capacity'] or ca['tile'] != cb['tile']):
                return False
            src, dst = (plan.buffer_map[b['actual']] for b in (
                ca['outputs'][0]['buffers'][0], next(p for p in cb['inputs'] if p['formal'] == reader)['buffers'][0]))
            if src.id != dst.id or src.alias is not None:
                return False
            aa, _ = launch_spans(first)
            bb, _ = launch_spans(second)
            conflicts = [(u, v) for u in aa for v in bb if _overlap(u, v)
                         and (u.effect.physical_mode | v.effect.physical_mode) & Mode.WRITE]
            if not conflicts or any(u.effect.physical_mode != Mode.WRITE or v.effect.physical_mode != Mode.READ
                                    for u, v in conflicts):
                return False
        else:
            return False
        names, typed, bindings, dynamic, args = bind_group(pair)
        symbols = tuple(item[1][0]['symbol'] for item in pair)
        key = ('cta_local_pair', symbols, tuple(typed), tuple(args))
        if key not in combined:
            symbol = f'flagmega_cta_pair_{len(combined)}'
            combined[key] = symbol
            events = []
            for (_, (_, event, _, _, _)), arg in zip(pair, args, strict=True):
                if events:
                    events.append({'kind':'barrier','scope':'block'})
                events.append({**event, 'arguments': arg})
            local_program = {**pair[0][1][0], 'symbol': symbol, 'signature_arguments': names,
                'typed_signature_arguments': typed, 'signature': ',\n    '.join(typed),
                'scalar_arguments': [name for name,t in zip(names,typed,strict=True) if name != t],
                'render_calls': [c[2] for _, c in pair], 'entry_events': events}
            descriptor['programs'].append(local_program)
            table[symbol] = local_program
        output.append({**first, 'entry_symbol':combined[key], 'calls':[cid for l, _ in pair for cid in l['calls']],
                       'argument_bindings':bindings, 'dynamic_argument_indices':dynamic,
                       'metax_cta_local_pair':list(symbols)})
        return True

    def schedule_region(region):
        n = len(region)
        if n <= 1:
            output.extend(region)
            return
        meta = []
        for l in region:
            spans, pure = launch_spans(l)
            cand = candidate(l, spans, pure)
            is_barrier = (spans is None or l['invocation_kind'] != 'program'
                          or l['requires_grid_wide_sync'] or bool(l.get('kernel_phase')))
            meta.append((l, cand, spans, is_barrier, pure))
        # Build exact physical dependency DAG (preserving all RAW/WAR/WAW hazards,
        # ordering impure ops wrt other impure ops, and keeping full barriers strict).
        succ = [[] for _ in range(n)]
        indeg = [0] * n
        for j in range(n):
            _, _, sp_j, bar_j, pure_j = meta[j]
            for i in range(j):
                _, _, sp_i, bar_i, pure_i = meta[i]
                disjoint_control_reads = (bounded_recipe and meta[i][1] and meta[j][1]
                    and {meta[i][1][2]['family'], meta[j][1][2]['family']}
                    == {'decode_control_read', 'decode_speculative_seed'})
                if bar_i or bar_j or (not pure_i and not pure_j and not disjoint_control_reads) or not _independent(sp_i, sp_j):
                    succ[i].append(j)
                    indeg[j] += 1
        scheduled = [False] * n
        remaining = n
        while remaining > 0:
            ready = [idx for idx in range(n) if not scheduled[idx] and indeg[idx] == 0]
            assert ready, 'Cycle detected in physical launch dependency DAG'
            # Emit ready non-candidates first in original program order.
            non_cands = [idx for idx in ready if meta[idx][1] is None]
            if module.metadata.get('metax_router_critical_first') is True and not disjoint_ctas:
                non_cands = [idx for idx in ready if meta[idx][1] and meta[idx][1][2]['family'] == 'decode_router_batch'
                             and meta[idx][1][2]['leaf'].get('emit_expert_table')] + non_cands
            if non_cands:
                idx = non_cands[0]
                output.append(meta[idx][0])
                scheduled[idx] = True
                remaining -= 1
                for nxt in succ[idx]:
                    indeg[nxt] -= 1
                continue
            # All ready items are candidates and mutually physically independent.
            # Cluster by identical (signature_arguments, argument_bindings) and LDS <= LDS_LIMIT.
            first_idx = ready[0]
            if disjoint_ctas:
                first_idx = next((i for i in ready if meta[i][1][2]['family'] == 'decode_router_batch'
                                  and meta[i][1][2]['leaf'].get('emit_expert_table')), first_idx)
            if disjoint_ctas and meta[first_idx][1][2]['family'] == 'decode_grouped_rms' and not meta[first_idx][0]['call_path']:
                first_idx = next((i for i in ready if meta[i][1][2]['family'] == 'ggml_matvec_batch'
                    and meta[i][0]['grid'][0] == 6144 and any(indeg[j] == 1 and meta[j][1]
                        and meta[j][1][2]['family'] == 'decode_grouped_rms' for j in succ[i])), first_idx)
            if disjoint_ctas:
                # Once an atomic ring pair and its independent gather/broadcast
                # sibling are both ready, prefer that pair to unrelated work.
                ring = next((i for i in ready if meta[i][0].get('metax_cta_local_pair')
                             and meta[i][1][2]['family'] == 'decode_ngram_hash_ring'), None)
                if ring is not None and any(not meta[i][0]['call_path'] and meta[i][1][2]['family'] in (
                        'ggml_gather_rows', 'broadcast_to') for i in ready):
                    first_idx = ring
            first_l, first_c = meta[first_idx][0], meta[first_idx][1]
            sig0 = first_c[0]['signature_arguments']
            arg0 = first_l['argument_bindings']
            group = [first_idx]
            cur_lds = first_c[4]
            for idx in ready:
                if idx == first_idx:
                    continue
                if len(group) >= MAX_GROUP:
                    break
                l_i, c_i = meta[idx][0], meta[idx][1]
                if any(meta[k][0].get('metax_cta_local_pair') for k in (*group, idx)):
                    # Keep local-pair clustering small and limited to these
                    # lightweight Root siblings; physical and effect edges
                    # were already checked by the shared ready-set DAG.
                    if len(group) > 1 or any(meta[k][0]['call_path'] for k in (*group, idx)) or not (
                            {first_c[2]['family'], c_i[2]['family']} in (
                                {'ggml_gather_rows', 'decode_speculative_commit'},
                                {'ggml_gather_rows', 'decode_speculative_feedback'},
                                {'decode_ngram_hash_ring', 'ggml_gather_rows'},
                                {'decode_ngram_hash_ring', 'broadcast_to'},
                                {'decode_ngram_hash_ring', 'concat'})):
                        continue
                base_stages = first_l.get('num_stages')
                other_stages = l_i.get('num_stages')
                if bounded_recipe:
                    base_stages, other_stages = base_stages or 1, other_stages or 1
                if base_stages != other_stages:
                    continue
                if bounded_recipe and any(meta[k][1][2]['family'] in small_decode for k in (*group, idx)):
                    if (len(group) > 1 and not (len(group) == 2 and disjoint_ctas
                             and first_c[2]['family'] == 'decode_speculative_feedback'
                             and all(meta[k][1][2]['family'] in {'broadcast_to', 'decode_grouped_rms'}
                                     for k in (*group[1:], idx)))) or max(first_l['grid'][0], l_i['grid'][0]) > 64 or any(
                            meta[k][1][2]['family'].startswith(('ggml_matvec', 'ggml_routed_matvec'))
                            for k in (*group, idx)):
                        continue
                if not cross_frames and (c_i[0]['signature_arguments'] != sig0 or l_i['argument_bindings'] != arg0):
                    continue
                if max(cur_lds, c_i[4]) > LDS_LIMIT or not register_compatible([(meta[k][0], meta[k][1]) for k in group], (l_i, c_i)):
                    continue
                group.append(idx)
                cur_lds = max(cur_lds, c_i[4])
            emit_group([(meta[idx][0], meta[idx][1]) for idx in group])
            for idx in group:
                scheduled[idx] = True
                remaining -= 1
                for nxt in succ[idx]:
                    indeg[nxt] -= 1

    # Bound quadratic exact-span checks. Preserve control, nested/loop
    # frames, and persistent sampler phases as hard scheduling boundaries.
    region = []
    index = 0
    while index < len(launches):
        launch = launches[index]
        path = launch['call_path']
        if bounded_recipe and not path and index + 1 < len(launches):
            p = table[launch['entry_symbol']]
            if len(p['render_calls']) == 1 and p['render_calls'][0]['family'] in {
                    'ggml_gather_rows', 'decode_ngram_hash_ring', 'decode_dilated_conv_ring', 'elementwise'}:
                # Flush the existing region only if we can really project the
                # dependent pair. emit_local_pair publishes its output last.
                count = 2
                if (disjoint_ctas and p['render_calls'][0]['family'] == 'decode_ngram_hash_ring'
                        and index + 4 <= len(launches) and emit_local_pair(*launches[index:index+4])):
                    count = 4
                # A position-update launch between the second and third ring
                # calls can move before them only across disjoint pure spans.
                middle = index + 2
                if (disjoint_ctas and p['render_calls'][0]['family'] == 'decode_dilated_conv_ring'
                        and index + 4 <= len(launches)):
                    bypass = launches[middle]
                    sp, pure = launch_spans(bypass)
                    prev = launches[index:index+2]
                    if (pure and sp is not None and not bypass['call_path'] and not bypass.get('kernel_phase')
                            and bypass['invocation_kind'] == 'program' and not bypass['requires_grid_wide_sync']
                            and all((dep := launch_spans(l)[0]) is not None and _independent(dep, sp) for l in prev)
                            and emit_local_pair(*prev, launches[index+3])):
                        count = 4
                if count == 4 or emit_local_pair(launch, launches[index+1]):
                    pair_launch = output.pop()
                    if disjoint_ctas and p['render_calls'][0]['family'] in {'ggml_gather_rows', 'decode_ngram_hash_ring',
                                                                          'decode_dilated_conv_ring', 'elementwise'}:
                        if count == 4 and p['render_calls'][0]['family'] == 'decode_dilated_conv_ring':
                            region.append(launches[middle])
                        region.append(pair_launch)
                    else:
                        schedule_region(region)
                        output.append(pair_launch)
                        region = []
                    index += count
                    continue
        index += 1
        barrier = (len(path) > 1 or launch['invocation_kind'] != 'program'
                   or launch['requires_grid_wide_sync'] or bool(launch.get('kernel_phase')))
        if (barrier or len(region) >= region_limit
                or (region and not cross_frames and path != region[-1]['call_path'])):
            schedule_region(region)
            region = []
        if barrier:
            output.append(launch)
        else:
            region.append(launch)
    schedule_region(region)

    if module.metadata.get('metax_main_concat_q8k') is True and disjoint_ctas:
        from flagmega.codegen.triton.programs.metax_main_concat_q8k import project_concat_q8k
        project_concat_q8k(module, descriptor, output, table, launch_spans, _overlap, Mode)

    if bounded_recipe:
        # Specialize only isolated root wrappers. The event's formal call is
        # the entire body; the nested leaf signature and memory ABI stay intact.
        trimmed = {}
        for i, launch in enumerate(output):
            if launch['call_path'] or launch['invocation_kind'] != 'program' or launch['requires_grid_wide_sync']:
                continue
            prog = table.get(launch['entry_symbol'])
            if (prog is None or prog['owning_function'] != module.entry or len(prog['render_calls']) != 1
                    or len(prog['entry_events']) != 1 or any(prog.get(key) for key in (
                        'device_functions', 'pipeline_schedule', 'scoped_entry_arguments', 'distributed_entry',
                        'device_context_abi', 'unspecialized_pointer_arguments', 'entry_alias', 'entry_inline_function'))):
                continue
            call, = prog['render_calls']
            if launch.get('kernel_phase') or call.get('metax_persistent_head') or call.get('metax_persistent_finalize'):
                continue
            event, = prog['entry_events']
            if (event.get('kind') != 'tir.kernel_call' or event.get('participation_active') != 'True'
                    or event.get('barrier_before') or event.get('trace_site') is not None or event.get('metax_reg_out')):
                continue
            names, typed, bindings, dynamic, args = bind_group([(launch, (prog, event, prog['render_calls'][0], (), 0))])
            if len(names) >= len(prog['signature_arguments']):
                continue
            key = prog['symbol'], tuple(typed), tuple(args)
            if key not in trimmed:
                symbol = f'flagmega_trimmed_{len(trimmed)}'
                assert symbol not in table
                trimmed[key] = symbol
                descriptor['programs'].append({**prog, 'symbol': symbol, 'signature_arguments': names,
                    'typed_signature_arguments': typed, 'signature': ',\n    '.join(typed),
                    'scalar_arguments': [name for name, t in zip(names, typed, strict=True) if name != t],
                    'entry_events': [{**event, 'arguments': args[0]}]})
            output[i] = {**launch, 'entry_symbol': trimmed[key], 'argument_bindings': bindings,
                         'dynamic_argument_indices': dynamic}

    descriptor['kernels'] = output
    if module.metadata.get('metax_grouped_moe_prepare_tickets') is True:
        from flagmega.codegen.triton.programs.metax_ticket_fusion import project_b2
        project_b2(descriptor, module)

    if module.metadata.get('metax_nextn_schedule'):
        from flagmega.codegen.triton.programs.metax_nextn_schedule import project
        table.update({p['symbol']: p for p in descriptor['programs']})
        project(module, descriptor, descriptor['kernels'], table, launch_spans, bind_group, _overlap, Mode)

    if module.metadata.get('metax_ple_copy_folding') is True:
        from flagmega.codegen.triton.programs.metax_ple_copy_folding import project
        table.update({p['symbol']: p for p in descriptor['programs']})
        project(descriptor, descriptor['kernels'], table, launch_spans, _overlap, Mode)

    selected = {l['entry_symbol'] for l in descriptor['kernels']}
    descriptor['programs'] = [p for p in descriptor['programs'] if p['symbol'] in selected]
