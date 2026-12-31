# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Trace execution domains."""
from __future__ import annotations

import hashlib
from copy import deepcopy
from math import prod

from flagmega.errors import CodegenError


class _ExecutionDomains:
    """Prove nonuniform pure norm ownership from the normal typed call inputs.

    Predicates are checked provenance, never an evaluator or an admission flag.
    Uniform calls retain their original planner and dictionary path.
    """

    def __init__(self, module, bindings, calls, config):
        self.module, self.bindings, self.calls, self.config = module, bindings, calls, config
        self.entries = {}

    def _invocation_context(self, function, role, descriptor, coordinates):
        from flagmega.abi.memory.function_pool_abi import constant_binding_value as _constant
        from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_scalar_immediate
        from flagmega.ir.tir.execution.execution import execution_calls_of

        context = {'root': self.module.entry, 'function': function,
                   'chip_node_coordinates': coordinates, 'invocations': []}
        if function == self.module.entry:
            specification = self.config['layer_bindings'][function]
            if set(specification) != {'constant'}:
                raise CodegenError('Nonuniform owner root context is not statically bound.')
            context['invocations'] = [{'root_invocation': True, 'layer': specification['constant'],
                                       'formal_bindings': []}]
            return context
        specification = self.config['layer_bindings'][function]
        if 'formal' not in specification:
            raise CodegenError('Nonuniform owner requires its actual reusable layer formal.')
        definitions = [d for d in descriptor['device_functions'] if d['function'] == function]
        if len(definitions) != 1:
            raise CodegenError('Nonuniform owner has no unique reusable source definition.')
        definition = definitions[0]
        signature = definition['signature_arguments']
        arguments = self.bindings[function]['arguments']
        layer_arguments = [a for a in arguments if a['buffer'] == specification['formal']]
        if len(layer_arguments) != 1 or layer_arguments[0]['name'] not in signature:
            raise CodegenError('Nonuniform owner layer formal differs from the actual source ABI.')
        for parent, body in self.module.execution_function_map.items():
            self._collect_invocation_bindings(
                execution_calls_of,
                body,
                function,
                parent,
                context,
                arguments,
                signature,
                _constant,
                specification,
                descriptor,
                emit_scalar_immediate,
                role,
            )
        if not context["invocations"]:
            raise CodegenError("Nonuniform owner has no actual typed root invocation.")
        context["invocations"].sort(key=lambda row: row["call"])
        return context

    def _collect_invocation_bindings(
        self,
        execution_calls_of,
        body,
        function,
        parent,
        context,
        arguments,
        signature,
        _constant,
        specification,
        descriptor,
        emit_scalar_immediate,
        role,
    ):
        for call in execution_calls_of(body):
            if call.callee != function:
                continue
            if parent != self.module.entry:
                raise CodegenError('Nonuniform owner context requires direct static root invocations.')
            edges = {edge.formal: edge for edge in call.arguments}
            if len(edges) != len(call.arguments) or any(
                row.get("call") == call.call_id for row in context["invocations"]
            ):
                raise CodegenError("Nonuniform owner has duplicate typed invocation bindings or identities.")
            values = []
            values = self._read_trace_call_immediates(arguments, edges, signature, _constant, values)
            layer = next((v['value'] for v in values if v['formal'] == specification['formal']), None)
            if layer is None or ('values' in specification and layer not in specification['values']):
                raise CodegenError('Nonuniform owner lacks a proven layer invocation value.')
            projected_roles = []
            for invocation_role in ('consumer', 'producer', 'auxiliary'):
                events = descriptor['pipeline_schedule'].get(invocation_role + '_events', ())
                projected = [e for e in events if e['kind'] == 'function_call' and e['call'] == call.call_id]
                if not projected:
                    continue
                if len(projected) != 1:
                    raise CodegenError('Nonuniform owner context has a repeated source invocation.')
                event = projected[0]
                projected_roles.append(invocation_role)
                actuals = event['argument_expressions']
                prefix = len(actuals) - len(signature)
                if (event.get('participation_active', 'True') not in ('True', True)
                        or event['callee'] != function or prefix < 0):
                    raise CodegenError('Nonuniform function invocation context is not supported.')
                for argument in arguments:
                    if argument.get('runtime_value_kind') != 'scalar':
                        continue
                    bound = next(v for v in values if v["formal"] == argument["buffer"])
                    expression = emit_scalar_immediate(
                        {"storage": "scalar", "scalar_dtype": bound["dtype"]}, str(bound["value"])
                    )
                    if actuals[prefix + signature.index(argument["name"])] != expression:
                        raise CodegenError("Nonuniform owner context changed during source ABI projection.")
            if role not in projected_roles:
                raise CodegenError('Nonuniform owner has no actual source invocation for its role.')
            context['invocations'].append({'call': call.call_id, 'callee': function,
                'layer': layer, 'formal_bindings': values, 'source_roles': projected_roles})

    def _read_trace_call_immediates(self, arguments, edges, signature, _constant, values):
        for argument in arguments:
            if argument.get('runtime_value_kind') != 'scalar':
                continue
            dtype = argument.get('scalar_dtype')
            if dtype not in {'int32', 'bool'} or argument['buffer'] not in edges:
                raise CodegenError('Nonuniform owner has an unbound scalar invocation context.')
            if argument['name'] not in signature:
                raise CodegenError('Nonuniform owner scalar formal is missing from its source ABI.')
            edge = edges[argument['buffer']]
            value = _constant(self.module, edge.actual)
            if not ((dtype == 'int32' and type(value) is int and -(1 << 31) <= value < (1 << 31))
                    or (dtype == 'bool' and type(value) is bool)):
                raise CodegenError('Nonuniform owner context is not an exact typed static scalar.')
            values.append({'formal': edge.formal, 'actual': edge.actual, 'value': value, 'dtype': dtype})
        return values

    def prove(self, function, role, event, descriptor):
        import ast
        from pathlib import Path

        from flagmega.compiler.core.codegen.triton.programs import call_render_registry as renderers
        from flagmega.compiler.core.codegen.triton.programs.trace_config import digest
        from flagmega.compiler.core.codegen.triton.tir_package import _kernel_source_event, _mesh_context

        if event['kind'] not in {'tir.kernel_call', 'kernel_call'} or 'trace_execution_domain' in event:
            raise CodegenError('Nonuniform caller lacks a checked leaf execution-domain proof.')
        raw = [c for c in self.bindings.get(function, {}).get('call_abi', {}).get('kernel_calls', ())
               if c['call'] == event['call']]
        prepared = [c for c in self.calls.get(function, ()) if c['call'] == event['call']]
        if len(raw) != 1 or len(prepared) != 1:
            raise CodegenError('Nonuniform caller has no exact raw/prepared identity.')
        raw, prepared = raw[0], prepared[0]
        helper = renderers._canonical_norm_stats_execution_active(raw, prepared)
        if helper is None:
            raise CodegenError('Nonuniform caller is not an eligible complete canonical NormStats owner.')
        fresh = next(c for c in renderers.prepare_kernel_calls(
            self.bindings[function]['call_abi']['kernel_calls'], function_name=function)
            if c['call'] == event['call'])
        checked = {'ordinal', 'call', 'symbol', 'family', 'variant', 'execution_kind', 'arguments', 'signature',
                   *renderers._norm_stats_call(raw)}
        if any(digest(prepared.get(key)) != digest(fresh[key]) for key in checked):
            raise CodegenError('Nonuniform owner raw/prepared source or arithmetic identity differs.')
        if (helper != fresh['writer_active'] or prepared['writer_active'] != fresh['writer_active']
                or prepared['participation_active'] != fresh['participation_active']):
            raise CodegenError('Nonuniform owner differs from recomputed normal preparation.')
        for name in ('call', 'family', 'variant', 'execution_kind', 'symbol', 'participation_active'):
            if event.get(name) != prepared[name]:
                raise CodegenError('Nonuniform owner projected event differs from its prepared call.')
        binding = self.bindings[function]
        signature = binding.get('signature', ())
        actuals = {name: name for name in signature}
        definitions = [d for d in descriptor['device_functions'] if d['function'] == function]
        if definitions and definitions[0].get('function_pool_abi') is not None:
            from flagmega.abi.memory.function_pool_abi import (
                OFFSET_TABLE,
                bank_row_strides,
                function_pool_aliases,
                plan_function_pool_abis,
            )
            from flagmega.ir import verify_buffer_plan
            pool_abis, tables = plan_function_pool_abis(self.bindings,
                bank_row_strides(self.module, verify_buffer_plan(self.module)), entry=self.module.entry)
            pool = pool_abis.get(function)
            if digest(pool) != digest(definitions[0]['function_pool_abi']):
                raise CodegenError('Nonuniform owner source aliases differ from the actual typed pool ABI.')
            actuals.update(function_pool_aliases(pool))
            if tables:
                actuals[OFFSET_TABLE] = OFFSET_TABLE
        projected = _kernel_source_event(
            prepared, actuals, {name: (name, 0) for name in signature}, [], (), memory_dependencies=()
        )
        hierarchy, levels, count, abis, placement, grid = _verify_trace_owner_mapping(
            ast, projected, event, raw, descriptor, _mesh_context
        )
        axis_bindings = []
        for axis, (extent, level) in enumerate(zip(hierarchy, levels, strict=True)):
            stride = prod(v for v, level in zip(hierarchy[axis + 1:], levels[axis + 1:], strict=True) if level == 'b')
            axis_bindings.append({'axis': axis, 'extent': extent, 'level': level,
                                  'source': 'CTA' if level == 'b' else 'static',
                                  'stride': stride if level == 'b' else 0,
                                  'static_coordinate': None if level == 'b' else 0})
        exclusive = {}
        for name, abi in zip(('input', 'result'), abis, strict=True):
            value = abi['distributed_type'].get('exclusive')
            pairs = [] if value is None else sorted(zip(value['axes'],
                value.get('owner_coordinates') or [0] * len(value['axes']), strict=True))
            exclusive[name] = {'axes': [axis for axis, _ in pairs],
                               'owner_coordinates': [owner for _, owner in pairs]}
        ctas = []
        for cta in range(count):
            coordinates = [(cta // axis['stride']) % axis['extent'] if axis['level'] == 'b' else 0
                           for axis in axis_bindings]
            writer = all(coordinates[i] == 0 for i, level in enumerate(levels) if level == 'b')
            owned = all(coordinates[axis] == owner for value in exclusive.values()
                        for axis, owner in zip(value['axes'], value['owner_coordinates'], strict=True))
            if writer and owned:
                ctas.append(cta)
        if not ctas:
            raise CodegenError('Nonuniform owner intersection has an empty execution domain.')
        context = self._invocation_context(function, role, descriptor,
                    [{'axis': i, 'level': level, 'value': 0} for i, level in enumerate(levels) if level != 'b'])
        return {'function': function, 'call': event['call'], 'role': role,
                'ctas': ctas, 'placement': placement,
                'grid_mapping': {'grid': list(grid), 'axis_bindings': axis_bindings},
                'exclusive': exclusive, 'invocation_context': context,
                'proof': {'helper_source_sha256': hashlib.sha256(Path(renderers.__file__).read_bytes()).hexdigest(),
                    'base_semantic_hash': self.module.semantic_hash, 'raw_call_sha256': digest(raw),
                    'prepared_call_sha256': digest(prepared), 'projected_event_sha256': digest(event),
                    'helper_predicate': helper, 'prepared_predicate': prepared['participation_active'],
                    'projected_predicate': event['participation_active']}}

    def add(self, proof, event, site_id):
        from flagmega.compiler.core.codegen.triton.programs.trace_config import digest

        key = {name: proof[name] for name in ('function', 'role', 'call')}
        key['kind'] = 'device_call_envelope'
        entry = {**proof, 'site_key': key, 'site_key_sha256': digest(key), 'site_id': site_id,
                 'record_mode': 'admission_only' if site_id is None else 'caller_pair'}
        identity = (proof['function'], proof['call'], proof['role'])
        if identity in self.entries:
            raise CodegenError('Duplicate nonuniform execution-domain identity.')
        self.entries[identity] = entry
        event['trace_execution_domain'] = entry['site_key_sha256']

    def attach(self, dictionary):
        if self.entries:
            dictionary['execution_domains'] = {'schema': 'flagmega.trace-execution-domains/v1',
                'entries': [self.entries[key] for key in sorted(self.entries)]}


def _verify_trace_owner_mapping(ast, projected, event, raw, descriptor, _mesh_context):
    from flagmega.compiler.core.codegen.triton.programs.trace_config import digest

    try:
        expected = ast.dump(ast.parse(projected['arguments'], mode='eval'), include_attributes=False)
        actual = ast.dump(ast.parse(event['arguments'], mode='eval'), include_attributes=False)
    except (SyntaxError, TypeError) as error:
        raise CodegenError('Nonuniform owner has invalid projected source arguments.') from error
    if actual != expected:
        raise CodegenError('Nonuniform owner projected arguments differ from its typed source call.')
    abis = [raw[section][0]['buffers'][0]['abi'] for section in ('inputs', 'outputs')]
    placement = deepcopy(abis[0]['distributed_type']['placement'])
    hierarchy = placement['hierarchy']
    levels = placement.get('hierarchy_levels') or 'b' * len(hierarchy)
    placement['hierarchy_levels'] = levels
    if (descriptor.get('distributed_entry') is not True or descriptor.get('dynamic_execution', False) is not False
            or type(descriptor.get('tasks_per_owner', 1)) is not int or descriptor.get('tasks_per_owner', 1) != 1):
        raise CodegenError('Nonuniform owner requires a static placement-to-grid mapping.')
    if any(level != 'b' and extent != 1 for extent, level in zip(hierarchy, levels, strict=True)):
        raise CodegenError('Nonuniform owner chip/node context is not statically bound.')
    expected_mesh = _mesh_context(placement)
    for name in ('grid_mesh', 'mesh_hierarchy', 'mesh_axis_names', 'mesh_levels',
                 'mesh_axis_sources', 'mesh_coordinate_strides'):
        if digest(descriptor.get(name)) != digest(expected_mesh[name]):
            raise CodegenError('Nonuniform owner placement differs from the actual grid/shard mapping.')
    count = prod(extent for extent, level in zip(hierarchy, levels, strict=True) if level == 'b')
    if not 0 < count <= 0x7fffffff:
        raise CodegenError('Nonuniform owner CTA grid is outside its native i32 domain.')
    grid = descriptor['grid']
    if (not isinstance(grid, (tuple, list)) or any(type(v) is not int for v in grid)
            or list(grid) != [count, 1, 1]):
        raise CodegenError('Nonuniform owner placement does not cover the actual CTA grid.')
    return hierarchy, levels, count, abis, placement, grid
