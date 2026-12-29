# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton structured arguments."""

from flagmega.abi.memory.function_pool_abi import (
    CALL_RECORD,
    OFFSET_TABLE,
    ROW_INDEX,
    constant_binding_value,
    pool_parameter,
)
from flagmega.abi.package.runtime_binding import DEVICE_CONTEXT_ARGUMENTS, runtime_dimension_arguments
from flagmega.compiler.core.codegen.triton.programs.structured.bindings import _compose, _pointer
from flagmega.errors import CodegenError


class StructuredArguments:
    def edge_value(self, edge, environment, induction):
        kind, abi = edge['actual_runtime_value_kind'], edge['actual_abi']
        if edge['actual'] in induction:
            return dict(kind='immediate', dtype=edge['formal_abi']['scalar_dtype'], value=induction[edge['actual']])
        if kind == 'immediate':
            return dict(kind='immediate', dtype=edge['formal_abi']['scalar_dtype'],
                        value=constant_binding_value(self.module, edge['actual']))
        base = environment[edge['actual_runtime_argument']]
        if kind == 'scalar':
            return _compose(dict(kind='scalar_argument', source=edge['actual_runtime_argument'],
                                 dtype=edge['formal_abi']['scalar_dtype'], add=0), environment)
        if 'view_byte_offset' in abi:
            raise CodegenError('Structured entries require a typed root-addressable view offset.')
        linear = abi.get('pool_byte_offset_linear')
        linear_source = environment[f"dim_{linear['symbol']}"]['source'] if linear else None
        linear_stride = int(linear['stride_bytes']) if linear else 0
        return _pointer(base, abi['scalar_dtype'], int(abi.get('pool_byte_offset', 0)),
                        int(abi.get('pool_scope_stride_bytes', 0)),
                        linear_source=linear_source, linear_stride=linear_stride)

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
            linear = frame.get('offset_linear') if frame else None
            linear_source = environment[f"dim_{linear['symbol']}"]['source'] if linear else None
            linear_stride = int(linear['stride_bytes']) if linear else 0
            actuals[pool['name']] = _pointer(environment[parent_pool['name']], 'uint8',
                                             int(frame['offset']) if frame else 0, stride,
                                             linear_source=linear_source, linear_stride=linear_stride)
        for name in runtime_dimension_arguments(callee).values():
            actuals[name] = dict(environment[name])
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
