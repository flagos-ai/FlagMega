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
        typed_root = abi.get('source_root_argument')
        base_name = str(typed_root or edge['actual_runtime_argument'])
        base = environment[base_name]
        if kind == 'scalar':
            return _compose(dict(kind='scalar_argument', source=base_name,
                                 dtype=edge['formal_abi']['scalar_dtype'], add=0), environment)
        if 'view_byte_offset' in abi:
            raise CodegenError('Structured entries require a typed root-addressable view offset.')
        linear = abi.get('pool_byte_offset_linear')
        itemsize = int(abi.get('scalar_itemsize', 1)) if typed_root else 1
        byte_offset = int(abi.get('pool_byte_offset', 0))
        scope_stride = int(abi.get('pool_scope_stride_bytes', 0))
        linear_stride = 0 if linear is None else int(linear['stride_bytes'])
        if typed_root and any(value % itemsize for value in (byte_offset, scope_stride, linear_stride)):
            raise CodegenError('Source-root call frame is not element aligned.')
        linear_source = environment[f"dim_{linear['symbol']}"]['source'] if linear else None
        # Program bindings and runtime projection keep physical offsets in
        # bytes. Source-root element arithmetic is emitted later, at the
        # source expression boundary.
        return _pointer(base, abi['scalar_dtype'], byte_offset,
                        scope_stride,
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
        typed_storages = {
            str(view['storage']) for view in callee.get('source_root_views', ())
        }
        for pool in callee['pools']:
            if str(pool['storage']) in typed_storages:
                continue
            frame = frames.get(pool['storage'])
            parent_pool = pools[pool['storage']]
            stride = int(parent_pool.get('scope_nbytes', 0)) if int(parent_pool.get('scope_count', 1)) > 1 else 0
            linear = frame.get('offset_linear') if frame else None
            linear_source = environment[f"dim_{linear['symbol']}"]['source'] if linear else None
            linear_stride = int(linear['stride_bytes']) if linear else 0
            actuals[pool['name']] = _pointer(environment[parent_pool['name']], 'uint8',
                                             int(frame['offset']) if frame else 0, stride,
                                             linear_source=linear_source, linear_stride=linear_stride)
        if callee.get("source_root_views"):
            from flagmega.abi.memory.source_roots import source_root_call_binding

            for view in callee["source_root_views"]:
                actuals[str(view["name"])] = _compose(
                    source_root_call_binding(parent, view, physical), environment,
                )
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
