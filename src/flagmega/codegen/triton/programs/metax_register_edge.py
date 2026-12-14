# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Use a register value for one private lhs edge in a grouped add/add chain."""
from flagmega.ir import verify_buffer_plan

FLAG = 'metax_add_register_edge'


def project_register_edge(module, name, program, launch):
    if module.metadata.get(FLAG) is not True or name == module.entry:
        return program, launch
    if program.get('pipeline_schedule') or launch.get('requires_grid_wide_sync') or launch['num_warps'] != 4:
        return program, launch
    events = program['entry_events']
    # At most one already-proven adjacent edge per region. Do not move or
    # remove any synchronization, including the now-redundant internal barrier.
    if len(events) < 3:
        return program, launch
    left, barrier, right = events[:3]
    if (left['kind'] != 'tir.kernel_call' or right['kind'] != 'tir.kernel_call'
            or barrier['kind'] != 'barrier' or barrier['scope'] != 'block'
            or tuple(barrier['hazards']) != ('WRITE->READ',) or len(barrier['ranges']) != 1
            or any(x.get('participation_active') != 'True' or x.get('trace_site') is not None for x in (left, right))):
        return program, launch
    calls = {v['symbol']: v for v in program['render_calls']}
    a, b = (calls[x['symbol']] for x in (left, right))
    if any(c['family'] != 'elementwise' or c['variant'] != 'add' or c['execution_kind'] != 'local_shard'
           or c['fusion_lines'] or c.get('task_launch_recipe') or c.get('output_type') != 'tl.float32'
           or not 0 < c['local_capacity'] <= c['tile'] for c in (a, b)):
        return program, launch
    if any(a[k] != b[k] for k in ('tile', 'local_capacity', 'active')):
        return program, launch
    if (a['result'] != b['lhs'] or a['result_offset'] != b['lhs_offset']
            or b['lhs_read_active'] != 'True' or b['lhs_scalar_type']):
        return program, launch
    if any(sum(e.get('symbol') == c['symbol'] for e in events) != 1 for c in (a,b)):
        return program, launch
    buffers = verify_buffer_plan(module)
    producer = module.node_map[a['call']]
    consumer = module.node_map[b['call']]
    src = buffers.buffer_map.get(producer.id)
    if (src is None or src.storage != 'workspace' or src.role != 'temporary' or src.field is not None
            or src.alias is not None or src.function != name or not producer.effect.is_pure or not consumer.effect.is_pure
            or consumer.inputs.count(producer.id) != 1
            or sum(n.inputs.count(producer.id) for n in module.nodes) != 1
            or any(producer.id in (*f.parameters, *f.outputs) for f in module.functions)
            or any(v.id != src.id and (v.physical_id == src.physical_id or
                                       v.alias is not None and v.alias.source == src.id) for v in buffers.buffers)):
        return program, launch
    # Bind exact physical argument IDs and scalar types, not merely equal-looking
    # text or SSA names. Keep all other operand mappings/stores unmodified.
    def bindings(call, group, formal):
        return [x['abi'] for p in call[group] if p['formal'] == formal for x in p['buffers']]
    dst, inp = bindings(a, 'outputs', 'result'), bindings(b, 'inputs', 'lhs')
    if (len(dst) != 1 or len(inp) != 1 or dst[0] != inp[0] or dst[0]['buffer'] != src.id
            or dst[0]['scalar_dtype'] != 'float32' or 'view_byte_offset' in dst[0]):
        return program, launch
    use = {a['symbol']: {'metax_reg_out': True}, b['symbol']: {'metax_reg_in': True}}
    program = {**program,
        'render_calls': [{**c, **use.get(c['symbol'], {})} for c in program['render_calls']],
        'entry_events': [{**left, 'metax_reg_out': True}, barrier,
                         {**right, 'arguments': right['arguments'] + ', _fm_live_value'}, *events[3:]],
    }
    return program, launch
