# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Lower declared loop value transfers through ordinary scalar-buffer ABIs."""
from flagmega.compiler.core.codegen.triton.families.bindings.common import _pointer, _scalar_local_domain
from flagmega.compiler.core.codegen.triton.layout.distributed import _distributed_unique_writer_active
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_local_scalar_offset, emit_scalar_immediate
from flagmega.compiler.core.codegen.triton.programs.loop_iv import resolve_source_immediate, resolve_source_view_abi
from flagmega.errors import CodegenError


def loop_copy(source, result, *, module=None, caller_binding=None, active_loop_vars=None):
    a = resolve_source_view_abi(module, caller_binding, source['abi'], active_loop_vars=active_loop_vars)
    b = resolve_source_view_abi(module, caller_binding, result['abi'], active_loop_vars=active_loop_vars)
    if any(a[key]!=b[key] for key in ('scalar_dtype','scalar_lane_shape','logical_shape','distributed_type')):
        raise CodegenError('Loop value copies require the fixed recurrence dtype/layout/owner interface.')
    domain=_scalar_local_domain(b,'_fm_loop_offsets')
    kind=b.get('distributed_type')
    placement=kind.get('placement',{}) if kind else {}
    levels=placement.get('hierarchy_levels','')
    replicas=tuple(axis for axis,level in enumerate(levels) if level in {'c','d'})
    result_pointer=_pointer({**result, 'abi': b})
    result_offset=emit_local_scalar_offset(b,domain['local_coordinates'],lane_coordinate=domain['lane_coordinate'])
    if source.get('runtime_value_kind') in {'scalar','immediate'}:
        if source['runtime_value_kind'] == 'immediate':
            immediate = resolve_source_immediate(
                module,
                caller_binding,
                str(source.get('actual', '')),
                str(source['runtime_argument']),
                active_loop_vars=active_loop_vars,
            )
            value = emit_scalar_immediate(a, immediate)
        else:
            value = source['runtime_argument']
        source_pointer=None
        source_offset=None
    else:
        value=None
        source_pointer=_pointer({**source, 'abi': a})
        source_offset=emit_local_scalar_offset(a,domain['local_coordinates'],lane_coordinate=domain['lane_coordinate'])
    return dict(kind='loop_copy',source=source_pointer,source_offset=source_offset,result=result_pointer,
                result_offset=result_offset,capacity=domain['capacity'],active=domain['active'],
                writer_active=_distributed_unique_writer_active(b,allow_redundant_axes=replicas),value=value,tile=256)
