# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed boundary for the C550 ordinary pointer backend."""
import ast

from flagmega.errors import CodegenError
from .metax_dense_tasks import FLAG, WIDE_TASK_COUNT


def validate_wide_task_descriptor(descriptor):
    """Keep the renderer's physical task index and dense tile stride in agreement."""
    for entry in (descriptor, *descriptor.get('programs', ())):
        calls = entry.get('render_calls', ())
        tasks = entry.get('tasks_per_owner', 1)
        # Program namespaces may override context through mesh_context, but a
        # C550 row-task proof always describes the program itself.
        mesh = entry.get('mesh_context') or {}
        if ('tasks_per_owner' in mesh or 'render_calls' in mesh or type(tasks) is not int
                or tasks not in (1, WIDE_TASK_COUNT)):
            raise CodegenError('C550 ordinary entries require one or two tasks per owner.')
        wide = [call for call in calls if FLAG in call]
        if tasks == 1 and not wide:
            continue
        if (tasks == WIDE_TASK_COUNT and len(calls) == len(wide) == 1
                and wide[0].get('family') == 'dense_matmul'
                and wide[0].get('variant') == 'packed_k_major_gemv'
                and type(wide[0][FLAG]) is int and wide[0][FLAG] == tasks):
            continue
        raise CodegenError('C550 wide dense tasks require a matching two-task row GEMV.')


def validate_ordinary_descriptor(descriptor):
    validate_wide_task_descriptor(descriptor)
    if (descriptor.get('distributed_device_dptr') or descriptor.get('device_window_storage')
            or descriptor.get('host_tensor_descriptor_specs') or descriptor.get('pipeline_schedule')
            or descriptor.get('replicated_block_runtime_pool')):
        raise CodegenError('C550 ordinary kernels require local pointers without pipelines or remote storage.')
    launches = descriptor.get('kernels', ())
    if not launches and descriptor.get('distributed_entry'):
        raise CodegenError('C550 distributed placement requires an explicit ordinary program plan.')
    for launch in launches:
        if (launch.get('requires_grid_wide_sync') or launch.get('launch_recipe')
                or launch.get('depends_on') is not None or launch.get('maxnreg') is not None
                or launch.get('task_owner_partition')):
            raise CodegenError('C550 ordinary codegen rejects grid/device waits, dynamic launches and DAG streams.')
        if launch['num_warps'] not in (1, 2, 4):
            raise CodegenError('C550 ordinary launch exceeds the 64-lane wave geometry.')
    for program in descriptor.get('programs', ()):
        if program.get('pipeline_schedule') or program.get('scoped_entry_arguments'):
            raise CodegenError('C550 ordinary program has unsupported scoped storage or a pipeline.')
        if any(e.get('scope') in ('grid', 'device') or e.get('barrier_scope') in ('grid', 'device')
               for e in program.get('entry_events', ())):
            raise CodegenError('C550 ordinary program contains a cross-CTA rendezvous.')


def validate_ordinary_source(source):
    """Reject a template that still emits non-portable operations on this path."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name) and node.id in ('tle', 'grid_barrier', 'TensorDescriptor'):
            raise CodegenError(f'C550 ordinary template emits unsupported {node.id}.')
        if isinstance(node, ast.Attribute) and node.attr in (
                'make_tensor_descriptor', 'make_block_ptr', 'distributed_barrier', 'grid_barrier'):
            raise CodegenError(f'C550 ordinary template emits unsupported {node.attr}.')
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [node.module] if isinstance(node, ast.ImportFrom) else [n.name for n in node.names]
            if any(name and ('experimental.tle' in name or name.startswith('triton.flagmega')) for name in modules):
                raise CodegenError('C550 ordinary source has an unsupported template import.')
