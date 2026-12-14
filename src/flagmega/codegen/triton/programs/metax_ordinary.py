# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed boundary for the C550 ordinary pointer backend."""
import ast

from flagmega.errors import CodegenError
from flagmega.codegen.triton.programs.metax_dense_tasks import FLAG, WIDE_TASK_COUNT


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
        if launch['num_warps'] not in (1, 2, 4, 8):
            raise CodegenError('C550 ordinary launch exceeds the 64-lane wave geometry.')
    for program in descriptor.get('programs', ()):
        if program.get('pipeline_schedule') or program.get('scoped_entry_arguments'):
            raise CodegenError('C550 ordinary program has unsupported scoped storage or a pipeline.')
        if any(e.get('scope') in ('grid', 'device') or e.get('barrier_scope') in ('grid', 'device')
               for e in program.get('entry_events', ())):
            raise CodegenError('C550 ordinary program contains a cross-CTA rendezvous.')


def validate_rendered_kernel_calls(source, render_calls, *, program_symbol):
    """Require every selected TIR call to have a non-empty rendered body.

    Registry membership and a generated ``def`` are insufficient: a Jinja
    branch/filter miss can leave an otherwise valid-looking kernel stub. Check
    the finalized source that the compiler will package, for each isolated
    program namespace, before writing it to disk.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        raise CodegenError(f"Rendered Triton program {program_symbol!r} is not valid Python.") from error
    definitions = {node.name: node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    for call in render_calls:
        symbol = call.get("symbol")
        if not isinstance(symbol, str) or not symbol.isidentifier():
            raise CodegenError(f"Selected TIR call in {program_symbol!r} has no valid rendered symbol.")
        # Phase-lowered calls preserve their selected base symbol while
        # rendering one or more concrete ``__<phase>`` functions (e.g.
        # greedy-sample partials/finalize). Match that documented delimiter,
        # not an arbitrary textual prefix.
        matched = [node for name, node in definitions.items() if name == symbol or name.startswith(symbol + "__")]
        if not matched:
            raise CodegenError(f"Selected TIR call {symbol!r} in {program_symbol!r} has no rendered function.")
        for node in matched:
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                body = body[1:]
            if not body or any(isinstance(statement, ast.Pass) for statement in body):
                raise CodegenError(f"Selected TIR call {node.name!r} in {program_symbol!r} has an empty rendered body.")
            if not any(not (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)
                            and isinstance(statement.value.value, str)) for statement in body):
                raise CodegenError(f"Selected TIR call {node.name!r} in {program_symbol!r} has no executable statements.")


_TLE_MODULES = {"triton.experimental.tle", "triton.experimental.tle.language"}
_TLE_MEMBERS = {
    "extract_tile", "insert_tile", "gpu.alloc", "gpu.copy", "gpu.local_ptr",
    "gpu.swizzled_shared_layout", "gpu.BlockEncoding", "gpu.set_layout",
    "gpu.smem", "gpu.local", "gpu.memory_space",
}
_TLE_FORBIDDEN = {
    "wgmma", "warp_specialize", "alloc_barrier", "barrier_arrive", "barrier_wait",
    "grid_barrier", "distributed_barrier", "pipe", "remote", "dsa", "make_tensor_view",
    "TensorDescriptor", "make_tensor_descriptor", "make_block_ptr",
}


def _attribute_path(node):
    if isinstance(node, ast.Name):
        return (node.id,)
    if isinstance(node, ast.Attribute):
        root = _attribute_path(node.value)
        if root:
            return (*root, node.attr)
    return ()


def _validate_tle_source(tree):
    # Only a direct symbol reference may select an intrinsic or layout helper.
    # Reject escaped namespaces, wildcard imports and dynamic attribute lookup.
    aliases = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        for item in node.names:
            module = item.name if isinstance(node, ast.Import) else node.module or ""
            if (node.level if isinstance(node, ast.ImportFrom) else 0) or "triton.flagmega" in module:
                raise CodegenError("C550 TLE source contains an unsupported template import.")
            if item.name == "*" or _TLE_FORBIDDEN.intersection((*module.split("."), item.name)):
                raise CodegenError(f"C550 TLE source cannot import {item.name!r} from {module!r}.")
            tle_import = module in _TLE_MODULES
            if "experimental" in module.split(".") and not tle_import:
                raise CodegenError(f"C550 TLE source cannot import {module!r}.")
            if isinstance(node, ast.ImportFrom) and (module, item.name) in {
                ("triton", "experimental"), ("triton.experimental", "tle")
            }:
                raise CodegenError("Import the supported TLE module directly.")
            if not tle_import:
                continue
            member = "" if isinstance(node, ast.Import) else item.name
            name = item.asname or item.name
            if (not member and item.asname is None) or (member and member not in {*_TLE_MEMBERS, "gpu"}):
                raise CodegenError(f"C550 TLE source cannot import {item.name!r}.")
            if name in aliases and aliases[name] != member:
                raise CodegenError(f"C550 TLE source rebinds TLE alias {name!r}.")
            aliases[name] = member

    attribute_values = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    attribute_tokens = {"experimental", "flagmega", "__dict__", "__getattribute__"}
    dynamic_names = {"getattr", "setattr", "vars", "globals", "locals", "eval", "exec", "__import__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in dynamic_names | _TLE_FORBIDDEN:
            raise CodegenError(f"C550 TLE source emits unsupported {node.id!r}.")
        if isinstance(node, ast.Attribute) and node.attr in attribute_tokens | _TLE_FORBIDDEN:
            raise CodegenError(f"C550 TLE source emits unsupported {node.attr!r}.")
        path = _attribute_path(node)
        if not path or path[0] not in aliases:
            continue
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            raise CodegenError(f"C550 TLE source may not modify {'.'.join(path)!r}.")
        member = ".".join(part for part in (aliases[path[0]], *path[1:]) if part)
        if member in _TLE_MEMBERS:
            continue
        if member in {"", "gpu"} and id(node) in attribute_values:
            continue
        raise CodegenError(f"C550 TLE source emits unsupported TLE member {'.'.join(path)!r}.")


def validate_ordinary_source(source, *, codegen_backend="triton"):
    """Enforce the selected C550 template's allowed device primitives."""
    tree = ast.parse(source)
    if codegen_backend == "triton-tle":
        _validate_tle_source(tree)
        return
    if codegen_backend != "triton":
        raise CodegenError(f"Unknown ordinary C550 codegen backend {codegen_backend!r}.")
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in ('tle', 'grid_barrier', 'TensorDescriptor'):
            raise CodegenError(f'C550 ordinary template emits unsupported {node.id}.')
        if isinstance(node, ast.Attribute) and node.attr in (
                'make_tensor_descriptor', 'make_block_ptr', 'distributed_barrier', 'grid_barrier'):
            raise CodegenError(f'C550 ordinary template emits unsupported {node.attr}.')
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [node.module] if isinstance(node, ast.ImportFrom) else [n.name for n in node.names]
            if any(name and ('experimental.tle' in name or name.startswith('triton.flagmega')) for name in modules):
                raise CodegenError('C550 ordinary source has an unsupported template import.')
