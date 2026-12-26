# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Runtime storage bindings."""

from __future__ import annotations

import keyword
import re

from flagmega.abi.memory.pool_abi import block_scope_stride, is_runtime_pool_space, memory_scope_count
from flagmega.abi.package.dim_format import emit_dimension, emit_logical
from flagmega.errors import CodegenError
from flagmega.ir import IRModule
from flagmega.ir.types.dim_expr import Dimension, iter_dim_vars
from flagmega.ir.types.distributed_storage import DistributedBufferStorageKind
from flagmega.ir.types.distributed_type import launch_chip_count
from flagmega.ir.types.logical_expr import LogicalExpr


def _bind_runtime_pools(module, plan, name, used_storages, pool_names):
    pools: list[dict[str, object]] = []
    ordered_spaces = sorted(
        enumerate(plan.memory_spaces),
        key=lambda value: (
            0 if value[1].allocation_scope.value == "module" else 1,
            value[0],
        ),
    )
    for _, space in ordered_spaces:
        storage = space.name
        if storage not in used_storages or not _is_runtime_pool_storage(plan, storage):
            continue
        bank_root = plan.expert_bank.roots.get(storage) if plan.expert_bank is not None else None
        scope_nbytes = (
            plan.rdata_bytes
            if storage == "rdata"
            else plan.function_memory_space_bytes(name, storage)
        )
        physical_scope_count = memory_scope_count(module, space.sharing_scope)
        if storage != "rdata" and physical_scope_count != 1 and name == module.entry:
            scope_nbytes = block_scope_stride(module, space.sharing_scope, scope_nbytes)
        scope_count = physical_scope_count if name == module.entry else 1
        pool_name = pool_names[storage]
        fn_pool = plan.function_map[name].memory_pool_map.get(storage)
        pool = {
            "name": pool_name,
            "storage": storage,
            "nbytes": scope_nbytes * scope_count,
        }
        if fn_pool is not None and fn_pool.affine is not None and physical_scope_count == 1:
            pool["affine"] = fn_pool.affine.to_data()
        if bank_root is not None:
            pool["expert_bank"] = bank_root.to_data()
        if storage == "rdata":
            chip_sharded = any(
                buffer.storage == "rdata"
                and buffer.distributed_storage_kind
                is DistributedBufferStorageKind.COMPACT_PER_CHIP
                for buffer in plan.buffers
            )
            pool["chip_sharded"] = chip_sharded
            pool["chip_count"] = launch_chip_count(module) if chip_sharded else 1
            pool["segment_nbytes"] = scope_nbytes
        if physical_scope_count != 1:
            pool.update({
                "scope": space.sharing_scope.value,
                "scope_nbytes": scope_nbytes,
                "scope_count": scope_count,
                # This is an ABI strategy, not a generated-source variable.
                # Codegen lowers it through a noinline scope-base helper so the
                # physical program id cannot become a common SSA root for all
                # logical shard coordinates in a large inlined call graph.
                "scope_index": "program_id_x",
                "scope_local": name != module.entry,
            })
        pools.append(pool)
    return pools


def _bind_call_buffers(module, plan, name, call_abi, pool_by_storage, argument_by_physical):
    for call in call_abi["kernel_calls"]:
        for parameter in (
            *call["inputs"],
            *call["outputs"],
            *call["workspaces"],
        ):
            for binding in parameter["buffers"]:
                if name != module.entry:
                    _make_pool_abi_scope_local(plan, binding["abi"])
                abi = binding["abi"]
                argument, value_kind = _resolve_runtime_root(
                    module,
                    plan,
                    abi,
                    str(binding["actual"]),
                    pool_by_storage,
                    argument_by_physical,
                )
                if argument is None:
                    raise CodegenError(
                        f"Function @{name} call {call['call']!r} buffer "
                        f"{binding['actual']!r} has no runtime storage root."
                    )
                binding["runtime_argument"] = argument
                binding["runtime_value_kind"] = value_kind
                address_arguments = _bind_view_offset(module, plan, abi, pool_by_storage, argument_by_physical)
                if address_arguments:
                    binding["address_arguments"] = address_arguments

    for binding in call_abi.get('loop_buffers', {}).values():
        abi = binding['abi']
        if name != module.entry:
            _make_pool_abi_scope_local(plan, abi)
        argument, value_kind = _resolve_runtime_root(
            module, plan, abi, binding["actual"], pool_by_storage, argument_by_physical
        )
        if argument is None:
            raise CodegenError(f"Loop buffer {binding['actual']!r} has no runtime storage root.")
        binding['runtime_argument'] = argument
        binding['runtime_value_kind'] = value_kind
        _bind_view_offset(module, plan, abi, pool_by_storage, argument_by_physical)

    for event in call_abi["events"]:
        if event["kind"] != "function_call":
            continue
        for edge in (*event["arguments"], *event["results"]):
            if name != module.entry:
                _make_pool_abi_scope_local(plan, edge["actual_abi"])
                _make_pool_abi_scope_local(plan, edge["formal_abi"])
            actual_abi = edge["actual_abi"]
            argument, value_kind = _resolve_runtime_root(
                module,
                plan,
                actual_abi,
                str(edge["actual"]),
                pool_by_storage,
                argument_by_physical,
            )
            if argument is None:
                raise CodegenError(
                    f"Function @{name} nested call {event['call']!r} actual "
                    f"buffer {edge['actual']!r} has no runtime storage root."
                )
            edge["actual_runtime_argument"] = argument
            edge["actual_runtime_value_kind"] = value_kind
            _bind_view_offset(module, plan, actual_abi, pool_by_storage, argument_by_physical)
        for frame in event["memory_pools"]:
            frame["runtime_argument"] = pool_by_storage[
                str(frame["memory_space"])
            ]


def _make_pool_abi_scope_local(plan, abi: dict[str, object]) -> None:
    space = plan.memory_space_map.get(str(abi.get("memory_space", "")))
    if space is None or space.sharing_scope.value != "block":
        return
    abi.pop("pool_scope_stride_bytes", None)
    abi.pop("pool_scope_index", None)
    abi["pool_scope_count"] = 1
    abi["pool_scope_local"] = True


def _bind_view_offset(module, plan, abi, pools, arguments):
    encoded = abi.get("view_byte_offset")
    if encoded is None:
        return ()
    expressions = {}
    dependencies = []
    for symbol, buffer_id in abi.get("offset_bindings", {}).items():
        buffer = plan.buffer_map[buffer_id]
        if buffer.storage != "scalar":
            raise CodegenError("A view offset must reference scalar SSA storage.")
        argument, kind = _resolve_runtime_root(module, plan,
                                               {"storage": buffer.storage, "physical_buffer": buffer.physical_id},
                                               buffer_id, pools, arguments)
        if argument is None:
            raise CodegenError(f"View offset {symbol!r} has no runtime scalar binding.")
        # Promote before multiplication: a valid byte span can exceed int32
        # even when its runtime index and shape extents fit in int32.
        expressions[symbol] = (f"tl.full((), {argument}, tl.int64)"
                               if kind == "immediate" else f"({argument}).to(tl.int64)")
        if kind != "immediate" and argument not in dependencies:
            dependencies.append(argument)
    abi["view_byte_offset_expression"] = emit_dimension(Dimension.from_data(encoded), symbols=expressions)
    return tuple(dependencies)


def _is_runtime_pool_storage(plan, storage: str) -> bool:
    space = plan.memory_space_map.get(storage)
    return bool(
        space is not None
        and is_runtime_pool_space(space)
    )


def _resolve_runtime_root(
    module: IRModule,
    plan,
    abi: dict[str, object],
    buffer_id: str,
    pool_by_storage: dict[str, str],
    argument_by_physical: dict[str, str],
) -> tuple[str | None, str]:
    storage = str(abi["storage"])
    if storage in pool_by_storage:
        return pool_by_storage[storage], "pointer"
    argument = argument_by_physical.get(str(abi["physical_buffer"]))
    if argument is not None:
        return argument, "pointer" if storage != "scalar" else "scalar"
    if storage == "scalar":
        return _scalar_immediate(module, plan, buffer_id), "immediate"
    return None, "pointer"


def _scalar_immediate(module: IRModule, plan, buffer_id: str) -> str:
    from flagmega.abi.package.runtime_binding import _dimension_symbols, _loop_induction_variable, _owning_region

    seen: set[str] = set()
    current = buffer_id
    while current not in seen:
        seen.add(current)
        try:
            buffer = plan.buffer_map[current]
        except KeyError as error:
            raise CodegenError(
                f"Scalar runtime binding references unknown buffer {current!r}."
            ) from error
        node = module.node_map.get(str(buffer.source_node or current))
        if node is not None and node.op in {
            "builtin.scalar_const",
            "tir.scalar_const",
        }:
            return repr(node.attrs["value"])
        loop_variable = _loop_induction_variable(module, str(buffer.source_node or current))
        if loop_variable is not None:
            # A loop's induction value is live only inside the loop, where the
            # generated source binds it as the loop variable.
            return loop_variable
        if node is not None and node.op == "shapes.dim_as_tensor":
            # A dimension/logical expression is emitted in place; its symbols
            # are the enclosing loop variables, which the loop source binds.
            expression = node.attrs["expression"]
            # A scalar immediate has no owning function recorded, so find
            # the loop body that contains this node instead.
            symbols = _dimension_symbols(
                module, expression, _owning_region(module, node.id))
            if isinstance(expression, LogicalExpr):
                return emit_logical(expression, symbols=symbols)
            return emit_dimension(expression, symbols=symbols)
        if buffer.alias_of is None:
            break
        current = buffer.alias_of
    raise CodegenError(
        f"Scalar buffer {buffer_id!r} is neither a function argument nor a "
        "compile-time scalar constant."
    )


# Names every generated function body or module already binds. Runtime
# arguments become the parameters of the entry and call functions, so an
# argument spelled like one of these would rebind or shadow it: the mesh
# coordinates the shared prologue assigns in every Triton and C++ function,
# the modules Triton sources import, and the C++ templates' ftt_ locals.
# Argument names are lowercase, so uppercase module constants cannot collide,
# and leading underscores are stripped, so _flagmega_ locals cannot either.
# tests/codegen/triton/test_reserved_argument_names.py checks this set
# against the prologue and import templates.
_GENERATED_CODE_NAMES = frozenset({
    "shard_x", "shard_y", "shard_index", "block_index",
    "triton", "tl", "tle", "gpu", "sme", "libdevice",
    # Helpers the IQ4/Q8 kernel templates import into the generated module.
    "accumulate_prefetched_group", "batch_partial_store", "batch_typed_reduce", "column_layout", "packets",
    "packets_cached_tables", "q8_quantize_lanes", "router_four_rows_k256", "router_row_k256",
    "screened_argmax", "transport_t3", "typed_reduce",
    "vector_group",
    "combine_compact_m8", "gather_cold_compact_m8", "grouped_project_compact_m8", "hc8_up_tc_m8",
    "hc8_down_inject_m8", "hc8_inject_norm_q8_m8", "hc8_up_collapse_m8",
    "q6_k_dp4a_m8", "q6_k_q8_1_prepare_m8", "quantize_activated_m8", "route_compact_plan_m8",
    "gated_residual_inject", "iq4_swiglu_rows", "routed_down", "routed_down_v4",
    "routed_gate_up_v2", "routed_gate_up_v3", "routed_gate_up_v4",
})
# The same names are parameters of generated C++ functions, where a C++
# keyword or alternative token is not a valid parameter name.
_CPP_KEYWORDS = frozenset({
    "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor", "bool", "break", "case", "catch",
    "char", "char8_t", "char16_t", "char32_t", "class", "compl", "concept", "const", "consteval", "constexpr",
    "constinit", "const_cast", "continue", "co_await", "co_return", "co_yield", "decltype", "default", "delete",
    "do", "double", "dynamic_cast", "else", "enum", "explicit", "export", "extern", "false", "float", "for",
    "friend", "goto", "if", "inline", "int", "long", "mutable", "namespace", "new", "noexcept", "not", "not_eq",
    "nullptr", "operator", "or", "or_eq", "private", "protected", "public", "register", "reinterpret_cast",
    "requires", "return", "short", "signed", "sizeof", "static", "static_assert", "static_cast", "struct",
    "switch", "template", "this", "thread_local", "throw", "true", "try", "typedef", "typeid", "typename",
    "union", "unsigned", "using", "virtual", "void", "volatile", "wchar_t", "while", "xor", "xor_eq",
})
_RESERVED_ARGUMENT_NAMES = _GENERATED_CODE_NAMES | _CPP_KEYWORDS
_RESERVED_ARGUMENT_PATTERN = re.compile(r"shard_coord[0-9]+|ftt_[a-z0-9_]*")


def _reserved_argument_name(value: str) -> bool:
    from flagmega.abi.package.provider import provider_reserved_arguments

    return (value in _RESERVED_ARGUMENT_NAMES or value in provider_reserved_arguments()
            or _RESERVED_ARGUMENT_PATTERN.fullmatch(value) is not None)


def _argument_stem(value: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9_]+", "_", value).strip("_").lower()
    return stem or "argument"


def _moved_stem(stem: str, generated: frozenset[str] = frozenset()) -> str | None:
    """The spelling a name must move to when generated code binds or forbids it."""
    if stem[0].isdigit() or keyword.iskeyword(stem) or _reserved_argument_name(stem) or stem in generated:
        return f"argument_{stem}"
    return None


def _external_argument_candidates(
    plan, function_name: str
) -> list[tuple[tuple[str, str, int], str, tuple[str, str]]]:
    """Each buffer of a function that gets its own runtime argument, with the spelling it asks for.

    The third element is the buffer's element type and storage, which is what
    decides the C++ parameter type: two arguments may share a name only if it
    matches.

    Pool storage has no argument of its own and a buffer aliasing an earlier
    one shares that one's argument, so neither appears here.
    """
    function_plan = plan.function_map[function_name]
    seen_physical: set[str] = set()
    candidates: list[tuple[tuple[str, str, int], str, tuple[str, str]]] = []
    for role, entries in (("parameter", function_plan.parameters), ("result", function_plan.outputs)):
        for value, buffer_ids in entries:
            for index, buffer_id in enumerate(buffer_ids):
                buffer = plan.buffer_map[buffer_id]
                if _is_runtime_pool_storage(plan, buffer.storage) or buffer.physical_id in seen_physical:
                    continue
                seen_physical.add(buffer.physical_id)
                suffix = buffer.field or (str(index) if len(buffer_ids) > 1 else "")
                candidates.append((
                    (role, value, index),
                    _argument_stem("_".join(p for p in (value, suffix) if p)),
                    (str(buffer.dtype.value), str(buffer.storage)),
                ))
    return candidates


def _package_argument_names(
    plan,
) -> tuple[dict[str, dict[tuple[str, str, int], str]], dict[str, str]]:
    """Assign every function's runtime-argument and pool names in one pass.

    The C++ backend keeps one parameter type per argument name across the whole
    package, so a name an argument is moved to -- by the reserved-name prefix or
    by a collision suffix -- has to be unique package-wide, not just within its
    own function. A name that needs no move keeps its spelling, and several
    functions may share it. Names that move are assigned afterwards, so they
    can only land on a name nothing else uses.

    A runtime pool is an argument too, and its type (a byte pointer) differs
    from an external's, so each pool storage gets one package-wide name. That
    name is the storage's own: kernel templates, the paged-attention mesh
    validator and the IQ4 call-graph entry read the pool as `workspace` or
    `rdata` literally. An external spelled like a pool storage therefore moves
    out of its way, as `tl` does, rather than pushing the pool to a suffix.
    """
    from flagmega.abi.package.runtime_binding import DEVICE_CONTEXT_ARGUMENTS, _buffer_logical_shape

    taken = {"device_dptr", *DEVICE_CONTEXT_ARGUMENTS}
    dim_names = frozenset(
        f"dim_{variable.symbol}"
        for buffer in plan.buffers
        for axis in _buffer_logical_shape(buffer)
        for variable in iter_dim_vars(axis)
    )
    taken.update(dim_names)
    pool_stems = dim_names | frozenset(
        _argument_stem(storage) for storage in plan.memory_space_map if _is_runtime_pool_storage(plan, storage))
    names: dict[str, dict[tuple[str, str, int], str]] = {}
    pending: list[tuple[str, tuple[str, str, int], str]] = []
    # What each kept spelling stands for. Functions share a spelling only when
    # it stands for the same element type and storage; a name that differs only
    # in case (`x` and `X`) lowercases to the same spelling at another type.
    owner: dict[str, tuple[str, str]] = {}
    for function_name in plan.function_map:
        kept = names[function_name] = {}
        used: set[str] = set()
        for key, stem, signature in _external_argument_candidates(plan, function_name):
            if (_moved_stem(stem, pool_stems) is None and stem not in used
                    and stem not in {"device_dptr", *DEVICE_CONTEXT_ARGUMENTS}
                    and owner.setdefault(stem, signature) == signature):
                kept[key] = stem
                used.add(stem)
                taken.add(stem)
            else:
                pending.append((function_name, key, stem))
    for function_name, key, stem in pending:
        base = _moved_stem(stem, pool_stems) or stem
        result, ordinal = base, 1
        while result in taken:
            result = f"{base}_{ordinal}"
            ordinal += 1
        taken.add(result)
        names[function_name][key] = result
    pools: dict[str, str] = {}
    for storage in sorted(plan.memory_space_map):
        if not _is_runtime_pool_storage(plan, storage):
            continue
        base = _argument_stem(storage)
        base = _moved_stem(base, dim_names) or base
        result, ordinal = base, 1
        while result in taken:
            result = f"{base}_{ordinal}"
            ordinal += 1
        taken.add(result)
        pools[storage] = result
    return names, pools
