# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense decode."""

from dataclasses import replace
from functools import cache

from flagmega.ir import DType, TensorType, logical_type
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.schemas.decode_geometry import is_exact_single_token
from flagmega.ir.schemas.execution_mesh import effective_execution_mesh, node_execution_mesh
from flagmega.ir.schemas.paged_attention_layout import ordinary_paged_attention_supported
from flagmega.passes.distributed.search.task_domains.row_tasks import _matrix_extents
from flagmega.passes.distributed.search.task_domains.types import _ordinary

_ORDINARY_DECODE_DTYPES = frozenset({DType.BFLOAT16, DType.FLOAT16})


_DENSE_TASK_FAMILIES = {"math.matmul": "dense_matmul", "nn.dense_matmul_glu": "dense_matmul_glu"}


_LOCAL_FAMILIES = {
    "nn.paged_attention": "paged_attention_split",
    "nn.greedy_sample": "greedy_sample",
    "nn.rms_norm": "rms_norm",
    "nn.update_paged_attention_kv_cache": "update_paged_attention_kv_cache",
    "nn.update_paged_attention_kv_cache_pair": "update_paged_attention_kv_cache_pair",
}


def _zero_barrier(impl):
    return not impl.facts.get("internal_grid_barriers") and not {"grid_sync", "cooperative_grid"}.intersection(
        impl.requires
    )


def _dense_task_legal(node, module, implementations):
    if node.op not in _DENSE_TASK_FAMILIES or node.attrs.get("transpose_a") or node.attrs.get("round_product"):
        return False
    if node.attrs.get("reduction_order", "relaxed") != "relaxed":
        return False
    lhs, rhs, result = (logical_type(value) for value in (
        *(module.node_map[operand].type for operand in node.inputs[:2]), node.type))
    transpose_b = node.op != "math.matmul" or node.attrs.get("transpose_b", False)
    return _dense_task_geometry_legal(lhs, rhs, result, transpose_b, (1 if is_exact_single_token(module) else None),
                                      implementations)


def _dense_task_geometry_legal(lhs, rhs, result, transpose_b, tokens, implementations, *, logical_kn=False):
    dtypes = _ORDINARY_DECODE_DTYPES | {DType.FLOAT32}
    if (not all(isinstance(value, TensorType) and value.dtype in dtypes for value in (lhs, rhs, result))
            or lhs.dtype != rhs.dtype or result.dtype not in (lhs.dtype, DType.FLOAT32)):
        return False
    source = _matrix_extents(lhs, known_rows=tokens)
    weight = _matrix_extents(rhs)
    output = _matrix_extents(result, known_rows=tokens)
    if weight is None:
        return False
    n, k = weight if transpose_b and not logical_kn else weight[::-1]
    if source != (1, k) or output != (1, n):
        return False
    if lhs.dtype == DType.FLOAT32 and (n < 16 or k < 256):
        return False
    return k >= 64 and any(
        _zero_barrier(impl)
        and impl.contract.get("transpose_b", transpose_b) == transpose_b
        and impl.contract.get("required_input_dtype", lhs.dtype.value) == lhs.dtype.value
        and impl.contract.get("required_output_dtype", result.dtype.value) == result.dtype.value
        and (not impl.contract.get("requires_full_reduction_tiles") or k % impl.parameters["block_k"] == 0)
        and n >= impl.parameters["tile_n"]
        for impl in implementations
    )


def _is_transposed_qkv_weight(weight):
    return weight.op == "tensors.permute" and tuple(weight.attrs["axes"]) == (1, 0)


def _qkv_tasks_legal(node, module, implementations):
    lhs, *weights = (module.node_map[value] for value in node.inputs[:4])
    lhs_type = logical_type(lhs.type)
    if (lhs_type.dtype not in _ORDINARY_DECODE_DTYPES
            or node.attrs.get("reduction_order", "relaxed") != "relaxed"
            or node.attrs.get("native_compute_profile", "f32") != "f32"
            or any(module.node_map[value].op != "builtin.none" for value in node.inputs[4:])):
        return False
    return all(
        _dense_task_geometry_legal(
            lhs_type, logical_type(weight.type), logical_type(result),
            weight.op == "builtin.weight" or _is_transposed_qkv_weight(weight),
            (1 if is_exact_single_token(module) else None), implementations, logical_kn=True,
        )
        for weight, result in zip(weights, logical_type(node.type).fields, strict=True)
    )


def supports_ordinary_dense_decode(module, target):
    """Require a legal zero-barrier implementation across the decode graph."""
    placements = getattr(getattr(target, "options", None), "placements", ())
    if (not placements or any(placement.physical_level_size("c") * placement.physical_level_size("d") != 1
                              for placement in placements)
            or not is_exact_single_token(module)
            or module.metadata.get("kernel_program_kind") not in (None, "ordinary")):
        return False
    catalog = target.implementation_catalog()
    if catalog is None:
        return False
    capability = target.capability
    blocked_ops = {"math.block_scaled_matmul", "nn.gdn_recurrent_core", "nn.kda_recurrent_core",
                   "nn.gated_delta_state_step", "nn.dsa_paged_attention", "nn.dsa_paged_attention_gated"}
    local = {
        op: tuple(impl for impl in catalog.find(family)
                  if _zero_barrier(impl) and capability.supports(impl.requires))
        for op, family in _LOCAL_FAMILIES.items()
    }
    dense = {
        op: tuple(impl for impl in catalog.find(family, input_kind="logical", supports_task_launch_recipe=True)
                  if capability.supports(impl.requires))
        for op, family in _DENSE_TASK_FAMILIES.items()
    }
    # A single layer embedded in somebody else's decode entry does not
    # own the step-level graph or the final synchronization boundary.
    if (
        (not any((node.op == 'nn.greedy_sample' or node.op == 'nn.embedding' for node in module.nodes)))
        and (module.metadata.get('scope') != 'text-decoder')
    ):
        return False
    if module.metadata.get("layer") is not None:
        return False
    low_precision = False
    for node in module.nodes:
        if node.op in blocked_ops:
            return False
        if (node.op.startswith(("math.", "nn.", "ftt.", "tensors."))
                and node.metadata.get("kernel_program_kind") not in (None, "ordinary")):
            return False
        if node.op in dense:
            if effective_execution_mesh(module, node) is not None or not _dense_task_legal(
                node, module, dense[node.op]
            ):
                return False
            low_precision |= logical_type(module.node_map[node.inputs[0]].type).dtype in _ORDINARY_DECODE_DTYPES
        elif node.op in local:
            if not local[node.op] or (
                node.op == "nn.paged_attention" and not ordinary_paged_attention_supported(node, module)
            ):
                return False
        elif node.op == "nn.qkv_parallel_linear":
            if effective_execution_mesh(module, node) is not None or not _qkv_tasks_legal(
                node, module, dense["math.matmul"]
            ):
                return False
            low_precision = True
    return low_precision


def _decode_launch_count(compute):
    return sum(3 if node.op == "nn.qkv_parallel_linear" else
               2 if node.op in ("nn.paged_attention", "nn.greedy_sample") else 1 for node in compute)


def _packable_bf16_weights(node, module, n_lane, k_lane):
    if node.op == "nn.qkv_parallel_linear":
        weights, transpose_b = node.inputs[1:4], False
    elif node.op == "nn.dense_matmul_glu":
        weights, transpose_b = node.inputs[1:3], True
    elif node.op == "math.matmul":
        weights, transpose_b = node.inputs[1:2], node.attrs.get("transpose_b", False)
    else:
        return
    for value in weights:
        tensor = logical_type(module.node_map[value].type)
        shape = _matrix_extents(tensor)
        if shape is None or tensor.dtype != DType.BFLOAT16:
            continue
        n, k = shape if transpose_b else shape[::-1]
        if n % n_lane == 0 and k % k_lane == 0:
            yield value, n * k * DType.BFLOAT16.itemsize


def _decode_step_work(module, sm_count, *, tma_packing):
    """Account for each reachable function body at its actual call sites."""
    functions = module.function_map
    bodies = {name: function_nodes(module, function) for name, function in functions.items()}

    def constant_backed(value, bindings):
        node = module.node_map[value]
        while node.op in ("tensors.permute", "tensors.reshape"):
            node = module.node_map[node.inputs[0]]
        return node.id in bindings or node.op in {"builtin.weight", "builtin.const_asset"}

    @cache
    def invocation(name, bindings):
        barriers, launches, tail_bytes, weights = local_work[name]
        packed_bytes = sum(size for value, size in weights if constant_backed(value, bindings))
        for call in calls[name]:
            callee = functions[call.attrs["callee"]]
            callee_bindings = frozenset(
                parameter for parameter, argument in zip(callee.parameters, call.inputs, strict=True)
                if tma_packing and constant_backed(argument, bindings)
            )
            child_barriers, child_launches, child_tail, child_packed = invocation(callee.name, callee_bindings)
            barriers += child_barriers
            launches += child_launches
            tail_bytes += child_tail
            packed_bytes += child_packed
        return barriers, launches, tail_bytes, packed_bytes

    calls = {name: tuple(node for node in body if node.op == "builtin.call") for name, body in bodies.items()}
    local_work = {
        name: _decode_function_work(module, body, sm_count, tma_packing)
        for name, body in bodies.items()
    }
    return invocation(module.entry, frozenset())


def _decode_function_work(module, body, sm_count, tma_packing):
    compute = tuple(node for node in body if node.op.startswith(("math.", "nn.", "ftt.")))
    work = {node.id for node in compute}
    barriers = sum(any(operand in work for operand in node.inputs) for node in compute)
    # Count fused operators once. Only split the ordinary launch estimate
    # for operators that expand into separate tasks or phases.
    tail_bytes = sum(
        (-shape[0] % sm_count)
        * shape[1] * logical_type(module.node_map[node.inputs[1]].type).dtype.itemsize
        for node in compute if node.op in _DENSE_TASK_FAMILIES
        and (shape := _matrix_extents(module.node_map[node.inputs[1]].type)) is not None
    )
    weights = ()
    if tma_packing:
        weights = tuple(weight for node in compute for weight in _packable_bf16_weights(node, module, *tma_packing))
    return barriers, _decode_launch_count(compute), tail_bytes, weights


def ordinary_decode_is_profitable(module, target):
    topology = getattr(target.machine, "topology", None)
    costs = target.distributed_operation_cost_model()
    if topology is None or costs is None or costs.grid_synchronization_cycles <= 0:
        return False
    if target.options.placements[0].physical_level_size("b") == 1:
        return True
    tma_packing = None
    vector_bytes = target.options.packing_vector_bytes
    if (target.capability.supports_tma and target.capability.supports_mma_v3
            and vector_bytes % DType.BFLOAT16.itemsize == 0):
        n_lane = vector_bytes // DType.BFLOAT16.itemsize
        tma_packing = (n_lane, n_lane * target.options.packing_k_pack)
    barriers, launches, tail_bytes, packable_bf16_weight_bytes = _decode_step_work(
        module, topology.sm_count, tma_packing=tma_packing,
    )
    cooperative = barriers * costs.grid_synchronization_cycles
    ordinary = (launches * 0.15 * topology.ordinary_launch_cycles
                + tail_bytes / costs.chip_global_read_bytes_per_cycle)
    if any(function.attrs.get("reusable") is True for function in module.functions):
        compute = (node for node in module.nodes if node.op.startswith(("math.", "nn.", "ftt.")))
        ordinary += _decode_launch_count(compute) * topology.ordinary_launch_cycles
    if packable_bf16_weight_bytes:
        # A graph amortizes host submission. Each ordinary GPU launch still
        # drains its waves, and it streams weights without Hopper's packed
        # descriptor pipeline.
        ordinary += (
            0.22 * packable_bf16_weight_bytes / costs.chip_global_read_bytes_per_cycle
            + launches * 0.8 * topology.ordinary_launch_cycles
        )
    return ordinary < cooperative


def prepare_ordinary_decode(module, target):
    """Apply the target's execution-domain policy before vectorization."""
    policy = getattr(target, "execution_domain_policy", None)
    return module if policy is None else policy.prepare_ordinary_decode_graph(module)


def lower_ordinary_decode(module, *, admit):
    """Normalize an ordinary decode graph after the target admits its domain."""
    if (module.metadata.get("single_gpu_ordinary_decode")
            and (module.metadata.get("kernel_program_kind") not in (None, "ordinary")
                 or any(node.op == "nn.paged_attention" and not ordinary_paged_attention_supported(node, module)
                        for node in module.nodes))):
        metadata = dict(module.metadata)
        metadata.pop("single_gpu_ordinary_decode")
        return replace(module, metadata=metadata)
    if module.metadata.get("single_gpu_ordinary_decode") or not admit(module):
        return module

    from flagmega.rules import DataflowRewriter, RewriteResult, RewriteRule
    from flagmega.rules.neutral.helpers.utility import make_node

    def split_qkv(source, current):
        lhs, *weights = (current.node_map[value] for value in source.inputs[:4])
        lhs_dtype = logical_type(lhs.type).dtype
        output_dtype = DType(source.attrs["output_data_type"])
        nodes, outputs = [], []
        for role, weight in zip(("q", "k", "v"), weights, strict=True):
            prefix = f"{source.id}.{role}"
            transpose_b = _is_transposed_qkv_weight(weight)
            if transpose_b:
                weight = current.node_map[weight.inputs[0]]
            elif weight.op == "builtin.weight":
                weight = make_node("tensors.permute", f"{prefix}.weight", (weight,), {"axes": (1, 0)}, {})
                nodes.append(weight)
                transpose_b = True
            result = make_node("math.matmul", prefix, (lhs, weight), {
                "transpose_b": transpose_b, "output_data_type": lhs_dtype,
            }, {})
            result = _ordinary(result, dynamic=True)
            nodes.append(result)
            if output_dtype != lhs_dtype:
                result = make_node(
                    "tensors.cast", f"{prefix}.cast", (result,), {"dtype": output_dtype}, result.metadata,
                )
                nodes.append(result)
            outputs.append(result)
        return RewriteResult(make_node("builtin.tuple", source.id, outputs, {}, source.metadata), tuple(nodes))

    rule = RewriteRule("SplitOrdinaryQKV", lambda node, _module: node.op == "nn.qkv_parallel_linear",
                       split_qkv, root_ops=("nn.qkv_parallel_linear",))
    module = DataflowRewriter((rule,)).rewrite(module)
    nodes = tuple(
        _ordinary(node, dynamic=True) if node.op in _DENSE_TASK_FAMILIES and node_execution_mesh(node) is None else node
        for node in module.nodes
    )
    metadata = {**module.metadata, "single_gpu_ordinary_decode": True}
    return replace(module, nodes=nodes, metadata=metadata)
