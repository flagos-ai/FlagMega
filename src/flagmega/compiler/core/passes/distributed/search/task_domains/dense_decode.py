# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense single-token decode domain admission and cost profitability model."""

from dataclasses import replace
from functools import cache

from flagmega.compiler.core.passes.distributed.search.task_domains.types import _matrix_extents, _ordinary
from flagmega.ir import DType, TensorType, get_definition, logical_type
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.schemas.decode_geometry import is_exact_single_token
from flagmega.ir.schemas.execution_mesh import effective_execution_mesh, node_execution_mesh
from flagmega.ir.schemas.paged_attention_layout import ordinary_paged_attention_supported

_ORDINARY_DECODE_DTYPES = frozenset({DType.BFLOAT16, DType.FLOAT16})
_DENSE_TASK_FAMILIES = {"math.matmul": "dense_matmul"}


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
    return _dense_task_geometry_legal(
        lhs, rhs, result, transpose_b, (1 if is_exact_single_token(module) else None), implementations
    )


def _dense_task_geometry_legal(lhs, rhs, result, transpose_b, tokens, implementations):
    dtypes = _ORDINARY_DECODE_DTYPES | {DType.FLOAT32}
    if (not all(isinstance(value, TensorType) and value.dtype in dtypes
                and all(dim.is_fixed for dim in value.shape) for value in (lhs, rhs, result))
            or lhs.dtype != rhs.dtype or result.dtype not in (lhs.dtype, DType.FLOAT32)):
        return False
    source = _matrix_extents(lhs, known_rows=tokens)
    weight = _matrix_extents(rhs)
    output = _matrix_extents(result, known_rows=tokens)
    if weight is None:
        return False
    n, k = weight if transpose_b else weight[::-1]
    if source != (1, k) or output != (1, n):
        return False
    if lhs.dtype == DType.FLOAT32 and (n < 16 or k < 256):
        return False
    return k >= 64 and any(
        _zero_barrier(impl)
        and impl.contract.get("transpose_b", transpose_b) == transpose_b
        and impl.contract.get("required_input_dtype", lhs.dtype.value) == lhs.dtype.value
        and impl.contract.get("required_output_dtype", result.dtype.value) == result.dtype.value
        and (impl.contract.get("min_k") is None or k >= int(impl.contract["min_k"]))
        and (impl.contract.get("max_k") is None or k <= int(impl.contract["max_k"]))
        and (not impl.contract.get("requires_full_reduction_tiles") or k % impl.parameters["block_k"] == 0)
        and n >= impl.parameters["tile_n"]
        and (
            impl.contract.get("maximum_local_output_extent") is None
            or n <= int(impl.contract["maximum_local_output_extent"])
        )
        for impl in implementations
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
    local_cache: dict[str, bool] = {}

    def has_zero_barrier_family(family: str) -> bool:
        if family not in local_cache:
            local_cache[family] = any(
                _zero_barrier(impl) and capability.supports(impl.requires)
                for impl in catalog.find(family)
            )
        return local_cache[family]

    dense = {
        op: tuple(impl for impl in catalog.find(family, input_kind="logical", supports_task_launch_recipe=True)
                  if capability.supports(impl.requires))
        for op, family in _DENSE_TASK_FAMILIES.items()
    }
    if (
        not any(node.op in ("nn.greedy_sample", "nn.embedding") for node in module.nodes)
        and module.metadata.get("scope") != "text-decoder"
    ):
        return False
    if module.metadata.get("layer") is not None:
        return False
    low_precision = False
    for node in module.nodes:
        definition = get_definition(node.op)
        if definition is not None and definition.blocks_ordinary_dense_decode:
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
        elif definition is not None and definition.ordinary_local_family is not None:
            if not has_zero_barrier_family(definition.ordinary_local_family) or (
                node.op == "nn.paged_attention" and not ordinary_paged_attention_supported(node, module)
            ):
                return False
    return low_precision


def _decode_launch_count(compute):
    return sum(2 if node.op in ("nn.paged_attention", "nn.greedy_sample") else 1 for node in compute)


def _packable_bf16_weights(node, module, n_lane, k_lane):
    if node.op != "math.matmul":
        return
    transpose_b = node.attrs.get("transpose_b", False)
    value = node.inputs[1]
    tensor = logical_type(module.node_map[value].type)
    shape = _matrix_extents(tensor)
    if shape is None or tensor.dtype != DType.BFLOAT16:
        return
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
    hardware = getattr(target, "hardware", None)
    thresholds = hardware.policy_thresholds if hardware is not None else None
    launch_amort = float(getattr(thresholds, "ordinary_launch_amortization", 0.15))
    weight_overhead = float(getattr(thresholds, "ordinary_weight_stream_overhead", 0.22))
    wave_drain = float(getattr(thresholds, "ordinary_wave_drain_factor", 0.8))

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
    ordinary = (
        launches * launch_amort * topology.ordinary_launch_cycles
        + tail_bytes / costs.chip_global_read_bytes_per_cycle
    )
    if any(function.attrs.get("reusable") is True for function in module.functions):
        compute = (node for node in module.nodes if node.op.startswith(("math.", "nn.", "ftt.")))
        ordinary += _decode_launch_count(compute) * topology.ordinary_launch_cycles
    if packable_bf16_weight_bytes:
        ordinary += (
            weight_overhead * packable_bf16_weight_bytes / costs.chip_global_read_bytes_per_cycle
            + launches * wave_drain * topology.ordinary_launch_cycles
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

    nodes = tuple(
        _ordinary(node, dynamic=True) if node.op in _DENSE_TASK_FAMILIES and node_execution_mesh(node) is None else node
        for node in module.nodes
    )
    metadata = {**module.metadata, "single_gpu_ordinary_decode": True}
    return replace(module, nodes=nodes, metadata=metadata)
