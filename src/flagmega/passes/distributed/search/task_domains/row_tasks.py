# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Row tasks."""

from math import prod

from flagmega.ir import DType, TensorType, TupleType, VectorType, logical_type
from flagmega.ir.formats.block_formats import get_block_format_trait, iq4_schedule_supports_k, q5_v4_geometry_supports_k
from flagmega.ir.fusion.contracts import ELEMENTWISE_OP_NAMES
from flagmega.ir.schemas.decode_geometry import is_exact_single_token
from flagmega.passes.distributed.search.task_domains.types import _ROW_TASK_MODES, _row_task_mode


def _task_domain_beats_cooperative(weight_bytes, rows, tile_n, sm_waves, topology, cost_model,
                                  *, connected=False, isolated=False):
    waves = max(1, sm_waves // 2) if connected else sm_waves
    if rows < tile_n * waves and not (connected and tile_n == 2):
        return False
    bandwidth = cost_model.chip_global_read_bytes_per_cycle
    grid_sync = cost_model.grid_synchronization_cycles
    # The existing persistent region still pays its barrier after the cut.
    # Charge one additional ordinary launch and compare the two DRAM paths.
    coop_cycles = weight_bytes * 3.5 / bandwidth + grid_sync
    if connected:
        coop_cycles += grid_sync
    launch = 0 if isolated else topology.ordinary_launch_cycles
    task_cycles = weight_bytes * 1.15 / bandwidth + grid_sync + launch
    return coop_cycles > task_cycles


def _matrix_extents(value_type, *, known_rows=None):
    tensor = logical_type(value_type)
    if not isinstance(tensor, TensorType) or tensor.rank != 2 or not tensor.shape[1].is_fixed:
        return None
    rows, width = tensor.shape
    count = rows.fixed_value if rows.is_fixed else known_rows
    return (count, width.fixed_value) if type(count) is int else None


def _row_task_tile(implementation, node, rows, k, alignment=None):
    attrs = node.attrs
    encoding = attrs["weight_encoding"]
    if implementation.contract.get("weight_encoding") != encoding:
        return None
    params = implementation.parameters
    reduction_alignment = alignment(implementation, encoding) if alignment is not None else None
    if reduction_alignment is not None:
        if k % reduction_alignment:
            return None
    elif encoding == "IQ4_XS":
        if not params.get("iq4_xs_dp4a") or not iq4_schedule_supports_k(params, k):
            return None
    elif encoding == "Q5_K":
        if not any(params.get(key) for key in ("q5_k_dp4a", "q5_k_dp4a_v2", "q5_k_dp4a_v3", "q5_k_dp4a_v4")):
            return None
        if params.get("q5_k_dp4a_v2") and k % 512:
            return None
        if params.get("q5_k_dp4a_v3") and k not in (512, 2048):
            return None
        if params.get("q5_k_dp4a_v4") and not q5_v4_geometry_supports_k(params, k):
            return None
    elif encoding != "Q6_K" or not params.get("q6_k_dp4a") or k % 512:
        return None

    tile = params.get("dp4a_tile_n", 8)
    min_n = implementation.contract.get("min_n")
    max_n = implementation.contract.get("max_n")
    if (min_n is not None and rows < min_n) or (max_n is not None and rows > max_n):
        return None
    if rows <= tile or rows % tile:
        return None
    if node.op == "nn.interleaved_projection" and (k != 2048 or attrs["feature_shape"][-1] % tile):
        return None
    return tile


def _is_isolated_between_non_persistent(node, fixed_non_persistent_ids, consumers, exposed):
    activation = node.inputs[0]
    users = consumers[node.id]
    return (node.id not in exposed and activation in fixed_non_persistent_ids and bool(users)
            and all(user.id in fixed_non_persistent_ids for user in users))


def _select_row_tasks(
    node, module, implementations, topology, cost_model, sm_waves, *, connected=False, isolated=False, alignment=None
):
    if node.metadata.get("kernel_program_kind") not in (None, "ordinary"):
        return False
    attrs = node.attrs
    encoding = attrs.get("weight_encoding")
    trait = get_block_format_trait(encoding)
    if (trait is None or not _row_task_mode(attrs)
            or (attrs.get("weight_block_n"), attrs.get("weight_block_k")) != (1, trait.superblock_k)):
        return False
    activation, weight = (module.node_map[value].type for value in node.inputs[:2])
    activation_shape = _matrix_extents(activation, known_rows=(1 if is_exact_single_token(module) else None))
    weight_shape = _matrix_extents(weight)
    if activation_shape is None or weight_shape is None or logical_type(weight).dtype != DType.UINT8:
        return False
    tokens, k = activation_shape
    rows, row_bytes = weight_shape
    if tokens != 1 or k < 256 or k % 256 or not trait.supports_shape(rows, k) or row_bytes != trait.row_bytes(k):
        return False
    tiles = (tile for impl in implementations if (tile := _row_task_tile(impl, node, rows, k, alignment)) is not None)
    if not connected:
        tiles = (tile for tile in tiles if tile >= 4)
    return any(_task_domain_beats_cooperative(rows * row_bytes, rows, tile, sm_waves, topology, cost_model,
                                              connected=connected, isolated=isolated) for tile in tiles)


_QSA_EPILOGUES = ELEMENTWISE_OP_NAMES | {
    "nn.norm_stats",
    "nn.norm_apply",
    "nn.rope",
    "ftt.vectorized_rope",
    "tensors.reshape",
    "tensors.cast",
    "tensors.pack",
    "tensors.unpack",
    "tensors.bitcast",
    "builtin.get_item",
    "builtin.tuple",
}


def _scalar_elements(value):
    value = logical_type(value)
    if isinstance(value, TupleType):
        return sum(_scalar_elements(field) for field in value.fields)
    if not isinstance(value, TensorType) or any(not dim.is_fixed for dim in value.shape):
        return float("inf")
    lanes = value.dtype.lane_count if isinstance(value.dtype, VectorType) else 1
    return lanes * prod(dim.fixed_value for dim in value.shape)


def _qsa_domains(module, row_impls, catalog):
    """Find short projection tails ending at the indexer or its attention cache."""
    if not any(impl.facts.get("phased_qsa") for impl in catalog.find("qsa_indexer")):
        return set()
    by_id = module.node_map
    supported_updates = any(impl.variant == "decode_local" for impl in catalog.find("update_paged_attention_kv_cache"))
    ordinary = set()
    row_tiles = tuple(impl for impl in row_impls["math.block_scaled_matmul"]
                      if (impl.parameters.get("dp4a_tile_n"), impl.parameters.get("dp4a_warps")) == (4, 4)
                      and (impl.parameters.get("iq4_schedule") or impl.parameters.get("q5_k_dp4a_v4")))

    def open_domain(node):
        return (node.metadata.get("execution_mesh") is None
                and node.metadata.get("kernel_program_kind") in (None, "ordinary"))

    def projection_tail(node_id):
        node = by_id[node_id]
        if not open_domain(node):
            return set()
        if node.op == "math.matmul" and node.attrs.get("round_product"):
            return {node_id}
        if node.op == "math.block_scaled_matmul":
            x, w = (module.node_map[value].type for value in node.inputs[:2])
            x_shape, w_shape = _matrix_extents(x), _matrix_extents(w)
            if (
                x_shape is not None
                and w_shape is not None
                and x_shape[0] == 1
                and logical_type(x).dtype == DType.FLOAT32
                and logical_type(w).dtype == DType.UINT8
                and node.attrs.get("activation_quantization") == _ROW_TASK_MODES.get(node.attrs.get("weight_encoding"))
                and any(_row_task_tile(impl, node, w_shape[0], x_shape[1]) for impl in row_tiles)
            ):
                return {node_id}
        if node.op in _QSA_EPILOGUES and _scalar_elements(node.type) <= 1024:
            sources = set().union(*(projection_tail(value) for value in node.inputs))
            if sources:
                return sources | {node_id}
        return set()

    def add_cache_updates(value):
        node = by_id[value]
        while (supported_updates and node.op == "nn.update_paged_attention_kv_cache"
               and open_domain(node) and _scalar_elements(by_id[node.inputs[0]].type) <= 1024):
            slots = logical_type(by_id[node.inputs[0]].type)
            token_extent = slots.shape[node.attrs["layout"].index("seq")]
            if not token_extent.is_fixed or token_extent.fixed_value != 1:
                break
            ordinary.add(node.id)
            ordinary.update(projection_tail(node.inputs[0]))
            node = by_id[node.inputs[1]]

    for node in module.nodes:
        if node.op == "nn.qsa_indexer" and open_domain(node):
            ordinary.add(node.id)
            ordinary.update(projection_tail(node.inputs[0]))
            add_cache_updates(node.inputs[1])
    for node in module.nodes:
        if node.op in {"nn.dsa_paged_attention", "nn.dsa_paged_attention_gated"} and node.inputs[1] in ordinary:
            add_cache_updates(node.inputs[2])
    return ordinary
