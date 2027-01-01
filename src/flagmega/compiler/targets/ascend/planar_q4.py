# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend c220 readonly planar Q4_0 projection weight specialization."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from flagmega.abi.formats.q4_0.planar_layout import is_planar_q4_weight_candidate
from flagmega.compiler.core.passes.core.constants import ConstnessAnalysis
from flagmega.compiler.targets.ascend.machine import ascend_planar_q4_projection_parameters
from flagmega.ir.core.builder import make_node
from flagmega.ir.core.model import DType, IRModule, Node, QuantizedTensorType, TensorType, logical_type
from flagmega.ir.core.verify import verify_module
from flagmega.ir.fusion.op_fusion import has_ops

_SUPPORTED_DTYPES = frozenset({DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32})


def _fresh_id(base: str, existing: set[str]) -> str:
    candidate, suffix = base, 1
    while candidate in existing:
        candidate, suffix = f"{base}_{suffix}", suffix + 1
    existing.add(candidate)
    return candidate


def _encoding_name(node: Node) -> str | None:
    enc = node.attrs.get("encoding")
    if isinstance(enc, Mapping):
        name = enc.get("name")
        return str(name) if name is not None else None
    return str(enc) if isinstance(enc, str) else None


def _is_eligible_rhs(rhs: Node, protected: set[str]) -> bool:
    return (
        rhs.op == "tensors.quantize"
        and rhs.id not in protected
        and _encoding_name(rhs) == "q4_0"
        and rhs.attrs.get("native_encoding") == "Q4_0"
        and "planar_layout" not in rhs.attrs
        and rhs.attrs.get("dequant_dtype") is None
        and rhs.attrs.get("global_scale", 1.0) == 1.0
        and len(rhs.inputs) == 1
    )


def _plan_consumer(
    module: IRModule,
    node: Node,
    const_ids: frozenset[str],
    protected: set[str],
    vector_cores: int,
    hardware,
) -> tuple[str, str, int | None] | None:
    if (
        node.op != "math.matmul"
        or has_ops(node.attrs)
        or node.attrs.get("transpose_a")
        or not node.attrs.get("transpose_b")
        or node.attrs.get("activation_quantization", "none") != "none"
    ):
        return None
    nmap = module.node_map
    lhs, rhs = nmap[node.inputs[0]], nmap[node.inputs[1]]
    if isinstance(lhs.type, QuantizedTensorType) or not _is_eligible_rhs(rhs, protected):
        return None
    lhs_t, out_t = logical_type(lhs.type), logical_type(node.type)
    if (
        not isinstance(lhs_t, TensorType)
        or not isinstance(out_t, TensorType)
        or lhs_t.rank != 2
        or out_t.rank != 2
        or lhs_t.shape[0].value != 1
        or out_t.shape[0].value != 1
        or lhs_t.dtype not in _SUPPORTED_DTYPES
        or out_t.dtype not in _SUPPORTED_DTYPES
        or not lhs_t.shape[1].is_fixed
        or not out_t.shape[1].is_fixed
    ):
        return None
    k, n = lhs_t.shape[1].fixed_value, out_t.shape[1].fixed_value
    if not 32 <= k <= 8192 or k % 32 or n <= 0:
        return None
    codes_id = rhs.inputs[0]
    if codes_id not in const_ids or not is_planar_q4_weight_candidate(module, codes_id):
        return None
    planar = ascend_planar_q4_projection_parameters(lhs.type, node.type, vector_cores, hardware=hardware)
    layout = planar.get("planar_q4_layout")
    if not isinstance(layout, str):
        return None
    tile_n = None if layout == "matrix" else int(planar["planar_q4_tile_n"])
    if tile_n is not None and n % tile_n:
        return None
    return rhs.id, layout, tile_n


def _build_repacked_rhs(
    rhs: Node, raw_codes: Node, layout: str, tile_n: int | None, existing_ids: set[str],
) -> tuple[Node, Node]:
    options = {"layout": layout} if tile_n is None else {"layout": layout, "tile_n": tile_n}
    repack_id = _fresh_id(f"{raw_codes.id}_planar_q4", existing_ids)
    repack_node = make_node(
        repack_id,
        "tensors.repack",
        (raw_codes,),
        attrs={"transform": "planar_q4_0", "options": options},
    )
    new_attrs = {**rhs.attrs, "planar_layout": layout}
    if tile_n is not None:
        new_attrs["planar_tile_n"] = tile_n
    new_rhs = make_node(
        rhs.id,
        "tensors.quantize",
        (repack_node,),
        attrs=new_attrs,
        metadata=rhs.metadata,
    )
    return repack_node, new_rhs


def specialize_ascend_planar_q4_weights(module: IRModule, target) -> IRModule:
    """Repack readonly Q4_0 decode projection weights into Ascend planar layouts."""
    capability = getattr(target, "capability", None)
    hardware = getattr(target, "hardware", None)
    catalog = target.implementation_catalog()
    if (
        capability is None
        or hardware is None
        or catalog is None
        or not getattr(capability, "supports_planar_q4", False)
        or catalog.implementation("tir.quantized_matmul.ascend_planar_q4_0") is None
    ):
        return module

    nmap = module.node_map
    const_ids = ConstnessAnalysis.analyze(module).constants
    protected = {
        *(p.owner for p in module.selection_points),
        *(nid for fn in module.functions for nid in (*fn.parameters, *fn.outputs)),
    }
    users_of: dict[str, set[str]] = {}
    plans_by_rhs: dict[str, dict[str, tuple[str, int | None]]] = {}
    for node in module.nodes:
        for inp in node.inputs:
            users_of.setdefault(inp, set()).add(node.id)
        planned = _plan_consumer(module, node, const_ids, protected, capability.vector_core_num, hardware)
        if planned is not None:
            rhs_id, layout, tile_n = planned
            plans_by_rhs.setdefault(rhs_id, {})[node.id] = (layout, tile_n)

    if not plans_by_rhs:
        return module

    existing_ids = set(nmap)
    replace_node: dict[str, tuple[Node, Node]] = {}
    for rhs_id, per_consumer in plans_by_rhs.items():
        distinct = set(per_consumer.values())
        if len(distinct) != 1 or not users_of.get(rhs_id, set()).issubset(per_consumer):
            continue
        (layout, tile_n), = distinct
        rhs = nmap[rhs_id]
        replace_node[rhs_id] = _build_repacked_rhs(rhs, nmap[rhs.inputs[0]], layout, tile_n, existing_ids)

    if not replace_node:
        return module
    new_nodes: list[Node] = []
    for node in module.nodes:
        if node.id in replace_node:
            new_nodes.extend(replace_node[node.id])
        else:
            new_nodes.append(node)
    return verify_module(replace(module, nodes=tuple(new_nodes)))


__all__ = ["specialize_ascend_planar_q4_weights"]
