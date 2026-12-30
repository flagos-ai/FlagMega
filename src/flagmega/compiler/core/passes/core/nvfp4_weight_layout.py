# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target-capability constant-island NVFP4 block-scale layout specialization."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import replace

from flagmega.compiler.core.passes.core.constants import ConstnessAnalysis
from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.contracts.schedule_tuning import lookup_schedule_rule
from flagmega.ir.core.builder import make_node
from flagmega.ir.core.model import DType, IRModule, Node, QuantizedTensorType, TensorType, logical_type
from flagmega.ir.core.verify import verify_module
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.types.quantized_type import StorageLayout


def _fresh_id(base: str, existing: set[str]) -> str:
    candidate, suffix = base, 1
    while candidate in existing:
        candidate, suffix = f"{base}_{suffix}", suffix + 1
    existing.add(candidate)
    return candidate


def _nvfp4_variants(catalog) -> tuple[tuple[str, ...], tuple[str, ...]]:
    w4a4: list[str] = []
    w4a16: list[str] = []
    for impl in catalog.find("quantized_matmul"):
        if impl.contract.get("weight_encoding") != "nvfp4" or impl.contract.get("fusion_role") is not None:
            continue
        act = impl.contract.get("activation_encoding")
        if act == "nvfp4":
            w4a4.append(impl.variant)
        elif act is None:
            w4a16.append(impl.variant)
    return tuple(w4a4), tuple(w4a16)


def _encoding_name(node: Node) -> str | None:
    enc = node.attrs.get("encoding")
    if isinstance(enc, Mapping):
        name = enc.get("name")
        return str(name) if name is not None else None
    return str(enc) if isinstance(enc, str) else None


def _collect_swizzled_nvfp4_consumers(
    module: IRModule, hardware, w4a4: tuple[str, ...], w4a16: tuple[str, ...],
) -> set[str]:
    nmap = module.node_map
    allowed = (*w4a4, *w4a16)
    w4a4_set = frozenset(w4a4)
    swizzle_mm_ids: set[str] = set()
    for node in module.nodes:
        if (
            node.op != "math.matmul" or has_ops(node.attrs)
            or node.attrs.get("transpose_a") or not node.attrs.get("transpose_b")
            or node.attrs.get("activation_quantization", "none") != "none"
        ):
            continue
        lhs, rhs = nmap[node.inputs[0]], nmap[node.inputs[1]]
        if isinstance(lhs.type, QuantizedTensorType):
            continue
        if (
            rhs.op != "tensors.quantize" or _encoding_name(rhs) != "nvfp4"
            or rhs.attrs.get("scale_block") != (1, 16)
            or rhs.attrs.get("swizzled_scales")
            or rhs.attrs.get("dequant_dtype") not in (None, "bfloat16")
        ):
            continue
        lhs_t, out_t = logical_type(lhs.type), logical_type(node.type)
        if (
            not isinstance(lhs_t, TensorType) or lhs_t.rank != 2 or lhs_t.dtype != DType.BFLOAT16
            or not lhs_t.shape[1].is_fixed or not out_t.shape[1].is_fixed
        ):
            continue
        tokens_dim, width_dim = out_t.shape
        k, width = lhs_t.shape[1].fixed_value, width_dim.fixed_value
        if k % 128 != 0:
            continue
        m_max = tokens_dim.fixed_value if tokens_dim.is_fixed else (tokens_dim.maximum or 1)
        rule = lookup_schedule_rule(
            hardware,
            ScheduleProblem(
                "matmul", m=m_max, n=width, k=k, dtype=DType.BFLOAT16,
                weight_encoding="nvfp4", activation_encoding="nvfp4",
            ),
            allowed_variants=allowed,
        )
        if (
            rule is not None and rule.variant in w4a4_set
            and k % rule.candidate.tile_k == 0 and rule.candidate.layout_hint == "swizzled_mma"
        ):
            swizzle_mm_ids.add(node.id)
    return swizzle_mm_ids


def specialize_nvfp4_weight_scales(module: IRModule, hardware, catalog) -> IRModule:
    """Fold or repack block-16 NVFP4 weight scales into 5D MMA layout before constant freezing."""
    if hardware is None or catalog is None or not hardware.supports("fp4_mma"):
        return module
    w4a4, w4a16 = _nvfp4_variants(catalog)
    if not w4a4:
        return module
    swizzle_mm_ids = _collect_swizzled_nvfp4_consumers(module, hardware, w4a4, w4a16)
    if not swizzle_mm_ids:
        return module

    nmap = module.node_map
    const_ids = ConstnessAnalysis.analyze(module).constants
    protected = {
        *(p.owner for p in module.selection_points),
        *(nid for fn in module.functions for nid in (*fn.parameters, *fn.outputs)),
    }
    uses = Counter(inp for n in module.nodes for inp in n.inputs)
    users_of: dict[str, set[str]] = {}
    for n in module.nodes:
        for inp in n.inputs:
            users_of.setdefault(inp, set()).add(n.id)

    existing_ids = set(nmap)
    replace_node: dict[str, tuple[Node, ...]] = {}
    retired: set[str] = set()
    for mm_id in swizzle_mm_ids:
        rhs = nmap[nmap[mm_id].inputs[1]]
        if (
            rhs.id in replace_node or rhs.id in protected
            or len(rhs.inputs) < 2
            or not users_of.get(rhs.id, set()).issubset(swizzle_mm_ids)
        ):
            continue
        scale_node = nmap[rhs.inputs[1]]
        rows = rhs.type.shape[-2].fixed_value
        groups = rhs.type.shape[-1].fixed_value // 16
        if (
            scale_node.op == "tensors.repack"
            and scale_node.attrs.get("transform") == "unswizzle_block_scale"
            and scale_node.attrs.get("options") == {"rows": rows, "groups": groups}
        ):
            new_scale_id = scale_node.inputs[0]
            emitted: list[Node] = []
            if uses[scale_node.id] == 1 and scale_node.id not in protected:
                retired.add(scale_node.id)
        else:
            if scale_node.id not in const_ids:
                continue
            swz_id = _fresh_id(f"{scale_node.id}_swz", existing_ids)
            swz_node = make_node(
                swz_id, "tensors.repack", (scale_node,),
                attrs={"transform": "swizzle_block_scale", "options": {"rows": rows, "groups": groups}},
            )
            new_scale_id, emitted = swz_id, [swz_node]
        new_rhs = replace(
            rhs,
            inputs=(rhs.inputs[0], new_scale_id, *rhs.inputs[2:]),
            attrs={**rhs.attrs, "swizzled_scales": True},
            type=replace(rhs.type, layout=StorageLayout("swizzled_mma")),
        )
        replace_node[rhs.id] = (*emitted, new_rhs)

    if not replace_node:
        return module
    new_nodes: list[Node] = []
    for n in module.nodes:
        if n.id in replace_node:
            new_nodes.extend(replace_node[n.id])
        elif n.id not in retired:
            new_nodes.append(n)
    return verify_module(replace(module, nodes=tuple(new_nodes)))


__all__ = ["specialize_nvfp4_weight_scales"]
