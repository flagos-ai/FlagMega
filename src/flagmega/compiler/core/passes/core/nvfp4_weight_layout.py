# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target-capability constant-island NVFP4 block-scale layout specialization."""

from __future__ import annotations

from collections import defaultdict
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
            not isinstance(rhs.type, QuantizedTensorType) or rhs.type.encoding.name != "nvfp4"
            or rhs.type.layout.kind != "row_major" or rhs.type.logical_dtype != DType.BFLOAT16
            or len(rhs.type.shape) != 2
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


def _call_bindings(module):
    """Index each internal formal and actual by its positional call operand."""
    aliases: dict[str, set[str]] = defaultdict(set)
    formals = set()
    formal_of: dict[tuple[str, int], str] = {}
    for node in module.nodes:
        if node.op != "builtin.call" or (callee := module.function_map.get(node.attrs["callee"])) is None:
            continue
        if callee.name == module.entry:
            continue
        for index, (actual, formal) in enumerate(zip(node.inputs, callee.parameters, strict=True)):
            aliases[actual].add(formal)
            aliases[formal].add(actual)
            formals.add(formal)
            formal_of[node.id, index] = formal
    return aliases, formals, formal_of


def _layout_island(root, module, constants, consumers, protected, users, bindings):
    """Prove every observable use of a changed call argument accepts the new layout."""
    aliases, formals, formal_of = bindings
    seen = set()
    pending = [root]
    while pending:
        value = pending.pop()
        if value in seen:
            continue
        node = module.node_map[value]
        is_weight = isinstance(node.type, QuantizedTensorType)
        is_formal = value in formals
        if (is_weight or is_formal) and value in protected:
            return None
        if not is_formal:
            if is_weight:
                if (node.op != "tensors.quantize" or len(node.inputs) < 2
                        or node.attrs.get("scale_block") != (1, 16)
                        or node.attrs.get("dequant_dtype") not in (None, "bfloat16")
                        or node.type != module.node_map[root].type):
                    return None
                pending.append(node.inputs[1])
            elif value not in constants or not isinstance(node.type, TensorType):
                return None
        for use in users[value]:
            if use in formal_of:
                continue
            user_id, index = use
            if is_weight:
                if user_id not in consumers or index != 1:
                    return None
            elif is_formal:
                user = module.node_map[user_id]
                if user.op != "tensors.quantize" or index != 1:
                    return None
                pending.append(user_id)
        seen.add(value)
        pending.extend(aliases[value] - seen)
    return seen


def _swizzle_constant(node, nmap, existing, rows, groups):
    options = {"rows": rows, "groups": groups, "block_rows": 128}
    if (node.op == "tensors.repack" and node.attrs.get("transform") == "unswizzle_block_scale"
            and node.attrs.get("options") == options):
        return nmap[node.inputs[0]], ()
    swizzled = make_node(
        _fresh_id(f"{node.id}_swz", existing), "tensors.repack", (node,),
        attrs={"transform": "swizzle_block_scale", "options": options},
    )
    return swizzled, (swizzled,)



def _rewrite_layout_island(island, nmap, scales, formals, users, formal_of, replaced, redirects):
    scale_type = next(iter(scales.values())).type
    for value in island:
        node = nmap[value]
        if isinstance(node.type, QuantizedTensorType):
            quantized = replace(node.type, layout=StorageLayout("swizzled_mma"))
            attrs = node.attrs if value in formals else {**node.attrs, "swizzled_scales": True}
            replaced[value] = replace(node, attrs=attrs, type=quantized)
            if value not in formals and (scale := scales.get(node.inputs[1])) is not None:
                redirects[value, 1] = scale.id
        elif value in formals:
            replaced[value] = replace(node, type=scale_type)
        else:
            for use in users[value]:
                if formal_of.get(use) in island:
                    redirects[use] = scales[value].id

def specialize_nvfp4_weight_scales(module: IRModule, hardware, catalog) -> IRModule:
    """Repack constant NVFP4 scales and propagate the layout through static calls."""
    if hardware is None or catalog is None or not hardware.supports("fp4_mma"):
        return module
    w4a4, w4a16 = _nvfp4_variants(catalog)
    if not w4a4:
        return module
    consumers = _collect_swizzled_nvfp4_consumers(module, hardware, w4a4, w4a16)
    if not consumers:
        return module

    nmap = module.node_map
    constants = ConstnessAnalysis.analyze(module).constants
    protected = {
        *(point.owner for point in module.selection_points),
        *(nid for fn in module.functions for nid in fn.outputs),
        *module.function_map[module.entry].parameters,
    }
    users: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for node in module.nodes:
        for index, operand in enumerate(node.inputs):
            users[operand].append((node.id, index))
    bindings = _call_bindings(module)
    _, formals, formal_of = bindings
    existing = set(nmap)
    replaced = {}
    emitted: dict[str, tuple[Node, ...]] = {}
    redirects: dict[tuple[str, int], str] = {}
    swizzled_constants = {}
    for root in dict.fromkeys(nmap[node.id].inputs[1] for node in module.nodes if node.id in consumers):
        if root in replaced:
            continue
        shape = nmap[root].type.shape
        if not all(dim.is_fixed for dim in shape):
            continue
        island = _layout_island(root, module, constants, consumers, protected, users, bindings)
        if island is None:
            continue
        rows, groups = shape[0].fixed_value, shape[1].fixed_value // 16
        scales = {}
        for node in module.nodes:
            if node.id in island and node.id not in formals and isinstance(node.type, TensorType):
                key = (node.id, rows, groups)
                if key not in swizzled_constants:
                    packed, extra = _swizzle_constant(node, nmap, existing, rows, groups)
                    swizzled_constants[key] = packed
                    emitted[node.id] = (*emitted.get(node.id, ()), *extra)
                scales[node.id] = swizzled_constants[key]
        if not scales:
            continue
        _rewrite_layout_island(island, nmap, scales, formals, users, formal_of, replaced, redirects)

    if not replaced:
        return module
    nodes = []
    for original in module.nodes:
        node = replaced.get(original.id, original)
        operands = tuple(redirects.get((node.id, index), value) for index, value in enumerate(node.inputs))
        nodes.append(replace(node, inputs=operands) if operands != node.inputs else node)
        nodes.extend(emitted.get(node.id, ()))
    return verify_module(replace(module, nodes=tuple(nodes)))


__all__ = ["specialize_nvfp4_weight_scales"]
