# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Recover packed routed Q8 kernels from their explicit typed decompositions."""

from collections import Counter
from dataclasses import replace

from flagmega.compiler.core.rewrite.engine.fusion_registry import register_fusion_matcher
from flagmega.compiler.ops.fused.fuse_gated_blocks import _is_single_silu
from flagmega.compiler.ops.fused.fuse_structured_regions import _build_region_node
from flagmega.ir import DType, QuantizedTensorType, TensorLayout, TensorType, logical_type
from flagmega.ir.formats.quantized import BLOCK_BYTES
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, with_execution_mesh

_DENSE_LAYOUT = TensorLayout()
_ROUTES = 8
_MODES = {"IQ4_XS": "ggml_q8_1_fp32", "Q5_K": "ggml_q8_1_ds4"}
GATE_KIND = "routed_bank_gate_up_q8"
DOWN_KIND = "routed_bank_down_q8"


def _fixed_tensor(node, dtype, rank):
    typ = logical_type(node.type)
    if (
        isinstance(typ, TensorType) and typ.dtype == dtype and typ.rank == rank and typ.layout == _DENSE_LAYOUT
        and all(dim.is_fixed and dim.fixed_value > 0 for dim in typ.shape)
    ):
        return tuple(dim.fixed_value for dim in typ.shape)
    return None


def _input(node, nodes, op, *, attrs=None):
    if node.op != op or len(node.inputs) != 1 or (attrs is not None and node.attrs != attrs):
        return None
    return nodes[node.inputs[0]]


def _slice(node, nodes, route, axis):
    return _input(node, nodes, "tensors.slice", attrs={
        "axes": (axis,), "starts": (route,), "ends": (route + 1,), "steps": (1,),
    })


def _view_source(value, nodes):
    while value.op == "distributed.sharded_view":
        value = nodes[value.inputs[0]]
    return value


def _router_output(value, nodes, index):
    return _input(_view_source(value, nodes), nodes, "builtin.get_item", attrs={"index": index})


def _projection(node, nodes, route, encodings):
    if node.op != "math.matmul" or len(node.inputs) != 2:
        return None
    activation, rhs = (nodes[key] for key in node.inputs)
    rhs_type = logical_type(rhs.type)
    if not isinstance(rhs_type, QuantizedTensorType):
        return None
    encoding = rhs.attrs.get("native_encoding")
    if encoding not in encodings or rhs_type.encoding.name != encoding.lower() or node.attrs != {
        "activation_quantization": _MODES[encoding], "transpose_a": False, "transpose_b": True,
        "output_data_type": "float32",
    }:
        return None
    matrix = _input(rhs, nodes, "tensors.quantize")
    selected = _input(matrix, nodes, "tensors.reshape") if matrix is not None else None
    if selected is None or selected.op != "nn.embedding" or selected.attrs != {"padding_idx": None}:
        return None
    index, flat_bank = (nodes[key] for key in selected.inputs)
    column = _input(index, nodes, "tensors.reshape", attrs={"shape": (1,)})
    ids = _slice(column, nodes, route, -1) if column is not None else None
    if ids is None or _fixed_tensor(ids, DType.INT32, 2) != (1, _ROUTES):
        return None
    router = _router_output(ids, nodes, 0)
    bank_shape = _fixed_tensor(flat_bank, DType.UINT8, 2)
    activation_shape = _fixed_tensor(activation, DType.FLOAT32, 2)
    result_shape = _fixed_tensor(node, DType.FLOAT32, 2)
    if router is None or router.op != "nn.moe_route" or bank_shape is None or activation_shape is None:
        return None
    experts, bank_bytes = bank_shape
    tokens, k = activation_shape
    if result_shape is None:
        return None
    _, n = result_shape
    row_bytes = k // 256 * BLOCK_BYTES[encoding]
    logits = _fixed_tensor(nodes[router.inputs[0]], DType.FLOAT32, 2)
    if (
        tokens != 1 or result_shape != (1, n) or logits != (1, experts)
        or k % 512 or k > 8192 or bank_bytes != n * row_bytes
        or _fixed_tensor(matrix, DType.UINT8, 2) != (n, row_bytes)
    ):
        return None
    return activation, flat_bank, ids, router, encoding, k, n


def _gate(node, nodes):
    if node.op != "tensors.concat" or node.attrs != {"axis": 0} or len(node.inputs) != _ROUTES:
        return None
    captures = None
    for route, key in enumerate(node.inputs):
        product = _view_source(nodes[key], nodes)
        if product.op != "math.mul":
            return None
        silu, up = (nodes[key] for key in product.inputs)
        if product.attrs:
            pre_ops = product.attrs.get("pre_ops", {})
            if set(product.attrs) != {"pre_ops"} or set(pre_ops) != {"lhs"} or not _is_single_silu(pre_ops["lhs"]):
                return None
            if pre_ops["lhs"].nodes[1].attrs:
                return None
            gate = silu
        else:
            gate = _input(silu, nodes, "math.silu", attrs={})
            if gate is None:
                return None
        left = _projection(gate, nodes, route, {"IQ4_XS"})
        right = _projection(up, nodes, route, {"IQ4_XS"})
        if left is None or right is None:
            return None
        val, gate_bank, ids, _, _, k, n = left
        up_val, up_bank, up_ids, _, _, up_k, up_n = right
        current = (val, gate_bank, up_bank, ids)
        if (
            val.id != up_val.id or ids.id != up_ids.id or (k, n) != (up_k, up_n)
            or n % 32 or (captures is not None and captures != current)
        ):
            return None
        captures = current
    return captures, "IQ4_XS", k, n


def _down(node, nodes):
    terms = []
    term = node
    for _ in range(_ROUTES - 1):
        if term.op != "math.add" or term.attrs:
            return None
        term, rhs = (_view_source(nodes[key], nodes) for key in term.inputs)
        terms.append(rhs)
    captures = None
    contract = None
    for route, product in enumerate((term, *reversed(terms))):
        if product.op != "math.mul" or product.attrs:
            return None
        projection, scale = (nodes[key] for key in product.inputs)
        match = _projection(projection, nodes, route, _MODES)
        if match is None:
            return None
        row, bank, ids, router, encoding, k, n = match
        value = _slice(row, nodes, route, 0)
        column = _input(scale, nodes, "tensors.broadcast_to")
        scores = _slice(column, nodes, route, -1) if column is not None else None
        if (
            value is None or scores is None or _fixed_tensor(value, DType.FLOAT32, 2) != (_ROUTES, k)
            or _fixed_tensor(scale, DType.FLOAT32, 2) != (1, n)
            or _router_output(scores, nodes, 1) != router
            or n % 16
        ):
            return None
        current = (value, bank, ids, scores)
        if captures is not None and (captures != current or contract != (encoding, k, n)):
            return None
        captures, contract = current, (encoding, k, n)
    return captures, *contract


def _body(node, captures, nodes):
    visited = {capture.id for capture in captures}
    body = []

    def visit(key):
        if key in visited:
            return
        visited.add(key)
        inner = nodes[key]
        for operand in inner.inputs:
            visit(operand)
        body.append(inner)

    visit(node.id)
    return tuple(body)


def _fuse(node, nodes, uses, protected, matched, kind):
    if matched is None or not node.metadata.get("q8_routed_candidate"):
        return None
    captures, encoding, k, n = matched
    if len({value.id for value in captures}) != len(captures):
        return None
    body = _body(node, captures, nodes)
    remove_uses = Counter(node.inputs)
    dead = []
    for inner in reversed(body[:-1]):
        if inner.id not in protected and uses[inner.id] == remove_uses[inner.id]:
            dead.append(inner.id)
            remove_uses.update(inner.inputs)
    fused = _build_region_node(
        node.id, captures, tuple(replace(inner, metadata={}) for inner in body), (node.id,),
        pattern="routed_moe_mlp",
        schedule_hint={"fusion_kind": kind, "encoding": encoding.lower(), "k": k, "width": n},
        metadata={**node.metadata, "kernel_program_kind": "ordinary"},
    )
    # Fusion cost rules read the first operation's compute dtype.
    projections = tuple(inner for inner in body if inner.op == "math.matmul")
    chain = (*projections, *(inner for inner in body if inner.op != "math.matmul"))
    return with_execution_mesh(fused, ExecutionMesh.dynamic()), tuple(dead), chain, "routed_moe_mlp", kind


def preserve_q8_routed_regions(module):
    """Retain scalar decompositions until distributed region formation."""
    marked = set()
    roots = set()
    for node in module.nodes:
        match = _gate if node.op == "tensors.concat" else _down if node.op == "math.add" else None
        if match is not None and (matched := match(node, module.node_map)) is not None:
            captures, *_ = matched
            roots.add(node.id)
            marked.update(inner.id for inner in _body(node, captures, module.node_map))
    if not marked:
        return module
    local, independent = ExecutionMesh.fixed(1), ExecutionMesh.dynamic()
    nodes = tuple(
        with_execution_mesh(replace(node, metadata={
            **node.metadata, "q8_routed_candidate": True, "kernel_program_kind": "ordinary",
        }), independent if node.id in roots else local) if node.id in marked else node
        for node in module.nodes
    )
    return replace(module, nodes=nodes)


@register_fusion_matcher(
    name="FuseQ8RoutedGateUp", pattern="routed_moe_mlp", root_op="tensors.concat", order=15, egraph=False,
)
def _match_gate(node, nodes, uses, protected):
    if not node.metadata.get("q8_routed_candidate"):
        return None
    return _fuse(node, nodes, uses, protected, _gate(node, nodes), GATE_KIND)


@register_fusion_matcher(
    name="FuseQ8RoutedDown", pattern="routed_moe_mlp", root_op="math.add", order=15, egraph=False,
)
def _match_down(node, nodes, uses, protected):
    if not node.metadata.get("q8_routed_candidate"):
        return None
    return _fuse(node, nodes, uses, protected, _down(node, nodes), DOWN_KIND)
