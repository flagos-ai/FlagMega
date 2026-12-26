# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Form grouped stream pre-mixing from its FP32 dataflow."""

from collections import defaultdict
from dataclasses import replace
from math import prod

from flagmega.ir import NoneType, verify_module
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.ops.nn.residual.hc_pre import _HC_COUNT
from flagmega.passes.functions.lift_constant_expressions import lift_constant_parameter_expressions
from flagmega.passes.graph.residual.form_hc_pre_matching import _f32, _match_hc_pre_anchors, _shape
from flagmega.passes.graph.residual.form_token_rows import form_token_rows
from flagmega.passes.graph.residual.pack_hc_pre_weights import _cofuse_q4_prologue
from flagmega.passes.tir.lowering.weights.planar_q4 import _claim_id
from flagmega.rules.neutral.helpers.utility import make_node


def form_hc_pre(module, *, cofusion=False, prefill_row_fusions=False, verify_m8=False, narrow_query_norm=False):
    if module.stage not in {
        "decomposed", "dense_routing_formed", "iq4_q8_prepared", "hyper_inject_formed",
        "dsa_attention_formed", "interleaved_projection_formed", "dense_linear_formed",
        "routed_expert_banks_fused",
    }:
        return module
    nodes = module.node_map
    uses = defaultdict(list)
    positions = {node.id: i for i, node in enumerate(module.nodes)}
    for node in module.nodes:
        for operand in set(node.inputs):
            uses[operand].append(node)
    parameters = {value for fn in module.functions for value in fn.parameters}
    returns = {value for fn in module.functions for value in fn.outputs}
    replacements, insert_after, updated_from = {}, defaultdict(list), {}
    possibly_dead = set()
    claimed = set(nodes)

    def fresh(base):
        name = base
        index = 1
        while name in claimed:
            name = f"{base}.{index}"
            index += 1
        claimed.add(name)
        return name

    def item(value, index, name, metadata):
        return make_node("builtin.get_item", name, (value,), {"index": index}, metadata)

    _match_hc_pre_anchors(
        module, replacements, nodes, fresh, item, updated_from, positions, insert_after, uses, returns, verify_m8,
        allow_dense_matmul=prefill_row_fusions,
    )

    if not replacements:
        from flagmega.passes.graph.residual.rewrite_prefill_projections import narrow_prefill_attention_projections

        return narrow_prefill_attention_projections(module, narrow_query_norm=narrow_query_norm)
    pending = [value for name in replacements for value in nodes[name].inputs]
    while pending:
        value = pending.pop()
        if value not in possibly_dead and nodes[value].effect.is_pure:
            possibly_dead.add(value)
            pending.extend(nodes[value].inputs)

    rewritten = []
    for i, node in enumerate(module.nodes):
        for current in (*replacements.get(node.id, (node,)), *insert_after[node.id]):
            inputs = tuple(updated_from[value][1] if value in updated_from and updated_from[value][0] < i
                           else value for value in current.inputs)
            rewritten.append(current if current.inputs == inputs else replace(current, inputs=inputs))
    functions = tuple(replace(fn, outputs=tuple(updated_from[value][1] if value in updated_from else value
                                                for value in fn.outputs)) for fn in module.functions)
    live = parameters | {value for fn in functions for value in fn.outputs}
    new_ids = set(replacements) | {n.id for ns in insert_after.values() for n in ns}
    result = []
    for node in reversed(rewritten):
        if node.id in live or node.id in new_ids or node.id not in possibly_dead:
            result.append(node)
            live.update(node.inputs)
    formed = verify_module(replace(module, nodes=tuple(reversed(result)), functions=functions))
    if prefill_row_fusions:
        formed = form_token_rows(_fuse_routed_tail(_fuse_collapse_rows(formed)))
    from flagmega.passes.graph.residual.rewrite_prefill_projections import narrow_prefill_attention_projections

    formed = narrow_prefill_attention_projections(formed, narrow_query_norm=narrow_query_norm)
    if cofusion is True:
        fused = _cofuse_q4_prologue(formed)
        if fused is not formed:
            return lift_constant_parameter_expressions(fused)
    return formed


def _fuse_routed_tail(module):
    """Join the route sum, the gated shared expert and the injection that follow a prefill chunk's routed rows."""
    nodes = module.node_map
    uses = defaultdict(set)
    for node in module.nodes:
        for value in node.inputs:
            uses[value].add(node.id)
    returns = {value for function in module.functions for value in function.outputs}
    fused = {}

    def private(node, op):
        return node.op == op and len(uses[node.id]) == 1 and node.id not in returns and not has_ops(node.attrs)

    for inject in module.nodes:
        if (inject.op != "nn.hyper_inject" or inject.attrs.get("round_output_bf16") or has_ops(inject.attrs)
                or _shape(nodes[inject.inputs[2]])[1] != _HC_COUNT or not private(nodes[inject.inputs[1]], "math.add")):
            continue
        routed, shared = (nodes[value] for value in nodes[inject.inputs[1]].inputs)
        if (not private(routed, "math.reduce_sum") or tuple(routed.attrs["axes"]) != (1,) or routed.attrs["keep_dims"]
                or not private(shared, "math.mul")):
            continue
        stacked, down, spread = (nodes[value] for value in (routed.inputs[0], *shared.inputs))
        if not private(stacked, "tensors.reshape") or not private(spread, "tensors.broadcast_to"):
            continue
        rows, gate = nodes[stacked.inputs[0]], nodes[spread.inputs[0]]
        inject_shape = _shape(inject)
        if (
            rows.op != "nn.routed_bank_down"
            or not rows.attrs.get("per_route")
            or len(inject_shape) != 2
            or not isinstance(inject_shape[0], int)
            or not isinstance(inject_shape[1], int)
            or inject_shape[0] < 16
            or inject_shape[1] % (_HC_COUNT * 256)
            or not _f32(down)
            or not _f32(gate)
            or _shape(gate) != (inject_shape[0], 1)
        ):
            continue
        routed_source = rows
        if (
            module.metadata.get("floating_point_contract") != "strict"
            and rows.attrs.get("activation_quantization") == "fp16_operands"
            and rows.attrs.get("weight_encoding") == "Q4_0X8"
            and _shape(inject)[0] >= 64
            and uses[rows.id] == {stacked.id}
            and rows.id not in returns
            and rows.attrs.get("output_dtype", "float32") != "float16"
        ):
            routed_source = make_node(
                "nn.routed_bank_down",
                rows.id,
                tuple(nodes[value] for value in rows.inputs),
                {**rows.attrs, "output_dtype": "float16"},
                rows.metadata,
            )
            fused[rows.id] = routed_source
        fused[inject.id] = make_node("nn.hc_inject_routed_rows", inject.id, (
            nodes[inject.inputs[0]], routed_source, down, gate, nodes[inject.inputs[2]]), {}, inject.metadata)
        for node in (nodes[inject.inputs[1]], routed, shared, stacked, spread):
            fused[node.id] = None
    if not fused:
        return module
    metadata = dict(module.metadata)
    if any(
        node is not None and node.op == "nn.routed_bank_down" and node.attrs.get("output_dtype") == "float16"
        for node in fused.values()
    ):
        contract = str(metadata.get("numerical_contract") or "default")
        if "fp16-routed-moe" not in contract:
            metadata["numerical_contract"] = f"{contract}+fp16-routed-moe"
    return verify_module(replace(
        module,
        nodes=tuple(new for node in module.nodes if (new := fused.get(node.id, node)) is not None),
        metadata=metadata,
    ))


def _fuse_collapse_rows(module):
    """Join a collapse with the FP16-operand up projection that only feeds it, and the norm with its injection."""
    nodes = module.node_map
    uses = defaultdict(set)
    for node in module.nodes:
        for value in node.inputs:
            uses[value].add(node.id)
    returns = {value for function in module.functions for value in function.outputs}
    positions = {node.id: index for index, node in enumerate(module.nodes)}
    occupied, fused = set(nodes), {}
    for collapse in module.nodes:
        if (collapse.op != "nn.hc_pre_collapse" or has_ops(collapse.attrs)
                or collapse.attrs["hc_count"] != _HC_COUNT):
            continue
        up = nodes[collapse.inputs[1]]
        up_shape = _shape(up)
        if (up.op != "math.block_scaled_matmul" or not _f32(up) or uses[up.id] != {collapse.id} or up.id in returns
                or up.attrs.get("activation_quantization") != "fp16_operands" or up.attrs["weight_encoding"] != "Q4_0X8"
                or up.attrs.get("weight_dequant_dtype") is not None or has_ops(up.attrs)
                or len(up_shape) != 2 or not isinstance(up_shape[0], int) or not isinstance(up_shape[1], int)
                or up_shape[0] < 16 or up_shape[1] % (_HC_COUNT * 256)):
            continue
        norm = nodes[collapse.inputs[0]]
        if (norm.op != "nn.hc_pre_norm" or not isinstance(nodes[norm.inputs[1]].type, NoneType) or not _f32(norm)
                or norm.id in returns or norm.id in fused or has_ops(norm.attrs)):
            continue
        streams, _, affine = (nodes[value] for value in norm.inputs)
        downs = [nodes[value] for value in uses[norm.id] - {collapse.id}]
        if (prod(_shape(affine)) != _shape(norm)[1]
                or any(down.op != "math.block_scaled_matmul" or down.inputs[0] != norm.id
                       or down.attrs.get("activation_quantization") != "fp16_operands" for down in downs)):
            continue
        # The injection joins when every other reader of the updated streams comes later.
        inject = (streams.op == "nn.hyper_inject" and not streams.attrs.get("round_output_bf16")
                  and streams.id not in fused
                  and not has_ops(streams.attrs) and _shape(nodes[streams.inputs[2]])[1] == _HC_COUNT
                  and all(positions[value] >= positions[norm.id] for value in uses[streams.id]))
        none = make_node("builtin.none", _claim_id(f"{norm.id}.none", occupied), (), {}, {})
        sources = tuple(nodes[value] for value in streams.inputs) if inject else (streams, none, none)
        joined = make_node("nn.hc_inject_norm_rows", _claim_id(f"{norm.id}.rows", occupied), (*sources, affine), {
            "hc_count": _HC_COUNT, "epsilon": norm.attrs["epsilon"], "weight_bias": norm.attrs["weight_bias"],
        }, norm.metadata)
        half, inverse = (make_node("builtin.get_item", _claim_id(f"{norm.id}.{label}", occupied), (joined,),
                                   {"index": index + inject}, {}) for index, label in enumerate(("half", "inverse")))
        updated = (
            make_node("builtin.get_item", streams.id, (joined,), {"index": 0}, streams.metadata)
            if inject
            else streams
        )
        fused[norm.id] = (*(() if inject else (none,)), joined, *((updated,) if inject else ()), half, inverse)
        if inject:
            fused[streams.id] = ()
        for down in downs:
            down_attrs = (
                dict(down.attrs)
                if "output_data_type" in down.attrs
                else {**down.attrs, "output_data_type": "float32"}
            )
            fused[down.id] = (replace(down, inputs=(half.id, *down.inputs[1:]), attrs=down_attrs),)
        fused[collapse.id] = (make_node("nn.hc_up_collapse_rows", collapse.id, (
            updated, inverse, affine, *(nodes[value] for value in up.inputs[:2])), {
            "hc_count": _HC_COUNT, "stream_scale": collapse.attrs["stream_scale"],
            "weight_bias": norm.attrs["weight_bias"],
        }, collapse.metadata),)
        fused[up.id] = ()
    if not fused:
        return module
    result = replace(module, nodes=tuple(new for node in module.nodes for new in fused.get(node.id, (node,))))
    live = {node.id for function in result.functions for node in function_nodes(result, function)}
    return verify_module(replace(result, nodes=tuple(node for node in result.nodes if node.id in live)))
