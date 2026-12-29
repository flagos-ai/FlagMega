# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference routing, expert selection and weighted reduction."""

from flagmega.compiler.core.evaluator.providers.quantized_tensor import dequantized
from flagmega.compiler.core.evaluator.providers.registry import register_evaluator
from flagmega.errors import EvaluationError


@register_evaluator("nn.moe_route")
def evaluate_moe_route(cls, node, arguments, context):
    torch = context.torch
    scores = arguments[0].float()
    score_fn = node.attrs["score_fn"]
    if score_fn == "softmax":
        scores = scores.softmax(dim=-1)
    elif score_fn == "sigmoid":
        scores = scores.sigmoid()
    groups, selected = node.attrs["group_count"], node.attrs["topk_group"]
    ranking = scores if len(arguments) == 1 else scores + arguments[1].float()
    if selected < groups:
        grouped = ranking.reshape(scores.shape[0], groups, scores.shape[-1] // groups)
        if node.attrs.get("group_score") == "top2_sum":
            group_scores = grouped.topk(min(2, grouped.shape[-1]), dim=-1).values.sum(dim=-1)
        else:
            group_scores = grouped.amax(dim=-1)
        best_groups = group_scores.argsort(dim=-1, descending=True, stable=True)[..., :selected]
        allowed = torch.zeros_like(group_scores, dtype=torch.bool).scatter_(-1, best_groups, True)
        ranking = grouped.masked_fill(~allowed.unsqueeze(-1), -torch.inf).reshape_as(scores)
    indices = ranking.argsort(dim=-1, descending=True, stable=True)[..., :node.attrs["topk"]]
    weights = scores.gather(-1, indices)
    if node.attrs["normalize"]:
        total = weights.sum(dim=-1, keepdim=True)
        weights = weights / torch.where(total != 0, total, 1.0)
    return indices.to(torch.int32), weights * node.attrs["weight_scale"]


@register_evaluator("nn.grouped_matmul")
def evaluate_grouped_matmul(cls, node, arguments, context):
    value, weights, indices = arguments
    bank = dequantized(weights)
    if bool(((indices < 0) | (indices >= bank.shape[0])).any()):
        raise EvaluationError("Grouped matmul expert index is outside the weight bank.", node_id=node.id)
    selected = bank[indices.long()].float()
    if node.attrs["transpose_weight"]:
        selected = selected.transpose(-1, -2)
    rows = value.float().unsqueeze(-1)
    if value.ndim == 2:
        rows = rows.unsqueeze(1)
    output = (rows.transpose(-1, -2) @ selected).squeeze(-2)
    return output.to(context.torch_dtype(node.type.dtype))


@register_evaluator("nn.moe_combine")
def evaluate_moe_combine(cls, node, arguments, context):
    values, weights = arguments
    return (values.float() * weights.float().unsqueeze(-1)).sum(dim=1).to(values.dtype)
