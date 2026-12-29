# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Expand an explicit SSA region for the ordinary operator pipeline."""

from dataclasses import replace

from flagmega.compiler.core.rewrite import RewriteRedirect, RewriteResult, RewriteRule
from flagmega.ir import Node


def _expand(node, module):
    body = node.attrs["region"]
    names = dict(zip(body.region.parameters, node.inputs, strict=True))
    occupied = set(module.node_map)
    prefix = []
    for value in body.nodes:
        if value.id in names:
            continue
        name = f"{node.id}.{value.id}"
        while name in occupied:
            name = f"{name}.inlined"
        occupied.add(name)
        names[value.id] = name
        prefix.append(replace(value, id=name, inputs=tuple(names[arg] for arg in value.inputs)))

    outputs = tuple(names[value] for value in body.region.outputs)
    if len(outputs) != 1:
        return RewriteResult(Node(node.id, "builtin.tuple", outputs, node.type, metadata=node.metadata), tuple(prefix))
    output = outputs[0]
    if output in node.inputs:
        return RewriteRedirect(output)
    result = next(value for value in prefix if value.id == output)
    return RewriteResult(
        replace(result, id=node.id, metadata={**result.metadata, **node.metadata}),
        tuple(value for value in prefix if value.id != output),
    )


def expand_fused_region_rule():
    return RewriteRule(
        "ExpandFusedRegion",
        lambda node, _: node.effect.is_pure,
        _expand,
        root_ops=("builtin.fused_region",),
    )
