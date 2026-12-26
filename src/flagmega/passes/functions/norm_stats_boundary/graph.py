# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Graph."""

from __future__ import annotations

from collections import defaultdict

from flagmega.ir import Node
from flagmega.ir.core.graph_walk import function_nodes


def _node_owners(module):
    result: dict[str, set[str]] = defaultdict(set)
    for function in module.functions:
        for node in function_nodes(module, function):
            result[node.id].add(function.name)
    return dict(result)


def _single_owner(owners, node_id):
    values = owners.get(node_id, set())
    return next(iter(values)) if len(values) == 1 else None


def _user_map(module):
    result: dict[str, list[Node]] = defaultdict(list)
    for node in module.nodes:
        for value in dict.fromkeys(node.inputs):
            result[value].append(node)
    return {key: tuple(value) for key, value in result.items()}


def _users_from_nodes(nodes):
    result: dict[str, list[str]] = defaultdict(list)
    for node in nodes:
        for value in dict.fromkeys(node.inputs):
            result[value].append(node.id)
    return result


def _call_sites(module):
    result: dict[str, list[Node]] = defaultdict(list)
    live = {
        node.id
        for function in module.functions
        for node in function_nodes(module, function)
    }
    for node in module.nodes:
        if node.id in live and node.op == "builtin.call":
            result[str(node.attrs["callee"])].append(node)
    return {key: tuple(value) for key, value in result.items()}
