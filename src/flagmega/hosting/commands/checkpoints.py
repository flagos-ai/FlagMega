# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stable human/agent command-line interface for FlagMega."""

from __future__ import annotations

import argparse
from typing import Any

from flagmega.abi.package.runtime_binding import describe_function_runtime_binding
from flagmega.abi.programs.schedule import describe_function_schedule
from flagmega.compiler.core.selection import emit_plan, override_plan
from flagmega.hosting.commands.response import _ok
from flagmega.ir import IRModule, load_module


def _summary(module: IRModule) -> dict[str, object]:
    return {
        "ir_version": module.ir_version,
        "dialect": module.dialect,
        "stage": module.stage,
        "semantic_hash": module.semantic_hash,
        "entry": module.entry,
        "nodes": len(module.nodes),
        "functions": len(module.functions),
        "constant_phase": str(module.metadata.get("constant_phase", "open")),
        "constant_recipes": len(module.constant_recipes),
        "selection_points": len(module.selection_points),
        "selections": len(module.selections),
    }


def _selection_points(module: IRModule) -> list[dict[str, object]]:
    selected = module.selection_map
    return [
        {
            "id": point.id,
            "kind": point.kind,
            "owner": point.owner,
            "default": point.default_candidate,
            "selected": selected.get(point.id).candidate_id if point.id in selected else None,
            "alternatives": [candidate.to_data() for candidate in point.candidates],
        } for point in module.selection_points
    ]


def _handle_verify(args: argparse.Namespace) -> dict[str, Any]:
    module = load_module(args.input, expected_stage=args.expect_stage, expected_dialect=args.expect_dialect)
    return _ok(args.command, input_semantic_hash=module.semantic_hash, module=_summary(module))


def _handle_inspect(args: argparse.Namespace) -> dict[str, Any]:
    module = load_module(args.input)
    return _ok(
        args.command,
        input_semantic_hash=module.semantic_hash,
        module=_summary(module),
        metadata=dict(module.metadata),
        constant_recipes=[{
            "id": recipe.id,
            "fingerprint": recipe.fingerprint,
            "nodes": len(recipe.nodes),
            "outputs": list(recipe.outputs),
        } for recipe in module.constant_recipes],
        selection_points=_selection_points(module),
    )


def _handle_schedule(args: argparse.Namespace) -> dict[str, Any]:
    module = load_module(
        args.input,
        expected_stage="bufferized_tir",
        expected_dialect="bufferized_tir",
    )
    schedule = describe_function_schedule(
        module,
        function_name=args.function,
    )
    runtime_binding = describe_function_runtime_binding(
        module,
        function_name=args.function,
    )
    return _ok(
        args.command,
        input_semantic_hash=module.semantic_hash,
        schedule=schedule,
        runtime_binding=runtime_binding,
    )


def _handle_diff(args: argparse.Namespace) -> dict[str, Any]:
    lhs = load_module(args.lhs)
    rhs = load_module(args.rhs)
    lhs_nodes = {node.id: node.to_data() for node in lhs.nodes}
    rhs_nodes = {node.id: node.to_data() for node in rhs.nodes}
    changed = sorted(node_id for node_id in lhs_nodes.keys() & rhs_nodes.keys()
                     if lhs_nodes[node_id] != rhs_nodes[node_id])
    lhs_recipes = {recipe.id: recipe.to_data() for recipe in lhs.constant_recipes}
    rhs_recipes = {recipe.id: recipe.to_data() for recipe in rhs.constant_recipes}
    changed_recipes = sorted(recipe_id for recipe_id in lhs_recipes.keys() & rhs_recipes.keys()
                             if lhs_recipes[recipe_id] != rhs_recipes[recipe_id])
    return _ok(
        args.command,
        input_semantic_hash=lhs.semantic_hash,
        output_semantic_hash=rhs.semantic_hash,
        equal=lhs.semantic_hash == rhs.semantic_hash,
        added_nodes=sorted(rhs_nodes.keys() - lhs_nodes.keys()),
        removed_nodes=sorted(lhs_nodes.keys() - rhs_nodes.keys()),
        changed_nodes=changed,
        added_constant_recipes=sorted(rhs_recipes.keys() - lhs_recipes.keys()),
        removed_constant_recipes=sorted(lhs_recipes.keys() - rhs_recipes.keys()),
        changed_constant_recipes=changed_recipes,
    )


def _handle_candidates(args: argparse.Namespace) -> dict[str, Any]:
    module = load_module(args.input)
    return _ok(
        args.command,
        input_semantic_hash=module.semantic_hash,
        selection_points=_selection_points(module),
        next_actions=[{"argv": ["flagmega", "select", args.input, "--point", "POINT", "--candidate", "CANDIDATE"]}],
    )


def _handle_select(args: argparse.Namespace) -> dict[str, Any]:
    module = load_module(args.input)
    plan = override_plan(module, ((args.point, args.candidate), ), rationale=args.rationale)
    output = emit_plan(plan, args.output)
    return _ok(
        args.command,
        input_semantic_hash=module.semantic_hash,
        outputs=[str(output)],
        selection_records=[record.to_data() for record in plan.records],
    )
