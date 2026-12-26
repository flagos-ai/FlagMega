# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify frozen constant recipes and their graph bindings."""

from __future__ import annotations

from flagmega.errors import IRVerificationError
from flagmega.ir.core.model import IRModule, logical_type
from flagmega.ir.ops.core import get_definition


def _verify_recipe_graph(recipe, dialect: str, stage: str, entry: str) -> None:
    """Check one recipe's closed graph, once per recipe object identity.

    A frozen recipe is a closed, immutable graph. Verifiers declaring that
    validity depends only on nodes/local inputs retain their proof when the
    parent changes stage. Other verifiers remain keyed by the ambient context.
    """

    from flagmega.ir.core.verify import _VERIFIED_RECIPES

    verifiers = tuple(getattr(method, "__func__", method) for method in (
        get_definition(op).verify for op in dict.fromkeys(node.op for node in recipe.nodes)))
    context_independent = all(getattr(method, "_flagmega_context_independent", False) for method in verifiers)
    context = () if context_independent else (dialect, stage, entry)
    key = (id(recipe), verifiers, context)
    if _VERIFIED_RECIPES.get(key) is recipe:
        return
    local: dict[str, object] = {}
    # A recipe is a closed graph and its op verification only needs the
    # recipe-local node table plus dialect/stage. ``replace(module, ...)``
    # recursively re-froze the complete multi-megabyte module metadata for
    # every recipe, turning verification into O(recipes * module metadata).
    recipe_view = IRModule(dialect=dialect, stage=stage, nodes=recipe.nodes, functions=(), entry=entry)
    for node in recipe.nodes:
        if node.id in local:
            raise IRVerificationError(
                f"Constant recipe {recipe.id!r} has duplicate node {node.id!r}.",
                stage=stage,
                node_id=node.id,
            )
        missing = set(node.inputs) - set(local)
        if missing:
            raise IRVerificationError(
                f"Constant recipe {recipe.id!r} node {node.id!r} has non-topological inputs {sorted(missing)}.",
                stage=stage,
                node_id=node.id,
            )
        definition = get_definition(node.op)
        definition.verify(node, recipe_view)
        is_source = definition.constant_source and not node.inputs and node.effect.is_pure
        is_expression = (
            definition.const_evaluable
            and definition.deterministic
            and node.effect.is_pure
            and bool(node.inputs)
            and all(value in local for value in node.inputs)
        )
        if not is_source and not is_expression:
            raise IRVerificationError(
                f"Constant recipe {recipe.id!r} contains non-constant op {node.op!r}.",
                stage=stage,
                node_id=node.id,
            )
        local[node.id] = node
    if len(set(recipe.outputs)) != len(recipe.outputs):
        raise IRVerificationError(f"Constant recipe {recipe.id!r} has duplicate outputs.", stage=stage)
    for output in recipe.outputs:
        if output not in local:
            raise IRVerificationError(
                f"Constant recipe {recipe.id!r} output {output!r} does not exist.", stage=stage)
    _VERIFIED_RECIPES[key] = recipe


def _verify_constant_recipes(module: IRModule, assets) -> None:
    recipe_map = {recipe.id: recipe for recipe in module.constant_recipes}
    if len(recipe_map) != len(module.constant_recipes):
        raise IRVerificationError("Constant recipe ids must be unique.", stage=module.stage)
    asset_map = {
        (
            str(node.attrs["recipe"]) if node.op == "builtin.const_asset" else str(node.metadata["constant_recipe"]),
            str(node.attrs["output"]) if node.op == "builtin.const_asset" else str(node.metadata["constant_output"]),
        ): node
        for node in assets
    }
    if len(asset_map) != len(assets):
        raise IRVerificationError("Constant asset recipe/output bindings must be unique.", stage=module.stage)

    for recipe in module.constant_recipes:
        _verify_recipe_graph(recipe, module.dialect, module.stage, module.entry)
        for output in recipe.outputs:
            asset = asset_map.get((recipe.id, output))
            if asset is None:
                raise IRVerificationError(
                    f"Constant recipe {recipe.id!r} output {output!r} has no main-graph asset.", stage=module.stage)
            recipe_output_type = recipe.node_map[output].type
            if (
                asset.type != recipe_output_type
                and logical_type(asset.type) != logical_type(recipe_output_type)
            ):
                raise IRVerificationError(
                    f"Constant asset {asset.id!r} type does not match recipe output {output!r}.",
                    stage=module.stage,
                    node_id=asset.id,
                )
    for (recipe_id, output), asset in asset_map.items():
        recipe = recipe_map.get(recipe_id)
        if recipe is None or output not in recipe.outputs:
            raise IRVerificationError(
                f"Constant asset {asset.id!r} references unknown recipe output {recipe_id!r}/{output!r}.",
                stage=module.stage,
                node_id=asset.id,
            )
