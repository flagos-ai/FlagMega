# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Evaluator bridges for materializing constant recipes and fused bank fields."""

from __future__ import annotations

from flagmega.errors import ArtifactError


def iter_numpy_materialized_constant_assets(*args, **kwargs):
    from flagmega.evaluator import iter_numpy_materialized_constant_assets as materialize

    return materialize(*args, **kwargs)


def materialize_numpy_recipe(*args, **kwargs):
    from flagmega.evaluator.backends.numpy_backend import materialize_numpy_recipe as materialize

    return materialize(*args, **kwargs)


def _source_tensor(checkpoint, buffer, module=None):
    """Load a readonly buffer's contents from its checkpoint source(s)."""
    keys = getattr(buffer, "fused_weight_keys", ()) or (buffer.weight_key,)
    if len(keys) == 1:
        return checkpoint.load_tensor(keys[0], device="cpu")
    if module is None:
        raise ArtifactError(
            f"Fused readonly buffer {buffer.id!r} cannot be assembled without "
            "the module that declares its parameter-bank field program."
        )
    return _replay_bank_field(checkpoint, buffer, module)


def _replay_bank_field(checkpoint, buffer, module):
    """Assemble a fused buffer by replaying its bank field's own program."""
    from flagmega.evaluator.backends.torch_backend import CheckpointWeightResolver
    from flagmega.evaluator.core.context import EvaluationContext
    from flagmega.ir.ops.builtin.parameter_bank import ParameterBankValue

    group = str(buffer.rdata_group or buffer.source_node or "")
    node = next(
        (
            value
            for value in module.nodes
            if value.attrs.get("schema") is not None and group.startswith(f"{value.id}.")
        ),
        None,
    )
    if node is None:
        raise ArtifactError(f"Fused readonly buffer {buffer.id!r} names no parameter bank.")
    name = group[len(node.id) + 1:]
    index = next(
        (
            ordinal
            for ordinal, field in enumerate(node.attrs["schema"].fields)
            if field.name == name
        ),
        None,
    )
    if index is None:
        raise ArtifactError(
            f"Fused readonly buffer {buffer.id!r} matches no parameter-bank "
            f"field (looked for {name!r})."
        )
    import torch

    context = EvaluationContext(
        module,
        torch=torch,
        inputs={},
        weights=CheckpointWeightResolver(checkpoint, device="cpu"),
        constant_assets={},
    )
    return ParameterBankValue(node, context).row(int(buffer.group_index or 0))[index]


__all__ = [
    "_replay_bank_field",
    "_source_tensor",
    "iter_numpy_materialized_constant_assets",
    "materialize_numpy_recipe",
]
