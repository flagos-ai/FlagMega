# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Protocol-injected materialization bridges for constant recipes and fused bank fields."""

from __future__ import annotations

from flagmega.contracts.evaluator import load_constant_materializer
from flagmega.errors import ArtifactError


def iter_numpy_materialized_constant_assets(*args, **kwargs):
    return load_constant_materializer().iter_numpy_constant_assets(*args, **kwargs)


def materialize_numpy_recipe(*args, **kwargs):
    return load_constant_materializer().materialize_numpy_recipe(*args, **kwargs)


def create_numpy_storage_reader():
    return load_constant_materializer().create_numpy_storage_reader()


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
    return load_constant_materializer().replay_parameter_bank_field(checkpoint, buffer, module)


__all__ = [
    "_replay_bank_field",
    "_source_tensor",
    "create_numpy_storage_reader",
    "iter_numpy_materialized_constant_assets",
    "materialize_numpy_recipe",
]
