# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Evaluator-backed implementation of the L1 ConstantMaterializer protocol."""

from __future__ import annotations

from typing import Any

from flagmega.errors import ArtifactError


class EvaluatorConstantMaterializer:
    """Satisfies ``flagmega.contracts.evaluator.ConstantMaterializer`` using the evaluator."""

    def iter_numpy_constant_assets(self, *args: Any, **kwargs: Any) -> Any:
        from flagmega.compiler.core.evaluator import iter_numpy_materialized_constant_assets

        return iter_numpy_materialized_constant_assets(*args, **kwargs)

    def materialize_numpy_recipe(self, *args: Any, **kwargs: Any) -> Any:
        from flagmega.compiler.core.evaluator.backends.numpy_backend import materialize_numpy_recipe

        return materialize_numpy_recipe(*args, **kwargs)

    def create_numpy_storage_reader(self) -> Any:
        from flagmega.compiler.core.evaluator.backends.numpy_backend import NumpyStorageReader

        return NumpyStorageReader()

    def replay_parameter_bank_field(self, checkpoint: Any, buffer: Any, module: Any) -> Any:
        """Assemble a fused buffer by replaying its bank field's own program."""
        import torch

        from flagmega.compiler.core.evaluator.backends.torch_backend import CheckpointWeightResolver
        from flagmega.compiler.core.evaluator.core.context import EvaluationContext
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
        context = EvaluationContext(
            module,
            torch=torch,
            inputs={},
            weights=CheckpointWeightResolver(checkpoint, device="cpu"),
            constant_assets={},
        )
        return ParameterBankValue(node, context).row(int(buffer.group_index or 0))[index]

    def quantize_int8_blocks(self, values: Any, scale_dtype: Any, scheme: str) -> tuple[Any, Any]:
        import flagmega.compiler.core.evaluator.providers  # noqa: F401
        from flagmega.ir.ops.core import get_evaluation_helper

        return get_evaluation_helper("quantize_int8_blocks")(values, scale_dtype, scheme)


__all__ = ["EvaluatorConstantMaterializer"]
