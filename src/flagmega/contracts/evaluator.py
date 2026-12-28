# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation services used by core IR."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from flagmega.ir.core.model import Node

OpEvalFn = Callable[["Node", Sequence[Any], Any], Any]


class EvaluateProvider(Protocol):
    @property
    def op_names(self) -> frozenset[str]: ...

    def evaluate(self, node: Node, arguments: Sequence[Any], context: Any) -> Any: ...


class EvaluateDispatcher(Protocol):
    def evaluate_op(self, op_name: str, node: Node, arguments: Sequence[Any], context: Any) -> Any: ...
    def evaluate_fusion(self, fusion: Any, value: Any, context: Any, input_type: Any = None) -> Any: ...
    def evaluate_fused_op(self, definition: type, node: Node, arguments: Sequence[Any], context: Any) -> Any: ...
    def supports_op(self, op_name: str) -> bool: ...


class ConstantMaterializer(Protocol):
    """Compile-time constant recipe evaluation and quantization services injected into artifacts."""

    def iter_numpy_constant_assets(self, *args: Any, **kwargs: Any) -> Any: ...
    def materialize_numpy_recipe(self, *args: Any, **kwargs: Any) -> Any: ...
    def create_numpy_storage_reader(self) -> Any: ...
    def replay_parameter_bank_field(self, checkpoint: Any, buffer: Any, module: Any) -> Any: ...
    def quantize_int8_blocks(self, values: Any, scale_dtype: Any, scheme: str) -> tuple[Any, Any]: ...


_constant_materializer_loader: Callable[[], ConstantMaterializer] | None = None


def register_constant_materializer_loader(loader: Callable[[], ConstantMaterializer]) -> None:
    global _constant_materializer_loader
    _constant_materializer_loader = loader


def load_constant_materializer() -> ConstantMaterializer:
    if _constant_materializer_loader is None:
        raise RuntimeError("No constant materializer has been registered.")
    return _constant_materializer_loader()
