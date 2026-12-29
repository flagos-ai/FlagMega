# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Vendor-neutral explicit device-graph construction and update protocols."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

GraphCopyKind = Literal["h2d", "d2h", "d2d", "h2h"]
_VALID_COPY_KINDS = frozenset({"h2d", "d2h", "d2d", "h2h"})


def _require_nonempty(value: str, label: str) -> None:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{label} must be a non-empty stripped string, got {value!r}.")


def _require_dims(dims: tuple[int, int, int], label: str) -> tuple[int, int, int]:
    if len(dims) != 3 or any(type(v) is not int or v <= 0 for v in dims):
        raise ValueError(f"{label} must be a 3-tuple of positive ints, got {dims!r}.")
    return dims


@dataclass(frozen=True)
class GraphKernelNodeSpec:
    """Explicit kernel node descriptor for ``ExecutionGraphBuilder``."""

    node_id: str
    function_handle: int
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    shared_mem_bytes: int = 0
    kernel_params: tuple[Any, ...] = ()
    depends_on: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_nonempty(self.node_id, "GraphKernelNodeSpec.node_id")
        if type(self.function_handle) is not int or self.function_handle < 0:
            raise ValueError("GraphKernelNodeSpec.function_handle must be a non-negative int.")
        object.__setattr__(self, "grid", _require_dims(tuple(self.grid), "GraphKernelNodeSpec.grid"))
        object.__setattr__(self, "block", _require_dims(tuple(self.block), "GraphKernelNodeSpec.block"))
        if type(self.shared_mem_bytes) is not int or self.shared_mem_bytes < 0:
            raise ValueError("GraphKernelNodeSpec.shared_mem_bytes must be a non-negative int.")
        object.__setattr__(self, "kernel_params", tuple(self.kernel_params))
        object.__setattr__(self, "depends_on", tuple(self.depends_on))


@dataclass(frozen=True)
class GraphMemcpyNodeSpec:
    """Explicit asynchronous memory copy node descriptor for ``ExecutionGraphBuilder``."""

    node_id: str
    dst_ptr: int
    src_ptr: int
    nbytes: int
    copy_kind: GraphCopyKind
    depends_on: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_nonempty(self.node_id, "GraphMemcpyNodeSpec.node_id")
        if type(self.dst_ptr) is not int or self.dst_ptr < 0:
            raise ValueError("GraphMemcpyNodeSpec.dst_ptr must be a non-negative int.")
        if type(self.src_ptr) is not int or self.src_ptr < 0:
            raise ValueError("GraphMemcpyNodeSpec.src_ptr must be a non-negative int.")
        if type(self.nbytes) is not int or self.nbytes < 0:
            raise ValueError("GraphMemcpyNodeSpec.nbytes must be a non-negative int.")
        if self.copy_kind not in _VALID_COPY_KINDS:
            raise ValueError(f"Unknown GraphMemcpyNodeSpec.copy_kind {self.copy_kind!r}.")
        object.__setattr__(self, "depends_on", tuple(self.depends_on))


@dataclass(frozen=True)
class GraphHostNodeSpec:
    """Explicit host callback node descriptor for ``ExecutionGraphBuilder``."""

    node_id: str
    callback: Callable[[Any], None]
    user_data: Any = None
    depends_on: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_nonempty(self.node_id, "GraphHostNodeSpec.node_id")
        if not callable(self.callback):
            raise ValueError("GraphHostNodeSpec.callback must be callable.")
        object.__setattr__(self, "depends_on", tuple(self.depends_on))


class ExecutableDeviceGraph(Protocol):
    """Instantiated explicit device graph supporting replay and in-place memcpy updates."""

    @property
    def node_ids(self) -> tuple[str, ...]: ...
    def launch(self, stream: Any) -> None: ...
    def update_memcpy_node(
        self,
        node_id: str,
        *,
        dst_ptr: int,
        src_ptr: int,
        nbytes: int,
        copy_kind: GraphCopyKind = "h2d",
    ) -> None: ...
    def close(self) -> None: ...


class ExecutionGraphBuilder(Protocol):
    """Hardware-agnostic explicit graph builder (e.g. NVIDIA ``cuGraphAddNode``)."""

    def add_kernel_node(self, spec: GraphKernelNodeSpec) -> None: ...
    def add_memcpy_node(self, spec: GraphMemcpyNodeSpec) -> None: ...
    def add_host_node(self, spec: GraphHostNodeSpec) -> None: ...
    def instantiate(self) -> ExecutableDeviceGraph: ...


def validate_dependency_ids(
    node_id: str,
    depends_on: Sequence[str],
    existing: Sequence[str] | set[str] | dict[str, Any],
) -> tuple[str, ...]:
    """Validate that ``node_id`` is fresh and all dependencies already exist in topological order."""
    if node_id in existing:
        raise ValueError(f"Duplicate graph node id {node_id!r}.")
    seen: set[str] = set()
    ordered: list[str] = []
    for dep in depends_on:
        if dep not in existing:
            raise ValueError(f"Graph node {node_id!r} references unknown or later dependency {dep!r}.")
        if dep not in seen:
            seen.add(dep)
            ordered.append(dep)
    return tuple(ordered)


__all__ = [
    "ExecutableDeviceGraph",
    "ExecutionGraphBuilder",
    "GraphCopyKind",
    "GraphHostNodeSpec",
    "GraphKernelNodeSpec",
    "GraphMemcpyNodeSpec",
    "validate_dependency_ids",
]
