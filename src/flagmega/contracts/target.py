# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target services consumed by the compiler and generic passes."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from flagmega.contracts.hardware_model import CostCalibration, HardwareModel
from flagmega.contracts.pass_api import TargetExtensionRegistry
from flagmega.ir.core.model import IRModule, Node, canonical_attributes
from flagmega.ir.schemas.decode_geometry import entry_token_dimension
from flagmega.ir.types import StorageLayout
from flagmega.ir.types.dim_expr import Dimension
from flagmega.ir.types.distributed_type import Placement


class TargetCapability(Protocol):
    @property
    def schema(self) -> str: ...
    @property
    def max_shared_memory_bytes(self) -> int: ...
    @property
    def features(self) -> frozenset[str]: ...

    def supports(self, requirements: Sequence[str]) -> bool: ...
    def to_snapshot(self) -> dict[str, object]: ...


class ImplementationCatalog(Protocol):
    @property
    def name(self) -> str: ...
    @property
    def backend_name(self) -> str: ...
    @property
    def implementations(self) -> tuple[Any, ...]: ...

    def find(self, family: str, **filters: object) -> tuple[Any, ...]: ...
    def implementation(self, impl_id: str) -> Any | None: ...


class TargetMachine(Protocol):
    name: str
    policy_version: str
    codegen_platform: str
    codegen_architecture: str
    capability: TargetCapability
    topology: Any

    def paged_attention_split_plan(
        self, module: IRModule, domains: tuple[Placement, ...]
    ) -> tuple[int, int] | None: ...
    def annotate_workspaces(self, node: Node, candidates: tuple[Any, ...], module: IRModule, *,
                            mesh_hierarchy: Any) -> tuple[Any, ...]: ...


class TargetExecutionDomainPolicy(Protocol):
    def supports_ordinary_decode(self, module: IRModule) -> bool: ...
    def prepare_ordinary_decode_graph(self, module: IRModule) -> IRModule: ...
    def supports_ordinary_dense_decode(self, module: IRModule) -> bool: ...


@dataclass(frozen=True)
class ModuleProfile:
    scope: str | None
    token_dimension: Dimension | None
    hidden_size: int | None
    layer: int | None
    kernel_program_kind: str | None
    has_kernel_program_partition: bool
    ops: frozenset[str]
    metadata_flags: Mapping[str, object]
    module: IRModule = field(repr=False, compare=False)

    @classmethod
    def from_module(cls, module: IRModule) -> ModuleProfile:
        metadata = module.metadata
        return cls(
            scope=metadata.get("scope"),
            token_dimension=entry_token_dimension(module), hidden_size=metadata.get("hidden_size"),
            layer=metadata.get("layer"), kernel_program_kind=metadata.get("kernel_program_kind"),
            has_kernel_program_partition=bool(metadata.get("kernel_program_partition")),
            ops=frozenset(node.op for node in module.nodes),
            metadata_flags=canonical_attributes(metadata), module=module,
        )


@dataclass(frozen=True)
class TargetBuildContext:
    target_name: str
    topology: Any = None
    placement: Placement | None = None
    bufferize_opt_level: str | None = None
    heterogeneous_protocol: str | None = None
    codegen_backend: str | None = None
    module_profile: ModuleProfile | None = None
    catalog_provider: Callable[[str, str], ImplementationCatalog | None] | None = None
    execution_policy: str | None = None
    worker_count: int | None = None
    weight_quantization: str | None = None


@runtime_checkable
class TargetPlugin(Protocol):
    """Target data and extension points consumed by the staged compiler."""

    @property
    def hardware(self) -> HardwareModel: ...
    def supported_quant_encodings(self) -> frozenset[str]: ...
    def preferred_weight_layout(self, encoding: str, op_kind: str, shape: tuple[int, ...]) -> StorageLayout: ...
    def register_graph_rewrites(self, registry: TargetExtensionRegistry) -> None: ...
    def register_fusion_policies(self, registry: TargetExtensionRegistry) -> None: ...
    def register_schedule_rules(self, registry: TargetExtensionRegistry) -> None: ...
    def cost_calibration(self) -> CostCalibration: ...
    def verify_ir(self, module: IRModule) -> None: ...


Target = TargetPlugin

_target_implementation_catalog_loader: Callable[[str], ImplementationCatalog | None] | None = None


def register_target_implementation_catalog_loader(
    loader: Callable[[str], ImplementationCatalog | None],
) -> None:
    """Register the host-owned lookup used to restore catalog defaults on resume."""
    global _target_implementation_catalog_loader
    _target_implementation_catalog_loader = loader


def resolve_target_implementation_catalog(target_name: str) -> ImplementationCatalog | None:
    """Resolve a target's current implementation catalog through the host seam."""
    if _target_implementation_catalog_loader is None:
        return None
    return _target_implementation_catalog_loader(target_name)


_target_resolver: Callable[[str], Target] | None = None


def register_target_resolver(resolver: Callable[[str], Target]) -> None:
    """Register the host service that resolves an explicitly named target."""
    global _target_resolver
    _target_resolver = resolver


def resolve_target(name: str) -> Target:
    if _target_resolver is None:
        raise RuntimeError("No target resolver is registered.")
    return _target_resolver(name)
