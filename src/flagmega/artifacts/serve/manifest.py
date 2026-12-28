# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Serve manifest schema and compiler-independent runtime descriptors."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from flagmega.abi.package.package_plan import plain_package_value
from flagmega.errors import ArtifactError
from flagmega.ir import (
    AnyType,
    Dimension,
    DistributedType,
    IRType,
    NoneType,
    RefType,
    TensorLayout,
    TensorType,
    TupleType,
)
from flagmega.ir.bufferization.memory_pool import ExpertBank
from flagmega.ir.tir import WorkspaceLifetime
from flagmega.ir.types import data_type_from_data
from flagmega.ir.types.distributed_type import placement_from_data, sbp_from_data

SERVE_ARTIFACT_SCHEMA = "flagmega.serve-artifact/v1"
_COPY_CHUNK_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True)
class ServeExportResult:
    """Summary of exporting a minimal serve-only binary artifact."""

    source_dir: Path
    output_dir: Path
    file_count: int
    total_bytes: int
    manifest_bytes: int
    rdata_bytes: int
    artifact_schema: str = SERVE_ARTIFACT_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_dir": str(self.source_dir),
            "output_dir": str(self.output_dir),
            "artifact_schema": self.artifact_schema,
            "file_count": self.file_count,
            "total_bytes": self.total_bytes,
            "manifest_bytes": self.manifest_bytes,
            "rdata_bytes": self.rdata_bytes,
        }


class ServeBufferPlanProxy:
    """Minimal buffer-plan object reconstructed in <1 ms from serve manifest JSON."""

    def __init__(self, data: Mapping[str, Any], *, expert_bank_data: Mapping[str, Any] | None) -> None:
        self.alignment = int(data.get("alignment", 256))
        self.default_workspace = str(data.get("default_workspace", "workspace"))
        self.expert_bank = ExpertBank.from_data(expert_bank_data) if expert_bank_data is not None else None
        self.function_map = {
            name: SimpleNamespace(
                parameters=tuple((str(node), tuple(str(b) for b in bufs)) for node, bufs in fn["parameters"]),
                outputs=tuple((str(node), tuple(str(b) for b in bufs)) for node, bufs in fn["outputs"]),
            )
            for name, fn in data.get("function_map", {}).items()
        }
        self.memory_space_map = {
            name: SimpleNamespace(
                kind=str(space["kind"]),
                allocation_scope=SimpleNamespace(value=str(space["allocation_scope"])),
                supports_lifetime_reuse=bool(space.get("supports_lifetime_reuse", False)),
            )
            for name, space in data.get("memory_space_map", {}).items()
        }
        self.zeroed_views = {}
        for space, views in data.get("zeroed_views", {}).items():
            if space not in self.memory_space_map:
                raise ArtifactError(f"Unknown zeroed_views storage {space!r}.")
            memory = self.memory_space_map[space]
            if views and (memory.kind == "shared" or memory.allocation_scope.value == "external"):
                raise ArtifactError(f"Unsupported zeroed_views storage {space!r}.")
            ranges = []
            for view in views:
                if (
                    not isinstance(view, (list, tuple))
                    or len(view) != 2
                    or any(type(v) is not int for v in view)
                    or view[0] < 0
                    or view[1] <= 0
                ):
                    raise ArtifactError(f"Invalid zeroed_views range for {space!r}.")
                ranges.append(SimpleNamespace(byte_offset=view[0], byte_size=view[1]))
            self.zeroed_views[space] = tuple(ranges)
        zeroed_role = WorkspaceLifetime.PERSISTENT_ZEROED.buffer_role
        zeroed_buffers = [
            SimpleNamespace(role=zeroed_role, storage=space, weight_key=None, alias=None)
            for space, views in self.zeroed_views.items()
            if views
        ]
        rdata_weight_buffers = [
            SimpleNamespace(
                role=None,
                weight_key=str(item["weight_key"]),
                storage=str(item.get("storage", "rdata")),
                alias=item.get("alias"),
                shape=tuple(int(d) for d in item["shape"]),
                strides=tuple(int(s) for s in item["strides"]),
                dtype=data_type_from_data(item["dtype"]),
                offset=int(item["offset"]),
                mem_span=SimpleNamespace(nbytes=int(item["nbytes"])),
            )
            for item in data.get("rdata_weights", ())
        ]
        self.buffers = tuple(zeroed_buffers + rdata_weight_buffers)
        self.buffer_map: dict[str, Any] = {
            str(buf_id): SimpleNamespace(
                id=str(buf_id),
                dtype=data_type_from_data(desc["dtype"]),
                physical_access_span=SimpleNamespace(nbytes=int(desc["nbytes"])),
            )
            for buf_id, desc in data.get("external_buffers", {}).items()
        }


def _ir_type_from_data(data: Mapping[str, Any]) -> IRType:
    kind = str(data.get("kind") or "")
    if kind == "tensor":
        return TensorType(
            dtype=data_type_from_data(data["dtype"]),
            shape=tuple(Dimension.from_data(axis) for axis in data.get("shape", ())),
            layout=TensorLayout.from_data(data.get("layout") or {}),
        )
    if kind == "tuple":
        return TupleType(
            fields=tuple(_ir_type_from_data(item) for item in data.get("fields", ())),
            is_variadic=bool(data.get("is_variadic", False)),
        )
    if kind == "ref":
        fields = tuple((str(item["name"]), _ir_type_from_data(item["type"])) for item in data.get("fields", ()))
        raw_params = data.get("parameters") or {}
        params = tuple(
            (str(k), _ir_type_from_data(v) if isinstance(v, Mapping) else tuple(int(x) for x in v))
            for k, v in raw_params.items()
        )
        return RefType(name=str(data["name"]), fields=fields, parameters=params)
    if kind == "distributed":
        tensor = _ir_type_from_data(data["tensor"])
        if not isinstance(tensor, TensorType):
            raise ArtifactError("DistributedType in serve manifest must wrap a TensorType.")
        partial = None if data.get("partial") is None else sbp_from_data(data["partial"])
        exclusive = None if data.get("exclusive") is None else sbp_from_data(data["exclusive"])
        return DistributedType(
            tensor=tensor,
            axis_policies=tuple(sbp_from_data(p) for p in data.get("axis_policies", ())),
            placement=placement_from_data(data["placement"]),
            partial=partial,
            exclusive=exclusive,
        )
    if kind == "none":
        return NoneType()
    if kind == "any":
        return AnyType()
    raise ArtifactError(f"Unsupported IR type kind {kind!r} in serve artifact manifest.")


class ServeIRModuleProxy:
    """Minimal IR module proxy reconstructed from serve manifest JSON (zero IR Python exec)."""

    is_serve_artifact = True

    def __init__(self, data: Mapping[str, Any], plan_data: Mapping[str, Any]) -> None:
        self.ir_version = str(data.get("ir_version", "serve/v1"))
        self.entry = str(data["entry"])
        self.semantic_hash = str(data["semantic_hash"])
        self.dialect = str(data.get("dialect", "tir"))
        self.stage = str(data.get("stage", "bufferized_tir"))
        self.metadata = dict(data.get("metadata") or {})
        self.function_map = {
            name: SimpleNamespace(
                name=name,
                parameters=tuple(str(p) for p in fn["parameters"]),
                outputs=tuple(str(o) for o in fn["outputs"]),
            )
            for name, fn in data.get("function_map", {}).items()
        }
        self.functions = tuple(self.function_map.values())
        self.node_map = {
            node_id: SimpleNamespace(
                id=node_id,
                op=str(node["op"]),
                type=_ir_type_from_data(node["type"]),
                attrs=dict(node.get("attrs") or {}),
            )
            for node_id, node in data.get("node_map", {}).items()
        }
        self.nodes = ()
        self.constant_recipes = ()
        self.selection_points = ()
        self.selections = ()
        self.serve_buffer_plan = ServeBufferPlanProxy(
            plan_data,
            expert_bank_data=self.metadata.get("expert_bank"),
        )


def _plain_json(value: Any) -> Any:
    return plain_package_value(value)


def _validate_prog_id(prog_id: str) -> str:
    if (
        not isinstance(prog_id, str)
        or not prog_id
        or prog_id in (".", "..")
        or "/" in prog_id
        or "\\" in prog_id
    ):
        raise ArtifactError(f"Invalid C++ serve bundle program id {prog_id!r}.")
    return prog_id


def _program_token_count(module: Any) -> int:
    entry = module.function_map[module.entry]
    first_param = module.node_map[entry.parameters[0]]
    shape = getattr(first_param.type, "shape", None)
    if not shape:
        return 1
    first = shape[0]
    fixed = getattr(first, "fixed_value", None)
    return int(fixed) if fixed is not None else 1


__all__ = [
    "SERVE_ARTIFACT_SCHEMA",
    "ServeBufferPlanProxy",
    "ServeExportResult",
    "ServeIRModuleProxy",
    "_COPY_CHUNK_BYTES",
    "_plain_json",
    "_program_token_count",
    "_validate_prog_id",
]
