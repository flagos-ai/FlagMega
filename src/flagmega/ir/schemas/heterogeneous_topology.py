# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Typed heterogeneous multi-domain hardware topology schema."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from flagmega.errors import IRSchemaError

HETEROGENEOUS_TOPOLOGY_SCHEMA = "flagmega.heterogeneous-topology/v1"
HETEROGENEOUS_TOPOLOGY_KEY = "heterogeneous_topology"
_DOMAIN_KINDS = frozenset({"host", "device"})


def _require_name(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise IRSchemaError(f"{label} must be a non-empty stripped string, got {value!r}.")
    return value


def _require_int(value: object, label: str, *, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise IRSchemaError(f"{label} must be an int >= {minimum}, got {value!r}.")
    return value


def _require_float(value: object, label: str, *, allow_zero: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise IRSchemaError(f"{label} must be a finite number, got {value!r}.")
    try:
        parsed = float(value)
    except OverflowError as error:
        raise IRSchemaError(f"{label} overflows finite float range.") from error
    if not math.isfinite(parsed) or (parsed < 0.0 if allow_zero else parsed <= 0.0):
        bound = ">= 0" if allow_zero else "> 0"
        raise IRSchemaError(f"{label} must be finite and {bound}, got {value!r}.")
    return parsed


def _require_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise IRSchemaError(f"{label} must be a bool, got {value!r}.")
    return value


@dataclass(frozen=True)
class DeviceEndpoint:
    """One heterogeneous device domain (e.g. host:0, gpu:0, gpu_mesh, npu:0)."""

    device_domain: str
    target_name: str
    compute_units: int = 1
    bandwidth_capacity: int = 100
    copy_engines: int = 1
    collective_engines: int = 1
    cross_stream_sync_us: float = 0.0
    memory_capacity_bytes: int | None = None
    domain_kind: str = "device"

    def __post_init__(self) -> None:
        _require_name(self.device_domain, "DeviceEndpoint.device_domain")
        _require_name(self.target_name, "DeviceEndpoint.target_name")
        if self.domain_kind not in _DOMAIN_KINDS:
            raise IRSchemaError(
                f"DeviceEndpoint.domain_kind must be one of {sorted(_DOMAIN_KINDS)}, got {self.domain_kind!r}."
            )
        for label, value in (
            ("compute_units", self.compute_units),
            ("bandwidth_capacity", self.bandwidth_capacity),
            ("copy_engines", self.copy_engines),
            ("collective_engines", self.collective_engines),
        ):
            _require_int(value, f"DeviceEndpoint.{label}", minimum=1)
        sync_us = _require_float(self.cross_stream_sync_us, "DeviceEndpoint.cross_stream_sync_us", allow_zero=True)
        if self.memory_capacity_bytes is not None:
            _require_int(self.memory_capacity_bytes, "DeviceEndpoint.memory_capacity_bytes", minimum=1)
        object.__setattr__(self, "cross_stream_sync_us", sync_us)

    @property
    def is_host(self) -> bool:
        return self.domain_kind == "host"

    def to_data(self) -> dict[str, object]:
        data: dict[str, object] = {
            "device_domain": self.device_domain,
            "target_name": self.target_name,
            "domain_kind": self.domain_kind,
            "compute_units": self.compute_units,
            "bandwidth_capacity": self.bandwidth_capacity,
            "copy_engines": self.copy_engines,
            "collective_engines": self.collective_engines,
            "cross_stream_sync_us": self.cross_stream_sync_us,
        }
        if self.memory_capacity_bytes is not None:
            data["memory_capacity_bytes"] = self.memory_capacity_bytes
        return data

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> DeviceEndpoint:
        if not isinstance(data, Mapping):
            raise IRSchemaError("DeviceEndpoint payload must be a mapping.")
        if "device_domain" not in data or "target_name" not in data:
            raise IRSchemaError("DeviceEndpoint requires device_domain and target_name.")
        raw_mem = data.get("memory_capacity_bytes")
        return cls(
            device_domain=_require_name(data["device_domain"], "DeviceEndpoint.device_domain"),
            target_name=_require_name(data["target_name"], "DeviceEndpoint.target_name"),
            compute_units=_require_int(data.get("compute_units", 1), "DeviceEndpoint.compute_units"),
            bandwidth_capacity=_require_int(data.get("bandwidth_capacity", 100), "DeviceEndpoint.bandwidth_capacity"),
            copy_engines=_require_int(data.get("copy_engines", 1), "DeviceEndpoint.copy_engines"),
            collective_engines=_require_int(data.get("collective_engines", 1), "DeviceEndpoint.collective_engines"),
            cross_stream_sync_us=_require_float(
                data.get("cross_stream_sync_us", 0.0), "DeviceEndpoint.cross_stream_sync_us",
            ),
            memory_capacity_bytes=(
                None if raw_mem is None else _require_int(raw_mem, "DeviceEndpoint.memory_capacity_bytes")
            ),
            domain_kind=_require_name(data.get("domain_kind", "device"), "DeviceEndpoint.domain_kind"),
        )


@dataclass(frozen=True)
class InterconnectLink:
    """Directed interconnect between two heterogeneous device_domains."""

    src_domain: str
    dst_domain: str
    bandwidth_gbps: float
    latency_us: float = 0.0
    engines: int = 1
    zero_copy: bool = False

    def __post_init__(self) -> None:
        _require_name(self.src_domain, "InterconnectLink.src_domain")
        _require_name(self.dst_domain, "InterconnectLink.dst_domain")
        bw = _require_float(self.bandwidth_gbps, "InterconnectLink.bandwidth_gbps", allow_zero=False)
        lat = _require_float(self.latency_us, "InterconnectLink.latency_us", allow_zero=True)
        _require_int(self.engines, "InterconnectLink.engines", minimum=1)
        _require_bool(self.zero_copy, "InterconnectLink.zero_copy")
        object.__setattr__(self, "bandwidth_gbps", bw)
        object.__setattr__(self, "latency_us", lat)

    def transfer_duration_us(self, nbytes: int) -> float:
        if nbytes <= 0 or self.zero_copy:
            return self.latency_us
        return self.latency_us + float(nbytes) / (self.bandwidth_gbps * 1e3)

    def to_data(self) -> dict[str, object]:
        return {
            "src_domain": self.src_domain,
            "dst_domain": self.dst_domain,
            "bandwidth_gbps": self.bandwidth_gbps,
            "latency_us": self.latency_us,
            "engines": self.engines,
            "zero_copy": self.zero_copy,
        }

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> InterconnectLink:
        if not isinstance(data, Mapping):
            raise IRSchemaError("InterconnectLink payload must be a mapping.")
        for key in ("src_domain", "dst_domain", "bandwidth_gbps"):
            if key not in data:
                raise IRSchemaError(f"InterconnectLink requires {key!r}.")
        return cls(
            src_domain=_require_name(data["src_domain"], "InterconnectLink.src_domain"),
            dst_domain=_require_name(data["dst_domain"], "InterconnectLink.dst_domain"),
            bandwidth_gbps=_require_float(data["bandwidth_gbps"], "InterconnectLink.bandwidth_gbps", allow_zero=False),
            latency_us=_require_float(data.get("latency_us", 0.0), "InterconnectLink.latency_us", allow_zero=True),
            engines=_require_int(data.get("engines", 1), "InterconnectLink.engines", minimum=1),
            zero_copy=_require_bool(data.get("zero_copy", False), "InterconnectLink.zero_copy"),
        )


@dataclass(frozen=True)
class HeterogeneousTopology:
    """Multi-domain heterogeneous topology orthogonal to intra-domain SBP/Placement."""

    devices: tuple[DeviceEndpoint, ...]
    links: tuple[InterconnectLink, ...] = ()

    def __post_init__(self) -> None:
        devices = tuple(self.devices)
        links = tuple(self.links)
        if not devices:
            raise IRSchemaError("HeterogeneousTopology requires at least one DeviceEndpoint.")
        if any(not isinstance(item, DeviceEndpoint) for item in devices):
            raise IRSchemaError("HeterogeneousTopology.devices must contain DeviceEndpoint instances.")
        if any(not isinstance(item, InterconnectLink) for item in links):
            raise IRSchemaError("HeterogeneousTopology.links must contain InterconnectLink instances.")
        names = tuple(item.device_domain for item in devices)
        if len(set(names)) != len(names):
            raise IRSchemaError("HeterogeneousTopology device_domain names must be unique.")
        domain_set = frozenset(names)
        link_keys: set[tuple[str, str]] = set()
        for link in links:
            if link.src_domain not in domain_set or link.dst_domain not in domain_set:
                raise IRSchemaError(
                    f"InterconnectLink ({link.src_domain!r} -> {link.dst_domain!r}) references an unknown domain."
                )
            key = (link.src_domain, link.dst_domain)
            if key in link_keys:
                raise IRSchemaError(f"Duplicate InterconnectLink for {key!r}.")
            link_keys.add(key)
        object.__setattr__(self, "devices", devices)
        object.__setattr__(self, "links", links)

    @property
    def device_map(self) -> dict[str, DeviceEndpoint]:
        return {item.device_domain: item for item in self.devices}

    def link_between(self, src_domain: str, dst_domain: str) -> InterconnectLink | None:
        for link in self.links:
            if link.src_domain == src_domain and link.dst_domain == dst_domain:
                return link
        return None

    def to_data(self) -> dict[str, object]:
        return {
            "schema": HETEROGENEOUS_TOPOLOGY_SCHEMA,
            "devices": [item.to_data() for item in self.devices],
            "links": [item.to_data() for item in self.links],
        }

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> HeterogeneousTopology:
        if not isinstance(data, Mapping) or data.get("schema") != HETEROGENEOUS_TOPOLOGY_SCHEMA:
            raise IRSchemaError(f"Expected HeterogeneousTopology schema {HETEROGENEOUS_TOPOLOGY_SCHEMA!r}.")
        raw_devices = data.get("devices", ())
        raw_links = data.get("links", ())
        if not isinstance(raw_devices, Sequence) or isinstance(raw_devices, (str, bytes)):
            raise IRSchemaError("HeterogeneousTopology devices must be a sequence.")
        if not isinstance(raw_links, Sequence) or isinstance(raw_links, (str, bytes)):
            raise IRSchemaError("HeterogeneousTopology links must be a sequence.")
        return cls(
            devices=tuple(DeviceEndpoint.from_data(item) for item in raw_devices),
            links=tuple(InterconnectLink.from_data(item) for item in raw_links),
        )


def module_heterogeneous_topology(module) -> HeterogeneousTopology | None:
    """Return the verified HeterogeneousTopology attached to ``module.metadata``, or None."""
    raw = module.metadata.get(HETEROGENEOUS_TOPOLOGY_KEY)
    if raw is None:
        return None
    return raw if isinstance(raw, HeterogeneousTopology) else HeterogeneousTopology.from_data(raw)


__all__ = [
    "DeviceEndpoint",
    "HETEROGENEOUS_TOPOLOGY_KEY",
    "HETEROGENEOUS_TOPOLOGY_SCHEMA",
    "HeterogeneousTopology",
    "InterconnectLink",
    "module_heterogeneous_topology",
]
