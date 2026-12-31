# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Provider declarations for legacy execution packages and framework bindings."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class VectorCoreFields:
    selection_fields: Mapping[str, str]
    persistent_field: str
    options_field: str


@dataclass(frozen=True)
class LaunchPolicy:
    root_threads: int | None = None
    root_thread_floor: int = 0
    root_single_warp: bool = False
    native_thread_floor: int = 0
    native_plan_field: str | None = None
    block_stride_period: int = 0
    block_stride_padding: int = 0
    projected_phases: bool = False
    programmatic_launch_minimum_major: int | None = None
    vector_core: VectorCoreFields | None = None

    def threads(self, warps, warp_size):
        if self.root_threads is not None:
            return self.root_threads
        return max((1 if self.root_single_warp else warps) * warp_size, self.root_thread_floor)


@dataclass(frozen=True)
class ProviderConventions:
    launches: Mapping[str, LaunchPolicy] = field(default_factory=dict)
    phase_roles: Mapping[str, str] = field(default_factory=dict)
    fixed_projection_architectures: frozenset[str] = frozenset()
    layout_metadata_fields: Mapping[str, str] = field(default_factory=dict)
    launch_attestation_fields: tuple[str, ...] = ()
    reserved_arguments: frozenset[str] = frozenset()
    vectorized_q8_architectures: frozenset[str] = frozenset()
    framework_devices: Mapping[str, str] = field(default_factory=dict)
    verify_native_build: Callable | None = None


_DEFAULT_LAUNCH = LaunchPolicy()
_conventions = ProviderConventions()


def register_provider_conventions(conventions: ProviderConventions) -> None:
    """Install the compatibility declarations for persisted package formats."""
    global _conventions
    _conventions = conventions


def launch_policy(platform) -> LaunchPolicy:
    return _conventions.launches.get(platform, _DEFAULT_LAUNCH)


def phase_role(parameters):
    return _conventions.phase_roles.get(parameters.get("variant"))


def fixed_projection_geometry(architecture):
    return architecture in _conventions.fixed_projection_architectures


def layout_flag(metadata, role):
    key = _conventions.layout_metadata_fields.get(role)
    return key is not None and metadata.get(key) is True


def attestation_fields():
    return _conventions.launch_attestation_fields


def provider_reserved_arguments():
    return _conventions.reserved_arguments


def supports_vectorized_q8(architecture):
    return architecture in _conventions.vectorized_q8_architectures


def tensor_device(device):
    return _conventions.framework_devices.get(device, device)


def verify_native_build(codegen, *, target):
    verify = _conventions.verify_native_build
    if verify is None:
        raise RuntimeError("No native package build verifier is registered.")
    verify(codegen, target=target)



def native_package_plan(values):
    fields = {policy.native_plan_field for policy in _conventions.launches.values()} - {None}
    for name in sorted(fields):
        if values.get(name) is not None:
            return name, values[name]
    return None



def persistent_vector_core_partition(partition):
    return any(partition.get(policy.vector_core.persistent_field)
               for policy in _conventions.launches.values() if policy.vector_core is not None)
