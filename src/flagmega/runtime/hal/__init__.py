# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Orthogonal HostHal (OS) and DeviceHal (accelerator) abstractions."""

from contextlib import nullcontext

from flagmega.errors import RuntimeContractError
from flagmega.runtime.hal.amd.hal import AmdDeviceHal
from flagmega.runtime.hal.ascend.hal import AscendDeviceHal
from flagmega.runtime.hal.base import BaseDeviceHal, DeviceHal
from flagmega.runtime.hal.base import DeviceProperties as DeviceProperties
from flagmega.runtime.hal.base import DiagnosticTargetSpec as DiagnosticTargetSpec
from flagmega.runtime.hal.canaan.hal import CanaanDeviceHal
from flagmega.runtime.hal.cpu.hal import CpuDeviceHal
from flagmega.runtime.hal.enflame.hal import EnflameDeviceHal
from flagmega.runtime.hal.hexagon.hal import HexagonDeviceHal
from flagmega.runtime.hal.host import BaseHostHal, HostHal, LinuxHostHal, current_host_hal
from flagmega.runtime.hal.iluvatar.hal import IluvatarDeviceHal
from flagmega.runtime.hal.listenai.hal import ListenAIDeviceHal
from flagmega.runtime.hal.nvidia.hal import NvidiaDeviceHal
from flagmega.runtime.hal.spacemit.hal import SpacemitDeviceHal
from flagmega.runtime.hal.tsingmicro.hal import TsingmicroDeviceHal


def builtin_device_hals() -> tuple[DeviceHal, ...]:
    return (
        NvidiaDeviceHal(), AmdDeviceHal(), AscendDeviceHal(),
        IluvatarDeviceHal(), ListenAIDeviceHal(), CpuDeviceHal(),
        SpacemitDeviceHal(), EnflameDeviceHal(), HexagonDeviceHal(),
        TsingmicroDeviceHal(), CanaanDeviceHal(),
    )


_BUILTIN_HALS = builtin_device_hals()


def builtin_device_hal(target: str) -> DeviceHal:
    return next((hal for hal in _BUILTIN_HALS if hal.supports_target(target)), BaseDeviceHal())


def validate_target_device(device, target: str, hal: DeviceHal | None) -> None:
    """Apply target admission and enforce ownership of explicit native device names."""
    validate = getattr(hal if hal is not None else builtin_device_hal(target), "validate_target_device", None)
    if validate is not None:
        validate(device, target)
    kind = str(device).partition(":")[0]
    if kind == "cpu":
        return
    for native_hal in _BUILTIN_HALS:
        if native_hal.is_unified_memory and native_hal.device_type == kind and not native_hal.supports_target(target):
            validate = getattr(native_hal, "validate_target_device", None)
            if validate is not None:
                validate(device, target)


def device_hal_for_type(device_type: str) -> DeviceHal | None:
    """Resolve a built-in DeviceHal owning the given PyTorch accelerator device type."""
    if device_type == "cpu":
        return None
    return next(
        (hal for hal in _BUILTIN_HALS if hal.device_type == device_type and not hal.is_unified_memory),
        None,
    )


def device_hal_for_device(torch, device) -> DeviceHal:
    """Resolve the built-in DeviceHal for an injected ``(torch, device)`` pair."""
    kind = _device_kind(device)
    if kind == "cpu":
        return next(hal for hal in _BUILTIN_HALS if hal.platform == "cpu")
    if kind == "cuda" and getattr(getattr(torch, "version", None), "hip", None):
        return next(hal for hal in _BUILTIN_HALS if hal.platform == "amd")
    return device_hal_for_type(kind) or BaseDeviceHal()


def accelerator_device_types() -> frozenset[str]:
    """PyTorch accelerator device types registered across built-in DeviceHals."""
    return frozenset(
        hal.device_type for hal in _BUILTIN_HALS
        if hal.device_type != "cpu" and not hal.is_unified_memory
    )


def hal_stream_attrs() -> tuple[str, ...]:
    """Unique PyTorch stream handle attribute names declared by built-in HALs."""
    return tuple(dict.fromkeys(
        hal.stream_attr for hal in _BUILTIN_HALS
        if hal.device_type != "cpu" and not hal.is_unified_memory and hal.stream_attr
    ))


ACCELERATOR_TYPES = accelerator_device_types()


def _device_kind(device) -> str:
    kind = getattr(device, "type", None)
    if kind is None:
        kind = "cuda" if device is None else str(device).partition(":")[0]
    return kind


def prepare_device_io(torch, device) -> None:
    """Ask the owning DeviceHal to register its PyTorch device extension."""
    hal = device_hal_for_type(_device_kind(device))
    if hal is not None:
        hal.prepare_device_io(torch)


def device_namespace(torch, device):
    """Return the accelerator PyTorch namespace from the owning DeviceHal, or None for host."""
    hal = device_hal_for_type(_device_kind(device))
    return None if hal is None else hal.device_namespace(torch)


def device_context(torch, device):
    """Return the active device context manager for ``device``."""
    hal = device_hal_for_type(_device_kind(device))
    return nullcontext() if hal is None else hal.device_context(torch, device)


def stream_pointer(stream):
    for name in hal_stream_attrs():
        if hasattr(stream, name):
            return getattr(stream, name)
    return stream


def stream_handle(stream) -> int:
    return int(stream_pointer(stream))


def torch_stream(namespace, device, stream):
    """Resolve a prepared launch's raw stream handle for PyTorch event timing or capture."""
    args = () if device is None else (device,)
    if stream is None:
        return namespace.current_stream(*args)
    if hasattr(stream, "record_event"):
        return stream
    pointer = stream_handle(stream)
    current = namespace.current_stream(*args)
    if stream_handle(current) == pointer:
        return current
    external = getattr(namespace, "ExternalStream", None)
    if external is not None:
        return external(pointer) if device is None else external(pointer, device=device)
    default = namespace.default_stream(*args)
    if stream_handle(default) == pointer:
        return default
    raise RuntimeContractError(
        "This PyTorch backend cannot wrap an external stream handle. "
        "Pass the PyTorch stream object or select it as the current stream."
    )


def device_graph_cls(torch, device):
    hal = device_hal_for_type(_device_kind(device))
    return None if hal is None else hal.graph_cls(torch)


def device_graph_ctx(torch, device):
    hal = device_hal_for_type(_device_kind(device))
    return None if hal is None else hal.graph_ctx(torch)


def device_graph_pool_handle(torch, device):
    hal = device_hal_for_type(_device_kind(device))
    return None if hal is None else hal.graph_pool_handle(torch)


def make_event(torch, device, *, enable_timing=False):
    return device_namespace(torch, device).Event(enable_timing=enable_timing)


def make_stream(torch, device):
    namespace = device_namespace(torch, device)
    if namespace is None:
        raise RuntimeContractError(f"Device {device!r} does not provide streams.")
    return namespace.Stream(device=device)


def synchronize_device(torch, device) -> None:
    namespace = device_namespace(torch, device)
    if namespace is not None:
        namespace.synchronize(device)


def is_capturing(torch, device) -> bool:
    hal = device_hal_for_type(_device_kind(device))
    return False if hal is None else hal.is_capturing(torch, device)


def active_device_hal(device=None, *, target: str | None = None) -> DeviceHal:
    """Resolve the active DeviceHal from an explicit target or runtime device."""
    if target is not None:
        return builtin_device_hal(target)
    kind = None if device is None else (getattr(device, "type", None) or str(device).partition(":")[0])
    if kind == "cpu":
        return next(hal for hal in _BUILTIN_HALS if hal.platform == "cpu")
    if kind is not None and kind != "cuda":
        matched = device_hal_for_type(kind)
        if matched is not None:
            return matched
    try:
        import torch

        if getattr(torch.version, "hip", None):
            return next(hal for hal in _BUILTIN_HALS if hal.platform == "amd")
        if kind is None or kind == "cuda":
            return next(hal for hal in _BUILTIN_HALS if hal.platform == "nvidia")
    except ImportError:
        pass
    return BaseDeviceHal()


__all__ = [
    "ACCELERATOR_TYPES",
    "AmdDeviceHal",
    "AscendDeviceHal",
    "BaseDeviceHal",
    "BaseHostHal",
    "CanaanDeviceHal",
    "CpuDeviceHal",
    "DeviceHal",
    "DeviceProperties",
    "DiagnosticTargetSpec",
    "EnflameDeviceHal",
    "HexagonDeviceHal",
    "HostHal",
    "IluvatarDeviceHal",
    "LinuxHostHal",
    "NvidiaDeviceHal",
    "SpacemitDeviceHal",
    "accelerator_device_types",
    "active_device_hal",
    "builtin_device_hal",
    "builtin_device_hals",
    "current_host_hal",
    "device_context",
    "device_graph_cls",
    "device_graph_ctx",
    "device_graph_pool_handle",
    "device_hal_for_device",
    "device_hal_for_type",
    "device_namespace",
    "hal_stream_attrs",
    "is_capturing",
    "make_event",
    "make_stream",
    "prepare_device_io",
    "stream_handle",
    "stream_pointer",
    "synchronize_device",
    "torch_stream",
]
