# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagMega target registry."""

from importlib import import_module
from threading import RLock

from flagmega.targets.base import (
    Target,
    get_target,
    register_target,
    target_names,
)

_EXPORT_MODULES = {
    "ASCEND_910B_20AIC": "flagmega.targets.topology",
    "ASCEND_910B_24AIC": "flagmega.targets.topology",
    "ASCEND_910C_24AIC": "flagmega.targets.topology",
    "AmdGfx1100Target": "flagmega.targets.amd_gfx1100",
    "AmdGfx1201Target": "flagmega.targets.amd_gfx1201",
    "Ascend910Capability": "flagmega.targets.ascend",
    "Ascend910Machine": "flagmega.targets.ascend",
    "Ascend910Target": "flagmega.targets.ascend_910",
    "DEVICE_TOPOLOGY_SCHEMA": "flagmega.targets.topology",
    "DeviceTopologyProfile": "flagmega.targets.topology",
    "FttTarget": "flagmega.targets.ftt",
    "FttTargetMachine": "flagmega.targets.machine",
    "FttTargetOptions": "flagmega.targets.ftt_options",
    "H20_SXM_78SM": "flagmega.targets.topology",
    "H800_SXM_132SM": "flagmega.targets.topology",
    "IluvatarBiV150Capability": "flagmega.targets.iluvatar_bi_v150",
    "IluvatarBiV150Machine": "flagmega.targets.iluvatar_bi_v150",
    "IluvatarBiV150Target": "flagmega.targets.iluvatar_bi_v150",
    "IluvatarTargetConfig": "flagmega.targets.iluvatar_bi_v150",
    "NvidiaSm120Machine": "flagmega.targets.nvidia_sm120",
    "NvidiaSm120Target": "flagmega.targets.nvidia_sm120",
    "NvidiaSm89Machine": "flagmega.targets.nvidia.machine",
    "NvidiaSm89Target": "flagmega.targets.nvidia_sm89",
    "NvidiaSm90Machine": "flagmega.targets.nvidia.machine",
    "NvidiaSm90Target": "flagmega.targets.nvidia_sm90",
    "PyFttTarget": "flagmega.targets.pyftt",
    "PyFttTargetOptions": "flagmega.targets.ftt_options",
    "RTX_4090_128SM": "flagmega.targets.topology",
    "RTX_5060TI_36SM": "flagmega.targets.topology",
    "RTX_5090_170SM": "flagmega.targets.topology",
    "Sm120Capability": "flagmega.targets.nvidia_sm120",
    "Sm90Capability": "flagmega.targets.nvidia_sm90",
    "bound_transfer_pipeline_to_shared_memory": "flagmega.targets.topology",
    "cost_model_from_topology": "flagmega.targets.topology",
    "default_cooperative_placement": "flagmega.targets.topology",
    "detect_device_topology": "flagmega.targets.topology",
    "detect_device_topology_for_target": "flagmega.targets.topology",
    "resolve_device_topology": "flagmega.targets.topology",
    "topology_preset_names": "flagmega.targets.topology",
}

_BUILTIN_TARGETS = (
    "NvidiaSm90Target",
    "NvidiaSm120Target",
    "IluvatarBiV150Target",
    "NvidiaSm89Target",
    "AmdGfx1100Target",
    "AmdGfx1201Target",
    "Ascend910Target",
)
_BUILTIN_TARGETS_LOCK = RLock()
_BUILTIN_TARGETS_REGISTERED = False


def _register_builtin_targets() -> None:
    global _BUILTIN_TARGETS_REGISTERED
    with _BUILTIN_TARGETS_LOCK:
        if _BUILTIN_TARGETS_REGISTERED:
            return
        targets = tuple(__getattr__(name)() for name in _BUILTIN_TARGETS)
        for target in targets:
            register_target(target)
        _BUILTIN_TARGETS_REGISTERED = True


def __getattr__(name):
    module = _EXPORT_MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


__all__ = [
    "ASCEND_910B_20AIC",
    "ASCEND_910B_24AIC",
    "ASCEND_910C_24AIC",
    "Ascend910Capability",
    "Ascend910Machine",
    "Ascend910Target",
    "DEVICE_TOPOLOGY_SCHEMA",
    "DeviceTopologyProfile",
    "H800_SXM_132SM",
    "H20_SXM_78SM",
    "RTX_4090_128SM",
    "RTX_5060TI_36SM",
    "RTX_5090_170SM",
    "bound_transfer_pipeline_to_shared_memory",
    "cost_model_from_topology",
    "default_cooperative_placement",
    "detect_device_topology",
    "detect_device_topology_for_target",
    "resolve_device_topology",
    "topology_preset_names",
    "IluvatarBiV150Capability",
    "IluvatarBiV150Machine",
    "IluvatarBiV150Target",
    "IluvatarTargetConfig",
    "FttTargetOptions",
    "PyFttTargetOptions",
    "FttTargetMachine",
    "FttTarget",
    "PyFttTarget",
    "NvidiaSm89Machine",
    "NvidiaSm90Target",
    "NvidiaSm90Machine",
    "NvidiaSm120Target",
    "NvidiaSm120Machine",
    "Sm120Capability",
    "Sm90Capability",
    "Target",
    "get_target",
    "register_target",
    "target_names",
]
