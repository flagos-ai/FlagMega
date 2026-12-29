# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagMega target registry."""

from importlib import import_module
from pathlib import Path
from threading import RLock

from flagmega.compiler.core.targets.base import (
    Target,
    get_target,
    register_target,
    registered_builtin_target_classes,
    target_names,
)

_EXPORT_MODULES = {
    "SpacemitK3Target": "flagmega.compiler.targets.spacemit.k3.target",
    "SpacemitK3Machine": "flagmega.compiler.targets.spacemit.k3.machine",
    "SpacemitK3Capability": "flagmega.compiler.targets.spacemit.k3.capability",
    "EspressifEsp32p4Capability": "flagmega.compiler.targets.espressif.esp32p4.capability",
    "EspressifEsp32p4Machine": "flagmega.compiler.targets.espressif.esp32p4.machine",
    "EspressifEsp32p4Target": "flagmega.compiler.targets.espressif.esp32p4.target",
    "ASCEND_910B_20AIC": "flagmega.compiler.core.targets.topology",
    "ASCEND_910B_24AIC": "flagmega.compiler.core.targets.topology",
    "ASCEND_910C_24AIC": "flagmega.compiler.core.targets.topology",
    "AmdGfx1100Target": "flagmega.compiler.targets.amd.gfx1100.target",
    "AmdGfx1151Target": "flagmega.compiler.targets.amd.gfx1151.target",
    "AmdGfx1201Target": "flagmega.compiler.targets.amd.gfx1201.target",
    "Ascend910Capability": "flagmega.compiler.targets.ascend",
    "Ascend910Machine": "flagmega.compiler.targets.ascend",
    "Ascend910Target": "flagmega.compiler.targets.ascend.c220.target",
    "CpuAarch64Capability": "flagmega.compiler.targets.cpu.aarch64.target",
    "CpuAarch64Machine": "flagmega.compiler.targets.cpu.aarch64.target",
    "CpuAarch64Target": "flagmega.compiler.targets.cpu.aarch64.target",
    "HexagonCapability": "flagmega.compiler.targets.hexagon",
    "HexagonMachine": "flagmega.compiler.targets.hexagon",
    "HexagonTarget": "flagmega.compiler.targets.hexagon",
    "HexagonV73Target": "flagmega.compiler.targets.hexagon.v73.target",
    "HexagonV81Target": "flagmega.compiler.targets.hexagon.v81.target",
    "DEVICE_TOPOLOGY_SCHEMA": "flagmega.compiler.core.targets.topology",
    "DeviceTopologyProfile": "flagmega.compiler.core.targets.topology",
    "EnflameGcu400Capability": "flagmega.compiler.targets.enflame.capability",
    "EnflameGcu400Machine": "flagmega.compiler.targets.enflame.machine",
    "EnflameGcu400Target": "flagmega.compiler.targets.enflame.gcu400.target",
    "FttTargetMachine": "flagmega.compiler.core.targets.machine",
    "FttTargetOptions": "flagmega.compiler.core.targets.options",
    "H20_SXM_78SM": "flagmega.compiler.core.targets.topology",
    "H800_SXM_132SM": "flagmega.compiler.core.targets.topology",
    "IluvatarBiV150Capability": "flagmega.compiler.targets.iluvatar.capability",
    "IluvatarBiV150Machine": "flagmega.compiler.targets.iluvatar.machine",
    "IluvatarMr100Target": "flagmega.compiler.targets.iluvatar.mr100.target",
    "IluvatarBiV150Target": "flagmega.compiler.targets.iluvatar.bi_v150.target",
    "IluvatarTargetConfig": "flagmega.compiler.targets.iluvatar.machine",
    "ListenAINebulaCapability": "flagmega.compiler.targets.listenai.nebula.capability",
    "ListenAINebulaMachine": "flagmega.compiler.targets.listenai.nebula.machine",
    "ListenAINebulaTarget": "flagmega.compiler.targets.listenai.nebula.target",
    "NvidiaSm120Machine": "flagmega.compiler.targets.nvidia.sm120.target",
    "NvidiaSm120Target": "flagmega.compiler.targets.nvidia.sm120.target",
    "NvidiaSm89Machine": "flagmega.compiler.targets.nvidia.machine",
    "NvidiaSm89Target": "flagmega.compiler.targets.nvidia.sm89.target",
    "NvidiaSm90Machine": "flagmega.compiler.targets.nvidia.machine",
    "NvidiaSm90Target": "flagmega.compiler.targets.nvidia.sm90.target",
    "ConfiguredTarget": "flagmega.compiler.core.targets.plugin",
    "PyFttTargetOptions": "flagmega.compiler.core.targets.options",
    "RTX_4090_128SM": "flagmega.compiler.core.targets.topology",
    "RTX_5060TI_36SM": "flagmega.compiler.core.targets.topology",
    "RTX_5090_170SM": "flagmega.compiler.core.targets.topology",
    "Sm120Capability": "flagmega.compiler.targets.nvidia.sm120.target",
    "Sm90Capability": "flagmega.compiler.targets.nvidia.sm90.target",
    "bound_transfer_pipeline_to_shared_memory": "flagmega.compiler.core.targets.topology",
    "cost_model_from_topology": "flagmega.compiler.core.targets.topology",
    "default_cooperative_placement": "flagmega.compiler.core.targets.topology",
    "detect_device_topology": "flagmega.compiler.core.targets.topology",
    "detect_device_topology_for_target": "flagmega.compiler.core.targets.topology",
    "resolve_device_topology": "flagmega.compiler.core.targets.topology",
    "topology_preset_names": "flagmega.compiler.core.targets.topology",
}

_TARGETS_ROOT = Path(__file__).resolve().parent
_BUILTIN_TARGETS_LOCK = RLock()
_BUILTIN_TARGETS_REGISTERED = False


def _discover_target_modules() -> tuple[str, ...]:
    modules: list[str] = []
    for path in sorted(_TARGETS_ROOT.glob("*/*/target.py")):
        vendor, arch = path.parent.parent.name, path.parent.name
        if vendor.startswith((".", "_")) or arch.startswith((".", "_")):
            continue
        modules.append(f"{__name__}.{vendor}.{arch}.target")
    return tuple(modules)


def _register_builtin_targets() -> None:
    global _BUILTIN_TARGETS_REGISTERED
    with _BUILTIN_TARGETS_LOCK:
        if _BUILTIN_TARGETS_REGISTERED:
            return
        for module_name in _discover_target_modules():
            import_module(module_name)
        for target_cls in registered_builtin_target_classes():
            register_target(target_cls())
        _BUILTIN_TARGETS_REGISTERED = True


def __getattr__(name):
    module = _EXPORT_MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


__all__ = [
    "SpacemitK3Target",
    "SpacemitK3Machine",
    "SpacemitK3Capability",
    "EspressifEsp32p4Capability",
    "EspressifEsp32p4Machine",
    "EspressifEsp32p4Target",
    "ASCEND_910B_20AIC",
    "ASCEND_910B_24AIC",
    "ASCEND_910C_24AIC",
    "Ascend910Capability",
    "Ascend910Machine",
    "Ascend910Target",
    "CpuAarch64Capability",
    "CpuAarch64Machine",
    "CpuAarch64Target",
    "HexagonCapability",
    "HexagonMachine",
    "HexagonTarget",
    "HexagonV73Target",
    "HexagonV81Target",
    "DEVICE_TOPOLOGY_SCHEMA",
    "DeviceTopologyProfile",
    "EnflameGcu400Capability",
    "EnflameGcu400Machine",
    "EnflameGcu400Target",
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
    "IluvatarMr100Target",
    "IluvatarTargetConfig",
    "ListenAINebulaCapability",
    "ListenAINebulaMachine",
    "ListenAINebulaTarget",
    "FttTargetOptions",
    "PyFttTargetOptions",
    "FttTargetMachine",
    "ConfiguredTarget",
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
