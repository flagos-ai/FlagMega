# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Detect visible accelerator and host capabilities."""

from __future__ import annotations

import ctypes
import os
import platform
import re
import sys
from pathlib import Path
from typing import Any

from flagmega.errors import ArtifactError
from flagmega.serving.registry.hardware.catalog import (
    _CUDA_CC_NAME_MATCHERS,
    _KNOWN_HARDWARE,
    _QUALCOMM_NAME_MATCHERS,
    _ROCM_NAME_MATCHERS,
    HardwareProfile,
    canonicalize_hardware_id,
    normalize_token,
)


def _slugify_unknown_card(vendor: str, device_name: str, arch: str) -> str:
    slug = normalize_token(device_name)
    if slug:
        if not slug.startswith(f"{vendor}-"):
            slug = f"{vendor}-{slug}"
        return slug
    return f"{vendor}-{arch}-unknown"

def _match_nvidia_sku(cc: tuple[int, int], device_name: str, sm_count: int) -> str:
    lowered = re.sub(r"[\W_]+", " ", device_name.casefold())
    for matcher_cc, pattern, sku, expected_sm in _CUDA_CC_NAME_MATCHERS:
        if matcher_cc != cc:
            continue
        if re.search(pattern, lowered) and (expected_sm is None or sm_count == expected_sm or sm_count <= 0):
            return sku
    for matcher_cc, pattern, sku, _ in _CUDA_CC_NAME_MATCHERS:
        if matcher_cc == cc and re.search(pattern, lowered):
            return sku
    return _slugify_unknown_card("nvidia", device_name, f"sm{cc[0]}{cc[1]}")

def _match_rocm_sku(arch: str, device_name: str) -> str:
    lowered = re.sub(r"[\W_]+", " ", device_name.casefold())
    for pattern, sku in _ROCM_NAME_MATCHERS:
        if re.search(pattern, lowered):
            return sku
    return _slugify_unknown_card("amd", device_name, arch or "unknown")

def _detect_cuda_or_hip(torch: Any, device: str) -> HardwareProfile | None:
    if not hasattr(torch, "cuda") or not torch.cuda.is_available():
        return None
    selected = device if device.startswith("cuda") else "cuda:0"
    props = torch.cuda.get_device_properties(selected)
    device_name = str(getattr(props, "name", "") or "")
    sm_count = int(getattr(props, "multi_processor_count", 0) or 0) or None
    vram_bytes = int(getattr(props, "total_memory", 0) or 0) or None
    major = int(getattr(props, "major", 0) or 0)
    minor = int(getattr(props, "minor", 0) or 0)
    cc = (major, minor) if major or minor else None

    if getattr(torch, "corex", False):
        card = canonicalize_hardware_id(device_name)
        if card not in ("iluvatar-mr100", "iluvatar-bi-v150"):
            card = "iluvatar-bi-v150"
        vendor, target, arch, _ = _KNOWN_HARDWARE[card]
        return HardwareProfile(
            vendor=vendor,
            target=target,
            hardware=card,
            arch=arch,
            device=selected,
            device_name=device_name or None,
            sm_count=sm_count,
            vram_bytes=vram_bytes,
            compute_capability=cc,
            detected=True,
        )

    if getattr(getattr(torch, "version", None), "hip", None) is not None:
        raw_arch = str(getattr(props, "gcnArchName", "") or "").split(":")[0].strip().casefold()
        arch = raw_arch or (f"gfx{major}{minor}" if cc is not None else "unknown")
        target = f"amd-{arch}"
        hardware = _match_rocm_sku(arch, device_name)
        return HardwareProfile(
            vendor="amd",
            target=target,
            hardware=hardware,
            arch=arch,
            device=selected,
            device_name=device_name or None,
            sm_count=sm_count,
            vram_bytes=vram_bytes,
            compute_capability=cc,
            detected=True,
        )

    if cc is None:
        return None
    arch = f"sm{cc[0]}{cc[1]}"
    target = f"nvidia-{arch}"
    hardware = _match_nvidia_sku(cc, device_name, sm_count or 0)
    return HardwareProfile(
        vendor="nvidia",
        target=target,
        hardware=hardware,
        arch=arch,
        device=selected,
        device_name=device_name or None,
        sm_count=sm_count,
        vram_bytes=vram_bytes,
        compute_capability=cc,
        detected=True,
    )

def _detect_ascend(torch: Any, device: str) -> HardwareProfile | None:
    npu = getattr(torch, "npu", None)
    if npu is None:
        try:
            import torch_npu  # noqa: F401
        except ImportError:
            return None
        npu = getattr(torch, "npu", None)
    if npu is None or not npu.is_available():
        return None
    selected = device if device.startswith("npu") else "npu:0"
    props = npu.get_device_properties(selected)
    device_name = str(getattr(props, "name", "") or "")
    lowered = device_name.casefold()
    aic = int(getattr(props, "cube_core_num", 0) or 0) or None
    vram_bytes = int(getattr(props, "total_memory", 0) or 0) or None
    if "910c" in lowered or "93" in lowered:
        hardware = "ascend-910c-24aic"
    elif "910b" in lowered:
        hardware = "ascend-910b-20aic" if aic == 20 else "ascend-910b-24aic"
    else:
        hardware = _slugify_unknown_card("ascend", device_name, "910")
    return HardwareProfile(
        vendor="ascend",
        target="ascend-910",
        hardware=hardware,
        arch="910",
        device=selected,
        device_name=device_name or None,
        sm_count=aic,
        vram_bytes=vram_bytes,
        compute_capability=None,
        detected=True,
    )

def _match_qualcomm_sku(device_name: str) -> str:
    lowered = re.sub(r"[\W_]+", " ", device_name.casefold())
    for pattern, sku in _QUALCOMM_NAME_MATCHERS:
        if re.search(pattern, lowered):
            return sku
    return _slugify_unknown_card("qualcomm", device_name, "v81")

def _windows_processor_name() -> str | None:
    if sys.platform != "win32":
        return None
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return str(value).strip() or None
    except OSError:
        return None

def _windows_total_memory_bytes() -> int | None:
    if sys.platform != "win32":
        return None
    try:
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx(dwLength=ctypes.sizeof(_MemoryStatusEx))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys) or None
    except (AttributeError, OSError):
        return None
    return None

def _windows_has_hexagon_driver() -> bool:
    if sys.platform != "win32":
        return False
    repo = Path(r"C:\Windows\System32\DriverStore\FileRepository")
    if not repo.is_dir():
        return False
    return any(entry.is_dir() for entry in repo.glob("qcnspmcdm*"))

def _detect_qualcomm_hexagon(device: str) -> HardwareProfile | None:
    if sys.platform != "win32" or platform.machine().upper() not in {"ARM64", "AARCH64"}:
        return None
    if not _windows_has_hexagon_driver():
        return None
    device_name = _windows_processor_name() or ""
    if not device_name or ("qualcomm" not in device_name.casefold() and "snapdragon" not in device_name.casefold()):
        return None
    hardware = _match_qualcomm_sku(device_name)
    selected = device if device.startswith("hexagon") else "hexagon:0"
    return HardwareProfile(
        vendor="qualcomm",
        target="hexagon-v81",
        hardware=hardware,
        arch="v81",
        device=selected,
        device_name=device_name,
        sm_count=None,
        vram_bytes=_windows_total_memory_bytes(),
        compute_capability=None,
        detected=True,
    )

def _host_ram_bytes(*, proc_root: Path = Path("/proc")) -> int | None:
    try:
        for line in (proc_root / "meminfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) * 1024
    except (OSError, ValueError):
        return None
    return None

def _detect_spacemit_k3(
    *,
    machine: str | None = None,
    proc_root: Path = Path("/proc"),
) -> HardwareProfile | None:
    arch_machine = (machine or platform.machine() or "").casefold()
    if arch_machine != "riscv64":
        return None
    compat_text = ""
    model_text = ""
    for rel, target in (("device-tree/compatible", "compat"), ("device-tree/model", "model")):
        try:
            raw = (proc_root / rel).read_bytes().replace(b"\x00", b"\n").decode("utf-8", errors="replace").strip()
        except OSError:
            continue
        if target == "compat":
            compat_text = raw
        else:
            model_text = raw
    haystack = f"{compat_text}\n{model_text}".casefold()
    if "spacemit,k3" not in haystack and not ("spacemit" in haystack and "k3" in haystack):
        return None
    device_name = model_text.splitlines()[0].strip() if model_text else "SpacemiT K3"
    return HardwareProfile(
        vendor="spacemit",
        target="spacemit-k3",
        hardware="spacemit-k3",
        arch="k3",
        device="cpu",
        device_name=device_name,
        sm_count=os.cpu_count() or None,
        vram_bytes=_host_ram_bytes(proc_root=proc_root),
        compute_capability=None,
        detected=True,
    )

def _detect_cix_p1(
    *,
    machine=None,
    board_path=Path("/sys/class/dmi/id/board_name"),
    proc_root=Path("/proc"),
):
    if (platform.machine() if machine is None else machine) != "aarch64":
        return None
    try:
        if board_path.read_text(encoding="utf-8", errors="ignore").strip() != "CIX Phecda Board":
            return None
        cpuinfo = (proc_root / "cpuinfo").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    parts = {
        line.split(":", 1)[1].strip().lower()
        for line in cpuinfo.splitlines()
        if ":" in line and line.split(":", 1)[0].strip() == "CPU part"
    }
    if not {"0xd80", "0xd81"}.issubset(parts):
        return None
    return HardwareProfile(
        vendor="cix",
        target="cpu-aarch64",
        hardware="armv9-cix-p1",
        arch="armv9",
        device="cpu",
        device_name="CIX P1",
        sm_count=os.cpu_count() or None,
        vram_bytes=_host_ram_bytes(proc_root=proc_root),
        compute_capability=None,
        detected=True,
    )

def _detect_cpu_or_k3(device: str) -> HardwareProfile:
    cix = _detect_cix_p1()
    if cix is not None:
        return cix
    k3 = _detect_spacemit_k3()
    if k3 is not None:
        return k3
    return HardwareProfile("cpu", "cpu", "cpu", "cpu", device, device_name="CPU", detected=True)

def detect_hardware(device: str | None = None, *, torch_module: Any = None) -> HardwareProfile:
    """Auto-detect the active accelerator card model."""
    requested = None if device in (None, "", "auto") else str(device)
    if requested == "cpu":
        return _detect_cpu_or_k3("cpu")

    if requested is not None and requested.startswith("hexagon"):
        profile = _detect_qualcomm_hexagon(requested)
        if profile is not None:
            return profile
        raise ArtifactError(f"Requested Qualcomm Hexagon device {requested!r} is not available.")

    torch = torch_module
    if torch is None:
        try:
            import torch as imported_torch
        except ImportError:
            torch = None
        else:
            torch = imported_torch

    if torch is not None:
        if requested is not None and requested.startswith("npu"):
            profile = _detect_ascend(torch, requested)
            if profile is not None:
                return profile
            raise ArtifactError(f"Requested Ascend device {requested!r} is not available.")

        for probe in (_detect_cuda_or_hip, _detect_ascend):
            try:
                profile = probe(torch, requested or "auto")
            except (RuntimeError, ValueError, TypeError, AssertionError, OSError):
                profile = None
            if profile is not None:
                return profile
    elif requested is not None and requested.startswith("npu"):
        raise ArtifactError(f"Requested Ascend device {requested!r} is not available.")

    if torch_module is None:
        try:
            profile = _detect_qualcomm_hexagon(requested or "auto")
        except OSError:
            profile = None
        if profile is not None:
            return profile

    return _detect_cpu_or_k3(requested or "cpu")
