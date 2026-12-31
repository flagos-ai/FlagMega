# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind the serving process to CPU cores and memory near the selected device."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

import ctypes
import os
from pathlib import Path


def _parse_cpulist(text: str) -> set[int]:
    cpus: set[int] = set()
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start, end = int(start_s), int(end_s)
            if end < start:
                raise ValueError(f"Invalid CPU range: {part!r}")
            cpus.update(range(start, end + 1))
        else:
            cpus.add(int(part))
    return cpus

def _bind_numa_memory(node: int) -> bool:
    if node < 0:
        return False
    try:
        libnuma = ctypes.CDLL("libnuma.so.1")
        available = libnuma.numa_available
        available.argtypes = []
        available.restype = ctypes.c_int
        if available() < 0:
            return False

        max_node_fn = getattr(libnuma, "numa_max_node", None)
        max_node = None
        if max_node_fn is not None:
            max_node_fn.argtypes = []
            max_node_fn.restype = ctypes.c_int
            max_node = int(max_node_fn())
            if node > max_node:
                return False

        set_preferred = libnuma.numa_set_preferred
        set_preferred.argtypes = [ctypes.c_int]
        set_preferred.restype = None
        set_preferred(node)
        if max_node == 0:
            return True

        alloc_mask = libnuma.numa_allocate_nodemask
        alloc_mask.argtypes = []
        alloc_mask.restype = ctypes.c_void_p
        free_mask = libnuma.numa_bitmask_free
        free_mask.argtypes = [ctypes.c_void_p]
        free_mask.restype = None
        setall = libnuma.numa_bitmask_setall
        setall.argtypes = [ctypes.c_void_p]
        setall.restype = ctypes.c_void_p
        clearbit = libnuma.numa_bitmask_clearbit
        clearbit.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        clearbit.restype = ctypes.c_void_p
        setbit = libnuma.numa_bitmask_setbit
        setbit.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        setbit.restype = ctypes.c_void_p
        migrate = libnuma.numa_migrate_pages
        migrate.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        migrate.restype = ctypes.c_int
    except (OSError, AttributeError):
        return False

    from_mask = alloc_mask()
    to_mask = None
    try:
        to_mask = alloc_mask()
        if from_mask and to_mask:
            setall(from_mask)
            clearbit(from_mask, node)
            setbit(to_mask, node)
            migrate(0, from_mask, to_mask)
    except OSError:
        return False
    finally:
        if from_mask:
            free_mask(from_mask)
        if to_mask:
            free_mask(to_mask)
    return True

def _bind_pcie_local_cpu_affinity(device: "torch.device", *, sysfs_root: Path = Path("/sys")) -> bool:
    import torch

    if not (hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity")):
        return False
    if getattr(device, "type", None) != "cuda":
        return False
    try:
        online = _parse_cpulist((sysfs_root / "devices/system/cpu/online").read_text())
        current = os.sched_getaffinity(0)
        if not online or current != online:
            return False

        props = torch.cuda.get_device_properties(device)
        domain = getattr(props, "pci_domain_id", None)
        bus = getattr(props, "pci_bus_id", None)
        dev = getattr(props, "pci_device_id", None)
        if domain is None or bus is None or dev is None:
            return False
        pci_dir = sysfs_root / f"bus/pci/devices/{domain:04x}:{bus:02x}:{dev:02x}.0"
        local = _parse_cpulist((pci_dir / "local_cpulist").read_text())
        target = current & local
        if not target or target == current:
            return False
        os.sched_setaffinity(0, target)
    except (OSError, ValueError, RuntimeError, AttributeError):
        return False

    try:
        node = int((pci_dir / "numa_node").read_text().strip())
    except (OSError, ValueError):
        node = -1
    if node >= 0:
        _bind_numa_memory(node)
    return True

