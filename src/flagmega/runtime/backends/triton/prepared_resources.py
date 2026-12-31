# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate and report compiled kernel launch resource usage."""

from __future__ import annotations

from collections.abc import Sequence
from math import prod

from flagmega.abi.memory.resources import ResourceContract
from flagmega.errors import RuntimeContractError


def _compiled_pointer_alignments(compiled, arguments):
    """Retain actual JIT pointer facts, without inferring them from dtype lanes.

    A direct prepared launch bypasses Triton's specialization lookup. Rebinding
    a pointer therefore has to preserve the divisibility attached to that
    argument in the compiled AST source. An unspecialized pointer has no such
    requirement. Integer divisibility is a separate scalar specialization.
    """
    direct_alignments = getattr(compiled, "pointer_alignments", None)
    if isinstance(direct_alignments, dict):
        return {
            int(index): int(align)
            for index, align in direct_alignments.items()
            if 0 <= int(index) < len(arguments) and callable(getattr(arguments[int(index)], "data_ptr", None))
        }
    attributes = getattr(getattr(compiled, "src", None), "attrs", {})
    result = {}
    for path, facts in attributes.items():
        if not isinstance(path, tuple) or len(path) != 1:
            continue
        index = path[0]
        if not isinstance(index, int) or not 0 <= index < len(arguments):
            continue
        if not callable(getattr(arguments[index], "data_ptr", None)):
            continue
        for name, value in facts:
            if name == "tt.divisibility":
                result[index] = max(result.get(index, 1), int(value))
    return result

def _rdna_launch_admission(compiled, grid, allocation_device):
    """Choose HIP cooperative admission or a proven-resident ordinary launch on RDNA."""
    from flagmega.runtime.hal.amd.hal import rdna_resident_launch

    if not getattr(compiled.metadata, "launch_cooperative_grid", False):
        return None
    import torch

    from flagmega.runtime.hal import device_namespace

    if not torch.version.hip:
        return None
    _ = compiled.run  # materializes the module and function handle
    namespace = device_namespace(torch, allocation_device)
    device = allocation_device if allocation_device is not None else namespace.current_device()
    # The admission belongs to this prepared instance; launch() applies its mode
    # to the shared launcher only for its own calls.
    return rdna_resident_launch(compiled, grid, device)

def _required_ub_bytes(compiled) -> int:
    return (int(getattr(compiled.metadata, "required_ub_bits", 0) or 0) + 7) // 8

def _validate_hal_compiled_resources(compiled, contract, device_hal) -> bool:
    validator = getattr(device_hal, "validate_compiled_resources", None)
    if validator is None:
        return False
    validator(compiled, contract)
    return True


def _validate_non_gpu_resources(compiled, contract, device_hal) -> None:
    if _validate_hal_compiled_resources(compiled, contract, device_hal):
        return
    metadata = compiled.metadata
    target_backend = getattr(getattr(metadata, "target", None), "backend", None)
    if target_backend != "npu":
        raise RuntimeContractError("An NPU resource contract requires an NPU kernel.")
    if hasattr(metadata, "tle_flags_launch_contract"):
        raise RuntimeContractError("Ascend runtime does not support GPU tle_flags_launch_contract metadata.")
    if contract.requires_grid_wide_sync or getattr(metadata, "launch_cooperative_grid", False):
        raise RuntimeContractError("Ascend runtime does not support the GPU grid-wide barrier ABI.")
    # Ascend's metadata.shared is launcher metadata, and its SIMD/Cube
    # launch ABI does not report GPU warp, register, or spill usage.
    ub_bytes = _required_ub_bytes(compiled)
    if ub_bytes > contract.shared_memory_capacity_bytes:
        raise RuntimeContractError(
            f"Compiled kernel requires {ub_bytes} unified-buffer bytes; limit is "
            f"{contract.shared_memory_capacity_bytes}.")
    _ = compiled.run


def _validate_resources(compiled, contract: ResourceContract, grid: Sequence[int] = (1,), *, device_hal=None) -> None:
    from flagmega.runtime.backends.triton.prepared import _normalize_grid

    if not contract.uses_gpu_occupancy:
        _validate_non_gpu_resources(compiled, contract, device_hal)
        return
    # Shared usage is available before driver loading. A failed load may cache
    # an error launcher without initializing the driver register counters.
    # metadata.shared is the launch's dynamic byte count. Static allocation
    # also occupies the CTA/SM budget, without becoming launch dynamic bytes.
    # Backends predating static placement report their entire footprint in shared.
    shared = int(compiled.metadata.shared) + int(getattr(compiled.metadata, "static_shared", 0))
    if shared > contract.shared_memory_capacity_bytes:
        raise RuntimeContractError(
            f"Compiled kernel uses {shared} shared-memory bytes; limit is {contract.shared_memory_capacity_bytes}.")
    resident_shared = shared * contract.resident_blocks_per_sm
    if resident_shared > contract.shared_memory_capacity_bytes:
        raise RuntimeContractError(
            f"Compiled kernel needs {resident_shared} shared-memory bytes for "
            f"{contract.resident_blocks_per_sm} resident block(s); SM capacity is "
            f"{contract.shared_memory_capacity_bytes}.")
    if contract.diagnostic_resources is not None:
        contract.diagnostic_resources.verify_identity(compiled)
    # Materialize the module/function and resource counters without launching.
    _ = compiled.run
    if contract.requires_grid_wide_sync and not contract.cooperative_launch_admission:
        # NOTE: without cooperative-launch admission, the driver gives no
        # guarantee that every CTA in the grid is resident at once. A
        # grid-wide barrier (global-atomic sense-reversing counter, not a
        # cluster/cooperative-group primitive) deadlocks if any CTA is stuck
        # waiting for SM space that a still-unscheduled CTA would free only
        # after passing the same barrier. The one case this is provably safe
        # without admission is launching no more CTAs than there are SMs --
        # every CTA is guaranteed a physical slot, so none can block another.
        if contract.available_sm_count is None:
            raise RuntimeContractError(
                "Kernel requires grid-wide barrier synchronization and this backend has no "
                "cooperative-launch admission API, but no available_sm_count was supplied to "
                "validate that the launch grid fits without oversubscription.")
        num_ctas = int(getattr(compiled.metadata, "num_ctas", 1) or 1)
        total_ctas = prod(int(value) for value in grid) * num_ctas
        if total_ctas > contract.available_sm_count:
            raise RuntimeContractError(
                f"Kernel launches {total_ctas} CTA(s) using grid-wide barrier synchronization, "
                f"but this backend has no cooperative-launch admission API and only "
                f"{contract.available_sm_count} SM(s) are available. Without admission, "
                "oversubscribed CTAs are not guaranteed co-resident and the barrier can deadlock; "
                "reduce the launch grid to at most one CTA per SM.")
    actual_warps = int(compiled.metadata.num_warps)
    if actual_warps < contract.compute_num_warps:
        raise RuntimeContractError(
            f"Compiled kernel has {actual_warps} warps; contract requires at least {contract.compute_num_warps}.")
    registers = int(compiled.n_regs)
    if registers > contract.registers_per_thread_limit:
        raise RuntimeContractError(
            f"Compiled kernel uses {registers} registers/thread; limit is {contract.registers_per_thread_limit}.")
    resident_registers = registers * actual_warps * contract.warp_size * contract.resident_blocks_per_sm
    if resident_registers > contract.register_file_capacity_per_sm:
        raise RuntimeContractError(
            f"Compiled kernel needs at least {resident_registers} registers for "
            f"{contract.resident_blocks_per_sm} resident block(s); SM capacity is "
            f"{contract.register_file_capacity_per_sm}.")
    resources = _spill_resource_report(compiled, contract)
    if contract.diagnostic_resources is not None:
        # Physical limits above and assembler evidence remain mandatory. This
        # verifies an exact reviewed native footprint, never a spill tolerance.
        contract.diagnostic_resources.verify(compiled, resources, _normalize_grid(grid))
    elif contract.forbid_spills and resources["spill_bytes"] > contract.spill_tolerance_bytes:
        kernel_name = getattr(compiled, "name", None) or getattr(compiled.metadata, "name", "<unknown>")
        raise RuntimeContractError(
            f"Compiled kernel {kernel_name!r} has {resources['spill_store_bytes']} spill-store bytes and "
            f"{resources['spill_load_bytes']} spill-load bytes with {registers} registers/thread, "
            f"{shared} shared-memory bytes, {resources['stack_frame_bytes']} stack-frame bytes, and "
            f"{resources['local_memory_bytes']} local-memory bytes; the contract forbids spills "
            f"beyond {contract.spill_tolerance_bytes} tolerated byte(s).")

def _spill_resource_report(compiled, contract: ResourceContract) -> dict[str, int]:
    metadata = compiled.metadata
    fields = ("stack_frame_bytes", "spill_store_bytes", "spill_load_bytes")
    if not contract.reports_ptxas_resource_fields:
        # COREX's compiler exposes register/shared usage but does not attach
        # NVIDIA ptxas' per-function stack/spill fields; only the aggregate
        # n_spills count is available through the common Triton
        # compiled-kernel wrapper. There is no separate stack-frame/spill
        # breakdown to report, so attribute all of it to spills -- treating
        # it as call-stack usage (like the ptxas path's stack_frame_bytes)
        # would silently exempt genuine COREX register spills from the
        # contract's forbid_spills check.
        if not hasattr(compiled, "n_spills"):
            raise RuntimeContractError(
                "Compiled kernel lacks assembler resource metadata; recompile with a TLE backend "
                "that records per-function stack and spill usage.")
        local_memory_bytes = int(compiled.n_spills) * 4
        report = {field: 0 for field in fields}
        report["spill_store_bytes"] = local_memory_bytes
        report["local_memory_bytes"] = local_memory_bytes
        report["spill_bytes"] = local_memory_bytes
        return report
    if any(not hasattr(metadata, f"ptxas_{field}") for field in fields):
        raise RuntimeContractError(
            "Compiled kernel lacks assembler resource metadata; recompile with a TLE backend "
            "that records per-function stack and spill usage.")
    report = {field: int(getattr(metadata, f"ptxas_{field}")) for field in fields}
    # The NVIDIA driver wrapper returns LOCAL_SIZE_BYTES / sizeof(int), not
    # spill bytes. Keep the historical report key for the *sum of assembler
    # spill-store/load byte counts*, and expose each component explicitly.
    report["local_memory_bytes"] = int(compiled.n_spills) * 4
    report["spill_bytes"] = report["spill_store_bytes"] + report["spill_load_bytes"]
    return report

def _validate_tle_launch_contract(
    metadata,
    grid: tuple[int, int, int],
    *,
    direct_only: bool = False,
) -> None:
    """Validate flags32 cooperative launch contract without importing Triton when unnecessary."""
    raw = getattr(metadata, "tle_flags_launch_contract", None)
    if raw is None:
        return
    if not direct_only:
        try:
            from triton.experimental.tle.grid_barrier_runtime import validate_launch_contract
        except ImportError:
            pass
        else:
            validate_launch_contract(metadata, grid)
            return
    parts = str(raw).split(":")
    if len(parts) < 2 or parts[0] != "flags32":
        raise ValueError(f"Unsupported tle_flags_launch_contract: {raw!r}")
    dims = tuple(int(v) for v in parts[-1].split("x"))
    if (
        getattr(metadata, "num_ctas", None) != 1
        or tuple(getattr(metadata, "cluster_dims", (1, 1, 1))) != (1, 1, 1)
        or getattr(metadata, "launch_cooperative_grid", None) is not True
    ):
        raise ValueError("flags32 requires a single-CTA cluster and cooperative grid launch")
    if tuple(int(v) for v in grid) != dims:
        raise ValueError(f"flags32 launch grid {grid} does not match compiled grid {dims}")
