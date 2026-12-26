# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Release call graph resources and inspect runtime workspaces."""

from __future__ import annotations

from flagmega.errors import ArtifactError, RuntimeContractError
from flagmega.runtime.entries.tensor_abi import _torch
from flagmega.runtime.hal import builtin_device_hal
from flagmega.runtime.hal.base import DeviceHal
from flagmega.runtime.profiling.workspace_diagnostics import materialize_memory_pool_views, memory_pool_view_specs


class CallGraphResources:
    """Release call graph resources and inspect runtime workspaces."""

    def diagnostic_workspace(self, *, clone: bool = False) -> dict[str, object]:
        """Return views over the default lifetime pool (compatibility API).

        Keys in the entry function are logical buffer ids.  Reusable/nested
        function buffers use ``call/path::buffer`` keys so two invocations do
        not masquerade as one SSA value.  Because reusable allocations and call
        frames are reused, these are current raw bytes, not historical
        snapshots of every value at its definition point.
        """

        return self.diagnostic_memory_pools(clone=clone).get(
            self.buffer_plan.default_workspace, {}
        )

    def diagnostic_memory_pools(
        self, *, clone: bool = False
    ) -> dict[str, dict[str, object]]:
        """Return typed current-value views for every runtime lifetime pool.

        A block- or device-scoped runtime allocation has a leading physical
        scope dimension. Nested function frames remain resolved relative to
        each scope, exactly as they are in the generated call ABI.
        """

        self._require_loaded()
        result: dict[str, dict[str, object]] = {}
        for pool in self.runtime_binding["pools"]:
            storage = str(pool["storage"])
            space = self.buffer_plan.memory_space_map.get(storage)
            if (
                space is None
                or not space.supports_lifetime_reuse
                or space.allocation_scope.value != "function"
                or space.kind == "shared"
            ):
                continue
            name = str(pool["name"])
            try:
                allocation = self._pool_values[name]
            except KeyError as error:
                raise RuntimeContractError(
                    f"Runtime memory pool {name!r} has not been loaded."
                ) from error
            scope_count = int(pool.get("scope_count", 1))
            scope_nbytes = int(
                pool.get(
                    "scope_nbytes",
                    int(pool["nbytes"]) // scope_count,
                )
            )
            specs = memory_pool_view_specs(
                self.buffer_plan,
                entry=self.ir_module.entry,
                memory_space=storage,
            )
            result[storage] = materialize_memory_pool_views(
                allocation,
                specs,
                scope_count=scope_count,
                scope_nbytes=scope_nbytes,
                clone=clone,
            )
        return result

    def _release_resources(self) -> None:
        self._clear_step_graphs()
        self._step_graph_compatible = False
        self._step_graph_stream = None
        self._fixed_graph_stream = self._graph_pool = None
        if getattr(self, "_expert_bank", None) is not None:
            if self._device is not None:
                _torch().cuda.synchronize(self._device)
            if self._bank_capture is not None:
                self._bank_capture._reset()
                self._bank_capture = None
            self._prepared = None
            self._bank_stream = None
            self._bank_gather_stream = None
            self._bank_gather_schedule = ()
            self._bank_gather_events = None
            self._bank_gather_input_ready = None
            self._bank_gather_input_publishers = frozenset()
            self._bank_shared_stream = None
            self._bank_shared_events = None
            self._bank_shared_schedule = ()
            self._bank_launch_specs = None
        tail_borrow = getattr(self, "_tail_borrow", None)
        if tail_borrow is not None:
            tail_borrow.close()
        # The restore worker reads pinned weight views until it stops.
        if getattr(self, "_bank_mapping", None) is not None:
            device = self._device
            if device is None:
                self._bank_mapping.close()
            else:
                with _torch().cuda.device(device):
                    self._bank_mapping.close()
            self._bank_mapping = None
        self._tail_borrow = None
        self._borrowed_cold_staging = None
        self._active_cold_staging = None
        self._expert_bank = None
        # ``_device_window`` is assigned before world-size validation and
        # window registration.  Treat that partially initialized state as a
        # live communicator too, so a failed prepare cannot leak FlagCX.
        has_device_context = (
            self._device_dptr is not None or self._device_window is not None
        )
        self._release_backend()
        self._prepared = None
        self._program_dag = None
        self._pool_values = {}
        self._counter_values = None
        self._tensor_descriptors.clear()
        self._function_offset_values = ()
        self._function_offset_affine = ()
        self._function_offset_last_dims = []
        self._device_dptr = None
        self._device_window = None
        if has_device_context:
            # The context is process-wide in TLE/FlagCX.  Release it only
            # after the prepared launch and its backing window are no longer
            # reachable; cleanup also respects ownership of a caller-created
            # torch process group.
            import triton.experimental.tle.language as tle

            tle.cleanup_communicator()

    def _initialize_device_context(self, torch, device: str) -> None:
        """Create the static FlagCX context required by chip/node lowering."""
        import triton.experimental.tle.language as tle

        # The registered window must be backed by a native, page-aligned CUDA
        # allocation.  FlagCX's pluggable pool can return 512-byte-aligned
        # blocks, which are invalid as symmetric-window bases.
        expected_devices = int(self.codegen.get("mesh_device_extent", 1))
        expected_nodes = int(self.codegen.get("mesh_node_extent", 1))
        expected_world = expected_devices * expected_nodes
        import torch.distributed as dist
        # ``allocate_dist_tensor`` owns the normal FlagMega entry path: it
        # initializes FlagCX and, when the caller is a torchrun worker, the
        # NCCL/Gloo process groups.  Do not require the CLI to duplicate that
        # backend bootstrap before loading an artifact.  A remote-reading
        # artifact already allocated its window pool that way at load time.
        if self._device_window is None:
            self._device_window = tle.allocate_dist_tensor(
                (1,), dtype=torch.uint8, device=device
            )
        actual_devices = dist.get_world_size() if dist.is_initialized() else 0
        if actual_devices != expected_world:
            raise ArtifactError(
                f"Launch mesh requires {expected_devices} devices across "
                f"{expected_nodes} nodes ({expected_world} ranks), but the process group has "
                f"{actual_devices} ranks."
            )
        self._device_dptr = tle.create_dist_tensor(self._device_window)

    @property
    def _device_hal(self) -> DeviceHal:
        hal = getattr(self, "hal", None)
        return hal if hal is not None else builtin_device_hal(str(self.manifest.get("target") or ""))

    @property
    def _capability_snapshot(self):
        package = getattr(self, "package_descriptor", None)
        if package is not None:
            return package.abi.capability_snapshot
        return self.ir_module.metadata.get("target_capability")

    def _allocate_device_window(self, torch, device: str, nbytes: int):
        """Allocate one runtime pool as this process' FlagCX symmetric window.

        A kernel reading a peer chip addresses the peer's instance of the pool
        at the same offsets, which only holds when the pool allocation itself is
        the registered window.  Registration happens later, with the rest of
        the device context, once the caller's tensors exist.
        """

        import triton.experimental.tle.language as tle

        if self._device_window is not None:
            raise ArtifactError(
                "Only one runtime pool can back the FlagCX symmetric window."
            )
        if nbytes <= 0:
            raise ArtifactError(
                "A FlagCX symmetric-window pool requires a non-empty allocation."
            )
        self._device_window = tle.allocate_dist_tensor(
            (nbytes,), dtype=torch.uint8, device=device
        )
        return self._device_window
