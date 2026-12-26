# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Allocate verified call graph pools and load mapped readonly storage."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from flagmega.artifacts.rdata import read_rdata_index, verify_rdata
from flagmega.errors import ArtifactError, IRVerificationError, RuntimeContractError
from flagmega.runtime.core.device_backend import device_namespace
from flagmega.runtime.core.lifecycle import RuntimeState
from flagmega.runtime.entries.tensor_abi import _resolve_runtime_device, _runtime_chip_index, _torch
from flagmega.runtime.memory.readonly_residency import _map_readonly_rdata, _stream_readonly_image
from flagmega.runtime.profiling.workspace_diagnostics import memory_pool_view_specs
from flagmega.runtime.programs.function_offsets import (
    materialize_function_offset_affine,
    materialize_function_offset_tables,
)


class CallGraphPools:
    """Allocate verified call graph pools and load mapped readonly storage."""

    def _load_bucket_pools(self, device, *, shared_rdata, workspace_pools, graph_stream=None,
                           shared_expert_bank=None, graph_pool=None):
        self._fixed_graph_stream = graph_stream
        self._graph_pool = graph_pool
        return self._load(device, shared_rdata=shared_rdata, workspace_pools=workspace_pools,
                          shared_expert_bank=shared_expert_bank)

    def _structured_bank_external_writes(self):
        from flagmega.ir.bufferization.access_analysis import _node_accesses
        from flagmega.ir.bufferization.call_accesses import CallAccessResolver
        from flagmega.ir.core.graph_walk import function_nodes

        module, plan = self.ir_module, self.buffer_plan
        entry = module.function_map[module.entry]
        bindings = dict(plan.function_map[entry.name].values)
        resolver = CallAccessResolver(module, plan, _node_accesses)
        written = {access.physical_id for node in function_nodes(module, entry)
                   if node.op in {"tir.call", "tir.kernel", "builtin.call", "control.for"}
                   for access in resolver.accesses(entry.name, node, bindings) if access.mode != "read"}
        return frozenset(index for index, binding in enumerate(self.external_arguments)
                         if str(plan.buffer_map[binding["buffer"]].physical_id) in written)

    def _load(self, device, *, shared_rdata, workspace=None, workspace_pools=None, shared_expert_bank=None):
        if getattr(self, "_expert_bank", None) is None:
            return self._load_pools(device, shared_rdata, workspace, workspace_pools, shared_expert_bank)
        with self._bank_lock:
            if self.runtime_state is not RuntimeState.CREATED:
                raise RuntimeContractError("Expert bank load requires a fresh runtime context.")
            specs = self._kernel_launch_specs()
            self._bank_launch_specs = specs
            self._bank_external_writes = (
                frozenset(int(index) for index in self.codegen["external_writes"])
                if "external_writes" in self.codegen
                else (
                    frozenset(index for spec in specs for index in spec["external_writes"])
                    if self._expert_bank.nvfp4 is None else self._structured_bank_external_writes()
                )
            )
            try:
                return self._load_pools(device, shared_rdata, workspace, workspace_pools, shared_expert_bank)
            except BaseException:
                self._release_resources()
                raise

    def _load_pools(self, device, shared_rdata, workspace, workspace_pools, shared_expert_bank):
        torch = _torch()
        target = str(self.manifest.get("target") or "")
        hal = self._device_hal
        hal.prepare_process_environment(target)
        hal.validate_device(torch, device, target)
        device = _resolve_runtime_device(torch, device)
        window_storage = self.codegen.get("device_window_storage")
        window_storage = None if window_storage is None else str(window_storage)
        if window_storage is not None and not self._needs_device_dptr:
            raise ArtifactError(
                "A FlagCX symmetric-window pool requires the distributed device "
                "context."
            )
        pools: dict[str, object] = {}
        persistent = self.codegen.get("persistent_window_resources")
        if persistent is not None:
            from flagmega.ir.schemas.persistent_window import validate_window_resources

            try:
                validate_window_resources(persistent, self.runtime_binding["pools"])
            except IRVerificationError as error:
                raise ArtifactError(str(error)) from error
            if persistent["storage"] != window_storage:
                raise ArtifactError("Persistent resources must use the registered symmetric window.")
        self._function_offset_values = materialize_function_offset_tables(
            torch, self._function_offset_specs, device=device,
        )
        self._function_offset_affine = materialize_function_offset_affine(
            torch, self._function_offset_specs, device=device,
        )
        self._function_offset_last_dims = [None] * len(self._function_offset_specs)
        from flagmega.ir.tir import WorkspaceLifetime
        zeroed_role = WorkspaceLifetime.PERSISTENT_ZEROED.buffer_role
        zeroed_spaces = {value.storage for value in getattr(self.buffer_plan, "buffers", ())
                         if value.role == zeroed_role}
        min_workspace_bytes = hal.minimum_workspace_bytes(self.codegen)
        if workspace is not None and (
            self._needs_device_dptr or window_storage is not None or persistent is not None
            or getattr(self, "_phase_binding", False)
            or self.codegen.get("continuous_stream_contract")
            or min_workspace_bytes > 0
            or "workspace" in zeroed_spaces
            or sum(pool["storage"] == "workspace" for pool in self.runtime_binding["pools"]) != 1
        ):
            raise RuntimeContractError("Shared workspace requires one ordinary invocation scratch pool.")
        if workspace_pools is not None and (
            self._needs_device_dptr or window_storage is not None or persistent is not None
            or self.codegen.get("continuous_stream_contract") or min_workspace_bytes > 0 or zeroed_spaces
            or set(workspace_pools) != {pool["name"] for pool in self.runtime_binding["pools"]
                                        if pool["storage"] != "rdata" and pool.get("expert_bank") is None}
        ):
            raise RuntimeContractError("Multi-bucket workspace requires ordinary invocation scratch pools.")
        for pool in self.runtime_binding["pools"]:
            if getattr(self, "_expert_bank", None) is not None and pool.get("expert_bank") is not None:
                continue
            name = str(pool["name"])
            storage = str(pool["storage"])
            nbytes = int(pool["nbytes"])
            aligned_contract=self.codegen.get('continuous_stream_contract', {})
            q8_extension=storage=='workspace' and aligned_contract.get('q8_aligned')
            if q8_extension:
                if nbytes > aligned_contract['q8_storage_base']:
                    raise ArtifactError('Q8 extension overlaps original workspace')
                nbytes=aligned_contract['q8_storage_base']+aligned_contract['q8_storage_bytes']
            if storage == "workspace":
                nbytes = max(nbytes, min_workspace_bytes)
            packet_lut = storage == "workspace" and any(
                c.get("parameters", {}).get("packet_mode") == "global_lut"
                for c in self.runtime_binding.get("call_abi", {}).get("kernel_calls", ())
            )
            if packet_lut:
                nbytes = max(nbytes, 8192)
            if workspace_pools is not None and storage != "rdata":
                tensor = workspace_pools[name]
                if packet_lut or tensor.numel() != nbytes:
                    raise RuntimeContractError(f"Shared workspace pool {name!r} differs from its runtime binding.")
                pools[name] = tensor
                continue
            self._allocate_bound_pool(
                storage,
                workspace,
                packet_lut,
                torch,
                device,
                nbytes,
                pools,
                name,
                shared_rdata,
                persistent,
                window_storage,
                q8_extension,
                zeroed_spaces,
                zeroed_role,
                pool,
            )
        if window_storage is not None and self._device_window is None:
            raise ArtifactError(
                f"Cross-chip reads require the {window_storage!r} pool, which "
                "this artifact does not allocate."
            )
        if getattr(self, "_expert_bank", None) is not None:
            pools.update(self._load_bank_pools(device, shared_expert_bank))
        self._pool_values = pools
        self._counter_values = (
            torch.zeros((self._counter_slots,), dtype=torch.int64, device=device)
            if self._counter_slots else None
        )
        self._mark_loaded(device)
        return self

    def _load_bank_pools(self, device, shared_expert_bank):
        from flagmega.runtime.memory.source_rdata import load_expert_bank

        dynamic_cache = any(
            spec.get("expert_cache_phase") == "plan" or spec.get("fork_gather")
            for spec in self.codegen.get("kernels", ())
        )
        values = shared_expert_bank
        if values is None or not values:
            kv_reserve_bytes = 0
            paged_cfg = getattr(self, "_paged_config", None)
            index_cfg = getattr(self, "_index_config", None)
            if paged_cfg is not None and index_cfg is not None and paged_cfg.max_sequence_length > 16384:
                from math import prod

                torch = _torch()
                p_bytes = prod(paged_cfg.storage_shape) * getattr(torch, paged_cfg.cache_dtype.value).itemsize
                i_bytes = prod(index_cfg.storage_shape) * getattr(torch, index_cfg.cache_dtype.value).itemsize
                # Reserve 2 MiB VMM page-granularity rounding slack for paged, index, and tail alignment.
                kv_reserve_bytes = -(-p_bytes // 256) * 256 + -(-i_bytes // 256) * 256 + 6 * 1024 * 1024
            extra_borrow = int(getattr(self, "_extra_borrow_bytes", 0) or 0)
            if extra_borrow > 0:
                kv_reserve_bytes += -(-extra_borrow // 256) * 256
            bank_kwargs = {
                "device": device,
                "dynamic_cache": dynamic_cache,
                "extra_resident_experts": self.ir_module.metadata.get("nvfp4_extra_resident_experts"),
                "dynamic_slots": self.ir_module.metadata.get("nvfp4_dynamic_slots"),
                "victim_layers": self.ir_module.metadata.get("nvfp4_cache_victims"),
                "kv_reserve_bytes": kv_reserve_bytes,
                "profile_path": os.environ.get("FLAGMEGA_EXPERT_PROFILE"),
                "verify_images": not self._trust_verified,
            }
            headroom_override = getattr(self, "_bank_headroom_bytes", None)
            if headroom_override is not None:
                bank_kwargs["headroom_bytes"] = int(headroom_override)
            values, self._bank_mapping = load_expert_bank(
                self.artifact, self.manifest["expert_bank"], self._expert_bank, **bank_kwargs,
            )
            if shared_expert_bank is not None:
                shared_expert_bank.update(values)
        self._tail_borrow = values.get("_tail_borrow")
        self._resident_expert_count = values.get("_resident_expert_count")
        return {pool["name"]: values[pool["storage"]] for pool in self.runtime_binding["pools"]
                if pool.get("expert_bank") is not None}

    def _allocate_bound_pool(
        self,
        storage,
        workspace,
        packet_lut,
        torch,
        device,
        nbytes,
        pools,
        name,
        shared_rdata,
        persistent,
        window_storage,
        q8_extension,
        zeroed_spaces,
        zeroed_role,
        pool,
    ):
        if storage == "workspace" and workspace is not None:
            if (packet_lut or not isinstance(workspace, torch.Tensor) or workspace.dtype != torch.uint8
                    or workspace.device != torch.device(device) or workspace.ndim != 1
                    or not workspace.is_contiguous() or workspace.numel() < nbytes
                    or workspace.data_ptr() % self.buffer_plan.alignment):
                raise RuntimeContractError("Shared workspace must be an aligned, matching device byte tensor.")
            pools[name] = workspace[:nbytes]
        elif storage == "rdata":
            pools[name] = self._load_rdata(torch, device, nbytes, shared_rdata=shared_rdata)
        elif storage == "workspace" or storage in self.buffer_plan.memory_space_map:
            space = self.buffer_plan.memory_space_map[storage]
            if space.kind == "shared" or space.allocation_scope.value == "external":
                raise ArtifactError(
                    f"Unsupported TIR runtime pool storage {storage!r}."
                )
            pools[name] = (
                self._allocate_device_window(
                    torch, device, persistent["allocation_nbytes"] if persistent else nbytes
                )
                if storage == window_storage
                else (torch.zeros if q8_extension else torch.empty)((nbytes,), dtype=torch.uint8, device=device)
            )
            if packet_lut:
                table = (-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113)
                raw = b''.join(bytes((table[i & 15] & 255, table[i >> 4] & 255)) for i in range(256))
                pools[name][7168:7680].copy_(torch.tensor(list(raw), dtype=torch.uint8, device=device))
            if persistent and storage == window_storage:
                for resource in persistent["resources"]:
                    begin = resource["offset"]
                    self._device_window[begin:begin + resource["nbytes"]].zero_()
                # Consumers bind only the ordinary scratch extent. The
                # registered allocation owns the channel for module life.
                pools[name] = self._device_window[:nbytes]
                namespace = device_namespace(torch, device)
                if namespace is not None:
                    namespace.current_stream(device).synchronize()
            if storage in zeroed_spaces:
                if getattr(self.ir_module, "is_serve_artifact", False):
                    views = self.buffer_plan.zeroed_views.get(storage, ())
                else:
                    views = memory_pool_view_specs(
                        self.buffer_plan, entry=self.ir_module.entry, memory_space=storage, role=zeroed_role,
                    )
                scope_bytes = int(pool.get("scope_nbytes", nbytes))
                scope_count = int(pool.get("scope_count", 1))
                scopes = pools[name][:scope_count * scope_bytes].view(scope_count, scope_bytes)
                for view in views:
                    begin = view.byte_offset
                    scopes[:, begin:begin + view.byte_size].zero_()
                namespace = device_namespace(torch, device)
                if namespace is not None:
                    namespace.current_stream(device).synchronize()
        else:
            raise ArtifactError(
                f"Unsupported TIR runtime pool storage {storage!r}."
            )

    def _load_split_serve_rdata(self, torch, device: str, expected_nbytes: int, rdata_desc: Mapping, shared_rdata):
        from flagmega.artifacts.manifest import hash_file, resolve_artifact_path
        from flagmega.runtime.memory.mapped_readonly import MappedReadonlyPool

        leading_path = resolve_artifact_path(self.artifact, rdata_desc["leading_image"])
        tail_path = resolve_artifact_path(self.artifact, rdata_desc["tail_image"])
        leading_nbytes = int(rdata_desc["leading_nbytes"])
        tail_nbytes = int(rdata_desc["tail_nbytes"])
        if leading_nbytes + tail_nbytes != expected_nbytes:
            raise ArtifactError("Split serve rdata image size does not match its runtime binding.")
        if isinstance(shared_rdata, MappedReadonlyPool):
            pool = shared_rdata._bind_split_images(
                leading_path,
                leading_nbytes,
                rdata_desc.get("leading_sha256"),
                tail_path,
                tail_nbytes,
                rdata_desc.get("tail_sha256"),
                device=device,
                expected_nbytes=expected_nbytes,
                verify_digests=not self._trust_verified,
            )
            return self._transform_readonly_pool(pool)
        pool = torch.empty((expected_nbytes,), dtype=torch.uint8, device=device)
        if leading_nbytes:
            if (
                not self._trust_verified
                and isinstance(rdata_desc.get("leading_sha256"), str)
                and hash_file(leading_path) != rdata_desc["leading_sha256"]
            ):
                raise ArtifactError(f"Split serve leading rdata digest mismatch: {leading_path.name}.")
            pool[:leading_nbytes].copy_(
                torch.from_file(str(leading_path), shared=False, size=leading_nbytes, dtype=torch.uint8)
            )
        if tail_nbytes:
            if (
                not self._trust_verified
                and isinstance(rdata_desc.get("tail_sha256"), str)
                and hash_file(tail_path) != rdata_desc["tail_sha256"]
            ):
                raise ArtifactError(f"Split serve tail rdata digest mismatch: {tail_path.name}.")
            pool[leading_nbytes:].copy_(
                torch.from_file(str(tail_path), shared=False, size=tail_nbytes, dtype=torch.uint8)
            )
        return self._transform_readonly_pool(pool)

    def _load_rdata(self, torch, device: str, expected_nbytes: int, *, shared_rdata=None):
        if shared_rdata is not None and self._has_readonly_device_layout():
            raise ArtifactError("Shared readonly canonical pools cannot bind a distinct device layout.")
        rdata_desc = self.manifest.get("rdata") or self.manifest.get("shared_readonly")
        if rdata_desc is None:
            raise ArtifactError(
                "Executable TIR artifact requires a packed rdata image."
            )
        # This is the point where the payload bytes are actually mapped, so it is
        # also where they are digested.  ``load_artifact`` defers the payload
        # digest to here (see ``verify_rdata(verify_image_bytes=...)``) precisely
        # so the image is hashed once per process rather than once per layer that
        # inspects the artifact, and scoped to the one segment this chip maps.
        if shared_rdata is not None:
            from flagmega.runtime.memory.shared_readonly import SharedReadonlyPool

            if not isinstance(shared_rdata, SharedReadonlyPool):
                raise ArtifactError("Shared readonly storage requires a SharedReadonlyPool proof owner.")
            full_image = shared_rdata._bind_artifact_tensor(self.artifact, device, expected_nbytes)
            if full_image is not None:
                return full_image
        if (isinstance(rdata_desc, Mapping)
                and isinstance(rdata_desc.get("leading_image"), str)
                and isinstance(rdata_desc.get("tail_image"), str)):
            return self._load_split_serve_rdata(torch, device, expected_nbytes, rdata_desc, shared_rdata)
        if isinstance(rdata_desc, Mapping) and isinstance(rdata_desc.get("dense_image"), str):
            from flagmega.artifacts.manifest import hash_file, resolve_artifact_path

            dense_path = resolve_artifact_path(self.artifact, rdata_desc["dense_image"])
            segment_nbytes = int(rdata_desc.get("segment_nbytes", rdata_desc["nbytes"]))
            if segment_nbytes != expected_nbytes or dense_path.stat().st_size != segment_nbytes:
                raise ArtifactError("Dense serve rdata image size does not match its runtime binding.")
            if (
                not self._trust_verified
                and isinstance(rdata_desc.get("sha256"), str)
                and hash_file(dense_path) != rdata_desc["sha256"]
            ):
                raise ArtifactError("Dense serve rdata image SHA-256 digest mismatch.")
            if getattr(torch.version, "hip", None) and torch.device(device).type == "cuda":
                pool = _stream_readonly_image(torch, dense_path, 0, segment_nbytes, device)
                return self._transform_readonly_pool(pool)
            pool = self._map_readonly_file(torch, dense_path, offset=0, nbytes=segment_nbytes, device=device)
            return self._transform_readonly_pool(pool)
        assets = self.artifact / "assets"
        published = read_rdata_index(assets)
        chip = _runtime_chip_index(int(published.get("chip_count", 1)))
        if self._trust_verified:
            index = verify_rdata(assets, module=None, verify_image_bytes=False)
        else:
            from flagmega.runtime.memory.mapped_readonly import MappedReadonlyPool
            # An index predating per-segment digests can only be verified whole, so
            # the scope follows what the image actually publishes.
            scope = chip if (isinstance(published.get("segment_sha256"), list)
                             or published.get("digest_kind") == "sha256-source-layout/v1") else None
            deferred = isinstance(shared_rdata, MappedReadonlyPool)
            index = verify_rdata(assets, module=self.ir_module, segment=None if deferred else scope,
                                 verify_image_bytes=not deferred, reuse_source_proofs=True)
        if shared_rdata is not None:
            return shared_rdata._bind_verified(assets, index, self.ir_module, chip=chip,
                                               device=device, expected_nbytes=expected_nbytes)
        if index.get("digest_kind") == "sha256-source-layout/v1":
            from flagmega.runtime.memory.source_rdata import load_source_rdata
            if int(index["segment_nbytes"]) != expected_nbytes:
                raise ArtifactError("Source rdata segment size does not match the runtime readonly pool.")
            pool = load_source_rdata(assets, index, self.ir_module, chip=chip, device=device)
            return self._transform_readonly_pool(pool)
        segment_nbytes = int(index.get("segment_nbytes", index["nbytes"]))
        if segment_nbytes != expected_nbytes:
            raise ArtifactError(
                "TIR rdata pool size does not match its runtime binding."
            )
        if getattr(torch.version, "hip", None) and torch.device(device).type == "cuda":
            pool = _stream_readonly_image(torch, self.artifact / "assets" / str(index["image"]),
                                          chip * segment_nbytes, segment_nbytes, device)
            return self._transform_readonly_pool(pool)
        pool = self._map_readonly_file(
            torch,
            self.artifact / "assets" / str(index["image"]),
            offset=chip * segment_nbytes,
            nbytes=segment_nbytes,
            device=device,
            total_nbytes=int(index["nbytes"]),
            entries=published.get("entries", ()),
        )
        return self._transform_readonly_pool(pool)

    def _map_readonly_file(
        self,
        torch,
        path: Path,
        *,
        offset: int,
        nbytes: int,
        device,
        total_nbytes: int | None = None,
        entries=(),
    ):
        file_nbytes = int(total_nbytes) if total_nbytes is not None else offset + nbytes
        if (
            torch.device(device).type == "cpu"
            and self.codegen.get("triton_readonly_device_layout") is None
        ):
            return _map_readonly_rdata(
                torch,
                path,
                file_nbytes,
                offset,
                nbytes,
                entries=entries,
            )
        host = torch.from_file(str(path), shared=False, size=file_nbytes, dtype=torch.uint8)
        return host.narrow(0, offset, nbytes).to(device=device)
