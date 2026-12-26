# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Multi bucket base."""

import os
from contextlib import nullcontext
from threading import RLock

from flagmega.errors import IRSchemaError, RuntimeContractError
from flagmega.ir import Dimension, VectorType
from flagmega.ir.bufferization.memory_pool import AffinePoolSize
from flagmega.ir.schemas.shape_bucket import bucket_index_for
from flagmega.ir.schemas.states.speculative_verify import (
    LEGACY_VERIFY_TOKENS,
)
from flagmega.ir.types import data_type_from_data
from flagmega.runtime.core.device_backend import device_namespace, stream_handle, torch_stream
from flagmega.runtime.core.lifecycle import RuntimeModule, RuntimeState
from flagmega.runtime.entries.shape_unification import (
    evaluate_external_shape,
    external_strides,
    resolve_runtime_dims,
)
from flagmega.runtime.entries.tensor_abi import _resolve_runtime_device, _torch
from flagmega.runtime.memory.host_staging import packed_prefill_staging_nbytes
from flagmega.runtime.memory.shared_readonly import SharedReadonlyPool
from flagmega.runtime.programs.draft_policy import adaptive_window_enabled

VERIFY_PREFILL_MAX_TOKENS = 64


def _allocate_aligned_bytes(torch, nbytes: int, device: str, alignment: int):
    if alignment <= 1 or nbytes <= 0 or torch.device(device).type != "cpu":
        return torch.empty(nbytes, dtype=torch.uint8, device=device)
    raw = torch.empty(nbytes + alignment, dtype=torch.uint8, device=device)
    pad = (-raw.data_ptr()) % alignment
    return raw.narrow(0, pad, nbytes)


class MultiBucketCallGraphRuntime(RuntimeModule):
    """Own and serialize execution of bucket runtimes on a common device arena."""

    def __init__(self, artifact, manifest, ir_module, abi, buckets):
        super().__init__()
        self.artifact = artifact
        self.manifest = manifest
        self.ir_module = ir_module
        self._specs = tuple(spec for spec, _ in buckets)
        self._runtimes = {spec.id: runtime for spec, runtime in buckets}
        self._bucket_by_index = {spec.index: spec.id for spec in self._specs}
        self._descriptors = {item["id"]: item for item in manifest["buckets"]}
        self._small_t_bucket_id = next(
            (desc["id"] for desc in self._descriptors.values() if desc["ranges"].get("tokens", [0])[0] == 1),
            None,
        )
        self._arguments = abi["arguments"]
        self._dim_bounds = abi["dim_bounds"]
        self._input_indices = tuple(i for i, arg in enumerate(self._arguments) if arg["role"] == "parameter")
        self._shapes = {
            i: ({**argument, "name": str(i), "capacity_shape": [axis.maximum for axis in shape]},
                shape, data_type_from_data(argument["dtype"]))
            for i, argument in enumerate(self._arguments)
            if not argument["scalar"]
            for shape in [tuple(Dimension.from_data(axis) for axis in argument["shape"])]
        }
        self._readonly = None
        self._workspace = None
        self._prefill_workspace = None
        self._borrowed_prefill_workspace = False
        self._prefill_workspace_nbytes = 0
        self._prefill_borrow_plans: dict[str, dict[str, int]] = {}
        self._lock = RLock()
        self._last_stream = None
        self._cuda_stream = self._graph_pool = None
        self.last_bucket_id = None

    @property
    def bucket_ids(self) -> tuple[str, ...]:
        return tuple(self._runtimes)

    @property
    def shared_rdata_nbytes(self) -> int:
        return self.manifest["shared_readonly"]["segment_nbytes"]

    @property
    def shared_workspace_nbytes(self) -> int:
        return self.manifest["max_workspace_nbytes"]

    @property
    def prepare_count(self) -> int:
        return sum(runtime.prepare_count for runtime in self._runtimes.values())

    @property
    def resource_report(self):
        return {bucket: runtime.resource_report for bucket, runtime in self._runtimes.items()}

    def bucket_runtime(self, bucket_id):
        """Inspect a child. Submit work through this runtime to order shared scratch."""
        return self._runtimes[bucket_id]

    def load(self, device="cuda:0"):
        with self._lock:
            if self.runtime_state is not RuntimeState.CREATED:
                raise RuntimeContractError("Multi-bucket loading requires a fresh runtime.")
            torch = _torch()
            anchor = self.bucket_runtime(self.manifest["anchor_bucket_id"])
            anchor.hal.validate_device(torch, device, self.manifest["target"])
            device = _resolve_runtime_device(torch, device)
            self._mark_loaded(device)
            try:
                if self.shared_rdata_nbytes:
                    tensor = anchor._load_rdata(torch, device, self.shared_rdata_nbytes)
                    self._readonly = SharedReadonlyPool._from_artifact_tensor(self.artifact, tensor)
                borrow_prefill_ws = self._should_borrow_prefill_workspace(torch, device)
                ws_nbytes = (
                    max(int(desc["workspace_nbytes"]) for desc in self._descriptors.values()
                        if desc["execution_mode"] == "cuda_graph")
                    if borrow_prefill_ws
                    else self.shared_workspace_nbytes
                )
                ws_align = max(
                    (
                        int(layout["alignment"])
                        for desc in self._descriptors.values()
                        for layout in desc["workspace_pools"].values()
                    ),
                    default=1,
                )
                self._workspace = _allocate_aligned_bytes(torch, ws_nbytes, device, ws_align)
                if torch.device(device).type == "cuda":
                    self._cuda_stream = torch.cuda.Stream(device=device)
                    self._cuda_stream.wait_stream(torch.cuda.current_stream(device))
                    if adaptive_window_enabled(self):
                        with torch.cuda.device(device):
                            self._graph_pool = torch.cuda.graph_pool_handle()
                shared_bank = {} if "expert_bank" in self.manifest else None
                order = sorted(self._runtimes, key=lambda bucket: (
                    self._descriptors[bucket]["execution_mode"] != "cuda_graph", bucket != self._small_t_bucket_id,
                ))
                prefill_plans = {}
                if borrow_prefill_ws:
                    prefill_plans = self._build_prefill_borrow_plans()
                    self._runtimes[self._small_t_bucket_id]._extra_borrow_bytes = (
                        max(plan["staging_offset"] for plan in prefill_plans.values())
                        + max(plan["total_bytes"] - plan["staging_offset"] for plan in prefill_plans.values())
                    )
                    drafter_reserve_mib = 450 if self.has_dflash2_verify else 0
                    small_runtime = self._runtimes[self._small_t_bucket_id]
                    # The unified path loads one set of small-token CUDA modules.
                    backbone_reserve_mib = 220 if getattr(self, "_unified_small_t", False) else 276
                    # Serialized width captures reuse the same allocator pool.
                    graph_reserve_mib = 4 * (LEGACY_VERIFY_TOKENS - 1) if self._graph_pool is not None else 0
                    small_runtime._bank_headroom_bytes = (
                        backbone_reserve_mib + drafter_reserve_mib + graph_reserve_mib
                    ) * 1024 * 1024
                for bucket_id in order:
                    runtime = self._runtimes[bucket_id]
                    slab = self._workspace
                    if borrow_prefill_ws and bucket_id in prefill_plans:
                        plan = prefill_plans[bucket_id]
                        tail_borrow = getattr(self._runtimes[self._small_t_bucket_id], "_tail_borrow", None)
                        if tail_borrow is not None and tail_borrow.max_borrow_bytes >= plan["total_bytes"]:
                            full_placeholder = tail_borrow.placeholder_workspace(plan["total_bytes"])
                            slab = full_placeholder.narrow(0, 0, plan["ws_nbytes"])
                            if plan["cold_nbytes"] > 0:
                                runtime._borrowed_cold_staging = (
                                    full_placeholder.narrow(0, plan["cold_offset"], plan["cold_nbytes"]),
                                    plan["cold_banks"],
                                    plan["cold_slots"],
                                )
                            self._borrowed_prefill_workspace = True
                            self._prefill_borrow_plans[bucket_id] = plan
                            self._prefill_workspace_nbytes = max(self._prefill_workspace_nbytes, plan["total_bytes"])
                        else:
                            ws_need = plan["ws_nbytes"]
                            if self._prefill_workspace is None or self._prefill_workspace.numel() < ws_need:
                                self._prefill_workspace = _allocate_aligned_bytes(torch, ws_need, device, ws_align)
                            slab = self._prefill_workspace.narrow(0, 0, ws_need)
                    views = self._workspace_pool_views(bucket_id, slab)
                    graph_stream = (self._cuda_stream if self._descriptors[bucket_id]["execution_mode"] == "cuda_graph"
                                    else None)
                    runtime._load_bucket_pools(
                        device, shared_rdata=self._readonly, workspace_pools=views, graph_stream=graph_stream,
                        shared_expert_bank=shared_bank,
                        graph_pool=self._graph_pool if graph_stream is not None else None,
                    )
            except BaseException:
                self.close()
                raise
            return self

    def _should_borrow_prefill_workspace(self, torch, device) -> bool:
        from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime

        if (not isinstance(self, HostStagedMultiBucketRuntime)
                or "expert_bank" not in self.manifest
                or torch.device(device).type != "cuda"):
            return False
        decode_ws = int(self._descriptors[self._small_t_bucket_id]["workspace_nbytes"])
        prefill_ids = self._prefill_bucket_ids
        max_prefill_ws = max(int(self._descriptors[bucket]["workspace_nbytes"]) for bucket in prefill_ids)
        if max_prefill_ws <= decode_ws:
            return False
        from flagmega.ir.tir import WorkspaceLifetime

        zeroed_role = WorkspaceLifetime.PERSISTENT_ZEROED.buffer_role
        for bucket in prefill_ids:
            prefill_rt = self._runtimes[bucket]
            if any(value.role == zeroed_role for value in getattr(prefill_rt.buffer_plan, "buffers", ())):
                return False
            if prefill_rt._expert_bank is None or prefill_rt._expert_bank.nvfp4 is None:
                return False
        return True

    def _prefill_staging_slot_nbytes(self, tokens: int) -> int:
        from math import prod

        descriptor = self.manifest.get("host_staging") or {}
        dtype_sizes = {"float32": 4, "bfloat16": 2, "float16": 2, "int32": 4, "int64": 8, "uint8": 1}
        extent = -(-(tokens * 4) // 256) * 256
        for table in descriptor.get("tables", ()):
            width = prod(table["host_shape"][1:]) if len(table["host_shape"]) > 1 else 1
            itemsize = dtype_sizes[table["host_dtype"]]
            extent = -(-(extent + tokens * width * itemsize) // 256) * 256
        embedding = descriptor.get("token_embedding")
        if embedding is not None:
            width = prod(embedding["host_shape"][1:]) if len(embedding["host_shape"]) > 1 else int(embedding["width"])
            extent = -(-(extent + tokens * width * 2) // 256) * 256
        return extent

    def _prefill_staging_nbytes(self, tokens):
        descriptor = self.manifest.get("host_staging") or {}
        packed_bytes = (packed_prefill_staging_nbytes(descriptor, tokens)
                        if self.manifest.get("target") == "nvidia-sm120" else 0)
        return 2 * self._prefill_staging_slot_nbytes(tokens) + packed_bytes

    def _bucket_metadata(self, bucket):
        if bucket is None:
            return {}
        desc = getattr(self, "_descriptors", {}).get(bucket, {})
        meta = desc.get("metadata")
        if meta:
            return meta
        serve_ir = desc.get("serve_ir")
        if isinstance(serve_ir, dict) and serve_ir.get("metadata"):
            return serve_ir["metadata"]
        runtime = getattr(self, "_runtimes", {}).get(bucket)
        ir_module = getattr(runtime, "ir_module", None)
        return getattr(ir_module, "metadata", {}) or {}

    def _prefill_auxiliary_specs(self, tokens, *, bucket=None, external_taps=False):
        decode_module = getattr(getattr(self, "_decode", None), "ir_module", None)
        metadata = getattr(decode_module, "metadata", None) or self._bucket_metadata(self._small_t_bucket_id)
        if "dflash_tap_layers" not in metadata:
            return ()
        torch = _torch()
        taps_only = self._bucket_metadata(bucket).get("prefill_taps_only") is True
        tap_rows = self._prefill_tap_rows(tokens, bucket)
        taps = () if external_taps else (((tap_rows, 10240), torch.bfloat16),)
        return taps if taps_only else (*taps, ((tokens, 2048), torch.float32))

    def _prefill_tap_rows(self, tokens, bucket):
        metadata = self._bucket_metadata(bucket)
        return min(tokens, metadata.get("prefill_tap_window", tokens))

    def _prefill_auxiliary_nbytes(self, tokens, *, bucket=None, external_taps=False):
        return sum(rows * width * dtype.itemsize for (rows, width), dtype in
                   self._prefill_auxiliary_specs(tokens, bucket=bucket, external_taps=external_taps))

    def _build_prefill_borrow_plans(self) -> dict[str, dict[str, int]]:
        plans = {}
        bank = self._runtimes[self._small_t_bucket_id]._expert_bank
        slot_bytes = bank.nvfp4.slot_bytes if bank is not None and bank.nvfp4 is not None else 0
        has_cold = bank is not None and bank.cold_bytes > 0 and slot_bytes > 0
        for bucket_id in self._prefill_bucket_ids:
            desc = self._descriptors[bucket_id]
            cap = int(desc["ranges"]["tokens"][1])
            ws_nbytes = int(desc["workspace_nbytes"])
            ws_aligned = -(-ws_nbytes // 256) * 256
            if has_cold:
                full_slots = int(os.environ.get("FLAGMEGA_PREFILL_COLD_STAGE_SLOTS", "32"))
                if not 32 <= full_slots <= 64:
                    raise RuntimeContractError("Prefill cold staging slots must be between 32 and 64.")
                cold_banks, cold_slots = (4, full_slots) if cap >= 2048 else (2, 8)
                cold_nbytes = cold_banks * cold_slots * slot_bytes
            else:
                cold_banks = cold_slots = cold_nbytes = 0
            cold_offset = ws_aligned
            staging_offset = -(-(cold_offset + cold_nbytes) // 256) * 256
            staging_nbytes = self._prefill_staging_nbytes(cap)
            plans[bucket_id] = {
                "ws_nbytes": ws_nbytes,
                "cold_offset": cold_offset,
                "cold_nbytes": cold_nbytes,
                "cold_banks": cold_banks,
                "cold_slots": cold_slots,
                "staging_offset": staging_offset,
                "staging_nbytes": staging_nbytes,
                "total_bytes": staging_offset + staging_nbytes + self._prefill_auxiliary_nbytes(cap, bucket=bucket_id),
            }
        return plans

    def _workspace_nbytes_for(self, bucket_id: str, tokens: int | None = None) -> int:
        desc = self._descriptors[bucket_id]
        if tokens is None:
            return int(desc["workspace_nbytes"])
        end = 0
        for layout in desc["workspace_pools"].values():
            affine = layout.get("affine")
            if affine is not None and affine.get("symbol") == "tokens":
                need = min(
                    int(layout["nbytes"]),
                    AffinePoolSize.from_data(affine).nbytes_for(tokens),
                )
            else:
                need = int(layout["nbytes"])
            end = max(end, int(layout["offset"]) + need)
        return end

    def _dynamic_prefill_borrow_plan(self, bucket_id: str, tokens: int, *, external_taps=False) -> dict[str, int]:
        max_plan = self._prefill_borrow_plans[bucket_id]
        bank = self._runtimes[self._small_t_bucket_id]._expert_bank
        slot_bytes = bank.nvfp4.slot_bytes if bank is not None and bank.nvfp4 is not None else 0
        has_cold = max_plan["cold_nbytes"] > 0 and slot_bytes > 0
        ws_nbytes = self._workspace_nbytes_for(bucket_id, tokens)
        ws_aligned = -(-ws_nbytes // 256) * 256
        if has_cold:
            if tokens <= 512:
                want_banks, want_slots = 2, 8
            elif tokens <= 1024:
                want_banks, want_slots = 2, 16
            elif tokens <= 2048:
                want_banks, want_slots = 4, 16
            else:
                want_banks, want_slots = 4, max_plan["cold_slots"]
            cold_banks = min(want_banks, max_plan["cold_banks"])
            cold_slots = min(want_slots, max_plan["cold_slots"])
            cold_nbytes = cold_banks * cold_slots * slot_bytes
        else:
            cold_banks = cold_slots = cold_nbytes = 0
        cold_offset = ws_aligned
        staging_offset = -(-(cold_offset + cold_nbytes) // 256) * 256
        staging_nbytes = self._prefill_staging_nbytes(tokens)
        auxiliary_nbytes = self._prefill_auxiliary_nbytes(tokens, bucket=bucket_id, external_taps=external_taps)
        return {
            "ws_nbytes": ws_nbytes,
            "cold_offset": cold_offset,
            "cold_nbytes": cold_nbytes,
            "cold_banks": cold_banks,
            "cold_slots": cold_slots,
            "staging_offset": staging_offset,
            "staging_nbytes": staging_nbytes,
            "auxiliary_nbytes": auxiliary_nbytes,
            "total_bytes": staging_offset + staging_nbytes + auxiliary_nbytes,
        }

    def _workspace_pool_views(self, bucket_id: str, slab, *, tokens: int | None = None):
        views = {}
        for name, layout in self._descriptors[bucket_id]["workspace_pools"].items():
            affine = layout.get("affine")
            if tokens is not None and affine is not None and affine.get("symbol") == "tokens":
                nbytes = min(
                    int(layout["nbytes"]),
                    AffinePoolSize.from_data(affine).nbytes_for(tokens),
                )
            else:
                nbytes = int(layout["nbytes"])
            view = slab.narrow(0, layout["offset"], nbytes)
            if view.data_ptr() % layout["alignment"]:
                raise RuntimeContractError(f"Workspace pool {name!r} has an unaligned device base.")
            views[name] = view
        return views

    def select_bucket(self, runtime_dims) -> str:
        try:
            fixes = self._specs[0].fix_var_map
            if any(runtime_dims.get(symbol) != value for symbol, value in fixes.items()):
                raise IRSchemaError(f"Dimensions {dict(runtime_dims)} do not satisfy fixed dimensions {dict(fixes)}.")
            return self._bucket_by_index[bucket_index_for(self._specs, values=runtime_dims)]
        except IRSchemaError as error:
            raise RuntimeContractError(str(error)) from error

    def _infer_dims(self, arguments, indices):
        if len(arguments) != len(indices):
            raise RuntimeContractError(f"Multi-bucket entry expects {len(indices)} arguments, got {len(arguments)}.")
        tensors = {str(index): value for index, value in zip(indices, arguments, strict=True)}
        return resolve_runtime_dims(self._shapes.values(), tensors, self._dim_bounds)

    def bucket_for_inputs(self, *inputs) -> str:
        return self.select_bucket(self._infer_dims(inputs, self._input_indices))

    def _allocate_output(self, index, dims):
        torch = _torch()
        edge, shape, dtype = self._shapes[index]
        size = evaluate_external_shape(edge, shape, dims)
        lanes = dtype.lanes if isinstance(dtype, VectorType) else ()
        return torch.empty_strided((*size, *lanes), external_strides(edge["strides"], lanes),
                                   dtype=getattr(torch, (dtype.elem_type if lanes else dtype).value),
                                   device=self.device)

    def _arguments_with_outputs(self, inputs, dims):
        parameters = iter(inputs)
        outputs = []
        arguments = []
        for index, argument in enumerate(self._arguments):
            if argument["role"] == "parameter":
                arguments.append(next(parameters))
            else:
                output = self._allocate_output(index, dims)
                outputs.append(output)
                arguments.append(output)
        return tuple(arguments), tuple(outputs)

    def run(self, *inputs, stream=None):
        self._require_loaded()
        dims = self._infer_dims(inputs, self._input_indices)
        return self._submit(self.select_bucket(dims), inputs, dims=dims, stream=stream)

    def run_into(self, *arguments, stream=None, cuda_graph=True):
        dims = self._infer_dims(arguments, range(len(self._arguments)))
        self._submit(self.select_bucket(dims), arguments, stream=stream, cuda_graph=cuda_graph)

    def _submit(self, bucket_id, arguments, *, dims=None, stream=None, cuda_graph=True):
        with self._lock:
            self._require_loaded()
            torch = _torch()
            namespace = device_namespace(torch, self.device)
            caller = None if namespace is None else torch_stream(namespace, self.device, stream)
            if caller is not None and str(caller.device) != self.device:
                raise RuntimeContractError("Multi-bucket launch stream belongs to another device.")
            launch_stream = self._cuda_stream or caller
            previous = self._last_stream
            if previous is not None and stream_handle(previous) != stream_handle(launch_stream):
                launch_stream.wait_stream(previous)
            runtime = self.bucket_runtime(bucket_id)
            outputs = None
            with nullcontext() if caller is None else namespace.stream(caller):
                if dims is not None:
                    arguments, outputs = self._arguments_with_outputs(arguments, dims)
            cross_stream = caller is not None and stream_handle(caller) != stream_handle(launch_stream)
            if cross_stream:
                launch_stream.wait_stream(caller)
                for value in arguments:
                    if isinstance(value, torch.Tensor) and value.is_cuda:
                        value.record_stream(launch_stream)
            try:
                with nullcontext() if launch_stream is None else namespace.stream(launch_stream):
                    self._last_stream = launch_stream
                    if not runtime.prepared:
                        runtime._prepare_external(tuple(arguments))
                    if cuda_graph and self._descriptors[bucket_id]["execution_mode"] == "cuda_graph":
                        runtime.run_into(*arguments)
                    else:
                        runtime._launch_external_eager(arguments)
            finally:
                if cross_stream:
                    caller.wait_stream(launch_stream)
            self.last_bucket_id = bucket_id
            self._mark_prepared()
            return outputs

    def close(self, *, synchronize=True):
        for runtime in self._runtimes.values():
            abort = getattr(runtime, "_abort_small_t_cpu", None)
            if abort is not None:
                abort()
        with self._lock:
            super().close(synchronize=synchronize)

    def _release_resources(self):
        for runtime in self._runtimes.values():
            runtime.close()
        self._readonly = self._workspace = self._prefill_workspace = None
        self._borrowed_prefill_workspace = False
        self._prefill_workspace_nbytes = 0
        self._prefill_borrow_plans = {}
        self._last_stream = self._cuda_stream = self._graph_pool = None
