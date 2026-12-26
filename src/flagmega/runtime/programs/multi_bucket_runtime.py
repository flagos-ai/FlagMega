# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dispatch compact runtime tensors over one readonly image and scratch arena."""

from contextlib import nullcontext
from threading import RLock

from flagmega.errors import IRSchemaError, RuntimeContractError
from flagmega.ir import Dimension, VectorType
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
from flagmega.runtime.memory.shared_readonly import SharedReadonlyPool
from flagmega.runtime.programs.draft_policy import adaptive_window_enabled
from flagmega.runtime.programs.execution.bucket_workspace import BucketWorkspace

VERIFY_PREFILL_MAX_TOKENS = 64

def _allocate_aligned_bytes(torch, nbytes: int, device: str, alignment: int):
    if alignment <= 1 or nbytes <= 0 or torch.device(device).type != "cpu":
        return torch.empty(nbytes, dtype=torch.uint8, device=device)
    raw = torch.empty(nbytes + alignment, dtype=torch.uint8, device=device)
    pad = (-raw.data_ptr()) % alignment
    return raw.narrow(0, pad, nbytes)

class MultiBucketCallGraphRuntime(BucketWorkspace, RuntimeModule):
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
            resolve_device = getattr(anchor.hal, "runtime_device", None)
            target = self.manifest["target"]
            if resolve_device is None:
                anchor.hal.validate_device(torch, device, target)
            else:
                device = resolve_device(torch, device, target)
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


def __getattr__(name):
    if name == "HostStagedMultiBucketRuntime":
        from flagmega.runtime.programs.execution.host_staged_buckets import HostStagedMultiBucketRuntime

        return HostStagedMultiBucketRuntime
    raise AttributeError(name)
