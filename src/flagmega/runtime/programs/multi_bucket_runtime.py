# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dispatch compact runtime tensors over one readonly image and scratch arena."""

from contextlib import contextmanager, nullcontext
from threading import RLock

from flagmega.errors import IRSchemaError, RuntimeContractError
from flagmega.ir import Dimension, VectorType
from flagmega.ir.schemas.shape_bucket import bucket_index_for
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
        self._lock = RLock()
        self._last_stream = None
        self._cuda_stream = None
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
                    int(self._descriptors["decode"]["workspace_nbytes"])
                    if borrow_prefill_ws
                    else self.shared_workspace_nbytes
                )
                self._workspace = torch.empty(ws_nbytes, dtype=torch.uint8, device=device)
                if torch.device(device).type == "cuda":
                    self._cuda_stream = torch.cuda.Stream(device=device)
                    self._cuda_stream.wait_stream(torch.cuda.current_stream(device))
                shared_bank = {} if "expert_bank" in self.manifest else None
                order = sorted(self._runtimes, key=lambda bucket: self._descriptors[bucket]["execution_mode"]
                               != "cuda_graph")
                if borrow_prefill_ws:
                    self._runtimes["decode"]._extra_borrow_bytes = int(
                        self._descriptors["prefill"]["workspace_nbytes"]
                    )
                for bucket_id in order:
                    runtime = self._runtimes[bucket_id]
                    slab = self._workspace
                    if borrow_prefill_ws and bucket_id == "prefill":
                        prefill_ws = int(self._descriptors["prefill"]["workspace_nbytes"])
                        tail_borrow = getattr(self._runtimes["decode"], "_tail_borrow", None)
                        if tail_borrow is not None and tail_borrow.max_borrow_bytes >= prefill_ws:
                            slab = tail_borrow.placeholder_workspace(prefill_ws)
                            self._borrowed_prefill_workspace = True
                            self._prefill_workspace_nbytes = prefill_ws
                        else:
                            self._prefill_workspace = torch.empty(prefill_ws, dtype=torch.uint8, device=device)
                            slab = self._prefill_workspace
                    views = self._workspace_pool_views(bucket_id, slab)
                    graph_stream = (self._cuda_stream if self._descriptors[bucket_id]["execution_mode"] == "cuda_graph"
                                    else None)
                    runtime._load_bucket_pools(
                        device, shared_rdata=self._readonly, workspace_pools=views, graph_stream=graph_stream,
                        shared_expert_bank=shared_bank,
                    )
            except BaseException:
                self.close()
                raise
            return self

    def _should_borrow_prefill_workspace(self, torch, device) -> bool:
        if (not isinstance(self, HostStagedMultiBucketRuntime)
                or "expert_bank" not in self.manifest
                or torch.device(device).type != "cuda"):
            return False
        decode_ws = int(self._descriptors["decode"]["workspace_nbytes"])
        prefill_ws = int(self._descriptors["prefill"]["workspace_nbytes"])
        if prefill_ws <= decode_ws:
            return False
        from flagmega.ir.tir import WorkspaceLifetime

        zeroed_role = WorkspaceLifetime.PERSISTENT_ZEROED.buffer_role
        prefill_rt = self._runtimes["prefill"]
        if any(value.role == zeroed_role for value in getattr(prefill_rt.buffer_plan, "buffers", ())):
            return False
        return prefill_rt._expert_bank is not None and prefill_rt._expert_bank.nvfp4 is not None

    def _workspace_pool_views(self, bucket_id: str, slab):
        views = {}
        for name, layout in self._descriptors[bucket_id]["workspace_pools"].items():
            view = slab.narrow(0, layout["offset"], layout["nbytes"])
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
                        runtime.prepare(*arguments)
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
        self._last_stream = self._cuda_stream = None


class HostStagedMultiBucketRuntime(MultiBucketCallGraphRuntime):
    """Stage a causal prompt and hand the same state to the decode graph."""

    result_kind = "host_staged_logits_token_state"

    def __init__(self, artifact, manifest, ir_module, abi, buckets):
        super().__init__(artifact, manifest, ir_module, abi, buckets)
        if (set(self.bucket_ids) != {"decode", "prefill"}
                or self._descriptors["decode"]["ranges"] != {"tokens": [1, 1]}
                or self._descriptors["prefill"]["runtime_dim_symbols"] != ["tokens"]
                or self._descriptors["prefill"]["ranges"]["tokens"][0] != 2
                or self._descriptors["decode"]["execution_mode"] != "cuda_graph"
                or self._descriptors["prefill"]["execution_mode"] != "eager_dynamic"):
            raise RuntimeContractError("Host staging requires a decode point and a contiguous prefill interval.")
        self._decode = self.bucket_runtime("decode")
        self.max_prefill_tokens = self._descriptors["prefill"]["ranges"]["tokens"][1]

    def create_state(self):
        return self._decode.create_state()

    def create_outputs(self):
        return self._decode.create_outputs()

    def reset_state(self, state, *, preserve_graphs=False):
        with self._lock:
            tail_borrow = getattr(self._decode, "_tail_borrow", None)
            if tail_borrow is not None:
                tail_borrow.finish_workspace_restore()
            self._decode.reset_state(state, preserve_graphs=preserve_graphs)

    def read_next_token(self, token, state):
        return self._decode.read_next_token(token, state)

    @contextmanager
    def _host_submission(self):
        with self._lock:
            self._require_loaded()
            if self._cuda_stream is None:
                yield
                return
            torch = _torch()
            caller = torch.cuda.current_stream(self.device)
            self._cuda_stream.wait_stream(caller)
            try:
                with torch.cuda.stream(self._cuda_stream):
                    yield
            finally:
                caller.wait_stream(self._cuda_stream)

    def prepare(self, input_ids, state, *, logits=None, next_token=None):
        with self._host_submission():
            self._decode.prepare(input_ids, state, logits=logits, next_token=next_token)
            self._mark_prepared()
        return self

    def run_into(self, logits, next_token, input_ids, state, *, stream=None, capture_graph=True, token_value=None):
        if stream is not None:
            raise RuntimeContractError("Host staging uses the current PyTorch device stream.")
        with self._host_submission():
            tail_borrow = getattr(self._decode, "_tail_borrow", None)
            if tail_borrow is not None:
                tail_borrow.poll_workspace_restore(stream=self._cuda_stream)
            if not self._decode.prepared:
                self._decode.prepare(input_ids, state, logits=logits, next_token=next_token)
            self._decode.run_into(
                logits, next_token, input_ids, state, capture_graph=capture_graph, token_value=token_value,
            )
            self.last_bucket_id = "decode"
            self._mark_prepared()

    def prefill_into(self, logits, next_token, prompt_tokens, state):
        torch = _torch()
        with self._host_submission():
            tokens = torch.as_tensor(prompt_tokens, device="cpu")
            if (tokens.ndim != 1 or not tokens.numel()
                    or tokens.dtype not in (torch.int32, torch.int64)
                    or tokens.min().item() < 0 or tokens.max().item() >= self._decode._config["vocab_size"]):
                raise RuntimeContractError("Host prefill requires a nonempty vector of valid token IDs.")
            if state.length + tokens.numel() > self._decode._capacity:
                raise RuntimeContractError("Host prefill exceeds artifact cache capacity.")
            self._decode.ensure_kv_capacity(state, state.length + tokens.numel())
            runtime = self.bucket_runtime("prefill")
            tail_borrow = getattr(self._decode, "_tail_borrow", None) if self._borrowed_prefill_workspace else None
            if tail_borrow is not None:
                ws_slab = tail_borrow.borrow_workspace(self._prefill_workspace_nbytes)
                runtime._pool_values.update(self._workspace_pool_views("prefill", ws_slab))
            chunks = list(tokens.to(dtype=torch.int64).split(self.max_prefill_tokens))
            context_size = len(state.context)
            contexts = []
            cur_ctx = list(state.context)
            for chunk in chunks:
                contexts.append(list(cur_ctx))
                cur_ctx = (cur_ctx + chunk.tolist())[-context_size:] if context_size else []
            self._decode._ensure_prefill_staging(state, self.max_prefill_tokens, slots=2)
            from concurrent.futures import ThreadPoolExecutor

            use_prefetch = len(chunks) > 1
            pool = ThreadPoolExecutor(max_workers=1) if use_prefetch else None
            try:
                future = None
                for idx, (chunk, chunk_ctx) in enumerate(zip(chunks, contexts, strict=True)):
                    slot = idx & 1
                    if future is not None:
                        views, extent, slot = future.result()
                        future = None
                    else:
                        views, extent, slot = self._decode._prefill_rows_host(
                            chunk, chunk_ctx, state, self.max_prefill_tokens, slot=slot,
                        )
                    ids, rows = self._decode._prefill_rows_commit(views, extent, state, slot=slot)
                    if use_prefetch and idx + 1 < len(chunks) and chunks[idx + 1].numel() > 1:
                        future = pool.submit(
                            self._decode._prefill_rows_host,
                            chunks[idx + 1], contexts[idx + 1], state, self.max_prefill_tokens, (idx + 1) & 1,
                        )
                    size = chunk.numel()
                    if size == 1:
                        self.run_into(logits, next_token, ids, state)
                        continue
                    arguments = self._decode._prefill_arguments(runtime, ids, rows, logits, next_token, state)
                    self._submit("prefill", arguments, cuda_graph=False)
                    if size % 2:
                        state.history, state.next_history = state.next_history, state.history
                    else:
                        for history, updated in zip(state.history, state.next_history, strict=True):
                            history.copy_(updated, non_blocking=True)
                    state.context[:] = (state.context + chunk.tolist())[-context_size:] if context_size else []
                    state.length += size
                    state.staged_token = state.staged_token_value = None
            finally:
                if pool is not None:
                    pool.shutdown(wait=True)
                if tail_borrow is not None:
                    tail_borrow.release_workspace_async(wait_stream=self._cuda_stream)
