# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stateful batch-one decode with artifact-backed host lookup tables."""

import weakref
from collections import OrderedDict
from collections.abc import Sequence
from contextlib import suppress
from math import prod
from typing import Any

from flagmega.artifacts.host_staging import (
    verify_host_staging_abi,
    verify_host_staging_payload,
)
from flagmega.artifacts.manifest import resolve_artifact_path
from flagmega.errors import ArtifactError, IRSchemaError, RuntimeContractError
from flagmega.ir import logical_type
from flagmega.ir.formats.host_fp8 import dequantize_q8_0_rows as dequantize_q8_0_rows
from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type
from flagmega.runtime.core.device_backend import (
    device_namespace,
)
from flagmega.runtime.core.lifecycle import RuntimeState
from flagmega.runtime.entries.entry_selection import _is_host_staged_decode_entry
from flagmega.runtime.entries.tensor_abi import (
    _allocate_tensor,
    _bind_ref_buffers,
    _runtime_tensor_shape,
    _torch,
    _torch_dtype,
)
from flagmega.runtime.extensions.ngram_hash import ngram_rows as ngram_rows
from flagmega.runtime.extensions.ngram_hash import ngram_rows_batch as ngram_rows_batch
from flagmega.runtime.memory.host_row_helpers import _HostRowFile as _HostRowFile
from flagmega.runtime.memory.host_table_store import ArtifactHostLookupTable as ArtifactHostLookupTable
from flagmega.runtime.memory.host_tables.host_embeddings import ArtifactHostTokenEmbedding as ArtifactHostTokenEmbedding
from flagmega.runtime.memory.host_tables.host_embeddings import ExternalHostTokenEmbedding as ExternalHostTokenEmbedding
from flagmega.runtime.memory.host_tables.host_prefill_rows import HostPrefillRows
from flagmega.runtime.memory.host_tables.host_staged_graphs import HostStagedGraphs
from flagmega.runtime.states.host_staged_lifecycle import HostStagedLifecycle
from flagmega.runtime.states.host_staged_state import HostStagedDecodeState as HostStagedDecodeState
from flagmega.runtime.states.host_staged_state import HostStagedPrefix as HostStagedPrefix
from flagmega.runtime.states.speculative_trace import SpeculativeTrace


def packed_prefill_staging_nbytes(descriptor, tokens):
    tables = (*descriptor.get("tables", ()), descriptor.get("token_embedding") or {})
    packed_row_bytes = max((
        prod(table["host_shape"][1:]) // 32 * 34
        for table in tables
        if table.get("encoding") == "q8_0" and table.get("host_dtype") == "bfloat16"
    ), default=0)
    return min(tokens * packed_row_bytes, 4 * 1024 * 1024)

def bank_graph_split_boundaries(specs):
    """Yield launch indices that can start a graph without an open fork."""
    open_forks = 0
    for index, spec in enumerate(specs):
        forks = sum(bool(spec.get(key)) for key in ("fork_gather", "fork_shared"))
        joins = sum(bool(spec.get(key)) for key in ("join_gather", "join_shared"))
        if not (open_forks or forks or joins):
            yield index
        open_forks = max(0, open_forks + forks - joins)

class HostStagedDecodeEntry(HostStagedLifecycle, SpeculativeTrace, HostPrefillRows, HostStagedGraphs):
    result_kind = "host_staged_logits_token_state"
    _staging_device: bool = True

    def __init__(self, artifact, manifest, ir_module, kernel, **kwargs):
        if not _is_host_staged_decode_entry(ir_module):
            raise RuntimeContractError("Host-staged decode has an incompatible entry ABI.")
        super().__init__(artifact, manifest, ir_module, kernel, **kwargs)
        self._tables = ()
        self._staged_rows = ()
        self._cuda_graphs = OrderedDict()
        self._seen_cuda_graph_keys = OrderedDict()
        self._graph_stream = None
        self._graph_compatible = False
        self._io_guard = None
        self._host_step_graphs = OrderedDict()
        self._states: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
        self._function = self.buffer_plan.function_map[ir_module.entry]
        self._parameter_types = tuple(ir_module.node_map[node].type for node, _ in self._function.parameters)
        self._output_types = tuple(ir_module.node_map[node].type for node, _ in self._function.outputs)
        try:
            self._paged_config = paged_attention_state_config_from_type(self._parameter_types[2])
            self._index_config = paged_attention_state_config_from_type(self._parameter_types[3])
        except IRSchemaError as error:
            raise RuntimeContractError(f"Host-staged decode has an invalid cache ABI: {error}") from error

    def load(self, device="cuda:0", *, shared_rdata=None):
        return HostStagedDecodeEntry._load_host_tables(self, lambda: super(HostStagedDecodeEntry, self).load(
            device, shared_rdata=shared_rdata,
        ))

    def _load_bucket_pools(self, device, **options):
        load_pools = super()._load_bucket_pools
        return self._load_host_tables(lambda: load_pools(device, **options))

    def _load_host_tables(self, load_pools):
        if self.runtime_state is not RuntimeState.CREATED:
            raise RuntimeContractError("Host-staged decode load requires a fresh runtime context.")
        descriptor = self.manifest.get("host_staging")
        if descriptor is None:
            raise ArtifactError("Host-staged decode requires a host staging descriptor.")
        if getattr(self, "_trust_verified", False):
            for source in descriptor["sources"]:
                path = resolve_artifact_path(self.artifact, source["path"])
                if not path.is_file() or path.stat().st_size != source["nbytes"]:
                    raise ArtifactError(f"Host staging source size mismatch: {source['path']}.")
        else:
            verify_host_staging_payload(self.artifact, descriptor["sources"])
        sources = tuple(resolve_artifact_path(self.artifact, source["path"]) for source in descriptor["sources"])
        verify_host_staging_abi(self.ir_module, descriptor)
        tables = tuple(ArtifactHostLookupTable(
            sources, table, eos=descriptor["eos_token_id"], heads_per_ngram=descriptor["heads_per_ngram"],
        ) for table in descriptor["tables"])
        self._tables = tuple(zip(tables, descriptor["tables"], strict=True))
        self._staged_rows = self._tables
        torch = _torch()
        try:
            load_pools()
            self._staging_cuda = torch.device(self._device).type == "cuda"
            embedding = descriptor.get("token_embedding")
            if embedding is not None:
                source = sources[embedding["source"]]
                if embedding.get("ggml_type") == "Q8_0":
                    table = ExternalHostTokenEmbedding(source, embedding)
                else:
                    table = ArtifactHostTokenEmbedding(source, embedding, descriptor["vocab_size"],
                                                       pin_memory=self._staging_cuda)
                self._staged_rows += ((table, {"host_dtype": "bfloat16", **embedding}),)
        except BaseException:
            self._release_resources()
            raise
        self._config = descriptor
        self._tokens = int(self.ir_module.metadata.get("tokens_per_call") or 1)
        self._slots = int(self.ir_module.metadata.get("rollback_slots", self._tokens - 1))
        self._kept_rows = int(self.ir_module.metadata.get("prefill_kept_rows") or 0)
        self._staging_device = device_namespace(torch, self._device) is not None
        self._io_device = torch.device(self._device)
        self._io_contracts = tuple(
            (name, torch.Tensor, (1,) if name == "input_ids" else _runtime_tensor_shape(value, name),
             _torch_dtype(torch, value.dtype))
            for name, value in (
                ("input_ids", logical_type(self._parameter_types[0])),
                ("logits", logical_type(self._output_types[0])),
                ("next_token", logical_type(self._output_types[1])),
            )
        )
        self._capacity = min(self._paged_config.max_sequence_length, self._index_config.max_sequence_length)
        return self


    def run_cli_steps(self, step_inputs: Sequence[Any], *, owner=None) -> dict[str, Any]:
        owner = self if owner is None else owner
        state = self.create_state()
        try:
            logits, next_token = self.create_outputs()
            owner.prepare(step_inputs[0], state, logits=logits, next_token=next_token)
            for step_input in step_inputs:
                owner.run_into(logits, next_token, step_input, state)
            self._synchronize_device(_torch())
            vmm_paged = getattr(state, "vmm_paged", None)
            vmm_index = getattr(state, "vmm_index", None)
            if vmm_paged is not None and vmm_index is not None:
                paged_block_bytes = prod(self._paged_config.storage_shape[1:]) * state.paged.kv_caches.element_size()
                index_block_bytes = prod(self._index_config.storage_shape[1:]) * state.index.kv_caches.element_size()
                paged_blocks = min(self._paged_config.num_blocks, vmm_paged.mapped_bytes // paged_block_bytes)
                index_blocks = min(self._index_config.num_blocks, vmm_index.mapped_bytes // index_block_bytes)
                kv_caches = state.paged.kv_caches[:paged_blocks].detach().cpu()
                index_caches = state.index.kv_caches[:index_blocks].detach().cpu()
            else:
                kv_caches = state.paged.kv_caches.detach().cpu()
                index_caches = state.index.kv_caches.detach().cpu()
            return {
                "logits": logits.detach().cpu(),
                "next_token": next_token.detach().cpu(),
                "convolution_state": state.gdn.convolution.detach().cpu(),
                "recurrent_state": state.gdn.recurrent.detach().cpu(),
                "kv_caches": kv_caches,
                "index_caches": index_caches,
                "ple_history": tuple(value.detach().cpu() for value in state.history),
                "seq_lens": state.paged.seq_lens.detach().cpu(),
            }
        finally:
            if hasattr(state, "close"):
                state.close()

    def create_outputs(self):
        self._require_loaded()
        torch = _torch()
        return tuple(_allocate_tensor(torch, logical_type(value), self._device)
                     for value in self._output_types[:2])

    def _validate_step(self, input_ids, state, logits, next_token, *, token_value=None):
        if self._io_guard is None or not self._io_guard(input_ids, logits, next_token):
            for (name, tensor, shape, dtype), value in zip(
                self._io_contracts, (input_ids, logits, next_token), strict=True
            ):
                if (
                    not isinstance(value, tensor)
                    or value.shape != shape
                    or value.dtype != dtype
                    or value.device != self._io_device
                    or not value.is_contiguous()
                ):
                    raise RuntimeContractError(
                        f"{name} must be contiguous with shape {shape} and dtype {dtype} on {self._device}."
                    )
        if state.length >= self._capacity:
            raise RuntimeContractError("Host-staged decode exceeds artifact cache capacity.")
        step_tokens = getattr(self, "_tokens", 1)
        if step_tokens > 1:
            if state.length + step_tokens > self._capacity:
                raise RuntimeContractError("Host-staged verify step exceeds artifact cache capacity.")
            tokens = [int(value) for value in input_ids.tolist()]
        else:
            tokens = [self.read_next_token(input_ids, state) if token_value is None else token_value]
        if (len(state.context) != self._config["ngram_size"] - 1
                or any(type(value) is not int or not 0 <= value < self._config["vocab_size"]
                       for value in (*state.context, *tokens))):
            raise RuntimeContractError("Host-staged decode requires a valid token and complete n-gram context.")
        return tokens[0] if step_tokens == 1 else tokens

    @staticmethod
    def _token_version(tensor):
        if tensor.is_inference():
            return None
        return tensor._version

    def read_next_token(self, token, state):
        """Return the completed host-visible token from a decode step."""
        staged = state.staged_token
        if (staged is None or token is not staged[0]
                or token.data_ptr() != staged[1] or self._token_version(token) != staged[2]):
            if getattr(token, "is_cuda", False) and getattr(self, "_bank_stream", None) is not None:
                self._bank_stream.synchronize()
            return int(token.item())
        if state.staged_token_value is None:
            self._bank_stream.synchronize()
            state.staged_token_value = int(state.pinned_next_token.item())
        return state.staged_token_value

    def _prepare_io_guard(self, input_ids, logits, next_token):
        self._io_guard = self._tensor_guard((input_ids, logits, next_token))


    def _binding_values(self, input_ids, state, logits, next_token):
        params, outputs = self._function.parameters, self._function.outputs
        reference_values = self._reference_tensors(state)
        if len(reference_values) != len(state.reference_values) or any(
                a is not b for a, b in zip(reference_values, state.reference_values, strict=True)):
            references = self._state_reference_values(state)
            template = {}
            for i, values in enumerate(references):
                template.update(_bind_ref_buffers(self._parameter_types[i + 1], params[i + 1][1], values))
                template.update(_bind_ref_buffers(self._output_types[i + 2], outputs[i + 2][1], values))
            for row, (_, descriptor) in zip(state.rows, self._staged_rows, strict=True):
                template[params[descriptor["rows_parameter_index"]][1][0]] = row
            state.binding_template = template
            state.reference_values = reference_values
        bindings = dict(state.binding_template)
        bindings.update({params[0][1][0]: input_ids, outputs[0][1][0]: logits, outputs[1][1][0]: next_token})
        for i, (_, descriptor) in enumerate(self._tables):
            bindings[params[descriptor["history_parameter_index"]][1][0]] = state.history[i]
            bindings[outputs[descriptor["next_history_output_index"]][1][0]] = state.next_history[i]
        if state.token_states:
            slots, tables = len(state.token_states), len(self._tables)
            for t, slot in enumerate(state.token_states):
                values = {"convolution": slot.convolution, "recurrent": slot.recurrent}
                index = len(params) - slots - 1 + t
                bindings.update(_bind_ref_buffers(self._parameter_types[index], params[index][1], values))
                index = len(outputs) - (state.dflash_taps is not None) - 1 - tables - slots + t
                bindings.update(_bind_ref_buffers(self._output_types[index], outputs[index][1], values))
            bindings[params[-1][1][0]] = state.gdn_updates.recurrent
        if state.kept_rows is not None:
            bindings[params[-2][1][0]] = state.kept_rows
            bindings[params[-1][1][0]] = state.gate_padding
        if state.hidden_streams is not None:
            tables = len(self._tables)
            last = len(outputs) - (state.dflash_taps is not None)
            for i, steps in enumerate(state.history_steps):
                bindings[outputs[last - tables - 1 + i][1][0]] = steps
            bindings[outputs[last - 1][1][0]] = state.hidden_streams
            if state.dflash_taps is not None:
                bindings[outputs[-1][1][0]] = state.dflash_taps
        if state.dflash_outputs:
            bindings.update((buffers[0], tensor) for (_, buffers), tensor in
                            zip(outputs[-2:], state.dflash_outputs, strict=True))
        return bindings


    def prepare(self, input_ids, state, *, logits=None, next_token=None):
        self._clear_cuda_graphs()
        if self._expert_bank is not None:
            self._clear_step_graphs()
        self._graph_compatible = False
        if logits is None or next_token is None:
            allocated = self.create_outputs()
            logits, next_token = (logits if logits is not None else allocated[0],
                                  next_token if next_token is not None else allocated[1])
        token = self._validate_step(input_ids, state, logits, next_token)
        self._copy_rows(state, self._stage_rows(token, state))
        values = self._binding_values(input_ids, state, logits, next_token)
        if self._expert_bank is None or self._prepared is None:
            self._prepare_bound(values)
        else:
            self._validate_external_arguments(self._external_values(values))
        self._prepare_io_guard(input_ids, logits, next_token)
        self._compute_ple_split_index()
        self._graph_compatible = (
            self._staging_device
            and all(not kernel.contract.requires_grid_wide_sync
                    and not getattr(kernel.compiled_kernel.metadata, "launch_cooperative_grid", False)
                    and kernel._global_scratch is None for kernel in self._prepared)
        )
        return self


    def run_into(self, logits, next_token, input_ids, state, *, stream=None, capture_graph=True, token_value=None):
        self._run_into(
            logits, next_token, input_ids, state,
            stream=stream, capture_graph=capture_graph, token_value=token_value,
        )

    def _run_into(self, logits, next_token, input_ids, state, *, stream, capture_graph, token_value=None):
        if stream is not None:
            raise RuntimeContractError("Host staging uses the current PyTorch device stream.")
        self._require_prepared()
        paged = getattr(state, "paged", None)
        if (paged is not None and self._paged_config is not None
                and getattr(state, "vmm_paged", None) is not None
                and state.length + self._tokens > state.kv_mapped_tokens):
            self.ensure_kv_capacity(state, state.length + self._tokens)
        token = (
            self._validate_step(input_ids, state, logits, next_token, token_value=token_value)
            if token_value is not None
            else self._validate_step(input_ids, state, logits, next_token)
        )
        state.staged_token = None
        state.staged_token_value = None
        if getattr(self, "_expert_bank", None) is not None:
            self._launch_host_bank_graph(input_ids, state, logits, next_token, token, capture_graph=capture_graph)
        else:
            staging = self._stage_rows(token, state)
            if not (capture_graph and self._can_use_cuda_graph()
                    and self._replay_step(input_ids, state, logits, next_token, staging)):
                if self._graph_stream is not None:
                    self._graph_stream.synchronize()
                    for kernel in getattr(self, "_prepared", ()):
                        inner = getattr(kernel, "prepared", kernel)
                        if getattr(inner, "_global_scratch", None) is not None:
                            inner._scratch_stream = None
                self._copy_rows(state, staging)
                self._launch_bound_eager(self._binding_values(input_ids, state, logits, next_token))
        if getattr(self, "_staging_device", True):
            state.history, state.next_history = state.next_history, state.history
            state.history_swapped = not getattr(state, "history_swapped", False)
        else:
            for dst, src in zip(state.history, state.next_history, strict=True):
                dst.copy_(src)
        tokens = token if isinstance(token, list) else [token]
        state.step_context = (list(state.context), tokens)
        for value in tokens:
            state.context[:] = (*state.context[1:], value)
        state.length += len(tokens)

    def run(self, input_ids, state):
        logits, token = self.create_outputs()
        self._run_into(logits, token, input_ids, state, stream=None, capture_graph=False)
        return logits, token, state

    def _release_resources(self):
        self._clear_cuda_graphs()
        self._clear_step_graphs()
        if getattr(self, "_staging_cuda", False):
            with suppress(Exception):
                self._synchronize_device(_torch())
        for state in list(getattr(self, "_states", {}).values()):
            state.close()
        if hasattr(self, "_states"):
            self._states.clear()
        self._graph_stream = None
        self._graph_compatible = False
        self._io_guard = None
        for table, _ in self._staged_rows:
            table.close()
        self._staged_rows = ()
        self._tables = ()
        super()._release_resources()

def __getattr__(name):
    if name == "GeneratedHostStagedDecodeModule":
        from flagmega.runtime.entries.entry_adapters import GeneratedHostStagedDecodeModule

        return GeneratedHostStagedDecodeModule
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
