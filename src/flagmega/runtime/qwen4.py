# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""State and checkpoint-native PLE staging for batch-one Qwen4 decode."""

from dataclasses import dataclass

from flagmega.errors import RuntimeContractError
from flagmega.importer.checkpoint import checkpoint_from_path
from flagmega.importer.qwen4_moe.config import Qwen4MoeConfig
from flagmega.importer.qwen4_moe.ple_staging import PleHostTable
from flagmega.ir import RefType, logical_type
from flagmega.ir.ops.nn._paged_attention_state import (
    create_paged_attention_state,
    paged_attention_state_config_from_type,
)
from flagmega.runtime.module import (
    GeneratedTirCallGraphModule, GatedDeltaNetState, _allocate_tensor,
    _bind_ref_buffers, _paged_state_values, _torch, _validate_ir_tensor,
)


@dataclass
class Qwen4DecodeState:
    gdn: GatedDeltaNetState
    paged: object
    index: object
    history: tuple
    next_history: tuple
    context: list[int]
    length: int = 0


class GeneratedQwen4DecodeModule(GeneratedTirCallGraphModule):
    result_kind = "qwen4_logits_token_state"

    def __init__(self, artifact, manifest, ir_module, kernel):
        super().__init__(artifact, manifest, ir_module, kernel)
        self._tables = []
        self._function = self.buffer_plan.function_map[ir_module.entry]
        self._parameter_types = tuple(ir_module.node_map[node].type for node, _ in self._function.parameters)
        self._output_types = tuple(ir_module.node_map[node].type for node, _ in self._function.outputs)
        layers = ir_module.metadata["ple_layer_ids"]
        self._ple_layers = tuple(layer - 1 for layer in layers)
        if (len(self._parameter_types) != 4 + 2 * len(layers)
                or len(self._output_types) != 5 + len(layers)
                or not all(isinstance(value, RefType) for value in self._parameter_types[1:4])):
            raise RuntimeContractError("Qwen4 entry has an incompatible decode ABI.")
        self._paged_config = paged_attention_state_config_from_type(self._parameter_types[2])
        self._index_config = paged_attention_state_config_from_type(self._parameter_types[3])

    def load(self, device="cuda:0", *, shared_rdata=None):
        checkpoint = checkpoint_from_path(self.ir_module.metadata["checkpoint_path"])
        self._config = Qwen4MoeConfig.parse(checkpoint.config)
        for layer in self._ple_layers:
            self._tables.append(PleHostTable(checkpoint, self._config,
                                            self.ir_module.metadata["model_prefix"], layer))
        return super().load(device, shared_rdata=shared_rdata)

    def create_state(self):
        self._require_loaded()
        torch = _torch()
        gdn = GatedDeltaNetState(*(
            _allocate_tensor(torch, value, self._device, zero=True)
            for _, value in self._parameter_types[1].fields
        ))
        histories = tuple(logical_type(value) for value in self._parameter_types[5::2])
        return Qwen4DecodeState(
            gdn, create_paged_attention_state(self._paged_config, device=self._device),
            create_paged_attention_state(self._index_config, device=self._device),
            tuple(_allocate_tensor(torch, value, self._device, zero=True) for value in histories),
            tuple(_allocate_tensor(torch, value, self._device) for value in histories),
            [self._config.eos_token_id] * (self._config.ngram_size - 1),
        )

    def create_outputs(self):
        self._require_loaded()
        return tuple(_allocate_tensor(_torch(), logical_type(value), self._device)
                     for value in self._output_types[:2])

    def _bindings(self, input_ids, state, logits, next_token):
        _validate_ir_tensor("input_ids", input_ids, logical_type(self._parameter_types[0]), self._device)
        _validate_ir_tensor("logits", logits, logical_type(self._output_types[0]), self._device)
        _validate_ir_tensor("next_token", next_token, logical_type(self._output_types[1]), self._device)
        if state.length >= self._paged_config.max_sequence_length:
            raise RuntimeContractError("Qwen4 decode exceeds artifact cache capacity.")
        token = int(input_ids.item())
        fields = {
            "convolution": state.gdn.convolution, "recurrent": state.gdn.recurrent,
        }
        references = (fields, _paged_state_values(state.paged), _paged_state_values(state.index))
        params, outputs = self._function.parameters, self._function.outputs
        bindings = {params[0][1][0]: input_ids, outputs[0][1][0]: logits, outputs[1][1][0]: next_token}
        for i, values in enumerate(references):
            bindings.update(_bind_ref_buffers(self._parameter_types[i + 1], params[i + 1][1], values))
            bindings.update(_bind_ref_buffers(self._output_types[i + 2], outputs[i + 2][1], values))
        for i, table in enumerate(self._tables):
            rows = table.gather(token, state.context).to(self._device)
            bindings[params[4 + 2 * i][1][0]] = rows
            bindings[params[5 + 2 * i][1][0]] = state.history[i]
            bindings[outputs[5 + i][1][0]] = state.next_history[i]
        return bindings, token

    def prepare(self, input_ids, state, *, logits=None, next_token=None):
        if logits is None or next_token is None:
            allocated = self.create_outputs()
            logits, next_token = (logits if logits is not None else allocated[0],
                                  next_token if next_token is not None else allocated[1])
        values, _ = self._bindings(input_ids, state, logits, next_token)
        self._prepare_bound(values)
        return self

    def run_into(self, logits, next_token, input_ids, state, *, stream=None):
        if stream is not None:
            raise RuntimeContractError("Qwen4 PLE staging uses the current PyTorch CUDA stream.")
        values, token = self._bindings(input_ids, state, logits, next_token)
        self._launch_bound(values)
        state.history, state.next_history = state.next_history, state.history
        state.context[:] = (*state.context[1:], token)
        state.length += 1

    def run(self, input_ids, state):
        logits, token = self.create_outputs()
        self.run_into(logits, token, input_ids, state)
        return logits, token, state

    def close(self, *, synchronize=True):
        for table in self._tables:
            table.close()
        self._tables.clear()
        return super().close(synchronize=synchronize)
