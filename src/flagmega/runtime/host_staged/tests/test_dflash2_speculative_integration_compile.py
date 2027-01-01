# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile regression coverage."""

from types import SimpleNamespace
import pytest
import torch


def test_verify_commit_publishes_prefix_on_dedicated_stream(monkeypatch):
    from contextlib import nullcontext
    from threading import RLock

    from flagmega.errors import RuntimeContractError
    from flagmega.runtime.host_staged import verify_state
    from flagmega.runtime.host_staged import HostStagedMultiBucketRuntime

    updates = []
    stream = SimpleNamespace(device="cuda:0", wait_event=lambda event: updates.append(("wait", event)))
    transaction = SimpleNamespace(
        pending=(0, (0, 1, 2)), commit_stream=stream, taps_ready=object(),
        committed=SimpleNamespace(record=lambda: updates.append("record")), commit_in_flight=False,
    )
    state = SimpleNamespace(
        length=0, context=[1, 2], history_swapped=False,
        gdn=SimpleNamespace(convolution=torch.zeros(1), recurrent=torch.zeros(1)),
        paged=SimpleNamespace(seq_lens=torch.zeros(1), kv_caches=torch.zeros(1), slot_mapping=torch.zeros(1)),
        index=SimpleNamespace(kv_caches=torch.zeros(1), seq_lens=torch.zeros(1),
                              block_table=object(), slot_mapping=torch.zeros(1)),
        vmm_paged=None, vmm_index=None,
        history=(torch.zeros((9, 4)),), next_history=(torch.ones((9, 4)),),
        verify_buffers=transaction, verify_trace=SimpleNamespace(tree_meta=torch.ones(8, dtype=torch.int32)),
    )
    runtime = object.__new__(HostStagedMultiBucketRuntime)
    runtime._unified_small_t = False
    runtime._small_t_bucket_id = "decode"
    runtime._small_t_max = 1
    runtime._verify_max = 8
    runtime._device = "cuda:0"
    runtime._lock = RLock()
    monkeypatch.setattr(torch.cuda, "stream", lambda actual: nullcontext())
    monkeypatch.setattr(verify_state, "verify_commit_fused_960cta",
                        lambda *args, **kwargs: updates.append(("commit", args, kwargs)))
    history = state.history[0]
    with pytest.raises(RuntimeContractError, match="pending verification prefix"):
        runtime.commit_verify(4, [1, 2, 3, 42], state)
    assert not updates and state.length == 0
    runtime.commit_verify(3, [1, 2, 42], state)
    assert updates[0] == ("wait", transaction.taps_ready)
    assert updates[1][1][0] is state.gdn.recurrent
    assert updates[1][1][8] is state.verify_trace
    assert updates[1][2] == {"n_keep": 3, "pooled_ready": True}
    assert updates[2] == "record"
    assert state.length == 3 and state.context == [1, 2]
    assert transaction.pending is None and transaction.commit_in_flight
    with pytest.raises(RuntimeContractError, match="no pending verification"):
        runtime.commit_verify(3, [1, 2, 42], state)

    from flagmega.runtime.host_staged.decode_entry import HostStagedDecodeEntry

    decode = SimpleNamespace(_require_loaded=lambda: None, _synchronize_device=lambda torch: None,
                             _config={"eos_token_id": 0, "ngram_size": 3})
    HostStagedDecodeEntry.reset_state(decode, state, preserve_graphs=True)
    assert state.history[0] is history
    assert state.length == 0
    assert not state.verify_trace.tree_meta.any()

def test_imported_taps_come_from_zero_based_recurrent_layers(monkeypatch):
    from flagmega import ir
    from flagmega.compiler.models.qwen4_moe.importer import _dflash_tap_layers, _Qwen4MoeGraph
    from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
    from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig

    monkeypatch.delenv("FLAGMEGA_QWEN4_DFLASH_TAPS", raising=False)
    layers = tuple(range(19, 37))
    kinds = tuple("full_attention" if i % 4 == 3 else "linear_attention" for i in range(40))
    tokens = ir.DimVar("tokens", 1, 8)
    gdn = GatedDeltaNetStateConfig(30, 16, 32, 128, 128, 4, 2048).ref_type
    paged = PagedAttentionStateConfig(10, 2, 256, 256, 9)
    index = PagedAttentionStateConfig(10, 1, 128, 256, 9).ref_type
    config = SimpleNamespace(layer_types=kinds, hidden_size=2048, vocab_size=32, hc_width=8192,
                             hc_count=4, rotary_dim=64, rope_theta=1e7)
    importer = SimpleNamespace(
        config=config, tokens=tokens, layers=layers, dflash_taps=_dflash_tap_layers(layers),
        dflash_verify=True, gdn_ref_type=gdn, paged_config=paged, index_ref_type=index,
        model_prefix="model.", ple_layers=(), host_token_embedding=True, expert_bank=None,
        gguf=False, int8_fp32_streams=False,
        counts={kind: sum(kinds[i] == kind for i in layers) for kind in set(kinds)},
    )

    class TapGraph(_Qwen4MoeGraph):
        def decoder(self, kind, rotary, *, deferred=False):
            f = ir.F
            value = self.input(f"{kind}_streams", ir.tensor_type("bfloat16", (tokens, 8192)))
            state = self.input(f"{kind}_state", gdn if kind == "linear_attention" else paged.ref_type)
            layer_id = self.input(f"{kind}_layer_id", ir.tensor_type("int32", ()))
            params = [value, state, layer_id]
            outputs = [value, state]
            if kind == "full_attention":
                index_state = self.input("index", index)
                outputs.append(index_state)
                params.extend((index_state, self.input("advance", ir.tensor_type("bool", ())),
                               self.input("cos", rotary), self.input("sin", rotary)))
            outputs.append(f.tensors.slice(value, starts=(0,), ends=(2048,), axes=(1,)))
            self.function(kind, params, outputs)
            return kind, (), tuple(output.type for output in outputs)

        def dense_layer_weights(self, kind, layer_prefix, ordinal, layer):
            return {}

        def _head_input(self, streams, prefix, *, pending=()):
            return ir.F.tensors.cast(streams, "float32")

        def _decode_head(self, streams, prefix, *, mixed=False):
            return streams, ir.F.nn.greedy_sample(streams)

    module = TapGraph(importer, metadata={}).build()
    output = module.node_map[module.function_map["main"].outputs[-2]]
    tap_layers = tuple(module.node_map[module.node_map[value].inputs[0]].metadata["layer_index"]
                       for value in output.inputs)
    assert tap_layers == importer.dflash_taps == (20, 24, 28, 32, 36)
    assert all(kinds[layer] == "linear_attention" for layer in tap_layers)
    assert _dflash_tap_layers(tap_layers) == tap_layers

@pytest.mark.parametrize("width", [1, 3, 8])
def test_verify_reuses_seed_storage_and_keeps_prefill_logits(monkeypatch, width):
    from contextlib import nullcontext

    from flagmega.ir.schemas.shape_bucket import BINDING_KEY
    from flagmega.runtime.host_staged import HostStagedMultiBucketRuntime

    monkeypatch.setattr(torch.cuda, "Event", lambda: SimpleNamespace(record=lambda: None))
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: object())
    runtime = object.__new__(HostStagedMultiBucketRuntime)
    runtime._unified_small_t = width != 8
    runtime._small_t_bucket_id = "decode"
    runtime._small_t_max = 1
    runtime._verify_max = 8
    runtime._device = "cpu"
    runtime._cuda_stream = None
    runtime._verify_bucket_id = "verify"
    runtime._host_submission = nullcontext
    runtime._require_committed = lambda state: None
    submitted = []
    runtime._submit = lambda bucket, arguments: submitted.append(arguments)
    runtime.bucket_runtime = lambda bucket: SimpleNamespace(ir_module=SimpleNamespace(metadata={
        BINDING_KEY: {"role": "speculative_verify"}, "speculative_state_abi": 1, "verify_external_head": True,
    }))
    runtime._decode = SimpleNamespace(
        ir_module=SimpleNamespace(metadata={"dflash_tap_layers": (20, 24, 28, 32, 36)}),
        _config={"vocab_size": 64}, _staged_rows=[], ensure_kv_capacity=lambda *args: None,
        _prefill_rows=lambda ids, *args, **kwargs: (ids.to(torch.int32), ()),
        _prefill_arguments=lambda rt, ids, rows, logits, last, state, *, dflash_outputs: dflash_outputs,
    )
    seen = []
    runtime.bind_verify_head(lambda hidden, seeds, output: seen.append((seeds, seeds.clone())))
    state = SimpleNamespace(context=[], length=0, verify_buffers=None)
    logits = torch.full((1, 64), 0.5)
    verified = torch.empty(width, dtype=torch.int32)
    taps = torch.empty((width, 10240), dtype=torch.bfloat16)

    restores = []
    runtime._decode._tail_borrow = SimpleNamespace(
        workspace_restore_pending=False, poll_workspace_restore=lambda **kwargs: restores.append(kwargs),
        decode_restore_pause=nullcontext,
    )
    runtime.verify_into(logits, verified, taps, list(range(width)), state)
    assert not restores
    runtime._decode._tail_borrow.workspace_restore_pending = True
    runtime.verify_into(logits, verified, taps, list(range(width)), state, preseed_ids=list(range(16, 16 + width)))
    assert restores == [{"stream": runtime._cuda_stream}]
    runtime._decode._tail_borrow.workspace_restore_pending = False
    assert seen[0][0] is seen[1][0] is state.verify_buffers.seeds
    assert seen[0][1].flatten().tolist() == [*range(1, width), width - 1]
    assert seen[1][1].flatten().tolist() == list(range(16, 16 + width))
    multiple = torch.arange(2 * width, dtype=torch.int32).reshape(2, width).T
    runtime.verify_into(logits, verified, taps, list(range(width)), state, preseed_ids=multiple)
    runtime.verify_into(logits, verified, taps, list(range(width)), state, preseed_ids=multiple + 1)
    assert seen[2][0] is seen[3][0]
    assert torch.equal(seen[2][1], multiple)
    assert torch.equal(seen[3][1], multiple + 1)
    assert state.verify_buffers.logits is None
    assert all(outputs[0] is taps and outputs[1] is state.verify_buffers.outputs[1] for outputs in submitted)
    assert torch.equal(logits, torch.full_like(logits, 0.5))

def test_verify_widths_capture_into_one_pool(monkeypatch):
    from contextlib import contextmanager
    from unittest.mock import Mock

    from flagmega.runtime.host_staged import verify_transaction

    pool = (3, 7)
    stream = SimpleNamespace(cuda_stream=12)
    captures = []
    graph_exec = Mock()
    driver = Mock()
    driver.instantiate.return_value = graph_exec

    @contextmanager
    def graph(graph, **options):
        captures.append(options)
        yield

    monkeypatch.delenv("FLAGMEGA_DISABLE_CUDA_GRAPH", raising=False)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "Event", Mock())
    monkeypatch.setattr(torch.cuda, "Stream", Mock())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "graph", graph)
    monkeypatch.setattr(torch._C, "_cuda_getCurrentRawStream", lambda device: stream.cuda_stream, raising=False)
    monkeypatch.setattr("flagmega.runtime.hal.nvidia.async_submit.cuda_async_submit", lambda: driver)
    for width in (1, 8, 4):
        logits = torch.empty((1, 32))
        transaction = verify_transaction.VerifyTransaction(
            (), logits, 0, external_head=True, tokens=width, graph_pool=pool,
        )
        bindings = (transaction.seeds,)
        transaction.seeds = SimpleNamespace(device=torch.device("cuda:0"), get_device=lambda: 0)
        launch = Mock()
        for _ in range(3):
            transaction.replay("head", bindings, launch)
        assert launch.call_count == 2
    assert captures == [dict(stream=stream, pool=pool, capture_error_mode="thread_local")] * 3
    assert driver.instantiate.call_count == 3
    assert [call.args for call in graph_exec.launch.call_args_list] == [(stream.cuda_stream,)] * 6
