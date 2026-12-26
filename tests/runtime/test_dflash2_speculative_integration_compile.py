# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile regression coverage."""

import json
from types import SimpleNamespace
import pytest
import torch
from tests.runtime.test_dynamic_shape_triton_e2e import cli


def test_verify_commit_publishes_prefix_on_dedicated_stream(monkeypatch):
    from contextlib import nullcontext
    from threading import RLock

    from flagmega.errors import RuntimeContractError
    from flagmega.runtime.backends.triton import verify_state_runtime as verify_state
    from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime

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
        verify_buffers=transaction, verify_trace=SimpleNamespace(),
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

    from flagmega.runtime.memory.host_staging import HostStagedDecodeEntry

    decode = SimpleNamespace(_require_loaded=lambda: None, _synchronize_device=lambda torch: None,
                             _config={"eos_token_id": 0, "ngram_size": 3})
    HostStagedDecodeEntry.reset_state(decode, state, preserve_graphs=True)
    assert state.history[0] is history
    assert state.length == 0

@pytest.mark.parametrize("bucket", ("verify", "prefill_short", "small_t"))
def test_transactional_verify_emits_state_and_inline_tap_kernels(tmp_path, bucket):
    from flagmega import ir
    from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
    from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
    from flagmega.ir.schemas.states.speculative_verify import (
        GDN_TRACE_LAYOUT, INDEX_TRACE_LAYOUT, verify_trace_layout, with_verify_trace,
    )

    capacity = 16 if bucket == "small_t" else 8
    transactional = bucket != "prefill_short"
    tokens = ir.DimVar("tokens", 1, capacity)
    gdn_type = with_verify_trace(
        GatedDeltaNetStateConfig(30, 16, 32, 128, 128, 4, 2048, activation_dtype=ir.DType.FLOAT32).ref_type,
        verify_trace_layout(GDN_TRACE_LAYOUT, capacity),
    )
    index_type = with_verify_trace(PagedAttentionStateConfig(10, 1, 128, 256, 9, pooled_ratio=4).ref_type,
                                   verify_trace_layout(INDEX_TRACE_LAYOUT, capacity))
    cache_type = PagedAttentionStateConfig(10, 2, 256, 256, 9, cache_dtype=ir.DType.UINT8, kv_quant="int8_g64").ref_type

    class TransactionGraph(ir.Module):
        def forward(self):
            f = ir.F
            gdn = self.input("gdn", gdn_type)
            index = self.input("index", index_type)
            cache = self.input("cache", cache_type)
            qkv = self.input("qkv", ir.tensor_type("float32", (tokens, 8192)))
            z = self.input("z", ir.tensor_type("float32", (tokens, 4096)))
            ba_weight = self.input("ba_weight", ir.tensor_type("bfloat16", (64, 2048)))
            q6_weight = self.input("q6_weight", ir.tensor_type("uint8", (1024, 1680)))
            q6_scale = self.input("q6_scale", ir.tensor_type("float32", (1024, 8)))
            scan_weight = self.input("scan_weight", ir.tensor_type("uint8", (32, 3360)))
            scan_scale = self.input("scan_scale", ir.tensor_type("float32", (32, 16)))
            a_log = self.input("a_log", ir.tensor_type("float32", (32,)))
            bias = self.input("bias", ir.tensor_type("float32", (32,)))
            norm = self.input("norm", ir.tensor_type("float32", (128,)))
            weight = self.input("conv", ir.tensor_type("float32", (8192, 1, 4)))
            history = self.input("history", ir.tensor_type("float32", (9, 8192)))
            index_key = self.input("index_key", ir.tensor_type("float32", (tokens, 1, 128)))
            index_query = self.input("index_query", ir.tensor_type("bfloat16", (tokens, 4, 128)))
            index_norm = self.input("index_norm", ir.tensor_type("bfloat16", (128,)))
            cache_rows = self.input("cache_rows", ir.tensor_type("bfloat16", (tokens, 2, 256)))
            head = self.input("head", ir.tensor_type("float32", (tokens, 256)))
            codes = self.input("codes", ir.tensor_type("uint8", (8192, 256)))
            scales = self.input("scales", ir.tensor_type("float16", (8192, 8)))
            mixed, tap = f.tensors.get_items(
                f.nn.hc8_up_collapse(qkv, head, codes, scales, hc_count=4, stream_scale=0.5,
                                     capture_tap=True, name="collapse"), 0, 1,
            )
            ba = f.nn.fp32_router_logits(mixed, ba_weight, name="gate_projection")
            b = f.tensors.slice(ba, starts=(0,), ends=(32,), axes=(1,), name="gate_b")
            a = f.tensors.slice(ba, starts=(32,), ends=(64,), axes=(1,), name="gate_a")

            def project(value, weight, scale, name):
                return f.math.block_scaled_matmul(
                    value, weight, scale, weight_encoding="Q6_K", weight_block_n=1, weight_block_k=256,
                    activation_quantization="ggml_q8_1", output_data_type="float32", name=name,
                )

            projected = project(mixed, q6_weight, q6_scale, "input_projection")
            left = f.tensors.slice(projected, starts=(0,), ends=(512,), axes=(1,), name="projection_left")
            right = f.tensors.slice(projected, starts=(512,), ends=(1024,), axes=(1,), name="projection_right")
            layer = f.builtin.scalar_const(ir.tensor_type("int32", ()), 3)
            advance = f.builtin.scalar_const(ir.tensor_type("bool", ()), True)
            gdn_view = f.nn.gated_delta_net_state_slice(gdn, layer)
            conv = f.nn.gated_delta_net_convolution(qkv, gdn_view, weight, conv_kernel_size=4,
                                                   round_products=False, round_before_activation=False)
            conv_rows, gdn_view = f.tensors.get_items(conv, 0, 1)
            scan = f.nn.gated_delta_net_recurrent_core(
                gdn_view, conv_rows, z, qkv, b, a, a_log, bias, norm,
                num_key_heads=16, num_value_heads=32, key_head_dim=128, value_head_dim=128,
                epsilon=1e-6, qk_norm_mode="add", output_gate="sigmoid", norm_math_mode="accurate", preprojected_gates=True,
            )
            score = project(f.tensors.get_item(scan, 0), scan_weight, scan_scale, "scan_projection")
            ple, updated = f.tensors.get_items(f.nn.ple_short_conv(qkv, history, weight, dilation=3), 0, 1)
            stored = []
            for src, state, name in ((index_key, index, "index_snapshot"), (cache_rows, cache, "kv_update")):
                stored.append(f.nn.update_paged_attention_kv_cache(
                    f.tensors.repack(src, lanes=8, axis=-1), state, layer, advance, cache_kind="key",
                    layout=("seq", "head", "dim"), name=name,
                ))
            topk = f.nn.qsa_indexer(index_query, stored[0], layer, index_norm,
                                    compress_ratio=4, token_budget=2048, rotary_dim=64,
                                    theta=1e7, epsilon=1e-6, name="qsa_indices")
            query = f.tensors.reshape(z, (tokens, 16, 256))
            flash = f.nn.dsa_paged_attention_gated(
                query, topk, stored[1], layer, query, scale=256**-0.5, layout=("seq", "head", "dim"),
                hidden_size=4096, prefix_topk=True, name="flash",
            )
            self.function("main", (gdn, index, cache, qkv, z, ba_weight, q6_weight, q6_scale, scan_weight, scan_scale,
                                   a_log, bias, norm, weight, history, index_key, index_query, index_norm,
                                   cache_rows, head, codes, scales),
                          (score, ple, updated, mixed, tap, topk, flash, left, right, *stored))

    declaration = {
        "schema": "flagmega.shape-bucket/v2", "enable": True, "bucket": bucket, "buckets": [
            {"id": "prefill_short", "ranges": {"tokens": [2, 8]}},
            {"id": "verify", "ranges": {"tokens": [8, 8]}, "role": "speculative_verify"},
        ],
    }
    if bucket == "small_t":
        declaration["buckets"] = [
            {"id": "small_t", "ranges": {"tokens": [1, capacity]}, "execution_mode": "cuda_graph",
             "role": "speculative_verify"},
        ]
    module = TransactionGraph(dialect="high_level", stage="imported", entry="main",
                              metadata={"shape_bucket": declaration, "speculative_state_abi": 1}).build()
    checkpoint = ir.emit_module(module, tmp_path / "input.py")
    artifact = tmp_path / "artifact"
    cli("verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
    cli("compile", "--input", checkpoint, "--output", artifact, "--target", "nvidia-sm120", "--emit-executable")
    cli("artifact", "verify", artifact)
    sources = "\n".join(file.read_text() for file in artifact.rglob("*.py"))
    verify_calls = (
        "_verify_conv(", "_verify_scan(", "_verify_ple(", "_kv_row(", "_index_pool(",
        "hc8_up_tc_m8(",
    )
    assert all((call in sources) == transactional for call in verify_calls)
    assert "hc8_up_collapse_m8(" not in sources
    manifest = json.loads((artifact / "artifact.json").read_text())
    if bucket == "small_t":
        assert not any(pool.get("affine") for pool in manifest["codegen"]["runtime_binding"]["pools"])
        assert not any(spec["entry_symbol"].endswith("_union") for spec in manifest["codegen"]["kernels"]
                       if "flash" in spec["calls"])
        split_phases = [spec for spec in manifest["codegen"]["kernels"]
                        if "flash" in spec["calls"] and spec["entry_symbol"].endswith(("_kv_maximum", "_kv_partials"))]
        assert len(split_phases) == 2
        assert split_phases[0]["entry_symbol"].endswith("_kv_maximum")
        assert all(p["grid"] == [16 * capacity, 1, 1] and p["num_warps"] == 8 for p in split_phases)
    core, = (spec for spec in manifest["codegen"]["kernels"]
             if "flash" in spec["calls"] and not spec["entry_symbol"].endswith(("_union", "_kv_maximum", "_kv_partials")))
    assert core["compile_options"] == {"num_stages": 1}
    assert core["num_warps"] == (8 if transactional else 4)
    if bucket == "prefill_short":
        assert "mixed.to(tl.bfloat16)" in sources
    else:
        assert "NUM_TAPS=1, STREAM_SCALE=0.5, TILE_N=32," in sources
        assert "hc8_prepare_up_q8_m8" not in sources
        launches = manifest["codegen"]["kernels"]
        for op in ("input_projection", "scan_projection"):
            (launch,) = [launch for launch in launches if op in launch["calls"]]
            assert launch["num_warps"] == 4
        for copy in ("projection_left", "projection_right", "gate_a", "gate_b"):
            assert not any(copy in launch["calls"] for launch in launches)
        assert "_store_q8_1_m8" in sources
        assert core["grid"] == [2 * capacity, 1, 1]
        for op, expected in (
            ("collapse", [[8 * capacity, 1, 1]]),
            ("gate_projection", [[capacity // 4 * (64 // 4), 1, 1]] if bucket == "small_t" else [[2, 1, 1]]),
            ("index_snapshot", [[capacity, 1, 1]]),
            ("kv_update", [[capacity, 1, 1]]),
            ("qsa_indices", [[capacity // 4, 1, 1], [3 * (capacity // 4), 1, 1], [capacity, 1, 1]]),
        ):
            assert [launch["grid"] for launch in launches if op in launch["calls"]] == expected

def test_imported_taps_come_from_zero_based_recurrent_layers(monkeypatch):
    from flagmega import ir
    from flagmega.importer.models.qwen4_moe.importer import _dflash_tap_layers, _Qwen4MoeGraph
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
    from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime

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

    from flagmega.runtime.programs import verify_transaction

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
    monkeypatch.setattr(torch.cuda, "Event", Mock())
    monkeypatch.setattr(torch.cuda, "Stream", Mock())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "graph", graph)
    monkeypatch.setattr(torch._C, "_cuda_getCurrentRawStream", lambda device: stream.cuda_stream, raising=False)
    monkeypatch.setattr(verify_transaction, "cuda_async_submit", lambda: driver)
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
