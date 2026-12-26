# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""State regression coverage."""

import json
from types import SimpleNamespace
import pytest
import torch
from tests.runtime.test_dynamic_shape_triton_e2e import cli


def test_verify_head_graph_warmup_replay_and_output_binding(monkeypatch):
    from contextlib import contextmanager

    from flagmega.hosting import verify_head as verify_dense_m8
    from flagmega.hosting.runtime_host import _verification_head

    events = []
    capture = None
    stream = object()

    class Graph:
        def replay(self):
            events.append("replay")
            self.run()

    @contextmanager
    def graph(graph, *, stream, capture_error_mode):
        nonlocal capture
        events.append(("capture", stream, capture_error_mode))
        capture = graph
        yield
        capture = None

    def launch(hidden, planes, scales, seeds, workspace, *, result_out):
        def run():
            result_out.copy_(seeds[:, 0] + hidden[:, 0].to(torch.int32))

        if capture is None:
            events.append("eager")
            run()
        else:
            capture.run = run

    monkeypatch.delenv("FLAGMEGA_DISABLE_CUDA_GRAPH", raising=False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "graph", graph)
    monkeypatch.setattr(verify_dense_m8, "head_plane_views", lambda packed: packed)
    monkeypatch.setattr(verify_dense_m8, "head_m8_workspace", lambda hidden, count: object())
    monkeypatch.setattr(verify_dense_m8, "launch_screened_head_m8", launch)
    run = _verification_head(SimpleNamespace(verify_head_weights=lambda: (object(), torch.empty(1))))
    hidden = torch.zeros((8, 1))
    seeds = torch.zeros((8, 1), dtype=torch.int32)
    output = torch.empty(8, dtype=torch.int32)
    for value in range(3):
        seeds.fill_(value)
        run(hidden, seeds, output)
        assert output.tolist() == [value] * 8
    another = torch.empty_like(output)
    seeds.fill_(3)
    run(hidden, seeds, another)
    assert another.tolist() == [3] * 8 and output.tolist() == [2] * 8
    assert events == ["eager", ("capture", stream, "thread_local"), "replay", "replay", "eager"]

@pytest.mark.parametrize(("width", "tiles"), [(64, 2), (256, 8), (640, 20)])
def test_verify_gate_projection_uses_narrow_mma_tiles(tmp_path, width, tiles):
    from flagmega import ir

    class GateProjection(ir.Module):
        def forward(self):
            tokens = ir.DimVar("tokens", 1, 8)
            x = self.input("x", ir.tensor_type("float32", (tokens, 2048)))
            w = self.input("w", ir.tensor_type("bfloat16", (width, 2048)))
            projected = ir.F.nn.fp32_router_logits(x, w, name="gates")
            routed = ir.F.nn.staged_routing(projected, ir.F.builtin.none(), k=8, scoring="softmax", index_dtype="int32", name="route")
            self.function("main", (x, w), ir.F.tensors.get_items(routed, 0, 1))

    buckets = [
        {"id": "decode", "ranges": {"tokens": [1, 1]}},
        {"id": "prefill", "ranges": {"tokens": [2, 8]}},
        {"id": "verify", "ranges": {"tokens": [8, 8]}, "role": "speculative_verify"},
    ]
    declaration = {"schema": "flagmega.shape-bucket/v2", "enable": True, "buckets": buckets}
    module = GateProjection(dialect="high_level", stage="imported", entry="main",
                            metadata={"shape_bucket": declaration}).build()
    checkpoint = ir.emit_module(module, tmp_path / "input.py")
    artifact = tmp_path / "artifact"
    cli("verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
    cli("compile", "--input", checkpoint, "--bucket", "verify", "--output", artifact,
        "--target", "nvidia-sm120", "--emit-executable")
    cli("artifact", "verify", artifact)
    manifest = json.loads((artifact / "artifact.json").read_text())
    gate, = (spec for spec in manifest["codegen"]["kernels"] if "gates" in spec["calls"])
    assert gate["grid"] == [tiles, 1, 1]
    assert gate["num_warps"] == 4
    code = manifest["codegen"]
    source, = (artifact / spec["source"] for spec in code["program_sources"] if spec["symbol"] == gate["symbol"])
    assert "lo = (a - hi.to(tl.float32)).to(tl.bfloat16)" in source.read_text()
    route, = (spec for spec in manifest["codegen"]["kernels"] if "route" in spec["calls"])
    assert route["grid"] == [8, 1, 1] and route["num_warps"] == 4

def test_four_bucket_hc8_verify_fuses_injection_and_projections(tmp_path):
    from safetensors.torch import save_file

    from flagmega import ir
    from flagmega.evaluator import DictWeightResolver, TorchEvaluator
    from flagmega.importer.models.qwen4_moe.decoder import hyper_mix_primitives

    tokens = ir.DimVar("tokens", 1, 2048)
    f = ir.F

    class VerifyMix(ir.Module):
        def forward(self):
            parameters = []

            def arg(name, dtype, shape):
                value = self.input(name, ir.tensor_type(dtype, shape))
                parameters.append(value)
                return value

            def mix(name, streams, rows):
                affine = arg(name + "_affine", "bfloat16", (8192,))
                down = (arg(name + "_down", "uint8", (rows, 8192)),
                        arg(name + "_down_s", "float16", (rows, 256)))
                up = (arg(name + "_up", "uint8", (8192, 256)),
                      arg(name + "_up_s", "float16", (8192, 8)))
                return hyper_mix_primitives(
                    streams, affine, down, up, None, hc_count=4, epsilon=1e-6, stream_scale=0.25,
                    mix_product_cast_dtype="float32", collapsed_dtype="float32", injection_scale=2,
                    name=name, down_rows=256 if rows == 260 else None,
                )

            streams = arg("streams", "float32", (tokens, 8192))
            mixed, gate = mix("first", streams, 260)
            injected = f.nn.hyper_inject(streams, mixed, gate, name="residual_injection")
            final, _ = mix("final", injected, 256)
            tap = f.tensors.cast(final, "bfloat16", name="final_tap", metadata={"speculative_hidden_tap": True})
            self.function("main", parameters, (mixed, gate, final, injected, tap))

    buckets = [
        {"id": "decode", "ranges": {"tokens": [1, 1]}},
        {"id": "prefill_short", "ranges": {"tokens": [2, 256]}},
        {"id": "prefill", "ranges": {"tokens": [257, 2048]}},
        {"id": "verify", "ranges": {"tokens": [8, 8]}, "role": "speculative_verify"},
    ]
    metadata = {
        "shape_bucket": {"schema": "flagmega.shape-bucket/v2", "enable": True, "buckets": buckets},
        "speculative_state_abi": 1,
        "fp32_residual_fusions": True,
    }
    module = VerifyMix(dialect="high_level", stage="imported", entry="main", metadata=metadata).build()
    checkpoint = ir.emit_module(module, tmp_path / "input.py")
    artifact = tmp_path / "artifact"
    cli("verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
    weights = tmp_path / "weights.safetensors"
    save_file({}, weights)
    cli("compile", "--input", checkpoint, "--checkpoint", weights, "--output", artifact, "--target", "nvidia-sm120",
        "--topology", "nvidia-rtx5060ti", "--placement", "x=1/b", "--emit-executable")
    cli("artifact", "verify", artifact)
    formed_dir = tmp_path / "formed"
    cli("compile", "--input", checkpoint, "--bucket", "verify", "--stop-after", "form-hc-pre",
        "--output", formed_dir, "--target", "nvidia-sm120", "--topology", "nvidia-rtx5060ti", "--placement", "x=1/b")
    formed_path = formed_dir / "ir" / "final.py"
    cli("verify", formed_path, "--expect-stage", "hc_pre_formed", "--expect-dialect", "high_level")
    formed = ir.load_module(formed_path)
    assert sum(node.op == "nn.hc8_pre_mix" for node in formed.nodes) == 2

    generator = torch.Generator().manual_seed(13)
    inputs = {}
    for parameter in module.functions[0].parameters:
        node = module.node_map[parameter]
        shape = tuple(dim.fixed_value if dim.is_fixed else 8 for dim in node.type.shape)
        dtype = node.type.dtype.value
        if dtype == "uint8":
            value = torch.randint(-32, 32, shape, dtype=torch.int8, generator=generator).view(torch.uint8)
        elif dtype == "float16":
            value = (torch.rand(shape, generator=generator) / 1024).half()
        else:
            value = torch.randn(shape, generator=generator).to(getattr(torch, dtype))
        inputs[node.attrs["name"]] = value
    evaluator = TorchEvaluator(DictWeightResolver({}))
    for actual, expected in zip(evaluator.run(formed, inputs), evaluator.run(module, inputs), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)

    manifest = json.loads((artifact / "artifact.json").read_text())
    verify = manifest["buckets"][-1]["codegen"]
    sources = "\n".join((artifact / record["source"]).read_text() for record in verify["program_sources"])
    assert "hc8_mma_split" not in sources and "hc_pre_down_gate" not in sources
    assert not any("residual_injection" in spec["calls"] for spec in verify["kernels"])
    helpers = ("hc8_inject_norm_q8_m8", "hc8_down_inject_m8", "hc8_up_tc_m8")
    for helper in helpers:
        assert sources.count(f"{helper}(") == 2
    assert sorted(launch["grid"] for launch in verify["kernels"] if launch["entry_symbol"].endswith("_hc8_down")) == [
        [64, 4, 1], [65, 4, 1],
    ]
    assert [launch["grid"] for launch in verify["kernels"] if launch["entry_symbol"].endswith("_hc8_norm")] == [
        [4, 8, 1], [4, 8, 1],
    ]

@pytest.mark.gpu
def test_verify_head_graph_captures_default_seeds_with_exact_replay(monkeypatch):
    from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime
    from flagmega.runtime.programs.verify_transaction import VerifyTransaction

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    runtime = object.__new__(HostStagedMultiBucketRuntime)
    runtime._unified_small_t = False
    runtime._small_t_bucket_id = "decode"
    runtime._small_t_max = 1
    runtime._verify_max = 8
    calls = []

    def head(hidden, seeds, output):
        calls.append(torch.cuda.is_current_stream_capturing())
        output.copy_(hidden[:, 0].to(torch.int32) + seeds[:, 0])

    runtime._verify_head = head
    hidden = torch.arange(8, device="cuda", dtype=torch.float32)[:, None]
    output = torch.empty(8, device="cuda", dtype=torch.int32)
    ids = torch.empty_like(output)
    transaction = VerifyTransaction((None, hidden), hidden, 0, external_head=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    for mode in ("1", "0"):
        monkeypatch.setenv("FLAGMEGA_DISABLE_CUDA_GRAPH", mode)
        for start in (20, 25, 37, 49):
            with torch.cuda.stream(stream):
                ids.copy_(torch.arange(start, start + 8, device="cuda", dtype=torch.int32))
                runtime._run_verify_head(transaction, ids, hidden, output, None)
                actual = output.tolist()
            assert actual == [start + min(index + 1, 7) + index for index in range(8)]
    assert calls == [False, False, False, False, False, True]
