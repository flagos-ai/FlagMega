# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The AMD C++ backend reads the next projection's first weights while CTAs wait at a grid barrier."""

from flagmega.codegen.cpp.platforms.amd import package as amd


def _descriptor(call):
    barrier = {"kind": "barrier", "scope": "grid"}
    event = {"kind": "call", "symbol": call["symbol"]}
    return {"grid_total_blocks": 64, "block_threads": 256, "render_calls": [call],
            "device_functions": [{"schedule": {"consumer_events": [barrier, event]}}]}


def _projection(**extra):
    return {"symbol": "proj", "family": "block_fp8", "k": 2048, "weight": "w", "local_n_capacity": 192,
            "weight_row_offset": "(((local_n_offsets) + ((shard_x) * 192))) * 1152 + (0) * 1", **extra}


def test_barrier_before_a_projection_reads_its_first_rows():
    descriptor = _descriptor(_projection())
    amd._prefetch_weights(descriptor)
    barrier = descriptor["device_functions"][0]["schedule"]["consumer_events"][0]
    assert barrier["cpp_prefetch"] == {"base": "w + ((((0) + ((shard_x) * 192))) * 1152 + (0) * 1)",
                                       "segments": 1, "stride": 0, "bytes": amd.PREFETCH_BYTES}


def test_prefetch_respects_the_budget_and_skips_other_families(monkeypatch):
    monkeypatch.setattr(amd, "PREFETCH_BYTES", 0)
    descriptor = _descriptor(_projection())
    amd._prefetch_weights(descriptor)
    assert "cpp_prefetch" not in descriptor["device_functions"][0]["schedule"]["consumer_events"][0]
    descriptor = _descriptor({"symbol": "moe", "family": "routed_bank_down"})
    amd._prefetch_weights(descriptor)
    assert "cpp_prefetch" not in descriptor["device_functions"][0]["schedule"]["consumer_events"][0]


def test_collapse_projection_reads_every_stream():
    call = _projection(cpp_collapse={"width": 2048, "hc_count": 4}, k=8192)
    descriptor = _descriptor(call)
    amd._prefetch_weights(descriptor)
    prefetch = descriptor["device_functions"][0]["schedule"]["consumer_events"][0]["cpp_prefetch"]
    assert prefetch["segments"] == 4 and prefetch["stride"] == 2048 * 4608
    assert prefetch["bytes"] * 4 <= amd.PREFETCH_BYTES and prefetch["bytes"] % 128 == 0


def test_configure_amd_entry_and_package_record_attested_plan():
    descriptor = {
        "warps": 8,
        "grid_total_blocks": 64,
        "block_threads": 256,
        "launch_scratch": {"nbytes": 256},
        "render_calls": [],
        "device_functions": [],
    }
    amd.configure_amd_entry(descriptor)
    assert descriptor["amd_plan"] == {
        "lds_arena_bytes": amd.LDS_ARENA_BYTES,
        "prefetch_code": True,
        "hc_fused_calls": 0,
        "q8_shared_producers": 0,
        "q8_shared_consumers": 0,
        "q8_only_producers": 0,
        "q8_private_calls": 0,
        "weight_prefetch_sites": 0,
        "scratch_regions": [],
    }
    pkg = {
        "native_program_contexts": [
            {
                "entry_id": 0,
                "symbol": "p0",
                "render_calls": [
                    {
                        "family": "routed_bank_gate_up",
                        "variant": "q4_wmma",
                        "outputs": [{"buffers": [{"abi": {
                            "storage": "workspace", "pool_byte_offset": 0,
                            "scalar_itemsize": 4, "scalar_lane_count": 1, "logical_shape": [8, 512],
                        }}]}],
                    }
                ],
            },
            {
                "entry_id": 1,
                "symbol": "p1",
                "render_calls": [
                    {
                        "family": "routed_bank_down",
                        "variant": "q4_wmma",
                        "routes_per_token": 1,
                        "routes": 8,
                        "expert_rows": 2048,
                        "inputs": [{"buffers": [{"abi": {
                            "storage": "workspace", "pool_byte_offset": 0,
                            "scalar_itemsize": 4, "scalar_lane_count": 1, "logical_shape": [8, 512],
                        }}]}],
                        "outputs": [{"buffers": [{"abi": {
                            "storage": "workspace", "pool_byte_offset": 65536,
                            "scalar_itemsize": 4, "scalar_lane_count": 1, "logical_shape": [8, 2048],
                        }}]}],
                    }
                ],
            },
        ],
        "cpp_programs": {"invocations": [{"entry_id": 0}, {"entry_id": 1}]},
    }
    plan = amd.configure_amd_package(pkg)
    assert plan == {"fp16_mid_pairs": [[0, 1]]}
    assert pkg["native_program_contexts"][0]["render_calls"][0]["cpp_fp16_mid"] is True
    assert pkg["native_program_contexts"][1]["render_calls"][0]["cpp_fp16_mid"] is True


def test_fuse_routed_tail_records_fp16_rounding_in_ir_and_matches_reference():
    from types import SimpleNamespace

    torch = __import__("pytest").importorskip("torch")
    from flagmega.evaluator import DictWeightResolver, TorchEvaluator
    from flagmega.evaluator.providers.nn.moe import evaluate_group_routes
    from flagmega.ir import Function, IRModule, Node, tensor_type, verify_module
    from flagmega.ir.ops.nn.moe.group_routes import GroupRoutes, group_layout
    from flagmega.passes.graph.residual.form_hc_pre import _fuse_routed_tail
    from flagmega.rules.neutral.helpers.utility import make_node

    evaluator = TorchEvaluator(DictWeightResolver({}))
    tokens, routes_per_tok, width, hidden, experts = 64, 2, 256, 256, 4
    routes = tokens * routes_per_tok
    group_rows = 64
    indices = group_layout(routes, experts, group_rows)[2]
    row_bytes = hidden // 256 * 144

    def _build(floating_point_contract: str | None):
        params = [
            Node("streams", "builtin.var", (), tensor_type("float32", (tokens, 4 * width)), attrs={"name": "streams"}),
            Node("value", "builtin.var", (), tensor_type("float32", (routes, hidden)), attrs={"name": "value"}),
            Node("ids", "builtin.var", (), tensor_type("int32", (1, indices)), attrs={"name": "ids"}),
            Node("bank", "builtin.var", (), tensor_type("uint8", (experts, width, row_bytes)), attrs={"name": "bank"}),
            Node("scores", "builtin.var", (), tensor_type("float32", (1, routes)), attrs={"name": "scores"}),
            Node("shared", "builtin.var", (), tensor_type("float32", (tokens, width)), attrs={"name": "shared"}),
            Node("gate", "builtin.var", (), tensor_type("float32", (tokens, 1)), attrs={"name": "gate"}),
            Node("injection", "builtin.var", (), tensor_type("float32", (tokens, 4)), attrs={"name": "injection"}),
        ]
        streams, value, ids, bank, scores, shared, gate, injection = params
        down = make_node("nn.routed_bank_down", "down", (value, ids, bank, scores), {
            "weight_encoding": "Q4_0X8", "activation_quantization": "fp16_operands",
            "per_route": True, "group_rows": group_rows, "tokens": tokens,
        }, {})
        reshaped = make_node("tensors.reshape", "reshaped", (down,), {"shape": (tokens, routes_per_tok, width)}, {})
        summed = make_node("math.reduce_sum", "summed", (reshaped,), {"axes": (1,), "keep_dims": False}, {})
        spread = make_node("tensors.broadcast_to", "spread", (gate,), {"shape": (tokens, width)}, {})
        gated_shared = make_node("math.mul", "gated_shared", (shared, spread), {}, {})
        merged = make_node("math.add", "merged", (summed, gated_shared), {}, {})
        out = make_node("nn.hyper_inject", "out", (streams, merged, injection), {}, {})
        fn = Function(name="main", parameters=tuple(p.id for p in params), outputs=(out.id,))
        return verify_module(IRModule(
            dialect="high_level",
            stage="canonical",
            nodes=(*params, down, reshaped, summed, spread, gated_shared, merged, out),
            functions=(fn,),
            entry="main",
            metadata={
                "tokens_per_call": tokens,
                "numerical_contract": "qwen4-gguf-decode",
                **({"floating_point_contract": floating_point_contract} if floating_point_contract else {}),
            },
        ))

    # Default contract: explicit FP16 per-route output in typed IR + numerical_contract tag.
    default_mod = _fuse_routed_tail(_build(None))
    down_node = next(n for n in default_mod.nodes if n.op == "nn.routed_bank_down")
    assert down_node.attrs["output_dtype"] == "float16"
    assert down_node.type.dtype.value == "float16"
    assert "fp16-routed-moe" in default_mod.metadata["numerical_contract"]

    # Strict contract: keeps FP32 per-route output and leaves numerical_contract untouched.
    strict_mod = _fuse_routed_tail(_build("strict"))
    strict_down = next(n for n in strict_mod.nodes if n.op == "nn.routed_bank_down")
    assert strict_down.attrs["output_dtype"] == "float32"
    assert strict_down.type.dtype.value == "float32"
    assert strict_mod.metadata["numerical_contract"] == "qwen4-gguf-decode"

    # Independent PyTorch reference validation: compare strict FP32 vs default FP16-rounded routes.
    torch.manual_seed(0)
    raw_ids = torch.randint(0, experts, (1, routes), dtype=torch.int64)
    grp_attrs = {"experts": experts, "rows": group_rows}
    grp_src = SimpleNamespace(id="ids", type=tensor_type("int64", (1, routes)))
    grp_node = SimpleNamespace(inputs=("ids",), attrs=grp_attrs, type=GroupRoutes.infer_type((grp_src,), grp_attrs))
    grouped_ids = evaluate_group_routes(GroupRoutes, grp_node, (raw_ids,), SimpleNamespace(torch=torch))
    inputs = {
        "streams": torch.randn(tokens, 4 * width, dtype=torch.float32) * 0.1,
        "value": torch.randn(routes, hidden, dtype=torch.float32) * 0.1,
        "ids": grouped_ids,
        "bank": torch.randint(0, 16, (experts, width, row_bytes), dtype=torch.uint8),
        "scores": torch.rand(1, routes, dtype=torch.float32),
        "shared": torch.randn(tokens, width, dtype=torch.float32) * 0.1,
        "gate": torch.sigmoid(torch.randn(tokens, 1, dtype=torch.float32)),
        "injection": torch.randn(tokens, 4, dtype=torch.float32) * 0.1,
    }
    strict_out = evaluator.run(strict_mod, inputs)[0]
    fp16_out = evaluator.run(default_mod, inputs)[0]
    # Pure FP32 pre-fusion module must match strict_mod identically.
    unfused_out = evaluator.run(_build("strict"), inputs)[0]
    torch.testing.assert_close(strict_out, unfused_out, atol=0.0, rtol=0.0)
    # FP16 per-route rounding stays tightly bounded against FP32 reference.
    max_abs = float((fp16_out - strict_out).abs().max().item())
    assert torch.isfinite(fp16_out).all()
    assert max_abs < 2e-2

    # Verify full CPU-side lowering through _q4_wmma_call and C++ codegen (no hidden cpp_fp16_routes cast).
    from flagmega.codegen.cpp import CPP_RENDERER_VERSION, describe_cpp_package, render_cpp_package
    from flagmega.compiler import Compiler, CompileOptions

    opts = CompileOptions(target="amd-gfx1151", codegen_backend="cpp")
    compiled = Compiler(opts).compile(default_mod)
    assert "fp16-routed-moe" in compiled.module.metadata.get("numerical_contract", "")
    source_text = render_cpp_package(describe_cpp_package(compiled.module), CPP_RENDERER_VERSION)
    assert "routed_down_tile" in source_text
    assert "inject_routes" in source_text
    assert "_Float16" in source_text
