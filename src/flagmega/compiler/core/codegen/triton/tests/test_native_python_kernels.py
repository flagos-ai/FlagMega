# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for de-Jinja pure-Python @triton.jit kernels and native_call recipes."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

from flagmega.compiler.core.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry

_REPO_ROOT = Path(__file__).resolve().parents[7]
_SRC_ROOT = _REPO_ROOT / "src" / "flagmega" / "compiler"

_PURE_PYTHON_KERNELS = (
    ("flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.common.iq4_codebook", ("_flagmega_iq4_value",)),
    (
        "flagmega.compiler.core.codegen.triton.kernels._shared.jit.amd.common.native_gguf",
        ("_flagmega_amd_iq4_nl_lookup", "_flagmega_amd_signed_byte"),
    ),
    ("flagmega.compiler.ops.conv.codegen.triton.kernels.portable.conv2d", ("conv2d_portable_kernel",)),
    (
        "flagmega.compiler.ops.conv.codegen.triton.kernels.platforms.nvidia.sm120.conv2d_implicit_gemm",
        ("conv2d_sm120_implicit_gemm_kernel",),
    ),
    (
        "flagmega.compiler.ops.fused.codegen.triton.kernels.portable.gated_residual",
        ("gated_residual_add_kernel", "gated_residual_norm_kernel"),
    ),
    ("flagmega.compiler.ops.fused.codegen.triton.kernels.portable.swiglu", ("swiglu_kernel",)),
    ("flagmega.compiler.ops.fused.codegen.triton.kernels.portable.norm_rope", ("norm_rope_kernel",)),
    ("flagmega.compiler.ops.tensor.codegen.triton.kernels.portable.gather_rows", ("gather_rows_kernel",)),
    (
        "flagmega.compiler.ops.sampling.codegen.triton.kernels.portable.reduce",
        ("argmax_combine", "two_pass_argmax_partials_kernel", "two_pass_argmax_finalize_kernel"),
    ),
    (
        "flagmega.compiler.ops.embedding.codegen.triton.kernels.portable.dequant",
        ("q8_0_embedding", "iq4_value", "iq4_nl_embedding", "iq4_xs_embedding", "q4_k_embedding"),
    ),
    (
        "flagmega.compiler.ops.embedding.codegen.triton.kernels.platforms.nvidia.dequant",
        ("iq4_value", "iq4_nl_embedding", "iq4_xs_embedding"),
    ),
    (
        "flagmega.compiler.ops.embedding.codegen.triton.kernels.platforms.amd.dequant",
        ("iq4_value", "iq4_nl_embedding", "iq4_xs_embedding"),
    ),
    ("flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.bounded_trig", ("bounded_sincos",)),
    ("flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.pack_int8", ("pack_int8_kv",)),
    ("flagmega.compiler.ops.attention.codegen.triton.kernels.portable.pack_int8", ("pack_int8_kv",)),
    (
        "flagmega.compiler.ops.attention.codegen.triton.kernels.portable.rotary_positions",
        ("rotary_positions_kernel", "rope_portable_kernel"),
    ),
    ("flagmega.compiler.ops.attention.codegen.triton.kernels.portable.sdpa", ("sdpa_portable_kernel",)),
    (
        "flagmega.compiler.ops.recurrent.codegen.triton.kernels.portable.depthwise_conv",
        ("depthwise_state_convolution_kernel", "dynamic_conv_portable_kernel"),
    ),
    (
        "flagmega.compiler.ops.recurrent.codegen.triton.kernels.portable.ragged_gdn_conv",
        ("ragged_gdn_convolution_kernel",),
    ),
    ("flagmega.compiler.ops.matmul.codegen.triton.kernels.portable.warp_gemv", ("warp_gemv_tiled_kernel",)),
    ("flagmega.compiler.ops.matmul.codegen.triton.kernels.portable.warp_gemv_layout", ("warp_gemv_layout_kernel",)),
    ("flagmega.compiler.ops.matmul.codegen.triton.kernels.portable.tiled_gemm", ("tiled_gemm_kernel",)),
    ("flagmega.compiler.ops.matmul.codegen.triton.kernels.portable.q6_k_mma", ("q6_k_mma_kernel",)),
    ("flagmega.compiler.ops.moe.codegen.triton.kernels.portable.grouped_nvfp4_mma", ("grouped_nvfp4_mma_kernel",)),
)


@pytest.mark.parametrize(("module_name", "symbols"), _PURE_PYTHON_KERNELS)
def test_migrated_triton_kernels_are_pure_python_jit_functions(module_name: str, symbols: tuple[str, ...]) -> None:
    pytest.importorskip("triton")
    from triton.runtime.jit import JITFunction

    mod = importlib.import_module(module_name)
    for sym in symbols:
        fn = getattr(mod, sym)
        assert isinstance(fn, JITFunction), f"{module_name}.{sym} must be a @triton.jit function"


def test_retired_jinja_templates_do_not_exist_on_disk() -> None:
    retired = (
        "core/codegen/triton/kernels/_shared/ggml",
        "ops/conv/codegen/triton/templates",
        "ops/norm/codegen/triton/templates/norm_quantize_nvfp4",
        "ops/sampling/codegen/triton/templates/greedy_sample/_reduce.py.jinja",
        "ops/attention/codegen/triton/templates/rotary_positions",
        "ops/attention/codegen/triton/templates/sdpa/portable.py.jinja",
        "ops/attention/codegen/triton/templates/rotary_embedding/platforms/nvidia/bounded_trig.py.jinja",
        "ops/attention/codegen/triton/templates/update_paged_attention_kv_cache/platforms/nvidia/pack_int8.py.jinja",
        "ops/recurrent/codegen/triton/templates/depthwise_state_convolution",
        "ops/recurrent/codegen/triton/templates/ragged_gdn_convolution",
        "ops/matmul/codegen/triton/templates/dense_matmul/warp_gemv.py.jinja",
    )
    for rel in retired:
        assert not (_SRC_ROOT / rel).exists(), f"Retired Jinja path still exists: {rel}"


def _base_context(call: dict[str, object], **extra: object) -> dict[str, object]:
    return {
        "render_calls": (call,),
        "mesh_axes": (1,),
        "mesh_size": 1,
        "tasks_per_owner": 1,
        "launch_pdl": False,
        **extra,
    }


@pytest.mark.parametrize(
    ("spec", "call", "expected_import"),
    [
        (
            KernelTemplateSpec("conv2d", "portable"),
            {
                "family": "conv2d", "variant": "portable", "symbol": "k_conv", "signature": "v, w, b, r",
                "value": "v", "weight": "w", "bias": "b", "result": "r", "has_residual": False, "residual": None,
                "in_h": 8, "in_w": 8, "out_h": 8, "out_w": 8, "c_in": 16, "c_out": 32,
                "kh": 3, "kw": 3, "pad_h": 1, "pad_w": 1, "stride_h": 1, "stride_w": 1,
                "bm": 16, "bn": 32, "out_dtype": "tl.bfloat16",
            },
            "conv2d_portable_kernel",
        ),
        (
            KernelTemplateSpec("conv2d", "sm120_implicit_gemm", "nvidia", "sm120"),
            {
                "family": "conv2d", "variant": "sm120_implicit_gemm", "symbol": "k_conv_sm120",
                "signature": "v, w, b, r, res",
                "value": "v", "weight": "w", "bias": "b", "result": "r", "has_residual": True, "residual": "res",
                "in_h": 16, "in_w": 16, "out_h": 16, "out_w": 16, "c_in": 32, "c_out": 64,
                "kh": 3, "kw": 3, "pad_h": 1, "pad_w": 1, "stride_h": 1, "stride_w": 1,
                "bm": 32, "bn": 64, "bk": 32, "num_stages": 2, "group_m": 4, "wm": 2, "wn": 2,
                "out_dtype": "tl.bfloat16",
            },
            "conv2d_sm120_implicit_gemm_kernel",
        ),
        (
            KernelTemplateSpec("swiglu", "portable"),
            {
                "family": "swiglu", "variant": "portable", "symbol": "k_swiglu", "signature": "src, dst",
                "source": "src", "result": "dst", "rows": "4", "half": 64, "full_w": 128,
                "tile_n": 64, "tiles_per_row": 1, "gate_offset": 0, "up_offset": 64, "out_dtype": "tl.bfloat16",
            },
            "swiglu_kernel",
        ),
        (
            KernelTemplateSpec("gated_residual_add", "portable"),
            {
                "family": "gated_residual_add", "variant": "portable", "symbol": "k_gra",
                "signature": "res, br, g, out",
                "res": "res", "branch": "br", "gate": "g", "result": "out", "rows": "4",
                "width": 64, "tile_n": 64, "tiles_per_row": 1, "outer_mode": False, "hidden": 64,
                "gate_stride": 1, "gate_col_offset": 0, "has_gate_scale": False,
                "gate_in_scale": "1.0", "gate_out_scale": "1.0", "out_dtype": "tl.bfloat16",
            },
            "gated_residual_add_kernel",
        ),
        (
            KernelTemplateSpec("gated_residual_norm", "portable"),
            {
                "family": "gated_residual_norm", "variant": "portable", "symbol": "k_grn",
                "signature": "res, br, g, s, b, or_, on_",
                "res": "res", "branch": "br", "gate": "g", "scale": "s", "bias": "b",
                "out_res": "or_", "out_norm": "on_", "rows": "4", "width": 64, "tile": 64,
                "epsilon": "1e-06", "use_mean": True, "round_before_scale": False,
                "res_dtype": "tl.bfloat16", "norm_dtype": "tl.bfloat16",
            },
            "gated_residual_norm_kernel",
        ),
        (
            KernelTemplateSpec("norm_rope", "portable"),
            {
                "family": "norm_rope", "variant": "portable", "symbol": "k_nr", "signature": "v, w, t, r",
                "value": "v", "weight": "w", "table": "t", "result": "r", "rows": "4",
                "heads": 4, "head_dim": 64, "rotary_dim": 64, "half": 32, "tail_dim": 0, "tile_tail": 1,
                "tile_h": 4, "tile_half": 32, "row_stride": 256, "head_stride": 64, "out_row_stride": 256,
                "table_row_stride": 64, "epsilon": "1e-06", "weight_bias": "0.0", "interleaved": False,
                "packed_bf16_interleaved": False, "work_dtype": "tl.float32", "norm_dtype": "tl.bfloat16",
                "rope_in_dtype": "tl.bfloat16", "rope_out_dtype": "tl.bfloat16", "out_dtype": "tl.bfloat16",
            },
            "norm_rope_kernel",
        ),
        (
            KernelTemplateSpec("gather_rows", "portable"),
            {
                "family": "gather_rows", "variant": "portable", "symbol": "k_gr", "signature": "s, i, r",
                "source": "s", "indices": "i", "result": "r", "rows": "1", "tokens": "8", "width": 64, "tile": 64,
            },
            "gather_rows_kernel",
        ),
        (
            KernelTemplateSpec("rotary_positions", "portable"),
            {
                "family": "rotary_positions", "variant": "portable", "symbol": "k_rp", "signature": "p, c, s",
                "positions": "p", "cos": "c", "sin": "s", "rows": "4", "table": None, "has_table": False,
                "positions_in_table": 0, "width": 64, "tile": 64, "theta": "10000.0",
                "log2_theta": "13.287712", "scale": "1.0", "accurate": False, "frequencies_tuple": (),
            },
            "rotary_positions_kernel",
        ),
        (
            KernelTemplateSpec("rotary_positions", "portable", "listenai", "nebula"),
            {
                "family": "rotary_positions", "variant": "portable", "symbol": "k_rp_ln", "signature": "p, c, s",
                "positions": "p", "cos": "c", "sin": "s", "rows": "4", "table": None, "has_table": False,
                "positions_in_table": 0, "width": 64, "tile": 64, "theta": "10000.0",
                "log2_theta": "13.287712", "scale": "1.0", "accurate": True, "frequencies_tuple": (),
            },
            "rotary_positions_exp2_kernel",
        ),
        (
            KernelTemplateSpec("sdpa", "portable"),
            {
                "family": "sdpa", "variant": "portable", "symbol": "k_sdpa", "signature": "q, k, v, o",
                "query": "q", "key": "k", "value": "v", "output": "o",
                "q_tokens": "4", "kv_tokens": "4", "prefix_tokens": "0",
                "prefix_key": None, "prefix_value": None, "prefix_bounds": None,
                "query_heads": 4, "kv_heads": 2, "head_dim": 64, "tile_d": 64, "tile_kv": 32,
                "scale": "0.125", "causal": True, "has_prefix": False, "has_prefix_bounds": False,
                "prefix_cap": 0, "dtype": "tl.bfloat16",
            },
            "sdpa_portable_kernel",
        ),
        (
            KernelTemplateSpec("depthwise_state_convolution", "portable"),
            {
                "family": "depthwise_state_convolution", "variant": "portable", "symbol": "k_dsc",
                "signature": "s, w, h, r, u",
                "source": "s", "weight": "w", "history": "h", "result": "r", "updated": "u", "tokens": "4",
                "channels": 64, "history_size": 3, "kernel": 4, "dilation": 1,
                "history_stride_0": 3, "history_stride_1": 1, "updated_stride_0": 3, "updated_stride_1": 1,
                "source_stride_0": 64, "source_stride_1": 1, "weight_stride_0": 4, "weight_stride_last": 1,
                "result_stride_0": 64, "result_stride_1": 1, "dtype": "tl.bfloat16",
                "round_products": False, "round_before_activation": False, "current_first": False,
            },
            "depthwise_state_convolution_kernel",
        ),
        (
            KernelTemplateSpec("dynamic_conv", "portable"),
            {
                "family": "dynamic_conv", "variant": "portable", "symbol": "k_dc", "signature": "v, dw, bk, r",
                "value": "v", "dynamic_weights": "dw", "base_kernel": "bk", "result": "r", "tokens": "4",
                "hidden": 64, "group_size": 16, "groups": 4, "kernel_size": 3, "side": 0,
                "block": 64, "tiles_c": 1, "dtype": "tl.bfloat16",
            },
            "dynamic_conv_portable_kernel",
        ),
        (
            KernelTemplateSpec("ragged_gdn_convolution", "portable"),
            {
                "family": "ragged_gdn_convolution", "variant": "portable", "symbol": "k_rgc",
                "signature": "st, so, sl, off, qkv, w, out",
                "state": "st", "state_out": "so", "slots": "sl", "offsets": "off",
                "qkv": "qkv", "conv_weight": "w", "output": "out",
                "channels": 64, "history": 3, "lanes": 8, "tile": 64, "tiles": 1,
                "dtype": "tl.bfloat16", "round_products": False, "round_before_activation": False,
                "current_first": False,
            },
            "ragged_gdn_convolution_kernel",
        ),
        (
            KernelTemplateSpec("dense_matmul", "warp_gemv", "nvidia", "sm120"),
            {
                "family": "dense_matmul", "variant": "warp_gemv", "symbol": "k_wg", "signature": "s, w, r",
                "source": "s", "weight": "w", "result": "r", "k": 128, "local_n_capacity": 64,
                "tile_n": 4, "block_k": 128, "product_dtype": "tl.bfloat16",
            },
            "warp_gemv_layout_kernel",
        ),
        (
            KernelTemplateSpec("dense_matmul", "warp_gemv", "ascend", "c220"),
            {
                "family": "dense_matmul", "variant": "warp_gemv", "symbol": "k_wg_a", "signature": "s, w, r",
                "source": "s", "weight": "w", "result": "r", "k": 128, "local_n_capacity": 64,
                "tile_n": 4, "block_k": 128, "product_dtype": "tl.bfloat16",
            },
            "warp_gemv_tiled_kernel",
        ),
        (
            KernelTemplateSpec("dense_matmul", "tiled_gemm"),
            {
                "family": "dense_matmul", "variant": "tiled_gemm", "symbol": "k_tg", "signature": "a, b, o, m",
                "source_ptr": "a", "weight_ptr": "b", "output_ptr": "o", "tokens": "m",
                "width": 64, "k": 128, "tile_m": 16, "tile_n": 32, "tile_k": 32, "tiles_n": 2,
                "num_stages": 2, "transpose_b": True, "use_ieee_fp32": False,
                "compute_dtype": "tl.bfloat16", "output_dtype": "tl.bfloat16",
                "source_row_stride": 128, "source_col_stride": 1,
                "weight_row_stride": 128, "weight_col_stride": 1,
                "output_row_stride": 64, "output_col_stride": 1,
            },
            "tiled_gemm_kernel",
        ),
        (
            KernelTemplateSpec("quantized_matmul", "q6_k_mma"),
            {
                "family": "quantized_matmul", "variant": "q6_k_mma", "symbol": "k_q6k", "signature": "a, w, o, m",
                "source_ptr": "a", "weight_ptr": "w", "output_ptr": "o", "tokens": "m",
                "width": 64, "k": 512, "tile_m": 16, "tile_n": 32, "tiles_n": 2,
                "source_row_stride": 512, "output_row_stride": 64, "output_dtype": "tl.float32",
            },
            "q6_k_mma_kernel",
        ),
        (
            KernelTemplateSpec("grouped_matmul", "nvfp4_mma"),
            {
                "family": "grouped_matmul", "variant": "nvfp4_mma", "symbol": "k_gmma",
                "signature": "s, o, sl, r, st, c, idx, m",
                "source_ptr": "s", "output_ptr": "o", "slots_ptr": "sl", "resident_base": "r",
                "stage_base": "st", "cold_base": "c", "indices_ptr": "idx", "tokens": "m",
                "experts": 8, "routes": 2, "route_tile": 2, "n_groups": 2, "n_tiles_per_cta": 1,
                "component_offset": 0, "slot_bytes": 1024, "width": 64, "k": 128,
                "tile_m": 16, "tile_n": 32, "tile_k": 64, "num_stages": 2,
                "source_is_3d": False, "source_tok_stride": 128, "source_route_stride": 0,
                "output_tok_stride": 128, "output_route_stride": 64, "output_dtype": "tl.bfloat16",
            },
            "grouped_nvfp4_mma_kernel",
        ),
    ],
)
def test_native_call_recipes_render_valid_python_ast(
    spec: KernelTemplateSpec,
    call: dict[str, object],
    expected_import: str,
) -> None:
    registry = TritonTemplateRegistry()
    # Production call dicts always carry an `arguments` tuple from call_abi;
    # non-prefix recipes must NOT prepend it (prevents duplicate positional args).
    prod_call = {**call, "arguments": ("_should_not_be_prepended",)}
    rendered = registry.render_kernel(spec, _base_context(prod_call))
    assert expected_import in rendered.source
    assert "_should_not_be_prepended" not in rendered.source
    ast.parse(rendered.source)


def test_kernel_bundler_produces_compiler_free_source_with_linecache() -> None:
    pytest.importorskip("triton")
    import inspect
    from flagmega.compiler.core.codegen.triton.programs.kernel_bundler import bundle_triton_kernel_imports

    sample = (
        "import triton\n"
        "import triton.language as tl\n"
        "from flagmega.compiler.ops.embedding.codegen.triton.kernels.platforms.nvidia.dequant import (\n"
        "    iq4_xs_embedding as _iq4_xs,\n"
        ")\n"
        "from flagmega.compiler.ops.conv.codegen.triton.kernels.portable.conv2d import (\n"
        "    conv2d_portable_kernel as _conv2d,\n"
        ")\n"
    )
    bundled = bundle_triton_kernel_imports(sample)
    tree = ast.parse(bundled)
    # Zero flagmega.compiler.* imports may remain in the bundled source.
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("flagmega.compiler"), f"Leaked import: {node.module}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("flagmega.compiler"), f"Leaked import: {alias.name}"
    ns: dict[str, object] = {}
    exec(compile(bundled, "<test-bundled>", "exec"), ns)
    # Transitive Triton JIT functions and their source lines must be inspectable.
    assert "def iq4_xs_embedding(" in inspect.getsource(ns["_iq4_xs"].fn)
    assert "def conv2d_portable_kernel(" in inspect.getsource(ns["_conv2d"].fn)


def test_kernel_bundler_hardening_and_verifier_integration() -> None:
    import inspect
    from flagmega.artifacts.package.triton_source import _verify_runtime_imports
    from flagmega.compiler.core.codegen.triton.programs.kernel_bundler import bundle_triton_kernel_imports
    from flagmega.errors import ArtifactError, CodegenError

    # 1. Nested imports inside functions (like ggml_dequant) are rewritten with zero compiler imports left.
    nested_src = (
        "from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.ggml_dequant import (\n"
        "    decode_small_block_tile,\n"
        ")\n"
    )
    bundled_nested = bundle_triton_kernel_imports(nested_src)
    _verify_runtime_imports(ast.parse(bundled_nested))

    # 2. Non-bundleable compiler imports are rejected at emit time.
    with pytest.raises(CodegenError, match="non-bundleable compiler module"):
        bundle_triton_kernel_imports("from flagmega.compiler.core.driver import Compiler\n")

    # 3. Bare `import flagmega.compiler...` without alias and semicolon-joined imports are rejected.
    with pytest.raises(CodegenError, match="without `as` alias"):
        bundle_triton_kernel_imports(
            "import flagmega.compiler.ops.conv.codegen.triton.kernels.portable.conv2d\n",
        )
    with pytest.raises(CodegenError, match="Semicolon-joined"):
        bundle_triton_kernel_imports(
            "from flagmega.compiler.ops.conv.codegen.triton.kernels.portable.conv2d import conv2d_portable_kernel; x = 1\n",
        )

    # 4. Digest-keyed virtual filenames prevent two bundled versions from clobbering each other's linecache.
    from flagmega.compiler.core.codegen.triton.programs.kernel_bundler import _LOADER_TEMPLATE

    v1_code = (
        "_FLAGMEGA_BUNDLED_KERNELS = {'flagmega.compiler.ops.conv.codegen.triton.kernels.demo': "
        "'def f():\\n    return 1\\n'}\n"
        + _LOADER_TEMPLATE
    )
    v2_code = v1_code.replace("return 1", "return 2")
    ns1: dict[str, object] = {}
    ns2: dict[str, object] = {}
    exec(compile(v1_code, "<v1>", "exec"), ns1)
    exec(compile(v2_code, "<v2>", "exec"), ns2)
    f1 = ns1["_flagmega_load_bundled"]("flagmega.compiler.ops.conv.codegen.triton.kernels.demo").f
    f2 = ns2["_flagmega_load_bundled"]("flagmega.compiler.ops.conv.codegen.triton.kernels.demo").f
    assert "return 1" in inspect.getsource(f1)
    assert "return 2" in inspect.getsource(f2)

    # 5. Verifier rejects any leaked flagmega.compiler import embedded inside _FLAGMEGA_BUNDLED_KERNELS.
    tampered = "_FLAGMEGA_BUNDLED_KERNELS = {'m': 'from flagmega.compiler.core.driver import Compiler\\n'}\n"
    with pytest.raises(ArtifactError, match="disallowed compiler module"):
        _verify_runtime_imports(ast.parse(tampered))


@pytest.mark.nvidia
def test_triton_offline_lowering_of_migrated_wrappers_and_edge_cases() -> None:
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from flagmega.compiler.core.codegen.triton.programs.kernel_bundler import bundle_triton_kernel_imports
    from flagmega.compiler.ops.fused.codegen.triton.kernels.portable.norm_rope import norm_rope_kernel
    from flagmega.compiler.ops.recurrent.codegen.triton.kernels.portable.ragged_gdn_conv import (
        ragged_gdn_convolution_kernel,
    )

    target = GPUTarget("cuda", 90, 32)

    # 1. Production-shaped conv2d/portable wrapper bundled and lowered to TTIR.
    registry = TritonTemplateRegistry()
    conv_call = {
        "family": "conv2d", "variant": "portable", "symbol": "k_conv_prod",
        "signature": "v, w, b, r", "arguments": ("v", "w", "b", "r"),
        "value": "v", "weight": "w", "bias": "b", "result": "r",
        "has_residual": False, "residual": None,
        "in_h": 8, "in_w": 8, "out_h": 8, "out_w": 8, "c_in": 16, "c_out": 32,
        "kh": 3, "kw": 3, "pad_h": 1, "pad_w": 1, "stride_h": 1, "stride_w": 1,
        "bm": 16, "bn": 32, "out_dtype": "tl.bfloat16",
    }
    rendered = registry.render_kernel(KernelTemplateSpec("conv2d", "portable"), _base_context(conv_call))
    src = "import triton\nimport triton.language as tl\n" + bundle_triton_kernel_imports(rendered.source)
    import linecache

    linecache.cache["<conv-prod>"] = (len(src), None, src.splitlines(keepends=True), "<conv-prod>")
    ns: dict[str, object] = {}
    exec(compile(src, "<conv-prod>", "exec"), ns)
    conv_ast = ASTSource(
        fn=ns["k_conv_prod"],
        signature={"v": "*bf16", "w": "*bf16", "b": "*bf16", "r": "*bf16"},
    )
    triton.compile(conv_ast, target=target)

    # 2. norm_rope_kernel lowers cleanly with TAIL_DIM > 0 for BOTH interleaved and non-interleaved.
    import triton.language as tl

    for interleaved in (False, True):
        nr_ast = ASTSource(
            fn=norm_rope_kernel,
            signature={
                "value_ptr": "*bf16", "weight_ptr": "*bf16", "table_ptr": "*fp32", "result_ptr": "*bf16",
                "rows": "i32",
            },
            constexprs={
                "HEADS": 4, "HEAD_DIM": 80, "ROTARY_DIM": 64, "HALF": 32, "TAIL_DIM": 16,
                "TILE_TAIL": 16, "TILE_H": 4, "TILE_HALF": 32,
                "ROW_STRIDE": 320, "HEAD_STRIDE": 80, "OUT_ROW_STRIDE": 320, "TABLE_ROW_STRIDE": 64,
                "EPSILON": 1e-6, "WEIGHT_BIAS": 0.0, "INTERLEAVED": interleaved,
                "PACKED_BF16_INTERLEAVED": False, "WORK_DTYPE": tl.float32,
                "NORM_DTYPE": tl.bfloat16, "ROPE_IN_DTYPE": tl.bfloat16,
                "ROPE_OUT_DTYPE": tl.bfloat16, "OUT_DTYPE": tl.bfloat16,
            },
        )
        triton.compile(nr_ast, target=target)

    # 3. ragged_gdn_convolution_kernel lowers cleanly for 6-tap (HISTORY=5) as well as HISTORY=3.
    for history in (3, 5):
        rgc_ast = ASTSource(
            fn=ragged_gdn_convolution_kernel,
            signature={
                "state_ptr": "*bf16", "state_out_ptr": "*bf16", "slots_ptr": "*i32",
                "offsets_ptr": "*i32", "qkv_ptr": "*bf16", "conv_weight_ptr": "*bf16", "output_ptr": "*bf16",
            },
            constexprs={
                "CHANNELS": 64, "HISTORY": history, "LANES": 8, "TILE": 64, "TILES": 1,
                "DTYPE": tl.bfloat16, "ROUND_PRODUCTS": False,
                "ROUND_BEFORE_ACTIVATION": False, "CURRENT_FIRST": False,
            },
        )
        triton.compile(rgc_ast, target=target)


