# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors; SPDX-License-Identifier: Apache-2.0
import ast
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

from flagmega import ir
from flagmega.compiler.core.codegen.triton.programs.call_render_registry import prepare_kernel_calls
from flagmega.compiler.core.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
from flagmega.errors import CodegenError
from flagmega.compiler.targets.nvidia.sm120.target import NvidiaSm120Machine

K, N = 5120, 17


def _binding(name, dtype, shape, *, alignment=16):
    size = {"uint8": 1, "bfloat16": 2, "float32": 4}[dtype]
    strides = (shape[1], 1) if len(shape) == 2 else (shape[1] * shape[2], shape[2], 1)
    abi = dict(scalar_dtype=dtype, scalar_itemsize=size, scalar_lane_count=1,
               logical_shape=shape, local_capacity_shape=shape, active_shape_expressions=shape,
               coordinate_space="local", storage="workspace", scalar_storage_strides=strides,
               alignment_bytes=alignment, pool_byte_offset=0, physical_buffer=name)
    return dict(formal=name, buffers=[dict(abi=abi, actual=name, runtime_argument=name)])


def _attrs():
    return dict(logical_k=K, padded_k=K, group_count=K // 32,
                source_dtype="bfloat16", source_version_key="x:ready")


def _glu_attrs(n=N, lanes=()):
    return dict(logical_n=n, weight_block_n=1, weight_block_k=256,
                output_data_type="bfloat16", output_lanes=lanes, activation="silu",
                gate_weight_encoding="IQ4_XS", up_weight_encoding="IQ4_XS")


def _benchmark(multirow=False, monkeypatch=None):
    directory = (Path(__file__).resolve().parents[2] / "examples" / "03-qwen3.8-27b"
                 / "nvidia-rtx5060ti-iq4" / "benchmark" / "kernels")
    name = "bench_iq4_xs_q8_1_mlp_glu"
    if multirow:
        monkeypatch.syspath_prepend(str(directory))
        name += "_m6"
    spec = importlib.util.spec_from_file_location(name, directory / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def sm120():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Requires local SM120 GPU.")
    pytest.importorskip("triton.experimental.tle.language.gpu")
    return torch


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_gpu_n_tail_and_native_parity(sm120, dtype):
    torch, bench = sm120, _benchmark()
    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.common import dp4a_single_row, q8_prepare

    torch.manual_seed(7)
    x = torch.randn(K, device="cuda", dtype=getattr(torch, dtype))
    gate, up = (bench.packed_weight(N, K, seed) for seed in (7, 29))
    q0 = torch.empty(K // 32 * 36, device="cuda", dtype=torch.uint8)
    q1 = torch.empty_like(q0)
    out = x.new_empty(N)
    ref = torch.empty(N, device="cuda", dtype=torch.float32)
    config = bench.default_config()
    prepare = bench.launch_prepare(x, q1, config[-1])
    q8_prepare[(K // 128,)](x, q0, K)
    torch.testing.assert_close(q0, q1, rtol=0, atol=0)
    glu = bench.launch_glu(q1, gate, up, out, config)
    dp4a_single_row[(N,)](q0, gate, up, ref, ref, N, K, 1)
    eps = dict(min_cosine=0.99999, max_rel_err=1e-4) if dtype == "float32" else (
        dict(min_cosine=0.999, max_rel_err=0.01))
    assert bench.comparison(out[None], ref[None], **eps)["pass"]
    for kernel in (prepare, glu):
        assert bench.clean_stats(bench.kernel_stats(kernel))


def _cli(*args):
    argv = [sys.executable, "-m", "flagmega", *map(str, args), "--json"]
    result = subprocess.run(argv, capture_output=True, text=True)
    print(shlex.join(argv), result.stdout, result.stderr, sep="\n")
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout)


@pytest.mark.gpu
@pytest.mark.parametrize("rows", range(2, 7))
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_multirow_gpu_n_tail(sm120, monkeypatch, rows, dtype):
    torch, bench = sm120, _benchmark(True, monkeypatch)
    generator = torch.Generator(device="cuda").manual_seed(7)
    x = torch.rand((rows, K), device="cuda", generator=generator, dtype=getattr(torch, dtype)) - 0.5
    gate, up = (bench.packed_weight(N, K, seed) for seed in (7, 29))
    q = torch.empty((rows, K // 32, 36), device="cuda", dtype=torch.uint8)
    reference_q = torch.empty_like(q)
    out = x.new_empty((rows, N))
    reference_out = torch.empty_like(out, dtype=torch.float32)
    config = bench.default_config(rows)
    qp = bench.launch_prepare(x, q)
    glu = bench.launch_glu(q, gate, up, out, config)
    for m in range(rows):
        bench.q8_prepare[(K // 128,)](x[m], reference_q[m], K)
        dst = reference_out[m]
        bench.dp4a_single_row[(N,)](reference_q[m], gate, up, dst, dst, N, K, 1)
    torch.testing.assert_close(q, reference_q, rtol=0, atol=0)
    eps = (dict(min_cosine=0.99999, max_rel_err=1e-5) if dtype == "float32"
           else dict(min_cosine=0.999, max_rel_err=0.01))
    assert bench.comparison(out, reference_out, **eps)["pass"]
    assert bench.resources_pass({"prepare": bench.kernel_stats(qp), "glu": bench.kernel_stats(glu)}, config)
