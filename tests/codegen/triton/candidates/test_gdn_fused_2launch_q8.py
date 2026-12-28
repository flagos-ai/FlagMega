# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import pytest

from flagmega import ir as fm
from flagmega.contracts.target import ModuleProfile
from flagmega.ir.types.distributed_inference import broadcast_type
from flagmega.ir.ops.core import get_definition
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
from flagmega.compiler.targets import NvidiaSm120Target


EXAMPLE = Path(__file__).resolve().parents[4] / "examples/03-qwen3.8-27b/nvidia-rtx5060ti-iq4"


PLACEMENT = fm.Placement((1,), "x", "b")
FUSED = "tir.gdn_fused_q8.sm120_2launch_q8"


@pytest.mark.gpu
@pytest.mark.parametrize("count", range(1, 6))
def test_gdn_prefix_commit_history_stride_multilayer(count):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Requires SM120 CUDA")

    import triton.language as tl

    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.gdn_q8 import _gdn_commit_prefix_prep_kernel

    layers, rows = 4, 6
    channels, hidden = 10240, 5120
    generator = torch.Generator(device="cuda").manual_seed(42)
    history = torch.randn((layers, 1280, 3, 8), generator=generator, device="cuda").bfloat16()
    qkv = torch.randn((layers, rows, channels), generator=generator, device="cuda").bfloat16()
    projection = torch.zeros((layers, rows, hidden), device="cuda", dtype=torch.bfloat16)
    traces = torch.tensor([(q.data_ptr(), x.data_ptr()) for q, x in zip(qkv, projection, strict=True)],
                          device="cuda", dtype=torch.int64)
    # Zero-packed IQ4_XS gates and separate byte offsets for each weight section.
    weight_sizes = (channels * 4 * 4, 48 * 2720, 48 * 2720, 48 * 4, 48 * 4)
    offsets = torch.tensor([0, *weight_sizes[:-1]], device="cuda", dtype=torch.int64).cumsum(0)
    rdata = torch.zeros(sum(weight_sizes), device="cuda", dtype=torch.uint8)
    history_out = torch.full_like(history, float("nan"))
    normalized = torch.full((layers, rows, channels), float("nan"), device="cuda", dtype=torch.float32)
    beta = torch.empty((layers, rows, 48), device="cuda", dtype=torch.float32)
    gate = torch.empty_like(beta)
    _gdn_commit_prefix_prep_kernel[(128, layers)](
        history, history_out, traces, rdata, offsets.repeat(layers, 1), normalized, beta, gate,
        rows, count, tl.float32, tl.float32, tl.float32, True, True, True, False, 1e-12, True,
        num_warps=4, maxnreg=64, enable_fp_fusion=False,
    )

    tap_inputs = qkv[:, :count].reshape(layers, count, 1280, 8).transpose(1, 2)
    expected = torch.cat((history, tap_inputs), dim=2)[:, :, -3:]
    assert torch.equal(history_out.view(torch.uint8), expected.view(torch.uint8))
    assert normalized[:, :count, :2048].isnan().all().item()
    assert normalized[:, :count, 2048:].isfinite().all().item()
    assert normalized[:, count:].isnan().all().item()


@pytest.mark.gpu
@pytest.mark.parametrize("rows", range(1, 7))
@pytest.mark.parametrize("projection_dtype", ("bfloat16", "float32"))
def test_gdn_prep_vectorized_rows_match_original_reductions(monkeypatch, rows, projection_dtype):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Requires SM120 CUDA")

    monkeypatch.syspath_prepend(str(EXAMPLE / "benchmark/kernels"))
    import bench_gdn_fused_2launch_q8 as bench
    from bench_gdn_layer_core_m6 import Layer
    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.gdn_q8 import _gdn_prep_fused_kernel, _gdn_prep_fused_q8_kernel

    layer = Layer(bench.SotaInputs(), rows, quantized_output=True)
    projection = layer.x.to(getattr(torch, projection_dtype))
    if projection_dtype == "float32":
        projection += torch.arange(5120, device="cuda").remainder(11) * (2. ** -19)
    history = layer.initial_history.clone()
    history_out = torch.empty_like(history)
    conv = torch.empty((rows, 10240), device="cuda", dtype=torch.float32)
    beta = torch.empty((rows, 48), device="cuda", dtype=torch.float32)
    gate = torch.empty_like(beta)
    done = torch.full((48,), bench.DIRTY, device="cuda", dtype=torch.int32)
    args = (history, layer.qkv, layer.weight, conv, projection, layer.wa, layer.wb,
            layer.dt, layer.decay, beta, gate)
    options = (*bench.CONV_OPTIONS, True, *bench.GATE_OPTIONS)
    _gdn_prep_fused_kernel[(128,)](
        *args, *options, ROWS=rows, num_warps=4, maxnreg=96, enable_fp_fusion=False)
    expected = tuple(t.clone() for t in (history, conv, beta, gate))
    history.copy_(layer.initial_history)
    compiled = _gdn_prep_fused_q8_kernel[(68,)](
        *args, done, *options, ROWS=rows, history_out=history_out,
        PREP_NUM_WARPS=4, CONV_HEADS_PER_CTA=4,
        num_warps=4, maxnreg=96, enable_fp_fusion=False)
    assert torch.equal(history, layer.initial_history)
    assert all(torch.equal(actual.contiguous().view(torch.uint8), reference.contiguous().view(torch.uint8))
               for actual, reference in zip((history_out, conv, beta, gate), expected, strict=True))
    assert done.count_nonzero().item() == 0
    audit = bench.audit(compiled)
    assert audit["spills"] == audit["local_instructions"] == audit["ttg_convert_layout"] == 0
    assert compiled.asm["ptx"].count("bar.sync") == 1
