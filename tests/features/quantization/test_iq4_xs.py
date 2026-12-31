# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
import importlib.util
import json
from math import prod
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

from flagmega.compiler.core.passes.distributed.pass_driver import AutoDistributedPass
from flagmega.contracts.target import ModuleProfile
from flagmega.compiler.core.codegen.triton.implementation import TritonImplementation
from flagmega.compiler.core.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
from flagmega.errors import CodegenError
from flagmega import ir
from flagmega.ir import LaunchGeometry, tensor_type
from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_for_call
from flagmega.abi.programs.kernel_materialization import _native_formal_alignment
from flagmega.compiler.targets.nvidia.sm120.target import NvidiaSm120Target


def _binding(name, dtype, shape, *, alignment=4, storage="workspace"):
    abi = dict(
        scalar_dtype=dtype, scalar_itemsize={"uint8": 1, "float32": 4}[dtype],
        scalar_lane_count=1, logical_shape=shape, local_capacity_shape=shape,
        active_shape_expressions=shape, coordinate_space="local", storage=storage,
        scalar_storage_strides=tuple(prod(shape[i+1:]) for i in range(len(shape))),
        alignment_bytes=alignment, pool_byte_offset=0, physical_buffer=name,
    )
    return dict(formal=name, buffers=[dict(abi=abi, actual=name, runtime_argument=name)])


def _cli(*args, expect_exit=0):
    argv = [sys.executable, "-m", "flagmega", *map(str, args), "--json"]
    result = subprocess.run(argv, capture_output=True, text=True)
    print(shlex.join(argv), result.stdout, result.stderr, sep="\n")
    assert result.returncode == expect_exit, result.stdout + result.stderr
    return json.loads(result.stdout)


@pytest.fixture
def sm120():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires an SM120 GPU")
    pytest.importorskip("triton.experimental.tle.language.gpu")
    return torch


def _greedy_jit(tmp_path, rows):
    path = tmp_path / "greedy_kernel.py"
    fields = dict(
        family="greedy_sample", variant="sm120_two_pass", signature="X, Y, V, I",
        logits="X", result="Y", partial_max="V", partial_index="I", vocab_size=248320,
        tile=1024, partials=243, finalize_tile=256, batch=rows,
    )
    source = TritonTemplateRegistry().render_kernel(
        KernelTemplateSpec("greedy_sample", "sm120_two_pass", "nvidia", "sm120"),
        {"render_calls": [dict(fields, native_phase=phase, symbol=phase)
                          for phase in ("partials", "finalize")]},
    ).source
    path.write_text("import triton\nimport triton.language as tl\n" + source)
    spec = importlib.util.spec_from_file_location("greedy_kernel", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.gpu
@pytest.mark.parametrize("rows", range(1, 7))
def test_greedy_two_pass_matches_argmax(tmp_path, monkeypatch, sm120, rows):
    example = Path(__file__).resolve().parents[3] / "examples/03-qwen3.8-27b/nvidia-rtx5060ti-iq4"
    monkeypatch.syspath_prepend(str(example / "benchmark/kernels"))
    from bench_iq4_xs_q8_1_lm_head_mtp_m6 import validate_sampler

    torch = sm120
    kernel = _greedy_jit(tmp_path, rows)
    validate_sampler(kernel, rows)
    logits = torch.empty((rows, 248320), device="cuda")
    args = (logits, torch.empty(rows, dtype=torch.int32, device="cuda"),
            torch.empty((rows, 243), device="cuda"),
            torch.empty((rows, 243), dtype=torch.int32, device="cuda"))
    for offset in range(6):
        logits.fill_(-float("inf"))
        for row in range(rows):
            case = (row + offset) % 6
            # Both candidates straddle partials; the second is in the tail.
            i, j = 1022 + row * 1024, 248319 - row
            if case == 0:
                logits[row, i] = logits[row, j] = 3
            elif case == 1:
                logits[row, i] = logits[row, j] = float("inf")
            elif case == 2:
                logits[row, i] = logits[row, j] = float("nan")
            elif case == 3:
                logits[row, i], logits[row, j] = float("inf"), float("nan")
            elif case == 4:
                logits[row, i], logits[row, j] = -2, -1
        partials = kernel.partials[(243, rows, 1)](*args, num_warps=4)
        finalize = kernel.finalize[(rows, 1, 1)](*args, num_warps=4)
        torch.testing.assert_close(args[1], logits.argmax(dim=1).int(), rtol=0, atol=0)
    for phase in (partials, finalize):
        assert phase.n_spills == 0
        assert phase.metadata.ptxas_spill_store_bytes == phase.metadata.ptxas_spill_load_bytes == 0
        assert "ttg.convert_layout" not in phase.asm["ttgir"]
