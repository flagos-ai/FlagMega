# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import ast
import runpy
from collections import Counter
from pathlib import Path
from math import prod

import pytest

from flagmega.compiler.core.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
from flagmega.errors import CodegenError
from flagmega.ir import tensor_type
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe


FAMILY = 'iq4_q8_glu'
D16 = ('cp_async', 16, 2, 128, 36, 15, 1)


def _binding(name, dtype, shape):
    abi = dict(scalar_dtype=dtype, scalar_itemsize=1 if dtype == 'uint8' else 2,
               scalar_lane_count=1, logical_shape=shape, local_capacity_shape=shape,
               active_shape_expressions=shape, coordinate_space='local', storage='workspace',
               scalar_storage_strides=tuple(prod(shape[i + 1:]) for i in range(len(shape))),
               alignment_bytes=16, pool_byte_offset=0, physical_buffer=name)
    return dict(formal=name, buffers=[dict(abi=abi, actual=name, runtime_argument=name)])


def _called(node, target):
    return [call for call in ast.walk(node) if isinstance(call, ast.Call)
            and ast.unparse(call.func) == target]


def test_k1_probe_iterations_flag(tmp_path):
    script = (Path(__file__).resolve().parents[2] / 'examples' / '03-qwen3.8-27b'
              / 'nvidia-rtx5060ti-iq4' / '.local' / 'opt-run-mtp2' / 'bench' / 'k1_warp_axis.py')
    if not script.is_file():
        pytest.skip('local K1 benchmark is absent')
    parse_args = runpy.run_path(str(script))['parse_args']
    base = ['--job-dir', str(tmp_path), '--only', 'C8P4', '--probe']
    assert parse_args(base).probe_iterations == 1
    assert parse_args([*base, '--probe-iterations', '2']).probe_iterations == 2
    with pytest.raises(SystemExit):
        parse_args([*base, '--probe-iterations', '0'])
    with pytest.raises(SystemExit):
        parse_args([*base[:-1], '--probe-iterations', '2'])
