# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flagmega import ir as fm
from flagmega.errors import EvaluationError
from flagmega.compiler.core.evaluator import DictWeightResolver, TorchEvaluator


def _dynamic_add_module():

    class DynamicAdd(fm.Module):

        def __init__(self):
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self):
            batch = fm.dim("batch", minimum=1, maximum=8)
            value_type = fm.tensor_type("float32", [batch, 4])
            lhs = self.input("lhs", value_type, id="lhs")
            rhs = self.input("rhs", value_type, id="rhs")
            output = fm.F.math.add(lhs, rhs, name="output")
            self.function("main", [lhs, rhs], [output])

    return DynamicAdd().build()


def test_repeated_dynamic_dimension_is_bound_once_for_the_run():
    module = _dynamic_add_module()
    evaluator = TorchEvaluator(DictWeightResolver({}))
    result = evaluator.run_result(
        module,
        {"lhs": torch.ones(2, 4), "rhs": torch.ones(2, 4)},
    )
    assert tuple(result.outputs[0].shape) == (2, 4)
    with pytest.raises(TypeError):
        result.trace["output"] = torch.zeros(2, 4)


def test_repeated_dynamic_dimension_rejects_inconsistent_inputs():
    module = _dynamic_add_module()
    with pytest.raises(EvaluationError, match="expects 2, got 3"):
        TorchEvaluator(DictWeightResolver({})).run(
            module,
            {"lhs": torch.ones(2, 4), "rhs": torch.ones(3, 4)},
        )


def test_dynamic_dimension_enforces_declared_bounds():
    module = _dynamic_add_module()
    with pytest.raises(EvaluationError, match="above 8"):
        TorchEvaluator(DictWeightResolver({})).run(
            module,
            {"lhs": torch.ones(9, 4), "rhs": torch.ones(9, 4)},
        )


def test_cpp_unified_abi_v3_dynamic_dimensions_execute_end_to_end(tmp_path):
    import ctypes
    import shutil
    import subprocess

    from flagmega.compiler.core.codegen.cpp import FTT_INCLUDE_DIR, render_cpp_source_package
    from flagmega.compiler import Compiler
    from flagmega.compiler.core.options import CompileOptions
    from flagmega.runtime.backends.cpp.library import (
        FLAGMEGA_CPP_ABI_VERSION,
        FlagmegaLaunchContext,
        _CppPackageLibrary,
    )

    cxx = shutil.which("c++")
    if cxx is None:
        pytest.skip("requires a host C++ compiler")

    compiled = Compiler(
        CompileOptions(target="cpu-aarch64", codegen_backend="cpp", execution_policy="emulated-grid/v1")
    ).compile(_dynamic_add_module())
    pkg_dir = tmp_path / "pkg"
    descriptor = render_cpp_source_package(compiled.module, pkg_dir)
    source = pkg_dir / descriptor["source"]
    source_text = source.read_text(encoding="utf-8")
    assert descriptor["launch_abi_version"] == FLAGMEGA_CPP_ABI_VERSION
    assert "ftt::dim_t dim_batch" in source_text
    assert "int32_t dim_batch" not in source_text
    assert "flagmega_launch_dynamic" not in source_text
    assert "flagmega_dim_count()" in source_text

    shared_lib = tmp_path / "libdynamic_add.so"
    subprocess.run(
        [
            cxx, "-std=c++20", "-O2", "-fopenmp", "-DFTT_ARCH_CPU", "-shared", "-fPIC",
            "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(shared_lib),
        ],
        check=True,
    )

    pools = descriptor["runtime_binding"]["pools"]
    expected_args = len(descriptor["runtime_binding"]["signature"])
    library = _CppPackageLibrary(
        shared_lib,
        expected_arguments=expected_args,
        abi_version=FLAGMEGA_CPP_ABI_VERSION,
        runtime_dim_count=1,
    )
    assert library.abi_version == 3
    assert library.dim_count == 1
    assert library.argument_count == expected_args
    pool_tensors = [torch.zeros(max(1, int(pool["nbytes"])), dtype=torch.uint8) for pool in pools]
    pool_ptrs = tuple(tensor.data_ptr() for tensor in pool_tensors)

    for batch in (1, 2, 5, 8):
        lhs = torch.arange(batch * 4, dtype=torch.float32).reshape(batch, 4)
        rhs = torch.full((batch, 4), 10.0, dtype=torch.float32)
        out = torch.full((batch, 4), float("nan"), dtype=torch.float32)
        library.launch(
            (lhs.data_ptr(), rhs.data_ptr(), out.data_ptr(), *pool_ptrs),
            0,
            runtime_dims=(batch,),
        )
        assert torch.equal(out, lhs + rhs)

    # Direct C ABI contract checks: dim_count mismatch (-1), null dims (-1),
    # bad LaunchContext (-1), and out-of-bounds dim (-2).
    raw = ctypes.CDLL(str(shared_lib))
    launch = raw.flagmega_launch
    launch.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_uint32,
        ctypes.POINTER(FlagmegaLaunchContext),
    ]
    launch.restype = ctypes.c_int
    buf = torch.zeros((8, 4), dtype=torch.float32)
    ptrs = (ctypes.c_void_p * expected_args)(buf.data_ptr(), buf.data_ptr(), buf.data_ptr(), *pool_ptrs)
    valid_dim = (ctypes.c_int64 * 1)(4)
    assert launch(ptrs, valid_dim, 0, None) == -1
    assert launch(ptrs, None, 1, None) == -1
    bad_ctx = FlagmegaLaunchContext(0, 0, None, None, None)
    assert launch(ptrs, valid_dim, 1, ctypes.byref(bad_ctx)) == -1
    bad_flags = FlagmegaLaunchContext(ctypes.sizeof(FlagmegaLaunchContext), 1, None, None, None)
    assert launch(ptrs, valid_dim, 1, ctypes.byref(bad_flags)) == -1
    for invalid in (0, 9):
        bad_dim = (ctypes.c_int64 * 1)(invalid)
        assert launch(ptrs, bad_dim, 1, None) == -2


def test_runtime_host_resolves_cpp_multi_bucket_for_cpu_and_new_targets():
    from flagmega.hosting.runtime_host import RuntimeHost
    from flagmega.runtime.backends.cpp.runtime import CppCallGraphRuntime

    host = RuntimeHost.create_default()
    for target in ("cpu-aarch64", "nvidia-sm120", "amd-gfx1151", "custom-npu-v1"):
        assert host.packages.resolve("multi_bucket.tir_call_graph_cpp/v1", target).factory is CppCallGraphRuntime
