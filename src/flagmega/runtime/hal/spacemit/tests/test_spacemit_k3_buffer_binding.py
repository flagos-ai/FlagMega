# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SpacemiT shared pool binding and host memory advice."""

from __future__ import annotations
import shutil
import pytest
from flagmega import ir
from flagmega.ir.ops.core import construction_scope
from flagmega.runtime import load as load_runtime
from flagmega.runtime.hal.spacemit.tests.test_spacemit_k3_runtime import _compile_k3_artifact
from flagmega.runtime.hal.spacemit.tests.test_spacemit_k3_runtime import _make_storage
from flagmega.runtime.hal.spacemit.tests.test_spacemit_k3_runtime import _patch_host_k3_builder


def test_spacemit_k3_runtime_registers_shared_pool_pointer(tmp_path, monkeypatch):
    """Compiled K3 libraries export flagmega_k3_shared_pool and expose it on _SHARED_POOL_REQUEST."""
    import torch

    from flagmega.runtime.hal.spacemit import cpp_launcher as k3_launcher

    if shutil.which("c++") is None and shutil.which("g++") is None and shutil.which("clang++") is None:
        pytest.skip("requires a C++ compiler")
    _patch_host_k3_builder(monkeypatch)

    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    x = builder.var("x", ir.tensor_type("float32", (4,)))
    w = builder.weight("w", ir.tensor_type("float32", (4,)), key="w", source="memory")
    with construction_scope(builder):
        y = ir.F.math.add(x, w)
    builder.function("main", (x,), (y,))
    module = builder.build(entry="main")
    ckpt = _make_storage({"w": torch.ones(4, dtype=torch.float32)})
    artifact_dir = tmp_path / "k3-shared-pool"
    _compile_k3_artifact(module, artifact_dir, checkpoint=ckpt)

    rt = load_runtime(artifact_dir)
    try:
        rt.load(device="cpu")
        x_in = torch.zeros(4, dtype=torch.float32)
        out = torch.empty(4, dtype=torch.float32)
        rt.prepare(x_in)
        rt.run_into(out, x_in)
        assert k3_launcher._SHARED_POOL_PTR != 0
        assert rt._hal_launcher._launch_context is not None
        assert int(rt._hal_launcher._launch_context.resolve(None, k3_launcher._SHARED_POOL_REQUEST)) == (
            k3_launcher._SHARED_POOL_PTR
        )
    finally:
        rt.close()

def test_spacemit_k3_runtime_advises_huge_pages_for_large_external_buffers(tmp_path, monkeypatch):
    """Preparing a K3 runtime advises huge pages on >=2 MiB external arguments and reuses arg_buffer."""
    import torch

    from flagmega.runtime.hal.spacemit import cpp_launcher as k3_launcher

    if shutil.which("c++") is None and shutil.which("g++") is None and shutil.which("clang++") is None:
        pytest.skip("requires a C++ compiler")
    _patch_host_k3_builder(monkeypatch)

    numel = 512 * 1024  # 2 MiB FP32
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    x = builder.var("x", ir.tensor_type("float32", (numel,)))
    w = builder.weight("w", ir.tensor_type("float32", (numel,)), key="w", source="memory")
    with construction_scope(builder):
        y = ir.F.math.add(x, w)
    builder.function("main", (x,), (y,))
    module = builder.build(entry="main")
    ckpt = _make_storage({"w": torch.ones(numel, dtype=torch.float32)})
    artifact_dir = tmp_path / "k3-hugepage-args"
    _compile_k3_artifact(module, artifact_dir, checkpoint=ckpt)

    advised = []
    monkeypatch.setattr(
        k3_launcher, "_advise_huge_pages", lambda addr, nbytes, **_kw: advised.append((addr, nbytes))
    )

    rt = load_runtime(artifact_dir)
    try:
        rt.load(device="cpu")
        x_in = torch.zeros(numel, dtype=torch.float32)
        out = torch.empty(numel, dtype=torch.float32)
        rt.prepare(x_in)
        assert rt._hal_launcher._arg_buffer is not None
        assert (x_in.data_ptr(), numel * 4) in advised
        rt.run_into(out, x_in)
        assert float(out[0]) == 1.0
    finally:
        rt.close()

def test_spacemit_k3_binding_cache_skips_rebind_on_ping_pong_runtime_args(tmp_path, monkeypatch):
    """Non-dynamic K3 libraries reuse BindingCache across changing external argument pointers."""
    import torch

    if shutil.which("c++") is None and shutil.which("g++") is None and shutil.which("clang++") is None:
        pytest.skip("requires a C++ compiler")
    _patch_host_k3_builder(monkeypatch)

    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    x = builder.var("x", ir.tensor_type("float32", (4,)))
    w = builder.weight("w", ir.tensor_type("float32", (4,)), key="w", source="memory")
    with construction_scope(builder):
        y = ir.F.math.add(x, w)
    builder.function("main", (x,), (y,))
    module = builder.build(entry="main")
    ckpt = _make_storage({"w": torch.full((4,), 2.0, dtype=torch.float32)})
    artifact_dir = tmp_path / "k3-binding-cache"
    _compile_k3_artifact(module, artifact_dir, checkpoint=ckpt)

    rt = load_runtime(artifact_dir)
    try:
        rt.load(device="cpu")
        x1 = torch.ones(4, dtype=torch.float32)
        x2 = torch.full((4,), 3.0, dtype=torch.float32)
        out1 = torch.empty(4, dtype=torch.float32)
        out2 = torch.empty(4, dtype=torch.float32)
        rt.prepare(x1)
        rt.run_into(out1, x1)
        assert float(out1[0]) == 3.0

        from flagmega.runtime.hal.spacemit import cpp_launcher as k3_launcher

        calls = []
        orig_cb = rt._hal_launcher._resolve_cb

        def spy_resolve(user, offset):
            calls.append(int(offset))
            return orig_cb(user, offset)

        wrapped = k3_launcher._RESOLVE_CALLBACK(spy_resolve)
        rt._hal_launcher._resolve_cb = wrapped
        rt._hal_launcher._launch_context.resolve = wrapped

        rt.run_into(out2, x2)
        assert float(out2[0]) == 5.0
        # Only shared_pool_request (and at most 1 cache sentinel) should be queried, never a full rebind.
        non_pool_calls = [off for off in calls if off != k3_launcher._SHARED_POOL_REQUEST]
        assert len(non_pool_calls) <= 1
    finally:
        rt.close()
