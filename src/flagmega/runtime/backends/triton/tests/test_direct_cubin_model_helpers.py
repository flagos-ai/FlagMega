# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Triton-free direct CUDA Driver cubin loading and launching."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace


from flagmega.runtime.backends.triton.precompiled import (
    PrecompiledCubinBundle,
)
from flagmega.runtime.hal.nvidia.direct_cubin import (
    DirectCudaDriver,
)

from flagmega.runtime.backends.triton.tests.test_direct_cubin import _BlockTritonImports, _FakeCudaLib, _FakeTensor, _write_direct_bundle
from flagmega.runtime.backends.triton.tests.test_direct_cubin import nvidia_driver_environment as nvidia_driver_environment


def test_direct_cubin_preserves_stage_grid_and_packed_activation(tmp_path):
    from flagmega.runtime.backends.triton.precompiled import PrecompiledCubinRecorder

    root_hash = "a" * 64
    bucket_hash = "b" * 64
    (tmp_path / "artifact.json").write_text(
        json.dumps({"semantic_hash": root_hash}), encoding="utf-8",
    )

    stage1 = SimpleNamespace(__name__="prog_grouped_4_stage_1", arg_names=("a", "b"))
    stage1.flagmega_stage_grid = (8, 768)
    stage2 = SimpleNamespace(__name__="prog_grouped_4_stage_2", arg_names=("a", "b"))
    stage2.flagmega_packed_activation = True
    entry = SimpleNamespace(__name__="prog_grouped_4", arg_names=("a", "b"))
    entry.flagmega_cold_stage = (4, "mlp_layer_layer_id", 256, stage1, stage2)

    recorder = PrecompiledCubinRecorder(tmp_path)
    recorder.record_bucket_metadata(
        {"semantic_hash": bucket_hash, "launch_contract_sha256": "c" * 64},
        (),
        (entry,),
    )
    # Mark direct_launch true in manifest for proxy reconstruction.
    recorder.finalize()
    manifest_path = tmp_path / "assets" / "cubins" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["direct_launch"] = True
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    proxies = PrecompiledCubinBundle.try_build_direct_proxies(
        tmp_path,
        root_hash,
        {
            "semantic_hash": bucket_hash,
            "launch_contract_sha256": "c" * 64,
            "codegen": {"kernels": [{"symbol": "prog_grouped_4"}]},
        },
    )
    assert isinstance(proxies, tuple) and len(proxies) == 1
    phase, layer, experts, p_s1, p_s2 = proxies[0].flagmega_cold_stage
    assert (phase, layer, experts) == (4, "mlp_layer_layer_id", 256)
    assert getattr(p_s1, "flagmega_stage_grid", None) == (8, 768)
    assert getattr(p_s2, "flagmega_packed_activation", False) is True


def test_direct_cubin_helper_launch_and_triton_free_runtime_helpers(tmp_path, monkeypatch):
    from flagmega.runtime.backends.triton.precompiled import (
        HELPER_BUCKET_NAMESPACE,
        bind_cubin_bundle,
        launch_helper_kernel,
    )

    root_hash = "d" * 64
    symbol = "verify_state._commit"
    args = [_FakeTensor(0x10000), _FakeTensor(0x20000), 3]
    launch_opts = {"num_warps": 8}
    _write_direct_bundle(
        tmp_path,
        root_hash=root_hash,
        bucket_hash=HELPER_BUCKET_NAMESPACE,
        symbol=symbol,
        cubin_bytes=b"\x7fELFHELPER",
        metadata={"name": symbol, "num_warps": 8, "num_ctas": 1, "shared": 0, "target": {"warp_size": 32}},
        arguments=args,
        launch_options=launch_opts,
        params=[[0, "*fp32"], [1, "*fp32"], [2, "i32"]],
        pointer_alignments={"0": 16, "1": 16},
    )
    fake_lib = _FakeCudaLib(n_regs=32, local_bytes=0, max_threads=1024)
    driver = DirectCudaDriver(fake_lib)

    import torch

    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: SimpleNamespace(cuda_stream=0xBEEF))

    blocker = _BlockTritonImports()
    sys.meta_path.insert(0, blocker)
    try:
        from flagmega.runtime.memory.host_tables.q8_dequant import q8_0_rows_to_bf16
        from flagmega.runtime.host_staged.verify_state import VerifyTraceArena

        assert callable(q8_0_rows_to_bf16)
        assert VerifyTraceArena is not None

        bundle = PrecompiledCubinBundle.load_if_present(tmp_path, cuda_driver=driver)
        assert bundle is not None
        try:
            with bind_cubin_bundle(bundle):
                launch_helper_kernel(
                    symbol,
                    lambda: (_ for _ in ()).throw(AssertionError("Triton kernel loader must not be called")),
                    (42,),
                    args,
                    launch_opts,
                    device="cuda:0",
                )
            assert len(fake_lib.launches) == 1
            assert fake_lib.launches[0]["grid"] == (42, 1, 1)
            assert fake_lib.launches[0]["stream"] == 0xBEEF
            assert fake_lib.launches[0]["params"] == (0x10000, 0x20000, 3, 0, 0)
        finally:
            bundle.close()
    finally:
        sys.meta_path.remove(blocker)
