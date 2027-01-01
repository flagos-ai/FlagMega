# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reserve device memory for runtime allocations before promoting experts."""

from types import SimpleNamespace

from flagmega.runtime.host_staged.workspace_borrow import HostStagedWorkspaceBorrow


def test_expert_bank_preserves_configured_headroom_during_prefill_workspace_setup(monkeypatch):
    monkeypatch.setenv("FLAGMEGA_EXPERT_BANK_MIN_HEADROOM_MIB", "1536")
    small_runtime = SimpleNamespace(codegen={})
    loader = SimpleNamespace(
        _should_borrow_prefill_workspace=lambda *_: True,
        _descriptors={"small_t": {"workspace_nbytes": 1024, "execution_mode": "cuda_graph"}},
        _allocate_shared_workspace=lambda *_: None,
        _build_prefill_borrow_plans=lambda: {"prefill": {"staging_offset": 64, "total_bytes": 128}},
        _runtimes={"small_t": small_runtime},
        _small_t_bucket_id="small_t",
        _unified_small_t=True,
        _graph_pool=object(),
        has_dflash2_verify=True,
    )

    HostStagedWorkspaceBorrow._prepare_bucket_load(loader, None, "cuda:0", 256)

    assert small_runtime._bank_headroom_bytes == 1536 << 20
