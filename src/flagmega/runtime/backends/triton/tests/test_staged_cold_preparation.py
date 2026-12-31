# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for staged cold-bank Triton preparation cubin deduplication."""

from __future__ import annotations

from types import SimpleNamespace

from flagmega.runtime.backends.triton import triton_preparation


class _FakePrepared:
    def __init__(self, variant, args, dyn_indices):
        self.variant = variant
        self.args = list(args)
        self.dyn_indices = tuple(dyn_indices)
        self.rebound_calls = []

    def with_static_arguments(self, replacements):
        new_args = list(self.args)
        for idx, val in replacements.items():
            new_args[idx] = val
        clone = _FakePrepared(self.variant, new_args, self.dyn_indices)
        self.rebound_calls.append(replacements)
        return clone


def test_prepare_staged_variants_compiles_cold_kernel_once_across_banks(monkeypatch):
    compiled = []

    def fake_prepare(variant, args, dyn_indices, **_kwargs):
        prepared = _FakePrepared(variant, args, dyn_indices)
        compiled.append(variant)
        return prepared

    monkeypatch.setattr(triton_preparation, "prepare_jit_kernel", fake_prepare)
    resident = object()
    cold = object()
    stager = SimpleNamespace(
        experts=256,
        slot_bytes=1024,
        stage_map=("map0", "map1", "map2", "map3"),
        staging=("buf0", "buf1", "buf2", "buf3"),
        phase_grid=lambda phase, grid, experts: grid,
    )
    host = SimpleNamespace(
        ir_module=SimpleNamespace(is_serve_artifact=True),
        _device="cpu",
        codegen={"dynamic_argument_indices": (0,)},
    )
    spec = {"dynamic_argument_indices": (0,)}
    prepared = triton_preparation._prepare_staged_variants(
        host, stager, (4, (resident, cold)), spec, ("x", "w"), None,
        (8, 256, 1), None, {}, None,
    )
    assert len(prepared) == 5
    assert compiled == [resident, cold]
    cold_base = prepared[1].prepared
    assert len(cold_base.rebound_calls) == 3
    assert [p.prepared.args[2] for p in prepared[1:]] == ["map0", "map1", "map2", "map3"]
