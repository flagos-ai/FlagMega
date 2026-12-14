# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for MetaX C550 block-local region grouping via real C550 Compiler."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from flagmega import ir as fm
from flagmega.codegen.triton.tir_package import describe_tir_package
from flagmega.compiler import Compiler
from flagmega.ir.ops.core import construction_scope
from flagmega.options import CompileOptions
from flagmega.passes.tir.metax_local_regions import group_block_local_regions


def _build_two_add_imported(width: int = 1024, *, floating_point_contract: str = "strict"):
    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    t_in = fm.tensor_type("bfloat16", (1, width))
    x = builder.var("x", t_in, id="x")
    y = builder.var("y", t_in, id="y")
    with construction_scope(builder):
        a = fm.F.math.add(x, y, name="add0")
        c = fm.F.math.add(a, y, name="add1")
    builder.function("main", (x, y), (c,))
    return replace(
        builder.build(entry="main"),
        metadata={"floating_point_contract": floating_point_contract},
    )


def _compile_c550(imported, *, enabled: bool, stop_after: str | None = None):
    final = Compiler(CompileOptions(target="metax-c550")).compile(imported, stop_after=stop_after).module
    return group_block_local_regions(final, enabled=True) if enabled and final.stage == "bufferized_tir" else final



def test_real_c550_compiler_off_vs_on_merges_multi_owner_block_local():
    # Width 1024 on default C550 4x8 (32-owner) mesh produces a real multi-owner
    # block-local RAW edge between add0 and add1 with zero metadata spoofing.
    imported = _build_two_add_imported(width=1024)
    off_mod = _compile_c550(imported, enabled=False)
    on_mod = _compile_c550(imported, enabled=True)

    off_part = off_mod.metadata["kernel_program_partition"]
    on_part = on_mod.metadata["kernel_program_partition"]
    assert len(off_part) == 2
    assert len(on_part) == 1
    assert on_part[0]["calls"] == (
        off_part[0]["calls"][0],
        off_part[1]["calls"][0],
    )

    # Canonical store / BufferPlan stays intact across the merge.
    assert on_mod.metadata["buffer_plan"] == off_mod.metadata["buffer_plan"]

    # Real C550 ordinary descriptor reflects the single merged 32-CTA program.
    desc = describe_tir_package(on_mod, specialize_readonly_layout=True)
    assert desc["platform"] == "metax"
    assert desc["target_architecture"] == "c550"
    assert len(desc["kernels"]) == 1
    assert tuple(desc["kernels"][0]["grid"]) == (32, 1, 1)
    assert desc["kernels"][0]["requires_grid_wide_sync"] is False


def test_real_c550_early_stop_and_resume(tmp_path):
    imported = _build_two_add_imported(width=1024)
    mid = _compile_c550(imported, enabled=True, stop_after="select-microkernels")
    assert mid.stage == "selected_microkernels"

    ckpt = fm.emit_module(mid, tmp_path / "mid.py")
    resumed = Compiler(CompileOptions(target="metax-c550")).compile_checkpoint(ckpt).module
    resumed = group_block_local_regions(resumed, enabled=True)
    assert resumed.stage == "bufferized_tir"
    assert len(resumed.metadata["kernel_program_partition"]) == 1


def test_real_c550_cross_cta_edge_retains_boundary():
    # On default C550 4x8 (32-owner) mesh, width=128 causes cross-CTA grid scope.
    imported = _build_two_add_imported(width=128)
    off_mod = _compile_c550(imported, enabled=False)
    on_mod = _compile_c550(imported, enabled=True)

    assert len(off_mod.metadata["kernel_program_partition"]) == 2
    assert len(on_mod.metadata["kernel_program_partition"]) == 2
    _, trace = group_block_local_regions(off_mod, enabled=True, return_trace=True)
    assert trace[0]["reason"] == "cross block or unknown physical effect"


def test_forged_sync_scope_on_real_c550_module_rejected():
    off_mod = _compile_c550(_build_two_add_imported(width=1024), enabled=False)
    sync = off_mod.metadata["memory_synchronization"]
    forged_sync = {
        **sync,
        "events": [{**ev, "scope": "grid"} for ev in sync["events"]],
    }
    mutated = replace(
        off_mod,
        metadata={**off_mod.metadata, "memory_synchronization": forged_sync},
    )
    with pytest.raises(ValueError, match="Stale or forged memory_synchronization"):
        group_block_local_regions(mutated, enabled=True)


def test_missing_package_plan_on_real_c550_module_rejected():
    off_mod = _compile_c550(_build_two_add_imported(width=1024), enabled=False)
    meta = dict(off_mod.metadata)
    meta.pop("codegen_package_plan")
    mutated = replace(off_mod, metadata=meta)
    with pytest.raises(ValueError, match="Missing required codegen_package_plan"):
        group_block_local_regions(mutated, enabled=True)


def test_non_c550_target_rejected():
    off_mod = _compile_c550(_build_two_add_imported(width=1024), enabled=False)
    mutated = replace(
        off_mod,
        metadata={
            **off_mod.metadata,
            "codegen_template_target": {"platform": "nvidia", "architecture": "sm90"},
        },
    )
    with pytest.raises(ValueError, match="requires metax c550 target package"):
        group_block_local_regions(mutated, enabled=True)


def test_non_strict_fp_contract_rejected():
    off_mod = _compile_c550(_build_two_add_imported(width=1024), enabled=False)
    mutated = replace(
        off_mod,
        metadata={**off_mod.metadata, "floating_point_contract": "relaxed"},
    )
    with pytest.raises(ValueError, match="strict floating_point_contract"):
        group_block_local_regions(mutated, enabled=True)


def test_partition_plan_drift_rejected():
    off_mod = _compile_c550(_build_two_add_imported(width=1024), enabled=False)
    part = list(off_mod.metadata["kernel_program_partition"])
    part[1] = {**part[1], "sparse_owner_projection": {"mode": "test"}}
    mutated = replace(
        off_mod,
        metadata={**off_mod.metadata, "kernel_program_partition": tuple(part)},
    )
    with pytest.raises(Exception, match="Structured program plan differs from its typed partition"):
        group_block_local_regions(mutated, enabled=True, return_trace=True)


@pytest.mark.parametrize('mutation', [None, 'owner-order', 'scalar-cast', 'offset', 'overlapping-writer', 'partial'])
def test_transparent_view_certificate(mutation):
    from flagmega.ir.memory_effect import MemoryAccessMode as Mode
    from flagmega.ir.model import DistributedType
    from flagmega.ir.types import DType, VectorType
    from flagmega.passes.tir.metax_local_regions import _transparent_read_view

    mesh = fm.Placement((2, 2), 'yx', 'bb')
    vector = VectorType(DType.BFLOAT16, (8,))
    left_ty = DistributedType(fm.tensor_type(vector, (1, 4)),
                              (fm.SBP.broadcast(), fm.SBP.split_contiguous((0, 1), 1)), mesh)
    right_ty = DistributedType(fm.tensor_type('bfloat16', (1, 32)),
                               (fm.SBP.broadcast(), fm.SBP.split_contiguous((0, 1), 8)), mesh)
    if mutation == 'owner-order':
        right_ty = replace(right_ty, axis_policies=(fm.SBP.broadcast(), fm.SBP.split_contiguous((1, 0), 8)))
    if mutation == 'partial':
        right_ty = replace(right_ty, partial=fm.SBP.partial((0,)))
    src = SimpleNamespace(id='src', alias=None, storage='workspace', function='main', mem_span=(0, 16),
                          distributed_type=left_ty, dtype=vector, shape=(1, 4), strides=(1, 1), distributed_backing_type=None, offset_bindings=())
    view = SimpleNamespace(id='view', alias=SimpleNamespace(kind='view', source='src'), role='vector_reinterpret',
                           storage='workspace', function='main', mem_span=(0, 16), distributed_type=right_ty,
                           dtype=DType.FLOAT16 if mutation == 'scalar-cast' else DType.BFLOAT16,
                           shape=(1, 32), strides=(8, 1), distributed_backing_type=None, offset_bindings=())
    def access(buffer, mode, offset):
        return SimpleNamespace(buffer=buffer, physical_id='pool', offset=offset, nbytes=64, owner_stride_bytes=16,
                               distributed_storage_kind=SimpleNamespace(value='compact_per_owner'),
                               effect=SimpleNamespace(physical_mode=mode))

    a = access('src', Mode.WRITE, 0)
    b = access('view', Mode.WRITE if mutation == 'overlapping-writer' else Mode.READ, int(mutation == 'offset'))
    witness = _transparent_read_view(SimpleNamespace(buffer_map={'src': src, 'view': view}), a, b)
    if mutation is None:
        assert witness == {'lanes': 8, 'owners': 4, 'owner_scalar_intervals': [(0, 8), (8, 16), (16, 24), (24, 32)]}
    else:
        assert witness is None
