# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import fields, replace

import pytest

from flagmega import cli
from flagmega.compiler import Compiler
from flagmega.errors import IRVerificationError, StageError
from flagmega.options import CompileOptions
from flagmega.targets import get_target
from flagmega.targets.metax import MetaxC550Options
from flagmega.targets.metax.options import FAST_FLAGS, REGIONS_FLAG
from tests.passes.tir.test_metax_local_regions import _build_two_add_imported


@pytest.mark.parametrize('command', ['compile', 'resume', 'replay', 'stage'])
def test_recipe_is_explicit_local_and_does_not_mutate_registry(command):
    args = [command, '--target', 'metax-c550', '--input', 'ir.py', '--output', 'out']
    if command == 'stage':
        args.insert(1, 'bufferize')
    parser = cli._parser()
    opts = cli._options(parser.parse_args(args))
    assert opts.target_options is None
    assert not any(f.name.startswith('metax_') for f in fields(opts))
    stock = get_target('metax-c550')
    before = stock.triton_implementation_model
    opts = cli._options(parser.parse_args([*args, '--preset', 'ordinary-fast']))
    assert opts.target_options == MetaxC550Options(mode='graph')
    prebound = cli._options(parser.parse_args([*args, '--preset', 'ordinary-fast', '--launch-mode', 'prebound']))
    assert prebound.target_options.requires_regions
    assert not opts.target_options.requires_regions
    model = Compiler(prebound).target.triton_implementation_model
    assert model.preferences['dense_matmul'][0] == 'tir.dense_matmul.packed_k_major_gemv_tn64_bk64'
    assert model.preferences['dense_matmul_glu'][0] == 'tir.dense_matmul_glu.packed_k_major_gemv_tn64_bk128'
    assert stock.recipe is None and stock.triton_implementation_model is before


@pytest.mark.parametrize('target', ['nvidia-sm90', 'amd-gfx1100'])
def test_other_targets_reject_c550_recipe(target):
    with pytest.raises(ValueError, match='does not accept target_options'):
        CompileOptions(target=target, target_options=MetaxC550Options())
    args = ['compile', '--target', target, '--input', 'ir.py', '--output', 'out', '--preset', 'ordinary-fast']
    with pytest.raises(ValueError, match='does not accept --preset'):
        cli._options(cli._parser().parse_args(args))


@pytest.mark.parametrize('flags,message', [
    (['--launch-mode', 'prebound'], 'requires --preset'),
    (['--preset', 'fast'], 'preset must be'),
    (['--preset', 'ordinary-fast', '--launch-mode', 'eager'], 'mode must be'),
])
def test_recipe_rejects_invalid_cli_pairs(flags, message):
    args = ['compile', '--target', 'metax-c550', '--input', 'ir.py', '--output', 'out']
    with pytest.raises(ValueError, match=message):
        cli._options(cli._parser().parse_args([*args, *flags]))


def test_old_research_options_are_not_public_and_unknown_types_reject():
    with pytest.raises(SystemExit):
        cli._parser().parse_args(['compile', '--input', 'ir.py', '--output', 'out', '--metax-glu-tile-n', '64'])
    with pytest.raises(TypeError, match='MetaxC550Options'):
        CompileOptions(target='metax-c550', target_options={'mode': 'graph'})
    with pytest.raises(TypeError):
        CompileOptions(target='metax-c550', metax_sparse_owner_grid=True)
    with pytest.raises(ValueError, match='mode must be'):
        MetaxC550Options(mode=True)


def test_recipe_fails_closed_at_early_and_final_stages(tmp_path):
    graph = Compiler(CompileOptions(target='metax-c550', target_options=MetaxC550Options()))
    prebound = Compiler(CompileOptions(target='metax-c550', target_options=MetaxC550Options(mode='prebound')))
    imported = _build_two_add_imported(width=128)
    with pytest.raises(StageError, match='requires strict'):
        graph.compile(_build_two_add_imported(width=128, floating_point_contract='relaxed'))
    before = graph.compile(imported, stop_after='plan-memory-synchronization').module
    assert before.stage == 'synchronized_tir'
    assert not set(FAST_FLAGS) & before.metadata.keys()
    for compiler in (graph, prebound):
        with pytest.raises(IRVerificationError, match='no proved block-local grouping'):
            compiler.compile(before)

    # A final checkpoint is a no-op to the stage runner, not to validation.
    finalized = graph.target.finalize_bufferized_module(
        # Produce the same typed K64/N64 TIR without finalizing the fast recipe.
        replace(before, stage='bufferized_tir', dialect='bufferized_tir'))
    with pytest.raises(StageError, match='requested preset or launch mode'):
        prebound.compile(finalized, stop_after='bufferized_tir')
    with pytest.raises(IRVerificationError, match='no proved block-local grouping'):
        graph.compile(finalized, stop_after='bufferized_tir')
    with pytest.raises(StageError, match='cannot resume'):
        Compiler().compile(finalized)
    marked = replace(finalized, metadata={**finalized.metadata, REGIONS_FLAG: False})
    with pytest.raises(StageError, match='requested preset or launch mode'):
        graph.compile(marked)
