# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from tests.compiler_host import compiler_for_target

from dataclasses import replace
from math import prod

import pytest
from flagmega import ir as fm
from flagmega.errors import IRVerificationError


def graph(*, extra=None, norm_attrs=None, vector=True, raw_dtype='float32', statistics_axes=(0, 1)):
    p, b = fm.Placement((8, 16), 'yx', 'bb'), fm.SBP.broadcast()
    lane = 4 if vector else 1
    statistics_owners = prod(p.hierarchy[axis] for axis in statistics_axes)
    split = fm.SBP.split_contiguous(statistics_axes, granularity=2048 // (statistics_owners * lane))
    dtype = fm.vector_type(raw_dtype, (4, )) if vector else fm.DType(raw_dtype)
    affine_dtype = fm.vector_type('bfloat16', (4, )) if vector else fm.DType.BFLOAT16
    raw_type = fm.DistributedType(fm.tensor_type(dtype, (1, 2048 // lane)), (b, split), p)
    param_type = fm.DistributedType(fm.tensor_type(affine_dtype, (2048 // lane, )), (split, ), p)
    wt = fm.DistributedType(fm.tensor_type('bfloat16', (128, 768, 2, 64)),
                            (b, fm.SBP.split_contiguous((0, 1), granularity=6), b, b), p)

    class Graph(fm.Module):

        def __init__(self):
            super().__init__(dialect='high_level', stage='distribute', entry='main')

        def forward(self):
            x = self.input('x', raw_type, id='x')
            y = self.input('y', raw_type, id='y')
            scale = self.input('scale', param_type, id='scale')
            gate = self.input('gate', wt, id='gate')
            up = self.input('up', wt, id='up')
            bias = fm.F.builtin.splat_const(param_type, 0.0, name='bias')
            raw = (fm.F.math.vectorized_binary(x, y, binary_op='add', name='raw') if vector else fm.F.math.add(
                x, y, name='raw'))
            stats = fm.F.nn.norm_stats(raw, axis=-1, use_mean=False, name='stats')
            materialized = fm.F.distributed.boxing(stats, replace(stats.type, partial=None), name='materialized')
            attrs = {'axis': -1, 'epsilon': 1e-6, 'use_mean': False, 'output_dtype': 'bfloat16', **(norm_attrs or {})}
            norm = fm.F.nn.norm_apply(raw, materialized, scale, bias, name='norm', **attrs)
            broad = fm.F.distributed.sharded_view(norm, replace(norm.type, axis_policies=(b, b)), name='broad')
            scalar = fm.F.tensors.bitcast(broad, 'bfloat16', name='scalar') if vector else broad
            glu = fm.F.nn.packed_dense_matmul_glu(scalar, gate, up, round_activation=False, name='glu')
            outputs = [glu]
            if extra is not None:
                outputs.append(
                    {'stats': stats, 'materialized': materialized, 'norm': norm, 'scalar': scalar, 'raw': raw}[extra])
            self.function('main', (x, y, scale, gate, up), outputs)

    module = Graph().build()
    return replace(module, metadata={'auto_distribution': {'placement': p.to_data()}})


def explicit_target():
    from flagmega.targets import NvidiaSm90Target
    model = NvidiaSm90Target().triton_implementation_model
    base = model.implementation('tir.dense_matmul_glu.packed_tensor_descriptor_table_paired_smem_pipeline_inline_gemv')
    donor = model.implementation('tir.dense_matmul_glu.packed_tensor_descriptor_paired_smem_pipeline_full_lhs_gemv')
    variant = replace(
        base, id='tir.dense_matmul_glu.test_explicit_partial_rms',
        parameters={**base.parameters, 'lhs_stage_extent':
                    2048}, contract={**base.contract, 'fusion': 'explicit_partial_rms', 'norm_math_modes': ('fast', )},
        shared_workspaces=(*base.shared_workspaces, donor.shared_workspaces[2]), transfer_pipeline=replace(
            base.transfer_pipeline, consumer_shared_workspace_indices=(2, ),
            channels=(replace(base.transfer_pipeline.channels[0], source_argument_indices=(3, 4)), )))
    return NvidiaSm90Target(triton_implementation_model=replace(
        model, implementations=(*model.implementations, variant), preferences={
            **model.preferences, 'dense_matmul_glu': (variant.id, *model.preferences.get('dense_matmul_glu', ()))
        }, name='explicit-partial-rms-test'))


def test_partial_variant_not_offered_to_three_input_glu():
    from flagmega.compiler import Compiler
    compiler = compiler_for_target(explicit_target())
    proposed = compiler.compile(graph(extra='norm'), stop_after='fuse-regions').module
    point = next(p for p in proposed.selection_points if p.owner == 'glu')
    assert 'tir.dense_matmul_glu.test_explicit_partial_rms' not in {c.id for c in point.candidates}


def test_partial_rms_gathers_only_the_normalized_axes():
    from flagmega.codegen.triton import describe_tir_package
    from flagmega.compiler import Compiler
    from flagmega.targets import NvidiaSm90Target

    compiler = compiler_for_target(NvidiaSm90Target())
    source = graph(raw_dtype='bfloat16', statistics_axes=(1,))
    compiled = compiler.compile(source).module
    call, = [call for call in describe_tir_package(compiled)['render_calls'] if call['family'] == 'dense_matmul_glu']
    norm = call['norm_stage']
    assert norm['partial_owner_count'] == 16
    assert norm['tree_group_size'] == 128
    assert norm['partial_group_size'] == 16
    assert 'shard_y' in norm['partial_stats_offset']
