# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Preserve materialized values while absorbing private producer casts."""
from dataclasses import replace

import pytest
import torch

from flagmega import ir as fm
from flagmega.codegen.triton.layout.fusion import fusion_rules
from flagmega.evaluator import DictWeightResolver, TorchEvaluator, PagedAttentionStateConfig, create_paged_attention_state
from flagmega.passes.core.rewriter import DataflowPass
from flagmega.passes.functions.propagate_post_boundary_pack import post_function_boundary_pack_propagation
from flagmega.targets import NvidiaSm90Target


@pytest.mark.parametrize('n', [256, 512])
def test_corex_dense_override_preserves_projection_rounding(n):
    from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
    call = dict(family='dense_matmul', variant='packed_k_major_gemv', symbol='run', signature='X,W,Y',
                local_m_capacity=1, local_n_capacity=n, local_k_capacity=128, tile_n=128, block_k=64, source='X',
                weight='W', result='Y', source_active='True', result_active='True', output_type='tl.float32',
                global_n='dense_local_n_offsets', global_k='dense_local_k_offsets',
                source_offset='dense_local_k_offsets', result_offset='dense_local_n_offsets', weight_offset='0',
                corex_flat_sme_gemv=dict(source='X', weight='W', result='Y', weight_k_group_stride=n * 16),
                fusion_post_lines=('_fm_producer_post_0 = ((dense_result).to(tl.bfloat16)).to(tl.float32)', ),
                fusion_post_value='_fm_producer_post_0')
    source = TritonTemplateRegistry().render_kernel(
        KernelTemplateSpec('dense_matmul', 'packed_k_major_gemv', 'iluvatar', 'bi_v150'),
        dict(render_calls=[call], num_warps=16, distributed_entry=False, mesh_hierarchy=(1, 1)),
    ).source
    compile(source, 'corex_projection_cast.py', 'exec')
    assert '_fm_producer_post_0 = ((dense_result).to(tl.bfloat16)).to(tl.float32)' in source
    assert source.index('dense_result=partials.reshape(') < source.index('_fm_producer_post_0 =')
    assert ')),_fm_producer_post_0,mask=' in source
