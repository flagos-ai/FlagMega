# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import hashlib

from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import occupancy as r047
from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
from tests.compiler.test_iq4_xs_q8_1_occupancy import FAMILY


def _prior_source_sha256(source):
    for module, prior_module in (
        ("common", "iq4_q8_kernels"),
        ("batch_reduce", "iq4_q8_batch_reduce"),
        ("persistent_reduce", "iq4_q8_persistent_reduce"),
    ):
        relocated = f"from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.iq4_xs_q8_1.{module} import "
        assert source.count(relocated) == 1
        source = source.replace(relocated, f"from flagmega.codegen.triton.{prior_module} import ", 1)
    return hashlib.sha256(source.encode()).hexdigest()



def test_r047_legacy_warp_specialized_render_is_byte_identical():
    params = r047.parameters(FAMILY)
    assert 'consumer_warps' not in params
    assert (params['num_warps'], params['producer_warps'], params['maxnreg']) == (4, 1, 40)
    channels = [dict(name=bank, reader_parameter=bank + '_reader', writer_parameter=bank + '_writer')
                for bank in ('gate', 'up')]
    signature = ('q8', 'gate', 'up', 'out')
    call = dict(family=FAMILY, variant=r047.VARIANT, cta_warps=8, symbol='glu',
                signature=', '.join(signature), pointers=signature, constexprs=dict(ROWS=2),
                transport_n=r047.N, transport_k=r047.K, transport_kind='cp_async', transport_descriptors=(),
                pipeline_channels=channels, pipeline_consumer_parameters=('gate_reader', 'up_reader'),
                pipeline_producer_parameters=('gate_writer', 'up_writer'))
    source = TritonTemplateRegistry().render_kernel(KernelTemplateSpec(FAMILY, r047.VARIANT),
                                                     {'render_calls': [call]}).source
    assert _prior_source_sha256(source) == '98cdf264361c324b3b4e7ac54db6a7006dc3c8e074b6347e1b16ca42a33147ef'



def test_r047_four_plus_one_control_render_matches_baseline():
    signature = ('q8', 'gate', 'up', 'out')
    channels = [dict(name=bank, reader_parameter=bank + '_reader', writer_parameter=bank + '_writer')
                for bank in ('gate', 'up')]
    call = dict(family=FAMILY, variant=r047.VARIANT, cta_warps=8, symbol='r047_glu',
                signature=', '.join(signature), pointers=signature, constexprs=dict(ROWS=4),
                transport_n=r047.N, transport_k=r047.K, transport_kind='cp_async', transport_descriptors=(),
                pipeline_channels=channels, pipeline_consumer_parameters=('gate_reader', 'up_reader'),
                pipeline_producer_parameters=('gate_writer', 'up_writer'))
    source = TritonTemplateRegistry().render_kernel(KernelTemplateSpec(FAMILY, r047.VARIANT),
                                                     {'render_calls': [call]}).source
    assert _prior_source_sha256(source) == 'd56a70270d207b635aab649784f5d561559953d3297dfb9dba4bfb9a94ba5955'
