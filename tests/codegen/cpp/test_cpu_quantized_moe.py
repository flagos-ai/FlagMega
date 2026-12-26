# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Execute native packed C++ kernels on CPU, preserving their descriptor ABI."""
import ctypes
import os
import platform
import re
import numpy as np
import pytest
from flagmega.codegen.cpp.templates import CppTemplateRegistry
from tests.codegen.cpp.test_native_quantized_kernels import pytestmark as pytestmark
from tests.codegen.cpp.test_native_quantized_kernels import _arm_host_only as _arm_host_only
from tests.codegen.cpp.test_native_quantized_kernels import FTT_INCLUDE as FTT_INCLUDE
from tests.codegen.cpp.test_native_quantized_kernels import LUT as LUT
from tests.codegen.cpp.test_native_quantized_kernels import bf16, f32, packed_rows, worker_library, silu, round_bf16, pack_expert_bank


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
@pytest.mark.parametrize('encoding', ['Q4_0', 'Q4_1'])
@_arm_host_only
def test_cpu_worker_moe_gemv_team_matches_scalar_reference(tmp_path, encoding):
    """The fused MoE decode kernel: static router/gate-up partitions and the
    slot-parallel down projection must reproduce the scalar reference."""
    row_size = {'Q4_0': 18, 'Q4_1': 20}[encoding]
    experts, top_k, hidden, intermediate = 8, 3, 256, 256
    gate_packed, gate = packed_rows(encoding, rows=experts * intermediate, blocks=hidden // 256)
    up_packed, up = packed_rows(encoding, rows=experts * intermediate, blocks=hidden // 256)
    down_packed, down = packed_rows(encoding, rows=experts * hidden, blocks=intermediate // 256)
    rng = np.random.default_rng(94)
    source = bf16(rng.normal(0, 0.04, hidden))
    router = rng.normal(0, 0.3, (experts, hidden)).astype(np.float32)
    types = {'value': 'ftt::bfloat16_t', 'router_weight': 'float', 'gate_weight': 'unsigned char',
             'up_weight': 'unsigned char', 'down_weight': 'unsigned char', 'result': 'float'}
    call = dict(family='quantized_moe_decode', variant='gemv', value='value', router_weight='router_weight',
                gate_weight='gate_weight', up_weight='up_weight', down_weight='down_weight', result='result',
                experts=experts, top_k=top_k, hidden=hidden, intermediate=intermediate,
                gate_row_bytes=hidden // 32 * row_size, down_row_bytes=intermediate // 32 * row_size,
                router_groups=experts // 4, gateup_groups=top_k * intermediate // 4,
                hidden_groups=hidden // 4,
                weight_encoding=encoding, down_weight_encoding=encoding, destination_offset='0')
    lib = worker_library(tmp_path, 'kernels/moe/quantized_moe_decode/platforms/cpu_worker/gemv.cpp.jinja',
                         call, types, arch='FTT_ARCH_CPU', defines=('-std=c++20', '-Werror=format'))
    result = np.full(hidden, np.nan, np.float32)
    args = (source, router.reshape(-1), gate_packed.reshape(-1), up_packed.reshape(-1),
            down_packed.reshape(-1), result)
    lib.run_team(*(a.ctypes.data_as(ctypes.c_void_p) for a in args))
    source_f = f32(source)
    logits = router @ source_f
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    # The kernel scans experts ascending and only a strictly larger score
    # displaces an entry, so ties keep the lowest index: a stable sort on the
    # negated probabilities reproduces exactly that.
    order = np.argsort(-probabilities, kind='stable')[:top_k]
    scores = probabilities[order] / probabilities[order].sum()
    expected = np.zeros(hidden, np.float32)
    for slot, expert in enumerate(order):
        gate_values = gate[expert * intermediate:(expert + 1) * intermediate] @ source_f
        up_values = up[expert * intermediate:(expert + 1) * intermediate] @ source_f
        activated = silu(gate_values) * up_values
        expected += scores[slot] * (down[expert * hidden:(expert + 1) * hidden] @ activated)
    # Kernel and numpy share exact fp32 products but sum them in different
    # orders; against an fp64 reference both sit ~1e-3 from the truth on this
    # seed (silu plus the weighted fold amplify cancellation), so the
    # tolerance covers that noise rather than assuming near-exactness.
    np.testing.assert_allclose(result, expected, rtol=3e-4, atol=3e-6)


def run_moe_shared_kernel(tmp_path, encoding, shared_encoding, shared_down_encoding, top_k, packed, threads=4,
                          env=None):
    """Run the shared-expert MoE kernel once; return (result, numpy oracle).

    `env` pins FTT_MOE_SCHEDULE / FTT_MOE_CHUNK_C / FTT_MOE_CHUNK_D: the
    kernel reads them once per library, at its first call (here, the only
    one).  Default schedule is dynamic; `slot` takes slot-local C->D when
    top_k % threads == 0 and costream otherwise; `packed` reads the
    per-expert bank."""
    row_size = {'Q4_0': 18, 'Q4_1': 20, 'Q6_K': 210}
    experts, hidden, intermediate, shared_intermediate = 8, 256, 256, 256
    gate_packed, gate = packed_rows(encoding, rows=experts * intermediate, blocks=hidden // 256)
    up_packed, up = packed_rows(encoding, rows=experts * intermediate, blocks=hidden // 256)
    down_packed, down = packed_rows(encoding, rows=experts * hidden, blocks=intermediate // 256)
    shared_gate_packed, shared_gate = packed_rows(shared_encoding, rows=shared_intermediate, blocks=hidden // 256)
    shared_up_packed, shared_up = packed_rows(shared_encoding, rows=shared_intermediate, blocks=hidden // 256)
    shared_down_packed, shared_down = packed_rows(shared_down_encoding, rows=hidden,
                                                  blocks=shared_intermediate // 256)
    rng = np.random.default_rng(95)
    source = bf16(rng.normal(0, 0.04, hidden))
    router = rng.normal(0, 0.3, (experts, hidden)).astype(np.float32)
    gate_row = bf16(rng.normal(0, 0.5, hidden))
    gate_row_bytes = hidden // 32 * row_size[encoding]
    down_row_bytes = intermediate // 32 * row_size[encoding]
    if packed:
        bank = pack_expert_bank(gate_packed, up_packed, down_packed, experts)
        expert_types = {'expert_bank': 'unsigned char'}
        expert_call = dict(packed=True, expert_bank='expert_bank', expert_bytes=bank.shape[1],
                           down_offset=intermediate * 2 * gate_row_bytes)
        expert_args = (bank.reshape(-1), )
    else:
        expert_types = {'gate_weight': 'unsigned char', 'up_weight': 'unsigned char', 'down_weight': 'unsigned char'}
        expert_call = dict(gate_weight='gate_weight', up_weight='up_weight', down_weight='down_weight')
        expert_args = (gate_packed.reshape(-1), up_packed.reshape(-1), down_packed.reshape(-1))
    types = {'value': 'ftt::bfloat16_t', 'router_weight': 'float', **expert_types,
             'shared_gate_weight': 'unsigned char', 'shared_up_weight': 'unsigned char',
             'shared_down_weight': 'unsigned char', 'shared_gate_row': 'ftt::bfloat16_t', 'result': 'float'}
    elements = {'Q4_0': 32, 'Q4_1': 32, 'Q6_K': 256}
    call = dict(family='quantized_moe_decode', variant='gemv', value='value', router_weight='router_weight',
                **expert_call, result='result',
                experts=experts, top_k=top_k, hidden=hidden, intermediate=intermediate,
                gate_row_bytes=gate_row_bytes, down_row_bytes=down_row_bytes,
                router_groups=experts // 4, gateup_groups=top_k * intermediate // 4,
                hidden_groups=hidden // 4,
                weight_encoding=encoding, down_weight_encoding=encoding, destination_offset='0',
                shared=True, shared_gate_weight='shared_gate_weight', shared_up_weight='shared_up_weight',
                shared_down_weight='shared_down_weight', shared_gate_row='shared_gate_row',
                shared_intermediate=shared_intermediate,
                shared_gate_row_bytes=hidden // elements[shared_encoding] * row_size[shared_encoding],
                shared_down_row_bytes=(shared_intermediate // elements[shared_down_encoding]
                                       * row_size[shared_down_encoding]),
                shared_gateup_groups=shared_intermediate // 4,
                shared_weight_encoding=shared_encoding, shared_down_weight_encoding=shared_down_encoding)
    lib = worker_library(tmp_path, 'kernels/moe/quantized_moe_decode/platforms/cpu_worker/gemv.cpp.jinja',
                         call, types, arch='FTT_ARCH_CPU', defines=('-std=c++20',), threads=threads)
    result = np.full(hidden, np.nan, np.float32)
    args = (source, router.reshape(-1), *expert_args, shared_gate_packed.reshape(-1), shared_up_packed.reshape(-1),
            shared_down_packed.reshape(-1), gate_row, result)
    keys = ('FTT_MOE_SCHEDULE', 'FTT_MOE_CHUNK_C', 'FTT_MOE_CHUNK_D', 'FTT_CPU_BALANCE_TAIL')
    saved = {key: os.environ.get(key) for key in keys}
    try:
        for key in keys:
            os.environ.pop(key, None)
        os.environ.update(env or {})
        lib.run_team(*(a.ctypes.data_as(ctypes.c_void_p) for a in args))
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    source_f = f32(source)
    logits = router @ source_f
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    order = np.argsort(-probabilities, kind='stable')[:top_k]
    scores = probabilities[order] / probabilities[order].sum()
    routed = np.zeros(hidden, np.float32)
    for slot, expert in enumerate(order):
        gate_values = gate[expert * intermediate:(expert + 1) * intermediate] @ source_f
        up_values = up[expert * intermediate:(expert + 1) * intermediate] @ source_f
        routed += scores[slot] * (down[expert * hidden:(expert + 1) * hidden] @ (silu(gate_values) * up_values))
    glu = round_bf16(silu(shared_gate @ source_f) * (shared_up @ source_f))
    scale = round_bf16(1.0 / (1.0 + np.exp(-round_bf16(source_f @ f32(gate_row)))))
    shared = round_bf16(shared_down @ round_bf16(glu * scale))
    expected = round_bf16(routed) + shared
    assert np.abs(shared).max() > 0.1 * np.abs(round_bf16(routed)).max()
    return result, expected


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
@pytest.mark.parametrize('schedule', ['dynamic', 'slot'])
@pytest.mark.parametrize('packed', [False, True])
@pytest.mark.parametrize('top_k', [3, 4, 8])
@pytest.mark.parametrize('encoding,shared_encoding,shared_down_encoding',
                         [('Q4_0', 'Q6_K', 'Q6_K'), ('Q4_1', 'Q4_0', 'Q4_1')])
@_arm_host_only
def test_cpu_worker_moe_gemv_team_fuses_shared_expert(tmp_path, encoding, shared_encoding, shared_down_encoding,
                                                      top_k, packed, schedule):
    """The shared expert riding phases A/C/D must reproduce the unfused graph:
    bf16(silu(G x) * (U x)) times bf16(sigmoid(bf16(x . s))), rounded, then the
    BF16 down projection added to the BF16 routed result.  With 4 workers and
    `slot`, top_k 3 takes the co-streamed form and top_k 4/8 the slot-local one."""
    result, expected = run_moe_shared_kernel(tmp_path, encoding, shared_encoding, shared_down_encoding,
                                             top_k, packed, env={'FTT_MOE_SCHEDULE': schedule})
    # Each BF16 boundary can flip one ulp (2^-8 relative) where the kernel's
    # fp32 summation order differs from numpy's, hence a BF16-scale tolerance.
    np.testing.assert_allclose(result, expected, rtol=1.6e-2, atol=1e-4 * np.abs(expected).max())


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
@pytest.mark.parametrize('encoding,shared_encoding,shared_down_encoding',
                         [('Q4_0', 'Q6_K', 'Q6_K'), ('Q4_1', 'Q4_0', 'Q4_1')])
@_arm_host_only
def test_cpu_worker_moe_slot_local_and_packed_forms_are_bitwise_identical(
        tmp_path, encoding, shared_encoding, shared_down_encoding):
    """Slot-local C->D (8 workers, one slot each), the co-streamed form (3
    workers), the dynamic chunk queue (any worker count, any valid chunk) and
    the packed bank change only who computes a row and where its bytes live,
    never a row's arithmetic or the slot-major merge order."""
    variants = {
        'costream-t3': (3, False, {'FTT_MOE_SCHEDULE': 'slot'}),
        'slot-t8': (8, False, {'FTT_MOE_SCHEDULE': 'slot'}),
        'slot-t8-packed': (8, True, {'FTT_MOE_SCHEDULE': 'slot'}),
        'costream-t3-packed': (3, True, {'FTT_MOE_SCHEDULE': 'costream'}),
        'dynamic-t8-packed': (8, True, {}),
        'dynamic-t3': (3, False, {}),
        'dynamic-t5-packed-tiny-chunks': (5, True, {'FTT_MOE_CHUNK_C': '4', 'FTT_MOE_CHUNK_D': '4'}),
        'dynamic-t8-packed-big-chunks': (8, True, {'FTT_MOE_CHUNK_C': '128', 'FTT_MOE_CHUNK_D': '256'}),
        'dynamic-t4-invalid-chunks': (4, True, {'FTT_MOE_CHUNK_C': '6', 'FTT_MOE_CHUNK_D': '1000'}),
        # balanced router / shared-expert loops: shared gate/up all in the tail, the rest 30%
        'slot-t8-balanced': (8, False, {'FTT_MOE_SCHEDULE': 'slot', 'FTT_CPU_BALANCE_TAIL': '30'}),
        'slot-t8-packed-balanced': (8, True, {'FTT_MOE_SCHEDULE': 'slot', 'FTT_CPU_BALANCE_TAIL': '90'}),
        'costream-t3-balanced': (3, False, {'FTT_MOE_SCHEDULE': 'slot', 'FTT_CPU_BALANCE_TAIL': '15'}),
        'dynamic-t5-balanced': (5, True, {'FTT_CPU_BALANCE_TAIL': '30'}),
        # tailed slot-local: contiguous heads + cross-slot tail pools for the
        # gate/up and down rows (FTT_MOE_TAIL); 100 is out of range and must
        # fall back to the untailed form, tiny chunks shrink the tail unit
        'slot-t8-tail25': (8, False, {'FTT_MOE_SCHEDULE': 'slot', 'FTT_MOE_TAIL': '25'}),
        'slot-t8-packed-tail15-tiny-chunks': (8, True, {'FTT_MOE_SCHEDULE': 'slot', 'FTT_MOE_TAIL': '15',
                                                        'FTT_MOE_CHUNK_C': '4', 'FTT_MOE_CHUNK_D': '4'}),
        'slot-t8-packed-tail90': (8, True, {'FTT_MOE_SCHEDULE': 'slot', 'FTT_MOE_TAIL': '90'}),
        'slot-t8-tail100-ignored': (8, False, {'FTT_MOE_SCHEDULE': 'slot', 'FTT_MOE_TAIL': '100'}),
        'slot-t8-tail25-balanced': (8, False, {'FTT_MOE_SCHEDULE': 'slot', 'FTT_MOE_TAIL': '25',
                                               'FTT_CPU_BALANCE_TAIL': '30'}),
    }
    runs = {
        name: run_moe_shared_kernel(tmp_path / name, encoding, shared_encoding, shared_down_encoding, 8, packed,
                                    threads, env=env)[0]
        for name, (threads, packed, env) in variants.items()
    }
    reference = runs['costream-t3']
    for key, value in runs.items():
        np.testing.assert_array_equal(value, reference, err_msg=f'threads/packed {key}')


def test_cpu_worker_moe_router_and_shared_expert_use_balanced_loops():
    """Slot-local workers finish their own expert at different times (cores
    binned 2.2-2.6 GHz), so the router and the shared expert's gate/up and
    down rows are claimed through ftt::balanced::cursor; the shared gate/up
    site puts its whole range in the tail (site share 100) as the absorber."""
    types = {'value': 'ftt::bfloat16_t', 'router_weight': 'float', 'gate_weight': 'unsigned char',
             'up_weight': 'unsigned char', 'down_weight': 'unsigned char',
             'shared_gate_weight': 'unsigned char', 'shared_up_weight': 'unsigned char',
             'shared_down_weight': 'unsigned char', 'shared_gate_row': 'ftt::bfloat16_t', 'result': 'float'}
    call = dict(family='quantized_moe_decode', variant='gemv', value='value', router_weight='router_weight',
                gate_weight='gate_weight', up_weight='up_weight', down_weight='down_weight', result='result',
                experts=8, top_k=8, hidden=256, intermediate=256, gate_row_bytes=144, down_row_bytes=144,
                router_groups=2, gateup_groups=512, hidden_groups=64,
                weight_encoding='Q4_0', down_weight_encoding='Q4_0', destination_offset='0',
                shared=True, shared_gate_weight='shared_gate_weight', shared_up_weight='shared_up_weight',
                shared_down_weight='shared_down_weight', shared_gate_row='shared_gate_row',
                shared_intermediate=256, shared_gate_row_bytes=144, shared_down_row_bytes=144,
                shared_gateup_groups=64, shared_weight_encoding='Q4_0', shared_down_weight_encoding='Q4_0')
    body = CppTemplateRegistry().render('kernels/moe/quantized_moe_decode/platforms/cpu_worker/gemv.cpp.jinja', {
        'render_calls': [dict(call, symbol='kernel', arguments=list(types))],
        'argument_types': {name: {'type': typ, 'pointer': True} for name, typ in types.items()},
        'mesh_hierarchy': [1], 'block_threads': 8, 'distributed_entry': False,
    })
    assert 'ftt::kernels::worker_moe_decode<' in body
    assert '#include <ftt/kernels/worker_moe_decode.h>' in body
    body = (FTT_INCLUDE / 'ftt/kernels/worker_moe_decode.h').read_text()
    for site in ('local_router_group', 'local_shared_group', 'local_shared_hidden_group'):
        assert f'balanced::cursor {site}_cursor(' in body, site
    assert re.search(r'local_shared_group_tail_epoch,\s*100\);', body)


def test_cpu_worker_moe_slot_local_tail_pool():
    """FTT_MOE_TAIL hands each expert's last rows to a cross-slot pool: the
    slot-local heads stay contiguous, the tails are claimed through the same
    atomic counters the dynamic form uses (reset before the B barrier), and
    the routed down rows move behind the section barrier that publishes the
    stolen C-tail rows -- a down row needs its slot's whole activated vector."""
    types = {'value': 'ftt::bfloat16_t', 'router_weight': 'float', 'gate_weight': 'unsigned char',
             'up_weight': 'unsigned char', 'down_weight': 'unsigned char',
             'shared_gate_weight': 'unsigned char', 'shared_up_weight': 'unsigned char',
             'shared_down_weight': 'unsigned char', 'shared_gate_row': 'ftt::bfloat16_t', 'result': 'float'}
    call = dict(family='quantized_moe_decode', variant='gemv', value='value', router_weight='router_weight',
                gate_weight='gate_weight', up_weight='up_weight', down_weight='down_weight', result='result',
                experts=8, top_k=8, hidden=256, intermediate=256, gate_row_bytes=144, down_row_bytes=144,
                router_groups=2, gateup_groups=512, hidden_groups=64,
                weight_encoding='Q4_0', down_weight_encoding='Q4_0', destination_offset='0',
                shared=True, shared_gate_weight='shared_gate_weight', shared_up_weight='shared_up_weight',
                shared_down_weight='shared_down_weight', shared_gate_row='shared_gate_row',
                shared_intermediate=256, shared_gate_row_bytes=144, shared_down_row_bytes=144,
                shared_gateup_groups=64, shared_weight_encoding='Q4_0', shared_down_weight_encoding='Q4_0')
    body = CppTemplateRegistry().render('kernels/moe/quantized_moe_decode/platforms/cpu_worker/gemv.cpp.jinja', {
        'render_calls': [dict(call, symbol='kernel', arguments=list(types))],
        'argument_types': {name: {'type': typ, 'pointer': True} for name, typ in types.items()},
        'mesh_hierarchy': [1], 'block_threads': 8, 'distributed_entry': False,
    })
    assert 'ftt::kernels::worker_moe_decode<' in body
    assert '#include <ftt/kernels/worker_moe_decode.h>' in body
    body = (FTT_INCLUDE / 'ftt/kernels/worker_moe_decode.h').read_text()
    assert 'std::getenv("FTT_MOE_TAIL")' in body
    assert 'ftt_moe_slot_local && !ftt_moe_tailed' in body
    assert 'ftt_moe_tailed = ftt_moe_slot_local &&' in body
    # two claim pools (C and D) on the shared counters, next to the dynamic form's own
    assert body.count('ftt_moe_next_c.value.fetch_add') >= 2
    assert body.count('ftt_moe_next_d.value.fetch_add') >= 2
    # the C tail pool runs before the section barrier, the tailed down rows only after it
    assert body.index('ftt_moe_tail_units') < body.index('ftt_moe_phase.mark(2)') < body.index('ftt_moe_tail_d_units')
