# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Execute native packed C++ kernels on CPU, preserving their descriptor ABI."""
import ctypes
import platform
import numpy as np
import pytest
from flagmega.compiler.core.codegen.cpp.tests.test_native_quantized_kernels import pytestmark as pytestmark
from flagmega.compiler.core.codegen.cpp.tests.test_native_quantized_kernels import _arm_host_only as _arm_host_only
from flagmega.compiler.core.codegen.cpp.tests.test_native_quantized_kernels import FTT_INCLUDE as FTT_INCLUDE
from flagmega.compiler.core.codegen.cpp.tests.test_native_quantized_kernels import LUT as LUT
from flagmega.compiler.core.codegen.cpp.tests.test_native_quantized_kernels import bf16, f32, worker_library


def gdn_fixture(seed, vh_count, kh_count, kd, vd, pdim):
    rng = np.random.default_rng(seed)
    return {
        'vh': vh_count, 'kh': kh_count, 'kd': kd, 'vd': vd, 'pdim': pdim,
        'values': vh_count * vd,
        'b_weight': bf16(rng.normal(0, 0.05, (vh_count, pdim))),
        'a_weight': bf16(rng.normal(0, 0.05, (vh_count, pdim))),
        'a_log': rng.normal(-1.0, 0.2, vh_count).astype(np.float32),
        'dt_bias': rng.normal(0.5, 0.3, vh_count).astype(np.float32),
        'norm_weight': bf16(np.ones(vd) + 0.02 * rng.normal(size=vd)),
        'state': bf16(rng.normal(0, 0.1, (vh_count * vd, kd))),
    }


def gdn_call(fixture, round_qk, scratch_type):
    """Renderer-shaped call with one shard, global == local, every value live."""
    return dict(family='gdn_recurrent', variant='persistent', symbol='kernel',
                arguments=['state', 'qkv', 'z', 'projection_input', 'b_weight', 'a_weight',
                           'a_log', 'dt_bias', 'norm_weight', 'result', 'core_scratch'],
                state='state', qkv='qkv', z='z', projection_input='projection_input',
                b_weight='b_weight', a_weight='a_weight', a_log='a_log', dt_bias='dt_bias',
                norm_weight='norm_weight', result='result', core_scratch='core_scratch',
                z_offset='local_values', result_offset='local_values',
                rows=1, qkv_row='0', projection_row='0',
                local_capacity=fixture['values'], active_values=f"{fixture['values']}",
                global_value='local_values', value_heads=fixture['vh'], key_heads=fixture['kh'],
                key_dim=fixture['kd'], value_dim=fixture['vd'], projection_dim=fixture['pdim'],
                repeats=fixture['vh'] // fixture['kh'], epsilon=1e-6,
                query_scale=1.0 / np.sqrt(fixture['kd']), qk_norm_add=False, qk_norm_epsilon=1e-12,
                round_normalized_qk=round_qk, round_beta=True, round_core=False,
                gate_math_mode='accurate', accurate_norm_silu=False, writer_active='True',
                b_weight_encoding=None, a_weight_encoding=None, tiled_value_heads=True,
                scratch_type=scratch_type)


def gdn_types(scratch_type):
    return {'state': 'ftt::bfloat16_t', 'qkv': 'ftt::bfloat16_t', 'z': 'ftt::bfloat16_t',
            'projection_input': 'ftt::bfloat16_t', 'b_weight': 'ftt::bfloat16_t',
            'a_weight': 'ftt::bfloat16_t', 'a_log': 'float', 'dt_bias': 'float',
            'norm_weight': 'ftt::bfloat16_t', 'result': 'ftt::bfloat16_t',
            'core_scratch': scratch_type}


def gdn_token_reference(fixture, qkv, state, projection_input, z, round_scratch=True):
    """One decode step in the scalar semantics: fp32 math, bf16 exactly where
    the template stores (beta round, state rows, scratch, result). The two
    phases stay separated like the kernel: the norm phase reads the complete
    scratch, never a partially written head."""
    vh, kh, kd, vd, pdim, values = (fixture[key] for key in ('vh', 'kh', 'kd', 'vd', 'pdim', 'values'))
    q_all, k_all, v_all = (f32(qkv[:kh * kd]), f32(qkv[kh * kd:2 * kh * kd]), f32(qkv[2 * kh * kd:]))
    proj_in, b_w, a_w = f32(projection_input), f32(fixture['b_weight']), f32(fixture['a_weight'])
    norm_w, z_f = f32(fixture['norm_weight']), f32(z)
    scratch = np.empty(values, np.uint16 if round_scratch else np.float32)

    def scratch_value(core):
        return bf16(core) if round_scratch else np.float32(core)

    def scratch_read(element):
        return f32(element) if round_scratch else element

    for gv in range(values):
        value_head = gv // vd
        key_head = value_head % kh
        b_proj = f32(bf16(b_w[value_head] @ proj_in))
        beta = f32(bf16(1.0 / (1.0 + np.exp(-b_proj))))
        gate_input = a_w[value_head] @ proj_in + fixture['dt_bias'][value_head]
        softplus = np.log1p(np.exp(gate_input)) if gate_input <= 20.0 else gate_input
        decay = np.exp(-np.exp(fixture['a_log'][value_head]) * softplus)
        q_row = q_all[key_head * kd:(key_head + 1) * kd]
        k_row = k_all[key_head * kd:(key_head + 1) * kd]
        q_inv = 1.0 / max(np.sqrt(np.sum(q_row * q_row)), 1e-12)
        k_inv = 1.0 / max(np.sqrt(np.sum(k_row * k_row)), 1e-12)
        state_row = f32(state[gv])
        k_scaled = k_row * k_inv
        recalled = np.sum((state_row * decay) * k_scaled)
        delta = (v_all[gv] - recalled) * beta
        updated = state_row * decay + k_scaled * delta
        state[gv] = bf16(updated)
        q_scaled = q_row * q_inv * fixture['qscale']
        scratch[gv] = scratch_value(np.sum(updated * q_scaled))
    result = np.empty(values, np.uint16)
    cached_head, inverse = -1, 0.0
    for gv in range(values):
        head = gv // vd
        if head != cached_head:
            row = scratch_read(scratch[head * vd:(head + 1) * vd])
            inverse = 1.0 / np.sqrt(np.sum(row * row) / vd + np.float32(1e-6))
            cached_head = head
        gate = z_f[gv]
        activation = gate / (1.0 + np.exp(-gate))
        result[gv] = bf16(scratch_read(scratch[gv]) * inverse * norm_w[gv % vd] * activation)
    return scratch, result


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
@pytest.mark.parametrize('scratch_type', ['ftt::bfloat16_t', 'float'])
@_arm_host_only
def test_cpu_worker_gdn_recurrent_team_matches_reference(tmp_path, scratch_type):
    """The fused GDN recurrent kernel (NEON lanes, hoisted qk norms, cached
    norm-phase inverse RMS) against an independent scalar oracle, over three
    tokens of state evolution."""
    fixture = gdn_fixture(407, vh_count=4, kh_count=2, kd=11, vd=10, pdim=18)
    fixture['qscale'] = 1.0 / np.sqrt(fixture['kd'])
    types = gdn_types(scratch_type)
    lib = worker_library(tmp_path, 'kernels/recurrent/gdn_recurrent/platforms/cpu_worker/persistent.cpp.jinja',
                         gdn_call(fixture, round_qk=False, scratch_type=scratch_type),
                         types, arch='FTT_ARCH_CPU', defines=('-std=c++20',))
    rng = np.random.default_rng(53)
    state = fixture['state'].copy()
    for _ in range(3):
        qkv = bf16(rng.normal(0, 0.05, 2 * fixture['kh'] * fixture['kd'] + fixture['values']))
        z = bf16(rng.normal(0, 1.0, fixture['values']))
        proj_in = bf16(rng.normal(0, 0.5, fixture['pdim']))
        result = np.full(fixture['values'], 0x7fc0, np.uint16)
        scratch = np.zeros(fixture['values'], np.uint16 if scratch_type.endswith('bfloat16_t') else np.float32)
        # The reference evolves its own copy from the same pre-token state,
        # so kernel and oracle take identical inputs and both leave the
        # post-token state behind for the next round.
        ref_state = state.copy()
        _, expected_result = gdn_token_reference(fixture, qkv, ref_state, proj_in, z,
                                                 round_scratch=scratch_type.endswith('bfloat16_t'))
        args = (state, qkv, z, proj_in, fixture['b_weight'], fixture['a_weight'],
                fixture['a_log'], fixture['dt_bias'], fixture['norm_weight'], result, scratch)
        lib.run_team(*(a.ctypes.data_as(ctypes.c_void_p) for a in args))
        # Summation-order and libm noise land inside the bf16 state stores;
        # the result tolerance covers what the round trip does not absorb.
        actual, expected = f32(result), f32(expected_result)
        np.testing.assert_allclose(actual, expected, rtol=1e-2, atol=2e-2)


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
@pytest.mark.skipif(platform.machine() not in ('aarch64', 'arm64'), reason='NEON reference build')
@pytest.mark.parametrize('scratch_type', ['ftt::bfloat16_t', 'float'])
@pytest.mark.parametrize('round_qk', [False, True])
def test_cpu_worker_gdn_recurrent_neon_matches_scalar_build(tmp_path, scratch_type, round_qk):
    """The NEON lanes are bitwise the scalar reference forms: same RNE bf16
    narrowing, separately rounded products, pairwise fold, over full tokens
    of state evolution with the round_normalized_qk boundaries on and off."""
    fixture = gdn_fixture(407, vh_count=4, kh_count=2, kd=11, vd=10, pdim=18)
    fixture['qscale'] = 1.0 / np.sqrt(fixture['kd'])
    call = gdn_call(fixture, round_qk=round_qk, scratch_type=scratch_type)
    types = gdn_types(scratch_type)
    template = 'kernels/recurrent/gdn_recurrent/platforms/cpu_worker/persistent.cpp.jinja'
    neon = worker_library(tmp_path, template, call, types, arch='FTT_ARCH_CPU', defines=('-std=c++20',))
    scalar = worker_library(tmp_path / 'scalar', template, call, types, arch='FTT_ARCH_CPU',
                            defines=('-std=c++20', '-DFTT_GDN_SCALAR_ONLY'))
    rng = np.random.default_rng(53)
    neon_state = fixture['state'].copy()
    scalar_state = fixture['state'].copy()
    for _ in range(3):
        qkv = bf16(rng.normal(0, 0.05, 2 * fixture['kh'] * fixture['kd'] + fixture['values']))
        z = bf16(rng.normal(0, 1.0, fixture['values']))
        proj_in = bf16(rng.normal(0, 0.5, fixture['pdim']))
        scratch_shape = (fixture['values'], np.uint16 if scratch_type.endswith('bfloat16_t') else np.float32)
        states, results = [], []
        for lib, state in ((neon, neon_state), (scalar, scalar_state)):
            result = np.full(fixture['values'], 0x7fc0, scratch_shape[1])
            scratch = np.zeros(scratch_shape[0], scratch_shape[1])
            args = (state, qkv.copy(), z.copy(), proj_in.copy(), fixture['b_weight'], fixture['a_weight'],
                    fixture['a_log'], fixture['dt_bias'], fixture['norm_weight'], result, scratch)
            lib.run_team(*(a.ctypes.data_as(ctypes.c_void_p) for a in args))
            states.append(state.copy())
            results.append(result.copy())
        np.testing.assert_array_equal(states[0].view(np.uint16), states[1].view(np.uint16))
        np.testing.assert_array_equal(results[0], results[1])


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
@_arm_host_only
def test_cpu_worker_gdn_recurrent_q4_0_gate_matches_reference(tmp_path):
    """Native Q4_0 GDN gate projections (Qwen4 ssm_beta_alpha) decode exactly like
    the scalar oracle. Regression: the recurrent gate path used to reject Q4_0
    and only native-decode IQ4_XS/Q4_K. Integer codes with d=1.0 keep the decoded
    weights bf16-exact so the oracle and the native dot share identical inputs."""
    pdim = 256
    fixture = gdn_fixture(407, vh_count=4, kh_count=2, kd=11, vd=10, pdim=pdim)
    fixture['qscale'] = 1.0 / np.sqrt(fixture['kd'])
    rng = np.random.default_rng(91)
    b_int = rng.integers(-8, 8, (fixture['vh'], pdim)).astype(np.float32)
    a_int = rng.integers(-8, 8, (fixture['vh'], pdim)).astype(np.float32)
    fixture['b_weight'] = bf16(b_int)
    fixture['a_weight'] = bf16(a_int)

    def pack_q4_0(values):
        blocks = pdim // 32
        packed = np.zeros((fixture['vh'], blocks, 18), np.uint8)
        one = np.frombuffer(np.float16(1.0).tobytes(), np.uint8)
        for row in range(fixture['vh']):
            for block in range(blocks):
                codes = (values[row, block * 32:(block + 1) * 32] + 8).astype(np.uint8)
                packed[row, block, :2] = one
                packed[row, block, 2:] = codes[:16] | (codes[16:] << 4)
        return packed.reshape(fixture['vh'], -1)

    packed_b, packed_a = pack_q4_0(b_int), pack_q4_0(a_int)
    types = gdn_types('float')
    types['b_weight'] = 'unsigned char'
    types['a_weight'] = 'unsigned char'
    call = gdn_call(fixture, round_qk=False, scratch_type='float')
    call['b_weight_encoding'] = 'Q4_0'
    call['a_weight_encoding'] = 'Q4_0'
    lib = worker_library(tmp_path, 'kernels/recurrent/gdn_recurrent/platforms/cpu_worker/persistent.cpp.jinja',
                         call, types, arch='FTT_ARCH_CPU', defines=('-std=c++20',))
    state = fixture['state'].copy()
    for _ in range(3):
        qkv = bf16(rng.normal(0, 0.05, 2 * fixture['kh'] * fixture['kd'] + fixture['values']))
        z = bf16(rng.normal(0, 1.0, fixture['values']))
        proj_in = bf16(rng.normal(0, 0.5, pdim))
        result = np.full(fixture['values'], 0x7fc0, np.uint16)
        scratch = np.zeros(fixture['values'], np.float32)
        ref_state = state.copy()
        _, expected_result = gdn_token_reference(fixture, qkv, ref_state, proj_in, z, round_scratch=False)
        args = (state, qkv, z, proj_in, packed_b, packed_a, fixture['a_log'], fixture['dt_bias'],
                fixture['norm_weight'], result, scratch)
        lib.run_team(*(a.ctypes.data_as(ctypes.c_void_p) for a in args))
        np.testing.assert_allclose(f32(result), f32(expected_result), rtol=1e-2, atol=2e-2)
