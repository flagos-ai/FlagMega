# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The Qwen3.8 IQ4 RDNA tutorial's q8_1 activations: with its templates
installed, AMD IQ4_XS GEMVs quantize the activation once per CTA to q8_1_rne
in LDS and dot it with v_dot4; Q4_K, NVIDIA and uninstalled sources keep the
default kernels."""

import importlib.util
import re
from math import ceil
from types import SimpleNamespace
from pathlib import Path

import pytest


torch = pytest.importorskip("torch")

TUTORIAL = Path(__file__).resolve().parents[2] / "examples" / "03-qwen3.8-27b" / "amd-rdna-iq4"
IQ4_XS_ROW_BYTES_PER_256 = 136
from tests.examples.test_iq4_amd_q8_activations import (
    _gemv, _module_with, _q8_ir, _source, _tutorial_ir, _wide_source, installed, installed as installed,
)


def _amd_gpu():
    return torch.cuda.is_available() and bool(torch.version.hip) and \
        torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] in ("gfx1100", "gfx1201")


def _q8_kernel(tmp_path, package, k):
    """The installed AMD block_fp8 helpers and the real activation prologue for K, writing fp32 rows."""
    registry = package.RdnaIQ4Registry()
    prologue = registry.render("kernels/_shared/_amd_q8_prologue.py.jinja", {"call": SimpleNamespace(k=k, value="source")})
    source = "import triton\nimport triton.language as tl\nimport triton.experimental.tle.language as tle\n"
    source += registry.render("kernels/quantized/block_fp8/platforms/amd/simt.py.jinja", {"tn": 16, "mesh_size": 1})
    source += f'''
@triton.jit
def q8_rows_kernel(source, weight, output, N: tl.constexpr, K: tl.constexpr, ROW_BYTES: tl.constexpr):
{prologue}
    for row0 in tl.range(0, N, 16):
        row = row0 + tl.arange(0, 16)
        mask = row < N
        _flagmega_amd_iq4_xs_linear_local_tile(source, weight, output, row.to(tl.int64) * ROW_BYTES, row, mask, K,
                                           q8_words, q8_scales, q8_tail_words, q8_tail_scales, q8_main_groups)
'''
    path = tmp_path / f"q8_rows_{k}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(f"q8_rows_{k}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _q8_1_reference(value, dequantized, round_half_even=True):
    """fp64 dot of q8_1_rne activations: per 32 values int8 = rne(fl32(x * fl32(127 / amax))), scale =
    fp16(amax / 127)."""
    x = value.float().reshape(-1, 32)
    maximum = x.abs().amax(1)
    # Tensor / tensor: torch evaluates a scalar numerator or divisor through a reciprocal, which is
    # not the correctly rounded quotient.
    limit = torch.full_like(maximum, 127.0)
    inverse = torch.where(maximum > 0, limit / maximum, torch.zeros_like(maximum))
    scaled = x * inverse[:, None]
    q = torch.round(scaled) if round_half_even else torch.sign(scaled) * torch.floor(scaled.abs() + 0.5)
    scale = (maximum / limit).half().double()
    weight = torch.from_numpy(dequantized).double().reshape(dequantized.shape[0], -1, 32)
    return ((weight * q.double()[None]).sum(2) * scale[None]).sum(1)


def _run_q8_rows(tmp_path, package, value, packed, n, k):
    module = _q8_kernel(tmp_path, package, k)
    output = torch.full((n + 8, ), float("nan"), dtype=torch.float32, device="cuda")
    module.q8_rows_kernel[(1, )](value.cuda(), torch.from_numpy(packed).cuda(), output, n, k,
                                 k // 256 * IQ4_XS_ROW_BYTES_PER_256, num_warps=4)
    torch.cuda.synchronize()
    return output.double().cpu()


# K=5120 is the model's hidden size (128 main + 32 tail groups), K=17408 the
# down projection (two 256-group chunks + 32 tail groups), K=2048 a power of
# two without tail and K=768 a 16 + 8 split whose tail step masks 24 lanes.
# 40 rows end in a 16-row tile whose second half is empty, 44 in a partial one.
@pytest.mark.parametrize("k", (5120, 17408, 2048, 768))
@pytest.mark.parametrize("n", (40, 44))
def test_q8_gemv_matches_the_q8_1_rne_reference(tmp_path, installed, k, n):
    if not _amd_gpu():
        pytest.skip("requires an AMD RDNA GPU (gfx1100 / gfx1201)")
    from tests.codegen.triton.test_gguf_native_quant import _packed_fixture

    packed, dequantized = _packed_fixture("IQ4_XS", rows=n, k=k)
    value = torch.randn(k, generator=torch.Generator().manual_seed(11)).bfloat16()
    expected = _q8_1_reference(value, dequantized)
    actual = _run_q8_rows(tmp_path, installed, value, packed, n, k)
    torch.testing.assert_close(actual[:n], expected, rtol=1e-5, atol=1e-6 * float(expected.abs().max()))
    assert torch.isnan(actual[n:]).all(), "rows past the tile end must not be stored"
    exact = value.double() @ torch.from_numpy(dequantized).double().T
    assert float((actual[:n] - exact).abs().max()) < 0.02 * float(exact.abs().max()), "q8 stays near the exact dot"


def test_q8_activations_round_half_to_even(tmp_path, installed):
    if not _amd_gpu():
        pytest.skip("requires an AMD RDNA GPU (gfx1100 / gfx1201)")
    from tests.codegen.triton.test_gguf_native_quant import _packed_fixture

    n, k = 40, 5120
    # amax = 127 makes the scale exactly 1, so every other value j + 0.5 is a tie.
    generator = torch.Generator().manual_seed(13)
    ties = torch.randint(0, 127, (k // 32, 31), generator=generator).float() + 0.5
    signs = torch.where(torch.rand(k // 32, 31, generator=generator) < 0.5, -1.0, 1.0)
    value = torch.cat((torch.full((k // 32, 1), 127.0), ties * signs), dim=1).flatten().bfloat16()
    assert torch.equal(value.float().reshape(-1, 32)[:, 1:].abs() % 1, torch.full((k // 32, 31), 0.5))
    packed, dequantized = _packed_fixture("IQ4_XS", rows=n, k=k)
    even, away = _q8_1_reference(value, dequantized), _q8_1_reference(value, dequantized, round_half_even=False)
    tolerance = 1e-6 * float(even.abs().max())
    assert not torch.allclose(away, even, rtol=1e-5, atol=tolerance), "the fixture must separate the rounding modes"
    actual = _run_q8_rows(tmp_path, installed, value, packed, n, k)
    torch.testing.assert_close(actual[:n], even, rtol=1e-5, atol=tolerance)


def test_q8_quantize_ties_at_half_the_maximum(tmp_path, installed):
    # x = amax / 2 puts x * fl32(127 / amax) within an ulp of 63.5: the byte flips unless the
    # quotient is correctly rounded and the product rounds before the round-to-nearest-even.
    if not _amd_gpu():
        pytest.skip("requires an AMD RDNA GPU (gfx1100 / gfx1201)")
    from tests.codegen.triton.test_gguf_native_quant import _packed_fixture

    n, k = 40, 17408
    groups = torch.randn(k // 32, 32, generator=torch.Generator().manual_seed(17)).bfloat16().float()
    groups[:, 1] = groups.abs().amax(1) / 2
    value = groups.flatten().bfloat16()
    packed, dequantized = _packed_fixture("IQ4_XS", rows=n, k=k)
    expected = _q8_1_reference(value, dequantized)
    actual = _run_q8_rows(tmp_path, installed, value, packed, n, k)
    torch.testing.assert_close(actual[:n], expected, rtol=1e-5, atol=1e-6 * float(expected.abs().max()))


def test_prologue_split_is_a_power_of_two_main_buffer_and_tail(installed):
    registry = installed.RdnaIQ4Registry()
    for k, main, tail, chunk in ((5120, 128, 32, 128), (6144, 128, 64, 128), (17408, 512, 32, 256),
                                 (2048, 64, 1, 64), (768, 16, 8, 16)):
        prologue = registry.render("kernels/_shared/_amd_q8_prologue.py.jinja", {"call": SimpleNamespace(k=k, value="x")})
        assert f"q8_main_groups: tl.constexpr = {main}\n" in prologue
        assert f"q8_tail_scales = tle.gpu.alloc([{tail}], tl.float16" in prologue
        assert re.search(rf"{k},\s*{chunk}, {tail}, q8_main_groups\)", prologue), prologue
        assert ceil(k / 32) - main <= tail


@pytest.mark.parametrize("build", ("projection", "glu"))
def test_gfx1201_prefetches_first_weight_rows_before_quantizing(tmp_path, installed, build):
    source = _source(tmp_path, "pf", build, "IQ4_XS", "amd-gfx1201")
    calls = re.findall(r"^    _flagmega_amd_q8_prefetch\(", source, re.MULTILINE)
    assert len(calls) == (2 if build == "glu" else 1)
    assert "s_prefetch_data" in source
    # The prefetch is issued before the activation is quantized.
    assert source.index("    _flagmega_amd_q8_prefetch(") < source.index("    _flagmega_amd_q8_quantize(")


@pytest.mark.parametrize("build", ("projection", "glu"))
def test_gfx1100_and_disabled_prefetch_render_no_prefetch(tmp_path, installed, monkeypatch, build):
    assert "_flagmega_amd_q8_prefetch" not in _source(tmp_path, "nopf", build, "IQ4_XS", "amd-gfx1100")
    monkeypatch.setenv("FLAGMEGA_AMD_Q8_PREFETCH_KB", "0")
    assert "_flagmega_amd_q8_prefetch" not in _source(tmp_path, "off", build, "IQ4_XS", "amd-gfx1201")


@pytest.mark.parametrize("build", ("projection", "glu"))
def test_gfx1100_pins_the_q8_source_pointer_to_sgprs(tmp_path, installed, build):
    def quantize(source):
        start = source.index("def _flagmega_amd_q8_quantize(")
        return source[start:source.index("\n@triton.jit", start)]

    assert "source = _flagmega_amd_uniform_parameter(source)" in quantize(
        _source(tmp_path, "pin", build, "IQ4_XS", "amd-gfx1100"))
    assert "uniform_parameter" not in quantize(_source(tmp_path, "r9700", build, "IQ4_XS", "amd-gfx1201"))


@pytest.mark.parametrize("target", ("amd-gfx1100", "amd-gfx1201"))
def test_rdna_projections_dot_8_row_tiles(tmp_path, installed, target):
    source = _wide_source(tmp_path, "rows8", "projection", target)
    assert "local_n_offsets = local_n_start + tl.arange(0, 8)" in source
    assert "local_n_start + tl.arange(0, 16)" not in source


@pytest.mark.parametrize("target", ("amd-gfx1100", "amd-gfx1201"))
def test_rdna_projections_sum_rows_within_a_wave(tmp_path, installed, target):
    source = _wide_source(tmp_path, "wave", "projection", target)
    # The [32 groups, 8 rows] tile puts a row's groups on one wave; the sum keeps rows8's pairwise order.
    assert "result = _flagmega_amd_iq4_xs_q8_rows8_wave(q8_words, q8_scales" in source
    assert "tree = tl.reshape(accumulator, (2, 2, 2, 2, 2, 8))" in source
    # Only gfx1100 (buffer ops) reads the destination pointer back into SGPRs.
    assert ("destination = _flagmega_amd_uniform_parameter(destination)" in source) == (target == "amd-gfx1100")
    # gate+up keeps rows8.
    assert "rows8_wave" not in _wide_source(tmp_path, "glu", "glu", target)


@pytest.mark.parametrize("build", ("projection", "glu"))
def test_installed_q8_templates_reject_an_ir_without_q8_1_rne(tmp_path, installed, build):
    # The IR decides the numerics; the installed templates cannot turn a float
    # projection into a q8_1 one behind its back.
    from flagmega.errors import CodegenError
    gemv = _gemv()
    module = gemv._projection("IQ4_XS", 64, 5120) if build == "projection" else gemv._glu("IQ4_XS", 64, 5120)
    with pytest.raises(CodegenError, match="activation_quantization='q8_1_rne'"):
        gemv._artifact(tmp_path, "float", module, "amd-gfx1201")


def test_q8_1_choice_survives_resume_and_artifact_verification(tmp_path, installed):
    from flagmega.artifacts import write_artifact
    from flagmega.artifacts.module import load_artifact
    from flagmega.compiler import Compiler
    from flagmega.ir import emit_module, load_module
    from flagmega.options import CompileOptions
    gemv = _gemv()

    module, count = _q8_ir().record_q8_1_activations(gemv._glu("IQ4_XS", 64, 5120))
    assert count == 1 and module.metadata["numerical_acceptance"]["activation_quantization"] == "q8_1_rne"
    options = CompileOptions(target="amd-gfx1201")
    distributed = Compiler(options).compile(module, stop_after="distribute", expose_candidates=False).module
    checkpoint = load_module(emit_module(distributed, tmp_path / "distributed.py"))
    lowered = Compiler(options).compile(checkpoint).module
    path = write_artifact(lowered, tmp_path / "artifact", target="amd-gfx1201", emit_executable=True)
    _, verified = load_artifact(path)
    assert verified.metadata["numerical_acceptance"] == module.metadata["numerical_acceptance"]
    from flagmega.abi.package.call_abi import describe_kernel_call_abis
    glu = next(call for call in describe_kernel_call_abis(verified) if call["family"] == "matmul_glu")
    assert glu["semantic_attrs"]["activation_quantization"] == "q8_1_rne"
    assert "_flagmega_amd_q8_quantize(" in (path / "generated_kernels.py").read_text()


def _glu_then(consumer, placement_shape=(2, 2)):
    """A block-mesh IQ4_XS GLU over chip-shared weights, followed by ``consumer`` of its result."""
    from math import ceil
    from flagmega import ir as fm

    rows, k = 64, 512
    row_bytes = k // 256 * 136
    placement = fm.Placement(placement_shape, "yx", "bb")
    broadcast = fm.SBP.broadcast()
    split_rows = (fm.SBP.split_contiguous((0, 1), rows // 4), broadcast)

    def typed(dtype, shape, policies=(broadcast, broadcast)):
        return fm.DistributedType(fm.tensor_type(dtype, shape), policies, placement)

    def forward(builder):
        value = builder.input("value", typed("bfloat16", (1, k)), id="value")
        gate = builder.input("gate", typed("uint8", (rows, row_bytes), split_rows), id="gate")
        up = builder.input("up", typed("uint8", (rows, row_bytes), split_rows), id="up")
        scale = typed("float32", (ceil(rows / 128), ceil(k / 128)))
        gate_scale = builder.input("gate_scale", scale, id="gate_scale")
        up_scale = builder.input("up_scale", scale, id="up_scale")
        glu = fm.F.nn.matmul_glu(value, gate, up, gate_scale, up_scale, activation="silu", weight_block_n=128,
                                 weight_block_k=128, gate_weight_encoding="IQ4_XS", up_weight_encoding="IQ4_XS",
                                 name="glu")
        output = fm.F.tensors.cast(glu, "float32", name="consumer") if consumer == "cast" else glu
        builder.function("main", (value, gate, up, gate_scale, up_scale), (output, ))

    return _module_with(forward), placement


@pytest.mark.parametrize("consumer", ["cast", "none"])
def test_installed_queue_requires_its_writes_published_before_a_consumer(tmp_path, installed, consumer):
    # GLU -> cast with only a CTA barrier between them: a block could read a row another
    # block has claimed but not yet written, so the GLU keeps its owner-local tiles. As
    # the last statement of the entry, the end of the launch publishes the queue's writes.
    from flagmega.artifacts import write_artifact
    from flagmega.compiler import Compiler
    from flagmega.options import CompileOptions

    module, placement = _glu_then(consumer)
    module = _tutorial_ir(module, "amd-gfx1201")
    lowered = Compiler(CompileOptions(target="amd-gfx1201", placement=placement)).compile(module).module
    path = write_artifact(lowered, tmp_path / consumer, target="amd-gfx1201", emit_executable=True)
    source = (path / "generated_kernels.py").read_text()
    start = re.search(r"^def _flagmega_main_call_\d+_glu\(", source, re.MULTILINE).start()
    glu = source[start:source.index("@triton.jit", start)]
    if consumer == "cast":
        assert "queue_counter" not in glu and "atomic_add" not in glu
    else:
        assert "queue_counter = _flagmega_counters + 0" in glu
