# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The Qwen3.8 IQ4 RDNA tutorial's q8_1 activations: with its templates
installed, AMD IQ4_XS GEMVs quantize the activation once per CTA to q8_1_rne
in LDS and dot it with v_dot4; Q4_K, NVIDIA and uninstalled sources keep the
default kernels."""

import importlib.util
import json
import re
from pathlib import Path

import pytest

from flagmega.codegen.triton import tir_package

torch = pytest.importorskip("torch")

TUTORIAL = Path(__file__).resolve().parents[2] / "examples" / "03-qwen3.8-27b" / "amd-rdna-iq4"
IQ4_XS_ROW_BYTES_PER_256 = 136


def _gemv():
    from tests.codegen.triton.kernels.block_fp8 import test_amd_native_gguf_gemv
    return test_amd_native_gguf_gemv


def _agent_optimizations():
    spec = importlib.util.spec_from_file_location("rdna_iq4_agent_optimizations",
                                                  TUTORIAL / "agent_optimizations" / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _q8_ir():
    spec = importlib.util.spec_from_file_location("rdna_iq4_q8_ir", TUTORIAL / "agent_optimizations" / "q8_ir.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _installed_registry():
    return tir_package.TritonTemplateRegistry.__name__ == "RdnaIQ4Registry"


def _tutorial_ir(module, target):
    """The IR as compile.py hands it over: with the q8 templates installed on
    AMD, the IQ4_XS projections carry activation_quantization='q8_1_rne'."""
    if _installed_registry() and target.startswith("amd-"):
        module, _ = _q8_ir().record_q8_1_activations(module)
    return module


def _artifact(gemv, tmp_path, name, module, target):
    return gemv._artifact(tmp_path, name, _tutorial_ir(module, target), target)


@pytest.fixture
def installed(monkeypatch):
    monkeypatch.setattr(tir_package, "TritonTemplateRegistry", tir_package.TritonTemplateRegistry)
    package = _agent_optimizations()
    package.install(q8_activations=True)
    return package


def _source(tmp_path, name, build, encoding, target, k=5120):
    gemv = _gemv()
    module = gemv._projection(encoding, 64, k) if build == "projection" else gemv._glu(encoding, 64, k)
    return (_artifact(gemv, tmp_path, name, module, target) / "generated_kernels.py").read_text()


@pytest.mark.parametrize("build", ("projection", "glu"))
@pytest.mark.parametrize("target", ("amd-gfx1201", "amd-gfx1100"))
def test_installed_iq4_xs_gemvs_dot_q8_activations(tmp_path, installed, target, build):
    source = _source(tmp_path, "q8", build, "IQ4_XS", target)
    # K=5120: 160 groups split into a 128-group main buffer and a 32-group tail.
    assert "q8_main_groups: tl.constexpr = 128" in source
    assert "q8_words = tle.gpu.alloc([1024], tl.int32" in source
    assert "q8_tail_words = tle.gpu.alloc([256], tl.int32" in source
    assert re.search(r"tl\.float16, nv_mma_shared_layout=False\)\n    _flagmega_amd_q8_quantize\(.*5120,\s*128, 32, q8_main_groups\)", source)
    assert "_flagmega_amd_iq4_xs_q8_rows(" in source and "v_dot4_i32_iu8" in source
    assert "q8_words, q8_scales, q8_tail_words, q8_tail_scales, q8_main_groups" in source


def test_installed_down_projection_quantizes_in_two_chunks(tmp_path, installed):
    source = _source(tmp_path, "down", "projection", "IQ4_XS", "amd-gfx1201", k=17408)
    assert "q8_main_groups: tl.constexpr = 512" in source
    assert re.search(r"_flagmega_amd_q8_quantize\(.*17408,\s*256, 32, q8_main_groups\)", source)


@pytest.mark.parametrize("build", ("projection", "glu"))
def test_installed_q4_k_keeps_the_float_activation_path(tmp_path, installed, build):
    source = _source(tmp_path, "q4k", build, "Q4_K", "amd-gfx1201")
    assert "q8_words = tle.gpu.alloc" not in source
    assert not re.search(r"^\s+_flagmega_amd_q8_quantize\(", source, re.MULTILINE)
    assert "_flagmega_amd_native_rows(" in source


@pytest.mark.parametrize("build", ("projection", "glu"))
def test_uninstalled_amd_sources_have_no_q8(tmp_path, build):
    source = _source(tmp_path, "amd", build, "IQ4_XS", "amd-gfx1201")
    # The core helpers also define the Q8_0 *weight* GEMV; only the q8_1
    # activation path is the tutorial's.
    assert "_flagmega_amd_q8" not in source and "q8_words" not in source and "v_dot4" not in source
    assert "_flagmega_amd_native_rows(" in source


@pytest.mark.parametrize("build", ("projection", "glu"))
def test_install_leaves_nvidia_sources_unchanged(tmp_path, monkeypatch, build):
    before = _source(tmp_path, "before", build, "IQ4_XS", "nvidia-sm120")
    monkeypatch.setattr(tir_package, "TritonTemplateRegistry", tir_package.TritonTemplateRegistry)
    _agent_optimizations().install(q8_activations=True)
    assert _source(tmp_path, "after", build, "IQ4_XS", "nvidia-sm120") == before



def _wide_source(tmp_path, name, build, target, rows=4096):
    # 4096 rows over the 128-block mesh: 32 rows, i.e. two 16-row tiles, per block.
    gemv = _gemv()
    module = gemv._projection("IQ4_XS", rows, 5120) if build == "projection" else gemv._glu("IQ4_XS", rows, 5120)
    return (_artifact(gemv, tmp_path, name, module, target) / "generated_kernels.py").read_text()


@pytest.mark.parametrize(("build", "rows"), (("projection", 8), ("glu", 16)))
def test_installed_gfx1201_native_gemvs_start_at_a_block_rotated_tile(tmp_path, installed, monkeypatch, build, rows):
    # The gate+up tile queue replaces the rotation; this checks the static fallback.
    monkeypatch.setenv("FLAGMEGA_AMD_TILE_QUEUE", "0")
    source = _wide_source(tmp_path, "rotated", build, "amd-gfx1201")
    tiles = 32 // rows
    assert f"for local_n_tile in tl.range(0, {tiles}):" in source
    assert f"local_n_start = (((local_n_tile + shard_index) % {tiles}) * {rows}).to(tl.int32)" in source
    assert f"for local_n_start in tl.range(0, 32, {rows}):" not in source


@pytest.mark.parametrize("build", ("projection", "glu"))
def test_uninstalled_native_gemvs_keep_the_ordered_tile_loop(tmp_path, build):
    source = _wide_source(tmp_path, "ordered", build, "amd-gfx1201")
    assert "for local_n_start in tl.range(0, 32, 16):" in source
    assert "local_n_tile" not in source


@pytest.mark.parametrize(("build", "rows"), (("projection", 8), ("glu", 16)))
def test_installed_gfx1100_native_gemvs_keep_the_ordered_tile_loop(tmp_path, installed, monkeypatch, build, rows):
    monkeypatch.setenv("FLAGMEGA_AMD_TILE_QUEUE", "0")
    source = _wide_source(tmp_path, "gfx1100", build, "amd-gfx1100")
    assert f"for local_n_start in tl.range(0, 32, {rows}):" in source
    assert "local_n_tile" not in source


def _artifact_codegen(tmp_path, name, build, target, rows=4096):
    import json
    gemv = _gemv()
    module = gemv._projection("IQ4_XS", rows, 5120) if build == "projection" else gemv._glu("IQ4_XS", rows, 5120)
    artifact = _artifact(gemv, tmp_path, name, module, target)
    return (artifact / "generated_kernels.py").read_text(), json.loads((artifact / "artifact.json").read_text())


def _codegen_keys(value):
    if isinstance(value, dict):
        return set(value) | {key for item in value.values() for key in _codegen_keys(item)}
    if isinstance(value, list):
        return {key for item in value for key in _codegen_keys(item)}
    return set()


@pytest.mark.parametrize("target", ("amd-gfx1201", "amd-gfx1100", "nvidia-sm120"))
def test_default_registry_requests_no_counter_slots(tmp_path, target):
    source, artifact = _artifact_codegen(tmp_path, "plain", "glu", target)
    assert "_flagmega_counters" not in source and "atomic_add" not in source
    assert not {"counter_slots", "counter_slot_argument"} & _codegen_keys(artifact)


def test_installed_gfx1201_gate_up_takes_tiles_from_the_counter_queue(tmp_path, installed):
    source, artifact = _artifact_codegen(tmp_path, "queue", "glu", "amd-gfx1201")
    # 4096 rows = 512 8-row tiles over 128 blocks: 4 even shares + 7 spare claims.
    assert "_flagmega_counters" in artifact_signature(artifact)
    assert "queue_counter = _flagmega_counters + 0" in source
    assert "for queue_step in tl.range(0, 11):" in source
    # 128 * 10 claims per invocation; the last claimer returns the counter to zero.
    assert "queue_claim = tl.atomic_add(queue_counter, 1, sem=\"relaxed\")" in source
    assert "if queue_claim == 1279:\n                tl.atomic_xchg(queue_counter, 0, sem=\"relaxed\")" in source
    assert "queue_next = 128 + queue_claim" in source
    # Gate, up and the result are each addressed by global row through their own ABI.
    assert "weight_rows = (queue_rows) * 2720 + (0) * 1" in source
    assert "up_weight_rows = (queue_rows) * 2720 + (0) * 1" in source
    assert "glu_up = _flagmega_iq4_xs_dot(value, up, up_weight_rows, n_mask" in source
    assert "destination_offsets = (0) * 4096 + (queue_rows) * 1" in source
    assert "n_mask, K, Q8_MAIN_GROUPS, 8)" in source and "local_n_offsets" not in source.split("queue_counter =")[1].split("@triton.jit")[0]
    # The counter is threaded into the GLU device function from its caller.
    assert re.search(r"_glu\([^)]*_flagmega_counters\)", source)


def artifact_signature(artifact):
    return [name for value in _string_lists(artifact) for name in value if name == "_flagmega_counters"]


def _string_lists(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _string_lists(item)
    elif isinstance(value, list):
        if all(isinstance(item, str) for item in value):
            yield value
        for item in value:
            yield from _string_lists(item)


def test_installed_gfx1100_gate_up_takes_tiles_from_the_counter_queue(tmp_path, installed):
    source, _ = _artifact_codegen(tmp_path, "queue1100", "glu", "amd-gfx1100")
    assert "queue_counter = _flagmega_counters + 0" in source and "queue_next = 128 + queue_claim" in source


@pytest.mark.parametrize("target", ("nvidia-sm120",))
def test_installed_tile_queue_stays_off_other_targets(tmp_path, installed, target):
    source, artifact = _artifact_codegen(tmp_path, "other", "glu", target)
    assert "_flagmega_counters" not in source
    assert not {"counter_slots", "counter_slot_argument"} & _codegen_keys(artifact)


def test_disabled_tile_queue_restores_the_rotated_loop(tmp_path, installed, monkeypatch):
    monkeypatch.setenv("FLAGMEGA_AMD_TILE_QUEUE", "0")
    source, artifact = _artifact_codegen(tmp_path, "off", "glu", "amd-gfx1201")
    assert "_flagmega_counters" not in source
    assert "local_n_start = (((local_n_tile + shard_index) % 2) * 16).to(tl.int32)" in source


def test_installed_queue_skips_projections(tmp_path, installed):
    # No GLU call uses the counter, so none is allocated or threaded.
    projection, artifact = _artifact_codegen(tmp_path, "projection", "projection", "amd-gfx1201")
    assert "_flagmega_counters" not in projection and "for local_n_tile in tl.range(0, 4):" in projection
    assert not {"counter_slots", "counter_slot_argument"} & _codegen_keys(artifact)


def test_installed_queue_covers_cyclic_owners(tmp_path, installed):
    # 4100 rows over 128 blocks render owner rows as two 32-row cycles; the
    # queue still covers each global row once.
    source, _ = _artifact_codegen(tmp_path, "cyclic", "glu", "amd-gfx1201", rows=4100)
    assert "queue_next = tl.full((), 513, tl.int64)" in source
    assert "n_mask = queue_rows < 4100" in source


def _module_with(build_forward):
    from flagmega import ir as fm

    class Graph(fm.Module):

        def forward(self):
            build_forward(self)

    return Graph(dialect="high_level", stage="imported", entry="main").build()


def _glu_node(builder, gemv, value, prefix, rows, k, **weights):
    from flagmega import ir as fm

    gate = weights.get("gate") or gemv._packed(builder, f"{prefix}gate", "IQ4_XS", rows, k)
    up = weights.get("up") or gemv._packed(builder, f"{prefix}up", "IQ4_XS", rows, k)
    gate_scale, up_scale = gemv._scale(builder, f"{prefix}gate_scale", rows, k), gemv._scale(
        builder, f"{prefix}up_scale", rows, k)
    output = fm.F.nn.matmul_glu(value, gate, up, gate_scale, up_scale, activation="silu", weight_block_n=128,
                                weight_block_k=128, gate_weight_encoding="IQ4_XS", up_weight_encoding="IQ4_XS",
                                name=f"{prefix}glu")
    return (gate, up, gate_scale, up_scale), output


def test_installed_independent_glus_take_their_own_counters(tmp_path, installed):
    # Two independent GLUs in one launch: each gets its own counter, so a fast
    # block on one call cannot consume the other's claims.
    from flagmega import ir as fm
    gemv = _gemv()

    def forward(builder):
        value = builder.input("value", fm.tensor_type("bfloat16", (1, 5120)), id="value")
        first_inputs, first = _glu_node(builder, gemv, value, "a_", 4096, 5120)
        second_inputs, second = _glu_node(builder, gemv, value, "b_", 4096, 5120)
        builder.function("main", (value, *first_inputs, *second_inputs), (first, second))

    path = _artifact(gemv, tmp_path, "two", _module_with(forward), "amd-gfx1201")
    source = (path / "generated_kernels.py").read_text()
    codegen = json.loads((path / "artifact.json").read_text())
    assert '"counter_slots": 2' in json.dumps(codegen)
    # The first GLU's rows are not published before the next statement runs (only the
    # launch end publishes the second), so only the second takes tiles from the queue.
    assert re.findall(r"queue_counter = _flagmega_counters \+ (\d+)", source) == ["1"]


def _distributed_glu(up_storage):
    """A 2x2 block-mesh IQ4_XS GLU whose gate is an external, chip-shared input
    and whose up is either one too or an in-graph value in per-block memory."""
    from math import ceil
    from flagmega import ir as fm

    rows, k = 64, 512
    row_bytes = k // 256 * 136
    placement = fm.Placement((2, 2), "yx", "bb")
    broadcast = fm.SBP.broadcast()

    def typed(dtype, shape, policies=(broadcast, broadcast)):
        return fm.DistributedType(fm.tensor_type(dtype, shape), policies, placement)

    split_rows = (fm.SBP.split_contiguous((0, 1), rows // 4), broadcast)

    def forward(builder):
        value = builder.input("value", typed("bfloat16", (1, k)), id="value")
        # Both weights split their rows over the blocks; an external input stays
        # in chip-shared memory, the in-graph cast lands in per-block memory.
        gate = builder.input("gate", typed("uint8", (rows, row_bytes), split_rows), id="gate")
        if up_storage == "block_local":
            raw_up = builder.input("raw_up", typed("int32", (rows, row_bytes), split_rows), id="raw_up")
            up = fm.F.tensors.cast(raw_up, "uint8", name="up")
        else:
            raw_up = up = builder.input("up", typed("uint8", (rows, row_bytes), split_rows), id="up")
        scale = typed("float32", (ceil(rows / 128), ceil(k / 128)))
        gate_scale = builder.input("gate_scale", scale, id="gate_scale")
        up_scale = builder.input("up_scale", scale, id="up_scale")
        output = fm.F.nn.matmul_glu(value, gate, up, gate_scale, up_scale, activation="silu", weight_block_n=128,
                                    weight_block_k=128, gate_weight_encoding="IQ4_XS", up_weight_encoding="IQ4_XS",
                                    name="glu")
        builder.function("main", (value, gate, raw_up, gate_scale, up_scale), (output, ))

    return _module_with(forward), placement


@pytest.mark.parametrize("up_storage", ["chip_shared", "block_local"])
def test_installed_queue_requires_grid_addressable_weights(tmp_path, installed, up_storage):
    # With an up weight in per-block memory, a block cannot read the up rows of
    # a tile another block owns, so the call keeps its static, owner-local tiles.
    from flagmega.artifacts import write_artifact
    from flagmega.compiler import Compiler
    from flagmega.options import CompileOptions

    module, placement = _distributed_glu(up_storage)
    module = _tutorial_ir(module, "amd-gfx1201")
    lowered = Compiler(CompileOptions(target="amd-gfx1201", placement=placement)).compile(module).module
    path = write_artifact(lowered, tmp_path / up_storage, target="amd-gfx1201", emit_executable=True)
    source = (path / "generated_kernels.py").read_text()
    start = re.search(r"^def _flagmega_main_call_\d+_glu\(", source, re.MULTILINE).start()
    glu = source[start:source.index("@triton.jit", start)]
    if up_storage == "chip_shared":
        assert "queue_counter = _flagmega_counters + 0" in glu
    else:
        assert "queue_counter" not in glu and "atomic_add" not in glu
        # Gate and up still read through their own pointers and row offsets.
        assert "_flagmega_iq4_xs_dot(value, gate, weight_rows, n_mask" in glu
        assert re.search(r"_flagmega_iq4_xs_dot\(value, \(block_local_data\.to\([^\n]*\), up_weight_rows, n_mask", glu)


def test_queue_plans_require_a_counter_and_global_rows(installed):
    context = {"counter_slots": 2, "mesh_hierarchy": (8, 16), "mesh_levels": "bb", "grid": (128, 1, 1)}
    call = {"family": "matmul_glu", "weight_encoding": "IQ4_XS", "symbol": "glu",
            "counter_base": 1, "global_rows": {"total": 17408}, "writes_published": True}
    plan = installed._tile_queue_plans({**context, "render_calls": [call]})["glu"]
    # 2176 tiles over 128 blocks: 17 even shares + 7 spare claims.
    assert plan == {"rows": 8, "programs": 128, "tiles": 2176, "steps": 24, "claims": 128 * 23}
    for missing in ("counter_base", "global_rows", "writes_published"):
        assert installed._tile_queue_plans({**context, "render_calls": [{**call, missing: None}]}) == {}
    assert installed._tile_queue_plans({**context, "mesh_levels": "cb", "render_calls": [call]}) == {}


@pytest.mark.parametrize("names", [("q8_words", "q8_main_groups"), ("queue_rows", "queue_counter")])
def test_installed_queue_and_q8_locals_never_rebind_a_parameter(tmp_path, installed, names):
    # Valid IR value names that equal the queue and q8 prologue locals.
    import ast
    from flagmega import ir as fm
    gemv = _gemv()
    gate_name, up_name = names

    def forward(builder):
        value = builder.input("value", fm.tensor_type("bfloat16", (1, 5120)), id="value")
        gate = gemv._packed(builder, gate_name, "IQ4_XS", 4096, 5120)
        up = gemv._packed(builder, up_name, "IQ4_XS", 4096, 5120)
        inputs, output = _glu_node(builder, gemv, value, "", 4096, 5120, gate=gate, up=up)
        builder.function("main", (value, *inputs), (output, ))

    path = _artifact(gemv, tmp_path, "names", _module_with(forward), "amd-gfx1201")
    source = (path / "generated_kernels.py").read_text()
    assert "queue_counter" in source
    function = next(node for node in ast.walk(ast.parse(source))
                    if isinstance(node, ast.FunctionDef) and node.name.endswith("_glu"))
    parameters = {argument.arg for argument in function.args.args}
    bound = {target.id for node in ast.walk(function)
             for target in (node.targets if isinstance(node, ast.Assign) else
                            [node.target] if isinstance(node, (ast.For, ast.AnnAssign)) else [])
             if isinstance(target, ast.Name)}
    assert {gate_name, up_name} <= parameters
    assert not bound & parameters, sorted(bound & parameters)
