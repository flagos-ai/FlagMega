# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks verifying all 14 MR100 MMA libraries are generated from FlagMega Jinja templates."""

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import jinja2
import pytest

_ROOT = Path(__file__).resolve().parents[2]
_EXAMPLE = _ROOT / "examples/04-qwen4-35b-a3b/iluvatar-mr100-w4a16"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

_EXPECTED_EXPORTS: dict[str, tuple[str, ...]] = {
    "dense_mma": ("fm_dense", "fm_hcdown", "fm_extra", "fm_unpack_tiled16_inplace"),
    "moe_mma": ("fm_group", "fm_gate", "fm_gate_direct", "fm_down", "fm_down_bf16", "fm_pack_q4_0"),
    "compact_gemv_mma": ("q4_compact_gemv", "q4_compact_gemv_b2", "q4_bf16_gemv_mma", "q4_compact_verify"),
    "shared_mma": ("fm_shared_gate", "fm_shared_down"),
    "decmoe_packed": (
        "fm_dec_gate",
        "fm_dec_down",
        "fm_dec_down_sum",
        "fm_dec_gate_b2",
        "fm_dec_down_sum_b2",
        "fm_dec_down_sum_fp32",
        "fm_dec_down_sum_b2_fp32",
        "fm_dec_shared_down_b2",
        "fm_pack_q4_0_inplace",
    ),
    "qsa_prefill_mma": ("q4_qsa_required_scratch_bytes", "q4_qsa_launch_scratch_8h"),
    "score_flash": ("q4_score_flash",),
    "gdn_prefill_mma": ("q4_gdn_scratch_bytes", "q4_gdn_prefill_dev_offsets"),
    "prefill_turbo": (
        "fm_pf_embedding",
        "fm_pf_kv_write",
        "fm_pf_gdn_conv",
        "fm_pf_router_mma",
        "fm_pf_qsa_indices",
        "fm_pf_qsa_slice_q",
        "fm_pf_moe_routed_sum_bf16",
        "fm_pf_shared_gate_copy",
        "fm_pf_moe_combine_hc_add",
    ),
    "decfuse_mma": (
        "q4_df_hc_rmsnorm",
        "q4_df_hc_rmsnorm_b2",
        "q4_df_hc_post_add_norm",
        "q4_df_hc_post_add_norm_b2",
        "q4_df_moe_shared_gate_copy_b2",
        "q4_df_moe_combine_hc_add_b2",
        "q4_df_dec_gdn_conv_b2",
        "q4_df_dec_kv_write_b2",
        "q4_df_qsa_idx_q_norm_rope_b2",
        "q4_df_qsa_k_norm_rope_write_b2",
        "q4_df_qsa_q_slice_norm_rope_b2",
        "q4_df_qsa_gate_mul_b2",
        "q4_df_uses_rowmajor_hc",
        "q4_df_hc_up_mix4_b2",
        "q4_df_hcdown_w8_b2",
    ),
    "decfast_mma": (
        "q4_argmax_f32",
        "q4_router_gemv_f32",
        "q4_router_gemv_f32_b2",
        "q4_router_topk8",
        "q4_router_topk8_b2",
        "q4_qsa_idx_score",
        "q4_qsa_idx_score_b2",
    ),
    "hc_prefill_mma": ("q4_hc_group_rmsnorm", "q4_hc_sigmoid_mix4", "q4_hc_sigmoid_mix4_dual"),
    "decgdn": ("q4_decgdn_scratch_bytes_for_cfg", "q4_decgdn_decode", "q4_decgdn_decode_b2"),
    "rope": ("fm_rope",),
}


@pytest.fixture
def mma_builder():
    spec = importlib.util.spec_from_file_location("build_mr100_mma", _EXAMPLE / "build_mr100_mma.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_all_mma_templates_render_deterministically(mma_builder):
    assert mma_builder.default_repo_root() == _ROOT
    assert len(mma_builder.MMA_TEMPLATE_SPECS) == 14
    for spec in mma_builder.MMA_TEMPLATE_SPECS:
        tpl_path = _ROOT / spec.template_rel
        assert tpl_path.is_file(), f"Missing Jinja template: {tpl_path}"
        assert tpl_path.name.endswith(".cu.jinja")
        assert "src/flagmega/codegen/triton/kernels/" in str(spec.template_rel)
        assert "/platforms/iluvatar/mr100/" in spec.template_rel.as_posix()
        code = mma_builder.render_mma_target(_ROOT, spec)
        assert code == mma_builder.render_mma_target(_ROOT, spec)
        assert "{{" not in code and "{%" not in code
        assert str(_ROOT) not in code
        assert 'extern "C"' in code, f"{spec.name} missing extern C block"
        for sym in _EXPECTED_EXPORTS[spec.name]:
            pattern = re.compile(rf"\b{re.escape(sym)}\s*\(")
            assert pattern.search(code), f"{spec.name} missing exported function definition {sym}(...)"


def test_build_reuse_is_bound_to_inputs(mma_builder, tmp_path):
    spec = mma_builder.MMA_TEMPLATE_SPECS[0]
    src = mma_builder.render_mma_target(_ROOT, spec)
    so_path = tmp_path / spec.so_name
    so_path.write_bytes(b"fake-elf-binary-v1")
    flags = ("clang++", "-O3")
    rec = mma_builder.compute_build_input_record(
        _ROOT, spec, src, compiler_flags=flags, compiler_version="clang 19.0"
    )
    manifest = {
        "schema": mma_builder.BUILD_INPUTS_SCHEMA,
        "targets": {spec.name: {**rec, "so_sha256": mma_builder.sha256_file(so_path)}},
    }
    assert mma_builder.can_reuse_built_library(tmp_path, rec, manifest) is True
    for key, bad_val in (
        ("template_sha256", "0" * 64),
        ("context_sha256", "0" * 64),
        ("rendered_cu_sha256", "0" * 64),
        ("compiler_flags", ["clang++", "-O2"]),
        ("compiler_version", "clang 20.0"),
    ):
        assert mma_builder.can_reuse_built_library(tmp_path, dict(rec, **{key: bad_val}), manifest) is False
    so_path.write_bytes(b"corrupted-same-size!")
    assert mma_builder.can_reuse_built_library(tmp_path, rec, manifest) is False
    # Corrupt build_inputs.json must raise RuntimeError rather than silently reusing
    bad_manifest = tmp_path / "build_inputs.json"
    bad_manifest.write_text("{not-json", encoding="utf-8")
    with pytest.raises(RuntimeError):
        mma_builder.load_build_manifest(bad_manifest)


def test_no_raw_handwritten_cu_assets():
    for rel in (
        "src/flagmega/codegen/triton/assets/cuda/iluvatar/ivcore11/mma",
        "src/flagmega/codegen/triton/assets/cuda/iluvatar/ivcore11/groups",
    ):
        asset_dir = _ROOT / rel
        assert not asset_dir.exists(), f"Raw non-Jinja CUDA asset directory should not exist: {asset_dir}"


def test_strict_undefined_rejects_empty_context(mma_builder):
    for spec in mma_builder.MMA_TEMPLATE_SPECS:
        with pytest.raises(jinja2.UndefinedError):
            mma_builder.render_template_file(_ROOT / spec.template_rel, {})


@pytest.mark.parametrize(
    ("name", "key", "bad_value"),
    [
        ("dense_mma", "m_total", 1024),
        ("moe_mma", "num_experts", 128),
        ("compact_gemv_mma", "group_size", 64),
        ("shared_mma", "m_prefill", 512),
        ("decmoe_packed", "q4_bytes", 16),
        ("qsa_prefill_mma", "head_dim", 128),
        ("score_flash", "splits", 16),
        ("gdn_prefill_mma", "chunk_size", 32),
        ("prefill_turbo", "vocab_size", 32000),
        ("decfuse_mma", "wave_size", 32),
        ("decfast_mma", "wave_size", 32),
        ("hc_prefill_mma", "num_streams", 2),
        ("decgdn", "num_value_heads", 16),
        ("rope", "rotary_dim", 32),
    ],
)
def test_reject_invalid_mma_contract(mma_builder, name, key, bad_value):
    spec = next(s for s in mma_builder.MMA_TEMPLATE_SPECS if s.name == name)
    bad_ctx = dict(mma_builder.MMA_CONTEXTS[name])
    bad_ctx[key] = bad_value
    with pytest.raises(ValueError):
        mma_builder.render_mma_target(_ROOT, spec, bad_ctx)










def test_run_b2_input_guards(tmp_path: Path):
    run_b2_mod = _load_module("mr100_run_b2_guard_test", _EXAMPLE / "run_b2.py")
    artifact = tmp_path / "art"
    artifact.mkdir()
    lib_dir = tmp_path / "libs"
    lib_dir.mkdir()
    ids0 = tmp_path / "ids0.txt"
    ids1 = tmp_path / "ids1.txt"
    ids0.write_text("1 2 3\n", encoding="utf-8")
    ids1.write_text("4 5 6\n", encoding="utf-8")
    args = argparse.Namespace(artifact=artifact, lib_dir=lib_dir, ids_0=ids0, ids_1=ids1)

    with pytest.raises(FileNotFoundError, match="Missing artifact manifest"):
        run_b2_mod._validate_b2_inputs(args)

    (artifact / "artifact.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported artifact.json SHA256"):
        run_b2_mod._validate_b2_inputs(args)


def test_pack_compact_w8a16_rejects_overlap_and_accepts_artifact_flag(tmp_path: Path):
    pack_mod = _load_module("mr100_pack_guard_test", _EXAMPLE / "pack_compact_w8a16.py")
    model_dir = tmp_path / "model"
    art_dir = tmp_path / "artifact"
    model_dir.mkdir()
    art_dir.mkdir()
    with pytest.raises(ValueError, match="must not overlap"):
        pack_mod._check_non_overlapping(art_dir / "nested", (model_dir, art_dir))


def test_mr100_benchmark_figure_reproducible_lf_provenance():
    from flagmega.optimize.render.workspace import render, validate

    render_mod = _load_module("mr100_render_fig_test", _EXAMPLE / "figures" / "render_figures.py")
    bench = json.loads((_EXAMPLE / "benchmark" / "mr100-qwen4-w4a16-bench.json").read_text(encoding="utf-8"))
    src = render_mod.build_decode_figure_source(bench)
    src_path = _EXAMPLE / "figures" / "sources" / "mr100-qwen4-throughput.json"
    assert json.loads(src_path.read_text(encoding="utf-8")) == src
    validate(src, src_path)
    expected_svg = render(src).replace("\r\n", "\n")
    actual_svg = (_EXAMPLE / "figures" / "mr100-qwen4-throughput.svg").read_bytes()
    assert b"\r\n" not in actual_svg
    assert actual_svg.decode("utf-8") == expected_svg




@pytest.mark.parametrize(
    ("option", "requires"),
    [
        ("mr100_mma", "--mr100-tuned-lib"),
        ("mr100_strict_fp32_moe", "--mr100-mma"),
        ("mr100_extra_libs_dir", "--mr100-tuned-lib"),
    ],
)
def test_native_options_cannot_silently_use_the_default_path(option, requires):
    run = _load_module("mr100_missing_tuned", _EXAMPLE / "run.py")
    args = argparse.Namespace(mr100_prefill_lib=None)
    setattr(args, option, True)
    with pytest.raises(ValueError, match=requires):
        run._native_prefill_context(args)


def test_benchmark_logs_match_published_runs():
    directory = _EXAMPLE / "benchmark"
    summary = json.loads((directory / "mr100-qwen4-w4a16-bench.json").read_text())
    for case, info in summary["raw_logs"].items():
        raw = (directory / info["path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == info["sha256"]
        records = [json.loads(line) for line in raw.splitlines()]
        for record, published in zip(records, summary["runs"][case], strict=True):
            if case == "b2_pair":
                assert all(record["finite_logits"])
                assert record["tg_tok_s"] == published["tg_tok_s"]
                assert len(record["decode_step_ms"]) == 1023
                assert record["stats"]["eager_steps"] == 0
                assert record["stats"]["graph_replays"] == 1023 * (record["run"] + 1)
                for index, standalone in enumerate(("b1_4096", "b1_reading32")):
                    ids = record[f"tokens_{index}"]
                    assert len(ids) == 1024
                    assert hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest() == record[f"sha_{index}"]
                    assert record[f"sha_{index}"] == summary["runs"][standalone][0]["sha256"]
                continue
            assert record["finite_logits"]
            assert len(record["prompt_tokens"]) == 4096
            assert len(record["decode_step_ms"]) == published["decode_tokens"]
            assert record["decode_tokens_per_second"] == published["decode_tokens_per_second"]
            encoded = ",".join(map(str, record["token_ids"])).encode()
            assert hashlib.sha256(encoded).hexdigest() == published["sha256"]






def test_b2_reference_requires_exact_tokens(tmp_path):
    mod = _load_module("mr100_ref_test", _EXAMPLE / "run_b2.py")
    ref = tmp_path / "prompt-1.json"
    with pytest.raises(FileNotFoundError):
        mod._load_reference(ref, 2)
    ref.write_text('{"output_ids":[4,5]}', encoding="utf-8")
    expected = mod._load_reference(ref, 2)
    assert mod._check_reference(0, [4, 5], expected) == 2
    with pytest.raises(ValueError, match="length"):
        mod._load_reference(ref, 3)
    for tokens in ([4], [4, 6], [4, 5, 6]):
        with pytest.raises(ValueError, match="sequence 0"):
            mod._check_reference(0, tokens, expected)


def test_b2_output_protects_inputs(tmp_path):
    mod = _load_module("mr100_output_test", _EXAMPLE / "run_b2.py")
    art, lib = tmp_path / "art", tmp_path / "lib"
    art.mkdir()
    lib.mkdir()
    ids = tmp_path / "prompt.jsonl"
    ids.write_text("1 2", encoding="utf-8")
    alias = tmp_path / "alias.jsonl"
    alias.symlink_to(ids)
    args = argparse.Namespace(artifact=art, lib_dir=lib, ids_0=ids, ids_1=ids, ref_dir=None, tokenizer=None)
    for dest in (ids, alias, art / "artifact.json", lib / "tuned.so", lib / "compact_w8a16.bin"):
        args.jsonl_out = dest
        with pytest.raises(ValueError):
            mod._validate_output(args)
    args.jsonl_out = lib / "result.jsonl"
    mod._validate_output(args)
    assert ids.read_text(encoding="utf-8") == "1 2"












def test_b2_accepts_standalone_logs_and_catalog_has_no_unmatched_baseline(tmp_path):
    mod = _load_module("mr100_tracked_refs", _EXAMPLE / "run_b2.py")
    for name in ("4096", "reading32"):
        ref = tmp_path / f"{name}-1.json"
        ref.write_text((_EXAMPLE / "benchmark" / f"b1_{name}.jsonl").read_text().splitlines()[0])
        assert mod._load_reference(ref, 1024) == json.loads(ref.read_text())["token_ids"]
    assert json.loads((_EXAMPLE / "model.json").read_text())["performance"]["baseline"] is None
