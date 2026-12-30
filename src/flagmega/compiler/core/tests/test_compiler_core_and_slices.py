# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for compiler core infrastructure vs. vertical op/model slices."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from flagmega.compiler.core.codegen.categories import (
    KERNEL_FAMILY_CATEGORIES,
    OP_CATEGORY_SET,
    KernelFamilyRegistry,
)
from flagmega.compiler.core.codegen.triton.lowering import _is_vectorizable_semantic_op
from flagmega.compiler.core.evaluator.providers import default_evaluate_registry
from flagmega.compiler.core.evaluator.providers.registry import (
    _REGISTERED_EVALUATORS,
    register_evaluator,
    registered_evaluators,
)
from flagmega.compiler.core.importer import importer_registry
from flagmega.compiler.core.passes.distributed.policy import FttDistributionPolicy
from flagmega.compiler.core.passes.distributed.providers.registry import registered_distributed_providers
from flagmega.compiler.core.passes.distributed.search.candidates import DistributedCandidateProviderRegistry
from flagmega.ir import Placement
from flagmega.compiler.ops import ensure_distributed_providers_loaded, iter_evaluator_modules
from flagmega.ir.ops.core import OpDefinition, definitions, get_definition


def test_op_traits_drive_distribution_and_vectorization_without_central_tables():
    by_strategy = {
        strategy: {op.op_name for op in definitions() if op.distribution_strategy == strategy}
        for strategy in ("type_inference", "broadcast")
    }
    assert {"nn.rms_norm", "nn.paged_attention", "nn.softmax", "math.silu", "tensors.cast"} <= by_strategy["type_inference"]
    assert {"nn.moe_route", "nn.moe_combine", "nn.rope", "nn.layer_norm", "nn.grouped_matmul"} <= by_strategy["broadcast"]

    vectorizable = {op.op_name for op in definitions() if op.vectorizable_semantic}
    assert {"math.add", "math.mul", "math.silu", "tensors.cast", "nn.rms_norm"} <= vectorizable
    for op_name in vectorizable:
        assert _is_vectorizable_semantic_op(op_name) is True
    assert _is_vectorizable_semantic_op("nn.paged_attention") is False
    assert _is_vectorizable_semantic_op("unknown.nonexistent") is False


def test_ops_slice_auto_discovers_evaluators_and_distributed_providers():
    modules = iter_evaluator_modules()
    module_names = {mod.__name__ for mod in modules}
    assert {
        "flagmega.compiler.ops.attention.evaluate",
        "flagmega.compiler.ops.conv.evaluate",
        "flagmega.compiler.ops.elementwise.evaluate",
        "flagmega.compiler.ops.embedding.evaluate",
        "flagmega.compiler.ops.moe.evaluate",
        "flagmega.compiler.ops.norm.evaluate",
        "flagmega.compiler.ops.recurrent.evaluate",
        "flagmega.compiler.ops.sampling.evaluate",
        "flagmega.compiler.ops.tensor.evaluate",
    } <= module_names

    for op_name in ("nn.rms_norm", "nn.softmax", "nn.embedding", "nn.paged_attention", "nn.greedy_sample"):
        assert default_evaluate_registry.supports_op(op_name), op_name
        assert op_name in registered_evaluators(), op_name

    # Verify @register_evaluator decorator registers cleanly and rejects duplicate handlers.
    @register_evaluator("nn._test_custom_op")
    def _dummy_eval(cls, node, arguments, context):
        return None

    try:
        assert registered_evaluators()["nn._test_custom_op"] is _dummy_eval
        with pytest.raises(ValueError, match="already registered"):
            @register_evaluator("nn._test_custom_op")
            def _duplicate_eval(cls, node, arguments, context):
                return None
    finally:
        _REGISTERED_EVALUATORS.pop("nn._test_custom_op", None)

    ensure_distributed_providers_loaded()
    provider_names = {cls.__name__ for cls in registered_distributed_providers()}
    assert {
        "BinaryCandidateProvider",
        "EmbeddingCandidateProvider",
        "MatMulCandidateProvider",
        "GdnConvolutionCandidateProvider",
        "GdnRecurrentCandidateProvider",
        "GreedySampleCandidateProvider",
    } <= provider_names

    registry = DistributedCandidateProviderRegistry()
    FttDistributionPolicy((Placement(hierarchy=(1,), name="x", hierarchy_levels="b"),)).register_candidate_providers(
        registry,
    )
    assert len(registry._providers) >= 10


def test_models_slice_auto_discovers_builtin_importers():
    names = {spec.name for spec in importer_registry.specs}
    assert {
        "llama3",
        "qwen3",
        "qwen3.5",
        "qwen3.5_moe",
        "qwen4",
        "qwen4_moe",
        "glm5_moe",
        "dflash",
        "dflash2",
        "minicpm5_moe",
    } <= names


def test_kernel_family_registry_auto_discovers_and_allows_extension():
    assert "dense_matmul" in KERNEL_FAMILY_CATEGORIES
    assert KERNEL_FAMILY_CATEGORIES["dense_matmul"] == "matmul"
    assert KERNEL_FAMILY_CATEGORIES["rms_norm"] == "norm"
    assert KERNEL_FAMILY_CATEGORIES["ragged_paged_attention"] == "attention"
    assert set(KERNEL_FAMILY_CATEGORIES.values()) <= OP_CATEGORY_SET

    registry = KernelFamilyRegistry()
    registry.register("_test_dynamic_family", "elementwise")
    assert registry["_test_dynamic_family"] == "elementwise"


def test_custom_op_definition_defaults_have_neutral_traits():
    assert OpDefinition.distribution_strategy is None
    assert OpDefinition.vectorizable_semantic is False
    assert get_definition("nn.rms_norm").distribution_strategy == "type_inference"


def test_core_evaluators_fusion_matchers_triton_providers_and_targets_auto_discover():
    from flagmega.compiler.core.codegen.triton.families.microkernel import default_triton_microkernel_registry
    from flagmega.compiler.core.codegen.triton.families.selection import default_triton_candidate_registry
    from flagmega.compiler.core.rewrite.engine.fusion_registry import registered_fusion_matchers
    from flagmega.compiler.ops import ensure_fusion_matchers_loaded
    from flagmega.compiler.targets import target_names

    # Core IR namespaces are registered via @register_evaluator (no legacy HANDLERS dicts).
    for op_name in ("builtin.fused_region", "math.add", "tensors.cast", "shapes.dim_as_tensor", "tir.buffer_view"):
        assert op_name in registered_evaluators(), op_name

    # Fusion matchers auto-discover across ops/fused/.
    ensure_fusion_matchers_loaded()
    matcher_names = {spec.name for spec in registered_fusion_matchers()}
    assert {
        "FuseConvEpilogue",
        "FuseNormRope",
        "FuseSwiGLU",
        "FusePairedGLU",
        "FuseGatedResidualAdd",
        "FuseGatedResidualNorm",
    } <= matcher_names

    # Triton candidate and microkernel providers auto-discover across families/.
    cand_registry = default_triton_candidate_registry()
    assert len(cand_registry.providers) >= 15
    assert {"nn.rms_norm", "nn.paged_attention", "math.matmul", "builtin.fused_region"} <= cand_registry.op_names

    mk_registry = default_triton_microkernel_registry()
    assert mk_registry.provider_for("nn.rotary_embedding") is not None
    assert mk_registry.provider_for("nn.update_paged_attention_kv_cache") is not None

    # All built-in hardware targets auto-discover via @register_builtin_target.
    names = set(target_names())
    assert {"nvidia-sm90", "nvidia-sm120", "amd-gfx1201", "ascend-910", "hexagon-v81", "cpu-aarch64"} <= names

    # All built-in Triton family call encoders auto-discover via @register_builtin_family_encoder.
    from flagmega.compiler.core.codegen.triton.programs import call_render_registry as kcr

    assert len(kcr._FAMILY_ENCODERS) >= 50
    assert {"rms_norm", "swiglu", "norm_rope", "dense_matmul", "ragged_paged_attention"} <= set(kcr._FAMILY_ENCODERS)


def _run_fresh_python(code: str) -> None:
    repo_root = Path(__file__).resolve().parents[5]
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    src_path = str(repo_root / "src")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing_pp}" if existing_pp else src_path
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Fresh subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


@pytest.mark.parametrize(
    "snippet",
    [
        (
            "import flagmega.compiler.ops.attention.evaluate; "
            "from flagmega.compiler.core.evaluator.providers import default_evaluate_registry; "
            "assert default_evaluate_registry.supports_op('nn.paged_attention'); "
            "assert default_evaluate_registry.supports_op('nn.rms_norm')"
        ),
        (
            "import flagmega.compiler.ops.attention.evaluate_sparse; "
            "from flagmega.compiler.core.evaluator.providers import default_evaluate_registry; "
            "assert default_evaluate_registry.supports_op('nn.sparse_index_select')"
        ),
        (
            "import flagmega.compiler.ops.tensor.evaluate; "
            "from flagmega.ir.ops.core import get_evaluation_helper; "
            "from flagmega.compiler.core.evaluator.providers.registry import weight_transform; "
            "assert callable(get_evaluation_helper('quantize_int8_blocks')); "
            "assert callable(weight_transform('int8'))"
        ),
        (
            "import flagmega.compiler.core.evaluator; "
            "from flagmega.ir.ops.core import get_evaluation_helper; "
            "from flagmega.compiler.core.evaluator.providers.registry import registered_evaluators; "
            "assert callable(get_evaluation_helper('reference_torch')); "
            "assert 'builtin.fused_region' in registered_evaluators()"
        ),
    ],
    ids=[
        "attention_evaluate_first",
        "attention_evaluate_sparse_first",
        "quantized_evaluate_first",
        "evaluator_core_helper_and_registry_cold_lookup",
    ],
)
def test_evaluator_cold_import_orders_in_fresh_subprocesses(snippet: str):
    _run_fresh_python(snippet)


@pytest.mark.parametrize(
    "snippet",
    [
        (
            "import flagmega.compiler.models.qwen4_moe; "
            "from flagmega.compiler.core.importer import importer_registry; "
            "from flagmega.compiler.core.importer.core.registry import ("
            "    gguf_architecture_adapter, identify_checkpoint_component"
            "); "
            "assert len(importer_registry.specs) >= 13; "
            "assert gguf_architecture_adapter('qwen4exp') is not None; "
            "assert callable(identify_checkpoint_component)"
        ),
        (
            "from flagmega.compiler.core.importer import importer_registry; "
            "from flagmega.compiler.core.importer.core.registry import gguf_architecture_adapter; "
            "assert len(importer_registry.specs) >= 13; "
            "assert gguf_architecture_adapter('qwen4exp') is not None"
        ),
    ],
    ids=["model_first_startup", "importer_first_startup"],
)
def test_model_first_and_importer_first_startup_in_fresh_subprocesses(snippet: str):
    _run_fresh_python(snippet)


def test_kernel_family_registry_conflict_is_order_independent(tmp_path: Path):
    template = tmp_path / "triton" / "kernels" / "matmul" / "demo_matmul" / "kernel.py.jinja"
    template.parent.mkdir(parents=True)
    template.write_text("# demo template\n", encoding="utf-8")

    before_lookup = KernelFamilyRegistry(codegen_root=tmp_path, include_builtin_declarations=False)
    with pytest.raises(ValueError, match="already registered|conflicts"):
        before_lookup.register("demo_matmul", "attention")

    after_lookup = KernelFamilyRegistry(codegen_root=tmp_path, include_builtin_declarations=False)
    assert after_lookup["demo_matmul"] == "matmul"
    with pytest.raises(ValueError, match="already registered|conflicts"):
        after_lookup.register("demo_matmul", "attention")

    # Built-in declarations are populated independently of template directory layout.
    from flagmega.compiler.core.codegen.categories import (
        _DECLARED_KERNEL_FAMILIES,
        register_declared_kernel_family,
    )
    from flagmega.compiler.core.codegen.triton.programs import call_render_registry as _  # noqa: F401

    assert KERNEL_FAMILY_CATEGORIES.declared_category("dense_matmul") == "matmul"
    assert KERNEL_FAMILY_CATEGORIES.declared_category("rms_norm") == "norm"
    assert KERNEL_FAMILY_CATEGORIES.declared_category("tensor_transform") == "tensor"

    # A late declaration cannot be silently overwritten in an already-warm registry.
    warm = KernelFamilyRegistry(codegen_root=tmp_path, include_builtin_declarations=True)
    assert warm["demo_matmul"] == "matmul"
    try:
        register_declared_kernel_family("_late_declared_family", "matmul")
        assert warm["_late_declared_family"] == "matmul"
        with pytest.raises(ValueError, match="already registered|conflicts"):
            warm.register("_late_declared_family", "attention")
    finally:
        _DECLARED_KERNEL_FAMILIES.pop("_late_declared_family", None)


def test_ops_triton_jit_kernels_are_lazy_and_multiphase_native_call_renders():
    from jinja2 import DictLoader, Environment

    from flagmega.compiler.core.codegen.triton import templates as triton_templates
    from flagmega.compiler.core.codegen.triton.synthesizer import native_call_recipe
    from flagmega.compiler.ops import ensure_triton_op_codegen_loaded

    loaded = ensure_triton_op_codegen_loaded()
    assert not any(".codegen.triton.kernels." in mod.__name__ for mod in loaded)

    recipe = native_call_recipe(
        "demo_op",
        "sm120_demo",
        "flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.sm120.fused_decode",
        phases={"prep": "gqa_decode_fused_single_row", "advance": "gqa_advance_seq_kernel"},
        header="demo_op/sm120_demo platform=nvidia architecture=sm120",
    )
    body = (Path(triton_templates.__file__).resolve().parent / "families/templates/native_call.py.jinja").read_text(
        encoding="utf-8",
    )
    env = Environment(
        loader=DictLoader({"entry.py.jinja": recipe.source(), "families/templates/native_call.py.jinja": body}),
        extensions=["jinja2.ext.do"],
    )
    env.globals["require_codegen"] = triton_templates._require_codegen
    env.filters["py_literal"] = repr
    rendered = env.get_template("entry.py.jinja").render(
        render_calls=[
            {
                "family": "demo_op",
                "variant": "sm120_demo",
                "symbol": "k_prep",
                "signature": "a, b",
                "native_phase": "prep",
                "phase_arguments": {"prep": ("a", "b")},
            },
            {
                "family": "demo_op",
                "variant": "sm120_demo",
                "symbol": "k_adv",
                "signature": "s",
                "native_phase": "advance",
                "phase_arguments": {"advance": ("s", "1")},
                "phase_guards": {"advance": "True"},
            },
        ],
    )
    assert (
        "from flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.sm120.fused_decode "
        "import gqa_decode_fused_single_row as _prep_gqa_decode_fused_single_row"
    ) in rendered
    assert "_prep_gqa_decode_fused_single_row(a, b)" in rendered
    assert "if True:\n        _advance_gqa_advance_seq_kernel(s, 1)" in rendered
