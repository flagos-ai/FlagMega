# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Curated change recipes with examples from the FlagMega checkout."""

from __future__ import annotations

from copy import deepcopy

_SOURCE = "src/flagmega/"
_COMPILER = _SOURCE + "compiler/"
_TRITON = "compiler/core/codegen/triton/"


def _recipe(task: str, title: str, summary: str, steps: tuple, tests: str) -> dict:
    return {
        "id": task, "title": title, "summary": summary,
        "steps": [dict(step=index, path_pattern=pattern, role=role, example=example, notes=notes)
                  for index, (pattern, role, example, notes) in enumerate(steps, 1)],
        "verify_commands": [f"python -m pytest {tests} -q", "flagmega lint --json",
                            "python scripts/generate_op_stubs.py --check"],
    }


_RECIPES = {recipe["id"]: recipe for recipe in (
    _recipe("add-op", "Add an operator", "Define, evaluate, and test an IR operator.", (
        (_SOURCE + "ir/ops/nn/<category>/<name>.py", "op", _SOURCE + "ir/ops/nn/norm/rms_norm.py",
         "Declare the op id, inputs, attributes, and result type with @op_definition."),
        (_COMPILER + "ops/<category>/evaluate.py", "evaluator", _COMPILER + "ops/norm/evaluate.py",
         "Decorate handlers with @register_evaluator('nn.<op>'); compiler/ops/ discovers evaluate.py automatically."),
        (_SOURCE + "ir/functional.pyi", "stubs", _SOURCE + "ir/functional.pyi",
         "Regenerate functional and pattern stubs with python scripts/generate_op_stubs.py --write."),
    ), "src/flagmega/ir/ops/tests/nn src/flagmega/compiler/core/evaluator/tests"),
    _recipe("add-microkernel", "Add a microkernel", "Register a selectable implementation and its rendering path.", (
        (_COMPILER + "ops/<category>/codegen/catalog.toml", "op catalog",
         _COMPILER + "ops/norm/codegen/catalog.toml",
         "Declare portable [[implementations]] / [[shared_templates]] under the operator slice."),
        (_COMPILER + "ops/<category>/codegen/platforms/<vendor>/<arch>.toml", "hardware implementations",
         _COMPILER + "ops/matmul/codegen/platforms/nvidia/sm120.toml",
         "Declare target-specific [[implementations]] capabilities and [[schedule_rules]] tiles/warps."),
        (_COMPILER + "ops/<category>/codegen/triton/kernels/platforms/<vendor>/<arch>/<name>.py", "jit-kernel",
         _COMPILER + "ops/attention/codegen/triton/kernels/platforms/nvidia/sm120/fused_decode.py",
         "Prefer pure Python @triton.jit kernels wired via native_call; use templates/*.py.jinja only for codegen."),
        (_COMPILER + "ops/<category>/codegen/triton/templates/<family>/<variant>.py.jinja", "template",
         _COMPILER + "ops/norm/codegen/triton/templates/rms_norm/portable.py.jinja",
         "Add a Jinja template (and optional platforms/<vendor>/<arch>/ specialization) for structural codegen."),
    ), "tests/features/backends/test_triton_backend.py"),
    _recipe("add-target", "Add a target", "Register compiler and runtime support for a target.", (
        (_COMPILER + "targets/<vendor>/<arch>.toml", "hardware profile", _COMPILER + "targets/nvidia/sm120.toml",
         "Declare [compute], [[memory]], [calibration], [catalog], [[implementations]], and [[schedule_rules]]."),
        (_COMPILER + "targets/<vendor>/<arch>/target.py", "target", _COMPILER + "targets/nvidia/sm120/target.py",
         "Provide a machine and capability, bind the policies, and add the class to compiler/targets/__init__.py."),
        (_SOURCE + "runtime/hal/<vendor>/hal.py", "hal", _SOURCE + "runtime/hal/nvidia/hal.py",
         "Use the vendor HAL or register a new implementation in runtime/hal/__init__.py."),
    ), "src/flagmega/compiler/core/targets/tests tests/architecture/test_devices.py"),
    _recipe("add-quant-format", "Add a quantization format", "Define packed data and add a checked lowering.", (
        (_SOURCE + "abi/formats/<format>/contract.py", "format contract",
         _SOURCE + "abi/formats/iq4_xs_q8_1/contract.py", "Describe packing, storage, and numerical requirements."),
        ("specs/quant_formats.toml", "quantization encoding", "specs/quant_formats.toml",
         "Declare logical block geometry, code packing, and scales. Regenerate the encoding table."),
        (_SOURCE + _TRITON + "traits/quant_dequant.py", "dequantization trait",
         _SOURCE + _TRITON + "traits/quant_dequant.py",
         "Generate the packed loads and verify the decoding contract."),
    ), "src/flagmega/ir/core/tests/test_quantized_type_and_fused_region.py"),
    _recipe("add-pass", "Add a pipeline pass", "Implement a transform and wire it into a stage boundary.", (
        (_COMPILER + "ops/fused/<verb>_<name>.py", "pass",
         _COMPILER + "ops/fused/fuse_regions.py", "Implement an independently testable transform."),
        (_COMPILER + "core/stages.py", "stage", _COMPILER + "core/stages.py",
         "Declare input/output states and register the stage in "
         "compiler/core/passes/core/pipeline.py when enabled by default."),
    ),
        "src/flagmega/compiler/core/passes/core/tests/test_target_independent_decomposition.py "
        "tests/integration/cli/test_cli_topology_and_stage_options.py",
    ),
    _recipe("add-importer", "Add a model importer", "Register model detection and build typed IR for the checkpoint.", (
        (_COMPILER + "models/<model>/importer.py", "importer",
         _COMPILER + "models/llama3/importer.py",
         "Build IR and bind checkpoint weights at the import boundary."),
        (_COMPILER + "models/<model>/__init__.py", "registration", _COMPILER + "models/llama3/__init__.py",
         "Expose register_importers(registry); compiler/models/ discovers model slices automatically."),
    ),
        "src/flagmega/compiler/core/importer/tests/test_registry.py "
        "src/flagmega/compiler/models/llama3/tests/test_llama3_importer.py",
    ),
)}


def query_recipe(task: str | None = None) -> dict:
    """Return the recipe index or a fresh copy of a named recipe."""
    if task is None:
        return {"recipes": [{field: recipe[field] for field in ("id", "title", "summary")}
                            for recipe in _RECIPES.values()]}
    if task not in _RECIPES:
        raise ValueError(f"Unknown recipe {task!r}; choose from {', '.join(_RECIPES)}.")
    return deepcopy(_RECIPES[task])
