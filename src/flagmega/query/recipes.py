# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Curated change recipes with examples from the FlagMega checkout."""

from __future__ import annotations

from copy import deepcopy

_SOURCE = "src/flagmega/"
_TRITON = "codegen/triton/"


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
        (_SOURCE + "evaluator/providers/nn/<category>.py", "evaluator", _SOURCE + "evaluator/providers/nn/norm.py",
         "Register the evaluator for the same op id and preserve its numerical contract."),
        (_SOURCE + "ir/functional.pyi", "stubs", _SOURCE + "ir/functional.pyi",
         "Regenerate functional and pattern stubs with python scripts/generate_op_stubs.py --write."),
    ), "tests/ir/ops/nn tests/evaluator"),
    _recipe("add-microkernel", "Add a microkernel", "Register a selectable implementation and its rendering path.", (
        (_SOURCE + _TRITON + "microkernels/<category>/platforms/<vendor>/<arch>/<name>.py", "microkernel",
         _SOURCE + _TRITON + "microkernels/matmul/platforms/nvidia/sm120/contiguous.py",
         "Declare capability, layout, and launch requirements and register the provider."),
        (_SOURCE + _TRITON + "catalogs/platforms/<vendor>/<arch>.py", "catalog",
         _SOURCE + _TRITON + "catalogs/platforms/nvidia/sm120.py", "Expose the implementation for the target."),
        (_SOURCE + _TRITON + "kernels/<category>/<family>/<variant>.py.jinja", "template",
         _SOURCE + _TRITON + "kernels/norm/rms_norm/local.py.jinja", "Add the template under its registered family."),
    ), "tests/codegen/triton/microkernels tests/features/backends/test_triton_backend.py"),
    _recipe("add-target", "Add a target", "Register compiler and runtime support for a target.", (
        (_SOURCE + "targets/<vendor>/<arch>.toml", "hardware profile", _SOURCE + "targets/nvidia/sm120.toml",
         "Declare [compute] (including max_blocks_per_unit), [[memory]], [calibration], and [[schedule_rules]]."),
        (_SOURCE + "targets/<vendor>/<arch>/target.py", "target", _SOURCE + "targets/nvidia/sm120/target.py",
         "Provide a machine and capability, bind the policies, and add the class to targets/__init__.py."),
        (_SOURCE + _TRITON + "catalogs/platforms/<vendor>/<arch>.py", "catalog",
         _SOURCE + _TRITON + "catalogs/platforms/nvidia/sm120.py", "Register the target catalog with the backend."),
        (_SOURCE + "runtime/hal/<vendor>/hal.py", "hal", _SOURCE + "runtime/hal/nvidia/hal.py",
         "Use the vendor HAL or register a new implementation in runtime/hal/__init__.py."),
    ), "tests/targets tests/architecture/test_devices.py"),
    _recipe("add-quant-format", "Add a quantization format", "Define packed data and add a checked lowering.", (
        (_SOURCE + "abi/formats/<format>/contract.py", "format contract",
         _SOURCE + "abi/formats/iq4_xs_q8_1/contract.py", "Describe packing, storage, and numerical requirements."),
        ("specs/quant_formats.toml", "quantization encoding", "specs/quant_formats.toml",
         "Declare logical block geometry, code packing, and scales. Regenerate the encoding table."),
        (_SOURCE + _TRITON + "traits/quant_dequant.py", "dequantization trait",
         _SOURCE + _TRITON + "traits/quant_dequant.py",
         "Generate the packed loads and verify the decoding contract."),
    ), "tests/ir/test_quantized_type_and_fused_region.py"),
    _recipe("add-pass", "Add a pipeline pass", "Implement a transform and wire it into a stage boundary.", (
        (_SOURCE + "passes/graph/<category>/<verb>_<name>.py", "pass",
         _SOURCE + "passes/graph/tensor/fuse_regions.py", "Implement an independently testable transform."),
        (_SOURCE + "stages.py", "stage", _SOURCE + "stages.py",
         "Declare input and output states and add the stage in passes/core/pipeline.py when it runs by default."),
    ), "tests/passes/test_target_independent_decomposition.py tests/cli/test_cli_topology_and_stage_options.py"),
    _recipe("add-importer", "Add a model importer", "Register model detection and build typed IR for the checkpoint.", (
        (_SOURCE + "importer/models/<model>/importer.py", "importer",
         _SOURCE + "importer/models/llama3/importer.py",
         "Build IR and bind checkpoint weights at the import boundary."),
        (_SOURCE + "importer/core/model.py", "registration", _SOURCE + "importer/core/model.py",
         "Register architecture and model-type aliases and reuse the existing checkpoint format readers."),
    ), "tests/importer/test_registry.py tests/importer/llama3/test_llama3_importer.py"),
)}


def query_recipe(task: str | None = None) -> dict:
    """Return the recipe index or a fresh copy of a named recipe."""
    if task is None:
        return {"recipes": [{field: recipe[field] for field in ("id", "title", "summary")}
                            for recipe in _RECIPES.values()]}
    if task not in _RECIPES:
        raise ValueError(f"Unknown recipe {task!r}; choose from {', '.join(_RECIPES)}.")
    return deepcopy(_RECIPES[task])
