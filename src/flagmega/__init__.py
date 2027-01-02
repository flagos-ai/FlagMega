# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagMega: an editable, staged model compiler for FlagTree."""

from flagmega._version import __version__


def _bootstrap_builtin_package_conventions() -> None:
    from flagmega.hosting.package_conventions import register_builtin_package_conventions
    from flagmega.ir.core.verify import register_retired_metadata_key

    register_builtin_package_conventions()
    register_retired_metadata_key("r004_native_model_request")


def _load_source_package_services():
    from flagmega.compiler.core.codegen.triton.programs.source_services import builtin_source_services

    return builtin_source_services()


def _load_codegen_backend_registry():
    from flagmega.hosting import default_compiler_host

    return default_compiler_host().codegen_backends


from flagmega.contracts.codegen import register_codegen_loaders as _register_codegen_loaders

_register_codegen_loaders(source_package=_load_source_package_services, backend_registry=_load_codegen_backend_registry)


def _resolve_target(target_name):
    from flagmega.compiler.targets import get_target

    return get_target(target_name)


def _load_target_implementation_catalog(target_name):
    from flagmega.compiler.targets import get_target, target_names

    # Bootstrap failures belong to the target configuration and must remain
    # visible to callers. The public registry listing distinguishes an
    # unknown name without catching errors from target construction or lookup.
    if target_name not in target_names():
        return None
    return get_target(target_name).implementation_catalog("triton")


from flagmega.contracts.target import (
    register_target_implementation_catalog_loader as _register_target_implementation_catalog_loader,
)
from flagmega.contracts.target import (
    register_target_resolver as _register_target_resolver,
)

_register_target_implementation_catalog_loader(_load_target_implementation_catalog)
_register_target_resolver(_resolve_target)


def _load_capability_snapshot(architecture):
    from flagmega.hosting.compiler_host import builtin_capability_snapshot

    return builtin_capability_snapshot(architecture)


from flagmega.contracts.codegen import register_capability_snapshot_loader as _register_capability_snapshot_loader

_register_capability_snapshot_loader(_load_capability_snapshot)


def _load_tir_backend_services():
    from flagmega.hosting.compiler_host import builtin_tir_backend_services

    return builtin_tir_backend_services()


from flagmega.contracts.tir_backend import register_default_tir_backend as _register_default_tir_backend

_register_default_tir_backend(_load_tir_backend_services)


def _bootstrap_builtin_launch_recipes() -> None:
    from flagmega.abi.formats.iq4_xs_q8_1.launch_recipes import register_iq4_q8_launch_recipes

    register_iq4_q8_launch_recipes()


from flagmega.ir.schemas.launch_recipe import (
    register_launch_recipe_bootstrapper as _register_launch_recipe_bootstrapper,
)

_register_launch_recipe_bootstrapper(_bootstrap_builtin_launch_recipes)


def _reciprocal_fp8_quantize(*args, **kwargs):
    from flagmega.compiler.core.evaluator.math_ref.fp_emulation.platforms.nvidia.sm90.quantization import (
        sm90_bf16_quantize,
    )

    return sm90_bf16_quantize(*args, **kwargs)


def _pack_physical(*args, **kwargs):
    from flagmega.abi.states.tensor_pack import pack_physical

    return pack_physical(*args, **kwargs)


def _unpack_physical(*args, **kwargs):
    from flagmega.abi.states.tensor_pack import unpack_physical

    return unpack_physical(*args, **kwargs)


from flagmega.ir.ops.core import register_evaluation_helper as _register_evaluation_helper

_register_evaluation_helper("reciprocal_fp8_quantize", _reciprocal_fp8_quantize)
_register_evaluation_helper("pack_physical", _pack_physical)
_register_evaluation_helper("unpack_physical", _unpack_physical)

def _load_reference_evaluator() -> None:
    from flagmega.compiler.core.evaluator.providers import (
        default_evaluate_registry,
        ensure_builtin_evaluators_loaded,
    )
    from flagmega.ir.ops.core import set_evaluate_dispatcher

    ensure_builtin_evaluators_loaded()
    set_evaluate_dispatcher(default_evaluate_registry)


def _load_constant_materializer():
    from flagmega.compiler.core.evaluator.materializer import EvaluatorConstantMaterializer

    return EvaluatorConstantMaterializer()


from flagmega.contracts.evaluator import (
    register_constant_materializer_loader as _register_constant_materializer_loader,
)

_register_constant_materializer_loader(_load_constant_materializer)


from flagmega.ir.ops.core import register_evaluator_loader as _register_evaluator_loader

_register_evaluator_loader(_load_reference_evaluator)


from flagmega.ir import (
    SCHEDULE_GEOMETRY_SCHEMA,
    STAGED_TASK_LAUNCH_SCHEMA,
    IRBuilder,
    IRModule,
    ScheduleGeometry,
    StagedTaskLaunchRecipe,
    emit_module,
    load_module,
    verify_module,
)


def _load_default_runtime_host():
    from flagmega.hosting.runtime_host import default_runtime_host

    return default_runtime_host()


from flagmega.contracts.runtime import register_runtime_host_loader as _register_runtime_host_loader

_register_runtime_host_loader(_load_default_runtime_host)


_LAZY_EXPORTS = {
    "CompileOptions": "flagmega.compiler.core.options",
    "CompileResult": "flagmega.compiler",
    "Compiler": "flagmega.compiler",
    "DumpFlags": "flagmega.compiler.core.diagnostics",
    "RunOptions": "flagmega.compiler.core.options",
    "load": "flagmega.runtime",
    "load_artifact": "flagmega.artifacts",
    "write_artifact": "flagmega.artifacts",
}


def __getattr__(name):
    from importlib import import_module

    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def _plan_buffers(module, **options):
    from flagmega.compiler.core.passes.tir.bufferize import plan_buffers

    return plan_buffers(module, **options)


from flagmega.ir.tir import register_buffer_planner as _register_buffer_planner

_register_buffer_planner(_plan_buffers)


__all__ = [
    "CompileOptions",
    "CompileResult",
    "Compiler",
    "DumpFlags",
    "IRBuilder",
    "IRModule",
    "RunOptions",
    "SCHEDULE_GEOMETRY_SCHEMA",
    "STAGED_TASK_LAUNCH_SCHEMA",
    "ScheduleGeometry",
    "StagedTaskLaunchRecipe",
    "__version__",
    "emit_module",
    "load",
    "load_artifact",
    "load_module",
    "verify_module",
    "write_artifact",
]



def _lower_native_program(module, function, request):
    from flagmega.compiler.core.passes.tir.lowering.lower_transfer_pipeline_regions import native_program_function

    return native_program_function(module, function, request)


from flagmega.contracts.codegen import register_native_program_lowerer as _register_native_program_lowerer

_register_native_program_lowerer(_lower_native_program)


_bootstrap_builtin_package_conventions()
