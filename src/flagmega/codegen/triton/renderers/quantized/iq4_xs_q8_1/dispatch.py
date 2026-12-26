# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dispatch IQ4 Q8 encoders and validate their launch options."""

from collections.abc import Mapping

from flagmega.codegen.triton.renderers.common import register_family_encoder
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.projection import (
    FAMILIES,
    SCHEMA,
    VARIANT,
    materialize,
    validate_raw,
)
from flagmega.errors import CodegenError


def register():
    """Called by graph's normal bootstrap; identical registration is harmless."""
    for family in FAMILIES:
        register_family_encoder(family, _dispatch, schema=SCHEMA, validate_raw=_dispatch_validate)


def _dispatch_validate(raw):
    if raw.get("variant") in ("iq4_q8_glu_wpr_v1", "iq4_q8_glu_wpr_m_v1", "q8_prepare_w8_v1"):
        from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.glu_wpr import validate_raw as check

        return check(raw)
    from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import mlp_down as down

    if raw.get("variant") in down.ALL_VARIANTS:
        return down.validate_raw(raw)
    if raw.get("variant") in ("warp_row_v1", "warp_row_m_v1"):
        from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.warp_row import validate_raw as check

        return check(raw)
    if raw.get("variant") in ("lm_head_warp_row_v1", "lm_head_warp_row_m_v1"):
        from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.lm_head import validate_raw as check

        return check(raw)
    return validate_raw(raw)


def _dispatch(raw):
    if raw.get("variant") in ("iq4_q8_glu_wpr_v1", "iq4_q8_glu_wpr_m_v1", "q8_prepare_w8_v1"):
        from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.glu_wpr import materialize as encode

        return encode(raw)
    from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import mlp_down as down

    if raw.get("variant") in down.ALL_VARIANTS:
        return down.materialize(raw)
    if raw.get("variant") in ("warp_row_v1", "warp_row_m_v1"):
        from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.warp_row import materialize as encode

        return encode(raw)
    if raw.get("variant") in ("lm_head_warp_row_v1", "lm_head_warp_row_m_v1"):
        from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.lm_head import materialize as encode

        return encode(raw)
    return materialize(raw)


def q8_program_options(selected, launch):
    """Propagate validated family options into the normal runtime spec."""
    from flagmega.dialects.quantized.iq4_xs_q8_1.ops.common import OPS

    calls = [c for c in selected if c.get("family") in OPS.values()]
    if not calls:
        return
    options, expected_keys = _validate_q8_program_options(selected, launch, calls)

    call = calls[0]
    if _verify_warp_row_program_options(options, launch, calls, call):
        return
    if calls[0].get("variant") == VARIANT:
        constants = calls[0].get("constexprs", {})
        rows = constants.get("ROWS", 1)
        if type(rows) is int and 1 < rows <= 5 and "MODE" in constants:
            budget = 80 if constants["MODE"] == 1 or constants["K"] == 17408 else 56
            if options["maxnreg"] != budget or type(launch.get("maxnreg")) is not int or budget > launch["maxnreg"]:
                raise CodegenError(
                    "Multirow Q8 register budget exceeds TIR upper bound or differs from qualified budget."
                )
            launch["maxnreg"] = budget
    options = _verify_native_row_program_options(calls, launch, expected_keys, call, options)
    for key in ("num_warps", "maxnreg", "enable_static_shared"):
        if key not in launch or type(launch[key]) is not type(options[key]) or launch[key] != options[key]:
            raise CodegenError(f"Q8 program option differs from selected call: {key}.")
    launch["compile_options"] = dict(options)


def _verify_warp_row_program_options(options, launch, calls, call):
    if call.get("variant") in ("iq4_q8_glu_wpr_v1", "iq4_q8_glu_wpr_m_v1", "q8_prepare_w8_v1"):
        from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import glu_wpr as wpr

        expected = wpr.materialize(call)
        mapping = wpr.recipe(call["family"], call["semantic_attrs"], rows=wpr.token_rows(call)).to_data()
        if (
            any(
                call.get(key) != expected[key]
                for key in ("grid", "jit_entry", "jit_module", "constexprs", "logical_static_shared_bytes")
            )
            or options != expected["compile_options"]
            or tuple(launch.get("grid", ())) != tuple(expected["grid"])
            or launch.get("launch_recipe") != mapping
            or launch.get("num_warps") != options["num_warps"]
            or launch.get("maxnreg") != options["maxnreg"]
            or launch.get("enable_static_shared") is not False
        ):
            raise CodegenError("Warp-per-row Q8 launch recipe differs from the qualified schedule.")
        launch["compile_options"] = dict(options)
        return True
    if call.get("variant") == "warp_row_m_v1":
        from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import warp_row as warp_row

        expected = warp_row.materialize(call)
        if (
            any(
                call.get(key) != expected[key]
                for key in ("grid", "jit_entry", "jit_module", "constexprs", "logical_static_shared_bytes")
            )
            or options != expected["compile_options"]
            or launch.get("grid") != expected["grid"]
            or launch.get("launch_recipe") != call["parameters"]["task_mapping"]
            or call.get("dynamic_shared_bytes") != 0
        ):
            raise CodegenError("warp_row_m_v1 ordinary launch recipe mismatch.")
    if calls[0].get("variant") == "warp_row_v1":
        from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.warp_row import JIT_MODULE, PTX_OPTIONS
        from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

        call = calls[0]
        c = call["constexprs"]
        prepare = call["family"] == "q8_1_prepare"
        work, tile = (
            (c.get("ROWS", 1) * (c["K"] // 32), c["NUM_WARPS"])
            if prepare
            else (c["N"], c["ROWS_PER_WARP"] * c["NUM_WARPS"])
        )
        recipe = TaskLaunchRecipe(work, tile, "ordinary")
        grid = list(recipe.grid_upper_bound)
        if (
            call["jit_module"] != JIT_MODULE
            or call["jit_entry"] != ("q8_prepare_warp_row" if prepare else "iq4_q8_gemv_warp_row")
            or call["grid"] != grid
            or launch.get("grid") != grid
            or launch.get("launch_recipe") != recipe.to_data()
            or options["num_warps"] != c["NUM_WARPS"]
            or options["num_ctas"] != 1
            or options["num_stages"] != 1
            or options["enable_fp_fusion"]
            or options["enable_static_shared"]
            or options["ptx_options"] != PTX_OPTIONS
            or call["logical_static_shared_bytes"] != 0
            or call["dynamic_shared_bytes"] != 0
        ):
            raise CodegenError("warp_row_v1 ordinary launch recipe mismatch.")
    if calls[0].get("variant") == "lm_head_warp_row_v1":
        call = calls[0]
        from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.lm_head import (
            JIT_ENTRY,
            JIT_MODULE,
            compile_options,
        )

        if (
            call["jit_module"] != JIT_MODULE
            or call["jit_entry"] != JIT_ENTRY
            or call["grid"] != launch.get("grid")
            or call["logical_static_shared_bytes"] != 0
            or call["dynamic_shared_bytes"] != 0
            or options != compile_options(call["constexprs"]["NUM_WARPS"], options["maxnreg"])
        ):
            raise CodegenError("Warp-row LM-head launch/compile recipe mismatch.")
    if calls[0].get("variant") == "lm_head_warp_row_m_v1":
        from dataclasses import replace

        from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.lm_head import (
            JIT_MODULE,
            MULTIROW_CONFIG,
            task_mapping,
        )
        from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

        call = calls[0]
        c = call["constexprs"]
        config = replace(MULTIROW_CONFIG, warps=options["num_warps"], registers=options["maxnreg"])
        recipe = task_mapping(c["N"], config.warps, variant=call["variant"])
        grid = list(TaskLaunchRecipe.from_data(recipe).grid_upper_bound)
        if (
            call["jit_module"] != JIT_MODULE
            or call["jit_entry"] != config.jit_entry
            or not 2 <= c["ROWS"] <= 6
            or c["MODE"] != 0
            or c != {"N": c["N"], "K": c["K"], "ROWS": c["ROWS"], "MODE": 0, **config.constexprs()}
            or call["grid"] != grid
            or launch.get("grid") != grid
            or launch.get("launch_recipe") != recipe
            or launch.get("num_warps") != config.warps
            or launch.get("maxnreg") != config.registers
            or launch.get("enable_static_shared") is not bool(config.shared_bytes)
            or call["logical_static_shared_bytes"] != config.shared_bytes
            or call["dynamic_shared_bytes"] != 0
            or options != config.options()
        ):
            raise CodegenError("Multi-row LM-head launch/compile recipe mismatch.")

    return False


def _verify_native_row_program_options(calls, launch, expected_keys, call, options):
    from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import mlp_down as down

    if call.get("variant") in down.ALL_VARIANTS:
        family = call["family"]
        rows = call.get("constexprs", {}).get("ROWS", 1)
        params = down.parameters(family, rows)
        mapping = down.recipe(family, rows)
        entry, constants = down.kernel_entry(family, rows)
        if (
            call["variant"] != down.variant_for(family, rows)
            or call.get("jit_entry") != entry
            or call.get("constexprs") != constants
            or call.get("grid") != list(mapping.grid_upper_bound)
            or launch.get("grid") != list(mapping.grid_upper_bound)
            or launch.get("launch_recipe") != mapping.to_data()
            or call.get("logical_static_shared_bytes") != down.static_shared_bytes(family, rows)
            or any(options[key] != params[key] for key in expected_keys)
        ):
            raise CodegenError("SM120 MLP down launch/compile recipe mismatch.")
        budgets = down.DOWN_BUDGETS if rows == 1 else down.DOWN_MULTIROW_BUDGETS
        if family == "iq4_q8_projection" and launch.get("maxnreg") in budgets:
            options = {**options, "maxnreg": launch["maxnreg"]}
    return options


def _validate_q8_program_options(selected, launch, calls):
    if (
        len(selected) != 1
        or len(calls) != 1
        or launch.get("program_kind") != "ordinary"
    ):
        raise CodegenError("Q8 requires one independent ordinary call per program.")
    options = calls[0].get("compile_options")
    expected_keys = {
        "num_warps",
        "num_ctas",
        "num_stages",
        "maxnreg",
        "enable_fp_fusion",
        "enable_static_shared",
        "ptx_options",
    }
    if not isinstance(options, Mapping) or set(options) != expected_keys:
        raise CodegenError("Q8 checked compile options missing from native call.")
    return options, expected_keys
