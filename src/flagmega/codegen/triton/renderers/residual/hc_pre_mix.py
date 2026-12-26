# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton hc pre mix."""

from math import prod

from flagmega.abi.programs.prefill_projection import hc8_collapse_prefill_tile
from flagmega.codegen.triton.renderers.common import (
    _buffer,
    _logical_dimensions,
    _parameter,
    _pointer,
    _static_shape,
    dense_row_abi,
    dense_token_abi,
    verify_q8_planes,
)
from flagmega.errors import CodegenError
from flagmega.ir import ceil_div
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T
from flagmega.ir.types.dim_expr import dim_min, is_bounded_rows


def _norm_weight_stride(weight, tokens, packed):
    weight_abi = weight["abi"]
    weight_shape = _static_shape(weight_abi, "logical_shape")
    weight_elements = prod(weight_shape)
    strides = tuple(prod(weight_shape[i + 1:]) for i in range(len(weight_shape)))
    valid_weight_sizes = {packed}
    if isinstance(tokens, int):
        valid_weight_sizes.add(tokens * packed)
    if (weight_elements not in valid_weight_sizes
            or _static_shape(weight_abi, "local_capacity_shape") != weight_shape
            or tuple(weight_abi["scalar_storage_strides"]) != strides
            or weight_abi["scalar_dtype"] not in ("float32", "bfloat16")):
        raise CodegenError("HcPreNorm requires dense packed normalization weights.")
    return 0 if weight_elements == packed else packed


def _sm120_hc8_up_collapse_call(raw):
    attrs = raw["semantic_attrs"]
    norm = _buffer(raw, "inputs", "norm_x")
    head = _buffer(raw, "inputs", "head")
    weight = _buffer(raw, "inputs", "up_weight")
    scale = _buffer(raw, "inputs", "up_scale")
    capture_tap = attrs.get("capture_tap", False)
    q8_index = raw["parameters"].get("verify_q8_output")
    result = _buffer(raw, "outputs", "result_0" if capture_tap or q8_index is not None else "result")
    norm_dtype = norm["abi"]["scalar_dtype"]
    if norm_dtype not in ("float32", "bfloat16"):
        raise CodegenError("SM120 HC8 up-collapse requires FP32 or BF16 norm_x.")
    tokens, *features = dense_token_abi(norm["abi"], norm_dtype)
    packed = prod(features)
    reconstruct = any(item["formal"] == "reconstruction" for item in raw["inputs"])
    packed_rank = raw["parameters"].get("hc8_packed_value_k")
    head_tokens, head_width = dense_token_abi(head["abi"], "uint8" if packed_rank else "float32")
    rank = packed_rank or head_width
    if packed_rank and head_width != rank + rank // 8:
        raise CodegenError("Packed HC head requires a scale for every 32 codes.")
    width = packed // attrs["hc_count"]
    if (head_tokens != tokens or rank % 32
            or dense_token_abi(result["abi"], attrs.get("output_dtype", "float32")) != (tokens, width)
            or dense_row_abi(weight["abi"], "uint8") != (packed, rank)
            or dense_row_abi(scale["abi"], "float16") != (packed, rank // 32)):
        raise CodegenError("SM120 HC8 up-collapse requires matched dense rows and block-32 INT8 up weights.")
    tile_m = int(raw["parameters"]["tile_m"])
    tile_n = int(raw["parameters"]["tile_n"])
    wide_prefill = raw["parameters"].get("hc8_wide_prefill", False)
    normalization = {}
    if reconstruct:
        inverse = _buffer(raw, "inputs", "reconstruction")
        affine = _buffer(raw, "inputs", "reconstruction_1")
        if (norm_dtype != "bfloat16" or not wide_prefill or raw["parameters"].get("hc8_verify_m8")
                or dense_token_abi(inverse["abi"], "float32") != (tokens, attrs["hc_count"])):
            raise CodegenError("HC8 reconstruction requires BF16 prefill streams and dense FP32 inverse RMS.")
        normalization = {
            "inv_rms": _pointer(inverse), "norm_weight": _pointer(affine),
            "norm_weight_stride": _norm_weight_stride(affine, tokens, packed),
            "weight_bias": attrs.get("weight_bias", 0.0),
        }
    elif len(features) != 1:
        raise CodegenError("SM120 HC8 up-collapse requires a norm_x matrix.")
    wide_reconstruction_tile = raw["parameters"].get("hc8_wide_reconstruction_tile", False)
    if wide_reconstruction_tile:
        if not (wide_prefill and reconstruct and packed_rank == 256 and width == 2048):
            raise CodegenError("SM120 wide HC8 reconstruction requires packed 256-element heads.")
        tile_m, tile_n = 64, 32
    elif wide_prefill:
        tile_m, tile_n = hc8_collapse_prefill_tile(reconstruct)
    block_k = 64 if rank % 64 == 0 else 32
    if capture_tap:
        tap = _buffer(raw, "outputs", "result_1")
        window = attrs.get("tap_window")
        dims = _logical_dimensions(norm["abi"])
        expected_rows = dim_min(dims[0], window) if window else dims[0]
        tap_dims = _logical_dimensions(tap["abi"])
        if (tap_dims[0] != expected_rows or dense_token_abi(tap["abi"], "bfloat16")[1:] != (width,)
                or (window and raw["parameters"].get("hc8_verify_m8"))):
            raise CodegenError("SM120 HC8 tap must match the mixed output width and requested row window.")
    verify = {}
    if raw["parameters"].get("hc8_verify_m8"):
        token_dim = _logical_dimensions(norm["abi"])[0]
        if ((width, rank, attrs["hc_count"]) != (2048, 256, 4)
                or not is_bounded_rows(token_dim, max_rows=MAX_SMALL_T)):
            raise CodegenError("SM120 HC8 verification requires bounded rows and four streams of width 2048.")
        # Retain the workspace bindings from existing bufferized checkpoints.
        tile_n = raw["parameters"].get("verify_hc8_tile_n", 32)
        token_tile = raw["parameters"].get("verify_hc8_token_tile", 8)
        verify = {
            "hc8_verify_m8": True, "hc8_token_tile": token_tile, "hc8_groups": -(-token_dim.maximum // 8),
            "hc8_up_tc": raw["parameters"].get("verify_hc8_up_tc", False),
            "prefill_recipe": TaskLaunchRecipe(
                ceil_div(token_dim, 8) * (width // tile_n * (8 // token_tile)), 1, "ordinary",
            ).to_data(),
        }
        if q8_index is not None:
            verify.update(verify_q8_planes(_buffer(raw, "outputs", f"result_{q8_index}"), width))
    return {
        **attrs, "norm": _pointer(norm), "head": _pointer(head), "weight": _pointer(weight),
        "scale": _pointer(scale), "result": _pointer(result), "tokens": tokens, "packed": packed,
        "width": width, "rank": rank, "tile_m": tile_m, "tile_n": tile_n, "block_k": block_k,
        "tiles_n": (width + tile_n - 1) // tile_n, "hc8_wide_prefill": wide_prefill,
        "packed_head": bool(packed_rank),
        **normalization,
        **({"tap": _pointer(tap)} if capture_tap else {}),
        **verify,
    }


def _sm120_hc8_pre_mix_call(raw):
    attrs = raw["semantic_attrs"]
    rows = raw["parameters"]["hc8_pre_mix_rows"]
    has_residual = bool(_parameter(raw, "inputs", "residual")["buffers"])
    capture_tap = attrs["capture_tap"]
    streams = _buffer(raw, "inputs", "streams")
    active, _ = dense_token_abi(streams["abi"], "float32")
    token_dim = _logical_dimensions(streams["abi"])[0]
    capacity = token_dim.maximum
    groups = -(-capacity // 8)
    fields = [
        ("inputs", "streams", "float32", (active, 8192)),
        ("inputs", "down_weight", "uint8", (rows, 8192)),
        ("inputs", "down_scale", "float16", (rows, 256)),
        ("inputs", "up_weight", "uint8", (8192, 256)),
        ("inputs", "up_scale", "float16", (8192, 8)),
        ("workspaces", "mix_norm", "float32", (capacity, 8192)),
        ("workspaces", "mix_codes", "int32", (groups * 64, 256)),
        ("workspaces", "mix_scales", "float32", (groups * 256, 8)),
        ("workspaces", "mix_partials", "float32", (groups * 32, 260)),
        ("workspaces", "mix_head", "float32", (capacity, 256)),
    ]
    outputs = [("mixed", "float32", (active, 2048))]
    if capture_tap:
        outputs.append(("tap", "bfloat16", (active, 2048)))
    if rows == 260:
        outputs.append(("gates", "float32", (active, 4)))
    else:
        fields.append(("workspaces", "mix_gates", "float32", (capacity, 4)))
    if has_residual:
        fields.extend((("inputs", "residual", "float32", (active, 2048)),
                       ("inputs", "injection", "float32", (active, 4))))
        outputs.append(("updated", "float32", (active, 8192)))
    pointers = {}
    for group, name, dtype, shape in (
        *fields, *(("outputs", f"result_{i}", dtype, shape) for i, (_, dtype, shape) in enumerate(outputs)),
    ):
        binding = _buffer(raw, group, name)
        if dense_token_abi(binding["abi"], dtype) != shape:
            raise CodegenError("SM120 HC8 pre-mix requires dense projections, scratch and output rows.")
        pointers[name] = _pointer(binding)
    affine = _buffer(raw, "inputs", "norm_weight")
    abi = affine["abi"]
    shape = _static_shape(abi, "logical_shape")
    if (prod(shape) != 8192 or abi["scalar_dtype"] not in ("float32", "bfloat16")
            or _static_shape(abi, "local_capacity_shape") != shape
            or tuple(abi["scalar_storage_strides"]) != tuple(prod(shape[i + 1:]) for i in range(len(shape)))):
        raise CodegenError("SM120 HC8 pre-mix requires one dense normalization weight row.")
    for i, (name, _, _) in enumerate(outputs):
        pointers[name] = pointers.pop(f"result_{i}")
    pointers.setdefault("gates", pointers.get("mix_gates"))
    q8_index = raw["parameters"].get("verify_q8_output")
    if q8_index is not None:
        pointers.update(verify_q8_planes(_buffer(raw, "outputs", f"result_{q8_index}"), 2048))
    return {**attrs, **pointers, "affine": _pointer(affine), "hc8_pre_mix_rows": rows,
            "tokens": active, "hc8_groups": groups, "hc8_token_dim": token_dim,
            "tile_n": raw["parameters"].get("verify_hc8_tile_n", 32),
            "hc8_token_tile": raw["parameters"].get("verify_hc8_token_tile", 8),
            "hc8_up_tc": raw["parameters"].get("verify_hc8_up_tc", False),
            "hc8_packed_schedule": raw["parameters"].get("verify_hc8_packed_schedule", False)}


def expand_hc8_pre_mix(program, launch):
    from flagmega.abi.programs.prefill_projection import hc8_pre_mix_phases, hc8_pre_mix_recipes

    calls = program["render_calls"]
    if not any(call.get("hc8_pre_mix_rows") for call in calls):
        yield program, launch
        return
    if (len(calls) != 1 or len(program["entry_events"]) != 1 or program["device_functions"]
            or program["pipeline_schedule"] is not None or launch["requires_grid_wide_sync"]
            or "launch_recipe" not in launch):
        raise CodegenError("SM120 HC8 pre-mix requires an isolated kernel.")
    call, = calls
    parent = program["symbol"]
    phases = hc8_pre_mix_phases(
        call["hc8_pre_mix_rows"], call["tile_n"], call["hc8_token_tile"],
        packed_schedule=call["hc8_packed_schedule"], groups=call["hc8_groups"],
    )
    norm_recipe, down_recipe, collapse_recipe = hc8_pre_mix_recipes(
        call["hc8_token_dim"], call["hc8_pre_mix_rows"], call["tile_n"], call["hc8_token_tile"],
    )
    if call["hc8_token_dim"].is_fixed:
        down_recipe = None
    recipes = norm_recipe, down_recipe, collapse_recipe
    for (suffix, grid, warps, options), recipe in zip(phases, recipes, strict=True):
        grid = recipe.grid_upper_bound if recipe else grid
        geometry = {"symbol": parent + suffix, "grid": list(grid), "num_warps": warps}
        phase_launch = {**launch, **geometry}
        if recipe is None:
            phase_launch.pop("launch_recipe")
        else:
            phase_launch["launch_recipe"] = recipe.to_data()
        if suffix:
            phase_launch.pop("task_owner_partition", None)
        if options:
            phase_launch["compile_options"] = options
        yield ({**program, **geometry, "phased_parent": parent,
                "render_calls": [{**call, "hc8_mix_phase": suffix or "collapse",
                                  "hc8_flat_grid": suffix == "_hc8_down" and recipe is not None}]}, phase_launch)
