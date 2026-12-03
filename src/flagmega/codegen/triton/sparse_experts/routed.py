# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Candidate and physical call contract for the six r000 program cuts."""

from math import prod

from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.errors import CodegenError
from flagmega.ir.ops.nn.routed_experts import ENCODING_IDS, PACKET_PROFILE, ROUTED_STAGES, expert_extent

SCHEMA = "flagmega.routed-expert-program/r000-v1"
JIT_MODULE = "flagmega.codegen.triton.sparse_experts.routed_kernels"
NATIVE_FAMILIES = {op.removeprefix("nn."): stage for op, stage in ROUTED_STAGES.items()}

# Variant, device function, grid (None for the layer-dependent gather).
PROGRAMS = {
    "routed_experts_hidden_q8": ("cuda_q8_v1", "hidden_q8_cuda_v1", (16, 1, 1)),
    "routed_experts_gather": ("mapped_simt_v1", "gather_mapped_experts", None),
    "routed_experts_gate_up": ("dp4a_q8_v1", "routed_project", (128, 8, 2)),
    "routed_experts_swiglu_q8": ("cuda_q8_v1", "swiglu_q8_cuda_v1", (4, 8, 1)),
    "routed_experts_down": ("dp4a_q8_v1", "routed_project", (512, 8, 1)),
    "routed_experts_combine": ("ordered_fp32_v1", "routed_combine", (16, 1, 1)),
}
PROJECTIONS = {
    "routed_experts_gate_up": ("gate_weight_encoding", ("IQ3_S", "IQ4_XS")),
    "routed_experts_down": ("down_weight_encoding", ("IQ4_XS", "Q6_K")),
}


def implementations():
    for family, (variant, _, _) in PROGRAMS.items():
        encodings = PROJECTIONS[family][1] if family in PROJECTIONS else (None,)
        for encoding in encodings:
            suffix = f".{encoding.lower()}" if encoding else ""
            parameters = {"q8_profile": PACKET_PROFILE, "num_warps": 4, "enable_fp_fusion": False}
            if encoding:
                parameters["weight_encoding"] = encoding
            yield TritonImplementation(
                f"tir.{family}.{variant}{suffix}", family, variant, parameters, {"encoding": encoding},
                facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0},
            )


def encoding_for(family, attrs):
    return attrs[PROJECTIONS[family][0]] if family in PROJECTIONS else None


def _validate(raw):
    family = raw["family"]
    stage = NATIVE_FAMILIES[family]
    attrs = stage.normalize_attrs(raw["semantic_attrs"])
    variant, _, _ = PROGRAMS[family]
    encoding = encoding_for(family, attrs)
    parameters = raw["parameters"]
    if (raw["semantic_op"] != stage.op_name or raw["variant"] != variant
            or raw["execution_kind"] != "local_shard"
            or parameters.get("q8_profile") != PACKET_PROFILE
            or parameters.get("weight_encoding") != encoding
            or parameters.get("num_warps") != 4 or parameters.get("enable_fp_fusion") is not False):
        raise CodegenError(f"{family} requires its versioned r000 SM120 candidate.")
    inputs = [(parameter.name, spec) for parameter, spec in zip(stage.input_parameters, stage.operands, strict=True)]
    _validate_group(raw["inputs"], inputs)
    _validate_group(raw["outputs"], [("result", stage.result_spec)])
    if raw.get("workspaces"):
        raise CodegenError(f"{family} has no private workspaces.")


def _validate_group(bindings, specs):
    if tuple(arg["formal"] for arg in bindings) != tuple(name for name, _ in specs):
        raise CodegenError("Routed experts require the ordered native formals.")
    for arg, (name, (dtype, expected, alignment)) in zip(bindings, specs, strict=True):
        if len(arg.get("buffers", ())) != 1:
            raise CodegenError(f"Routed expert formal {name} requires one buffer.")
        binding, = arg["buffers"]
        abi = binding["abi"]
        shape = tuple(abi["local_capacity_shape"])
        if expected is None and len(shape) == 1 and type(shape[0]) is int and shape[0] > 0:
            expected = shape
        if (shape != expected or tuple(abi["logical_shape"]) != shape
                or tuple(str(d) for d in abi["active_shape_expressions"]) != tuple(map(str, shape))
                or abi["scalar_dtype"] != dtype.value or abi["scalar_itemsize"] != dtype.itemsize
                or abi.get("scalar_lane_count") != 1 or abi.get("scalar_lane_shape")
                or tuple(abi["scalar_storage_strides"]) != tuple(prod(shape[i + 1:]) for i in range(len(shape)))
                or abi.get("owner_count", 1) != 1 or abi.get("component_stride_scalar_elements", 0)
                or abi.get("pool_scope_stride_bytes", 0) or abi.get("memory_sharing_scope", "chip") != "chip"
                or "view_byte_offset" in abi or binding.get("address_arguments")
                or abi.get("alignment_bytes", 0) < alignment or abi["alignment_bytes"] % alignment
                or abi.get("pool_byte_offset", 0) % alignment):
            raise CodegenError(f"Invalid routed expert physical ABI for {name}.")


def _encode(raw):
    from flagmega.codegen.triton.kernel_call_renderers import _pointer

    family = raw["family"]
    _, entry, grid = PROGRAMS[family]
    attrs = raw["semantic_attrs"]
    pointers = [_pointer(binding) for arg in raw["inputs"] for binding in arg["buffers"]]
    pointers.append(_pointer(raw["outputs"][0]["buffers"][0]))
    constants = {}
    if "layer_id" in attrs:
        constants["LAYER"] = attrs["layer_id"]
    if grid is None:
        grid = ((expert_extent(attrs["layer_id"]) + 4095) // 4096, 8, 1)
    if family in PROJECTIONS:
        gate_up = family == "routed_experts_gate_up"
        if not gate_up:
            pointers.insert(-1, "None")
        constants.update(GATE_UP=gate_up, FORMAT=ENCODING_IDS[encoding_for(family, attrs)])
    return {"schema": SCHEMA, "jit_module": JIT_MODULE, "jit_entry": entry,
            "pointers": pointers, "constexprs": constants, "routed_grid": list(grid)}


def register():
    from flagmega.codegen.triton.kernel_call_renderers import register_family_encoder

    for family in NATIVE_FAMILIES:
        register_family_encoder(family, _encode, schema=SCHEMA, validate_raw=_validate)
