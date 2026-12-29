# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Resolve C++ argument types and validate supported bindings."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.abi.package.runtime_binding import runtime_dimension_arguments
from flagmega.errors import CodegenError
from flagmega.ir import IRModule, verify_buffer_plan
from flagmega.weight_quantization import INT8_WEIGHT_QUANTIZATION, int8_weight_buffers, uses_int8_weights


def _argument_types(
    descriptor: Mapping[str, object], module: IRModule
) -> dict[str, dict[str, object]]:
    """Resolve the C++ element type of every generated pointer parameter.

    A Triton kernel parameter arrives already typed: the JIT reads the dtype
    off the tensor for an external buffer, and a byte pool carries an explicit
    ``.to(tl.pointer_type(...))`` cast in the renderer's own pointer
    expressions. C++ has neither, so the element type has to come from
    somewhere -- and the only authority on it is the buffer plan.

    This reads it back out of the call and runtime ABIs: every buffer binding names the
    runtime argument it resolves against and the scalar dtype it views that
    argument with. Pooled storage keeps its byte-pointer parameter, because
    the renderer's cast already retypes it at each use. A non-pooled argument
    viewed through two different dtypes raises rather than picking one.

    An unresolved argument also raises. An earlier revision defaulted to
    ``unsigned char *``, which compiled cleanly and then read a bf16 buffer
    one byte at a time -- wrong results, no diagnostic. There is no safe
    default here, so there is none.
    """

    from flagmega.abi.package.call_abi import describe_local_buffer_abi
    from flagmega.abi.package.runtime_binding import describe_function_runtime_binding
    from flagmega.compiler.core.codegen.cpp.expressions import cpp_scalar_type
    from flagmega.ir import verify_buffer_plan

    byte_pointer = "unsigned char"
    resolved: dict[str, dict[str, object]] = dict(descriptor.get("native_argument_types", {}))

    def record(argument: str, abi: Mapping[str, object]) -> None:
        storage = str(abi.get("storage"))
        spelling = (
            byte_pointer
            if bool(abi.get("pooled", False))
            or storage in {"rdata", "workspace"}
            else cpp_scalar_type(str(abi.get("scalar_dtype")))
        )
        # A compile-time/runtime scalar is passed by value; every other
        # argument is a pointer into a buffer.
        entry = {"type": spelling, "pointer": storage != "scalar"}
        previous = resolved.setdefault(argument, entry)
        if previous != entry:
            raise CodegenError(
                f"Runtime argument {argument!r} is viewed as both "
                f"{previous} and {entry}; the C++ backend cannot give it one "
                "parameter type.",
                stage=module.stage,
            )

    # `render_calls` is every call in the package, from the entry and from each
    # reusable device function, with each buffer binding naming the formal of
    # its own enclosing function. Reading it covers device-function parameters
    # as well as entry parameters.
    for call in descriptor.get("render_calls", ()):
        # `parameters` holds the kernel's non-buffer template parameters; only
        # inputs and outputs carry buffer bindings.
        for group in (*call.get("inputs", ()), *call.get("outputs", ())):
            for buffer in group.get("buffers", ()):
                abi = buffer.get("abi")
                argument = buffer.get("runtime_argument")
                if isinstance(abi, Mapping) and isinstance(argument, str) and argument:
                    record(argument, abi)
    # A reference or bank field can enter only through a reusable function,
    # or remain an unused external parameter. Its typed physical buffer still
    # belongs to the runtime signature even when no kernel consumes it here.
    # Resolve those roots through the same binding/BufferPlan authority used
    # by source scheduling, without inventing a byte-pointer fallback.
    plan = verify_buffer_plan(module)
    root_binding = descriptor.get("runtime_binding")
    bindings = [root_binding if isinstance(root_binding, Mapping) else
                describe_function_runtime_binding(module)]
    bindings.extend(describe_function_runtime_binding(module, function_name=str(function["function"]))
                    for function in descriptor.get("device_functions", ()))
    for binding in bindings:
        resolved.update({name: {"type": "ftt::dim_t", "pointer": False}
                         for name in runtime_dimension_arguments(binding).values()})
        for value in binding.get("values", ()):
            argument, buffer_id = value.get("runtime_argument"), value.get("buffer")
            if isinstance(argument, str) and argument and buffer_id in plan.buffer_map:
                record(argument, describe_local_buffer_abi(plan.buffer_map[buffer_id], plan))
        for pool in binding.get("pools", ()):
            # Runtime pools are explicit byte allocations. Their scalar views
            # are supplied at each use, independently of any external dtype.
            if pool.get("storage") not in plan.memory_space_map:
                raise CodegenError("C++ runtime pool has no physical memory-space contract.", stage=module.stage)
            record(str(pool["name"]), {"storage": pool["storage"], "pooled": True})
    required = [
        *(str(name) for name in descriptor.get("signature_arguments", ())),
        *(
            str(name)
            for function in descriptor.get("device_functions", ())
            for name in function.get("signature_arguments", ())
        ),
    ]
    types: dict[str, dict[str, object]] = {}
    for name in required:
        if name not in resolved:
            raise CodegenError(
                f"C++ codegen cannot type argument {name!r}: no kernel call "
                "or runtime signature binds it to a physical buffer ABI.",
                stage=module.stage,
            )
        types[name] = resolved[name]
    return types


# (family, variant) pairs whose cpu-worker kernels decode int8 packed weights.
_INT8_WEIGHT_KERNELS = {
    ("dense_matmul", "packed_k_major_gemv"),
    ("dense_matmul", "packed_k_major_gemv_norm_stats"),
    ("dense_matmul_glu", "packed_k_major_gemv"),
    ("qkv_parallel_linear", "packed_fused_gemv"),
}


_INT8_WEIGHT_FORMALS = {
    "dense_matmul": (("weight_int8_scale_byte_offset", ("rhs",)),),
    "dense_matmul_glu": (
        ("gate_int8_scale_byte_offset", ("gate_weight",)),
        ("up_int8_scale_byte_offset", ("up_weight",)),
    ),
    "qkv_parallel_linear": (("weight_int8_scale_byte_offset", ("weight", "q_weight_qkv_fused")),),
}


def _mark_int8_weights(
    descriptor: Mapping[str, object], module: IRModule, worker_execution: bool
) -> str:
    """Bind each int8 packed weight to the worker kernel that decodes it.

    The kernels keep addressing int8 weights through the BF16
    ``k_major_n8_k16`` slot expression, so a call only needs to know that its
    weights are int8 and where the FP32 row scales start: the first byte after
    the int8 tiles, which is the first half of the buffer. Every packed weight
    a kernel reads must be decoded by that kernel, so anything the worker
    templates do not decode raises here instead of reading BF16 out of int8
    bytes.
    """


    if not uses_int8_weights(module):
        return "bf16"
    if not worker_execution:
        raise CodegenError(
            "int8 weights require the cpu-worker/v1 execution policy.", stage=module.stage
        )
    plan = verify_buffer_plan(module)
    decoded: set[str] = set()

    def mark(call: Mapping[str, object], binding: Mapping[str, object], name: str) -> None:
        abi = binding.get("abi")
        buffer_id = str(abi.get("buffer", "")) if isinstance(abi, Mapping) else ""
        buffer = plan.buffer_map.get(buffer_id)
        if buffer is None:
            raise CodegenError(
                f"int8 weight {buffer_id!r} has no physical buffer.", stage=module.stage
            )
        if (buffer.storage != "rdata" or abi.get("coordinate_space") != "canonical_global"
                or abi.get("owner_count", 1) != 1
                or abi.get("pool_scope_stride_bytes", 0)):
            raise CodegenError(
                f"int8 weight {buffer_id!r} must be a replicated canonical-global "
                "readonly buffer.", stage=module.stage,
            )
        call[name] = buffer.nbytes // 2
        decoded.add(buffer_id)

    for call in descriptor.get("render_calls", ()):
        family = str(call.get("family"))
        if (family, str(call.get("variant"))) not in _INT8_WEIGHT_KERNELS:
            continue
        local_m = call.get("local_m_capacity", call.get("local_m", 1))
        if int(local_m or 1) != 1:
            raise CodegenError(
                "int8 weights support single-token decode (local_m == 1) only.",
                stage=module.stage,
            )
        # The packed k-major layout always has a 16-element k run; the calls
        # leave `weight_k_lane` unset and the template macro defaults it.
        lane = call.get("weight_k_lane", call.get("k_lane", 16))
        if int(lane or 0) != 16:
            raise CodegenError(
                f"int8 packed weights require a 16-element k lane, got {lane!r}.",
                stage=module.stage,
            )
        call["weight_quantization"] = INT8_WEIGHT_QUANTIZATION
        if family == "qkv_parallel_linear":
            # The fused bank stacks the outputs as whole n-groups; one scale row
            # belongs to one logical row of the bank, eight rows per n-group.
            group_stride = int(call["weight_n_group_stride"])
            if group_stride % 128:
                raise CodegenError(
                    "int8 fused QKV weights require 128-scalar n-groups.",
                    stage=module.stage,
                )
            call["weight_scale_group_rows"] = group_stride // 128 * int(call["n_lane"])
        for name, formals in _INT8_WEIGHT_FORMALS[family]:
            bindings = [
                buffer for group in call.get("inputs", ())
                for buffer in group.get("buffers", ())
                if buffer.get("formal") in formals
            ]
            if len(bindings) != 1:
                raise CodegenError(
                    f"int8 call {call.get('call')!r} binds {len(bindings)} of the weight "
                    f"formal(s) {formals}; the k_major_n8_k16 layout is required.",
                    stage=module.stage,
                )
            mark(call, bindings[0], name)
    undecoded = sorted(
        buffer.id for buffer in int8_weight_buffers(module, plan.buffers)
        if buffer.id not in decoded
    )
    if undecoded:
        raise CodegenError(
            f"int8 weight buffer(s) {undecoded} are not consumed by a cpu-worker "
            "packed kernel; only dense_matmul, dense_matmul_glu and "
            "qkv_parallel_linear packed GEMV decode int8 weights.",
            stage=module.stage,
        )
    return INT8_WEIGHT_QUANTIZATION


def _reject_unsupported_constructs(
    descriptor: Mapping[str, object], module: IRModule
) -> None:
    """Fail on descriptor features the C++ templates do not implement yet.

    Each of these is a real feature of the Triton backend, not a corner case,
    and each would silently change behavior if ignored: a dropped fusion
    epilogue computes the wrong value, a dropped warp-specialized pipeline
    computes the right value by the wrong schedule, and a dropped host tensor
    descriptor reads unbound memory. Raising keeps "compiled with the C++
    backend" an honest statement about what the source does.
    """

    if descriptor.get('programs'):
        raise CodegenError(
            'The C++ backend does not implement separate kernel programs and their per-program execution meshes.',
            stage=module.stage,
        )
    unsupported_encodings = tuple(
        str(call.get("call"))
        for call in descriptor.get("render_calls", ())
        if ((call.get("family") in {"block_fp8", "matmul_glu", "interleaved_projection"}
             and call.get("weight_encoding") not in {"IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0"}
             and not (descriptor.get("platform") == "cpu"
                      and call["family"] != "interleaved_projection"
                      and call.get("weight_encoding") in {"Q4_0", "Q4_1", "Q5_0"})
             and not (descriptor.get("platform") == "amd" and call["family"] == "block_fp8"
                      and call.get("weight_encoding") == "Q4_0X8"))
            or (call.get("family") == "embedding"
                and call.get("weight_encoding")
                not in {None, "IQ4_XS", "Q4_K", "Q4_0", "Q4_1", "Q5_0", "Q5_K", "Q6_K", "Q8_0"}))
    )
    if unsupported_encodings:
        raise CodegenError(
            "C++ kernels do not implement the weight encoding on call(s) "
            f"{list(unsupported_encodings)}.", stage=module.stage)
    for call in descriptor.get("render_calls", ()):
        if call.get("family") == "matmul_glu" and any(
                call.get(key) not in (None, "None") for key in ("gate_clamp_max", "up_clamp")):
            raise CodegenError("C++ native GLU does not implement projection clamps.", stage=module.stage)
        if (call.get("family") == "gdn_recurrent"
                and (call.get("b_weight_encoding") or call.get("a_weight_encoding"))
                and int(call.get("projection_dim", 0)) % 256):
            raise CodegenError("C++ packed projection requires a whole number of 256-element blocks.",
                               stage=module.stage)
    if descriptor.get("pipeline_schedule") is not None:
        raise CodegenError(
            "The C++ backend does not implement warp-specialized "
            "producer/consumer pipelines; compile this model without the "
            "SMEM pipeline implementations or use the Triton backend.",
            stage=module.stage,
        )
    # A device function whose schedule has only consumer events is an ordinary
    # reusable function -- the whole CTA runs its body. One with producer or
    # auxiliary events is warp-specialized and needs the pipeline machinery
    # rejected above, so check per function rather than rejecting the list.
    specialized = tuple(
        str(function.get("symbol"))
        for function in descriptor.get("device_functions", ())
        if function.get("schedule", {}).get("producer_events")
        or function.get("schedule", {}).get("auxiliary_events")
    )
    if specialized:
        raise CodegenError(
            "The C++ backend does not implement warp-specialized device "
            f"function(s) {list(specialized)}.",
            stage=module.stage,
        )
    if descriptor.get("host_tensor_descriptor_specs"):
        raise CodegenError(
            "The C++ backend does not implement host tensor descriptors "
            "(TMA-style descriptor arguments).",
            stage=module.stage,
        )
    from flagmega.compiler.core.codegen.cpp.fusion import validate_call
    for call in descriptor.get("render_calls", ()):
        validate_call(call)
