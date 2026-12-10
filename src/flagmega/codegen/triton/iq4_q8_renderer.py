# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Checked r003 Q8 ABI and calls into the unchanged accepted JIT source.

This module owns operand encoding, not graph admission or scheduling. A fixed
canonical pool offset includes the buffer subspan once. Dynamic subspans and
distributed partial owners require a separately qualified interface.
"""
from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.errors import CodegenError

SCHEMA = "flagmega.iq4-q8-native/r003-v2"
GRAPH_SCHEMA = "flagmega.iq4-q8-graph/r003-v2"
PLAN_SHA256 = "eaa88d099e7d4c9cb33b24793abbaa6e1b42159900c032c40b958ffd1d8bebc4"
NUMERICAL_SUBJECT_SHA256 = "2d0483edc3787d3dab325f3665e205bec952216a146937152300d3fc4a26ccb1"
NATIVE_INTERFACE = "K4L32-Q8_1-DP4A/r003-v2"
Q8_ABI = "Q8_1-bytes36-le/v1"
RESIDENCY_ENCODING = {"size_per_thread": [1, 1], "threads_per_warp": [1, 32],
                      "warps_per_cta": [4, 1], "order": [1, 0]}
FAMILIES = ("q8_1_prepare", "iq4_q8_projection", "iq4_q8_glu", "iq4_q8_interleaved")
VARIANT = "q8_r003_v2"
JIT_MODULE = "flagmega.codegen.triton.iq4_q8_kernels"
JIT_SOURCE_SHA256 = "5f9dd5a6370273f62d8b4906754b252f634d7e63083912e89ba455d4931885eb"


def multirow_column_tile(family, k, n=0):
    # R039: two columns leave room for the full instruction window without
    # spilling. This also qualifies output K6144 and interleaved Q.
    if family == 'iq4_q8_projection' and (k == 17408 or n >= 131072):
        return 4
    return 2 if family in ('iq4_q8_projection', 'iq4_q8_interleaved') else 1


def implementation_parameters(family):
    """Fresh JSON values for the catalog and graph's parameter verifier."""
    if family not in FAMILIES:
        raise CodegenError(f"Unknown r003 Q8 family {family!r}.")
    return dict(graph_schema=GRAPH_SCHEMA, native_schema=SCHEMA,
                plan_hash=PLAN_SHA256, plan_sha256=PLAN_SHA256,
                numerical_profile="H003-N-v2", numerical_profile_hash=NUMERICAL_SUBJECT_SHA256,
                native_interface=NATIVE_INTERFACE, q8_abi=Q8_ABI,
                residency_encoding={k: tuple(v) for k, v in RESIDENCY_ENCODING.items()},
                row_tile=1, tile_n=1, num_warps=4, threads=128, num_ctas=1,
                program_kind="ordinary", num_stages=3, enable_fp_fusion=False,
                maxnreg=104 if family == FAMILIES[2] else 96 if family == FAMILIES[3] else 80,
                enable_static_shared=family != FAMILIES[0], dynamic_shared_bytes=0,
                ptx_options="--minnctapersm=1")


def _require(ok, message):
    if not ok:
        raise CodegenError("r003 Q8: " + message)


def _canonical(value):
    # TIR immutable attrs freeze nested lists to tuples; exported raw JSON
    # restores lists. Both carry the identical versioned encoding identity.
    if isinstance(value, Mapping):
        return {k: _canonical(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return tuple(_canonical(v) for v in value)
    return value


def _integer(value, name, *, minimum=0):
    _require(type(value) is int and value >= minimum, f"invalid {name}")
    return value


def _shape(abi, key):
    value = abi.get(key)
    _require(isinstance(value, (tuple, list)) and value
             and all(type(v) is int and v > 0 for v in value), f"missing/static {key}")
    return tuple(value)


def _bindings(raw, side, formal, count=1):
    args = raw.get(side)
    _require(isinstance(args, (tuple, list)), f"missing {side}")
    matched = [a for a in args if isinstance(a, Mapping) and a.get("formal") == formal]
    _require(len(matched) == 1, f"requires one {side} formal {formal}")
    buffers = matched[0].get("buffers")
    _require(isinstance(buffers, (tuple, list)) and len(buffers) == count,
             f"{formal} requires {count} buffer(s)")
    for b in buffers:
        _require(isinstance(b, Mapping) and isinstance(b.get("abi"), Mapping)
                 and isinstance(b.get("actual"), str) and bool(b["actual"])
                 and isinstance(b.get("runtime_argument"), str)
                 and b["runtime_argument"].isidentifier(), f"bad {formal} binding/identity")
    return tuple(buffers)


def parameter_alignments(family, attrs):
    """Graph's TIR materializer applies these kernel-owned ABI requirements."""
    _require(family in FAMILIES, "unknown alignment family")
    if family == FAMILIES[0]:
        _require(attrs.get("source_dtype") in {"bfloat16", "float32"}, "unknown source dtype")
        return {"value": 2 if attrs["source_dtype"] == "bfloat16" else 4, "result": 4}
    output = 4 if attrs.get("output_data_type") == "float32" else 2
    weights = ("gate_weight", "up_weight") if family == FAMILIES[2] else ("weight",)
    result = {"q8": 4, **{name: 4 for name in weights}, **{name + "_scale": 4 for name in weights}}
    result.update({"result_0": 2, "result_1": 2} if family == FAMILIES[3] else {"result": output})
    return result


def _results(raw):
    if raw["family"] == FAMILIES[3]:
        _require(tuple(a.get("formal") for a in raw.get("outputs", ())) == ("result_0", "result_1"),
                 "requires two ordered interleaved output formals")
        return (_bindings(raw, "outputs", "result_0")[0], _bindings(raw, "outputs", "result_1")[0])
    _require(tuple(a.get("formal") for a in raw.get("outputs", ())) == ("result",), "wrong output formal")
    return _bindings(raw, "outputs", "result")


def _placeholder(raw, formal, shape):
    args = [a for a in raw["inputs"] if a.get("formal") == formal]
    _require(len(args) == 1, "missing scale placeholder")
    a = args[0]
    if a.get("buffers"):
        b = _bindings(raw, "inputs", formal)[0]
        _abi(b, dtype="float32", shape=shape)
        return {"formal": formal, "actual": b["actual"], "device_read": False}
    # MemoryEffect.NONE is represented by a typed metadata binding, not an
    # allocated device argument. Retain identity/type without inventing a read.
    from flagmega.ir import type_from_data
    from flagmega.ir.distributed_inference import tensor_of
    _require(a.get("role") == "metadata" and isinstance(a.get("actual_value"), str)
             and bool(a["actual_value"]) and isinstance(a.get("type"), Mapping),
             "missing scale placeholder identity/type")
    try:
        t = tensor_of(type_from_data(a["type"]))
        valid = t.dtype.value == "float32" and tuple(d.fixed_value for d in t.shape) == tuple(shape)
    except Exception as error:
        raise CodegenError("r003 Q8: invalid metadata scale type") from error
    _require(valid, "wrong metadata scale dtype/shape")
    return {"formal": formal, "actual": a["actual_value"], "type": dict(a["type"]), "device_read": False}


def _abi(binding, *, dtype, shape, lanes=(), strides=None, alignment=None):
    abi = binding["abi"]
    itemsize = {"uint8": 1, "bfloat16": 2, "float32": 4}[dtype]
    _require(abi.get("scalar_dtype") == dtype and abi.get("scalar_itemsize") == itemsize,
             f"wrong dtype/itemsize for {binding['actual']}")
    _require(tuple(abi.get("scalar_lane_shape", ())) == tuple(lanes)
             and abi.get("scalar_lane_count") == prod(lanes), "wrong scalar lanes")
    _require(_shape(abi, "logical_shape") == tuple(shape)
             and _shape(abi, "local_capacity_shape") == tuple(shape), "incomplete owner/shape")
    _require(tuple(str(v) for v in abi.get("active_shape_expressions", ()))
             == tuple(str(v) for v in shape), "incomplete active owner")
    if strides is None:
        strides = tuple(prod(shape[i+1:]) * prod(lanes) for i in range(len(shape)))
    _require(tuple(abi.get("scalar_storage_strides", ())) == tuple(strides),
             "bad scalar/record stride")
    _require(abi.get("coordinate_space") in {"local", "canonical_global", "parent_shard_local"},
             "missing local coordinate space")
    _require(abi.get("owner_count", 1) == 1, "multiple owners/K sharding unsupported")
    # The canonical serializer omits the scope stride for a single CHIP pool.
    _require(abi.get("pool_scope_stride_bytes", 0) == 0
             and abi.get("memory_sharing_scope", "chip") == "chip",
             "requires CHIP span, not per-CTA storage")
    _require(abi.get("component_stride_scalar_elements", 0) == 0,
             "component-table storage requires a separate qualified ABI")
    _require("view_byte_offset" not in abi and not binding.get("address_arguments"),
             "dynamic subspan requires a qualified versioned proof")
    align = alignment or itemsize
    effective = _integer(abi.get("alignment_bytes"), "alignment_bytes", minimum=1)
    offset = _integer(abi.get("pool_byte_offset"), "pool_byte_offset")
    _require(effective % align == 0 and offset % align == 0, "misaligned span/pool offset")
    # canonical pool_byte_offset already includes a fixed mem_span subspan.
    # An aligned effective pointer and an aligned total offset prove the base
    # alignment independently of the record stride. Optional detailed proofs
    # are checked as well; their offsets are never added a second time.
    if "allocation_alignment_bytes" in abi:
        _require(_integer(abi["allocation_alignment_bytes"], "allocation alignment", minimum=1)
                 % align == 0, "misaligned allocation base")
    if "subspan_byte_offset" in abi:
        _require(_integer(abi["subspan_byte_offset"], "subspan offset") % align == 0,
                 "misaligned subspan")
    payload = prod(shape) * prod(lanes) * itemsize
    if "span_capacity_bytes" in abi:
        _require(abi["span_capacity_bytes"] == payload, "wrong span capacity")
    _require(isinstance(abi.get("physical_buffer"), str) and bool(abi["physical_buffer"]),
             "missing physical allocation identity")
    return payload


def _disjoint(bindings):
    """Prove physical byte intervals; actual/formal names are not allocations."""
    intervals = []
    for b in bindings:
        abi = b["abi"]
        start = abi["pool_byte_offset"]
        size = prod(abi["local_capacity_shape"]) * abi["scalar_lane_count"] * abi["scalar_itemsize"]
        interval = (abi["physical_buffer"], start, start + size)
        for allocation, low, high in intervals:
            _require(interval[0] != allocation or interval[2] <= low or high <= interval[1],
                     "overlapping write/read or Q field spans")
        intervals.append(interval)


def validate_raw(raw):
    """Reject missing semantic/physical/compile metadata before encoding."""
    _require(isinstance(raw, Mapping), "raw must be a mapping")
    family = raw.get("family")
    _require(family in FAMILIES and raw.get("variant") == VARIANT, "wrong family/variant")
    p, a, facts = (raw.get(k) for k in ("parameters", "semantic_attrs", "facts"))
    _require(all(isinstance(v, Mapping) for v in (p, a, facts)), "missing parameters/attrs/facts")
    for key, expected in implementation_parameters(family).items():
        # bool == int in Python must not admit malformed compiler options.
        _require(key in p and type(p[key]) is type(expected) and _canonical(p[key]) == _canonical(expected),
                 f"missing/wrong parameter {key}")
    _require(type(facts.get("internal_grid_barriers")) is int
             and facts["internal_grid_barriers"] == 0
             and facts.get("required_codegen_backend") == "triton", "wrong backend/grid barrier facts")
    _require(raw.get("execution_kind") == "local_shard", "requires local_shard owner relationship")
    identity = dict(graph_schema=GRAPH_SCHEMA, plan_hash=PLAN_SHA256,
                    numerical_profile="H003-N-v2", numerical_profile_hash=NUMERICAL_SUBJECT_SHA256,
                    native_interface=NATIVE_INTERFACE, q8_abi=Q8_ABI)
    for key, value in identity.items():
        _require(a.get(key) == value, f"missing/wrong attr {key}")
    k = _integer(a.get("logical_k"), "logical_k", minimum=1)
    kp, g = 32 * ((k + 31) // 32), (k + 31) // 32
    for key, expected in dict(padded_k=kp, group_size=32, group_count=g, record_bytes=36).items():
        _require(type(a.get(key)) is int and a[key] == expected, f"wrong K/Kp/G or {key}")
    _require(a.get("source_dtype") in {"bfloat16", "float32"}
             and isinstance(a.get("source_version_key"), str) and bool(a["source_version_key"]),
             "missing source dtype/version")
    inputs = ("value",) if family == FAMILIES[0] else (
        ("q8", "gate_weight", "gate_weight_scale", "up_weight", "up_weight_scale")
        if family == FAMILIES[2] else ("q8", "weight", "weight_scale"))
    _require(tuple(arg.get("formal") for arg in raw.get("inputs", ())) == inputs,
             "wrong formal inputs/gate-up order")
    results = _results(raw)
    qb = results[0] if family == FAMILIES[0] else _bindings(raw, "inputs", "q8")[0]
    # A static token bucket widens only the leading record axis. Every other
    # Q8 contract stays frozen, so the single-row call is unchanged.
    rows = _shape(qb["abi"], "logical_shape")[0]
    _require(rows >= 1, "Q8 record needs a positive token extent")
    _abi(qb, dtype="uint8", shape=(rows, g, 36), alignment=4)
    _require(qb["abi"].get("storage") == "workspace", "Q8 must be dynamic CHIP temporary")
    if family == FAMILIES[0]:
        x = _bindings(raw, "inputs", "value")[0]
        _abi(x, dtype=a["source_dtype"], shape=(rows, k))
        _disjoint((x, qb))
        return
    _require(k in {5120, 6144, 10240, 17408} and kp == k and k % 256 == 0,
             "consumer requires model full K256 (5120/6144/10240/17408)")
    n = _integer(a.get("logical_n"), "logical_n", minimum=1)
    _require(p.get("row_origin", 0) == 0 and p.get("active_rows", n) == n
             and p.get("local_n_capacity", n) == n, "incomplete row origin/active owner")
    bn = _integer(a.get("weight_block_n"), "weight_block_n", minimum=1)
    bk = _integer(a.get("weight_block_k"), "weight_block_k", minimum=1)
    weight_formals = ("gate_weight", "up_weight") if family == FAMILIES[2] else ("weight",)
    weights = []
    for formal in weight_formals:
        _require(a.get(formal + "_encoding") == "IQ4_XS", "wrong weight encoding")
        w = _bindings(raw, "inputs", formal)[0]
        _abi(w, dtype="uint8", shape=(n, 136 * (k // 256)), alignment=4)
        _placeholder(raw, formal + "_scale", ((n + bn - 1) // bn, (k + bk - 1) // bk))
        weights.append(w)
    dtype = a.get("output_data_type")
    lanes = a.get("output_lanes")
    if family == FAMILIES[3]:
        _require(dtype == "bfloat16" and n == 12288 and tuple(a.get("feature_shape", ())) == (24, 256)
                 and a.get("field_count") == 2 and lanes in (((8,), (8,)), [[8], [8]]),
                 "wrong interleaved fields/lanes/whole-head shape")
        for b in results:
            _abi(b, dtype="bfloat16", shape=(rows, 24, 32), lanes=(8,), strides=(6144, 256, 8))
    else:
        _require(isinstance(lanes, (list, tuple)) and all(type(v) is int and v > 0 for v in lanes),
                 "missing output lanes")
        lane_count = prod(lanes)
        # r034 union: r033 relaxed the F32-result store so the MTP eh_proj halves
        # (n == 5120) can use the same MODE=0 accumulator store the 248320-row
        # head already used. The r031 target never takes this branch with
        # n != 248320, so the r031 subject is unaffected.
        _require(n % lane_count == 0 and (dtype == "bfloat16" or
                 family == FAMILIES[1] and dtype == "float32" and not lanes),
                 "wrong output dtype/lanes")
        _abi(results[0], dtype=dtype, shape=(rows, n // lane_count), lanes=lanes)
    if family == FAMILIES[2]:
        _require(a.get("activation") == "silu" and a.get("gate_clamp_max") is None
                 and a.get("up_clamp") is None, "GLU requires frozen SiLU gate/up without clamps")
    # Outputs may share an allocation only with disjoint scalar byte ranges.
    _disjoint(results)
    for output in results:
        for read in (qb, *weights):
            _disjoint((read, output))


def _pointer(binding):
    abi = binding["abi"]
    dtype = {"uint8": "tl.uint8", "bfloat16": "tl.bfloat16", "float32": "tl.float32"}[abi["scalar_dtype"]]
    pointer = f"{binding['runtime_argument']}.to(tl.pointer_type({dtype}))"
    # Constants are evaluated as I64 pointer displacements by Triton; never
    # count Q8 bytes as U32 words or apply a fixed subspan again.
    offset = abi["pool_byte_offset"] // abi["scalar_itemsize"]
    return f"({pointer} + tl.full((), {offset}, tl.int64))" if offset else pointer


def materialize(raw):
    """Graph-facing, JSON-safe native lowering description of a checked call."""
    validate_raw(raw)
    f, a = raw["family"], raw["semantic_attrs"]
    results = _results(raw)
    k = a["logical_k"]
    qb = results[0] if f == FAMILIES[0] else _bindings(raw, "inputs", "q8")[0]
    rows = _shape(qb["abi"], "logical_shape")[0]
    if f == FAMILIES[0]:
        pointers = [_pointer(_bindings(raw, "inputs", "value")[0]), _pointer(results[0])]
        constants = {"K": k, "ROWS": rows}
        entry, grid = "q8_prepare", [(a["group_count"] + 3) // 4, 1, 1]
        placeholders = []
    else:
        gate = "gate_weight" if f == FAMILIES[2] else "weight"
        w = _pointer(_bindings(raw, "inputs", gate)[0])
        u = _pointer(_bindings(raw, "inputs", "up_weight")[0]) if f == FAMILIES[2] else w
        y = _pointer(results[0])
        z = _pointer(results[1]) if f == FAMILIES[3] else y
        pointers = [_pointer(_bindings(raw, "inputs", "q8")[0]), w, u, y, z]
        constants = {"N": a["logical_n"], "K": k, "ROWS": rows,
                     "MODE": 1 if f == FAMILIES[2] else 2 if f == FAMILIES[3] else 0}
        entry, grid = "dp4a_m1", [a["logical_n"], 1, 1]
        formals = ("gate_weight_scale", "up_weight_scale") if f == FAMILIES[2] else ("weight_scale",)
        shape = ((a["logical_n"] + a["weight_block_n"] - 1) // a["weight_block_n"],
                 (k + a["weight_block_k"] - 1) // a["weight_block_k"])
        placeholders = [_placeholder(raw, formal, shape) for formal in formals]
    params = implementation_parameters(f)
    options = {key: params[key] for key in ("num_warps", "num_ctas", "num_stages", "maxnreg",
               "enable_fp_fusion", "enable_static_shared", "ptx_options")}
    # The multirow consumer shares weight packets across token accumulators.
    # Keep the single-row subject's compile options exactly as qualified.
    # Long-K down projections benefit from the larger instruction window;
    # short-K projections benefit from more resident CTAs instead.
    if 1 < rows <= 5 and f != FAMILIES[0]:
        options["maxnreg"] = 80 if f == FAMILIES[2] else 80 if k == 17408 else 56
        columns = multirow_column_tile(f, k, a['logical_n'])
        if columns in (2, 4):
            # Concurrent independent columns increase in-flight weight bytes
            # without changing the original K256 lane partition or reduction.
            constants['COLS'] = columns
            entry = 'dp4a_two_columns' if columns == 2 else 'dp4a_columns'
            grid = [(a['logical_n'] + columns - 1) // columns, 1, 1]
            options['maxnreg'] = 80 if columns == 4 else 56
    jit_module = ('flagmega.codegen.triton.iq4_q8_multi_column'
                  if 'COLS' in constants else JIT_MODULE)
    return dict(schema=SCHEMA, jit_module=jit_module, jit_entry=entry,
                jit_source_sha256=JIT_SOURCE_SHA256, pointers=pointers,
                constexprs=constants, grid=grid, compile_options=options,
                program_kind="ordinary", placeholder_bindings=placeholders,
                logical_static_shared_bytes=768 if f == FAMILIES[2] else 0 if f == FAMILIES[0] else 384,
                dynamic_shared_bytes=0)


def prepare(raw):
    _require(raw.get("family") == FAMILIES[0], "wrong prepare encoder family")
    return materialize(raw)


def projection(raw):
    _require(raw.get("family") == FAMILIES[1], "wrong projection encoder family")
    return materialize(raw)


def glu(raw):
    _require(raw.get("family") == FAMILIES[2], "wrong GLU encoder family")
    return materialize(raw)


def interleaved(raw):
    _require(raw.get("family") == FAMILIES[3], "wrong interleaved encoder family")
    return materialize(raw)


def register():
    """Called by graph's normal bootstrap; identical registration is harmless."""
    from .kernel_call_renderers import register_family_encoder
    for family, encoder in zip(FAMILIES, (prepare, projection, glu, interleaved), strict=True):
        register_family_encoder(family, _dispatch, schema=SCHEMA, validate_raw=_dispatch_validate)


# Transport version dispatch is local to the isolated r006 experiment.
def _dispatch_validate(raw):
    if raw.get('variant') in ('iq4_q8_glu_wpr_v1', 'iq4_q8_glu_wpr_m_v1', 'q8_prepare_w8_v1'):
        from .iq4_q8_glu_wpr_renderer import validate_raw as check
        return check(raw)
    from . import iq4_q8_mlp_down_renderer as down
    if raw.get("variant") in down.ALL_VARIANTS:
        return down.validate_raw(raw)
    if raw.get('variant') in ('warp_row_v1', 'warp_row_m_v1'):
        from .iq4_q8_warp_row_renderer import validate_raw as check
        return check(raw)
    if raw.get("variant") in ("lm_head_warp_row_v1", "lm_head_warp_row_m_v1"):
        from .iq4_q8_lm_head_renderer import validate_raw as check
        return check(raw)
    if raw.get('variant') in ('four_rows_native_v1', 'four_rows_native_v2'):
        from .iq4_q8_four_rows_renderer import validate_raw as check
        return check(raw)
    if raw.get('variant') == 'r050_projection_consumer_prefetch_v1':
        from .iq4_q8_projection_consumer_renderer import validate_raw as check
        return check(raw)
    if raw.get('variant') == 'r049_glu_consumer_prefetch_v1':
        from .iq4_q8_consumer_prefetch_renderer import validate_raw as check
        return check(raw)
    if raw.get('variant') == 'r048_glu_larger_tiles_v1':
        from .iq4_q8_larger_tiles_renderer import validate_raw as check
        return check(raw)
    if raw.get('variant') == 'r041_glu_transport_t3_compact':
        from .iq4_q8_static_t3_compact_renderer import validate_raw as check
        return check(raw)
    if raw.get('variant') == 'r041_glu_transport_t3':
        from .iq4_q8_static_t3_renderer import validate_raw as check
        return check(raw)
    if raw.get('variant') == 'r040_down_pair_columns_v1':
        from .iq4_q8_pair_renderer import validate_raw as check
        return check(raw)
    if raw.get('variant') == 'r040_q8_prepare_rows_v1':
        from .iq4_q8_prepare_renderer import validate_raw as check
        return check(raw)
    if raw.get('variant') == 'r047_glu_occupancy_v1':
        from .iq4_q8_occupancy_renderer import validate_raw as check
        return check(raw)
    if raw.get('variant') == 'r046_glu_staging_v1':
        from .iq4_q8_staging_renderer import validate_raw as check
        return check(raw)
    if raw.get('variant') == 'r038_glu_global_prefetch_v1':
        from .iq4_q8_global_prefetch_renderer import validate_raw as check
        return check(raw)
    if raw.get('variant') == 'r006_glu_transport_t3':
        from .iq4_q8_r031_transport_renderer import validate_raw as check
        return check(raw)
    if str(raw.get('variant', '')).startswith('r006_glu_transport_t'):
        from .iq4_q8_transport_renderer import validate_raw as check
        return check(raw)
    if raw.get('variant') == 'r006_glu_persistent_v1':
        from .iq4_q8_persistent_renderer import validate_raw as encode
        return encode(raw)
    if raw.get('variant') == 'q8_r006_consumer_barrier_v3':
        from .iq4_q8_pipeline_renderer import validate_raw as check
        return check(raw)
    return validate_raw(raw)


def _dispatch(raw):
    if raw.get('variant') in ('iq4_q8_glu_wpr_v1', 'iq4_q8_glu_wpr_m_v1', 'q8_prepare_w8_v1'):
        from .iq4_q8_glu_wpr_renderer import materialize as encode
        return encode(raw)
    from . import iq4_q8_mlp_down_renderer as down
    if raw.get("variant") in down.ALL_VARIANTS:
        return down.materialize(raw)
    if raw.get('variant') in ('warp_row_v1', 'warp_row_m_v1'):
        from .iq4_q8_warp_row_renderer import materialize as encode
        return encode(raw)
    if raw.get("variant") in ("lm_head_warp_row_v1", "lm_head_warp_row_m_v1"):
        from .iq4_q8_lm_head_renderer import materialize as encode
        return encode(raw)
    if raw.get('variant') in ('four_rows_native_v1', 'four_rows_native_v2'):
        from .iq4_q8_four_rows_renderer import materialize as encode
        return {**encode(raw), 'schema': SCHEMA}
    if raw.get('variant') == 'r050_projection_consumer_prefetch_v1':
        from .iq4_q8_projection_consumer_renderer import materialize as encode
        result = encode(raw)
        return {**result, 'schema': SCHEMA, 'transfer_schema': result['schema']}
    if raw.get('variant') == 'r049_glu_consumer_prefetch_v1':
        from .iq4_q8_consumer_prefetch_renderer import materialize as encode
        result = encode(raw)
        return {**result, 'schema': SCHEMA, 'transfer_schema': result['schema']}
    if raw.get('variant') == 'r048_glu_larger_tiles_v1':
        from .iq4_q8_larger_tiles_renderer import materialize as encode
        result = encode(raw)
        return {**result, 'schema': SCHEMA, 'transfer_schema': result['schema']}
    if raw.get('variant') == 'r047_glu_occupancy_v1':
        from .iq4_q8_occupancy_renderer import materialize as encode
        result = encode(raw)
        return {**result, 'schema': SCHEMA, 'transfer_schema': result['schema']}
    if raw.get('variant') == 'r046_glu_staging_v1':
        from .iq4_q8_staging_renderer import materialize as encode
        result = encode(raw)
        return {**result, 'schema': SCHEMA, 'transfer_schema': result['schema']}
    if raw.get('variant') == 'r041_glu_transport_t3_compact':
        from .iq4_q8_static_t3_compact_renderer import materialize as encode
        return {**encode(raw), 'schema': SCHEMA}
    if raw.get('variant') == 'r041_glu_transport_t3':
        from .iq4_q8_static_t3_renderer import materialize as encode
        return {**encode(raw), 'schema': SCHEMA}
    if raw.get('variant') == 'r040_down_pair_columns_v1':
        from .iq4_q8_pair_renderer import materialize as encode
        return encode(raw)
    if raw.get('variant') == 'r040_q8_prepare_rows_v1':
        from .iq4_q8_prepare_renderer import materialize as encode
        return encode(raw)
    if raw.get('variant') == 'r038_glu_global_prefetch_v1':
        from .iq4_q8_global_prefetch_renderer import materialize as encode
        result = encode(raw)
        return {**result, 'schema': SCHEMA, 'transfer_schema': result['schema']}
    if raw.get('variant') == 'r006_glu_transport_t3':
        from .iq4_q8_r031_transport_renderer import materialize as encode
        result = encode(raw)
        return {**result, 'schema': SCHEMA, 'transfer_schema': result['schema']}
    if str(raw.get('variant', '')).startswith('r006_glu_transport_t'):
        from .iq4_q8_transport_renderer import materialize as encode
        result = encode(raw)
        return {**result, 'schema': SCHEMA, 'transfer_schema': result['schema']}
    if raw.get('variant') == 'r006_glu_persistent_v1':
        from .iq4_q8_persistent_renderer import materialize as encode
        result = encode(raw)
        return {**result, 'schema': SCHEMA, 'transfer_schema': result['schema']}
    if raw.get('variant') == 'q8_r006_consumer_barrier_v3':
        from .iq4_q8_pipeline_renderer import materialize as encode
        result = encode(raw)
        # The family dispatcher carries the original registry schema; the
        # independently versioned transfer identity remains in the result.
        return {**result, 'schema': SCHEMA, 'transfer_schema': result['schema']}
    return materialize(raw)


def q8_program_options(selected, launch):
    """Propagate validated family options into the normal runtime spec."""
    from flagmega.ir.ops.math._iq4_q8 import OPS
    calls=[c for c in selected if c.get("family") in OPS.values()]
    if not calls: return
    if len(selected)!=1 or len(calls)!=1 or launch.get("program_kind") != ("persistent" if calls[0].get("variant") in ("r050_projection_consumer_prefetch_v1","r049_glu_consumer_prefetch_v1","r048_glu_larger_tiles_v1","r047_glu_occupancy_v1","r046_glu_staging_v1","r041_glu_transport_t3_compact","r041_glu_transport_t3","r038_glu_global_prefetch_v1","r006_glu_persistent_v1","r006_glu_transport_t1","r006_glu_transport_t2","r006_glu_transport_t3") else "ordinary"):
        raise CodegenError("Q8 requires one independent ordinary call per program.")
    options=calls[0].get("compile_options")
    expected_keys={"num_warps","num_ctas","num_stages","maxnreg","enable_fp_fusion","enable_static_shared","ptx_options"}
    if calls[0].get('variant') == 'four_rows_native_v1':
        expected_keys.add('consumer_barrier_abi')
    if calls[0].get("variant") in ('r050_projection_consumer_prefetch_v1','r049_glu_consumer_prefetch_v1','r048_glu_larger_tiles_v1','r047_glu_occupancy_v1','r046_glu_staging_v1','q8_r006_consumer_barrier_v3','r041_glu_transport_t3_compact','r041_glu_transport_t3','r038_glu_global_prefetch_v1','r006_glu_persistent_v1','r006_glu_transport_t1','r006_glu_transport_t2','r006_glu_transport_t3'):
        expected_keys.add("consumer_barrier_abi")
        if calls[0].get('variant') in ('r041_glu_transport_t3','r041_glu_transport_t3_compact'):
            from .iq4_q8_static_t3_renderer import ABI, MAXNREG, PTX_OPTIONS
            if (options.get('consumer_barrier_abi') != ABI or options.get('maxnreg') != MAXNREG
                    or options.get('num_warps') != 4 or options.get('ptx_options') != PTX_OPTIONS
                    or calls[0].get('grid') != [17408,1,1]
                    or launch.get('grid') != [17408,1,1]):
                raise CodegenError('Static t3 launch/compile recipe mismatch.')
        elif calls[0].get('variant') in ('r049_glu_consumer_prefetch_v1', 'r050_projection_consumer_prefetch_v1'):
            if calls[0]['variant'] == 'r050_projection_consumer_prefetch_v1':
                from .iq4_q8_projection_consumer_renderer import PTX_OPTIONS, checked_config
                qualification = calls[0]['persistent_row_recipe']['qualification']
                warps, distance, registers, grid = checked_config(qualification, calls[0]['parameters']['prefetch_config'], calls[0]['persistent_row_recipe']['columns'])
            else:
                from .iq4_q8_consumer_prefetch_renderer import PTX_OPTIONS, checked_config
                warps, distance, registers, grid = checked_config(calls[0]['parameters']['prefetch_config'])
            if (options.get('consumer_barrier_abi') != '' or options.get('ptx_options') != PTX_OPTIONS
                    or options.get('maxnreg') != registers or options.get('num_stages') != 1
                    or options.get('num_warps') != warps or calls[0].get('prefetch_distance') != distance
                    or calls[0].get('producer_warps') != 0
                    or calls[0].get('grid') != [grid, 1, 1] or launch.get('grid') != [grid, 1, 1]):
                raise CodegenError('R049 consumer prefetch launch/compile recipe mismatch.')
        elif calls[0].get('variant') == 'r048_glu_larger_tiles_v1':
            from .iq4_q8_larger_tiles_renderer import PTX_OPTIONS, checked_config
            columns, stages, warps, registers, grid = checked_config(calls[0]['parameters']['staging_config'])
            if (options.get('consumer_barrier_abi') != '' or options.get('ptx_options') != PTX_OPTIONS
                    or options.get('maxnreg') != registers or options.get('num_stages') != stages
                    or options.get('num_warps') != warps
                    or calls[0].get('columns') != columns
                    or calls[0].get('grid') != [grid, 1, 1] or launch.get('grid') != [grid, 1, 1]):
                raise CodegenError('R048 staging launch/compile recipe mismatch.')
        elif calls[0].get('variant') == 'r047_glu_occupancy_v1':
            from .iq4_q8_occupancy_renderer import barrier_abi, PTX_OPTIONS, recipe
            params = calls[0]['parameters']
            occupancy = recipe(params['token_rows'], config=params['staging_config'])
            grid = occupancy.max_ctas
            if (options.get('consumer_barrier_abi') != barrier_abi(occupancy.cta_warps, explicit_split=occupancy.explicit_split)
                    or options.get('ptx_options') != PTX_OPTIONS
                    or options.get('maxnreg') != occupancy.register_budget
                    or options.get('num_stages') != occupancy.capacity
                    or options.get('num_warps') != occupancy.compile_warps
                    or occupancy.explicit_split and options.get('enable_static_shared') is not False
                    or calls[0].get('grid') != [grid, 1, 1] or launch.get('grid') != [grid, 1, 1]):
                raise CodegenError('R047 occupancy launch/compile recipe mismatch.')
        elif calls[0].get('variant') == 'r046_glu_staging_v1':
            from .iq4_q8_staging_renderer import ABI, PTX_OPTIONS, checked_config
            transport, stages, registers, grid = checked_config(calls[0]['parameters']['staging_config'])
            if (options.get('consumer_barrier_abi') != ABI or options.get('ptx_options') != PTX_OPTIONS
                    or options.get('maxnreg') != registers or options.get('num_stages') != stages
                    or calls[0].get('grid') != [grid, 1, 1] or launch.get('grid') != [grid, 1, 1]):
                raise CodegenError('R046 staging launch/compile recipe mismatch.')
        elif calls[0].get('variant') == 'r038_glu_global_prefetch_v1':
            from .iq4_q8_global_prefetch_renderer import ABI
            if options.get('consumer_barrier_abi') != ABI:
                raise CodegenError('Static global-prefetch reduction ABI mismatch.')
        elif calls[0].get('variant') == 'r006_glu_persistent_v1' and calls[0].get('constexprs', {}).get('ROWS', 1) > 1:
            from .iq4_q8_persistent_renderer import MULTIROW_ABI
            if options.get('consumer_barrier_abi') != MULTIROW_ABI:
                raise CodegenError('Persistent multirow reduction ABI mismatch.')
        elif options.get("consumer_barrier_abi") not in (('H003ConsumerPartial-f32-3x32/bar3-count128/v26-global-pf2', 'H003ConsumerPartial-f32-3x32/bar3-count128/v10-bounded-prefetch', 'H003ConsumerPartial-f32-3x32/bar3-count128/v11-bounded-continuous', 'H003ConsumerPartial-f32-3x32/bar3-count128/v8-padding-prefetch', 'H003ConsumerPartial-f32-3x32/bar3-count128/v4-compact-padding', 'H003ConsumerPartial-f32-3x32/bar3-count128/v5-producer64-padding2', 'H003ConsumerPartial-f32-3x32/bar3-count128/v6-dual-independent', 'H003ConsumerPartial-f32-3x32/bar5-count128/v7-named-transport160','H003ConsumerPartial-f32-3x32/bar5-count128/v3-persistent-recycle') if calls[0].get('variant') in ('r038_glu_global_prefetch_v1','r006_glu_persistent_v1','r006_glu_transport_t1','r006_glu_transport_t2','r006_glu_transport_t3') else ('H003ConsumerPartial-f32-3x32/bar5-count128/v2',)):
            raise CodegenError("Consumer barrier ABI mismatch.")
    if not isinstance(options,Mapping) or set(options)!=expected_keys:
        raise CodegenError("Q8 checked compile options missing from native call.")
    call = calls[0]
    if call.get("variant") in ("iq4_q8_glu_wpr_v1", "iq4_q8_glu_wpr_m_v1", "q8_prepare_w8_v1"):
        from . import iq4_q8_glu_wpr_renderer as wpr

        expected = wpr.materialize(call)
        mapping = wpr.recipe(call["family"], call["semantic_attrs"], rows=wpr.token_rows(call)).to_data()
        if (any(call.get(key) != expected[key] for key in (
                "grid", "jit_entry", "jit_module", "constexprs", "logical_static_shared_bytes"))
                or options != expected["compile_options"]
                or tuple(launch.get("grid", ())) != tuple(expected["grid"])
                or launch.get("launch_recipe") != mapping
                or launch.get("num_warps") != options["num_warps"]
                or launch.get("maxnreg") != options["maxnreg"]
                or launch.get("enable_static_shared") is not False):
            raise CodegenError("Warp-per-row Q8 launch recipe differs from the qualified schedule.")
        launch["compile_options"] = dict(options)
        return
    if call.get("variant") == "warp_row_m_v1":
        from . import iq4_q8_warp_row_renderer as warp_row

        expected = warp_row.materialize(call)
        if (any(call.get(key) != expected[key] for key in (
                "grid", "jit_entry", "jit_module", "constexprs", "logical_static_shared_bytes"))
                or options != expected["compile_options"]
                or launch.get("grid") != expected["grid"]
                or launch.get("launch_recipe") != call["parameters"]["task_mapping"]
                or call.get("dynamic_shared_bytes") != 0):
            raise CodegenError("warp_row_m_v1 ordinary launch recipe mismatch.")
    if calls[0].get("variant") == "warp_row_v1":
        from flagmega.ir.launch_recipe import TaskLaunchRecipe
        from .iq4_q8_warp_row_renderer import JIT_MODULE, PTX_OPTIONS

        call = calls[0]
        c = call["constexprs"]
        prepare = call["family"] == "q8_1_prepare"
        work, tile = (c.get("ROWS", 1) * (c["K"] // 32), c["NUM_WARPS"]) if prepare else (
            c["N"], c["ROWS_PER_WARP"] * c["NUM_WARPS"])
        recipe = TaskLaunchRecipe(work, tile, "ordinary")
        grid = list(recipe.grid_upper_bound)
        if (call["jit_module"] != JIT_MODULE
                or call["jit_entry"] != ("q8_prepare_warp_row" if prepare else "iq4_q8_gemv_warp_row")
                or call["grid"] != grid or launch.get("grid") != grid
                or launch.get("launch_recipe") != recipe.to_data()
                or options["num_warps"] != c["NUM_WARPS"]
                or options["num_ctas"] != 1 or options["num_stages"] != 1
                or options["enable_fp_fusion"] or options["enable_static_shared"]
                or options["ptx_options"] != PTX_OPTIONS
                or call["logical_static_shared_bytes"] != 0 or call["dynamic_shared_bytes"] != 0):
            raise CodegenError("warp_row_v1 ordinary launch recipe mismatch.")
    if calls[0].get("variant") == "lm_head_warp_row_v1":
        call = calls[0]
        from .iq4_q8_lm_head_renderer import compile_options, JIT_ENTRY, JIT_MODULE

        if (call["jit_module"] != JIT_MODULE or call["jit_entry"] != JIT_ENTRY
                or call["grid"] != launch.get("grid")
                or call["logical_static_shared_bytes"] != 0 or call["dynamic_shared_bytes"] != 0
                or options != compile_options(call["constexprs"]["NUM_WARPS"], options["maxnreg"])):
            raise CodegenError("Warp-row LM-head launch/compile recipe mismatch.")
    if calls[0].get("variant") == "lm_head_warp_row_m_v1":
        from dataclasses import replace
        from .iq4_q8_lm_head_renderer import JIT_MODULE, MULTIROW_CONFIG, task_mapping
        from flagmega.ir.launch_recipe import TaskLaunchRecipe

        call = calls[0]
        c = call["constexprs"]
        config = replace(MULTIROW_CONFIG, warps=options["num_warps"], registers=options["maxnreg"])
        recipe = task_mapping(c["N"], config.warps, variant=call["variant"])
        grid = list(TaskLaunchRecipe.from_data(recipe).grid_upper_bound)
        if (call["jit_module"] != JIT_MODULE or call["jit_entry"] != config.jit_entry
                or not 2 <= c["ROWS"] <= 6 or c["MODE"] != 0
                or c != {"N": c["N"], "K": c["K"], "ROWS": c["ROWS"], "MODE": 0,
                         **config.constexprs()}
                or call["grid"] != grid or launch.get("grid") != grid
                or launch.get("launch_recipe") != recipe
                or launch.get("num_warps") != config.warps
                or launch.get("maxnreg") != config.registers
                or launch.get("enable_static_shared") is not bool(config.shared_bytes)
                or call["logical_static_shared_bytes"] != config.shared_bytes
                or call["dynamic_shared_bytes"] != 0 or options != config.options()):
            raise CodegenError("Multi-row LM-head launch/compile recipe mismatch.")
    # A transport lowering may tighten the accepted per-node register upper
    # bound. Keep the selected native call and generated program in agreement.
    if calls[0].get('variant') in ('r050_projection_consumer_prefetch_v1','r049_glu_consumer_prefetch_v1','r048_glu_larger_tiles_v1','r047_glu_occupancy_v1', 'r046_glu_staging_v1'):
        if type(launch.get('maxnreg')) is not int or options['maxnreg'] > launch['maxnreg']:
            raise CodegenError('R046 register budget exceeds TIR upper bound.')
        launch['maxnreg'] = options['maxnreg']
    if calls[0].get('variant') in ('r041_glu_transport_t3_compact', 'r041_glu_transport_t3', 'r006_glu_transport_t3', 'r038_glu_global_prefetch_v1') and options.get('maxnreg') in (40,48,56,64):
        if type(launch.get('maxnreg')) is not int or options['maxnreg'] > launch['maxnreg']:
            raise CodegenError("Transport register budget exceeds TIR upper bound.")
        launch['maxnreg'] = options['maxnreg']
    if calls[0].get('variant') in ('q8_r003_v2', 'r040_q8_prepare_rows_v1', 'r040_down_pair_columns_v1'):
        constants = calls[0].get('constexprs', {})
        rows = constants.get('ROWS', 1)
        if (calls[0].get('variant') == 'r040_q8_prepare_rows_v1'
                and calls[0].get('jit_entry') != 'q8_prepare_rows'):
            raise CodegenError('R040 parallel Q8 prepare entry differs from the qualified schedule.')
        if (calls[0].get('variant') == 'r040_down_pair_columns_v1'
                and constants != {'N':5120, 'K':17408, 'ROWS':5, 'MODE':0, 'COLS':2}):
            raise CodegenError('R040 down pair differs from the qualified schedule.')
        if calls[0].get('jit_entry') == 'q8_prepare_rows':
            if (calls[0].get('variant') != 'r040_q8_prepare_rows_v1'
                    or calls[0].get('family') != 'q8_1_prepare'
                    or type(rows) is not int or not 1 < rows <= 5
                    or type(constants.get('K')) is not int or constants['K'] % 128
                    or set(constants) != {'K', 'ROWS'}
                    or calls[0].get('jit_module') != 'flagmega.codegen.triton.iq4_q8_prepare_rows'
                    or calls[0].get('grid') != [rows * (constants['K'] // 128), 1, 1]):
                raise CodegenError('R040 parallel Q8 prepare differs from the qualified schedule.')
            if launch.get('grid') != calls[0]['grid']:
                raise CodegenError('R040 parallel Q8 prepare launch does not cover every token row.')
        if type(rows) is int and 1 < rows <= 5 and 'MODE' in constants:
            if calls[0].get('variant') == 'r040_down_pair_columns_v1':
                if (calls[0].get('family') != 'iq4_q8_projection'
                        or calls[0].get('jit_entry') != 'dp4a_pair_columns'
                        or calls[0].get('jit_module') != 'flagmega.codegen.triton.iq4_q8_pair_columns'
                        or constants != {'N':5120, 'K':17408, 'ROWS':5, 'MODE':0, 'COLS':2}
                        or calls[0].get('grid') != [2560,1,1]
                        or launch.get('grid') != [2560,1,1]):
                    raise CodegenError('R040 down pair differs from the qualified schedule.')
                budget = 80
            elif calls[0].get('jit_entry') == 'dp4a_two_columns':
                # A separate exact contract for R039; the accepted four-column
                # contract and its register upper bound remain intact.
                if (constants.get('COLS') != 2 or constants['MODE'] not in (0, 2)
                        or constants['K'] == 17408
                        or constants['N'] * (constants['K'] // 256) * 34 >= 2147483648
                        or calls[0].get('jit_module') != 'flagmega.codegen.triton.iq4_q8_multi_column'):
                    raise CodegenError('R039 two-column Q8 differs from the qualified schedule.')
                budget = 56
            else:
                budget = 80 if constants.get('COLS') == 4 else 80 if constants['MODE'] == 1 else 80 if constants['K'] == 17408 else 56
                if 'COLS' in constants and (constants['COLS'] != 4 or constants['MODE'] not in (0, 2)
                        or calls[0].get('jit_module') != 'flagmega.codegen.triton.iq4_q8_multi_column'):
                    raise CodegenError('Multi-column Q8 differs from the qualified schedule.')
            if (options['maxnreg'] != budget or type(launch.get('maxnreg')) is not int
                    or budget > launch['maxnreg']):
                raise CodegenError("Multirow Q8 register budget exceeds TIR upper bound or differs from qualified budget.")
            launch['maxnreg'] = budget
    if calls[0].get('variant') == 'four_rows_native_v1':
        c = calls[0]['constexprs']
        if (c.get('ROWS') != 4 or c.get('COLS') != 2 or c.get('MODE') != 0
                or calls[0]['grid'] != [c['N'] // 2, 1, 1]
                or launch['grid'] != [c['N'] // 2, 1, 1]
                or options['maxnreg'] != 80 or options['num_warps'] != 4
                or options['ptx_options'] != '--minnctapersm=6'):
            raise CodegenError('Four-row native consumer launch recipe mismatch.')
    if calls[0].get('variant') == 'four_rows_native_v2':
        from .iq4_q8_four_rows_renderer import V2_STATIC_SHARED_BYTES, v2_parameters
        from flagmega.ir.launch_recipe import TaskLaunchRecipe

        params = v2_parameters(calls[0]['family'])
        mapping = TaskLaunchRecipe(5120, 1, 'ordinary')
        grid = list(mapping.grid_upper_bound)
        if (calls[0]['constexprs'] != {'N': 5120, 'K': 17408, 'ROWS': 4, 'MODE': 0, 'COLS': 1}
                or calls[0]['grid'] != grid or launch.get('grid') != grid
                or launch.get('launch_recipe') != mapping.to_data()
                or calls[0]['logical_static_shared_bytes'] != V2_STATIC_SHARED_BYTES
                or any(options[key] != params[key] for key in expected_keys)
                or type(launch.get('maxnreg')) is not int or launch['maxnreg'] < params['maxnreg']):
            raise CodegenError('Four-row v2 consumer launch recipe mismatch.')
        launch['maxnreg'] = params['maxnreg']
    from . import iq4_q8_mlp_down_renderer as down
    if call.get("variant") in down.ALL_VARIANTS:
        family = call["family"]
        rows = call.get("constexprs", {}).get("ROWS", 1)
        params = down.parameters(family, rows)
        mapping = down.recipe(family, rows)
        entry, constants = down.kernel_entry(family, rows)
        if (call["variant"] != down.variant_for(family, rows)
                or call.get("jit_entry") != entry
                or call.get("constexprs") != constants
                or call.get("grid") != list(mapping.grid_upper_bound)
                or launch.get("grid") != list(mapping.grid_upper_bound)
                or launch.get("launch_recipe") != mapping.to_data()
                or call.get("logical_static_shared_bytes") != down.static_shared_bytes(family, rows)
                or any(options[key] != params[key] for key in expected_keys)):
            raise CodegenError("SM120 MLP down launch/compile recipe mismatch.")
        budgets = down.DOWN_BUDGETS if rows == 1 else down.DOWN_MULTIROW_BUDGETS
        if family == "iq4_q8_projection" and launch.get("maxnreg") in budgets:
            options = {**options, "maxnreg": launch["maxnreg"]}
    for key in ("num_warps","maxnreg","enable_static_shared"):
        if key not in launch or type(launch[key]) is not type(options[key]) or launch[key]!=options[key]:
            raise CodegenError(f"Q8 program option differs from selected call: {key}.")
    launch["compile_options"]=dict(options)


def cooperative_calls(selected, segment, pipeline):
    """Adapt the checked native calls to virtual CTA tiles of one launch."""
    from .iq4_q8_four_rows_renderer import cooperative_ptx

    prepares = [call for call in selected.values() if call['family'] == 'q8_1_prepare']
    projections = [call for call in selected.values() if call['family'] in {'iq4_q8_projection', 'iq4_q8_glu'}]
    glu = [call for call in projections if call['family'] == 'iq4_q8_glu']
    if (len(prepares) != 5 or len(projections) != 5 or len(glu) != 1
            or sum(bool(call.get('native_model_coarse')) for call in selected.values()) != 1
            or any(call['variant'] != 'q8_r003_v2' or call['constexprs']['ROWS'] != 4 for call in prepares)
            or any(call['variant'] != ('r038_glu_global_prefetch_v1' if call in glu else 'four_rows_native_v1')
                   or call['constexprs']['ROWS'] != 4 for call in projections)
            or any(call['internal_grid_barriers'] or 'grid_sync' in call.get('facts', {}).get('requires', ())
                   for call in selected.values())):
        raise CodegenError('Cooperative GDN requires the qualified four-row Q8 and native GDN calls.')
    if (pipeline is None or [stage['call'] for stage in pipeline['stages']] != [glu[0]['call']]
            or pipeline['handoffs'] or pipeline['auxiliary_events']
            or glu[0]['pipeline_commits_per_invocation'] != 0 or not glu[0]['no_shared_staging']):
        raise CodegenError('Cooperative GDN can only replace the independent R038 L2 prefetch role.')

    tasks = {call['call']: call['grid'][0] for call in prepares + projections}
    tasks[glu[0]['call']] = glu[0]['constexprs']['N']
    projection_ids = {call['call'] for call in projections}
    projections_by_prepare = {call['call'] + '.q8_prepare': call for call in projections}
    glu_id = glu[0]['call']
    projected_arguments = {}
    for event in segment:
        if event.get('call') not in projection_ids:
            continue
        call_id = event['call']
        args = event['arguments']
        if call_id == glu_id:
            if event['kind'] != 'pipeline_kernel_call' or event['trip_scoped_dynamic'] or event['trip_scoped_pipe']:
                raise CodegenError('Cooperative GDN requires one complete R038 consumer invocation.')
            endpoint_count = len(glu[0]['pipeline_consumer_parameters'])
            args = args.split(', ', endpoint_count)[endpoint_count]
        projected_arguments[call_id] = args
    for call in prepares + projections:
        selected[call['call']] = {**call, 'cooperative_tile': True}
        if call['variant'] == 'four_rows_native_v1':
            selected[call['call']]['native_ptx'] = cooperative_ptx(call)
    selected[glu_id]['bounded_prefetch'] = False

    events = []
    for event in segment:
        if event['kind'] == 'barrier' and event.get('scope') in {'grid', 'block'}:
            continue  # Every previous tile already has full-grid publication.
        if event['kind'] == 'drain':
            if not set(event['endpoints']) <= set(pipeline['consumer_endpoints']):
                raise CodegenError('Cooperative GDN cannot drop a foreign pipeline drain.')
            continue
        if (event['kind'] not in {'tir.kernel_call', 'pipeline_kernel_call'}
                or event.get('barrier_scope') == 'device'):
            raise CodegenError('Cooperative GDN requires straight-line chip-local effects.')
        call_id = event['call']
        event = {**event, 'kind': 'tir.kernel_call', 'barrier_before': False}
        if call_id == glu_id:
            event.update(symbol=glu[0]['symbol'], arguments=projected_arguments[glu_id])
        if call_id in tasks:
            event['cooperative_tasks'] = tasks[call_id]
            event['participation_active'] = 'True'
        elif not selected[call_id].get('native_model_coarse'):
            active = event.get('participation_active', 'True')
            event['participation_active'] = (
                'tl.program_id(0) == 0' if active == 'True' else f'(tl.program_id(0) == 0) & ({active})')
        if selected[call_id]['family'] == 'q8_1_prepare':
            # Prepare's typed result is the next projection's sole Q8 source.
            prepare = selected[call_id]
            projection = projections_by_prepare.get(call_id)
            if projection is None or projection['pointers'][0] != prepare['pointers'][1]:
                raise CodegenError('Cooperative prefetch is not bound to the prepared Q8 result.')
            projection_id = projection['call']
            cols = projection['constexprs'].get('COLS', 1)
            selected[projection_id]['prefetch_weights'] = dict(
                weights=projection['pointers'][1:3 if projection_id == glu_id else 2],
                cols=cols, row_bytes=136 * (projection['constexprs']['K'] // 256),
                n=projection['constexprs']['N'],
            )
            event['cooperative_prefetch'] = dict(
                symbol=projection['symbol'] + '__prefetch', arguments=projected_arguments[projection_id])
        events.extend((event, {'kind': 'barrier', 'scope': 'grid', 'reason': 'cooperative_publication'}))
    return events
