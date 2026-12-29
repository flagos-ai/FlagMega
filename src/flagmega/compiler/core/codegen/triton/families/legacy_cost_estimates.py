# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Cycle estimates for legacy catalog implementations with fixed launch ABIs."""

from math import ceil

from flagmega.compiler.core.codegen.triton.cost_hooks import family_cost_hooks
from flagmega.compiler.core.codegen.triton.families.legacy_workload import CostContext


def _estimate_memory_cycles(
    topology,
    work,
    tc,
    grid,
    params,
    implementation,
    requires,
    pipelined,
    q6_prepared,
    coverage,
    occupancy,
    wave_efficiency,
    spill,
    sm_count,
    warps,
    waves,
    context,
):
    hooks = family_cost_hooks(implementation.family)
    dram = topology.dram_bandwidth_gbps * 1000 / topology.clock_mhz
    l2 = 4 * dram
    read_bytes = work.read_bytes
    if work.rows > 1 and not tc:
        read_bytes += (work.rows - 1) * work.weight_bytes
    working_set = read_bytes + work.write_bytes
    reused_activation = work.activation_bytes * (grid - 1)
    cache = (params.get("cache") or params.get("weight_cache") or params.get("cache_modifier")
             or params.get("dp4a_cache") or params.get("iq4_weight_cache") or params.get("state_load_modifier"))
    evict = (cache in (".cs", 1) or params.get("eviction_policy") == "evict_first"
             or params.get("iq4_schedule") == "pipelined_cs")
    streaming = bool(evict or params.get("streaming_load") or (isinstance(cache, str) and cache.startswith(".L2::")))
    l2_fraction = (0.85 if working_set <= topology.l2_cache_bytes / 2 and not evict
                   else 0.35 if topology.l2_cache_bytes / 2 < working_set <= topology.l2_cache_bytes else 0.0)
    if (hooks is not None and hooks.zero_l2_fraction) or params.get("iq4_schedule"):
        # Routed populations and layer-local streaming projections rotate
        # their weights between steps. Repeated activation reads still hit L2.
        l2_fraction = 0
    elif params.get("dp4a_pipeline"):
        l2_fraction *= 0.15

    cache_factor = 0.94 if streaming and working_set > topology.l2_cache_bytes / 4 else 1
    bandwidth = l2_fraction * l2 + (1 - l2_fraction) * dram
    efficiency = (
        0.96
        if "tma" in requires and "warp_specialize" in requires
        else 0.92
        if pipelined
        else 0.82
        if params.get("prefetch")
        or tc
        or params.get("coalesced128")
        or params.get("iq4_schedule")
        or params.get("iq4_int8_dp4a")
        or q6_prepared
        or implementation.variant == "split_n_gemv"
        else 0.55
    )
    bandwidth_factor = coverage * occupancy * efficiency * wave_efficiency
    mem = cache_factor * working_set / (bandwidth * bandwidth_factor) * spill
    if work.activation_bytes and work.activation_bytes <= topology.l2_cache_bytes:
        # Per-CTA activation reads come from L2 once the first tile has
        # populated it. Hopper also coalesces operand reads within each tile.
        mem += reused_activation / (l2 * bandwidth_factor)
    if q6_prepared:
        # Q6 applies one reduction per output row. An additional warp level
        # requires a shared-memory exchange and a CTA barrier for each tile.
        mem += ceil(grid / sm_count) * 80 * (warps.bit_length() - 1)
    if implementation.variant == "split_n_gemv":
        # Each warp issues its share of a reduction tile. Spread the fixed
        # instruction and reduction cost over the N rows owned by that CTA.
        mem += waves * ceil(work.reduction / params["block_k"]) * (32 + 4 * warps)
    if hooks is not None and hooks.memory_adjust is not None:
        mem = hooks.memory_adjust(
            mem=mem, implementation=implementation, params=params, warps=warps, context=context,
        )
    return mem, l2, streaming


def _tensor_macs_per_sm_cycle(topology, capability, max_ctas, implementation, context) -> float:
    hooks = family_cost_hooks(implementation.family)
    mma_v3 = bool(getattr(capability, "supports_mma_v3", False))
    scale = (
        hooks.tensor_macs_scale(mma_v3=mma_v3, implementation=implementation)
        if hooks is not None and hooks.tensor_macs_scale is not None
        else 1.0
    )
    target = getattr(context, "target", None)
    hardware = getattr(target, "hardware", None)
    if hardware is not None and (peak := hardware.peak_tflops_for("bfloat16")) > 0 and topology.clock_mhz > 0:
        unit_count = hardware.compute.count or topology.sm_count
        if unit_count > 0:
            # 1 MAC = 2 FLOPs; TFLOPS / (SMs * MHz) * 1e6 = FLOPs/SM/cycle.
            return float((peak * 1e6) / (2.0 * unit_count * topology.clock_mhz) * scale)
    tensor_macs = 512 if max_ctas == 16 else 2048 if mma_v3 else 1024
    return float(tensor_macs * scale)


def _dequant_overhead(implementation, params, context) -> float:
    if (explicit := params.get("dequant_overhead")) is not None:
        return float(explicit)
    encoding = implementation.contract.get("weight_encoding")
    if encoding is None and isinstance(context, CostContext):
        encoding = context.node.attrs.get("weight_encoding")
    if not encoding:
        return 0.0
    if params.get("iq4_schedule") == "fp32_simt" or "v4" in implementation.variant:
        return 1.5
    from flagmega.ir.types.quantized_type import quant_encoding

    try:
        spec = quant_encoding(str(encoding).lower())
        return 6.0 if spec.bits_per_weight < 8 else 2.0
    except Exception:
        return 6.0


def _estimate_compute_cycles(
    topology,
    tc,
    max_ctas,
    capability,
    implementation,
    work,
    dp4a,
    params,
    grid,
    sm_count,
    context,
    active,
    wave_efficiency,
    spill,
):
    simt = topology.simt_fma_per_sm_cycle
    throughput = simt
    dequant = quantize = 0
    if tc:
        tensor_macs = _tensor_macs_per_sm_cycle(topology, capability, max_ctas, implementation, context)
        throughput = tensor_macs * min(1, work.rows / 16)
    elif dp4a:
        throughput *= 4
        if not params.get("prequantize_q8_1"):
            quantize = grid * work.reduction * 3 / (sm_count * simt)
    else:
        dequant = _dequant_overhead(implementation, params, context)
    compute = work.macs * (1 + dequant) / (active * throughput * wave_efficiency) * spill + quantize
    return compute


def _adjust_family_cycles(
    params, mem, warps, compute, implementation, facts, topology, dp4a, tile, streaming, registers, floor, work
):
    if params.get("dp4a_vector_header"):
        # Four vector lanes share each scale and minimum load. The aligned
        # header pipeline also overlaps decode with the next K block load.
        mem *= 0.55 if params.get("dp4a_tile_n", 0) >= warps else 1
        compute *= 0.8
    hooks = family_cost_hooks(implementation.family)
    if hooks is not None and hooks.cycle_adjust is not None:
        mem, compute = hooks.cycle_adjust(
            params=params, mem=mem, warps=warps, compute=compute,
            implementation=implementation, facts=facts, topology=topology,
            dp4a=dp4a, tile=tile, streaming=streaming, registers=registers,
            floor=floor, work=work,
        )
    return mem, compute
