# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Cycle estimates for legacy catalog implementations with fixed launch ABIs."""

from math import ceil, prod

from flagmega.compiler.core.codegen.triton.families.legacy_workload import CostContext, _shape
from flagmega.ir import local_tensor_type
from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_of
from flagmega.ir.tir.kernels.microkernel_registry import MicroKernelCostContext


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
    if implementation.family.startswith("routed_bank") or params.get("iq4_schedule"):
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
    if implementation.family == "paged_attention_gated_combine" and isinstance(context, MicroKernelCostContext):
        dispatch = kernel_dispatch_of(context.function)
        out = local_tensor_type(context.function.parameter_map[dispatch.outputs[0]].type)
        extent = prod(_shape(out))
        tile = params["elements_per_program"]
        mem *= ceil(extent / tile) * tile / extent
    if implementation.family == "staged_routing":
        # The single-warp tile avoids CTA-wide reductions over sorted routes.
        if implementation.variant == "warp":
            mem /= max(1, 4 / warps) * 4
        mem *= params["elements_per_program"]
    return mem, l2, streaming


def _tensor_macs_per_sm_cycle(topology, capability, max_ctas, implementation, context) -> float:
    mma_v3 = bool(getattr(capability, "supports_mma_v3", False))
    target = getattr(context, "target", None)
    hardware = getattr(target, "hardware", None)
    if hardware is not None and (peak := hardware.peak_tflops_for("bfloat16")) > 0 and topology.clock_mhz > 0:
        unit_count = hardware.compute.count or topology.sm_count
        if unit_count > 0:
            # 1 MAC = 2 FLOPs; TFLOPS / (SMs * MHz) * 1e6 = FLOPs/SM/cycle.
            derived = (peak * 1e6) / (2.0 * unit_count * topology.clock_mhz)
            if implementation.family == "block_fp8" and mma_v3:
                derived *= 2.0
            return derived
    tensor_macs = 512 if max_ctas == 16 else 2048 if mma_v3 else 1024
    if implementation.family == "block_fp8" and mma_v3:
        tensor_macs *= 2
    return float(tensor_macs)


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
    if implementation.family == "gdn_recurrent" and facts.get("whole_head_cta"):
        # The direct entries duplicate the input preparation and output
        # normalization across state tiles. Phased entries materialize both.
        if not facts.get("phased_whole_head"):
            compute *= 4
            # Direct kernels join state tiles inside a head through global
            # scratch, even when there is no grid-wide barrier.
            compute += 2 * topology.grid_sync_cycles
        elif warps == 1:
            # Warp-only state slices issue twice as many loads and stores for
            # their narrow value columns and share fewer contiguous sectors.
            compute *= 4
            mem *= 1.3
    if implementation.variant == "wgmma" and implementation.family in ("kda_input_projection", "partitioned_linear"):
        # A dedicated producer warpgroup reserves CTA resources in every
        # stage of the fused entry, including the unrelated SIMT stages.
        mem += topology.grid_sync_cycles
    if implementation.family == "gated_block_fp8" and dp4a:
        if warps > tile:
            # Split-K adds a CTA reduction and rereads the activation tile.
            compute *= warps / tile
            mem *= warps / tile
        if params.get("iq4_int8_dp4a"):
            compute *= 0.75
        if warps > 16:
            mem *= warps / 16
            compute *= warps / 16
    if implementation.family in ("routed_bank_gate_up", "routed_bank_down"):
        # Staging amortizes activation/header loads over the output tile.
        # Streaming weights leave cache capacity available for that staging.
        if params.get("pre_load"):
            if streaming:
                mem *= 0.86
        else:
            mem *= 1.18
        if warps > 16:
            compute *= warps / 16
            mem *= warps / 16
        if registers >= floor:
            mem *= 1 + (registers - floor) / 256
    if implementation.family == "gated_residual_inject" and warps > 4:
        penalty = (warps / 4) ** 2
        compute *= penalty
        mem *= penalty
    if implementation.family == "dense_matmul" and implementation.variant == "mma" and work.rows > 1:
        # Unpacked tiled TC loads reuse the same K tile over the local rows.
        compute *= 0.75
    return mem, compute
