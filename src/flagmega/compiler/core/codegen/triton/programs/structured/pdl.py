# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton structured pdl."""

from flagmega.abi.programs.contracts import pdl_ordered_entries


def enable_bounded_pdl(projected):
    """Enable PDL after all stream routing and program rewrites are known."""
    launches = projected["kernels"]
    entries = pdl_ordered_entries(launches)
    shared_entries = {launch["entry_symbol"] for launch in launches if launch.get("stream_index") == 2}
    for program in projected["programs"]:
        calls = program["render_calls"]
        if program.get("pipeline_schedule") is not None or any(
            "cold_stage_phase" in call for call in calls
        ):
            entries.discard(program["symbol"])
        if program["symbol"] not in entries:
            continue
        program["launch_pdl"] = True
        if len(calls) == 1:
            call, = calls
            if (call.get("q6_verify_m8") and not call.get("verify_prepare")
                    or call.get("hc8_mix_phase") in ("_hc8_down", "collapse")
                    or call.get("hc8_verify_m8") and not call.get("hc8_mix_phase")
                    or call.get("family") == "fp32_router_logits"
                    and (call.get("variant") == "warp_fma"
                         or call.get("parameters", {}).get("mma_verify_pipeline")
                         or (call.get("variant") == "mma" and program["symbol"] in shared_entries))
                    or call.get("jit_entry") == "grouped_project_compact_m8"
                    or call.get("compact_resident_down_prefetch") and call.get("jit_entry") == "quantize_activated_m8"
                    or call.get("variant") == "sm120_q6_k_dp4a" and call.get("native_phase") in ("prep", "dp4a")
                    or call.get("variant") == "sm120_q8_dp4a_m8" and call.get("native_phase") in ("prep", "dp4a")
                    or call.get("family") == "hc_norm_down"
                    and call.get("variant") == "sm120_hc8_norm_dp4a_m8"
                    and call.get("native_phase") in ("inject_norm_q8", "dp4a", "up_collapse")
                    or call.get("family") == "hc_up_collapse" and call.get("variant") == "sm120_hc8_up_tc_m8"
                    or call.get("family") == "routed_nvfp4_mlp"
                    and call.get("variant") == "sm120_compact_m8"
                    and call.get("native_phase") in (
                        "plan", "plan_quant_x", "res_gate_up", "res_quant_act", "res_down",
                        "cold_gate_up", "cold_quant_act", "cold_down", "combine",
                    )
                    or call.get("family") == "dense_matmul" and call.get("variant") == "sm120_router_warp_fma"
                    or call.get("handles_pdl")):
                program["handles_pdl"] = True
    for launch in launches:
        if launch["entry_symbol"] in entries:
            launch["launch_pdl"] = True
