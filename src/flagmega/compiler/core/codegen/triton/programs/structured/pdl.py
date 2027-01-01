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

    _mark_readonly_prefetch_predecessors(projected, entries)


def _mark_readonly_prefetch_predecessors(projected, entries):
    """Allow an early trigger only when every invocation leads to independent prefetch."""
    programs = projected["programs"]
    prefetch_entries = {
        program["symbol"] for program in programs
        if program.get("handles_pdl") and len(program["render_calls"]) == 1
        and program["render_calls"][0].get("readonly_pdl_prefetch")
    }
    if not prefetch_entries:
        return
    launches = projected["kernels"]
    ordered = tuple(
        launch["entry_symbol"] in entries and not launch.get("dynamic_grid_expressions")
        and not any(value for key, value in launch.items() if key.startswith(("fork_", "join_")))
        for launch in launches
    )
    successors = {
        index for index, following in enumerate(launches[1:])
        if ordered[index] and ordered[index + 1] and following["entry_symbol"] in prefetch_entries
    }
    eligible = {launches[index]["entry_symbol"] for index in successors}
    eligible.difference_update(
        launch["entry_symbol"] for index, launch in enumerate(launches) if index not in successors
    )
    for program in programs:
        if program["symbol"] in eligible and not program.get("handles_pdl"):
            program["release_for_readonly_prefetch"] = True


def attach_device_ragged_state_advance(module, descriptor, projected):
    """Advance singleton ragged decode state inside the first single-CTA program."""
    if not (module.metadata.get("single_gpu_ordinary_decode") and module.metadata.get("nvidia_pdl")):
        return
    launches = projected.get("kernels") or ()
    programs = projected.get("programs") or ()
    if not launches or not programs:
        return
    first_launch = launches[0]
    first_symbol = first_launch.get("entry_symbol")
    if (
        first_launch.get("grid") != [1, 1, 1]
        or first_launch.get("dynamic_grid_expressions")
        or sum(1 for item in launches if item.get("entry_symbol") == first_symbol) != 1
    ):
        return
    first_program = next((item for item in programs if item["symbol"] == first_symbol), None)
    if first_program is None or first_program.get("pipeline_schedule") is not None:
        return
    from flagmega.ir import RefType
    from flagmega.ir.schemas.states.paged_attention import (
        is_ragged_paged_type,
        paged_attention_state_config_from_type,
    )

    entry = module.function_map[module.entry]
    state_param = None
    state_config = None
    positions_param = None
    for value in entry.parameters:
        node = module.node_map[value]
        if isinstance(node.type, RefType) and is_ragged_paged_type(node.type):
            config = paged_attention_state_config_from_type(node.type)
            if config.is_singleton_ragged:
                state_param, state_config = value, config
        elif node.attrs.get("name") == "positions":
            positions_param = value
    if state_param is None or state_config is None or positions_param is None:
        return
    args = descriptor.get("runtime_binding", {}).get("arguments", ())
    by_buffer = {item["buffer"]: item["name"] for item in args if item.get("role") == "parameter"}
    positions_name = next(
        (item["name"] for item in args if item.get("role") == "parameter" and item.get("value") == positions_param),
        None,
    )
    seq_lens = by_buffer.get(f"{state_param}.seq_lens")
    slot_mapping = by_buffer.get(f"{state_param}.slot_mapping")
    block_table = by_buffer.get(f"{state_param}.block_table")
    sig = set(first_program.get("signature_arguments", descriptor.get("signature_arguments", ())))
    if not (positions_name and seq_lens and slot_mapping and block_table):
        return
    if not {positions_name, seq_lens, slot_mapping, block_table} <= sig:
        return
    first_program["ragged_state_advance"] = {
        "positions": positions_name,
        "seq_lens": seq_lens,
        "slot_mapping": slot_mapping,
        "block_table": block_table,
        "block_size": int(state_config.block_size),
        "max_sequence_length": int(state_config.max_sequence_length),
    }
    projected["device_advances_ragged_state"] = True


def _pool_workspace_arg(program):
    return next((arg for arg in program.get("signature_arguments", ()) if arg.endswith("pool_workspace")), None)


def _single_call_program(programs, predicate):
    matched = [
        item for item in programs
        if len(item.get("render_calls", ())) == 1
        and len(item.get("entry_events", ())) == 1
        and _pool_workspace_arg(item) is not None
        and predicate(item["render_calls"][0])
    ]
    return matched[0] if len(matched) == 1 else None


def _verify_sum_sq_alternation(launches, qkv_sym, o_sym, down_sym, vocab_sym):
    state = "ready"
    layers = 0
    saw_vocab = False
    for launch in launches[1:]:
        sym = launch.get("entry_symbol")
        if sym == qkv_sym:
            if state != "ready" or saw_vocab:
                return False
            state = "read"
        elif sym == o_sym:
            if state != "read" or saw_vocab:
                return False
            state = "cleared"
        elif sym == down_sym:
            if state != "cleared" or saw_vocab:
                return False
            state = "ready"
            layers += 1
        elif sym == vocab_sym:
            if state != "ready" or layers == 0 or saw_vocab:
                return False
            saw_vocab = True
            state = "done"
    return saw_vocab and state == "done"


def attach_pdl_norm_sum_sq(module, descriptor, projected):
    """Share a 32-float RMSNorm sum-of-squares sidecar across PDL decode layers."""
    if not (module.metadata.get("single_gpu_ordinary_decode") and module.metadata.get("nvidia_pdl")):
        return
    launches = projected.get("kernels") or ()
    programs = projected.get("programs") or ()
    if not launches or not programs:
        return
    by_symbol = {item["symbol"]: item for item in programs}
    vocab_progs = [
        item for item in programs
        if len(item.get("render_calls", ())) == 1
        and item["render_calls"][0].get("family") == "dense_rms_logits_argmax"
        and item["render_calls"][0].get("partials_pool_byte_offset") is not None
    ]
    if len(vocab_progs) != 1:
        return
    vocab_prog = vocab_progs[0]
    vocab_call = vocab_prog["render_calls"][0]
    k = int(vocab_call["k"])
    grid_p = int(vocab_call["grid_p"])
    if k <= 0 or (k & (k - 1)) != 0:
        return
    first_launch = launches[0]
    first_prog = by_symbol.get(first_launch.get("entry_symbol"))
    if (
        first_prog is None
        or first_launch.get("grid") != [1, 1, 1]
        or not first_prog.get("render_calls")
        or "workspace" not in first_prog.get("signature_arguments", ())
    ):
        return
    embed_call = first_prog["render_calls"][0]
    if (
        embed_call.get("family") != "embedding"
        or int(embed_call.get("rows", 0)) != 1
        or int(embed_call.get("weight_hidden", 0)) != k
        or not str(embed_call.get("result", "")).startswith("workspace")
    ):
        return
    qkv_prog = _single_call_program(
        programs,
        lambda c: (
            c.get("family") == "qkv_cache_projection"
            and c.get("pipelined_qkv_weights") in (2, 3, 4)
            and int(c.get("hidden_size", 0)) == k
            and int(c.get("block_k", 0)) in (k // 4, k // 8)
        ),
    )
    o_prog = _single_call_program(
        programs,
        lambda c: (
            c.get("family") == "dense_matmul_residual"
            and c.get("pipelined_o_residual")
            and int(c.get("n", 0)) == k
        ),
    )
    down_prog = _single_call_program(
        programs,
        lambda c: (
            c.get("family") == "dense_matmul_residual"
            and c.get("pipelined_down_residual")
            and int(c.get("n", 0)) == k
        ),
    )
    if qkv_prog is None or o_prog is None or down_prog is None:
        return
    if not _verify_sum_sq_alternation(
        launches, qkv_prog["symbol"], o_prog["symbol"], down_prog["symbol"], vocab_prog["symbol"],
    ):
        return

    sum_sq_bytes = int(vocab_call["partials_pool_byte_offset"]) + (2 * grid_p + 2) * 4
    first_prog["init_norm_sum_sq"] = {
        "hidden_ptr": embed_call["result"],
        "width": k,
        "sum_sq_offset": sum_sq_bytes,
    }
    for prog, attr in (
        (qkv_prog, "sum_sq_ptr"),
        (o_prog, "clear_sum_sq_ptr"),
        (down_prog, "sum_sq_ptr"),
    ):
        pool_arg = _pool_workspace_arg(prog)
        ptr_expr = f"({pool_arg}.to(tl.pointer_type(tl.uint8)) + {sum_sq_bytes}).to(tl.pointer_type(tl.float32))"
        call = prog["render_calls"][0]
        event = prog["entry_events"][0]
        call[attr] = "_fm_sum_sq"
        call["signature"] = f"{call['signature']}, _fm_sum_sq"
        event["arguments"] = f"{event['arguments']}, {ptr_expr}"
    vocab_call["use_sum_sq"] = True
