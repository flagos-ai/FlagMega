# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton structured native phases."""

import re

from flagmega.codegen.triton.candidates.norm.platforms.nvidia.sm120.norm_q8 import native_norm_entry
from flagmega.codegen.triton.programs.kernel_programs import ascend_program_options
from flagmega.errors import CodegenError


class StructuredNativePhases:
    def invoke_program(self, name, program, launch, environment, path):
        from flagmega.codegen.triton.candidates.recurrent.platforms.nvidia.sm120.gdn import (
            CONVOLUTION,
            RECURRENT,
            VARIANTS,
        )
        launch = {**launch, **ascend_program_options(self.descriptor.get("platform"), program["render_calls"])}
        if any(call["family"] == "gdn_recurrent" and call.get("corex_gdn_tiles") for call in program["render_calls"]):
            program, environment = _bind_corex_recurrent_scan(program, environment)
        calls = [call for call in program["render_calls"] if call["variant"] in (*VARIANTS, "sm120_two_pass")
                 or call["family"] in {"gqa_decode_attn", "gdn_fused_q8", "rms_qkv_proj", "rope_kv_cache_gqa_decode"}
                 or native_norm_entry(call)]
        if not calls:
            self.invoke(name, program, launch, environment, path=path)
            return

        # The coarse call retains its physical buffers and invocation lifetime.
        # Its phase entries run serially on the same stream.
        from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
        architecture = self.descriptor["target_architecture"]
        if (len(calls) != 1 or len(program["render_calls"]) != 1 or program["pipeline_schedule"] is not None
                or len(program["entry_events"]) != 1 or program["device_functions"]
                or launch["requires_grid_wide_sync"] or launch["grid"] != [1, 1, 1]
                or architecture not in {"sm90", "sm120"}):
            raise CodegenError("Native phases require one isolated, complete data owner.")
        call, = calls
        norm_entry = native_norm_entry(call)
        if norm_entry:
            self._invoke_native_norm(program, name, call, launch, environment, path, norm_entry)
            return
        tile = call.get("value_tile")
        warps = launch["num_warps"]
        default_cap = (
            None if call["family"] == "gqa_decode_attn" or call["variant"] == "sm120_two_pass"
            else 80 if call["variant"] == RECURRENT and (tile, warps) == (16, 2)
            else call["parameters"]["maxnreg"]
        )
        maxnreg = launch.get("maxnreg", default_cap)
        phases = _native_phase_geometry(architecture, call, warps, maxnreg, environment, launch, tile, CONVOLUTION)
        template = TritonTemplateRegistry().resolve(
            KernelTemplateSpec(call["family"], call["variant"], "nvidia", architecture))
        self._launch_native_phases(phases, call, architecture, environment, program, template, launch, name, path)

    def _invoke_native_norm(self, program, name, call, launch, environment, path, norm_entry):
        if program["symbol"] not in self.norm_entries:
            # The representative linear layer owns the canonical S2 trace entry.
            canonical_linear_rms = name == "decode_linear_0" and call["family"] == "add_rms_norm_q8"
            if name != self.module.entry and not canonical_linear_rms:
                norm_entry += "_" + re.sub(r"\W", "_", name)
            # Multiple same-family calls in one function each own an ABI.
            if norm_entry in self.symbols:
                norm_entry = self.fresh_symbol(norm_entry + "_")
            else:
                self.symbols.add(norm_entry)
            self.norm_entries[program["symbol"]] = norm_entry
        norm_entry = self.norm_entries[program["symbol"]]
        params = call["parameters"]
        warps, width, rows = params["num_warps"], params["hidden_size"], call["rows"]
        if call["family"] == "norm_apply_q8":
            grid = (width // (warps * 32 * call["groups_per_warp"]), 1 if call["col_share"] else rows, 1)
        elif call["family"] == "dual_rms_norm_q8":
            grid = (rows, 2, 1)
        elif call["family"] == "norm_apply":
            tile = params["tile"]
            grid = ((width + tile - 1) // tile, rows, 1)
        else:
            grid = (rows, 1, 1)
        compile_options = dict(num_warps=warps, num_ctas=1, num_stages=call["num_stages"],
                               maxnreg=None, enable_fp_fusion=False, enable_static_shared=False,
                               ptx_options="--minnctapersm=1")
        self.invoke(name, {**program, "symbol": norm_entry},
                    {**launch, "grid": list(grid), "compile_options": compile_options}, environment, path=path)

    def _launch_native_phases(self, phases, call, architecture, environment, program, template, launch, name, path):
        for phase, grid, num_warps, cap in phases:
            phase_call = {**call, "native_phase": phase}
            entry_phase = phase
            specialize = None
            if architecture == "sm90" and phase == "rope_kv_cache_gqa_decode":
                advance = environment.get(call["advance"])
                if (call["parameters"].get("specialize_advance", False) and advance
                        and advance["kind"] == "immediate" and type(advance["value"]) is bool):
                    specialize = advance["value"]
                    phase_call["advance"] = str(specialize)
                    if specialize:
                        entry_phase += "_advance"
            if architecture == "sm90" or call["family"] in {"gdn_fused_q8", "gqa_decode_attn"}:
                key = (program["symbol"], entry_phase, specialize)
                if key not in self.native_entries:
                    canonical = f"flagmega_{self.module.entry}_{entry_phase}"
                    if canonical in self.symbols:
                        canonical = self.fresh_symbol(canonical + "_")
                    else:
                        self.symbols.add(canonical)
                    self.native_entries[key] = canonical
                symbol = self.native_entries[key]
            else:
                symbol = f"{program['symbol']}_{phase}"
            if architecture == "sm90" and phase == "rope_kv_cache_gqa_decode":
                # The projection leaves the table and historical cache slots
                # untouched, so the attention CTA can prefetch history.
                phase_call["prefetch_history"] = bool(
                    self.launches and self.launches[-1]["entry_symbol"] in self.pdl_projection_entries
                )
            if architecture == "sm90" and phase == "rms_qkv_proj":
                phase_call["persistent"] = grid[0] < call["n_total"] // call["parameters"]["tile_n"]
                self.pdl_projection_entries.add(symbol)
            phase_program = {**program, "symbol": symbol, "num_warps": num_warps,
                             "render_calls": [phase_call],
                             "kernel_templates": (template,)}
            phase_launch = {**launch, "grid": list(grid), "num_warps": num_warps,
                            **({"maxnreg": cap} if cap is not None else {}), "program_kind": "ordinary"}
            if (architecture == "sm90" or call["family"] == "gdn_fused_q8") and cap is None:
                phase_launch.pop("maxnreg", None)
            self.invoke(name, phase_program, phase_launch, environment, path=path)


def _native_phase_geometry(architecture, call, warps, maxnreg, environment, launch, tile, convolution_variant):
    if architecture == "sm90":
        if call["family"] == "rms_qkv_proj":
            parameters = call["parameters"]
            tiles = call["n_total"] // parameters["tile_n"]
            ctas_per_sm = parameters.get("ctas_per_sm")
            if ctas_per_sm is not None:
                tiles = min(tiles, parameters["sm_count"] * ctas_per_sm)
            phases = [("rms_qkv_proj", (tiles, 1, 1), warps, maxnreg)]
        elif call["family"] == "rope_kv_cache_gqa_decode":
            heads_per_cta = call.get("q_heads_per_cta", call["num_q_heads"] // call["num_kv_heads"]
                                     if call.get("group_gqa") else 1)
            grid_x = (call["num_q_heads"] // heads_per_cta) * call.get("split_kv", 1)
            phases = [("rope_kv_cache_gqa_decode", (grid_x, 1, 1), warps, maxnreg)]
            advance = environment.get(call["advance"])
            if not call.get("inline_advance_seq") and call["advance"] != "False" and not (
                    advance and advance["kind"] == "immediate" and advance["value"] is False):
                phases.append(("gqa_advance_seq", (1, 1, 1), 1, None))
        else:
            raise CodegenError("Unsupported native SM90 phase family.")
    elif call["family"] == "gqa_decode_attn":
        rows = call.get("rows", 1)
        if rows == 1:
            phases = [("gqa_decode_attn_fused", (call["num_q_heads"], 1, 1), warps, None)]
        else:
            parameters = call["parameters"]
            heads, row_tile = parameters["heads_per_cta"], parameters["rows_per_cta"]
            grid = (call["num_q_heads"] // heads, (rows + row_tile - 1) // row_tile, 1)
            cap = launch.get("maxnreg", parameters["maxnreg"])
            phases = [("gqa_decode_attn_fused_m", grid, parameters["num_warps"], cap)]
        advance = environment.get(call["advance"])
        if not (advance and advance["kind"] == "immediate" and not advance["value"]):
            phases.append(("gqa_advance_seq", (1, 1, 1), 1, None))
    elif call["family"] == "gdn_fused_q8":
        parameters = call["parameters"]
        prep_grid = call["prep_grid"]
        prep_warps = parameters.get("prep_num_warps", 4)
        prep_cap = parameters.get("prep_maxnreg", 64)
        phases = (("program_6_prep_fused", (prep_grid, 1, 1), prep_warps, prep_cap),
                  ("program_6_core_fused", (call["num_value_heads"], call["value_dim"] // tile, 1), warps, maxnreg))
    elif call["variant"] == "sm120_two_pass":
        phases = (("partials", (call["partials"], call["batch"], 1), warps, None),
                  ("finalize", (call["batch"], 1, 1), 4, None))
    elif call["variant"] == convolution_variant:
        phases = (("conv", (80, 1, 1), warps, maxnreg),)
    else:
        phases = (("prep", (128, 1, 1), 4, 64),
                  ("core", (48, 128 // tile, 1), warps, maxnreg),
                  ("rms", (48, 1, 1), 1, 64))
    return phases


def _bind_corex_recurrent_scan(program, environment):
    """Give both CoreX buckets a plain, unspecialized token-count parameter."""
    call, = program["render_calls"]
    tokens = call["active_rows"]
    names = program["signature_arguments"]
    typed = program["typed_signature_arguments"]
    scalars = program["scalar_arguments"]
    if call["local_m"] == 1:
        if tokens in names or tokens in environment:
            raise CodegenError("CoreX GDN decode scan argument collides with the function ABI.")
        event, = program["entry_events"]
        arguments = [*call["arguments"], tokens]
        program = {**program,
                   "render_calls": [{**call, "arguments": arguments, "signature": ", ".join(arguments)}],
                   "entry_events": [{**event, "arguments": ", ".join([event["arguments"], tokens])}]}
        names = [*names, tokens]
        typed = [*typed, tokens]
        scalars = [*scalars, tokens]
        environment = {**environment, tokens: dict(kind="immediate", dtype="int32", value=1)}
    if tokens not in scalars or tokens not in names or tokens not in environment:
        raise CodegenError("CoreX GDN recurrence requires an unspecialized token count.")
    return {**program, "signature_arguments": names, "typed_signature_arguments": typed,
            "scalar_arguments": scalars, "signature": ",\n    ".join(typed)}, environment
