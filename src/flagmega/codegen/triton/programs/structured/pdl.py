# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton structured pdl."""

from itertools import pairwise

from flagmega.abi.programs.contracts import pdl_ordered_entries
from flagmega.codegen.triton.programs.structured.bindings import _pointer, _walk
from flagmega.ir.tir import KernelInvoke, PrimFunctionCall


class StructuredPdlBindings:
    def route_norm_sum_sq(self):
        """Reuse two shard slots only for a complete, ordered residual/norm chain."""
        programs = {p["symbol"]: p for p in self.programs}
        entries = [programs[launch["entry_symbol"]] for launch in self.launches]
        plan_calls = {
            name: {stmt.call_id: stmt for stmt in _walk(function.body)
                   if isinstance(stmt, (KernelInvoke, PrimFunctionCall))}
            for name, function in self.module.execution_function_map.items()
        }
        root = self.module.entry

        def actual(launch, formal, result=False):
            name = root
            frames = []
            for part in launch["call_path"]:
                frame = plan_calls[name].get(part)
                if not isinstance(frame, PrimFunctionCall):
                    return None
                frames.append((name, frame))
                name = frame.callee
            statement = plan_calls[name].get(launch["calls"][0])
            if not isinstance(statement, KernelInvoke):
                return None
            bindings = statement.results if result else statement.arguments
            value = next((b.actual for b in bindings if b.formal == formal), None)
            if value is None:
                return None
            while frames:
                parent, frame = frames[-1]
                outer = next((b.actual for b in (*frame.arguments, *frame.results) if b.formal == value), None)
                if outer is None:
                    break
                frames.pop()
                name, value = parent, outer
            return name, tuple(launch["call_path"][:len(frames)]), value

        def feeds(producer, consumer, formal):
            value = actual(self.launches[producer], "result", result=True)
            return value is not None and value == actual(self.launches[consumer], formal)

        layer_roles = ("rms_qkv_proj", "rope_kv_cache_gqa_decode", "matmul_residual",
                       "rms_dense_matmul_glu", "matmul_residual")
        calls = [p["render_calls"][0] for p in entries[1:] if len(p["render_calls"]) == 1]
        head_launches = 1 if calls and calls[-1].get("inline_merge", False) else 2
        head_index = len(entries) - head_launches
        if (len(calls) != len(entries) - 1 or len(calls) < 5 + head_launches
                or (len(calls) - head_launches) % 5
                or not all(launch["launch_pdl"] for launch in self.launches)
                or {c["family"] for c in entries[0]["render_calls"]} != {"embedding", "rotary_embedding"}):
            return
        head = calls[head_index - 1]
        scratch = head.get("norm_shards_workspace")
        if (not scratch or head["phase"] != "body"
                or (head_launches == 2 and calls[-1].get("phase") != "merge")):
            return
        specs = {}
        for first in range(1, head_index, 5):
            qkv, attn, output, glu, down = range(first, first + 5)
            roles = tuple(c["variant"] if c["family"] == "sm90_pdl_gemv" else c["family"]
                          for c in calls[qkv - 1:down])
            if (roles != layer_roles or not calls[attn - 1].get("pre_rotated")
                    or calls[glu - 1]["norm_mode"] != "smem_1bar"
                    or not feeds(output, glu, "value") or not feeds(glu, down, "value")
                    or not feeds(output, down, "residual")
                    or (qkv > 1 and not feeds(qkv - 1, qkv, "hidden"))):
                return
            specs.update({qkv: ("qkv", qkv > 1), output: ("output", qkv > 1),
                          glu: ("glu", None), down: ("down", None)})
        if (head["norm_mode"] != "smem_1bar"
                or not feeds(head_index - 1, head_index, "value")):
            return
        specs.update((index, ("head", None)) for index in range(head_index, len(entries)))
        if any((not entries[i]["entry_events"] or len(entries[i]["entry_events"]) != 1)
               for i in specs):
            return

        # The head owns the entry-frame allocation for the entire invocation.
        # Each residual clears the slot last read by the opposite norm, and
        # the head merge clears the final slot after consuming its partials.
        workspace = _pointer(self.root_environment[scratch[0]], "float32", scratch[1])
        bound_roles = {}
        self._bind_routed_norm_phases(specs, entries, bound_roles, workspace)

    def _bind_routed_norm_phases(self, specs, entries, bound_roles, workspace):
        for index, (role, _active) in specs.items():
            launch, program = self.launches[index], entries[index]
            symbol = program["symbol"]
            previous_role = bound_roles.setdefault(symbol, role)
            if previous_role != role:
                return
        for index, (role, active) in specs.items():
            launch, program = self.launches[index], entries[index]
            call, = program["render_calls"]
            sharded_tasks = call.get("sharded_tasks")
            if sharded_tasks is not None and call.get("phase") != "merge":
                launch["grid"] = [sharded_tasks, *launch["grid"][1:]]
                if "task_owner_partition" in launch:
                    launch["task_owner_partition"] = {
                        **launch["task_owner_partition"],
                        "tasks_per_owner": sharded_tasks,
                    }
            sharded_maxnreg = call.get("sharded_maxnreg")
            if sharded_maxnreg is not None and call.get("phase") != "merge":
                launch["maxnreg"] = sharded_maxnreg
            argument = "_flagmega_norm_sum_sq"
            bound = ["_flagmega_norm_shards_active"] if active is not None else []
            launch["argument_bindings"].append(dict(workspace))
            if bound:
                launch["argument_bindings"].append(dict(kind="immediate", dtype="bool", value=active))
            if argument in program["signature_arguments"]:
                continue
            names = [argument, *bound]
            formals = [argument, *(f"{name}: tl.int1" for name in bound)]
            program["signature_arguments"] = [*program["signature_arguments"], *names]
            program["typed_signature_arguments"] = [*program["typed_signature_arguments"], *formals]
            program["scalar_arguments"] = [*program["scalar_arguments"], *bound]
            program["signature"] = ",\n    ".join(program["typed_signature_arguments"])
            call, = program["render_calls"]
            call = {**call, "arguments": [*call["arguments"], *names],
                    "signature": ", ".join([*call["arguments"], *names])}
            event, = program["entry_events"]
            program.update(
                render_calls=[call],
                entry_events=[{**event, "arguments": ", ".join([event["arguments"], *names])}],
            )
            if role == "qkv":
                call.update(sum_sq_input=f"({argument} + 32)", norm_shards_active=bound[0])
            elif role == "output":
                call.update(sharded_sum_output=True, sum_sq_output=argument,
                            sharded_sum_input=True, sum_sq_input=f"({argument} + 32)", clear_shards=bound[0])
            elif role == "down":
                call.update(sharded_sum_output=True, sum_sq_output=f"({argument} + 32)",
                            sharded_sum_input=True, sum_sq_input=argument)
            else:
                call.update(sharded_sum_input=True, sum_sq_input=f"({argument} + 32)" if role == "head" else argument)
            if sharded_tasks is not None:
                call["partials"] = sharded_tasks

    def specialize_sm90_pdl_final_residual(self):
        """Specialize residual launches that immediately precede a PDL vocabulary head."""
        from copy import deepcopy

        programs = {program["symbol"]: program for program in self.programs}
        specialized = {}
        for previous, following in pairwise(self.launches):
            if not (previous["launch_pdl"] and following["launch_pdl"]):
                continue
            program = programs[previous["entry_symbol"]]
            residual = program["render_calls"]
            head = programs[following["entry_symbol"]]["render_calls"]
            if len(residual) != 1 or len(head) != 1:
                continue
            residual, head = residual[0], head[0]
            if (residual["family"] != "sm90_pdl_gemv" or residual["variant"] != "matmul_residual"
                    or head["family"] != "sm90_pdl_gemv" or head["variant"] != "rms_lm_head_argmax"):
                continue
            mode = residual.get("final_release_mode")
            if mode is None or mode == residual.get("release_mode"):
                continue
            original = program["symbol"]
            if original not in specialized:
                clone = deepcopy(program)
                symbol = f"{original}_final"
                if symbol in self.symbols:
                    symbol = self.fresh_symbol(symbol + "_")
                else:
                    self.symbols.add(symbol)
                clone["symbol"] = symbol
                clone.update(render_calls=[{**residual, "release_mode": mode}])
                self.programs.append(clone)
                specialized[original] = symbol
            previous["entry_symbol"] = specialized[original]

        if specialized:
            used = {launch["entry_symbol"] for launch in self.launches}
            self.programs = [program for program in self.programs if program["symbol"] in used]


def enable_bounded_pdl(projected):
    """Enable PDL after all stream routing and program rewrites are known."""
    launches = projected["kernels"]
    entries = pdl_ordered_entries(launches)
    shared_entries = {launch["entry_symbol"] for launch in launches if launch.get("stream_index") == 2}
    for program in projected["programs"]:
        calls = program["render_calls"]
        if program.get("pipeline_schedule") is not None or any(
            "native_phase" in call or "cold_stage_phase" in call for call in calls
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
                    or call.get("compact_resident_down_prefetch") and call.get("jit_entry") == "quantize_activated_m8"):
                program["handles_pdl"] = True
    for launch in launches:
        if launch["entry_symbol"] in entries:
            launch["launch_pdl"] = True
