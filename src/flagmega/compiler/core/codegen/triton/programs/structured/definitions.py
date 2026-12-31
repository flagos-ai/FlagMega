# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton structured definitions."""

from itertools import takewhile

from flagmega.abi.memory.function_pool_abi import CALL_RECORD, ROW_INDEX
from flagmega.abi.package.package_plan import plain_package_value
from flagmega.abi.package.runtime_binding import (
    DEVICE_CONTEXT_ARGUMENTS,
    DEVICE_CONTEXT_HANDLES,
    DEVICE_CONTEXT_MODE,
    runtime_dimension_arguments,
)
from flagmega.compiler.core.codegen.triton.families.platforms.nvidia.sm120.native_phases import native_norm_entry
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_triton_scalar_type
from flagmega.compiler.core.codegen.triton.programs.kernel_programs import _describe_program_partition, _entry_item_id
from flagmega.errors import CodegenError


class StructuredDefinitions:
    def function_descriptor(self, name):
        if name == self.module.entry:
            return self.descriptor
        definition = self.definitions[name]
        names = []
        for value in definition["signature_arguments"]:
            context = (
                DEVICE_CONTEXT_ARGUMENTS
                if self.descriptor["device_context_abi"] == "runtime-handles/v2"
                else DEVICE_CONTEXT_HANDLES
            )
            names.extend(context if value == "device_dptr" else (value,))
        scalars = {
            v["name"]: v["scalar_dtype"]
            for v in self.bindings[name]["arguments"]
            if v.get("runtime_value_kind") == "scalar" and v["name"] in names
        }
        scalars.update({key: "int64" for key in (CALL_RECORD, ROW_INDEX, *DEVICE_CONTEXT_HANDLES) if key in names})
        typed = [
            f"{value}: {emit_triton_scalar_type(scalars[value])}"
            if value in scalars
            else f"{value}: tl.constexpr"
            if value == DEVICE_CONTEXT_MODE
            else value
            for value in names
        ]
        schedule = definition["schedule"]
        return {
            **self.descriptor,
            "signature_arguments": names,
            "typed_signature_arguments": typed,
            "signature": ",\n    ".join(typed),
            "scalar_arguments": [*scalars, *runtime_dimension_arguments(self.bindings[name]).values()],
            "runtime_binding": self.bindings[name],
            "entry_events": schedule["consumer_events"],
            "pipeline_schedule": schedule if schedule["stages"] else None,
        }

    def prepare_definitions(self, requests):
        for name in self.functions:
            local = [plain_package_value(p) for p in requests if p['function'] == name]
            descriptor = self.function_descriptor(name)
            owned = {value for p in local for value in p['calls']}
            from flagmega.compiler.core.codegen.triton.families.platforms.nvidia.sm120.gdn import VARIANTS

            split_calls = {
                call["call"]
                for call in descriptor["render_calls"]
                if call["variant"] in (*VARIANTS, "sm120_two_pass")
                or call["family"] in {"gqa_decode_attn", "gdn_fused_q8"}
                or "routed_grid" in call
                or "native_phases" in call
                or native_norm_entry(call)
            }

            independent_entries = {
                p['calls'][0]: p['symbol'] for p in local
                if p.get('execution_mesh', {}).get('kind') == 'dynamic'
                or (len(p['calls']) == 1 and p['calls'][0] in split_calls)
                or (p.get('tasks_per_owner', 1) > 1 and p['program_kind'] == 'ordinary'
                    and (len(p['calls']) == 1 or descriptor.get('platform') == 'ascend'))
            }
            projected_events, pending = [], []
            for event in descriptor['entry_events']:
                if event['kind'] in {'barrier', 'drain', 'handoff', 'pipe_close'}:
                    pending.append(event)
                    continue
                identity = _entry_item_id(event, name)
                if identity in owned:
                    # A first-call rendezvous is an incoming boundary, rather
                    # than part of the independent dynamic task algorithm.
                    # Preserve true peer completion as its own device entry.
                    if identity in independent_entries and all(e['kind'] == 'barrier' for e in pending):
                        self.program_controls[name, independent_entries[identity]] = tuple(pending)
                        pending = []
                    projected_events.extend((*pending, event))
                else:
                    self.controls[name, identity] = tuple(pending)
                pending = []
            self.trailing_controls[name] = tuple(pending)
            if not local:
                continue
            if pending and not (local[-1]['symbol'] in independent_entries.values()
                                and all(e['kind'] == 'barrier' for e in pending)):
                projected_events.extend(pending)
                self.trailing_controls[name] = ()
            native = self.definitions.get(name, {}).get('native_program_schedules')
            projections = []
            if native is not None:
                for request in local:
                    schedule = native[request['symbol']]
                    events = schedule['consumer_events']
                    if request['symbol'] in independent_entries.values():
                        incoming = tuple(takewhile(lambda event: event['kind'] == 'barrier', events))
                        self.program_controls[name, request['symbol']] = incoming
                        events = events[len(incoming):]
                        schedule = {**schedule, 'consumer_events': events}
                    projections.append(
                        _describe_program_partition(
                            self.module, [request], {
                                **descriptor, 'entry_events': events, 'pipeline_schedule':
                                schedule if schedule['stages'] else None
                            }, function_name=name, complete_scope=True))
            else:
                projections.append(_describe_program_partition(self.module, local,
                    {**descriptor, 'entry_events': projected_events}, function_name=name,
                    complete_scope=not any(n == name for n, _ in self.controls)))
            for projected in projections:
                for program, launch in zip(projected["programs"], projected["kernels"], strict=True):
                    parent = program.get("phased_parent", program["symbol"])
                    if program["symbol"] != parent:
                        if program["symbol"] in self.symbols:
                            raise CodegenError("Phased whole-head GDN entry symbol collides with another program.")
                        self.symbols.add(program["symbol"])
                    self.templates.setdefault(parent, []).append(
                        (
                            {
                                **program,
                                **{
                                    key: descriptor[key]
                                    for key in (
                                        "signature_arguments",
                                        "typed_signature_arguments",
                                        "signature",
                                        "scalar_arguments",
                                    )
                                },
                            },
                            launch,
                        )
                    )
