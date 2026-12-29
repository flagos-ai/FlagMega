# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Trace config."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from copy import deepcopy
from math import prod

from flagmega.abi.diagnostics.trace_schema import CENSUS_LAYER_ARGUMENT, CENSUS_SCHEMA, LAYER_ARGUMENT
from flagmega.abi.diagnostics.trace_schema import TRITON_TRACE_SCHEMA as SCHEMA
from flagmega.compiler.core.codegen.backend_options import validate_triton_trace_option as validate_option
from flagmega.errors import CodegenError


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


class TracePlan:
    def __new__(cls, module, bindings, encoded_calls, config):
        # Keep the existing trace contract independent of fixed-slot census.
        if cls is TracePlan and isinstance(config, Mapping) and config.get('schema') == CENSUS_SCHEMA:
            return CensusPlan(module, bindings, encoded_calls, config)
        return super().__new__(cls)

    def __init__(self, module, bindings, encoded_calls, config):
        from flagmega.compiler.core.codegen.triton.programs.projection.trace_execution_domains import _ExecutionDomains

        validate_option(config, target='nvidia-sm90')
        self.config = deepcopy(dict(config))
        if config['base_semantic_hash'] != module.semantic_hash:
            raise CodegenError('Trace configuration does not match the base TIR semantic hash.')
        if set(config['layer_bindings']) != set(bindings):
            raise CodegenError('Trace layer bindings must cover exactly the reachable functions.')
        self.entry = module.entry
        self._execution_domains = _ExecutionDomains(module, bindings, encoded_calls, self.config)
        self.layers = {}
        self.sites = {}
        for function, specification in config['layer_bindings'].items():
            if not isinstance(specification, Mapping):
                raise CodegenError('Trace layer binding must be a formal or an explicit int32 constant.')
            if set(specification) == {'constant'}:
                value = specification['constant']
                if type(value) is not int or not -(1 << 31) <= value < (1 << 31):
                    raise CodegenError('Trace constant must be an exact int32 value.')
                self.layers[function] = {'expression': f'tl.full((), {value}, tl.int32)', 'constant': value}
            elif set(specification) == {'formal'}:
                matching = [argument for argument in bindings[function]['arguments']
                            if argument['buffer'] == specification['formal']]
                if (len(matching) != 1 or matching[0].get('runtime_value_kind') != 'scalar'
                        or matching[0].get('scalar_dtype') != 'int32'):
                    raise CodegenError('Trace layer formal must be an existing scalar int32 ABI argument.')
                self.layers[function] = {'expression': matching[0]['name'], 'formal': matching[0]['name'],
                                         'buffer': specification['formal']}
            else:
                raise CodegenError('Trace binding must select exactly one formal or constant.')
        selected = set()
        for specification in config['detailed_calls']:
            if not isinstance(specification, Mapping) or set(specification) != {'function', 'call'}:
                raise CodegenError('Detailed tracing requires exact function/call identity.')
            function, identity = specification['function'], specification['call']
            key = (function, identity)
            if key in selected:
                raise CodegenError('Duplicate detailed trace call.')
            selected.add(key)
            matching = [call for call in encoded_calls.get(function, ()) if call['call'] == identity]
            if len(matching) != 1:
                raise CodegenError('Detailed trace call is absent or ambiguous.')
            call = matching[0]
            if (call['family'], call['variant']) != ('dense_matmul_glu', 'packed_tensor_descriptor_smem_pipeline_gemv'):
                raise CodegenError('Trace v1 detailed sites require the implemented packed gate/up pipeline.')
            if not call.get('transfer_pipeline') or len(call.get('pipeline_channels', ())) != 1:
                raise CodegenError('Detailed gate/up trace requires one typed channel.')
            if LAYER_ARGUMENT in call['arguments']:
                raise CodegenError('Diagnostic layer argument collides with the ordinary helper ABI.')
            descriptor_count = len(call.get('descriptor_parameters', ()))
            arguments = list(call['arguments'])
            arguments.insert(len(arguments) - descriptor_count, LAYER_ARGUMENT)
            call['arguments'] = arguments
            call['signature'] = ', '.join(arguments)
            call['trace_layer_actual'] = self.layers[function]['expression']
            fields = ('paired',) if call['paired_weight_fields'] else ('gate', 'up')
            call['trace_sites'] = {
                f'{action}_{field}': self.site(function, 'producer' if action == 'acquire' else 'consumer',
                    identity, 'pipe_boundary', action=action, field=field,
                    family=call['family'], variant=call['variant'],
                    layer_provenance=self.layers[function])
                for action in ('acquire', 'wait', 'release') for field in fields
            }

    def site(self, function, role, call, kind, **facts):
        key = {'function': function, 'role': role, 'call': call, 'kind': kind,
               **{name: facts[name] for name in ('action', 'field') if name in facts}}
        full_hash = digest(key)
        identity = int(full_hash[:8], 16) & 0x7fffffff
        previous = self.sites.get(identity)
        if previous is not None and previous['key_sha256'] != full_hash:
            raise CodegenError('Typed trace site hash collision.')
        row = {'site_id': identity, 'key_sha256': full_hash, 'key': key, **facts}
        if previous is not None and previous != row:
            raise CodegenError('Typed trace site has inconsistent semantic provenance.')
        self.sites[identity] = row
        return identity

    def finish(self, descriptor):
        if descriptor['platform'] != 'nvidia' or descriptor['target_architecture'] != 'sm90':
            raise CodegenError('Typed trace v1 requires the NVIDIA SM90 central recorder.')
        if max(self.config['typed_ctas']) >= prod(descriptor['grid']):
            raise CodegenError('Typed trace CTA is outside the actual grid.')
        schedule = descriptor.get('pipeline_schedule')
        if not schedule:
            raise CodegenError('Typed trace v1 requires the ordinary producer/consumer schedule.')
        definitions = {definition['function']: definition for definition in descriptor['device_functions']}
        if len(definitions) != len(descriptor['device_functions']):
            raise CodegenError('Trace v1 does not admit multiple outlined forms of one function.')

        def walk(events, function, role):
            for event in events:
                kind = event["kind"]
                if kind == "loop":
                    raise CodegenError(
                        "Trace v1 requires explicit invocation bindings; structured-loop support is not proven."
                    )
                if kind not in {"function_call", "pipeline_kernel_call", "tir.kernel_call", "kernel_call"}:
                    continue
                owner = None
                if event.get('participation_active', 'True') not in ('True', True):
                    if kind == 'function_call':
                        raise CodegenError('Trace v1 requires uniform caller participation.')
                    owner = self._execution_domains.prove(function, role, event, descriptor)
                layer = self.layers[function]['expression']
                provenance = self.layers[function]
                if kind == 'function_call':
                    callee = event['callee']
                    specification = self.layers[callee]
                    if 'formal' in specification:
                        definition = definitions[callee]
                        signature = definition['signature_arguments']
                        if specification['formal'] not in signature:
                            raise CodegenError('Trace layer formal was removed from the reusable function ABI.')
                        actuals = event['argument_expressions']
                        prefix = len(actuals) - len(signature)
                        if prefix < 0:
                            raise CodegenError('Trace invocation has an invalid argument arity.')
                        layer = actuals[prefix + signature.index(specification['formal'])]
                    else:
                        layer = specification['expression']
                    provenance = {'callee': callee, **specification, 'actual': layer}
                event['trace_site'] = self.site(function, role, event['call'], 'device_call_envelope',
                    callee=event.get('callee'), family=event.get('family'), variant=event.get('variant'),
                    layer_provenance=provenance, completion='return; excludes following drains/barriers')
                event['trace_layer'] = layer
                if owner is not None:
                    self._execution_domains.add(owner, event, event['trace_site'])

        for role in ('consumer', 'producer', 'auxiliary'):
            walk(schedule.get(role + '_events', ()), self.entry, role)
        _annotate_function_trace_events(definitions, walk)
        sites = {
            "schema": "flagmega.trace-sites/v1",
            "base_semantic_hash": self.config["base_semantic_hash"],
            "config_sha256": digest(self.config),
            "sites": sorted(self.sites.values(), key=lambda row: row["site_id"]),
        }
        self._execution_domains.attach(sites)
        descriptor['triton_trace'] = {'schema': SCHEMA, 'config': self.config, 'config_sha256': digest(self.config),
                                    'dictionary': sites, 'dictionary_sha256': digest(sites),
                                    'accepted_timing_eligible': False,
                                    'native_contract': {'event_kinds': [272, 273], 'record_bytes': 64,
                                                        'typed_ctas': list(self.config['typed_ctas']),
                                                        'capacity': self.config['capacity'],
                                                        'runtime_stream_filtering': False}}
        return descriptor


def _annotate_function_trace_events(definitions, walk):
    for function, definition in definitions.items():
        for role in ("consumer", "producer", "auxiliary"):
            walk(definition["schedule"].get(role + "_events", ()), function, role)




class CensusPlan:
    """Bind finite fixed-slot observations to existing, uniform schedule events.

    This version admits one root invocation and directly called reusable functions
    whose existing i32 layer argument has a proven constant domain. A repeated or
    nested invocation needs a richer occurrence contract and is rejected here.
    No timestamp buffer or model synchronization is synthesized by this planner;
    the explicit TLE configuration allocates its separate ProfileScratch resource.
    """

    def __init__(self, module, bindings, encoded_calls, config):
        from flagmega.compiler.core.codegen.triton.programs.projection.trace_execution_domains import _ExecutionDomains

        validate_option(config, target='nvidia-sm90')
        self.config = deepcopy(dict(config))
        if config['base_semantic_hash'] != module.semantic_hash:
            raise CodegenError('Census configuration does not match the base TIR semantic hash.')
        if set(config['layer_bindings']) != set(bindings):
            raise CodegenError('Census bindings must cover exactly the reachable functions.')
        self.entry = module.entry
        self._execution_domains = _ExecutionDomains(module, bindings, encoded_calls, self.config)
        self.layers = {}
        self.calls = {}
        for function, specification in config['layer_bindings'].items():
            if 'constant' in specification:
                if function != self.entry:
                    raise CodegenError('Census constants are admitted only for the single root invocation.')
                self.layers[function] = {'expression': f"tl.full((), {specification['constant']}, tl.int32)",
                                         'values': [None]}
            else:
                matching = [a for a in bindings[function]['arguments'] if a['buffer'] == specification['formal']]
                if (len(matching) != 1 or matching[0].get('runtime_value_kind') != 'scalar'
                        or matching[0].get('scalar_dtype') != 'int32' or function == self.entry):
                    raise CodegenError('Census layer formal must be an existing non-root scalar int32 ABI argument.')
                self.layers[function] = {'expression': matching[0]['name'], 'formal': matching[0]['name'],
                                         'buffer': specification['formal'], 'values': list(specification['values'])}
        self.invocations = self._prove_invocations(module)
        for selection in config['service_calls']:
            function, identity = selection['function'], selection['call']
            matching = [call for call in encoded_calls.get(function, ()) if call['call'] == identity]
            if len(matching) != 1:
                raise CodegenError('Census service call is absent or ambiguous.')
            call = matching[0]
            if ((call['family'], call['variant']) != ('dense_matmul_glu', 'packed_tensor_descriptor_smem_pipeline_gemv')
                    or not call.get('paired_weight_fields') or not call.get('transfer_pipeline')
                    or len(call.get('pipeline_channels', ())) != 1 or function == self.entry):
                raise CodegenError('Census service requires one paired gate/up channel in a reusable function.')
            if CENSUS_LAYER_ARGUMENT in call['arguments']:
                raise CodegenError('Census layer argument collides with the ordinary helper ABI.')
            arguments = list(call['arguments'])
            arguments.insert(len(arguments) - len(call.get('descriptor_parameters', ())), CENSUS_LAYER_ARGUMENT)
            call['arguments'] = arguments
            call['signature'] = ', '.join(arguments)
            call['census_layer_actual'] = self.layers[function]['expression']
            self.calls[(function, identity)] = call

    def _prove_invocations(self, module):
        from flagmega.abi.memory.function_pool_abi import constant_binding_value as _constant
        from flagmega.ir.tir.execution.execution import execution_calls_of

        invocations = {}
        for function in self.layers:
            for call in execution_calls_of(module.execution_function_map[function]):
                if call.callee not in self.layers:
                    continue
                if function != self.entry or call.callee == self.entry:
                    raise CodegenError('Census v1 requires direct, nonrecursive root invocations.')
                layer = self.layers[call.callee]
                edges = [edge for edge in call.arguments if edge.formal == layer['buffer']]
                if len(edges) != 1:
                    raise CodegenError('Census invocation does not bind its exact layer formal.')
                value = _constant(module, edges[0].actual)
                if type(value) is not int or value not in layer['values']:
                    raise CodegenError('Census invocation has no exact i32 value in its declared domain.')
                if call.call_id in invocations:
                    raise CodegenError('Census invocation identity is repeated.')
                invocations[call.call_id] = {'callee': call.callee, 'value': value}
        for function, layer in self.layers.items():
            if function == self.entry:
                continue
            actual = [v['value'] for v in invocations.values() if v['callee'] == function]
            if sorted(actual) != layer['values']:
                raise CodegenError('Census invocation values must cover their domain exactly once.')
        return invocations

    def _expression(self, function, base):
        layer = self.layers[function]
        if function == self.entry:
            return f'tl.full((), {base}, tl.int32)'
        return f"({layer['expression']} + tl.full((), {base}, tl.int32))"

    def finish(self, descriptor):
        if (descriptor['platform'] != 'nvidia' or descriptor['target_architecture'] != 'sm90'
                or prod(descriptor['grid']) != self.config['ctas']):
            raise CodegenError('Census requires the exact declared SM90 CTA grid.')
        schedule = descriptor.get('pipeline_schedule')
        if not schedule:
            raise CodegenError('Census requires the ordinary producer/consumer schedule.')
        definitions = {d['function']: d for d in descriptor['device_functions']}
        if (len(definitions) != len(descriptor['device_functions'])
                or set(definitions) != set(self.layers) - {self.entry}):
            raise CodegenError('Census requires exactly one outlined definition per reusable function.')
        schedules = {self.entry: schedule, **{name: d['schedule'] for name, d in definitions.items()}}
        rows = []
        for function, current in schedules.items():
            if current.get('auxiliary_events'):
                raise CodegenError('Census v1 does not admit an auxiliary consumer role.')
            for role in ('consumer', 'producer'):
                observed = []
                for index, event in enumerate(current.get(role + '_events', ())):
                    if event['kind'] == 'loop' or event.get('trip_scoped_pipe') or event.get('trip_scoped_dynamic'):
                        raise CodegenError('Census v1 rejects repeated/structured-loop occurrences.')
                    if event.get('participation_active', 'True') not in ('True', True):
                        owner = self._execution_domains.prove(function, role, event, descriptor)
                        self._execution_domains.add(owner, event, None)
                    if event['kind'] == 'function_call':
                        expected = self.invocations.get(event['call'])
                        if function != self.entry or expected is None or event['callee'] != expected['callee']:
                            raise CodegenError('Census schedule invocation differs from the typed call graph.')
                        definition = definitions[event['callee']]
                        formal = self.layers[event['callee']]['formal']
                        signature = definition['signature_arguments']
                        actuals = event['argument_expressions']
                        prefix = len(actuals) - len(signature)
                        if (
                            formal not in signature
                            or prefix < 0
                            or actuals[prefix + signature.index(formal)]
                            != f"tl.full((), {expected['value']}, tl.int32)"
                        ):
                            raise CodegenError("Census layer actual changed during normal ABI projection.")
                        observed.append(event["call"])
                    if event["kind"] != "barrier" or event["scope"] != "grid":
                        continue
                    base = len(rows)
                    identity = {
                        "function": function,
                        "role": role,
                        "schedule_index": index,
                        **{
                            k: deepcopy(event.get(k)) for k in ("scope", "axis_group_axes", "after", "before", "ranges")
                        },
                    }
                    for layer in self.layers[function]["values"]:
                        row = {"kind": "barrier", **identity, "layer": layer, "points": [0, 1, 2]}
                        rows.append({"occurrence": len(rows), "identity_sha256": digest(row), **row})
                    event["census_occurrence"] = self._expression(function, base)
                if function == self.entry and sorted(observed) != sorted(self.invocations):
                    raise CodegenError('Census must observe each typed invocation once in both roles.')
        self._validate_census_occurrences(schedules, rows, descriptor)
        if len(rows) != self.config['expected_occurrences']:
            raise CodegenError('Census actual occurrence count differs from its explicit configuration.')
        count, ctas = len(rows), self.config['ctas']
        timestamps = count * ctas * 4 * 8
        mapping = 2 * ctas * 2 * 4
        logical = 64 + timestamps + mapping
        per_cta = ((logical + ctas - 1) // ctas + 63) // 64 * 64
        dictionary = {'schema': 'flagmega.census-sites/v1', 'base_semantic_hash': self.config['base_semantic_hash'],
                      'config_sha256': digest(self.config), 'occurrences': rows}
        self._execution_domains.attach(dictionary)
        descriptor["triton_trace"] = {
            "schema": CENSUS_SCHEMA,
            "config": self.config,
            "config_sha256": digest(self.config),
            "dictionary": dictionary,
            "dictionary_sha256": digest(dictionary),
            "accepted_timing_eligible": False,
            "native_contract": {
                "occurrences": count,
                "ctas": ctas,
                "points": 4,
                "header_bytes": 64,
                "timestamps_offset": 64,
                "timestamp_bytes": timestamps,
                "mapping_offset": 64 + timestamps,
                "mapping_bytes": mapping,
                "logical_bytes": logical,
                "scratch_bytes_per_cta": per_cta,
                "allocated_bytes": per_cta * ctas,
                "scratch_alignment_bytes": 64,
                "expected_timestamp_writes": ctas * sum(len(r["points"]) for r in rows),
                "timestamp_sentinel": "18446744073709551615",
                "mapping_sentinel": 4294967295,
                "leader_only": True,
                "automatic_runtime_records": False,
                "clock": "globaltimer",
                "coverage": "scheduled grid barriers and selected service; excludes internal native barriers",
                "header_fields": {"enable_u32": 0, "version_u32": 4, "occurrences_u32": 8, "ctas_u32": 12},
                "profile_addressing": "global allocation base; do not add CTA scratch stride",
                "barrier_points": [
                    "after_role_prebar_before_arrival",
                    "after_successful_acquire",
                    "after_role_postbar",
                ],
                "service_point3": "return from original full drain",
                "consumer_point2": "final release; before final arithmetic and output store",
            },
        }
        return descriptor

    def _validate_census_occurrences(self, schedules, rows, descriptor):
        for (function, identity), call in self.calls.items():
            context = {'layer_parameter': CENSUS_LAYER_ARGUMENT}
            for role in ('consumer', 'producer'):
                events = schedules[function][role + '_events']
                matching = [(i, e) for i, e in enumerate(events)
                            if e.get('call') == identity and e['kind'] == 'pipeline_kernel_call']
                if len(matching) != 1:
                    raise CodegenError('Census service must have one normal invocation in each role.')
                index, event = matching[0]
                if (index + 1 >= len(events) or events[index + 1]['kind'] != 'drain'
                        or len(events[index + 1]['endpoints']) != 1
                        or events[index + 1]['endpoints'][0] != event.get('census_endpoint')
                        or type(event.get('pipeline_commits_per_invocation')) is not int
                        or event['pipeline_commits_per_invocation'] != 6):
                    raise CodegenError('Census service needs its own immediate complete normal drain and fixed epochs.')
                endpoint_key = 'reader_name' if role == 'consumer' else 'writer_name'
                channels = [channel for stage in schedules[function]['stages'] for channel in stage['channels']
                            if channel[endpoint_key] == event['census_endpoint']]
                if (len(channels) != 1 or channels[0]['capacity'] != 2
                        or [field['name'] for field in channels[0]['fields']] != ['gate', 'up']):
                    raise CodegenError('Census service requires the actual two-slot paired gate/up resource.')
                base = len(rows)
                context[role + "_base"] = base
                for layer in self.layers[function]["values"]:
                    row = {
                        "kind": "service",
                        "function": function,
                        "role": role,
                        "call": identity,
                        "schedule_index": index,
                        "layer": layer,
                        "points": [0, 1, 2, 3],
                        "epochs": event["pipeline_commits_per_invocation"],
                        "slots": channels[0]["capacity"],
                        "drain_schedule_index": index + 1,
                        "drain_endpoints": events[index + 1]["endpoints"],
                    }
                    rows.append({"occurrence": len(rows), "identity_sha256": digest(row), **row})
                events[index + 1]["census_occurrence"] = self._expression(function, base)
            call["census"] = context
            rendered = [
                c for c in descriptor["render_calls"] if c["call"] == identity and c["symbol"] == call["symbol"]
            ]
            if len(rendered) != 1:
                raise CodegenError('Census service has no unique normal rendered helper.')
            rendered[0]['census'] = context
