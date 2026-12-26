# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton structured launches."""

import json
from math import prod

from flagmega.abi.package.runtime_binding import DEVICE_CONTEXT_ARGUMENTS, DEVICE_CONTEXT_MODE
from flagmega.codegen.triton.layout.physical_access import emit_triton_scalar_type
from flagmega.codegen.triton.programs.loop_carry import loop_copy
from flagmega.codegen.triton.programs.structured.bindings import _bind_cold_stage_layer
from flagmega.errors import CodegenError


class StructuredLaunches:
    def invoke(self, name, program, launch, environment, *, kind='program', transfer=None, path=()):
        if self.module.metadata.get("sm90_pdl_ordinary_decode"):
            if launch["requires_grid_wide_sync"]:
                raise CodegenError("PDL programs cannot require grid-wide synchronization.")
            launch = {**launch, "launch_pdl": launch.get("launch_pdl", True), "program_kind": "ordinary"}
            program = {**program, "launch_pdl": launch["launch_pdl"], "program_kind": "ordinary"}
            if {call["family"] for call in program["render_calls"]} == {"embedding", "rotary_embedding"}:
                # The next projection can prefetch its immutable weights while the prologue runs.
                program["pdl_release_before_events"] = True
            if not program["symbol"].startswith(f"flagmega_{self.module.entry}_"):
                program["symbol"] = program["symbol"].replace(
                    "flagmega_", f"flagmega_{self.module.entry}_", 1)
        bindings = [dict(environment[value]) for value in program['signature_arguments']]
        scoped = tuple((value, b['scope_stride_bytes'], b['dtype'])
                       for value, b in zip(program['signature_arguments'], bindings, strict=True)
                       if program.get('tasks_per_owner', 1) == 1 and name != self.module.entry
                       and b['kind'] == 'pointer' and b['scope_stride_bytes'])
        prefetch = tuple(c.get("prefetch_history") for c in program["render_calls"])
        key = (program['symbol'], scoped, prefetch)
        symbol = self.variants.get(key)
        if symbol is None:
            program = _bind_cold_stage_layer(program)
            index = sum(k[0] == program['symbol'] for k in self.variants)
            symbol = program['symbol'] if not index else self.fresh_symbol(f"{program['symbol']}_abi")
            self.variants[key] = symbol
            self.programs.append(
                {
                    **program,
                    "symbol": symbol,
                    "owning_function": name,
                    "scoped_entry_arguments": [
                        dict(name=v, stride=s, dtype=emit_triton_scalar_type(d), scalar_dtype=d) for v, s, d in scoped
                    ],
                }
            )
        dynamic = [
            i
            for i, binding in enumerate(bindings)
            if binding["kind"] != "immediate"
            and (binding["source"] in self.dynamic or binding.get("linear_source") in self.dynamic)
        ]
        prefix = (
            f"flagmega_{self.module.entry}_invocation_"
            if (
                self.module.metadata.get("sm120_ordinary_decode")
                or self.module.metadata.get("sm90_pdl_ordinary_decode")
            )
            else "flagmega_invocation_"
        )
        self.launches.append(
            {
                **launch,
                "symbol": self.fresh_symbol(prefix),
                "entry_symbol": symbol,
                "argument_bindings": bindings,
                "dynamic_argument_indices": dynamic,
                "invocation_kind": kind,
                "call_path": list(path),
                **({"transfer": list(transfer)} if transfer else {}),
            }
        )

    def copy(self, name, carry, source_field, result_field, environment, path):
        from flagmega.codegen.triton.tir_package import _mesh_context
        buffers = self.bindings[name]['call_abi']['loop_buffers']
        source, result = (buffers[getattr(carry, field)] for field in (source_field, result_field))
        actuals = {}
        formal = []
        for parameter, value in zip(('_fm_loop_src', '_fm_loop_dst'), (source, result), strict=True):
            edge = {'actual': value['actual'], 'actual_abi': value['abi'], 'formal_abi': value['abi'],
                    'actual_runtime_argument': value['runtime_argument'],
                    'actual_runtime_value_kind': value['runtime_value_kind']}
            actuals[parameter] = self.edge_value(edge, environment, {})
            abi = dict(value['abi'])
            for key in ('view_byte_offset', 'pool_scope_stride_bytes', 'pool_scope_index'):
                if key == 'view_byte_offset' and key in abi:
                    raise CodegenError('Structured loop copies require a physical root-addressable view.')
                abi.pop(key, None)
            abi.update(pool_byte_offset=0, pool_scope_count=1)
            formal.append(
                {
                    **value,
                    "abi": abi,
                    "runtime_argument": parameter,
                    "runtime_value_kind": "scalar"
                    if value["runtime_value_kind"] == "immediate"
                    else value["runtime_value_kind"],
                }
            )
        event = loop_copy(*formal)
        distributed = result["abi"].get("distributed_type")
        placement = (
            distributed["placement"] if distributed else {"hierarchy": [1], "name": "x", "hierarchy_levels": "b"}
        )
        mesh = {**_mesh_context(placement), "distributed_entry": True, "use_tle": True, "dynamic_execution": False}
        key = json.dumps([event, mesh], sort_keys=True)
        if key not in self.utilities:
            symbol = self.fresh_symbol('flagmega_loop_transfer_')
            names = ['_fm_loop_src', '_fm_loop_dst']
            dtype = result['abi']['scalar_dtype']
            scalars = ['_fm_loop_src'] if formal[0]['runtime_value_kind'] in {'scalar', 'immediate'} else []
            typed = [f'{v}: {emit_triton_scalar_type(dtype)}' if v in scalars else v for v in names]
            for v in DEVICE_CONTEXT_ARGUMENTS:
                if v in self.root_environment and mesh.get('mesh_requires_device_dptr'):
                    names.append(v)
                    typed.append(f'{v}: tl.constexpr' if v == DEVICE_CONTEXT_MODE else f'{v}: tl.int64')
                    if v != DEVICE_CONTEXT_MODE:
                        scalars.append(v)
            program = dict(symbol=symbol, num_warps=4, entry_events=[event], render_calls=[], device_functions=[],
                           pipeline_schedule=None, mesh_context=mesh, signature_arguments=names,
                           typed_signature_arguments=typed, signature=',\n    '.join(typed), scalar_arguments=scalars,
                           device_context_abi=self.descriptor['device_context_abi']
                           if mesh.get('mesh_requires_device_dptr') else None)
            grid = [prod(v for v, level in zip(placement['hierarchy'], placement['hierarchy_levels'], strict=True)
                         if level == 'b'), 1, 1]
            launch = dict(symbol=symbol, num_warps=4, grid=grid, requires_grid_wide_sync=False, calls=[])
            self.utilities[key] = (program, launch)
        program, launch = self.utilities[key]
        actuals.update({v: environment[v] for v in program['signature_arguments'] if v in environment})
        self.invoke(None, program, launch, actuals, kind='loop_copy', transfer=(source_field, result_field), path=path)

    def device_completion(self, environment, path, event):
        """A true peer rendezvous cannot be replaced by one chip's stream."""
        from flagmega.codegen.triton.tir_package import _mesh_context
        key = json.dumps(['device_completion', event], sort_keys=True)
        if key not in self.utilities:
            names = [v for v in DEVICE_CONTEXT_ARGUMENTS if v in self.root_environment]
            typed = [f'{v}: tl.constexpr' if v == DEVICE_CONTEXT_MODE else f'{v}: tl.int64' for v in names]
            placement = self.module.metadata['launch_contract']['grid_mesh']
            mesh = {**_mesh_context(placement), 'distributed_entry': True, 'use_tle': True,
                    'dynamic_execution': False}
            program = dict(symbol=self.fresh_symbol('flagmega_structured_device_completion_'), num_warps=4,
                           entry_events=[dict(event)], render_calls=[], device_functions=[],
                           pipeline_schedule=None, mesh_context=mesh, signature_arguments=names,
                           typed_signature_arguments=typed, signature=',\n    '.join(typed),
                           scalar_arguments=[v for v in names if v != DEVICE_CONTEXT_MODE])
            grid = [prod(v for v, level in zip(placement['hierarchy'], placement['hierarchy_levels'], strict=True)
                         if level == 'b'), 1, 1]
            launch = dict(symbol=program['symbol'], num_warps=4, grid=grid,
                          requires_grid_wide_sync=True, calls=[])
            self.utilities[key] = program, launch
        program, launch = self.utilities[key]
        self.invoke(self.module.entry, program, launch, environment, kind='device_completion', path=path)

    def control(self, events, environment, path):
        for event in events:
            if event['kind'] != 'barrier':
                raise CodegenError('Structured kernel boundaries require a complete pipe/handoff lifetime ABI.')
            if event['scope'] == 'device':
                self.device_completion(environment, path, event)
            elif event['scope'] not in {'block', 'grid'}:
                raise CodegenError('Unsupported structured boundary synchronization scope.')
