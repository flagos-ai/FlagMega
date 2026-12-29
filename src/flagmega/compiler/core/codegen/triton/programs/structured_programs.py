# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Lower typed structured control to shared code and physical invocations.

The invocation trace is a backend lowering of constant bounded control, not an
IR rewrite. Address recipes come from the verified physical function ABI; source
expressions are used only by ordinary device codegen, never parsed by runtime.
"""

from flagmega.abi.package.package_plan import plain_package_value
from flagmega.abi.package.runtime_binding import describe_function_runtime_binding
from flagmega.abi.programs.contracts import KERNEL_PROGRAM_STRUCTURED_SCHEMA
from flagmega.compiler.core.codegen.triton.programs.structured.arguments import (
    StructuredArguments as StructuredArguments,
)
from flagmega.compiler.core.codegen.triton.programs.structured.bindings import (
    _bind_cold_stage_layer as _bind_cold_stage_layer,
)
from flagmega.compiler.core.codegen.triton.programs.structured.bindings import _compose as _compose
from flagmega.compiler.core.codegen.triton.programs.structured.bindings import _pointer as _pointer
from flagmega.compiler.core.codegen.triton.programs.structured.bindings import _split_call_args as _split_call_args
from flagmega.compiler.core.codegen.triton.programs.structured.bindings import _walk as _walk
from flagmega.compiler.core.codegen.triton.programs.structured.definitions import (
    StructuredDefinitions as StructuredDefinitions,
)
from flagmega.compiler.core.codegen.triton.programs.structured.launches import StructuredLaunches as StructuredLaunches
from flagmega.compiler.core.codegen.triton.programs.structured.native_phases import (
    StructuredNativePhases as StructuredNativePhases,
)
from flagmega.compiler.core.codegen.triton.programs.structured.native_phases import (
    _bind_corex_recurrent_scan as _bind_corex_recurrent_scan,
)
from flagmega.compiler.core.codegen.triton.programs.structured.native_phases import (
    _native_phase_geometry as _native_phase_geometry,
)
from flagmega.compiler.core.codegen.triton.programs.structured.pdl import enable_bounded_pdl as enable_bounded_pdl
from flagmega.compiler.core.codegen.triton.programs.synchronization import corex_single_owner
from flagmega.errors import CodegenError
from flagmega.ir import For, synchronization_scope_name
from flagmega.ir.schemas.program_execution import (
    CallInvocation,
    LoopInvocation,
    ProgramInvocation,
    verify_program_execution,
)


class _StructuredPrograms(
    StructuredDefinitions, StructuredArguments, StructuredLaunches, StructuredNativePhases,
):
    def __init__(self, module, descriptor):
        self.module, self.descriptor = module, descriptor
        self.plan = verify_program_execution(module)
        self.functions = {f.function: f for f in self.plan.functions}
        self.bindings = {}
        for name in self.functions:
            binding = describe_function_runtime_binding(module, function_name=name)
            if descriptor.get("source_root_views"):
                from flagmega.abi.memory.source_roots import annotate_source_binding

                annotate_source_binding(binding, tuple(descriptor.get("source_root_views", ())))
            self.bindings[name] = binding
        self.definitions = {d['function']: d for d in descriptor['device_functions']}
        self.programs, self.launches = [], []
        self.templates, self.variants, self.utilities = {}, {}, {}
        self.norm_entries = {}
        self.native_entries = {}
        self.symbols = {p['symbol'] for p in module.metadata['kernel_program_partition']}
        self.controls, self.program_controls, self.trailing_controls = {}, {}, {}
        self.loops = {name: {v.call_id: v for v in _walk(module.execution_function_map[name].body)
                             if isinstance(v, For)} for name in self.functions}
        self.dynamic = set(descriptor['dynamic_argument_indices'])
        self.root_environment = {name: dict(kind='argument', source=i)
                                 for i, name in enumerate(descriptor['signature_arguments'])}

    def fresh_symbol(self, prefix):
        index = 0
        while f'{prefix}{index}' in self.symbols:
            index += 1
        symbol = f'{prefix}{index}'
        self.symbols.add(symbol)
        return symbol

    def execute(self, name, environment, path=()):
        for step in self.functions[name].steps:
            if isinstance(step, ProgramInvocation):
                self.control(self.program_controls.get((name, step.symbol), ()), environment,
                             (*path, step.symbol, 'incoming'))
                for program, launch in self.templates[step.symbol]:
                    self.invoke_program(name, program, launch, environment, path)
            elif isinstance(step, CallInvocation):
                self.control(self.controls.get((name, step.call), ()), environment, path)
                self.execute(step.callee, self.call_environment(name, step, environment, {}), (*path, step.call))
            elif isinstance(step, LoopInvocation):
                loop = self.loops[name][step.call]
                self.control(self.controls.get((name, f"{name}.{loop.loop_var.name}"), ()), environment, path)
                carry_controls = (
                    (dict(kind="barrier", scope=synchronization_scope_name(loop.carry_scope)),)
                    if loop.carry_bindings
                    else ()
                )
                for carry in loop.carry_bindings:
                    self.copy(name, carry, 'initial', 'current', environment, (*path, step.call, 'initial'))
                self.control(carry_controls, environment, (*path, step.call, 'initialized'))
                for iteration in range(step.start, step.stop, step.step):
                    induction = {loop.loop_var.name: iteration}
                    # Physical argument edges use the body induction buffer id.
                    induction[self.module.function_map[step.callee].parameters[0]] = iteration
                    self.execute(step.callee, self.call_environment(name, step, environment, induction),
                                 (*path, step.call, str(iteration)))
                    self.control(carry_controls, environment, (*path, step.call, str(iteration), 'yield_ready'))
                    for carry in loop.carry_bindings:
                        self.copy(
                            name, carry, "yielded", "staging", environment, (*path, step.call, str(iteration), "stage")
                        )
                    self.control(carry_controls, environment, (*path, step.call, str(iteration), "staged"))
                    for carry in loop.carry_bindings:
                        self.copy(
                            name, carry, "staging", "current", environment, (*path, step.call, str(iteration), "commit")
                        )
                    self.control(carry_controls, environment, (*path, step.call, str(iteration), "committed"))
                for carry in loop.carry_bindings:
                    self.copy(name, carry, 'current', 'result', environment, (*path, step.call, 'result'))
                self.control(carry_controls, environment, (*path, step.call, 'published'))
            else:
                raise CodegenError(
                    f"Structured Triton codegen does not support heterogeneous step {type(step).__name__!r}; "
                    "execute via HeterogeneousOrchestrator."
                )
        self.control(self.trailing_controls[name], environment, path)


def describe_structured_programs(module, plan, descriptor):
    requests = plan.get('programs')
    if plain_package_value(requests) != plain_package_value(module.metadata['kernel_program_partition']):
        raise CodegenError('Structured program plan differs from its typed partition.')
    builder = _StructuredPrograms(module, descriptor)
    builder.prepare_definitions(requests)
    builder.execute(module.entry, builder.root_environment)
    if (
        corex_single_owner(module.metadata["launch_contract"].get("grid_mesh") or {}, descriptor["platform"])
        and any(spec["requires_grid_wide_sync"] for spec in builder.launches)
    ):
        raise CodegenError("CoreX single-owner execution cannot launch a kernel with grid or device waits.")
    return {'kernel_program_schema': KERNEL_PROGRAM_STRUCTURED_SCHEMA,
            'program_execution': plain_package_value(module.metadata['kernel_program_execution']),
            'kernels': builder.launches, 'programs': builder.programs}
