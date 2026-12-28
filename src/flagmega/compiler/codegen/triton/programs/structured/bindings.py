# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton structured bindings."""

from flagmega.errors import CodegenError
from flagmega.ir.tir.serde_verify.visitor import iter_tir_children


def _split_call_args(text: str) -> list[str]:
    arguments = []
    depth = start = 0
    for index, character in enumerate(text):
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
        elif character == "," and depth == 0:
            arguments.append(text[start:index].strip())
            start = index + 1
    if text[start:].strip():
        arguments.append(text[start:].strip())
    return arguments


def _bind_cold_stage_layer(program):
    calls = program["render_calls"]
    if len(calls) != 1 or "cold_stage_phase" not in calls[0] or not calls[0]["grouped_layer_operand"]:
        return program
    call, = calls
    arguments = _split_call_args(program["entry_events"][0]["arguments"])
    layer = arguments[call["arguments"].index(call["grouped_layer"])]
    if layer not in program["signature_arguments"]:
        raise CodegenError("A reusable cold expert phase requires a directly bound layer scalar.")
    return {**program, "render_calls": [{**call, "grouped_entry_layer": layer}]}


def _walk(statement):
    yield statement
    for child in iter_tir_children(statement):
        yield from _walk(child)


def _pointer(base, dtype, offset=0, stride=0, *, linear_source=None, linear_stride=0):
    if base['kind'] not in {'argument', 'pointer'}:
        raise CodegenError('Structured pointer bindings require a physical root allocation.')
    previous = base.get('scope_stride_bytes', 0)
    if previous and stride and previous != stride:
        raise CodegenError('Structured frames have incompatible physical scope strides.')
    prev_lin_source = base.get('linear_source')
    prev_lin_stride = int(base.get('linear_stride_bytes', 0))
    if prev_lin_stride and linear_stride and prev_lin_source != linear_source:
        raise CodegenError('Structured frames have incompatible symbolic linear offset sources.')
    binding = dict(kind='pointer', source=base['source'], dtype=dtype,
                   byte_offset=base.get('byte_offset', 0)+offset, scope_stride_bytes=previous or stride)
    total_linear = prev_lin_stride + int(linear_stride)
    if total_linear:
        binding['linear_source'] = prev_lin_source if prev_lin_stride else linear_source
        binding['linear_stride_bytes'] = total_linear
    return binding


def _compose(binding, environment):
    if binding['kind'] == 'immediate':
        return dict(binding)
    base = environment[binding['source']]
    if binding['kind'] == 'argument':
        return dict(base)
    if binding['kind'] == 'pointer':
        linear_source = binding.get('linear_source')
        if linear_source is not None and linear_source in environment:
            linear_source = environment[linear_source]['source']
        return _pointer(base, binding['dtype'], binding['byte_offset'], binding['scope_stride_bytes'],
                        linear_source=linear_source, linear_stride=int(binding.get('linear_stride_bytes', 0)))
    if binding['kind'] == 'scalar_argument':
        if base['kind'] == 'immediate':
            return {**base, 'value': base['value']+binding['add'] if binding['add'] else base['value']}
        return dict(kind='scalar_argument', source=base['source'], dtype=binding['dtype'],
                    add=base.get('add', 0)+binding['add'])
    raise CodegenError('Unknown typed structured argument binding.')
