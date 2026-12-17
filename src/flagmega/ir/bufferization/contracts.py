# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Structural contracts of a bufferized module."""

from __future__ import annotations

from itertools import pairwise

from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization.access_analysis import _node_accesses
from flagmega.ir.bufferization.call_accesses import CallAccessResolver, outlined_routed_stage
from flagmega.ir.bufferization.memory_pool import STAGE_SLOT_BYTES
from flagmega.ir.bufferization.plan import BufferPlan
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.core.model import IRModule
from flagmega.ir.schemas.program_order import program_ancestors


def shared_workspace_buffer_id(function_name: str, workspace_name: str) -> str:
    if not function_name or not workspace_name:
        raise ValueError("Shared workspace identity requires function and workspace names.")
    return f"@{function_name}.shared.{workspace_name}"


def expert_pack_layer_encodings(layer_id):
    """Encodings pinned by the existing C3 expert pack schema."""
    return ("IQ4_XS" if layer_id == 39 else "IQ3_S",
            "Q6_K" if layer_id in (34, 38, 39) else "IQ4_XS")


def expert_bank_epochs(module: IRModule, plan: BufferPlan) -> tuple[tuple[int, str, str, str, str], ...]:
    """Prove the fixed stage bank's byte users and inter-launch completion."""
    programs = module.metadata.get("kernel_program_partition")
    ancestors = program_ancestors(programs)
    if ancestors is None:
        raise IRVerificationError("Expert bank requires an explicit entry program DAG.")
    program_for = {call: program for program in programs for call in program.get("calls", ())}
    entry = plan.function_map[module.entry]
    values = dict(entry.values)
    buffers = plan.buffer_map
    root_names = plan.expert_bank.roots
    resolver = CallAccessResolver(module, plan, _node_accesses)
    stages = {}
    producers = {}

    def require_edge(before, after):
        if program_for[before]["symbol"] not in ancestors[program_for[after]["symbol"]]:
            raise IRVerificationError(f"Expert bank requires completion from {before!r} to {after!r}.")

    for node in function_nodes(module, module.function_map[module.entry]):
        if node.op not in {"tir.call", "tir.kernel", "builtin.call", "control.for"}:
            continue
        call = plan.call_map.get(node.id)
        stage = None if call is None else outlined_routed_stage(module, plan.function_map[call.callee])
        accesses = resolver.accesses(module.entry, node, values)
        bank_accesses = {(a.buffer, a.storage, a.mode) for a in accesses if a.storage in root_names}
        if stage is None:
            binds_bank = call is not None and any(
                buffers[actual].storage in root_names for _, actual in (*call.arguments, *call.results))
            if bank_accesses or binds_bank:
                raise IRVerificationError(
                    f"Only an outlined routed stage may access expert bank storage ({node.id!r})."
                )
            continue
        tag, layer_id, operands, output = _validate_routed_stage_contract(
            stage, program_for, node, plan, call, bank_accesses
        )
        stages[node.id] = (tag, layer_id, operands, output)
        producers[output] = node.id

    def producer(value, tag, consumer):
        call = producers.get(value)
        if call is None or stages[call][0] != tag:
            raise IRVerificationError(f"Routed stage {consumer!r} requires a {tag} result.")
        require_edge(call, consumer)
        return call

    epochs = {}
    used = set()
    _validate_bank_epoch_chains(stages, producer, require_edge, epochs, buffers, used)
    if not epochs or used != set(stages):
        raise IRVerificationError("Each expert bank stage must belong to a complete routed epoch.")
    ordered = tuple(epochs[call] for call in stages if call in epochs)
    for previous, following in pairwise(ordered):
        require_edge(previous[3], following[1])
    return ordered


def _validate_routed_stage_contract(stage, program_for, node, plan, call, bank_accesses):
    tag, body, dispatch = stage
    program = program_for.get(node.id)
    if program is None or tuple(program["calls"]) != (node.id,):
        raise IRVerificationError("Each routed stage requires its own entry program and completion.")
    local = dict(plan.function_map[call.callee].values)
    arguments = dict(call.arguments)
    operands = tuple(arguments.get(local[input_id][0]) for input_id in body.inputs)
    if any(value is None for value in operands) or len(call.results) != 1:
        raise IRVerificationError("An outlined routed stage must use its typed call formals and result.")
    formal, output = call.results[0]
    if local[body.id] != (formal,):
        raise IRVerificationError("An outlined routed stage must return its kernel result.")
    named_inputs = {
        "gather": ("cold_mapped_base", "layer_desc", "expert_offsets"),
        "gate_up": ("resident_base", "stage_base", "layer_desc", "expert_offsets", None, None, "iq3s_grid"),
        "down": ("resident_base", "stage_base", "layer_desc", "expert_offsets"),
    }.get(tag, ())
    count = min(len(operands), len(named_inputs))
    expected = {
        (value, name, "read")
        for value, name in zip(operands[:count], named_inputs[:count], strict=True)
        if name is not None
    }
    if tag == "gather":
        expected.add((output, "stage_base", "write"))
    if expected != bank_accesses:
        raise IRVerificationError(f"Routed stage {node.id!r} has invalid expert bank reads or writes.")
    attrs = dispatch.semantic_attrs
    layer_id = attrs.get("layer_id")
    if tag in {"gather", "gate_up", "down"}:
        if type(layer_id) is not int or not 0 <= layer_id < 40:
            raise IRVerificationError(f"Routed stage {node.id!r} requires a verified trunk layer ID.")
        gate, down = expert_pack_layer_encodings(layer_id)
        expected_attrs = {
            "gate_up": dict(gate_weight_encoding=gate, up_weight_encoding=gate, intermediate_dim=512),
            "down": dict(down_weight_encoding=down, hidden_dim=2048),
            "gather": dict(stage_slot_bytes=STAGE_SLOT_BYTES),
        }[tag]
        if tag == "gather" and attrs.get("gate_weight_encoding") is not None:
            expected_attrs.update(gate_weight_encoding=gate, down_weight_encoding=down,
                                  hidden_dim=2048, intermediate_dim=512)
        if any(attrs.get(key, value) != value for key, value in expected_attrs.items()):
            raise IRVerificationError(f"Routed stage {node.id!r} specialization disagrees with its C3 descriptor.")
    return tag, layer_id, operands, output


def _validate_bank_epoch_chains(stages, producer, require_edge, epochs, buffers, used):
    for combine, (tag, _, operands, _) in stages.items():
        if tag != "combine":
            continue
        down = producer(operands[0], "down", combine)
        _, layer, down_inputs, parts = stages[down]
        swiglu = producer(down_inputs[5], "swiglu_q8", down)
        gate = producer(stages[swiglu][2][0], "gate_up", swiglu)
        _, gate_layer, gate_inputs, _ = stages[gate]
        hidden = producer(gate_inputs[5], "hidden_q8", gate)
        gather = producer(gate_inputs[1], "gather", gate)
        require_edge(gather, down)
        _, gather_layer, gather_inputs, stage = stages[gather]
        if (
            gather in epochs
            or layer != gate_layer
            or layer != gather_layer
            or down_inputs[1] != stage
            or down_inputs[4] != gather_inputs[3]
            or gate_inputs[4] != gather_inputs[3]
        ):
            raise IRVerificationError(
                "A routed epoch requires one gather/gate-up/down chain for the same layer and IDs."
            )
        # The down result and the routed scores are separate live readers of
        # combine. A new gather can reuse stage immediately after down.
        spans = [buffers[value].physical_access_span for value in (stage, parts, operands[1])]
        if any(left.may_alias(right) for i, left in enumerate(spans) for right in spans[i + 1:]):
            raise IRVerificationError("Combine parts and scores must have separate storage from stage and each other.")
        epochs[gather] = (layer, gather, gate, down, combine)
        used.update((gather, gate, hidden, swiglu, down, combine))
