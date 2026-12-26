# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Kernel materialization."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace

from flagmega.errors import IRVerificationError
from flagmega.io.legacy_launch_names import (
    PREFILL_EXPERT_NORM_FUSED,
    PREPARED_PREFILL,
)
from flagmega.ir.core.memory_effect import MemoryAccessMode, MemoryEffect
from flagmega.ir.core.model import IRModule, Node, RefType, TupleType, logical_type
from flagmega.ir.ops.core import get_definition
from flagmega.ir.tir import (
    InplaceAliasCandidate,
    KernelDefinition,
    KernelDispatch,
    PrimParameter,
    PrimParameterRole,
    Return,
    ReturnBinding,
    TIRMicroKernelSelection,
    ValueRef,
)

# Historical kernel identities omitted this default wire-format field.
_LEGACY_MODULE_KIND = "triton"


def materialize_kernel_definitions(module: IRModule, *, module_kind: str = _LEGACY_MODULE_KIND) -> IRModule:
    """Intern one typed kernel contract per implementation/physical ABI.

    Graph references share immutable selection data. Later KernelInvoke nodes
    bind actual buffers in the enclosing function's scheduling region; these
    definitions are not executable functions and own no pipeline lifetime.
    """


    identities: dict[str, KernelDefinition] = {}
    names: dict[str, str] = {}
    result_functions = list(module.kernel_callable_map.values())
    occupied = {value.name for value in module.functions}
    for function in module.kernel_callable_map.values():
        occupied.add(function.name)
        identity = _existing_kernel_identity(function)
        if identity is not None:
            identities[identity] = function
            names[function.name] = identity

    nodes: list[Node] = []
    for node in module.nodes:
        if node.op != "tir.kernel":
            nodes.append(node)
            continue
        function, identity = _kernel_definition(node, module, module_kind=module_kind)
        existing = identities.get(identity)
        if existing is None:
            name = function.name
            if name in occupied:
                previous = names.get(name)
                if previous != identity:
                    raise IRVerificationError(
                        f"Generated PrimFunction @{name} collides with an unrelated function.",
                        stage=module.stage,
                        node_id=node.id,
                    )
            else:
                occupied.add(name)
                names[name] = identity
                identities[identity] = function
                result_functions.append(function)
            existing = function
        nodes.append(Node(
            id=node.id,
            op="tir.call",
            inputs=node.inputs,
            type=node.type,
            effect=node.effect,
            attrs={"callee": existing.name},
            metadata=node.metadata,
        ))
    from flagmega.ir.tir.kernels.kernel_definition import replace_kernel_callables
    return replace_kernel_callables(module, result_functions, nodes=tuple(nodes))


def _native_formal_alignment(node, name):
    """Declared scalar access requirements propagate through caller aliases."""
    from flagmega.abi.formats.iq4_xs_q8_1.contract import OPS, selected_parameter_alignments
    from flagmega.ir.ops.nn.moe.fp32_router_logits import INPUT_ALIGNMENT, Fp32RouterLogits
    op=node.attrs.get("semantic_op")
    if op == "nn.dual_rms_norm_q8_prepare":
        return 4 if name == "result" else None
    if op in {"nn.add_rms_norm_q8_prepare", "nn.norm_apply_q8_prepare"}:
        tuple_result = op == "nn.add_rms_norm_q8_prepare" or node.attrs["semantic_attrs"]["dual_output"]
        return 4 if name == ("result_1" if tuple_result else "result") else None
    if op == "math.q6_k_q8_1_prepare":
        return 16 if name == "result" else 4
    parameters = node.attrs.get("parameters", node.attrs.get("semantic_parameters", {}))
    if ("verify_q8_output" in parameters and name == f'result_{parameters["verify_q8_output"]}'
            or name == "value" and parameters.get("verify_q8_input_k")):
        return 16
    if parameters.get("q8_1_epilogue") and (op, name) in {
        ("nn.hc_pre_collapse", "result_1"), ("nn.gdn_recurrent_core", "result_0"),
    }:
        return 16
    if name == "value" and node.attrs.get("parameters", {}).get("prequantize_q8_1"):
        return 16
    if op == "nn.swiglu_block_scaled_matmul":
        return 8 if name in ("gate_weight", "up_weight") else 4
    if (node.attrs.get("parameters", {}).get("variant") in {"q4_0_persistent", "q4_0_planar"}
            and op in {"nn.routed_bank_gate_up", "nn.routed_bank_down"}):
        return 2 if name in {"gate_weight", "up_weight", "down_weight"} else None
    if op == "nn.gated_residual_inject":
        return 4
    if op == Fp32RouterLogits.op_name:
        return 4 if name == "result" else INPUT_ALIGNMENT
    from flagmega.ir.ops.nn.moe.routed_experts import ROUTED_STAGES
    if op in ROUTED_STAGES:
        stage = ROUTED_STAGES[op]
        if name == "result":
            return stage.result_alignment
        return next((spec[2] for parameter, spec in zip(stage.input_parameters[:len(stage.operands)],
                                                       stage.operands, strict=True) if parameter.name == name), None)
    if op not in OPS:
        return None
    params = node.attrs.get("parameters", {})
    facts = node.attrs.get("facts", {})
    declared = facts.get("native_parameter_alignments")
    if declared is None:
        # The selected variant remains authoritative for checkpoints written
        # before alignment facts were included in their selection records.
        declared = selected_parameter_alignments(OPS[op], node.attrs["semantic_attrs"], params)
    return declared.get(name)


def _kernel_definition(
    node: Node, module: IRModule, *, module_kind: str = _LEGACY_MODULE_KIND
) -> tuple[KernelDefinition, str]:

    definition = get_definition(str(node.attrs["semantic_op"]))
    parameter_infos = tuple(_parameter_info(definition.input_parameters, index) for index in range(len(node.inputs)))
    parameter_names = _unique_parameter_names(parameter_infos)
    has_state_out = "state_out" in parameter_names and definition.op_name in {
        "nn.gdn_convolution", "nn.gdn_recurrent_core", "nn.gdn_fused_q8",
    }

    def operand_effect(parameter, name, input_id):
        declared = definition.input_memory_effect(parameter, module.node_map[input_id].type)
        if dict(node.attrs.get("semantic_attrs") or {}).get("deferred_updates") and name in ("state", "state_out"):
            # The kept updates go into the state; this step's replace them.
            return MemoryEffect.for_fields(recurrent=MemoryEffect.READ_WRITE)
        if has_state_out and name == "state":
            return MemoryEffect.for_fields(**{field: MemoryEffect.READ for field, _ in declared.field_effects})
        return declared

    parameter_effects = tuple(
        _implementation_memory_effect(operand_effect(value, name, input_id), node, module,
                                      parameter_name=name, input_names=parameter_names)
        for value, name, input_id in zip(parameter_infos, parameter_names, node.inputs, strict=True)
    )
    roles = tuple(
        _parameter_role(effect, module.node_map[input_id].type)
        for effect, input_id in zip(
            parameter_effects, node.inputs, strict=True
        )
    )
    from flagmega.abi.formats.iq4_xs_q8_1.contract import OPS as Q8_OPS
    if definition.op_name in Q8_OPS:
        # Keep placeholder pointer identity in the formal ABI without READ effects.
        roles = tuple(PrimParameterRole.INPUT if name.endswith("_scale") else role
                      for name, role in zip(parameter_names, roles, strict=True))
    parameters = tuple(
        PrimParameter(name, value_type, role, alignment_bytes=_native_formal_alignment(node, name))
        for name, value_type, role in zip(
            parameter_names,
            (module.node_map[value].type for value in node.inputs),
            roles, strict=True,
        )
    )
    reads = tuple(
        name for name, effect in zip(parameter_names, parameter_effects, strict=True)
        if effect.physical_mode & MemoryAccessMode.READ
    )
    result_fields = _result_fields(node.type)
    result_names = tuple(name for name, _ in result_fields)
    result_effects = definition.result_memory_effects or tuple(
        _result_memory_effect(value_type) for _, value_type in result_fields
    )
    implementation_params = node.attrs.get("parameters", node.attrs.get("semantic_parameters", {}))
    if implementation_params.get("verify_output_splits") and result_effects == (MemoryEffect.CHIP_WRITE,):
        result_effects *= len(result_fields)
    if len(result_effects) != len(result_fields):
        raise IRVerificationError(
            f"Op {definition.op_name!r} declares {len(result_effects)} result "
            f"memory effects for {len(result_fields)} ABI results.",
            stage=module.stage, node_id=node.id,
        )
    if any(
        isinstance(logical_type(value_type), RefType) and effect != MemoryEffect.NONE
        for (_, value_type), effect in zip(result_fields, result_effects, strict=True)
    ):
        raise IRVerificationError(
            "An input-owned Ref result must not declare a second physical access.",
            stage=module.stage, node_id=node.id,
        )
    result_effects = tuple(
        _implementation_memory_effect(effect, node, module, is_result=True, input_names=parameter_names)
        for effect in result_effects
    )
    reads += tuple(
        name for name, effect in zip(result_names, result_effects, strict=True)
        if effect.physical_mode & MemoryAccessMode.READ
    )
    writes = tuple(
        name for name, effect in zip(parameter_names, parameter_effects, strict=True)
        if effect.physical_mode & MemoryAccessMode.WRITE
    ) + tuple(
        name for name, effect in zip(result_names, result_effects, strict=True)
        if effect.physical_mode & MemoryAccessMode.WRITE
    )
    memory_effects = tuple(
        (name, effect)
        for name, effect in zip(parameter_names, parameter_effects, strict=True)
    ) + tuple(
        (name, effect)
        for name, effect in zip(result_names, result_effects, strict=True)
    )
    kernel_parameters = dict(node.attrs.get("parameters", {}))
    raw_workspaces = tuple(kernel_parameters.pop("workspaces", ()))
    workspaces = tuple(_workspace_requirement(value) for value in raw_workspaces)
    if definition.op_name == "nn.qsa_indexer":
        state_type = module.node_map[definition.state.read(node.inputs)].type
        tokens = logical_type(node.type).shape[0].maximum
        rank = definition.rank_workspace(state_type, node.attrs["semantic_attrs"], tokens)
        if module.metadata.get(PREFILL_EXPERT_NORM_FUSED) and tokens > 1:
            # QSA runs after the previous layer's routed parts have been reduced.
            rank = tuple(replace(workspace, memory_space="workspace") for workspace in rank)
        workspaces += rank
    common_dispatch = {
        "semantic_op": str(node.attrs["semantic_op"]),
        "arguments": parameter_names,
        "outputs": result_names,
        "workspaces": workspaces,
        "inplace_alias_candidates": _inplace_alias_candidates(
            definition,
            parameter_infos,
            parameter_names,
            node.type,
            result_names,
            fused_input_types=(
                tuple(module.node_map[value].type for value in node.inputs)
                if node.attrs["semantic_attrs"].get("pre_ops") or node.attrs["semantic_attrs"].get("post_ops")
                else None
            ),
        ),
        "semantic_attrs": node.attrs["semantic_attrs"],
        "reads": reads,
        "writes": writes,
        "memory_effects": memory_effects,
        "effect_kind": node.effect.kind.value,
        "effect_resource": node.effect.resource,
    }
    if (definition.op_name == "nn.gdn_convolution" and kernel_parameters.get("variant") == PREPARED_PREFILL
            and kernel_parameters.get("conv_inplace")):
        # This launch gives one CTA exclusive ownership of each channel tile.
        common_dispatch["inplace_alias_candidates"] += (
            InplaceAliasCandidate(output=result_names[0], input=parameter_names[0]),
        )
    if "semantic_candidate" in node.attrs:
        dispatch = KernelDispatch(
            **common_dispatch,
            semantic_candidate=str(node.attrs["semantic_candidate"]),
            semantic_parameters=node.attrs.get("semantic_parameters", {}),
            semantic_facts=node.attrs.get("semantic_facts", {}),
        )
    else:
        candidate = str(node.attrs["candidate"])
        facts = dict(node.attrs["facts"])
        requires = facts.pop("requires", ())
        dispatch = KernelDispatch(
            **common_dispatch,
            semantic_candidate=candidate,
            microkernel=TIRMicroKernelSelection(
                implementation=candidate,
                family=str(kernel_parameters.get("family", common_dispatch["semantic_op"])),
                variant=str(kernel_parameters.get("variant", candidate)),
                parameters=kernel_parameters,
                facts=facts,
                requires=requires,
            ),
        )
    payload = {
        "dispatch": dispatch.to_data(),
        "input_types": [module.node_map[value].type.to_data() for value in node.inputs],
        "result_type": node.type.to_data(),
        "effect": node.effect.to_data(),
    }
    if module_kind != _LEGACY_MODULE_KIND:
        payload["module_kind"] = module_kind
    if dispatch.semantic_op in {
        "distributed.boxing",
        "distributed.force_boxing",
    }:
        # nncase lowers Boxing recursively at its call site.  Its physical
        # ABI depends not only on DistributedType but also on whether the
        # selected source/result buffer is canonical-global, compact-local,
        # or compact-per-owner.  Those storage facts are assigned by the
        # later buffer planner and are intentionally absent from graph types,
        # so two Boxing sites must not share a pre-bufferization PrimFunction.
        payload["call_site"] = node.id
    identity = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    if "semantic_candidate" in node.attrs:
        family = dispatch.semantic_op
        variant = dispatch.semantic_candidate
    else:
        kernel_parameters = node.attrs["parameters"]
        family = str(kernel_parameters.get("family", dispatch.semantic_op))
        variant = str(kernel_parameters.get("variant", dispatch.candidate))
    stem = re.sub(r"[^a-zA-Z0-9_]+", "_", f"{family}_{variant}").strip("_").lower()
    name = f"kernel_{stem[:64]}_{identity[:16]}"
    result_parameters = tuple(
        PrimParameter(name, value_type, PrimParameterRole.OUTPUT, alignment_bytes=_native_formal_alignment(node, name))
        for name, value_type in result_fields
    )
    workspace_parameters = tuple(
        PrimParameter(
            value.name,
            value.type,
            PrimParameterRole.WORKSPACE,
            memory_space=value.memory_space,
        )
        for value in workspaces
    )
    function = KernelDefinition(
        name=name,
        module_kind=module_kind,
        parameters=(*parameters, *result_parameters, *workspace_parameters),
        dispatch=dispatch,
        results=Return(tuple(
            ReturnBinding(ValueRef(name, value_type), name)
            for name, value_type in result_fields
        )),
        attrs={"tuple_result": True} if isinstance(node.type, TupleType) and len(result_fields) == 1 else {},
    )
    return function, identity


from flagmega.abi.programs.checks.kernel_parameter_contracts import (
    _existing_kernel_identity as _existing_kernel_identity,
)
from flagmega.abi.programs.checks.kernel_parameter_contracts import (
    _implementation_memory_effect as _implementation_memory_effect,
)
from flagmega.abi.programs.checks.kernel_parameter_contracts import (
    _inplace_alias_candidates as _inplace_alias_candidates,
)
from flagmega.abi.programs.checks.kernel_parameter_contracts import (
    _parameter_info as _parameter_info,
)
from flagmega.abi.programs.checks.kernel_parameter_contracts import (
    _parameter_role as _parameter_role,
)
from flagmega.abi.programs.checks.kernel_parameter_contracts import (
    _result_fields as _result_fields,
)
from flagmega.abi.programs.checks.kernel_parameter_contracts import (
    _result_memory_effect as _result_memory_effect,
)
from flagmega.abi.programs.checks.kernel_parameter_contracts import (
    _unique_parameter_names as _unique_parameter_names,
)
from flagmega.abi.programs.checks.kernel_parameter_contracts import (
    _workspace_requirement as _workspace_requirement,
)
