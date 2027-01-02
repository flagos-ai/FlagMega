# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Structural and semantic verification for editable FlagMega checkpoints."""

from __future__ import annotations

from weakref import WeakValueDictionary, ref

from flagmega.errors import IRVerificationError
from flagmega.ir.core.model import IRModule, TupleType
from flagmega.ir.core.verify_constants import _verify_constant_recipes
from flagmega.ir.core.verify_types import _verify_type as _verify_type
from flagmega.ir.ops.core import get_definition as get_definition
from flagmega.ir.schemas.constant_recipe import ConstantPhase
from flagmega.ir.tir import PrimFunction, kernel_dispatch_of, verify_execution_functions, verify_prim_function

# IRModule recursively freezes its graph and metadata in ``__post_init__``.
# Verification is therefore stable for one object identity.  Compiler layers
# deliberately verify at public boundaries, and several of those boundaries
# see the exact same module; keep those checks cheap without trusting an equal
# but newly constructed/edit-resumed module.  Weak values prevent this cache
# from extending checkpoint lifetime, while the identity check makes reused
# CPython ids harmless.
_VERIFIED_MODULES: WeakValueDictionary[int, IRModule] = WeakValueDictionary()


# Frozen constant recipes obey the same contract, but their identity outlives
# the module they are attached to: rewrites republish the identical recipe
# objects on each new module. Context-independent verifiers need no ambient
# stage/dialect/entry in their key; custom verifiers retain that context.
# Include method identities so an override cannot inherit an old proof.
_VERIFIED_RECIPES: WeakValueDictionary[tuple, object] = WeakValueDictionary()


# Only explicitly context-independent verifiers can retain a local proof
# across module snapshots. Inputs are checked by object identity, so replacing
# a producer invalidates unchanged users. Weak references prevent proofs from
# retaining old graphs, and identity checks make recycled Python ids harmless.
_VERIFIED_NODES: dict[int, tuple] = {}


_RETIRED_METADATA_KEYS: set[str] = set()


def _sequence_definitions(operators):
    definitions = {}
    for operator in operators:
        definition = get_definition(operator)
        method = getattr(definition.verify, "__func__", definition.verify)
        definitions[operator] = (
            definition, _local_verification_signature(definition),
            bool(getattr(method, "_flagmega_context_independent", False)),
        )
    return definitions


def _local_verification_signature(definition):
    methods = tuple(getattr(getattr(definition, name), "__func__", getattr(definition, name)) for name in (
        "verify", "verify_arity", "normalize_attrs", "verify_parameter_types",
        "infer_call_type", "infer_type", "infer_effect", "ir_attrs",
    ))
    return (definition, _verify_type, *methods)


def _verify_local_node(node, module, definition, signature):
    method = getattr(definition.verify, "__func__", definition.verify)
    independent = getattr(method, "_flagmega_context_independent", False)
    inputs = tuple(module.node_map[value] for value in node.inputs)
    identity = id(node)
    proof = _VERIFIED_NODES.get(identity) if independent else None
    if (proof is not None and proof[0]() is node and proof[1] == signature
            and len(proof[2]) == len(inputs)
            and all(reference() is value for reference, value in zip(proof[2], inputs, strict=True))):
        return
    _verify_type(node.type, module.stage, node.id)
    definition.verify(node, module)
    if independent:
        def discard(reference):
            current = _VERIFIED_NODES.get(identity)
            if current is not None and current[0] is reference:
                _VERIFIED_NODES.pop(identity, None)
        _VERIFIED_NODES[identity] = (ref(node, discard), signature, tuple(ref(value) for value in inputs))


def register_retired_metadata_key(key: str) -> None:
    _RETIRED_METADATA_KEYS.add(key)


def verify_module(
    module: IRModule,
    *,
    expected_stage: str | None = None,
    expected_dialect: str | None = None,
) -> IRModule:
    _verify_retired_metadata(module)

    phase = _verify_module_headers(module, expected_stage, expected_dialect)

    if _VERIFIED_MODULES.get(id(module)) is module:
        return module
    from flagmega.ir.bufferization.synchronization_protocol import module_synchronization_protocol
    module_synchronization_protocol(module)
    if not module.nodes:
        raise IRVerificationError("An IR module must contain at least one node.", stage=module.stage)

    node_map = _verify_nodes(module)

    _verify_constant_phase(module, phase)

    function_names = _verify_functions(module, node_map)

    _verify_lowered_functions(module, function_names)

    _verify_calls(module, node_map)

    _verify_selections(module, node_map)

    if "transfer_plan" in module.metadata:
        from flagmega.ir.schemas.program_execution import ProgramExecution, verify_execution_dag

        raw_plan = module.metadata["transfer_plan"]
        if not isinstance(raw_plan, dict) and not hasattr(raw_plan, "get"):
            raise IRVerificationError("transfer_plan metadata must be a mapping.", stage=module.stage)
        raw_exec = raw_plan.get("execution")
        if raw_exec is None:
            raise IRVerificationError("transfer_plan requires an execution plan.", stage=module.stage)
        verify_execution_dag(ProgramExecution.from_data(raw_exec), valid_buffers=set(node_map))

    _VERIFIED_MODULES[id(module)] = module
    return module


def _verify_selections(module, node_map):
    point_map = {point.id: point for point in module.selection_points}
    if len(point_map) != len(module.selection_points):
        raise IRVerificationError("Selection point ids must be unique.", stage=module.stage)
    for point in module.selection_points:
        candidate_ids = {candidate.id for candidate in point.candidates}
        if len(candidate_ids) != len(point.candidates):
            raise IRVerificationError(f"Selection point {point.id!r} has duplicate candidates.", stage=module.stage)
        if point.default_candidate not in candidate_ids:
            raise IRVerificationError(
                f"Selection point {point.id!r} default {point.default_candidate!r} is not a candidate.",
                stage=module.stage,
            )
        if point.owner is not None and point.owner not in node_map:
            raise IRVerificationError(
                f"Selection point {point.id!r} owner {point.owner!r} does not exist.",
                stage=module.stage,
            )
    records: set[str] = set()
    for record in module.selections:
        if record.point_id in records:
            raise IRVerificationError(f"Selection {record.point_id!r} is recorded more than once.", stage=module.stage)
        records.add(record.point_id)
        point = point_map.get(record.point_id)
        if point is None:
            raise IRVerificationError(
                f"Selection record references unknown point {record.point_id!r}.", stage=module.stage)
        if record.candidate_id not in {candidate.id for candidate in point.candidates}:
            raise IRVerificationError(
                f"Selection {record.candidate_id!r} is not valid for point {record.point_id!r}.",
                stage=module.stage,
            )
        if point.kind == "distribution" and point.owner is not None:
            materialized = node_map[point.owner].metadata.get("distributed_candidate")
            if materialized is not None and record.candidate_id != materialized:
                raise IRVerificationError(
                    f"Distribution selection {record.candidate_id!r} does not match the materialized "
                    f"candidate {materialized!r} on owner {point.owner!r}; edit the distributed Python IR "
                    "or re-run AutoDistributed instead of changing only its selection record.",
                    stage=module.stage,
                    node_id=point.owner,
                )


def _verify_calls(module, node_map):
    external_signatures = module.metadata.get("function_signatures", {})
    for node in module.nodes:
        if node.op not in {"builtin.call", "tir.call"}:
            continue
        callee_name = str(node.attrs["callee"])
        callee = module.function_map.get(callee_name)
        prim_function = module.kernel_callable_map.get(callee_name)
        if callee is not None:
            parameter_types = tuple(node_map[value].type for value in callee.parameters)
            output_types = tuple(node_map[value].type for value in callee.outputs)
        elif prim_function is not None:
            parameter_types = prim_function.runtime_parameter_types
            return_type = prim_function.runtime_return_type
            output_types = return_type.fields if isinstance(return_type, TupleType) else (return_type,)
            dispatch = kernel_dispatch_of(prim_function)
            if dispatch is not None and (
                node.effect.kind.value != dispatch.effect_kind
                or node.effect.resource != dispatch.effect_resource
            ):
                raise IRVerificationError(
                    f"Call {node.id!r} effect does not match KernelDispatch @{callee_name}.",
                    stage=module.stage,
                    node_id=node.id,
                )
            if dispatch is not None:
                selection = module.selection_map.get(f"tir.{node.id}")
                if (
                    selection is not None
                    and selection.candidate_id != dispatch.semantic_candidate
                ):
                    raise IRVerificationError(
                        f"TIR selection {selection.candidate_id!r} does not match materialized "
                        f"KernelDispatch semantic candidate {dispatch.semantic_candidate!r} "
                        f"on node {node.id!r}; "
                        "edit or resume before lower-tir instead of changing only the final "
                        "selection record.",
                        stage=module.stage,
                        node_id=node.id,
                    )
        else:
            signature = (
                external_signatures.get(callee_name)
                if hasattr(external_signatures, "get")
                else None
            )
            if signature is None:
                raise IRVerificationError(
                    f"Call {node.id!r} references missing function {callee_name!r}.",
                    stage=module.stage,
                    node_id=node.id,
                )
            parameter_types = tuple(signature.get("parameters", ()))
            output_types = tuple(signature.get("outputs", ()))
        actual_types = tuple(node_map[value].type for value in node.inputs)
        if actual_types != parameter_types:
            raise IRVerificationError(
                f"Call {node.id!r} argument types do not match @{callee_name}: "
                f"expected {parameter_types!r}, got {actual_types!r}.",
                stage=module.stage,
                node_id=node.id,
            )
        expected_type = output_types[0] if len(output_types) == 1 else TupleType(output_types)
        if prim_function is not None:
            expected_type = prim_function.runtime_return_type
        if not output_types or node.type != expected_type:
            raise IRVerificationError(
                f"Call {node.id!r} result type does not match @{callee_name}.",
                stage=module.stage,
                node_id=node.id,
            )


def _verify_lowered_functions(module, function_names):
    prim_names: set[str] = set()
    for function in module.prim_functions:
        if not isinstance(function, PrimFunction):
            raise IRVerificationError("IRModule prim_functions must contain PrimFunction values.", stage=module.stage)
        if function.name in function_names or function.name in prim_names:
            raise IRVerificationError(f"Duplicate function/PrimFunction name {function.name!r}.", stage=module.stage)
        prim_names.add(function.name)
        verify_prim_function(function)
    from flagmega.ir.tir import KernelDefinition
    for kernel in module.kernel_definitions:
        if not isinstance(kernel, KernelDefinition):
            raise IRVerificationError("kernel_definitions must contain KernelDefinition values.", stage=module.stage)
        if kernel.name in function_names or kernel.name in prim_names:
            raise IRVerificationError(f"Duplicate kernel name {kernel.name!r}.", stage=module.stage)
        prim_names.add(kernel.name)
        verify_prim_function(kernel)
    verify_execution_functions(module)
    from flagmega.ir.tir.heterogeneous import verify_heterogeneous_programs

    verify_heterogeneous_programs(module)
    from flagmega.ir.schemas.program_execution import verify_program_execution
    verify_program_execution(module)


def _verify_functions(module, node_map):
    function_names: set[str] = set()
    for function in module.functions:
        if function.name in function_names:
            raise IRVerificationError(f"Duplicate function name {function.name!r}.", stage=module.stage)
        function_names.add(function.name)
        for parameter in function.parameters:
            if parameter not in node_map or node_map[parameter].op != "builtin.var":
                raise IRVerificationError(
                    f"Function {function.name!r} parameter {parameter!r} must reference builtin.var.",
                    stage=module.stage,
                    node_id=parameter,
                )
        for output in function.outputs:
            if output not in node_map:
                raise IRVerificationError(
                    f"Function {function.name!r} output {output!r} does not exist.",
                    stage=module.stage,
                    node_id=output,
                )
    if module.entry not in function_names:
        raise IRVerificationError(f"Entry function {module.entry!r} does not exist.", stage=module.stage)
    from flagmega.ir.core.region import verify_regions
    verify_regions(module)
    return function_names


def _verify_constant_phase(module, phase):
    assets = tuple(
        node for node in module.nodes
        if node.op == "builtin.const_asset"
        or (node.op == "tir.buffer" and "constant_recipe" in node.metadata)
    )
    if phase == ConstantPhase.OPEN and (assets or module.constant_recipes):
        raise IRVerificationError(
            "constants_open IR cannot contain constant recipes or builtin.const_asset.", stage=module.stage)
    if phase == ConstantPhase.FROZEN:
        _verify_constant_recipes(module, assets)


def _verify_nodes(module):
    prior = module._verification_cache.proof
    same_nodes = prior is not None and prior[0] is module.nodes
    definitions = _sequence_definitions(prior[1]) if same_nodes else {}
    reuse = same_nodes and definitions == prior[1]
    if reuse:
        # Topology and local input identities cannot change when the entire
        # immutable node tuple is shared. Recheck every verifier that consumes
        # ambient module context, and keep all module-wide checks below.
        module.__dict__["node_map"] = prior[3]
        node_map = module.node_map
        for node in prior[2]:
            definition, signature, _ = definitions[node.op]
            _verify_local_node(node, module, definition, signature)
    else:
        node_map = {}
    for node in (() if reuse else module.nodes):
        if node.id in node_map:
            raise IRVerificationError(f"Duplicate node id {node.id!r}.", stage=module.stage, node_id=node.id)
        for input_id in node.inputs:
            if input_id not in node_map:
                raise IRVerificationError(
                    f"Node {node.id!r} references missing or non-topological input {input_id!r}.",
                    stage=module.stage,
                    node_id=node.id,
                )
        try:
            if node.op not in definitions:
                definition = get_definition(node.op)
                method = getattr(definition.verify, "__func__", definition.verify)
                definitions[node.op] = (definition, _local_verification_signature(definition),
                                        bool(getattr(method, "_flagmega_context_independent", False)))
            definition, signature, _ = definitions[node.op]
        except KeyError as error:
            raise IRVerificationError(
                f"No op definition is registered for {node.op!r}.",
                stage=module.stage,
                node_id=node.id,
            ) from error
        _verify_local_node(node, module, definition, signature)
        node_map[node.id] = node

    ambient_nodes = prior[2] if reuse else tuple(node for node in module.nodes if not definitions[node.op][2])
    module._verification_cache.proof = (module.nodes, definitions, ambient_nodes, module.node_map)
    return node_map


def _verify_module_headers(module, expected_stage, expected_dialect):
    try:
        phase = ConstantPhase(str(module.metadata.get("constant_phase", ConstantPhase.OPEN.value)))
    except ValueError as error:
        raise IRVerificationError(
            f"Unknown constant phase {module.metadata.get('constant_phase')!r}.", stage=module.stage) from error
    if expected_stage is not None and module.stage != expected_stage:
        raise IRVerificationError(
            f"Expected stage {expected_stage!r}, got {module.stage!r}.",
            stage=module.stage,
        )
    if expected_dialect is not None and module.dialect != expected_dialect:
        raise IRVerificationError(
            f"Expected dialect {expected_dialect!r}, got {module.dialect!r}.",
            stage=module.stage,
        )
    return phase


def _verify_retired_metadata(module):
    from flagmega.ir.ops.core import ensure_dialect_ops

    if module.metadata:
        ensure_dialect_ops()
    for retired in sorted(_RETIRED_METADATA_KEYS.intersection(module.metadata)):
        raise IRVerificationError(
            f"Obsolete module metadata {retired!r} is unsupported.",
            stage=module.stage,
        )
