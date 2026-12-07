# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in execution policy for the four-row text decoder's GDN layer body."""

from dataclasses import replace

from flagmega.errors import IRVerificationError
from flagmega.ir.execution_mesh import ExecutionMesh
from flagmega.ir.launch_recipe import TaskLaunchRecipe
from flagmega.passes.functions.graph import function_nodes

REQUEST_KEY = "mtp4_gdn_layer_cooperative_mesh"
FUNCTION = "decode_linear_0"
MESH = ExecutionMesh.fixed((1,))
# The RTX 5060 Ti has 36 SMs. Use one resident CTA per SM for the first
# implementation. The driver still checks cooperative admission at launch.
RESIDENT_GRID = TaskLaunchRecipe(36, 1, "persistent", max_ctas=36, ctas_per_sm=1)


def prepare_cooperative_layer(module):
    """Assign one owner to the GDN body through the MLP down result."""
    if (module.stage not in {"unused_functions_removed", "distribution_constants_frozen"}
            or module.metadata.get("tokens_per_call") != 4
            or module.metadata.get("scope") != "text-decoder"
            or module.metadata.get("num_hidden_layers") != 64):
        raise IRVerificationError("The cooperative GDN policy requires a pre-distribution four-row decoder.",
                                  stage=module.stage)
    function = module.function_map.get(FUNCTION)
    if function is None:
        raise IRVerificationError("The cooperative GDN layer function is missing.", stage=module.stage)
    parameters = set(function.parameters)
    nodes = {node.id: node for node in function_nodes(module, function)}
    boundary = f"{FUNCTION}_mlp_down"
    if boundary not in nodes:
        raise IRVerificationError("The cooperative GDN layer MLP down boundary is missing.", stage=module.stage)
    closure = set()
    pending = [boundary]
    while pending:
        node_id = pending.pop()
        node = nodes[node_id]
        if node_id in closure or node_id in parameters or not node.inputs:
            continue
        closure.add(node_id)
        pending.extend(node.inputs)

    from flagmega.ir.ops.math._iq4_q8 import OPS
    q8 = [nodes[node_id] for node_id in closure if nodes[node_id].op in OPS]
    recurrent = [nodes[node_id] for node_id in closure if nodes[node_id].op == "nn.gdn_recurrent_core"]
    if (len(q8) != 10 or sum(OPS[node.op] == "q8_1_prepare" for node in q8) != 5
            or len(recurrent) != 1):
        raise IRVerificationError("The cooperative GDN call closure differs from the four-row layer plan.",
                                  stage=module.stage)
    requested = replace(module, metadata={**module.metadata, REQUEST_KEY: tuple(sorted(closure))})
    annotated = tuple(
        replace(node, metadata={**node.metadata, **cooperative_node_options(requested, node)})
        if node.id in closure else node
        for node in module.nodes
    )
    return replace(requested, nodes=annotated)


def cooperative_node_options(module, node):
    if node.id not in module.metadata.get(REQUEST_KEY, ()):
        return {}
    return {
        "execution_mesh": MESH.to_data(),
        "kernel_program_kind": "persistent",
        "kernel_num_warps": 4,
        "kernel_maxnreg": 80,
        "kernel_enable_static_shared": True,
    }


def cooperative_program_options(module, function, nodes):
    requested = module.metadata.get(REQUEST_KEY, ())
    if function != FUNCTION or not requested or not any(node.id in requested for node in nodes):
        return {}
    if not all(node.id in requested for node in nodes):
        raise IRVerificationError("The cooperative GDN program crosses its layer boundary.", stage=module.stage)
    return {
        "symbol": REQUEST_KEY,
        "grid": RESIDENT_GRID.grid_upper_bound,
        "launch_recipe": RESIDENT_GRID.to_data(),
        "requires_grid_wide_sync": True,
    }


def verify_cooperative_request(module, request):
    if request.get("symbol") != REQUEST_KEY:
        return False
    from flagmega.codegen.triton.package_plan import plain_package_value
    from flagmega.ir.distributed_type import placement_from_data

    partition = module.metadata.get(REQUEST_KEY, ())
    calls = request["calls"]
    domain = placement_from_data(request["data_placement"])
    if (request.get("function") != FUNCTION or module.metadata.get("tokens_per_call") != 4
            or not partition or len(calls) < 11 or any(call not in partition for call in calls)
            or plain_package_value(request.get("execution_mesh")) != plain_package_value(MESH.to_data())
            or domain.hierarchy != (1,) or domain.hierarchy_levels != "b"
            or request.get("program_kind") != "persistent"
            or request.get("requires_grid_wide_sync") is not True
            or request.get("enable_static_shared") is not True
            or request.get("num_warps") != 4 or request.get("maxnreg") != 80
            or request.get("tasks_per_owner", 1) != 1 or "depends_on" in request
            or tuple(request.get("grid", ())) != RESIDENT_GRID.grid_upper_bound
            or plain_package_value(request.get("launch_recipe")) != RESIDENT_GRID.to_data()):
        raise IRVerificationError("Invalid cooperative four-row GDN program request.", stage=module.stage)
    return True
