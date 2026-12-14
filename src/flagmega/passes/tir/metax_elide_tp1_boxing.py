# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reuse canonical single-chip decoder layer inputs across block layouts."""
from dataclasses import replace

from flagmega.ir import DistributedType, verify_module
from flagmega.ir.distributed_type import sharded_view_error
from flagmega.ir.distributed_inference import all_broadcast


def elide_layer_input_boxes(module):
    """Replace gathers of complete canonical parameters with coordinate views."""
    reusable = {'decode_gdn', 'decode_qsa'}
    if module.metadata.get('speculative_decode_phase') in ('target', 'round'):
        reusable.update(('verify_gdn_batch', 'verify_qsa_batch', 'verify_ffn_batch',
                         'verify_gdn_batch_with_residual', 'verify_qsa_batch_with_residual',
                         'verify_gdn_batch_with_moe', 'verify_qsa_batch_with_moe'))
    parameters = {parameter for function in module.functions if function.name in reusable
                  for parameter in function.parameters}
    changed = []
    nodes = []
    for node in module.nodes:
        if (node.op != 'distributed.boxing' or len(node.inputs) != 1 or node.inputs[0] not in parameters
                or not node.effect.is_pure or node.metadata.get('boundary_layout') != 'raw_parameter_restore'):
            nodes.append(node)
            continue
        source = module.node_map[node.inputs[0]].type
        target = node.type
        if (not isinstance(source, DistributedType) or not isinstance(target, DistributedType)
                or source.placement != target.placement or set(source.placement.hierarchy_levels) != {'b'}
                or source.partial is not None or source.exclusive is not None or target.exclusive is not None
                or not all_broadcast(target) or sharded_view_error(source, target) is not None):
            nodes.append(node)
            continue
        nodes.append(replace(node, op='distributed.sharded_view', attrs={'new_type': target}))
        changed.append(node.id)
    if not changed:
        return module
    return verify_module(replace(module, nodes=tuple(nodes), metadata={**module.metadata,
                                  'metax_elided_tp1_boxing': tuple(changed)}))
