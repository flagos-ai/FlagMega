# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Two ordinary launches for complete logits for up to six tokens."""

from flagmega.ir import DistributedType, DType
from flagmega.ir.types.distributed_inference import all_broadcast, tensor_of

VARIANT = "sm120_two_pass"


def applicable(node, context):
    placements = getattr(getattr(context.target, "options", None), "placements", ())
    single_owner = bool(placements) and all(p.physical_level_size("b") == 1 for p in placements)
    if not (getattr(context.target, "ordinary_decode", False) or single_owner):
        return False
    logits = context.module.node_map[node.inputs[0]].type
    tensor = tensor_of(logits)
    batch = tensor.shape[0].fixed_value
    vocab = tensor.shape[1].fixed_value
    return (isinstance(logits, DistributedType) and all_broadcast(logits)
            and tensor.dtype == DType.FLOAT32 and batch is not None and 1 <= batch <= 6
            and vocab is not None and (vocab >= 4096 or getattr(context.target, "ordinary_decode", False)))
