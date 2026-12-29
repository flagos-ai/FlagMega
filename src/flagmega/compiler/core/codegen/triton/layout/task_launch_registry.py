# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Layout/task launch registry."""

from __future__ import annotations

from flagmega.compiler.core.codegen.triton.families.platforms.ascend.c220.geometry import (
    ASCEND_BYTE_EMBEDDING_TILE as ASCEND_BYTE_EMBEDDING_TILE,
)
from flagmega.compiler.core.codegen.triton.families.platforms.ascend.c220.geometry import (
    ASCEND_GDN_CORE_ROWS_PER_LINE as ASCEND_GDN_CORE_ROWS_PER_LINE,
)
from flagmega.compiler.core.codegen.triton.families.platforms.ascend.c220.geometry import (
    ascend_gdn_v_split_geometry as ascend_gdn_v_split_geometry,
)
from flagmega.compiler.core.codegen.triton.families.platforms.ascend.c220.geometry import (
    ascend_inline_f16_projection_geometry as ascend_inline_f16_projection_geometry,
)
from flagmega.compiler.core.codegen.triton.families.platforms.ascend.c220.geometry import (
    ascend_small_block_tile_n as ascend_small_block_tile_n,
)
from flagmega.compiler.core.codegen.triton.families.platforms.ascend.c220.geometry import (
    ascend_split_k_vocab_geometry as ascend_split_k_vocab_geometry,
)
from flagmega.compiler.core.codegen.triton.families.platforms.ascend.c220.geometry import (
    ascend_wide_proj_geometry as ascend_wide_proj_geometry,
)
from flagmega.compiler.core.codegen.triton.layout.target_task_geometry import (
    _plan_ascend_gdn_convolution,
    _plan_ascend_recurrent_or_embedding,
    _plan_ascend_tensor,
)
from flagmega.compiler.core.codegen.triton.layout.task_geometry import (
    _plan_amd_split_wmma,
    _plan_dense_warp_gemv,
    _plan_fixed_tensor,
    _plan_gdn_prefill_tiles,
    _plan_greedy_sample,
    _plan_sm120_projection,
)

_TASK_LAUNCH_PLANNERS = {
    "sm120_projection": (
        lambda self, request: self.facts.get("sm120_projection") is True,
        _plan_sm120_projection,
    ),
    "fixed_tensor": (
        lambda self, request: (
            (
                self.family in {"elementwise", "slice", "broadcast_to", "concat", "permute"}
                and "fixed_tensor_tile" in request.params
            )
            or (
                self.family in {"rms_norm", "layer_norm", "l2_normalization", "reduce_sum"}
                and "fixed_row_tile" in request.params
            )
        ),
        _plan_fixed_tensor,
    ),
    "amd_split_wmma": (
        lambda self, request: (self.family, self.variant) in (("dense_matmul", "split_wmma"),),
        _plan_amd_split_wmma,
    ),
    "gdn_prefill_tiles": (
        lambda self, request: self.family == "gdn_convolution" and self.variant == "prefill_tiles",
        _plan_gdn_prefill_tiles,
    ),
    "gdn_sequence_head": (
        lambda self, request: self.family == "gdn_recurrent" and self.facts.get("sequence_head_cta") is True,
        lambda self, request: (
            (int(request.semantic_attrs["num_value_heads"]), request.params["num_warps"]),
            "recurrent",
        ),
    ),
    "dense_warp_gemv": (
        lambda self, request: self.variant == "warp_gemv" and self.family == "dense_matmul",
        _plan_dense_warp_gemv,
    ),
    "greedy_sample": (
        lambda self, request: (
            self.family == "greedy_sample"
            and self.variant == "distributed_argmax"
            and request.params.get("single_owner")
        ),
        _plan_greedy_sample,
    ),
    "ascend_tensor": (
        lambda self, request: (
            getattr(request.capability, "package_profile", None) == "ascend-c220"
            and self.family in ("elementwise", "concat", "broadcast_to", "slice")
            and ("task_mapping" not in request.resolved_parameters)
        ),
        _plan_ascend_tensor,
    ),
    "ascend_gdn_convolution": (
        lambda self, request: (
            self.family == "gdn_convolution"
            and self.variant == "contiguous"
            and (getattr(request.capability, "package_profile", None) == "ascend-c220")
        ),
        _plan_ascend_gdn_convolution,
    ),
    "ascend_recurrent_or_embedding": (
        lambda self, request: (
            self.family in "embedding" and getattr(request.capability, "package_profile", None) == "ascend-c220"
        ),
        _plan_ascend_recurrent_or_embedding,
    ),
}
