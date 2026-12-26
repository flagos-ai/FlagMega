# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Standalone eight-token verify kernels for NVIDIA SM120."""

from typing import TYPE_CHECKING

from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_hc8_m8 import (
    _hc8_down_quads as _hc8_down_quads,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_hc8_m8 import (
    _hc8_dp4a_chunk as _hc8_dp4a_chunk,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_hc8_m8 import (
    _hc8_quantize as _hc8_quantize,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_hc8_m8 import (
    _hc8_reduce_exact as _hc8_reduce_exact,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_hc8_m8 import (
    _hc8_sum_partials as _hc8_sum_partials,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_hc8_m8 import (
    _hc8_up_dot as _hc8_up_dot,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_hc8_m8 import (
    _hc8_up_vectors as _hc8_up_vectors,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_hc8_m8 import _split4 as _split4
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_hc8_m8 import _split8 as _split8
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_hc8_m8 import (
    hc8_down_inject_m8 as hc8_down_inject_m8,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_hc8_m8 import (
    hc8_inject_norm_q8_m8 as hc8_inject_norm_q8_m8,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_hc8_m8 import (
    hc8_up_collapse_m8 as hc8_up_collapse_m8,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_hc8_m8 import (
    hc8_up_tc_m8 as hc8_up_tc_m8,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_refine_m8 import (
    _HEAD_REFINE_CTAS as _HEAD_REFINE_CTAS,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_refine_m8 import (
    _HEAD_SCREEN_CTAS as _HEAD_SCREEN_CTAS,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_refine_m8 import (
    _HEAD_SCREEN_PREFETCH as _HEAD_SCREEN_PREFETCH,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_refine_m8 import (
    _HEAD_SCREEN_QUAD_TILE_N as _HEAD_SCREEN_QUAD_TILE_N,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_refine_m8 import (
    _HEAD_SCREEN_TILE_N as _HEAD_SCREEN_TILE_N,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_refine_m8 import (
    _HEAD_SCREEN_WARPS as _HEAD_SCREEN_WARPS,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_refine_m8 import (
    _HEAD_SEED_CTAS as _HEAD_SEED_CTAS,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_refine_m8 import (
    _HEAD_TIGHTEN_CTAS as _HEAD_TIGHTEN_CTAS,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_refine_m8 import (
    HeadM8Workspace as HeadM8Workspace,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_refine_m8 import (
    _exact_head_dot as _exact_head_dot,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_refine_m8 import (
    _materialize_head_logits as _materialize_head_logits,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_refine_m8 import (
    exact_refine_argmax_m8 as exact_refine_argmax_m8,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_refine_m8 import (
    head_m8_workspace as head_m8_workspace,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_refine_m8 import (
    launch_screened_head_m8 as launch_screened_head_m8,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_refine_m8 import (
    materialize_verify_logits as materialize_verify_logits,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_refine_m8 import (
    preseed_exact_m8 as preseed_exact_m8,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_refine_m8 import (
    reduce_head_result_m8 as reduce_head_result_m8,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_refine_m8 import (
    reduce_head_seed_m8 as reduce_head_seed_m8,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_screen_m8 import (
    _head_code_index as _head_code_index,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_screen_m8 import (
    _head_load6 as _head_load6,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_screen_m8 import (
    _head_screen_block as _head_screen_block,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_screen_m8 import (
    _head_stat_index as _head_stat_index,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_screen_m8 import (
    _head_word4 as _head_word4,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_screen_m8 import (
    _head_word6 as _head_word6,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_screen_m8 import (
    _prefetch_head_plane as _prefetch_head_plane,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_screen_m8 import (
    _screen4_half as _screen4_half,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_screen_m8 import (
    compact_screen4_m8 as compact_screen4_m8,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_screen_m8 import (
    head_plane_views as head_plane_views,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_screen_m8 import (
    prep_x_q8_m8 as prep_x_q8_m8,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_screen_m8 import (
    screen4_dp4a_m8 as screen4_dp4a_m8,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_screen_m8 import (
    tighten6_from4_dp4a_m8 as tighten6_from4_dp4a_m8,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_q6_m8 import (
    _q6_block_m8 as _q6_block_m8,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_q6_m8 import _q6_dot_m8 as _q6_dot_m8
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_q6_m8 import (
    _q6_half_words as _q6_half_words,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_q6_m8 import (
    _q6_load_pair as _q6_load_pair,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_q6_m8 import (
    _q6_project_quad as _q6_project_quad,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_q6_m8 import (
    _q6_second_word as _q6_second_word,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_q6_m8 import _shuffle as _shuffle
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_q6_m8 import (
    _store_column_slices as _store_column_slices,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_q6_m8 import (
    launch_q6_k_m8 as launch_q6_k_m8,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_q6_m8 import (
    q6_k_dp4a_m8 as q6_k_dp4a_m8,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_q8_m8 import _load4_f32 as _load4_f32
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_q8_m8 import _load4_i32 as _load4_i32
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_q8_m8 import (
    _load_quad_codes as _load_quad_codes,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_q8_m8 import (
    _load_quad_scales as _load_quad_scales,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_q8_m8 import (
    _scale_half as _scale_half,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_q8_m8 import (
    _store_q8_1_m8 as _store_q8_1_m8,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_q8_m8 import (
    _store_q8_1_rows_m8 as _store_q8_1_rows_m8,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_q8_m8 import (
    _word_codes as _word_codes,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_q8_m8 import (
    q6_k_q8_1_prepare_m8 as q6_k_q8_1_prepare_m8,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_q8_m8 import (
    require_spill_free as require_spill_free,
)

if TYPE_CHECKING:
    pass
