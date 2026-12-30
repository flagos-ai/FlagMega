# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compiler entry points for IQ4_XS projections."""

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.dispatch import (
    _iq4_dp4a_rows as _iq4_dp4a_rows,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.dispatch import (
    _iq4_v3_rows as _iq4_v3_rows,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.dispatch import (
    iq4_xs_dp4a_rows as iq4_xs_dp4a_rows,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.fp32 import (
    _flagmega_iq4_k256_collapse_fp32 as _flagmega_iq4_k256_collapse_fp32,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.fp32 import (
    _hc_down_gate_store as _hc_down_gate_store,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.fp32 import (
    _iq4_direct_fp32_rows as _iq4_direct_fp32_rows,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.fp32 import (
    _iq4_fp32_contiguous_dot as _iq4_fp32_contiguous_dot,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.fp32 import (
    _iq4_fp32_dequantize as _iq4_fp32_dequantize,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.fp32 import (
    _iq4_fp32_exchange_columns as _iq4_fp32_exchange_columns,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.fp32 import (
    _iq4_fp32_fma4 as _iq4_fp32_fma4,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.fp32 import (
    _iq4_fp32_fold as _iq4_fp32_fold,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.fp32 import (
    _iq4_fp32_group as _iq4_fp32_group,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.fp32 import (
    _iq4_fp32_group_contig as _iq4_fp32_group_contig,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.fp32 import (
    _iq4_fp32_load4 as _iq4_fp32_load4,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.fp32 import (
    _iq4_fp32_lookup as _iq4_fp32_lookup,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.fp32 import (
    _iq4_fp32_max4 as _iq4_fp32_max4,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.fp32 import (
    _iq4_fp32_params as _iq4_fp32_params,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.fp32 import (
    _iq4_fp32_quantize4_contig as _iq4_fp32_quantize4_contig,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.fp32 import (
    _iq4_fp32_simt_columns as _iq4_fp32_simt_columns,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.fp32 import (
    _iq4_fp32_weight_scale as _iq4_fp32_weight_scale,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.fp32 import (
    _iq4_fused_down_fp32_rows as _iq4_fused_down_fp32_rows,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.fp32 import (
    _iq4_k256_fp32_rows as _iq4_k256_fp32_rows,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.fp32 import (
    _iq4_pipelined_fp32_rows as _iq4_pipelined_fp32_rows,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.fp32 import (
    _iq4_shared_fp32_rows as _iq4_shared_fp32_rows,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.fp32 import (
    _iq4_stage_fp32 as _iq4_stage_fp32,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import (
    _iq4_accumulate as _iq4_accumulate,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import (
    _iq4_broadcast as _iq4_broadcast,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import (
    _iq4_dot_half as _iq4_dot_half,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import (
    _iq4_load_pair as _iq4_load_pair,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import (
    _iq4_packets as _iq4_packets,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import (
    _iq4_quantize as _iq4_quantize,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import (
    _iq4_quantize_word as _iq4_quantize_word,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import (
    _iq4_step as _iq4_step,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import (
    _iq4_xor as _iq4_xor,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_activation_half as _iq4_activation_half,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_coalesced_rows as _iq4_coalesced_rows,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_dot_group as _iq4_dot_group,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_fetch_pair as _iq4_fetch_pair,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_fetch_row as _iq4_fetch_row,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_fold_k128 as _iq4_fold_k128,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_global_cs64 as _iq4_global_cs64,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_k256_rows as _iq4_k256_rows,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_pipelined_rows as _iq4_pipelined_rows,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_shared64 as _iq4_shared64,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_stage_row as _iq4_stage_row,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_warp_barrier as _iq4_warp_barrier,
)
