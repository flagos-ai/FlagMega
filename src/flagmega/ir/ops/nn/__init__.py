# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

# Preserve module attributes alongside the registered op classes.
from flagmega.ir.ops.nn.attention import attention_layout as attention_layout
from flagmega.ir.ops.nn.attention import mla_head_distribution as mla_head_distribution
from flagmega.ir.ops.nn.attention import rotary_distribution as rotary_distribution
from flagmega.ir.ops.nn.attention.dsa_indexer import DsaIndexer
from flagmega.ir.ops.nn.attention.dsa_paged_attention import DsaPagedAttention
from flagmega.ir.ops.nn.attention.dsa_paged_attention_gated import DsaPagedAttentionGated as DsaPagedAttentionGated
from flagmega.ir.ops.nn.attention.gqa_decode_attn import GqaDecodeAttention as GqaDecodeAttention
from flagmega.ir.ops.nn.attention.mla_projection import MlaProjection
from flagmega.ir.ops.nn.attention.paged_attention import PagedAttention
from flagmega.ir.ops.nn.attention.qkv_rope_with_cache import QKVRoPEWithCache
from flagmega.ir.ops.nn.attention.qsa_indexer import QsaIndexer as QsaIndexer
from flagmega.ir.ops.nn.attention.rms_norm_rope import RMSNormRoPE as RMSNormRoPE
from flagmega.ir.ops.nn.attention.rope import RoPE
from flagmega.ir.ops.nn.attention.rotary_cache_table import RotaryCacheTable as RotaryCacheTable
from flagmega.ir.ops.nn.attention.rotary_embedding import RotaryEmbedding
from flagmega.ir.ops.nn.attention.sparse_index_select import SparseIndexSelect
from flagmega.ir.ops.nn.attention.update_paged_attention_kv_cache import (
    UpdatePagedAttentionKVCache,
)
from flagmega.ir.ops.nn.attention.update_paged_attention_kv_cache_pair import UpdatePagedAttentionKVCachePair
from flagmega.ir.ops.nn.elementwise.elu import Elu
from flagmega.ir.ops.nn.elementwise.softmax import Softmax
from flagmega.ir.ops.nn.embedding.token_embedding import Embedding
from flagmega.ir.ops.nn.matmul.dense_matmul_glu import DenseMatMulGlu
from flagmega.ir.ops.nn.matmul.interleaved_projection import InterleavedProjection
from flagmega.ir.ops.nn.matmul.packed_dense_matmul_glu import PackedDenseMatMulGlu
from flagmega.ir.ops.nn.matmul.partitioned_linear import PartitionedLinear
from flagmega.ir.ops.nn.matmul.qkv_parallel_linear import QKVParallelLinear
from flagmega.ir.ops.nn.moe import fp32_router_logits as fp32_router_logits
from flagmega.ir.ops.nn.moe import routed_experts as routed_experts
from flagmega.ir.ops.nn.moe import sparse_experts_common as sparse_experts_common
from flagmega.ir.ops.nn.moe.group_routes import GroupRoutes as GroupRoutes
from flagmega.ir.ops.nn.moe.grouped_matmul import GroupedMatmul
from flagmega.ir.ops.nn.moe.moe_combine import MoeCombine
from flagmega.ir.ops.nn.moe.moe_route import MoeRoute
from flagmega.ir.ops.nn.moe.native_routed_experts import RoutedExperts
from flagmega.ir.ops.nn.moe.partitioned_sparse_experts_down import PartitionedSparseExpertsDown
from flagmega.ir.ops.nn.moe.quantized_moe_decode import (
    QuantizedMoeDecode,
    QuantizedMoePackedSharedDecode,
    QuantizedMoeSharedDecode,
)
from flagmega.ir.ops.nn.moe.routed_bank_down import RoutedBankDown as RoutedBankDown
from flagmega.ir.ops.nn.moe.routed_bank_gate_up import RoutedBankGateUp as RoutedBankGateUp
from flagmega.ir.ops.nn.moe.router_staged_topk import RouterStagedTopK as RouterStagedTopK
from flagmega.ir.ops.nn.moe.sparse_experts import SparseExperts
from flagmega.ir.ops.nn.moe.sparse_experts_combine import SparseExpertsCombine, SparseExpertsWeightedSum
from flagmega.ir.ops.nn.moe.sparse_experts_dispatch import SparseExpertsDispatch
from flagmega.ir.ops.nn.moe.sparse_experts_down import SparseExpertsDown
from flagmega.ir.ops.nn.moe.sparse_experts_gate_up import SparseExpertsGateUp
from flagmega.ir.ops.nn.moe.staged_routing import StagedRouting
from flagmega.ir.ops.nn.norm import norm_common as norm_common
from flagmega.ir.ops.nn.norm.l2_normalization import L2Normalization
from flagmega.ir.ops.nn.norm.layer_norm import LayerNorm
from flagmega.ir.ops.nn.norm.rms_norm import RMSNorm
from flagmega.ir.ops.nn.quantized.gated_block_scaled_matmul import GatedBlockScaledMatMul
from flagmega.ir.ops.nn.quantized.matmul_glu import MatMulGlu
from flagmega.ir.ops.nn.quantized.packed_matmul_glu import PackedMatMulGlu
from flagmega.ir.ops.nn.quantized.partitioned_block_scaled_linear import PartitionedBlockScaledLinear
from flagmega.ir.ops.nn.quantized.swiglu_block_scaled_matmul import SwigluBlockScaledMatMul
from flagmega.ir.ops.nn.recurrent.gated_delta_net import GatedDeltaNet
from flagmega.ir.ops.nn.recurrent.gdn_convolution import GatedDeltaNetConvolution
from flagmega.ir.ops.nn.recurrent.gdn_state_slice import GatedDeltaNetStateSlice
from flagmega.ir.ops.nn.sampling.greedy_sample import GreedySample
from flagmega.ir.schemas.states.dsa_indexer import DsaIndexerStateConfig

from .attention import (
    dsa_indexer as dsa_indexer,
)
from .attention import (
    dsa_paged_attention as dsa_paged_attention,
)
from .attention import (
    dsa_paged_attention_gated as dsa_paged_attention_gated,
)
from .attention import (
    gqa_decode_attn as gqa_decode_attn,
)
from .attention import (
    mla_projection as mla_projection,
)
from .attention import (
    paged_attention as paged_attention,
)
from .attention import (
    qkv_rope_with_cache as qkv_rope_with_cache,
)
from .attention import (
    qsa_indexer as qsa_indexer,
)
from .attention import (
    rms_norm_rope as rms_norm_rope,
)
from .attention import (
    rope as rope,
)
from .attention import (
    rotary_cache_table as rotary_cache_table,
)
from .attention import (
    rotary_embedding as rotary_embedding,
)
from .attention import (
    update_paged_attention_kv_cache as update_paged_attention_kv_cache,
)
from .attention import (
    update_paged_attention_kv_cache_pair as update_paged_attention_kv_cache_pair,
)
from .elementwise import (
    elu as elu,
)
from .elementwise import (
    softmax as softmax,
)
from .matmul import (
    dense_matmul_glu as dense_matmul_glu,
)
from .matmul import (
    interleaved_projection as interleaved_projection,
)
from .matmul import (
    packed_dense_matmul_glu as packed_dense_matmul_glu,
)
from .matmul import (
    partitioned_linear as partitioned_linear,
)
from .matmul import (
    qkv_parallel_linear as qkv_parallel_linear,
)
from .moe import (
    group_routes as group_routes,
)
from .moe import (
    partitioned_sparse_experts_down as partitioned_sparse_experts_down,
)
from .moe import (
    quantized_moe_decode as quantized_moe_decode,
)
from .moe import (
    routed_bank_down as routed_bank_down,
)
from .moe import (
    routed_bank_gate_up as routed_bank_gate_up,
)
from .moe import (
    sparse_experts as sparse_experts,
)
from .moe import (
    sparse_experts_combine as sparse_experts_combine,
)
from .moe import (
    sparse_experts_dispatch as sparse_experts_dispatch,
)
from .moe import (
    sparse_experts_down as sparse_experts_down,
)
from .moe import (
    sparse_experts_gate_up as sparse_experts_gate_up,
)
from .moe import (
    staged_routing as staged_routing,
)
from .norm import (
    l2_normalization as l2_normalization,
)
from .norm import (
    layer_norm as layer_norm,
)
from .norm import (
    rms_norm as rms_norm,
)
from .quantized import (
    gated_block_scaled_matmul as gated_block_scaled_matmul,
)
from .quantized import (
    matmul_glu as matmul_glu,
)
from .quantized import (
    packed_matmul_glu as packed_matmul_glu,
)
from .quantized import (
    partitioned_block_scaled_linear as partitioned_block_scaled_linear,
)
from .quantized import (
    swiglu_block_scaled_matmul as swiglu_block_scaled_matmul,
)
from .recurrent import (
    gated_delta_net as gated_delta_net,
)
from .recurrent import (
    gdn_convolution as gdn_convolution,
)
from .recurrent import (
    gdn_state_slice as gdn_state_slice,
)
from .sampling import (
    greedy_sample as greedy_sample,
)

__all__ = [
    "SparseIndexSelect", "GroupedMatmul", "MoeCombine", "MoeRoute",
    "L2Normalization",
    "Elu", "Softmax", "StagedRouting",
    "GatedBlockScaledMatMul", "SwigluBlockScaledMatMul",
    "MlaProjection", "PartitionedLinear", "PartitionedBlockScaledLinear",
    "Embedding", "InterleavedProjection",
    "DenseMatMulGlu",
    "DsaIndexer",
    "DsaIndexerStateConfig",
    "DsaPagedAttention",
    "GatedDeltaNet",
    "GatedDeltaNetConvolution",
    "GatedDeltaNetStateSlice",
    "GreedySample",
    "RoutedExperts",
    "SparseExperts",
    "SparseExpertsGateUp",
    "SparseExpertsDown",
    "PartitionedSparseExpertsDown",
    "SparseExpertsDispatch",
    "SparseExpertsCombine",
    "SparseExpertsWeightedSum",
    "MatMulGlu",
    "PackedMatMulGlu",
    "PackedDenseMatMulGlu",
    "QuantizedMoeDecode",
    "QuantizedMoePackedSharedDecode",
    "QuantizedMoeSharedDecode",
    "PagedAttention",
    "RoPE",
    "RotaryEmbedding",
    "UpdatePagedAttentionKVCache",
    "UpdatePagedAttentionKVCachePair",
    "LayerNorm",
    "QKVParallelLinear",
    "QKVRoPEWithCache",
    "RMSNorm",
]
