# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

# Preserve module attributes alongside the registered op classes.
from flagmega.ir.ops.nn.attention import attention_layout as attention_layout
from flagmega.ir.ops.nn.attention import rotary_distribution as rotary_distribution
from flagmega.ir.ops.nn.attention.paged_attention import PagedAttention
from flagmega.ir.ops.nn.attention.rope import Rope as Rope
from flagmega.ir.ops.nn.attention.rotary_cache_table import RotaryCacheTable as RotaryCacheTable
from flagmega.ir.ops.nn.attention.rotary_embedding import RotaryEmbedding
from flagmega.ir.ops.nn.attention.sdpa import ScaledDotProductAttention as ScaledDotProductAttention
from flagmega.ir.ops.nn.attention.sparse_index_select import SparseIndexSelect
from flagmega.ir.ops.nn.attention.update_paged_attention_kv_cache import (
    UpdatePagedAttentionKVCache,
)
from flagmega.ir.ops.nn.elementwise.elu import Elu
from flagmega.ir.ops.nn.elementwise.softmax import Softmax
from flagmega.ir.ops.nn.embedding.token_embedding import Embedding
from flagmega.ir.ops.nn.moe.grouped_matmul import GroupedMatmul
from flagmega.ir.ops.nn.moe.moe_combine import MoeCombine
from flagmega.ir.ops.nn.moe.moe_route import MoeRoute
from flagmega.ir.ops.nn.norm import norm_common as norm_common
from flagmega.ir.ops.nn.norm.l2_normalization import L2Normalization
from flagmega.ir.ops.nn.norm.layer_norm import LayerNorm
from flagmega.ir.ops.nn.norm.rms_norm import RMSNorm
from flagmega.ir.ops.nn.recurrent.dynamic_conv import DynamicConv
from flagmega.ir.ops.nn.recurrent.gated_delta_net import GatedDeltaNet
from flagmega.ir.ops.nn.recurrent.gdn_convolution import GatedDeltaNetConvolution
from flagmega.ir.ops.nn.recurrent.gdn_state_slice import GatedDeltaNetStateSlice
from flagmega.ir.ops.nn.sampling.greedy_sample import GreedySample
from flagmega.ir.ops.nn.tensor.conv2d import Conv2d as Conv2d
from flagmega.ir.schemas.states.dsa_indexer import DsaIndexerStateConfig

from .attention import (
    paged_attention as paged_attention,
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
    sdpa as sdpa,
)
from .attention import (
    update_paged_attention_kv_cache as update_paged_attention_kv_cache,
)
from .elementwise import (
    elu as elu,
)
from .elementwise import (
    softmax as softmax,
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
from .recurrent import (
    dynamic_conv as dynamic_conv,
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
    'SparseIndexSelect',
    'GroupedMatmul',
    'MoeCombine',
    'MoeRoute',
    'L2Normalization',
    'Elu',
    'Softmax',
    'Embedding',
    'DsaIndexerStateConfig',
    'DynamicConv',
    'GatedDeltaNet',
    'GatedDeltaNetConvolution',
    'GatedDeltaNetStateSlice',
    'GreedySample',
    'Conv2d',
    'PagedAttention',
    'RotaryEmbedding',
    'UpdatePagedAttentionKVCache',
    'LayerNorm',
    'RMSNorm',
]
