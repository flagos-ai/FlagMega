# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Wire values for G32 compiler selection and native decode adapters.

Call identities describe the pinned structured-program ABI. They validate
the selected entry's ordered calls, never select an optimization by substring.
"""

ARTIFACT_SHA256 = "75d0d3f85bc0fee5548a55670d6c903857d77a801d1f4f34f7cb4901c73e602b"
MODEL_TYPE = "qwen4_moe"
REFERENCE = "qwen4-gguf-w4a16-g32"
BF16_ROUTED = REFERENCE + "+bf16-routed-moe"

LINEAR_ATTENTION_OUTPUT_VECTORIZED_COMPUTE = "decode_linear_gguf_0_attention_output.vectorized.compute"
LINEAR_ATTN_HC_DOWN_VECTORIZED_COMPUTE = "decode_linear_gguf_0_attn_hc_down.vectorized.compute"
LINEAR_ATTN_HC_MIXED_PROPAGATED_CAST = "decode_linear_gguf_0_attn_hc_mixed.propagated.cast"
LINEAR_ATTN_HC_NORM_PROPAGATED_CAST = "decode_linear_gguf_0_attn_hc_norm.propagated.cast"
LINEAR_ATTN_HC_UP_VECTORIZED_COMPUTE = "decode_linear_gguf_0_attn_hc_up.vectorized.compute"
LINEAR_MLP_HC_DOWN_VECTORIZED_COMPUTE = "decode_linear_gguf_0_mlp_hc_down.vectorized.compute"
LINEAR_MLP_HC_MIXED = "decode_linear_gguf_0_mlp_hc_mixed"
LINEAR_MLP_HC_NORM_PROPAGATED_CAST = "decode_linear_gguf_0_mlp_hc_norm.propagated.cast"
LINEAR_MLP_HC_UP_VECTORIZED_COMPUTE = "decode_linear_gguf_0_mlp_hc_up.vectorized.compute"
LINEAR_QKVZ_VECTORIZED_COMPUTE = "decode_linear_gguf_0_qkvz.vectorized.compute"
LINEAR_RECURRENT = "decode_linear_gguf_0_recurrent"
QSA_ATTENTION = "decode_qsa_gguf_3_attention"
QSA_ATTENTION_OUTPUT_VECTORIZED_COMPUTE = "decode_qsa_gguf_3_attention_output.vectorized.compute"
QSA_ATTN_HC_DOWN_VECTORIZED_COMPUTE = "decode_qsa_gguf_3_attn_hc_down.vectorized.compute"
QSA_ATTN_HC_MIXED_PROPAGATED_CAST = "decode_qsa_gguf_3_attn_hc_mixed.propagated.cast"
QSA_ATTN_HC_NORM_PROPAGATED_CAST = "decode_qsa_gguf_3_attn_hc_norm.propagated.cast"
QSA_ATTN_HC_UP_VECTORIZED_COMPUTE = "decode_qsa_gguf_3_attn_hc_up.vectorized.compute"
QSA_INDEX_QUERY_VECTORIZED_COMPUTE = "decode_qsa_gguf_3_index_query.vectorized.compute"
QSA_KEY_VECTORIZED_COMPUTE = "decode_qsa_gguf_3_key.vectorized.compute"
QSA_MLP_HC_DOWN_VECTORIZED_COMPUTE = "decode_qsa_gguf_3_mlp_hc_down.vectorized.compute"
QSA_MLP_HC_MIXED = "decode_qsa_gguf_3_mlp_hc_mixed"
QSA_MLP_HC_NORM_PROPAGATED_CAST = "decode_qsa_gguf_3_mlp_hc_norm.propagated.cast"
QSA_MLP_HC_UP_VECTORIZED_COMPUTE = "decode_qsa_gguf_3_mlp_hc_up.vectorized.compute"
QSA_QG_VECTORIZED_COMPUTE = "decode_qsa_gguf_3_qg.vectorized.compute"
QSA_QSA_INDICES = "decode_qsa_gguf_3_qsa_indices"
QSA_RAW_KEY_VECTORIZED_COMPUTE = "decode_qsa_gguf_3_raw_key.vectorized.compute"
QSA_VALUE_VECTORIZED_COMPUTE = "decode_qsa_gguf_3_value.vectorized.compute"
