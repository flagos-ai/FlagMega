// FlagMega high_level stage=plan-layout semantic_hash=b3f6bb680c8dbbaa02bedddad46c3d1fbdd40d88d7d165f5e63851907a76f38b
%decode_attention_0 = fn(%decode_attention_0_hidden: bf16[6,5120], %decode_attention_0_state: &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, %decode_attention_0_layer_id: i32[], %decode_attention_0_advance_sequence: bool[], %decode_attention_0_rotary_cos: f32[6,1,64], %decode_attention_0_rotary_sin: f32[6,1,64], %decode_attention_0_key_bias: f32[], %decode_attention_0_input_layernorm_weight: f32[5120], %decode_attention_0_self_attn_k_proj_weight: U8[1024,2720], %decode_attention_0_self_attn_v_proj_weight: U8[1024,2720], %decode_attention_0_self_attn_k_norm_weight: f32[256]): // (bf16[6,5120], &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, i32[], bool[], f32[6,1,64], f32[6,1,64], f32[], f32[5120], U8[1024,2720], U8[1024,2720], f32[256]) -> (bf16[6,4,256], &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]})
{
  weights {
    // display grouping only; not an execution schedule
    %w0 = Tensors.BroadcastTo(Shape: [1], %decode_attention_0_key_bias): // f32[1] name='n12'
    %w1 = Math.Add(%decode_attention_0_input_layernorm_weight, const(f32[5120] : splat(1.0))): // f32[5120] name='n16'
    %w2 = Math.Add(%decode_attention_0_self_attn_k_norm_weight, const(f32[256] : splat(1.0))): // f32[256] name='n27'
    %w3 = Tensors.BroadcastTo(Shape: [6, 4, 256], %w0): // f32[6,4,256] name='n30'
  }
  // compute
  %0  = Tensors.Cast(Dtype: 'float32', %decode_attention_0_hidden): // f32[6,5120] name='n13'
  %1  = NN.RMSNorm(Epsilon: 9.999999974752427e-07, WeightBias: 0.0, %0, %w1): // f32[6,5120] name='n17'
  %2  = Tensors.Cast(Dtype: 'bfloat16', %1): // bf16[6,5120] name='decode_attention_0_input_norm'
  %3  = tensors.quantize(Encoding: {bits_per_elem: 4, block_bytes: 136, block_elements: 256, group_shape: [1, 256], has_zero_point: False, name: 'iq4_xs', rounding_contract: 'exact', scale_dtype: 'f16', scheme: 'group_lookup', symmetric: False}, LogicalDtype: 'bfloat16', LogicalWidth: 5120, NativeEncoding: 'IQ4_XS', %decode_attention_0_self_attn_k_proj_weight): // bf16[1024,5120]<iq4_xs, row_major> name='n19'
  %4  = Math.MatMul(TransposeA: False, TransposeB: True, %2, %3): // bf16[6,1024] name='decode_attention_0_k'
  %5  = Tensors.Reshape(Shape: [6, 4, 256], %4): // bf16[6,4,256] name='n20'
  %6  = tensors.quantize(Encoding: {bits_per_elem: 4, block_bytes: 136, block_elements: 256, group_shape: [1, 256], has_zero_point: False, name: 'iq4_xs', rounding_contract: 'exact', scale_dtype: 'f16', scheme: 'group_lookup', symmetric: False}, LogicalDtype: 'bfloat16', LogicalWidth: 5120, NativeEncoding: 'IQ4_XS', %decode_attention_0_self_attn_v_proj_weight): // bf16[1024,5120]<iq4_xs, row_major> name='n22'
  %7  = Math.MatMul(TransposeA: False, TransposeB: True, %2, %6): // bf16[6,1024] name='decode_attention_0_v'
  %8  = Tensors.Reshape(Shape: [6, 4, 256], %7): // bf16[6,4,256] name='n23'
  %9  = Tensors.Cast(Dtype: 'float32', %5): // f32[6,4,256] name='n24'
  %10 = NN.RMSNorm(Epsilon: 9.999999974752427e-07, WeightBias: 0.0, %9, %w2): // f32[6,4,256] name='n28'
  %11 = Math.Add(%10, %w3): // f32[6,4,256] name='n31'
  %12 = Tensors.Cast(Dtype: 'bfloat16', %11): // bf16[6,4,256] name='decode_attention_0_k_norm'
  %13 = Tensors.Slice(Axes: [1, 2], Ends: [1, 32], Starts: [0, 0], Steps: [1, 1], %decode_attention_0_rotary_cos): // f32[6,1,32] name='decode_attention_0_rotary_cos_cos_half'
  %14 = Tensors.Reshape(Shape: [6, 32], %13): // f32[6,32] name='decode_attention_0_rotary_cos_cos_flat'
  %15 = Tensors.Slice(Axes: [1, 2], Ends: [1, 32], Starts: [0, 0], Steps: [1, 1], %decode_attention_0_rotary_sin): // f32[6,1,32] name='decode_attention_0_rotary_sin_sin_half'
  %16 = Tensors.Reshape(Shape: [6, 32], %15): // f32[6,32] name='decode_attention_0_rotary_sin_sin_flat'
  %17 = Tensors.Concat(Axis: -1, %14, %16): // f32[6,64] name='decode_attention_0_rotary_cos_rope_cat'
  %18 = Tensors.Reshape(Shape: [6, 2, 32], %17): // f32[6,2,32] name='decode_attention_0_rotary_cos_rope_table'
  %19 = NN.Rope(Interleaved: False, RoundProducts: False, %12, %18): // bf16[6,4,256] name='decode_attention_0_k_rope'
  %20 = tensors.repack(Dtype: {elem_type: 'bfloat16', kind: 'vector', lanes: [8]}, %19): // bf16<8>[6,4,32] name='n48'
  %21 = tensors.repack(Dtype: {elem_type: 'bfloat16', kind: 'vector', lanes: [8]}, %8): // bf16<8>[6,4,32] name='n49'
  %22 = NN.UpdatePagedAttentionKVCache(CacheKind: 'key', Layout: ['seq', 'head', 'dim'], %20, %decode_attention_0_state, %decode_attention_0_layer_id, const(bool[] : False)): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} !read_write<paged_attention_kv_cache> name='n51'
  %23 = NN.UpdatePagedAttentionKVCache(CacheKind: 'value', Layout: ['seq', 'head', 'dim'], %21, %22, %decode_attention_0_layer_id, %decode_attention_0_advance_sequence): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} !read_write<paged_attention_kv_cache> name='n52'
  return (%19, %23)
}
%main = fn(%input_ids: i32[6], %hidden_input: bf16[6,5120], %paged_state: &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}): // (i32[6], bf16[6,5120], &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) -> (bf16[6,4,256], &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]})
{
  weights {
    // display grouping only; not an execution schedule
    %w0 = Math.Add(WeightRef(f32[5120], 'model.language_model.layers.64.nextn.enorm.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf'), const(f32[5120] : splat(1.0))): // f32[5120] name='n3'
    %w1 = Math.Add(WeightRef(f32[5120], 'model.language_model.layers.64.nextn.hnorm.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf'), const(f32[5120] : splat(1.0))): // f32[5120] name='n8'
  }
  // compute
  %0  = NN.Embedding(PaddingIdx: 248055, WeightEncoding: 'IQ4_XS', %input_ids, WeightRef(U8[248320,2720], 'model.language_model.embed_tokens.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf')): // bf16[6,5120] name='token_embedding'
  %1  = Tensors.Cast(Dtype: 'float32', %0): // f32[6,5120] name='n0'
  %2  = NN.RMSNorm(Epsilon: 9.999999974752427e-07, WeightBias: 0.0, %1, %w0): // f32[6,5120] name='n4'
  %3  = Tensors.Cast(Dtype: 'bfloat16', %2): // bf16[6,5120] name='mtp_enorm'
  %4  = Tensors.Cast(Dtype: 'float32', %hidden_input): // f32[6,5120] name='n5'
  %5  = NN.RMSNorm(Epsilon: 9.999999974752427e-07, WeightBias: 0.0, %4, %w1): // f32[6,5120] name='n9'
  %6  = Tensors.Cast(Dtype: 'bfloat16', %5): // bf16[6,5120] name='mtp_hnorm'
  %7  = Tensors.Concat(Axis: -1, %3, %6): // bf16[6,10240] name='mtp_concat'
  %8  = tensors.quantize(Encoding: {bits_per_elem: 4, block_bytes: 136, block_elements: 256, group_shape: [1, 256], has_zero_point: False, name: 'iq4_xs', rounding_contract: 'exact', scale_dtype: 'f16', scheme: 'group_lookup', symmetric: False}, LogicalDtype: 'bfloat16', LogicalWidth: 10240, NativeEncoding: 'IQ4_XS', WeightRef(U8[5120,5440], 'model.language_model.layers.64.nextn.eh_proj.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf')): // bf16[5120,10240]<iq4_xs, row_major> name='n11'
  %9  = Math.MatMul(TransposeA: False, TransposeB: True, %7, %8): // bf16[6,5120] name='mtp_eh_proj'
  %10 = NN.RotaryEmbedding(AttentionScaling: 1.0, HeadDim: 64, Theta: 10000000.0, %9, %paged_state): // (f32[6,1,64], f32[6,1,64]) !read<paged_attention_kv_cache> name='position_embeddings'
  %11 = GetItem(%10, 0): // f32[6,1,64] name='main_rotary_0'
  %12 = GetItem(%10, 1): // f32[6,1,64] name='main_rotary_1'
  %13 = Call(Callee: 'decode_attention_0', %9, %paged_state, const(i32[] : 0), const(bool[] : True), %11, %12, const(f32[] : 0.0), WeightRef(f32[5120], 'model.language_model.layers.64.input_layernorm.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf'), WeightRef(U8[1024,2720], 'model.language_model.layers.64.self_attn.k_proj.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf'), WeightRef(U8[1024,2720], 'model.language_model.layers.64.self_attn.v_proj.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf'), WeightRef(f32[256], 'model.language_model.layers.64.self_attn.k_norm.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf')): // (bf16[6,4,256], &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_64_call'
  %14 = GetItem(%13, 0): // bf16[6,4,256] name='layer_64_0'
  %15 = GetItem(%13, 1): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_64_1'
  return (%14, %15)
}

// selections
select vectorization.n3 = vectorization.scalar // kind=vectorization, origin=default-policy
select vectorization.n8 = vectorization.scalar // kind=vectorization, origin=default-policy
select vectorization.n16 = vectorization.scalar // kind=vectorization, origin=default-policy
select vectorization.n27 = vectorization.scalar // kind=vectorization, origin=default-policy
select vectorization.n31 = vectorization.scalar // kind=vectorization, origin=default-policy
