// FlagMega high_level stage=plan-layout semantic_hash=666298d1e800b72b9a00c9af8711eb9a11abe48b751ed0789a11c2c51bb33f25
%decode_attention_0 = fn(%decode_attention_0_hidden: bf16[1,5120], %decode_attention_0_state: &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, %decode_attention_0_layer_id: i32[], %decode_attention_0_advance_sequence: bool[], %decode_attention_0_rotary_cos: f32[1,1,64], %decode_attention_0_rotary_sin: f32[1,1,64], %decode_attention_0_input_layernorm_weight: f32[5120], %decode_attention_0_post_attention_layernorm_weight: f32[5120], %decode_attention_0_mlp_gate_proj_weight: U8[17408,2720], %decode_attention_0_mlp_up_proj_weight: U8[17408,2720], %decode_attention_0_mlp_down_proj_weight: U8[5120,9248], %decode_attention_0_self_attn_q_proj_weight: U8[12288,2720], %decode_attention_0_self_attn_k_proj_weight: U8[1024,2720], %decode_attention_0_self_attn_v_proj_weight: U8[1024,2720], %decode_attention_0_self_attn_q_norm_weight: f32[256], %decode_attention_0_self_attn_k_norm_weight: f32[256], %decode_attention_0_self_attn_o_proj_weight: U8[5120,3264]): // (bf16[1,5120], &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, i32[], bool[], f32[1,1,64], f32[1,1,64], f32[5120], f32[5120], U8[17408,2720], U8[17408,2720], U8[5120,9248], U8[12288,2720], U8[1024,2720], U8[1024,2720], f32[256], f32[256], U8[5120,3264]) -> (bf16[1,5120], &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]})
{
  weights {
    // display grouping only; not an execution schedule
    %w0 = Math.Add(%decode_attention_0_input_layernorm_weight, const(f32[5120] : splat(1.0))): // f32[5120] name='n15'
    %w1 = Math.Add(%decode_attention_0_self_attn_q_norm_weight, const(f32[256] : splat(1.0))): // f32[256] name='n33'
    %w2 = Math.Add(%decode_attention_0_self_attn_k_norm_weight, const(f32[256] : splat(1.0))): // f32[256] name='n38'
    %w3 = Math.Add(%decode_attention_0_post_attention_layernorm_weight, const(f32[5120] : splat(1.0))): // f32[5120] name='n88'
  }
  // compute
  %0  = Tensors.Cast(Dtype: 'float32', %decode_attention_0_hidden): // f32[1,5120] name='n12'
  %1  = NN.RMSNorm(Epsilon: 9.999999974752427e-07, WeightBias: 0.0, %0, %w0): // f32[1,5120] name='n16'
  %2  = Tensors.Cast(Dtype: 'bfloat16', %1): // bf16[1,5120] name='decode_attention_0_input_norm'
  %3  = tensors.quantize(Encoding: {bits_per_elem: 4, block_bytes: 136, block_elements: 256, group_shape: [1, 256], has_zero_point: False, name: 'iq4_xs', rounding_contract: 'exact', scale_dtype: 'f16', scheme: 'group_lookup', symmetric: False}, LogicalDtype: 'bfloat16', LogicalWidth: 5120, NativeEncoding: 'IQ4_XS', %decode_attention_0_self_attn_q_proj_weight): // bf16[12288,5120]<iq4_xs, row_major> name='n18'
  %4  = Math.MatMul(TransposeA: False, TransposeB: True, %2, %3): // bf16[1,12288] name='decode_attention_0_q'
  %5  = Tensors.Reshape(Shape: [1, 24, 2, 256], %4): // bf16[1,24,2,256] name='n19'
  %6  = Tensors.Slice(Axes: [2], Ends: [1], Starts: [0], Steps: [1], %5): // bf16[1,24,1,256] name='n20'
  %7  = Tensors.Reshape(Shape: [1, 24, 256], %6): // bf16[1,24,256] name='n21'
  %8  = Tensors.Slice(Axes: [2], Ends: [2], Starts: [1], Steps: [1], %5): // bf16[1,24,1,256] name='n22'
  %9  = Tensors.Reshape(Shape: [1, 24, 256], %8): // bf16[1,24,256] name='n23'
  %10 = tensors.quantize(Encoding: {bits_per_elem: 4, block_bytes: 136, block_elements: 256, group_shape: [1, 256], has_zero_point: False, name: 'iq4_xs', rounding_contract: 'exact', scale_dtype: 'f16', scheme: 'group_lookup', symmetric: False}, LogicalDtype: 'bfloat16', LogicalWidth: 5120, NativeEncoding: 'IQ4_XS', %decode_attention_0_self_attn_k_proj_weight): // bf16[1024,5120]<iq4_xs, row_major> name='n25'
  %11 = Math.MatMul(TransposeA: False, TransposeB: True, %2, %10): // bf16[1,1024] name='decode_attention_0_k'
  %12 = Tensors.Reshape(Shape: [1, 4, 256], %11): // bf16[1,4,256] name='n26'
  %13 = tensors.quantize(Encoding: {bits_per_elem: 4, block_bytes: 136, block_elements: 256, group_shape: [1, 256], has_zero_point: False, name: 'iq4_xs', rounding_contract: 'exact', scale_dtype: 'f16', scheme: 'group_lookup', symmetric: False}, LogicalDtype: 'bfloat16', LogicalWidth: 5120, NativeEncoding: 'IQ4_XS', %decode_attention_0_self_attn_v_proj_weight): // bf16[1024,5120]<iq4_xs, row_major> name='n28'
  %14 = Math.MatMul(TransposeA: False, TransposeB: True, %2, %13): // bf16[1,1024] name='decode_attention_0_v'
  %15 = Tensors.Reshape(Shape: [1, 4, 256], %14): // bf16[1,4,256] name='n29'
  %16 = Tensors.Cast(Dtype: 'float32', %7): // f32[1,24,256] name='n30'
  %17 = NN.RMSNorm(Epsilon: 9.999999974752427e-07, WeightBias: 0.0, %16, %w1): // f32[1,24,256] name='n34'
  %18 = Tensors.Cast(Dtype: 'bfloat16', %17): // bf16[1,24,256] name='decode_attention_0_q_norm'
  %19 = Tensors.Cast(Dtype: 'float32', %12): // f32[1,4,256] name='n35'
  %20 = NN.RMSNorm(Epsilon: 9.999999974752427e-07, WeightBias: 0.0, %19, %w2): // f32[1,4,256] name='n39'
  %21 = Tensors.Cast(Dtype: 'bfloat16', %20): // bf16[1,4,256] name='decode_attention_0_k_norm'
  %22 = Tensors.Slice(Axes: [1, 2], Ends: [1, 32], Starts: [0, 0], Steps: [1, 1], %decode_attention_0_rotary_cos): // f32[1,1,32] name='decode_attention_0_rotary_cos_cos_half'
  %23 = Tensors.Reshape(Shape: [1, 32], %22): // f32[1,32] name='decode_attention_0_rotary_cos_cos_flat'
  %24 = Tensors.Slice(Axes: [1, 2], Ends: [1, 32], Starts: [0, 0], Steps: [1, 1], %decode_attention_0_rotary_sin): // f32[1,1,32] name='decode_attention_0_rotary_sin_sin_half'
  %25 = Tensors.Reshape(Shape: [1, 32], %24): // f32[1,32] name='decode_attention_0_rotary_sin_sin_flat'
  %26 = Tensors.Concat(Axis: -1, %23, %25): // f32[1,64] name='decode_attention_0_rotary_cos_rope_cat'
  %27 = Tensors.Reshape(Shape: [1, 2, 32], %26): // f32[1,2,32] name='decode_attention_0_rotary_cos_rope_table'
  %28 = NN.Rope(Interleaved: False, RoundProducts: False, %18, %27): // bf16[1,24,256] name='decode_attention_0_q_rope'
  %29 = NN.Rope(Interleaved: False, RoundProducts: False, %21, %27): // bf16[1,4,256] name='decode_attention_0_k_rope'
  %30 = tensors.repack(Dtype: {elem_type: 'bfloat16', kind: 'vector', lanes: [8]}, %28): // bf16<8>[1,24,32] name='n72'
  %31 = tensors.repack(Dtype: {elem_type: 'bfloat16', kind: 'vector', lanes: [8]}, %29): // bf16<8>[1,4,32] name='n73'
  %32 = tensors.repack(Dtype: {elem_type: 'bfloat16', kind: 'vector', lanes: [8]}, %15): // bf16<8>[1,4,32] name='n74'
  %33 = NN.UpdatePagedAttentionKVCache(CacheKind: 'key', Layout: ['seq', 'head', 'dim'], %31, %decode_attention_0_state, %decode_attention_0_layer_id, const(bool[] : False)): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} !read_write<paged_attention_kv_cache> name='n76'
  %34 = NN.UpdatePagedAttentionKVCache(CacheKind: 'value', Layout: ['seq', 'head', 'dim'], %32, %33, %decode_attention_0_layer_id, %decode_attention_0_advance_sequence): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} !read_write<paged_attention_kv_cache> name='n77'
  %35 = NN.PagedAttention(HiddenSize: 6144, Layout: ['seq', 'head', 'dim'], Scale: 0.0625, %30, %34, %decode_attention_0_layer_id): // bf16<8>[1,24,32] !read<paged_attention_kv_cache> name='n78'
  %36 = tensors.repack(Dtype: 'bfloat16', %35): // bf16[1,24,256] name='n79'
  %37 = Math.Sigmoid(%9): // bf16[1,24,256] name='n80'
  %38 = Math.Mul(%36, %37): // bf16[1,24,256] name='n81'
  %39 = Tensors.Reshape(Shape: [1, 6144], %38): // bf16[1,6144] name='n82'
  %40 = tensors.quantize(Encoding: {bits_per_elem: 4, block_bytes: 136, block_elements: 256, group_shape: [1, 256], has_zero_point: False, name: 'iq4_xs', rounding_contract: 'exact', scale_dtype: 'f16', scheme: 'group_lookup', symmetric: False}, LogicalDtype: 'bfloat16', LogicalWidth: 6144, NativeEncoding: 'IQ4_XS', %decode_attention_0_self_attn_o_proj_weight): // bf16[5120,6144]<iq4_xs, row_major> name='n84'
  %41 = Math.MatMul(TransposeA: False, TransposeB: True, %39, %40): // bf16[1,5120] name='decode_attention_0_attention_output'
  %42 = Math.Add(%decode_attention_0_hidden, %41): // bf16[1,5120] name='decode_attention_0_attention_residual'
  %43 = Tensors.Cast(Dtype: 'float32', %42): // f32[1,5120] name='n85'
  %44 = NN.RMSNorm(Epsilon: 9.999999974752427e-07, WeightBias: 0.0, %43, %w3): // f32[1,5120] name='n89'
  %45 = Tensors.Cast(Dtype: 'bfloat16', %44): // bf16[1,5120] name='decode_attention_0_post_norm'
  %46 = tensors.quantize(Encoding: {bits_per_elem: 4, block_bytes: 136, block_elements: 256, group_shape: [1, 256], has_zero_point: False, name: 'iq4_xs', rounding_contract: 'exact', scale_dtype: 'f16', scheme: 'group_lookup', symmetric: False}, LogicalDtype: 'bfloat16', LogicalWidth: 5120, NativeEncoding: 'IQ4_XS', %decode_attention_0_mlp_gate_proj_weight): // bf16[17408,5120]<iq4_xs, row_major> name='n91'
  %47 = Math.MatMul(TransposeA: False, TransposeB: True, %45, %46): // bf16[1,17408] name='n92'
  %48 = tensors.quantize(Encoding: {bits_per_elem: 4, block_bytes: 136, block_elements: 256, group_shape: [1, 256], has_zero_point: False, name: 'iq4_xs', rounding_contract: 'exact', scale_dtype: 'f16', scheme: 'group_lookup', symmetric: False}, LogicalDtype: 'bfloat16', LogicalWidth: 5120, NativeEncoding: 'IQ4_XS', %decode_attention_0_mlp_up_proj_weight): // bf16[17408,5120]<iq4_xs, row_major> name='n93'
  %49 = Math.MatMul(TransposeA: False, TransposeB: True, %45, %48): // bf16[1,17408] name='n94'
  %50 = Math.Silu(%47): // bf16[1,17408] name='n95'
  %51 = Math.Mul(%50, %49): // bf16[1,17408] name='decode_attention_0_mlp_gate_up'
  %52 = tensors.quantize(Encoding: {bits_per_elem: 4, block_bytes: 136, block_elements: 256, group_shape: [1, 256], has_zero_point: False, name: 'iq4_xs', rounding_contract: 'exact', scale_dtype: 'f16', scheme: 'group_lookup', symmetric: False}, LogicalDtype: 'bfloat16', LogicalWidth: 17408, NativeEncoding: 'IQ4_XS', %decode_attention_0_mlp_down_proj_weight): // bf16[5120,17408]<iq4_xs, row_major> name='n97'
  %53 = Math.MatMul(TransposeA: False, TransposeB: True, %51, %52): // bf16[1,5120] name='decode_attention_0_mlp_down'
  %54 = Math.Add(%42, %53): // bf16[1,5120] name='decode_attention_0_output'
  return (%54, %34)
}
%main = fn(%input_ids: i32[1], %hidden_input: bf16[1,5120], %paged_state: &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}): // (i32[1], bf16[1,5120], &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) -> (f32[1,248320], i32[1], bf16[1,5120], &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]})
{
  weights {
    // display grouping only; not an execution schedule
    %w0 = Math.Add(WeightRef(f32[5120], 'model.language_model.layers.64.nextn.enorm.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf'), const(f32[5120] : splat(1.0))): // f32[5120] name='n3'
    %w1 = Math.Add(WeightRef(f32[5120], 'model.language_model.layers.64.nextn.hnorm.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf'), const(f32[5120] : splat(1.0))): // f32[5120] name='n8'
    %w2 = Math.Add(WeightRef(f32[5120], 'model.language_model.layers.64.nextn.shared_head_norm.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf'), const(f32[5120] : splat(1.0))): // f32[5120] name='n103'
  }
  // compute
  %0  = NN.Embedding(PaddingIdx: 248055, WeightEncoding: 'IQ4_XS', %input_ids, WeightRef(U8[248320,2720], 'model.language_model.embed_tokens.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf')): // bf16[1,5120] name='token_embedding'
  %1  = Tensors.Cast(Dtype: 'float32', %0): // f32[1,5120] name='n0'
  %2  = NN.RMSNorm(Epsilon: 9.999999974752427e-07, WeightBias: 0.0, %1, %w0): // f32[1,5120] name='n4'
  %3  = Tensors.Cast(Dtype: 'bfloat16', %2): // bf16[1,5120] name='mtp_enorm'
  %4  = Tensors.Cast(Dtype: 'float32', %hidden_input): // f32[1,5120] name='n5'
  %5  = NN.RMSNorm(Epsilon: 9.999999974752427e-07, WeightBias: 0.0, %4, %w1): // f32[1,5120] name='n9'
  %6  = Tensors.Cast(Dtype: 'bfloat16', %5): // bf16[1,5120] name='mtp_hnorm'
  %7  = Tensors.Concat(Axis: -1, %3, %6): // bf16[1,10240] name='mtp_concat'
  %8  = tensors.quantize(Encoding: {bits_per_elem: 4, block_bytes: 136, block_elements: 256, group_shape: [1, 256], has_zero_point: False, name: 'iq4_xs', rounding_contract: 'exact', scale_dtype: 'f16', scheme: 'group_lookup', symmetric: False}, LogicalDtype: 'bfloat16', LogicalWidth: 10240, NativeEncoding: 'IQ4_XS', WeightRef(U8[5120,5440], 'model.language_model.layers.64.nextn.eh_proj.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf')): // bf16[5120,10240]<iq4_xs, row_major> name='n11'
  %9  = Math.MatMul(TransposeA: False, TransposeB: True, %7, %8): // bf16[1,5120] name='mtp_eh_proj'
  %10 = NN.RotaryEmbedding(AttentionScaling: 1.0, HeadDim: 64, Theta: 10000000.0, %9, %paged_state): // (f32[1,1,64], f32[1,1,64]) !read<paged_attention_kv_cache> name='position_embeddings'
  %11 = GetItem(%10, 0): // f32[1,1,64] name='main_rotary_0'
  %12 = GetItem(%10, 1): // f32[1,1,64] name='main_rotary_1'
  %13 = Call(Callee: 'decode_attention_0', %9, %paged_state, const(i32[] : 0), const(bool[] : True), %11, %12, WeightRef(f32[5120], 'model.language_model.layers.64.input_layernorm.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf'), WeightRef(f32[5120], 'model.language_model.layers.64.post_attention_layernorm.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf'), WeightRef(U8[17408,2720], 'model.language_model.layers.64.mlp.gate_proj.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf'), WeightRef(U8[17408,2720], 'model.language_model.layers.64.mlp.up_proj.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf'), WeightRef(U8[5120,9248], 'model.language_model.layers.64.mlp.down_proj.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf'), WeightRef(U8[12288,2720], 'model.language_model.layers.64.self_attn.q_proj.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf'), WeightRef(U8[1024,2720], 'model.language_model.layers.64.self_attn.k_proj.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf'), WeightRef(U8[1024,2720], 'model.language_model.layers.64.self_attn.v_proj.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf'), WeightRef(f32[256], 'model.language_model.layers.64.self_attn.q_norm.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf'), WeightRef(f32[256], 'model.language_model.layers.64.self_attn.k_norm.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf'), WeightRef(U8[5120,3264], 'model.language_model.layers.64.self_attn.o_proj.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf')): // (bf16[1,5120], &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_64_call'
  %14 = GetItem(%13, 0): // bf16[1,5120] name='layer_64_0'
  %15 = GetItem(%13, 1): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_64_1'
  %16 = Tensors.Cast(Dtype: 'float32', %14): // f32[1,5120] name='n100'
  %17 = NN.RMSNorm(Epsilon: 9.999999974752427e-07, WeightBias: 0.0, %16, %w2): // f32[1,5120] name='n104'
  %18 = Tensors.Cast(Dtype: 'bfloat16', %17): // bf16[1,5120] name='final_norm'
  %19 = tensors.quantize(Encoding: {bits_per_elem: 4, block_bytes: 136, block_elements: 256, group_shape: [1, 256], has_zero_point: False, name: 'iq4_xs', rounding_contract: 'exact', scale_dtype: 'f16', scheme: 'group_lookup', symmetric: False}, LogicalDtype: 'bfloat16', LogicalWidth: 5120, NativeEncoding: 'IQ4_XS', WeightRef(U8[248320,2720], 'lm_head.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf')): // bf16[248320,5120]<iq4_xs, row_major> name='n106'
  %20 = Math.MatMul(OutputDataType: 'float32', TransposeA: False, TransposeB: True, %18, %19): // f32[1,248320] name='logits'
  %21 = NN.GreedySample(%20): // i32[1] name='next_token'
  return (%20, %21, %18, %15)
}

// selections
select vectorization.n3 = vectorization.scalar // kind=vectorization, origin=default-policy
select vectorization.n8 = vectorization.scalar // kind=vectorization, origin=default-policy
select vectorization.n15 = vectorization.scalar // kind=vectorization, origin=default-policy
select vectorization.n33 = vectorization.scalar // kind=vectorization, origin=default-policy
select vectorization.n38 = vectorization.scalar // kind=vectorization, origin=default-policy
select vectorization.n80 = vectorization.scalar // kind=vectorization, origin=default-policy
select vectorization.n81 = vectorization.scalar // kind=vectorization, origin=default-policy
select vectorization.decode_attention_0_attention_residual = vectorization.scalar // kind=vectorization, origin=default-policy
select vectorization.n88 = vectorization.scalar // kind=vectorization, origin=default-policy
select vectorization.n95 = vectorization.scalar // kind=vectorization, origin=default-policy
select vectorization.decode_attention_0_mlp_gate_up = vectorization.scalar // kind=vectorization, origin=default-policy
select vectorization.decode_attention_0_output = vectorization.scalar // kind=vectorization, origin=default-policy
select vectorization.n103 = vectorization.scalar // kind=vectorization, origin=default-policy
