// FlagMega high_level stage=fuse-regions semantic_hash=89be85ff88ba3b512834335029f571453a75a322148d877903cb1fce919b3933
%moe = fn(%moe_hidden: {bf16[tokens,2048], (B,B), [tokens,2048], }, %moe_moe_mlp_gate_weight: {bf16[256,2048], (B,B), [256,2048], }, %moe_moe_mlp_shared_expert_down_proj_weight_0: {U8[2048,256], (B,B), [2048,256], }, %moe_moe_mlp_shared_expert_down_proj_weight_1: {U8[2048,32], (B,B), [2048,32], }, %moe_moe_mlp_shared_expert_down_proj_weight_2: {f32[1,1], (B,B), [1,1], }, %moe_moe_mlp_shared_expert_gate_weight: {bf16[1,2048], (B,B), [1,2048], }, %moe_moe_mlp_shared_expert_gate_up_proj_weight_0: {U8[1024,1024], (B,B), [1024,1024], }, %moe_moe_mlp_shared_expert_gate_up_proj_weight_1: {U8[1024,128], (B,B), [1024,128], }, %moe_moe_mlp_shared_expert_gate_up_proj_weight_2: {f32[1,1], (B,B), [1,1], }, %moe_moe_mlp_shared_expert_gate_up_scale: {f32[1024], (B), [1024], }, %moe_layer_id: {i32[], (), [], }, %moe_resident_base: {U8[13821415424], (B), [13821415424], }, %moe_cold_mapped_base: {U8[253620224], (B), [253620224], }, %moe_layer_desc: {i64[31,18], (B,B), [31,18], }, %moe_expert_offsets: {i64[31,256,2], (B,B,B), [31,256,2], }, %n8.constant_parameter: {f32[2048], (B), [2048], }): // ({bf16[tokens,2048], (B,B), [tokens,2048], }, {bf16[256,2048], (B,B), [256,2048], }, {U8[2048,256], (B,B), [2048,256], }, {U8[2048,32], (B,B), [2048,32], }, {f32[1,1], (B,B), [1,1], }, {bf16[1,2048], (B,B), [1,2048], }, {U8[1024,1024], (B,B), [1024,1024], }, {U8[1024,128], (B,B), [1024,128], }, {f32[1,1], (B,B), [1,1], }, {f32[1024], (B), [1024], }, {i32[], (), [], }, {U8[13821415424], (B), [13821415424], }, {U8[253620224], (B), [253620224], }, {i64[31,18], (B,B), [31,18], }, {i64[31,256,2], (B,B,B), [31,256,2], }, {f32[2048], (B), [2048], }) -> ({bf16[tokens,2048], (B,B), [tokens,2048], })
{
  %0  = tensors.quantize(Encoding: {bits_per_elem: 4, block_bytes: 9, block_elements: 16, group_shape: [1, 16], has_zero_point: False, name: 'nvfp4', rounding_contract: 'exact', scale_dtype: 'fp8_e4m3', scheme: 'block_float', symmetric: True}, GlobalScale: 1.0, LogicalDtype: 'bfloat16', LogicalWidth: 512, ScaleBlock: [1, 16], SwizzledScales: True, %moe_moe_mlp_shared_expert_down_proj_weight_0, %moe_moe_mlp_shared_expert_down_proj_weight_1, %moe_moe_mlp_shared_expert_down_proj_weight_2): // bf16[2048,512]<nvfp4, swizzled_mma> name='n0'
  %1  = tensors.quantize(Encoding: {bits_per_elem: 4, block_bytes: 9, block_elements: 16, group_shape: [1, 16], has_zero_point: False, name: 'nvfp4', rounding_contract: 'exact', scale_dtype: 'fp8_e4m3', scheme: 'block_float', symmetric: True}, GlobalScale: 1.0, LogicalDtype: 'bfloat16', LogicalWidth: 2048, ScaleBlock: [1, 16], SwizzledScales: True, %moe_moe_mlp_shared_expert_gate_up_proj_weight_0, %moe_moe_mlp_shared_expert_gate_up_proj_weight_1, %moe_moe_mlp_shared_expert_gate_up_proj_weight_2): // bf16[1024,2048]<nvfp4, swizzled_mma> name='n1'
  %2  = builtin.fused_region(Pattern: 'norm_epilogue', Region: region @body { %moe_hidden = builtin.var(); %n8.constant_parameter = builtin.var(); %n5 = tensors.cast(moe_hidden); %n9 = nn.rms_norm(n5, n8.constant_parameter); %moe_norm = tensors.cast(n9); yield moe_norm }, RoundingContract: 'exact', ScheduleHint: {epsilon: 1e-06, fp32_scale_mul: True, fusion_kind: 'rms_norm_cast', norm_store_dtype: 'bfloat16', weight_bias: 0.0}, %moe_hidden, %n8.constant_parameter): // {bf16[tokens,2048], (B,B), [tokens,2048], } name='moe_norm'
  %3  = Math.MatMul(OutputDataType: 'float32', TransposeA: False, TransposeB: True, %2, %moe_moe_mlp_gate_weight): // {f32[tokens,256], (B,B), [tokens,256], } name='moe_router_logits'
  %4  = nn.moe_route(GroupCount: 1, GroupScore: 'max', Normalize: True, ScoreFn: 'softmax', Topk: 8, TopkGroup: 1, WeightScale: 1.0, %3): // ({i32[tokens,8], (B,B), [tokens,8], }, {f32[tokens,8], (B,B), [tokens,8], }) name='moe_router'
  %5  = GetItem(%4, 0): // {i32[tokens,8], (B,B), [tokens,8], } name='moe_router_0'
  %6  = GetItem(%4, 1): // {f32[tokens,8], (B,B), [tokens,8], } name='moe_router_1'
  %7  = mem.bank_resolve(BankId: 'experts', CacheEnabled: True, LayerId: None, NumExperts: 256, TopK: 8, %moe_expert_offsets, %5, %moe_layer_desc, %moe_layer_id): // ({i64[tokens,8], (B,B), [tokens,8], }, {i64[tokens,8], (B,B), [tokens,8], }) !read_write<bank_cache> name='moe_bank_resolve'
  %8  = GetItem(%7, 0): // {i64[tokens,8], (B,B), [tokens,8], } name='moe_bank_slots'
  %9  = GetItem(%7, 1): // {i64[tokens,8], (B,B), [tokens,8], } name='moe_bank_miss'
  %10 = mem.bank_stage_async(BankId: 'experts', LayerId: None, Mode: 'async_copy_stream', StageBytes: 14188544, %moe_cold_mapped_base, %9, %8, %moe_resident_base): // {U8[14188544], (B), [14188544], } !read_write<bank_stage> name='moe_bank_stage'
  %11 = mem.bank_wait(BankId: 'experts', Component: 0, Encoding: {bits_per_elem: 4, block_bytes: 9, block_elements: 16, group_shape: [1, 16], has_zero_point: False, name: 'nvfp4', rounding_contract: 'exact', scale_dtype: 'fp8_e4m3', scheme: 'block_float', symmetric: True}, LayerId: None, LogicalDtype: 'bfloat16', LogicalShape: [256, 512, 2048], %10, %8, %moe_resident_base, %moe_cold_mapped_base): // bf16[256,512,2048]<nvfp4, planar_expert> !read<bank_stage> name='moe_bank_wait_c0'
  %12 = mem.bank_wait(BankId: 'experts', Component: 1, Encoding: {bits_per_elem: 4, block_bytes: 9, block_elements: 16, group_shape: [1, 16], has_zero_point: False, name: 'nvfp4', rounding_contract: 'exact', scale_dtype: 'fp8_e4m3', scheme: 'block_float', symmetric: True}, LayerId: None, LogicalDtype: 'bfloat16', LogicalShape: [256, 512, 2048], %10, %8, %moe_resident_base, %moe_cold_mapped_base): // bf16[256,512,2048]<nvfp4, planar_expert> !read<bank_stage> name='moe_bank_wait_c1'
  %13 = mem.bank_wait(BankId: 'experts', Component: 2, Encoding: {bits_per_elem: 4, block_bytes: 9, block_elements: 16, group_shape: [1, 16], has_zero_point: False, name: 'nvfp4', rounding_contract: 'exact', scale_dtype: 'fp8_e4m3', scheme: 'block_float', symmetric: True}, LayerId: None, LogicalDtype: 'bfloat16', LogicalShape: [256, 2048, 512], %10, %8, %moe_resident_base, %moe_cold_mapped_base): // bf16[256,2048,512]<nvfp4, planar_expert> !read<bank_stage> name='moe_bank_wait_c2'
  %14 = Math.MatMul(TransposeA: False, TransposeB: True, %2, %moe_moe_mlp_shared_expert_gate_weight): // {bf16[tokens,1], (B,B), [tokens,1], } name='n15'
  %15 = builtin.fused_region(Pattern: 'norm_quant', Region: region @body { %moe_norm = builtin.var(); %moe_norm_nvfp4_q_q = tensors.quantize(moe_norm); yield moe_norm_nvfp4_q_q }, RoundingContract: 'exact', ScheduleHint: {encoding: 'nvfp4', fusion_kind: 'quantize_nvfp4', groups_per_cta: 64, per_tensor_scale: False, quant_num_warps: 4}, %2): // bf16[tokens,2048]<nvfp4, row_major> name='moe_norm_nvfp4_q'
  %16 = Math.MatMul(OutputDataType: 'float32', TransposeA: False, TransposeB: True, %15, %1): // {f32[tokens,1024], (B,B), [tokens,1024], } name='moe_shared_gate_up'
  %17 = builtin.fused_region(Pattern: 'norm_quant', Region: region @body { %moe_shared_gate_up = builtin.var(); %moe_moe_mlp_shared_expert_gate_up_scale = builtin.var(); %n16 = tensors.broadcast_to(moe_moe_mlp_shared_expert_gate_up_scale); %n18 = math.mul(moe_shared_gate_up, n16); %n19 = tensors.slice(n18); %n20 = tensors.slice(n18); %n19_silu = math.silu(n19); %n22 = math.mul(n19_silu, n20); %n22_nvfp4_q_q = tensors.quantize(n22); yield n22_nvfp4_q_q }, RoundingContract: 'exact', ScheduleHint: {encoding: 'nvfp4', fusion_kind: 'quantize_nvfp4', gate_first: True, groups_per_cta: 64, half_width: 512, per_tensor_scale: False, quant_num_warps: 4, scaled_swiglu: True, swiglu: True}, %16, %moe_moe_mlp_shared_expert_gate_up_scale): // bf16[tokens,512]<nvfp4, row_major> name='n22_nvfp4_q'
  %18 = Math.MatMul(TransposeA: False, TransposeB: True, %17, %0): // {bf16[tokens,2048], (B,B), [tokens,2048], } name='n23'
  %19 = builtin.fused_region(Pattern: 'routed_moe_mlp', Region: region @body { %moe_norm = builtin.var(); %moe_router_0 = builtin.var(); %moe_router_1 = builtin.var(); %moe_bank_wait_c0 = builtin.var(); %moe_bank_wait_c1 = builtin.var(); %moe_bank_wait_c2 = builtin.var(); %n23 = builtin.var(); %n15 = builtin.var(); %moe_hidden = builtin.var(); %moe_layer_id = builtin.var(); %n10 = nn.grouped_matmul(moe_norm, moe_bank_wait_c0, moe_router_0); %n11 = nn.grouped_matmul(moe_norm, moe_bank_wait_c1, moe_router_0); %n10_silu = math.silu(n10); %n13 = math.mul(n10_silu, n11); %n14 = nn.grouped_matmul(n13, moe_bank_wait_c2, moe_router_0); %moe_routed_experts = nn.moe_combine(n14, moe_router_1); %moe_shared_gate = math.sigmoid(n15); %n24 = tensors.broadcast_to(moe_shared_gate); %moe_shared_experts = math.mul(n23, n24); %moe_moe_output = math.add(moe_routed_experts, moe_shared_experts); %moe_residual = math.add(moe_hidden, moe_moe_output); yield moe_residual }, RoundingContract: 'exact', ScheduleHint: {bank_id: 'experts', experts: 256, fusion_kind: 'routed_nvfp4_mlp', has_layer_id_input: True, has_residual: True, has_shared_gate: True, hidden_size: 2048, intermediate_size: 512, project_shared_gate: False, top_k: 8}, %2, %5, %6, %11, %12, %13, %18, %14, %moe_hidden, %moe_layer_id): // {bf16[tokens,2048], (B,B), [tokens,2048], } name='moe_residual'
  return (%19)
}
%shared_moe = fn(%shared_moe_hidden: {bf16[tokens,2048], (B,B), [tokens,2048], }, %shared_moe_shared_moe_mlp_shared_expert_down_proj_weight_0: {U8[2048,256], (B,B), [2048,256], }, %shared_moe_shared_moe_mlp_shared_expert_down_proj_weight_1: {U8[2048,32], (B,B), [2048,32], }, %shared_moe_shared_moe_mlp_shared_expert_down_proj_weight_2: {f32[1,1], (B,B), [1,1], }, %shared_moe_shared_moe_mlp_shared_expert_gate_weight: {bf16[1,2048], (B,B), [1,2048], }, %shared_moe_shared_moe_mlp_shared_expert_gate_up_proj_weight_0: {U8[1024,1024], (B,B), [1024,1024], }, %shared_moe_shared_moe_mlp_shared_expert_gate_up_proj_weight_1: {U8[1024,128], (B,B), [1024,128], }, %shared_moe_shared_moe_mlp_shared_expert_gate_up_proj_weight_2: {f32[1,1], (B,B), [1,1], }, %shared_moe_shared_moe_mlp_shared_expert_gate_up_scale: {f32[1024], (B), [1024], }, %n30.constant_parameter: {f32[2048], (B), [2048], }): // ({bf16[tokens,2048], (B,B), [tokens,2048], }, {U8[2048,256], (B,B), [2048,256], }, {U8[2048,32], (B,B), [2048,32], }, {f32[1,1], (B,B), [1,1], }, {bf16[1,2048], (B,B), [1,2048], }, {U8[1024,1024], (B,B), [1024,1024], }, {U8[1024,128], (B,B), [1024,128], }, {f32[1,1], (B,B), [1,1], }, {f32[1024], (B), [1024], }, {f32[2048], (B), [2048], }) -> ({bf16[tokens,2048], (B,B), [tokens,2048], })
{
  %0 = tensors.quantize(Encoding: {bits_per_elem: 4, block_bytes: 9, block_elements: 16, group_shape: [1, 16], has_zero_point: False, name: 'nvfp4', rounding_contract: 'exact', scale_dtype: 'fp8_e4m3', scheme: 'block_float', symmetric: True}, GlobalScale: 1.0, LogicalDtype: 'bfloat16', LogicalWidth: 512, ScaleBlock: [1, 16], SwizzledScales: True, %shared_moe_shared_moe_mlp_shared_expert_down_proj_weight_0, %shared_moe_shared_moe_mlp_shared_expert_down_proj_weight_1, %shared_moe_shared_moe_mlp_shared_expert_down_proj_weight_2): // bf16[2048,512]<nvfp4, swizzled_mma> name='n25'
  %1 = tensors.quantize(Encoding: {bits_per_elem: 4, block_bytes: 9, block_elements: 16, group_shape: [1, 16], has_zero_point: False, name: 'nvfp4', rounding_contract: 'exact', scale_dtype: 'fp8_e4m3', scheme: 'block_float', symmetric: True}, GlobalScale: 1.0, LogicalDtype: 'bfloat16', LogicalWidth: 2048, ScaleBlock: [1, 16], SwizzledScales: True, %shared_moe_shared_moe_mlp_shared_expert_gate_up_proj_weight_0, %shared_moe_shared_moe_mlp_shared_expert_gate_up_proj_weight_1, %shared_moe_shared_moe_mlp_shared_expert_gate_up_proj_weight_2): // bf16[1024,2048]<nvfp4, swizzled_mma> name='n26'
  %2 = builtin.fused_region(Pattern: 'norm_quant', Region: region @body { %shared_moe_hidden = builtin.var(); %n30.constant_parameter = builtin.var(); %shared_moe_shared_moe_mlp_shared_expert_gate_weight = builtin.var(); %n27 = tensors.cast(shared_moe_hidden); %n31 = nn.rms_norm(n27, n30.constant_parameter); %shared_moe_norm = tensors.cast(n31); %shared_moe_norm_nvfp4_q_q = tensors.quantize(shared_moe_norm); %n32 = math.matmul(shared_moe_norm, shared_moe_shared_moe_mlp_shared_expert_gate_weight); %shared_moe_shared_gate = math.sigmoid(n32); yield shared_moe_norm_nvfp4_q_q, shared_moe_shared_gate }, RoundingContract: 'exact', ScheduleHint: {encoding: 'nvfp4', epsilon: 1e-06, fp32_scale_mul: True, fusion_kind: 'rms_norm_gate_nvfp4', weight_bias: 0.0}, %shared_moe_hidden, %n30.constant_parameter, %shared_moe_shared_moe_mlp_shared_expert_gate_weight): // (bf16[tokens,2048]<nvfp4, row_major>, {bf16[tokens,1], (B,B), [tokens,1], }) name='shared_moe_norm_nvfp4_q_gate'
  %3 = GetItem(%2, 0): // bf16[tokens,2048]<nvfp4, row_major> name='shared_moe_norm_nvfp4_q'
  %4 = GetItem(%2, 1): // {bf16[tokens,1], (B,B), [tokens,1], } name='shared_moe_shared_gate'
  %5 = Math.MatMul(OutputDataType: 'float32', TransposeA: False, TransposeB: True, %3, %1): // {f32[tokens,1024], (B,B), [tokens,1024], } name='shared_moe_shared_gate_up'
  %6 = builtin.fused_region(Pattern: 'norm_quant', Region: region @body { %shared_moe_shared_gate_up = builtin.var(); %shared_moe_shared_moe_mlp_shared_expert_gate_up_scale = builtin.var(); %n33 = tensors.broadcast_to(shared_moe_shared_moe_mlp_shared_expert_gate_up_scale); %n35 = math.mul(shared_moe_shared_gate_up, n33); %n36 = tensors.slice(n35); %n37 = tensors.slice(n35); %n36_silu = math.silu(n36); %n39 = math.mul(n36_silu, n37); %n39_epilogue_nvfp4_q_q = tensors.quantize(n39); yield n39_epilogue_nvfp4_q_q }, RoundingContract: 'exact', ScheduleHint: {encoding: 'nvfp4', fusion_kind: 'quantize_nvfp4', gate_first: True, groups_per_cta: 64, half_width: 512, per_tensor_scale: False, quant_num_warps: 4, scaled_swiglu: True, swiglu: True}, %5, %shared_moe_shared_moe_mlp_shared_expert_gate_up_scale): // bf16[tokens,512]<nvfp4, row_major> name='n39_epilogue_nvfp4_q'
  %7 = builtin.fused_region(Pattern: 'matmul_epilogue', Region: region @body { %n39_epilogue_nvfp4_q = builtin.var(); %n25 = builtin.var(); %shared_moe_shared_gate = builtin.var(); %shared_moe_hidden = builtin.var(); %n40 = math.matmul(n39_epilogue_nvfp4_q, n25); %n41 = tensors.broadcast_to(shared_moe_shared_gate); %shared_moe_shared_experts = math.mul(n40, n41); %shared_moe_residual = math.add(shared_moe_hidden, shared_moe_shared_experts); yield shared_moe_residual }, RoundingContract: 'exact', ScheduleHint: {fusion_kind: 'nvfp4_projection_epilogue', residual: True, row_scale: True, total_width: 2048}, %6, %0, %4, %shared_moe_hidden): // {bf16[tokens,2048], (B,B), [tokens,2048], } name='shared_moe_residual'
  return (%7)
}
%linear_attention = fn(%linear_attention_hidden: {bf16[tokens,2048], (B,B), [tokens,2048], }, %linear_attention_state: &gated_delta_net_state{convolution: bf16<8>[30,1024,3], recurrent: f32<4>[30,32,128,32], gdn_conv_qkv: f32[30,16,8192], gdn_trace_k: f32[30,16,32,128], gdn_trace_delta: f32[30,16,32,128], gdn_trace_decay: f32[30,16,32]}, %linear_attention_layer_id: i32[], %linear_attention_linear_attention_linear_attn_conv1d_weight: {bf16[8192,1,4], (B,B,B), [8192,1,4], }, %linear_attention_linear_attention_linear_attn_A_log: {bf16[32], (B), [32], }, %linear_attention_linear_attention_linear_attn_dt_bias: {bf16[32], (B), [32], }, %linear_attention_linear_attention_linear_attn_norm_weight: {bf16[128], (B), [128], }, %linear_attention_linear_attention_linear_attn_out_proj_weight_0: {U8[2048,2048], (B,B), [2048,2048], }, %linear_attention_linear_attention_linear_attn_out_proj_weight_1: {U8[2048,256], (B,B), [2048,256], }, %linear_attention_linear_attention_linear_attn_out_proj_weight_2: {f32[1,1], (B,B), [1,1], }, %linear_attention_linear_attention_linear_attn_in_proj_qkvzba_weight_0: {U8[12352,1024], (B,B), [12352,1024], }, %linear_attention_linear_attention_linear_attn_in_proj_qkvzba_weight_1: {U8[12416,128], (B,B), [12416,128], }, %linear_attention_linear_attention_linear_attn_in_proj_qkvzba_weight_2: {f32[1,1], (B,B), [1,1], }, %n47.constant_parameter: {f32[2048], (B), [2048], }): // ({bf16[tokens,2048], (B,B), [tokens,2048], }, &gated_delta_net_state{convolution: bf16<8>[30,1024,3], recurrent: f32<4>[30,32,128,32], gdn_conv_qkv: f32[30,16,8192], gdn_trace_k: f32[30,16,32,128], gdn_trace_delta: f32[30,16,32,128], gdn_trace_decay: f32[30,16,32]}, i32[], {bf16[8192,1,4], (B,B,B), [8192,1,4], }, {bf16[32], (B), [32], }, {bf16[32], (B), [32], }, {bf16[128], (B), [128], }, {U8[2048,2048], (B,B), [2048,2048], }, {U8[2048,256], (B,B), [2048,256], }, {f32[1,1], (B,B), [1,1], }, {U8[12352,1024], (B,B), [12352,1024], }, {U8[12416,128], (B,B), [12416,128], }, {f32[1,1], (B,B), [1,1], }, {f32[2048], (B), [2048], }) -> ({bf16[tokens,2048], (B,B), [tokens,2048], })
{
  %0  = tensors.quantize(Encoding: {bits_per_elem: 4, block_bytes: 9, block_elements: 16, group_shape: [1, 16], has_zero_point: False, name: 'nvfp4', rounding_contract: 'exact', scale_dtype: 'fp8_e4m3', scheme: 'block_float', symmetric: True}, GlobalScale: 1.0, LogicalDtype: 'bfloat16', LogicalWidth: 4096, ScaleBlock: [1, 16], SwizzledScales: True, %linear_attention_linear_attention_linear_attn_out_proj_weight_0, %linear_attention_linear_attention_linear_attn_out_proj_weight_1, %linear_attention_linear_attention_linear_attn_out_proj_weight_2): // bf16[2048,4096]<nvfp4, swizzled_mma> name='n42'
  %1  = tensors.quantize(Encoding: {bits_per_elem: 4, block_bytes: 9, block_elements: 16, group_shape: [1, 16], has_zero_point: False, name: 'nvfp4', rounding_contract: 'exact', scale_dtype: 'fp8_e4m3', scheme: 'block_float', symmetric: True}, GlobalScale: 1.0, LogicalDtype: 'bfloat16', LogicalWidth: 2048, ScaleBlock: [1, 16], SwizzledScales: True, %linear_attention_linear_attention_linear_attn_in_proj_qkvzba_weight_0, %linear_attention_linear_attention_linear_attn_in_proj_qkvzba_weight_1, %linear_attention_linear_attention_linear_attn_in_proj_qkvzba_weight_2): // bf16[12352,2048]<nvfp4, swizzled_mma> name='n43'
  %2  = builtin.fused_region(Pattern: 'norm_quant', Region: region @body { %linear_attention_hidden = builtin.var(); %n47.constant_parameter = builtin.var(); %n44 = tensors.cast(linear_attention_hidden); %n48 = nn.rms_norm(n44, n47.constant_parameter); %linear_attention_norm = tensors.cast(n48); %linear_attention_norm_epilogue_nvfp4_q_q = tensors.quantize(linear_attention_norm); yield linear_attention_norm_epilogue_nvfp4_q_q }, RoundingContract: 'exact', ScheduleHint: {encoding: 'nvfp4', epsilon: 1e-06, fp32_scale_mul: True, fusion_kind: 'rms_norm_nvfp4', weight_bias: 0.0}, %linear_attention_hidden, %n47.constant_parameter): // bf16[tokens,2048]<nvfp4, row_major> name='linear_attention_norm_epilogue_nvfp4_q'
  %3  = NN.GatedDeltaNetStateSlice(%linear_attention_state, %linear_attention_layer_id): // &gated_delta_net_state{convolution: bf16<8>[1,1024,3], recurrent: f32<4>[1,32,128,32], gdn_conv_qkv: f32[1,16,8192], gdn_trace_k: f32[1,16,32,128], gdn_trace_delta: f32[1,16,32,128], gdn_trace_decay: f32[1,16,32]} name='linear_attention_state_view'
  %4  = builtin.fused_region(Pattern: 'matmul_epilogue', Region: region @body { %linear_attention_norm_epilogue_nvfp4_q = builtin.var(); %n43 = builtin.var(); %linear_attention_qkvzba = math.matmul(linear_attention_norm_epilogue_nvfp4_q, n43); %n49 = tensors.slice(linear_attention_qkvzba); %n50 = tensors.slice(linear_attention_qkvzba); %n51 = tensors.slice(linear_attention_qkvzba); %n52 = tensors.slice(linear_attention_qkvzba); yield n49, n50, n51, n52 }, RoundingContract: 'exact', ScheduleHint: {fusion_kind: 'nvfp4_projection_epilogue', split_ends: [8192, 12288, 12320, 12352], total_width: 12352}, %2, %1): // ({bf16[tokens,8192], (B,B), [tokens,8192], }, {bf16[tokens,4096], (B,B), [tokens,4096], }, {bf16[tokens,32], (B,B), [tokens,32], }, {bf16[tokens,32], (B,B), [tokens,32], }) name='linear_attention_qkvzba_split'
  %5  = GetItem(%4, 0): // {bf16[tokens,8192], (B,B), [tokens,8192], } name='n49'
  %6  = GetItem(%4, 1): // {bf16[tokens,4096], (B,B), [tokens,4096], } name='n50'
  %7  = GetItem(%4, 2): // {bf16[tokens,32], (B,B), [tokens,32], } name='n51'
  %8  = GetItem(%4, 3): // {bf16[tokens,32], (B,B), [tokens,32], } name='n52'
  %9  = NN.GatedDeltaNetConvolution(AccumulationOrder: 'current_first', ConvKernelSize: 4, RoundBeforeActivation: True, RoundProducts: True, %5, %3, %linear_attention_linear_attention_linear_attn_conv1d_weight): // ({bf16[tokens,8192], (B,B), [tokens,8192], }, &gated_delta_net_state{convolution: bf16<8>[1,1024,3], recurrent: f32<4>[1,32,128,32], gdn_conv_qkv: f32[1,16,8192], gdn_trace_k: f32[1,16,32,128], gdn_trace_delta: f32[1,16,32,128], gdn_trace_decay: f32[1,16,32]}) !read_write<gated_delta_net_state> name='linear_attention_convolution'
  %10 = GetItem(%9, 0): // {bf16[tokens,8192], (B,B), [tokens,8192], } name='linear_attention_conv_0'
  %11 = GetItem(%9, 1): // &gated_delta_net_state{convolution: bf16<8>[1,1024,3], recurrent: f32<4>[1,32,128,32], gdn_conv_qkv: f32[1,16,8192], gdn_trace_k: f32[1,16,32,128], gdn_trace_delta: f32[1,16,32,128], gdn_trace_decay: f32[1,16,32]} name='linear_attention_conv_1'
  %12 = NN.GatedDeltaNet(Epsilon: 1e-06, KeyHeadDim: 128, NumKeyHeads: 16, NumValueHeads: 32, PreprojectedGates: True, QkNormEpsilon: 1e-12, QkNormMode: 'clamp', RoundBeta: True, RoundCore: False, RoundNormalizedQk: False, ValueHeadDim: 128, %11, %10, %6, %linear_attention_hidden, %7, %8, %linear_attention_linear_attention_linear_attn_A_log, %linear_attention_linear_attention_linear_attn_dt_bias, %linear_attention_linear_attention_linear_attn_norm_weight): // ({bf16[tokens,4096], (B,B), [tokens,4096], }, &gated_delta_net_state{convolution: bf16<8>[1,1024,3], recurrent: f32<4>[1,32,128,32], gdn_conv_qkv: f32[1,16,8192], gdn_trace_k: f32[1,16,32,128], gdn_trace_delta: f32[1,16,32,128], gdn_trace_decay: f32[1,16,32]}) !read_write<gated_delta_net_state> name='linear_attention_recurrent'
  %13 = GetItem(%12, 0): // {bf16[tokens,4096], (B,B), [tokens,4096], } name='n53'
  %14 = builtin.fused_region(Pattern: 'norm_quant', Region: region @body { %n53 = builtin.var(); %n53_epilogue_nvfp4_q_q = tensors.quantize(n53); yield n53_epilogue_nvfp4_q_q }, RoundingContract: 'exact', ScheduleHint: {encoding: 'nvfp4', fusion_kind: 'quantize_nvfp4', groups_per_cta: 64, per_tensor_scale: False, quant_num_warps: 4}, %13): // bf16[tokens,4096]<nvfp4, row_major> name='n53_epilogue_nvfp4_q'
  %15 = builtin.fused_region(Pattern: 'matmul_epilogue', Region: region @body { %n53_epilogue_nvfp4_q = builtin.var(); %n42 = builtin.var(); %linear_attention_hidden = builtin.var(); %linear_attention_attention_output = math.matmul(n53_epilogue_nvfp4_q, n42); %linear_attention_residual = math.add(linear_attention_hidden, linear_attention_attention_output); yield linear_attention_residual }, RoundingContract: 'exact', ScheduleHint: {fusion_kind: 'nvfp4_projection_epilogue', residual: True, total_width: 2048}, %14, %0, %linear_attention_hidden): // {bf16[tokens,2048], (B,B), [tokens,2048], } name='linear_attention_residual'
  return (%15)
}
%full_attention = fn(%full_attention_hidden: {bf16[tokens,2048], (B,B), [tokens,2048], }, %full_attention_state: &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]}, %full_attention_layer_id: i32[], %full_attention_advance: bool[], %full_attention_rope: {f32[tokens,2,32], (B,B,B), [tokens,2,32], }, %full_attention_full_attention_self_attn_o_proj_weight_0: {U8[2048,2048], (B,B), [2048,2048], }, %full_attention_full_attention_self_attn_o_proj_weight_1: {U8[2048,256], (B,B), [2048,256], }, %full_attention_full_attention_self_attn_o_proj_weight_2: {f32[1,1], (B,B), [1,1], }, %full_attention_full_attention_self_attn_qkvg_weight_0: {U8[9216,1024], (B,B), [9216,1024], }, %full_attention_full_attention_self_attn_qkvg_weight_1: {U8[9216,128], (B,B), [9216,128], }, %full_attention_full_attention_self_attn_qkvg_weight_2: {f32[1,1], (B,B), [1,1], }, %full_attention_full_attention_self_attn_qkvg_scale: {f32[9216], (B), [9216], }, %n257.constant_parameter: {f32[2048], (B), [2048], }, %n269.constant_parameter: {f32[256], (B), [256], }, %n274.constant_parameter: {f32[256], (B), [256], }): // ({bf16[tokens,2048], (B,B), [tokens,2048], }, &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]}, i32[], bool[], {f32[tokens,2,32], (B,B,B), [tokens,2,32], }, {U8[2048,2048], (B,B), [2048,2048], }, {U8[2048,256], (B,B), [2048,256], }, {f32[1,1], (B,B), [1,1], }, {U8[9216,1024], (B,B), [9216,1024], }, {U8[9216,128], (B,B), [9216,128], }, {f32[1,1], (B,B), [1,1], }, {f32[9216], (B), [9216], }, {f32[2048], (B), [2048], }, {f32[256], (B), [256], }, {f32[256], (B), [256], }) -> ({bf16[tokens,2048], (B,B), [tokens,2048], }, &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]})
{
  %0  = tensors.quantize(Encoding: {bits_per_elem: 4, block_bytes: 9, block_elements: 16, group_shape: [1, 16], has_zero_point: False, name: 'nvfp4', rounding_contract: 'exact', scale_dtype: 'fp8_e4m3', scheme: 'block_float', symmetric: True}, GlobalScale: 1.0, LogicalDtype: 'bfloat16', LogicalWidth: 4096, ScaleBlock: [1, 16], SwizzledScales: True, %full_attention_full_attention_self_attn_o_proj_weight_0, %full_attention_full_attention_self_attn_o_proj_weight_1, %full_attention_full_attention_self_attn_o_proj_weight_2): // bf16[2048,4096]<nvfp4, swizzled_mma> name='n252'
  %1  = tensors.quantize(Encoding: {bits_per_elem: 4, block_bytes: 9, block_elements: 16, group_shape: [1, 16], has_zero_point: False, name: 'nvfp4', rounding_contract: 'exact', scale_dtype: 'fp8_e4m3', scheme: 'block_float', symmetric: True}, GlobalScale: 1.0, LogicalDtype: 'bfloat16', LogicalWidth: 2048, ScaleBlock: [1, 16], SwizzledScales: True, %full_attention_full_attention_self_attn_qkvg_weight_0, %full_attention_full_attention_self_attn_qkvg_weight_1, %full_attention_full_attention_self_attn_qkvg_weight_2): // bf16[9216,2048]<nvfp4, swizzled_mma> name='n253'
  %2  = builtin.fused_region(Pattern: 'norm_quant', Region: region @body { %full_attention_hidden = builtin.var(); %n257.constant_parameter = builtin.var(); %n254 = tensors.cast(full_attention_hidden); %n258 = nn.rms_norm(n254, n257.constant_parameter); %full_attention_norm = tensors.cast(n258); %full_attention_norm_epilogue_nvfp4_q_q = tensors.quantize(full_attention_norm); yield full_attention_norm_epilogue_nvfp4_q_q }, RoundingContract: 'exact', ScheduleHint: {encoding: 'nvfp4', epsilon: 1e-06, fp32_scale_mul: True, fusion_kind: 'rms_norm_nvfp4', weight_bias: 0.0}, %full_attention_hidden, %n257.constant_parameter): // bf16[tokens,2048]<nvfp4, row_major> name='full_attention_norm_epilogue_nvfp4_q'
  %3  = builtin.fused_region(Pattern: 'matmul_epilogue', Region: region @body { %full_attention_norm_epilogue_nvfp4_q = builtin.var(); %n253 = builtin.var(); %full_attention_full_attention_self_attn_qkvg_scale = builtin.var(); %full_attention_qkvg = math.matmul(full_attention_norm_epilogue_nvfp4_q, n253); %n259 = tensors.broadcast_to(full_attention_full_attention_self_attn_qkvg_scale); %n261 = math.mul(full_attention_qkvg, n259); %full_attention_query_slice = tensors.slice(n261); %full_attention_key_slice = tensors.slice(n261); %full_attention_value_slice = tensors.slice(n261); %full_attention_gate_slice = tensors.slice(n261); yield full_attention_query_slice, full_attention_key_slice, full_attention_value_slice, full_attention_gate_slice }, RoundingContract: 'exact', ScheduleHint: {column_scale: True, fusion_kind: 'nvfp4_projection_epilogue', split_ends: [4096, 4608, 5120, 9216], total_width: 9216}, %2, %1, %full_attention_full_attention_self_attn_qkvg_scale): // ({bf16[tokens,4096], (B,B), [tokens,4096], }, {bf16[tokens,512], (B,B), [tokens,512], }, {bf16[tokens,512], (B,B), [tokens,512], }, {bf16[tokens,4096], (B,B), [tokens,4096], }) name='full_attention_qkvg_split'
  %4  = GetItem(%3, 0): // {bf16[tokens,4096], (B,B), [tokens,4096], } name='full_attention_query_slice'
  %5  = GetItem(%3, 1): // {bf16[tokens,512], (B,B), [tokens,512], } name='full_attention_key_slice'
  %6  = GetItem(%3, 2): // {bf16[tokens,512], (B,B), [tokens,512], } name='full_attention_value_slice'
  %7  = GetItem(%3, 3): // {bf16[tokens,4096], (B,B), [tokens,4096], } name='full_attention_gate_slice'
  %8  = Tensors.Reshape(Shape: [tokens, 16, 256], %4): // {bf16[tokens,16,256], (B,B,B), [tokens,16,256], } name='n262'
  %9  = Tensors.Reshape(Shape: [tokens, 16, 256], %7): // {bf16[tokens,16,256], (B,B,B), [tokens,16,256], } name='n263'
  %10 = Tensors.Reshape(Shape: [tokens, 2, 256], %5): // {bf16[tokens,2,256], (B,B,B), [tokens,2,256], } name='n264'
  %11 = Tensors.Reshape(Shape: [tokens, 2, 256], %6): // {bf16[tokens,2,256], (B,B,B), [tokens,2,256], } name='n265'
  %12 = builtin.fused_region(Pattern: 'norm_rope', Region: region @body { %n262 = builtin.var(); %n269.constant_parameter = builtin.var(); %full_attention_rope = builtin.var(); %n266 = tensors.cast(n262); %n270 = nn.rms_norm(n266, n269.constant_parameter); %full_attention_q_norm = tensors.cast(n270); %full_attention_q_rope = nn.rope(full_attention_q_norm, full_attention_rope); yield full_attention_q_rope }, RoundingContract: 'exact', ScheduleHint: {epsilon: 1e-06, fusion_kind: 'norm_rope', interleaved: False, norm_dtype: 'float32', rope_in_dtype: 'bfloat16', rope_out_dtype: 'bfloat16', rotary_dim: 64, round_products: False, weight_bias: 0.0}, %8, %n269.constant_parameter, %full_attention_rope): // {bf16[tokens,16,256], (B,B,B), [tokens,16,256], } name='full_attention_q_rope'
  %13 = builtin.fused_region(Pattern: 'norm_rope', Region: region @body { %n264 = builtin.var(); %n274.constant_parameter = builtin.var(); %full_attention_rope = builtin.var(); %n271 = tensors.cast(n264); %n275 = nn.rms_norm(n271, n274.constant_parameter); %full_attention_k_norm = tensors.cast(n275); %full_attention_k_rope = nn.rope(full_attention_k_norm, full_attention_rope); yield full_attention_k_rope }, RoundingContract: 'exact', ScheduleHint: {epsilon: 1e-06, fusion_kind: 'norm_rope', interleaved: False, norm_dtype: 'float32', rope_in_dtype: 'bfloat16', rope_out_dtype: 'bfloat16', rotary_dim: 64, round_products: False, weight_bias: 0.0}, %10, %n274.constant_parameter, %full_attention_rope): // {bf16[tokens,2,256], (B,B,B), [tokens,2,256], } name='full_attention_k_rope'
  %14 = tensors.repack(Dtype: {elem_type: 'bfloat16', kind: 'vector', lanes: [8]}, %12): // {bf16<8>[tokens,16,32], (B,B,B), [tokens,16,32], } name='n276'
  %15 = tensors.repack(Dtype: {elem_type: 'bfloat16', kind: 'vector', lanes: [8]}, %13): // {bf16<8>[tokens,2,32], (B,B,B), [tokens,2,32], } name='n277'
  %16 = tensors.repack(Dtype: {elem_type: 'bfloat16', kind: 'vector', lanes: [8]}, %11): // {bf16<8>[tokens,2,32], (B,B,B), [tokens,2,32], } name='n278'
  %17 = NN.UpdatePagedAttentionKVCache(CacheKind: 'key', Layout: ['seq', 'head', 'dim'], %15, %full_attention_state, %full_attention_layer_id, const(bool[] : False)): // &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]} !read_write<paged_attention_kv_cache> name='n280'
  %18 = NN.UpdatePagedAttentionKVCache(CacheKind: 'value', Layout: ['seq', 'head', 'dim'], %16, %17, %full_attention_layer_id, %full_attention_advance): // &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]} !read_write<paged_attention_kv_cache> name='n281'
  %19 = builtin.fused_region(Pattern: 'attention_epilogue', Region: region @body { %n276 = builtin.var(); %n281 = builtin.var(); %full_attention_layer_id = builtin.var(); %n263 = builtin.var(); %n282 = nn.paged_attention(n276, n281, full_attention_layer_id); %n283 = tensors.repack(n282); %n284_sig = math.sigmoid(n263); %n284 = math.mul(n283, n284_sig); yield n284 }, RoundingContract: 'exact', ScheduleHint: {fusion_kind: 'paged_attention_gate', hidden_size: 4096, layout: ['seq', 'head', 'dim'], scale: 0.0625}, %14, %18, %full_attention_layer_id, %9): // {bf16[tokens,16,256], (B,B,B), [tokens,16,256], } !read<paged_attention_kv_cache> name='n284'
  %20 = Tensors.Reshape(Shape: [tokens, 4096], %19): // {bf16[tokens,4096], (B,B), [tokens,4096], } name='n285'
  %21 = builtin.fused_region(Pattern: 'norm_quant', Region: region @body { %n285 = builtin.var(); %n285_epilogue_nvfp4_q_q = tensors.quantize(n285); yield n285_epilogue_nvfp4_q_q }, RoundingContract: 'exact', ScheduleHint: {encoding: 'nvfp4', fusion_kind: 'quantize_nvfp4', groups_per_cta: 64, per_tensor_scale: False, quant_num_warps: 4}, %20): // bf16[tokens,4096]<nvfp4, row_major> name='n285_epilogue_nvfp4_q'
  %22 = builtin.fused_region(Pattern: 'matmul_epilogue', Region: region @body { %n285_epilogue_nvfp4_q = builtin.var(); %n252 = builtin.var(); %full_attention_hidden = builtin.var(); %full_attention_attention_output = math.matmul(n285_epilogue_nvfp4_q, n252); %full_attention_residual = math.add(full_attention_hidden, full_attention_attention_output); yield full_attention_residual }, RoundingContract: 'exact', ScheduleHint: {fusion_kind: 'nvfp4_projection_epilogue', residual: True, total_width: 2048}, %21, %0, %full_attention_hidden): // {bf16[tokens,2048], (B,B), [tokens,2048], } name='full_attention_residual'
  return (%22, %18)
}
%main = fn(%input_ids: i32[tokens], %gdn_state: &gated_delta_net_state{convolution: bf16<8>[30,1024,3], recurrent: f32<4>[30,32,128,32], gdn_conv_qkv: f32[30,16,8192], gdn_trace_k: f32[30,16,32,128], gdn_trace_delta: f32[30,16,32,128], gdn_trace_decay: f32[30,16,32]}, %paged_state: &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]}, %token_embedding_row: bf16[tokens,2048], %resident_base: U8[13821415424], %cold_mapped_base: U8[253620224], %layer_desc: i64[31,18], %expert_offsets: i64[31,256,2]): // (i32[tokens], &gated_delta_net_state{convolution: bf16<8>[30,1024,3], recurrent: f32<4>[30,32,128,32], gdn_conv_qkv: f32[30,16,8192], gdn_trace_k: f32[30,16,32,128], gdn_trace_delta: f32[30,16,32,128], gdn_trace_decay: f32[30,16,32]}, &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]}, bf16[tokens,2048], U8[13821415424], U8[253620224], i64[31,18], i64[31,256,2]) -> ({f32[1,248168], (B,B), [1,248168], }, {i32[1], (B), [1], }, &gated_delta_net_state{convolution: bf16<8>[30,1024,3], recurrent: f32<4>[30,32,128,32], gdn_conv_qkv: f32[30,16,8192], gdn_trace_k: f32[30,16,32,128], gdn_trace_delta: f32[30,16,32,128], gdn_trace_decay: f32[30,16,32]}, &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]}, {bf16[tokens,10240], (B,B), [tokens,10240], }, {f32[tokens,2048], (B,B), [tokens,2048], })
{
  weights {
    // display grouping only; not an execution schedule
    constant_recipe constant_recipe_0000 // fingerprint=fa4957ffcb49b20458c5aeef1f3f3a2a4feb8d69f7140ebf33c7e1a0676ec419
    {
      %0   = Math.Add(PreOps: {lhs: fusion(value: bf16[2048]) => Tensors.Cast(value, Dtype: 'float32')}, WeightRef(bf16[2048], 'llm.model.norm.weight', Source: 'model-00006-of-00006.safetensors'), const(f32[2048] : splat(1.0))): // f32[2048] name='n2718'
      %1   = Distributed.ShardedView(NewType: f32[2048], (B), [x:1], Partial: , const(f32[2048] : splat(1.0))): // {f32[2048], (B), [2048], } name='n7.reshard.n8.1.0'
      %2   = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.0.input_layernorm.weight', Source: 'model-00001-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_0_input_layernorm_weight.reshard.layer_0_attention.3.0'
      %3   = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %2, %1): // {f32[2048], (B), [2048], } name='layer_0_attention.n47.constant'
      %4   = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.0.post_attention_layernorm.weight', Source: 'model-00001-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_0_post_attention_layernorm_weight.reshard.layer_0_output.1.0'
      %5   = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %4, %1): // {f32[2048], (B), [2048], } name='layer_0_output.n8.constant'
      %6   = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.1.input_layernorm.weight', Source: 'model-00001-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_1_input_layernorm_weight.reshard.layer_1_attention.3.0'
      %7   = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %6, %1): // {f32[2048], (B), [2048], } name='layer_1_attention.n47.constant'
      %8   = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.1.post_attention_layernorm.weight', Source: 'model-00002-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_1_post_attention_layernorm_weight.reshard.layer_1_output.1.0'
      %9   = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %8, %1): // {f32[2048], (B), [2048], } name='layer_1_output.n8.constant'
      %10  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.2.input_layernorm.weight', Source: 'model-00002-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_2_input_layernorm_weight.reshard.layer_2_attention.3.0'
      %11  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %10, %1): // {f32[2048], (B), [2048], } name='layer_2_attention.n47.constant'
      %12  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.2.post_attention_layernorm.weight', Source: 'model-00002-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_2_post_attention_layernorm_weight.reshard.layer_2_output.1.0'
      %13  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %12, %1): // {f32[2048], (B), [2048], } name='layer_2_output.n8.constant'
      %14  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.3.input_layernorm.weight', Source: 'model-00002-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_3_input_layernorm_weight.reshard.layer_3_attention.5.0'
      %15  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %14, %1): // {f32[2048], (B), [2048], } name='layer_3_attention.n257.constant'
      %16  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.3.post_attention_layernorm.weight', Source: 'model-00002-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_3_post_attention_layernorm_weight.reshard.layer_3_output.1.0'
      %17  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %16, %1): // {f32[2048], (B), [2048], } name='layer_3_output.n8.constant'
      %18  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.4.input_layernorm.weight', Source: 'model-00002-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_4_input_layernorm_weight.reshard.layer_4_attention.3.0'
      %19  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %18, %1): // {f32[2048], (B), [2048], } name='layer_4_attention.n47.constant'
      %20  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.4.post_attention_layernorm.weight', Source: 'model-00002-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_4_post_attention_layernorm_weight.reshard.layer_4_output.1.0'
      %21  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %20, %1): // {f32[2048], (B), [2048], } name='layer_4_output.n8.constant'
      %22  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.5.input_layernorm.weight', Source: 'model-00002-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_5_input_layernorm_weight.reshard.layer_5_attention.3.0'
      %23  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %22, %1): // {f32[2048], (B), [2048], } name='layer_5_attention.n47.constant'
      %24  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.5.post_attention_layernorm.weight', Source: 'model-00002-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_5_post_attention_layernorm_weight.reshard.layer_5_output.1.0'
      %25  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %24, %1): // {f32[2048], (B), [2048], } name='layer_5_output.n8.constant'
      %26  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.6.input_layernorm.weight', Source: 'model-00002-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_6_input_layernorm_weight.reshard.layer_6_attention.3.0'
      %27  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %26, %1): // {f32[2048], (B), [2048], } name='layer_6_attention.n47.constant'
      %28  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.6.post_attention_layernorm.weight', Source: 'model-00003-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_6_post_attention_layernorm_weight.reshard.layer_6_output.1.0'
      %29  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %28, %1): // {f32[2048], (B), [2048], } name='layer_6_output.n8.constant'
      %30  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.7.input_layernorm.weight', Source: 'model-00003-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_7_input_layernorm_weight.reshard.layer_7_attention.5.0'
      %31  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %30, %1): // {f32[2048], (B), [2048], } name='layer_7_attention.n257.constant'
      %32  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.7.post_attention_layernorm.weight', Source: 'model-00003-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_7_post_attention_layernorm_weight.reshard.layer_7_output.1.0'
      %33  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %32, %1): // {f32[2048], (B), [2048], } name='layer_7_output.n30.constant'
      %34  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.8.input_layernorm.weight', Source: 'model-00003-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_8_input_layernorm_weight.reshard.layer_8_attention.3.0'
      %35  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %34, %1): // {f32[2048], (B), [2048], } name='layer_8_attention.n47.constant'
      %36  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.8.post_attention_layernorm.weight', Source: 'model-00003-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_8_post_attention_layernorm_weight.reshard.layer_8_output.1.0'
      %37  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %36, %1): // {f32[2048], (B), [2048], } name='layer_8_output.n8.constant'
      %38  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.9.input_layernorm.weight', Source: 'model-00003-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_9_input_layernorm_weight.reshard.layer_9_attention.3.0'
      %39  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %38, %1): // {f32[2048], (B), [2048], } name='layer_9_attention.n47.constant'
      %40  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.9.post_attention_layernorm.weight', Source: 'model-00003-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_9_post_attention_layernorm_weight.reshard.layer_9_output.1.0'
      %41  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %40, %1): // {f32[2048], (B), [2048], } name='layer_9_output.n30.constant'
      %42  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.10.input_layernorm.weight', Source: 'model-00002-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_10_input_layernorm_weight.reshard.layer_10_attention.3.0'
      %43  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %42, %1): // {f32[2048], (B), [2048], } name='layer_10_attention.n47.constant'
      %44  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.10.post_attention_layernorm.weight', Source: 'model-00002-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_10_post_attention_layernorm_weight.reshard.layer_10_output.1.0'
      %45  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %44, %1): // {f32[2048], (B), [2048], } name='layer_10_output.n30.constant'
      %46  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.11.input_layernorm.weight', Source: 'model-00002-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_11_input_layernorm_weight.reshard.layer_11_attention.5.0'
      %47  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %46, %1): // {f32[2048], (B), [2048], } name='layer_11_attention.n257.constant'
      %48  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.11.post_attention_layernorm.weight', Source: 'model-00002-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_11_post_attention_layernorm_weight.reshard.layer_11_output.1.0'
      %49  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %48, %1): // {f32[2048], (B), [2048], } name='layer_11_output.n8.constant'
      %50  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.12.input_layernorm.weight', Source: 'model-00002-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_12_input_layernorm_weight.reshard.layer_12_attention.3.0'
      %51  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %50, %1): // {f32[2048], (B), [2048], } name='layer_12_attention.n47.constant'
      %52  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.12.post_attention_layernorm.weight', Source: 'model-00002-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_12_post_attention_layernorm_weight.reshard.layer_12_output.1.0'
      %53  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %52, %1): // {f32[2048], (B), [2048], } name='layer_12_output.n8.constant'
      %54  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.13.input_layernorm.weight', Source: 'model-00003-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_13_input_layernorm_weight.reshard.layer_13_attention.3.0'
      %55  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %54, %1): // {f32[2048], (B), [2048], } name='layer_13_attention.n47.constant'
      %56  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.13.post_attention_layernorm.weight', Source: 'model-00003-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_13_post_attention_layernorm_weight.reshard.layer_13_output.1.0'
      %57  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %56, %1): // {f32[2048], (B), [2048], } name='layer_13_output.n8.constant'
      %58  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.14.input_layernorm.weight', Source: 'model-00003-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_14_input_layernorm_weight.reshard.layer_14_attention.3.0'
      %59  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %58, %1): // {f32[2048], (B), [2048], } name='layer_14_attention.n47.constant'
      %60  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.14.post_attention_layernorm.weight', Source: 'model-00003-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_14_post_attention_layernorm_weight.reshard.layer_14_output.1.0'
      %61  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %60, %1): // {f32[2048], (B), [2048], } name='layer_14_output.n30.constant'
      %62  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.15.input_layernorm.weight', Source: 'model-00003-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_15_input_layernorm_weight.reshard.layer_15_attention.5.0'
      %63  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %62, %1): // {f32[2048], (B), [2048], } name='layer_15_attention.n257.constant'
      %64  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.15.post_attention_layernorm.weight', Source: 'model-00003-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_15_post_attention_layernorm_weight.reshard.layer_15_output.1.0'
      %65  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %64, %1): // {f32[2048], (B), [2048], } name='layer_15_output.n30.constant'
      %66  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.16.input_layernorm.weight', Source: 'model-00003-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_16_input_layernorm_weight.reshard.layer_16_attention.3.0'
      %67  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %66, %1): // {f32[2048], (B), [2048], } name='layer_16_attention.n47.constant'
      %68  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.16.post_attention_layernorm.weight', Source: 'model-00003-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_16_post_attention_layernorm_weight.reshard.layer_16_output.1.0'
      %69  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %68, %1): // {f32[2048], (B), [2048], } name='layer_16_output.n30.constant'
      %70  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.17.input_layernorm.weight', Source: 'model-00003-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_17_input_layernorm_weight.reshard.layer_17_attention.3.0'
      %71  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %70, %1): // {f32[2048], (B), [2048], } name='layer_17_attention.n47.constant'
      %72  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.17.post_attention_layernorm.weight', Source: 'model-00003-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_17_post_attention_layernorm_weight.reshard.layer_17_output.1.0'
      %73  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %72, %1): // {f32[2048], (B), [2048], } name='layer_17_output.n30.constant'
      %74  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.18.input_layernorm.weight', Source: 'model-00003-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_18_input_layernorm_weight.reshard.layer_18_attention.3.0'
      %75  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %74, %1): // {f32[2048], (B), [2048], } name='layer_18_attention.n47.constant'
      %76  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.18.post_attention_layernorm.weight', Source: 'model-00003-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_18_post_attention_layernorm_weight.reshard.layer_18_output.1.0'
      %77  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %76, %1): // {f32[2048], (B), [2048], } name='layer_18_output.n30.constant'
      %78  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.19.input_layernorm.weight', Source: 'model-00003-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_19_input_layernorm_weight.reshard.layer_19_attention.5.0'
      %79  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %78, %1): // {f32[2048], (B), [2048], } name='layer_19_attention.n257.constant'
      %80  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.19.post_attention_layernorm.weight', Source: 'model-00004-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_19_post_attention_layernorm_weight.reshard.layer_19_output.1.0'
      %81  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %80, %1): // {f32[2048], (B), [2048], } name='layer_19_output.n8.constant'
      %82  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.20.input_layernorm.weight', Source: 'model-00004-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_20_input_layernorm_weight.reshard.layer_20_attention.3.0'
      %83  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %82, %1): // {f32[2048], (B), [2048], } name='layer_20_attention.n47.constant'
      %84  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.20.post_attention_layernorm.weight', Source: 'model-00004-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_20_post_attention_layernorm_weight.reshard.layer_20_output.1.0'
      %85  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %84, %1): // {f32[2048], (B), [2048], } name='layer_20_output.n30.constant'
      %86  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.21.input_layernorm.weight', Source: 'model-00004-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_21_input_layernorm_weight.reshard.layer_21_attention.3.0'
      %87  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %86, %1): // {f32[2048], (B), [2048], } name='layer_21_attention.n47.constant'
      %88  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.21.post_attention_layernorm.weight', Source: 'model-00004-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_21_post_attention_layernorm_weight.reshard.layer_21_output.1.0'
      %89  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %88, %1): // {f32[2048], (B), [2048], } name='layer_21_output.n8.constant'
      %90  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.22.input_layernorm.weight', Source: 'model-00004-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_22_input_layernorm_weight.reshard.layer_22_attention.3.0'
      %91  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %90, %1): // {f32[2048], (B), [2048], } name='layer_22_attention.n47.constant'
      %92  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.22.post_attention_layernorm.weight', Source: 'model-00004-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_22_post_attention_layernorm_weight.reshard.layer_22_output.1.0'
      %93  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %92, %1): // {f32[2048], (B), [2048], } name='layer_22_output.n8.constant'
      %94  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.23.input_layernorm.weight', Source: 'model-00004-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_23_input_layernorm_weight.reshard.layer_23_attention.5.0'
      %95  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %94, %1): // {f32[2048], (B), [2048], } name='layer_23_attention.n257.constant'
      %96  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.23.post_attention_layernorm.weight', Source: 'model-00004-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_23_post_attention_layernorm_weight.reshard.layer_23_output.1.0'
      %97  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %96, %1): // {f32[2048], (B), [2048], } name='layer_23_output.n8.constant'
      %98  = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.24.input_layernorm.weight', Source: 'model-00004-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_24_input_layernorm_weight.reshard.layer_24_attention.3.0'
      %99  = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %98, %1): // {f32[2048], (B), [2048], } name='layer_24_attention.n47.constant'
      %100 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.24.post_attention_layernorm.weight', Source: 'model-00004-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_24_post_attention_layernorm_weight.reshard.layer_24_output.1.0'
      %101 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %100, %1): // {f32[2048], (B), [2048], } name='layer_24_output.n8.constant'
      %102 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.25.input_layernorm.weight', Source: 'model-00004-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_25_input_layernorm_weight.reshard.layer_25_attention.3.0'
      %103 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %102, %1): // {f32[2048], (B), [2048], } name='layer_25_attention.n47.constant'
      %104 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.25.post_attention_layernorm.weight', Source: 'model-00004-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_25_post_attention_layernorm_weight.reshard.layer_25_output.1.0'
      %105 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %104, %1): // {f32[2048], (B), [2048], } name='layer_25_output.n8.constant'
      %106 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.26.input_layernorm.weight', Source: 'model-00004-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_26_input_layernorm_weight.reshard.layer_26_attention.3.0'
      %107 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %106, %1): // {f32[2048], (B), [2048], } name='layer_26_attention.n47.constant'
      %108 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.26.post_attention_layernorm.weight', Source: 'model-00004-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_26_post_attention_layernorm_weight.reshard.layer_26_output.1.0'
      %109 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %108, %1): // {f32[2048], (B), [2048], } name='layer_26_output.n8.constant'
      %110 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.27.input_layernorm.weight', Source: 'model-00004-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_27_input_layernorm_weight.reshard.layer_27_attention.5.0'
      %111 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %110, %1): // {f32[2048], (B), [2048], } name='layer_27_attention.n257.constant'
      %112 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.27.post_attention_layernorm.weight', Source: 'model-00004-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_27_post_attention_layernorm_weight.reshard.layer_27_output.1.0'
      %113 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %112, %1): // {f32[2048], (B), [2048], } name='layer_27_output.n8.constant'
      %114 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.28.input_layernorm.weight', Source: 'model-00004-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_28_input_layernorm_weight.reshard.layer_28_attention.3.0'
      %115 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %114, %1): // {f32[2048], (B), [2048], } name='layer_28_attention.n47.constant'
      %116 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.28.post_attention_layernorm.weight', Source: 'model-00005-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_28_post_attention_layernorm_weight.reshard.layer_28_output.1.0'
      %117 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %116, %1): // {f32[2048], (B), [2048], } name='layer_28_output.n8.constant'
      %118 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.29.input_layernorm.weight', Source: 'model-00005-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_29_input_layernorm_weight.reshard.layer_29_attention.3.0'
      %119 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %118, %1): // {f32[2048], (B), [2048], } name='layer_29_attention.n47.constant'
      %120 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.29.post_attention_layernorm.weight', Source: 'model-00005-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_29_post_attention_layernorm_weight.reshard.layer_29_output.1.0'
      %121 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %120, %1): // {f32[2048], (B), [2048], } name='layer_29_output.n8.constant'
      %122 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.30.input_layernorm.weight', Source: 'model-00005-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_30_input_layernorm_weight.reshard.layer_30_attention.3.0'
      %123 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %122, %1): // {f32[2048], (B), [2048], } name='layer_30_attention.n47.constant'
      %124 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.30.post_attention_layernorm.weight', Source: 'model-00005-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_30_post_attention_layernorm_weight.reshard.layer_30_output.1.0'
      %125 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %124, %1): // {f32[2048], (B), [2048], } name='layer_30_output.n8.constant'
      %126 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.31.input_layernorm.weight', Source: 'model-00005-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_31_input_layernorm_weight.reshard.layer_31_attention.5.0'
      %127 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %126, %1): // {f32[2048], (B), [2048], } name='layer_31_attention.n257.constant'
      %128 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.31.post_attention_layernorm.weight', Source: 'model-00005-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_31_post_attention_layernorm_weight.reshard.layer_31_output.1.0'
      %129 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %128, %1): // {f32[2048], (B), [2048], } name='layer_31_output.n8.constant'
      %130 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.32.input_layernorm.weight', Source: 'model-00005-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_32_input_layernorm_weight.reshard.layer_32_attention.3.0'
      %131 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %130, %1): // {f32[2048], (B), [2048], } name='layer_32_attention.n47.constant'
      %132 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.32.post_attention_layernorm.weight', Source: 'model-00005-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_32_post_attention_layernorm_weight.reshard.layer_32_output.1.0'
      %133 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %132, %1): // {f32[2048], (B), [2048], } name='layer_32_output.n8.constant'
      %134 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.33.input_layernorm.weight', Source: 'model-00005-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_33_input_layernorm_weight.reshard.layer_33_attention.3.0'
      %135 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %134, %1): // {f32[2048], (B), [2048], } name='layer_33_attention.n47.constant'
      %136 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.33.post_attention_layernorm.weight', Source: 'model-00005-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_33_post_attention_layernorm_weight.reshard.layer_33_output.1.0'
      %137 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %136, %1): // {f32[2048], (B), [2048], } name='layer_33_output.n8.constant'
      %138 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.34.input_layernorm.weight', Source: 'model-00005-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_34_input_layernorm_weight.reshard.layer_34_attention.3.0'
      %139 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %138, %1): // {f32[2048], (B), [2048], } name='layer_34_attention.n47.constant'
      %140 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.34.post_attention_layernorm.weight', Source: 'model-00005-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_34_post_attention_layernorm_weight.reshard.layer_34_output.1.0'
      %141 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %140, %1): // {f32[2048], (B), [2048], } name='layer_34_output.n8.constant'
      %142 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.35.input_layernorm.weight', Source: 'model-00005-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_35_input_layernorm_weight.reshard.layer_35_attention.5.0'
      %143 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %142, %1): // {f32[2048], (B), [2048], } name='layer_35_attention.n257.constant'
      %144 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.35.post_attention_layernorm.weight', Source: 'model-00005-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_35_post_attention_layernorm_weight.reshard.layer_35_output.1.0'
      %145 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %144, %1): // {f32[2048], (B), [2048], } name='layer_35_output.n8.constant'
      %146 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.36.input_layernorm.weight', Source: 'model-00005-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_36_input_layernorm_weight.reshard.layer_36_attention.3.0'
      %147 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %146, %1): // {f32[2048], (B), [2048], } name='layer_36_attention.n47.constant'
      %148 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.36.post_attention_layernorm.weight', Source: 'model-00005-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_36_post_attention_layernorm_weight.reshard.layer_36_output.1.0'
      %149 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %148, %1): // {f32[2048], (B), [2048], } name='layer_36_output.n8.constant'
      %150 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.37.input_layernorm.weight', Source: 'model-00006-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_37_input_layernorm_weight.reshard.layer_37_attention.3.0'
      %151 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %150, %1): // {f32[2048], (B), [2048], } name='layer_37_attention.n47.constant'
      %152 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.37.post_attention_layernorm.weight', Source: 'model-00006-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_37_post_attention_layernorm_weight.reshard.layer_37_output.1.0'
      %153 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %152, %1): // {f32[2048], (B), [2048], } name='layer_37_output.n8.constant'
      %154 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.38.input_layernorm.weight', Source: 'model-00006-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_38_input_layernorm_weight.reshard.layer_38_attention.3.0'
      %155 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %154, %1): // {f32[2048], (B), [2048], } name='layer_38_attention.n47.constant'
      %156 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.38.post_attention_layernorm.weight', Source: 'model-00006-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_38_post_attention_layernorm_weight.reshard.layer_38_output.1.0'
      %157 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %156, %1): // {f32[2048], (B), [2048], } name='layer_38_output.n8.constant'
      %158 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.39.input_layernorm.weight', Source: 'model-00006-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_39_input_layernorm_weight.reshard.layer_39_attention.5.0'
      %159 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %158, %1): // {f32[2048], (B), [2048], } name='layer_39_attention.n257.constant'
      %160 = Distributed.ShardedView(NewType: bf16[2048], (B), [x:1], Partial: , WeightRef(bf16[2048], 'llm.model.layers.39.post_attention_layernorm.weight', Source: 'model-00006-of-00006.safetensors')): // {bf16[2048], (B), [2048], } name='w_llm_model_layers_39_post_attention_layernorm_weight.reshard.layer_39_output.1.0'
      %161 = Math.Add(PreOps: {lhs: fusion(value: bf16[2048], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %160, %1): // {f32[2048], (B), [2048], } name='layer_39_output.n8.constant'
      yield (%0, %3, %5, %7, %9, %11, %13, %15, %17, %19, %21, %23, %25, %27, %29, %31, %33, %35, %37, %39, %41, %43, %45, %47, %49, %51, %53, %55, %57, %59, %61, %63, %65, %67, %69, %71, %73, %75, %77, %79, %81, %83, %85, %87, %89, %91, %93, %95, %97, %99, %101, %103, %105, %107, %109, %111, %113, %115, %117, %119, %121, %123, %125, %127, %129, %131, %133, %135, %137, %139, %141, %143, %145, %147, %149, %151, %153, %155, %157, %159, %161)
    }
    constant_recipe constant_recipe_0001 // fingerprint=a5e3a7bbb257d37fd501149a97643e59fb54a1819466077172a6de27234db418
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.0.mlp.gate.weight', Source: 'model-00001-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0002 // fingerprint=f414f413537e10c3623f30517a43718549bace2bfead51f52c63e23dcce6c6cb
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.0.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00001-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0003 // fingerprint=b24fb9f923aaf57b1e34eb2abae7c1e1bda6291993248bf1bd3f1458c440b801
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.0.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00001-of-00006.safetensors')): // U8[2048,32] name='n54'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n54_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0004 // fingerprint=fed9099b6bf6d96f5ee73ee36dc14f7be5133c689b4cee6df7aeaae10b1c1733
    {
      %0   = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.0.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00001-of-00006.safetensors')): // f32[1,1] name='n55'
      %1   = Math.Div(const(f32[1,1] : splat(1.0)), %0): // f32[1,1] name='n57'
      %2   = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.0.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00001-of-00006.safetensors')): // f32[1,1] name='n78'
      %3   = Math.Div(const(f32[1,1] : splat(1.0)), %2): // f32[1,1] name='n80'
      %4   = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.0.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00001-of-00006.safetensors')): // f32[1,1] name='n82'
      %5   = Math.Div(const(f32[1,1] : splat(1.0)), %4): // f32[1,1] name='n84'
      %6   = Tensors.Reshape(Shape: [1], %3): // f32[1] name='n88'
      %7   = Tensors.BroadcastTo(Shape: [512], %6): // f32[512] name='n89'
      %8   = Tensors.Reshape(Shape: [1], %5): // f32[1] name='n90'
      %9   = Tensors.BroadcastTo(Shape: [512], %8): // f32[512] name='n91'
      %10  = Tensors.Concat(Axis: 0, %7, %9): // f32[1024] name='n92'
      %11  = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.1.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n121'
      %12  = Math.Div(const(f32[1,1] : splat(1.0)), %11): // f32[1,1] name='n123'
      %13  = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.1.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n144'
      %14  = Math.Div(const(f32[1,1] : splat(1.0)), %13): // f32[1,1] name='n146'
      %15  = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.1.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n148'
      %16  = Math.Div(const(f32[1,1] : splat(1.0)), %15): // f32[1,1] name='n150'
      %17  = Tensors.Reshape(Shape: [1], %14): // f32[1] name='n154'
      %18  = Tensors.BroadcastTo(Shape: [512], %17): // f32[512] name='n155'
      %19  = Tensors.Reshape(Shape: [1], %16): // f32[1] name='n156'
      %20  = Tensors.BroadcastTo(Shape: [512], %19): // f32[512] name='n157'
      %21  = Tensors.Concat(Axis: 0, %18, %20): // f32[1024] name='n158'
      %22  = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.2.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n187'
      %23  = Math.Div(const(f32[1,1] : splat(1.0)), %22): // f32[1,1] name='n189'
      %24  = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.2.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n210'
      %25  = Math.Div(const(f32[1,1] : splat(1.0)), %24): // f32[1,1] name='n212'
      %26  = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.2.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n214'
      %27  = Math.Div(const(f32[1,1] : splat(1.0)), %26): // f32[1,1] name='n216'
      %28  = Tensors.Reshape(Shape: [1], %25): // f32[1] name='n220'
      %29  = Tensors.BroadcastTo(Shape: [512], %28): // f32[512] name='n221'
      %30  = Tensors.Reshape(Shape: [1], %27): // f32[1] name='n222'
      %31  = Tensors.BroadcastTo(Shape: [512], %30): // f32[512] name='n223'
      %32  = Tensors.Concat(Axis: 0, %29, %31): // f32[1024] name='n224'
      %33  = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.3.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n287'
      %34  = Math.Div(const(f32[1,1] : splat(1.0)), %33): // f32[1,1] name='n289'
      %35  = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.3.self_attn.o_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n291'
      %36  = Math.Div(const(f32[1,1] : splat(1.0)), %35): // f32[1,1] name='n293'
      %37  = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.3.self_attn.q_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n295'
      %38  = Math.Div(const(f32[1,1] : splat(1.0)), %37): // f32[1,1] name='n297'
      %39  = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.3.self_attn.k_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n299'
      %40  = Math.Div(const(f32[1,1] : splat(1.0)), %39): // f32[1,1] name='n301'
      %41  = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.3.self_attn.v_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n303'
      %42  = Math.Div(const(f32[1,1] : splat(1.0)), %41): // f32[1,1] name='n305'
      %43  = Tensors.BroadcastTo(Shape: [8192, 1], %38): // f32[8192,1] name='n319'
      %44  = Tensors.BroadcastTo(Shape: [512, 1], %40): // f32[512,1] name='n320'
      %45  = Tensors.BroadcastTo(Shape: [512, 1], %42): // f32[512,1] name='n321'
      %46  = Tensors.Reshape(Shape: [16, 2, 256, 1], %43): // f32[16,2,256,1] name='n322'
      %47  = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %46): // f32[16,1,256,1] name='n323'
      %48  = Tensors.Reshape(Shape: [4096, 1], %47): // f32[4096,1] name='n324'
      %49  = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %46): // f32[16,1,256,1] name='n325'
      %50  = Tensors.Reshape(Shape: [4096, 1], %49): // f32[4096,1] name='n326'
      %51  = Tensors.Concat(Axis: 0, %48, %44, %45, %50): // f32[9216,1] name='n327'
      %52  = Tensors.Reshape(Shape: [9216], %51): // f32[9216] name='n328'
      %53  = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.3.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n330'
      %54  = Math.Div(const(f32[1,1] : splat(1.0)), %53): // f32[1,1] name='n332'
      %55  = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.3.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n334'
      %56  = Math.Div(const(f32[1,1] : splat(1.0)), %55): // f32[1,1] name='n336'
      %57  = Tensors.Reshape(Shape: [1], %54): // f32[1] name='n340'
      %58  = Tensors.BroadcastTo(Shape: [512], %57): // f32[512] name='n341'
      %59  = Tensors.Reshape(Shape: [1], %56): // f32[1] name='n342'
      %60  = Tensors.BroadcastTo(Shape: [512], %59): // f32[512] name='n343'
      %61  = Tensors.Concat(Axis: 0, %58, %60): // f32[1024] name='n344'
      %62  = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.4.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n376'
      %63  = Math.Div(const(f32[1,1] : splat(1.0)), %62): // f32[1,1] name='n378'
      %64  = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.4.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n399'
      %65  = Math.Div(const(f32[1,1] : splat(1.0)), %64): // f32[1,1] name='n401'
      %66  = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.4.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n403'
      %67  = Math.Div(const(f32[1,1] : splat(1.0)), %66): // f32[1,1] name='n405'
      %68  = Tensors.Reshape(Shape: [1], %65): // f32[1] name='n409'
      %69  = Tensors.BroadcastTo(Shape: [512], %68): // f32[512] name='n410'
      %70  = Tensors.Reshape(Shape: [1], %67): // f32[1] name='n411'
      %71  = Tensors.BroadcastTo(Shape: [512], %70): // f32[512] name='n412'
      %72  = Tensors.Concat(Axis: 0, %69, %71): // f32[1024] name='n413'
      %73  = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.5.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n442'
      %74  = Math.Div(const(f32[1,1] : splat(1.0)), %73): // f32[1,1] name='n444'
      %75  = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.5.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n465'
      %76  = Math.Div(const(f32[1,1] : splat(1.0)), %75): // f32[1,1] name='n467'
      %77  = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.5.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n469'
      %78  = Math.Div(const(f32[1,1] : splat(1.0)), %77): // f32[1,1] name='n471'
      %79  = Tensors.Reshape(Shape: [1], %76): // f32[1] name='n475'
      %80  = Tensors.BroadcastTo(Shape: [512], %79): // f32[512] name='n476'
      %81  = Tensors.Reshape(Shape: [1], %78): // f32[1] name='n477'
      %82  = Tensors.BroadcastTo(Shape: [512], %81): // f32[512] name='n478'
      %83  = Tensors.Concat(Axis: 0, %80, %82): // f32[1024] name='n479'
      %84  = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.6.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n508'
      %85  = Math.Div(const(f32[1,1] : splat(1.0)), %84): // f32[1,1] name='n510'
      %86  = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.6.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n531'
      %87  = Math.Div(const(f32[1,1] : splat(1.0)), %86): // f32[1,1] name='n533'
      %88  = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.6.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n535'
      %89  = Math.Div(const(f32[1,1] : splat(1.0)), %88): // f32[1,1] name='n537'
      %90  = Tensors.Reshape(Shape: [1], %87): // f32[1] name='n541'
      %91  = Tensors.BroadcastTo(Shape: [512], %90): // f32[512] name='n542'
      %92  = Tensors.Reshape(Shape: [1], %89): // f32[1] name='n543'
      %93  = Tensors.BroadcastTo(Shape: [512], %92): // f32[512] name='n544'
      %94  = Tensors.Concat(Axis: 0, %91, %93): // f32[1024] name='n545'
      %95  = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.7.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n574'
      %96  = Math.Div(const(f32[1,1] : splat(1.0)), %95): // f32[1,1] name='n576'
      %97  = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.7.self_attn.o_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n578'
      %98  = Math.Div(const(f32[1,1] : splat(1.0)), %97): // f32[1,1] name='n580'
      %99  = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.7.self_attn.q_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n582'
      %100 = Math.Div(const(f32[1,1] : splat(1.0)), %99): // f32[1,1] name='n584'
      %101 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.7.self_attn.k_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n586'
      %102 = Math.Div(const(f32[1,1] : splat(1.0)), %101): // f32[1,1] name='n588'
      %103 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.7.self_attn.v_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n590'
      %104 = Math.Div(const(f32[1,1] : splat(1.0)), %103): // f32[1,1] name='n592'
      %105 = Tensors.BroadcastTo(Shape: [8192, 1], %100): // f32[8192,1] name='n606'
      %106 = Tensors.BroadcastTo(Shape: [512, 1], %102): // f32[512,1] name='n607'
      %107 = Tensors.BroadcastTo(Shape: [512, 1], %104): // f32[512,1] name='n608'
      %108 = Tensors.Reshape(Shape: [16, 2, 256, 1], %105): // f32[16,2,256,1] name='n609'
      %109 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %108): // f32[16,1,256,1] name='n610'
      %110 = Tensors.Reshape(Shape: [4096, 1], %109): // f32[4096,1] name='n611'
      %111 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %108): // f32[16,1,256,1] name='n612'
      %112 = Tensors.Reshape(Shape: [4096, 1], %111): // f32[4096,1] name='n613'
      %113 = Tensors.Concat(Axis: 0, %110, %106, %107, %112): // f32[9216,1] name='n614'
      %114 = Tensors.Reshape(Shape: [9216], %113): // f32[9216] name='n615'
      %115 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.7.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n617'
      %116 = Math.Div(const(f32[1,1] : splat(1.0)), %115): // f32[1,1] name='n619'
      %117 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.7.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n621'
      %118 = Math.Div(const(f32[1,1] : splat(1.0)), %117): // f32[1,1] name='n623'
      %119 = Tensors.Reshape(Shape: [1], %116): // f32[1] name='n627'
      %120 = Tensors.BroadcastTo(Shape: [512], %119): // f32[512] name='n628'
      %121 = Tensors.Reshape(Shape: [1], %118): // f32[1] name='n629'
      %122 = Tensors.BroadcastTo(Shape: [512], %121): // f32[512] name='n630'
      %123 = Tensors.Concat(Axis: 0, %120, %122): // f32[1024] name='n631'
      %124 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.8.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n636'
      %125 = Math.Div(const(f32[1,1] : splat(1.0)), %124): // f32[1,1] name='n638'
      %126 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.8.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n659'
      %127 = Math.Div(const(f32[1,1] : splat(1.0)), %126): // f32[1,1] name='n661'
      %128 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.8.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n663'
      %129 = Math.Div(const(f32[1,1] : splat(1.0)), %128): // f32[1,1] name='n665'
      %130 = Tensors.Reshape(Shape: [1], %127): // f32[1] name='n669'
      %131 = Tensors.BroadcastTo(Shape: [512], %130): // f32[512] name='n670'
      %132 = Tensors.Reshape(Shape: [1], %129): // f32[1] name='n671'
      %133 = Tensors.BroadcastTo(Shape: [512], %132): // f32[512] name='n672'
      %134 = Tensors.Concat(Axis: 0, %131, %133): // f32[1024] name='n673'
      %135 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.9.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n702'
      %136 = Math.Div(const(f32[1,1] : splat(1.0)), %135): // f32[1,1] name='n704'
      %137 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.9.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n725'
      %138 = Math.Div(const(f32[1,1] : splat(1.0)), %137): // f32[1,1] name='n727'
      %139 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.9.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n729'
      %140 = Math.Div(const(f32[1,1] : splat(1.0)), %139): // f32[1,1] name='n731'
      %141 = Tensors.Reshape(Shape: [1], %138): // f32[1] name='n735'
      %142 = Tensors.BroadcastTo(Shape: [512], %141): // f32[512] name='n736'
      %143 = Tensors.Reshape(Shape: [1], %140): // f32[1] name='n737'
      %144 = Tensors.BroadcastTo(Shape: [512], %143): // f32[512] name='n738'
      %145 = Tensors.Concat(Axis: 0, %142, %144): // f32[1024] name='n739'
      %146 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.10.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n741'
      %147 = Math.Div(const(f32[1,1] : splat(1.0)), %146): // f32[1,1] name='n743'
      %148 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.10.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n764'
      %149 = Math.Div(const(f32[1,1] : splat(1.0)), %148): // f32[1,1] name='n766'
      %150 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.10.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n768'
      %151 = Math.Div(const(f32[1,1] : splat(1.0)), %150): // f32[1,1] name='n770'
      %152 = Tensors.Reshape(Shape: [1], %149): // f32[1] name='n774'
      %153 = Tensors.BroadcastTo(Shape: [512], %152): // f32[512] name='n775'
      %154 = Tensors.Reshape(Shape: [1], %151): // f32[1] name='n776'
      %155 = Tensors.BroadcastTo(Shape: [512], %154): // f32[512] name='n777'
      %156 = Tensors.Concat(Axis: 0, %153, %155): // f32[1024] name='n778'
      %157 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.11.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n780'
      %158 = Math.Div(const(f32[1,1] : splat(1.0)), %157): // f32[1,1] name='n782'
      %159 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.11.self_attn.o_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n784'
      %160 = Math.Div(const(f32[1,1] : splat(1.0)), %159): // f32[1,1] name='n786'
      %161 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.11.self_attn.q_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n788'
      %162 = Math.Div(const(f32[1,1] : splat(1.0)), %161): // f32[1,1] name='n790'
      %163 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.11.self_attn.k_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n792'
      %164 = Math.Div(const(f32[1,1] : splat(1.0)), %163): // f32[1,1] name='n794'
      %165 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.11.self_attn.v_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n796'
      %166 = Math.Div(const(f32[1,1] : splat(1.0)), %165): // f32[1,1] name='n798'
      %167 = Tensors.BroadcastTo(Shape: [8192, 1], %162): // f32[8192,1] name='n812'
      %168 = Tensors.BroadcastTo(Shape: [512, 1], %164): // f32[512,1] name='n813'
      %169 = Tensors.BroadcastTo(Shape: [512, 1], %166): // f32[512,1] name='n814'
      %170 = Tensors.Reshape(Shape: [16, 2, 256, 1], %167): // f32[16,2,256,1] name='n815'
      %171 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %170): // f32[16,1,256,1] name='n816'
      %172 = Tensors.Reshape(Shape: [4096, 1], %171): // f32[4096,1] name='n817'
      %173 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %170): // f32[16,1,256,1] name='n818'
      %174 = Tensors.Reshape(Shape: [4096, 1], %173): // f32[4096,1] name='n819'
      %175 = Tensors.Concat(Axis: 0, %172, %168, %169, %174): // f32[9216,1] name='n820'
      %176 = Tensors.Reshape(Shape: [9216], %175): // f32[9216] name='n821'
      %177 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.11.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n823'
      %178 = Math.Div(const(f32[1,1] : splat(1.0)), %177): // f32[1,1] name='n825'
      %179 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.11.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n827'
      %180 = Math.Div(const(f32[1,1] : splat(1.0)), %179): // f32[1,1] name='n829'
      %181 = Tensors.Reshape(Shape: [1], %178): // f32[1] name='n833'
      %182 = Tensors.BroadcastTo(Shape: [512], %181): // f32[512] name='n834'
      %183 = Tensors.Reshape(Shape: [1], %180): // f32[1] name='n835'
      %184 = Tensors.BroadcastTo(Shape: [512], %183): // f32[512] name='n836'
      %185 = Tensors.Concat(Axis: 0, %182, %184): // f32[1024] name='n837'
      %186 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.12.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n869'
      %187 = Math.Div(const(f32[1,1] : splat(1.0)), %186): // f32[1,1] name='n871'
      %188 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.12.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n892'
      %189 = Math.Div(const(f32[1,1] : splat(1.0)), %188): // f32[1,1] name='n894'
      %190 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.12.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00002-of-00006.safetensors')): // f32[1,1] name='n896'
      %191 = Math.Div(const(f32[1,1] : splat(1.0)), %190): // f32[1,1] name='n898'
      %192 = Tensors.Reshape(Shape: [1], %189): // f32[1] name='n902'
      %193 = Tensors.BroadcastTo(Shape: [512], %192): // f32[512] name='n903'
      %194 = Tensors.Reshape(Shape: [1], %191): // f32[1] name='n904'
      %195 = Tensors.BroadcastTo(Shape: [512], %194): // f32[512] name='n905'
      %196 = Tensors.Concat(Axis: 0, %193, %195): // f32[1024] name='n906'
      %197 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.13.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n935'
      %198 = Math.Div(const(f32[1,1] : splat(1.0)), %197): // f32[1,1] name='n937'
      %199 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.13.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n958'
      %200 = Math.Div(const(f32[1,1] : splat(1.0)), %199): // f32[1,1] name='n960'
      %201 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.13.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n962'
      %202 = Math.Div(const(f32[1,1] : splat(1.0)), %201): // f32[1,1] name='n964'
      %203 = Tensors.Reshape(Shape: [1], %200): // f32[1] name='n968'
      %204 = Tensors.BroadcastTo(Shape: [512], %203): // f32[512] name='n969'
      %205 = Tensors.Reshape(Shape: [1], %202): // f32[1] name='n970'
      %206 = Tensors.BroadcastTo(Shape: [512], %205): // f32[512] name='n971'
      %207 = Tensors.Concat(Axis: 0, %204, %206): // f32[1024] name='n972'
      %208 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.14.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n1001'
      %209 = Math.Div(const(f32[1,1] : splat(1.0)), %208): // f32[1,1] name='n1003'
      %210 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.14.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n1024'
      %211 = Math.Div(const(f32[1,1] : splat(1.0)), %210): // f32[1,1] name='n1026'
      %212 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.14.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n1028'
      %213 = Math.Div(const(f32[1,1] : splat(1.0)), %212): // f32[1,1] name='n1030'
      %214 = Tensors.Reshape(Shape: [1], %211): // f32[1] name='n1034'
      %215 = Tensors.BroadcastTo(Shape: [512], %214): // f32[512] name='n1035'
      %216 = Tensors.Reshape(Shape: [1], %213): // f32[1] name='n1036'
      %217 = Tensors.BroadcastTo(Shape: [512], %216): // f32[512] name='n1037'
      %218 = Tensors.Concat(Axis: 0, %215, %217): // f32[1024] name='n1038'
      %219 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.15.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n1040'
      %220 = Math.Div(const(f32[1,1] : splat(1.0)), %219): // f32[1,1] name='n1042'
      %221 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.15.self_attn.o_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n1044'
      %222 = Math.Div(const(f32[1,1] : splat(1.0)), %221): // f32[1,1] name='n1046'
      %223 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.15.self_attn.q_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n1048'
      %224 = Math.Div(const(f32[1,1] : splat(1.0)), %223): // f32[1,1] name='n1050'
      %225 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.15.self_attn.k_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n1052'
      %226 = Math.Div(const(f32[1,1] : splat(1.0)), %225): // f32[1,1] name='n1054'
      %227 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.15.self_attn.v_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n1056'
      %228 = Math.Div(const(f32[1,1] : splat(1.0)), %227): // f32[1,1] name='n1058'
      %229 = Tensors.BroadcastTo(Shape: [8192, 1], %224): // f32[8192,1] name='n1072'
      %230 = Tensors.BroadcastTo(Shape: [512, 1], %226): // f32[512,1] name='n1073'
      %231 = Tensors.BroadcastTo(Shape: [512, 1], %228): // f32[512,1] name='n1074'
      %232 = Tensors.Reshape(Shape: [16, 2, 256, 1], %229): // f32[16,2,256,1] name='n1075'
      %233 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %232): // f32[16,1,256,1] name='n1076'
      %234 = Tensors.Reshape(Shape: [4096, 1], %233): // f32[4096,1] name='n1077'
      %235 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %232): // f32[16,1,256,1] name='n1078'
      %236 = Tensors.Reshape(Shape: [4096, 1], %235): // f32[4096,1] name='n1079'
      %237 = Tensors.Concat(Axis: 0, %234, %230, %231, %236): // f32[9216,1] name='n1080'
      %238 = Tensors.Reshape(Shape: [9216], %237): // f32[9216] name='n1081'
      %239 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.15.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n1083'
      %240 = Math.Div(const(f32[1,1] : splat(1.0)), %239): // f32[1,1] name='n1085'
      %241 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.15.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n1087'
      %242 = Math.Div(const(f32[1,1] : splat(1.0)), %241): // f32[1,1] name='n1089'
      %243 = Tensors.Reshape(Shape: [1], %240): // f32[1] name='n1093'
      %244 = Tensors.BroadcastTo(Shape: [512], %243): // f32[512] name='n1094'
      %245 = Tensors.Reshape(Shape: [1], %242): // f32[1] name='n1095'
      %246 = Tensors.BroadcastTo(Shape: [512], %245): // f32[512] name='n1096'
      %247 = Tensors.Concat(Axis: 0, %244, %246): // f32[1024] name='n1097'
      %248 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.16.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n1102'
      %249 = Math.Div(const(f32[1,1] : splat(1.0)), %248): // f32[1,1] name='n1104'
      %250 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.16.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n1125'
      %251 = Math.Div(const(f32[1,1] : splat(1.0)), %250): // f32[1,1] name='n1127'
      %252 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.16.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n1129'
      %253 = Math.Div(const(f32[1,1] : splat(1.0)), %252): // f32[1,1] name='n1131'
      %254 = Tensors.Reshape(Shape: [1], %251): // f32[1] name='n1135'
      %255 = Tensors.BroadcastTo(Shape: [512], %254): // f32[512] name='n1136'
      %256 = Tensors.Reshape(Shape: [1], %253): // f32[1] name='n1137'
      %257 = Tensors.BroadcastTo(Shape: [512], %256): // f32[512] name='n1138'
      %258 = Tensors.Concat(Axis: 0, %255, %257): // f32[1024] name='n1139'
      %259 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.17.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n1141'
      %260 = Math.Div(const(f32[1,1] : splat(1.0)), %259): // f32[1,1] name='n1143'
      %261 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.17.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n1164'
      %262 = Math.Div(const(f32[1,1] : splat(1.0)), %261): // f32[1,1] name='n1166'
      %263 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.17.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n1168'
      %264 = Math.Div(const(f32[1,1] : splat(1.0)), %263): // f32[1,1] name='n1170'
      %265 = Tensors.Reshape(Shape: [1], %262): // f32[1] name='n1174'
      %266 = Tensors.BroadcastTo(Shape: [512], %265): // f32[512] name='n1175'
      %267 = Tensors.Reshape(Shape: [1], %264): // f32[1] name='n1176'
      %268 = Tensors.BroadcastTo(Shape: [512], %267): // f32[512] name='n1177'
      %269 = Tensors.Concat(Axis: 0, %266, %268): // f32[1024] name='n1178'
      %270 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.18.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n1180'
      %271 = Math.Div(const(f32[1,1] : splat(1.0)), %270): // f32[1,1] name='n1182'
      %272 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.18.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n1203'
      %273 = Math.Div(const(f32[1,1] : splat(1.0)), %272): // f32[1,1] name='n1205'
      %274 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.18.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00003-of-00006.safetensors')): // f32[1,1] name='n1207'
      %275 = Math.Div(const(f32[1,1] : splat(1.0)), %274): // f32[1,1] name='n1209'
      %276 = Tensors.Reshape(Shape: [1], %273): // f32[1] name='n1213'
      %277 = Tensors.BroadcastTo(Shape: [512], %276): // f32[512] name='n1214'
      %278 = Tensors.Reshape(Shape: [1], %275): // f32[1] name='n1215'
      %279 = Tensors.BroadcastTo(Shape: [512], %278): // f32[512] name='n1216'
      %280 = Tensors.Concat(Axis: 0, %277, %279): // f32[1024] name='n1217'
      %281 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.19.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1219'
      %282 = Math.Div(const(f32[1,1] : splat(1.0)), %281): // f32[1,1] name='n1221'
      %283 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.19.self_attn.o_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1223'
      %284 = Math.Div(const(f32[1,1] : splat(1.0)), %283): // f32[1,1] name='n1225'
      %285 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.19.self_attn.q_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1227'
      %286 = Math.Div(const(f32[1,1] : splat(1.0)), %285): // f32[1,1] name='n1229'
      %287 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.19.self_attn.k_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1231'
      %288 = Math.Div(const(f32[1,1] : splat(1.0)), %287): // f32[1,1] name='n1233'
      %289 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.19.self_attn.v_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1235'
      %290 = Math.Div(const(f32[1,1] : splat(1.0)), %289): // f32[1,1] name='n1237'
      %291 = Tensors.BroadcastTo(Shape: [8192, 1], %286): // f32[8192,1] name='n1251'
      %292 = Tensors.BroadcastTo(Shape: [512, 1], %288): // f32[512,1] name='n1252'
      %293 = Tensors.BroadcastTo(Shape: [512, 1], %290): // f32[512,1] name='n1253'
      %294 = Tensors.Reshape(Shape: [16, 2, 256, 1], %291): // f32[16,2,256,1] name='n1254'
      %295 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %294): // f32[16,1,256,1] name='n1255'
      %296 = Tensors.Reshape(Shape: [4096, 1], %295): // f32[4096,1] name='n1256'
      %297 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %294): // f32[16,1,256,1] name='n1257'
      %298 = Tensors.Reshape(Shape: [4096, 1], %297): // f32[4096,1] name='n1258'
      %299 = Tensors.Concat(Axis: 0, %296, %292, %293, %298): // f32[9216,1] name='n1259'
      %300 = Tensors.Reshape(Shape: [9216], %299): // f32[9216] name='n1260'
      %301 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.19.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1262'
      %302 = Math.Div(const(f32[1,1] : splat(1.0)), %301): // f32[1,1] name='n1264'
      %303 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.19.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1266'
      %304 = Math.Div(const(f32[1,1] : splat(1.0)), %303): // f32[1,1] name='n1268'
      %305 = Tensors.Reshape(Shape: [1], %302): // f32[1] name='n1272'
      %306 = Tensors.BroadcastTo(Shape: [512], %305): // f32[512] name='n1273'
      %307 = Tensors.Reshape(Shape: [1], %304): // f32[1] name='n1274'
      %308 = Tensors.BroadcastTo(Shape: [512], %307): // f32[512] name='n1275'
      %309 = Tensors.Concat(Axis: 0, %306, %308): // f32[1024] name='n1276'
      %310 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.20.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1308'
      %311 = Math.Div(const(f32[1,1] : splat(1.0)), %310): // f32[1,1] name='n1310'
      %312 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.20.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1331'
      %313 = Math.Div(const(f32[1,1] : splat(1.0)), %312): // f32[1,1] name='n1333'
      %314 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.20.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1335'
      %315 = Math.Div(const(f32[1,1] : splat(1.0)), %314): // f32[1,1] name='n1337'
      %316 = Tensors.Reshape(Shape: [1], %313): // f32[1] name='n1341'
      %317 = Tensors.BroadcastTo(Shape: [512], %316): // f32[512] name='n1342'
      %318 = Tensors.Reshape(Shape: [1], %315): // f32[1] name='n1343'
      %319 = Tensors.BroadcastTo(Shape: [512], %318): // f32[512] name='n1344'
      %320 = Tensors.Concat(Axis: 0, %317, %319): // f32[1024] name='n1345'
      %321 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.21.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1347'
      %322 = Math.Div(const(f32[1,1] : splat(1.0)), %321): // f32[1,1] name='n1349'
      %323 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.21.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1370'
      %324 = Math.Div(const(f32[1,1] : splat(1.0)), %323): // f32[1,1] name='n1372'
      %325 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.21.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1374'
      %326 = Math.Div(const(f32[1,1] : splat(1.0)), %325): // f32[1,1] name='n1376'
      %327 = Tensors.Reshape(Shape: [1], %324): // f32[1] name='n1380'
      %328 = Tensors.BroadcastTo(Shape: [512], %327): // f32[512] name='n1381'
      %329 = Tensors.Reshape(Shape: [1], %326): // f32[1] name='n1382'
      %330 = Tensors.BroadcastTo(Shape: [512], %329): // f32[512] name='n1383'
      %331 = Tensors.Concat(Axis: 0, %328, %330): // f32[1024] name='n1384'
      %332 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.22.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1413'
      %333 = Math.Div(const(f32[1,1] : splat(1.0)), %332): // f32[1,1] name='n1415'
      %334 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.22.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1436'
      %335 = Math.Div(const(f32[1,1] : splat(1.0)), %334): // f32[1,1] name='n1438'
      %336 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.22.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1440'
      %337 = Math.Div(const(f32[1,1] : splat(1.0)), %336): // f32[1,1] name='n1442'
      %338 = Tensors.Reshape(Shape: [1], %335): // f32[1] name='n1446'
      %339 = Tensors.BroadcastTo(Shape: [512], %338): // f32[512] name='n1447'
      %340 = Tensors.Reshape(Shape: [1], %337): // f32[1] name='n1448'
      %341 = Tensors.BroadcastTo(Shape: [512], %340): // f32[512] name='n1449'
      %342 = Tensors.Concat(Axis: 0, %339, %341): // f32[1024] name='n1450'
      %343 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.23.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1479'
      %344 = Math.Div(const(f32[1,1] : splat(1.0)), %343): // f32[1,1] name='n1481'
      %345 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.23.self_attn.o_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1483'
      %346 = Math.Div(const(f32[1,1] : splat(1.0)), %345): // f32[1,1] name='n1485'
      %347 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.23.self_attn.q_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1487'
      %348 = Math.Div(const(f32[1,1] : splat(1.0)), %347): // f32[1,1] name='n1489'
      %349 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.23.self_attn.k_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1491'
      %350 = Math.Div(const(f32[1,1] : splat(1.0)), %349): // f32[1,1] name='n1493'
      %351 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.23.self_attn.v_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1495'
      %352 = Math.Div(const(f32[1,1] : splat(1.0)), %351): // f32[1,1] name='n1497'
      %353 = Tensors.BroadcastTo(Shape: [8192, 1], %348): // f32[8192,1] name='n1511'
      %354 = Tensors.BroadcastTo(Shape: [512, 1], %350): // f32[512,1] name='n1512'
      %355 = Tensors.BroadcastTo(Shape: [512, 1], %352): // f32[512,1] name='n1513'
      %356 = Tensors.Reshape(Shape: [16, 2, 256, 1], %353): // f32[16,2,256,1] name='n1514'
      %357 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %356): // f32[16,1,256,1] name='n1515'
      %358 = Tensors.Reshape(Shape: [4096, 1], %357): // f32[4096,1] name='n1516'
      %359 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %356): // f32[16,1,256,1] name='n1517'
      %360 = Tensors.Reshape(Shape: [4096, 1], %359): // f32[4096,1] name='n1518'
      %361 = Tensors.Concat(Axis: 0, %358, %354, %355, %360): // f32[9216,1] name='n1519'
      %362 = Tensors.Reshape(Shape: [9216], %361): // f32[9216] name='n1520'
      %363 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.23.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1522'
      %364 = Math.Div(const(f32[1,1] : splat(1.0)), %363): // f32[1,1] name='n1524'
      %365 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.23.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1526'
      %366 = Math.Div(const(f32[1,1] : splat(1.0)), %365): // f32[1,1] name='n1528'
      %367 = Tensors.Reshape(Shape: [1], %364): // f32[1] name='n1532'
      %368 = Tensors.BroadcastTo(Shape: [512], %367): // f32[512] name='n1533'
      %369 = Tensors.Reshape(Shape: [1], %366): // f32[1] name='n1534'
      %370 = Tensors.BroadcastTo(Shape: [512], %369): // f32[512] name='n1535'
      %371 = Tensors.Concat(Axis: 0, %368, %370): // f32[1024] name='n1536'
      %372 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.24.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1568'
      %373 = Math.Div(const(f32[1,1] : splat(1.0)), %372): // f32[1,1] name='n1570'
      %374 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.24.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1591'
      %375 = Math.Div(const(f32[1,1] : splat(1.0)), %374): // f32[1,1] name='n1593'
      %376 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.24.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1595'
      %377 = Math.Div(const(f32[1,1] : splat(1.0)), %376): // f32[1,1] name='n1597'
      %378 = Tensors.Reshape(Shape: [1], %375): // f32[1] name='n1601'
      %379 = Tensors.BroadcastTo(Shape: [512], %378): // f32[512] name='n1602'
      %380 = Tensors.Reshape(Shape: [1], %377): // f32[1] name='n1603'
      %381 = Tensors.BroadcastTo(Shape: [512], %380): // f32[512] name='n1604'
      %382 = Tensors.Concat(Axis: 0, %379, %381): // f32[1024] name='n1605'
      %383 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.25.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1634'
      %384 = Math.Div(const(f32[1,1] : splat(1.0)), %383): // f32[1,1] name='n1636'
      %385 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.25.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1657'
      %386 = Math.Div(const(f32[1,1] : splat(1.0)), %385): // f32[1,1] name='n1659'
      %387 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.25.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1661'
      %388 = Math.Div(const(f32[1,1] : splat(1.0)), %387): // f32[1,1] name='n1663'
      %389 = Tensors.Reshape(Shape: [1], %386): // f32[1] name='n1667'
      %390 = Tensors.BroadcastTo(Shape: [512], %389): // f32[512] name='n1668'
      %391 = Tensors.Reshape(Shape: [1], %388): // f32[1] name='n1669'
      %392 = Tensors.BroadcastTo(Shape: [512], %391): // f32[512] name='n1670'
      %393 = Tensors.Concat(Axis: 0, %390, %392): // f32[1024] name='n1671'
      %394 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.26.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1700'
      %395 = Math.Div(const(f32[1,1] : splat(1.0)), %394): // f32[1,1] name='n1702'
      %396 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.26.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1723'
      %397 = Math.Div(const(f32[1,1] : splat(1.0)), %396): // f32[1,1] name='n1725'
      %398 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.26.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1727'
      %399 = Math.Div(const(f32[1,1] : splat(1.0)), %398): // f32[1,1] name='n1729'
      %400 = Tensors.Reshape(Shape: [1], %397): // f32[1] name='n1733'
      %401 = Tensors.BroadcastTo(Shape: [512], %400): // f32[512] name='n1734'
      %402 = Tensors.Reshape(Shape: [1], %399): // f32[1] name='n1735'
      %403 = Tensors.BroadcastTo(Shape: [512], %402): // f32[512] name='n1736'
      %404 = Tensors.Concat(Axis: 0, %401, %403): // f32[1024] name='n1737'
      %405 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.27.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1766'
      %406 = Math.Div(const(f32[1,1] : splat(1.0)), %405): // f32[1,1] name='n1768'
      %407 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.27.self_attn.o_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1770'
      %408 = Math.Div(const(f32[1,1] : splat(1.0)), %407): // f32[1,1] name='n1772'
      %409 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.27.self_attn.q_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1774'
      %410 = Math.Div(const(f32[1,1] : splat(1.0)), %409): // f32[1,1] name='n1776'
      %411 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.27.self_attn.k_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1778'
      %412 = Math.Div(const(f32[1,1] : splat(1.0)), %411): // f32[1,1] name='n1780'
      %413 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.27.self_attn.v_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1782'
      %414 = Math.Div(const(f32[1,1] : splat(1.0)), %413): // f32[1,1] name='n1784'
      %415 = Tensors.BroadcastTo(Shape: [8192, 1], %410): // f32[8192,1] name='n1798'
      %416 = Tensors.BroadcastTo(Shape: [512, 1], %412): // f32[512,1] name='n1799'
      %417 = Tensors.BroadcastTo(Shape: [512, 1], %414): // f32[512,1] name='n1800'
      %418 = Tensors.Reshape(Shape: [16, 2, 256, 1], %415): // f32[16,2,256,1] name='n1801'
      %419 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %418): // f32[16,1,256,1] name='n1802'
      %420 = Tensors.Reshape(Shape: [4096, 1], %419): // f32[4096,1] name='n1803'
      %421 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %418): // f32[16,1,256,1] name='n1804'
      %422 = Tensors.Reshape(Shape: [4096, 1], %421): // f32[4096,1] name='n1805'
      %423 = Tensors.Concat(Axis: 0, %420, %416, %417, %422): // f32[9216,1] name='n1806'
      %424 = Tensors.Reshape(Shape: [9216], %423): // f32[9216] name='n1807'
      %425 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.27.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1809'
      %426 = Math.Div(const(f32[1,1] : splat(1.0)), %425): // f32[1,1] name='n1811'
      %427 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.27.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00004-of-00006.safetensors')): // f32[1,1] name='n1813'
      %428 = Math.Div(const(f32[1,1] : splat(1.0)), %427): // f32[1,1] name='n1815'
      %429 = Tensors.Reshape(Shape: [1], %426): // f32[1] name='n1819'
      %430 = Tensors.BroadcastTo(Shape: [512], %429): // f32[512] name='n1820'
      %431 = Tensors.Reshape(Shape: [1], %428): // f32[1] name='n1821'
      %432 = Tensors.BroadcastTo(Shape: [512], %431): // f32[512] name='n1822'
      %433 = Tensors.Concat(Axis: 0, %430, %432): // f32[1024] name='n1823'
      %434 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.28.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n1855'
      %435 = Math.Div(const(f32[1,1] : splat(1.0)), %434): // f32[1,1] name='n1857'
      %436 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.28.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n1878'
      %437 = Math.Div(const(f32[1,1] : splat(1.0)), %436): // f32[1,1] name='n1880'
      %438 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.28.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n1882'
      %439 = Math.Div(const(f32[1,1] : splat(1.0)), %438): // f32[1,1] name='n1884'
      %440 = Tensors.Reshape(Shape: [1], %437): // f32[1] name='n1888'
      %441 = Tensors.BroadcastTo(Shape: [512], %440): // f32[512] name='n1889'
      %442 = Tensors.Reshape(Shape: [1], %439): // f32[1] name='n1890'
      %443 = Tensors.BroadcastTo(Shape: [512], %442): // f32[512] name='n1891'
      %444 = Tensors.Concat(Axis: 0, %441, %443): // f32[1024] name='n1892'
      %445 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.29.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n1921'
      %446 = Math.Div(const(f32[1,1] : splat(1.0)), %445): // f32[1,1] name='n1923'
      %447 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.29.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n1944'
      %448 = Math.Div(const(f32[1,1] : splat(1.0)), %447): // f32[1,1] name='n1946'
      %449 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.29.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n1948'
      %450 = Math.Div(const(f32[1,1] : splat(1.0)), %449): // f32[1,1] name='n1950'
      %451 = Tensors.Reshape(Shape: [1], %448): // f32[1] name='n1954'
      %452 = Tensors.BroadcastTo(Shape: [512], %451): // f32[512] name='n1955'
      %453 = Tensors.Reshape(Shape: [1], %450): // f32[1] name='n1956'
      %454 = Tensors.BroadcastTo(Shape: [512], %453): // f32[512] name='n1957'
      %455 = Tensors.Concat(Axis: 0, %452, %454): // f32[1024] name='n1958'
      %456 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.30.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n1987'
      %457 = Math.Div(const(f32[1,1] : splat(1.0)), %456): // f32[1,1] name='n1989'
      %458 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.30.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2010'
      %459 = Math.Div(const(f32[1,1] : splat(1.0)), %458): // f32[1,1] name='n2012'
      %460 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.30.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2014'
      %461 = Math.Div(const(f32[1,1] : splat(1.0)), %460): // f32[1,1] name='n2016'
      %462 = Tensors.Reshape(Shape: [1], %459): // f32[1] name='n2020'
      %463 = Tensors.BroadcastTo(Shape: [512], %462): // f32[512] name='n2021'
      %464 = Tensors.Reshape(Shape: [1], %461): // f32[1] name='n2022'
      %465 = Tensors.BroadcastTo(Shape: [512], %464): // f32[512] name='n2023'
      %466 = Tensors.Concat(Axis: 0, %463, %465): // f32[1024] name='n2024'
      %467 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.31.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2053'
      %468 = Math.Div(const(f32[1,1] : splat(1.0)), %467): // f32[1,1] name='n2055'
      %469 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.31.self_attn.o_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2057'
      %470 = Math.Div(const(f32[1,1] : splat(1.0)), %469): // f32[1,1] name='n2059'
      %471 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.31.self_attn.q_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2061'
      %472 = Math.Div(const(f32[1,1] : splat(1.0)), %471): // f32[1,1] name='n2063'
      %473 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.31.self_attn.k_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2065'
      %474 = Math.Div(const(f32[1,1] : splat(1.0)), %473): // f32[1,1] name='n2067'
      %475 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.31.self_attn.v_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2069'
      %476 = Math.Div(const(f32[1,1] : splat(1.0)), %475): // f32[1,1] name='n2071'
      %477 = Tensors.BroadcastTo(Shape: [8192, 1], %472): // f32[8192,1] name='n2085'
      %478 = Tensors.BroadcastTo(Shape: [512, 1], %474): // f32[512,1] name='n2086'
      %479 = Tensors.BroadcastTo(Shape: [512, 1], %476): // f32[512,1] name='n2087'
      %480 = Tensors.Reshape(Shape: [16, 2, 256, 1], %477): // f32[16,2,256,1] name='n2088'
      %481 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %480): // f32[16,1,256,1] name='n2089'
      %482 = Tensors.Reshape(Shape: [4096, 1], %481): // f32[4096,1] name='n2090'
      %483 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %480): // f32[16,1,256,1] name='n2091'
      %484 = Tensors.Reshape(Shape: [4096, 1], %483): // f32[4096,1] name='n2092'
      %485 = Tensors.Concat(Axis: 0, %482, %478, %479, %484): // f32[9216,1] name='n2093'
      %486 = Tensors.Reshape(Shape: [9216], %485): // f32[9216] name='n2094'
      %487 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.31.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2096'
      %488 = Math.Div(const(f32[1,1] : splat(1.0)), %487): // f32[1,1] name='n2098'
      %489 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.31.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2100'
      %490 = Math.Div(const(f32[1,1] : splat(1.0)), %489): // f32[1,1] name='n2102'
      %491 = Tensors.Reshape(Shape: [1], %488): // f32[1] name='n2106'
      %492 = Tensors.BroadcastTo(Shape: [512], %491): // f32[512] name='n2107'
      %493 = Tensors.Reshape(Shape: [1], %490): // f32[1] name='n2108'
      %494 = Tensors.BroadcastTo(Shape: [512], %493): // f32[512] name='n2109'
      %495 = Tensors.Concat(Axis: 0, %492, %494): // f32[1024] name='n2110'
      %496 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.32.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2142'
      %497 = Math.Div(const(f32[1,1] : splat(1.0)), %496): // f32[1,1] name='n2144'
      %498 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.32.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2165'
      %499 = Math.Div(const(f32[1,1] : splat(1.0)), %498): // f32[1,1] name='n2167'
      %500 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.32.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2169'
      %501 = Math.Div(const(f32[1,1] : splat(1.0)), %500): // f32[1,1] name='n2171'
      %502 = Tensors.Reshape(Shape: [1], %499): // f32[1] name='n2175'
      %503 = Tensors.BroadcastTo(Shape: [512], %502): // f32[512] name='n2176'
      %504 = Tensors.Reshape(Shape: [1], %501): // f32[1] name='n2177'
      %505 = Tensors.BroadcastTo(Shape: [512], %504): // f32[512] name='n2178'
      %506 = Tensors.Concat(Axis: 0, %503, %505): // f32[1024] name='n2179'
      %507 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.33.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2208'
      %508 = Math.Div(const(f32[1,1] : splat(1.0)), %507): // f32[1,1] name='n2210'
      %509 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.33.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2231'
      %510 = Math.Div(const(f32[1,1] : splat(1.0)), %509): // f32[1,1] name='n2233'
      %511 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.33.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2235'
      %512 = Math.Div(const(f32[1,1] : splat(1.0)), %511): // f32[1,1] name='n2237'
      %513 = Tensors.Reshape(Shape: [1], %510): // f32[1] name='n2241'
      %514 = Tensors.BroadcastTo(Shape: [512], %513): // f32[512] name='n2242'
      %515 = Tensors.Reshape(Shape: [1], %512): // f32[1] name='n2243'
      %516 = Tensors.BroadcastTo(Shape: [512], %515): // f32[512] name='n2244'
      %517 = Tensors.Concat(Axis: 0, %514, %516): // f32[1024] name='n2245'
      %518 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.34.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2274'
      %519 = Math.Div(const(f32[1,1] : splat(1.0)), %518): // f32[1,1] name='n2276'
      %520 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.34.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2297'
      %521 = Math.Div(const(f32[1,1] : splat(1.0)), %520): // f32[1,1] name='n2299'
      %522 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.34.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2301'
      %523 = Math.Div(const(f32[1,1] : splat(1.0)), %522): // f32[1,1] name='n2303'
      %524 = Tensors.Reshape(Shape: [1], %521): // f32[1] name='n2307'
      %525 = Tensors.BroadcastTo(Shape: [512], %524): // f32[512] name='n2308'
      %526 = Tensors.Reshape(Shape: [1], %523): // f32[1] name='n2309'
      %527 = Tensors.BroadcastTo(Shape: [512], %526): // f32[512] name='n2310'
      %528 = Tensors.Concat(Axis: 0, %525, %527): // f32[1024] name='n2311'
      %529 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.35.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2340'
      %530 = Math.Div(const(f32[1,1] : splat(1.0)), %529): // f32[1,1] name='n2342'
      %531 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.35.self_attn.o_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2344'
      %532 = Math.Div(const(f32[1,1] : splat(1.0)), %531): // f32[1,1] name='n2346'
      %533 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.35.self_attn.q_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2348'
      %534 = Math.Div(const(f32[1,1] : splat(1.0)), %533): // f32[1,1] name='n2350'
      %535 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.35.self_attn.k_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2352'
      %536 = Math.Div(const(f32[1,1] : splat(1.0)), %535): // f32[1,1] name='n2354'
      %537 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.35.self_attn.v_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2356'
      %538 = Math.Div(const(f32[1,1] : splat(1.0)), %537): // f32[1,1] name='n2358'
      %539 = Tensors.BroadcastTo(Shape: [8192, 1], %534): // f32[8192,1] name='n2372'
      %540 = Tensors.BroadcastTo(Shape: [512, 1], %536): // f32[512,1] name='n2373'
      %541 = Tensors.BroadcastTo(Shape: [512, 1], %538): // f32[512,1] name='n2374'
      %542 = Tensors.Reshape(Shape: [16, 2, 256, 1], %539): // f32[16,2,256,1] name='n2375'
      %543 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %542): // f32[16,1,256,1] name='n2376'
      %544 = Tensors.Reshape(Shape: [4096, 1], %543): // f32[4096,1] name='n2377'
      %545 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %542): // f32[16,1,256,1] name='n2378'
      %546 = Tensors.Reshape(Shape: [4096, 1], %545): // f32[4096,1] name='n2379'
      %547 = Tensors.Concat(Axis: 0, %544, %540, %541, %546): // f32[9216,1] name='n2380'
      %548 = Tensors.Reshape(Shape: [9216], %547): // f32[9216] name='n2381'
      %549 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.35.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2383'
      %550 = Math.Div(const(f32[1,1] : splat(1.0)), %549): // f32[1,1] name='n2385'
      %551 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.35.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2387'
      %552 = Math.Div(const(f32[1,1] : splat(1.0)), %551): // f32[1,1] name='n2389'
      %553 = Tensors.Reshape(Shape: [1], %550): // f32[1] name='n2393'
      %554 = Tensors.BroadcastTo(Shape: [512], %553): // f32[512] name='n2394'
      %555 = Tensors.Reshape(Shape: [1], %552): // f32[1] name='n2395'
      %556 = Tensors.BroadcastTo(Shape: [512], %555): // f32[512] name='n2396'
      %557 = Tensors.Concat(Axis: 0, %554, %556): // f32[1024] name='n2397'
      %558 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.36.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2429'
      %559 = Math.Div(const(f32[1,1] : splat(1.0)), %558): // f32[1,1] name='n2431'
      %560 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.36.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2452'
      %561 = Math.Div(const(f32[1,1] : splat(1.0)), %560): // f32[1,1] name='n2454'
      %562 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.36.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00005-of-00006.safetensors')): // f32[1,1] name='n2456'
      %563 = Math.Div(const(f32[1,1] : splat(1.0)), %562): // f32[1,1] name='n2458'
      %564 = Tensors.Reshape(Shape: [1], %561): // f32[1] name='n2462'
      %565 = Tensors.BroadcastTo(Shape: [512], %564): // f32[512] name='n2463'
      %566 = Tensors.Reshape(Shape: [1], %563): // f32[1] name='n2464'
      %567 = Tensors.BroadcastTo(Shape: [512], %566): // f32[512] name='n2465'
      %568 = Tensors.Concat(Axis: 0, %565, %567): // f32[1024] name='n2466'
      %569 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.37.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00006-of-00006.safetensors')): // f32[1,1] name='n2495'
      %570 = Math.Div(const(f32[1,1] : splat(1.0)), %569): // f32[1,1] name='n2497'
      %571 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.37.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00006-of-00006.safetensors')): // f32[1,1] name='n2518'
      %572 = Math.Div(const(f32[1,1] : splat(1.0)), %571): // f32[1,1] name='n2520'
      %573 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.37.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00006-of-00006.safetensors')): // f32[1,1] name='n2522'
      %574 = Math.Div(const(f32[1,1] : splat(1.0)), %573): // f32[1,1] name='n2524'
      %575 = Tensors.Reshape(Shape: [1], %572): // f32[1] name='n2528'
      %576 = Tensors.BroadcastTo(Shape: [512], %575): // f32[512] name='n2529'
      %577 = Tensors.Reshape(Shape: [1], %574): // f32[1] name='n2530'
      %578 = Tensors.BroadcastTo(Shape: [512], %577): // f32[512] name='n2531'
      %579 = Tensors.Concat(Axis: 0, %576, %578): // f32[1024] name='n2532'
      %580 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.38.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00006-of-00006.safetensors')): // f32[1,1] name='n2561'
      %581 = Math.Div(const(f32[1,1] : splat(1.0)), %580): // f32[1,1] name='n2563'
      %582 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.38.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00006-of-00006.safetensors')): // f32[1,1] name='n2584'
      %583 = Math.Div(const(f32[1,1] : splat(1.0)), %582): // f32[1,1] name='n2586'
      %584 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.38.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00006-of-00006.safetensors')): // f32[1,1] name='n2588'
      %585 = Math.Div(const(f32[1,1] : splat(1.0)), %584): // f32[1,1] name='n2590'
      %586 = Tensors.Reshape(Shape: [1], %583): // f32[1] name='n2594'
      %587 = Tensors.BroadcastTo(Shape: [512], %586): // f32[512] name='n2595'
      %588 = Tensors.Reshape(Shape: [1], %585): // f32[1] name='n2596'
      %589 = Tensors.BroadcastTo(Shape: [512], %588): // f32[512] name='n2597'
      %590 = Tensors.Concat(Axis: 0, %587, %589): // f32[1024] name='n2598'
      %591 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.39.mlp.shared_expert.down_proj.weight_global_scale', Source: 'model-00006-of-00006.safetensors')): // f32[1,1] name='n2627'
      %592 = Math.Div(const(f32[1,1] : splat(1.0)), %591): // f32[1,1] name='n2629'
      %593 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.39.self_attn.o_proj.weight_global_scale', Source: 'model-00006-of-00006.safetensors')): // f32[1,1] name='n2631'
      %594 = Math.Div(const(f32[1,1] : splat(1.0)), %593): // f32[1,1] name='n2633'
      %595 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.39.self_attn.q_proj.weight_global_scale', Source: 'model-00006-of-00006.safetensors')): // f32[1,1] name='n2635'
      %596 = Math.Div(const(f32[1,1] : splat(1.0)), %595): // f32[1,1] name='n2637'
      %597 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.39.self_attn.k_proj.weight_global_scale', Source: 'model-00006-of-00006.safetensors')): // f32[1,1] name='n2639'
      %598 = Math.Div(const(f32[1,1] : splat(1.0)), %597): // f32[1,1] name='n2641'
      %599 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.39.self_attn.v_proj.weight_global_scale', Source: 'model-00006-of-00006.safetensors')): // f32[1,1] name='n2643'
      %600 = Math.Div(const(f32[1,1] : splat(1.0)), %599): // f32[1,1] name='n2645'
      %601 = Tensors.BroadcastTo(Shape: [8192, 1], %596): // f32[8192,1] name='n2659'
      %602 = Tensors.BroadcastTo(Shape: [512, 1], %598): // f32[512,1] name='n2660'
      %603 = Tensors.BroadcastTo(Shape: [512, 1], %600): // f32[512,1] name='n2661'
      %604 = Tensors.Reshape(Shape: [16, 2, 256, 1], %601): // f32[16,2,256,1] name='n2662'
      %605 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %604): // f32[16,1,256,1] name='n2663'
      %606 = Tensors.Reshape(Shape: [4096, 1], %605): // f32[4096,1] name='n2664'
      %607 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %604): // f32[16,1,256,1] name='n2665'
      %608 = Tensors.Reshape(Shape: [4096, 1], %607): // f32[4096,1] name='n2666'
      %609 = Tensors.Concat(Axis: 0, %606, %602, %603, %608): // f32[9216,1] name='n2667'
      %610 = Tensors.Reshape(Shape: [9216], %609): // f32[9216] name='n2668'
      %611 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.39.mlp.shared_expert.gate_proj.weight_global_scale', Source: 'model-00006-of-00006.safetensors')): // f32[1,1] name='n2670'
      %612 = Math.Div(const(f32[1,1] : splat(1.0)), %611): // f32[1,1] name='n2672'
      %613 = Tensors.Reshape(Shape: [1, 1], WeightRef(f32[1], 'llm.model.layers.39.mlp.shared_expert.up_proj.weight_global_scale', Source: 'model-00006-of-00006.safetensors')): // f32[1,1] name='n2674'
      %614 = Math.Div(const(f32[1,1] : splat(1.0)), %613): // f32[1,1] name='n2676'
      %615 = Tensors.Reshape(Shape: [1], %612): // f32[1] name='n2680'
      %616 = Tensors.BroadcastTo(Shape: [512], %615): // f32[512] name='n2681'
      %617 = Tensors.Reshape(Shape: [1], %614): // f32[1] name='n2682'
      %618 = Tensors.BroadcastTo(Shape: [512], %617): // f32[512] name='n2683'
      %619 = Tensors.Concat(Axis: 0, %616, %618): // f32[1024] name='n2684'
      yield (const(f32[1,1] : splat(1.0)), %1, %10, %12, %21, %23, %32, %34, %36, %52, %61, %63, %72, %74, %83, %85, %94, %96, %98, %114, %123, %125, %134, %136, %145, %147, %156, %158, %160, %176, %185, %187, %196, %198, %207, %209, %218, %220, %222, %238, %247, %249, %258, %260, %269, %271, %280, %282, %284, %300, %309, %311, %320, %322, %331, %333, %342, %344, %346, %362, %371, %373, %382, %384, %393, %395, %404, %406, %408, %424, %433, %435, %444, %446, %455, %457, %466, %468, %470, %486, %495, %497, %506, %508, %517, %519, %528, %530, %532, %548, %557, %559, %568, %570, %579, %581, %590, %592, %594, %610, %619)
    }
    constant_recipe constant_recipe_0005 // fingerprint=42a9833fbbf130a41a491fa14cd9c185df908402d77c1fa6e6cfcde3908cc62a
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.0.mlp.shared_expert_gate.weight', Source: 'model-00001-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0006 // fingerprint=2e71638a27a440d6edf2253a28c57e4b253c033714865420ab5dcd3865786da5
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.0.linear_attn.conv1d.weight', Source: 'model-00001-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0007 // fingerprint=f2efef01a48a0e39637b7cd0eb48b4f721106b6204bb888897e3879bba2e6066
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.0.linear_attn.A_log', Source: 'model-00001-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0008 // fingerprint=1afb23b1ce4fea6c0a6934dd4c202cde554e719c0cae44f0310e2ea2525c4de4
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.0.linear_attn.dt_bias', Source: 'model-00001-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0009 // fingerprint=9b8898e3741b844683eb924e0ee00b7554986e2a4bd0d03f820a13a6467beeae
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.0.linear_attn.norm.weight', Source: 'model-00001-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0010 // fingerprint=ecfb8e46a5f05d97ab652bd41d73679616ab9175a4b806089bc49e62eaa376b3
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.0.linear_attn.out_proj.weight', Source: 'model-00001-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n58'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n59'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n60'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n60_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0011 // fingerprint=8c6ef1ae79e5e1fbc1294d829c5cf38e55940d762e82864a52ac88e23596e1fa
    {
      yield (const(f32[1,1] : splat(0.0009765625)))
    }
    constant_recipe constant_recipe_0012 // fingerprint=fa7984d6c4e7ee818ae9b173e733a155495b6a6190045c3b4bc23e0ee91aab22
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.0.linear_attn.in_proj_qkv.weight', Source: 'model-00001-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n62'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n63'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n64'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.0.linear_attn.in_proj_z.weight', Source: 'model-00001-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n65'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n66'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n67'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.0.linear_attn.in_proj_b.weight', Source: 'model-00001-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n68'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n69'
      %8  = GetItem(%6, 1): // U8[32,128] name='n70'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.0.linear_attn.in_proj_a.weight', Source: 'model-00001-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n71'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n72'
      %11 = GetItem(%9, 1): // U8[32,128] name='n73'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n74'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n75'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n75_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0013 // fingerprint=42068297ec2b4cf71fb4f74730465313e95b4129f63df61c068b8c09de33f94d
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.0.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00001-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.0.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00001-of-00006.safetensors')): // U8[1024,1024] name='n85'
      yield (%0)
    }
    constant_recipe constant_recipe_0014 // fingerprint=597ab849ef9b68a15c79347f7328a0975decad87632c41521200fde2a343d2fc
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.0.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00001-of-00006.safetensors')): // U8[512,128] name='n77'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.0.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00001-of-00006.safetensors')): // U8[512,128] name='n81'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n86'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n86_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0015 // fingerprint=61d0bfabae4b81625bab49f29f279c085f40ca083272aee47489537e47378bad
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.1.mlp.gate.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0016 // fingerprint=239bd2d107b010eae60f23776a0b96068dde3e5d6ec0a603decb72b9549193d7
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.1.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0017 // fingerprint=be7946c07918e9c022d9494112c974dbfb8a22f674160daa677c08b388dddb1a
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.1.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[2048,32] name='n120'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n120_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0018 // fingerprint=d824b027f2f0ad88219eb1da51e51e37c168b662232ec1d4ad3cedaba69bbf77
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.1.mlp.shared_expert_gate.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0019 // fingerprint=03708ceb89ae0d119e80cff0ab22d3f5e69c5d782e55cf96fb4ccd1880ef8fb6
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.1.linear_attn.conv1d.weight', Source: 'model-00001-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0020 // fingerprint=42f1bb8862412361ce6e1ed07dccd4a1118f17db824d541bd44bc19323305d57
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.1.linear_attn.A_log', Source: 'model-00001-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0021 // fingerprint=9f9e1658de8543533bf84f0051a3ec2234d9cbe16806e9d2464585bf953cf615
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.1.linear_attn.dt_bias', Source: 'model-00001-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0022 // fingerprint=5e54a0e44ab8cefa058709adbc9d2401b1298bad4ef9ecbb26b23b1ebe7062e6
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.1.linear_attn.norm.weight', Source: 'model-00001-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0023 // fingerprint=b40d3992833d51ab50ea827e0debd49c17815b581030e419926356cd396d08d8
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.1.linear_attn.out_proj.weight', Source: 'model-00001-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n124'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n125'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n126'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n126_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0024 // fingerprint=56faff52f127877c75af5cb684125bc82417df8bcfbdcc9572e45336f04acfe5
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.1.linear_attn.in_proj_qkv.weight', Source: 'model-00001-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n128'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n129'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n130'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.1.linear_attn.in_proj_z.weight', Source: 'model-00001-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n131'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n132'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n133'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.1.linear_attn.in_proj_b.weight', Source: 'model-00001-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n134'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n135'
      %8  = GetItem(%6, 1): // U8[32,128] name='n136'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.1.linear_attn.in_proj_a.weight', Source: 'model-00001-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n137'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n138'
      %11 = GetItem(%9, 1): // U8[32,128] name='n139'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n140'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n141'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n141_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0025 // fingerprint=9d944e95953d04c3b7c300f9b53b298395229ee96ac1a0af5dc8819b18cdb17b
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.1.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00002-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.1.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00002-of-00006.safetensors')): // U8[1024,1024] name='n151'
      yield (%0)
    }
    constant_recipe constant_recipe_0026 // fingerprint=8fb5cdd8fd48ff7b4ec7564c7c3db44628aada32069c06a6d98ac52244ae560a
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.1.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[512,128] name='n143'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.1.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[512,128] name='n147'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n152'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n152_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0027 // fingerprint=4cc48ae0389318e063ea7f2908085d2e902e863953aede7b07547a0f0ae583f7
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.2.mlp.gate.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0028 // fingerprint=a9cf3275d720bff78d777147318b55b35f3f2fad8e40d386418a54b88e9adb8a
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.2.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0029 // fingerprint=48312ac2696cab411901ba6c40b2f60996925d394c6bfa8a0ca530c6bdb6c1f3
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.2.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[2048,32] name='n186'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n186_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0030 // fingerprint=afd9e1261cd1eb0068f7edc77007b7424a2ca281557bd0439fd48894331bec4f
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.2.mlp.shared_expert_gate.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0031 // fingerprint=1892a3c7c64a2026d54b3f81357cc2db605c36a6bbc63ea4aaa7393a02236f59
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.2.linear_attn.conv1d.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0032 // fingerprint=0dde5a369def32f6c346882772657b7eebf40b96e9e81db050ce24826436eb1e
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.2.linear_attn.A_log', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0033 // fingerprint=479132db520457b0bd8be2dc7149b7592ecfe0004c7881967a3e665d7c6d4fbb
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.2.linear_attn.dt_bias', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0034 // fingerprint=f760ac1b5b6cf0e0b86cf4f9bec6f7851285cf253ab5faf51c884784155e0bdb
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.2.linear_attn.norm.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0035 // fingerprint=d18557ce0f8c34354ee7f7ca90f74d52b6994ee5d1628b8484e491a90c1d7031
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.2.linear_attn.out_proj.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n190'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n191'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n192'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n192_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0036 // fingerprint=e56c17c7d30d118b1e18fd850bc3db4bd3da15bd8af3f740dd3293de12ca508c
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.2.linear_attn.in_proj_qkv.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n194'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n195'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n196'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.2.linear_attn.in_proj_z.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n197'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n198'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n199'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.2.linear_attn.in_proj_b.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n200'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n201'
      %8  = GetItem(%6, 1): // U8[32,128] name='n202'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.2.linear_attn.in_proj_a.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n203'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n204'
      %11 = GetItem(%9, 1): // U8[32,128] name='n205'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n206'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n207'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n207_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0037 // fingerprint=c08ec456b2c261c6c29eccf27377571668bdd2ce3c82e88be5661f066b3f6928
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.2.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00002-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.2.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00002-of-00006.safetensors')): // U8[1024,1024] name='n217'
      yield (%0)
    }
    constant_recipe constant_recipe_0038 // fingerprint=3cfb81644ca636da75ce22e534da18e9cebb5c752b636259ef2f3bd869d295c2
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.2.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[512,128] name='n209'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.2.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[512,128] name='n213'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n218'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n218_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0039 // fingerprint=acfb7e535c403d6eb1f4036373057392358c9408e4766733cbf48587dab81b14
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.3.mlp.gate.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0040 // fingerprint=26d9f48c0cf4c428ab27a247e74b7489fab3a34936ab2b3d81295735e09564d3
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.3.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0041 // fingerprint=d4f2666f58b9ec0171bdd705f31c7532e4d564bab45e4a2966a407dd7abe18b4
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.3.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[2048,32] name='n286'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n286_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0042 // fingerprint=09ff5b1c4140a485355b8fb60999330d2c139b6cdd347575e99475fcb36dabc6
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.3.mlp.shared_expert_gate.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0043 // fingerprint=8129783ec5a71191e1d589fbb5e0591f935f498ad211df739545267857487eb2
    {
      yield (WeightRef(U8[2048,2048], 'llm.model.layers.3.self_attn.o_proj.weight_packed', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0044 // fingerprint=0fac87195b4be8777ba669599afa88f8e0e6766c58b25b4fc85362a12442a814
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,256], 'llm.model.layers.3.self_attn.o_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[2048,256] name='n290'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,256] name='n290_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0045 // fingerprint=a0c6f49bd95749ebe1f80ddf38a4c1cbb41895b611289349e7dbcba0ed1facb9
    {
      %0 = Tensors.Reshape(Shape: [16, 2, 256, 1024], WeightRef(U8[8192,1024], 'llm.model.layers.3.self_attn.q_proj.weight_packed', Source: 'model-00002-of-00006.safetensors')): // U8[16,2,256,1024] name='n306'
      %1 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %0): // U8[16,1,256,1024] name='n307'
      %2 = Tensors.Reshape(Shape: [4096, 1024], %1): // U8[4096,1024] name='n308'
      %3 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %0): // U8[16,1,256,1024] name='n309'
      %4 = Tensors.Reshape(Shape: [4096, 1024], %3): // U8[4096,1024] name='n310'
      %5 = Tensors.Concat(Axis: 0, %2, WeightRef(U8[512,1024], 'llm.model.layers.3.self_attn.k_proj.weight_packed', Source: 'model-00002-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.3.self_attn.v_proj.weight_packed', Source: 'model-00002-of-00006.safetensors'), %4): // U8[9216,1024] name='n311'
      yield (%5)
    }
    constant_recipe constant_recipe_0046 // fingerprint=1e152b358a154706b741e2b4062c475318f9c3774fdd54b9921ada447ee90d5d
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[8192,128], 'llm.model.layers.3.self_attn.q_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[8192,128] name='n294'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.3.self_attn.k_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[512,128] name='n298'
      %2 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.3.self_attn.v_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[512,128] name='n302'
      %3 = Tensors.Reshape(Shape: [16, 2, 256, 128], %0): // U8[16,2,256,128] name='n312'
      %4 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %3): // U8[16,1,256,128] name='n313'
      %5 = Tensors.Reshape(Shape: [4096, 128], %4): // U8[4096,128] name='n314'
      %6 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %3): // U8[16,1,256,128] name='n315'
      %7 = Tensors.Reshape(Shape: [4096, 128], %6): // U8[4096,128] name='n316'
      %8 = Tensors.Concat(Axis: 0, %5, %1, %2, %7): // U8[9216,128] name='n317'
      %9 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 9216}, Transform: 'swizzle_block_scale', %8): // U8[9216,128] name='n317_swz'
      yield (%9)
    }
    constant_recipe constant_recipe_0047 // fingerprint=85d7a246e98a553e4103ec2decf9799db91e195d0755225d811fd12bd0278b1f
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.3.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00002-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.3.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00002-of-00006.safetensors')): // U8[1024,1024] name='n337'
      yield (%0)
    }
    constant_recipe constant_recipe_0048 // fingerprint=9fc78dcd0573361ec8529694e1cd0e1ef25495b2cd6ef66af0d78dd477a9032a
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.3.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[512,128] name='n329'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.3.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[512,128] name='n333'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n338'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n338_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0049 // fingerprint=c338c070e7ba45de76e39c05e793525b2f35500dc6c7f6830536d5c4fcaa7510
    {
      %0  = Distributed.ShardedView(NewType: f32[256], (B), [x:1], Partial: , const(f32[256] : splat(1.0))): // {f32[256], (B), [256], } name='n268.reshard.n269.1.0'
      %1  = Distributed.ShardedView(NewType: bf16[256], (B), [x:1], Partial: , WeightRef(bf16[256], 'llm.model.layers.3.self_attn.q_norm.weight', Source: 'model-00002-of-00006.safetensors')): // {bf16[256], (B), [256], } name='w_llm_model_layers_3_self_attn_q_norm_weight.reshard.layer_3_attention.6.0'
      %2  = Distributed.ShardedView(NewType: bf16[256], (B), [x:1], Partial: , WeightRef(bf16[256], 'llm.model.layers.3.self_attn.k_norm.weight', Source: 'model-00002-of-00006.safetensors')): // {bf16[256], (B), [256], } name='w_llm_model_layers_3_self_attn_k_norm_weight.reshard.layer_3_attention.7.0'
      %3  = Math.Add(PreOps: {lhs: fusion(value: bf16[256], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %1, %0): // {f32[256], (B), [256], } name='layer_3_attention.n269.constant'
      %4  = Math.Add(PreOps: {lhs: fusion(value: bf16[256], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %2, %0): // {f32[256], (B), [256], } name='layer_3_attention.n274.constant'
      %5  = Distributed.ShardedView(NewType: bf16[256], (B), [x:1], Partial: , WeightRef(bf16[256], 'llm.model.layers.7.self_attn.q_norm.weight', Source: 'model-00003-of-00006.safetensors')): // {bf16[256], (B), [256], } name='w_llm_model_layers_7_self_attn_q_norm_weight.reshard.layer_7_attention.6.0'
      %6  = Distributed.ShardedView(NewType: bf16[256], (B), [x:1], Partial: , WeightRef(bf16[256], 'llm.model.layers.7.self_attn.k_norm.weight', Source: 'model-00003-of-00006.safetensors')): // {bf16[256], (B), [256], } name='w_llm_model_layers_7_self_attn_k_norm_weight.reshard.layer_7_attention.7.0'
      %7  = Math.Add(PreOps: {lhs: fusion(value: bf16[256], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %5, %0): // {f32[256], (B), [256], } name='layer_7_attention.n269.constant'
      %8  = Math.Add(PreOps: {lhs: fusion(value: bf16[256], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %6, %0): // {f32[256], (B), [256], } name='layer_7_attention.n274.constant'
      %9  = Distributed.ShardedView(NewType: bf16[256], (B), [x:1], Partial: , WeightRef(bf16[256], 'llm.model.layers.11.self_attn.q_norm.weight', Source: 'model-00002-of-00006.safetensors')): // {bf16[256], (B), [256], } name='w_llm_model_layers_11_self_attn_q_norm_weight.reshard.layer_11_attention.6.0'
      %10 = Distributed.ShardedView(NewType: bf16[256], (B), [x:1], Partial: , WeightRef(bf16[256], 'llm.model.layers.11.self_attn.k_norm.weight', Source: 'model-00002-of-00006.safetensors')): // {bf16[256], (B), [256], } name='w_llm_model_layers_11_self_attn_k_norm_weight.reshard.layer_11_attention.7.0'
      %11 = Math.Add(PreOps: {lhs: fusion(value: bf16[256], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %9, %0): // {f32[256], (B), [256], } name='layer_11_attention.n269.constant'
      %12 = Math.Add(PreOps: {lhs: fusion(value: bf16[256], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %10, %0): // {f32[256], (B), [256], } name='layer_11_attention.n274.constant'
      %13 = Distributed.ShardedView(NewType: bf16[256], (B), [x:1], Partial: , WeightRef(bf16[256], 'llm.model.layers.15.self_attn.q_norm.weight', Source: 'model-00003-of-00006.safetensors')): // {bf16[256], (B), [256], } name='w_llm_model_layers_15_self_attn_q_norm_weight.reshard.layer_15_attention.6.0'
      %14 = Distributed.ShardedView(NewType: bf16[256], (B), [x:1], Partial: , WeightRef(bf16[256], 'llm.model.layers.15.self_attn.k_norm.weight', Source: 'model-00003-of-00006.safetensors')): // {bf16[256], (B), [256], } name='w_llm_model_layers_15_self_attn_k_norm_weight.reshard.layer_15_attention.7.0'
      %15 = Math.Add(PreOps: {lhs: fusion(value: bf16[256], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %13, %0): // {f32[256], (B), [256], } name='layer_15_attention.n269.constant'
      %16 = Math.Add(PreOps: {lhs: fusion(value: bf16[256], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %14, %0): // {f32[256], (B), [256], } name='layer_15_attention.n274.constant'
      %17 = Distributed.ShardedView(NewType: bf16[256], (B), [x:1], Partial: , WeightRef(bf16[256], 'llm.model.layers.19.self_attn.q_norm.weight', Source: 'model-00004-of-00006.safetensors')): // {bf16[256], (B), [256], } name='w_llm_model_layers_19_self_attn_q_norm_weight.reshard.layer_19_attention.6.0'
      %18 = Distributed.ShardedView(NewType: bf16[256], (B), [x:1], Partial: , WeightRef(bf16[256], 'llm.model.layers.19.self_attn.k_norm.weight', Source: 'model-00004-of-00006.safetensors')): // {bf16[256], (B), [256], } name='w_llm_model_layers_19_self_attn_k_norm_weight.reshard.layer_19_attention.7.0'
      %19 = Math.Add(PreOps: {lhs: fusion(value: bf16[256], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %17, %0): // {f32[256], (B), [256], } name='layer_19_attention.n269.constant'
      %20 = Math.Add(PreOps: {lhs: fusion(value: bf16[256], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %18, %0): // {f32[256], (B), [256], } name='layer_19_attention.n274.constant'
      %21 = Distributed.ShardedView(NewType: bf16[256], (B), [x:1], Partial: , WeightRef(bf16[256], 'llm.model.layers.23.self_attn.q_norm.weight', Source: 'model-00004-of-00006.safetensors')): // {bf16[256], (B), [256], } name='w_llm_model_layers_23_self_attn_q_norm_weight.reshard.layer_23_attention.6.0'
      %22 = Distributed.ShardedView(NewType: bf16[256], (B), [x:1], Partial: , WeightRef(bf16[256], 'llm.model.layers.23.self_attn.k_norm.weight', Source: 'model-00004-of-00006.safetensors')): // {bf16[256], (B), [256], } name='w_llm_model_layers_23_self_attn_k_norm_weight.reshard.layer_23_attention.7.0'
      %23 = Math.Add(PreOps: {lhs: fusion(value: bf16[256], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %21, %0): // {f32[256], (B), [256], } name='layer_23_attention.n269.constant'
      %24 = Math.Add(PreOps: {lhs: fusion(value: bf16[256], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %22, %0): // {f32[256], (B), [256], } name='layer_23_attention.n274.constant'
      %25 = Distributed.ShardedView(NewType: bf16[256], (B), [x:1], Partial: , WeightRef(bf16[256], 'llm.model.layers.27.self_attn.q_norm.weight', Source: 'model-00004-of-00006.safetensors')): // {bf16[256], (B), [256], } name='w_llm_model_layers_27_self_attn_q_norm_weight.reshard.layer_27_attention.6.0'
      %26 = Distributed.ShardedView(NewType: bf16[256], (B), [x:1], Partial: , WeightRef(bf16[256], 'llm.model.layers.27.self_attn.k_norm.weight', Source: 'model-00004-of-00006.safetensors')): // {bf16[256], (B), [256], } name='w_llm_model_layers_27_self_attn_k_norm_weight.reshard.layer_27_attention.7.0'
      %27 = Math.Add(PreOps: {lhs: fusion(value: bf16[256], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %25, %0): // {f32[256], (B), [256], } name='layer_27_attention.n269.constant'
      %28 = Math.Add(PreOps: {lhs: fusion(value: bf16[256], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %26, %0): // {f32[256], (B), [256], } name='layer_27_attention.n274.constant'
      %29 = Distributed.ShardedView(NewType: bf16[256], (B), [x:1], Partial: , WeightRef(bf16[256], 'llm.model.layers.31.self_attn.q_norm.weight', Source: 'model-00005-of-00006.safetensors')): // {bf16[256], (B), [256], } name='w_llm_model_layers_31_self_attn_q_norm_weight.reshard.layer_31_attention.6.0'
      %30 = Distributed.ShardedView(NewType: bf16[256], (B), [x:1], Partial: , WeightRef(bf16[256], 'llm.model.layers.31.self_attn.k_norm.weight', Source: 'model-00005-of-00006.safetensors')): // {bf16[256], (B), [256], } name='w_llm_model_layers_31_self_attn_k_norm_weight.reshard.layer_31_attention.7.0'
      %31 = Math.Add(PreOps: {lhs: fusion(value: bf16[256], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %29, %0): // {f32[256], (B), [256], } name='layer_31_attention.n269.constant'
      %32 = Math.Add(PreOps: {lhs: fusion(value: bf16[256], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %30, %0): // {f32[256], (B), [256], } name='layer_31_attention.n274.constant'
      %33 = Distributed.ShardedView(NewType: bf16[256], (B), [x:1], Partial: , WeightRef(bf16[256], 'llm.model.layers.35.self_attn.q_norm.weight', Source: 'model-00005-of-00006.safetensors')): // {bf16[256], (B), [256], } name='w_llm_model_layers_35_self_attn_q_norm_weight.reshard.layer_35_attention.6.0'
      %34 = Distributed.ShardedView(NewType: bf16[256], (B), [x:1], Partial: , WeightRef(bf16[256], 'llm.model.layers.35.self_attn.k_norm.weight', Source: 'model-00005-of-00006.safetensors')): // {bf16[256], (B), [256], } name='w_llm_model_layers_35_self_attn_k_norm_weight.reshard.layer_35_attention.7.0'
      %35 = Math.Add(PreOps: {lhs: fusion(value: bf16[256], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %33, %0): // {f32[256], (B), [256], } name='layer_35_attention.n269.constant'
      %36 = Math.Add(PreOps: {lhs: fusion(value: bf16[256], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %34, %0): // {f32[256], (B), [256], } name='layer_35_attention.n274.constant'
      %37 = Distributed.ShardedView(NewType: bf16[256], (B), [x:1], Partial: , WeightRef(bf16[256], 'llm.model.layers.39.self_attn.q_norm.weight', Source: 'model-00006-of-00006.safetensors')): // {bf16[256], (B), [256], } name='w_llm_model_layers_39_self_attn_q_norm_weight.reshard.layer_39_attention.6.0'
      %38 = Distributed.ShardedView(NewType: bf16[256], (B), [x:1], Partial: , WeightRef(bf16[256], 'llm.model.layers.39.self_attn.k_norm.weight', Source: 'model-00006-of-00006.safetensors')): // {bf16[256], (B), [256], } name='w_llm_model_layers_39_self_attn_k_norm_weight.reshard.layer_39_attention.7.0'
      %39 = Math.Add(PreOps: {lhs: fusion(value: bf16[256], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %37, %0): // {f32[256], (B), [256], } name='layer_39_attention.n269.constant'
      %40 = Math.Add(PreOps: {lhs: fusion(value: bf16[256], (B), [x:1], Partial: ) => Tensors.Cast(value, Dtype: 'float32')}, %38, %0): // {f32[256], (B), [256], } name='layer_39_attention.n274.constant'
      yield (%3, %4, %7, %8, %11, %12, %15, %16, %19, %20, %23, %24, %27, %28, %31, %32, %35, %36, %39, %40)
    }
    constant_recipe constant_recipe_0050 // fingerprint=67f45f5a51d830aeb4050148068f85c220a11ec8376298347895d92a2885edc6
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.4.mlp.gate.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0051 // fingerprint=5abb4fdff90ead4b0479abc64da623ff36ab8c4b3d99b73b45a50fe3d2245049
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.4.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0052 // fingerprint=9303dbf20bab2fcee270dc7ee669aed3ba4c082cb0c8995b3e6be65f1d952d3b
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.4.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[2048,32] name='n375'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n375_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0053 // fingerprint=d855c59aeb11f4b00326c778218b3a1e892a0d375f39c0db71db936e6f9a58bd
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.4.mlp.shared_expert_gate.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0054 // fingerprint=caabf9821eeb8cd677a1277bbfa885dbbf6e0c1464b0aa9c90bdb11147c5b82e
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.4.linear_attn.conv1d.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0055 // fingerprint=b996f29bd074492cb071d0a224fe26f2fcbf88204865407cbd75a25db1c1d9eb
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.4.linear_attn.A_log', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0056 // fingerprint=f220f7c956249e44c21db758885b290d5d464ef106670f870cb9b2238dcc802c
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.4.linear_attn.dt_bias', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0057 // fingerprint=072ae81ed8674afe7df9f3b4ad8e03194c9974dd73bb414f10c6913de0bfeef3
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.4.linear_attn.norm.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0058 // fingerprint=51c04a1d48682550fefde828a21801e8b1ea57de42c4149ff44ebc5949790edb
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.4.linear_attn.out_proj.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n379'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n380'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n381'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n381_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0059 // fingerprint=7b7d0974c5e005dd540acbd7ead1f6ba253e1458bbe11ca5e82a35e94cacbce1
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.4.linear_attn.in_proj_qkv.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n383'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n384'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n385'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.4.linear_attn.in_proj_z.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n386'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n387'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n388'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.4.linear_attn.in_proj_b.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n389'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n390'
      %8  = GetItem(%6, 1): // U8[32,128] name='n391'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.4.linear_attn.in_proj_a.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n392'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n393'
      %11 = GetItem(%9, 1): // U8[32,128] name='n394'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n395'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n396'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n396_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0060 // fingerprint=0c746af30a6ecdb9e8bb446fec9b096cb12fdb339d1544d77f086df62ed6816c
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.4.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00002-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.4.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00002-of-00006.safetensors')): // U8[1024,1024] name='n406'
      yield (%0)
    }
    constant_recipe constant_recipe_0061 // fingerprint=fb4233e26fbfa4a77459509c9b6d4a8ef4a477d92a76ea87fdb3cf779895b884
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.4.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[512,128] name='n398'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.4.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[512,128] name='n402'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n407'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n407_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0062 // fingerprint=d105c563c32ad36c31390c82e6a19f646b716c963883bc83e067e39c33f1285a
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.5.mlp.gate.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0063 // fingerprint=4e46d5621587cbe55057de044dfa0443790e2f66ba43f8b174e701f8b8d3b20c
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.5.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0064 // fingerprint=0024154e42507227ec6144f5c38e271551045054a5cb78a605b37c236341f19b
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.5.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[2048,32] name='n441'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n441_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0065 // fingerprint=985d7322b10d0045c894899c9022c8881c7b732ff60f0ad9d949f0d18d1d496c
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.5.mlp.shared_expert_gate.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0066 // fingerprint=e4724a895fe99e3bfae34bd1d3f9a4fddb15e57cc814e7bf7924c0a705f3f9c9
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.5.linear_attn.conv1d.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0067 // fingerprint=4c714ee6b5c3bd7b94df791aa800d2a282889c6c83aa99ab07d95d856258ad81
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.5.linear_attn.A_log', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0068 // fingerprint=3e1ab9da6f6840770d7f6333851b92ecda44029ec98a56dac1510ad2f3699381
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.5.linear_attn.dt_bias', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0069 // fingerprint=07c23818870214d6bfa19f4db6d64f6a670e0745ef39b6c9d119c2503a2f3436
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.5.linear_attn.norm.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0070 // fingerprint=96752daad05b29a096f6e5342a57028d985aaf084cae927f8ac764bc2c2625bc
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.5.linear_attn.out_proj.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n445'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n446'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n447'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n447_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0071 // fingerprint=c7ad4349f0d69eb29267f4cd390a875798354478c30615d7597128fcebf0e0c1
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.5.linear_attn.in_proj_qkv.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n449'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n450'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n451'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.5.linear_attn.in_proj_z.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n452'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n453'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n454'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.5.linear_attn.in_proj_b.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n455'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n456'
      %8  = GetItem(%6, 1): // U8[32,128] name='n457'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.5.linear_attn.in_proj_a.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n458'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n459'
      %11 = GetItem(%9, 1): // U8[32,128] name='n460'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n461'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n462'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n462_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0072 // fingerprint=a8290d8a6967b4a3b5b9a94e09f6885ee64c14b51b6f4c77711b483ad66ebe8b
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.5.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00002-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.5.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00002-of-00006.safetensors')): // U8[1024,1024] name='n472'
      yield (%0)
    }
    constant_recipe constant_recipe_0073 // fingerprint=d06dd6b11b50fdfcd337faff2563ebe29a9bc591a451be828cdc519eed69df81
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.5.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[512,128] name='n464'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.5.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[512,128] name='n468'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n473'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n473_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0074 // fingerprint=d6d54a63f46d9de706fedcc90d755fa6d687306448b511a8b043492ab934e16d
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.6.mlp.gate.weight', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0075 // fingerprint=64fff1f9365f8a0dc7eb6650f7f5cee9ed18cf4e9eb975b4c436a09e634ac540
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.6.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0076 // fingerprint=2e75ea0f042ca321bffc88fe14b06f966c7cd0d9a8aa84a97d0cc54dbea22dc0
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.6.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[2048,32] name='n507'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n507_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0077 // fingerprint=f134430dcb895afea15738b8e12eaa615fb262b10618b5699a54597262aadfba
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.6.mlp.shared_expert_gate.weight', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0078 // fingerprint=d42d27b62fc04da3dcc1935773db674eadccd57829c5eaaf29d74ae9ad9a59a9
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.6.linear_attn.conv1d.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0079 // fingerprint=118882e75917e170698969c7254111dbc5c22fc7037fddd07fbffb49bbc6e1a9
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.6.linear_attn.A_log', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0080 // fingerprint=d1525b2dc40d8b1ee3139d99254909f8524ed1dcb043825e284706625c958a5e
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.6.linear_attn.dt_bias', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0081 // fingerprint=cb1bf71867249886b9e4ad2625eba77bd77a47e62d6caaf47809b309de9834bb
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.6.linear_attn.norm.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0082 // fingerprint=cc1b46c96f636c3dd1174de49b7fee6655f0ab98b9c4522c850d16c67ec6b07c
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.6.linear_attn.out_proj.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n511'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n512'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n513'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n513_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0083 // fingerprint=c83d481d7ee70141263ba9cf35948e2633b2e6854584348a9e1dfaf3b4ddde46
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.6.linear_attn.in_proj_qkv.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n515'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n516'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n517'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.6.linear_attn.in_proj_z.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n518'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n519'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n520'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.6.linear_attn.in_proj_b.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n521'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n522'
      %8  = GetItem(%6, 1): // U8[32,128] name='n523'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.6.linear_attn.in_proj_a.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n524'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n525'
      %11 = GetItem(%9, 1): // U8[32,128] name='n526'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n527'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n528'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n528_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0084 // fingerprint=155219cca989537aeba816b96fa37994cc0d9809ade89a27f6c0e57f104c9048
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.6.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00003-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.6.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00003-of-00006.safetensors')): // U8[1024,1024] name='n538'
      yield (%0)
    }
    constant_recipe constant_recipe_0085 // fingerprint=0acb10384917a9d277c1470b4ce2adb3fbd064679baf18a6e7d33f2c4c17426a
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.6.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[512,128] name='n530'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.6.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[512,128] name='n534'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n539'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n539_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0086 // fingerprint=ef77b21c0fba4274d95999d5c1c5b09356fc85284b16d8f1f2be0886bce3f658
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.7.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0087 // fingerprint=ac3e0b06afcd60a13db517254105a8f6e11b9bc9545cb8106815f78dcc7df7c9
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.7.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[2048,32] name='n573'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n573_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0088 // fingerprint=353527a5b03c9632c42c9cb185567617cfdc579987456091b9531f79ecb0918d
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.7.mlp.shared_expert_gate.weight', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0089 // fingerprint=cea3bd8c1dd17481f81375c5ec7b0a687ed8b412a88736871d3967e544c21c3b
    {
      yield (WeightRef(U8[2048,2048], 'llm.model.layers.7.self_attn.o_proj.weight_packed', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0090 // fingerprint=1d23443be64713343c3250aaddba04be2fc81ace01342c707615ddbd913f8890
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,256], 'llm.model.layers.7.self_attn.o_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[2048,256] name='n577'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,256] name='n577_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0091 // fingerprint=9407cc660fa930daeeb5522ca82ad7ad0169dee603886c195cb321d29ecd0503
    {
      %0 = Tensors.Reshape(Shape: [16, 2, 256, 1024], WeightRef(U8[8192,1024], 'llm.model.layers.7.self_attn.q_proj.weight_packed', Source: 'model-00003-of-00006.safetensors')): // U8[16,2,256,1024] name='n593'
      %1 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %0): // U8[16,1,256,1024] name='n594'
      %2 = Tensors.Reshape(Shape: [4096, 1024], %1): // U8[4096,1024] name='n595'
      %3 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %0): // U8[16,1,256,1024] name='n596'
      %4 = Tensors.Reshape(Shape: [4096, 1024], %3): // U8[4096,1024] name='n597'
      %5 = Tensors.Concat(Axis: 0, %2, WeightRef(U8[512,1024], 'llm.model.layers.7.self_attn.k_proj.weight_packed', Source: 'model-00003-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.7.self_attn.v_proj.weight_packed', Source: 'model-00003-of-00006.safetensors'), %4): // U8[9216,1024] name='n598'
      yield (%5)
    }
    constant_recipe constant_recipe_0092 // fingerprint=34a2eb3214387c9d70c20a6bfe8020f908f1c3883a553a1bad18f1746e19a8b6
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[8192,128], 'llm.model.layers.7.self_attn.q_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[8192,128] name='n581'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.7.self_attn.k_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[512,128] name='n585'
      %2 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.7.self_attn.v_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[512,128] name='n589'
      %3 = Tensors.Reshape(Shape: [16, 2, 256, 128], %0): // U8[16,2,256,128] name='n599'
      %4 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %3): // U8[16,1,256,128] name='n600'
      %5 = Tensors.Reshape(Shape: [4096, 128], %4): // U8[4096,128] name='n601'
      %6 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %3): // U8[16,1,256,128] name='n602'
      %7 = Tensors.Reshape(Shape: [4096, 128], %6): // U8[4096,128] name='n603'
      %8 = Tensors.Concat(Axis: 0, %5, %1, %2, %7): // U8[9216,128] name='n604'
      %9 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 9216}, Transform: 'swizzle_block_scale', %8): // U8[9216,128] name='n604_swz'
      yield (%9)
    }
    constant_recipe constant_recipe_0093 // fingerprint=82941834a4274cb8df5d8dc0d2a8173d0d5afc0d434a79367293745bb469c2c2
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.7.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00003-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.7.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00003-of-00006.safetensors')): // U8[1024,1024] name='n624'
      yield (%0)
    }
    constant_recipe constant_recipe_0094 // fingerprint=4792915e7f9bcf0f5cda9218421ee8b569127b262090051a47e3a4dd40755e07
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.7.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[512,128] name='n616'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.7.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[512,128] name='n620'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n625'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n625_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0095 // fingerprint=d405e8d66179e2631447c52b81f4b4b7c09ba7af1b1e74e9a7a8ae99dedc7967
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.8.mlp.gate.weight', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0096 // fingerprint=8674c76d0bc74a50d40e82f60d872b3bcf15ad5cbdfd92a49ee7343bd2f3b502
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.8.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0097 // fingerprint=a3aea3cb58dd88798c1aed8a95e4457cdfc5a856da3d45a155663d454761c42c
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.8.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[2048,32] name='n635'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n635_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0098 // fingerprint=f58d57069627a3a2e938fff20ec34462b3c944e0b24b98f4bcc3d511bb4b6c82
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.8.mlp.shared_expert_gate.weight', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0099 // fingerprint=be9a37969de47edff808ad6b0c3bfe408300dd68cff3998dcfede4c062359b99
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.8.linear_attn.conv1d.weight', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0100 // fingerprint=2210eea0069527c353964e61366d87a5f0d1415ac743338a67c26c37ebfe8533
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.8.linear_attn.A_log', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0101 // fingerprint=91f07e6b25fd5f9b00d8b0141cefd7f4aed55b821a76717f406e87de6103e3ae
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.8.linear_attn.dt_bias', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0102 // fingerprint=8071a2be23be0ccb10d297a2a4415c2b8a3e41440fac6881536702a0aa08fcf8
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.8.linear_attn.norm.weight', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0103 // fingerprint=804ca18ca230afdb55b78c6f0c23dce2b801ca5edb34f4cb6e8dc8b250be0ef7
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.8.linear_attn.out_proj.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n639'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n640'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n641'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n641_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0104 // fingerprint=aa29777a32dcd87bff62bc189b950043c9a4db9b8052556aa347dc0bc6b797d5
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.8.linear_attn.in_proj_qkv.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n643'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n644'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n645'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.8.linear_attn.in_proj_z.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n646'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n647'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n648'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.8.linear_attn.in_proj_b.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n649'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n650'
      %8  = GetItem(%6, 1): // U8[32,128] name='n651'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.8.linear_attn.in_proj_a.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n652'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n653'
      %11 = GetItem(%9, 1): // U8[32,128] name='n654'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n655'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n656'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n656_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0105 // fingerprint=bf2d3979a69a0e9574725a268075ea5566b5e2c8d293f61e0ed1f485d00bc952
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.8.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00003-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.8.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00003-of-00006.safetensors')): // U8[1024,1024] name='n666'
      yield (%0)
    }
    constant_recipe constant_recipe_0106 // fingerprint=15bcdc832f578a3fb466e36cc1fff9c8da6ea5391f8ab164ef8c83815a409b2d
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.8.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[512,128] name='n658'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.8.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[512,128] name='n662'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n667'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n667_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0107 // fingerprint=deb83fdeec45babb5b7b2ebd06b0ec6dbd83d0ae8dd848e263b194943f2e676d
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.9.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0108 // fingerprint=fc30e0c596628ba620aa287b2410766f38b576431b86d9775869473be105d1b3
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.9.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[2048,32] name='n701'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n701_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0109 // fingerprint=6708820cfdb3c73fb5e688202cc06549fe01efabf08c325683c9f08cdaa2c2c3
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.9.mlp.shared_expert_gate.weight', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0110 // fingerprint=408ac5f97e317a3ca1712e04db14d498a11b7001a75fe7585ef5f9a747acf25a
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.9.linear_attn.conv1d.weight', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0111 // fingerprint=9df818ce799fd8a717446694a6dbafa07e4550013f1b169accd4bfc24466a1a3
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.9.linear_attn.A_log', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0112 // fingerprint=ee3e2f3c1412823985354f6300d9ca52de73955b64a63031a857a5242965948b
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.9.linear_attn.dt_bias', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0113 // fingerprint=31813d90e42a5c2a9ae8bcee26d40f2d61d9c35778e0620bc9a6037fe19a2414
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.9.linear_attn.norm.weight', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0114 // fingerprint=f4986ecf80486f099eccce1cf5dae1ada2f650fbb6390000a0af278b032d7870
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.9.linear_attn.out_proj.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n705'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n706'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n707'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n707_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0115 // fingerprint=cba169e952403c68190c371b3dcdbf69dd3f489f8b1d60e67cdb1e0f787f9dcf
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.9.linear_attn.in_proj_qkv.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n709'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n710'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n711'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.9.linear_attn.in_proj_z.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n712'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n713'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n714'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.9.linear_attn.in_proj_b.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n715'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n716'
      %8  = GetItem(%6, 1): // U8[32,128] name='n717'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.9.linear_attn.in_proj_a.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n718'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n719'
      %11 = GetItem(%9, 1): // U8[32,128] name='n720'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n721'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n722'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n722_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0116 // fingerprint=61c29b4ec2caf0c6005c8eb51612982990fa756217106c7200230be0b8848c03
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.9.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00003-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.9.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00003-of-00006.safetensors')): // U8[1024,1024] name='n732'
      yield (%0)
    }
    constant_recipe constant_recipe_0117 // fingerprint=7af7505ad99e7100a642f03b94cadb69e93d2cedb8d2ee77dbf441c099e7adb2
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.9.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[512,128] name='n724'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.9.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[512,128] name='n728'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n733'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n733_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0118 // fingerprint=230c99dd2c6615cda7a38860582d83d6dd0e2f530d6d72a2d42c4edc76591899
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.10.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0119 // fingerprint=09bc77fcf808ccc515535b31df50814197da6fb34a012ecb5d5becbf6395b4ad
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.10.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[2048,32] name='n740'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n740_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0120 // fingerprint=4eb8d6d5157d8da8d1253781b0210040ca98aaceb815af74a4097d5e058c785b
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.10.mlp.shared_expert_gate.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0121 // fingerprint=dc4d5150c4f7f395d4e9e0977ffd0bf293e08c80c88a112f7fed3cfbed549374
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.10.linear_attn.conv1d.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0122 // fingerprint=70e4f12c94b1dddf2af1157b1ced6ed0769d8126ddebe0a6d50e0336f2f94cdf
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.10.linear_attn.A_log', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0123 // fingerprint=8b9f87f83b30fdba00461e946a0bef27b6282ab598f7bb6e31d4a34b2752c8d7
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.10.linear_attn.dt_bias', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0124 // fingerprint=5e9ffffc87190ddee78625f51609689f554c8dceab91ed981a87b69b9a7eb6f9
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.10.linear_attn.norm.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0125 // fingerprint=7f471c18f59b870a2614bca0983598090e6272d7907d56541852c773a3903294
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.10.linear_attn.out_proj.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n744'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n745'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n746'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n746_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0126 // fingerprint=2737906ac4715bb85842e746998fafd54165fc609a0a95fdc7c6bc3f69c5894d
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.10.linear_attn.in_proj_qkv.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n748'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n749'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n750'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.10.linear_attn.in_proj_z.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n751'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n752'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n753'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.10.linear_attn.in_proj_b.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n754'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n755'
      %8  = GetItem(%6, 1): // U8[32,128] name='n756'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.10.linear_attn.in_proj_a.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n757'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n758'
      %11 = GetItem(%9, 1): // U8[32,128] name='n759'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n760'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n761'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n761_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0127 // fingerprint=474aafc76c91cc3d3580ae8b2e7f4653675212fc3e66f790a3f15bda23452ea7
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.10.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00002-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.10.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00002-of-00006.safetensors')): // U8[1024,1024] name='n771'
      yield (%0)
    }
    constant_recipe constant_recipe_0128 // fingerprint=2b8b1fe9b795149569e782b40c25d101d3e889102525378c6047c3f6969349c9
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.10.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[512,128] name='n763'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.10.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[512,128] name='n767'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n772'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n772_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0129 // fingerprint=3a9e6b51d513bbf915d104e8122530928203a56529568d12f97286aa033c9713
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.11.mlp.gate.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0130 // fingerprint=2c3f9237b1a044270a0d15000479c56f30e5f16bd0abf44141977ed63af3d690
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.11.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0131 // fingerprint=505cab6cb8ee5d6212062f9de358254c5ab45090dfad4e00c7aadc46265457b4
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.11.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[2048,32] name='n779'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n779_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0132 // fingerprint=dfa4b4cd17eaf0ad4fb0fe671f88b8c394f4495ebb04a7633808c76e66b31cfd
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.11.mlp.shared_expert_gate.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0133 // fingerprint=4a9a2dc9049a56b017fdc893e617b7be6db804e481eb60573d6f3ae8dd8a4f74
    {
      yield (WeightRef(U8[2048,2048], 'llm.model.layers.11.self_attn.o_proj.weight_packed', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0134 // fingerprint=6d4a599d583a60f632fd4f34940b6a9479e91f83e940a77e9febb6025100f6e7
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,256], 'llm.model.layers.11.self_attn.o_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[2048,256] name='n783'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,256] name='n783_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0135 // fingerprint=3e672b149fe78db58d7c1ba69c23144a7afdb1790dcb2fff7ff449cefa71ef80
    {
      %0 = Tensors.Reshape(Shape: [16, 2, 256, 1024], WeightRef(U8[8192,1024], 'llm.model.layers.11.self_attn.q_proj.weight_packed', Source: 'model-00002-of-00006.safetensors')): // U8[16,2,256,1024] name='n799'
      %1 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %0): // U8[16,1,256,1024] name='n800'
      %2 = Tensors.Reshape(Shape: [4096, 1024], %1): // U8[4096,1024] name='n801'
      %3 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %0): // U8[16,1,256,1024] name='n802'
      %4 = Tensors.Reshape(Shape: [4096, 1024], %3): // U8[4096,1024] name='n803'
      %5 = Tensors.Concat(Axis: 0, %2, WeightRef(U8[512,1024], 'llm.model.layers.11.self_attn.k_proj.weight_packed', Source: 'model-00002-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.11.self_attn.v_proj.weight_packed', Source: 'model-00002-of-00006.safetensors'), %4): // U8[9216,1024] name='n804'
      yield (%5)
    }
    constant_recipe constant_recipe_0136 // fingerprint=ee283fd2f46fdefe4b802dcf1ea846ca8585bdcd30a316d1c3dfe660fbad26a0
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[8192,128], 'llm.model.layers.11.self_attn.q_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[8192,128] name='n787'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.11.self_attn.k_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[512,128] name='n791'
      %2 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.11.self_attn.v_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[512,128] name='n795'
      %3 = Tensors.Reshape(Shape: [16, 2, 256, 128], %0): // U8[16,2,256,128] name='n805'
      %4 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %3): // U8[16,1,256,128] name='n806'
      %5 = Tensors.Reshape(Shape: [4096, 128], %4): // U8[4096,128] name='n807'
      %6 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %3): // U8[16,1,256,128] name='n808'
      %7 = Tensors.Reshape(Shape: [4096, 128], %6): // U8[4096,128] name='n809'
      %8 = Tensors.Concat(Axis: 0, %5, %1, %2, %7): // U8[9216,128] name='n810'
      %9 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 9216}, Transform: 'swizzle_block_scale', %8): // U8[9216,128] name='n810_swz'
      yield (%9)
    }
    constant_recipe constant_recipe_0137 // fingerprint=1ccfbd30c98bfe8c9277ae30a5f6083bc3ab91b01b154c4efccfa14c6c6cfede
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.11.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00002-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.11.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00002-of-00006.safetensors')): // U8[1024,1024] name='n830'
      yield (%0)
    }
    constant_recipe constant_recipe_0138 // fingerprint=97566345dca880cfb80fa2f688ca78ed0549bf3a07ec27693ee4462f83f2ac4c
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.11.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[512,128] name='n822'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.11.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[512,128] name='n826'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n831'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n831_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0139 // fingerprint=80b4349d240156e9206e92f5203f6ff46e91b3e95901b77b916bbac9826bb2ea
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.12.mlp.gate.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0140 // fingerprint=efbf13e318f2eb45ad2f143d7b2d43fbf13565305c8b32880db2368360c3eca3
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.12.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0141 // fingerprint=40e72f9c14bb2a4852344936d8395a5092e60d9f73cdfb37cdd140bb8abe2490
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.12.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[2048,32] name='n868'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n868_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0142 // fingerprint=ced22218a452a99ad21701fa7196f39841e3b502aea6f61a6346060f272b8c77
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.12.mlp.shared_expert_gate.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0143 // fingerprint=90d77e9a67034c30106caabe5b7a88243c2e435333c0e83411ada41daf1a354e
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.12.linear_attn.conv1d.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0144 // fingerprint=f54aaf42903d24f3414001209d771e46e48d8a0247698ed9c3d884ffd5605898
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.12.linear_attn.A_log', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0145 // fingerprint=168c8ff487dc80db2b810b11fdb0321dd43904cbd1152aab0b074a25e377bfd9
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.12.linear_attn.dt_bias', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0146 // fingerprint=171e3c94c666774877f32bf830793ee30f2a3a86ff352109c3a56a3e780fbea2
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.12.linear_attn.norm.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0147 // fingerprint=022dd2fbdd4c097de09560f6262c3248fd87a7564d30b313bd3ebfb2c431d45e
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.12.linear_attn.out_proj.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n872'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n873'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n874'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n874_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0148 // fingerprint=a80319ea0becf9bc4bfec3c3603b7fe1998e8ccb89f63354b1f3aa95a87f1a2b
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.12.linear_attn.in_proj_qkv.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n876'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n877'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n878'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.12.linear_attn.in_proj_z.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n879'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n880'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n881'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.12.linear_attn.in_proj_b.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n882'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n883'
      %8  = GetItem(%6, 1): // U8[32,128] name='n884'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.12.linear_attn.in_proj_a.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n885'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n886'
      %11 = GetItem(%9, 1): // U8[32,128] name='n887'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n888'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n889'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n889_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0149 // fingerprint=3d60f6e7262397c676fd276f161e7f953a92564ef010b552d943874b527be2fb
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.12.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00002-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.12.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00002-of-00006.safetensors')): // U8[1024,1024] name='n899'
      yield (%0)
    }
    constant_recipe constant_recipe_0150 // fingerprint=b2c0dc7799b61933d812c98195c9e8bc954be091510c1a57acab5db1c4f16237
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.12.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[512,128] name='n891'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.12.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00002-of-00006.safetensors')): // U8[512,128] name='n895'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n900'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n900_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0151 // fingerprint=242b7b236e0bbee4418298ae2cbbca8d088218cfde6126471a62058366386fd9
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.13.mlp.gate.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0152 // fingerprint=a04abd2b0199ff183ddd2024f32f27b4d2d5bb13bf596307307fe274c5ca0439
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.13.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0153 // fingerprint=28f8c9cd04552c6cc64cd742f6e9a9a69239972bff02c658c3ce2d3c816e310d
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.13.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[2048,32] name='n934'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n934_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0154 // fingerprint=a04349bafad0705bf8710e7e926da815158ccdffa88629f387736a3225717f0b
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.13.mlp.shared_expert_gate.weight', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0155 // fingerprint=bf5650f085f29565451aca391b64fca14ddc643141587a2d5e09abe7303499b4
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.13.linear_attn.conv1d.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0156 // fingerprint=52bb775e7edac6604e7d29acd38acbe869bde7e72905c75f0c4bfcf0bf015564
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.13.linear_attn.A_log', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0157 // fingerprint=b38ab113e3df23837f59a6d1d0b1e75394b468251c003200a061603fffc9a0cd
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.13.linear_attn.dt_bias', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0158 // fingerprint=c65676303654d57a48c6887f97e6effa7fcd562a2c5c0562c617bd6cc2421ff4
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.13.linear_attn.norm.weight', Source: 'model-00002-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0159 // fingerprint=de6445710493644774392d2dbccf962ab2cd84a2f6331fbb74ba7ff85b16fdad
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.13.linear_attn.out_proj.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n938'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n939'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n940'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n940_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0160 // fingerprint=a3459246c2ae3f023e501ee8441804e21557718fe27f60adb476c4a1a46f1d48
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.13.linear_attn.in_proj_qkv.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n942'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n943'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n944'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.13.linear_attn.in_proj_z.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n945'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n946'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n947'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.13.linear_attn.in_proj_b.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n948'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n949'
      %8  = GetItem(%6, 1): // U8[32,128] name='n950'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.13.linear_attn.in_proj_a.weight', Source: 'model-00002-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n951'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n952'
      %11 = GetItem(%9, 1): // U8[32,128] name='n953'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n954'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n955'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n955_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0161 // fingerprint=83ec783282aad124db2e133e15e19658e4b1956982a5e2fb747cd542163fa6a1
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.13.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00003-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.13.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00003-of-00006.safetensors')): // U8[1024,1024] name='n965'
      yield (%0)
    }
    constant_recipe constant_recipe_0162 // fingerprint=e0c74b38fd205b94b03be3eb04dc5cb756d8ccfc90c0bc46fd5b687a477bda1f
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.13.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[512,128] name='n957'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.13.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[512,128] name='n961'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n966'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n966_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0163 // fingerprint=1afaa5fa4103b6a2a58b77e6c89dd5095ef52f208f39d1faea071d75d5f63ca3
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.14.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0164 // fingerprint=478bb87206c35fa007c87b97154186b259aa493c298c108c6d1002a43930f5d0
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.14.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[2048,32] name='n1000'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n1000_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0165 // fingerprint=151a08d383e60e01064a1fdd40412a434b80c0673aa2af5575bb7c1a8a3304ec
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.14.mlp.shared_expert_gate.weight', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0166 // fingerprint=d3108de9124d6ca179e4648d475e162950d787f93f972b49d7d3b47cadec806a
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.14.linear_attn.conv1d.weight', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0167 // fingerprint=1631aefbbfd442f07d1eb209c08528bf75ba093b3705c009300382c249890ba7
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.14.linear_attn.A_log', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0168 // fingerprint=4ebfe9c48dab6ec686a86087be411e0fcd8ec59c59a6c0e7ab5103f01de3c123
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.14.linear_attn.dt_bias', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0169 // fingerprint=6e9b301931cc4655be670656058d963776aecf81e1ec74f139eb2b6306d0aeb7
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.14.linear_attn.norm.weight', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0170 // fingerprint=f97941d8b4fe0cf72c5d8b7fa9f5df2086927491b8f5c0522245a4c0e1073474
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.14.linear_attn.out_proj.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n1004'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n1005'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n1006'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n1006_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0171 // fingerprint=f58596cce0effcf01a9aef238e4fc700c746bc2eb7422d3a2094e017203d9614
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.14.linear_attn.in_proj_qkv.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n1008'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n1009'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n1010'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.14.linear_attn.in_proj_z.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n1011'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n1012'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n1013'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.14.linear_attn.in_proj_b.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n1014'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n1015'
      %8  = GetItem(%6, 1): // U8[32,128] name='n1016'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.14.linear_attn.in_proj_a.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n1017'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n1018'
      %11 = GetItem(%9, 1): // U8[32,128] name='n1019'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n1020'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n1021'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n1021_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0172 // fingerprint=14f12979bea70b3021ff9ff507d9c2563df3f25bf7651d00d99f309dfc1a7659
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.14.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00003-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.14.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00003-of-00006.safetensors')): // U8[1024,1024] name='n1031'
      yield (%0)
    }
    constant_recipe constant_recipe_0173 // fingerprint=47e3c67564b4030ba3b472ed6347ff032851dff07a8974dce6b4a067e23c67c3
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.14.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[512,128] name='n1023'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.14.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[512,128] name='n1027'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n1032'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n1032_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0174 // fingerprint=321985467a9d92ba28c971af53ffec5730f4a43a5d5a409e5b6dfae3226d1453
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.15.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0175 // fingerprint=a362d0b9f89c05ee82e1477704d4961b6e41930397232fb42d6a164a26ee7896
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.15.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[2048,32] name='n1039'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n1039_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0176 // fingerprint=7f4c70aaab5dcbec2eae2c1d1a8dc6e1ade7a05cdcd0aff0e8457a2306dc014e
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.15.mlp.shared_expert_gate.weight', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0177 // fingerprint=a8a500b719e289063e8d383b988e9782c3b8476a8538af57730c00b799ddbd86
    {
      yield (WeightRef(U8[2048,2048], 'llm.model.layers.15.self_attn.o_proj.weight_packed', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0178 // fingerprint=f7986724e6d9a520af6e76d26170b5875174b460bff2084d90528529dbeabb11
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,256], 'llm.model.layers.15.self_attn.o_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[2048,256] name='n1043'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,256] name='n1043_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0179 // fingerprint=b36a7e70f88f079c50051d97dedbe171bd800ee3c1f69e25bc6206da1a02d14b
    {
      %0 = Tensors.Reshape(Shape: [16, 2, 256, 1024], WeightRef(U8[8192,1024], 'llm.model.layers.15.self_attn.q_proj.weight_packed', Source: 'model-00003-of-00006.safetensors')): // U8[16,2,256,1024] name='n1059'
      %1 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %0): // U8[16,1,256,1024] name='n1060'
      %2 = Tensors.Reshape(Shape: [4096, 1024], %1): // U8[4096,1024] name='n1061'
      %3 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %0): // U8[16,1,256,1024] name='n1062'
      %4 = Tensors.Reshape(Shape: [4096, 1024], %3): // U8[4096,1024] name='n1063'
      %5 = Tensors.Concat(Axis: 0, %2, WeightRef(U8[512,1024], 'llm.model.layers.15.self_attn.k_proj.weight_packed', Source: 'model-00003-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.15.self_attn.v_proj.weight_packed', Source: 'model-00003-of-00006.safetensors'), %4): // U8[9216,1024] name='n1064'
      yield (%5)
    }
    constant_recipe constant_recipe_0180 // fingerprint=2a3721c96655d8a1a7903206918f3d857a2831a976a86a55a2a41fac82386167
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[8192,128], 'llm.model.layers.15.self_attn.q_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[8192,128] name='n1047'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.15.self_attn.k_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[512,128] name='n1051'
      %2 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.15.self_attn.v_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[512,128] name='n1055'
      %3 = Tensors.Reshape(Shape: [16, 2, 256, 128], %0): // U8[16,2,256,128] name='n1065'
      %4 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %3): // U8[16,1,256,128] name='n1066'
      %5 = Tensors.Reshape(Shape: [4096, 128], %4): // U8[4096,128] name='n1067'
      %6 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %3): // U8[16,1,256,128] name='n1068'
      %7 = Tensors.Reshape(Shape: [4096, 128], %6): // U8[4096,128] name='n1069'
      %8 = Tensors.Concat(Axis: 0, %5, %1, %2, %7): // U8[9216,128] name='n1070'
      %9 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 9216}, Transform: 'swizzle_block_scale', %8): // U8[9216,128] name='n1070_swz'
      yield (%9)
    }
    constant_recipe constant_recipe_0181 // fingerprint=86d4b7ab49c3490198b42e1b620885ca10cfe89a8b9063140baa8270d6145f99
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.15.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00003-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.15.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00003-of-00006.safetensors')): // U8[1024,1024] name='n1090'
      yield (%0)
    }
    constant_recipe constant_recipe_0182 // fingerprint=bd89753b2bc343f81b80ef6836bb1cbfc58b5d1e12c26fbda3a674cbfe26ae8b
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.15.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[512,128] name='n1082'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.15.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[512,128] name='n1086'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n1091'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n1091_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0183 // fingerprint=5784c55aa8053f16aa0004d34a44e2f892d7fbce4957a68357f3cbc5a07d425a
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.16.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0184 // fingerprint=f0426de77e2b9b6b7265a17f7e2f4a358a088b46e5cbefa4ba182fddd3ec5957
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.16.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[2048,32] name='n1101'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n1101_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0185 // fingerprint=697eb1822ccb7efcad43743253e0bcc21274812f56424eb314aa239638f17a5b
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.16.mlp.shared_expert_gate.weight', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0186 // fingerprint=f188f3cecbd9dd5536e11b93713332c2133d8eeea7d8bf9a5d3e63e9cbe6de51
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.16.linear_attn.conv1d.weight', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0187 // fingerprint=4c8511ed32367f5c2a34c6ac789c09d8794dc30c736359ef9a9eac2e586c65e3
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.16.linear_attn.A_log', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0188 // fingerprint=840360b868a67cc613bfadf68f2fdfd78257443e03788b9b1c57d9a86346bb2f
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.16.linear_attn.dt_bias', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0189 // fingerprint=3ae43ecb00a42c246efa39b1cdefef3202a65dbb3b7bcfea075822dec01115c9
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.16.linear_attn.norm.weight', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0190 // fingerprint=f7ac3d1ddfb01b1efbbe0aa9cb62b81248d9c48e64330f0f9ae66461a9a801f9
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.16.linear_attn.out_proj.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n1105'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n1106'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n1107'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n1107_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0191 // fingerprint=24af3860c5947f517aac731b27084c27fc657af8c11be8ba2a456717b2e15bfa
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.16.linear_attn.in_proj_qkv.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n1109'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n1110'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n1111'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.16.linear_attn.in_proj_z.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n1112'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n1113'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n1114'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.16.linear_attn.in_proj_b.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n1115'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n1116'
      %8  = GetItem(%6, 1): // U8[32,128] name='n1117'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.16.linear_attn.in_proj_a.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n1118'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n1119'
      %11 = GetItem(%9, 1): // U8[32,128] name='n1120'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n1121'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n1122'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n1122_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0192 // fingerprint=71c02853fc87f99b9c9b341d6bf67517ffd2ed512d093200a5c0522f3cd1e203
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.16.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00003-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.16.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00003-of-00006.safetensors')): // U8[1024,1024] name='n1132'
      yield (%0)
    }
    constant_recipe constant_recipe_0193 // fingerprint=48c857d2da21815110996578d160f7c6ab8f276a6c0859f9383498ab92c232a3
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.16.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[512,128] name='n1124'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.16.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[512,128] name='n1128'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n1133'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n1133_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0194 // fingerprint=4beb7d74a62e484b82f6a517129325be8bdcd084a22c52f239c7be85dfced1f6
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.17.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0195 // fingerprint=985b75ad7de8f785aeedb67dc4dac1ae13c7ed0d7cfc0f1d3324f4e58c26726c
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.17.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[2048,32] name='n1140'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n1140_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0196 // fingerprint=d610adbd2f1515fefaac2604e24e35ee2658be54794a7a486d9a9ccac57fdbae
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.17.mlp.shared_expert_gate.weight', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0197 // fingerprint=677e299127f91e244b3171d3a834eaf8266adaa11d3151221b89d9219f683396
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.17.linear_attn.conv1d.weight', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0198 // fingerprint=6ba6c322672937f9cc2ab3af62c24c3bb08861088a469550f6724ff7929ca357
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.17.linear_attn.A_log', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0199 // fingerprint=7ddd940fa7b4dd36b4f388f90d496ba90084245201d3514a2b342a70ffbbf8a0
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.17.linear_attn.dt_bias', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0200 // fingerprint=6aa67a63d27eae042e5c7c44978ad44a202a3a06549e26cc414e1d27baa30374
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.17.linear_attn.norm.weight', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0201 // fingerprint=1a9f2bf34ca2e3b703098b514c0edea1c5f79ff98d08e98b657ed132c3fea86d
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.17.linear_attn.out_proj.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n1144'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n1145'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n1146'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n1146_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0202 // fingerprint=7b608e3df7c2e6d1d0f682555fce792c35e9cec1b7427819d03b5602c49e9c69
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.17.linear_attn.in_proj_qkv.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n1148'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n1149'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n1150'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.17.linear_attn.in_proj_z.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n1151'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n1152'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n1153'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.17.linear_attn.in_proj_b.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n1154'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n1155'
      %8  = GetItem(%6, 1): // U8[32,128] name='n1156'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.17.linear_attn.in_proj_a.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n1157'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n1158'
      %11 = GetItem(%9, 1): // U8[32,128] name='n1159'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n1160'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n1161'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n1161_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0203 // fingerprint=3043c64e99b0cec9c3b46a5addc21566e9e0f604080b0a01c8fb02a6880f67f5
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.17.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00003-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.17.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00003-of-00006.safetensors')): // U8[1024,1024] name='n1171'
      yield (%0)
    }
    constant_recipe constant_recipe_0204 // fingerprint=8323e81bba99918777ed53cc5aee7671723dad502940a8c57995e4b2ef2b79ed
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.17.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[512,128] name='n1163'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.17.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[512,128] name='n1167'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n1172'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n1172_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0205 // fingerprint=73552cde6c2de72b896985f7048f372b56c5e683e3dde123c21f743df1ed90a6
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.18.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0206 // fingerprint=0e1bf953d4d6f2787971c02348c178994eba3d4988509dbab8c1e6c5287d9599
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.18.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[2048,32] name='n1179'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n1179_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0207 // fingerprint=bd33f104daabb1b620aeebd26d27b29c9446ef2ead1d16f3c444cf0fc86c83c3
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.18.mlp.shared_expert_gate.weight', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0208 // fingerprint=026da3c019f2e1c6f19e87be3464127142ddb9ad87a5ae337fc325157abd3935
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.18.linear_attn.conv1d.weight', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0209 // fingerprint=c3cc0ad12529c2e82d1b114fb953055c771fd2249d487ab7b6168cf2fd01384f
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.18.linear_attn.A_log', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0210 // fingerprint=506e3aa24e9350ff4565da8b0d145e52bd92ea6e2df58a97c3bee4ab28aa3d6c
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.18.linear_attn.dt_bias', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0211 // fingerprint=368c718691b6a34e2731173df19e94b190f6c36ff55c488d9c76c0a5a35e0e74
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.18.linear_attn.norm.weight', Source: 'model-00003-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0212 // fingerprint=61b65363822e711497017bb8c94c37843fb49144983b69476f750500808055e0
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.18.linear_attn.out_proj.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n1183'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n1184'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n1185'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n1185_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0213 // fingerprint=a24000e5db4c8bdcf4fff0a30d11ef6c86d9c6cb74900f860e97fc301817c62c
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.18.linear_attn.in_proj_qkv.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n1187'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n1188'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n1189'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.18.linear_attn.in_proj_z.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n1190'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n1191'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n1192'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.18.linear_attn.in_proj_b.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n1193'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n1194'
      %8  = GetItem(%6, 1): // U8[32,128] name='n1195'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.18.linear_attn.in_proj_a.weight', Source: 'model-00003-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n1196'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n1197'
      %11 = GetItem(%9, 1): // U8[32,128] name='n1198'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n1199'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n1200'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n1200_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0214 // fingerprint=1aef77194644c09f9d1be06c7dd6e1248bf339aa309565a1b3a949f12a573c81
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.18.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00003-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.18.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00003-of-00006.safetensors')): // U8[1024,1024] name='n1210'
      yield (%0)
    }
    constant_recipe constant_recipe_0215 // fingerprint=91a7c9eed9e83c46b779dc05bf2d82f5ce2ac5ec19c3289c1f3994e1c5ffee0c
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.18.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[512,128] name='n1202'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.18.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00003-of-00006.safetensors')): // U8[512,128] name='n1206'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n1211'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n1211_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0216 // fingerprint=079997aa8e7aa33e9ffa16a26669d567592d3ced6c37a7db76005202e9329a20
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.19.mlp.gate.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0217 // fingerprint=60e9ba5dad6166eb001518474fa92a2fd02243a692b607a3f30327d1d8cffd24
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.19.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0218 // fingerprint=5046018b395776b44a632e835c71269bdecea3b7c83ca3b624523c41a1801933
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.19.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[2048,32] name='n1218'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n1218_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0219 // fingerprint=734d8938906ff4d4196088af6dcc1c3337ea8dfe7792daa532329c473bf5b28f
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.19.mlp.shared_expert_gate.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0220 // fingerprint=9657afcbda96d002a955c7facacb895b371df746a1ab54fec39ae114e013eada
    {
      yield (WeightRef(U8[2048,2048], 'llm.model.layers.19.self_attn.o_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0221 // fingerprint=cb720f56b3332e04bc7113afaf5ddba4fe4f39a8f55bba3fc24babafcc6dbc28
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,256], 'llm.model.layers.19.self_attn.o_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[2048,256] name='n1222'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,256] name='n1222_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0222 // fingerprint=6e228ebbc50371ba7be3389de3741a3338526b55502e4c60d9c384029cc9409a
    {
      %0 = Tensors.Reshape(Shape: [16, 2, 256, 1024], WeightRef(U8[8192,1024], 'llm.model.layers.19.self_attn.q_proj.weight_packed', Source: 'model-00004-of-00006.safetensors')): // U8[16,2,256,1024] name='n1238'
      %1 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %0): // U8[16,1,256,1024] name='n1239'
      %2 = Tensors.Reshape(Shape: [4096, 1024], %1): // U8[4096,1024] name='n1240'
      %3 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %0): // U8[16,1,256,1024] name='n1241'
      %4 = Tensors.Reshape(Shape: [4096, 1024], %3): // U8[4096,1024] name='n1242'
      %5 = Tensors.Concat(Axis: 0, %2, WeightRef(U8[512,1024], 'llm.model.layers.19.self_attn.k_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.19.self_attn.v_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'), %4): // U8[9216,1024] name='n1243'
      yield (%5)
    }
    constant_recipe constant_recipe_0223 // fingerprint=9b787747c48bcf33031ccf1b54a25c6d57f409cdefa3498e758eab69ee623b4f
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[8192,128], 'llm.model.layers.19.self_attn.q_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[8192,128] name='n1226'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.19.self_attn.k_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[512,128] name='n1230'
      %2 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.19.self_attn.v_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[512,128] name='n1234'
      %3 = Tensors.Reshape(Shape: [16, 2, 256, 128], %0): // U8[16,2,256,128] name='n1244'
      %4 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %3): // U8[16,1,256,128] name='n1245'
      %5 = Tensors.Reshape(Shape: [4096, 128], %4): // U8[4096,128] name='n1246'
      %6 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %3): // U8[16,1,256,128] name='n1247'
      %7 = Tensors.Reshape(Shape: [4096, 128], %6): // U8[4096,128] name='n1248'
      %8 = Tensors.Concat(Axis: 0, %5, %1, %2, %7): // U8[9216,128] name='n1249'
      %9 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 9216}, Transform: 'swizzle_block_scale', %8): // U8[9216,128] name='n1249_swz'
      yield (%9)
    }
    constant_recipe constant_recipe_0224 // fingerprint=b1979eecc32e090bc7f4d790a18d6e690eb4ca2a407f7a33a46b1b5f294841fd
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.19.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.19.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00004-of-00006.safetensors')): // U8[1024,1024] name='n1269'
      yield (%0)
    }
    constant_recipe constant_recipe_0225 // fingerprint=0a472ced188e78981de46ec3491abf174460f8515831ed9cefe27deff1c25307
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.19.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[512,128] name='n1261'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.19.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[512,128] name='n1265'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n1270'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n1270_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0226 // fingerprint=4412fa7f458edfbbb3124c7768e12d37445c1c518d94fc4a93cd0dcfbf2a72c4
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.20.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0227 // fingerprint=7d7cb65dd73420996fd09103c2e0199d81fcb0b7abf12094f334417d45001daf
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.20.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[2048,32] name='n1307'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n1307_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0228 // fingerprint=ffe72152065f2423bc26173418479f5d406dfa68781ba05dcb9ae3aa279b7bd2
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.20.mlp.shared_expert_gate.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0229 // fingerprint=1d82b043d5a6165c4357d27f7321ab191e84e317aafad713bd75720af36cce91
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.20.linear_attn.conv1d.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0230 // fingerprint=ca79cbff37acbf5794037251bf0f8ed7d268c155c364aad2e3af8118f2404d09
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.20.linear_attn.A_log', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0231 // fingerprint=7a2d6051d504b330964a24faf80855f0ee2ba53a8cffc168f5134548fbfc686b
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.20.linear_attn.dt_bias', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0232 // fingerprint=ed20738f499a2da03bb31aa2ee1424306f0bede5411adcfef0c1781e9d2c6c89
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.20.linear_attn.norm.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0233 // fingerprint=5bf6b2a9320bfddefc0ee2489aa0df155f264693eac58507bf9fc957e80542c2
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.20.linear_attn.out_proj.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n1311'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n1312'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n1313'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n1313_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0234 // fingerprint=f99381fff29062ea900cad2198ee710ebaf5e7237736b6389adf16d74c55dab9
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.20.linear_attn.in_proj_qkv.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n1315'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n1316'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n1317'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.20.linear_attn.in_proj_z.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n1318'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n1319'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n1320'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.20.linear_attn.in_proj_b.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n1321'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n1322'
      %8  = GetItem(%6, 1): // U8[32,128] name='n1323'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.20.linear_attn.in_proj_a.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n1324'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n1325'
      %11 = GetItem(%9, 1): // U8[32,128] name='n1326'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n1327'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n1328'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n1328_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0235 // fingerprint=9a85fabe705643099e6e9108e976ac2419dcf4a1c0e90089bde9bec8aa2f1500
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.20.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.20.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00004-of-00006.safetensors')): // U8[1024,1024] name='n1338'
      yield (%0)
    }
    constant_recipe constant_recipe_0236 // fingerprint=eefa6d25b1f6496ab3970c87364c10f6058bb567fe6f17c5bd3e08d55542fb16
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.20.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[512,128] name='n1330'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.20.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[512,128] name='n1334'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n1339'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n1339_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0237 // fingerprint=3502e4c3e22ae21e6d659b0c3eb8d78fc89b5e021f706f36d16fa1121e36ad67
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.21.mlp.gate.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0238 // fingerprint=60f17ea2fd1af69e1eb50d3552700abfbe079f98d1185e60ef966f639a8a6f2f
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.21.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0239 // fingerprint=1fe3ecbc417155e5edf62297bfd58892b6e7b8c4da2dafec71a9c447ee75bd80
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.21.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[2048,32] name='n1346'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n1346_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0240 // fingerprint=5dfb99851f4f3695ad5639c17ab312cd77bd79aec724392596fde2c7a8d312ab
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.21.mlp.shared_expert_gate.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0241 // fingerprint=1b42a24f2af8dc8652bc8f0df9632f1707c998d9db1fff2be55904a214417848
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.21.linear_attn.conv1d.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0242 // fingerprint=b67ebc112acbbddf3becaf561bdb328e272fe63f283e46e3d9170d07e67f4154
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.21.linear_attn.A_log', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0243 // fingerprint=b3b30ea5c7fca470fca9a2b001e3d02beb74bf8366f5bd48c8c2c5d14de42ce4
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.21.linear_attn.dt_bias', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0244 // fingerprint=5663ca6b36e4d6f6d5ebe5e51b6756fbf8d73f8945a8aff2d79d86cb99c2690d
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.21.linear_attn.norm.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0245 // fingerprint=6d71d9bea5066aa088caf2932c3f9f18cf993a6deea1b7098ba648651dfbc89b
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.21.linear_attn.out_proj.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n1350'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n1351'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n1352'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n1352_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0246 // fingerprint=adf2d154a317c35acc54a9fecd83894ee7d06a152f0057e79dc0b9f98835f91d
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.21.linear_attn.in_proj_qkv.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n1354'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n1355'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n1356'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.21.linear_attn.in_proj_z.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n1357'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n1358'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n1359'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.21.linear_attn.in_proj_b.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n1360'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n1361'
      %8  = GetItem(%6, 1): // U8[32,128] name='n1362'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.21.linear_attn.in_proj_a.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n1363'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n1364'
      %11 = GetItem(%9, 1): // U8[32,128] name='n1365'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n1366'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n1367'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n1367_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0247 // fingerprint=dff95cfa3d6c539e7494d9ed1d1d1a3427b77dcd6f3643a010ed2be30111c6fb
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.21.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.21.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00004-of-00006.safetensors')): // U8[1024,1024] name='n1377'
      yield (%0)
    }
    constant_recipe constant_recipe_0248 // fingerprint=502b075ecc0cf38b9b5d08d0c71377fd9d97bfa37a6b772753181c01ddd05cda
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.21.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[512,128] name='n1369'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.21.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[512,128] name='n1373'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n1378'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n1378_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0249 // fingerprint=7b85b0e513e3d755e7b505dfaaddc2e304ee7fdbdc66a84ed4fe79213c1e904b
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.22.mlp.gate.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0250 // fingerprint=9c0fdbc055b66f9cd77e3413a418d5e9a98ac3919b1055cdf76737f0181c7eaa
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.22.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0251 // fingerprint=27ee7c64163d75f65562682a87e9e18d6c6900ce76bf720969932dc8d45a8fc3
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.22.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[2048,32] name='n1412'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n1412_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0252 // fingerprint=b8ac38eae4cd7fbc9591014c7132dcc09f7f6446334f9291d0c5fce44908ba91
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.22.mlp.shared_expert_gate.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0253 // fingerprint=613d6068d160ba9036c297a95288479a54823f621db30749a2741b38885f02e2
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.22.linear_attn.conv1d.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0254 // fingerprint=40cad86b24b8c9152d9b39109acebbd3d2a613bc00d6860d3394e3bc1fd93339
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.22.linear_attn.A_log', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0255 // fingerprint=fbb1ea6c285846cc167f6406deb35a13c5bddded201f4e86f32bb4615b8deffa
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.22.linear_attn.dt_bias', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0256 // fingerprint=210fbaf11bb15727522ba4a39b07ad0a20ba8218efbf4d7c67918b223a7c48e9
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.22.linear_attn.norm.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0257 // fingerprint=5527ebb39ccf1871d9f47f072ba83054e93ff6c2ec83234180b06025015c3bf3
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.22.linear_attn.out_proj.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n1416'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n1417'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n1418'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n1418_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0258 // fingerprint=02a2ad29ec0ab7635d81b0ebd4229ffa70ab457bf639a5cf477af48dd3ec1c4f
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.22.linear_attn.in_proj_qkv.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n1420'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n1421'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n1422'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.22.linear_attn.in_proj_z.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n1423'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n1424'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n1425'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.22.linear_attn.in_proj_b.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n1426'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n1427'
      %8  = GetItem(%6, 1): // U8[32,128] name='n1428'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.22.linear_attn.in_proj_a.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n1429'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n1430'
      %11 = GetItem(%9, 1): // U8[32,128] name='n1431'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n1432'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n1433'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n1433_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0259 // fingerprint=d1a5f9b0157fe465156b527020c04ea0845efe5dee0fbe32750c7605a36d1cb4
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.22.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.22.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00004-of-00006.safetensors')): // U8[1024,1024] name='n1443'
      yield (%0)
    }
    constant_recipe constant_recipe_0260 // fingerprint=29f5bd2d21b6d6e908bacc8340923cf40716028706fac5f89b42bcf3550ee59e
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.22.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[512,128] name='n1435'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.22.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[512,128] name='n1439'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n1444'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n1444_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0261 // fingerprint=c53a7633a5721db0d06e22ab377446f09a7b388f0b6a8e8696df80e9d53d2a9c
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.23.mlp.gate.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0262 // fingerprint=0403c47b525961c443f5ef159417e20627151376b3961975032d74630dbac9ca
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.23.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0263 // fingerprint=d6600b8f162a7de2f193bf0c346bb0381be0b8ec432fafd641998c5fd010cb4e
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.23.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[2048,32] name='n1478'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n1478_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0264 // fingerprint=bfb88027377911e2597787f95bcc819ffad5d5e00ad64ab55e79682e68177410
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.23.mlp.shared_expert_gate.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0265 // fingerprint=4929434dd1e66ce670da71058e4cc7671ab72842ba8b931b7a9e80c6101fb156
    {
      yield (WeightRef(U8[2048,2048], 'llm.model.layers.23.self_attn.o_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0266 // fingerprint=8464ca54df83a4f69fe3be2ca45b3cc33344d72d69e6e8141526a99be591d5ca
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,256], 'llm.model.layers.23.self_attn.o_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[2048,256] name='n1482'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,256] name='n1482_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0267 // fingerprint=22f550ff0d442c1c721712448330d8d6556698441be737c354956ad95fcea8b1
    {
      %0 = Tensors.Reshape(Shape: [16, 2, 256, 1024], WeightRef(U8[8192,1024], 'llm.model.layers.23.self_attn.q_proj.weight_packed', Source: 'model-00004-of-00006.safetensors')): // U8[16,2,256,1024] name='n1498'
      %1 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %0): // U8[16,1,256,1024] name='n1499'
      %2 = Tensors.Reshape(Shape: [4096, 1024], %1): // U8[4096,1024] name='n1500'
      %3 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %0): // U8[16,1,256,1024] name='n1501'
      %4 = Tensors.Reshape(Shape: [4096, 1024], %3): // U8[4096,1024] name='n1502'
      %5 = Tensors.Concat(Axis: 0, %2, WeightRef(U8[512,1024], 'llm.model.layers.23.self_attn.k_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.23.self_attn.v_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'), %4): // U8[9216,1024] name='n1503'
      yield (%5)
    }
    constant_recipe constant_recipe_0268 // fingerprint=04f65f445ac2ba14c9905276cca7e954d31b682ffa62e66a224ddbe266cde9e1
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[8192,128], 'llm.model.layers.23.self_attn.q_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[8192,128] name='n1486'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.23.self_attn.k_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[512,128] name='n1490'
      %2 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.23.self_attn.v_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[512,128] name='n1494'
      %3 = Tensors.Reshape(Shape: [16, 2, 256, 128], %0): // U8[16,2,256,128] name='n1504'
      %4 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %3): // U8[16,1,256,128] name='n1505'
      %5 = Tensors.Reshape(Shape: [4096, 128], %4): // U8[4096,128] name='n1506'
      %6 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %3): // U8[16,1,256,128] name='n1507'
      %7 = Tensors.Reshape(Shape: [4096, 128], %6): // U8[4096,128] name='n1508'
      %8 = Tensors.Concat(Axis: 0, %5, %1, %2, %7): // U8[9216,128] name='n1509'
      %9 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 9216}, Transform: 'swizzle_block_scale', %8): // U8[9216,128] name='n1509_swz'
      yield (%9)
    }
    constant_recipe constant_recipe_0269 // fingerprint=ab82fb128654c3ca8701240a8f2cdc92100a7e06c103758d7ff806d0d8481ca1
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.23.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.23.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00004-of-00006.safetensors')): // U8[1024,1024] name='n1529'
      yield (%0)
    }
    constant_recipe constant_recipe_0270 // fingerprint=debe92a2a3613a4e47d6d9c9bd0d3bf629178853b1ca04b94efdfd9343766aee
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.23.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[512,128] name='n1521'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.23.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[512,128] name='n1525'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n1530'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n1530_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0271 // fingerprint=1c61a673feb979ecf70811e69929593cf9452fafa6881f212a22e34833328917
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.24.mlp.gate.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0272 // fingerprint=382d7ceb2a9ea4386287ea76f5d9b8b521bfa9b86721a02f66392c841cad60a8
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.24.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0273 // fingerprint=250a2e7dae5809fe9122d5e86ae0cab491ff4ef87331b974edc5e788a421244d
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.24.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[2048,32] name='n1567'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n1567_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0274 // fingerprint=0cccb08f95ffb29e1548ad0074dd168f53f56ac9d76b9995910469e78d2563fe
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.24.mlp.shared_expert_gate.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0275 // fingerprint=fa295215cb4e54602dadf86cb60097691d14dd656d49bcad7614ccac6a82508b
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.24.linear_attn.conv1d.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0276 // fingerprint=0b583f9bda6a54271d33d7693049a2f61f330be35f1e5266996c222a5b233c8b
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.24.linear_attn.A_log', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0277 // fingerprint=9f2d62e0844be8dbce5fc9faa177f4ea676961400403dedfd40b3329b61ada2a
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.24.linear_attn.dt_bias', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0278 // fingerprint=8344a701b6d5b39568fee6069dfab37e46f33facd62b62dce78d53c7f970e5ba
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.24.linear_attn.norm.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0279 // fingerprint=7783d685802d45b7f97f788c57e6e9db1a9512af35387766513678b3d17b5f27
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.24.linear_attn.out_proj.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n1571'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n1572'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n1573'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n1573_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0280 // fingerprint=396420e2db6ca3733694293531d3f0dbed06dfb48f81d8439179104f34b8f667
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.24.linear_attn.in_proj_qkv.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n1575'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n1576'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n1577'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.24.linear_attn.in_proj_z.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n1578'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n1579'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n1580'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.24.linear_attn.in_proj_b.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n1581'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n1582'
      %8  = GetItem(%6, 1): // U8[32,128] name='n1583'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.24.linear_attn.in_proj_a.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n1584'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n1585'
      %11 = GetItem(%9, 1): // U8[32,128] name='n1586'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n1587'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n1588'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n1588_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0281 // fingerprint=fada16be57452b67c8fec809fc117755affa6ba14611806a37e7ab8f4697cd2a
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.24.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.24.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00004-of-00006.safetensors')): // U8[1024,1024] name='n1598'
      yield (%0)
    }
    constant_recipe constant_recipe_0282 // fingerprint=7551f1802cd519c985096abea45c4311ff8a29cd9e6d83cd54f82b7d37d2592d
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.24.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[512,128] name='n1590'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.24.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[512,128] name='n1594'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n1599'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n1599_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0283 // fingerprint=2a864831febe78eb7137f32cb8e46e4fa1375604afc5319c62f8ba6c846a7438
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.25.mlp.gate.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0284 // fingerprint=d6f724d95dc27c9a13791fe218900be60484cc03a0c18f9fd5276e4ef04dc63e
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.25.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0285 // fingerprint=c95d6080c42aefc9ac552ab1eb6250b4c6b3edbb7cd0371868ff818522347c2d
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.25.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[2048,32] name='n1633'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n1633_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0286 // fingerprint=9b98e632897c08b1dbf72bf3e1e856a7a2e1af7bbd6f0c60e6a6b3b13fdc6716
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.25.mlp.shared_expert_gate.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0287 // fingerprint=a930b2c741cccd38cdc2c360500adc4c399f6b2b89cb8a0a21f55a5e4c6a96d0
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.25.linear_attn.conv1d.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0288 // fingerprint=a2f6d1bc2a87617350d16a4c5fa9aff331c1f37d0f73b265b628e1643bf41fc1
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.25.linear_attn.A_log', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0289 // fingerprint=83511ba3d2871d374192b437be29094b7dd94e2390e54b8000a7480b790b7254
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.25.linear_attn.dt_bias', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0290 // fingerprint=0363538969087e993e05101ceb9849aa3ae3c74afdd9c760fd046284f69c887c
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.25.linear_attn.norm.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0291 // fingerprint=978bbb611cfa8bd580329e7cb0f0b7f7773a6347248253a16beef61cee9ad7eb
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.25.linear_attn.out_proj.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n1637'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n1638'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n1639'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n1639_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0292 // fingerprint=0d5e5452e246571bfe476b61f3a4ae4d07f37bcdf199a9cd39e1ac007675483d
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.25.linear_attn.in_proj_qkv.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n1641'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n1642'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n1643'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.25.linear_attn.in_proj_z.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n1644'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n1645'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n1646'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.25.linear_attn.in_proj_b.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n1647'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n1648'
      %8  = GetItem(%6, 1): // U8[32,128] name='n1649'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.25.linear_attn.in_proj_a.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n1650'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n1651'
      %11 = GetItem(%9, 1): // U8[32,128] name='n1652'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n1653'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n1654'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n1654_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0293 // fingerprint=033546a7212f0601b27b9b8c696357864aedb9595ce846ac399dd5978c94678e
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.25.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.25.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00004-of-00006.safetensors')): // U8[1024,1024] name='n1664'
      yield (%0)
    }
    constant_recipe constant_recipe_0294 // fingerprint=e63b7a42e013239a380e227bb9e00ec11e88ed9fe76bb4499dcb52e3edff10e2
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.25.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[512,128] name='n1656'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.25.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[512,128] name='n1660'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n1665'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n1665_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0295 // fingerprint=9535a863cbb21d23c5d9e46326d909ade2e4f346732ab4209f1001ab081496a3
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.26.mlp.gate.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0296 // fingerprint=05df8c26a1dc74d31a25b79917101f90957207ad0dbb7fa1e2890826cae7a091
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.26.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0297 // fingerprint=9d46dfa727d895af8743159aa24d6f3e859412bcb2aac5a31e1c39f7be05acd7
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.26.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[2048,32] name='n1699'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n1699_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0298 // fingerprint=7b665db4de82bffbc54faded6217a33caab2c56f2ec9b192bebc76c5f9f1a41a
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.26.mlp.shared_expert_gate.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0299 // fingerprint=ec554d60c87b215fb19d1fbd449abdb119829c2cb71ff1647a5be9f2132923b7
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.26.linear_attn.conv1d.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0300 // fingerprint=636efc3f8e7b46010acd8aa2b32a13beb899f1c5e420222b15031d4d12a3a9b9
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.26.linear_attn.A_log', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0301 // fingerprint=84e8357dc391d0c96b9928d32136efc2a1dbdd170607d42afa2889fa37c946d7
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.26.linear_attn.dt_bias', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0302 // fingerprint=56eb4360f203328c3dbb27f21ff4e1e837b85e311e9386500848c96482941eca
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.26.linear_attn.norm.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0303 // fingerprint=a8dfb5656cecbb2f01565bbc040e86cf2a7e9434728bc2014233dae4344dd770
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.26.linear_attn.out_proj.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n1703'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n1704'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n1705'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n1705_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0304 // fingerprint=b5eccfdd8673f179e36bef97b6e4257287f8c23f23ec68b152452395f93084db
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.26.linear_attn.in_proj_qkv.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n1707'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n1708'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n1709'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.26.linear_attn.in_proj_z.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n1710'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n1711'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n1712'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.26.linear_attn.in_proj_b.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n1713'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n1714'
      %8  = GetItem(%6, 1): // U8[32,128] name='n1715'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.26.linear_attn.in_proj_a.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n1716'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n1717'
      %11 = GetItem(%9, 1): // U8[32,128] name='n1718'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n1719'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n1720'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n1720_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0305 // fingerprint=01c07960d4970714035f13e6c3f1492f4350af8a46dca830a6af7b31ae177fdf
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.26.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.26.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00004-of-00006.safetensors')): // U8[1024,1024] name='n1730'
      yield (%0)
    }
    constant_recipe constant_recipe_0306 // fingerprint=6791b9160dc62ee04ec6f2872bec6d6c9f9539a0c108bc5989163d68ede6b8b8
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.26.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[512,128] name='n1722'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.26.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[512,128] name='n1726'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n1731'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n1731_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0307 // fingerprint=521f36a88d171f25a401ecbc8e0fd63f9a52bd47cd6afd2ee6ce5a94c7fbd6b4
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.27.mlp.gate.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0308 // fingerprint=6ba6f7ce4d1a008e17488cc5fa66cf755d43b8d9e28820ba449af62d99617fda
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.27.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0309 // fingerprint=02c7235f49ee6733d59f2ad15eb20e3381315f1f49468956cf3ca66d221fd49f
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.27.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[2048,32] name='n1765'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n1765_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0310 // fingerprint=41683adea7be301fe954bca69ab3f9e07b4c857bd0a6b2a49097e97112520a62
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.27.mlp.shared_expert_gate.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0311 // fingerprint=2b286bf7ab01aa603828c6851f1ba8fc23fa2b9b1ac998606899bee3ea9f86e5
    {
      yield (WeightRef(U8[2048,2048], 'llm.model.layers.27.self_attn.o_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0312 // fingerprint=68c049ce4ab6e30246646beef62da8d3a4dd5758da65a70ef95ed766a50cca12
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,256], 'llm.model.layers.27.self_attn.o_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[2048,256] name='n1769'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,256] name='n1769_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0313 // fingerprint=47229a8131725a0a36c5d97a5d0581dbdbd3762f2346095b3de2c3176b0731b7
    {
      %0 = Tensors.Reshape(Shape: [16, 2, 256, 1024], WeightRef(U8[8192,1024], 'llm.model.layers.27.self_attn.q_proj.weight_packed', Source: 'model-00004-of-00006.safetensors')): // U8[16,2,256,1024] name='n1785'
      %1 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %0): // U8[16,1,256,1024] name='n1786'
      %2 = Tensors.Reshape(Shape: [4096, 1024], %1): // U8[4096,1024] name='n1787'
      %3 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %0): // U8[16,1,256,1024] name='n1788'
      %4 = Tensors.Reshape(Shape: [4096, 1024], %3): // U8[4096,1024] name='n1789'
      %5 = Tensors.Concat(Axis: 0, %2, WeightRef(U8[512,1024], 'llm.model.layers.27.self_attn.k_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.27.self_attn.v_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'), %4): // U8[9216,1024] name='n1790'
      yield (%5)
    }
    constant_recipe constant_recipe_0314 // fingerprint=dfcefd73b0596d605f66f055a85fb5e6a950d7c62a988114505f468f79043153
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[8192,128], 'llm.model.layers.27.self_attn.q_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[8192,128] name='n1773'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.27.self_attn.k_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[512,128] name='n1777'
      %2 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.27.self_attn.v_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[512,128] name='n1781'
      %3 = Tensors.Reshape(Shape: [16, 2, 256, 128], %0): // U8[16,2,256,128] name='n1791'
      %4 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %3): // U8[16,1,256,128] name='n1792'
      %5 = Tensors.Reshape(Shape: [4096, 128], %4): // U8[4096,128] name='n1793'
      %6 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %3): // U8[16,1,256,128] name='n1794'
      %7 = Tensors.Reshape(Shape: [4096, 128], %6): // U8[4096,128] name='n1795'
      %8 = Tensors.Concat(Axis: 0, %5, %1, %2, %7): // U8[9216,128] name='n1796'
      %9 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 9216}, Transform: 'swizzle_block_scale', %8): // U8[9216,128] name='n1796_swz'
      yield (%9)
    }
    constant_recipe constant_recipe_0315 // fingerprint=7bd8f823d50ecb73c5357ecb4af2d1732dc1c42301a1509aceb25d5426ae6869
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.27.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00004-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.27.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00004-of-00006.safetensors')): // U8[1024,1024] name='n1816'
      yield (%0)
    }
    constant_recipe constant_recipe_0316 // fingerprint=403f7aa13bc4eb0d23073208fd2c6637d9ce754f56e12cb5d2e3700dcbc161d6
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.27.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[512,128] name='n1808'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.27.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00004-of-00006.safetensors')): // U8[512,128] name='n1812'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n1817'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n1817_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0317 // fingerprint=bb50f4b7b5bb26bb14ca20f4a25984eae1b6f58ac1fcbf82713152664ca059fa
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.28.mlp.gate.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0318 // fingerprint=b3b14afc77fae85fa3779d1c1c5602d843939fdba050a18aa55465ba25462e03
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.28.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0319 // fingerprint=ed466073b1e339db732054a64f1e10e5690aa6808d0ebcd30523df00b15967b8
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.28.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[2048,32] name='n1854'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n1854_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0320 // fingerprint=89b2aeafd0af6e35a6f40073de2c4489d518f1ca07c787b43e5e061d9aa362ca
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.28.mlp.shared_expert_gate.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0321 // fingerprint=1ab6f41f379b9349f7cbc4a8fcc9a9ae34a38c4cfaecdbd235ddef5a6c6c1ff8
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.28.linear_attn.conv1d.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0322 // fingerprint=df0a79a9e798e474a9e114602ee19873f0ccc01a79413541099ed48bdbff8be4
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.28.linear_attn.A_log', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0323 // fingerprint=acd02aa8c6b461f9a623bec52b32260c6fb73a4d004ff15a903109b8f013f934
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.28.linear_attn.dt_bias', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0324 // fingerprint=7f553c714f2f800d07a43086762064940f14b2f216b6057c3d02d251840e3079
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.28.linear_attn.norm.weight', Source: 'model-00004-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0325 // fingerprint=88f8daad14fd7ed79ead5d466785786b2c2614669c0c84dc522d0c23527437c3
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.28.linear_attn.out_proj.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n1858'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n1859'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n1860'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n1860_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0326 // fingerprint=dd148128e454dd1bb60a53ff0220f263876b99a8c41babf70d1763ba266fbac3
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.28.linear_attn.in_proj_qkv.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n1862'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n1863'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n1864'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.28.linear_attn.in_proj_z.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n1865'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n1866'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n1867'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.28.linear_attn.in_proj_b.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n1868'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n1869'
      %8  = GetItem(%6, 1): // U8[32,128] name='n1870'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.28.linear_attn.in_proj_a.weight', Source: 'model-00004-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n1871'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n1872'
      %11 = GetItem(%9, 1): // U8[32,128] name='n1873'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n1874'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n1875'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n1875_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0327 // fingerprint=d67a6c19daec306935862d1d12a171e74eecc9be4c05cf0acd34343c8a0cb242
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.28.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00005-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.28.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00005-of-00006.safetensors')): // U8[1024,1024] name='n1885'
      yield (%0)
    }
    constant_recipe constant_recipe_0328 // fingerprint=74c82566b965cc81a97bce962229873c188acc9b73fa7d2eb500c0d49ea528f6
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.28.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[512,128] name='n1877'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.28.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[512,128] name='n1881'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n1886'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n1886_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0329 // fingerprint=bc40a5c1d01996098df35353277b4457b33a5e357b0500848c7f0b2516f83a55
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.29.mlp.gate.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0330 // fingerprint=ed752529e5eecfcde2aea3ceb5f9378bf4f1aa7c64a24828da8429e56f107d6c
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.29.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0331 // fingerprint=2535279ca8dbf71ee1fa0212b878d6a6e8e00eff890702a59435faff17b3bdbf
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.29.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[2048,32] name='n1920'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n1920_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0332 // fingerprint=53ee73ad763ef5b0349a5d9026cdde20b96b259f7d08cf93f57c785379e5e645
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.29.mlp.shared_expert_gate.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0333 // fingerprint=73675533c2aa4dc55874047a6ed9b272045a1403e59646c0514b1d11c9e2ec9d
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.29.linear_attn.conv1d.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0334 // fingerprint=e118bf0d1051082970a4fa2098b63bd35adb4fdaba1fe2c0b4c6cd1e0113349a
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.29.linear_attn.A_log', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0335 // fingerprint=fe8641d3423b8bdd4ea1a6e6c6d29f606da38bfe2e4d8619b08a0fb10d8df9e8
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.29.linear_attn.dt_bias', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0336 // fingerprint=4b35575f509aefe992ad7b3bc0fc3c44b13ae4e429929965e58eeb52c8c312e2
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.29.linear_attn.norm.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0337 // fingerprint=d0899bc4e58e03d803be406d5bfbf973123569997f0a9c7de50a471b5f981614
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.29.linear_attn.out_proj.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n1924'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n1925'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n1926'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n1926_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0338 // fingerprint=24d8713176413ad4c153c9540b007a70d4cd4d5651890612af12908a3bc003fd
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.29.linear_attn.in_proj_qkv.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n1928'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n1929'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n1930'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.29.linear_attn.in_proj_z.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n1931'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n1932'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n1933'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.29.linear_attn.in_proj_b.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n1934'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n1935'
      %8  = GetItem(%6, 1): // U8[32,128] name='n1936'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.29.linear_attn.in_proj_a.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n1937'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n1938'
      %11 = GetItem(%9, 1): // U8[32,128] name='n1939'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n1940'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n1941'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n1941_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0339 // fingerprint=be70a67f4a1419a9ae6064b4ec1839610928a48706db32e5db57fa4798c55313
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.29.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00005-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.29.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00005-of-00006.safetensors')): // U8[1024,1024] name='n1951'
      yield (%0)
    }
    constant_recipe constant_recipe_0340 // fingerprint=9b8550ccfc895d3052a677591da0e8fffbdddffcee06a36aca05d614f5c33f9f
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.29.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[512,128] name='n1943'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.29.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[512,128] name='n1947'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n1952'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n1952_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0341 // fingerprint=f02f9066dc3bf58adb2c913b9ca3edc02277858278ded77d0e970e164eff342e
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.30.mlp.gate.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0342 // fingerprint=796a0e8aee46390e84a695413e0b79a0683a5ff23d3c589246e5ccd28cb27b36
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.30.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0343 // fingerprint=41b2d9da072bee3ea2b5ec49255a42d8a321d9a264615368c99089af7bd321f2
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.30.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[2048,32] name='n1986'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n1986_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0344 // fingerprint=7ff169a0db48802134a7d44057fce4551cf021291ae4057afb68c5cfe825f517
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.30.mlp.shared_expert_gate.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0345 // fingerprint=87f636b192cd6f85c91fe54f30b00332f8cb197e8739f79938fe494559c3b011
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.30.linear_attn.conv1d.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0346 // fingerprint=fd16e72690b420cc85059c0361d28980e91ecf28690fd250ea80bf39685c488d
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.30.linear_attn.A_log', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0347 // fingerprint=ed22d866ff71c73b979a8bc681d3136a4508aa6ed21a5ad8648d0477b5a0d0e6
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.30.linear_attn.dt_bias', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0348 // fingerprint=ff2a72281fc79d8602b6cb240950aec3bf236ad64f356d0e1db06eb0e3cbacae
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.30.linear_attn.norm.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0349 // fingerprint=51d2ef304e1777b8c3c1b40a2193dacfa631681ea1f5d6a7b43a23847bdd21b2
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.30.linear_attn.out_proj.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n1990'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n1991'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n1992'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n1992_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0350 // fingerprint=797a0d12420376639c90b7c48bfef4d17d8c01cceca5e6dcd52c2ec9036f1a0a
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.30.linear_attn.in_proj_qkv.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n1994'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n1995'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n1996'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.30.linear_attn.in_proj_z.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n1997'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n1998'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n1999'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.30.linear_attn.in_proj_b.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n2000'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n2001'
      %8  = GetItem(%6, 1): // U8[32,128] name='n2002'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.30.linear_attn.in_proj_a.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n2003'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n2004'
      %11 = GetItem(%9, 1): // U8[32,128] name='n2005'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n2006'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n2007'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n2007_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0351 // fingerprint=35f1d143d6164b0f9fba9971cffd31ad241f47be1772159509d92195732658e1
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.30.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00005-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.30.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00005-of-00006.safetensors')): // U8[1024,1024] name='n2017'
      yield (%0)
    }
    constant_recipe constant_recipe_0352 // fingerprint=caaebe3c40f59020fc9c8ead09cafa5b63a58bcae7f94c760911a88cadc55fa6
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.30.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[512,128] name='n2009'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.30.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[512,128] name='n2013'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n2018'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n2018_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0353 // fingerprint=9137477e89a280c28644a87e159ac7f07dd1f869fa479344699b4856c40d41d6
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.31.mlp.gate.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0354 // fingerprint=d6f82db1adc04346e1137b14aa1b797764cc1ae4aff3e0bd5e90615d40739183
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.31.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0355 // fingerprint=5484aff0d825b2800cb1e5bd2941712f7a27c94d567b3bbaf4920e340b24e963
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.31.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[2048,32] name='n2052'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n2052_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0356 // fingerprint=25fd4885b84d75e4b9badd3fce7079b7e1fc6ecfe6fd363319d7ba1d27013a30
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.31.mlp.shared_expert_gate.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0357 // fingerprint=7d86a656c729075893a4a3cc5042ed9b5d2697004aa2f22168810a1e887d1c36
    {
      yield (WeightRef(U8[2048,2048], 'llm.model.layers.31.self_attn.o_proj.weight_packed', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0358 // fingerprint=2458b340fd4d08aca368e4554996545be774717260d6b7c5865081b56a779e3b
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,256], 'llm.model.layers.31.self_attn.o_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[2048,256] name='n2056'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,256] name='n2056_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0359 // fingerprint=3bd7a10e7ac029150575d8fcaf879c8a1b64a52aaff5eff5b25b28ef1ef03a54
    {
      %0 = Tensors.Reshape(Shape: [16, 2, 256, 1024], WeightRef(U8[8192,1024], 'llm.model.layers.31.self_attn.q_proj.weight_packed', Source: 'model-00005-of-00006.safetensors')): // U8[16,2,256,1024] name='n2072'
      %1 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %0): // U8[16,1,256,1024] name='n2073'
      %2 = Tensors.Reshape(Shape: [4096, 1024], %1): // U8[4096,1024] name='n2074'
      %3 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %0): // U8[16,1,256,1024] name='n2075'
      %4 = Tensors.Reshape(Shape: [4096, 1024], %3): // U8[4096,1024] name='n2076'
      %5 = Tensors.Concat(Axis: 0, %2, WeightRef(U8[512,1024], 'llm.model.layers.31.self_attn.k_proj.weight_packed', Source: 'model-00005-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.31.self_attn.v_proj.weight_packed', Source: 'model-00005-of-00006.safetensors'), %4): // U8[9216,1024] name='n2077'
      yield (%5)
    }
    constant_recipe constant_recipe_0360 // fingerprint=1617dde5fa3f5b61e7b63e39bdbbd4ebe4f10f4f6bbcc8fc05dcfef11042b9e8
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[8192,128], 'llm.model.layers.31.self_attn.q_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[8192,128] name='n2060'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.31.self_attn.k_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[512,128] name='n2064'
      %2 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.31.self_attn.v_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[512,128] name='n2068'
      %3 = Tensors.Reshape(Shape: [16, 2, 256, 128], %0): // U8[16,2,256,128] name='n2078'
      %4 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %3): // U8[16,1,256,128] name='n2079'
      %5 = Tensors.Reshape(Shape: [4096, 128], %4): // U8[4096,128] name='n2080'
      %6 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %3): // U8[16,1,256,128] name='n2081'
      %7 = Tensors.Reshape(Shape: [4096, 128], %6): // U8[4096,128] name='n2082'
      %8 = Tensors.Concat(Axis: 0, %5, %1, %2, %7): // U8[9216,128] name='n2083'
      %9 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 9216}, Transform: 'swizzle_block_scale', %8): // U8[9216,128] name='n2083_swz'
      yield (%9)
    }
    constant_recipe constant_recipe_0361 // fingerprint=cb4a313a10dc4a07123d2cabb9c347ed2611bc979a9eb030ca0fb7d59345f54d
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.31.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00005-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.31.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00005-of-00006.safetensors')): // U8[1024,1024] name='n2103'
      yield (%0)
    }
    constant_recipe constant_recipe_0362 // fingerprint=7fdb578716a214613da41eea2207b82f9477cde9d1e667ecd155f9fa287a2566
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.31.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[512,128] name='n2095'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.31.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[512,128] name='n2099'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n2104'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n2104_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0363 // fingerprint=94be3bda95ab53f2be46b070fe6a8d6b5b1d289ee5b36b0c6880a428d2a006c8
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.32.mlp.gate.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0364 // fingerprint=e865455827d32fdcfe21f4f2f82de3df2dc8790adbad9036d229c33705d99722
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.32.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0365 // fingerprint=416f14538b34a2e397cf38ff417fb2e4c2cf8d868c61d253fec789af8530a1d0
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.32.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[2048,32] name='n2141'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n2141_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0366 // fingerprint=301fd9a0819ae51925a1bdcf04234b771dd380ee3aa8913135eba57a0b82eb8f
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.32.mlp.shared_expert_gate.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0367 // fingerprint=23ac62f7a7b6252ec626bb57e703dfaa8b2517f7bfba5fb36c71bbcd53c55a5c
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.32.linear_attn.conv1d.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0368 // fingerprint=6cc452c42bdc3dee49569b5d49a11d3b919743128ef0667bf5fbe057f0f1f7ef
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.32.linear_attn.A_log', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0369 // fingerprint=de4d5f49f9b203679df1e1e3cb3387446d303d8d4d5aef20db957c2faf7a3eb5
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.32.linear_attn.dt_bias', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0370 // fingerprint=8b0a39051e8d325da8187a2a189a6929b284da500455ff7d8cfe6268ecd7842c
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.32.linear_attn.norm.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0371 // fingerprint=97dc728d621bafcf7b03758b34b0316ab1e6f2f739d3aa2175bb96f50cdccf55
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.32.linear_attn.out_proj.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n2145'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n2146'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n2147'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n2147_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0372 // fingerprint=0817561a3809717882267b7ca404f56ca4e92b46db27a0f0f767d48ae2f3c2d5
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.32.linear_attn.in_proj_qkv.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n2149'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n2150'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n2151'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.32.linear_attn.in_proj_z.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n2152'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n2153'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n2154'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.32.linear_attn.in_proj_b.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n2155'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n2156'
      %8  = GetItem(%6, 1): // U8[32,128] name='n2157'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.32.linear_attn.in_proj_a.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n2158'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n2159'
      %11 = GetItem(%9, 1): // U8[32,128] name='n2160'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n2161'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n2162'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n2162_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0373 // fingerprint=1e4e501d642c1d233c5e6f7c54b5d7fc4b66e2c8be0f7a4b296fe770ad4904f9
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.32.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00005-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.32.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00005-of-00006.safetensors')): // U8[1024,1024] name='n2172'
      yield (%0)
    }
    constant_recipe constant_recipe_0374 // fingerprint=fc38bf674d290dbd59ce6381f69de54f2c5deb840b4d4901fae5f738eb148b16
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.32.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[512,128] name='n2164'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.32.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[512,128] name='n2168'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n2173'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n2173_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0375 // fingerprint=85d3f88b35b0ebccce6270a85a1acfaeba339768628f80c3dd55092e6766ad9f
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.33.mlp.gate.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0376 // fingerprint=4b3a6a8a1748582662d1d41a5b48e9a2e9c1a0b180a09e1e6dc94c55e703c886
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.33.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0377 // fingerprint=6fb05d1a8202e1c364283b1aafba399d69c6a859fed7cf35ef029f660ec313ba
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.33.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[2048,32] name='n2207'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n2207_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0378 // fingerprint=9b891290a7301599c017380ff69f266f1425c68e0d9ef049567d0be22c9d350a
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.33.mlp.shared_expert_gate.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0379 // fingerprint=65b27d2af3c24ccaa27ba8059065cf7a5907679e5440aa9d5ed8e7b84e319cfe
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.33.linear_attn.conv1d.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0380 // fingerprint=5c5c1375722129209ecb73ec6e79130ad7354b667af760ddf2ffc8d8c33541cd
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.33.linear_attn.A_log', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0381 // fingerprint=72857de9be5b496379891a6cc48dc49fdc875403bb68f5db1db3e070c077767b
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.33.linear_attn.dt_bias', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0382 // fingerprint=b6bfef58278e9c1c9d89c294c8525f2018bec7ab11181e085608819ed344b042
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.33.linear_attn.norm.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0383 // fingerprint=5539bdd22ee0bcbb2c8e1867418c8662812a93c6593d438e986b4aa5facbe544
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.33.linear_attn.out_proj.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n2211'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n2212'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n2213'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n2213_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0384 // fingerprint=32004e11137671dcf956a4ead0df6914364903cef250d26fed8cf4872114e91a
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.33.linear_attn.in_proj_qkv.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n2215'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n2216'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n2217'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.33.linear_attn.in_proj_z.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n2218'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n2219'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n2220'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.33.linear_attn.in_proj_b.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n2221'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n2222'
      %8  = GetItem(%6, 1): // U8[32,128] name='n2223'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.33.linear_attn.in_proj_a.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n2224'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n2225'
      %11 = GetItem(%9, 1): // U8[32,128] name='n2226'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n2227'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n2228'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n2228_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0385 // fingerprint=615bae854b4024b5f4a1b408cdd6310747a1f2f21f7a6595cb02d186ca16dba0
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.33.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00005-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.33.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00005-of-00006.safetensors')): // U8[1024,1024] name='n2238'
      yield (%0)
    }
    constant_recipe constant_recipe_0386 // fingerprint=940347c1df30f720905583c70730e2cf0d30a746ab4477f4ad72088a32173772
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.33.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[512,128] name='n2230'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.33.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[512,128] name='n2234'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n2239'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n2239_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0387 // fingerprint=45d1fe05d6aa548f500138019278122f2f5981093a82f98e2df5e95bb0ec1bed
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.34.mlp.gate.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0388 // fingerprint=9d01ee8ecba82c5aeb4d744dec25cd6393560252d97da05ecf0dcaea9c82ea8a
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.34.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0389 // fingerprint=d1fd3c7b6721d5332162d9e85eb5ef43096eeb19d1e1cbba11c70a437dd0827a
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.34.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[2048,32] name='n2273'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n2273_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0390 // fingerprint=8d26b504555c3bb92f99c8f6e366244bd9a92e25d7e64c72a38e3659c609500d
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.34.mlp.shared_expert_gate.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0391 // fingerprint=d853c57d3834a68490c18f5ee4c6f973ab3dc58a504e1d686287059272d1d333
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.34.linear_attn.conv1d.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0392 // fingerprint=19a2b4234a789079d586522d8ee7f6fb4335ce79b6281f7ff60060bb921311bc
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.34.linear_attn.A_log', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0393 // fingerprint=6a0bfd251bcb43992df996c8e9c69866910496399614e08f743e2458613edaff
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.34.linear_attn.dt_bias', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0394 // fingerprint=a2f86e33e0194e975f1b9b7eb17123213ff1dcb5a53115a652d6fd4f7e0d5f9e
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.34.linear_attn.norm.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0395 // fingerprint=e49d5a09c6988edb92562acefd232572702fba8ee47d304f31a468d0c16f38b6
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.34.linear_attn.out_proj.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n2277'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n2278'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n2279'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n2279_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0396 // fingerprint=685d2462a8ab6fffb1a3bb3378f105f5be9e4e8593c35cd3f6a78a8bb228d1e0
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.34.linear_attn.in_proj_qkv.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n2281'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n2282'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n2283'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.34.linear_attn.in_proj_z.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n2284'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n2285'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n2286'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.34.linear_attn.in_proj_b.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n2287'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n2288'
      %8  = GetItem(%6, 1): // U8[32,128] name='n2289'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.34.linear_attn.in_proj_a.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n2290'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n2291'
      %11 = GetItem(%9, 1): // U8[32,128] name='n2292'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n2293'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n2294'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n2294_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0397 // fingerprint=a70ca9bccb3d8bf4894fc9bce8752dc992a372c138ece219164040bd960d321a
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.34.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00005-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.34.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00005-of-00006.safetensors')): // U8[1024,1024] name='n2304'
      yield (%0)
    }
    constant_recipe constant_recipe_0398 // fingerprint=ff15a792e746f59f1a642627b3f4940e787f183ced5a01c8195f5350406cf1f2
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.34.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[512,128] name='n2296'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.34.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[512,128] name='n2300'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n2305'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n2305_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0399 // fingerprint=8abd0b6b9a7142c917ba3b9d64495006f8bf1e726e8bbe14e20018b19b557510
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.35.mlp.gate.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0400 // fingerprint=48daf4aeaf9924d6acee4cff2d2452e28f90762a5a94d50ced3504243e24796a
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.35.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0401 // fingerprint=3c11ba369c78b131130dc2e28ed7d9f9a887903633d07ab53cc1562ca52478df
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.35.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[2048,32] name='n2339'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n2339_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0402 // fingerprint=b49cb328c201dd095c607a327569a987bdc11faeaae0a83313455153ac151bf1
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.35.mlp.shared_expert_gate.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0403 // fingerprint=7597fc9e1dce1972e529fc49538db52902273b4180835e0d910dddb4ee4a3c5d
    {
      yield (WeightRef(U8[2048,2048], 'llm.model.layers.35.self_attn.o_proj.weight_packed', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0404 // fingerprint=15b6ec92d3e1bbe3ca23fefe2af3e8995185b7f90b0683daa519d6f79a343596
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,256], 'llm.model.layers.35.self_attn.o_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[2048,256] name='n2343'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,256] name='n2343_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0405 // fingerprint=7d94df95033635159872688ce49c417418cadf3b5a74cdb1abf6dae28f4bc463
    {
      %0 = Tensors.Reshape(Shape: [16, 2, 256, 1024], WeightRef(U8[8192,1024], 'llm.model.layers.35.self_attn.q_proj.weight_packed', Source: 'model-00005-of-00006.safetensors')): // U8[16,2,256,1024] name='n2359'
      %1 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %0): // U8[16,1,256,1024] name='n2360'
      %2 = Tensors.Reshape(Shape: [4096, 1024], %1): // U8[4096,1024] name='n2361'
      %3 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %0): // U8[16,1,256,1024] name='n2362'
      %4 = Tensors.Reshape(Shape: [4096, 1024], %3): // U8[4096,1024] name='n2363'
      %5 = Tensors.Concat(Axis: 0, %2, WeightRef(U8[512,1024], 'llm.model.layers.35.self_attn.k_proj.weight_packed', Source: 'model-00005-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.35.self_attn.v_proj.weight_packed', Source: 'model-00005-of-00006.safetensors'), %4): // U8[9216,1024] name='n2364'
      yield (%5)
    }
    constant_recipe constant_recipe_0406 // fingerprint=8c99a91a816ad2739dfacfe8a5c1f487e2ddaf200e8aa148628ae8e20645e70f
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[8192,128], 'llm.model.layers.35.self_attn.q_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[8192,128] name='n2347'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.35.self_attn.k_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[512,128] name='n2351'
      %2 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.35.self_attn.v_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[512,128] name='n2355'
      %3 = Tensors.Reshape(Shape: [16, 2, 256, 128], %0): // U8[16,2,256,128] name='n2365'
      %4 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %3): // U8[16,1,256,128] name='n2366'
      %5 = Tensors.Reshape(Shape: [4096, 128], %4): // U8[4096,128] name='n2367'
      %6 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %3): // U8[16,1,256,128] name='n2368'
      %7 = Tensors.Reshape(Shape: [4096, 128], %6): // U8[4096,128] name='n2369'
      %8 = Tensors.Concat(Axis: 0, %5, %1, %2, %7): // U8[9216,128] name='n2370'
      %9 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 9216}, Transform: 'swizzle_block_scale', %8): // U8[9216,128] name='n2370_swz'
      yield (%9)
    }
    constant_recipe constant_recipe_0407 // fingerprint=8561715b241e02dcc1001d874357162a94660c5be392b99c4ff6300ed690423c
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.35.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00005-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.35.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00005-of-00006.safetensors')): // U8[1024,1024] name='n2390'
      yield (%0)
    }
    constant_recipe constant_recipe_0408 // fingerprint=0e4a599414bd796ebbe88def39b129cef3b448d42ac9c2583c8c5d90ecf44bb5
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.35.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[512,128] name='n2382'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.35.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[512,128] name='n2386'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n2391'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n2391_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0409 // fingerprint=6d0efa0ea08c7da9613b9039975433d2d1f2e8424cabcea30f033c987c9a206a
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.36.mlp.gate.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0410 // fingerprint=d639fd146c3c5f415ed73ab9570470c6fc2fcf7c1c15474dc462398d5e8b07db
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.36.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0411 // fingerprint=729bf19de90f2a6088f774de622f780ef9b9ecb5abe7176d595efc30af3d76c8
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.36.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[2048,32] name='n2428'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n2428_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0412 // fingerprint=f39d638c486505341266f9b40f907b26a9614320fee16a3a701ceda8d46fa28b
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.36.mlp.shared_expert_gate.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0413 // fingerprint=9d706936e63d04692ad7c9407a90745a59ec027c645ce45bfb2d5d16b9f30289
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.36.linear_attn.conv1d.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0414 // fingerprint=17afad3c4168e41334e6c7a14fd8dd2423dabf6dd02828b927ec10b26c0277c5
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.36.linear_attn.A_log', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0415 // fingerprint=2d7186adf105739288bded183659836591ff2b65b39b0d6c4cbac28d4c343b1d
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.36.linear_attn.dt_bias', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0416 // fingerprint=b8b9b2ba658d8ae35bddf03411ab74a845a0d3b9e1ee51b86d9d6f7c2e626471
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.36.linear_attn.norm.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0417 // fingerprint=4a500bb66145d210f9c6ffa85ac1ffc365ba0a4d67a910a99d1c601d7f7996be
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.36.linear_attn.out_proj.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n2432'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n2433'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n2434'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n2434_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0418 // fingerprint=6af51934e354692dc49f47b147d2639d31d2aa8b2b73af33dc89601a117d8769
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.36.linear_attn.in_proj_qkv.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n2436'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n2437'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n2438'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.36.linear_attn.in_proj_z.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n2439'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n2440'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n2441'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.36.linear_attn.in_proj_b.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n2442'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n2443'
      %8  = GetItem(%6, 1): // U8[32,128] name='n2444'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.36.linear_attn.in_proj_a.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n2445'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n2446'
      %11 = GetItem(%9, 1): // U8[32,128] name='n2447'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n2448'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n2449'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n2449_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0419 // fingerprint=4c2dc84865f46018f33f39d2a57b6b132dad7373f4737b7eb9e0c6494047f1e2
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.36.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00005-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.36.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00005-of-00006.safetensors')): // U8[1024,1024] name='n2459'
      yield (%0)
    }
    constant_recipe constant_recipe_0420 // fingerprint=12af67a01268fd490d9843a8f5430245649e72b69a99e9312e4e9a760b0052f9
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.36.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[512,128] name='n2451'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.36.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00005-of-00006.safetensors')): // U8[512,128] name='n2455'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n2460'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n2460_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0421 // fingerprint=c9574bb923897e6ed87570cfc4ae44c613d0b981380e9f923b4acf5b7d443ce3
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.37.mlp.gate.weight', Source: 'model-00006-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0422 // fingerprint=1aa07eb2ad05d3470ef592ed64002ffb03bd110025692e1b7bc70890b9a5e97d
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.37.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00006-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0423 // fingerprint=cfcef2d8ef3ff60cf099cf4a6f730769b7479c934726f04c8ab4a79890f683c1
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.37.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00006-of-00006.safetensors')): // U8[2048,32] name='n2494'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n2494_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0424 // fingerprint=d8e1ec4bbd30c29dfd3d011b4996fdfc9eca8699bb5407e4ec927515a03bd185
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.37.mlp.shared_expert_gate.weight', Source: 'model-00006-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0425 // fingerprint=97e01359cefb48b6bd9f3630d825f3c1966df13c618b03dde26ec82d1088d4d7
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.37.linear_attn.conv1d.weight', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0426 // fingerprint=17c21bf96f76efcd58b24b81747d12e2bca0a633cf9213c7da8476d042830b42
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.37.linear_attn.A_log', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0427 // fingerprint=0b9f1d993d4f22743438864aabc6af5fb6fd9a84f9d8559be70cbf735a0e4fe5
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.37.linear_attn.dt_bias', Source: 'model-00005-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0428 // fingerprint=9e951bf3ebdc312508fef3136c47b45cea62f15293513d15fd190e424bb33dab
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.37.linear_attn.norm.weight', Source: 'model-00006-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0429 // fingerprint=76861c68558244a1e48d0d36e5b98fe27adf7ea7094e5e5b11ef5fff9db939f2
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.37.linear_attn.out_proj.weight', Source: 'model-00006-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n2498'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n2499'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n2500'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n2500_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0430 // fingerprint=39a9727fccd1e6bc1fa607e213edfbc50dba8a4981403450b10e18e33e0e62d5
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.37.linear_attn.in_proj_qkv.weight', Source: 'model-00006-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n2502'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n2503'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n2504'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.37.linear_attn.in_proj_z.weight', Source: 'model-00006-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n2505'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n2506'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n2507'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.37.linear_attn.in_proj_b.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n2508'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n2509'
      %8  = GetItem(%6, 1): // U8[32,128] name='n2510'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.37.linear_attn.in_proj_a.weight', Source: 'model-00005-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n2511'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n2512'
      %11 = GetItem(%9, 1): // U8[32,128] name='n2513'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n2514'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n2515'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n2515_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0431 // fingerprint=0901f54e17b67e3b0d5d89ac19d3c18342e723b33dc66ee1517dd96cc3b77d1a
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.37.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00006-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.37.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00006-of-00006.safetensors')): // U8[1024,1024] name='n2525'
      yield (%0)
    }
    constant_recipe constant_recipe_0432 // fingerprint=2ad44fffcc5555fb37e6ad8874fbb899f5ee3e43788cd70db05c7bb75faf11f1
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.37.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00006-of-00006.safetensors')): // U8[512,128] name='n2517'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.37.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00006-of-00006.safetensors')): // U8[512,128] name='n2521'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n2526'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n2526_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0433 // fingerprint=315668b27d12a86af935e538b4bc3747a8c82566f3b1f567566d95af52084b2f
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.38.mlp.gate.weight', Source: 'model-00006-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0434 // fingerprint=dffb167fdb86a1d2c20775d8dffb617e490b6dc7b4ee90d4663bd163c485312b
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.38.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00006-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0435 // fingerprint=70235037ccde96baf73837326cf3684868121a2b1aae08005a0f1916fd7b3265
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.38.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00006-of-00006.safetensors')): // U8[2048,32] name='n2560'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n2560_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0436 // fingerprint=48ad50a3a8701462ed0e49d3441d4fef725c62d4ad110ff72894eb86d03618b7
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.38.mlp.shared_expert_gate.weight', Source: 'model-00006-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0437 // fingerprint=34bc788a26edee7310b0a06cf7df395fe91440be5395d11a960ff6eb85fece52
    {
      yield (WeightRef(bf16[8192,1,4], 'llm.model.layers.38.linear_attn.conv1d.weight', Source: 'model-00006-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0438 // fingerprint=11d3bfd5a81cb5a86862cded2c5de9ec60523495619f63545b3b4b0d0f15194a
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.38.linear_attn.A_log', Source: 'model-00006-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0439 // fingerprint=76ab67148108024367d3a58310b053c6100d71aada5a4993ec8cd25d63d5f1fa
    {
      yield (WeightRef(bf16[32], 'llm.model.layers.38.linear_attn.dt_bias', Source: 'model-00006-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0440 // fingerprint=d0e8d4393686699469b03ed695dcf86eb2ab243185765efec9b78116dd36e7f4
    {
      yield (WeightRef(bf16[128], 'llm.model.layers.38.linear_attn.norm.weight', Source: 'model-00006-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0441 // fingerprint=e3af2c75f605a2e6f038b3877429b48ba5e45cc7b90e20ad6c4484e11bbe622f
    {
      %0 = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[2048,4096], 'llm.model.layers.38.linear_attn.out_proj.weight', Source: 'model-00006-of-00006.safetensors')): // (U8[2048,2048], U8[2048,256]) name='n2564'
      %1 = GetItem(%0, 0): // U8[2048,2048] name='n2565'
      %2 = GetItem(%0, 1): // U8[2048,256] name='n2566'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %2): // U8[2048,256] name='n2566_swz'
      yield (%1, %3)
    }
    constant_recipe constant_recipe_0442 // fingerprint=2a040e7edae8255b60892153e5c8afafa3ab8ba5c67dd3fc2e4003bc2eede9d2
    {
      %0  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[8192,2048], 'llm.model.layers.38.linear_attn.in_proj_qkv.weight', Source: 'model-00006-of-00006.safetensors')): // (U8[8192,1024], U8[8192,128]) name='n2568'
      %1  = GetItem(%0, 0): // U8[8192,1024] name='n2569'
      %2  = GetItem(%0, 1): // U8[8192,128] name='n2570'
      %3  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[4096,2048], 'llm.model.layers.38.linear_attn.in_proj_z.weight', Source: 'model-00006-of-00006.safetensors')): // (U8[4096,1024], U8[4096,128]) name='n2571'
      %4  = GetItem(%3, 0): // U8[4096,1024] name='n2572'
      %5  = GetItem(%3, 1): // U8[4096,128] name='n2573'
      %6  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.38.linear_attn.in_proj_b.weight', Source: 'model-00006-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n2574'
      %7  = GetItem(%6, 0): // U8[32,1024] name='n2575'
      %8  = GetItem(%6, 1): // U8[32,128] name='n2576'
      %9  = tensors.repack(Transform: 'nvfp4', WeightRef(bf16[32,2048], 'llm.model.layers.38.linear_attn.in_proj_a.weight', Source: 'model-00006-of-00006.safetensors')): // (U8[32,1024], U8[32,128]) name='n2577'
      %10 = GetItem(%9, 0): // U8[32,1024] name='n2578'
      %11 = GetItem(%9, 1): // U8[32,128] name='n2579'
      %12 = Tensors.Concat(Axis: 0, %1, %4, %7, %10): // U8[12352,1024] name='n2580'
      %13 = Tensors.Concat(Axis: 0, %2, %5, %8, %11): // U8[12352,128] name='n2581'
      %14 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 12352}, Transform: 'swizzle_block_scale', %13): // U8[12416,128] name='n2581_swz'
      yield (%12, %14)
    }
    constant_recipe constant_recipe_0443 // fingerprint=89b78f7b3808847d48a06275a2c7ced917bb23a06015a66c334c4723192407f2
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.38.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00006-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.38.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00006-of-00006.safetensors')): // U8[1024,1024] name='n2591'
      yield (%0)
    }
    constant_recipe constant_recipe_0444 // fingerprint=2143eac4a602f2b06cc39b215bf2c2bd990c31ba51305f48db35d5e05ba3c9f7
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.38.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00006-of-00006.safetensors')): // U8[512,128] name='n2583'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.38.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00006-of-00006.safetensors')): // U8[512,128] name='n2587'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n2592'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n2592_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0445 // fingerprint=1a21f86ac9bd244d96d9acaad85026d84bb966e6469c7c37ff09951ccd2443c7
    {
      yield (WeightRef(bf16[256,2048], 'llm.model.layers.39.mlp.gate.weight', Source: 'model-00006-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0446 // fingerprint=b9b0f198ff485694fd893b12cef6f4c32af36ec9e7c50ac98e5a8d5eee02f731
    {
      yield (WeightRef(U8[2048,256], 'llm.model.layers.39.mlp.shared_expert.down_proj.weight_packed', Source: 'model-00006-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0447 // fingerprint=10634e986e7a8763be0ca792669a65470d1fed1645a005139a53b92461c1f8c4
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,32], 'llm.model.layers.39.mlp.shared_expert.down_proj.weight_scale', Source: 'model-00006-of-00006.safetensors')): // U8[2048,32] name='n2626'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 32, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,32] name='n2626_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0448 // fingerprint=201a9a823f64b980899c6c03912f8c4c674c1265b44c17f5fb833390d70008d4
    {
      yield (WeightRef(bf16[1,2048], 'llm.model.layers.39.mlp.shared_expert_gate.weight', Source: 'model-00006-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0449 // fingerprint=a0ec947d1f46578fe0de26ef1096a642d7a0fb35eeaabc689e10a0c552d897d4
    {
      yield (WeightRef(U8[2048,2048], 'llm.model.layers.39.self_attn.o_proj.weight_packed', Source: 'model-00006-of-00006.safetensors'))
    }
    constant_recipe constant_recipe_0450 // fingerprint=5a8212fa3829506062b00d303dd66bfa638911b3d1d2f16cb1ddb4e4661be27a
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[2048,256], 'llm.model.layers.39.self_attn.o_proj.weight_scale', Source: 'model-00006-of-00006.safetensors')): // U8[2048,256] name='n2630'
      %1 = tensors.repack(Options: {block_rows: 128, groups: 256, rows: 2048}, Transform: 'swizzle_block_scale', %0): // U8[2048,256] name='n2630_swz'
      yield (%1)
    }
    constant_recipe constant_recipe_0451 // fingerprint=2ea28933ed842ae2076ffd44d6dd7b86eabdf64b03791e432b7c57c3f473d207
    {
      %0 = Tensors.Reshape(Shape: [16, 2, 256, 1024], WeightRef(U8[8192,1024], 'llm.model.layers.39.self_attn.q_proj.weight_packed', Source: 'model-00006-of-00006.safetensors')): // U8[16,2,256,1024] name='n2646'
      %1 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %0): // U8[16,1,256,1024] name='n2647'
      %2 = Tensors.Reshape(Shape: [4096, 1024], %1): // U8[4096,1024] name='n2648'
      %3 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %0): // U8[16,1,256,1024] name='n2649'
      %4 = Tensors.Reshape(Shape: [4096, 1024], %3): // U8[4096,1024] name='n2650'
      %5 = Tensors.Concat(Axis: 0, %2, WeightRef(U8[512,1024], 'llm.model.layers.39.self_attn.k_proj.weight_packed', Source: 'model-00006-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.39.self_attn.v_proj.weight_packed', Source: 'model-00006-of-00006.safetensors'), %4): // U8[9216,1024] name='n2651'
      yield (%5)
    }
    constant_recipe constant_recipe_0452 // fingerprint=622ff231e01a82f9e89834ddab2419ff15fdb2d12ed0b5cfea38611946f4d7b6
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[8192,128], 'llm.model.layers.39.self_attn.q_proj.weight_scale', Source: 'model-00006-of-00006.safetensors')): // U8[8192,128] name='n2634'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.39.self_attn.k_proj.weight_scale', Source: 'model-00006-of-00006.safetensors')): // U8[512,128] name='n2638'
      %2 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.39.self_attn.v_proj.weight_scale', Source: 'model-00006-of-00006.safetensors')): // U8[512,128] name='n2642'
      %3 = Tensors.Reshape(Shape: [16, 2, 256, 128], %0): // U8[16,2,256,128] name='n2652'
      %4 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %3): // U8[16,1,256,128] name='n2653'
      %5 = Tensors.Reshape(Shape: [4096, 128], %4): // U8[4096,128] name='n2654'
      %6 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %3): // U8[16,1,256,128] name='n2655'
      %7 = Tensors.Reshape(Shape: [4096, 128], %6): // U8[4096,128] name='n2656'
      %8 = Tensors.Concat(Axis: 0, %5, %1, %2, %7): // U8[9216,128] name='n2657'
      %9 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 9216}, Transform: 'swizzle_block_scale', %8): // U8[9216,128] name='n2657_swz'
      yield (%9)
    }
    constant_recipe constant_recipe_0453 // fingerprint=30dd1ae56c50c5e6de61950ac22984ff1e9fd12aa7ee0c8da20a1aa98327c521
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(U8[512,1024], 'llm.model.layers.39.mlp.shared_expert.gate_proj.weight_packed', Source: 'model-00006-of-00006.safetensors'), WeightRef(U8[512,1024], 'llm.model.layers.39.mlp.shared_expert.up_proj.weight_packed', Source: 'model-00006-of-00006.safetensors')): // U8[1024,1024] name='n2677'
      yield (%0)
    }
    constant_recipe constant_recipe_0454 // fingerprint=87413b6253002093b3839df88a977b46296576f85e029b89ed45a9ed88bfdba4
    {
      %0 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.39.mlp.shared_expert.gate_proj.weight_scale', Source: 'model-00006-of-00006.safetensors')): // U8[512,128] name='n2669'
      %1 = Tensors.Bitcast(Dtype: 'uint8', WeightRef(F8_E4M3[512,128], 'llm.model.layers.39.mlp.shared_expert.up_proj.weight_scale', Source: 'model-00006-of-00006.safetensors')): // U8[512,128] name='n2673'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,128] name='n2678'
      %3 = tensors.repack(Options: {block_rows: 128, groups: 128, rows: 1024}, Transform: 'swizzle_block_scale', %2): // U8[1024,128] name='n2678_swz'
      yield (%3)
    }
    constant_recipe constant_recipe_0455 // fingerprint=a8d12cb1669af4915315d61a2ca1dd15443ad4434512b63e7952c41712e3106f
    {
      %0 = tensors.repack(Options: {bit_planes: 'dp4a_3_3_2', block_k: 32, rounding: 'ggml_q8_0', scale_dtype: 'float16'}, Transform: 'int8', WeightRef(bf16[248168,2048], 'llm.lm_head.weight', Source: 'model-00006-of-00006.safetensors')): // (U8[248168,2048], f16[248168,64]) name='n2720'
      %1 = GetItem(%0, 0): // U8[248168,2048] name='llm.lm_head.weight.codes'
      %2 = GetItem(%0, 1): // f16[248168,64] name='llm.lm_head.weight.scales'
      %3 = Distributed.ShardedView(NewType: U8[248168,2048], (B,B), [x:1], Partial: , %1): // {U8[248168,2048], (B,B), [248168,2048], } name='llm.lm_head.weight.codes.reshard.n2721.0.0'
      %4 = Distributed.ShardedView(NewType: f16[248168,64], (B,B), [x:1], Partial: , %2): // {f16[248168,64], (B,B), [248168,64], } name='llm.lm_head.weight.scales.reshard.n2721.1.0'
      yield (%3, %4)
    }
    %w0   = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0006', Output: 'w_llm_model_layers_0_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_0_linear_attn_conv1d_weight.reshard.layer_0_attention.4.0'
    %w1   = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0007', Output: 'w_llm_model_layers_0_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_0_linear_attn_A_log.reshard.layer_0_attention.5.0'
    %w2   = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0008', Output: 'w_llm_model_layers_0_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_0_linear_attn_dt_bias.reshard.layer_0_attention.6.0'
    %w3   = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0009', Output: 'w_llm_model_layers_0_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_0_linear_attn_norm_weight.reshard.layer_0_attention.7.0'
    %w4   = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0010', Output: 'n59')): // {U8[2048,2048], (B,B), [2048,2048], } name='n59.reshard.layer_0_attention.8.0'
    %w5   = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0010', Output: 'n60_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n60_swz.reshard.layer_0_attention.9.0'
    %w6   = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0011', Output: 'n61')): // {f32[1,1], (B,B), [1,1], } name='n61.reshard.layer_0_attention.10.0'
    %w7   = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0012', Output: 'n74')): // {U8[12352,1024], (B,B), [12352,1024], } name='n74.reshard.layer_0_attention.11.0'
    %w8   = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0012', Output: 'n75_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n75_swz.reshard.layer_0_attention.12.0'
    %w9   = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0001', Output: 'w_llm_model_layers_0_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_0_mlp_gate_weight.reshard.layer_0_output.2.0'
    %w10  = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0002', Output: 'w_llm_model_layers_0_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_0_mlp_shared_expert_down_proj_weight_packed.reshard.layer_0_output.3.0'
    %w11  = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0003', Output: 'n54_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n54_swz.reshard.layer_0_output.4.0'
    %w12  = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n57')): // {f32[1,1], (B,B), [1,1], } name='n57.reshard.layer_0_output.5.0'
    %w13  = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0005', Output: 'w_llm_model_layers_0_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_0_mlp_shared_expert_gate_weight.reshard.layer_0_output.6.0'
    %w14  = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0013', Output: 'n85')): // {U8[1024,1024], (B,B), [1024,1024], } name='n85.reshard.layer_0_output.7.0'
    %w15  = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0014', Output: 'n86_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n86_swz.reshard.layer_0_output.8.0'
    %w16  = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n56')): // {f32[1,1], (B,B), [1,1], } name='n56.reshard.layer_0_output.9.0'
    %w17  = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n92')): // {f32[1024], (B), [1024], } name='n92.reshard.layer_0_output.10.0'
    %w18  = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 0)): // {i32[], (), [], } name='offload_layer_0.reshard61'
    %w19  = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0019', Output: 'w_llm_model_layers_1_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_1_linear_attn_conv1d_weight.reshard.layer_1_attention.4.0'
    %w20  = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0020', Output: 'w_llm_model_layers_1_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_1_linear_attn_A_log.reshard.layer_1_attention.5.0'
    %w21  = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0021', Output: 'w_llm_model_layers_1_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_1_linear_attn_dt_bias.reshard.layer_1_attention.6.0'
    %w22  = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0022', Output: 'w_llm_model_layers_1_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_1_linear_attn_norm_weight.reshard.layer_1_attention.7.0'
    %w23  = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0023', Output: 'n125')): // {U8[2048,2048], (B,B), [2048,2048], } name='n125.reshard.layer_1_attention.8.0'
    %w24  = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0023', Output: 'n126_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n126_swz.reshard.layer_1_attention.9.0'
    %w25  = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0024', Output: 'n140')): // {U8[12352,1024], (B,B), [12352,1024], } name='n140.reshard.layer_1_attention.11.0'
    %w26  = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0024', Output: 'n141_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n141_swz.reshard.layer_1_attention.12.0'
    %w27  = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0015', Output: 'w_llm_model_layers_1_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_1_mlp_gate_weight.reshard.layer_1_output.2.0'
    %w28  = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0016', Output: 'w_llm_model_layers_1_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_1_mlp_shared_expert_down_proj_weight_packed.reshard.layer_1_output.3.0'
    %w29  = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0017', Output: 'n120_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n120_swz.reshard.layer_1_output.4.0'
    %w30  = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n123')): // {f32[1,1], (B,B), [1,1], } name='n123.reshard.layer_1_output.5.0'
    %w31  = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0018', Output: 'w_llm_model_layers_1_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_1_mlp_shared_expert_gate_weight.reshard.layer_1_output.6.0'
    %w32  = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0025', Output: 'n151')): // {U8[1024,1024], (B,B), [1024,1024], } name='n151.reshard.layer_1_output.7.0'
    %w33  = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0026', Output: 'n152_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n152_swz.reshard.layer_1_output.8.0'
    %w34  = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n158')): // {f32[1024], (B), [1024], } name='n158.reshard.layer_1_output.10.0'
    %w35  = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 1)): // {i32[], (), [], } name='offload_layer_1.reshard84'
    %w36  = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0031', Output: 'w_llm_model_layers_2_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_2_linear_attn_conv1d_weight.reshard.layer_2_attention.4.0'
    %w37  = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0032', Output: 'w_llm_model_layers_2_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_2_linear_attn_A_log.reshard.layer_2_attention.5.0'
    %w38  = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0033', Output: 'w_llm_model_layers_2_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_2_linear_attn_dt_bias.reshard.layer_2_attention.6.0'
    %w39  = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0034', Output: 'w_llm_model_layers_2_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_2_linear_attn_norm_weight.reshard.layer_2_attention.7.0'
    %w40  = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0035', Output: 'n191')): // {U8[2048,2048], (B,B), [2048,2048], } name='n191.reshard.layer_2_attention.8.0'
    %w41  = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0035', Output: 'n192_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n192_swz.reshard.layer_2_attention.9.0'
    %w42  = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0036', Output: 'n206')): // {U8[12352,1024], (B,B), [12352,1024], } name='n206.reshard.layer_2_attention.11.0'
    %w43  = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0036', Output: 'n207_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n207_swz.reshard.layer_2_attention.12.0'
    %w44  = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0027', Output: 'w_llm_model_layers_2_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_2_mlp_gate_weight.reshard.layer_2_output.2.0'
    %w45  = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0028', Output: 'w_llm_model_layers_2_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_2_mlp_shared_expert_down_proj_weight_packed.reshard.layer_2_output.3.0'
    %w46  = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0029', Output: 'n186_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n186_swz.reshard.layer_2_output.4.0'
    %w47  = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n189')): // {f32[1,1], (B,B), [1,1], } name='n189.reshard.layer_2_output.5.0'
    %w48  = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0030', Output: 'w_llm_model_layers_2_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_2_mlp_shared_expert_gate_weight.reshard.layer_2_output.6.0'
    %w49  = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0037', Output: 'n217')): // {U8[1024,1024], (B,B), [1024,1024], } name='n217.reshard.layer_2_output.7.0'
    %w50  = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0038', Output: 'n218_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n218_swz.reshard.layer_2_output.8.0'
    %w51  = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n224')): // {f32[1024], (B), [1024], } name='n224.reshard.layer_2_output.10.0'
    %w52  = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 2)): // {i32[], (), [], } name='offload_layer_2.reshard103'
    %w53  = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0043', Output: 'w_llm_model_layers_3_self_attn_o_proj_weight_packed')): // {U8[2048,2048], (B,B), [2048,2048], } name='w_llm_model_layers_3_self_attn_o_proj_weight_packed.reshard.layer_3_attention.8.0'
    %w54  = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0044', Output: 'n290_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n290_swz.reshard.layer_3_attention.9.0'
    %w55  = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n293')): // {f32[1,1], (B,B), [1,1], } name='n293.reshard.layer_3_attention.10.0'
    %w56  = Distributed.ShardedView(NewType: U8[9216,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[9216,1024], Recipe: 'constant_recipe_0045', Output: 'n311')): // {U8[9216,1024], (B,B), [9216,1024], } name='n311.reshard.layer_3_attention.11.0'
    %w57  = Distributed.ShardedView(NewType: U8[9216,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[9216,128], Recipe: 'constant_recipe_0046', Output: 'n317_swz')): // {U8[9216,128], (B,B), [9216,128], } name='n317_swz.reshard.layer_3_attention.12.0'
    %w58  = Distributed.ShardedView(NewType: f32[9216], (B), [x:1], Partial: , ConstAssetRef(f32[9216], Recipe: 'constant_recipe_0004', Output: 'n328')): // {f32[9216], (B), [9216], } name='n328.reshard.layer_3_attention.14.0'
    %w59  = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0039', Output: 'w_llm_model_layers_3_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_3_mlp_gate_weight.reshard.layer_3_output.2.0'
    %w60  = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0040', Output: 'w_llm_model_layers_3_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_3_mlp_shared_expert_down_proj_weight_packed.reshard.layer_3_output.3.0'
    %w61  = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0041', Output: 'n286_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n286_swz.reshard.layer_3_output.4.0'
    %w62  = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n289')): // {f32[1,1], (B,B), [1,1], } name='n289.reshard.layer_3_output.5.0'
    %w63  = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0042', Output: 'w_llm_model_layers_3_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_3_mlp_shared_expert_gate_weight.reshard.layer_3_output.6.0'
    %w64  = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0047', Output: 'n337')): // {U8[1024,1024], (B,B), [1024,1024], } name='n337.reshard.layer_3_output.7.0'
    %w65  = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0048', Output: 'n338_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n338_swz.reshard.layer_3_output.8.0'
    %w66  = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n344')): // {f32[1024], (B), [1024], } name='n344.reshard.layer_3_output.10.0'
    %w67  = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 3)): // {i32[], (), [], } name='offload_layer_3.reshard135'
    %w68  = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0054', Output: 'w_llm_model_layers_4_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_4_linear_attn_conv1d_weight.reshard.layer_4_attention.4.0'
    %w69  = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0055', Output: 'w_llm_model_layers_4_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_4_linear_attn_A_log.reshard.layer_4_attention.5.0'
    %w70  = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0056', Output: 'w_llm_model_layers_4_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_4_linear_attn_dt_bias.reshard.layer_4_attention.6.0'
    %w71  = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0057', Output: 'w_llm_model_layers_4_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_4_linear_attn_norm_weight.reshard.layer_4_attention.7.0'
    %w72  = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0058', Output: 'n380')): // {U8[2048,2048], (B,B), [2048,2048], } name='n380.reshard.layer_4_attention.8.0'
    %w73  = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0058', Output: 'n381_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n381_swz.reshard.layer_4_attention.9.0'
    %w74  = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0059', Output: 'n395')): // {U8[12352,1024], (B,B), [12352,1024], } name='n395.reshard.layer_4_attention.11.0'
    %w75  = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0059', Output: 'n396_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n396_swz.reshard.layer_4_attention.12.0'
    %w76  = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0050', Output: 'w_llm_model_layers_4_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_4_mlp_gate_weight.reshard.layer_4_output.2.0'
    %w77  = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0051', Output: 'w_llm_model_layers_4_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_4_mlp_shared_expert_down_proj_weight_packed.reshard.layer_4_output.3.0'
    %w78  = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0052', Output: 'n375_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n375_swz.reshard.layer_4_output.4.0'
    %w79  = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n378')): // {f32[1,1], (B,B), [1,1], } name='n378.reshard.layer_4_output.5.0'
    %w80  = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0053', Output: 'w_llm_model_layers_4_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_4_mlp_shared_expert_gate_weight.reshard.layer_4_output.6.0'
    %w81  = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0060', Output: 'n406')): // {U8[1024,1024], (B,B), [1024,1024], } name='n406.reshard.layer_4_output.7.0'
    %w82  = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0061', Output: 'n407_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n407_swz.reshard.layer_4_output.8.0'
    %w83  = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n413')): // {f32[1024], (B), [1024], } name='n413.reshard.layer_4_output.10.0'
    %w84  = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 4)): // {i32[], (), [], } name='offload_layer_4.reshard154'
    %w85  = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0066', Output: 'w_llm_model_layers_5_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_5_linear_attn_conv1d_weight.reshard.layer_5_attention.4.0'
    %w86  = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0067', Output: 'w_llm_model_layers_5_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_5_linear_attn_A_log.reshard.layer_5_attention.5.0'
    %w87  = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0068', Output: 'w_llm_model_layers_5_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_5_linear_attn_dt_bias.reshard.layer_5_attention.6.0'
    %w88  = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0069', Output: 'w_llm_model_layers_5_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_5_linear_attn_norm_weight.reshard.layer_5_attention.7.0'
    %w89  = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0070', Output: 'n446')): // {U8[2048,2048], (B,B), [2048,2048], } name='n446.reshard.layer_5_attention.8.0'
    %w90  = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0070', Output: 'n447_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n447_swz.reshard.layer_5_attention.9.0'
    %w91  = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0071', Output: 'n461')): // {U8[12352,1024], (B,B), [12352,1024], } name='n461.reshard.layer_5_attention.11.0'
    %w92  = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0071', Output: 'n462_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n462_swz.reshard.layer_5_attention.12.0'
    %w93  = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0062', Output: 'w_llm_model_layers_5_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_5_mlp_gate_weight.reshard.layer_5_output.2.0'
    %w94  = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0063', Output: 'w_llm_model_layers_5_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_5_mlp_shared_expert_down_proj_weight_packed.reshard.layer_5_output.3.0'
    %w95  = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0064', Output: 'n441_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n441_swz.reshard.layer_5_output.4.0'
    %w96  = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n444')): // {f32[1,1], (B,B), [1,1], } name='n444.reshard.layer_5_output.5.0'
    %w97  = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0065', Output: 'w_llm_model_layers_5_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_5_mlp_shared_expert_gate_weight.reshard.layer_5_output.6.0'
    %w98  = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0072', Output: 'n472')): // {U8[1024,1024], (B,B), [1024,1024], } name='n472.reshard.layer_5_output.7.0'
    %w99  = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0073', Output: 'n473_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n473_swz.reshard.layer_5_output.8.0'
    %w100 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n479')): // {f32[1024], (B), [1024], } name='n479.reshard.layer_5_output.10.0'
    %w101 = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 5)): // {i32[], (), [], } name='offload_layer_5.reshard173'
    %w102 = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0078', Output: 'w_llm_model_layers_6_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_6_linear_attn_conv1d_weight.reshard.layer_6_attention.4.0'
    %w103 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0079', Output: 'w_llm_model_layers_6_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_6_linear_attn_A_log.reshard.layer_6_attention.5.0'
    %w104 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0080', Output: 'w_llm_model_layers_6_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_6_linear_attn_dt_bias.reshard.layer_6_attention.6.0'
    %w105 = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0081', Output: 'w_llm_model_layers_6_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_6_linear_attn_norm_weight.reshard.layer_6_attention.7.0'
    %w106 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0082', Output: 'n512')): // {U8[2048,2048], (B,B), [2048,2048], } name='n512.reshard.layer_6_attention.8.0'
    %w107 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0082', Output: 'n513_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n513_swz.reshard.layer_6_attention.9.0'
    %w108 = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0083', Output: 'n527')): // {U8[12352,1024], (B,B), [12352,1024], } name='n527.reshard.layer_6_attention.11.0'
    %w109 = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0083', Output: 'n528_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n528_swz.reshard.layer_6_attention.12.0'
    %w110 = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0074', Output: 'w_llm_model_layers_6_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_6_mlp_gate_weight.reshard.layer_6_output.2.0'
    %w111 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0075', Output: 'w_llm_model_layers_6_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_6_mlp_shared_expert_down_proj_weight_packed.reshard.layer_6_output.3.0'
    %w112 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0076', Output: 'n507_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n507_swz.reshard.layer_6_output.4.0'
    %w113 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n510')): // {f32[1,1], (B,B), [1,1], } name='n510.reshard.layer_6_output.5.0'
    %w114 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0077', Output: 'w_llm_model_layers_6_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_6_mlp_shared_expert_gate_weight.reshard.layer_6_output.6.0'
    %w115 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0084', Output: 'n538')): // {U8[1024,1024], (B,B), [1024,1024], } name='n538.reshard.layer_6_output.7.0'
    %w116 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0085', Output: 'n539_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n539_swz.reshard.layer_6_output.8.0'
    %w117 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n545')): // {f32[1024], (B), [1024], } name='n545.reshard.layer_6_output.10.0'
    %w118 = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 6)): // {i32[], (), [], } name='offload_layer_6.reshard192'
    %w119 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0089', Output: 'w_llm_model_layers_7_self_attn_o_proj_weight_packed')): // {U8[2048,2048], (B,B), [2048,2048], } name='w_llm_model_layers_7_self_attn_o_proj_weight_packed.reshard.layer_7_attention.8.0'
    %w120 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0090', Output: 'n577_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n577_swz.reshard.layer_7_attention.9.0'
    %w121 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n580')): // {f32[1,1], (B,B), [1,1], } name='n580.reshard.layer_7_attention.10.0'
    %w122 = Distributed.ShardedView(NewType: U8[9216,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[9216,1024], Recipe: 'constant_recipe_0091', Output: 'n598')): // {U8[9216,1024], (B,B), [9216,1024], } name='n598.reshard.layer_7_attention.11.0'
    %w123 = Distributed.ShardedView(NewType: U8[9216,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[9216,128], Recipe: 'constant_recipe_0092', Output: 'n604_swz')): // {U8[9216,128], (B,B), [9216,128], } name='n604_swz.reshard.layer_7_attention.12.0'
    %w124 = Distributed.ShardedView(NewType: f32[9216], (B), [x:1], Partial: , ConstAssetRef(f32[9216], Recipe: 'constant_recipe_0004', Output: 'n615')): // {f32[9216], (B), [9216], } name='n615.reshard.layer_7_attention.14.0'
    %w125 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0086', Output: 'w_llm_model_layers_7_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_7_mlp_shared_expert_down_proj_weight_packed.reshard.layer_7_output.2.0'
    %w126 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0087', Output: 'n573_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n573_swz.reshard.layer_7_output.3.0'
    %w127 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n576')): // {f32[1,1], (B,B), [1,1], } name='n576.reshard.layer_7_output.4.0'
    %w128 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0088', Output: 'w_llm_model_layers_7_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_7_mlp_shared_expert_gate_weight.reshard.layer_7_output.5.0'
    %w129 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0093', Output: 'n624')): // {U8[1024,1024], (B,B), [1024,1024], } name='n624.reshard.layer_7_output.6.0'
    %w130 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0094', Output: 'n625_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n625_swz.reshard.layer_7_output.7.0'
    %w131 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n631')): // {f32[1024], (B), [1024], } name='n631.reshard.layer_7_output.9.0'
    %w132 = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0099', Output: 'w_llm_model_layers_8_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_8_linear_attn_conv1d_weight.reshard.layer_8_attention.4.0'
    %w133 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0100', Output: 'w_llm_model_layers_8_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_8_linear_attn_A_log.reshard.layer_8_attention.5.0'
    %w134 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0101', Output: 'w_llm_model_layers_8_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_8_linear_attn_dt_bias.reshard.layer_8_attention.6.0'
    %w135 = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0102', Output: 'w_llm_model_layers_8_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_8_linear_attn_norm_weight.reshard.layer_8_attention.7.0'
    %w136 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0103', Output: 'n640')): // {U8[2048,2048], (B,B), [2048,2048], } name='n640.reshard.layer_8_attention.8.0'
    %w137 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0103', Output: 'n641_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n641_swz.reshard.layer_8_attention.9.0'
    %w138 = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0104', Output: 'n655')): // {U8[12352,1024], (B,B), [12352,1024], } name='n655.reshard.layer_8_attention.11.0'
    %w139 = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0104', Output: 'n656_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n656_swz.reshard.layer_8_attention.12.0'
    %w140 = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0095', Output: 'w_llm_model_layers_8_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_8_mlp_gate_weight.reshard.layer_8_output.2.0'
    %w141 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0096', Output: 'w_llm_model_layers_8_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_8_mlp_shared_expert_down_proj_weight_packed.reshard.layer_8_output.3.0'
    %w142 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0097', Output: 'n635_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n635_swz.reshard.layer_8_output.4.0'
    %w143 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n638')): // {f32[1,1], (B,B), [1,1], } name='n638.reshard.layer_8_output.5.0'
    %w144 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0098', Output: 'w_llm_model_layers_8_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_8_mlp_shared_expert_gate_weight.reshard.layer_8_output.6.0'
    %w145 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0105', Output: 'n666')): // {U8[1024,1024], (B,B), [1024,1024], } name='n666.reshard.layer_8_output.7.0'
    %w146 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0106', Output: 'n667_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n667_swz.reshard.layer_8_output.8.0'
    %w147 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n673')): // {f32[1024], (B), [1024], } name='n673.reshard.layer_8_output.10.0'
    %w148 = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 7)): // {i32[], (), [], } name='offload_layer_7.reshard228'
    %w149 = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0110', Output: 'w_llm_model_layers_9_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_9_linear_attn_conv1d_weight.reshard.layer_9_attention.4.0'
    %w150 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0111', Output: 'w_llm_model_layers_9_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_9_linear_attn_A_log.reshard.layer_9_attention.5.0'
    %w151 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0112', Output: 'w_llm_model_layers_9_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_9_linear_attn_dt_bias.reshard.layer_9_attention.6.0'
    %w152 = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0113', Output: 'w_llm_model_layers_9_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_9_linear_attn_norm_weight.reshard.layer_9_attention.7.0'
    %w153 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0114', Output: 'n706')): // {U8[2048,2048], (B,B), [2048,2048], } name='n706.reshard.layer_9_attention.8.0'
    %w154 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0114', Output: 'n707_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n707_swz.reshard.layer_9_attention.9.0'
    %w155 = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0115', Output: 'n721')): // {U8[12352,1024], (B,B), [12352,1024], } name='n721.reshard.layer_9_attention.11.0'
    %w156 = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0115', Output: 'n722_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n722_swz.reshard.layer_9_attention.12.0'
    %w157 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0107', Output: 'w_llm_model_layers_9_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_9_mlp_shared_expert_down_proj_weight_packed.reshard.layer_9_output.2.0'
    %w158 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0108', Output: 'n701_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n701_swz.reshard.layer_9_output.3.0'
    %w159 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n704')): // {f32[1,1], (B,B), [1,1], } name='n704.reshard.layer_9_output.4.0'
    %w160 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0109', Output: 'w_llm_model_layers_9_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_9_mlp_shared_expert_gate_weight.reshard.layer_9_output.5.0'
    %w161 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0116', Output: 'n732')): // {U8[1024,1024], (B,B), [1024,1024], } name='n732.reshard.layer_9_output.6.0'
    %w162 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0117', Output: 'n733_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n733_swz.reshard.layer_9_output.7.0'
    %w163 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n739')): // {f32[1024], (B), [1024], } name='n739.reshard.layer_9_output.9.0'
    %w164 = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0121', Output: 'w_llm_model_layers_10_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_10_linear_attn_conv1d_weight.reshard.layer_10_attention.4.0'
    %w165 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0122', Output: 'w_llm_model_layers_10_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_10_linear_attn_A_log.reshard.layer_10_attention.5.0'
    %w166 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0123', Output: 'w_llm_model_layers_10_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_10_linear_attn_dt_bias.reshard.layer_10_attention.6.0'
    %w167 = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0124', Output: 'w_llm_model_layers_10_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_10_linear_attn_norm_weight.reshard.layer_10_attention.7.0'
    %w168 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0125', Output: 'n745')): // {U8[2048,2048], (B,B), [2048,2048], } name='n745.reshard.layer_10_attention.8.0'
    %w169 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0125', Output: 'n746_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n746_swz.reshard.layer_10_attention.9.0'
    %w170 = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0126', Output: 'n760')): // {U8[12352,1024], (B,B), [12352,1024], } name='n760.reshard.layer_10_attention.11.0'
    %w171 = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0126', Output: 'n761_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n761_swz.reshard.layer_10_attention.12.0'
    %w172 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0118', Output: 'w_llm_model_layers_10_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_10_mlp_shared_expert_down_proj_weight_packed.reshard.layer_10_output.2.0'
    %w173 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0119', Output: 'n740_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n740_swz.reshard.layer_10_output.3.0'
    %w174 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n743')): // {f32[1,1], (B,B), [1,1], } name='n743.reshard.layer_10_output.4.0'
    %w175 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0120', Output: 'w_llm_model_layers_10_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_10_mlp_shared_expert_gate_weight.reshard.layer_10_output.5.0'
    %w176 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0127', Output: 'n771')): // {U8[1024,1024], (B,B), [1024,1024], } name='n771.reshard.layer_10_output.6.0'
    %w177 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0128', Output: 'n772_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n772_swz.reshard.layer_10_output.7.0'
    %w178 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n778')): // {f32[1024], (B), [1024], } name='n778.reshard.layer_10_output.9.0'
    %w179 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0133', Output: 'w_llm_model_layers_11_self_attn_o_proj_weight_packed')): // {U8[2048,2048], (B,B), [2048,2048], } name='w_llm_model_layers_11_self_attn_o_proj_weight_packed.reshard.layer_11_attention.8.0'
    %w180 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0134', Output: 'n783_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n783_swz.reshard.layer_11_attention.9.0'
    %w181 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n786')): // {f32[1,1], (B,B), [1,1], } name='n786.reshard.layer_11_attention.10.0'
    %w182 = Distributed.ShardedView(NewType: U8[9216,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[9216,1024], Recipe: 'constant_recipe_0135', Output: 'n804')): // {U8[9216,1024], (B,B), [9216,1024], } name='n804.reshard.layer_11_attention.11.0'
    %w183 = Distributed.ShardedView(NewType: U8[9216,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[9216,128], Recipe: 'constant_recipe_0136', Output: 'n810_swz')): // {U8[9216,128], (B,B), [9216,128], } name='n810_swz.reshard.layer_11_attention.12.0'
    %w184 = Distributed.ShardedView(NewType: f32[9216], (B), [x:1], Partial: , ConstAssetRef(f32[9216], Recipe: 'constant_recipe_0004', Output: 'n821')): // {f32[9216], (B), [9216], } name='n821.reshard.layer_11_attention.14.0'
    %w185 = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0129', Output: 'w_llm_model_layers_11_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_11_mlp_gate_weight.reshard.layer_11_output.2.0'
    %w186 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0130', Output: 'w_llm_model_layers_11_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_11_mlp_shared_expert_down_proj_weight_packed.reshard.layer_11_output.3.0'
    %w187 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0131', Output: 'n779_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n779_swz.reshard.layer_11_output.4.0'
    %w188 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n782')): // {f32[1,1], (B,B), [1,1], } name='n782.reshard.layer_11_output.5.0'
    %w189 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0132', Output: 'w_llm_model_layers_11_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_11_mlp_shared_expert_gate_weight.reshard.layer_11_output.6.0'
    %w190 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0137', Output: 'n830')): // {U8[1024,1024], (B,B), [1024,1024], } name='n830.reshard.layer_11_output.7.0'
    %w191 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0138', Output: 'n831_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n831_swz.reshard.layer_11_output.8.0'
    %w192 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n837')): // {f32[1024], (B), [1024], } name='n837.reshard.layer_11_output.10.0'
    %w193 = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 8)): // {i32[], (), [], } name='offload_layer_8.reshard281'
    %w194 = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0143', Output: 'w_llm_model_layers_12_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_12_linear_attn_conv1d_weight.reshard.layer_12_attention.4.0'
    %w195 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0144', Output: 'w_llm_model_layers_12_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_12_linear_attn_A_log.reshard.layer_12_attention.5.0'
    %w196 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0145', Output: 'w_llm_model_layers_12_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_12_linear_attn_dt_bias.reshard.layer_12_attention.6.0'
    %w197 = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0146', Output: 'w_llm_model_layers_12_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_12_linear_attn_norm_weight.reshard.layer_12_attention.7.0'
    %w198 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0147', Output: 'n873')): // {U8[2048,2048], (B,B), [2048,2048], } name='n873.reshard.layer_12_attention.8.0'
    %w199 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0147', Output: 'n874_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n874_swz.reshard.layer_12_attention.9.0'
    %w200 = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0148', Output: 'n888')): // {U8[12352,1024], (B,B), [12352,1024], } name='n888.reshard.layer_12_attention.11.0'
    %w201 = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0148', Output: 'n889_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n889_swz.reshard.layer_12_attention.12.0'
    %w202 = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0139', Output: 'w_llm_model_layers_12_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_12_mlp_gate_weight.reshard.layer_12_output.2.0'
    %w203 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0140', Output: 'w_llm_model_layers_12_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_12_mlp_shared_expert_down_proj_weight_packed.reshard.layer_12_output.3.0'
    %w204 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0141', Output: 'n868_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n868_swz.reshard.layer_12_output.4.0'
    %w205 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n871')): // {f32[1,1], (B,B), [1,1], } name='n871.reshard.layer_12_output.5.0'
    %w206 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0142', Output: 'w_llm_model_layers_12_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_12_mlp_shared_expert_gate_weight.reshard.layer_12_output.6.0'
    %w207 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0149', Output: 'n899')): // {U8[1024,1024], (B,B), [1024,1024], } name='n899.reshard.layer_12_output.7.0'
    %w208 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0150', Output: 'n900_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n900_swz.reshard.layer_12_output.8.0'
    %w209 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n906')): // {f32[1024], (B), [1024], } name='n906.reshard.layer_12_output.10.0'
    %w210 = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 9)): // {i32[], (), [], } name='offload_layer_9.reshard300'
    %w211 = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0155', Output: 'w_llm_model_layers_13_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_13_linear_attn_conv1d_weight.reshard.layer_13_attention.4.0'
    %w212 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0156', Output: 'w_llm_model_layers_13_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_13_linear_attn_A_log.reshard.layer_13_attention.5.0'
    %w213 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0157', Output: 'w_llm_model_layers_13_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_13_linear_attn_dt_bias.reshard.layer_13_attention.6.0'
    %w214 = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0158', Output: 'w_llm_model_layers_13_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_13_linear_attn_norm_weight.reshard.layer_13_attention.7.0'
    %w215 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0159', Output: 'n939')): // {U8[2048,2048], (B,B), [2048,2048], } name='n939.reshard.layer_13_attention.8.0'
    %w216 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0159', Output: 'n940_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n940_swz.reshard.layer_13_attention.9.0'
    %w217 = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0160', Output: 'n954')): // {U8[12352,1024], (B,B), [12352,1024], } name='n954.reshard.layer_13_attention.11.0'
    %w218 = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0160', Output: 'n955_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n955_swz.reshard.layer_13_attention.12.0'
    %w219 = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0151', Output: 'w_llm_model_layers_13_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_13_mlp_gate_weight.reshard.layer_13_output.2.0'
    %w220 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0152', Output: 'w_llm_model_layers_13_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_13_mlp_shared_expert_down_proj_weight_packed.reshard.layer_13_output.3.0'
    %w221 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0153', Output: 'n934_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n934_swz.reshard.layer_13_output.4.0'
    %w222 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n937')): // {f32[1,1], (B,B), [1,1], } name='n937.reshard.layer_13_output.5.0'
    %w223 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0154', Output: 'w_llm_model_layers_13_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_13_mlp_shared_expert_gate_weight.reshard.layer_13_output.6.0'
    %w224 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0161', Output: 'n965')): // {U8[1024,1024], (B,B), [1024,1024], } name='n965.reshard.layer_13_output.7.0'
    %w225 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0162', Output: 'n966_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n966_swz.reshard.layer_13_output.8.0'
    %w226 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n972')): // {f32[1024], (B), [1024], } name='n972.reshard.layer_13_output.10.0'
    %w227 = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 10)): // {i32[], (), [], } name='offload_layer_10.reshard319'
    %w228 = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0166', Output: 'w_llm_model_layers_14_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_14_linear_attn_conv1d_weight.reshard.layer_14_attention.4.0'
    %w229 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0167', Output: 'w_llm_model_layers_14_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_14_linear_attn_A_log.reshard.layer_14_attention.5.0'
    %w230 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0168', Output: 'w_llm_model_layers_14_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_14_linear_attn_dt_bias.reshard.layer_14_attention.6.0'
    %w231 = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0169', Output: 'w_llm_model_layers_14_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_14_linear_attn_norm_weight.reshard.layer_14_attention.7.0'
    %w232 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0170', Output: 'n1005')): // {U8[2048,2048], (B,B), [2048,2048], } name='n1005.reshard.layer_14_attention.8.0'
    %w233 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0170', Output: 'n1006_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n1006_swz.reshard.layer_14_attention.9.0'
    %w234 = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0171', Output: 'n1020')): // {U8[12352,1024], (B,B), [12352,1024], } name='n1020.reshard.layer_14_attention.11.0'
    %w235 = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0171', Output: 'n1021_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n1021_swz.reshard.layer_14_attention.12.0'
    %w236 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0163', Output: 'w_llm_model_layers_14_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_14_mlp_shared_expert_down_proj_weight_packed.reshard.layer_14_output.2.0'
    %w237 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0164', Output: 'n1000_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n1000_swz.reshard.layer_14_output.3.0'
    %w238 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n1003')): // {f32[1,1], (B,B), [1,1], } name='n1003.reshard.layer_14_output.4.0'
    %w239 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0165', Output: 'w_llm_model_layers_14_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_14_mlp_shared_expert_gate_weight.reshard.layer_14_output.5.0'
    %w240 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0172', Output: 'n1031')): // {U8[1024,1024], (B,B), [1024,1024], } name='n1031.reshard.layer_14_output.6.0'
    %w241 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0173', Output: 'n1032_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n1032_swz.reshard.layer_14_output.7.0'
    %w242 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n1038')): // {f32[1024], (B), [1024], } name='n1038.reshard.layer_14_output.9.0'
    %w243 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0177', Output: 'w_llm_model_layers_15_self_attn_o_proj_weight_packed')): // {U8[2048,2048], (B,B), [2048,2048], } name='w_llm_model_layers_15_self_attn_o_proj_weight_packed.reshard.layer_15_attention.8.0'
    %w244 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0178', Output: 'n1043_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n1043_swz.reshard.layer_15_attention.9.0'
    %w245 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n1046')): // {f32[1,1], (B,B), [1,1], } name='n1046.reshard.layer_15_attention.10.0'
    %w246 = Distributed.ShardedView(NewType: U8[9216,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[9216,1024], Recipe: 'constant_recipe_0179', Output: 'n1064')): // {U8[9216,1024], (B,B), [9216,1024], } name='n1064.reshard.layer_15_attention.11.0'
    %w247 = Distributed.ShardedView(NewType: U8[9216,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[9216,128], Recipe: 'constant_recipe_0180', Output: 'n1070_swz')): // {U8[9216,128], (B,B), [9216,128], } name='n1070_swz.reshard.layer_15_attention.12.0'
    %w248 = Distributed.ShardedView(NewType: f32[9216], (B), [x:1], Partial: , ConstAssetRef(f32[9216], Recipe: 'constant_recipe_0004', Output: 'n1081')): // {f32[9216], (B), [9216], } name='n1081.reshard.layer_15_attention.14.0'
    %w249 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0174', Output: 'w_llm_model_layers_15_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_15_mlp_shared_expert_down_proj_weight_packed.reshard.layer_15_output.2.0'
    %w250 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0175', Output: 'n1039_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n1039_swz.reshard.layer_15_output.3.0'
    %w251 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n1042')): // {f32[1,1], (B,B), [1,1], } name='n1042.reshard.layer_15_output.4.0'
    %w252 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0176', Output: 'w_llm_model_layers_15_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_15_mlp_shared_expert_gate_weight.reshard.layer_15_output.5.0'
    %w253 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0181', Output: 'n1090')): // {U8[1024,1024], (B,B), [1024,1024], } name='n1090.reshard.layer_15_output.6.0'
    %w254 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0182', Output: 'n1091_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n1091_swz.reshard.layer_15_output.7.0'
    %w255 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n1097')): // {f32[1024], (B), [1024], } name='n1097.reshard.layer_15_output.9.0'
    %w256 = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0186', Output: 'w_llm_model_layers_16_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_16_linear_attn_conv1d_weight.reshard.layer_16_attention.4.0'
    %w257 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0187', Output: 'w_llm_model_layers_16_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_16_linear_attn_A_log.reshard.layer_16_attention.5.0'
    %w258 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0188', Output: 'w_llm_model_layers_16_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_16_linear_attn_dt_bias.reshard.layer_16_attention.6.0'
    %w259 = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0189', Output: 'w_llm_model_layers_16_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_16_linear_attn_norm_weight.reshard.layer_16_attention.7.0'
    %w260 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0190', Output: 'n1106')): // {U8[2048,2048], (B,B), [2048,2048], } name='n1106.reshard.layer_16_attention.8.0'
    %w261 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0190', Output: 'n1107_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n1107_swz.reshard.layer_16_attention.9.0'
    %w262 = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0191', Output: 'n1121')): // {U8[12352,1024], (B,B), [12352,1024], } name='n1121.reshard.layer_16_attention.11.0'
    %w263 = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0191', Output: 'n1122_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n1122_swz.reshard.layer_16_attention.12.0'
    %w264 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0183', Output: 'w_llm_model_layers_16_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_16_mlp_shared_expert_down_proj_weight_packed.reshard.layer_16_output.2.0'
    %w265 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0184', Output: 'n1101_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n1101_swz.reshard.layer_16_output.3.0'
    %w266 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n1104')): // {f32[1,1], (B,B), [1,1], } name='n1104.reshard.layer_16_output.4.0'
    %w267 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0185', Output: 'w_llm_model_layers_16_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_16_mlp_shared_expert_gate_weight.reshard.layer_16_output.5.0'
    %w268 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0192', Output: 'n1132')): // {U8[1024,1024], (B,B), [1024,1024], } name='n1132.reshard.layer_16_output.6.0'
    %w269 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0193', Output: 'n1133_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n1133_swz.reshard.layer_16_output.7.0'
    %w270 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n1139')): // {f32[1024], (B), [1024], } name='n1139.reshard.layer_16_output.9.0'
    %w271 = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0197', Output: 'w_llm_model_layers_17_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_17_linear_attn_conv1d_weight.reshard.layer_17_attention.4.0'
    %w272 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0198', Output: 'w_llm_model_layers_17_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_17_linear_attn_A_log.reshard.layer_17_attention.5.0'
    %w273 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0199', Output: 'w_llm_model_layers_17_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_17_linear_attn_dt_bias.reshard.layer_17_attention.6.0'
    %w274 = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0200', Output: 'w_llm_model_layers_17_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_17_linear_attn_norm_weight.reshard.layer_17_attention.7.0'
    %w275 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0201', Output: 'n1145')): // {U8[2048,2048], (B,B), [2048,2048], } name='n1145.reshard.layer_17_attention.8.0'
    %w276 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0201', Output: 'n1146_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n1146_swz.reshard.layer_17_attention.9.0'
    %w277 = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0202', Output: 'n1160')): // {U8[12352,1024], (B,B), [12352,1024], } name='n1160.reshard.layer_17_attention.11.0'
    %w278 = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0202', Output: 'n1161_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n1161_swz.reshard.layer_17_attention.12.0'
    %w279 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0194', Output: 'w_llm_model_layers_17_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_17_mlp_shared_expert_down_proj_weight_packed.reshard.layer_17_output.2.0'
    %w280 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0195', Output: 'n1140_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n1140_swz.reshard.layer_17_output.3.0'
    %w281 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n1143')): // {f32[1,1], (B,B), [1,1], } name='n1143.reshard.layer_17_output.4.0'
    %w282 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0196', Output: 'w_llm_model_layers_17_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_17_mlp_shared_expert_gate_weight.reshard.layer_17_output.5.0'
    %w283 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0203', Output: 'n1171')): // {U8[1024,1024], (B,B), [1024,1024], } name='n1171.reshard.layer_17_output.6.0'
    %w284 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0204', Output: 'n1172_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n1172_swz.reshard.layer_17_output.7.0'
    %w285 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n1178')): // {f32[1024], (B), [1024], } name='n1178.reshard.layer_17_output.9.0'
    %w286 = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0208', Output: 'w_llm_model_layers_18_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_18_linear_attn_conv1d_weight.reshard.layer_18_attention.4.0'
    %w287 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0209', Output: 'w_llm_model_layers_18_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_18_linear_attn_A_log.reshard.layer_18_attention.5.0'
    %w288 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0210', Output: 'w_llm_model_layers_18_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_18_linear_attn_dt_bias.reshard.layer_18_attention.6.0'
    %w289 = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0211', Output: 'w_llm_model_layers_18_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_18_linear_attn_norm_weight.reshard.layer_18_attention.7.0'
    %w290 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0212', Output: 'n1184')): // {U8[2048,2048], (B,B), [2048,2048], } name='n1184.reshard.layer_18_attention.8.0'
    %w291 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0212', Output: 'n1185_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n1185_swz.reshard.layer_18_attention.9.0'
    %w292 = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0213', Output: 'n1199')): // {U8[12352,1024], (B,B), [12352,1024], } name='n1199.reshard.layer_18_attention.11.0'
    %w293 = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0213', Output: 'n1200_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n1200_swz.reshard.layer_18_attention.12.0'
    %w294 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0205', Output: 'w_llm_model_layers_18_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_18_mlp_shared_expert_down_proj_weight_packed.reshard.layer_18_output.2.0'
    %w295 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0206', Output: 'n1179_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n1179_swz.reshard.layer_18_output.3.0'
    %w296 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n1182')): // {f32[1,1], (B,B), [1,1], } name='n1182.reshard.layer_18_output.4.0'
    %w297 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0207', Output: 'w_llm_model_layers_18_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_18_mlp_shared_expert_gate_weight.reshard.layer_18_output.5.0'
    %w298 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0214', Output: 'n1210')): // {U8[1024,1024], (B,B), [1024,1024], } name='n1210.reshard.layer_18_output.6.0'
    %w299 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0215', Output: 'n1211_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n1211_swz.reshard.layer_18_output.7.0'
    %w300 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n1217')): // {f32[1024], (B), [1024], } name='n1217.reshard.layer_18_output.9.0'
    %w301 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0220', Output: 'w_llm_model_layers_19_self_attn_o_proj_weight_packed')): // {U8[2048,2048], (B,B), [2048,2048], } name='w_llm_model_layers_19_self_attn_o_proj_weight_packed.reshard.layer_19_attention.8.0'
    %w302 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0221', Output: 'n1222_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n1222_swz.reshard.layer_19_attention.9.0'
    %w303 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n1225')): // {f32[1,1], (B,B), [1,1], } name='n1225.reshard.layer_19_attention.10.0'
    %w304 = Distributed.ShardedView(NewType: U8[9216,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[9216,1024], Recipe: 'constant_recipe_0222', Output: 'n1243')): // {U8[9216,1024], (B,B), [9216,1024], } name='n1243.reshard.layer_19_attention.11.0'
    %w305 = Distributed.ShardedView(NewType: U8[9216,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[9216,128], Recipe: 'constant_recipe_0223', Output: 'n1249_swz')): // {U8[9216,128], (B,B), [9216,128], } name='n1249_swz.reshard.layer_19_attention.12.0'
    %w306 = Distributed.ShardedView(NewType: f32[9216], (B), [x:1], Partial: , ConstAssetRef(f32[9216], Recipe: 'constant_recipe_0004', Output: 'n1260')): // {f32[9216], (B), [9216], } name='n1260.reshard.layer_19_attention.14.0'
    %w307 = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0216', Output: 'w_llm_model_layers_19_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_19_mlp_gate_weight.reshard.layer_19_output.2.0'
    %w308 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0217', Output: 'w_llm_model_layers_19_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_19_mlp_shared_expert_down_proj_weight_packed.reshard.layer_19_output.3.0'
    %w309 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0218', Output: 'n1218_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n1218_swz.reshard.layer_19_output.4.0'
    %w310 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n1221')): // {f32[1,1], (B,B), [1,1], } name='n1221.reshard.layer_19_output.5.0'
    %w311 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0219', Output: 'w_llm_model_layers_19_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_19_mlp_shared_expert_gate_weight.reshard.layer_19_output.6.0'
    %w312 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0224', Output: 'n1269')): // {U8[1024,1024], (B,B), [1024,1024], } name='n1269.reshard.layer_19_output.7.0'
    %w313 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0225', Output: 'n1270_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n1270_swz.reshard.layer_19_output.8.0'
    %w314 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n1276')): // {f32[1024], (B), [1024], } name='n1276.reshard.layer_19_output.10.0'
    %w315 = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 11)): // {i32[], (), [], } name='offload_layer_11.reshard423'
    %w316 = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0229', Output: 'w_llm_model_layers_20_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_20_linear_attn_conv1d_weight.reshard.layer_20_attention.4.0'
    %w317 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0230', Output: 'w_llm_model_layers_20_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_20_linear_attn_A_log.reshard.layer_20_attention.5.0'
    %w318 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0231', Output: 'w_llm_model_layers_20_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_20_linear_attn_dt_bias.reshard.layer_20_attention.6.0'
    %w319 = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0232', Output: 'w_llm_model_layers_20_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_20_linear_attn_norm_weight.reshard.layer_20_attention.7.0'
    %w320 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0233', Output: 'n1312')): // {U8[2048,2048], (B,B), [2048,2048], } name='n1312.reshard.layer_20_attention.8.0'
    %w321 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0233', Output: 'n1313_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n1313_swz.reshard.layer_20_attention.9.0'
    %w322 = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0234', Output: 'n1327')): // {U8[12352,1024], (B,B), [12352,1024], } name='n1327.reshard.layer_20_attention.11.0'
    %w323 = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0234', Output: 'n1328_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n1328_swz.reshard.layer_20_attention.12.0'
    %w324 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0226', Output: 'w_llm_model_layers_20_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_20_mlp_shared_expert_down_proj_weight_packed.reshard.layer_20_output.2.0'
    %w325 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0227', Output: 'n1307_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n1307_swz.reshard.layer_20_output.3.0'
    %w326 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n1310')): // {f32[1,1], (B,B), [1,1], } name='n1310.reshard.layer_20_output.4.0'
    %w327 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0228', Output: 'w_llm_model_layers_20_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_20_mlp_shared_expert_gate_weight.reshard.layer_20_output.5.0'
    %w328 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0235', Output: 'n1338')): // {U8[1024,1024], (B,B), [1024,1024], } name='n1338.reshard.layer_20_output.6.0'
    %w329 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0236', Output: 'n1339_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n1339_swz.reshard.layer_20_output.7.0'
    %w330 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n1345')): // {f32[1024], (B), [1024], } name='n1345.reshard.layer_20_output.9.0'
    %w331 = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0241', Output: 'w_llm_model_layers_21_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_21_linear_attn_conv1d_weight.reshard.layer_21_attention.4.0'
    %w332 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0242', Output: 'w_llm_model_layers_21_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_21_linear_attn_A_log.reshard.layer_21_attention.5.0'
    %w333 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0243', Output: 'w_llm_model_layers_21_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_21_linear_attn_dt_bias.reshard.layer_21_attention.6.0'
    %w334 = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0244', Output: 'w_llm_model_layers_21_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_21_linear_attn_norm_weight.reshard.layer_21_attention.7.0'
    %w335 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0245', Output: 'n1351')): // {U8[2048,2048], (B,B), [2048,2048], } name='n1351.reshard.layer_21_attention.8.0'
    %w336 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0245', Output: 'n1352_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n1352_swz.reshard.layer_21_attention.9.0'
    %w337 = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0246', Output: 'n1366')): // {U8[12352,1024], (B,B), [12352,1024], } name='n1366.reshard.layer_21_attention.11.0'
    %w338 = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0246', Output: 'n1367_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n1367_swz.reshard.layer_21_attention.12.0'
    %w339 = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0237', Output: 'w_llm_model_layers_21_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_21_mlp_gate_weight.reshard.layer_21_output.2.0'
    %w340 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0238', Output: 'w_llm_model_layers_21_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_21_mlp_shared_expert_down_proj_weight_packed.reshard.layer_21_output.3.0'
    %w341 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0239', Output: 'n1346_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n1346_swz.reshard.layer_21_output.4.0'
    %w342 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n1349')): // {f32[1,1], (B,B), [1,1], } name='n1349.reshard.layer_21_output.5.0'
    %w343 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0240', Output: 'w_llm_model_layers_21_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_21_mlp_shared_expert_gate_weight.reshard.layer_21_output.6.0'
    %w344 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0247', Output: 'n1377')): // {U8[1024,1024], (B,B), [1024,1024], } name='n1377.reshard.layer_21_output.7.0'
    %w345 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0248', Output: 'n1378_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n1378_swz.reshard.layer_21_output.8.0'
    %w346 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n1384')): // {f32[1024], (B), [1024], } name='n1384.reshard.layer_21_output.10.0'
    %w347 = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 12)): // {i32[], (), [], } name='offload_layer_12.reshard459'
    %w348 = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0253', Output: 'w_llm_model_layers_22_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_22_linear_attn_conv1d_weight.reshard.layer_22_attention.4.0'
    %w349 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0254', Output: 'w_llm_model_layers_22_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_22_linear_attn_A_log.reshard.layer_22_attention.5.0'
    %w350 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0255', Output: 'w_llm_model_layers_22_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_22_linear_attn_dt_bias.reshard.layer_22_attention.6.0'
    %w351 = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0256', Output: 'w_llm_model_layers_22_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_22_linear_attn_norm_weight.reshard.layer_22_attention.7.0'
    %w352 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0257', Output: 'n1417')): // {U8[2048,2048], (B,B), [2048,2048], } name='n1417.reshard.layer_22_attention.8.0'
    %w353 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0257', Output: 'n1418_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n1418_swz.reshard.layer_22_attention.9.0'
    %w354 = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0258', Output: 'n1432')): // {U8[12352,1024], (B,B), [12352,1024], } name='n1432.reshard.layer_22_attention.11.0'
    %w355 = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0258', Output: 'n1433_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n1433_swz.reshard.layer_22_attention.12.0'
    %w356 = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0249', Output: 'w_llm_model_layers_22_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_22_mlp_gate_weight.reshard.layer_22_output.2.0'
    %w357 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0250', Output: 'w_llm_model_layers_22_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_22_mlp_shared_expert_down_proj_weight_packed.reshard.layer_22_output.3.0'
    %w358 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0251', Output: 'n1412_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n1412_swz.reshard.layer_22_output.4.0'
    %w359 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n1415')): // {f32[1,1], (B,B), [1,1], } name='n1415.reshard.layer_22_output.5.0'
    %w360 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0252', Output: 'w_llm_model_layers_22_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_22_mlp_shared_expert_gate_weight.reshard.layer_22_output.6.0'
    %w361 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0259', Output: 'n1443')): // {U8[1024,1024], (B,B), [1024,1024], } name='n1443.reshard.layer_22_output.7.0'
    %w362 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0260', Output: 'n1444_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n1444_swz.reshard.layer_22_output.8.0'
    %w363 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n1450')): // {f32[1024], (B), [1024], } name='n1450.reshard.layer_22_output.10.0'
    %w364 = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 13)): // {i32[], (), [], } name='offload_layer_13.reshard478'
    %w365 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0265', Output: 'w_llm_model_layers_23_self_attn_o_proj_weight_packed')): // {U8[2048,2048], (B,B), [2048,2048], } name='w_llm_model_layers_23_self_attn_o_proj_weight_packed.reshard.layer_23_attention.8.0'
    %w366 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0266', Output: 'n1482_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n1482_swz.reshard.layer_23_attention.9.0'
    %w367 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n1485')): // {f32[1,1], (B,B), [1,1], } name='n1485.reshard.layer_23_attention.10.0'
    %w368 = Distributed.ShardedView(NewType: U8[9216,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[9216,1024], Recipe: 'constant_recipe_0267', Output: 'n1503')): // {U8[9216,1024], (B,B), [9216,1024], } name='n1503.reshard.layer_23_attention.11.0'
    %w369 = Distributed.ShardedView(NewType: U8[9216,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[9216,128], Recipe: 'constant_recipe_0268', Output: 'n1509_swz')): // {U8[9216,128], (B,B), [9216,128], } name='n1509_swz.reshard.layer_23_attention.12.0'
    %w370 = Distributed.ShardedView(NewType: f32[9216], (B), [x:1], Partial: , ConstAssetRef(f32[9216], Recipe: 'constant_recipe_0004', Output: 'n1520')): // {f32[9216], (B), [9216], } name='n1520.reshard.layer_23_attention.14.0'
    %w371 = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0261', Output: 'w_llm_model_layers_23_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_23_mlp_gate_weight.reshard.layer_23_output.2.0'
    %w372 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0262', Output: 'w_llm_model_layers_23_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_23_mlp_shared_expert_down_proj_weight_packed.reshard.layer_23_output.3.0'
    %w373 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0263', Output: 'n1478_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n1478_swz.reshard.layer_23_output.4.0'
    %w374 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n1481')): // {f32[1,1], (B,B), [1,1], } name='n1481.reshard.layer_23_output.5.0'
    %w375 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0264', Output: 'w_llm_model_layers_23_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_23_mlp_shared_expert_gate_weight.reshard.layer_23_output.6.0'
    %w376 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0269', Output: 'n1529')): // {U8[1024,1024], (B,B), [1024,1024], } name='n1529.reshard.layer_23_output.7.0'
    %w377 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0270', Output: 'n1530_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n1530_swz.reshard.layer_23_output.8.0'
    %w378 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n1536')): // {f32[1024], (B), [1024], } name='n1536.reshard.layer_23_output.10.0'
    %w379 = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 14)): // {i32[], (), [], } name='offload_layer_14.reshard497'
    %w380 = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0275', Output: 'w_llm_model_layers_24_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_24_linear_attn_conv1d_weight.reshard.layer_24_attention.4.0'
    %w381 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0276', Output: 'w_llm_model_layers_24_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_24_linear_attn_A_log.reshard.layer_24_attention.5.0'
    %w382 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0277', Output: 'w_llm_model_layers_24_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_24_linear_attn_dt_bias.reshard.layer_24_attention.6.0'
    %w383 = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0278', Output: 'w_llm_model_layers_24_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_24_linear_attn_norm_weight.reshard.layer_24_attention.7.0'
    %w384 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0279', Output: 'n1572')): // {U8[2048,2048], (B,B), [2048,2048], } name='n1572.reshard.layer_24_attention.8.0'
    %w385 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0279', Output: 'n1573_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n1573_swz.reshard.layer_24_attention.9.0'
    %w386 = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0280', Output: 'n1587')): // {U8[12352,1024], (B,B), [12352,1024], } name='n1587.reshard.layer_24_attention.11.0'
    %w387 = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0280', Output: 'n1588_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n1588_swz.reshard.layer_24_attention.12.0'
    %w388 = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0271', Output: 'w_llm_model_layers_24_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_24_mlp_gate_weight.reshard.layer_24_output.2.0'
    %w389 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0272', Output: 'w_llm_model_layers_24_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_24_mlp_shared_expert_down_proj_weight_packed.reshard.layer_24_output.3.0'
    %w390 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0273', Output: 'n1567_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n1567_swz.reshard.layer_24_output.4.0'
    %w391 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n1570')): // {f32[1,1], (B,B), [1,1], } name='n1570.reshard.layer_24_output.5.0'
    %w392 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0274', Output: 'w_llm_model_layers_24_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_24_mlp_shared_expert_gate_weight.reshard.layer_24_output.6.0'
    %w393 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0281', Output: 'n1598')): // {U8[1024,1024], (B,B), [1024,1024], } name='n1598.reshard.layer_24_output.7.0'
    %w394 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0282', Output: 'n1599_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n1599_swz.reshard.layer_24_output.8.0'
    %w395 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n1605')): // {f32[1024], (B), [1024], } name='n1605.reshard.layer_24_output.10.0'
    %w396 = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 15)): // {i32[], (), [], } name='offload_layer_15.reshard516'
    %w397 = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0287', Output: 'w_llm_model_layers_25_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_25_linear_attn_conv1d_weight.reshard.layer_25_attention.4.0'
    %w398 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0288', Output: 'w_llm_model_layers_25_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_25_linear_attn_A_log.reshard.layer_25_attention.5.0'
    %w399 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0289', Output: 'w_llm_model_layers_25_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_25_linear_attn_dt_bias.reshard.layer_25_attention.6.0'
    %w400 = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0290', Output: 'w_llm_model_layers_25_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_25_linear_attn_norm_weight.reshard.layer_25_attention.7.0'
    %w401 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0291', Output: 'n1638')): // {U8[2048,2048], (B,B), [2048,2048], } name='n1638.reshard.layer_25_attention.8.0'
    %w402 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0291', Output: 'n1639_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n1639_swz.reshard.layer_25_attention.9.0'
    %w403 = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0292', Output: 'n1653')): // {U8[12352,1024], (B,B), [12352,1024], } name='n1653.reshard.layer_25_attention.11.0'
    %w404 = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0292', Output: 'n1654_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n1654_swz.reshard.layer_25_attention.12.0'
    %w405 = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0283', Output: 'w_llm_model_layers_25_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_25_mlp_gate_weight.reshard.layer_25_output.2.0'
    %w406 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0284', Output: 'w_llm_model_layers_25_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_25_mlp_shared_expert_down_proj_weight_packed.reshard.layer_25_output.3.0'
    %w407 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0285', Output: 'n1633_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n1633_swz.reshard.layer_25_output.4.0'
    %w408 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n1636')): // {f32[1,1], (B,B), [1,1], } name='n1636.reshard.layer_25_output.5.0'
    %w409 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0286', Output: 'w_llm_model_layers_25_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_25_mlp_shared_expert_gate_weight.reshard.layer_25_output.6.0'
    %w410 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0293', Output: 'n1664')): // {U8[1024,1024], (B,B), [1024,1024], } name='n1664.reshard.layer_25_output.7.0'
    %w411 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0294', Output: 'n1665_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n1665_swz.reshard.layer_25_output.8.0'
    %w412 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n1671')): // {f32[1024], (B), [1024], } name='n1671.reshard.layer_25_output.10.0'
    %w413 = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 16)): // {i32[], (), [], } name='offload_layer_16.reshard535'
    %w414 = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0299', Output: 'w_llm_model_layers_26_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_26_linear_attn_conv1d_weight.reshard.layer_26_attention.4.0'
    %w415 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0300', Output: 'w_llm_model_layers_26_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_26_linear_attn_A_log.reshard.layer_26_attention.5.0'
    %w416 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0301', Output: 'w_llm_model_layers_26_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_26_linear_attn_dt_bias.reshard.layer_26_attention.6.0'
    %w417 = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0302', Output: 'w_llm_model_layers_26_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_26_linear_attn_norm_weight.reshard.layer_26_attention.7.0'
    %w418 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0303', Output: 'n1704')): // {U8[2048,2048], (B,B), [2048,2048], } name='n1704.reshard.layer_26_attention.8.0'
    %w419 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0303', Output: 'n1705_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n1705_swz.reshard.layer_26_attention.9.0'
    %w420 = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0304', Output: 'n1719')): // {U8[12352,1024], (B,B), [12352,1024], } name='n1719.reshard.layer_26_attention.11.0'
    %w421 = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0304', Output: 'n1720_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n1720_swz.reshard.layer_26_attention.12.0'
    %w422 = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0295', Output: 'w_llm_model_layers_26_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_26_mlp_gate_weight.reshard.layer_26_output.2.0'
    %w423 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0296', Output: 'w_llm_model_layers_26_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_26_mlp_shared_expert_down_proj_weight_packed.reshard.layer_26_output.3.0'
    %w424 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0297', Output: 'n1699_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n1699_swz.reshard.layer_26_output.4.0'
    %w425 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n1702')): // {f32[1,1], (B,B), [1,1], } name='n1702.reshard.layer_26_output.5.0'
    %w426 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0298', Output: 'w_llm_model_layers_26_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_26_mlp_shared_expert_gate_weight.reshard.layer_26_output.6.0'
    %w427 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0305', Output: 'n1730')): // {U8[1024,1024], (B,B), [1024,1024], } name='n1730.reshard.layer_26_output.7.0'
    %w428 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0306', Output: 'n1731_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n1731_swz.reshard.layer_26_output.8.0'
    %w429 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n1737')): // {f32[1024], (B), [1024], } name='n1737.reshard.layer_26_output.10.0'
    %w430 = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 17)): // {i32[], (), [], } name='offload_layer_17.reshard554'
    %w431 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0311', Output: 'w_llm_model_layers_27_self_attn_o_proj_weight_packed')): // {U8[2048,2048], (B,B), [2048,2048], } name='w_llm_model_layers_27_self_attn_o_proj_weight_packed.reshard.layer_27_attention.8.0'
    %w432 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0312', Output: 'n1769_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n1769_swz.reshard.layer_27_attention.9.0'
    %w433 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n1772')): // {f32[1,1], (B,B), [1,1], } name='n1772.reshard.layer_27_attention.10.0'
    %w434 = Distributed.ShardedView(NewType: U8[9216,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[9216,1024], Recipe: 'constant_recipe_0313', Output: 'n1790')): // {U8[9216,1024], (B,B), [9216,1024], } name='n1790.reshard.layer_27_attention.11.0'
    %w435 = Distributed.ShardedView(NewType: U8[9216,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[9216,128], Recipe: 'constant_recipe_0314', Output: 'n1796_swz')): // {U8[9216,128], (B,B), [9216,128], } name='n1796_swz.reshard.layer_27_attention.12.0'
    %w436 = Distributed.ShardedView(NewType: f32[9216], (B), [x:1], Partial: , ConstAssetRef(f32[9216], Recipe: 'constant_recipe_0004', Output: 'n1807')): // {f32[9216], (B), [9216], } name='n1807.reshard.layer_27_attention.14.0'
    %w437 = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0307', Output: 'w_llm_model_layers_27_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_27_mlp_gate_weight.reshard.layer_27_output.2.0'
    %w438 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0308', Output: 'w_llm_model_layers_27_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_27_mlp_shared_expert_down_proj_weight_packed.reshard.layer_27_output.3.0'
    %w439 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0309', Output: 'n1765_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n1765_swz.reshard.layer_27_output.4.0'
    %w440 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n1768')): // {f32[1,1], (B,B), [1,1], } name='n1768.reshard.layer_27_output.5.0'
    %w441 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0310', Output: 'w_llm_model_layers_27_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_27_mlp_shared_expert_gate_weight.reshard.layer_27_output.6.0'
    %w442 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0315', Output: 'n1816')): // {U8[1024,1024], (B,B), [1024,1024], } name='n1816.reshard.layer_27_output.7.0'
    %w443 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0316', Output: 'n1817_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n1817_swz.reshard.layer_27_output.8.0'
    %w444 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n1823')): // {f32[1024], (B), [1024], } name='n1823.reshard.layer_27_output.10.0'
    %w445 = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 18)): // {i32[], (), [], } name='offload_layer_18.reshard573'
    %w446 = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0321', Output: 'w_llm_model_layers_28_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_28_linear_attn_conv1d_weight.reshard.layer_28_attention.4.0'
    %w447 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0322', Output: 'w_llm_model_layers_28_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_28_linear_attn_A_log.reshard.layer_28_attention.5.0'
    %w448 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0323', Output: 'w_llm_model_layers_28_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_28_linear_attn_dt_bias.reshard.layer_28_attention.6.0'
    %w449 = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0324', Output: 'w_llm_model_layers_28_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_28_linear_attn_norm_weight.reshard.layer_28_attention.7.0'
    %w450 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0325', Output: 'n1859')): // {U8[2048,2048], (B,B), [2048,2048], } name='n1859.reshard.layer_28_attention.8.0'
    %w451 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0325', Output: 'n1860_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n1860_swz.reshard.layer_28_attention.9.0'
    %w452 = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0326', Output: 'n1874')): // {U8[12352,1024], (B,B), [12352,1024], } name='n1874.reshard.layer_28_attention.11.0'
    %w453 = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0326', Output: 'n1875_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n1875_swz.reshard.layer_28_attention.12.0'
    %w454 = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0317', Output: 'w_llm_model_layers_28_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_28_mlp_gate_weight.reshard.layer_28_output.2.0'
    %w455 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0318', Output: 'w_llm_model_layers_28_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_28_mlp_shared_expert_down_proj_weight_packed.reshard.layer_28_output.3.0'
    %w456 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0319', Output: 'n1854_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n1854_swz.reshard.layer_28_output.4.0'
    %w457 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n1857')): // {f32[1,1], (B,B), [1,1], } name='n1857.reshard.layer_28_output.5.0'
    %w458 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0320', Output: 'w_llm_model_layers_28_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_28_mlp_shared_expert_gate_weight.reshard.layer_28_output.6.0'
    %w459 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0327', Output: 'n1885')): // {U8[1024,1024], (B,B), [1024,1024], } name='n1885.reshard.layer_28_output.7.0'
    %w460 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0328', Output: 'n1886_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n1886_swz.reshard.layer_28_output.8.0'
    %w461 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n1892')): // {f32[1024], (B), [1024], } name='n1892.reshard.layer_28_output.10.0'
    %w462 = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 19)): // {i32[], (), [], } name='offload_layer_19.reshard592'
    %w463 = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0333', Output: 'w_llm_model_layers_29_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_29_linear_attn_conv1d_weight.reshard.layer_29_attention.4.0'
    %w464 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0334', Output: 'w_llm_model_layers_29_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_29_linear_attn_A_log.reshard.layer_29_attention.5.0'
    %w465 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0335', Output: 'w_llm_model_layers_29_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_29_linear_attn_dt_bias.reshard.layer_29_attention.6.0'
    %w466 = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0336', Output: 'w_llm_model_layers_29_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_29_linear_attn_norm_weight.reshard.layer_29_attention.7.0'
    %w467 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0337', Output: 'n1925')): // {U8[2048,2048], (B,B), [2048,2048], } name='n1925.reshard.layer_29_attention.8.0'
    %w468 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0337', Output: 'n1926_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n1926_swz.reshard.layer_29_attention.9.0'
    %w469 = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0338', Output: 'n1940')): // {U8[12352,1024], (B,B), [12352,1024], } name='n1940.reshard.layer_29_attention.11.0'
    %w470 = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0338', Output: 'n1941_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n1941_swz.reshard.layer_29_attention.12.0'
    %w471 = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0329', Output: 'w_llm_model_layers_29_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_29_mlp_gate_weight.reshard.layer_29_output.2.0'
    %w472 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0330', Output: 'w_llm_model_layers_29_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_29_mlp_shared_expert_down_proj_weight_packed.reshard.layer_29_output.3.0'
    %w473 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0331', Output: 'n1920_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n1920_swz.reshard.layer_29_output.4.0'
    %w474 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n1923')): // {f32[1,1], (B,B), [1,1], } name='n1923.reshard.layer_29_output.5.0'
    %w475 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0332', Output: 'w_llm_model_layers_29_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_29_mlp_shared_expert_gate_weight.reshard.layer_29_output.6.0'
    %w476 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0339', Output: 'n1951')): // {U8[1024,1024], (B,B), [1024,1024], } name='n1951.reshard.layer_29_output.7.0'
    %w477 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0340', Output: 'n1952_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n1952_swz.reshard.layer_29_output.8.0'
    %w478 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n1958')): // {f32[1024], (B), [1024], } name='n1958.reshard.layer_29_output.10.0'
    %w479 = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 20)): // {i32[], (), [], } name='offload_layer_20.reshard611'
    %w480 = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0345', Output: 'w_llm_model_layers_30_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_30_linear_attn_conv1d_weight.reshard.layer_30_attention.4.0'
    %w481 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0346', Output: 'w_llm_model_layers_30_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_30_linear_attn_A_log.reshard.layer_30_attention.5.0'
    %w482 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0347', Output: 'w_llm_model_layers_30_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_30_linear_attn_dt_bias.reshard.layer_30_attention.6.0'
    %w483 = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0348', Output: 'w_llm_model_layers_30_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_30_linear_attn_norm_weight.reshard.layer_30_attention.7.0'
    %w484 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0349', Output: 'n1991')): // {U8[2048,2048], (B,B), [2048,2048], } name='n1991.reshard.layer_30_attention.8.0'
    %w485 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0349', Output: 'n1992_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n1992_swz.reshard.layer_30_attention.9.0'
    %w486 = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0350', Output: 'n2006')): // {U8[12352,1024], (B,B), [12352,1024], } name='n2006.reshard.layer_30_attention.11.0'
    %w487 = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0350', Output: 'n2007_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n2007_swz.reshard.layer_30_attention.12.0'
    %w488 = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0341', Output: 'w_llm_model_layers_30_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_30_mlp_gate_weight.reshard.layer_30_output.2.0'
    %w489 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0342', Output: 'w_llm_model_layers_30_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_30_mlp_shared_expert_down_proj_weight_packed.reshard.layer_30_output.3.0'
    %w490 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0343', Output: 'n1986_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n1986_swz.reshard.layer_30_output.4.0'
    %w491 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n1989')): // {f32[1,1], (B,B), [1,1], } name='n1989.reshard.layer_30_output.5.0'
    %w492 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0344', Output: 'w_llm_model_layers_30_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_30_mlp_shared_expert_gate_weight.reshard.layer_30_output.6.0'
    %w493 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0351', Output: 'n2017')): // {U8[1024,1024], (B,B), [1024,1024], } name='n2017.reshard.layer_30_output.7.0'
    %w494 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0352', Output: 'n2018_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n2018_swz.reshard.layer_30_output.8.0'
    %w495 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n2024')): // {f32[1024], (B), [1024], } name='n2024.reshard.layer_30_output.10.0'
    %w496 = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 21)): // {i32[], (), [], } name='offload_layer_21.reshard630'
    %w497 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0357', Output: 'w_llm_model_layers_31_self_attn_o_proj_weight_packed')): // {U8[2048,2048], (B,B), [2048,2048], } name='w_llm_model_layers_31_self_attn_o_proj_weight_packed.reshard.layer_31_attention.8.0'
    %w498 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0358', Output: 'n2056_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n2056_swz.reshard.layer_31_attention.9.0'
    %w499 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n2059')): // {f32[1,1], (B,B), [1,1], } name='n2059.reshard.layer_31_attention.10.0'
    %w500 = Distributed.ShardedView(NewType: U8[9216,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[9216,1024], Recipe: 'constant_recipe_0359', Output: 'n2077')): // {U8[9216,1024], (B,B), [9216,1024], } name='n2077.reshard.layer_31_attention.11.0'
    %w501 = Distributed.ShardedView(NewType: U8[9216,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[9216,128], Recipe: 'constant_recipe_0360', Output: 'n2083_swz')): // {U8[9216,128], (B,B), [9216,128], } name='n2083_swz.reshard.layer_31_attention.12.0'
    %w502 = Distributed.ShardedView(NewType: f32[9216], (B), [x:1], Partial: , ConstAssetRef(f32[9216], Recipe: 'constant_recipe_0004', Output: 'n2094')): // {f32[9216], (B), [9216], } name='n2094.reshard.layer_31_attention.14.0'
    %w503 = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0353', Output: 'w_llm_model_layers_31_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_31_mlp_gate_weight.reshard.layer_31_output.2.0'
    %w504 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0354', Output: 'w_llm_model_layers_31_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_31_mlp_shared_expert_down_proj_weight_packed.reshard.layer_31_output.3.0'
    %w505 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0355', Output: 'n2052_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n2052_swz.reshard.layer_31_output.4.0'
    %w506 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n2055')): // {f32[1,1], (B,B), [1,1], } name='n2055.reshard.layer_31_output.5.0'
    %w507 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0356', Output: 'w_llm_model_layers_31_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_31_mlp_shared_expert_gate_weight.reshard.layer_31_output.6.0'
    %w508 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0361', Output: 'n2103')): // {U8[1024,1024], (B,B), [1024,1024], } name='n2103.reshard.layer_31_output.7.0'
    %w509 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0362', Output: 'n2104_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n2104_swz.reshard.layer_31_output.8.0'
    %w510 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n2110')): // {f32[1024], (B), [1024], } name='n2110.reshard.layer_31_output.10.0'
    %w511 = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 22)): // {i32[], (), [], } name='offload_layer_22.reshard649'
    %w512 = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0367', Output: 'w_llm_model_layers_32_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_32_linear_attn_conv1d_weight.reshard.layer_32_attention.4.0'
    %w513 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0368', Output: 'w_llm_model_layers_32_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_32_linear_attn_A_log.reshard.layer_32_attention.5.0'
    %w514 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0369', Output: 'w_llm_model_layers_32_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_32_linear_attn_dt_bias.reshard.layer_32_attention.6.0'
    %w515 = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0370', Output: 'w_llm_model_layers_32_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_32_linear_attn_norm_weight.reshard.layer_32_attention.7.0'
    %w516 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0371', Output: 'n2146')): // {U8[2048,2048], (B,B), [2048,2048], } name='n2146.reshard.layer_32_attention.8.0'
    %w517 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0371', Output: 'n2147_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n2147_swz.reshard.layer_32_attention.9.0'
    %w518 = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0372', Output: 'n2161')): // {U8[12352,1024], (B,B), [12352,1024], } name='n2161.reshard.layer_32_attention.11.0'
    %w519 = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0372', Output: 'n2162_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n2162_swz.reshard.layer_32_attention.12.0'
    %w520 = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0363', Output: 'w_llm_model_layers_32_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_32_mlp_gate_weight.reshard.layer_32_output.2.0'
    %w521 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0364', Output: 'w_llm_model_layers_32_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_32_mlp_shared_expert_down_proj_weight_packed.reshard.layer_32_output.3.0'
    %w522 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0365', Output: 'n2141_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n2141_swz.reshard.layer_32_output.4.0'
    %w523 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n2144')): // {f32[1,1], (B,B), [1,1], } name='n2144.reshard.layer_32_output.5.0'
    %w524 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0366', Output: 'w_llm_model_layers_32_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_32_mlp_shared_expert_gate_weight.reshard.layer_32_output.6.0'
    %w525 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0373', Output: 'n2172')): // {U8[1024,1024], (B,B), [1024,1024], } name='n2172.reshard.layer_32_output.7.0'
    %w526 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0374', Output: 'n2173_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n2173_swz.reshard.layer_32_output.8.0'
    %w527 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n2179')): // {f32[1024], (B), [1024], } name='n2179.reshard.layer_32_output.10.0'
    %w528 = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 23)): // {i32[], (), [], } name='offload_layer_23.reshard668'
    %w529 = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0379', Output: 'w_llm_model_layers_33_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_33_linear_attn_conv1d_weight.reshard.layer_33_attention.4.0'
    %w530 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0380', Output: 'w_llm_model_layers_33_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_33_linear_attn_A_log.reshard.layer_33_attention.5.0'
    %w531 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0381', Output: 'w_llm_model_layers_33_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_33_linear_attn_dt_bias.reshard.layer_33_attention.6.0'
    %w532 = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0382', Output: 'w_llm_model_layers_33_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_33_linear_attn_norm_weight.reshard.layer_33_attention.7.0'
    %w533 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0383', Output: 'n2212')): // {U8[2048,2048], (B,B), [2048,2048], } name='n2212.reshard.layer_33_attention.8.0'
    %w534 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0383', Output: 'n2213_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n2213_swz.reshard.layer_33_attention.9.0'
    %w535 = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0384', Output: 'n2227')): // {U8[12352,1024], (B,B), [12352,1024], } name='n2227.reshard.layer_33_attention.11.0'
    %w536 = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0384', Output: 'n2228_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n2228_swz.reshard.layer_33_attention.12.0'
    %w537 = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0375', Output: 'w_llm_model_layers_33_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_33_mlp_gate_weight.reshard.layer_33_output.2.0'
    %w538 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0376', Output: 'w_llm_model_layers_33_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_33_mlp_shared_expert_down_proj_weight_packed.reshard.layer_33_output.3.0'
    %w539 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0377', Output: 'n2207_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n2207_swz.reshard.layer_33_output.4.0'
    %w540 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n2210')): // {f32[1,1], (B,B), [1,1], } name='n2210.reshard.layer_33_output.5.0'
    %w541 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0378', Output: 'w_llm_model_layers_33_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_33_mlp_shared_expert_gate_weight.reshard.layer_33_output.6.0'
    %w542 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0385', Output: 'n2238')): // {U8[1024,1024], (B,B), [1024,1024], } name='n2238.reshard.layer_33_output.7.0'
    %w543 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0386', Output: 'n2239_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n2239_swz.reshard.layer_33_output.8.0'
    %w544 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n2245')): // {f32[1024], (B), [1024], } name='n2245.reshard.layer_33_output.10.0'
    %w545 = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 24)): // {i32[], (), [], } name='offload_layer_24.reshard687'
    %w546 = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0391', Output: 'w_llm_model_layers_34_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_34_linear_attn_conv1d_weight.reshard.layer_34_attention.4.0'
    %w547 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0392', Output: 'w_llm_model_layers_34_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_34_linear_attn_A_log.reshard.layer_34_attention.5.0'
    %w548 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0393', Output: 'w_llm_model_layers_34_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_34_linear_attn_dt_bias.reshard.layer_34_attention.6.0'
    %w549 = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0394', Output: 'w_llm_model_layers_34_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_34_linear_attn_norm_weight.reshard.layer_34_attention.7.0'
    %w550 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0395', Output: 'n2278')): // {U8[2048,2048], (B,B), [2048,2048], } name='n2278.reshard.layer_34_attention.8.0'
    %w551 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0395', Output: 'n2279_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n2279_swz.reshard.layer_34_attention.9.0'
    %w552 = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0396', Output: 'n2293')): // {U8[12352,1024], (B,B), [12352,1024], } name='n2293.reshard.layer_34_attention.11.0'
    %w553 = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0396', Output: 'n2294_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n2294_swz.reshard.layer_34_attention.12.0'
    %w554 = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0387', Output: 'w_llm_model_layers_34_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_34_mlp_gate_weight.reshard.layer_34_output.2.0'
    %w555 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0388', Output: 'w_llm_model_layers_34_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_34_mlp_shared_expert_down_proj_weight_packed.reshard.layer_34_output.3.0'
    %w556 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0389', Output: 'n2273_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n2273_swz.reshard.layer_34_output.4.0'
    %w557 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n2276')): // {f32[1,1], (B,B), [1,1], } name='n2276.reshard.layer_34_output.5.0'
    %w558 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0390', Output: 'w_llm_model_layers_34_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_34_mlp_shared_expert_gate_weight.reshard.layer_34_output.6.0'
    %w559 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0397', Output: 'n2304')): // {U8[1024,1024], (B,B), [1024,1024], } name='n2304.reshard.layer_34_output.7.0'
    %w560 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0398', Output: 'n2305_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n2305_swz.reshard.layer_34_output.8.0'
    %w561 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n2311')): // {f32[1024], (B), [1024], } name='n2311.reshard.layer_34_output.10.0'
    %w562 = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 25)): // {i32[], (), [], } name='offload_layer_25.reshard706'
    %w563 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0403', Output: 'w_llm_model_layers_35_self_attn_o_proj_weight_packed')): // {U8[2048,2048], (B,B), [2048,2048], } name='w_llm_model_layers_35_self_attn_o_proj_weight_packed.reshard.layer_35_attention.8.0'
    %w564 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0404', Output: 'n2343_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n2343_swz.reshard.layer_35_attention.9.0'
    %w565 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n2346')): // {f32[1,1], (B,B), [1,1], } name='n2346.reshard.layer_35_attention.10.0'
    %w566 = Distributed.ShardedView(NewType: U8[9216,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[9216,1024], Recipe: 'constant_recipe_0405', Output: 'n2364')): // {U8[9216,1024], (B,B), [9216,1024], } name='n2364.reshard.layer_35_attention.11.0'
    %w567 = Distributed.ShardedView(NewType: U8[9216,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[9216,128], Recipe: 'constant_recipe_0406', Output: 'n2370_swz')): // {U8[9216,128], (B,B), [9216,128], } name='n2370_swz.reshard.layer_35_attention.12.0'
    %w568 = Distributed.ShardedView(NewType: f32[9216], (B), [x:1], Partial: , ConstAssetRef(f32[9216], Recipe: 'constant_recipe_0004', Output: 'n2381')): // {f32[9216], (B), [9216], } name='n2381.reshard.layer_35_attention.14.0'
    %w569 = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0399', Output: 'w_llm_model_layers_35_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_35_mlp_gate_weight.reshard.layer_35_output.2.0'
    %w570 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0400', Output: 'w_llm_model_layers_35_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_35_mlp_shared_expert_down_proj_weight_packed.reshard.layer_35_output.3.0'
    %w571 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0401', Output: 'n2339_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n2339_swz.reshard.layer_35_output.4.0'
    %w572 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n2342')): // {f32[1,1], (B,B), [1,1], } name='n2342.reshard.layer_35_output.5.0'
    %w573 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0402', Output: 'w_llm_model_layers_35_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_35_mlp_shared_expert_gate_weight.reshard.layer_35_output.6.0'
    %w574 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0407', Output: 'n2390')): // {U8[1024,1024], (B,B), [1024,1024], } name='n2390.reshard.layer_35_output.7.0'
    %w575 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0408', Output: 'n2391_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n2391_swz.reshard.layer_35_output.8.0'
    %w576 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n2397')): // {f32[1024], (B), [1024], } name='n2397.reshard.layer_35_output.10.0'
    %w577 = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 26)): // {i32[], (), [], } name='offload_layer_26.reshard725'
    %w578 = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0413', Output: 'w_llm_model_layers_36_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_36_linear_attn_conv1d_weight.reshard.layer_36_attention.4.0'
    %w579 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0414', Output: 'w_llm_model_layers_36_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_36_linear_attn_A_log.reshard.layer_36_attention.5.0'
    %w580 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0415', Output: 'w_llm_model_layers_36_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_36_linear_attn_dt_bias.reshard.layer_36_attention.6.0'
    %w581 = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0416', Output: 'w_llm_model_layers_36_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_36_linear_attn_norm_weight.reshard.layer_36_attention.7.0'
    %w582 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0417', Output: 'n2433')): // {U8[2048,2048], (B,B), [2048,2048], } name='n2433.reshard.layer_36_attention.8.0'
    %w583 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0417', Output: 'n2434_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n2434_swz.reshard.layer_36_attention.9.0'
    %w584 = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0418', Output: 'n2448')): // {U8[12352,1024], (B,B), [12352,1024], } name='n2448.reshard.layer_36_attention.11.0'
    %w585 = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0418', Output: 'n2449_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n2449_swz.reshard.layer_36_attention.12.0'
    %w586 = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0409', Output: 'w_llm_model_layers_36_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_36_mlp_gate_weight.reshard.layer_36_output.2.0'
    %w587 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0410', Output: 'w_llm_model_layers_36_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_36_mlp_shared_expert_down_proj_weight_packed.reshard.layer_36_output.3.0'
    %w588 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0411', Output: 'n2428_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n2428_swz.reshard.layer_36_output.4.0'
    %w589 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n2431')): // {f32[1,1], (B,B), [1,1], } name='n2431.reshard.layer_36_output.5.0'
    %w590 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0412', Output: 'w_llm_model_layers_36_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_36_mlp_shared_expert_gate_weight.reshard.layer_36_output.6.0'
    %w591 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0419', Output: 'n2459')): // {U8[1024,1024], (B,B), [1024,1024], } name='n2459.reshard.layer_36_output.7.0'
    %w592 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0420', Output: 'n2460_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n2460_swz.reshard.layer_36_output.8.0'
    %w593 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n2466')): // {f32[1024], (B), [1024], } name='n2466.reshard.layer_36_output.10.0'
    %w594 = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 27)): // {i32[], (), [], } name='offload_layer_27.reshard744'
    %w595 = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0425', Output: 'w_llm_model_layers_37_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_37_linear_attn_conv1d_weight.reshard.layer_37_attention.4.0'
    %w596 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0426', Output: 'w_llm_model_layers_37_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_37_linear_attn_A_log.reshard.layer_37_attention.5.0'
    %w597 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0427', Output: 'w_llm_model_layers_37_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_37_linear_attn_dt_bias.reshard.layer_37_attention.6.0'
    %w598 = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0428', Output: 'w_llm_model_layers_37_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_37_linear_attn_norm_weight.reshard.layer_37_attention.7.0'
    %w599 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0429', Output: 'n2499')): // {U8[2048,2048], (B,B), [2048,2048], } name='n2499.reshard.layer_37_attention.8.0'
    %w600 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0429', Output: 'n2500_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n2500_swz.reshard.layer_37_attention.9.0'
    %w601 = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0430', Output: 'n2514')): // {U8[12352,1024], (B,B), [12352,1024], } name='n2514.reshard.layer_37_attention.11.0'
    %w602 = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0430', Output: 'n2515_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n2515_swz.reshard.layer_37_attention.12.0'
    %w603 = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0421', Output: 'w_llm_model_layers_37_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_37_mlp_gate_weight.reshard.layer_37_output.2.0'
    %w604 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0422', Output: 'w_llm_model_layers_37_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_37_mlp_shared_expert_down_proj_weight_packed.reshard.layer_37_output.3.0'
    %w605 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0423', Output: 'n2494_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n2494_swz.reshard.layer_37_output.4.0'
    %w606 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n2497')): // {f32[1,1], (B,B), [1,1], } name='n2497.reshard.layer_37_output.5.0'
    %w607 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0424', Output: 'w_llm_model_layers_37_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_37_mlp_shared_expert_gate_weight.reshard.layer_37_output.6.0'
    %w608 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0431', Output: 'n2525')): // {U8[1024,1024], (B,B), [1024,1024], } name='n2525.reshard.layer_37_output.7.0'
    %w609 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0432', Output: 'n2526_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n2526_swz.reshard.layer_37_output.8.0'
    %w610 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n2532')): // {f32[1024], (B), [1024], } name='n2532.reshard.layer_37_output.10.0'
    %w611 = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 28)): // {i32[], (), [], } name='offload_layer_28.reshard763'
    %w612 = Distributed.ShardedView(NewType: bf16[8192,1,4], (B,B,B), [x:1], Partial: , ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0437', Output: 'w_llm_model_layers_38_linear_attn_conv1d_weight')): // {bf16[8192,1,4], (B,B,B), [8192,1,4], } name='w_llm_model_layers_38_linear_attn_conv1d_weight.reshard.layer_38_attention.4.0'
    %w613 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0438', Output: 'w_llm_model_layers_38_linear_attn_A_log')): // {bf16[32], (B), [32], } name='w_llm_model_layers_38_linear_attn_A_log.reshard.layer_38_attention.5.0'
    %w614 = Distributed.ShardedView(NewType: bf16[32], (B), [x:1], Partial: , ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0439', Output: 'w_llm_model_layers_38_linear_attn_dt_bias')): // {bf16[32], (B), [32], } name='w_llm_model_layers_38_linear_attn_dt_bias.reshard.layer_38_attention.6.0'
    %w615 = Distributed.ShardedView(NewType: bf16[128], (B), [x:1], Partial: , ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0440', Output: 'w_llm_model_layers_38_linear_attn_norm_weight')): // {bf16[128], (B), [128], } name='w_llm_model_layers_38_linear_attn_norm_weight.reshard.layer_38_attention.7.0'
    %w616 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0441', Output: 'n2565')): // {U8[2048,2048], (B,B), [2048,2048], } name='n2565.reshard.layer_38_attention.8.0'
    %w617 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0441', Output: 'n2566_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n2566_swz.reshard.layer_38_attention.9.0'
    %w618 = Distributed.ShardedView(NewType: U8[12352,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[12352,1024], Recipe: 'constant_recipe_0442', Output: 'n2580')): // {U8[12352,1024], (B,B), [12352,1024], } name='n2580.reshard.layer_38_attention.11.0'
    %w619 = Distributed.ShardedView(NewType: U8[12416,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[12416,128], Recipe: 'constant_recipe_0442', Output: 'n2581_swz')): // {U8[12416,128], (B,B), [12416,128], } name='n2581_swz.reshard.layer_38_attention.12.0'
    %w620 = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0433', Output: 'w_llm_model_layers_38_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_38_mlp_gate_weight.reshard.layer_38_output.2.0'
    %w621 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0434', Output: 'w_llm_model_layers_38_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_38_mlp_shared_expert_down_proj_weight_packed.reshard.layer_38_output.3.0'
    %w622 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0435', Output: 'n2560_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n2560_swz.reshard.layer_38_output.4.0'
    %w623 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n2563')): // {f32[1,1], (B,B), [1,1], } name='n2563.reshard.layer_38_output.5.0'
    %w624 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0436', Output: 'w_llm_model_layers_38_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_38_mlp_shared_expert_gate_weight.reshard.layer_38_output.6.0'
    %w625 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0443', Output: 'n2591')): // {U8[1024,1024], (B,B), [1024,1024], } name='n2591.reshard.layer_38_output.7.0'
    %w626 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0444', Output: 'n2592_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n2592_swz.reshard.layer_38_output.8.0'
    %w627 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n2598')): // {f32[1024], (B), [1024], } name='n2598.reshard.layer_38_output.10.0'
    %w628 = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 29)): // {i32[], (), [], } name='offload_layer_29.reshard782'
    %w629 = Distributed.ShardedView(NewType: U8[2048,2048], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,2048], Recipe: 'constant_recipe_0449', Output: 'w_llm_model_layers_39_self_attn_o_proj_weight_packed')): // {U8[2048,2048], (B,B), [2048,2048], } name='w_llm_model_layers_39_self_attn_o_proj_weight_packed.reshard.layer_39_attention.8.0'
    %w630 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0450', Output: 'n2630_swz')): // {U8[2048,256], (B,B), [2048,256], } name='n2630_swz.reshard.layer_39_attention.9.0'
    %w631 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n2633')): // {f32[1,1], (B,B), [1,1], } name='n2633.reshard.layer_39_attention.10.0'
    %w632 = Distributed.ShardedView(NewType: U8[9216,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[9216,1024], Recipe: 'constant_recipe_0451', Output: 'n2651')): // {U8[9216,1024], (B,B), [9216,1024], } name='n2651.reshard.layer_39_attention.11.0'
    %w633 = Distributed.ShardedView(NewType: U8[9216,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[9216,128], Recipe: 'constant_recipe_0452', Output: 'n2657_swz')): // {U8[9216,128], (B,B), [9216,128], } name='n2657_swz.reshard.layer_39_attention.12.0'
    %w634 = Distributed.ShardedView(NewType: f32[9216], (B), [x:1], Partial: , ConstAssetRef(f32[9216], Recipe: 'constant_recipe_0004', Output: 'n2668')): // {f32[9216], (B), [9216], } name='n2668.reshard.layer_39_attention.14.0'
    %w635 = Distributed.ShardedView(NewType: bf16[256,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0445', Output: 'w_llm_model_layers_39_mlp_gate_weight')): // {bf16[256,2048], (B,B), [256,2048], } name='w_llm_model_layers_39_mlp_gate_weight.reshard.layer_39_output.2.0'
    %w636 = Distributed.ShardedView(NewType: U8[2048,256], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,256], Recipe: 'constant_recipe_0446', Output: 'w_llm_model_layers_39_mlp_shared_expert_down_proj_weight_packed')): // {U8[2048,256], (B,B), [2048,256], } name='w_llm_model_layers_39_mlp_shared_expert_down_proj_weight_packed.reshard.layer_39_output.3.0'
    %w637 = Distributed.ShardedView(NewType: U8[2048,32], (B,B), [x:1], Partial: , ConstAssetRef(U8[2048,32], Recipe: 'constant_recipe_0447', Output: 'n2626_swz')): // {U8[2048,32], (B,B), [2048,32], } name='n2626_swz.reshard.layer_39_output.4.0'
    %w638 = Distributed.ShardedView(NewType: f32[1,1], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,1], Recipe: 'constant_recipe_0004', Output: 'n2629')): // {f32[1,1], (B,B), [1,1], } name='n2629.reshard.layer_39_output.5.0'
    %w639 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [x:1], Partial: , ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0448', Output: 'w_llm_model_layers_39_mlp_shared_expert_gate_weight')): // {bf16[1,2048], (B,B), [1,2048], } name='w_llm_model_layers_39_mlp_shared_expert_gate_weight.reshard.layer_39_output.6.0'
    %w640 = Distributed.ShardedView(NewType: U8[1024,1024], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,1024], Recipe: 'constant_recipe_0453', Output: 'n2677')): // {U8[1024,1024], (B,B), [1024,1024], } name='n2677.reshard.layer_39_output.7.0'
    %w641 = Distributed.ShardedView(NewType: U8[1024,128], (B,B), [x:1], Partial: , ConstAssetRef(U8[1024,128], Recipe: 'constant_recipe_0454', Output: 'n2678_swz')): // {U8[1024,128], (B,B), [1024,128], } name='n2678_swz.reshard.layer_39_output.8.0'
    %w642 = Distributed.ShardedView(NewType: f32[1024], (B), [x:1], Partial: , ConstAssetRef(f32[1024], Recipe: 'constant_recipe_0004', Output: 'n2684')): // {f32[1024], (B), [1024], } name='n2684.reshard.layer_39_output.10.0'
    %w643 = Distributed.ShardedView(NewType: i32[], (), [x:1], Partial: , const(i32[] : 30)): // {i32[], (), [], } name='offload_layer_30.reshard801'
    %w644 = Distributed.ShardedView(NewType: f32[2048], (B), [x:1], Partial: , ConstAssetRef(f32[2048], Recipe: 'constant_recipe_0000', Output: 'n2718')): // {f32[2048], (B), [2048], } name='n2718.reshard.n2719.1.0'
  }
  // compute
  %0   = Distributed.ShardedView(NewType: bf16[tokens,2048], (B,B), [x:1], Partial: , %token_embedding_row): // {bf16[tokens,2048], (B,B), [tokens,2048], } name='token_embedding_row.reshard1'
  %1   = NN.RotaryEmbedding(AttentionScaling: 1.0, Compact: True, HeadDim: 64, Packed: True, Theta: 10000000.0, %0, %paged_state): // {f32[tokens,2,32], (B,B,B), [tokens,2,32], } !read<paged_attention_kv_cache> name='position_embeddings'
  %2   = Call(Callee: 'linear_attention', %0, %gdn_state, const(i32[] : 0), %w0, %w1, %w2, %w3, %w4, %w5, %w6, %w7, %w8, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_0_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_0_attention'
  %3   = Distributed.ShardedView(NewType: U8[13821415424], (B), [x:1], Partial: , %resident_base): // {U8[13821415424], (B), [13821415424], } name='resident_base.reshard62'
  %4   = Distributed.ShardedView(NewType: U8[253620224], (B), [x:1], Partial: , %cold_mapped_base): // {U8[253620224], (B), [253620224], } name='cold_mapped_base.reshard63'
  %5   = Distributed.ShardedView(NewType: i64[31,18], (B,B), [x:1], Partial: , %layer_desc): // {i64[31,18], (B,B), [31,18], } name='layer_desc.reshard64'
  %6   = Distributed.ShardedView(NewType: i64[31,256,2], (B,B,B), [x:1], Partial: , %expert_offsets): // {i64[31,256,2], (B,B,B), [31,256,2], } name='expert_offsets.reshard65'
  %7   = Call(Callee: 'moe', %2, %w9, %w10, %w11, %w12, %w13, %w14, %w15, %w16, %w17, %w18, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_0_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_0_output'
  %8   = Call(Callee: 'linear_attention', %7, %gdn_state, const(i32[] : 1), %w19, %w20, %w21, %w22, %w23, %w24, %w6, %w25, %w26, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_1_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_1_attention'
  %9   = Call(Callee: 'moe', %8, %w27, %w28, %w29, %w30, %w31, %w32, %w33, %w16, %w34, %w35, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_1_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_1_output'
  %10  = Call(Callee: 'linear_attention', %9, %gdn_state, const(i32[] : 2), %w36, %w37, %w38, %w39, %w40, %w41, %w6, %w42, %w43, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_2_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_2_attention'
  %11  = Call(Callee: 'moe', %10, %w44, %w45, %w46, %w47, %w48, %w49, %w50, %w16, %w51, %w52, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_2_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_2_output'
  %12  = Call(Callee: 'full_attention', %11, %paged_state, const(i32[] : 0), const(bool[] : False), %1, %w53, %w54, %w55, %w56, %w57, %w16, %w58, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_3_attention.n257.constant'), ConstAssetRef({f32[256], (B), [256], }, Recipe: 'constant_recipe_0049', Output: 'layer_3_attention.n269.constant'), ConstAssetRef({f32[256], (B), [256], }, Recipe: 'constant_recipe_0049', Output: 'layer_3_attention.n274.constant')): // ({bf16[tokens,2048], (B,B), [tokens,2048], }, &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]}) !read_write<paged_attention_kv_cache> name='layer_3_attention'
  %13  = GetItem(%12, 0): // {bf16[tokens,2048], (B,B), [tokens,2048], } name='n346'
  %14  = GetItem(%12, 1): // &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]} name='n347'
  %15  = Call(Callee: 'moe', %13, %w59, %w60, %w61, %w62, %w63, %w64, %w65, %w16, %w66, %w67, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_3_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_3_output'
  %16  = Call(Callee: 'linear_attention', %15, %gdn_state, const(i32[] : 3), %w68, %w69, %w70, %w71, %w72, %w73, %w6, %w74, %w75, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_4_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_4_attention'
  %17  = Call(Callee: 'moe', %16, %w76, %w77, %w78, %w79, %w80, %w81, %w82, %w16, %w83, %w84, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_4_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_4_output'
  %18  = Call(Callee: 'linear_attention', %17, %gdn_state, const(i32[] : 4), %w85, %w86, %w87, %w88, %w89, %w90, %w6, %w91, %w92, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_5_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_5_attention'
  %19  = Call(Callee: 'moe', %18, %w93, %w94, %w95, %w96, %w97, %w98, %w99, %w16, %w100, %w101, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_5_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_5_output'
  %20  = Call(Callee: 'linear_attention', %19, %gdn_state, const(i32[] : 5), %w102, %w103, %w104, %w105, %w106, %w107, %w6, %w108, %w109, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_6_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_6_attention'
  %21  = Call(Callee: 'moe', %20, %w110, %w111, %w112, %w113, %w114, %w115, %w116, %w16, %w117, %w118, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_6_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_6_output'
  %22  = Call(Callee: 'full_attention', %21, %14, const(i32[] : 1), const(bool[] : False), %1, %w119, %w120, %w121, %w122, %w123, %w16, %w124, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_7_attention.n257.constant'), ConstAssetRef({f32[256], (B), [256], }, Recipe: 'constant_recipe_0049', Output: 'layer_7_attention.n269.constant'), ConstAssetRef({f32[256], (B), [256], }, Recipe: 'constant_recipe_0049', Output: 'layer_7_attention.n274.constant')): // ({bf16[tokens,2048], (B,B), [tokens,2048], }, &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]}) !read_write<paged_attention_kv_cache> name='layer_7_attention'
  %23  = GetItem(%22, 0): // {bf16[tokens,2048], (B,B), [tokens,2048], } name='n633'
  %24  = GetItem(%22, 1): // &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]} name='n634'
  %25  = Call(Callee: 'shared_moe', %23, %w125, %w126, %w127, %w128, %w129, %w130, %w16, %w131, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_7_output.n30.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } name='layer_7_output'
  %26  = Call(Callee: 'linear_attention', %25, %gdn_state, const(i32[] : 6), %w132, %w133, %w134, %w135, %w136, %w137, %w6, %w138, %w139, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_8_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_8_attention'
  %27  = Call(Callee: 'moe', %26, %w140, %w141, %w142, %w143, %w144, %w145, %w146, %w16, %w147, %w148, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_8_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_8_output'
  %28  = Call(Callee: 'linear_attention', %27, %gdn_state, const(i32[] : 7), %w149, %w150, %w151, %w152, %w153, %w154, %w6, %w155, %w156, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_9_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_9_attention'
  %29  = Call(Callee: 'shared_moe', %28, %w157, %w158, %w159, %w160, %w161, %w162, %w16, %w163, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_9_output.n30.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } name='layer_9_output'
  %30  = Call(Callee: 'linear_attention', %29, %gdn_state, const(i32[] : 8), %w164, %w165, %w166, %w167, %w168, %w169, %w6, %w170, %w171, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_10_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_10_attention'
  %31  = Call(Callee: 'shared_moe', %30, %w172, %w173, %w174, %w175, %w176, %w177, %w16, %w178, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_10_output.n30.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } name='layer_10_output'
  %32  = Call(Callee: 'full_attention', %31, %24, const(i32[] : 2), const(bool[] : False), %1, %w179, %w180, %w181, %w182, %w183, %w16, %w184, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_11_attention.n257.constant'), ConstAssetRef({f32[256], (B), [256], }, Recipe: 'constant_recipe_0049', Output: 'layer_11_attention.n269.constant'), ConstAssetRef({f32[256], (B), [256], }, Recipe: 'constant_recipe_0049', Output: 'layer_11_attention.n274.constant')): // ({bf16[tokens,2048], (B,B), [tokens,2048], }, &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]}) !read_write<paged_attention_kv_cache> name='layer_11_attention'
  %33  = GetItem(%32, 0): // {bf16[tokens,2048], (B,B), [tokens,2048], } name='n839'
  %34  = GetItem(%32, 1): // &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]} name='n840'
  %35  = Call(Callee: 'moe', %33, %w185, %w186, %w187, %w188, %w189, %w190, %w191, %w16, %w192, %w193, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_11_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_11_output'
  %36  = Call(Callee: 'linear_attention', %35, %gdn_state, const(i32[] : 9), %w194, %w195, %w196, %w197, %w198, %w199, %w6, %w200, %w201, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_12_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_12_attention'
  %37  = Call(Callee: 'moe', %36, %w202, %w203, %w204, %w205, %w206, %w207, %w208, %w16, %w209, %w210, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_12_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_12_output'
  %38  = Call(Callee: 'linear_attention', %37, %gdn_state, const(i32[] : 10), %w211, %w212, %w213, %w214, %w215, %w216, %w6, %w217, %w218, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_13_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_13_attention'
  %39  = Call(Callee: 'moe', %38, %w219, %w220, %w221, %w222, %w223, %w224, %w225, %w16, %w226, %w227, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_13_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_13_output'
  %40  = Call(Callee: 'linear_attention', %39, %gdn_state, const(i32[] : 11), %w228, %w229, %w230, %w231, %w232, %w233, %w6, %w234, %w235, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_14_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_14_attention'
  %41  = Call(Callee: 'shared_moe', %40, %w236, %w237, %w238, %w239, %w240, %w241, %w16, %w242, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_14_output.n30.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } name='layer_14_output'
  %42  = Call(Callee: 'full_attention', %41, %34, const(i32[] : 3), const(bool[] : False), %1, %w243, %w244, %w245, %w246, %w247, %w16, %w248, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_15_attention.n257.constant'), ConstAssetRef({f32[256], (B), [256], }, Recipe: 'constant_recipe_0049', Output: 'layer_15_attention.n269.constant'), ConstAssetRef({f32[256], (B), [256], }, Recipe: 'constant_recipe_0049', Output: 'layer_15_attention.n274.constant')): // ({bf16[tokens,2048], (B,B), [tokens,2048], }, &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]}) !read_write<paged_attention_kv_cache> name='layer_15_attention'
  %43  = GetItem(%42, 0): // {bf16[tokens,2048], (B,B), [tokens,2048], } name='n1099'
  %44  = GetItem(%42, 1): // &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]} name='n1100'
  %45  = Call(Callee: 'shared_moe', %43, %w249, %w250, %w251, %w252, %w253, %w254, %w16, %w255, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_15_output.n30.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } name='layer_15_output'
  %46  = Call(Callee: 'linear_attention', %45, %gdn_state, const(i32[] : 12), %w256, %w257, %w258, %w259, %w260, %w261, %w6, %w262, %w263, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_16_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_16_attention'
  %47  = Call(Callee: 'shared_moe', %46, %w264, %w265, %w266, %w267, %w268, %w269, %w16, %w270, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_16_output.n30.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } name='layer_16_output'
  %48  = Call(Callee: 'linear_attention', %47, %gdn_state, const(i32[] : 13), %w271, %w272, %w273, %w274, %w275, %w276, %w6, %w277, %w278, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_17_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_17_attention'
  %49  = Call(Callee: 'shared_moe', %48, %w279, %w280, %w281, %w282, %w283, %w284, %w16, %w285, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_17_output.n30.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } name='layer_17_output'
  %50  = Call(Callee: 'linear_attention', %49, %gdn_state, const(i32[] : 14), %w286, %w287, %w288, %w289, %w290, %w291, %w6, %w292, %w293, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_18_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_18_attention'
  %51  = Call(Callee: 'shared_moe', %50, %w294, %w295, %w296, %w297, %w298, %w299, %w16, %w300, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_18_output.n30.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } name='layer_18_output'
  %52  = Call(Callee: 'full_attention', %51, %44, const(i32[] : 4), const(bool[] : False), %1, %w301, %w302, %w303, %w304, %w305, %w16, %w306, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_19_attention.n257.constant'), ConstAssetRef({f32[256], (B), [256], }, Recipe: 'constant_recipe_0049', Output: 'layer_19_attention.n269.constant'), ConstAssetRef({f32[256], (B), [256], }, Recipe: 'constant_recipe_0049', Output: 'layer_19_attention.n274.constant')): // ({bf16[tokens,2048], (B,B), [tokens,2048], }, &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]}) !read_write<paged_attention_kv_cache> name='layer_19_attention'
  %53  = GetItem(%52, 0): // {bf16[tokens,2048], (B,B), [tokens,2048], } name='n1278'
  %54  = GetItem(%52, 1): // &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]} name='n1279'
  %55  = Call(Callee: 'moe', %53, %w307, %w308, %w309, %w310, %w311, %w312, %w313, %w16, %w314, %w315, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_19_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_19_output'
  %56  = Call(Callee: 'linear_attention', %55, %gdn_state, const(i32[] : 15), %w316, %w317, %w318, %w319, %w320, %w321, %w6, %w322, %w323, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_20_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_20_attention'
  %57  = Call(Callee: 'shared_moe', %56, %w324, %w325, %w326, %w327, %w328, %w329, %w16, %w330, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_20_output.n30.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } name='layer_20_output'
  %58  = Call(Callee: 'linear_attention', %57, %gdn_state, const(i32[] : 16), %w331, %w332, %w333, %w334, %w335, %w336, %w6, %w337, %w338, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_21_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_21_attention'
  %59  = Call(Callee: 'moe', %58, %w339, %w340, %w341, %w342, %w343, %w344, %w345, %w16, %w346, %w347, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_21_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_21_output'
  %60  = Call(Callee: 'linear_attention', %59, %gdn_state, const(i32[] : 17), %w348, %w349, %w350, %w351, %w352, %w353, %w6, %w354, %w355, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_22_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_22_attention'
  %61  = Call(Callee: 'moe', %60, %w356, %w357, %w358, %w359, %w360, %w361, %w362, %w16, %w363, %w364, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_22_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_22_output'
  %62  = Call(Callee: 'full_attention', %61, %54, const(i32[] : 5), const(bool[] : False), %1, %w365, %w366, %w367, %w368, %w369, %w16, %w370, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_23_attention.n257.constant'), ConstAssetRef({f32[256], (B), [256], }, Recipe: 'constant_recipe_0049', Output: 'layer_23_attention.n269.constant'), ConstAssetRef({f32[256], (B), [256], }, Recipe: 'constant_recipe_0049', Output: 'layer_23_attention.n274.constant')): // ({bf16[tokens,2048], (B,B), [tokens,2048], }, &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]}) !read_write<paged_attention_kv_cache> name='layer_23_attention'
  %63  = GetItem(%62, 0): // {bf16[tokens,2048], (B,B), [tokens,2048], } name='n1538'
  %64  = GetItem(%62, 1): // &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]} name='n1539'
  %65  = Call(Callee: 'moe', %63, %w371, %w372, %w373, %w374, %w375, %w376, %w377, %w16, %w378, %w379, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_23_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_23_output'
  %66  = Call(Callee: 'linear_attention', %65, %gdn_state, const(i32[] : 18), %w380, %w381, %w382, %w383, %w384, %w385, %w6, %w386, %w387, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_24_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_24_attention'
  %67  = Call(Callee: 'moe', %66, %w388, %w389, %w390, %w391, %w392, %w393, %w394, %w16, %w395, %w396, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_24_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_24_output'
  %68  = Call(Callee: 'linear_attention', %67, %gdn_state, const(i32[] : 19), %w397, %w398, %w399, %w400, %w401, %w402, %w6, %w403, %w404, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_25_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_25_attention'
  %69  = Call(Callee: 'moe', %68, %w405, %w406, %w407, %w408, %w409, %w410, %w411, %w16, %w412, %w413, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_25_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_25_output'
  %70  = Call(Callee: 'linear_attention', %69, %gdn_state, const(i32[] : 20), %w414, %w415, %w416, %w417, %w418, %w419, %w6, %w420, %w421, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_26_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_26_attention'
  %71  = Call(Callee: 'moe', %70, %w422, %w423, %w424, %w425, %w426, %w427, %w428, %w16, %w429, %w430, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_26_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_26_output'
  %72  = Call(Callee: 'full_attention', %71, %64, const(i32[] : 6), const(bool[] : False), %1, %w431, %w432, %w433, %w434, %w435, %w16, %w436, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_27_attention.n257.constant'), ConstAssetRef({f32[256], (B), [256], }, Recipe: 'constant_recipe_0049', Output: 'layer_27_attention.n269.constant'), ConstAssetRef({f32[256], (B), [256], }, Recipe: 'constant_recipe_0049', Output: 'layer_27_attention.n274.constant')): // ({bf16[tokens,2048], (B,B), [tokens,2048], }, &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]}) !read_write<paged_attention_kv_cache> name='layer_27_attention'
  %73  = GetItem(%72, 0): // {bf16[tokens,2048], (B,B), [tokens,2048], } name='n1825'
  %74  = GetItem(%72, 1): // &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]} name='n1826'
  %75  = Call(Callee: 'moe', %73, %w437, %w438, %w439, %w440, %w441, %w442, %w443, %w16, %w444, %w445, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_27_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_27_output'
  %76  = Call(Callee: 'linear_attention', %75, %gdn_state, const(i32[] : 21), %w446, %w447, %w448, %w449, %w450, %w451, %w6, %w452, %w453, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_28_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_28_attention'
  %77  = Call(Callee: 'moe', %76, %w454, %w455, %w456, %w457, %w458, %w459, %w460, %w16, %w461, %w462, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_28_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_28_output'
  %78  = Call(Callee: 'linear_attention', %77, %gdn_state, const(i32[] : 22), %w463, %w464, %w465, %w466, %w467, %w468, %w6, %w469, %w470, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_29_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_29_attention'
  %79  = Call(Callee: 'moe', %78, %w471, %w472, %w473, %w474, %w475, %w476, %w477, %w16, %w478, %w479, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_29_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_29_output'
  %80  = Call(Callee: 'linear_attention', %79, %gdn_state, const(i32[] : 23), %w480, %w481, %w482, %w483, %w484, %w485, %w6, %w486, %w487, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_30_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_30_attention'
  %81  = Call(Callee: 'moe', %80, %w488, %w489, %w490, %w491, %w492, %w493, %w494, %w16, %w495, %w496, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_30_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_30_output'
  %82  = Call(Callee: 'full_attention', %81, %74, const(i32[] : 7), const(bool[] : False), %1, %w497, %w498, %w499, %w500, %w501, %w16, %w502, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_31_attention.n257.constant'), ConstAssetRef({f32[256], (B), [256], }, Recipe: 'constant_recipe_0049', Output: 'layer_31_attention.n269.constant'), ConstAssetRef({f32[256], (B), [256], }, Recipe: 'constant_recipe_0049', Output: 'layer_31_attention.n274.constant')): // ({bf16[tokens,2048], (B,B), [tokens,2048], }, &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]}) !read_write<paged_attention_kv_cache> name='layer_31_attention'
  %83  = GetItem(%82, 0): // {bf16[tokens,2048], (B,B), [tokens,2048], } name='n2112'
  %84  = GetItem(%82, 1): // &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]} name='n2113'
  %85  = Call(Callee: 'moe', %83, %w503, %w504, %w505, %w506, %w507, %w508, %w509, %w16, %w510, %w511, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_31_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_31_output'
  %86  = Call(Callee: 'linear_attention', %85, %gdn_state, const(i32[] : 24), %w512, %w513, %w514, %w515, %w516, %w517, %w6, %w518, %w519, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_32_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_32_attention'
  %87  = Call(Callee: 'moe', %86, %w520, %w521, %w522, %w523, %w524, %w525, %w526, %w16, %w527, %w528, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_32_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_32_output'
  %88  = Call(Callee: 'linear_attention', %87, %gdn_state, const(i32[] : 25), %w529, %w530, %w531, %w532, %w533, %w534, %w6, %w535, %w536, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_33_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_33_attention'
  %89  = Call(Callee: 'moe', %88, %w537, %w538, %w539, %w540, %w541, %w542, %w543, %w16, %w544, %w545, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_33_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_33_output'
  %90  = Call(Callee: 'linear_attention', %89, %gdn_state, const(i32[] : 26), %w546, %w547, %w548, %w549, %w550, %w551, %w6, %w552, %w553, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_34_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_34_attention'
  %91  = Call(Callee: 'moe', %90, %w554, %w555, %w556, %w557, %w558, %w559, %w560, %w16, %w561, %w562, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_34_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_34_output'
  %92  = Call(Callee: 'full_attention', %91, %84, const(i32[] : 8), const(bool[] : False), %1, %w563, %w564, %w565, %w566, %w567, %w16, %w568, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_35_attention.n257.constant'), ConstAssetRef({f32[256], (B), [256], }, Recipe: 'constant_recipe_0049', Output: 'layer_35_attention.n269.constant'), ConstAssetRef({f32[256], (B), [256], }, Recipe: 'constant_recipe_0049', Output: 'layer_35_attention.n274.constant')): // ({bf16[tokens,2048], (B,B), [tokens,2048], }, &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]}) !read_write<paged_attention_kv_cache> name='layer_35_attention'
  %93  = GetItem(%92, 0): // {bf16[tokens,2048], (B,B), [tokens,2048], } name='n2399'
  %94  = GetItem(%92, 1): // &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]} name='n2400'
  %95  = Call(Callee: 'moe', %93, %w569, %w570, %w571, %w572, %w573, %w574, %w575, %w16, %w576, %w577, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_35_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_35_output'
  %96  = Call(Callee: 'linear_attention', %95, %gdn_state, const(i32[] : 27), %w578, %w579, %w580, %w581, %w582, %w583, %w6, %w584, %w585, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_36_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_36_attention'
  %97  = Call(Callee: 'moe', %96, %w586, %w587, %w588, %w589, %w590, %w591, %w592, %w16, %w593, %w594, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_36_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_36_output'
  %98  = Call(Callee: 'linear_attention', %97, %gdn_state, const(i32[] : 28), %w595, %w596, %w597, %w598, %w599, %w600, %w6, %w601, %w602, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_37_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_37_attention'
  %99  = Call(Callee: 'moe', %98, %w603, %w604, %w605, %w606, %w607, %w608, %w609, %w16, %w610, %w611, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_37_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_37_output'
  %100 = Call(Callee: 'linear_attention', %99, %gdn_state, const(i32[] : 29), %w612, %w613, %w614, %w615, %w616, %w617, %w6, %w618, %w619, %w6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_38_attention.n47.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<gated_delta_net_state> name='layer_38_attention'
  %101 = Call(Callee: 'moe', %100, %w620, %w621, %w622, %w623, %w624, %w625, %w626, %w16, %w627, %w628, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_38_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_38_output'
  %102 = Call(Callee: 'full_attention', %101, %94, const(i32[] : 9), const(bool[] : True), %1, %w629, %w630, %w631, %w632, %w633, %w16, %w634, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_39_attention.n257.constant'), ConstAssetRef({f32[256], (B), [256], }, Recipe: 'constant_recipe_0049', Output: 'layer_39_attention.n269.constant'), ConstAssetRef({f32[256], (B), [256], }, Recipe: 'constant_recipe_0049', Output: 'layer_39_attention.n274.constant')): // ({bf16[tokens,2048], (B,B), [tokens,2048], }, &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]}) !read_write<paged_attention_kv_cache> name='layer_39_attention'
  %103 = GetItem(%102, 0): // {bf16[tokens,2048], (B,B), [tokens,2048], } name='n2686'
  %104 = GetItem(%102, 1): // &paged_attention_kv_cache{kv_caches: U8<8>[1025,10,2,258,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,1025]} name='n2687'
  %105 = Call(Callee: 'moe', %103, %w635, %w636, %w637, %w638, %w639, %w640, %w641, %w16, %w642, %w643, %3, %4, %5, %6, ConstAssetRef({f32[2048], (B), [2048], }, Recipe: 'constant_recipe_0000', Output: 'layer_39_output.n8.constant')): // {bf16[tokens,2048], (B,B), [tokens,2048], } !read_write<bank_stage> name='layer_39_output'
  %106 = builtin.fused_region(Pattern: 'norm_epilogue', Region: region @body { %layer_39_output = builtin.var(); %n2718.reshard.n2719.1.0 = builtin.var(); %layer_3_output = builtin.var(); %layer_11_output = builtin.var(); %layer_19_output = builtin.var(); %layer_27_output = builtin.var(); %layer_35_output = builtin.var(); %n2715 = tensors.cast(layer_39_output); %n2719 = nn.rms_norm(n2715, n2718.reshard.n2719.1.0); %dflash_taps = tensors.concat(layer_3_output, layer_11_output, layer_19_output, layer_27_output, layer_35_output); yield n2719, dflash_taps }, RoundingContract: 'exact', ScheduleHint: {epsilon: 1e-06, fp32_scale_mul: True, fusion_kind: 'rms_norm_concat', norm_store_dtype: 'float32', num_taps: 5, tap_operand_indices: [2, 3, 4, 5, 6], weight_bias: 0.0}, %105, %w644, %15, %35, %55, %75, %95): // ({f32[tokens,2048], (B,B), [tokens,2048], }, {bf16[tokens,10240], (B,B), [tokens,10240], }) name='n2719_pack'
  %107 = GetItem(%106, 0): // {f32[tokens,2048], (B,B), [tokens,2048], } name='n2719'
  %108 = GetItem(%106, 1): // {bf16[tokens,10240], (B,B), [tokens,10240], } name='dflash_taps'
  %109 = tensors.quantize(Encoding: {bits_per_elem: 8, block_bytes: 132, block_elements: 128, group_shape: [1, 128], has_zero_point: False, name: 'block_fp8', rounding_contract: 'exact', scale_dtype: 'f32', scheme: 'block_float', symmetric: True}, GlobalScale: 1.0, LogicalDtype: 'bfloat16', LogicalWidth: 2048, ScaleBlock: [1, 32], ConstAssetRef({U8[248168,2048], (B,B), [248168,2048], }, Recipe: 'constant_recipe_0455', Output: 'llm.lm_head.weight.codes.reshard.n2721.0.0'), ConstAssetRef({f16[248168,64], (B,B), [248168,64], }, Recipe: 'constant_recipe_0455', Output: 'llm.lm_head.weight.scales.reshard.n2721.1.0')): // bf16[248168,2048]<block_fp8, row_major> name='n2721'
  %110 = builtin.fused_region(Pattern: 'matmul_epilogue', Region: region @body { %n2719 = builtin.var(); %n2721 = builtin.var(); %last_hidden = tensors.slice(n2719); %logits = math.matmul(last_hidden, n2721); yield logits }, RoundingContract: 'exact', ScheduleHint: {fusion_kind: 'q8_last_row'}, %107, %109): // {f32[1,248168], (B,B), [1,248168], } name='logits'
  %111 = NN.GreedySample(%110): // {i32[1], (B), [1], } name='next_token'
  return (%110, %111, %gdn_state, %104, %108, %107)
}

// selections
select vectorization.moe_residual = vectorization.scalar // kind=vectorization, origin=default-policy
select vectorization.shared_moe_residual = vectorization.scalar // kind=vectorization, origin=default-policy
select vectorization.linear_attention_residual = vectorization.scalar // kind=vectorization, origin=default-policy
select vectorization.full_attention_residual = vectorization.scalar // kind=vectorization, origin=default-policy
select distribution.linear_attention_convolution = distribution.linear_attention_convolution.broadcast_replicated.mesh_x_1_b.in_d_b_b__ref_gated_delta_net_state__d_b_b_b.out_tuple_d_b_b__ref_gated_delta_net_state // kind=distribution, origin=ortools-cp-sat
select tir.position_embeddings = tir.rotary_embedding.sm120_prefill // kind=tir, origin=default-policy
select tir.moe_norm = tir.rms_norm.portable // kind=tir, origin=default-policy
select tir.moe_router_logits = tir.dense_matmul.sm120_mma // kind=tir, origin=default-policy
select tir.moe_router = tir.moe_route.portable // kind=tir, origin=default-policy
select tir.moe_bank_resolve = tir.bank_resolve.portable // kind=tir, origin=default-policy
select tir.moe_bank_stage = tir.bank_stage_async.portable // kind=tir, origin=default-policy
select tir.n15 = tir.dense_matmul.tiled_gemm // kind=tir, origin=default-policy
select tir.moe_norm_nvfp4_q = tir.quantize_nvfp4.sm120_dynamic // kind=tir, origin=default-policy
select tir.moe_shared_gate_up = tir.quantized_matmul.sm120_nvfp4_mma_w4a4 // kind=tir, origin=default-policy
select tir.n22_nvfp4_q = tir.quantize_nvfp4.sm120_dynamic // kind=tir, origin=default-policy
select tir.n23 = tir.quantized_matmul.sm120_nvfp4_mma_w4a4 // kind=tir, origin=default-policy
select tir.moe_residual = tir.routed_nvfp4_mlp.sm120_prefill_w4a4 // kind=tir, origin=default-policy
select tir.shared_moe_norm_nvfp4_q_gate = tir.quantize_nvfp4.sm120_rms_norm_nvfp4 // kind=tir, origin=default-policy
select tir.shared_moe_shared_gate_up = tir.quantized_matmul.sm120_nvfp4_mma_w4a4 // kind=tir, origin=default-policy
select tir.n39_epilogue_nvfp4_q = tir.quantize_nvfp4.sm120_dynamic // kind=tir, origin=default-policy
select tir.shared_moe_residual = tir.quantized_matmul.sm120_nvfp4_mma_w4a4 // kind=tir, origin=default-policy
select tir.linear_attention_norm_epilogue_nvfp4_q = tir.quantize_nvfp4.sm120_rms_norm_nvfp4 // kind=tir, origin=default-policy
select tir.linear_attention_qkvzba_split = tir.quantized_matmul.sm120_nvfp4_mma_w4a4 // kind=tir, origin=default-policy
select tir.linear_attention_convolution = tir.gdn_convolution.sm120_prefill // kind=tir, origin=default-policy
select tir.linear_attention_recurrent = tir.gated_delta_net.sm120_chunked_wy // kind=tir, origin=default-policy
select tir.n53_epilogue_nvfp4_q = tir.quantize_nvfp4.sm120_dynamic // kind=tir, origin=default-policy
select tir.linear_attention_residual = tir.quantized_matmul.sm120_nvfp4_mma_w4a4 // kind=tir, origin=default-policy
select tir.full_attention_norm_epilogue_nvfp4_q = tir.quantize_nvfp4.sm120_rms_norm_nvfp4 // kind=tir, origin=default-policy
select tir.full_attention_qkvg_split = tir.quantized_matmul.sm120_nvfp4_mma_w4a4 // kind=tir, origin=default-policy
select tir.full_attention_q_rope = tir.norm_rope.portable // kind=tir, origin=default-policy
select tir.full_attention_k_rope = tir.norm_rope.portable // kind=tir, origin=default-policy
select tir.n280 = tir.update_paged_attention_kv_cache.sm120_prefill // kind=tir, origin=default-policy
select tir.n281 = tir.update_paged_attention_kv_cache.sm120_prefill // kind=tir, origin=default-policy
select tir.n284 = tir.ragged_paged_attention.sm120_flash_paged_fp8 // kind=tir, origin=default-policy
select tir.n285_epilogue_nvfp4_q = tir.quantize_nvfp4.sm120_dynamic // kind=tir, origin=default-policy
select tir.full_attention_residual = tir.quantized_matmul.sm120_nvfp4_mma_w4a4 // kind=tir, origin=default-policy
select tir.n2719_pack = tir.rms_norm.portable_tap_pack // kind=tir, origin=default-policy
select tir.logits = tir.quantized_matmul.sm120_q8_dp4a3_head // kind=tir, origin=default-policy
select tir.next_token = tir.greedy_sample.sm120_two_pass // kind=tir, origin=default-policy
