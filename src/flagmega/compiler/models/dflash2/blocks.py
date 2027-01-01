# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Standard High-Level IR blocks for DFlash2 drafter models.

All blocks compose standard FlagMega IR ops (``nn.rms_norm``, ``math.matmul``,
``nn.dynamic_conv``, ``nn.rotary_embedding``, ``nn.scaled_dot_product_attention``,
``math.silu``, ``tensors.*``) with zero hardware-specific assumptions.
"""

from __future__ import annotations

from flagmega.compiler.core.importer.blocks.attention import apply_rotary
from flagmega.compiler.core.importer.blocks.ffn import dense_gate_up
from flagmega.compiler.core.importer.blocks.norm import rms_norm
from flagmega.compiler.models.dflash2.config import DFlash2Config
from flagmega.ir import DType, F, IRBuilder, Node
from flagmega.ir.functional import construction_scope
from flagmega.ir.schemas.execution_mesh import ExecutionMesh


def build_dyn_conv(
    builder: IRBuilder,
    value: Node,
    dyn: Node,
    base_kernel: Node,
    *,
    side: int,
    config: DFlash2Config,
    prefix: str,
) -> Node:
    """Emit fused grouped causal dynamic convolution (``nn.dynamic_conv``)."""
    with construction_scope(builder):
        return F.nn.dynamic_conv(
            value,
            dyn,
            base_kernel,
            side=side,
            group_size=config.conv_group_size,
            kernel_size=config.conv_kernel_size,
            name=f"{prefix}_out",
        )


def _project_parts(value, weight, widths, *, name):
    joined = F.math.matmul(value, weight, transpose_b=True, output_data_type=DType.BFLOAT16, name=name)
    start = 0
    outputs = []
    for width in widths:
        stop = start + width
        outputs.append(F.tensors.slice(joined, starts=(start,), ends=(stop,), axes=(-1,)))
        start = stop
    return outputs


def build_draft_rms_norm(builder, value, weight, config, *, name):
    with construction_scope(builder):
        return F.nn.rms_norm(
            value, weight, epsilon=config.rms_norm_eps, weight_bias=0.0, name=name,
            metadata={"execution_mesh": ExecutionMesh.fixed(1).to_data()},
        )


def build_dflash2_layer(
    builder: IRBuilder,
    residual: Node,
    *,
    prefix_k: Node,
    prefix_v: Node,
    prefix_bounds: Node | None = None,
    cosine: Node,
    sine: Node,
    weights: dict[str, Node],
    config: DFlash2Config,
    layer_index: int,
) -> Node:
    """Build one DFlash2 transformer layer with prefix-KV attention and dynamic convs."""
    tag = f"l{layer_index}"
    seq_len = config.block_size

    # 1. Attention block: RMSNorm -> dyn_conv(in) -> QKV + QK-norm + RoPE -> SDPA(prefix) -> o_proj -> dyn_conv(out)
    attn_norm = build_draft_rms_norm(builder, residual, weights["attn_norm"], config, name=f"{tag}_attn_norm")
    attn_in = attn_norm
    if config.conv_kernel_size:
        with construction_scope(builder):
            attn_dyn = F.math.matmul(
                attn_norm, weights["attn_conv_proj"], transpose_b=True,
                output_data_type=DType.FLOAT32, name=f"{tag}_attn_dyn",
            )
        attn_in = build_dyn_conv(
            builder, attn_norm, attn_dyn, weights["attn_conv_base"],
            side=0, config=config, prefix=f"{tag}_attn_cin",
        )
    with construction_scope(builder):
        if "qkv_proj" in weights:
            q_flat, k_flat, v_flat = _project_parts(
                attn_in, weights["qkv_proj"], (config.query_size, config.kv_size, config.kv_size),
                name=f"{tag}_qkv_proj",
            )
        else:
            q_flat, k_flat, v_flat = (
                F.math.matmul(attn_in, weights[f"{part}_proj"], transpose_b=True,
                              output_data_type=DType.BFLOAT16, name=f"{tag}_{part}_flat")
                for part in ("q", "k", "v")
            )
        q = F.tensors.reshape(q_flat, (seq_len, config.num_attention_heads, config.head_dim), name=f"{tag}_q")
        k = F.tensors.reshape(k_flat, (seq_len, config.num_key_value_heads, config.head_dim), name=f"{tag}_k")
        v = F.tensors.reshape(v_flat, (seq_len, config.num_key_value_heads, config.head_dim), name=f"{tag}_v")
    if "q_norm" in weights:
        q = rms_norm(
            builder, q, weights["q_norm"], q.type,
            epsilon=config.rms_norm_eps, name=f"{tag}_q_norm",
        )
    if "k_norm" in weights:
        k = rms_norm(
            builder, k, weights["k_norm"], k.type,
            epsilon=config.rms_norm_eps, name=f"{tag}_k_norm",
        )
    with construction_scope(builder):
        q = apply_rotary(q, cosine, sine, name=f"{tag}_q_rope")
        k = apply_rotary(k, cosine, sine, name=f"{tag}_k_rope")
        sdpa_inputs = (q, k, v, prefix_k, prefix_v) if prefix_bounds is None else (
            q, k, v, prefix_k, prefix_v, prefix_bounds,
        )
        attended = F.nn.scaled_dot_product_attention(
            *sdpa_inputs,
            scale=config.head_dim ** -0.5,
            causal=config.is_causal,
            name=f"{tag}_sdpa",
        )
        merged = F.tensors.reshape(attended, (seq_len, config.query_size), name=f"{tag}_attn_merged")
        attn_proj = F.math.matmul(
            merged, weights["o_proj"], transpose_b=True,
            output_data_type=DType.BFLOAT16, name=f"{tag}_o_proj",
        )
    attn_out = attn_proj
    if config.conv_kernel_size:
        attn_out = build_dyn_conv(
            builder, attn_proj, attn_dyn, weights["attn_conv_base"],
            side=1, config=config, prefix=f"{tag}_attn_cout",
        )
    with construction_scope(builder):
        residual = F.math.add(residual, attn_out, name=f"{tag}_attn_res")

    # 2. MLP block: RMSNorm -> dyn_conv(in) -> SwiGLU -> down_proj -> dyn_conv(out)
    mlp_norm = build_draft_rms_norm(builder, residual, weights["mlp_norm"], config, name=f"{tag}_mlp_norm")
    mlp_in = mlp_norm
    if config.conv_kernel_size:
        with construction_scope(builder):
            mlp_dyn = F.math.matmul(
                mlp_norm, weights["mlp_conv_proj"], transpose_b=True,
                output_data_type=DType.FLOAT32, name=f"{tag}_mlp_dyn",
            )
        mlp_in = build_dyn_conv(
            builder, mlp_norm, mlp_dyn, weights["mlp_conv_base"],
            side=0, config=config, prefix=f"{tag}_mlp_cin",
        )
    with construction_scope(builder):
        if "gate_up_proj" in weights:
            gate, up = _project_parts(
                mlp_in, weights["gate_up_proj"], (config.intermediate_size, config.intermediate_size),
                name=f"{tag}_gate_up_proj",
            )
            if config.hidden_act == "silu":
                gate = F.math.silu(gate)
            elif config.hidden_act != "identity":
                raise ValueError(f"Unsupported DFlash2 gated activation {config.hidden_act!r}.")
            glu = F.math.mul(gate, up, name=f"{tag}_glu")
        else:
            glu = dense_gate_up(
                mlp_in, weights["gate_proj"], weights["up_proj"],
                activation=config.hidden_act,
                output_data_type=DType.BFLOAT16,
                name=f"{tag}_glu",
            )
        mlp_proj = F.math.matmul(
            glu, weights["down_proj"], transpose_b=True,
            output_data_type=DType.BFLOAT16, name=f"{tag}_down_proj",
        )
    mlp_out = mlp_proj
    if config.conv_kernel_size:
        mlp_out = build_dyn_conv(
            builder, mlp_proj, mlp_dyn, weights["mlp_conv_base"],
            side=1, config=config, prefix=f"{tag}_mlp_cout",
        )
    with construction_scope(builder):
        return F.math.add(residual, mlp_out, name=f"{tag}_mlp_res")
