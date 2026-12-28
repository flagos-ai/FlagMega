# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate optional architecture, attention, and quantization configuration."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite

from flagmega.errors import ImporterError


def _parse_fp8_config(source):
    quantization = source.get("quantization_config", {})
    if quantization is None:
        quantization = {}
    if not isinstance(quantization, Mapping):
        raise ImporterError("GLM-5.3 Flash quantization_config must be an object when present.")
    quant_method = quantization.get("quant_method")
    if quant_method is not None and str(quant_method).lower() != "fp8":
        raise ImporterError(
            f"GLM-5.3 Flash supports only dynamic FP8 E4M3 quantization; got quant_method={quant_method!r}."
        )
    quantized = str(quant_method).lower() == "fp8"
    if quantized:
        activation_scheme = str(quantization.get("activation_scheme", "")).lower()
        fmt = str(quantization.get("fmt", "")).lower()
        if activation_scheme != "dynamic" or fmt not in {"e4m3", "float8_e4m3fn"}:
            raise ImporterError("GLM-5.3 Flash FP8 requires activation_scheme='dynamic' and fmt='e4m3'.")
    block_size = quantization.get("weight_block_size", (128, 128))
    if (
        not isinstance(block_size, (list, tuple))
        or len(block_size) != 2
        or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in block_size)
    ):
        raise ImporterError("GLM-5.3 Flash FP8 weight_block_size must contain two positive integers.")
    return quantized, block_size


def _parse_hyper_connections(text, allow_mhc):
    mhc = text.get("mhc", False)
    if not isinstance(mhc, bool):
        raise ImporterError("GLM-5.3 Flash mhc must be a boolean when present.")
    if mhc and not allow_mhc:
        raise ImporterError("GLM-5.3 Flash hyper-connections (mhc) are not supported by the single-block importer.")
    if mhc:
        hc_mult = text.get("hc_mult")
        hc_sinkhorn_iters = text.get("hc_sinkhorn_iters")
        hc_eps = text.get("hc_eps")
        if (
            isinstance(hc_mult, bool)
            or not isinstance(hc_mult, int)
            or hc_mult <= 0
            or isinstance(hc_sinkhorn_iters, bool)
            or not isinstance(hc_sinkhorn_iters, int)
            or hc_sinkhorn_iters <= 0
        ):
            raise ImporterError("GLM-5.3 Flash hc_mult/hc_sinkhorn_iters must be positive integers.")
        try:
            hc_eps = float(hc_eps)
        except (TypeError, ValueError) as error:
            raise ImporterError("GLM-5.3 Flash hc_eps must be a positive finite number.") from error
        if not isfinite(hc_eps) or hc_eps <= 0:
            raise ImporterError("GLM-5.3 Flash hc_eps must be a positive finite number.")
    else:
        hc_mult, hc_sinkhorn_iters, hc_eps = 1, 1, 1e-6
    return mhc, hc_mult, hc_sinkhorn_iters, hc_eps


def _parse_sparse_indexer(text):
    raw_indexer_types = text.get("indexer_types")
    if raw_indexer_types is None:
        indexer_types = ()
        index_topk = index_head_dim = index_n_heads = index_kpool = 0
        index_kpool_always_select_tail = True
    else:
        if (
            not isinstance(raw_indexer_types, (list, tuple))
            or len(raw_indexer_types) != text.get("num_hidden_layers")
            or any(kind not in {"full", "shared"} for kind in raw_indexer_types)
        ):
            raise ImporterError("GLM-5.3 Flash indexer_types must classify every layer as full or shared.")
        indexer_types = tuple(raw_indexer_types)
        if indexer_types[0] != "full":
            raise ImporterError("GLM-5.3 Flash sparse-indexer schedule must begin with a full layer.")
        index_fields = {
            "index_topk": text.get("index_topk"),
            "index_head_dim": text.get("index_head_dim"),
            "index_n_heads": text.get("index_n_heads"),
            "index_kpool": text.get("index_kpool"),
        }
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in index_fields.values()):
            raise ImporterError("GLM-5.3 Flash sparse-indexer dimensions must be positive integers.")
        index_topk = index_fields["index_topk"]
        index_head_dim = index_fields["index_head_dim"]
        index_n_heads = index_fields["index_n_heads"]
        index_kpool = index_fields["index_kpool"]
        if index_topk % index_kpool:
            raise ImporterError("GLM-5.3 Flash sparse-indexer index_topk must be divisible by index_kpool.")
        index_kpool_always_select_tail = text.get("index_kpool_always_select_tail", True)
        if not isinstance(index_kpool_always_select_tail, bool):
            raise ImporterError("GLM-5.3 Flash index_kpool_always_select_tail must be boolean.")
    return (indexer_types, index_topk, index_head_dim, index_n_heads, index_kpool, index_kpool_always_select_tail)


def _parse_model_dimensions(text):
    mapping = {
        "hidden_size": "hidden_size",
        "vocab_size": "vocab_size",
        "num_hidden_layers": "num_hidden_layers",
        "num_attention_heads": "num_attention_heads",
        "q_lora_rank": "q_lora_rank",
        "kv_lora_rank": "kv_lora_rank",
        "qk_nope_head_dim": "qk_nope_head_dim",
        "v_head_dim": "v_head_dim",
        "intermediate_size": "intermediate_size",
        "moe_intermediate_size": "moe_intermediate_size",
        "num_experts": "n_routed_experts",
        "num_experts_per_tok": "num_experts_per_tok",
        "n_shared_experts": "n_shared_experts",
        "first_k_dense_replace": "first_k_dense_replace",
    }
    values = {}
    nonnegative = {"first_k_dense_replace"}
    for name, key in mapping.items():
        value = text.get(key)
        if name == "intermediate_size" and value is None:
            # Older synthetic fixtures predate the dense-MLP field. Their
            # reduced dense layers use the same width as the shared MLP.
            value = text.get("shared_expert_intermediate_size", text.get("moe_intermediate_size"))
        minimum = 0 if name in nonnegative else 1
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            qualifier = "non-negative" if minimum == 0 else "positive"
            raise ImporterError(f"GLM-5.3 Flash {key} must be a {qualifier} integer.")
        values[name] = value
    shared = text.get("shared_expert_intermediate_size", values["moe_intermediate_size"] * values["n_shared_experts"])
    if isinstance(shared, bool) or not isinstance(shared, int) or shared <= 0:
        raise ImporterError("GLM-5.3 Flash shared_expert_intermediate_size must be a positive integer.")
    values["shared_intermediate_size"] = shared
    return values


def _parse_moe_numerics(text):
    try:
        scaling = float(text.get("routed_scaling_factor", 1.0))
        epsilon = float(text.get("rms_norm_eps", 1e-5))
        limit = float(text.get("swiglu_limit", 0.0))
    except (TypeError, ValueError) as error:
        raise ImporterError("Invalid GLM-5.3 Flash numeric attributes.") from error
    if (
        not isfinite(scaling)
        or not isfinite(epsilon)
        or not isfinite(limit)
        or scaling <= 0
        or epsilon <= 0
        or limit <= 0
    ):
        raise ImporterError("GLM-5.3 Flash scaling/epsilon/swiglu_limit must be positive.")
    return scaling, epsilon, limit


def _parse_kda_config(text):
    linear = text.get("linear_attn_config")
    if not isinstance(linear, Mapping):
        raise ImporterError("GLM-5.3 Flash importer requires linear_attn_config for KDA layers.")
    for _name, key in (
        ("kda_num_heads", "num_heads"),
        ("kda_head_dim", "head_dim"),
        ("kda_conv_kernel_size", "short_conv_kernel_size"),
    ):
        value = linear.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ImporterError(f"GLM-5.3 Flash linear_attn_config.{key} must be a positive integer.")
    raw_lower_bounds = {
        "linear_attn_config.gate_lower_bound": linear.get("gate_lower_bound"),
        "gate_lower_bound": text.get("gate_lower_bound"),
    }
    parsed_lower_bounds = {}
    for name, value in raw_lower_bounds.items():
        if value is None:
            continue
        try:
            parsed_lower_bounds[name] = float(value)
        except (TypeError, ValueError) as error:
            raise ImporterError(f"Invalid GLM-5.3 Flash {name}.") from error
    if len(parsed_lower_bounds) == 2:
        nested_value = parsed_lower_bounds["linear_attn_config.gate_lower_bound"]
        top_level_value = parsed_lower_bounds["gate_lower_bound"]
        if nested_value != top_level_value:
            raise ImporterError("GLM-5.3 Flash gate_lower_bound is duplicated with conflicting values.")
    if parsed_lower_bounds:
        lower_bound = next(iter(parsed_lower_bounds.values()))
        if not isfinite(lower_bound) or lower_bound >= 0:
            raise ImporterError("GLM-5.3 Flash gate_lower_bound must be a finite negative number.")
    else:
        raise ImporterError("GLM-5.3 Flash gate_lower_bound is required for KDA layers.")
    return linear, lower_bound


def _parse_layer_schedule(text, linear, values):
    layer_types = text.get("layer_types")
    mlp_layer_types = text.get("mlp_layer_types")
    known_attention = {"linear_attention", "deepseek_sparse_attention"}
    known_mlp = {"dense", "sparse"}
    for name, kinds, allowed in (
        ("layer_types", layer_types, known_attention),
        ("mlp_layer_types", mlp_layer_types, known_mlp),
    ):
        if (
            not isinstance(kinds, (list, tuple))
            or len(kinds) != values["num_hidden_layers"]
            or any(kind not in allowed for kind in kinds)
        ):
            raise ImporterError(f"GLM-5.3 Flash {name} must classify every decoder layer.")
    expected_kda = tuple(index for index, kind in enumerate(layer_types) if kind == "linear_attention")
    expected_full = tuple(index for index, kind in enumerate(layer_types) if kind == "deepseek_sparse_attention")
    for name, declared, expected in (
        ("kda_layers", linear.get("kda_layers"), expected_kda),
        ("full_attn_layers", linear.get("full_attn_layers"), expected_full),
    ):
        if declared is None:
            continue
        if not isinstance(declared, (list, tuple)) or any(
            isinstance(index, bool) or not isinstance(index, int) for index in declared
        ):
            raise ImporterError(f"GLM-5.3 Flash linear_attn_config.{name} must be integer indices.")
        if tuple(declared) != expected:
            raise ImporterError(f"GLM-5.3 Flash linear_attn_config.{name} disagrees with layer_types.")
    return layer_types, mlp_layer_types
