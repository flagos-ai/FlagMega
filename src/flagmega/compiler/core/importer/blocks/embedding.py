# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Token embedding and logits-row selection for decoder boundaries."""


def token_embedding(builder, ids, weight, output_type, *, padding_idx, weight_encoding=None):
    attrs = {"padding_idx": padding_idx}
    if weight_encoding is not None:
        attrs["weight_encoding"] = weight_encoding
    return builder.call("nn.embedding", [ids, weight], output_type, id="token_embedding", attrs=attrs)


def logits_rows(builder, hidden, indices, output_type):
    if indices is None:
        return hidden
    return builder.call(
        "tensors.gather", [hidden, indices], output_type,
        id="select_logits_hidden", attrs={"axis": 0}, metadata={"valid_logits_indices": True},
    )


def language_model_head(builder, hidden, weight, *, output_type, dense_output_type, weight_encoding=None):
    """Project with a tied embedding or separate weight, preserving dense BF16 rounding."""
    from flagmega.compiler.core.importer.blocks.ffn import linear_projection
    from flagmega.ir import DType

    if weight_encoding is not None:
        return linear_projection(builder, hidden, weight, weight_encoding, node_id="logits", output_type=output_type)
    logits = linear_projection(builder, hidden, weight, None, node_id="lm_head", output_type=dense_output_type)
    return builder.call("tensors.cast", [logits], output_type, id="logits", attrs={"dtype": DType.FLOAT32.value})
