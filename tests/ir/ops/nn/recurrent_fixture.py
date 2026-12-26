# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Model-independent inputs and an explicit-step recurrent numerical oracle."""

import torch

from flagmega import ir as fm
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
from flagmega.runtime.states.gdn import create_gdn_state


def recurrent_case(*, tokens=3, dimension=8, value_dimension=None, **attributes):
    value_dimension = dimension if value_dimension is None else value_dimension
    config = GatedDeltaNetStateConfig(1, 2, 4, dimension, value_dimension, 4, 32)
    attrs = {
        "num_key_heads": 2, "num_value_heads": 4, "key_head_dim": dimension, "value_head_dim": value_dimension,
        "epsilon": 1e-6, **attributes
    }
    generator = torch.Generator().manual_seed(1409)
    qkv = torch.randn((tokens, config.conv_dim), generator=generator).bfloat16()
    # Exercise epsilon below the norm, not only unit-scale vectors for which
    # adding epsilon can disappear at float32 precision.
    qkv[:, :4 * dimension] *= .0001
    source = torch.zeros((tokens, 32), dtype=torch.bfloat16)
    source[:, 0] = 1
    b_weight = torch.zeros((4, 32), dtype=torch.bfloat16)
    b_weight[:, 0] = torch.tensor([.1, .3, .7, 1.1]).bfloat16()
    a_weight = torch.zeros_like(b_weight)
    a_weight[:, 0] = torch.tensor([-.7, .3, -.1, .9]).bfloat16()
    state = create_gdn_state(config)
    initial = torch.randn((4, dimension, value_dimension), generator=generator) / 8
    state.update_recurrent_layer(initial)
    state.convolution.fill_(17)
    values = {
        "state": state, "qkv": qkv, "z": torch.randn(
            (tokens, 4 * value_dimension), generator=generator).bfloat16(), "projection_input": source, "b_weight":
        b_weight, "a_weight": a_weight, "a_log": torch.tensor([-.2, .5, -.1, .7]), "dt_bias":
        torch.tensor([.1, -.5, .3, -.2]).bfloat16(), "norm_weight": torch.randn(value_dimension,
                                                                                generator=generator).bfloat16()
    }
    types = {
        name:
        config.ref_type if name == "state" else fm.tensor_type(str(value.dtype).removeprefix("torch."), value.shape)
        for name, value in values.items()
    }
    return config, attrs, types, values


def recurrent_module(types, attrs):

    class Graph(fm.Module):

        def forward(self):
            inputs = {name: self.input(name, value_type, id=name) for name, value_type in types.items()}
            result = fm.F.nn.gated_delta_net(**inputs, **attrs, name="recurrent")
            self.function("main", tuple(inputs.values()), (result, ))

    return Graph(dialect="high_level", stage="imported", entry="main").build()
