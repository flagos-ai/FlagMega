# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from safetensors.torch import save_file

from flagmega.errors import ImporterError
from flagmega.io.checkpoint_storage import SafetensorsStorage
from flagmega.io.modelopt_ranges import expert_ranges


@pytest.mark.parametrize("scalar_shape", [(), (1,), (1, 1), (1, 2)])
def test_compressed_tensor_expert_ranges(tmp_path, scalar_shape):
    tensors = {}
    for part in ("gate", "up", "down"):
        prefix = f"layers.0.mlp.experts.0.{part}_proj."
        tensors[prefix + "weight_packed"] = torch.zeros((16, 8), dtype=torch.uint8)
        tensors[prefix + "weight_scale"] = torch.ones((16, 1)).to(torch.float8_e4m3fn)
        tensors[prefix + "weight_global_scale"] = torch.full(scalar_shape, 2.0)
    file = tmp_path / "model.safetensors"
    save_file(tensors, file)
    checkpoint = SafetensorsStorage(file)

    def ranges():
        return expert_ranges(checkpoint, "", 0, 0, ((16, 16),) * 3, checkpoint.keys)

    if scalar_shape == (1, 2):
        with pytest.raises(ImporterError, match="requires a scalar"):
            ranges()
    else:
        for codes, scales, global_scale in ranges():
            assert (codes.nbytes, scales.nbytes, global_scale.nbytes) == (128, 16, 4)
            assert global_scale.invert_scale2
