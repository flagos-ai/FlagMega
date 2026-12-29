# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import os

import pytest
from tests.devices import is_nvidia_sm90


@pytest.fixture(scope='module')
def fresh_tp4_device_group():
    import torch
    import torch.distributed as dist

    device = f"cuda:{os.environ['LOCAL_RANK']}"
    torch.cuda.set_device(device)
    if not is_nvidia_sm90():
        pytest.skip('requires SM90')
    dist.init_process_group('gloo')
    yield device
    dist.destroy_process_group()
