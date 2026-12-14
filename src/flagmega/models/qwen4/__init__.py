# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Model-local native GGML implementation for the ordinary MetaX target."""

from .checkpoint import SplitCheckpoint
from .speculative import Qwen4SpeculativeRuntime


def load_qwen4(shard1, *, shard2=None, max_context=512):
    """Load the supported Qwen4 checkpoint and prepare one normal-kernel Graph.

    This entry does not implement the general-purpose artifact ABI. Restricting
    the model-local path to a validated Qwen4 layout keeps artifact and runtime
    contracts of the other targets unchanged.
    """
    from .model import Qwen4Decode

    with SplitCheckpoint(shard1, shard2) as checkpoint:
        result = Qwen4Decode(checkpoint, max_context=max_context)
    try:
        result.prepare()
    except BaseException:
        result.close()
        raise
    return result


__all__ = ['Qwen4SpeculativeRuntime', 'SplitCheckpoint', 'load_qwen4']
