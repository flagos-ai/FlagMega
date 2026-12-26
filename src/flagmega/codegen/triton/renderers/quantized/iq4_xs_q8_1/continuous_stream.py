# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Diagnose checkpoints that request the retired experimental IQ4 launch."""

from flagmega.errors import CodegenError


def validate_stream_request(metadata):
    if metadata.get("continuous_iq4_stream") is True:
        raise CodegenError("Continuous IQ4 streaming requires an explicit IR execution program.")
