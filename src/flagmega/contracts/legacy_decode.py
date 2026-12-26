# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Wire identifiers shared by legacy compiler selection and runtime decode."""

MODEL_TYPE = "qwen4_moe"
REFERENCE = "qwen4-gguf-w4a16-g32"
BF16_ROUTED = REFERENCE + "+bf16-routed-moe"
FP32_ROUTED = REFERENCE + "+fp32-routed-moe"
