# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


from .matmul import _dense_matmul_call, _k_major_n8_k16_k_contiguity

__all__ = ['_dense_matmul_call', '_k_major_n8_k16_k_contiguity', 'split_k_dense_glu_call']
