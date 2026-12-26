# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility imports for callers of the elementwise TIR ABI."""

from flagmega.codegen.triton.families.elementwise import _elementwise_call as _elementwise_call
from flagmega.codegen.triton.families.layout.elementwise import _repack_vector_coordinates as _repack_vector_coordinates
