# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shape and storage transforms for row-major packed weight matrices."""

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DType, TensorType, tensor_type
from flagmega.ir.formats.quantized import BLOCK_BYTES


def _matrix_extent(source):
    if (
        not isinstance(source, TensorType)
        or source.dtype != DType.UINT8
        or source.rank != 2
        or not all(dim.is_fixed for dim in source.shape)
    ):
        raise IRSchemaError("Packed weight transforms require fixed UINT8 matrix rows.")
    return tuple(dim.fixed_value for dim in source.shape)


def iq4xs_type(source, options):
    height, width = _matrix_extent(source)
    encoding = options["encoding"]
    if encoding not in {"Q5_K", "Q6_K"}:
        raise IRSchemaError("IQ4_XS requantization requires Q5_K or Q6_K source blocks.")
    start = options["first_row"]
    rows = height if options["rows"] is None else options["rows"]
    block_bytes = BLOCK_BYTES[encoding]
    if type(start) is not int or type(rows) is not int or start < 0 or rows < 1 or start + rows > height:
        raise IRSchemaError("IQ4_XS requantization requires a valid row range.")
    if not width or width % block_bytes:
        raise IRSchemaError("IQ4_XS requantization requires whole source blocks.")
    return tensor_type("uint8", (rows, width // block_bytes * BLOCK_BYTES["IQ4_XS"]))


def packed_rows_type(source, options):
    height, width = _matrix_extent(source)
    indices = options["row_indices"]
    if not 0 < len(indices) <= 256 * 768 or any(type(row) is not int or not 0 <= row < height for row in indices):
        raise IRSchemaError("Packed weight selection requires valid row indices.")
    return tensor_type("uint8", (len(indices), width))


def requantize_rows(value, *, encoding, first_row=0, rows=None):
    from flagmega.ir.formats.requant_iq4xs import requantize_iq4xs

    stop = None if rows is None else first_row + rows
    return requantize_iq4xs(value[first_row:stop], encoding)
