# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Host-side lazy GGUF Per-Layer Embedding (PLE) n-gram lookup."""

from __future__ import annotations

from flagmega.runtime.extensions.ngram_hash import gguf_ngram_rows as ngram_rows
from flagmega.runtime.memory.host_tables.gguf_host_tables import PleGgufHostTable as PleGgufHostTable
from flagmega.runtime.memory.host_tables.gguf_host_tables import TokenEmbedGgufHostTable as TokenEmbedGgufHostTable
from flagmega.runtime.memory.host_tables.gguf_row_decoding import dequantize_q4_k_bytes as dequantize_q4_k_bytes
from flagmega.runtime.memory.host_tables.gguf_row_decoding import dequantize_q5_0_bytes as dequantize_q5_0_bytes
from flagmega.runtime.memory.host_tables.gguf_row_decoding import dequantize_q8_0_bytes as dequantize_q8_0_bytes

__all__ = [
    "PleGgufHostTable",
    "TokenEmbedGgufHostTable",
    "dequantize_q5_0_bytes",
    "dequantize_q8_0_bytes",
    "ngram_rows",
]
