# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Export a FlagMega Hexagon build for ggml (the ggml-flagos Hexagon provider): one manifest per part.

    python -m flagmega.hosting.hexagon_provider --gguf MODEL.gguf --build BUILD [--libs LIBDIR]
        [--kv-layout llama] [--parts 3] [--prefill-sizes 320,256,64,32,8,2]

BUILD holds the part artifacts decode-s<i> and prefill<N>-s<i>; LIBDIR/prefill<first size>-s<i>/libflagmega_programs.so
(default: BUILD) is the part's multi-program library (program 0 = decode, then the prefill sizes in the given order).
Writes BUILD/decode-s<i>/assets/ggml/{manifest.txt, init.bin, derived.bin}: everything the provider reads, so that it
needs neither FlagMega's Python runtime nor the rdata image (rdata.bin) at run time.

manifest.txt (text, one record per line; a reader refuses records it does not know):
    flagmega-ggml-manifest 2
    target <target>                             FlagMega's artifact target (hexagon-v73 or hexagon-v81)
    artifact <flagmega_artifact_version> <semantic_hash of decode-s<i>>
    kv_layout <llama|paged>                     the KV layout the library's attention reads and writes
    block_count <n>                             the GGUF's (llama.cpp splits layers over n + 1)
    capacity <tokens>                           the programs' KV capacity (max_sequence_length): no chunk passes it
    library <crc32> <bytes> <basename>          zlib CRC-32 of the whole library file
    rdata <bytes>                               the rdata pool (padded to 4 KiB)
    chunk <lo> <hi>                             the rdata pieces the library takes as launch arguments, in order
                                                (the chunk table codegen.cpp.hexagon_chunks compiled into the library;
                                                for a library without one, chunks.txt beside it)
    weight <name> <offset> <bytes> <crc32>      a GGUF tensor's raw bytes at rdata offset; CRC-32 of its first and last
                                                4 KiB, then the size as 8 bytes little endian (checked at load)
    derived <offset> <bytes> <derived.bin off>  a constant the compiler computed (bytes in derived.bin)
    program <id> <rows> <artifact>              a program of the library: its index and tokens per call
    flags <feature,...|->                       the launch-flag features the program honors (after its program
                                                line): skip-head/v1, embedding-panels/v1, valid-rows/v1
    arg <name> <kind> <bytes> <init.bin off|-1> <role>
                                                its launch arguments in signature order (after the program line);
                                                kind: input, state, param, result, pool.<storage>; role: a state's
                                                <state type>.<field> (e.g. paged_attention_kv_cache.seq_lens), else -
The weights' names come from the rdata index: a build packed from a GGUFCheckpoint records, per weight, the GGUF byte
range it is (index v5 programs, artifacts/source_layout.py, with the GGUF's SHA-256); every other entry is a derived
constant. An index without programs (v3, older builds) is named by matching each entry's bytes with the GGUF's
tensors instead."""

from __future__ import annotations

from flagmega.export.ggml_hexagon import CHUNK_TABLE_MAGIC as CHUNK_TABLE_MAGIC
from flagmega.export.ggml_hexagon import MANIFEST_VERSION as MANIFEST_VERSION
from flagmega.export.ggml_hexagon import export_part as export_part
from flagmega.export.ggml_hexagon import library_chunks as library_chunks
from flagmega.export.ggml_hexagon import main as main
from flagmega.export.ggml_hexagon import program_args as program_args
from flagmega.export.ggml_hexagon import record_library as record_library
from flagmega.export.ggml_hexagon import write_outputs as write_outputs
from flagmega.export.ggml_weights import SAMPLE as SAMPLE
from flagmega.export.ggml_weights import GgufFile as GgufFile
from flagmega.export.ggml_weights import coalesce_declared as coalesce_declared
from flagmega.export.ggml_weights import declared_names as declared_names
from flagmega.export.ggml_weights import file_crc as file_crc
from flagmega.export.ggml_weights import name_entries as name_entries
from flagmega.export.ggml_weights import rdata_entries as rdata_entries
from flagmega.export.ggml_weights import rdata_identity as rdata_identity
from flagmega.export.ggml_weights import read_chunks as read_chunks
from flagmega.export.ggml_weights import sample_crc as sample_crc

if __name__ == "__main__":
    main()
