# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from safetensors.torch import save_file

from flagmega.artifacts.host_staging import pack_host_staging, verify_host_staging, verify_host_staging_abi
from flagmega.errors import ArtifactError
from flagmega.io.checkpoint_storage import SafetensorsStorage
from flagmega.ir import DType, F, IRBuilder, RefType, tensor_type
from flagmega.ir.functional import construction_scope
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig


@pytest.mark.parametrize("has_index", [False, True])
def test_pack_embedding_without_ple(tmp_path, has_index):
    embedding_file = tmp_path / "embedding.safetensors"
    save_file({"embed": torch.zeros(8, 8, dtype=torch.bfloat16)}, embedding_file)
    checkpoint = SafetensorsStorage(embedding_file)
    span = checkpoint.tensor_byte_range("embed")
    index = 4 if has_index else 3
    builder = IRBuilder(dialect="high_level", stage="imported", metadata={
        "has_qsa_index": has_index,
        "host_token_embedding": {"width": 8, "padding_idx": None},
        "host_staging_tables": {
            "vocab_size": 8,
            "eos_token_id": 0,
            "tables": [],
            "sources": [{"path": str(span.path)}],
            "token_embedding": {
                "host_shape": [1, 8], "padding_idx": None, "source": 0,
                "offset": span.offset, "nbytes": span.nbytes, "rows_parameter_index": index,
            },
        },
    })
    ids = builder.var("ids", tensor_type("int32", (1,)), id="ids")
    gdn_type = RefType("gdn", (("convolution", tensor_type("float32", (1,))),
                              ("recurrent", tensor_type("float32", (1,)))))
    gdn = builder.var("gdn", gdn_type, id="gdn")
    cache_type = PagedAttentionStateConfig(1, 1, 16).ref_type
    paged = builder.var("paged", cache_type, id="paged")
    caches = [paged, builder.var("index", cache_type, id="index")] if has_index else [paged]
    rows = builder.var("token_embedding_row", tensor_type("bfloat16", (1, 8)), id="token_embedding_row")
    with construction_scope(builder):
        logits = F.tensors.cast(rows, DType.FLOAT32, name="logits")
    builder.function("main", [ids, gdn, *caches, rows], [logits, ids, gdn, *caches])
    module = builder.build(entry="main")
    artifact = tmp_path / "artifact"
    descriptor, sections = pack_host_staging(module, checkpoint, artifact)
    assert descriptor["tables"] == []
    assert descriptor["ngram_size"] == descriptor["ngram_heads"] == descriptor["heads_per_ngram"] == 0
    assert descriptor["token_embedding"]["rows_parameter_index"] == index
    verify_host_staging(artifact, descriptor, {section.name: section for section in sections})
    descriptor["token_embedding"]["rows_parameter_index"] = 7 - index
    with pytest.raises(ArtifactError, match="embedding index"):
        verify_host_staging_abi(module, descriptor)
