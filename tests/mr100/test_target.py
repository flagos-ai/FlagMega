# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MR100 target identity survives compiler configuration changes."""

from flagmega.ir import Placement
from flagmega.targets import get_target


def test_mr100_target_and_machine_identity():
    target = get_target("iluvatar-mr100")
    placed = target.with_placement(Placement((1,), "x", "b"))
    for current in (target, placed, placed.with_config(placed.machine.config)):
        assert current.name == current.machine.name == "iluvatar-mr100"
        capability = current.machine.capability
        assert capability.to_data()["schema"] == "flagmega.iluvatar-mr100-capability/v1"
        assert type(capability).from_data(capability.to_data()) == capability
        assert current.machine.capability.warp_size == 64
        assert current.machine.capability.compute_capability == (7, 1)
    assert get_target("iluvatar-bi-v150").machine.name == "iluvatar-bi-v150"


def test_mr100_stages_only_referenced_bf16_gguf_spans(tmp_path):
    from types import SimpleNamespace

    from flagmega.artifacts.host_staging import pack_host_staging
    from flagmega.ir import tensor_type

    source = tmp_path / "model.gguf"
    data = bytes(range(32))
    source.write_bytes(b"prefix" + data + b"unrelated device weights")
    entry = SimpleNamespace(
        parameters=("token", "gdn", "paged", "index", "rows", "history"),
        outputs=("logits", "next", "gdn", "paged", "index", "history"),
    )
    module = SimpleNamespace(
        entry="main", function_map={"main": entry},
        node_map={
            "logits": SimpleNamespace(type=tensor_type("float32", (1, 16))),
            "rows": SimpleNamespace(type=tensor_type("bfloat16", (1, 4))),
            "history": SimpleNamespace(type=tensor_type("float32", (1, 4))),
        },
        metadata={"target": "iluvatar-mr100", "host_staging_tables": {
            "vocab_size": 16, "eos_token_id": 0, "ngram_size": 3, "ngram_heads": 2, "heads_per_ngram": 1,
            "sources": [{"path": str(source)}],
            "tables": [{
                "multipliers": [2**63 - 1, 3, 9], "sizes": [4, 4], "offsets": [0, 4],
                "host_dtype": "bfloat16", "host_shape": [1, 4], "row_bytes": 4,
                "shards": [{"source": 0, "offset": 6, "nbytes": len(data), "row_end": 8}],
            }],
        }},
    )
    descriptor, _ = pack_host_staging(module, None, tmp_path)
    assert (tmp_path / descriptor["sources"][0]["path"]).read_bytes() == data
    assert descriptor["tables"][0]["shards"][0]["offset"] == 0


def test_mr100_rejects_another_card_with_matching_compute_capability():
    from types import SimpleNamespace

    import pytest

    from flagmega.errors import RuntimeContractError
    from flagmega.runtime.hal.iluvatar.hal import IluvatarDeviceHal

    props = SimpleNamespace(name="Iluvatar MR-V100")
    cuda = SimpleNamespace(
        is_available=lambda: True,
        get_device_capability=lambda device: (7, 1),
        get_device_properties=lambda device: props,
    )
    torch = SimpleNamespace(corex=True, device=str, cuda=cuda)
    hal = IluvatarDeviceHal()
    hal.validate_device(torch, "cuda:0", "iluvatar-mr100")
    props.name = "Iluvatar BI-V150"
    with pytest.raises(RuntimeContractError, match="requires an MR100"):
        hal.validate_device(torch, "cuda:0", "iluvatar-mr100")
