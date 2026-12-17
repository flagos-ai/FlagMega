# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Semantic versions for the evaluator and readonly writer used by reuse proofs."""
from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

MATERIALIZATION_CONTRACT_SCHEMA: Final[str] = "flagmega.materialization-contract/v2"
MATERIALIZATION_WRITER_VERSION: Final[str] = "rdata.writer/v2-uint8"

# Bump these versions when the mathematical or byte encoding behavior changes.
MATERIALIZATION_OP_VERSIONS: Final[Mapping[str, str]] = {
    "builtin.weight": "builtin.weight/v1",
    "builtin.splat_const": "builtin.splat_const/v1",
    "distributed.sharded_view": "distributed.sharded_view/v1",
    "distributed.boxing": "distributed.boxing/v1",
    "math.vectorized_binary": "math.vectorized_binary/v1",
    "tensors.bitcast": "tensors.bitcast/v1",
    "tensors.pack": "tensors.pack/v1",
}
MATERIALIZATION_SCALAR_DTYPES: Final[tuple[str, ...]] = (
    "bool", "uint8", "int32", "int64", "float16", "bfloat16", "float32", "float64",
)


@dataclass(frozen=True)
class AuditedLegacyV1Contract:
    commit: str
    byteorder: str
    forbidden_scalar_dtypes: frozenset[str]
    raw_contract: Mapping[str, object]


@dataclass(frozen=True)
class MaterializationContract:
    schema: str
    byteorder: str
    writer_version: str
    op_versions: Mapping[str, str]
    supported_scalar_dtypes: tuple[str, ...]

    def to_data(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "byteorder": self.byteorder,
            "writer_version": self.writer_version,
            "op_versions": dict(sorted(self.op_versions.items())),
            "supported_scalar_dtypes": list(self.supported_scalar_dtypes),
        }

    def digest(self) -> str:
        return _digest(self.to_data())


def _digest(data: Mapping[str, object]) -> str:
    payload = json.dumps(dict(data), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def current_materialization_contract() -> MaterializationContract:
    return MaterializationContract(
        schema=MATERIALIZATION_CONTRACT_SCHEMA,
        byteorder=sys.byteorder,
        writer_version=MATERIALIZATION_WRITER_VERSION,
        op_versions=dict(MATERIALIZATION_OP_VERSIONS),
        supported_scalar_dtypes=MATERIALIZATION_SCALAR_DTYPES,
    )


_AUDITED_V1: dict[str, tuple[AuditedLegacyV1Contract, str]] = {}


def register_legacy_v1_contract_equivalence(contract: AuditedLegacyV1Contract) -> None:
    """Register an audited pin for the current semantic version."""
    _register_equivalence(contract, current_materialization_contract().digest())


def _register_equivalence(contract: AuditedLegacyV1Contract, equivalent_digest: str) -> None:
    # Keep an immutable copy of the registration after hashing the input.
    raw = dict(contract.raw_contract)
    digest = _digest(raw)
    for field in ("files", "writer_functions"):
        raw[field] = MappingProxyType(dict(raw[field]))
    audited = AuditedLegacyV1Contract(
        contract.commit, contract.byteorder, frozenset(contract.forbidden_scalar_dtypes), MappingProxyType(raw),
    )
    if digest in _AUDITED_V1:
        raise ValueError(f"Legacy materialization contract {digest} is already registered.")
    _AUDITED_V1[digest] = (audited, equivalent_digest)


def match_audited_legacy_v1_contract(raw: Mapping[str, object]) -> AuditedLegacyV1Contract | None:
    try:
        entry = _AUDITED_V1.get(_digest(raw))
    except (TypeError, ValueError):
        return None
    if entry is None:
        return None
    audited, equivalent_digest = entry
    if raw == audited.raw_contract and equivalent_digest == current_materialization_contract().digest():
        return audited
    return None


# A change to the semantic contract requires a fresh audit before this pin can
# be accepted against a new digest.
_register_equivalence(
    AuditedLegacyV1Contract(
        commit="f530fa8a2dccc845a49f179b15b52d555e53ab10",
        byteorder="little",
        forbidden_scalar_dtypes=frozenset({"uint8"}),
        raw_contract={
            "byteorder": "little",
            "files": {
                "evaluator/numpy_backend.py": "620d51bf3ed6767226f2559b6b94c13cde5ed27c04c971364d12f59b43a3e6ee",
                "evaluator/recipe_scope.py": "46facfa01d7caa2c3184cb1a3db0eeacd2f272dd7f381d96c109fd8f6a23e620",
                "evaluator/torch_backend.py": "3c0dc67523de42f306e48100989d20478be4c802eca15188b69e3e7a3753261c",
                "evaluator/context.py": "dc24a2bd41e7fe036bd6bcd3f9dc8eb8ca3886f4562021e7f9f25619d561e0f0",
                "ir/ops/core.py": "059b47052944ecbf3a0c417832eb9b4c7a66bcfe85af05c455e5ee780bcf9c79",
                "ir/distributed_inference.py": "88a4b58daba5eecf9003de30bc5df38f8d5bde8ae483abed6b37d6e3896e3720",
                "ir/distributed_type.py": "e54fa1fdabd391d7dfe54ffd1bccda83cf9a2361ea6f8dba62fe077b1d723d07",
                "ir/ops/builtin/weight.py": "e29c07ce7fdc51856495038b720411ce9f4a24bcd1c7fc10d24e810db303dd42",
                "ir/ops/builtin/splat_const.py": "0bc836126c7510bee9d772006ad9b9a7ecc945e2522063495360fc08734a3728",
                "ir/ops/distributed/sharded_view.py": (
                    "1181de15695904cd08874cce808e779d210e7ac38f9f36798eca25391b2a7c9d"
                ),
                "ir/ops/distributed/boxing.py": "eaeae95e9a9f4ab389b4fca8ba080a0502fec09e806a4a7c2c756a981576f054",
                "ir/ops/math/vectorized_binary.py": "5cd23bcd6529a4252eb87d7fb1e0bb364d05983dc8195249f68e50d3a46836ef",
                "ir/ops/tensors/bitcast.py": "aad67cf50d4e789dcbbb805ca80dc9220e0725373eec0595f0e1747ae29260b8",
                "ir/ops/tensors/pack.py": "070cf3ed4b6c8048449a695653cc7c9f5b4018eee104af6c391cf6d7f187fb6b",
            },
            "writer_functions": {
                "_write_chip_sharded_buffer": "40006ff1da51dd33b7749cf4a412acb6135042ae08ab18958428008ab84b6d13",
                "_extract_local_shard": "7e00eca10cdc6e25a44ae11be37ddf2fd652deb1224c56b6a680c1db9c6782d9",
                "_as_numpy_array": "cefe0707075875b4423be8aba3b44e5a59b51c5f799d25c6f88bb7045ea3765a",
                "_range_numpy_array": "023a9c410c0caa35454bb512a26fde05f4fa8b677dc6f50ed87cbe7ee60c6a28",
                "_write_rdata_entry": "de68ee499930b30a3987c6f3fd865b806de556adfc8e0fdf6fbe90af677597d0",
                "_write_rdata_range": "670b9beaae7fb808d98c4c96b8c8f390cd0de0d1b2f2a0cf7ec7fb46f9dfcd75",
                "_tensor_buffer": "ef4e0d3c153cc48e75822a200b48814e728ded07cb63c87e0f042e6db2157e18",
            },
        },
    ),
    equivalent_digest="a93664f1c1c666c3a62f1da9161fe1c62f34b6fd6cb9c35795294399e8528b6b",
)
