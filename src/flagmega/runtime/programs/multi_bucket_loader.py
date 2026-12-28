# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Package loader for multi-bucket artifacts with pluggable specializations."""

from __future__ import annotations

from collections.abc import Callable

from flagmega.artifacts.core.types import VerifiedMultiBucketPackage
from flagmega.errors import ArtifactError
from flagmega.runtime.core.registry import register_package_loader
from flagmega.runtime.programs.extension import shared_extension_manifest_entries
from flagmega.runtime.programs.multi_bucket_runtime import MultiBucketCallGraphRuntime

MultiBucketPredicate = Callable[[dict[str, object], object], bool]
MultiBucketLoader = Callable[..., object]

_SPECIALIZATIONS: list[tuple[MultiBucketPredicate, MultiBucketLoader]] = []


def register_multi_bucket_specialization(
    predicate: MultiBucketPredicate,
    loader: MultiBucketLoader,
) -> None:
    entry = (predicate, loader)
    if entry not in _SPECIALIZATIONS:
        _SPECIALIZATIONS.append(entry)


def load_multi_bucket_package(
    artifact,
    manifest,
    module,
    package,
    packages,
    resolve_hal,
    *,
    create_runtime,
    device=None,
    shared_rdata=None,
    diagnostic_resources=None,
    frozen_native=None,
    trust_verified: bool = False,
):
    if any(value is not None for value in (shared_rdata, diagnostic_resources, frozen_native)):
        raise ArtifactError("Multi-bucket artifacts own their shared pools and program contracts.")
    for predicate, specialized_loader in _SPECIALIZATIONS:
        if predicate(manifest, package):
            return specialized_loader(
                artifact, manifest, module, package, packages, resolve_hal,
                create_runtime=create_runtime, device=device, trust_verified=trust_verified,
            )
    from flagmega.runtime.backends.triton.precompiled import artifact_semantic_hash_of

    shared = {"rdata": manifest["shared_readonly"], **shared_extension_manifest_entries(manifest)}
    root_hash = artifact_semantic_hash_of(manifest)
    children = tuple(
        (
            bucket.spec,
            create_runtime(
                artifact,
                {**bucket.manifest, **shared},
                bucket.module,
                bucket.package,
                packages,
                resolve_hal,
                multi_bucket=True,
                trust_verified=trust_verified,
                root_semantic_hash=root_hash,
            ),
        )
        for bucket in package.buckets
    )
    result = MultiBucketCallGraphRuntime(artifact, manifest, module, package.abi, children)
    if trust_verified:
        result._trust_verified = True
    return result.load(device) if device is not None else result


def register_multi_bucket_loader() -> None:
    register_package_loader(VerifiedMultiBucketPackage, load_multi_bucket_package)


__all__ = [
    "load_multi_bucket_package",
    "register_multi_bucket_loader",
    "register_multi_bucket_specialization",
]
