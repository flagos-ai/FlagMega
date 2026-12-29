# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Manifest and asset contract for compiled speculative drafter artifacts in a serve bundle."""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from flagmega.artifacts.core.manifest import hash_file
from flagmega.artifacts.core.registry import ServeAssetPlugin, ServeAssetRegistry
from flagmega.errors import ArtifactError

_COMPILED_DIR = "assets/speculative"
_TARGET_HEAD_REL = f"{_COMPILED_DIR}/target_head.safetensors"
_VOCAB_REL = f"{_COMPILED_DIR}/draft_vocab.txt"
_SELECTOR_CODEBOOKS_REL = f"{_COMPILED_DIR}/selector_codebooks.safetensors"


def is_compiled_dflash2_artifact(path: str | Path) -> bool:
    """Return True when ``path`` contains compiled ``commit`` and ``draft`` artifacts."""
    root = Path(path)
    return (root / "commit" / "artifact.json").is_file() and (root / "draft" / "artifact.json").is_file()


def speculative_files(manifest: Mapping[str, Any]) -> tuple[str, ...]:
    """Validate a declared speculative provider and return the files its loader requires."""
    if "speculative_decoding" not in manifest:
        return ()
    descriptor = manifest["speculative_decoding"]
    if not isinstance(descriptor, Mapping) or descriptor.get("method") != "dflash2":
        raise ArtifactError("Invalid serve artifact speculative decoding descriptor.")
    if "artifact_dir" not in descriptor:
        raise ArtifactError("Serve artifact speculative decoding requires a compiled 'artifact_dir' descriptor.")
    prefix = str(descriptor["artifact_dir"]).rstrip("/")
    required = [
        f"{prefix}/commit/artifact.json",
        f"{prefix}/draft/artifact.json",
        str(descriptor.get("target_head", "")),
    ]
    if "vocab" in descriptor:
        required.append(str(descriptor["vocab"]))
    if "selector_codebooks" in descriptor:
        required.append(str(descriptor["selector_codebooks"]))
    verified_files = manifest.get("files", {})
    if not all(rel and rel in verified_files for rel in required):
        raise ArtifactError("Serve artifact speculative decoding requires all assets in its verified files table.")
    if manifest.get("codegen_backend") != "triton":
        raise ArtifactError("The DFlash2 serve provider requires the Triton codegen backend.")
    verify_buckets = [bucket for bucket in manifest.get("buckets", ()) if bucket.get("role") == "speculative_verify"]
    if len(verify_buckets) != 1:
        raise ArtifactError("The DFlash2 serve provider requires one speculative verification bucket.")
    metadata = verify_buckets[0]["serve_ir"]["metadata"]
    if not metadata.get("dflash_tap_layers") or not metadata.get("dflash_head_key"):
        raise ArtifactError("The DFlash2 verification bucket must declare its tap layers and target head.")
    bundled = sorted(
        rel for rel in verified_files
        if rel == descriptor.get("target_head")
        or rel == descriptor.get("vocab")
        or rel == descriptor.get("selector_codebooks")
        or rel.startswith(f"{prefix}/commit/")
        or rel.startswith(f"{prefix}/draft/")
    )
    return tuple(bundled)


def _copy_compiled_subartifact(src_dir: Path, dst_dir: Path, root: Path, files: dict[str, Any]) -> None:
    for item in sorted(src_dir.rglob("*")):
        if not item.is_file():
            continue
        rel_sub = item.relative_to(src_dir)
        dest = dst_dir / rel_sub
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(item, dest)
        rel_root = dest.relative_to(root).as_posix()
        files[rel_root] = {"nbytes": dest.stat().st_size, "sha256": hash_file(dest)}


def add_dflash2_assets(
    root: Path,
    manifest: dict[str, Any],
    metadata: Mapping[str, Any],
    compiled_drafter_dir: Path,
    vocab: Path | None = None,
) -> None:
    """Package compiled DFlash2 ``commit/`` + ``draft/`` artifacts and the target LM head."""
    import torch
    from safetensors.torch import save_file

    from flagmega.io.checkpoint_storage import SafetensorsStorage

    if not is_compiled_dflash2_artifact(compiled_drafter_dir):
        raise ArtifactError(
            f"DFlash2 export requires compiled 'commit/' and 'draft/' artifacts under {compiled_drafter_dir}."
        )
    files = manifest["files"]
    head_key, target_ckpt = metadata.get("dflash_head_key"), metadata.get("checkpoint_path")
    if not head_key or not target_ckpt:
        raise ArtifactError("DFlash2 export requires the compiled artifact's target safetensors checkpoint.")
    head = SafetensorsStorage(target_ckpt).load_tensor(head_key)
    if head.dtype != torch.bfloat16 or tuple(head.shape) != (metadata["vocab_size"], metadata["hidden_size"]):
        raise ArtifactError("DFlash2 export requires the target's BF16 vocabulary-by-hidden LM head.")

    compiled_root = root / _COMPILED_DIR
    compiled_root.mkdir(parents=True, exist_ok=True)
    _copy_compiled_subartifact(compiled_drafter_dir / "commit", compiled_root / "commit", root, files)
    _copy_compiled_subartifact(compiled_drafter_dir / "draft", compiled_root / "draft", root, files)

    head_dest = root / _TARGET_HEAD_REL
    save_file({head_key: head.contiguous()}, str(head_dest))
    files[_TARGET_HEAD_REL] = {"nbytes": head_dest.stat().st_size, "sha256": hash_file(head_dest)}

    descriptor: dict[str, Any] = {
        "method": "dflash2",
        "artifact_dir": _COMPILED_DIR,
        "target_head": _TARGET_HEAD_REL,
    }

    vocab_source = vocab if vocab is not None and vocab.is_file() else (compiled_drafter_dir / "draft_vocab.txt")
    if vocab_source.is_file():
        vocab_dest = root / _VOCAB_REL
        shutil.copyfile(vocab_source, vocab_dest)
        files[_VOCAB_REL] = {"nbytes": vocab_dest.stat().st_size, "sha256": hash_file(vocab_dest)}
        descriptor["vocab"] = _VOCAB_REL

    codebook_src = compiled_drafter_dir / "selector_codebooks.safetensors"
    if codebook_src.is_file():
        codebook_dest = root / _SELECTOR_CODEBOOKS_REL
        shutil.copyfile(codebook_src, codebook_dest)
        files[_SELECTOR_CODEBOOKS_REL] = {"nbytes": codebook_dest.stat().st_size, "sha256": hash_file(codebook_dest)}
        descriptor["selector_codebooks"] = _SELECTOR_CODEBOOKS_REL

    manifest["speculative_decoding"] = descriptor
    speculative_files(manifest)


def _prepare_dflash2_sources(
    checkpoint: Path | None,
    vocab: Path | None,
    dst_root: Path,
    source_manifest: Mapping[str, Any],
    anchor_module: Any,
    package: Any,
    assert_disjoint: Any,
) -> tuple[Path, Path | None] | None:
    if checkpoint is None:
        return None
    if (
        source_manifest.get("codegen_backend") != "triton"
        or package is None
        or not any(bucket.manifest.get("role") == "speculative_verify" for bucket in package.buckets)
    ):
        raise ArtifactError("DFlash2 export requires a compiled Triton speculative verification artifact.")
    resolved_checkpoint = checkpoint.resolve()
    resolved_vocab = vocab.resolve() if vocab is not None else (resolved_checkpoint / "draft_vocab.txt").resolve()
    sources = [resolved_checkpoint]
    if resolved_vocab.is_file():
        sources.append(resolved_vocab)
    else:
        resolved_vocab = None
    if target_checkpoint := anchor_module.metadata.get("checkpoint_path"):
        sources.append(Path(target_checkpoint))
    assert_disjoint(dst_root, sources)
    return resolved_checkpoint, resolved_vocab


DFLASH2_SERVE_ASSET_PLUGIN = ServeAssetPlugin(
    name="dflash2",
    required_files=speculative_files,
    attach_assets=add_dflash2_assets,
    prepare_sources=_prepare_dflash2_sources,
)


def register_serve_assets(registry: ServeAssetRegistry) -> None:
    registry.register(DFLASH2_SERVE_ASSET_PLUGIN)


__all__ = [
    "DFLASH2_SERVE_ASSET_PLUGIN",
    "add_dflash2_assets",
    "is_compiled_dflash2_artifact",
    "register_serve_assets",
    "speculative_files",
]
