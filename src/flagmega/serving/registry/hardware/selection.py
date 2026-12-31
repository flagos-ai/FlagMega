# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Choose compatible artifacts for the resolved hardware profile."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from flagmega.errors import ArtifactError
from flagmega.serving.registry.hardware.catalog import (
    HardwareProfile,
    _compact_token,
    canonicalize_hardware_id,
    known_hardware_models,
    normalize_token,
)


def _variant_hardware_tokens(variant: Mapping[str, Any]) -> tuple[set[str], set[str]]:
    hw_tokens: set[str] = set()
    for raw in variant.get("hardware", ()) or ():
        if isinstance(raw, str) and raw.strip():
            canonical = canonicalize_hardware_id(raw)
            for item in (raw, canonical) if canonical else (raw,):
                hw_tokens.add(normalize_token(item))
                hw_tokens.add(_compact_token(item))
    target_tokens: set[str] = set()
    raw_target = variant.get("target")
    if isinstance(raw_target, str) and raw_target.strip():
        target_tokens.add(normalize_token(raw_target))
        target_tokens.add(_compact_token(raw_target))
    return hw_tokens, target_tokens

def _fits_vram(variant: Mapping[str, Any], profile: HardwareProfile) -> bool:
    min_vram_gb = variant.get("min_vram_gb")
    if min_vram_gb is None or profile.vram_bytes is None:
        return True
    try:
        required_bytes = float(min_vram_gb) * (1024 ** 3)
    except (TypeError, ValueError):
        return True
    return profile.vram_bytes >= required_bytes * 0.95

def _score_variant(variant: Mapping[str, Any], profile: HardwareProfile) -> tuple[int, int] | None:
    """Require an exact hardware card-model match (never fall back to architecture-only or another card)."""
    hw_tokens, target_tokens = _variant_hardware_tokens(variant)
    variant_id = normalize_token(str(variant.get("id", "")))
    profile_keys = profile.match_keys()
    profile_target = normalize_token(profile.target)
    profile_hw = normalize_token(profile.hardware)

    # Reject explicit target mismatch when the variant declares a target.
    if target_tokens and profile_target and profile_target not in target_tokens:
        return None

    vram_bonus = 1 if _fits_vram(variant, profile) else 0
    if profile_hw and (profile_hw in hw_tokens or _compact_token(profile_hw) in hw_tokens):
        return (400, vram_bonus)
    for key in profile_keys:
        if key in hw_tokens or _compact_token(key) in hw_tokens:
            return (350, vram_bonus)
        if not hw_tokens and key and key == variant_id:
            return (300, vram_bonus)
    return None

def select_matching_variant(
    variants: Sequence[Mapping[str, Any]],
    profile: HardwareProfile,
    *,
    variant_hint: str | None = None,
) -> Mapping[str, Any]:
    """Select an artifact variant matching the exact hardware card model."""
    if not variants:
        raise ArtifactError("No FlagMega artifact variants were found in the repository.")
    if profile.vendor == "cpu":
        raise ArtifactError(
            "No accelerator was detected (resolved hardware is 'cpu'). "
            f"Pass --hardware <card-model> explicitly (for example: {', '.join(known_hardware_models()[:5])})."
        )

    candidates: Sequence[Mapping[str, Any]] = variants
    if variant_hint:
        norm_hint = normalize_token(variant_hint)
        compact_hint = _compact_token(variant_hint)
        exact = [
            item for item in variants
            if normalize_token(str(item.get("id", ""))) == norm_hint
            or _compact_token(str(item.get("id", ""))) == compact_hint
        ]
        if exact:
            chosen = exact[0]
            if _score_variant(chosen, profile) is None:
                raise ArtifactError(
                    f"Requested variant {variant_hint!r} (hardware={list(chosen.get('hardware', ()) or ())}, "
                    f"target={chosen.get('target')!r}) does not match hardware card model {profile.hardware!r}. "
                    "Pass --hardware explicitly if you intend to pull for a different card model."
                )
            return chosen
        filtered = [
            item for item in variants
            if norm_hint in normalize_token(str(item.get("id", "")))
            or norm_hint == normalize_token(str(item.get("quantization", "")))
            or norm_hint in _variant_hardware_tokens(item)[0]
        ]
        if filtered:
            candidates = filtered
        else:
            available_ids = ", ".join(str(item.get("id", "?")) for item in variants)
            raise ArtifactError(
                f"Requested variant {variant_hint!r} was not found. Available variants: {available_ids}."
            )

    scored: list[tuple[tuple[int, int], int, Mapping[str, Any]]] = []
    for index, variant in enumerate(candidates):
        score = _score_variant(variant, profile)
        if score is not None:
            scored.append((score, -index, variant))

    if scored:
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return scored[0][2]

    available = ", ".join(
        f"{item.get('id', '?')} (hardware={list(item.get('hardware', ()) or ())}, "
        f"target={item.get('target', 'unknown')})"
        for item in variants
    )
    raise ArtifactError(
        f"No FlagMega artifact variant matches exact hardware card model {profile.hardware!r}. "
        f"Available variants: {available}."
    )
