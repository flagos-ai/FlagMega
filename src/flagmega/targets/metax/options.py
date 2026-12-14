# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Typed C550 recipe and its persisted ordinary-kernel contract."""
from __future__ import annotations

from dataclasses import dataclass, replace

from flagmega.errors import IRVerificationError, StageError

_DENSE_BASE_ID = "tir.dense_matmul.packed_k_major_gemv_tn64_bk256"
_DENSE_BK64_ID = "tir.dense_matmul.packed_k_major_gemv_tn64_bk64"

_GLU_BASE_ID = "tir.dense_matmul_glu.packed_k_major_gemv_tn16"
_GLU_TN64_ID = "tir.dense_matmul_glu.packed_k_major_gemv_tn64_bk128"

_ALLOWED_DENSE_BLOCK_K = frozenset({64})
_ALLOWED_GLU_TILE_N = frozenset({64})


# Keep the proven checkpoint keys; neither preset nor mode is new IR metadata.
FAST_FLAGS = (
    'metax_block_local_regions',
    'metax_sparse_owner_grid',
    'metax_separate_cache_writers',
    'metax_wide_dense_tasks',
    'metax_rematerialize_scalar',
    'metax_compact_ordinary_regions',
    'metax_cross_frame_scalar',
)
REGIONS_FLAG = 'metax_no_graph_regions'
_RETIRED_FLAGS = (
    'metax_attention_index_width',
    'metax_attention_single_tile',
    'metax_block_value_forwarding',
    'metax_periodic_frame',
    'metax_single_scalar_worker',
)


def reject_retired_metadata(metadata, *, error=IRVerificationError):
    """Reject unsupported legacy overrides wherever C550 IR is consumed."""
    from flagmega.codegen.triton.programs.metax_dense_tasks import task_count

    task_count(metadata, error=error)
    for name in _RETIRED_FLAGS:
        if name in metadata and metadata[name] is not False:
            raise error(f"Retired C550 experiment {name!r} is not supported.")
    name = 'metax_glu_row_tasks'
    tasks = metadata.get(name)
    if tasks is not None and not (type(tasks) is int and tasks in (0, 1)):
        raise error(f"Retired C550 experiment {name!r} is not bitwise qualified.")


@dataclass(frozen=True)
class MetaxC550Options:
    """Enable the proved strict ordinary recipe, with one host execution mode.

    Omit ``CompileOptions.target_options`` to request the stock C550 target.
    A prebound artifact includes a verified noncapture-only host region plan.
    """

    preset: str = 'ordinary-fast'
    mode: str = 'graph'

    def __post_init__(self):
        if type(self.preset) is not str or self.preset != 'ordinary-fast':
            raise ValueError("C550 preset must be 'ordinary-fast'.")
        if type(self.mode) is not str or self.mode not in ('graph', 'prebound'):
            raise ValueError("C550 mode must be 'graph' or 'prebound'.")

    @property
    def requires_regions(self):
        return self.mode == 'prebound'

    def verify_strict(self, module):
        if module.metadata.get('floating_point_contract') != 'strict':
            raise StageError("C550 ordinary-fast requires strict floating_point_contract in the input IR.",
                             stage=module.stage)


def parse_cli_options(preset, mode):
    if preset is None:
        if mode is not None:
            raise ValueError('--launch-mode requires --preset ordinary-fast.')
        return None
    return MetaxC550Options(preset=preset, mode='graph' if mode is None else mode)


@dataclass(frozen=True)
class MetaxC550TilePreferences:
    """Immutable opt-in tile preferences for MetaX C550 ordinary kernels.

    All fields default to ``None`` (stock C550 ordinary behavior).
    """

    dense_packed_gemv_block_k: int | None = None
    glu_packed_gemv_tile_n: int | None = None

    def __post_init__(self) -> None:
        if self.dense_packed_gemv_block_k is not None:
            if (
                type(self.dense_packed_gemv_block_k) is not int
                or self.dense_packed_gemv_block_k not in _ALLOWED_DENSE_BLOCK_K
            ):
                raise ValueError(
                    f"Unsupported dense_packed_gemv_block_k={self.dense_packed_gemv_block_k!r}; "
                    f"allowed: {sorted(_ALLOWED_DENSE_BLOCK_K)}."
                )
        if self.glu_packed_gemv_tile_n is not None:
            if (
                type(self.glu_packed_gemv_tile_n) is not int
                or self.glu_packed_gemv_tile_n not in _ALLOWED_GLU_TILE_N
            ):
                raise ValueError(
                    f"Unsupported glu_packed_gemv_tile_n={self.glu_packed_gemv_tile_n!r}; "
                    f"allowed: {sorted(_ALLOWED_GLU_TILE_N)}."
                )

    @property
    def active(self) -> bool:
        return (
            self.dense_packed_gemv_block_k is not None
            or self.glu_packed_gemv_tile_n is not None
        )

    @property
    def identity_suffix(self) -> str:
        parts = []
        if self.dense_packed_gemv_block_k is not None:
            parts.append(f"dense_bk{self.dense_packed_gemv_block_k}")
        if self.glu_packed_gemv_tile_n is not None:
            parts.append(f"glu_tn{self.glu_packed_gemv_tile_n}")
        return "+".join(parts)

    def to_data(self) -> dict[str, object]:
        return {
            "schema": "flagmega.metax-c550-tile-preferences/v1",
            "dense_packed_gemv_block_k": self.dense_packed_gemv_block_k,
            "glu_packed_gemv_tile_n": self.glu_packed_gemv_tile_n,
        }


def apply_metax_c550_tile_preferences(
    model,
    preferences: MetaxC550TilePreferences | None,
):
    """Return a derived TritonImplementationModel with distinct IDs for opt-in tiles.

    Stock implementations remain intact and unmodified; each enabled preference
    appends a reviewed variant with a distinct implementation ID matching its
    actual ``(tile_n, block_k)`` parameters and promotes it in ``preferences``.
    """
    if preferences is None:
        return model
    if not isinstance(preferences, MetaxC550TilePreferences):
        raise TypeError("tile_preferences must be a MetaxC550TilePreferences instance or None.")
    if not preferences.active:
        return model

    impls = list(model.implementations)
    by_id = {impl.id: impl for impl in impls}
    prefs = {family: list(order) for family, order in model.preferences.items()}

    if preferences.dense_packed_gemv_block_k == 64:
        base = by_id.get(_DENSE_BASE_ID)
        if base is None:
            raise IRVerificationError(f"Base C550 dense GEMV implementation {_DENSE_BASE_ID!r} missing.")
        if _DENSE_BK64_ID not in by_id:
            derived = replace(
                base,
                id=_DENSE_BK64_ID,
                parameters={**base.parameters, "block_k": 64},
            )
            impls.append(derived)
            by_id[_DENSE_BK64_ID] = derived
        order = prefs.setdefault("dense_matmul", [])
        if _DENSE_BK64_ID in order:
            order.remove(_DENSE_BK64_ID)
        order.insert(0, _DENSE_BK64_ID)

    if preferences.glu_packed_gemv_tile_n == 64:
        base = by_id.get(_GLU_BASE_ID)
        if base is None:
            raise IRVerificationError(f"Base C550 GLU GEMV implementation {_GLU_BASE_ID!r} missing.")
        if _GLU_TN64_ID not in by_id:
            derived = replace(
                base,
                id=_GLU_TN64_ID,
                parameters={**base.parameters, "tile_n": 64},
            )
            impls.append(derived)
            by_id[_GLU_TN64_ID] = derived
        order = prefs.setdefault("dense_matmul_glu", [])
        if _GLU_TN64_ID in order:
            order.remove(_GLU_TN64_ID)
        order.insert(0, _GLU_TN64_ID)

    return replace(
        model,
        name=f"{model.name}+{preferences.identity_suffix}",
        implementations=tuple(impls),
        preferences={family: tuple(order) for family, order in prefs.items()},
    )
