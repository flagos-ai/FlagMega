# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Mr100 contracts."""

from __future__ import annotations

import ctypes
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from flagmega.contracts import legacy_decode

from .mr100_adapters.batched_decode import MR100BatchedDecodeRunner as MR100BatchedDecodeRunner

if TYPE_CHECKING:
    from .mr100_attention import NativeAttentionStats
    from .mr100_groups import Mr100ExtraGroups, NativeExtraGroupsStats
    from .mr100_hc import HcDecodeLibrary, NativeHcDecodeStats
    from .mr100_qsa import NativeQsaDecodeStats, QsaDecodeLibrary

_EXPECTED_SCHEMA = "flagmega.kernel-programs/v6-structured"
_EXPECTED_PLATFORM = "iluvatar-mr100"
_EXPECTED_DEVICE_PREFIX = "Iluvatar MR-V100"
_EXPECTED_KERNEL_COUNT = 3049
_PREFILL_TOKENS = 2048

_RDATA_ROOT_INDEX = 18
_WORKSPACE_ROOT_INDEX = 19
_TOKENS_ROOT_INDEX = 22

_SCRATCH_ELEMENTS = 1 << 20
_LINEAR_BASE_BYTES = 32768
_QSA_BASE_BYTES = 131072
_QSA_WEIGHTS_BASE = 2680345856
_QSA_WEIGHTS_STRIDE = 2151126784
_QSA_WORKSPACE_FRAME = 49408

_LINEAR_LAYERS = frozenset(range(0, 146, 5))
_QSA_LAYERS = frozenset(range(150, 170, 2))
_MIN_OFFSET_TABLE_LEN = 150

_BF16_BYTES = 2
_FP32_BYTES = 4
_INT64_BYTES = 8

_MOE_EXPANDED_TOKENS = 16384
_MOE_HIDDEN = 2048
_MOE_INTERMEDIATE = 512
_MOE_IDS_COL = 14848
_MOE_RAW_X_COL = 57344
_MOE_WEIGHT_BYTES = 256 * (_MOE_HIDDEN * _MOE_INTERMEDIATE // 32) * 18
_MOE_IDS_BYTES = _MOE_EXPANDED_TOKENS * _INT64_BYTES
_MOE_RAW_X_BYTES = _PREFILL_TOKENS * _MOE_HIDDEN * _BF16_BYTES
_MOE_GATE_X_BYTES = _MOE_EXPANDED_TOKENS * _MOE_HIDDEN * _BF16_BYTES
_MOE_GATE_Y_BYTES = _MOE_EXPANDED_TOKENS * _MOE_INTERMEDIATE * _BF16_BYTES
_MOE_DOWN_X_BYTES = _MOE_GATE_Y_BYTES
_MOE_DOWN_Y_BYTES = _MOE_EXPANDED_TOKENS * _MOE_HIDDEN * _FP32_BYTES

_PROGRAM_SHA256: dict[str, str] = {
    "flagmega_main_program_12": "e80691ec6fbf646a3e358000a7d0162d1a4966d6b6b1226ecc439adcbc2ff07a",
    "flagmega_main_program_18": "3f01af7bc9feb92b4ccc51e0fec6e5aaebb7c9f1f85e5c9f20b64e3b98651679",
    "flagmega_main_program_29": "b4c8baa52a3912e2a7b86d0812c1593f9fd80d44d63ff4131871df8475fc99df",
    "flagmega_main_program_48": "b7cb81f9403dbc64790cc5cab451d220b7d3a59ace31229308e110e31a967d0c",
    "flagmega_main_program_58": "52ee9e5ad5fb7ebe18abe5462616ae920a8758bc44ca87706c310d9ac4aa0822",
    "flagmega_main_program_59": "3e65903c0980bbbe2bf670aa5055c03bea57cb6d6f96c9f4939958375e275488",
    "flagmega_main_program_106": "0b0d770bb0a3a8724b9cc753d1dbfb1780907c46632221750a566125e40dd97f",
    "flagmega_main_program_126": "f33f9e8ceb604fe330922bc7a8992bf0e84989d7382cf532106e2a2890d7bd52",
    "flagmega_main_program_140": "d83e91f1c2cd8604d9d8987d875edf249b66e6073b41f13bebefdb414a6a2d79",
    "flagmega_main_program_159": "9638231b671cc3b0151085a106c41ca94bd51659850bb13a8b4076092adf9385",
    "flagmega_main_program_169": "6a1fc661746cf33b673d4821faeca9335d70535781831b84bba8b19b6a390fc2",
    "flagmega_main_program_170": "50d947fc3d5943a126697c96d80740cba83a81fbd417f0c7653998b520ed65fc",
}

_MOE_DISPATCH_PROGRAM_SHA256: dict[str, str] = {
    "flagmega_main_program_57": "d6bd56122fb57eccb5ab49ccddf05567c20f985c9563d8399063721ab119fb90",
    "flagmega_main_program_168": "e14469074ad68435ae648a77d00d137aa453664da47493dcab6ae20fd3023539",
}


@dataclass(frozen=True)
class _DenseSpec:
    layer_kind: str
    k: int
    n: int
    delta_bytes: int
    sx: int
    sy: int
    cfg: int
    can_cublas: bool = True


@dataclass(frozen=True)
class _MoeLayerSpec:
    layer_kind: str
    base_bytes: int
    gate_x_col: int
    gate_y_col: int
    down_y_col: int
    gate_delta: int
    up_delta: int


_DENSE_SPECS: dict[str, _DenseSpec] = {
    "flagmega_main_program_12": _DenseSpec("linear", 256, 8192, 470033408, 640, 17024, 2),
    "flagmega_main_program_18": _DenseSpec("linear", 2048, 12288, 478422016, 17024, 19072, 2),
    "flagmega_main_program_29": _DenseSpec("linear", 4096, 2048, 453256192, 19072, 8448, 2),
    "flagmega_main_program_48": _DenseSpec("linear", 256, 8192, 474227712, 16640, 32768, 2),
    "flagmega_main_program_106": _DenseSpec("qsa", 256, 8192, 507518976, 512, 24576, 2),
    "flagmega_main_program_126": _DenseSpec("qsa", 2048, 8192, 452993024, 12672, 20480, 2),
    "flagmega_main_program_140": _DenseSpec("qsa", 4096, 2048, 490741760, 16384, 20480, 2),
    "flagmega_main_program_159": _DenseSpec("qsa", 256, 8192, 511713280, 0, 30720, 2, can_cublas=False),
}

_LINEAR_MOE = _MoeLayerSpec(
    layer_kind="linear",
    base_bytes=_LINEAR_BASE_BYTES,
    gate_x_col=12288,
    gate_y_col=8192,
    down_y_col=6144,
    gate_delta=151266304,
    up_delta=302261248,
)

_QSA_MOE = _MoeLayerSpec(
    layer_kind="qsa",
    base_bytes=_QSA_BASE_BYTES,
    gate_x_col=4096,
    gate_y_col=0,
    down_y_col=2048,
    gate_delta=151003136,
    up_delta=301998080,
)

_MOE_GATE_SPECS: dict[str, _MoeLayerSpec] = {
    "flagmega_main_program_58": _LINEAR_MOE,
    "flagmega_main_program_169": _QSA_MOE,
}

_MOE_DOWN_SPECS: dict[str, _MoeLayerSpec] = {
    "flagmega_main_program_59": _LINEAR_MOE,
    "flagmega_main_program_170": _QSA_MOE,
}

_MOE_DISPATCH_FOR_GATE: dict[str, str] = {
    "flagmega_main_program_58": "flagmega_main_program_57",
    "flagmega_main_program_169": "flagmega_main_program_168",
}

_MOE_GATE_FOR_DISPATCH: dict[str, str] = {
    "flagmega_main_program_57": "flagmega_main_program_58",
    "flagmega_main_program_168": "flagmega_main_program_169",
}

_EXPECTED_DISPATCH_CALLS: frozenset[tuple[str, int]] = frozenset(
    [("flagmega_main_program_57", layer) for layer in _LINEAR_LAYERS]
    + [("flagmega_main_program_168", layer) for layer in _QSA_LAYERS]
)

_POSITIONAL_BINDING_KEYS = frozenset(
    {
        "position",
        "param_index",
        "arg_pos",
        "arg_position",
        "slot",
        "target_index",
        "name",
        "param",
        "param_name",
        "parameter",
        "arg_name",
    }
)
_SEMANTIC_BINDING_NAMES = frozenset({"workspace", "dim_tokens", "tokens"})
_MATCHED_SPEC_METADATA_KEYS = (
    "offset_table_index",
    "function_offset_table_index",
    "function_offset_table",
)

_EXPECTED_LINEAR_SYMBOLS = (
    "flagmega_main_program_12",
    "flagmega_main_program_18",
    "flagmega_main_program_29",
    "flagmega_main_program_48",
    "flagmega_main_program_58",
    "flagmega_main_program_59",
)
_EXPECTED_QSA_SYMBOLS = (
    "flagmega_main_program_106",
    "flagmega_main_program_126",
    "flagmega_main_program_140",
    "flagmega_main_program_159",
    "flagmega_main_program_169",
    "flagmega_main_program_170",
)
_EXPECTED_CALLS: frozenset[tuple[str, int]] = frozenset(
    [(symbol, layer) for layer in _LINEAR_LAYERS for symbol in _EXPECTED_LINEAR_SYMBOLS]
    + [(symbol, layer) for layer in _QSA_LAYERS for symbol in _EXPECTED_QSA_SYMBOLS]
)


@dataclass
class NativePrefillStats:
    """Counters collected while `native_prefill` is active."""

    registered: int = 0
    launched: int = 0
    dense_registered: int = 0
    moe_registered: int = 0
    dense_launched: int = 0
    moe_launched: int = 0
    fallbacks: int = 0
    prepare_skips: int = 0
    skip_reason: str | None = None
    qsa_decode: NativeQsaDecodeStats | None = None
    hc_decode: NativeHcDecodeStats | None = None
    attention: NativeAttentionStats | None = None
    moe_dispatch_skips: int = 0
    moe_direct_launched: int = 0
    extra_groups: NativeExtraGroupsStats | None = None
    numerical_contract: str = legacy_decode.REFERENCE


_MMA_DENSE_BEST_CFG: dict[tuple[int, int], int] = {
    (2048, 12288): 0,
    (4096, 2048): 2,
    (2048, 8192): 0,
    (256, 8192): 0,
    (8192, 256): 3,
    (2048, 2048): 2,
}


@dataclass(frozen=True)
class _NativeLibrary:
    cdll: ctypes.CDLL
    fm_dense: object | None
    fm_group: object | None
    fm_gate: object | None
    fm_down: object | None
    q4_idx: object | None = None
    q4_pv: object | None = None
    q4_dhc_sigmoid_mix4: object | None = None
    q4_dhc_mlp_prep: object | None = None
    fm_gate_direct: object | None = None
    fm_pack_gate: object | None = None
    fm_pack_down: object | None = None
    mma_dense_cdll: ctypes.CDLL | None = None
    mma_moe_cdll: ctypes.CDLL | None = None
    mma_dense_cfg: int | Mapping[tuple[int, int], int] | None = None


@dataclass(frozen=True)
class _BufferBounds:
    rdata_ptr: int
    rdata_nbytes: int
    workspace_ptr: int
    workspace_nbytes: int


@dataclass(frozen=True)
class _PinnedBuffers:
    rdata: object
    workspace: object
    scratch: object
    scratch_ptr: ctypes.c_void_p
    pack0: object | None = None
    pack1: object | None = None
    pack0_ptr: ctypes.c_void_p | None = None
    pack1_ptr: ctypes.c_void_p | None = None


@dataclass
class _NativePrefillConfig:
    path: Path
    dense: bool
    moe: bool
    stats: NativePrefillStats
    qsa_decode: bool = False
    hc_decode: bool = False
    extra_groups: Mr100ExtraGroups | None = None
    mma: bool = False
    bf16_routed_moe: bool = False
    mma_dense_path: Path | None = None
    mma_moe_path: Path | None = None
    mma_dense_cfg: int | Mapping[tuple[int, int], int] | None = None
    extra_libs_dir: Path | None = None
    library: _NativeLibrary | None = None
    qsa_library: QsaDecodeLibrary | None = None
    hc_library: HcDecodeLibrary | None = None

    def _shared_cdll(self) -> ctypes.CDLL | None:
        if self.library is not None and self.library.cdll is not None:
            return self.library.cdll
        if self.qsa_library is not None and self.qsa_library.cdll is not None:
            return self.qsa_library.cdll
        if self.hc_library is not None and self.hc_library.cdll is not None:
            return self.hc_library.cdll
        return None

    def load_library(self) -> _NativeLibrary:
        from flagmega.runtime.backends.triton.mr100_library import _load_library

        if self.library is None:
            kwargs: dict[str, object] = {"dense": self.dense, "moe": self.moe}
            if self.mma:
                inplace_packed = bool(
                    self.extra_groups is not None
                    and getattr(self.extra_groups, "inplace_fl_packed", False)
                )
                kwargs.update(
                    mma_dense_path=self.mma_dense_path,
                    mma_moe_path=self.mma_moe_path,
                    mma_dense_cfg=self.mma_dense_cfg,
                    inplace_fl_packed=inplace_packed,
                    bf16_routed_moe=self.bf16_routed_moe,
                )
            self.library = _load_library(self.path, **kwargs)
        return self.library

    def load_qsa_library(self) -> QsaDecodeLibrary:
        if self.qsa_library is None:
            from .mr100_qsa import bind_qsa_decode_library, load_qsa_decode_library

            cdll = self._shared_cdll()
            if cdll is not None:
                self.qsa_library = bind_qsa_decode_library(cdll, self.path)
            else:
                self.qsa_library = load_qsa_decode_library(self.path)
        return self.qsa_library

    def load_hc_library(self) -> HcDecodeLibrary:
        if self.hc_library is None:
            from .mr100_hc import bind_hc_decode_library, load_hc_decode_library

            cdll = self._shared_cdll()
            if cdll is not None:
                self.hc_library = bind_hc_decode_library(cdll, self.path)
            else:
                self.hc_library = load_hc_decode_library(self.path)
        return self.hc_library
