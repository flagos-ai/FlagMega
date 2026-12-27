# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Implementation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from flagmega.codegen.triton.families.platforms.ascend.c220.geometry import (
    ASCEND_BYTE_EMBEDDING_TILE as ASCEND_BYTE_EMBEDDING_TILE,
)
from flagmega.codegen.triton.families.platforms.ascend.c220.geometry import (
    ASCEND_GDN_CORE_ROWS_PER_LINE as ASCEND_GDN_CORE_ROWS_PER_LINE,
)
from flagmega.codegen.triton.families.platforms.ascend.c220.geometry import (
    ascend_gdn_v_split_geometry as ascend_gdn_v_split_geometry,
)
from flagmega.codegen.triton.families.platforms.ascend.c220.geometry import (
    ascend_inline_f16_projection_geometry as ascend_inline_f16_projection_geometry,
)
from flagmega.codegen.triton.families.platforms.ascend.c220.geometry import (
    ascend_small_block_tile_n as ascend_small_block_tile_n,
)
from flagmega.codegen.triton.families.platforms.ascend.c220.geometry import (
    ascend_split_k_vocab_geometry as ascend_split_k_vocab_geometry,
)
from flagmega.codegen.triton.families.platforms.ascend.c220.geometry import (
    ascend_wide_proj_geometry as ascend_wide_proj_geometry,
)
from flagmega.errors import CodegenError
from flagmega.ir import VectorType, logical_type
from flagmega.ir.tir.kernels.microkernel_selection import TIRMicroKernelSelection
from flagmega.ir.tir.memory.shared_workspace_descriptor import TIRSharedWorkspaceDescriptor
from flagmega.ir.tir.pipeline.transfer_pipeline_contract import TIRTransferPipelineContract


@dataclass(frozen=True)
class TaskProgramCut:
    task_count: int
    num_warps: int
    symbol_kind: str
    default_maxnreg: int | None
    requires_grid_wide_sync: bool


@dataclass(frozen=True)
class TritonImplementation:
    """One target-owned implementation of a semantic TIR kernel family.

    ``contract`` describes the semantic situations in which a generic
    candidate provider may use the implementation. ``parameters`` and
    ``requires`` describe the concrete implementation and machine features.
    Providers therefore do not need to know target-specific candidate ids,
    tile suffixes, or resource geometry.
    """

    id: str
    family: str
    variant: str
    parameters: Mapping[str, object] = field(default_factory=dict)
    contract: Mapping[str, object] = field(default_factory=dict)
    requires: Sequence[str] = field(default_factory=tuple)
    facts: Mapping[str, object] = field(default_factory=dict)
    shared_workspaces: Sequence[TIRSharedWorkspaceDescriptor] = field(default_factory=tuple)
    transfer_pipeline: TIRTransferPipelineContract | None = None

    def supports_projection_dtypes(self, source, weights, outputs) -> bool:
        def element_dtype(value):
            dtype = logical_type(value).dtype
            return (dtype.elem_type if isinstance(dtype, VectorType) else dtype).value

        for role, types in (("input", (source,)), ("weight", weights), ("output", outputs)):
            required = self.contract.get(f"required_{role}_dtype")
            supported = self.contract.get(f"supported_{role}_dtypes")
            for dtype in map(element_dtype, types):
                if (required is not None and dtype != required) or (supported is not None and dtype not in supported):
                    return False
        return True

    def __post_init__(self) -> None:
        if not self.id or not self.family or not self.variant:
            raise CodegenError("A Triton implementation requires non-empty id, family, and variant.")
        parameters = MappingProxyType(dict(self.parameters))
        contract = MappingProxyType(dict(self.contract))
        requires = tuple(str(value) for value in self.requires)
        facts = MappingProxyType(dict(self.facts))
        shared_workspaces = tuple(self.shared_workspaces)
        if len(set(requires)) != len(requires) or any(not value for value in requires):
            raise CodegenError(f"Triton implementation {self.id!r} requirements must be non-empty and unique.")
        overlap = set(parameters) & {"family", "variant"}
        if overlap:
            raise CodegenError(f"Triton implementation {self.id!r} parameters contain reserved keys {overlap}.")
        if "requires" in facts:
            raise CodegenError(f"Triton implementation {self.id!r} must use requires, not a facts entry.")
        _plain(parameters)
        _plain(contract)
        _plain(requires)
        _plain(facts)
        if any(not isinstance(value, TIRSharedWorkspaceDescriptor) for value in shared_workspaces):
            raise CodegenError(f"Triton implementation {self.id!r} shared workspaces must be typed descriptors.")
        if self.transfer_pipeline is not None and not isinstance(self.transfer_pipeline, TIRTransferPipelineContract):
            raise CodegenError(f"Triton implementation {self.id!r} transfer pipeline must be typed.")
        try:
            TIRMicroKernelSelection(
                self.id,
                self.family,
                self.variant,
                parameters,
                facts,
                requires,
                shared_workspaces,
                self.transfer_pipeline,
            )
        except Exception as error:
            raise CodegenError(
                f"Triton implementation {self.id!r} has an invalid target resource contract: {error}"
            ) from error
        object.__setattr__(self, "parameters", parameters)
        object.__setattr__(self, "contract", contract)
        object.__setattr__(self, "requires", requires)
        object.__setattr__(self, "facts", facts)
        object.__setattr__(self, "shared_workspaces", shared_workspaces)

    def prefill_task_work(self, node, module):
        """Return independent work for a supported single-sequence prefill ABI."""
        if self.contract.get("prefill_op") != node.op:
            return None
        from flagmega.ir.schemas.states.speculative_verify import is_transactional_verify
        from flagmega.ir.types.dim_expr import is_bounded_rows
        from flagmega.ir.types.distributed_inference import tensor_of

        gdn = self.family in ("gdn_convolution", )
        first = module.node_map[node.inputs[int(self.family == "gdn_recurrent")]].type
        tokens = tensor_of(first).shape[0]
        minimum = 1 if is_transactional_verify(module.metadata) else 2
        if not is_bounded_rows(tokens, min_rows=minimum, max_rows=65536):
            return None
        if gdn:
            from flagmega.codegen.triton.families.recurrent import gdn_prefill_work
            return gdn_prefill_work(node, module)
        from flagmega.codegen.triton.families.attention import attention_prefill_work
        return attention_prefill_work(
            node, module, require_bf16_unpooled=bool(self.contract.get("require_bf16_unpooled", False)),
        )


    def plan_task_launch(
        self,
        *,
        semantic_attrs,
        resolved_parameters,
        result_type,
        input_types,
        capability,
        topology,
        requested_warps=None,
        q8_vectorized=False,
        workspaces=(),
    ) -> TaskProgramCut | None:
        """Resolve a selected implementation's independent program geometry."""
        from flagmega.codegen.triton.layout.task_launch_registry import _TASK_LAUNCH_PLANNERS

        params = {**self.parameters, **resolved_parameters}
        cap = self.facts.get("default_maxnreg")
        if self.facts.get("internal_grid_barriers") or "grid_sync" in self.requires:
            return None
        request = _TaskLaunchRequest(
            semantic_attrs,
            resolved_parameters,
            result_type,
            input_types,
            capability,
            topology,
            requested_warps,
            q8_vectorized,
            workspaces,
            params,
        )
        for matches, plan in _TASK_LAUNCH_PLANNERS.values():
            if matches(self, request):
                launch = plan(self, request)
                break
        else:
            return None
        if launch is None:
            return None
        geometry, kind = launch
        if geometry is None or geometry[0] < 1 or requested_warps not in (None, geometry[1]):
            return None
        if capability is not None and geometry[1] * capability.warp_size > capability.max_threads_per_block:
            return None
        if "maxnreg" not in getattr(capability, "supported_program_compile_options", ()):
            cap = None
        return TaskProgramCut(*geometry, kind, cap, False)


@dataclass(frozen=True)
class _TaskLaunchRequest:
    semantic_attrs: Mapping
    resolved_parameters: Mapping
    result_type: object
    input_types: tuple
    capability: object
    topology: object
    requested_warps: int | None
    q8_vectorized: bool
    workspaces: tuple
    params: Mapping


@dataclass(frozen=True)
class TritonImplementationModel:
    """Concrete implementations separated from semantic candidate providers.

    This is the Python equivalent of nncase's target-owned
    ``ITIRMicroKernelSelector`` catalog boundary. Generic providers enumerate
    implementations by family and semantic contract; the target owns concrete
    ids, template variants, tile/pipeline geometry, requirements, and ordering.
    """

    backend_name = "triton"
    implementations: Sequence[TritonImplementation] = field(default_factory=tuple)
    preferences: Mapping[str, Sequence[str]] = field(default_factory=dict)
    name: str = "unspecified"
    use_cost_model: bool = False
    _cost_model_preferences: Mapping[str, Sequence[str]] | None = field(default=None, repr=False, compare=False)
    iq4_q8_variant: Callable | None = field(default=None, repr=False, compare=False)
    iq4_q8_projection_shapes: Callable | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.name:
            raise CodegenError("A Triton implementation model requires a non-empty name.")
        implementations = tuple(self.implementations)
        if any(not isinstance(value, TritonImplementation) for value in implementations):
            raise CodegenError("Triton implementation models require TritonImplementation entries.")
        by_id = {value.id: value for value in implementations}
        if len(by_id) != len(implementations):
            duplicates = tuple(
                sorted(
                    {
                        value.id
                        for value in implementations
                        if sum(other.id == value.id for other in implementations) > 1
                    }
                )
            )
            raise CodegenError(f"Triton implementation candidate ids must be unique: {duplicates}.")
        preferences = {
            str(family): tuple(str(candidate_id) for candidate_id in candidate_ids)
            for family, candidate_ids in self.preferences.items()
        }
        for family, candidate_ids in preferences.items():
            if not family or not candidate_ids or len(set(candidate_ids)) != len(candidate_ids):
                raise CodegenError(f"Triton implementation preference {family!r} must be non-empty and unique.")
            missing = tuple(value for value in candidate_ids if value not in by_id)
            if missing:
                raise CodegenError(f"Triton implementation preference {family!r} references missing {missing}.")
            wrong_family = tuple(value for value in candidate_ids if by_id[value].family != family)
            if wrong_family:
                raise CodegenError(
                    f"Triton implementation preference {family!r} contains entries from another family: {wrong_family}."
                )
        if self.use_cost_model:
            if self._cost_model_preferences is None:
                object.__setattr__(self, "_cost_model_preferences", MappingProxyType(preferences))
            elif self._cost_model_preferences != preferences:
                # A caller who edits the catalog preferences owns selection.
                object.__setattr__(self, "use_cost_model", False)
        object.__setattr__(self, "implementations", implementations)
        object.__setattr__(self, "preferences", MappingProxyType(preferences))
        object.__setattr__(self, "_by_id", MappingProxyType(by_id))

    @property
    def variants(self) -> Mapping[str, Mapping[str, object]]:
        """Physical parameter view retained for verifier and inspection APIs."""

        return MappingProxyType(
            {implementation.id: implementation.parameters for implementation in self.implementations}
        )

    def implementation(self, candidate_id: str) -> TritonImplementation | None:
        return self._by_id.get(candidate_id)

    def parameters(self, candidate_id: str) -> Mapping[str, object] | None:
        """Return physical parameters, or ``None`` when target has no implementation."""

        implementation = self.implementation(candidate_id)
        return None if implementation is None else implementation.parameters

    def find(
        self,
        family: str,
        **contract: object,
    ) -> tuple[TritonImplementation, ...]:
        """Enumerate implementations whose target-owned contract matches exactly."""

        return tuple(
            implementation
            for implementation in self.implementations
            if implementation.family == family
            and all(implementation.contract.get(key) == value for key, value in contract.items())
        )

    def supported_fusion_kinds(self, hardware=None) -> frozenset[str]:
        """Collect all high-level builtin.fused_region kinds backed by this catalog."""
        kinds: set[str] = set()
        for impl in self.implementations:
            req = impl.contract.get("requires_feature")
            if req is not None and (hardware is None or not hardware.supports(req)):
                continue
            for kind in impl.contract.get("fusion_kinds", ()):
                kinds.add(str(kind))
        return frozenset(kinds)

    def matmul_variants_by_encoding(
        self, hardware, *, weight_encoding: str, activation_encoding: str | None = None,
        fusion_role: str | None = None,
    ) -> tuple[str, ...]:
        """Return legal quantized_matmul variants matching weight/activation encodings."""
        out: list[str] = []
        for impl in self.implementations:
            if impl.family != "quantized_matmul":
                continue
            req = impl.contract.get("requires_feature")
            if req is not None and (hardware is None or not hardware.supports(req)):
                continue
            if impl.contract.get("weight_encoding") != weight_encoding:
                continue
            if impl.contract.get("activation_encoding") != activation_encoding:
                continue
            if impl.contract.get("fusion_role") != fusion_role:
                continue
            out.append(impl.variant)
        return tuple(out)

    def snapshot(self) -> Mapping[str, object]:
        """Return a stable identity for editable selected-TIR checkpoints."""

        payload = {
            "name": self.name,
            "implementations": [
                {
                    "id": implementation.id,
                    "family": implementation.family,
                    "variant": implementation.variant,
                    "parameters": _plain(implementation.parameters),
                    "contract": _plain(implementation.contract),
                    "requires": list(implementation.requires),
                    "facts": _plain(implementation.facts),
                    "shared_workspaces": [value.to_data() for value in implementation.shared_workspaces],
                    "transfer_pipeline": (
                        None if implementation.transfer_pipeline is None else implementation.transfer_pipeline.to_data()
                    ),
                }
                for implementation in sorted(self.implementations, key=lambda value: value.id)
            ],
            "preferences": {family: list(candidate_ids) for family, candidate_ids in sorted(self.preferences.items())},
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        return MappingProxyType(
            {
                "schema": "flagmega.triton-implementation-model/v3",
                "name": self.name,
                "sha256": hashlib.sha256(encoded).hexdigest(),
            }
        )

    def choose_default(
        self,
        family: str,
        candidate_ids: Sequence[str],
        *,
        portable_fallback: str | None = None,
        cost_context=None,
    ) -> str:
        available = tuple(candidate_ids)
        if not available:
            raise CodegenError(f"Triton family {family!r} has no applicable candidate.")
        if self.use_cost_model and cost_context is not None:
            from flagmega.codegen.triton.cost_model import choose_best_implementation

            best = choose_best_implementation(self, family, available, cost_context)
            if best is not None:
                return best
        if len(available) == 1 and self.use_cost_model:
            return available[0]
        for candidate_id in self.preferences.get(family, ()):
            if candidate_id in available:
                return candidate_id
        if portable_fallback in available:
            return str(portable_fallback)
        raise CodegenError(
            f"Implementation model {self.name!r} has no default for Triton family "
            f"{family!r}; applicable candidates={available}."
        )


def implementation_catalog_for(target):
    """Resolve the selected Triton catalog while accepting legacy target objects."""
    resolve = getattr(target, "implementation_catalog", None)
    model = resolve("triton") if resolve is not None else getattr(target, "triton_implementation_model", None)
    if model is None:
        raise CodegenError(f"Target {target.name!r} has no Triton implementation catalog.")
    return model


def implementations_from_specs(specs) -> tuple[TritonImplementation, ...]:
    """Build target TritonImplementations from declarative TOML KernelImplementationSpecs."""
    return tuple(
        TritonImplementation(
            spec.id,
            spec.family,
            spec.variant,
            {},
            contract=spec.contract_dict(),
            requires=spec.requires,
            facts={"required_codegen_backend": "triton"},
        )
        for spec in specs
    )


def _plain(value):
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in sorted(value.items())}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise CodegenError(f"Triton implementation model contains non-serializable value {value!r}.")


from flagmega.codegen.triton.layout.task_geometry import _plan_fp32_router_logits as _plan_fp32_router_logits

__all__ = ["TaskProgramCut", "TritonImplementation", "TritonImplementationModel"]
