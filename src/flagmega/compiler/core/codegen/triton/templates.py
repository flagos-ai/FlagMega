# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic Jinja template lookup for selected semantic TIR kernels."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from jinja2 import (
    ChoiceLoader,
    DictLoader,
    Environment,
    FileSystemLoader,
    FunctionLoader,
    StrictUndefined,
    TemplateError,
    pass_context,
)

from flagmega.compiler.core.codegen.categories import KERNEL_FAMILY_CATEGORIES
from flagmega.compiler.core.codegen.triton.families.selection.loader import _load_portable_doc
from flagmega.errors import CodegenError
from flagmega.ir import IRModule


@cache
def _shared_template_map() -> dict[tuple[str, str, str | None, str | None], str]:
    doc = _load_portable_doc()
    return {
        (entry["family"], entry["variant"], entry.get("platform"), entry.get("architecture")): entry["template"]
        for entry in doc.get("shared_templates", ())
    }


def shared_template(family, variant, platform, architecture):
    table = _shared_template_map()
    key = (family, variant)
    return (
        table.get((*key, platform, architecture))
        or table.get((*key, platform, None))
        or table.get((*key, None, None))
    )


def _declarative_template_recipes():
    from flagmega.compiler.core.codegen.triton.synthesizer import TemplateRecipe, native_call_recipe

    doc = _load_portable_doc()
    recipes = {}
    for entry in doc.get("template_recipes", ()):
        path = entry["path"]
        if entry.get("kind") == "native_call":
            recipes[path] = native_call_recipe(
                entry["family"],
                entry["variant"],
                entry["module"],
                entry.get("symbol", ""),
                tuple(entry.get("operands", ())),
                prefix=entry.get("prefix", ""),
                alias=entry.get("alias", ""),
                header=entry.get("header", ""),
                phases=entry.get("phases"),
                phase_prefix=entry.get("phase_prefix", "phase_arguments"),
                use_kernel_decorator=bool(entry.get("use_kernel_decorator", False)),
                needs_mesh=bool(entry.get("needs_mesh", False)),
                guard=entry.get("guard", ""),
                optional_operands=entry.get("optional_operands"),
                kwargs=entry.get("kwargs"),
                kwargs_field=entry.get("kwargs_field", ""),
            )
        else:
            recipes[path] = TemplateRecipe(entry["template"], dict(entry.get("params", {})))
    return recipes

_SNAKE_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
_DIGIT_STEM_WORDS = {"2": "two"}

def _require_codegen(condition: bool, message: str) -> None:
    if not condition:
        raise CodegenError(message)


@pass_context
def _ctx_value(context, name: str, default: object = False) -> object:
    return context.get(name, default)


def _arch_template_stems(variant: str, platform: str | None, architecture: str | None) -> tuple[str, ...]:
    """Return ordered template stems for the architecture directory."""
    stems: list[str] = []
    if architecture is not None:
        if variant.startswith(f"{architecture}_"):
            stripped = variant.removeprefix(f"{architecture}_")
            if stripped and stripped[0].isdigit():
                word = _DIGIT_STEM_WORDS.get(stripped[0], f"v{stripped[0]}")
                stripped = f"{word}_{stripped[1:]}"
            stems.append(stripped)
        elif f"_{architecture}_" in variant:
            stems.append(variant.replace(f"_{architecture}_", "_"))
        if platform is not None and variant.startswith(f"{platform}_"):
            stems.append(variant.removeprefix(f"{platform}_"))
    stems.append(variant)
    return tuple(dict.fromkeys(stems))


@dataclass(frozen=True)
class KernelTemplateSpec:
    """Template identity derived from a selected TIR candidate."""

    kernel: str
    variant: str
    platform: str | None = None
    architecture: str | None = None

    def __post_init__(self) -> None:
        for field_name in ("kernel", "variant", "platform", "architecture"):
            value = getattr(self, field_name)
            if value is not None and not _SNAKE_NAME.fullmatch(value):
                raise CodegenError(
                    f"Triton template {field_name} must be snake_case, got {value!r}."
                )
        if self.architecture is not None and self.platform is None:
            raise CodegenError("A Triton architecture specialization requires a platform.")


@dataclass(frozen=True)
class RenderedKernelTemplate:
    spec: KernelTemplateSpec
    template: str
    source: str


COUNTER_SLOT_ARGUMENT = "_flagmega_counters"


def _target_template_context(context: Mapping[str, object]) -> dict[str, object]:
    """Translate target identities to the capabilities and helpers used by templates."""
    platform = context.get("platform")
    defaults: dict[str, object] = {
        "dense_mma_use_selected_tile": "target_architecture" in context,
        "weight_prefetch_symbol": "_flagmega_amd_prefetch_slab",
        "convolution_accumulate_symbol": "_flagmega_amd_gdn_convolution_accumulate",
    }
    if platform == "ascend":
        header = " platform=ascend architecture=c220"
        defaults.update(
            triton_import_libdevice=False,
            triton_use_libdevice=False,
            triton_supports_noinline=False,
            triton_noinline_jit="@triton.jit",
            triton_use_div_rn=False,
            triton_math_module="tl",
            triton_emit_task_loop=True,
            triton_explicit_i32_task_index=True,
            triton_scalar_broadcast_splat=True,
            triton_explicit_i32_byte_loads=True,
            triton_avoid_u16_pointer_load=True,
            triton_supports_int64_sort=False,
            triton_software_fp16_roundtrip=True,
            triton_software_fp8_roundtrip=True,
            greedy_tiled_single_owner=True,
            greedy_header_suffix=header,
        )
    elif platform == "nvidia":
        defaults.update(
            launch_helpers_template="entrypoints/platforms/nvidia/launch_helpers.py.jinja",
        )
    if context.get("amd_prefetch") or context.get("amd_uniform_parameters"):
        defaults["scalar_parameters_template"] = "entrypoints/platforms/amd/scalar_parameters.py.jinja"
    from flagmega.compiler.ops import ensure_triton_op_codegen_loaded

    ensure_triton_op_codegen_loaded()
    if isinstance(platform, str):
        for hook in _PLATFORM_TEMPLATE_CONTEXT_HOOKS.get(platform, ()):
            defaults.update(hook(context))
    return {**defaults, **context}


_REGISTERED_TEMPLATE_RECIPES: dict[str, object] = {}
_PLATFORM_TEMPLATE_CONTEXT_HOOKS: dict[str, list[object]] = {}


def register_triton_template_recipes(recipes: Mapping[str, object]) -> None:
    """Register programmatic Triton template recipes from an op codegen slice."""
    for path, recipe in recipes.items():
        existing = _REGISTERED_TEMPLATE_RECIPES.get(path)
        if existing is not None and existing != recipe:
            raise CodegenError(f"Triton template recipe {path!r} is already registered.")
        _REGISTERED_TEMPLATE_RECIPES[path] = recipe


def register_triton_template_context_hook(platform: str, hook) -> None:
    """Register an op-owned platform template context contributor."""
    hooks = _PLATFORM_TEMPLATE_CONTEXT_HOOKS.setdefault(platform, [])
    if hook not in hooks:
        hooks.append(hook)


@cache
def _op_triton_template_roots() -> dict[str, Path]:
    from flagmega.compiler.ops import iter_op_triton_template_roots

    return dict(iter_op_triton_template_roots())


def _resolve_op_triton_template_path(relative: str) -> Path | None:
    roots = _op_triton_template_roots()
    if relative.startswith("kernels/"):
        rest = relative[len("kernels/"):]
        if "/" in rest:
            category, tail = rest.split("/", 1)
            root = roots.get(category)
            if root is not None:
                candidate = root / tail
                if candidate.is_file():
                    return candidate
    elif relative.startswith("families/templates/"):
        tail = relative[len("families/templates/"):]
        for root in roots.values():
            candidate = root / "_synthesized" / tail
            if candidate.is_file():
                return candidate
    return None


def _op_triton_template_dir_exists(relative: str) -> bool:
    if not relative.startswith("kernels/"):
        return False
    rest = relative[len("kernels/"):]
    if "/" not in rest:
        return False
    category, tail = rest.split("/", 1)
    root = _op_triton_template_roots().get(category)
    return root is not None and (root / tail).is_dir()


def _load_op_triton_template(name: str) -> str | None:
    path = _resolve_op_triton_template_path(name)
    return None if path is None else path.read_text(encoding="utf-8")


@cache
def _family_sources() -> dict[str, str]:
    from flagmega.compiler.core.codegen.triton.families.selection import ensure_triton_candidate_providers_loaded

    ensure_triton_candidate_providers_loaded()
    sources = {path: recipe.source() for path, recipe in _REGISTERED_TEMPLATE_RECIPES.items()}
    for path, recipe in _declarative_template_recipes().items():
        sources[path] = recipe.source()
    return sources


class TritonTemplateRegistry:
    """Resolve per-kernel implementations with deterministic specialization fallback."""

    def __init__(self, root: str | Path | None = None) -> None:
        self._default_root = (Path(__file__).parent).resolve()
        self.root = Path(root) if root is not None else self._default_root
        self._is_custom_root = self.root.resolve() != self._default_root
        # The logical template name still distinguishes different variants in
        # the same call graph and in descriptors saved before consolidation.
        self._family_sources = {} if self._is_custom_root else _family_sources()
        loaders = [FileSystemLoader(str(self.root))]
        if not self._is_custom_root:
            loaders.extend((FunctionLoader(_load_op_triton_template), DictLoader(self._family_sources)))
        self.environment = Environment(
            loader=ChoiceLoader(tuple(loaders)),
            undefined=StrictUndefined,
            extensions=("jinja2.ext.do",),
            trim_blocks=True,
            lstrip_blocks=True,
            keep_trailing_newline=True,
            autoescape=False,
        )
        from .layout.affine_index import simplify_tiled_affine_offset
        from .layout.operand_bindings import _next_power_of_two
        from .programs.pipeline_geometry import PREFETCH_PROGRESS_SLOTS, phase_alignment

        self.environment.globals.update(require_codegen=_require_codegen, phase_alignment=phase_alignment,
                                        prefetch_slots=PREFETCH_PROGRESS_SLOTS,
                                        next_power_of_two=_next_power_of_two,
                                        ctx_value=_ctx_value)
        self.environment.filters["py_literal"] = repr
        self.environment.filters["tiled_affine_offset"] = simplify_tiled_affine_offset

    def counter_slots(self, platform: str, architecture: str) -> int:
        """int64 device counters each call of ``counter_families`` may use.

        A positive count gives every such call its own ``counter_slots``
        counters starting at ``call.counter_base`` in ``COUNTER_SLOT_ARGUMENT``,
        and threads that argument through every function on a call path to one.
        A call receives counters only when a grid-wide barrier provably
        separates its executions (``counter_lifetime``); a call without
        ``counter_base`` must not use counters. The runtime allocates the
        counters once and zeroes them when it prepares the kernel; launches and
        graph replays do not clear them, so every execution of a call must
        leave its counters at zero before that barrier.
        """
        return 0

    def counter_families(self, platform: str, architecture: str) -> frozenset[str]:
        """Kernel families whose calls receive the ``counter_slots`` counters."""
        return frozenset()

    def candidates(self, spec: KernelTemplateSpec) -> tuple[str, ...]:
        # Constructing another value applies validation even when callers use
        # dataclasses.replace or deserialize an object without __init__.
        spec = KernelTemplateSpec(
            spec.kernel,
            spec.variant,
            spec.platform,
            spec.architecture,
        )
        category = KERNEL_FAMILY_CATEGORIES.get(spec.kernel)
        bases = [f"kernels/{category}/{spec.kernel}"] if category is not None else []
        if self._is_custom_root:
            bases.append(f"kernels/{spec.kernel}")
        locations: list[tuple[str, tuple[str, ...]]] = []
        if spec.architecture is not None:
            locations.append((
                f"platforms/{spec.platform}/{spec.architecture}/",
                _arch_template_stems(spec.variant, spec.platform, spec.architecture),
            ))
            if (spec.platform == "nvidia" and spec.architecture == "sm120"
                    and (spec.variant.startswith("sm90_") or "_sm90_" in spec.variant)):
                locations.append((
                    "platforms/nvidia/sm90/",
                    _arch_template_stems(spec.variant, "nvidia", "sm90"),
                ))
        if spec.platform is not None:
            platform_stems = tuple(dict.fromkeys((spec.variant.removeprefix(f"{spec.platform}_"), spec.variant)))
            common = f"platforms/{spec.platform}/common/"
            if any(
                (self.root / base / common).is_dir()
                or (not self._is_custom_root and _op_triton_template_dir_exists(f"{base}/{common}"))
                for base in bases
            ):
                locations.append((common, platform_stems))
            locations.append((f"platforms/{spec.platform}/", platform_stems))
        locations.append(("", (spec.variant,)))
        paths = tuple(
            f"{base}/{prefix}{stem}.py.jinja" for prefix, stems in locations for stem in stems for base in bases
        )

        alias = None if self._is_custom_root else shared_template(
            spec.kernel, spec.variant, spec.platform, spec.architecture,
        )
        return (*paths, alias) if alias else paths

    def resolve(self, spec: KernelTemplateSpec) -> str:
        candidates = self.candidates(spec)
        for relative in candidates:
            if (
                relative in self._family_sources
                or (self.root / relative).is_file()
                or (not self._is_custom_root and _resolve_op_triton_template_path(relative) is not None)
            ):
                return relative
        raise CodegenError(
            f"No Triton template implements {spec.kernel}/{spec.variant}; "
            f"searched {list(candidates)}."
        )

    def render_kernel(
        self,
        spec: KernelTemplateSpec,
        context: Mapping[str, object],
    ) -> RenderedKernelTemplate:
        template_name = self.resolve(spec)
        target = {"platform": spec.platform, "target_architecture": spec.architecture}
        defaults = {key: value for key, value in target.items() if value is not None}
        parameters = {**defaults, "template_family": spec.kernel, "template_variant": spec.variant, **context}
        return RenderedKernelTemplate(spec, template_name, self.render(template_name, parameters))

    def prepare(self, template_name: str, context: Mapping[str, object]) -> None:
        """Compose context and loader changes before evaluating the template."""

    def render(self, template_name: str, context: Mapping[str, object]) -> str:
        try:
            if not self._is_custom_root:
                context = _target_template_context(context)
            self.prepare(template_name, context)
            return self.environment.get_template(template_name).render(**context)
        except TemplateError as error:
            raise CodegenError(
                f"Failed to render Triton template {template_name}: {error}"
            ) from error


def module_template_target(module: IRModule) -> tuple[str, str]:
    """Read the concrete target-owned template namespace from selected TIR."""

    value = module.metadata.get("codegen_template_target")
    if not isinstance(value, Mapping):
        raise CodegenError(
            "Selected TIR has no target-owned codegen_template_target metadata.",
            stage=module.stage,
        )
    platform = str(value.get("platform", ""))
    architecture = str(value.get("architecture", ""))
    # Reuse the public identity validator instead of accepting renderer-local
    # spelling or target-name parsing conventions.
    KernelTemplateSpec("identity", "identity", platform, architecture)
    return platform, architecture


__all__ = [
    "COUNTER_SLOT_ARGUMENT",
    "KernelTemplateSpec",
    "RenderedKernelTemplate",
    "TritonTemplateRegistry",
    "module_template_target",
    "register_triton_template_context_hook",
    "register_triton_template_recipes",
]
