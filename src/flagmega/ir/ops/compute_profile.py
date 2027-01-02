# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit native arithmetic contracts and their host-evaluation boundary."""

from threading import RLock

from flagmega.errors import EvaluationError, IRSchemaError
from flagmega.ir.core.model import DistributedType, DType
from flagmega.ir.types.distributed_inference import all_broadcast, tensor_of

_profile_aliases = {}


def register_compute_profile_aliases(aliases):
    _profile_aliases.update(aliases)


def canonical_compute_profile(profile):
    return _profile_aliases.get(profile, profile) if isinstance(profile, str) else profile


def normalize_compute_profile(attrs, opname, *, key="compute_profile", default="default", supported):
    profile = canonical_compute_profile(attrs.get(key, default))
    choices = (supported,) if isinstance(supported, str) else tuple(supported)
    if not isinstance(profile, str) or profile not in {default, *choices}:
        raise IRSchemaError(f"{opname} {key} must be {default} or {supported}.")
    return {} if profile == default else {key: profile}


def require_host_reference(node, *, key="compute_profile", default="default"):
    profile = node.attrs.get(key, default)
    if profile != default:
        raise EvaluationError(f"{node.op} {key}={profile!r} requires a validated hardware reference; "
                              "no software evaluator is registered.")


def verify_complete_f32(value_type, opname):
    value = tensor_of(value_type)
    if value.dtype != DType.FLOAT32 or any(not dim.is_fixed or dim.fixed_value <= 0 for dim in value.shape):
        raise IRSchemaError(f"{opname} native profile requires scalar F32 tensors with positive fixed dimensions.")
    if isinstance(value_type, DistributedType) and not all_broadcast(value_type):
        raise IRSchemaError(f"{opname} native profile requires complete broadcast tensors.")


_PROFILE_LOCK = RLock()
_profile_loader = None


def register_compute_profile_loader(loader):
    global _profile_loader
    _profile_loader = loader


def _ensure_compute_profiles():
    global _profile_loader
    with _PROFILE_LOCK:
        if _profile_loader is not None:
            _profile_loader()
            _profile_loader = None


_MATMUL_PROFILES = {}
_COMPUTE_ATTRIBUTES = {}
_DEFAULT_COMPUTE = {
    "native_compute_profile": "f32",
    "compute_profile": "default",
    "norm_compute_profile": "default",
    "math_mode": None,
}


def register_matmul_profile(name, normalize, verify):
    if name in _MATMUL_PROFILES:
        raise ValueError(f"Duplicate native matrix profile {name!r}.")
    _MATMUL_PROFILES[name] = normalize, verify


def matmul_profile(name):
    if name == "f32":
        return None
    _ensure_compute_profiles()
    if not isinstance(name, str) or name not in _MATMUL_PROFILES:
        raise IRSchemaError(f"BlockScaledMatMul unsupported native_compute_profile {name!r}.")
    return _MATMUL_PROFILES[name]


def register_compute_attributes(target, profiles):
    if target in _COMPUTE_ATTRIBUTES or not profiles.keys() <= _DEFAULT_COMPUTE.keys():
        raise ValueError(f"Invalid or duplicate native profiles for {target!r}.")
    _COMPUTE_ATTRIBUTES[target] = {key: frozenset(values) for key, values in profiles.items()}


def compute_profile_supports_target(attrs, platform, architecture):
    requested = {
        key: attrs.get(key, default)
        for key, default in _DEFAULT_COMPUTE.items()
        if attrs.get(key, default) != default and (key != "math_mode" or attrs[key] == "ggml")
    }
    if not requested:
        return True
    _ensure_compute_profiles()
    native = _COMPUTE_ATTRIBUTES.get((platform, architecture), {})
    return all(canonical_compute_profile(profile) in native.get(key, ()) for key, profile in requested.items())
