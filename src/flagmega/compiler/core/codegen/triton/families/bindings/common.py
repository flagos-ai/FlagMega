# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Common call rendering for bufferized Triton."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.abi.package.call_encoding import call_metadata as _compat_call_metadata
from flagmega.abi.package.call_encoding import call_runtime_arguments as _compat_call_runtime_arguments
from flagmega.abi.package.call_encoding import call_symbol as _compat_call_symbol
from flagmega.abi.package.call_encoding import encoder_arguments as _compat_encoder_arguments
from flagmega.compiler.core.codegen.triton.layout.descriptor_bindings import (
    _bind_host_tensor_descriptor_parameters as _bind_host_tensor_descriptor_parameters,
)
from flagmega.compiler.core.codegen.triton.layout.local_domains import (
    _access_in_result_domain as _access_in_result_domain,
)
from flagmega.compiler.core.codegen.triton.layout.local_domains import (
    _contiguous_local_offset_in_domain as _contiguous_local_offset_in_domain,
)
from flagmega.compiler.core.codegen.triton.layout.local_domains import _local_domain as _local_domain
from flagmega.compiler.core.codegen.triton.layout.local_domains import _mesh_coordinates as _mesh_coordinates
from flagmega.compiler.core.codegen.triton.layout.local_domains import _same_axis_mapping as _same_axis_mapping
from flagmega.compiler.core.codegen.triton.layout.local_domains import _same_local_mapping as _same_local_mapping
from flagmega.compiler.core.codegen.triton.layout.local_domains import (
    _same_suffix_local_mapping as _same_suffix_local_mapping,
)
from flagmega.compiler.core.codegen.triton.layout.local_domains import _scalar_local_domain as _scalar_local_domain
from flagmega.compiler.core.codegen.triton.layout.local_domains import supports_vectorized_q8 as supports_vectorized_q8
from flagmega.compiler.core.codegen.triton.layout.native_views import _checked_native_views as _checked_native_views
from flagmega.compiler.core.codegen.triton.layout.native_views import _native_view_bounds as _native_view_bounds
from flagmega.compiler.core.codegen.triton.layout.native_views import (
    _native_view_layer_slice as _native_view_layer_slice,
)
from flagmega.compiler.core.codegen.triton.layout.native_views import (
    _native_view_linear_offset as _native_view_linear_offset,
)
from flagmega.compiler.core.codegen.triton.layout.native_views import _native_views_overlap as _native_views_overlap
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _active_prefix_size as _active_prefix_size
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _bounded_vector_tile as _bounded_vector_tile
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _buffer as _buffer
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _buffer_from_formals as _buffer_from_formals
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _buffers as _buffers
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import (
    _contiguous_vector_strides as _contiguous_vector_strides,
)
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import (
    _flatten_leading_logical_row as _flatten_leading_logical_row,
)
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _flattened_buffers as _flattened_buffers
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _logical_dimensions as _logical_dimensions
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _next_power_of_two as _next_power_of_two
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _parameter as _parameter
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _pointer as _pointer
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _scalar_expression as _scalar_expression
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import (
    _scalar_last_axis_domain as _scalar_last_axis_domain,
)
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import (
    _scalar_logical_axis_extent as _scalar_logical_axis_extent,
)
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import (
    _semantic_weight_block_shape as _semantic_weight_block_shape,
)
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _static_shape as _static_shape
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _triton_dtype as _triton_dtype
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import (
    _unflattened_coordinates as _unflattened_coordinates,
)
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import bind_active_shape as bind_active_shape
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent
from flagmega.compiler.core.codegen.triton.layout.pipeline_bindings import (
    _bind_pipeline_auxiliary as _bind_pipeline_auxiliary,
)
from flagmega.compiler.core.codegen.triton.layout.pipeline_bindings import (
    _bind_transfer_pipeline_parameters as _bind_transfer_pipeline_parameters,
)
from flagmega.compiler.core.codegen.triton.layout.pipeline_bindings import (
    _pipeline_workspace_lookup as _pipeline_workspace_lookup,
)
from flagmega.compiler.core.codegen.triton.layout.pipeline_bindings import (
    _require_pipeline_identifier as _require_pipeline_identifier,
)
from flagmega.compiler.core.codegen.triton.layout.pipeline_bindings import _static_pipe_commits as _static_pipe_commits
from flagmega.errors import CodegenError
from flagmega.ir import tensor_type, type_from_data, vector_type

_call_metadata = _compat_call_metadata


_call_runtime_arguments = _compat_call_runtime_arguments


_call_symbol = _compat_call_symbol


_encoder_arguments = _compat_encoder_arguments


_MAX_OWNER_LOCAL_ROWS = 8


def _bind_explicit_task_recipe(call, raw):
    """Carry the selected independent work domain into the callee launch ABI.

    An explicit work domain can count scalar rows of a packed/tuple result.
    Family operand encoders do not own or reconstruct this compiler recipe.
    Legacy mappings without work_size keep their family-derived contract.
    """
    mapping = raw.get("parameters", {}).get("task_mapping")
    if not isinstance(mapping, Mapping) or "work_size" not in mapping:
        return
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
    recipe = TaskLaunchRecipe.from_data(mapping).to_data()
    encoded = call.get("task_launch_recipe")
    if encoded is not None and dict(encoded) != recipe:
        raise CodegenError("Family task coverage differs from the selected explicit launch recipe.")
    call["task_launch_recipe"] = recipe


def _kernel_output_type(raw):
    """Recover the semantic result from the compiler-owned physical formals.

    Materialization preserves a tensor as ``result`` and exposes a tuple as
    ``result_0``, ``result_1``, etc. Reconstruct by field index, independently
    of physical binding-list order, so PreOps validation sees every result.
    """
    from flagmega.ir import TupleType

    outputs = raw.get("outputs", ())
    names = tuple(p.get("formal") if isinstance(p, Mapping) else None for p in outputs)
    if names == ("result",):
        return _tensor_type(_buffer(raw, "outputs", "result")["abi"])
    expected = tuple(f"result_{index}" for index in range(len(names)))
    if (not names or any(not isinstance(name, str) for name in names)
            or len(set(names)) != len(names) or set(names) != set(expected)):
        raise CodegenError("TIR output formals must be result or contiguous tuple fields result_0, result_1, ... .")
    return TupleType(tuple(_tensor_type(_buffer(raw, "outputs", name)["abi"]) for name in expected))


def _ascend_encoder_arguments(raw):
    # Wide byte-pool views on C220 require a conversion through the address.
    arguments = {**raw, "platform": "ascend"}
    for group in ("inputs", "outputs", "workspaces"):
        if group in raw:
            arguments[group] = [
                {**formal, "buffers": [
                    {**binding, "abi": {**binding["abi"], "address_cast": True}}
                    if binding["abi"]["scalar_dtype"] == "int64" else binding
                    for binding in formal["buffers"]
                ]}
                for formal in raw[group]
            ]
    return arguments


def _bind_rendered_operands(call, raw, family):
    from flagmega.compiler.core.codegen.triton.layout.fusion import decode_fusion_attrs, require_fusion
    from flagmega.ir.fusion.op_fusion import has_ops
    if has_ops(raw.get("semantic_attrs", {})):
        from flagmega.ir import Node, NoneType, get_definition
        attrs = decode_fusion_attrs(raw["semantic_attrs"])
        inputs = []
        for i, parameter in enumerate(get_definition(raw["semantic_op"]).input_parameters):
            binding = _parameter(raw, "inputs", parameter.name)
            if not binding.get("buffers") and parameter.check_type(NoneType()):
                inputs.append(Node(f"arg{i}", "builtin.none", (), NoneType()))
            else:
                inputs.append(Node(f"arg{i}", "builtin.var", (),
                                   _tensor_type(_buffer(raw, "inputs", parameter.name)["abi"])))
        inputs = tuple(inputs)
        output_type = _kernel_output_type(raw)
        require_fusion(Node("call", raw["semantic_op"], tuple(value.id for value in inputs), output_type,
                            attrs=attrs), inputs, family=family)
    _bind_host_tensor_descriptor_parameters(call)
    _bind_transfer_pipeline_parameters(call, raw)


def _checked_encoder(family, encoder, schema, validate_raw):
    def checked(raw):
        import json
        validate_raw(raw)
        value = encoder(raw)
        if not isinstance(value, Mapping) or value.get('schema') != schema:
            raise CodegenError(f'Family encoder {family!r} returned an invalid schema.')
        protected = {'call', 'symbol', 'family', 'variant', 'arguments', 'signature',
                     'execution_kind', 'internal_grid_barriers', 'participation_active'}
        if protected.intersection(value):
            raise CodegenError('Local family encoder cannot replace compiler-owned call fields.')
        try:
            json.dumps(value, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise CodegenError('Local family encoder fields must be finite JSON values.') from error
        return dict(value)

    return checked


def _tensor_type(abi):
    distributed = abi.get("distributed_type")
    if distributed is not None:
        return type_from_data(distributed)
    dtype = abi["scalar_dtype"]
    if abi["scalar_lane_shape"]:
        dtype = vector_type(dtype, abi["scalar_lane_shape"])
    return tensor_type(dtype, _logical_dimensions(abi))


def dense_token_abi(abi, dtype):
    """Bind a bounded leading token axis and tightly packed scalar features."""
    logical = _logical_dimensions(abi)
    capacity = _static_shape(abi, "local_capacity_shape")
    if (len(logical) < 2 or len(logical) != len(capacity)
            or (logical[0].maximum, *(axis.value for axis in logical[1:])) != capacity
            or abi["scalar_dtype"] != dtype or int(abi.get("scalar_lane_count", 1)) != 1
            or tuple(abi["scalar_storage_strides"]) != tuple(prod(capacity[i + 1:]) for i in range(len(capacity)))
            or tuple(abi["storage_coordinate_expressions"]) != tuple(f"local_coord_{i}" for i in range(len(capacity)))):
        raise CodegenError("A complete dense scalar token buffer is required.")
    rows = logical[0].fixed_value if logical[0].is_fixed else emit_active_extent(abi, 0)
    return (rows, *capacity[1:])


def dense_row_abi(abi, dtype):
    shape = _static_shape(abi, "logical_shape")
    if (len(shape) != 2 or _static_shape(abi, "local_capacity_shape") != shape
            or abi["scalar_dtype"] != dtype or int(abi.get("scalar_lane_count", 1)) != 1
            or tuple(abi["scalar_storage_strides"]) != (shape[1], 1)):
        raise CodegenError("A dense scalar row ABI is required.")
    return shape


def verify_q8_planes(binding, k):
    """Interleaved int32 words followed by interleaved FP16 scales."""
    abi = binding["abi"]
    from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T
    from flagmega.ir.types.dim_expr import is_bounded_rows

    rows, _ = _logical_dimensions(abi)
    if (not is_bounded_rows(rows, max_rows=MAX_SMALL_T)
            or dense_token_abi(abi, "uint8")[1:] != (k // 32 * 36,)
            or abi["alignment_bytes"] % 16 or abi["pool_byte_offset"] % 16):
        raise CodegenError("Small-token Q8_1 requires a dense, 16-byte aligned packed buffer.")
    pointer = _pointer(binding)
    return {
        "q8_words": f"({pointer}).to(tl.pointer_type(tl.int32))",
        "q8_scales": f"(({pointer}) + {(-(-rows.maximum // 8) * 8) * k}).to(tl.pointer_type(tl.float16))",
    }


def verify_split_outputs(raw, width, *, row_axis=None):
    """Bind direct writes to dense scalar or vector column slices."""
    result = []
    for index, (start, end) in enumerate(raw["parameters"].get("verify_output_splits", ())):
        binding = _buffer(raw, "outputs", f"result_{index}")
        abi = binding["abi"]
        row_dim, col_dim = _logical_dimensions(abi)
        rows, cols = row_dim.maximum, col_dim.fixed_value
        lanes = abi["scalar_lane_count"]
        row_matches = row_dim.value == 8 if row_axis is None else row_dim == row_axis
        if (not 0 <= start < end <= width or not row_matches or cols * lanes != end - start
                or _static_shape(abi, "local_capacity_shape") != (rows, cols)
                or tuple(abi["scalar_storage_strides"]) != (end - start, lanes)
                or tuple(abi["storage_coordinate_expressions"]) != ("local_coord_0", "local_coord_1")):
            raise CodegenError("Projection splits require complete dense column ranges.")
        result.append((_pointer(binding), start, end))
    return result


_FAMILY_ENCODERS = {}


_LOCAL_FAMILY_ENCODERS = {}


_BINDINGS_PACKAGE_PREFIXES = (
    "flagmega.compiler.ops.",
    "flagmega.compiler.core.codegen.triton.families.bindings.",
)


def _infer_encoder_category(module_name: str) -> str | None:
    from flagmega.compiler.core.codegen.categories import OP_CATEGORY_SET

    for prefix in _BINDINGS_PACKAGE_PREFIXES:
        if module_name.startswith(prefix):
            candidate = module_name[len(prefix):].split(".", 1)[0]
            if candidate in OP_CATEGORY_SET:
                return candidate
    return None


def register_builtin_family_encoder(*families: str, category: str | None = None):
    """Decorator registering a built-in Triton call-operand encoder for one or more families."""
    if not families or any(not isinstance(f, str) or not f.isidentifier() for f in families):
        raise CodegenError("register_builtin_family_encoder requires nonempty identifier family names.")

    def _decorator(encoder):
        resolved_category = category or _infer_encoder_category(encoder.__module__)
        if resolved_category is not None:
            from flagmega.compiler.core.codegen.categories import register_declared_kernel_family
        for family in families:
            existing = _FAMILY_ENCODERS.get(family)
            if existing is not None and existing is not encoder:
                raise CodegenError(f"Built-in family encoder {family!r} already registered.")
            _FAMILY_ENCODERS[family] = encoder
            if resolved_category is not None:
                register_declared_kernel_family(family, resolved_category)
        return encoder

    return _decorator


def register_family_encoder(family, encoder, *, schema, validate_raw):
    """Register a local typed operand encoder before package description.

    ``validate_raw(raw)`` checks the local semantic/physical ABI and raises on
    failure. ``encoder(raw)`` returns JSON fields including ``schema`` equal
    to the registered version. Scheduling and call identity stay compiler-owned.
    Re-registering the identical registration is harmless; replacement is not.
    """
    if (not isinstance(family, str) or not family.isidentifier() or
            not isinstance(schema, str) or '/' not in schema or
            not callable(encoder) or not callable(validate_raw)):
        raise CodegenError('Invalid versioned family encoder registration.')
    identity = (encoder, schema, validate_raw)
    previous = _LOCAL_FAMILY_ENCODERS.get(family)
    if previous == identity:
        return
    if family in _FAMILY_ENCODERS:
        raise CodegenError(f'Family encoder {family!r} already registered.')

    _LOCAL_FAMILY_ENCODERS[family] = identity
    _FAMILY_ENCODERS[family] = _checked_encoder(family, encoder, schema, validate_raw)
