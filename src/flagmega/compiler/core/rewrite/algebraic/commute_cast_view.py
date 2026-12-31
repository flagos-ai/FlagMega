# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Expose private numeric casts behind value-preserving coordinate views."""

from flagmega.compiler.core.rewrite import RewriteResult, RewriteRule
from flagmega.compiler.core.rewrite.engine.utility import make_node
from flagmega.compiler.core.rewrite.pattern_match import OpPattern, is_call, wildcard
from flagmega.errors import IRSchemaError
from flagmega.ir import DType, VectorType, get_definition
from flagmega.ir.ops.tensors.cast import rounding_attrs
from flagmega.ir.types.distributed_inference import tensor_of


def _element(dtype):
    return dtype.elem_type if isinstance(dtype, VectorType) else dtype


def _with_element(dtype, element):
    return VectorType(element, dtype.lanes) if isinstance(dtype, VectorType) else element


def commute_cast_view_rules():
    return tuple(_rule(view) for view in ("distributed.sharded_view", "tensors.bitcast"))


def _rule(view_op):
    cast_op = "tensors.cast"
    cast = is_call(OpPattern(cast_op), wildcard("value"), name="cast").with_user_count(1)
    pattern = is_call(OpPattern(view_op), cast, name="view")

    def rewrite(match, module):
        view, cast, value = match["view"], match["cast"], match["value"]
        if (not view.effect.is_pure or not cast.effect.is_pure
                or any(cast.id in function.outputs for function in module.functions)
                or any(getattr(node.type, "partial", None) is not None for node in (view, cast, value))):
            return view
        source_type, cast_type, result_type = (tensor_of(node.type) for node in (value, cast, view))
        if any(not isinstance(_element(t.dtype), DType) for t in (source_type, cast_type, result_type)):
            return view
        identity = f"{view.id}.cast_input"
        while identity in module.node_map:
            identity += ".view"
        metadata = {**cast.metadata, **view.metadata, "formed_by": "CommuteCastView"}
        try:
            if view_op == "distributed.sharded_view":
                inverse_attrs = {"dtype": source_type.dtype}
                input_type = get_definition(cast_op).prepare((view,), inverse_attrs).result_type
                source_view = (value if value.type == input_type else make_node(
                    view_op, identity, (value,), {"new_type": input_type}, {"formed_by": "CommuteCastView"}))
                cast_placement = getattr(cast.type, "placement", None)
                view_placement = getattr(view.type, "placement", None)
                if (cast_placement is not None and view_placement != cast_placement) or (
                    view_placement != cast_placement and cast.metadata.get("execution_mesh") == "*"
                ):
                    # The cast now runs on the view's owners: its own execution policy no longer applies.
                    metadata = {key: item for key, item in metadata.items()
                                if key not in {"execution_mesh", "kernel_program_kind"}}
                replacement = make_node(cast_op, view.id, (source_view,), cast.attrs, metadata)
            else:
                # Bit reinterpretation of scalar values is not a coordinate
                # view. Only lane regrouping along the physical trailing axis
                # commutes with a numeric conversion here.
                if _element(cast_type.dtype) != _element(result_type.dtype):
                    return view
                narrow_dtype = _with_element(result_type.dtype, _element(source_type.dtype))
                source_view = make_node(view_op, identity, (value,), {"dtype": narrow_dtype},
                                        {"formed_by": "CommuteCastView"})
                if source_view.type == value.type:
                    source_view = value
                metadata = {key: item for key, item in metadata.items()
                            if key not in {"selected_vectorization", "selected_vector_axes", "selected_vector_lanes"}}
                if not isinstance(result_type.dtype, VectorType):
                    metadata = {key: item for key, item in metadata.items()
                                if not key.startswith(("vectorization_", "vector_"))
                                and key != "vectorized_from"}
                replacement = make_node(cast_op, view.id, (source_view,),
                                        {"dtype": result_type.dtype, **rounding_attrs(cast.attrs)}, metadata)
        except IRSchemaError:
            return view
        if replacement.type != view.type:
            return view
        return RewriteResult(replacement, () if source_view is value else (source_view,), removed_ids=(cast.id,))

    return RewriteRule(f"CommuteCastView.{view_op}.{cast_op}", pattern, rewrite)


__all__ = ["commute_cast_view_rules"]
