# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""View aliases."""

from __future__ import annotations

from dataclasses import replace
from math import prod

from flagmega.compiler.core.passes.tir.bufferize.allocators.arena import _component_shape as _component_shape
from flagmega.compiler.core.passes.tir.bufferize.allocators.arena import _dense_strides as _dense_strides
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import _dynamic_logical_shape
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import _leaf_types as _leaf_types
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import _maximum_shape as _maximum_shape
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import _tensor_type as _tensor_type
from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization import AliasKind
from flagmega.ir.core.model import DistributedType, RefType, logical_type
from flagmega.ir.types.distributed_storage import DistributedBufferStorageKind


class ViewAliases:
    def _ref_alias(self, node, field_type):
        if not isinstance(logical_type(field_type), RefType):
            return None
        candidates = [
            input_id
            for input_id in node.inputs
            if isinstance(logical_type(self.module.node_map[input_id].type), RefType)
        ]
        gdn = self._semantic_op(node) in {
            "nn.gdn_convolution", "nn.gated_delta_net",
        }
        attrs = node.attrs.get("semantic_attrs") or {}
        if node.op == "tir.call":
            from flagmega.ir.tir import kernel_dispatch_of

            function = self.module.kernel_callable_map.get(str(node.attrs.get("callee", "")))
            dispatch = None if function is None else kernel_dispatch_of(function)
            attrs = getattr(dispatch, "semantic_attrs", None) or attrs
        out_of_place = bool(attrs.get("out_of_place_state"))
        if gdn and self._token_states(node):
            candidates = candidates[:1]
        elif len(candidates) == 2 and (gdn or out_of_place):
            candidates = [candidates[-1]]
        if len(candidates) > 1:
            # A loop may capture readonly parameter-bank storage alongside the
            # state it carries. Only a Ref of the same kind can be the identity
            # source, so a captured bank never competes with the carried state.
            matching = [
                input_id for input_id in candidates
                if logical_type(self.module.node_map[input_id].type) == logical_type(field_type)
            ]
            if len(matching) == 1:
                candidates = matching
        if len(candidates) != 1:
            raise IRVerificationError("A Ref result requires exactly one Ref operand.")
        source = candidates[0]
        if logical_type(self.module.node_map[source].type) != logical_type(field_type):
            raise IRVerificationError(
                "A Ref identity result must preserve its input type; use an explicit reference view.")
        return self.bindings[source]

    def _plan_ref_slice(self, function, node):
        from math import gcd

        from flagmega.ir.types.dim_expr import DimVar, dim

        source_id, index_id = node.inputs
        source_type = self.module.node_map[source_id].type
        index = self.module.node_map[index_id]
        length = int(node.attrs["length"])
        passthrough = set(node.attrs.get("passthrough_fields", ()))
        extent = next(field.shape[0].fixed_value for name, field in source_type.fields if name not in passthrough)
        offset_bindings = ()
        if index.op in {"builtin.scalar_const", "tir.scalar_const"}:
            coordinate = dim(int(index.attrs["value"]))
        else:
            bound = self.bindings[index_id]
            if len(bound) != 1 or self.descriptors[bound[0]].storage != "scalar":
                raise IRVerificationError("RefSlice index requires a scalar buffer binding.", node_id=node.id)
            if extent == length:
                # A full-length slice starts at zero, so its offset has no runtime symbol.
                coordinate = dim(0)
            else:
                symbol = "ref_index_" + bound[0].encode("utf-8").hex()
                coordinate = DimVar(symbol, 0, extent - length)
                offset_bindings = ((symbol, bound[0]), )
        views = []
        leaves = _leaf_types(node.id, node.type)
        for source_buffer_id, (buffer_id, value_type, field) in zip(self.bindings[source_id], leaves, strict=True):
            if buffer_id.rsplit(".", 1)[-1] in passthrough:
                views.append(source_buffer_id)
                continue
            source = self.descriptors[source_buffer_id]
            shape = _maximum_shape(value_type, self.module.stage, node.id)
            row_bytes = source.strides[0] * source.dtype.itemsize
            view = source.subview(buffer_id, dtype=source.dtype, shape=shape, strides=source.strides,
                                  byte_offset=coordinate * row_bytes, byte_size=length * row_bytes,
                                  alignment=gcd(source.alignment, row_bytes), source_node=node.id, field=field,
                                  role="reference_view", offset_bindings=offset_bindings,
                                  logical_shape=_dynamic_logical_shape(value_type))
            self.descriptors[buffer_id] = view
            self.alias_analysis.add_alias(buffer_id, source_buffer_id, byte_offset=coordinate * row_bytes,
                                          nbytes=length * row_bytes, kind=AliasKind.VIEW)
            views.append(buffer_id)
        self.bindings[node.id] = tuple(views)

    def _plan_tensor_subspan(self, function, node, index, live_end):
        from math import gcd

        from flagmega.ir.ops.tir.buffer_subspan import dense_subspan_offset

        [source_id] = self.bindings[node.inputs[0]]
        source = self.descriptors[source_id]
        shape = _maximum_shape(node.type, self.module.stage, node.id)
        backing = source.distributed_backing_type
        if backing is not None:
            backing = replace(backing, tensor=_tensor_type(node.type))
        component = _component_shape(node.type, shape, source.distributed_storage_kind,
                                     distributed_backing_type=backing)
        if source.strides != _dense_strides(source.component_shape):
            raise IRVerificationError("Tensor subspan requires contiguous source storage.", node_id=node.id)
        offset = dense_subspan_offset(source.component_shape, component, node.attrs["offsets"], source.dtype.itemsize)
        size = prod(component) * source.dtype.itemsize
        alignment = gcd(source.alignment, offset)
        if alignment < self._required_alignment(node.id):
            raise IRVerificationError("Tensor subspan does not satisfy consumer alignment.", node_id=node.id)
        view = source.subview(node.id, dtype=source.dtype, shape=shape, strides=_dense_strides(component),
                              byte_offset=offset, byte_size=size, alignment=alignment, source_node=node.id,
                              role="tensor_subspan")
        view = replace(view, distributed_type=node.type if isinstance(node.type, DistributedType) else None,
                       logical_shape=_dynamic_logical_shape(node.type),
                       distributed_storage_kind=source.distributed_storage_kind, distributed_backing_type=backing,
                       owner_stride_bytes=(source.component_stride_bytes if source.distributed_storage_kind
                                           in {
                                               DistributedBufferStorageKind.COMPACT_PER_OWNER,
                                               DistributedBufferStorageKind.COMPACT_PER_CHIP,
                                           } else None),
                       live_start=index if self._is_function_pool_storage(source.storage) else None,
                       live_end=live_end if self._is_function_pool_storage(source.storage) else None)
        self.descriptors[node.id] = view
        self.alias_analysis.add_alias(node.id, source_id, byte_offset=offset, nbytes=size, kind=AliasKind.VIEW)
        self.bindings[node.id] = (node.id,)
