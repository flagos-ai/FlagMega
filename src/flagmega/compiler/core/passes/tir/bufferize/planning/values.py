# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Allocate graph values and resolve structural aliases."""

from __future__ import annotations

from flagmega.compiler.core.passes.tir.bufferize.allocators.arena import _component_nbytes as _component_nbytes
from flagmega.compiler.core.passes.tir.bufferize.allocators.arena import _component_shape as _component_shape
from flagmega.compiler.core.passes.tir.bufferize.allocators.arena import _dense_strides as _dense_strides
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import _leaf_types as _leaf_types
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import _maximum_shape as _maximum_shape
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import _tensor_type as _tensor_type
from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization import MemorySpace
from flagmega.ir.core.model import DistributedType, type_device_domain
from flagmega.ir.types.distributed_storage import DistributedBufferStorageKind


class ValuePlanning:
    def _plan_value(
        self,
        function,
        source_node,
        value_type,
        live_start,
        live_end,
        output_leaf_ids,
        *,
        prefix,
        field=None,
        alias=None,
        alignment=None,
        role=None,
        reinterpret=False,
        alias_kind=None,
        distributed_storage_kind=None,
        distributed_backing_type=None,
        owner_stride_bytes=None,
        memory_space: MemorySpace | None = None,
    ) -> tuple[str, ...]:
        # Each leaf of an aggregate is its own buffer with its own declared
        # contract. Resolving the requirement per leaf below keeps a strict
        # field from padding the per-owner stride of its siblings.
        requested_alignment = int(alignment or 1)
        leaves = _leaf_types(prefix, value_type)
        if alias is not None and len(leaves) != 1:
            # Ref aliases are already flattened by _ref_alias.
            if isinstance(alias, tuple) and len(alias) == len(leaves):
                result = []
                for leaf, source in zip(leaves, alias, strict=True):
                    result.extend(
                        self._plan_value(
                            function,
                            source_node,
                            leaf[1],
                            live_start,
                            live_end,
                            output_leaf_ids,
                            prefix=leaf[0],
                            field=leaf[2],
                            alias=source,
                            alignment=requested_alignment,
                            role=role,
                            reinterpret=reinterpret,
                            alias_kind=alias_kind,
                            distributed_storage_kind=distributed_storage_kind,
                            distributed_backing_type=distributed_backing_type,
                            owner_stride_bytes=owner_stride_bytes,
                            memory_space=memory_space,
                        )
                    )
                return tuple(result)
            raise IRVerificationError(f"Alias arity mismatch for value {prefix!r}.")
        result = []
        for buffer_id, tensor_type, leaf_field in leaves:
            alignment = max(
                requested_alignment,
                self._required_alignment(source_node, leaf=buffer_id),
            )
            shape = _maximum_shape(tensor_type, self.module.stage, source_node)
            is_output = buffer_id in output_leaf_ids
            if alias is not None:
                source = self.descriptors[str(alias)]
                if memory_space is not None and source.storage != memory_space.name:
                    raise IRVerificationError(
                        f"Alias {buffer_id!r} requests memory space "
                        f"{memory_space.name!r}, but its source is in "
                        f"{source.storage!r}.",
                        stage=self.module.stage,
                        node_id=source_node,
                    )
                target_domain = type_device_domain(tensor_type)
                src_space = self.options.memory_space_map.get(source.storage)
                if (
                    target_domain is not None
                    and src_space is not None
                    and src_space.device_domain not in {"default", target_domain}
                ):
                    raise IRVerificationError(
                        f"Alias {buffer_id!r} on device_domain {target_domain!r} cannot alias "
                        f"storage {source.storage!r} on device_domain {src_space.device_domain!r}.",
                        stage=self.module.stage,
                        node_id=source_node,
                    )
                if is_output and self._is_function_pool_storage(source.storage):
                    self._promote_workspace_alias_group_to_result(function, source, buffer_id)
                    source = self.descriptors[str(alias)]
                    if role == "sharded_view":
                        # Publication may replace a private replica by a
                        # canonical caller allocation. Resolve this view
                        # against the promoted source, not its former pool.
                        distributed_storage_kind, distributed_backing_type = self._ensure_sharded_view_backing(
                            source.id, source_node
                        )
                target_tensor = _tensor_type(tensor_type)
                if reinterpret and source.distributed_backing_type is not None:
                    # A coarser shard backing names axes of the source type.
                    # Reshape/Bitcast may change those axes and element bytes;
                    # expose canonical coordinates for the whole alias group
                    # rather than dropping the backing and shrinking the span.
                    self._promote_alias_group_to_canonical(source.id, source_node)
                    source = self.descriptors[str(alias)]
                    distributed_storage_kind = DistributedBufferStorageKind.CANONICAL_GLOBAL
                    distributed_backing_type = None
                # A view never changes physical storage. In particular, a
                # sharded coordinate view over a canonical parameter/rdata
                # buffer remains canonical-global; compact-per-owner storage
                # is created only by an allocating producer.
                target_kind = (
                    source.distributed_storage_kind
                    if distributed_storage_kind is None
                    else DistributedBufferStorageKind(distributed_storage_kind)
                )
                target_backing_type = distributed_backing_type
                if (
                    target_backing_type is None
                    and not reinterpret
                    and isinstance(tensor_type, DistributedType)
                    and tensor_type == source.distributed_type
                    and not target_kind.exposes_logical_coordinates
                ):
                    target_backing_type = source.distributed_backing_type
                # Equal semantic and storage types have identical owner origins
                # and component extents. Retaining an identity parent would
                # mislabel direct local storage as a refined shard ABI, even
                # though no parent-coordinate adjustment is required.
                if target_backing_type == tensor_type:
                    target_backing_type = None
                target_component_shape = _component_shape(
                    tensor_type,
                    shape,
                    target_kind,
                    distributed_backing_type=target_backing_type,
                )
                target_nbytes = _component_nbytes(
                    tensor_type,
                    shape,
                    target_kind,
                    distributed_backing_type=target_backing_type,
                )
                if (
                    source.nbytes != target_nbytes
                    or (
                        not reinterpret
                        and (
                            source.dtype != target_tensor.dtype
                            or source.shape != shape
                            or source.strides != _dense_strides(target_component_shape)
                        )
                    )
                    or (
                        target_kind
                        in {
                            DistributedBufferStorageKind.COMPACT_PER_OWNER,
                            DistributedBufferStorageKind.COMPACT_PER_CHIP,
                        }
                        and source.distributed_storage_kind
                        not in {
                            DistributedBufferStorageKind.COMPACT_PER_OWNER,
                            DistributedBufferStorageKind.COMPACT_PER_CHIP,
                        }
                    )
                ):
                    raise IRVerificationError(
                        f"Alias {buffer_id!r} is physically incompatible with {source.id!r}.",
                        stage=self.module.stage,
                        node_id=source_node,
                    )
                result.append(
                    self._add_descriptor(
                        buffer_id,
                        tensor_type,
                        shape,
                        source.storage,
                        source_node,
                        field=leaf_field if leaf_field is not None else field,
                        alias_of=source.id,
                        physical_id=source.physical_id,
                        # A runtime-indexed parent (a parameter-bank row) has no
                        # fixed byte offset; carry its symbolic start instead.
                        byte_offset=(
                            source.mem_span.start if not source.mem_span.start.is_fixed else source.byte_offset
                        ),
                        offset=(0 if not source.mem_span.start.is_fixed else source.offset),
                        live_start=live_start if self._is_function_pool_storage(source.storage) else None,
                        live_end=live_end if self._is_function_pool_storage(source.storage) else None,
                        function=function.name,
                        role=role or "alias",
                        alignment=alignment,
                        distributed_storage_kind=target_kind,
                        distributed_backing_type=target_backing_type,
                        owner_stride_bytes=source.owner_stride_bytes,
                        offset_bindings=source.offset_bindings,
                        alias_kind=alias_kind,
                    )
                )
                continue
            selected_space = self._resolve_value_memory_space(tensor_type, memory_space, source_node)
            storage = (
                "output"
                if is_output and function.name == self.module.entry
                else ("return" if is_output else selected_space.name)
            )
            physical_id = (
                f"external:{function.name}:result:{buffer_id}"
                if storage in {"output", "return"}
                else self._new_physical(selected_space.name)
            )
            result.append(
                self._add_descriptor(
                    buffer_id,
                    tensor_type,
                    shape,
                    storage,
                    source_node,
                    field=leaf_field if leaf_field is not None else field,
                    physical_id=physical_id,
                    live_start=live_start if self._is_function_pool_storage(storage) else None,
                    live_end=live_end if self._is_function_pool_storage(storage) else None,
                    function=function.name,
                    role=role or ("function_result" if is_output else "temporary"),
                    alignment=alignment,
                    distributed_storage_kind=distributed_storage_kind,
                    distributed_backing_type=distributed_backing_type,
                    owner_stride_bytes=owner_stride_bytes,
                )
            )
        return tuple(result)

    def _resolve_value_memory_space(
        self, value_type, explicit_space: MemorySpace | None, source_node: str,
    ) -> MemorySpace:
        domain = type_device_domain(value_type)
        if explicit_space is not None:
            if domain is not None and explicit_space.device_domain not in {"default", domain}:
                raise IRVerificationError(
                    f"Value on device_domain {domain!r} cannot be placed in memory space "
                    f"{explicit_space.name!r} owned by {explicit_space.device_domain!r}.",
                    stage=self.module.stage,
                    node_id=source_node,
                )
            return explicit_space
        if domain is not None:
            has_domain_pools = any(s.device_domain != "default" for s in self.function_pool_spaces.values())
            for space in self.function_pool_spaces.values():
                if space.device_domain == domain:
                    return space
            if has_domain_pools:
                raise IRVerificationError(
                    f"No function-pool MemorySpace is configured for device_domain {domain!r}.",
                    stage=self.module.stage,
                    node_id=source_node,
                )
        return self.workspace_space

    def _semantic_op(self, node):
        if node.op == "tir.kernel":
            return str(node.attrs.get("semantic_op", ""))
        if node.op == "tir.call":
            from flagmega.ir.tir import kernel_dispatch_of

            function = self.module.kernel_callable_map.get(str(node.attrs.get("callee", "")))
            if function is not None:
                dispatch = kernel_dispatch_of(function)
                return "" if dispatch is None else dispatch.semantic_op
        return node.op
