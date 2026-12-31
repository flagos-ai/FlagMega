# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Allocate readonly recipe values, respecting pinned owner layouts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from flagmega.compiler.core.passes.tir.bufferize.allocators.arena import _physical_nbytes as _physical_nbytes
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import (
    _distributed_storage_kind as _distributed_storage_kind,
)
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import _leaf_types as _leaf_types
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import _maximum_shape as _maximum_shape
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import _tensor_type as _tensor_type
from flagmega.compiler.core.passes.tir.bufferize.analysis.readonly_groups import ReadonlyGroupResolver
from flagmega.errors import IRVerificationError
from flagmega.ir.core.model import DistributedType, logical_type
from flagmega.ir.types.distributed_storage import DistributedBufferStorageKind


class ReadonlyPlanning:
    def _bind_expert_bank_root(self, function, buffer_id, value_type, name):
        from flagmega.ir.core.model import tensor_type

        root = self.bank_roots[name]
        if logical_type(value_type) != tensor_type(root.dtype, root.shape):
            raise IRVerificationError(f"Expert bank root {name!r} has the wrong tensor type.", node_id=buffer_id)
        storage_kind = (DistributedBufferStorageKind.CANONICAL_GLOBAL
                        if isinstance(value_type, DistributedType) else None)
        return self._add_descriptor(
            buffer_id,
            value_type,
            root.shape,
            name,
            buffer_id,
            physical_id=f"expert_bank:{name}",
            function=function.name,
            alignment=root.alignment,
            role="expert_bank",
            distributed_storage_kind=storage_kind,
        )

    def _order_leading_ungrouped(self, ungrouped: list[object]) -> None:
        if not self.options.rdata_leading_bytes:
            return
        sizes = {node.id: self._rdata_node_nbytes(node) for node in ungrouped}
        ungrouped.sort(
            key=lambda node: -sizes[node.id] if sizes[node.id] >= self.options.rdata_leading_bytes else 0,
        )

    def _plan_rdata(self) -> None:
        pinned = self.options.pinned_readonly_plan
        self.pinned_readonly_allocations = None if pinned is None else pinned.physical_by_owner
        nodes = tuple(
            node for node in self.module.nodes if node.op in {"builtin.weight", "builtin.const_asset", "tir.buffer"}
        )
        # A parameter bank is readonly storage whose rows repeat one schema,
        # which is exactly the layout an rdata group describes. Expand each
        # field into per-row members so a row access becomes a byte offset.
        bank_nodes = self._parameter_bank_rdata_nodes()
        nodes = (*nodes, *bank_nodes)
        # Members are synthesized after canonical-global analysis ran, so
        # inherit the requirement from the row projection that consumes the
        # field: a descriptor kernel needs a module-global base address.
        for member in bank_nodes:
            if str(member.metadata.get("canonical_global", "")) == "true":
                self.canonical_global_values = self.canonical_global_values | {member.id}
        grouped: dict[str, list[tuple[object, Mapping[str, object]]]] = {}
        group_order: list[str] = []
        ungrouped = []
        group_resolver = ReadonlyGroupResolver(self.module)
        for node in nodes:
            hint = node.metadata.get("rdata_group")
            if hint is None:
                ungrouped.append(node)
                continue
            if not isinstance(hint, Mapping) or not str(hint.get("name", "")):
                raise IRVerificationError(
                    "rdata_group metadata requires a non-empty name.",
                    stage=self.module.stage,
                    node_id=node.id,
                )
            name = group_resolver.name_for(node, str(hint["name"]))
            if name not in grouped:
                grouped[name] = []
                group_order.append(name)
            grouped[name].append((node, hint))

        self._order_leading_ungrouped(ungrouped)

        # Identical ungrouped WeightRefs share one immutable physical range.
        deduplicated: dict[tuple[object, ...], str] = {}
        for node in ungrouped:
            key = self._rdata_key(node)
            leaves = _leaf_types(node.id, node.type)
            ids = []
            for buffer_id, value_type, field in leaves:
                shape = _maximum_shape(value_type, self.module.stage, node.id)
                required_alignment = self._required_alignment(node.id, leaf=buffer_id)
                identity = (
                    str(node.attrs.get("source", "")),
                    str(node.attrs.get("source_hash", "")),
                    key,
                    field,
                    _tensor_type(value_type).dtype,
                    shape,
                    required_alignment,
                )
                physical_id = deduplicated.get(identity)
                if physical_id is None:
                    physical_id = self._new_physical("rdata")
                    deduplicated[identity] = physical_id
                    storage_kind = (
                        DistributedBufferStorageKind.CANONICAL_GLOBAL
                        if self._requires_canonical_global(node, value_type)
                        else _distributed_storage_kind(
                            value_type,
                            "rdata",
                            "readonly_data",
                            rdata_chip_sharding=self.rdata_chip_sharding,
                        )
                    )
                    self._allocate_readonly_owner(
                        buffer_id, physical_id,
                        _physical_nbytes(
                            value_type,
                            shape,
                            "rdata",
                            "readonly_data",
                            storage_kind=storage_kind,
                        ),
                        alignment=required_alignment,
                    )
                ids.append(
                    self._add_descriptor(
                        buffer_id,
                        value_type,
                        shape,
                        "rdata",
                        node.id,
                        field=field,
                        physical_id=physical_id,
                        weight_key=key,
                        offset=self._allocation(physical_id).offset,
                        role="readonly_data",
                        alignment=required_alignment,
                    )
                )
            self.bindings[node.id] = tuple(ids)

        for group_name in group_order:
            members = grouped[group_name]
            counts = {int(hint.get("count", -1)) for _, hint in members}
            if len(counts) != 1 or next(iter(counts)) <= 0:
                raise IRVerificationError(
                    f"rdata group {group_name!r} must declare one positive member count.",
                    stage=self.module.stage,
                )
            count = next(iter(counts))
            by_index = {int(hint.get("index", -1)): node for node, hint in members}
            if set(by_index) != set(range(count)) or len(by_index) != len(members):
                raise IRVerificationError(
                    f"rdata group {group_name!r} requires indices 0..{count - 1} with no duplicates.",
                    stage=self.module.stage,
                )
            reference = by_index[0].type
            for index in range(count):
                node = by_index[index]
                if node.type != reference:
                    raise IRVerificationError(
                        f"rdata group {group_name!r} members must have one physical type.",
                        stage=self.module.stage,
                        node_id=node.id,
                    )
                ids = []
                for _leaf, (buffer_id, value_type, field) in enumerate(_leaf_types(node.id, node.type)):
                    shape = _maximum_shape(value_type, self.module.stage, node.id)
                    required_alignment = self._required_alignment(node.id, leaf=buffer_id)
                    # Group members keep independent physical identities so
                    # layout equivalence can never deduplicate distinct layer
                    # values; their offsets stay contiguous.
                    physical_id = self._new_physical("rdata")
                    storage_kind = (
                        DistributedBufferStorageKind.CANONICAL_GLOBAL
                        if self._requires_canonical_global(node, value_type)
                        else _distributed_storage_kind(
                            value_type,
                            "rdata",
                            "readonly_data_group_member",
                            rdata_chip_sharding=self.rdata_chip_sharding,
                        )
                    )
                    member_nbytes = _physical_nbytes(
                        value_type,
                        shape,
                        "rdata",
                        "readonly_data_group_member",
                        storage_kind=storage_kind,
                    )
                    self._allocate_readonly_owner(
                        buffer_id, physical_id,
                        member_nbytes,
                        alignment=required_alignment,
                    )
                    ids.append(
                        self._add_descriptor(
                            buffer_id,
                            value_type,
                            shape,
                            "rdata",
                            node.id,
                            field=field,
                            physical_id=physical_id,
                            weight_key=self._rdata_key(node),
                            offset=self._allocation(physical_id).offset,
                            rdata_group=group_name,
                            group_index=index,
                            group_count=count,
                            role="readonly_data_group_member",
                            alignment=required_alignment,
                            distributed_storage_kind=storage_kind,
                            fused_weight_keys=node.attrs.get("fused_keys", ()),
                        )
                    )
                self.bindings[node.id] = tuple(ids)

        # Index each bank field's row-0 member so a row access can bind to it
        # and let codegen stride by the runtime row index.
        self.bank_group_members = {}
        self.bank_group_rows = {}
        for node in bank_nodes:
            bank_id = str(node.metadata["parameter_bank"])
            field_index = int(node.metadata["bank_field_index"])
            leaves = self.bindings.get(node.id, ())
            row_index = int(node.metadata["bank_row"])
            self.bank_group_rows.setdefault(bank_id, {}).setdefault(field_index, {}).setdefault(row_index, []).extend(
                leaves
            )
            if row_index != 0:
                continue
            self.bank_group_members.setdefault(bank_id, {}).setdefault(field_index, []).extend(leaves)
        self.bank_group_members = {
            bank: {index: tuple(values) for index, values in fields.items()}
            for bank, fields in self.bank_group_members.items()
        }

    def _allocate_readonly_owner(self, buffer_id, physical_id, nbytes, *, alignment):
        if self.pinned_readonly_allocations is None:
            self._allocate_rdata_physical(physical_id, nbytes, alignment=alignment)
            return
        allocation = self.pinned_readonly_allocations.get(buffer_id)
        if (allocation is None or allocation.nbytes != nbytes
                or allocation.memory_space != self.rdata_space.name
                or allocation.alignment != max(self.rdata_space.granularity, alignment)):
            raise IRVerificationError(
                f"Pinned readonly allocation does not match owner {buffer_id!r}.",
                stage=self.module.stage, node_id=buffer_id,
            )
        self.physical_buffers[physical_id] = replace(allocation, id=physical_id)

    def _requires_canonical_global(self, node, value_type) -> bool:
        """Whether an rdata root must expose module-global coordinates.

        A parameter-bank row is selected at runtime, so every consumer
        addresses it from the module-global base instead of a shard-local
        origin. That holds whether or not the stored member itself carries a
        distribution, which is why this is checked before the distributed
        storage-kind rules.
        """
        if not isinstance(value_type, DistributedType):
            # An undistributed root already exposes its whole allocation;
            # canonical-global is only representable for distributed storage.
            return False
        return node.id in self.canonical_global_values or str(node.metadata.get("canonical_global", "")) == "true"

    def _consumed_bank_field_types(self, bank_id: str) -> dict:
        """Return the type each field's row projection is consumed at.

        AutoDistributed gives a projection its own distributed type while the
        schema records the logical one. Storage must match the consumer so a
        row access can alias the member without a physical conversion.
        """
        banks = {bank_id}
        for node in self.module.nodes:
            if node.op != "control.for":
                continue
            region = self.module.function_map.get(str(node.attrs.get("callee", "")))
            if region is None:
                continue
            for parameter, actual in zip(region.parameters[1:], node.inputs[3:], strict=True):
                if actual in banks:
                    banks.add(parameter)
        rows = {
            node.id
            for node in self.module.nodes
            if node.op in {"control.bank_get", "tir.bank_get"} and node.inputs[0] in banks
        }
        return {
            int(node.attrs["index"]): node.type
            for node in self.module.nodes
            if node.op == "builtin.get_item" and node.inputs and node.inputs[0] in rows
        }

    def _canonical_bank_field_indices(self, bank_id: str) -> frozenset[int]:
        """Return the field indices whose row projection needs a global base.

        A row is selected at runtime, so every consumer addresses it from the
        module-global rdata base rather than from a shard-local origin. Views
        built on such a row therefore require canonical coordinates, exactly
        as an undistributed rdata root does.
        """
        return self._consumed_bank_field_indices(bank_id)

    def _consumed_bank_field_indices(self, bank_id: str) -> frozenset[int]:
        """Return the field indices read through this bank's row accesses."""
        banks = {bank_id}
        for node in self.module.nodes:
            if node.op != "control.for":
                continue
            region = self.module.function_map.get(str(node.attrs.get("callee", "")))
            if region is None:
                continue
            for parameter, actual in zip(region.parameters[1:], node.inputs[3:], strict=True):
                if actual in banks:
                    banks.add(parameter)
        rows = {
            node.id
            for node in self.module.nodes
            if node.op in {"control.bank_get", "tir.bank_get"} and node.inputs[0] in banks
        }
        return frozenset(
            int(node.attrs["index"])
            for node in self.module.nodes
            if node.op == "builtin.get_item" and node.inputs and node.inputs[0] in rows
        )

    def _rdata_node_nbytes(self, node) -> int:
        return sum(
            _physical_nbytes(
                value_type,
                _maximum_shape(value_type, self.module.stage, node.id),
                "rdata",
                "readonly_data",
                storage_kind=DistributedBufferStorageKind.CANONICAL_GLOBAL
                if self._requires_canonical_global(node, value_type)
                else _distributed_storage_kind(
                    value_type, "rdata", "readonly_data", rdata_chip_sharding=self.rdata_chip_sharding
                ),
            )
            for _, value_type, _ in _leaf_types(node.id, node.type)
        )

    @staticmethod
    def _rdata_key(node):
        return (
            node.id
            if node.op == "builtin.const_asset"
            else str(node.attrs.get("key", node.attrs.get("weight_key", node.id)))
        )
