# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind readonly expert-bank rows to physical owner storage."""

from __future__ import annotations

from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization import AliasKind
from flagmega.ir.core.model import RefType


class ExpertBankPlanning:
    def _plan_bank_row(self, function, node, live_start, live_end):
        """Resolve constants exactly; retain the supported loop-row ABI.

        The group members are contiguous and identically typed, so a runtime
        row index is a byte stride away. Codegen reads the row index from the
        loop and applies that stride; recording the group identity here is
        what lets it do so.
        """
        bank_id = self._bank_of_value(node.inputs[0])
        if bank_id is None:
            raise IRVerificationError(
                f"Bank row {node.id!r} does not resolve to parameter-bank storage.",
                stage=self.module.stage,
                node_id=node.id,
            )
        members = self.bank_group_members.get(bank_id, {})
        schema = self.module.node_map[bank_id].attrs["schema"]
        from flagmega.compiler.core.passes.tir.bufferize.analysis.bank_indexing import bank_row_index

        selected_row = bank_row_index(self.module, function, node, bank_id)
        row_types = {
            index: value for index, value in enumerate(node.type.fields if hasattr(node.type, "fields") else ())
        }
        ids: list[str] = []
        for index, field in enumerate(schema.fields):
            leaves = members.get(index)
            if leaves is not None and selected_row is not None:
                leaves = tuple(self.bank_group_rows[bank_id][index][selected_row])
            if leaves is None:
                # A literal field, or one whose transform was absorbed into a
                # fused field, has no stored rows. Plan it at the type the row
                # declares so the value binding still matches its IR type.
                declared = row_types.get(index, field.type)
                # A row view is consumed by a later call, so its storage must
                # stay live until that last use.  Planning it at [0, 0] lets a
                # callee's pool frame overlap bytes the call itself still
                # reads, which corrupts the row during the call.
                ids.extend(
                    self._plan_value(
                        function,
                        f"{node.id}.{index}",
                        declared,
                        live_start,
                        live_end,
                        frozenset(),
                        prefix=f"{node.id}.{index}",
                    )
                )
                continue
            for leaf_index, source_id in enumerate(leaves):
                source = self.descriptors[source_id]
                buffer_id = f"{node.id}.{index}" + (f".{leaf_index}" if len(leaves) > 1 else "")
                view = source.subview(
                    buffer_id,
                    dtype=source.dtype,
                    shape=source.shape,
                    strides=source.strides,
                    byte_offset=0,
                    byte_size=source.nbytes,
                    source_node=node.id,
                    role="parameter_bank_row",
                    logical_shape=source.logical_shape,
                )
                self.descriptors[buffer_id] = view
                self.alias_analysis.add_alias(
                    buffer_id, source_id, byte_offset=0, nbytes=source.nbytes, kind=AliasKind.VIEW
                )
                ids.append(buffer_id)
        return tuple(ids)

    def _bank_of_value(self, value_id):
        node = self.module.node_map.get(value_id)
        if node is None:
            return None
        if node.op in {"builtin.parameter_bank", "tir.parameter_bank"}:
            return node.id
        for owner in self.module.nodes:
            if owner.op != "control.for":
                continue
            region = self.module.function_map.get(str(owner.attrs.get("callee", "")))
            if region is None:
                continue
            for parameter, actual in zip(region.parameters[1:], owner.inputs[3:], strict=True):
                if parameter == value_id:
                    return self._bank_of_value(actual)
        return None

    def _parameter_bank_rdata_nodes(self):
        """Synthesize one readonly member per bank row and field."""
        from flagmega.ir.core.model import Node

        result = []
        for node in self.module.nodes:
            if node.op not in {"builtin.parameter_bank", "tir.parameter_bank"}:
                continue
            schema = node.attrs["schema"]
            rows = node.attrs["rows"]
            source = str(node.attrs["source"])
            # Only a field some row projection actually reads needs storage.
            # A field whose transform was absorbed into a fused one is dead,
            # and giving it rdata would claim the same checkpoint tensor twice.
            consumed = self._consumed_bank_field_indices(node.id)
            canonical_fields = self._canonical_bank_field_indices(node.id)
            consumed_types = self._consumed_bank_field_types(node.id)
            for index, field in enumerate(schema.fields):
                if field.transform != "checkpoint" or index not in consumed:
                    continue
                for row_index, row in enumerate(rows):
                    keys = row[index] if isinstance(row[index], tuple) else (row[index],)
                    # A fused field is one physical buffer per row: the
                    # program concatenates its parts offline, so storage holds
                    # the fused result, not the individual sources.
                    entries = (
                        tuple(zip(keys, field.stored_types, strict=True)) if len(keys) == 1 else ((keys, field.type),)
                    )
                    for _part, (key, stored) in enumerate(entries):
                        suffix = ""
                        # One stored source keeps the type its row projection
                        # is consumed at, including any distribution, so the
                        # projection aliases the member directly; a fused
                        # field keeps each part's own stored type.
                        member_type = consumed_types.get(index, stored)
                        result.append(
                            Node(
                                f"{node.id}.{field.name}{suffix}.row{row_index}",
                                "builtin.weight",
                                (),
                                member_type,
                                attrs={
                                    "name": key if isinstance(key, str) else key[0],
                                    "source": source,
                                    "key": key if isinstance(key, str) else key[0],
                                    **({} if isinstance(key, str) else {"fused_keys": tuple(key)}),
                                },
                                metadata={
                                    "parameter_bank": node.id,
                                    "bank_field": field.name,
                                    "bank_field_index": index,
                                    "bank_row": row_index,
                                    "canonical_global": ("true" if index in canonical_fields else "false"),
                                    "rdata_group": {
                                        "name": f"{node.id}.{field.name}{suffix}",
                                        "index": row_index,
                                        "count": len(rows),
                                    },
                                },
                            )
                        )
        return tuple(result)


def _is_parameter_bank(value_type) -> bool:
    """Return whether a type is readonly parameter-bank storage."""
    return isinstance(value_type, RefType) and value_type.name == "parameter_bank"
