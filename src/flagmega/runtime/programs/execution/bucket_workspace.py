# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Plan shared and borrowed workspace for compiled buckets."""

import os

from flagmega.errors import RuntimeContractError
from flagmega.ir.bufferization.memory_pool import AffinePoolSize
from flagmega.runtime.entries.tensor_abi import _torch
from flagmega.runtime.memory.host_staging import packed_prefill_staging_nbytes


class BucketWorkspace:
    """Plan shared and borrowed workspace for compiled buckets."""

    def _should_borrow_prefill_workspace(self, torch, device) -> bool:
        from flagmega.runtime.programs.execution.host_staged_buckets import HostStagedMultiBucketRuntime

        if (not isinstance(self, HostStagedMultiBucketRuntime)
                or "expert_bank" not in self.manifest
                or torch.device(device).type != "cuda"):
            return False
        decode_ws = int(self._descriptors[self._small_t_bucket_id]["workspace_nbytes"])
        prefill_ids = self._prefill_bucket_ids
        max_prefill_ws = max(int(self._descriptors[bucket]["workspace_nbytes"]) for bucket in prefill_ids)
        if max_prefill_ws <= decode_ws:
            return False
        from flagmega.ir.tir import WorkspaceLifetime

        zeroed_role = WorkspaceLifetime.PERSISTENT_ZEROED.buffer_role
        for bucket in prefill_ids:
            prefill_rt = self._runtimes[bucket]
            if any(value.role == zeroed_role for value in getattr(prefill_rt.buffer_plan, "buffers", ())):
                return False
            if prefill_rt._expert_bank is None or prefill_rt._expert_bank.nvfp4 is None:
                return False
        return True

    def _prefill_staging_slot_nbytes(self, tokens: int) -> int:
        from math import prod

        descriptor = self.manifest.get("host_staging") or {}
        dtype_sizes = {"float32": 4, "bfloat16": 2, "float16": 2, "int32": 4, "int64": 8, "uint8": 1}
        extent = -(-(tokens * 4) // 256) * 256
        for table in descriptor.get("tables", ()):
            width = prod(table["host_shape"][1:]) if len(table["host_shape"]) > 1 else 1
            itemsize = dtype_sizes[table["host_dtype"]]
            extent = -(-(extent + tokens * width * itemsize) // 256) * 256
        embedding = descriptor.get("token_embedding")
        if embedding is not None:
            width = prod(embedding["host_shape"][1:]) if len(embedding["host_shape"]) > 1 else int(embedding["width"])
            extent = -(-(extent + tokens * width * 2) // 256) * 256
        return extent

    def _prefill_staging_nbytes(self, tokens):
        descriptor = self.manifest.get("host_staging") or {}
        packed_bytes = (packed_prefill_staging_nbytes(descriptor, tokens)
                        if self.manifest.get("target") == "nvidia-sm120" else 0)
        return 2 * self._prefill_staging_slot_nbytes(tokens) + packed_bytes

    def _bucket_metadata(self, bucket):
        if bucket is None:
            return {}
        desc = getattr(self, "_descriptors", {}).get(bucket, {})
        meta = desc.get("metadata")
        if meta:
            return meta
        serve_ir = desc.get("serve_ir")
        if isinstance(serve_ir, dict) and serve_ir.get("metadata"):
            return serve_ir["metadata"]
        runtime = getattr(self, "_runtimes", {}).get(bucket)
        ir_module = getattr(runtime, "ir_module", None)
        return getattr(ir_module, "metadata", {}) or {}

    def _prefill_auxiliary_specs(self, tokens, *, bucket=None, external_taps=False):
        decode_module = getattr(getattr(self, "_decode", None), "ir_module", None)
        metadata = getattr(decode_module, "metadata", None) or self._bucket_metadata(self._small_t_bucket_id)
        if "dflash_tap_layers" not in metadata:
            return ()
        torch = _torch()
        taps_only = self._bucket_metadata(bucket).get("prefill_taps_only") is True
        tap_rows = self._prefill_tap_rows(tokens, bucket)
        taps = () if external_taps else (((tap_rows, 10240), torch.bfloat16),)
        return taps if taps_only else (*taps, ((tokens, 2048), torch.float32))

    def _prefill_tap_rows(self, tokens, bucket):
        metadata = self._bucket_metadata(bucket)
        return min(tokens, metadata.get("prefill_tap_window", tokens))

    def _prefill_auxiliary_nbytes(self, tokens, *, bucket=None, external_taps=False):
        return sum(rows * width * dtype.itemsize for (rows, width), dtype in
                   self._prefill_auxiliary_specs(tokens, bucket=bucket, external_taps=external_taps))

    def _build_prefill_borrow_plans(self) -> dict[str, dict[str, int]]:
        plans = {}
        bank = self._runtimes[self._small_t_bucket_id]._expert_bank
        slot_bytes = bank.nvfp4.slot_bytes if bank is not None and bank.nvfp4 is not None else 0
        has_cold = bank is not None and bank.cold_bytes > 0 and slot_bytes > 0
        for bucket_id in self._prefill_bucket_ids:
            desc = self._descriptors[bucket_id]
            cap = int(desc["ranges"]["tokens"][1])
            ws_nbytes = int(desc["workspace_nbytes"])
            ws_aligned = -(-ws_nbytes // 256) * 256
            if has_cold:
                full_slots = int(os.environ.get("FLAGMEGA_PREFILL_COLD_STAGE_SLOTS", "32"))
                if not 32 <= full_slots <= 64:
                    raise RuntimeContractError("Prefill cold staging slots must be between 32 and 64.")
                cold_banks, cold_slots = (4, full_slots) if cap >= 2048 else (2, 8)
                cold_nbytes = cold_banks * cold_slots * slot_bytes
            else:
                cold_banks = cold_slots = cold_nbytes = 0
            cold_offset = ws_aligned
            staging_offset = -(-(cold_offset + cold_nbytes) // 256) * 256
            staging_nbytes = self._prefill_staging_nbytes(cap)
            plans[bucket_id] = {
                "ws_nbytes": ws_nbytes,
                "cold_offset": cold_offset,
                "cold_nbytes": cold_nbytes,
                "cold_banks": cold_banks,
                "cold_slots": cold_slots,
                "staging_offset": staging_offset,
                "staging_nbytes": staging_nbytes,
                "total_bytes": staging_offset + staging_nbytes + self._prefill_auxiliary_nbytes(cap, bucket=bucket_id),
            }
        return plans

    def _workspace_nbytes_for(self, bucket_id: str, tokens: int | None = None) -> int:
        desc = self._descriptors[bucket_id]
        if tokens is None:
            return int(desc["workspace_nbytes"])
        end = 0
        for layout in desc["workspace_pools"].values():
            affine = layout.get("affine")
            if affine is not None and affine.get("symbol") == "tokens":
                need = min(
                    int(layout["nbytes"]),
                    AffinePoolSize.from_data(affine).nbytes_for(tokens),
                )
            else:
                need = int(layout["nbytes"])
            end = max(end, int(layout["offset"]) + need)
        return end

    def _dynamic_prefill_borrow_plan(self, bucket_id: str, tokens: int, *, external_taps=False) -> dict[str, int]:
        max_plan = self._prefill_borrow_plans[bucket_id]
        bank = self._runtimes[self._small_t_bucket_id]._expert_bank
        slot_bytes = bank.nvfp4.slot_bytes if bank is not None and bank.nvfp4 is not None else 0
        has_cold = max_plan["cold_nbytes"] > 0 and slot_bytes > 0
        ws_nbytes = self._workspace_nbytes_for(bucket_id, tokens)
        ws_aligned = -(-ws_nbytes // 256) * 256
        if has_cold:
            if tokens <= 512:
                want_banks, want_slots = 2, 8
            elif tokens <= 1024:
                want_banks, want_slots = 2, 16
            elif tokens <= 2048:
                want_banks, want_slots = 4, 16
            else:
                want_banks, want_slots = 4, max_plan["cold_slots"]
            cold_banks = min(want_banks, max_plan["cold_banks"])
            cold_slots = min(want_slots, max_plan["cold_slots"])
            cold_nbytes = cold_banks * cold_slots * slot_bytes
        else:
            cold_banks = cold_slots = cold_nbytes = 0
        cold_offset = ws_aligned
        staging_offset = -(-(cold_offset + cold_nbytes) // 256) * 256
        staging_nbytes = self._prefill_staging_nbytes(tokens)
        auxiliary_nbytes = self._prefill_auxiliary_nbytes(tokens, bucket=bucket_id, external_taps=external_taps)
        return {
            "ws_nbytes": ws_nbytes,
            "cold_offset": cold_offset,
            "cold_nbytes": cold_nbytes,
            "cold_banks": cold_banks,
            "cold_slots": cold_slots,
            "staging_offset": staging_offset,
            "staging_nbytes": staging_nbytes,
            "auxiliary_nbytes": auxiliary_nbytes,
            "total_bytes": staging_offset + staging_nbytes + auxiliary_nbytes,
        }

    def _workspace_pool_views(self, bucket_id: str, slab, *, tokens: int | None = None):
        views = {}
        for name, layout in self._descriptors[bucket_id]["workspace_pools"].items():
            affine = layout.get("affine")
            if tokens is not None and affine is not None and affine.get("symbol") == "tokens":
                nbytes = min(
                    int(layout["nbytes"]),
                    AffinePoolSize.from_data(affine).nbytes_for(tokens),
                )
            else:
                nbytes = int(layout["nbytes"])
            view = slab.narrow(0, layout["offset"], nbytes)
            if view.data_ptr() % layout["alignment"]:
                raise RuntimeContractError(f"Workspace pool {name!r} has an unaligned device base.")
            views[name] = view
        return views
