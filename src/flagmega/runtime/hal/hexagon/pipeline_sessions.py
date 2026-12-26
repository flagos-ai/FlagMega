# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Allocate and group FastRPC sessions and accelerator buffers."""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from typing import Any

from flagmega.runtime.hal.hexagon.pipeline_part import HexagonPart, _host_total_ram_gb, read_rdata


class HexagonPipelineSessions:
    """Allocate and group FastRPC sessions and accelerator buffers."""

    def _init_per_part_sessions(self, parsed_parts, sets):
        for index, (artifact, library) in enumerate(parsed_parts):
            if sets:
                library = Path(sets[0][index]) / "libflagmega_programs.so"
                if not library.is_file():
                    raise ValueError(
                        f"{library} is missing: build it with build_hexagon_program_library "
                        "from the decode and prefill sources."
                    )
            if library is None:
                manifest = json.loads((artifact / "artifact.json").read_text())
                library = artifact / manifest["codegen"]["library"]
            self.parts.append(HexagonPart(index, artifact, library))
        self.prefill_sets = {}
        for number, artifacts in enumerate(sets):
            chain = [
                HexagonPart(index, artifact, None, shared_states=self.parts[index], program=1 + number)
                for index, artifact in enumerate(artifacts)
            ]
            chunks = {int(p.metadata.get("tokens_per_call", 1)) for p in chain}
            self.prefill_sets.setdefault(chunks.pop() if len(chunks) == 1 else 0, []).append(chain)

    @staticmethod
    def _normalize_session_groups(session_groups, num_parts):
        normalized_groups, covered = [], []
        for g in session_groups:
            if (isinstance(g, tuple) and len(g) == 2
                    and isinstance(g[0], (str, Path)) and not isinstance(g[1], (str, Path))):
                g_lib, g_indices = Path(g[0]), [int(i) for i in g[1]]
            else:
                g_lib, g_indices = None, [int(i) for i in g]
            if not g_indices:
                raise ValueError("Each session group must contain at least one part index.")
            normalized_groups.append((g_lib, g_indices))
            covered.extend(g_indices)
        if sorted(covered) != list(range(num_parts)):
            raise ValueError(
                f"session_groups must partition part indices 0..{num_parts - 1}, got {covered}."
            )
        return normalized_groups

    @staticmethod
    def _resolve_group_library(g_lib, g_indices, parsed_parts, sets):
        if g_lib is None:
            first_art, first_lib = parsed_parts[g_indices[0]]
            if first_lib is not None:
                g_lib = first_lib
            elif sets:
                g_lib = Path(sets[0][g_indices[0]]) / "libflagmega_programs.so"
            else:
                manifest = json.loads((first_art / "artifact.json").read_text())
                g_lib = first_art / manifest["codegen"]["library"]
        if not Path(g_lib).is_file():
            raise ValueError(f"Shared session library {g_lib} is missing.")
        return Path(g_lib)


    @staticmethod
    def _allocate_group_overflow(sess, group_ov, parsed_parts, rdata_bufs):
        ov_slot, ov_hosts, ov_nbytes = None, {}, {}
        if not group_ov:
            return ov_slot, ov_hosts, ov_nbytes
        import numpy as np
        max_ov = 0
        for idx in group_ov:
            artifact = parsed_parts[idx][0]
            manifest = json.loads((artifact / "artifact.json").read_text())
            pools = {p["name"]: p for p in manifest["codegen"]["runtime_binding"]["pools"]}
            if "rdata" in pools:
                nb = int(pools["rdata"]["nbytes"])
                ov_nbytes[idx] = nb
                max_ov = max(max_ov, nb)
                ov_hosts[idx] = np.fromfile(artifact / manifest["rdata"]["image"], dtype=np.uint8)
                if ov_hosts[idx].nbytes < nb:
                    padded = np.zeros(nb, dtype=np.uint8)
                    padded[:ov_hosts[idx].nbytes] = ov_hosts[idx]
                    ov_hosts[idx] = padded
        if max_ov > 0:
            slot_buf = sess.allocate(max_ov)
            sess.set_host_access(slot_buf, False)
            ov_slot = {"buffer": slot_buf, "resident": None, "warmed_programs": set()}
            for idx in group_ov:
                if idx in ov_nbytes:
                    rdata_bufs[idx] = slot_buf
        return ov_slot, ov_hosts, ov_nbytes

    @staticmethod
    def _allocate_group_rdata_and_scratch(sess, g_indices, parsed_parts, sets, overflow_set,
                                          rdata_bufs):
        delayed = os.environ.get("FLAGMEGA_HEXAGON_DELAYED_MMAP") == "1"
        for idx in g_indices:
            if idx in overflow_set:
                continue
            artifact = parsed_parts[idx][0]
            manifest = json.loads((artifact / "artifact.json").read_text())
            pools = {p["name"]: p for p in manifest["codegen"]["runtime_binding"]["pools"]}
            if "rdata" in pools:
                buf = sess.allocate(int(pools["rdata"]["nbytes"]))
                if delayed:
                    read_rdata(artifact, manifest, buf.tensor())
                    sess.set_host_access(buf, False)
                rdata_bufs[idx] = buf
        if not delayed:
            return False, None
        max_scratch = {}
        for idx in g_indices:
            for art in [parsed_parts[idx][0]] + [Path(s[idx]) for s in sets]:
                m = json.loads((art / "artifact.json").read_text())
                for p in m["codegen"]["runtime_binding"]["pools"]:
                    st = p["storage"]
                    if st in ("workspace", "block_local_data"):
                        max_scratch[st] = max(max_scratch.get(st, 0), int(p["nbytes"]))
        shared_pools = {}
        for st, nb in max_scratch.items():
            buf = sess.allocate(nb)
            buf.tensor().zero_()
            sess.set_host_access(buf, False)
            shared_pools[st] = buf
        return True, shared_pools

    @staticmethod
    def _alias_prefill_hidden_buffers(chain, part, index, total_artifacts):
        if not chain or chain[-1].session is not part.session or len(chain[-1].results) != 1:
            return
        prev = chain[-1]
        out_name, in_name = prev.results[0], part.first_name
        if (prev.views[out_name].shape != part.views[in_name].shape
                or prev.views[out_name].dtype != part.views[in_name].dtype):
            return
        out_buf = prev.buffer(out_name)
        old_in_buf = part.buffer(in_name)
        part.arguments[part._signature.index(in_name)] = (out_buf, 0)
        part.views[in_name] = prev.views[out_name]
        if old_in_buf is not out_buf:
            part.session.free(old_in_buf)
        part.session.set_host_access(out_buf, False)
        if len(chain) < 2 or index + 1 >= total_artifacts or len(part.results) != 1:
            return
        prev2 = chain[-2]
        p_out, p2_out = part.results[0], prev2.results[0]
        if (prev2.session is part.session and len(prev2.results) == 1
                and prev2.views[p2_out].shape == part.views[p_out].shape
                and prev2.views[p2_out].dtype == part.views[p_out].dtype):
            reuse_buf = prev2.buffer(p2_out)
            old_out_buf = part.buffer(p_out)
            if reuse_buf is not out_buf and old_out_buf is not reuse_buf:
                part.arguments[part._signature.index(p_out)] = (reuse_buf, 0)
                part.views[p_out] = prev2.views[p2_out]
                part.session.free(old_out_buf)

    def _init_shared_sessions(self, parsed_parts, sets, session_groups, w8_enable, overflow_parts):
        from flagmega.runtime.hal.hexagon.hal import HexagonDeviceHal

        normalized_groups = self._normalize_session_groups(session_groups, len(parsed_parts))
        built_parts = [None] * len(parsed_parts)
        group_pos, group_shared_pools = {}, {}
        for g_idx, (g_lib, g_indices) in enumerate(normalized_groups):
            resolved_lib = self._resolve_group_library(g_lib, g_indices, parsed_parts, sets)
            sess = HexagonDeviceHal().open_session(str(resolved_lib), session=g_idx)
            self._owned_sessions.append(sess)
            rdata_bufs = {}
            overflow_set = {int(i) for i in (overflow_parts or ())}
            group_ov = [idx for idx in g_indices if idx in overflow_set]
            ov_slot, ov_hosts, ov_nbytes = self._allocate_group_overflow(sess, group_ov, parsed_parts, rdata_bufs)
            rdata_preloaded, shared_pools = self._allocate_group_rdata_and_scratch(
                sess, g_indices, parsed_parts, sets, overflow_set, rdata_bufs
            )
            shared_dummy_paged = {}
            for local_i, idx in enumerate(g_indices):
                artifact = parsed_parts[idx][0]
                is_ov = idx in ov_hosts
                if not is_ov and idx in rdata_bufs:
                    self._w8_rdata_by_session.setdefault(id(sess), []).append(rdata_bufs[idx])
                built_parts[idx] = HexagonPart(
                    idx, artifact, None, program=local_i, session=sess,
                    rdata_buffer=rdata_bufs.get(idx), shared_pools=shared_pools,
                    rdata_preloaded=rdata_preloaded or is_ov,
                    rdata_offset=((idx + 1) << 32) if (is_ov or w8_enable) else 0,
                    overflow_slot=ov_slot if is_ov else None,
                    overflow_id=idx if is_ov else None,
                    overflow_host=ov_hosts.get(idx),
                    overflow_nbytes=ov_nbytes.get(idx, 0),
                    shared_dummy_paged=shared_dummy_paged,
                )
                group_pos[idx] = (len(g_indices), local_i)
                group_shared_pools[idx] = shared_pools
        self.parts = built_parts
        self.prefill_sets = {}
        for number, artifacts in enumerate(sets):
            chain = []
            for index, artifact in enumerate(artifacts):
                g_size, local_i = group_pos[index]
                part = HexagonPart(
                    index, artifact, None, shared_states=self.parts[index],
                    program=(1 + number) * g_size + local_i, shared_pools=group_shared_pools.get(index),
                )
                self._alias_prefill_hidden_buffers(chain, part, index, len(artifacts))
                chain.append(part)
            chunks = {int(p.metadata.get("tokens_per_call", 1)) for p in chain}
            self.prefill_sets.setdefault(chunks.pop() if len(chunks) == 1 else 0, []).append(chain)

    def _register_w8a8_arenas(self, w8_enable: bool, w8_mb_env: str | None) -> None:
        if not (w8_enable and w8_mb_env != "0" and self.prefill_tokens >= 128):
            return
        total_rdata = sum(
            int(p.manifest.get("rdata", {}).get("nbytes", 0)) for p in self.parts if p.session is not None
        )
        dense_only_large = w8_mb_env is None and total_rdata > (4608 << 20) and _host_total_ram_gb() >= 40.0
        if not (w8_mb_env is not None or total_rdata <= (4608 << 20) or dense_only_large):
            return
        delayed_mode = os.environ.get("FLAGMEGA_HEXAGON_DELAYED_MMAP") == "1"
        pf_chain = self.prefill_sets.get(self.prefill_tokens, ())
        sess_parts: dict[int, list[Any]] = {}
        for p in pf_chain:
            if p.session is not None:
                sess_parts.setdefault(id(p.session), []).append(p)
        for parts_in_sess in sess_parts.values():
            self._register_session_w8a8_arena(
                parts_in_sess, total_rdata, dense_only_large, delayed_mode, w8_mb_env
            )

    @staticmethod
    def _register_dense_only_arena(sess, parts_in_sess, total_rdata, mapped_b):
        mcdm_cap_b = int(min(_host_total_ram_gb() * 0.62, 27.5) * (1 << 30))
        budget_rem = min(3072 << 20, max(0, mcdm_cap_b - total_rdata - mapped_b))
        for pf_p in parts_in_sess:
            if budget_rem < (64 << 20):
                break
            n_layers = len(pf_p.metadata.get("imported_layer_indices", ()))
            if n_layers <= 0:
                continue
            rb = int(pf_p.manifest.get("rdata", {}).get("nbytes", 0))
            need = min(256 << 20, max(64 << 20, ((n_layers * 56 + 63) // 64) * (64 << 20)))
            headroom = max(0, (3072 << 20) - rb - mapped_b)
            target = (min(need, headroom, budget_rem) // (64 << 20)) * (64 << 20)
            if target >= (64 << 20):
                reg = sess.register_w8a8_arena(target, max_slab_bytes=target, bind_program=pf_p.program)
                budget_rem = max(0, budget_rem - reg)

    def _register_session_w8a8_arena(self, parts_in_sess, total_rdata, dense_only_large, delayed_mode, w8_mb_env):
        sess = parts_in_sess[0].session
        can_set_delayed = getattr(sess._host, "fmh_set_delayed", None) is not None
        sess_rdata = self._w8_rdata_by_session.get(id(sess), [])
        rdata_ids = {id(b) for b in sess_rdata}
        mapped_b = sum(b.nbytes for b in sess._buffers.values() if id(b) not in rdata_ids)
        sess_rdata_b = sum(b.nbytes for b in sess_rdata)
        max_arena_b = 0
        if dense_only_large:
            if delayed_mode or can_set_delayed:
                self._register_dense_only_arena(sess, parts_in_sess, total_rdata, mapped_b)
        elif (delayed_mode or can_set_delayed) and w8_mb_env is None:
            for pf_p in parts_in_sess:
                rb = int(pf_p.manifest.get("rdata", {}).get("nbytes", 0))
                need = int(rb * 1.65)
                headroom = max(0, (3648 << 20) - rb - mapped_b)
                target = (min(need, headroom, 2048 << 20) // (64 << 20)) * (64 << 20)
                if target > 0:
                    reg = sess.register_w8a8_arena(
                        target, max_slab_bytes=512 << 20, bind_program=pf_p.program
                    )
                    max_arena_b = max(max_arena_b, reg)
            if can_set_delayed and sess_rdata:
                if sess_rdata_b + mapped_b + max_arena_b <= (3712 << 20):
                    try:
                        for b in sess_rdata:
                            sess.set_delayed(b, False)
                        self._rdata_is_delayed = False
                    except Exception:
                        for b in sess_rdata:
                            with contextlib.suppress(Exception):
                                sess.set_delayed(b, True)
                elif sess_rdata_b + mapped_b <= (3712 << 20):
                    self._dynamic_rdata_sessions.append((sess, sess_rdata))
        else:
            rb = sum(int(p.manifest.get("rdata", {}).get("nbytes", 0)) for p in parts_in_sess)
            max_rb = max(int(p.manifest.get("rdata", {}).get("nbytes", 0)) for p in parts_in_sess)
            if w8_mb_env is not None:
                target = int(w8_mb_env) << 20
            else:
                need = int(rb * 1.15)
                if delayed_mode:
                    headroom = max(0, (3712 << 20) - max_rb - mapped_b)
                    target = (min(need, headroom, 1536 << 20) // (128 << 20)) * (128 << 20)
                else:
                    target = min(need, 2048 << 20)
            if target > 0:
                sess.register_w8a8_arena(target)
