# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Load verified compiler artifacts into FastRPC buffers."""

from __future__ import annotations

import ctypes
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_MEMCPY_POOL: ThreadPoolExecutor | None = None

_PRESTAGE_POOL: ThreadPoolExecutor | None = None

_PLE_PREFETCH_POOL: ThreadPoolExecutor | None = None



def _host_total_ram_gb() -> float:
    """Return total physical host RAM in GiB (0.0 if unavailable)."""
    try:
        if os.name == "nt":
            class _MEMSTAT(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            st = _MEMSTAT()
            st.dwLength = ctypes.sizeof(_MEMSTAT)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return float(st.ullTotalPhys) / float(1 << 30)
        elif hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            psize = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and psize > 0:
                return float(pages * psize) / float(1 << 30)
    except Exception:
        pass
    return 0.0


def _fast_memmove(dst_addr: int, src_addr: int, nbytes: int, *, max_workers: int | None = None) -> None:
    """Multi-threaded copying for large overflow rdata staging (>= 64 MiB)."""
    if nbytes < (64 << 20):
        ctypes.memmove(dst_addr, src_addr, nbytes)
        return
    global _MEMCPY_POOL
    default_w = min(8, os.cpu_count() or 4)
    workers = default_w if max_workers is None else max(1, min(default_w, int(max_workers)))
    if workers <= 1:
        ctypes.memmove(dst_addr, src_addr, nbytes)
        return
    if _MEMCPY_POOL is None:
        _MEMCPY_POOL = ThreadPoolExecutor(max_workers=default_w)
    chunk = ((nbytes + workers - 1) // workers + 4095) & ~4095
    futs = []
    for off in range(0, nbytes, chunk):
        sz = min(chunk, nbytes - off)
        futs.append(_MEMCPY_POOL.submit(ctypes.memmove, dst_addr + off, src_addr + off, sz))
    for f in futs:
        f.result()

SOURCE_LAYOUT = "sha256-source-layout/v1"

def read_rdata(artifact, manifest, view, module=None):
    """Write an artifact's readonly pool into view (host-mapped uint8 bytes).

    A source-layout index (rdata index v5: a GGUF or safetensors build records
    its weights as checkpoint byte ranges and leaves them as holes in the
    image) is fused from the artifact's source snapshots, verified first, as
    FlagMega's other runtimes load it (runtime/source_rdata.load_source_rdata).
    """
    from flagmega.artifacts.readonly import read_rdata_index
    assets = Path(artifact) / "assets"
    if read_rdata_index(assets).get("digest_kind") != SOURCE_LAYOUT:
        with open(Path(artifact) / manifest["rdata"]["image"], "rb") as image:
            image.readinto(memoryview(view.numpy()))
        return
    from flagmega.artifacts.package.reader import load_artifact
    from flagmega.artifacts.readonly import verify_rdata
    from flagmega.runtime.memory.readonly.source_loader import load_source_rdata
    if module is None:
        _, module = load_artifact(artifact, verify_rdata_payload=False)
    index = verify_rdata(assets, module=module, segment=0, reuse_source_proofs=True)
    size = int(index["segment_nbytes"])
    if int(index.get("chip_count", 1)) != 1 or size > view.numel():
        raise ValueError(f"{artifact}: its rdata ({size} bytes, {index.get('chip_count')} chips) does not fit "
                         f"the {view.numel()}-byte pool")
    load_source_rdata(assets, index, module, chip=0, device="cpu", pool=view.narrow(0, 0, size))

def _state_tensors(ref_type, paged_state=None):
    """Host tensors for one RefType entry parameter, in field order.

    The paged-attention reference gets its initial cache bookkeeping (block
    table, sequence lengths, ...); every other state starts at zero, stored as
    raw bytes of the packed field type (vector lanes included)."""
    import torch
    tensors = []
    for field_name, field_type in ref_type.fields:
        if paged_state is not None:
            tensors.append(getattr(paged_state, field_name))
            continue
        dtype = field_type.dtype
        lanes = 1
        if hasattr(dtype, "lanes"):
            for lane in dtype.lanes:
                lanes *= int(lane)
            dtype = dtype.elem_type
        elements = lanes
        for extent in field_type.shape:
            elements *= int(extent.fixed_value)
        tensors.append(torch.zeros(elements, dtype=getattr(torch, dtype.value)))
    return tensors

def _local_type(value_type):
    return getattr(value_type, "tensor", value_type)

class HexagonPart:
    """One artifact in one cDSP session: its states, results and pools in dmabuf."""

    def _build_host_tensors(self, module, signature, pools, artifact):
        import torch

        from flagmega.abi.states.paged_attention import create_paged_attention_state
        from flagmega.ir import RefType
        from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type

        entry = module.function_map[module.entry]
        parameter_types = [_local_type(module.node_map[p].type) for p in entry.parameters]
        host, position, capacity, ref_names, paged_ref_names = {}, 0, None, [], set()
        for value_type in parameter_types:
            is_state = isinstance(value_type, RefType)
            if is_state:
                paged = None
                if value_type.name == "paged_attention_kv_cache":
                    config = paged_attention_state_config_from_type(value_type)
                    paged, capacity = create_paged_attention_state(config), config.max_sequence_length
                tensors = _state_tensors(value_type, paged)
            else:
                dtype = getattr(torch, value_type.dtype.value)
                tensors = [torch.zeros(tuple(d.fixed_value for d in value_type.shape), dtype=dtype)]
            for tensor in tensors:
                host[signature[position]] = tensor
                if is_state:
                    ref_names.append(signature[position])
                    if value_type.name == "paged_attention_kv_cache":
                        paged_ref_names.add(signature[position])
                position += 1
        outputs = [
            t for t in (_local_type(module.node_map[v].type) for v in entry.outputs) if not isinstance(t, RefType)
        ]
        results = [name for name in signature[position:] if name not in pools]
        if len(results) != len(outputs):
            raise ValueError(f"{artifact}: signature {signature} does not match {len(outputs)} entry outputs.")
        for name, value_type in zip(results, outputs, strict=True):
            host[name] = torch.zeros(
                tuple(d.fixed_value for d in value_type.shape),
                dtype=getattr(torch, value_type.dtype.value),
            )
        return host, capacity, results, set(ref_names), paged_ref_names

    def _resolve_shared_rdata(self, artifact, manifest, module, pools, shared_states):
        if shared_states is None or "rdata" not in pools or "rdata" not in shared_states._signature:
            return None
        owner = shared_states.views["rdata"]
        nbytes = int(pools["rdata"]["nbytes"])
        digest = (manifest["rdata"].get("sha256"), manifest["rdata"].get("nbytes"))
        owner_rdata = shared_states.manifest.get("rdata", {})
        owner_digest = (owner_rdata.get("sha256"), owner_rdata.get("nbytes"))
        if digest[0] is not None and digest == owner_digest:
            shared_states._prefix_rdata.add(digest)
        elif digest[0] is None or digest not in shared_states._prefix_rdata:
            from flagmega.artifacts.readonly import read_rdata_index
            index = read_rdata_index(artifact / "assets")
            if index.get("digest_kind") == SOURCE_LAYOUT:
                import torch
                fused = torch.zeros(int(index["segment_nbytes"]), dtype=torch.uint8)
                read_rdata(artifact, manifest, fused, module)
                mine = fused.numpy().tobytes()
            else:
                with open(artifact / manifest["rdata"]["image"], "rb") as image:
                    mine = image.read()
            if len(mine) > owner.numel() or mine != owner[:len(mine)].numpy().tobytes():
                raise ValueError(f"{artifact}: its rdata is not a prefix of the shared part's.")
            shared_states._prefix_rdata.add(digest)
        if nbytes > owner.numel():
            raise ValueError(f"{artifact}: its rdata pool exceeds the shared part's.")
        return shared_states.buffer("rdata"), owner

    def _configure_host_access(self, signature, pools, state_names, shared_states, shared_pools):
        for (buffer, _), name in zip(self.arguments, signature, strict=True):
            pool = pools.get(name)
            if buffer is None:
                continue
            shared = (
                (shared_states is not None and (name in state_names or name == "rdata"))
                or (shared_pools is not None and pool is not None and pool["storage"] in shared_pools)
                or (self._overflow_slot is not None and name == "rdata")
            )
            host_io_names = (self.first_name, "last_row", "ple_rows")
            if name not in host_io_names and name not in self.results and not shared:
                self.session.set_host_access(buffer, False)
            elif not shared and os.name == "nt" and os.environ.get("FLAGMEGA_HEXAGON_DIR_SYNC", "1") == "1":
                if name in host_io_names and name not in self.results:
                    self.session.set_host_access(buffer, 2)  # host->DSP input-only
                elif name in self.results and name != self.first_name:
                    self.session.set_host_access(buffer, 3)  # DSP->host output-only

    def _allocate_buffers(self, signature, pools, host, artifact, manifest, module, state_names, paged_ref_names,
                          unused_paged, shared_states, shared_rdata, rdata_buffer, shared_pools, rdata_preloaded):
        allocated = {}
        for name in sorted(signature, key=lambda item: item != "rdata"):
            pool = pools.get(name)
            if unused_paged and name in paged_ref_names:
                buffer, view = None, host[name]
            elif shared_states is not None and name in state_names:
                buffer, view = shared_states.buffer(name), shared_states.views[name]
            elif shared_rdata is not None and name == "rdata":
                buffer, view = shared_rdata
            elif pool is None:
                value = host[name]
                buffer = self.session.allocate(value.numel() * value.element_size())
                view = buffer.tensor(value.dtype, tuple(value.shape))
                view.copy_(value)
            else:
                if rdata_buffer is not None and pool["storage"] == "rdata":
                    buffer = rdata_buffer
                elif shared_pools is not None and pool["storage"] in shared_pools:
                    buffer = shared_pools[pool["storage"]]
                else:
                    buffer = self.session.allocate(int(pool["nbytes"]))
                view = buffer.tensor()
                if pool["storage"] == "rdata":
                    if not rdata_preloaded:
                        read_rdata(artifact, manifest, view, module)
                elif shared_pools is None or pool["storage"] not in shared_pools:
                    view.zero_()
            self.views[name] = view
            allocated[name] = buffer
        self.arguments = [
            (allocated[name], self._rdata_offset if name == "rdata" else 0)
            for name in signature
        ]

    def __init__(self, index, artifact, library, shared_states=None, program=0, session=None, rdata_buffer=None,
                 shared_pools=None, rdata_preloaded=False, rdata_offset=0, overflow_slot=None, overflow_id=None,
                 overflow_host=None, overflow_nbytes=0, shared_dummy_paged=None):
        """``shared_states``: another part over the same layers whose state
        buffers, rdata buffer (when this artifact's rdata is a byte prefix of
        its) and session this part uses: ``program`` of that part's
        multi-program library. ``session``: an open session (another part's)
        whose library holds this part as ``program``, with this part's own
        states and rdata (several layer ranges in one cDSP process, each rdata
        its own mapping). rdata_buffer: a buffer of session already
        allocated for this part's rdata pool (a caller mapping every part's
        rdata before any state, so large states cannot split the address
        regions the rdata mappings need)."""
        from flagmega.artifacts.package.reader import load_artifact
        from flagmega.runtime.hal.hexagon.hal import HexagonDeviceHal

        artifact = Path(artifact)
        manifest, module = load_artifact(artifact, verify_rdata_payload=False)
        self.target = str(manifest.get("target"))
        if not self.target.startswith("hexagon-") or manifest.get("codegen_backend") != "cpp":
            raise ValueError(f"{artifact} is not a Hexagon C++ artifact (target {self.target!r}).")
        binding = manifest["codegen"]["runtime_binding"]
        signature = list(binding["signature"])
        pools = {pool["name"]: pool for pool in binding["pools"]}
        host, self.capacity, self.results, state_names, paged_ref_names = self._build_host_tensors(
            module, signature, pools, artifact
        )
        self.first_name = signature[0]
        self.metadata, self.manifest, self.artifact = module.metadata, manifest, artifact
        if "last_row" in host:
            host["last_row"].fill_(int(module.metadata.get("tokens_per_call", 1)) - 1)
        layer_types = tuple(module.metadata.get("layer_types") or ())
        unused_paged = bool(layer_types) and "full_attention" not in layer_types and bool(paged_ref_names)
        active_state_names = state_names - paged_ref_names if unused_paged else state_names
        if shared_states is not None:
            if set(shared_states._initial) != active_state_names:
                raise ValueError(f"{artifact}: its state arguments differ from the part it shares them with.")
            for name in active_state_names:
                if (tuple(shared_states.views[name].shape) != tuple(host[name].shape)
                        or shared_states.views[name].dtype != host[name].dtype):
                    raise ValueError(f"{artifact}: state {name!r} differs from the shared part's.")
        self._initial = {} if shared_states is not None else {
            name: host[name].clone() for name in active_state_names
        }
        self.program = program
        self._prefix_rdata = set()
        self._aliased_input = False
        self._overflow_slot = shared_states._overflow_slot if shared_states is not None else overflow_slot
        self._overflow_id = shared_states._overflow_id if shared_states is not None else overflow_id
        self._overflow_host = shared_states._overflow_host if shared_states is not None else overflow_host
        self._overflow_nbytes = shared_states._overflow_nbytes if shared_states is not None else int(overflow_nbytes)
        self._rdata_offset = shared_states._rdata_offset if shared_states is not None else int(rdata_offset)
        self._owns_session = shared_states is None and session is None
        if session is not None and shared_states is not None:
            raise ValueError("A part takes either shared_states or a session, not both.")
        self.session = (session if session is not None else
                        HexagonDeviceHal().open_session(library, session=index)
                        if shared_states is None else shared_states.session)
        shared_rdata = self._resolve_shared_rdata(artifact, manifest, module, pools, shared_states)
        self.views, self.arguments, self._signature = {}, [], signature
        try:
            self._allocate_buffers(
                signature, pools, host, artifact, manifest, module, state_names, paged_ref_names,
                unused_paged, shared_states, shared_rdata, rdata_buffer, shared_pools, rdata_preloaded,
            )
            self._configure_host_access(signature, pools, state_names, shared_states, shared_pools)
        except BaseException:
            if self._owns_session:
                self.session.close()
            raise
        self.dsp_us = self.host_us = 0.0

    def buffer(self, name):
        return self.arguments[self._signature.index(name)][0]

    def _stage_overflow_in(self, *, max_workers=None, from_bg: bool = False):
        slot = getattr(self, "_overflow_slot", None)
        if slot is None:
            return
        if not from_bg:
            fut = slot.pop("inflight", None)
            if fut is not None:
                fut.result()
        if slot["resident"] != self._overflow_id:
            buf = slot["buffer"]
            nbytes = self._overflow_nbytes
            _fast_memmove(buf.address, int(self._overflow_host.ctypes.data), nbytes, max_workers=max_workers)
            if not (os.environ.get("FLAGMEGA_HEXAGON_OVERFLOW_DIRECT", "1") == "1" and nbytes >= (64 << 20)):
                self.session.sync_range(buf, 0, nbytes, to_host=False)
            slot["resident"] = self._overflow_id

    def _snapshot_overflow_if_needed(self):
        slot = getattr(self, "_overflow_slot", None)
        if slot is None:
            return
        key = (self._overflow_id, self.program)
        if key not in slot["warmed_programs"]:
            buf = slot["buffer"]
            nbytes = self._overflow_nbytes
            if not (os.environ.get("FLAGMEGA_HEXAGON_OVERFLOW_DIRECT", "1") == "1" and nbytes >= (64 << 20)):
                self.session.sync_range(buf, 0, nbytes, to_host=True)
            _fast_memmove(int(self._overflow_host.ctypes.data), buf.address, nbytes)
            slot["warmed_programs"].add(key)

    def run(self, first, flags=0, valid=None, ple_rows=None):
        """One launch; returns the result views (aliasing the dmabuf memory). ``valid``: of a prefill
        chunk's rows, the leading ones that are prompt tokens (the rest are padding, launch flags 4-13)."""
        if not getattr(self, "_aliased_input", False):
            self.views[self.first_name].copy_(first.reshape(self.views[self.first_name].shape))
        if ple_rows is not None and "ple_rows" in self.views:
            self.views["ple_rows"].copy_(ple_rows.reshape(self.views["ple_rows"].shape))
        rows = int(self.metadata.get("tokens_per_call", 1))
        if valid is not None and valid != rows:
            if not 0 < valid < rows or valid > 0x3ff:
                raise ValueError(f"{valid} valid rows of a {rows}-row call.")
            flags = int(flags) | (int(valid) << 4)
        if "last_row" in self.views:
            self.views["last_row"].fill_((rows if valid is None else int(valid)) - 1)
        self._stage_overflow_in()
        status, dsp_us, host_us = self.session.launch(self.arguments, self.program | (int(flags) << 16))
        if status:
            raise RuntimeError(f"Hexagon entry returned {status}.")
        self._snapshot_overflow_if_needed()
        self.dsp_us, self.host_us = dsp_us, host_us
        return [self.views[name] for name in self.results]

    def reset(self):
        slot = getattr(self, "_overflow_slot", None)
        if slot is not None:
            fut = slot.pop("inflight", None)
            if fut is not None:
                fut.result()
        buffers = {name: buffer for (buffer, _), name in zip(self.arguments, self._signature, strict=True)}
        for name, value in self._initial.items():
            self.session.set_host_access(buffers[name], True)
            self.views[name].copy_(value)
            self.session.set_host_access(buffers[name], False)

    def close(self):
        slot = getattr(self, "_overflow_slot", None)
        if slot is not None:
            fut = slot.pop("inflight", None)
            if fut is not None:
                fut.result()
        if self._owns_session:
            self.session.close()
