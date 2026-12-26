# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verified native serial programs, typed binding, admission and frame lifetime.

Preparation is the only path that queries resources or allocates slot arrays.
Enqueue consumes prepared arrays on one caller stream; CUDA graph ownership is
explicit and no tensor scalar is ever converted into a host value."""

import ctypes
import hashlib
import json
from collections import OrderedDict
from math import prod
from pathlib import Path

from flagmega.abi.native.program_abi import (
    ABI_VERSION,
    PROGRAM_SCHEMA,
    ArgSlot,
    PlanResult,
    PlanStage,
    ProgramRow,
    ResourceRecord,
    canonical_json,
    identity,
    validate_slots,
)
from flagmega.abi.native.program_validation import verify_native_programs as _compat_verify_native_programs
from flagmega.errors import ArtifactError, RuntimeContractError
from flagmega.runtime.programs.execution.cpp_counter_epoch import CounterEpochLaunchError as CounterEpochLaunchError
from flagmega.runtime.programs.execution.cpp_counter_epoch import CppCounterEpochFrame as CppCounterEpochFrame
from flagmega.runtime.programs.execution.cpp_slots import _epoch_pending_holds as _epoch_pending_holds
from flagmega.runtime.programs.execution.cpp_slots import _epoch_registry_lock as _epoch_registry_lock
from flagmega.runtime.programs.execution.cpp_slots import _epoch_scratch_leases as _epoch_scratch_leases
from flagmega.runtime.programs.execution.cpp_slots import _pointer as _pointer
from flagmega.runtime.programs.execution.cpp_slots import bind_slots as bind_slots

verified_cpp_programs = _compat_verify_native_programs

class ProgramTrace(ctypes.Structure):
    _fields_ = [('buffer', ctypes.c_uint64), ('capacity', ctypes.c_uint64), ('epoch', ctypes.c_uint64),
                ('entry_id', ctypes.c_uint32), ('invocation', ctypes.c_uint32)]

def _hash_file(path, expected):
    if (
        not isinstance(expected, str)
        or len(expected) != 64
        or hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected
    ):
        raise ArtifactError("Native source/library identity mismatch: " + str(path))

class CppProgramLibrary:
    def __init__(
        self,
        path,
        manifest,
        *,
        library_sha256,
        source_path,
        source_sha256,
        library=None,
        profile=None,
        counter_epoch_plan=None,
    ):
        _hash_file(path, library_sha256)
        if source_path is not None:
            _hash_file(source_path, source_sha256)
        self.path = Path(path)
        self.manifest = json.loads(canonical_json(manifest))
        if manifest.get("schema") != PROGRAM_SCHEMA or identity(
            {k: v for k, v in manifest.items() if k != "plan_sha256"}
        ) != manifest.get("plan_sha256"):
            raise ArtifactError("Invalid native program descriptor identity.")
        self.identity = (library_sha256, source_sha256, manifest["plan_sha256"])
        self._library = ctypes.CDLL(str(path)) if library is None else library
        for name, result, args in (
            ("flagmega_program_count_v3", ctypes.c_uint32, []),
            ("flagmega_program_manifest_v3", ctypes.c_char_p, []),
            (
                "flagmega_program_resource_info_v3",
                ctypes.c_int,
                [ctypes.c_uint32, ctypes.POINTER(ResourceRecord), ctypes.c_uint32],
            ),
            (
                "flagmega_launch_program_v3",
                ctypes.c_int,
                [
                    ctypes.c_uint32,
                    ctypes.POINTER(ArgSlot),
                    ctypes.c_uint32,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                ],
            ),
        ):
            try:
                fn = getattr(self._library, name)
                fn.restype, fn.argtypes = result, args
            except AttributeError as error:
                raise ArtifactError('Missing native program export '+name) from error
        try:
            actual = json.loads(self._library.flagmega_program_manifest_v3())
        except (ValueError, TypeError) as error:
            raise ArtifactError('Malformed native immutable manifest.') from error
        if (self._library.flagmega_program_count_v3() != len(manifest['entries']) or
                canonical_json(actual) != canonical_json(manifest)):
            raise ArtifactError('Native definition table differs from the artifact manifest.')
        self.profile = profile
        if profile is not None:
            try:
                fn = self._library.flagmega_launch_program_profile_v3
                fn.restype = ctypes.c_int
                fn.argtypes = [ctypes.c_uint32, ctypes.POINTER(ArgSlot), ctypes.c_uint32, ctypes.c_void_p,
                               ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ProgramTrace)]
            except AttributeError as error:
                raise ArtifactError('Missing native variable-grid trace launch export.') from error
        self.counter_epoch_plan = None
        if counter_epoch_plan is not None:
            if profile is not None:
                raise ArtifactError('Normal counter epoch plans cannot inherit diagnostic generations.')
            from flagmega.ir.schemas.counter_epoch_plan import CounterEpochPlan, verify_counter_epoch_plan
            typed = CounterEpochPlan.from_data(counter_epoch_plan)
            verify_counter_epoch_plan(typed, self.manifest, counter_epoch_plan['device_source_sha256'])
            for name, result, args in (
                ('flagmega_counter_epoch_manifest_v1', ctypes.c_char_p, []),
                ('flagmega_launch_counter_epoch_plan_v1', ctypes.c_int,
                 [ctypes.c_char_p, ctypes.POINTER(ProgramRow), ctypes.c_uint32, ctypes.c_void_p,
                  ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(PlanResult)]),
            ):
                try:
                    fn = getattr(self._library, name)
                    fn.restype, fn.argtypes = result, args
                except AttributeError as error:
                    raise ArtifactError('Missing counter epoch export '+name) from error
            try:
                native = json.loads(self._library.flagmega_counter_epoch_manifest_v1())
            except (ValueError, TypeError) as error:
                raise ArtifactError('Malformed native counter epoch manifest.') from error
            if canonical_json(native) != canonical_json(counter_epoch_plan):
                raise ArtifactError('Native counter epoch table differs from the typed companion.')
            self.counter_epoch_plan = json.loads(canonical_json(counter_epoch_plan))
            self._counter_plan_hash = counter_epoch_plan['plan_sha256'].encode('ascii')
            self.identity += (counter_epoch_plan['plan_sha256'],)
        self.admitted = {}
        self._epoch_admission = None

    def invalidate(self):
        self.admitted.clear()
        self._epoch_admission = None

    def prepare(self, *, device, capturing=False):
        if capturing:
            raise RuntimeContractError('Native resource preparation is forbidden during capture.')
        self.invalidate()
        records = []
        try:
            for entry in self.manifest['entries']:
                record = ResourceRecord()
                status = self._library.flagmega_program_resource_info_v3(
                    entry["entry_id"], ctypes.byref(record), ctypes.sizeof(record)
                )
                if status:
                    raise RuntimeContractError(f"Native entry {entry['entry_id']} resource query failed: {status}.")
                self._admit(entry, record, device)
                records.append({key: getattr(record, key) for key, _ in record._fields_})
        except BaseException:
            self.invalidate()
            raise
        if self.counter_epoch_plan is not None:
            self._epoch_admission = (self.identity, device, tuple(self.admitted.items()))
        return records

    def _admit(self, entry, r, device):
        limit = entry['launch_resource_limits']
        if (r.version != ABI_VERSION or r.record_bytes != ctypes.sizeof(r) or r.reserved or
            r.entry_id != entry['entry_id'] or r.device != device or not r.sm_count or
            [r.cc_major, r.cc_minor] != limit['compute_capability'] or r.warp_size != entry['warp_size'] or
            r.block_threads != entry['block_threads'] or r.dynamic_shared_bytes != entry['dynamic_shared_bytes'] or
            r.block_threads > min(r.max_threads_per_block, limit['max_threads_per_block']) or
            r.static_shared_bytes + r.dynamic_shared_bytes > limit['max_shared_memory_bytes'] or
            r.registers_per_thread * r.block_threads > limit['max_registers_per_sm'] or not r.resident_blocks_per_sm):
            raise RuntimeContractError(f"Native entry {entry['entry_id']} failed resource admission.")
        if entry['launch_kind'] == 'cooperative' and (not r.cooperative_supported or
                prod(entry['grid']) > r.sm_count * r.resident_blocks_per_sm):
            raise RuntimeContractError('Cooperative native entry exceeds whole-grid residency.')
        self.admitted[entry['entry_id']] = (self.identity, device, identity(entry))

    def launch(self, entry, slots, stream, *, device, scratch=0, scratch_bytes=0, trace=None):
        if self.admitted.get(entry["entry_id"]) != (self.identity, device, identity(entry)):
            raise RuntimeContractError("Native entry is not admitted for this exact library/device/plan.")
        validate_slots(slots, entry["signature"])
        required = entry["scratch_nbytes"]
        if (
            required
            and (not scratch or scratch % 4 or scratch_bytes != required)
            or not required
            and (scratch or scratch_bytes)
        ):
            raise RuntimeContractError("Native entry scratch ABI mismatch.")
        if trace is None:
            status = self._library.flagmega_launch_program_v3(
                entry["entry_id"], slots, len(slots), stream, scratch, scratch_bytes
            )
        else:
            if self.profile is None or not trace.epoch:
                raise RuntimeContractError('Program trace requires its prepared diagnostic library and epoch.')
            status = self._library.flagmega_launch_program_profile_v3(entry['entry_id'], slots, len(slots), stream,
                scratch, scratch_bytes, ctypes.byref(trace))
        if status:
            raise RuntimeContractError(f"Native entry {entry['entry_id']} launch failed: {status}.")


    def validate_counter_epoch_plan(self, cells, rows, *, device, scratch, scratch_bytes):
        """CPU-only preflight, also used before controlled capture prefixes."""
        admission = self._epoch_admission
        if (self.counter_epoch_plan is None or admission is None or
                admission[:2] != (self.identity, device) or
                any(self.admitted.get(k) != v for k, v in admission[2])):
            raise RuntimeContractError('Whole plan lacks current complete resource admission.')
        plan = self.counter_epoch_plan
        if (len(rows) != len(plan['rows']) or len(cells) != len(rows) or
                type(scratch) is not int or type(scratch_bytes) is not int or
                scratch_bytes != plan['frame_nbytes'] or not 0 < scratch <= 2**64 - scratch_bytes or scratch % 4):
            raise RuntimeContractError('Whole plan row/frame capacity mismatch.')
        for row, values, invocation in zip(rows, cells, plan['rows'], strict=True):
            if (row.reserved or row.arg_count != len(values) or
                    ctypes.cast(row.args, ctypes.c_void_p).value != ctypes.addressof(values)):
                raise RuntimeContractError('Whole plan prepared row identity mismatch.')
            validate_slots(values, self.manifest['entries'][invocation['entry_id']]['signature'])
    def launch_counter_epoch_plan(self, cells, rows, result, stream, *, device, scratch, scratch_bytes):
        self.validate_counter_epoch_plan(cells, rows, device=device, scratch=scratch, scratch_bytes=scratch_bytes)
        result.version, result.record_bytes = 1, ctypes.sizeof(PlanResult)
        status = self._library.flagmega_launch_counter_epoch_plan_v1(
            self._counter_plan_hash, rows, len(rows), stream, scratch, scratch_bytes, ctypes.byref(result))
        if status:
            raise CounterEpochLaunchError(status, result)
        if (result.version != 1 or result.record_bytes != ctypes.sizeof(PlanResult) or
                result.stage != PlanStage.COMPLETE or result.ordinal != len(rows) or
                result.submitted != len(rows) or result.status or result.reserved0 or result.reserved1):
            raise RuntimeContractError('Native whole-plan completion result is inconsistent.')


_BOUND_ROOT_SETS = 4

class CppProgramFrame:
    """Runtime-owned typed cells/scratch retained until declared completion.

    Same-stream reuse is ordered by native launches. Cross-stream reuse,
    release and rebinding captured roots require completion acknowledgement.
    A failed partial enqueue remains quarantined until its owned stream completes.
    """
    def __init__(self, library, roots, *, device, scratch=0, scratch_bytes=0):
        self.library, self.device = library, device
        self.entries = library.manifest['entries']
        self.invocations = library.manifest['invocations']
        self.cells = []
        self._bound = OrderedDict()
        self.scratch, self.scratch_bytes = scratch, scratch_bytes
        required = max((e['scratch_nbytes'] for e in self.entries), default=0)
        if scratch_bytes < required or required and (not scratch or scratch % 4):
            raise RuntimeContractError('Program frame has insufficient aligned scratch capacity.')
        self.stream = None
        self.pending = False
        self.poisoned = None
        self.captured = False
        self.roots = tuple(roots)
        self.retained = {id(v): v for v in roots}
        self.trace_cells = None
        self.trace_pending = False
        self.bind(roots)

    def bind(self, roots):
        if self.captured and any(a is not b for a, b in zip(roots, self.roots, strict=True)):
            raise RuntimeContractError('Captured frame roots remain pinned through graph lifetime.')
        key = tuple((type(root), _pointer(root) if hasattr(root, 'data_ptr') else root) for root in roots)
        cells = self._bound.pop(key, None)
        if cells is None:
            cells = [(ArgSlot * len(self.entries[v['entry_id']]['signature']))() for v in self.invocations]
            for invocation, output in zip(self.invocations, cells, strict=True):
                bind_slots(invocation['argument_bindings'], roots,
                           self.entries[invocation['entry_id']]['signature'], output)
        self._bound[key] = self.cells = cells
        while len(self._bound) > _BOUND_ROOT_SETS:
            self._bound.popitem(last=False)
        self.roots = tuple(roots)
        self.retained.update({id(v): v for v in roots})

    def configure_trace(self, pointer, nbytes):
        profile = self.library.profile
        if self.pending or profile is None or nbytes != profile['trace_nbytes'] or not pointer or pointer % 8:
            raise RuntimeContractError('Program trace requires exact preallocated capacity before enqueue.')
        self.trace_cells = [ProgramTrace(pointer+s['offset'], s['capacity'], 0, s['entry_id'], s['invocation'])
                            for s in profile['ranges']]

    def enqueue(self, stream, *, capturing=False, trace_epoch=None):
        if self.poisoned is not None:
            raise RuntimeContractError('Failed program frame is quarantined.') from self.poisoned
        if self.stream is not None and self.stream != stream and (self.pending or self.captured):
            raise RuntimeContractError('Program frame reuse requires declared stream/graph completion.')
        if trace_epoch is not None:
            if (
                self.trace_cells is None
                or self.trace_pending
                or type(trace_epoch) is not int
                or not 0 < trace_epoch < 2**64
            ):
                raise RuntimeContractError("Program trace epoch/capacity is absent or still pending consumption.")
            for cell in self.trace_cells:
                cell.epoch = trace_epoch
            self.trace_pending = True
        self.stream = stream
        self.pending = True
        self.captured |= capturing
        for index, (invocation, cells) in enumerate(zip(self.invocations, self.cells, strict=True)):
            entry = self.entries[invocation['entry_id']]
            size = entry['scratch_nbytes']
            try:
                self.library.launch(entry, cells, stream, device=self.device,
                    scratch=self.scratch if size else 0, scratch_bytes=size,
                    trace=self.trace_cells[index] if trace_epoch is not None else None)
            except BaseException as error:
                self.poisoned = error
                raise RuntimeContractError(
                    f"Native invocation {invocation['ordinal']} path {invocation['call_path']} stopped: {error}"
                ) from error

    def complete(self, wait, *, graph_released=False):
        """Called only outside capture with the owned execution's completion wait."""
        wait()  # If completion fails, retain every resource and error.
        if self.captured and not graph_released:
            raise RuntimeContractError('Captured frame cannot release while its CUDA graph remains executable.')
        self.pending = self.captured = False
        self.stream = None
        self.retained = {id(v): v for v in self.roots}

    def require_releasable(self):
        if self.pending or self.captured or self.trace_pending:
            raise RuntimeContractError('Program frame resources retained until declared completion.')

# Weak leases exclude scratch aliases even between quiescent prepared frames.
# Strong holds prevent Python finalization from freeing pending CUDA resources.
