# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Publish a complete executable, including its IR and readonly assets."""

import ctypes
import errno
import fcntl
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from flagmega.artifacts.core.manifest import write_json_atomic
from flagmega.errors import ArtifactError


def _rebase_pins(value, staging, destination):
    if isinstance(value, dict):
        if {"path", "sha256", "nbytes"} <= value.keys():
            path = Path(value["path"])
            if path.is_relative_to(staging):
                value["path"] = str(destination / path.relative_to(staging))
        for item in value.values():
            _rebase_pins(item, staging, destination)
    elif isinstance(value, list):
        for item in value:
            _rebase_pins(item, staging, destination)


def _exchange_directories(staging, destination):
    # Linux renameat2(RENAME_EXCHANGE) publishes one complete directory in
    # place of another. Both are on the same filesystem.
    exchange = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if exchange is None:
        return False
    exchange.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    exchange.restype = ctypes.c_int
    if exchange(-100, os.fsencode(staging), -100, os.fsencode(destination), 2) == 0:
        return True
    error = ctypes.get_errno()
    if error in {errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP}:
        return False
    raise OSError(error, os.strerror(error), str(destination))


@contextmanager
def stage_executable(path):
    destination = path.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{destination.name}-build-", dir=destination.parent) as work:
        staging = Path(work) / destination.name
        yield staging
        manifest_path = staging / "artifact.json"
        manifest = json.loads(manifest_path.read_text())
        provenance = manifest["codegen"].get("build_provenance")
        if provenance is not None:
            # Commands retain their executed argv. File pins resolve to the
            # published files after staging is moved.
            _rebase_pins(provenance, staging, destination)
            write_json_atomic(manifest_path, manifest)
            receipt = staging / "program-build" / "receipt.json"
            if receipt.is_file():
                write_json_atomic(receipt, provenance)
        directory = os.open(destination.parent, os.O_RDONLY)
        try:
            fcntl.flock(directory, fcntl.LOCK_EX)
            if not destination.exists():
                staging.rename(destination)
                return
            if not destination.is_dir():
                raise ArtifactError(f"Executable artifact output must be a directory: {destination}.")
            # Preserve unrelated files in an existing output directory.
            for source in destination.iterdir():
                target = staging / source.name
                if target.exists() or source.name == "program-build":
                    continue
                if source.is_symlink():
                    target.symlink_to(os.readlink(source))
                elif source.is_dir():
                    shutil.copytree(source, target, symlinks=True, copy_function=os.link)
                else:
                    os.link(source, target)
            if not _exchange_directories(staging, destination):
                # Filesystems without directory exchange still get a complete
                # artifact on success and the old artifact on publication failure.
                previous = Path(work) / ".previous"
                destination.rename(previous)
                try:
                    staging.rename(destination)
                except BaseException:
                    previous.rename(destination)
                    raise
        finally:
            os.close(directory)
