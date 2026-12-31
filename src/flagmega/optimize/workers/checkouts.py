# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepare isolated worker trees and their environment."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import flagmega
from flagmega.optimize.core import workspace as hook
from flagmega.optimize.core.errors import TaskError
from flagmega.optimize.model import task as task_mod


def worker_environment(worktree: str | Path | None = None) -> dict[str, str]:
    """Prefer the job checkout's FlagMega package and retain the caller's import paths."""

    environment = os.environ.copy()
    package_root = str(Path(flagmega.__file__).resolve().parents[1])
    entries = []
    if worktree:
        directory = Path(worktree).expanduser().resolve()
        for candidate in (directory, *directory.parents):
            for root in (candidate / "src", candidate):
                if (root / "flagmega" / "__init__.py").is_file():
                    entries.append(str(root))
                    break
            if entries:
                break
    if package_root not in entries:
        entries.append(package_root)
    for item in environment.get("PYTHONPATH", "").split(os.pathsep):
        if item:
            absolute = os.path.abspath(item)
            if absolute not in entries:
                entries.append(absolute)
    environment["PYTHONPATH"] = os.pathsep.join(entries)
    return environment


def _git(directory: Path, *args: str) -> bytes:
    result = subprocess.run(
        ["git", "--literal-pathspecs", *args], cwd=directory, capture_output=True, check=False,
    )
    if result.returncode:
        detail = result.stderr.decode(errors="replace").strip()
        raise TaskError(f"git {' '.join(args)} in {directory}: {detail}")
    return result.stdout


def _git_path(directory: Path, option: str) -> Path:
    return directory / os.fsdecode(_git(directory, "rev-parse", option).rstrip(b"\n"))


def _dirty_files(repo: Path) -> tuple[list[Path], list[Path]]:
    changed = _git(
        repo, "diff", "--name-only", "--no-renames", "-z", "HEAD", "--", "src", "tests"
    )
    untracked = _git(
        repo, "ls-files", "--others", "--exclude-standard", "-z", "--", "src", "tests"
    )
    changed_paths = {repo / os.fsdecode(path) for path in changed.split(b"\0") if path}
    untracked_paths = {repo / os.fsdecode(path) for path in untracked.split(b"\0") if path}
    present = sorted(
        path for path in changed_paths | untracked_paths
        if path.parent.resolve() == path.parent and (path.is_symlink() or path.is_file())
    )
    deleted = sorted(
        path for path in changed_paths if not path.exists() and not path.is_symlink()
    )
    return present, deleted


def _share_worktree_leaf(slot: Path, work: Path, relative: Path, name: str) -> None:
    link = slot / relative / name
    target = work / name
    if link.is_symlink() and link.readlink() == target:
        if name == "prompts.json" and not target.exists():
            link.unlink()
        return
    if name == "prompts.json" and not target.exists():
        return
    if link.exists() or link.is_symlink():
        # A fresh checkout can have tracked examples here. Keep any local edits.
        if _git(slot, "status", "--porcelain", "--untracked-files=all", "--ignored", "--",
                str(relative / name)):
            raise TaskError(f"cannot share {target}: {link} has local changes")
        if link.is_dir() and not link.is_symlink():
            shutil.rmtree(link)
        else:
            link.unlink()
    link.symlink_to(target, target_is_directory=name != "prompts.json")


def prepare_worktrees(
    work_dir: str | Path, slots: int, *, sync_dirty: bool = False,
) -> list[dict[str, str]]:
    """Prepare detached checkouts and return the working directory for each slot."""

    if slots < 1:
        raise TaskError("--slots must be at least 1")
    work = Path(work_dir).resolve()
    prepared = []
    try:
        repo = _git_path(work, "--show-toplevel")
        relative = work.relative_to(repo)
        common_dir = _git_path(repo, "--git-common-dir").resolve()
        dirty, deleted = _dirty_files(repo) if sync_dirty else ([], [])
        task_mod.ignore_local_dir(work)
        root = work / hook.LOCAL_DIR_NAME / "worktrees"
        root.mkdir(parents=True, exist_ok=True)
        for name in ("artifacts", "figures"):
            (work / name).mkdir(exist_ok=True)
        _prepare_worker_checkout(slots, root, repo, common_dir, relative, sync_dirty, work, deleted, dirty, prepared)
    except (OSError, ValueError) as error:
        raise TaskError(f"{work}: cannot prepare worktrees: {error}") from error
    return prepared


def _prepare_worker_checkout(slots, root, repo, common_dir, relative, sync_dirty, work, deleted, dirty, prepared):
    for index in range(slots):
        slot = root / f"slot-{index}"
        if not slot.exists() and not slot.is_symlink():
            _git(repo, "worktree", "prune")
            _git(repo, "worktree", "add", "--detach", str(slot), "HEAD")
        elif (slot.is_symlink() or not (slot / ".git").is_file()
              or _git_path(slot, "--git-common-dir").resolve() != common_dir):
            raise TaskError(f"{slot} is not a worktree of {repo}")
        slot_work = slot / relative
        if slot_work.resolve() != slot_work:
            raise TaskError(f"{slot_work} must be a real directory")
        slot_work.mkdir(parents=True, exist_ok=True)
        if sync_dirty:
            tracked_roots = _git(
                slot, "ls-tree", "--name-only", "HEAD", "--", "src", "tests"
            )
            if tracked_roots:
                paths = [os.fsdecode(path) for path in tracked_roots.splitlines()]
                _git(slot, "checkout", "-f", "-q", "HEAD", "--", *paths)
            _git(slot, "clean", "-fdq", "--", "src", "tests")
        for name in (hook.LOCAL_DIR_NAME, "artifacts", "figures", "prompts.json"):
            _share_worktree_leaf(slot, work, relative, name)
        for source in deleted:
            relative_source = source.relative_to(repo)
            target = slot / relative_source
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            else:
                target.unlink(missing_ok=True)
            parent = target.parent
            tree_root = slot / relative_source.parts[0]
            while parent != tree_root and parent != slot:
                try:
                    parent.rmdir()
                except OSError:
                    break
                parent = parent.parent
        for source in dirty:
            target = slot / source.relative_to(repo)
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            parent = target.parent
            while parent != slot and (parent.exists() or parent.is_symlink()):
                if parent.is_symlink() or not parent.is_dir():
                    parent.unlink()
                parent = parent.parent
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.is_symlink() or target.is_symlink():
                target.unlink(missing_ok=True)
            if source.is_symlink():
                target.symlink_to(source.readlink())
            else:
                shutil.copy2(source, target)
        prepared.append({"worktree": str(slot), "work_dir": str(slot_work)})
