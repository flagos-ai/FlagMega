# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Parse shell commands for the optimization hook."""

from __future__ import annotations

import os
import re
import shlex
from collections.abc import Callable
from pathlib import Path

LOCAL_DIR_NAME = ".local"

WORK_DIR_NAME = "optimize"

STATE_REASON = (
    "the run state, the job table, and the frozen contract change only through `flagmega opt` "
    "commands; read them with `flagmega opt status --json`"
)

MIN_WAIT_TIMEOUT_SECONDS = 60.0

def optimize_dir(work: Path) -> Path:
    return work / LOCAL_DIR_NAME / WORK_DIR_NAME

def worker_command_allowed(command: str, subcommand: str | None = None) -> bool:
    return command in {"devices", "schema", "validate", "context-pack", "eval"} or (command, subcommand) in {
        ("profile", "capture"), ("kernel", "trace"), ("job", "summary"),
        ("tuning", "validate"), ("tuning", "export"), ("tuning", "export-fusion"),
    }

def worker_command_error(command: str, job_id: str) -> str:
    return (
        f"cannot run `flagmega opt {command}` inside dispatched worker job {job_id!r}; "
        "execute the job directly and write $FLAGMEGA_JOB_DIR/result.json"
    )


#: Match both run layouts by their shared ``optimize/`` component.
_PROTECTED = re.compile(r"(^|/)optimize/((state|jobs)(/|$)|task\.frozen\.(yaml|sha256)$)")


_OPTIMIZE_ROOT = re.compile(r"(^|/)optimize/?$")


_PROTECTED_TEXT = re.compile(r"\.local/optimize/(state|jobs)\b|\.local/optimize/task\.frozen\.")


_JOB_DIR_VAR = re.compile(r"\$(?:\{FLAGMEGA_JOB_DIR\}|FLAGMEGA_JOB_DIR\b)")


_COMMAND_PATH = re.compile(r"""[^\s'"<>()=,;|&]+""")


_WRITE_CALL = re.compile(
    r"\.write\(|write_(text|bytes)|json\.dump|yaml\.(safe_)?dump|os\.(replace|rename|remove|unlink)"
    r"|shutil\.|\.unlink\(|\.rename\(|truncate|open\([^)]*[\'\"][wax+]"
)


_PUNCTUATION = "();<>|&\n"


_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


_NUMBER = re.compile(r"^\d+(\.\d+)?[smhd]?$")


_WRAPPERS = {
    "sudo", "env", "command", "exec", "nohup", "nice", "time", "timeout", "stdbuf", "setsid",
    "if", "then", "do", "else", "elif", "!", "{", "xargs",
}


_SHELLS = {"bash", "sh", "zsh", "dash"}


_INTERPRETERS = re.compile(r"^(python[\d.]*|perl|ruby|node)$")


_DESTRUCTIVE = {"rm", "rmdir", "mv", "truncate", "tee", "dd", "shred", "unlink", "chmod", "chown"}


_COPIERS = {"cp", "install", "ln", "rsync"}


def _lex(command: str) -> list[str]:
    lexer = shlex.shlex(command, posix=True, punctuation_chars=_PUNCTUATION)
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    try:
        return list(lexer)
    except ValueError:  # unbalanced quotes: fall back to words
        return command.split()


def _program(tokens: list[str]) -> tuple[str, list[str]]:
    """The program a segment runs, past assignments and wrappers, with its arguments."""

    index = 0
    while index < len(tokens):
        token = tokens[index]
        if _ASSIGNMENT.match(token):
            index += 1
            continue
        name = Path(token).name
        if name in _WRAPPERS:
            index += 1
            while index < len(tokens) and (
                tokens[index].startswith("-") or _NUMBER.match(tokens[index]) or _ASSIGNMENT.match(tokens[index])
            ):
                index += 1
            continue
        return name, tokens[index + 1 :]
    return "", []


def commands(command: str, depth: int = 0) -> tuple[list[tuple[str, list[str]]], list[str]]:
    """``([(program, args)], [redirect targets])`` for every command in a shell line.

    Quoted text stays one argument, so ``grep "codex exec" docs`` runs ``grep``,
    not ``codex``; ``bash -c``/``eval`` bodies are expanded.
    """

    segments: list[list[str]] = []
    targets: list[str] = []
    current: list[str] = []
    pending: str | None = None
    for token in _lex(command):
        if token and all(char in _PUNCTUATION for char in token):
            if ">" in token:
                pending = "fd" if token.endswith("&") else "target"
                continue
            if "<" in token:
                pending = "source"
                continue
            if current:
                segments.append(current)
            current = []
            pending = None
            continue
        if pending is not None:
            if pending == "target":
                targets.append(token)
            pending = None
            continue
        token = token.strip("`")
        if token.startswith("$(") or token == "$":
            token = token[2:] if token.startswith("$(") else ""
        if token:
            current.append(token)
    if current:
        segments.append(current)

    found: list[tuple[str, list[str]]] = []
    for segment in segments:
        program, args = _program(segment)
        if not program:
            continue
        found.append((program, args))
        body = None
        if program in _SHELLS:
            for position, arg in enumerate(args[:-1]):
                if arg.startswith("-") and not arg.startswith("--") and "c" in arg:
                    body = args[position + 1]
                    break
        elif program == "eval":
            body = " ".join(args)
        if body and depth < 3:
            inner, inner_targets = commands(body, depth + 1)
            found.extend(inner)
            targets.extend(inner_targets)
    return found, targets


def _follows(args: list[str]) -> bool:
    return any(
        arg == "--follow" or arg.startswith("--follow=") or (arg.startswith("-") and not arg.startswith("--")
                                                           and ("f" in arg or "F" in arg))
        for arg in args
    )


def _short_wait(args: list[str]) -> bool:
    if "opt" not in args or "wait" not in args:
        return False
    for position, arg in enumerate(args):
        value = None
        if arg == "--timeout" and position + 1 < len(args):
            value = args[position + 1]
        elif arg.startswith("--timeout="):
            value = arg.split("=", 1)[1]
        if value is not None:
            try:
                return float(value) < MIN_WAIT_TIMEOUT_SECONDS
            except ValueError:
                return False
    return False


def polls(command: str) -> bool:
    """True when a shell line sleeps, follows, loops, or waits in short slices."""

    for program, args in commands(command)[0]:
        if program in {"sleep", "watch", "while", "until"}:
            return True
        if program == "tail" and _follows(args):
            return True
        if program in {"flagmega", "python", "python3"} and _short_wait(args):
            return True
    return False


def launches_codex(command: str) -> bool:
    """True when a shell line runs ``codex exec`` itself rather than through ``opt dispatch``."""

    return any(
        program == "codex" and ("exec" in args or args[:1] == ["e"])
        for program, args in commands(command)[0]
    )


def _orchestrator_command(command: str) -> str | None:
    for program, args in commands(command)[0]:
        if program != "flagmega":
            if not re.fullmatch(r"python[\d.]*", program) or args[:2] != ["-m", "flagmega"]:
                continue
            args = args[2:]
        if args[:1] == ["opt"] and len(args) > 1 and not args[1].startswith("-"):
            name = args[1]
            position = 2
            while position < len(args) and args[position].startswith("--"):
                position += 2 if args[position] in {"--work-dir", "--file", "--job"} else 1
            subcommand = args[position] if position < len(args) else None
            if not worker_command_allowed(name, subcommand):
                return name
    return None


def touches_state(command: str, *, protected: Callable[[str], bool] | None = None) -> bool:
    """True when a shell line writes the run state, the job table, or the frozen contract."""

    found, targets = commands(command)
    protected_path = protected or _PROTECTED.search
    if any(protected_path(target) for target in targets):
        return True
    for program, args in found:
        operands = [arg for arg in args if protected_path(arg)]
        if program == "sed" and operands and any(arg.startswith("-i") or arg == "--in-place" for arg in args):
            return True
        if program == "perl" and operands and any(arg.startswith("-") and "i" in arg for arg in args):
            return True
        if program in _DESTRUCTIVE and operands:
            return True
        if program in {"rm", "rmdir", "mv", "shred"} and any(_OPTIMIZE_ROOT.search(arg) for arg in args):
            return True
        if program in _COPIERS and args and protected_path(args[-1]):
            return True
        if _INTERPRETERS.match(program) and _WRITE_CALL.search(command):
            if protected is None and _PROTECTED_TEXT.search(command):
                return True
            if protected is not None and any(protected_path(path) for path in _COMMAND_PATH.findall(command)):
                return True
    return False


def _resolve_target(path_text: str, cwd: str | None) -> Path:
    path = Path(path_text).expanduser()
    if not path.is_absolute():
        path = Path(cwd or Path.cwd()) / path
    return path.resolve()


def _inside_state(path_text: str, work: Path, cwd: str | None = None) -> bool:
    if not path_text:
        return False
    path = _resolve_target(path_text, cwd)
    run = optimize_dir(work).resolve()
    return (
        path in {run / "task.frozen.yaml", run / "task.frozen.sha256"}
        or path.is_relative_to(run / "state")
        or path.is_relative_to(run / "jobs")
    )


def writes_source(path_text: str, work: Path, cwd: str | None = None) -> bool:
    """True when the target is compiler or kernel source, not run evidence.

    The source checkout can be outside the run directory ``work``.
    """
    if not path_text:
        return False
    try:
        path = _resolve_target(path_text, cwd)
    except (OSError, RuntimeError, ValueError):
        return False
    return path.suffix in {".cu", ".jinja", ".ptx", ".cuh"} or any(
        parent.name == "flagmega" and parent.parent.name == "src" for parent in path.parents
    )


def _worker_path(path: str, work: Path, job_id: str) -> str:
    directory = str(optimize_dir(work) / "jobs" / job_id)
    return _JOB_DIR_VAR.sub(lambda _: os.environ.get("FLAGMEGA_JOB_DIR") or directory, path)


def _inside_worker_job(path: str, work: Path, cwd: str | None, job_id: str) -> bool:
    jobs = (optimize_dir(work) / "jobs").resolve()
    directory = (jobs / job_id).resolve()
    return (
        directory.parent == jobs and directory.name == job_id
        and _resolve_target(path, cwd).is_relative_to(directory)
    )


def _guard_worker_command(command: str, work: Path, cwd: str | None, worker_job: str) -> str | None:
    if name := _orchestrator_command(command):
        return worker_command_error(name, worker_job)

    def protected(target: str) -> bool:
        path = _worker_path(target, work, worker_job)
        if target != path and not _inside_worker_job(path, work, cwd, worker_job):
            return True
        return bool(_PROTECTED.search(path) or _inside_state(path, work, cwd)) and not (
            _inside_worker_job(path, work, cwd, worker_job)
        )

    return STATE_REASON if touches_state(command, protected=protected) else None
