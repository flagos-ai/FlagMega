import ast
import os
import re
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "src" / "flagmega"


@pytest.mark.parametrize(("paths", "forbidden"), [
    (("targets",), "flagmega.importer"),
    (("runtime",), "flagmega.optimize"),
    (("passes/tir/bufferize",), "flagmega.ir.ops.nn"),
    ((
        "passes/g3_adapter_inventory.py",
        "passes/tir/fuse_packed_accumulator_cast.py",
        "passes/tir/plan_storage_alignments.py",
        "passes/auto_distributed/independent_task_domain.py",
    ), "flagmega.codegen"),
])
def test_layer_imports(paths, forbidden):
    violations = []
    for path in paths:
        entry = SOURCE / path
        files = sorted(entry.rglob("*.py")) if entry.is_dir() else [entry]
        assert files
        for file in files:
            package = ("flagmega", *file.relative_to(SOURCE).parts[:-1])
            for node in ast.walk(ast.parse(file.read_text())):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    parent = node.module or ""
                    if node.level:
                        prefix = package[:len(package) - node.level + 1]
                        parent = ".".join((*prefix, parent)).rstrip(".")
                    names = [parent, *(f"{parent}.{alias.name}" for alias in node.names)]
                else:
                    continue
                for name in names:
                    if name == forbidden or name.startswith(forbidden + "."):
                        violations.append((str(file.relative_to(SOURCE)), node.lineno, name))
    assert not violations


def test_cli_is_model_independent():
    source = (SOURCE / "cli.py").read_text().lower()
    forbidden = (
        "qwen4", "qwen3", "llama", "glm5", "result_kind",
        "host_staged_logits_token_state", "composite_logits_token_state",
        "convolution_state", "recurrent_state", "ple_history", "kv_caches",
    )
    assert not [name for name in forbidden if name in source]


class ModuleScopeEnvironmentReads(ast.NodeVisitor):
    def __init__(self):
        self.lines = []

    def visit_FunctionDef(self, node):
        for expression in (*node.decorator_list, *node.args.defaults, *node.args.kw_defaults):
            if expression is not None:
                self.visit(expression)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name) and node.value.id == "os" and node.attr == "environ":
            self.lines.append(node.lineno)
        self.generic_visit(node)


@pytest.mark.parametrize("path", [
    "codegen/cpp/renderer.py",
    "targets/iluvatar_bi_v150.py",
    "codegen/triton/iq4_q8_transport_renderer.py",
    "codegen/triton/continuous_iq4_stream.py",
])
def test_module_scope_does_not_read_the_environment(path):
    visitor = ModuleScopeEnvironmentReads()
    visitor.visit(ast.parse((SOURCE / path).read_text()))
    assert not visitor.lines


_FORBIDDEN_NTT_TOKEN = re.compile(
    r"(?<![A-Za-z])(?:py)?ntt(?![a-z])"
    r"|(?<![A-Za-z])(?:Py)?Ntt(?=[A-Z0-9_\W]|$)"
    r"|(?<![A-Za-z])(?:PY)?NTT(?![A-Z])"
    r"|(?<=[a-z0-9])(?:Py)?Ntt(?=[A-Z0-9_\W]|$)"
)
_SCAN_ROOTS = ("src", "tests", "docs", "examples", "skills")
_SCAN_FILES = ("README.md", "llms.txt")
_TEXT_SUFFIXES = frozenset({
    ".py", ".pyi", ".jinja", ".h", ".hpp", ".c", ".cc", ".cpp", ".cu", ".cuh",
    ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".il", ".script",
})
_IGNORED_PARTS = frozenset({".git", ".local", "__pycache__", ".pytest_cache", ".mypy_cache", "build"})


def _live_files_under(path: Path):
    for directory, dirs, files in os.walk(path):
        dirs[:] = sorted(set(dirs) - _IGNORED_PARTS)
        for name in sorted(files):
            file = Path(directory) / name
            if _has_live_files(file):
                yield file


def _has_live_files(path: Path) -> bool:
    if _IGNORED_PARTS.intersection(path.parts):
        return False
    if path.is_file():
        return path.suffix.lower() not in {".pyc", ".pyo"}
    return path.is_dir() and next(_live_files_under(path), None) is not None


def _repository_paths():
    for root_name in _SCAN_ROOTS:
        yield from _live_files_under(REPO / root_name)


def test_no_ntt_paths_exist():
    forbidden_paths = [
        SOURCE / "ir" / "ops" / "ntt",
        SOURCE / "rules" / "ntt",
        SOURCE / "ir" / "backend.py",
        SOURCE / "targets" / "ntt.py",
        SOURCE / "targets" / "ntt_options.py",
        SOURCE / "targets" / "pyntt.py",
        SOURCE / "targets" / "pyntt_split.py",
        SOURCE / "codegen" / "cpp" / "ftt" / "NTT-LICENSE",
    ]
    assert not [str(path.relative_to(REPO)) for path in forbidden_paths if _has_live_files(path)]
    assert (SOURCE / "codegen" / "cpp" / "ftt" / "THIRD-PARTY-LICENSE").is_file()
    relative_paths = (path.relative_to(REPO) for path in _repository_paths())
    assert not [
        str(path) for path in relative_paths
        if any(_FORBIDDEN_NTT_TOKEN.search(part) for part in path.parts)
    ]


def test_no_ntt_traces_in_repository():
    self_path = Path(__file__).resolve()
    violations = []

    def scan_file(path):
        if path.resolve() == self_path:
            return
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "ntt" not in text.lower():
            return
        for lineno, line in enumerate(text.splitlines(), 1):
            if "ntt" not in line.lower():
                continue
            match = _FORBIDDEN_NTT_TOKEN.search(line)
            if match:
                violations.append((str(path.relative_to(REPO)), lineno, match.group()))

    for name in _SCAN_FILES:
        path = REPO / name
        if path.is_file():
            scan_file(path)
    for path in _repository_paths():
        if path.suffix in _TEXT_SUFFIXES or path.name == "THIRD-PARTY-LICENSE":
            scan_file(path)
    assert not violations, f"Forbidden ntt traces found: {violations[:20]}"


@pytest.mark.parametrize("live_name", ["kernel.py", "notes.txt"])
def test_repository_paths_ignore_bytecode_only_directories(tmp_path, monkeypatch, live_name):
    monkeypatch.setitem(globals(), "REPO", tmp_path)
    removed = tmp_path / "src" / "removed"
    cache = removed / "__pycache__"
    cache.mkdir(parents=True)
    (cache / "foo.cpython-310.pyc").touch()
    (removed / "legacy.pyo").touch()
    assert not list(_repository_paths())
    assert not _has_live_files(removed)

    live = removed / live_name
    live.touch()
    assert list(_repository_paths()) == [live]
    assert _has_live_files(removed)
    assert _has_live_files(live)
