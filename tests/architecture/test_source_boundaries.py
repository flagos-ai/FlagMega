# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import ast
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from jinja2 import Environment, meta

from tests.architecture.source_paths import REPO, SOURCE, _has_live_files, _live_files_under
from tests.architecture.test_architecture_boundaries import _imports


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
def _repository_paths():
    for root_name in _SCAN_ROOTS:
        yield from _live_files_under(REPO / root_name)


def test_no_ntt_paths_exist():
    forbidden_paths = [
        SOURCE / "ir" / "ops" / "ntt",
        SOURCE / "compiler" / "rules" / "ntt",
        SOURCE / "ir" / "backend.py",
        SOURCE / "compiler" / "targets" / "ntt.py",
        SOURCE / "compiler" / "targets" / "ntt_options.py",
        SOURCE / "compiler" / "targets" / "pyntt.py",
        SOURCE / "compiler" / "targets" / "pyntt_split.py",
        SOURCE / "compiler" / "core" / "codegen" / "cpp" / "ftt" / "NTT-LICENSE",
    ]
    assert not [str(path.relative_to(REPO)) for path in forbidden_paths if _has_live_files(path)]
    assert (SOURCE / "compiler" / "core" / "codegen" / "cpp" / "ftt" / "THIRD-PARTY-LICENSE").is_file()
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


def test_no_eval_or_exec_in_codegen():
    violations = []
    for path in sorted((SOURCE / "compiler/core/codegen").rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        modules = {"builtins"}
        operators = {"eval", "exec"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(alias.asname or alias.name for alias in node.names if alias.name == "builtins")
            if isinstance(node, ast.ImportFrom) and node.module == "builtins":
                operators.update(alias.asname or alias.name for alias in node.names if alias.name in {"eval", "exec"})
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            target = node.func
            if (isinstance(target, ast.Name) and target.id in operators
                    or isinstance(target, ast.Attribute) and target.attr in {"eval", "exec"}
                    and isinstance(target.value, ast.Name) and target.value.id in modules):
                violations.append((path.relative_to(SOURCE), node.lineno))
    assert not violations


def test_op_categorized_directory_taxonomy():
    from flagmega.compiler.core.codegen.categories import KERNEL_FAMILY_CATEGORIES, OP_CATEGORY_SET

    def contents(path):
        entries = [entry for entry in (SOURCE / path).iterdir() if _has_live_files(entry)]
        return (
            {entry.name for entry in entries if entry.is_dir()},
            {entry.name for entry in entries if entry.is_file()},
        )

    def categorized(path, allowed_files, *, allowed_dirs=OP_CATEGORY_SET):
        dirs, files = contents(path)
        assert dirs <= allowed_dirs, (path, dirs - allowed_dirs)
        assert files == allowed_files, (path, files ^ allowed_files)
        return dirs

    triton = "compiler/core/codegen/triton"
    dirs = categorized(
        triton,
        set("""__init__.py backend.py cost_model.py implementation.py kernel_call_renderers.py lowering.py
        module.py.jinja portable.toml program_emitter.py programs.py.jinja
        registry.py renderer.py scheduler.py selection.py synthesizer.py templates.py tir_package.py""".split()),
        allowed_dirs=set("assets entrypoints families formats kernels layout "
                         "programs traits".split()),
    )
    assert dirs == set("entrypoints families formats kernels layout "
                       "programs traits".split())
    assert not _has_live_files(SOURCE / "compiler/core/codegen/triton/abi")
    assert not _has_live_files(SOURCE / "compiler/core/codegen/triton/candidates")
    assert not _has_live_files(SOURCE / "compiler/core/codegen/triton/catalogs")
    assert not _has_live_files(SOURCE / "compiler/core/codegen/triton/microkernels")
    assert not _has_live_files(SOURCE / "compiler/core/codegen/triton/renderers")

    triton_kernels = f"{triton}/kernels"
    cpp_kernels = "compiler/core/codegen/cpp/templates/kernels"
    assert not _has_live_files(SOURCE / "compiler/core/codegen/cpp/kernels")
    families = {}
    for root, root_files in ((triton_kernels, {"__init__.py"}), (cpp_kernels, set())):
        categories = categorized(root, root_files, allowed_dirs=OP_CATEGORY_SET | {"_shared"})
        for category in categories - {"_shared"}:
            family_dirs, files = contents(f"{root}/{category}")
            assert files <= {"__init__.py"}, (root, category, files)
            for family in family_dirs:
                assert KERNEL_FAMILY_CATEGORIES.get(family) == category, (root, category, family)
                if root == triton_kernels:
                    families[family] = category
    assert {"dense_matmul", "ragged_paged_attention", "gated_delta_net", "rms_norm", "embedding"} <= families.keys()

    triton_categories = OP_CATEGORY_SET | {"platforms"}
    categorized(f"{triton}/families/bindings", {"__init__.py", "common.py"}, allowed_dirs=triton_categories)
    categorized(
        f"{triton}/families/selection", {"__init__.py", "core.py", "dispatch.py", "loader.py", "workspaces.py"},
        allowed_dirs=triton_categories,
    )
    categorized(f"{triton}/families/microkernel", {"__init__.py", "core.py", "materialization.py", "selection.py"},
                allowed_dirs=triton_categories)
    categorized("ir/ops/nn", {"__init__.py"})
    assert not _has_live_files(SOURCE / "ir/ops/ftt")
    assert not _has_live_files(SOURCE / "compiler/rules/ftt")
    assert contents("compiler/core/dialects") == (set(), {"__init__.py"})
    dirs, files = contents("compiler/targets/nvidia")
    assert dirs == {"sm89", "sm90", "sm120"}
    assert files == {
        "__init__.py", "capability.py", "launch.py", "machine.py", "memory.py",
         "distributed_providers.py", "package.py", "shared_layout.py", "verification.py", "verifier.py", "workspaces.py",
        "sm89.toml", "sm90.toml", "sm120.toml",
    }
    assert not _has_live_files(SOURCE / "compiler/targets/nvidia/ops")
    assert contents("compiler/targets/nvidia/sm89") == (set(), {"__init__.py", "target.py"})
    assert contents("compiler/targets/nvidia/sm90") == ({"passes"}, {"__init__.py", "target.py"})
    assert contents("compiler/targets/nvidia/sm120") == ({"passes"}, {"__init__.py", "target.py", "decode_policy.py"})
    assert contents("compiler/targets/nvidia/sm90/passes") == (set(), {"__init__.py"})
    assert contents("compiler/targets/nvidia/sm120/passes") == (set(), {"__init__.py"})
    _, files = contents("compiler/core/passes")
    assert not {name for name in files if name.startswith(("form_", "fuse_", "routed_bank_"))}
    assert files.isdisjoint({
        "gated_delta_net.py", "insert_iq4_xs_q8_1_preparation.py", "interleaved_projection.py",
        "norm_stats.py", "packed_qkv_combine.py", "lower_sm120_nvfp4.py",
    })


def test_op_categorized_directory_taxonomy_ignores_bytecode_only_directory(tmp_path, monkeypatch):
    source = tmp_path / "flagmega"
    shutil.copytree(SOURCE, source, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(sys.modules[__name__], "SOURCE", source)
    removed = source / "compiler/core/codegen/triton/sparse_experts"
    cache = removed / "__pycache__"
    cache.mkdir(parents=True)
    (cache / "foo.cpython-310.pyc").touch()
    test_op_categorized_directory_taxonomy()

    (removed / "foo.py").touch()
    with pytest.raises(AssertionError, match="sparse_experts"):
        test_op_categorized_directory_taxonomy()


def test_all_jinja_template_includes_resolve():
    environment = Environment(extensions=("jinja2.ext.do",))
    missing = []
    for root in (SOURCE / "compiler/core/codegen/triton", SOURCE / "compiler/core/codegen/cpp/templates"):
        for file in sorted(root.rglob("*.jinja")):
            tree = environment.parse(file.read_text(), filename=str(file))
            for reference in meta.find_referenced_templates(tree):
                if reference is not None and not (root / reference).is_file():
                    missing.append((file.relative_to(root), reference))
    assert not missing


def test_kernel_call_renderers_is_a_thin_facade():
    from flagmega.compiler.core.codegen.triton import kernel_call_renderers as facade

    root = SOURCE / "compiler/core/codegen/triton"
    assert len((root / "kernel_call_renderers.py").read_text().splitlines()) < 250
    levels = {
        category: level
        for level, categories in enumerate((
            ("common",),
            ("distributed",),
            ("tensor", "elementwise"),
            ("quantized", "norm"),
            ("matmul", "attention", "recurrent", "moe", "residual", "embedding", "sampling"),
        ))
        for category in categories
    }
    prefix = "flagmega.compiler.core.codegen.triton.families.bindings"
    files = {}
    for file in sorted((root / "families/bindings").rglob("*.py")):
        parts = file.relative_to(root / "families/bindings").with_suffix("").parts
        module_parts = parts[:-1] if file.name == "__init__.py" else parts
        files[".".join((prefix, *module_parts))] = file

    def category(name):
        return name.removeprefix(prefix + ".").split(".", 1)[0]

    dependencies = {module: set() for module in files}
    for module, file in files.items():
        for lineno, parent, names in _imports(file):
            for name in (parent, *names):
                assert name != "flagmega.compiler.core.codegen.triton.kernel_call_renderers", (file, lineno)
            for name in names:
                # Resolve imported submodules first, then symbol imports from a module.
                target = name if name in files or parent is None else parent
                if target == prefix:
                    continue
                if target.startswith(prefix + "."):
                    assert target in files, (file, lineno, target)
                    assert module != prefix, (file, lineno, target)
                    caller, callee = category(module), category(target)
                    assert (caller == callee and caller != "common"
                            or levels[callee] < levels[caller]), (file, lineno, target)
                    dependencies[module].add(target)

    checked = set()

    def visit(module, path):
        assert module not in path, (*path, module)
        if module not in checked:
            for target in dependencies[module]:
                visit(target, (*path, module))
            checked.add(module)

    for module in dependencies:
        visit(module, ())
    required = """
        prepare_kernel_calls register_family_encoder supports_vectorized_q8
        _FAMILY_ENCODERS _MAX_OWNER_LOCAL_ROWS _access_in_result_domain
        _bind_transfer_pipeline_parameters _buffer _buffers _call_runtime_arguments
        _next_power_of_two _parameter _pointer _same_suffix_local_mapping
        _scalar_expression _scalar_last_axis_domain _scalar_local_domain _static_shape
        _triton_dtype _unflattened_coordinates _canonical_writer_active
        _compact_source_coordinates _cross_chip_partial_source _distributed_unique_writer_active
        _exclusive_participation_active _linear_owner_expression _mesh_coordinate
        _partial_group_owner_expression _partial_group_owner_expression_for_axes
        _physical_component_owner _dense_matmul_call
        _k_major_n8_k16_k_contiguity _elementwise_call
    """.split()
    assert not [name for name in required if not hasattr(facade, name)]


def test_functional_and_pattern_match_match_op_definitions():
    from flagmega.ir.functional import F as constructors
    from flagmega.ir.ops.core import definitions
    from flagmega.compiler.core.rewrite.pattern_match.functional import F as patterns

    functional = {(d.namespace, d.functional_name): d for d in definitions()
                  if d.namespace is not None and d.functional_name is not None}
    assert {"builtin", "control", "shapes", "tensors", "math", "nn", "distributed"} <= {
        namespace for namespace, _ in functional
    }
    for facade, prefix, composites in (
        (constructors, "", {("math", "silu_mul"), ("tensors", "get_items")}),
        (patterns, "is_", {("math", "is_add_commutative"), ("math", "is_mul_commutative"),
                            ("math", "is_silu_mul"), ("tensors", "is_get_item_at")}),
    ):
        for (namespace, name), definition in functional.items():
            assert not _FORBIDDEN_NTT_TOKEN.search(f"{namespace}.{name}")
            entry = getattr(getattr(facade, namespace), prefix + name)
            assert getattr(entry, "__flagmega_op_definition__", None) is definition
        for namespace in {namespace for namespace, _ in functional}:
            owner = getattr(facade, namespace)
            for name in vars(owner):
                entry = getattr(owner, name)
                if name.startswith("_") or not callable(entry):
                    continue
                definition = getattr(entry, "__flagmega_op_definition__", None)
                if (namespace, name) in composites:
                    assert definition is None
                else:
                    assert definition is functional[(namespace, name.removeprefix(prefix))]


def test_loading_core_checkpoint_and_binding_late_ops_keeps_ir_isolated(tmp_path):
    checkpoint = tmp_path / "dialect.py"
    checkpoint.write_text("""
from flagmega import ir as fm

FLAGMEGA_IR_VERSION = fm.IR_VERSION
DIALECT = "high_level"
STAGE = "imported"

class Graph(fm.Module):
    def __init__(self):
        super().__init__(dialect="high_level", stage="imported", entry="main")

    def forward(self):
        value = self.input("x", fm.tensor_type(fm.vector_type("bfloat16", (2,)), [1, 8]))
        output = fm.F.tensors.cast(value, fm.vector_type("float32", (2,)))
        self.function("main", (value,), (output,))

MODULE = Graph().build()
""")
    result = subprocess.run(
        [sys.executable, "-c", """
import sys

from flagmega import ir
from flagmega.compiler.core.rewrite import pattern_match
from flagmega.ir.ops.core import OpDefinition, op_definition

assert not any(name.startswith("flagmega.compiler.core.dialects.") for name in sys.modules)
module = ir.load_module(sys.argv[1], expected_stage="imported", expected_dialect="high_level")
assert module.nodes[-1].op == "tensors.cast"
assert "cast" in vars(ir.F.tensors)
assert "is_cast" in vars(pattern_match.F.tensors)
assert not any(name.startswith((
    "flagmega.compiler.core.dialects.", "flagmega.compiler.core.passes", "flagmega.compiler.targets", "flagmega.compiler.core.codegen",
)) for name in sys.modules)

@op_definition("example.identity", namespace="example", functional_name="identity")
class Identity(OpDefinition):
    pass

assert vars(ir.F.example)["identity"].__func__.__flagmega_op_definition__ is Identity
assert vars(pattern_match.F.example)["is_identity"].__func__.__flagmega_op_definition__ is Identity
""", str(checkpoint)], capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_no_nvidia_ptx_in_portable_triton_amd_renders():
    from flagmega.compiler.core.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
    from flagmega.compiler.targets import get_target
    from flagmega.compiler.core.codegen.triton.families.selection.loader import portable_triton_implementation_model
    from tests.targets.test_amd_gguf_compilation import assert_rdna_source

    target = get_target("amd-gfx1100")
    registry = TritonTemplateRegistry()
    seen = set()
    context = dict(platform="amd", target_architecture="gfx1100", render_calls=(), use_tle=False, tn=16, mesh_size=1)
    for implementation in portable_triton_implementation_model().implementations:
        if not (implementation.facts.get("portable_triton") and set(implementation.requires) <= target.capability.features):
            continue
        spec = KernelTemplateSpec(implementation.family, implementation.variant, "amd", "gfx1100")
        template = registry.resolve(spec)
        if template in seen:
            continue
        seen.add(template)
        source = registry.render(template, {**context, **implementation.parameters})
        assert_rdna_source(source)
    key_families = {
        "matmul/dense_matmul/gemv", "matmul/dense_matmul/split_k_gemv",
        "embedding/embedding/decode",
    }
    assert {
        registry.resolve(KernelTemplateSpec(*family.split("/")[-2:], "amd", "gfx1100"))
        for family in key_families
    } <= seen


def test_all_python_package_directories_have_init_for_wheel_packaging():
    """setuptools uses namespaces = false; every Python package directory needs __init__.py."""
    needed = set()
    for py_file in SOURCE.rglob("*.py"):
        if "__pycache__" in py_file.parts:
            continue
        directory = py_file.parent
        while directory != SOURCE.parent:
            needed.add(directory)
            directory = directory.parent
    missing = sorted(
        str(directory.relative_to(SOURCE.parent))
        for directory in needed
        if not (directory / "__init__.py").is_file()
    )
    assert not missing, f"Python package directories missing __init__.py: {missing}"
