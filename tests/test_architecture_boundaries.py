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


def test_no_eval_or_exec_in_codegen():
    violations = []
    for path in sorted((SOURCE / "codegen").rglob("*.py")):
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


def test_kernel_call_renderers_is_a_thin_facade():
    from flagmega.codegen.triton import kernel_call_renderers as facade

    root = SOURCE / "codegen/triton"
    assert len((root / "kernel_call_renderers.py").read_text().splitlines()) < 250
    names = {
        "__init__", "common", "distributed", "matmul", "quantized", "norm", "attention",
        "gdn", "elementwise", "misc", "sparse_experts",
    }
    domain_path = root / "renderers"
    assert names <= {file.stem for file in domain_path.glob("*.py")}
    levels = {name: 2 for name in names} | {"common": 0, "distributed": 1}
    for name in names:
        for node in ast.walk(ast.parse((domain_path / f"{name}.py").read_text())):
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                assert not module.endswith(".kernel_call_renderers")
                if module.startswith("flagmega.codegen.triton.renderers."):
                    assert levels[module.rsplit(".", 1)[1]] < levels[name]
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
        _physical_component_owner _block_fp8_call _dense_matmul_call _dense_matmul_glu_call
        _dense_matmul_norm_stats_call _iq4_projection_alignment _iq4_schedule_context
        _k_major_n8_k16_k_contiguity _matmul_glu_call _qkv_parallel_linear_call
        _scaled_accumulation_mode _add_norm_stats_call _elementwise_call _encode_qkv_rope_with_cache
        _gather_reduce_add_norm_apply_call _gather_reduce_add_norm_stats_call _norm_stats_call
        _paged_attention_combine_call _paged_attention_gated_combine_call
        _paged_attention_partial_call _repack_vector_coordinates
    """.split()
    assert not [name for name in required if not hasattr(facade, name)]


def test_functional_and_pattern_match_match_op_definitions():
    from flagmega.ir.functional import F as constructors
    from flagmega.ir.ops.core import definitions
    from flagmega.pattern_match.functional import F as patterns

    functional = {(d.namespace, d.functional_name): d for d in definitions()
                  if d.namespace is not None and d.functional_name is not None}
    assert len(functional) >= 165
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


def test_no_nvidia_ptx_in_portable_triton_amd_renders():
    from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
    from flagmega.targets import get_target
    from flagmega.targets.portable_triton_implementations import portable_triton_implementation_model
    from tests.targets.test_amd_gguf_compilation import NVIDIA_INSTRUCTIONS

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
        assert not {value for value in NVIDIA_INSTRUCTIONS if value in source}, template
    key_families = {
        "block_fp8/simt", "matmul_glu/simt", "gated_block_fp8/simt",
        "kda_gated_recurrent_core/local", "staged_routing/local", "hyper_inject/local",
        "rotary_embedding/decode", "qsa_indexer/decode", "embedding/decode",
    }
    assert {f"kernels/{family}.py.jinja" for family in key_families} <= seen
