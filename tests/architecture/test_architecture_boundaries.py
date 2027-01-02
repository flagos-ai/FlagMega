# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import ast
import re
import subprocess
import sys
from importlib import import_module
from importlib.util import resolve_name
from types import ModuleType

import pytest



from tests.architecture.source_paths import SOURCE, _live_files_under

_PREEXISTING_IR_CALLABLE_EXPORTS = {"flagmega.ir.fusion", "flagmega.ir.types.data_type"}

# Persist the contract from f530fa8a2dccc845a49f179b15b52d555e53ab10 so
# this checks compatibility even after the repository's HEAD changes.
_PRE_RELOCATION_NUMERICAL_CONTRACT = {
    "byteorder": "little",
    "files": {
        "evaluator/backends/numpy_backend.py": "620d51bf3ed6767226f2559b6b94c13cde5ed27c04c971364d12f59b43a3e6ee",
        "evaluator/core/recipe_scope.py": "46facfa01d7caa2c3184cb1a3db0eeacd2f272dd7f381d96c109fd8f6a23e620",
        "evaluator/backends/torch_backend.py": "3c0dc67523de42f306e48100989d20478be4c802eca15188b69e3e7a3753261c",
        "evaluator/core/context.py": "dc24a2bd41e7fe036bd6bcd3f9dc8eb8ca3886f4562021e7f9f25619d561e0f0",
        "ir/ops/core.py": "059b47052944ecbf3a0c417832eb9b4c7a66bcfe85af05c455e5ee780bcf9c79",
        "ir/types/distributed_inference.py": "88a4b58daba5eecf9003de30bc5df38f8d5bde8ae483abed6b37d6e3896e3720",
        "ir/types/distributed_type.py": "e54fa1fdabd391d7dfe54ffd1bccda83cf9a2361ea6f8dba62fe077b1d723d07",
        "ir/ops/builtin/weight.py": "e29c07ce7fdc51856495038b720411ce9f4a24bcd1c7fc10d24e810db303dd42",
        "ir/ops/builtin/splat_const.py": "0bc836126c7510bee9d772006ad9b9a7ecc945e2522063495360fc08734a3728",
        "ir/ops/distributed/sharded_view.py": "1181de15695904cd08874cce808e779d210e7ac38f9f36798eca25391b2a7c9d",
        "ir/ops/distributed/boxing.py": "eaeae95e9a9f4ab389b4fca8ba080a0502fec09e806a4a7c2c756a981576f054",
        "ir/ops/math/vectorized_binary.py": "5cd23bcd6529a4252eb87d7fb1e0bb364d05983dc8195249f68e50d3a46836ef",
        "ir/ops/tensors/bitcast.py": "aad67cf50d4e789dcbbb805ca80dc9220e0725373eec0595f0e1747ae29260b8",
        "ir/ops/tensors/pack.py": "070cf3ed4b6c8048449a695653cc7c9f5b4018eee104af6c391cf6d7f187fb6b",
    },
    "writer_functions": {
        "_write_chip_sharded_buffer": "40006ff1da51dd33b7749cf4a412acb6135042ae08ab18958428008ab84b6d13",
        "_extract_local_shard": "7e00eca10cdc6e25a44ae11be37ddf2fd652deb1224c56b6a680c1db9c6782d9",
        "_as_numpy_array": "cefe0707075875b4423be8aba3b44e5a59b51c5f799d25c6f88bb7045ea3765a",
        "_range_numpy_array": "023a9c410c0caa35454bb512a26fde05f4fa8b677dc6f50ed87cbe7ee60c6a28",
        "_write_rdata_entry": "de68ee499930b30a3987c6f3fd865b806de556adfc8e0fdf6fbe90af677597d0",
        "_write_rdata_range": "670b9beaae7fb808d98c4c96b8c8f390cd0de0d1b2f2a0cf7ec7fb46f9dfcd75",
        "_tensor_buffer": "ef4e0d3c153cc48e75822a200b48814e728ded07cb63c87e0f042e6db2157e18",
    },
}


def _imports(file, source=None):
    package = ".".join(("flagmega", *file.relative_to(SOURCE).parts[:-1]))
    if source is None:
        source = file.read_text()
    for node in ast.walk(ast.parse(source, filename=str(file))):
        if isinstance(node, ast.Import):
            yield node.lineno, None, tuple(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            parent = node.module or ""
            if node.level:
                parent = resolve_name("." * node.level + parent, package)
            yield node.lineno, parent, tuple(f"{parent}.{alias.name}" for alias in node.names)


@pytest.mark.parametrize("module_name", [
    "flagmega._module_relocations",
    "flagmega.ir.ops.nn.softmax",
    "flagmega.ir.norm_q8_contract",
    "flagmega.abi.triton_kernels.dp4a",
    "flagmega.compiler.core.codegen.triton.abi.call_abi",
    "flagmega.compiler.targets.portable_triton_implementations",
    "flagmega.compiler.core.codegen.triton.families.selection.simple",
    "flagmega.compiler.core.codegen.triton.iq4_streaming_renderer",
    "flagmega.compiler.core.codegen.triton.families.bindings.sparse_experts",
    "flagmega.compiler.core.passes.tir.materialize_execution_functions",
])
def test_retired_module_paths_are_rejected(module_name):
    with pytest.raises(ModuleNotFoundError):
        import_module(module_name)


def test_no_legacy_module_relocation_system_or_meta_path_hooks():
    assert not (SOURCE / "_module_relocations.py").exists()
    assert not (SOURCE / "dialects/quantized/iq4_xs_q8_1/ops/_legacy_norm_q8_contract.py").exists()
    assert all(not type(finder).__module__.startswith("flagmega") for finder in sys.meta_path)


def test_all_source_modules_are_reachable_through_package_attributes():
    modules = []
    for path in sorted(SOURCE.rglob("*.py")):
        if "tests" in path.relative_to(SOURCE).parts:
            continue
        name = ".".join(path.relative_to(SOURCE.parent).with_suffix("").parts).removesuffix(".__init__")
        __import__(name)
        modules.append(name)

    assert _PREEXISTING_IR_CALLABLE_EXPORTS <= set(modules)
    for name in modules:
        parts = name.split(".")
        module = sys.modules[parts[0]]
        for index, part in enumerate(parts[1:], start=2):
            parent = module
            module = vars(parent).get(part)
            prefix = ".".join(parts[:index])
            if prefix in _PREEXISTING_IR_CALLABLE_EXPORTS:
                assert callable(vars(parent)[part]) and isinstance(sys.modules[prefix], ModuleType), prefix
                module = sys.modules[prefix]
            else:
                assert isinstance(module, ModuleType) and module is sys.modules[prefix], (name, prefix, module)


@pytest.fixture
def _isolated_xdg_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))


@pytest.mark.requires_reflink
def test_numerical_contract_matches_head_and_verifies_materialized_artifact(
    _isolated_xdg_cache, tmp_path, monkeypatch,
):
    from flagmega.artifacts import write_artifact
    from flagmega.artifacts.readonly import materialized_source
    from flagmega.compiler.core.evaluator.core.materialization_contract import (
        MATERIALIZATION_CONTRACT_SCHEMA,
        current_materialization_contract,
    )
    from flagmega.artifacts.readonly.tests.test_materialized_source_negative import (
        _verify_cli,
        _write_with_recorded_contract,
    )
    from flagmega.artifacts.readonly.tests.test_materialized_source_rdata import create_example

    assert materialized_source.numerical_contract() == current_materialization_contract().to_data()
    assert materialized_source.numerical_contract()["schema"] == MATERIALIZATION_CONTRACT_SCHEMA
    materialized_source_example = create_example(tmp_path / "source")
    checkpoint, _, current, source, _, _ = materialized_source_example
    canonical = tmp_path / "canonical-contract"
    write_artifact(current, canonical, target="nvidia-sm120", checkpoint=checkpoint, readonly_source=source)
    _verify_cli(canonical)

    historical = tmp_path / "historical-contract"
    _write_with_recorded_contract(
        materialized_source_example, historical, _PRE_RELOCATION_NUMERICAL_CONTRACT, monkeypatch,
    )
    _verify_cli(historical, error="numerical implementation contract changed")


_TEMPLATE_IMPORT = re.compile(
    r"^[ \t]*((?:from[ \t]+[\w.]+[ \t]+import|import)[ \t]+(?:\([^)]*\)|(?:\\\n|[^\n;#])+))",
    re.MULTILINE,
)
_JINJA_TAG = re.compile(r"(?P<expression>\{\{.*?\}\})|\{%.*?%\}|\{#.*?#\}", re.DOTALL)


def test_compiler_and_templates_import_existing_modules():
    violations = []
    files = [file for file in _live_files_under(SOURCE) if "tests" not in file.relative_to(SOURCE).parts]
    canonical_modules = {
        ".".join(("flagmega", *file.relative_to(SOURCE).with_suffix("").parts)).removesuffix(".__init__")
        for file in files if file.suffix == ".py"
    }
    for file in files:
        if file.suffix == ".py":
            imports = _imports(file)
        elif file.suffix == ".jinja":
            source = _JINJA_TAG.sub(
                lambda tag: ("_template_expression" if tag["expression"] else "") + "\n" * tag[0].count("\n"),
                file.read_text(),
            )
            imports = (
                (source.count("\n", 0, match.start()) + lineno, parent, names)
                for match in _TEMPLATE_IMPORT.finditer(source)
                for lineno, parent, names in _imports(file, match[1].strip())
            )
        else:
            continue
        for lineno, parent, names in imports:
            targets = (parent,) if parent is not None else names
            for module in targets:
                if (module.startswith("flagmega.") and module not in canonical_modules
                        and "_template_expression" not in module):
                    violations.append((str(file.relative_to(SOURCE)), lineno, module))
    assert not violations


@pytest.mark.parametrize(("module", "expected"), [
    ("flagmega.ir.ops.nn.elementwise.softmax", 0),
    ("flagmega.ir.ops.nn.softmax", 10),
])
def test_verify_checkpoint_softmax_import(tmp_path, module, expected):
    from flagmega import IRBuilder, emit_module
    from flagmega.ir import tensor_type

    builder = IRBuilder(dialect="high_level", stage="imported")
    value_type = tensor_type("float32", [8])
    value = builder.var("value", value_type, id="value")
    result = builder.call("nn.softmax", [value], value_type, id="result", attrs={"axis": -1})
    builder.function("main", [value], [result])
    checkpoint = emit_module(builder.build(entry="main"), tmp_path / "softmax.py")
    with checkpoint.open("a", encoding="utf-8") as handle:
        handle.write(f"\nfrom {module} import Softmax\n")

    result = subprocess.run([
        sys.executable, "-m", "flagmega", "verify", str(checkpoint),
        "--expect-stage", "imported", "--expect-dialect", "high_level", "--json",
    ], capture_output=True, text=True)
    assert result.returncode == expected, result.stdout + result.stderr


@pytest.mark.parametrize(("paths", "forbidden"), [
    (("compiler/targets",), "flagmega.compiler.core.importer"),
    (("runtime",), "flagmega.optimize"),
    (("compiler/core/passes/tir/bufferize",), "flagmega.ir.ops.nn"),
    ((
        "compiler/core/passes/core/g3_adapter_inventory.py",
        "compiler/core/passes/core/macro_lowering.py",
        "compiler/core/passes/tir/lowering/plan_storage_alignments.py",
        "compiler/core/passes/distributed/search/independent_task_domain.py",
    ), "flagmega.compiler.core.codegen"),
    ((
        "compiler/ops/fused/fuse_egraph_regions.py",
        "compiler/ops/fused/fuse_gated_blocks.py",
        "compiler/ops/fused/fuse_moe_regions.py",
        "compiler/ops/fused/fuse_quantized_activations.py",
        "compiler/ops/fused/fuse_regions.py",
        "compiler/ops/fused/fuse_structured_regions.py",
    ), "flagmega.compiler.core.codegen"),
])
def test_layer_imports(paths, forbidden):
    violations = []
    for path in paths:
        entry = SOURCE / path
        files = (
            sorted(f for f in entry.rglob("*.py") if "tests" not in f.relative_to(SOURCE).parts)
            if entry.is_dir()
            else [entry]
        )
        assert files
        for file in files:
            for lineno, parent, names in _imports(file):
                for name in (parent, *names):
                    if name and (name == forbidden or name.startswith(forbidden + ".")):
                        violations.append((str(file.relative_to(SOURCE)), lineno, name))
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


def test_module_scope_does_not_read_the_environment():
    violations = []
    for root in ("compiler/core/codegen", "compiler/targets"):
        for file in sorted((SOURCE / root).rglob("*.py")):
            visitor = ModuleScopeEnvironmentReads()
            visitor.visit(ast.parse(file.read_text(), filename=str(file)))
            violations.extend((file.relative_to(SOURCE), line) for line in visitor.lines)
    assert not violations
