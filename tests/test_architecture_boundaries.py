import ast
from pathlib import Path

import pytest


SOURCE = Path(__file__).resolve().parents[1] / "src" / "flagmega"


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
