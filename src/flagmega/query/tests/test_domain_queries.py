# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
from pathlib import Path

import pytest

from flagmega.compiler.targets import target_names
from flagmega.query import (
    build_codebase_graph,
    query_deps,
    query_ext,
    query_fusion,
    query_op,
    query_recipe,
    query_schedule,
    query_stage,
    query_symbols,
    query_target,
    query_where,
)
from flagmega.query.registries import _stage_symbols

ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture(scope="module")
def graph():
    return build_codebase_graph(ROOT)


def test_operator_definitions_and_references(graph):
    result = query_op(graph, ROOT, "nn.rms_norm")
    definition, = result["definitions"]
    assert definition["class"] == "RMSNorm"
    assert [item["name"] for item in definition["parameters"]] == ["value", "weight"]
    assert "epsilon" in [item["name"] for item in definition["attributes"]]
    assert any(row["path"].endswith("ops/norm/evaluate.py") for row in result["evaluator_providers"])
    assert any(row["path"].endswith("ops/fused/fuse_regions.py") for row in result["passes"])
    assert any(row["path"].endswith("ops/norm/codegen/triton/select.py") for row in result["candidates"])
    assert any(row["path"].endswith("ops/norm/codegen/triton/templates/rms_norm/portable.py.jinja") for row in result["templates"])
    assert result["tests"]
    matmul = query_op(graph, ROOT, "math.matmul")
    assert matmul["definitions"][0]["path"].startswith("src/flagmega/ir/ops/math/")
    assert any(op["id"] == "nn.rms_norm" for op in query_op(graph, ROOT, "rms_norm")["definitions"])


@pytest.mark.parametrize(("name", "architecture"), [
    ("nvidia-sm120", "sm120"), ("nvidia-sm90", "sm90"), ("amd-gfx1100", "gfx1100"),
    ("ascend-910", "c220"), ("iluvatar-bi-v150", "bi_v150"), ("iluvatar-mr100", "mr100"),
])
def test_target_platform_resolution(graph, name, architecture):
    assert name in {item["name"] for item in query_target(graph, ROOT)["targets"]}
    result = query_target(graph, ROOT, name)
    assert result["arch"] == architecture
    assert result["path"].endswith(f"/{architecture}/target.py")
    assert result["machines"]
    assert result["capabilities"]
    assert result["catalogs"]
    assert result["device_hal"][0]["path"].endswith(f"/{result['vendor']}/hal.py")
    assert result["tests"]
    target_prefixes = (
        "src/flagmega/compiler/core/targets/tests/",
        f"src/flagmega/compiler/targets/{result['vendor']}/tests/",
    )
    test_groups = [not item["path"].startswith(target_prefixes) for item in result["tests"]]
    assert test_groups == sorted(test_groups)
    if architecture in {"sm90", "sm120"}:
        assert test_groups[0] is False
    if architecture == "sm120":
        for key in ("policies", "microkernels", "templates", "native_assets"):
            assert result[key], key
        assert result["hardware_profile"]["compute"]["max_blocks_per_unit"] == 24
        assert len(result["schedule_rules"]) >= 20


def test_query_schedule_filters_builtin_and_external_rules(tmp_path, monkeypatch):
    all_rules = query_schedule(ROOT)
    assert len(all_rules["profiles"]) == len(target_names())
    assert len(all_rules["rules"]) >= 30

    nvfp4 = query_schedule(ROOT, target="nvidia-sm120", op_kind="matmul", variant="nvfp4_gemv")
    assert len(nvfp4["profiles"]) == 1
    assert len(nvfp4["rules"]) == 5
    assert all(rule["weight_encoding"] == "nvfp4" for rule in nvfp4["rules"])
    grouped_nvfp4 = query_schedule(ROOT, target="nvidia-sm120", op_kind="grouped_matmul", variant="nvfp4_gemv")
    assert len(grouped_nvfp4["rules"]) == 2

    ext = tmp_path / "ext_tuning.json"
    ext.write_text(
        '{"schema": "flagmega.schedule-tuning/v1", "rules": ['
        '{"target": "nvidia-sm90", "op_kind": "matmul", "variant": "probe_ext", '
        '"tile_m": 1, "tile_n": 64, "tile_k": 32, "num_warps": 4, "rationale": "ext"}]}',
        encoding="utf-8",
    )
    monkeypatch.setenv("FLAGMEGA_SCHEDULE_TUNING_FILE", str(ext))
    filtered = query_schedule(ROOT, target="nvidia-sm90", variant="probe")
    assert filtered["external_tuning_file"] == str(ext)
    assert len(filtered["rules"]) == 1 and filtered["rules"][0]["variant"] == "probe_ext"

    with pytest.raises(ValueError, match="Unknown target"):
        query_schedule(ROOT, target="unknown-chip")


def test_query_fusion_filters_builtin_and_external_rules(tmp_path, monkeypatch):
    all_fusion = query_fusion(ROOT)
    assert len(all_fusion["profiles"]) == len(target_names())
    assert all(profile["fusion"] for profile in all_fusion["profiles"])

    gfx = query_fusion(ROOT, target="amd-gfx1151", action="forbid")
    assert len(gfx["rules"]) == 1 and gfx["rules"][0]["pattern"] == "norm_rope"

    ext = tmp_path / "ext_fusion.json"
    ext.write_text(
        '{"schema": "flagmega.fusion-tuning/v1", "rules": ['
        '{"target": "nvidia-sm90", "pattern": "residual_norm", "action": "forbid", "rationale": "ext"}]}',
        encoding="utf-8",
    )
    monkeypatch.setenv("FLAGMEGA_FUSION_TUNING_FILE", str(ext))
    filtered = query_fusion(ROOT, target="nvidia-sm90", pattern="residual_norm")
    assert filtered["external_tuning_file"] == str(ext)
    assert len(filtered["rules"]) == 1 and filtered["rules"][0]["action"] == "forbid"


def test_stage_pipeline_and_dialects(graph):
    result = query_stage(graph, ROOT)
    stages = result["stages"]
    assert len(stages) == 12
    assert stages[0]["name"] == "canonicalize"
    assert [stage["order"] for stage in stages] == list(range(1, len(stages) + 1))
    proposal = query_stage(graph, ROOT, "fuse-regions")
    assert proposal["name"] == "fuse-regions" and proposal["selection_point"]
    assert proposal["passes"]
    lowered = query_stage(graph, ROOT, "lower-tir")
    assert (lowered["input_dialect"], lowered["output_dialect"]) == ("high_level", "semantic_tir")
    buffered = query_stage(graph, ROOT, "bufferize")
    assert (buffered["input_dialect"], buffered["output_dialect"]) == ("semantic_tir", "bufferized_tir")
    assert proposal["order"] < lowered["order"] < buffered["order"]
    extension = query_stage(graph, ROOT, "rewrite-graph")
    assert extension["order"] < proposal["order"]
    assert any(item["name"] == "rewrite_graph" for item in extension["passes"])
    assert any(item["name"] == "bufferize" for item in buffered["passes"])


def test_stage_passes_exclude_annotations(graph):
    lowered = query_stage(graph, ROOT, "lower-tir")
    assert any(item["name"] == "lower_tir" for item in lowered["passes"])
    schema_classes = {(module.path, cls.line) for module in graph.modules.values()
                      if module.domain in {"contracts", "ir", "errors"} for cls in module.classes}
    for stage in [lowered, *query_stage(graph, ROOT)["stages"]]:
        assert not [item for item in stage["passes"] if (item["path"], item["line"]) in schema_classes], stage["name"]
    distribution = query_stage(graph, ROOT, "distribute")
    assert any(item["name"] == "distribute" for item in distribution["passes"])


def test_stage_helper_expansion_walks_executable_bodies():
    helper, = ast.parse("""\
@decorator
async def helper(value: Argument = default) -> Result:
    state: Local = prepare(value)
    return (lambda param=lambda_default: target.transform(param))(state)
""").body
    names, hooks = _stage_symbols([ast.Name(id="helper", ctx=ast.Load())], {"helper": helper})
    assert names.isdisjoint({"decorator", "Argument", "default", "Result", "Local", "lambda_default"})
    assert {"prepare", "transform"} <= names
    assert hooks == {"transform"}


def test_extension_base_classes_and_registrations(graph):
    entries = query_ext(graph, ROOT)["extensions"]
    assert {"CompilerHost", "RuntimeHost", "DeviceHal", "CodegenBackend",
            "TargetExtensionRegistry", "BaseCallGraphRuntime"}.issubset({entry["name"] for entry in entries})
    backend = query_ext(graph, ROOT, "CodegenBackend")
    assert backend["is_protocol"]
    assert {row["name"] for row in backend["registrations"]} == {"CppCodegenBackend", "TritonCodegenBackend"}
    assert all(method["path"].endswith("contracts/codegen.py") and method["line"] for method in backend["methods"])
    hal = query_ext(graph, ROOT, "flagmega.runtime.hal.base.DeviceHal")
    assert {row["name"] for row in hal["registrations"]} >= {"NvidiaDeviceHal", "AmdDeviceHal"}
    runtime = query_ext(graph, ROOT, "BaseCallGraphRuntime")
    assert {item["name"] for item in runtime["subclasses"]} >= {
        "CppCallGraphRuntime", "TritonCallGraphRuntime", "GeneratedTirSingleTensorModule",
    }


def test_primary_extension_implementations_and_registrations(graph):
    entries = {item["name"]: item for item in query_ext(graph, ROOT)["extensions"]}
    targets = entries["TargetPlugin"]
    assert {row["name"] for row in targets["registrations"]} == {
        row["class"] for row in query_target(graph, ROOT)["targets"]
    }
    assert {row["name"] for row in targets["implementations"]} >= {"ConfiguredTarget"}
    expected = {
        "TargetMachine": {"NvidiaSm120Machine", "AmdGfx1201Machine"},
        "TargetCapability": {"Sm120Capability", "AmdCapability"},
        "EvaluateProvider": {"_FunctionProvider"},
        "EvaluateDispatcher": {"EvaluateProviderRegistry"},
        "ImplementationCatalog": {"TritonImplementationModel"},
        "TirSelectionPolicy": {"TritonTirSelectionPolicy"},
        "TirLoweringPolicy": {"TritonTirLoweringPolicy"},
        "MicrokernelSelectionPolicy": {"TritonMicroKernelSelectionPolicy"},
        "WorkspaceAnnotator": {"attach_workspace_requirements"},
    }
    for name, implementations in expected.items():
        assert implementations <= {row["name"] for row in entries[name]["implementations"]}, name
    assert {row["name"] for row in entries["TirSelectionPolicy"]["implementations"]} == {"TritonTirSelectionPolicy"}
    assert {row["name"] for row in entries["StageRegistryProtocol"]["implementations"]} == {"StageRegistry"}
    assert any(row["path"].endswith("ops/norm/evaluate.py") for row in entries["EvaluateProvider"]["registrations"])
    for host, factory in (("CompilerHost", "default_compiler_host"), ("RuntimeHost", "default_runtime_host")):
        assert {row["name"] for row in entries[host]["registrations"]} == {f"{host}.create_default", factory}


def test_placement_and_recipes():
    placement = query_where("microkernel", "nvidia/sm120", "matmul")
    assert placement["directory"] == "src/flagmega/compiler/ops/matmul/codegen/triton/templates/<family>/platforms/nvidia/sm120"
    assert placement["layer"] == "L4" and placement["allowed_import_layers"] == ["L0", "L1", "L2", "L4"]
    jit_placement = query_where("jit-kernel", "nvidia/sm120", "attention")
    assert jit_placement["directory"] == "src/flagmega/compiler/ops/attention/codegen/triton/kernels/platforms/nvidia/sm120"
    assert query_where("jit-kernel", category="recurrent")["directory"] == (
        "src/flagmega/compiler/ops/recurrent/codegen/triton/kernels/portable"
    )
    assert query_where("renderer", category="matmul", dtype="iq4_xs_q8_1")["directory"].endswith(
        "compiler/ops/matmul/codegen/triton/bindings/iq4_xs_q8_1"
    )
    assert query_where("runtime-kernel")["directory"].endswith("/kernels/portable")
    catalog = query_where("catalog", "nvidia/sm120")
    assert catalog["directory"].endswith("/targets/nvidia") and catalog["filename"] == "sm120.toml"
    op_catalog = query_where("catalog", "nvidia/sm120", category="matmul")
    assert op_catalog["directory"].endswith("/ops/matmul/codegen/platforms/nvidia")
    assert op_catalog["filename"] == "sm120.toml"
    assert query_where("target-pass", "ascend/c220")["filename"] == "<verb>_<name>.py"
    assert query_where("test")["layer"] is None
    expected = {"add-op", "add-microkernel", "add-target", "add-quant-format", "add-pass", "add-importer"}
    assert {entry["id"] for entry in query_recipe()["recipes"]} == expected
    for task in expected:
        recipe = query_recipe(task)
        assert [step["step"] for step in recipe["steps"]] == list(range(1, len(recipe["steps"]) + 1))
        assert all((ROOT / step["example"]).exists() for step in recipe["steps"])
        pytest_command, lint, stubs = recipe["verify_commands"]
        assert all((ROOT / path).exists() for path in pytest_command.split()[3:-1])
        assert lint == "flagmega lint --json"
        assert stubs == "python scripts/generate_op_stubs.py --check"


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"role": "unknown"}, "microkernel"),
    ({"role": "hal", "platform": "other/a"}, "iluvatar"),
    ({"role": "target", "platform": "ascend/910"}, "ascend/c220"),
    ({"role": "candidate", "category": "generic"}, "matmul"),
    ({"role": "renderer", "dtype": "iq4_q8"}, "iq4_xs_q8_1"),
    ({"role": "cuda-asset", "platform": "amd/gfx1201"}, "nvidia/"),
])
def test_where_invalid_choices(kwargs, message):
    with pytest.raises(ValueError, match=message):
        query_where(**kwargs)


def test_unknown_queries(graph):
    for query in (query_op, query_target, query_stage, query_ext):
        with pytest.raises(ValueError, match="unknown|Unknown"):
            query(graph, ROOT, "missing-thing")
    for query in (query_deps, query_symbols):
        with pytest.raises(ValueError, match="Unknown module"):
            query(graph, "missing.thing")
    with pytest.raises(ValueError, match="add-op"):
        query_recipe("missing-thing")


def test_call_graph_base_lookup_resolves_current_source(graph):
    locations = query_symbols(graph, "flagmega.runtime.programs.call_graph_runtime")["modules"]
    assert [item["module"] for item in locations] == ["flagmega.runtime.programs.call_graph_runtime"]
    with pytest.raises(ValueError, match="Unknown module"):
        query_symbols(graph, "runtime.call_graph.base")


def test_where_quantized_and_runtime_placement():
    assert query_where("renderer", "nvidia/sm120", dtype="nvfp4")["filename"] == "nvfp4_<name>.py"
    assert query_where("microkernel", "nvidia/sm120", dtype="nvfp4")["filename"] == "nvfp4_<variant>.py.jinja"
    assert query_where("microkernel", dtype="nvfp4")["filename"] == "nvfp4_<variant>.py.jinja"
    assert query_where("cuda-asset")["directory"].endswith("/cuda/nvidia/<arch>")
    for role in ("hal", "runtime-kernel"):
        domains = query_where(role)["allowed_import_domains"]
        assert "artifacts.core" in domains
        assert {"artifacts", "codegen", "targets"}.isdisjoint(domains)
