# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""flagmega.hosting.hexagon_build: model recipes, CLI entry point, and tiny GGUFs up to C++ sources."""

from dataclasses import replace
import json
import re
from pathlib import Path

import pytest

gguf = pytest.importorskip("gguf")

from flagmega.hosting import hexagon_build  # noqa: E402
from flagmega.compiler.core.importer.tests.test_qwen4_partition import qwen4_gguf  # noqa: E402, F401

V81_EXAMPLE = (
    Path(__file__).resolve().parents[4]
    / "examples"
    / "04-qwen4-35b-a3b"
    / "qualcomm-x2-elite-extreme-q4_k_m"
)
MODELS = sorted((V81_EXAMPLE / "models").glob("*.json"))


@pytest.fixture(scope="module")
def build_model():
    return hexagon_build


def _model(**changes):
    data = {"name": "tiny", "library": "libtiny.so", "importer": "qwen4_exp", "layers": 2, "parts": ["0", "1"],
            "host_embedding": True, "host_output": True, "cpu_tensors": ["^token_embd"], "context": 512,
            "prefill_sizes": [32], "numerics": {"decode": "hexagon-decode", "prefill": "hexagon-prefill-fp16-softmax"},
            "max_chunk_mib": 1000}
    return {**data, **changes}


@pytest.mark.parametrize("path", MODELS, ids=lambda p: p.stem)
def test_shipped_model_files_parse(build_model, path):
    from flagmega.compiler.core.importer.numerics.dense_decode import PROFILES

    spec = build_model.ModelSpec.load(path)
    assert spec.max_chunk_mib < 1024
    assert set(spec.numerics.values()) <= set(PROFILES)
    assert spec.role(0) == "prefix"


@pytest.mark.parametrize("changes,message", [
    ({"parts": ["0"]}, "cover layers"), ({"parts": ["1", "0"]}, "cover layers"), ({"importer": "other"}, "importer"),
    ({"context": 500}, "multiple of 256"), ({"prefill_sizes": [32, 64]}, "largest first"), ({"typo": 1}, "unknown"),
    ({"numerics": {"decode": "hexagon-decode"}}, "numerics"),
])
def test_model_file_errors(build_model, changes, message):
    with pytest.raises(ValueError, match=message):
        build_model.ModelSpec.parse(_model(**changes))


def test_roles(build_model):
    assert [build_model.ModelSpec.parse(_model()).role(i) for i in (0, 1)] == ["prefix", "middle"]
    assert [build_model.ModelSpec.parse(_model(host_output=False)).role(i) for i in (0, 1)] == ["prefix", "suffix"]
    assert build_model.ModelSpec.parse(_model(host_output=False, parts=["0-1"])).role(0) is None


@pytest.fixture
def projection_parts(monkeypatch):
    """Supply two packed GGUF projections to the real Hexagon build and export pipeline."""
    from flagmega import ir
    from flagmega.compiler.core.importer.blocks.ffn import linear_projection
    from flagmega.ir.ops.core import construction_scope
    from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig

    def import_projection(spec, checkpoint, index, *, phase, tokens, context):
        key = ("blk.0.ssm_out.weight", "blk.1.attn_k.weight")[spec.parts[index][0]]
        info = checkpoint.tensor_info(key)
        width, hidden = info.shape
        builder = ir.IRBuilder(dialect="high_level", stage="imported")
        value = builder.var("hidden", ir.tensor_type("float32", (tokens, hidden)), id="hidden")
        state = builder.var("kv", PagedAttentionStateConfig(1, 1, 64, block_size=context, num_blocks=1).ref_type, id="kv")
        weight = builder.weight(key, info.storage_type, key=key, source=info.source)
        projected = linear_projection(builder, value, weight, info.quant_type, node_id="projection",
                                      output_type=ir.tensor_type("float32", (tokens, width)))
        with construction_scope(builder):
            unit = ir.F.builtin.splat_const(ir.tensor_type("float32", (1, width)), 0.25)
            bias = ir.F.tensors.broadcast_to(unit, shape=(tokens, width), metadata={"runtime_only": True})
            result = ir.F.math.add(projected, bias, name="result")
        parameters = [value, state]
        if phase == "prefill":
            parameters.append(builder.var("last_row", ir.tensor_type("int32", (1,)), id="last_row"))
        builder.function("main", parameters, (result,))
        return replace(builder.build(entry="main"), metadata={"tokens_per_call": tokens})

    import flagmega.compiler.core.codegen.cpp.package as cpp_package

    def fake_build_cpp_package(source_path, output_path, *, target, **_kwargs):
        output_path.write_bytes(f"hexagon-fixture:{target}:{source_path.name}".encode())
        return output_path

    monkeypatch.setattr(hexagon_build, "import_part", import_projection)
    monkeypatch.setattr(cpp_package, "build_cpp_package", fake_build_cpp_package)


@pytest.mark.full_model
@pytest.mark.parametrize("target", ["hexagon-v73", "hexagon-v81"])
def test_quantized_parts_render_and_split_their_weights(build_model, qwen4_gguf, tmp_path, target, projection_parts):  # noqa: F811
    from flagmega.hosting.hexagon_provider import GgufFile
    from flagmega.compiler.core.importer import InPlaceGGUFCheckpoint

    spec = build_model.ModelSpec.parse(_model())
    checkpoint = InPlaceGGUFCheckpoint(qwen4_gguf)
    build_model.render(spec, checkpoint, tmp_path, target=target, context=512, prefill=[32], force=False)
    artifact = json.loads((tmp_path / "decode-s0" / "artifact.json").read_text())
    assert artifact["target"] == target and artifact["codegen"]["library"] == "libflagmega_generated.so"
    before = (tmp_path / "decode-s0" / "generated_kernels.cpp").stat().st_mtime_ns
    build_model.render(spec, checkpoint, tmp_path, target=target, context=512, prefill=[32], force=False)
    assert (tmp_path / "decode-s0" / "generated_kernels.cpp").stat().st_mtime_ns == before  # reused

    sources, chunk_files = build_model.split_weights(spec, GgufFile(str(qwen4_gguf)), tmp_path, [32])
    assert len(sources) == 4 and len(chunk_files) == 2
    for source, part in zip(sources, (0, 0, 1, 1)):
        text = source.read_text()
        assert "ftt/arch/hexagon/" in text
        declared = int(re.search(r"static unsigned char \*ftt_rdata_chunk\[(\d+)\];", text).group(1))
        assert declared == len(chunk_files[part].read_text().splitlines()) - 1


@pytest.mark.full_model
def test_build_keeps_one_part_of_weights_on_disk(build_model, qwen4_gguf, tmp_path, monkeypatch, projection_parts):  # noqa: F811
    """The manifests do not depend on when the weight images are deleted, and a finished part is not built again."""
    import shutil

    import flagmega.compiler.core.codegen.cpp.build as cpp_build

    images = []
    render = build_model.render
    render_cache_root = tmp_path / "_render_cache"
    render_cache: dict[tuple, Path] = {}

    def _copy_part_from_cache(cached_dir: Path, out: Path, index: int, prefill: list[int]) -> None:
        decode_dst = out / f"decode-s{index}"
        if decode_dst.exists():
            shutil.rmtree(decode_dst)
        shutil.copytree(cached_dir / f"decode-s{index}", decode_dst)
        decode_weights = decode_dst / "assets" / "rdata.bin"
        for tokens in prefill:
            name = f"prefill{tokens}-s{index}"
            dst = out / name
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(cached_dir / name, dst)
            weights = dst / "assets" / "rdata.bin"
            if decode_weights.is_file() and weights.is_file():
                weights.unlink()
                weights.hardlink_to(decode_weights)

    def counted(spec, checkpoint, out, **kwargs):
        images.append(len({path.stat().st_ino for path in out.glob("*/assets/rdata.bin")}))
        parts = tuple(range(len(spec.parts)) if kwargs.get("parts") is None else kwargs["parts"])
        prefill = tuple(kwargs["prefill"])
        key = (
            spec.parts,
            parts,
            kwargs["target"],
            kwargs["context"],
            prefill,
            build_model.gguf_fingerprint(Path(checkpoint.path))["sha256"],
        )
        # When decode-s{i} already has a valid rdata.bin and only a prefill link was damaged,
        # let real render() exercise _relink_prefill_weights directly (fast, zero recompilation).
        relink_only = (
            len(parts) == 1
            and (out / f"decode-s{parts[0]}" / "assets" / "rdata.bin").is_file()
            and (out / f"decode-s{parts[0]}" / "assets" / "rdata.bin").stat().st_size > 0
        )
        if key in render_cache and not relink_only:
            for index in parts:
                _copy_part_from_cache(render_cache[key], out, index, list(prefill))
            return
        render(spec, checkpoint, out, **kwargs)
        if key not in render_cache and not relink_only:
            snap = render_cache_root / f"entry_{len(render_cache)}"
            snap.mkdir(parents=True, exist_ok=True)
            for index in parts:
                for prog in ("decode", *(f"prefill{n}" for n in prefill)):
                    shutil.copytree(out / f"{prog}-s{index}", snap / f"{prog}-s{index}")
            render_cache[key] = snap

    monkeypatch.setattr(build_model, "render", counted)
    monkeypatch.setattr(cpp_build, "build_hexagon_program_library",
                        lambda sources, library, target: library.write_bytes(b"library" * len(sources)))
    spec = build_model.ModelSpec.parse(_model(context=512, prefill_sizes=[32]))
    manifests = {}
    for keep in (True, False):
        out = tmp_path / f"keep{keep}"
        library = build_model.build(spec, qwen4_gguf, out, target="hexagon-v81", keep_weights=keep)
        manifests[keep] = [(out / f"decode-s{i}" / "assets" / "ggml" / name).read_bytes()
                           for i in range(2) for name in ("manifest.txt", "derived.bin", "init.bin")]
        assert f" {library.stat().st_size} {library.name}".encode() in manifests[keep][0]
    assert manifests[True] == manifests[False]
    assert images == [0, 1, 0, 0] and not list(out.glob("*/assets/rdata.bin"))
    build_model.build(spec, qwen4_gguf, out, target="hexagon-v81")
    assert len(images) == 4  # reused

    # Changing context, target, prefill_sizes, or GGUF contents invalidates cached parts.
    # Use a 1-part spec for stamp-invalidation transitions so each invalidation only compiles 1 part.
    single_out = tmp_path / "invalidation"
    spec_1p = build_model.ModelSpec.parse(_model(layers=1, parts=["0"], context=512, prefill_sizes=[32]))
    build_model.build(spec_1p, qwen4_gguf, single_out, target="hexagon-v81", context=512)
    assert len(images) == 5
    build_model.build(spec_1p, qwen4_gguf, single_out, target="hexagon-v81", context=768)
    assert len(images) == 6
    build_model.build(spec_1p, qwen4_gguf, single_out, target="hexagon-v73", context=768)
    assert len(images) == 7
    spec_more_prefill = build_model.ModelSpec.parse(_model(layers=1, parts=["0"], context=768, prefill_sizes=[64, 32]))
    build_model.build(spec_more_prefill, qwen4_gguf, single_out, target="hexagon-v73", context=768)
    assert len(images) == 8
    # Modifying GGUF bytes (even with a different file copy) invalidates cached parts.
    gguf_copy = tmp_path / "mutated.gguf"
    raw = bytearray(qwen4_gguf.read_bytes())
    raw[-1] ^= 0x01
    gguf_copy.write_bytes(raw)
    build_model.build(spec_more_prefill, gguf_copy, single_out, target="hexagon-v73", context=768)
    assert len(images) == 9

    # Re-running with keep_weights=True after default cleanup must restore rdata.bin and pass load_artifact.
    from flagmega.artifacts import load_artifact
    from flagmega.cli import main as cli_main
    from flagmega.hosting.compiler_host import default_compiler_host

    cpp_backend = default_compiler_host().codegen_backends.get("cpp")
    build_model.build(spec, qwen4_gguf, out, target="hexagon-v81", context=512, keep_weights=True)
    for part in range(2):
        for prog_name in ("decode", "prefill32"):
            prog_dir = out / f"{prog_name}-s{part}"
            assert (prog_dir / "assets" / "rdata.bin").is_file()
            load_artifact(prog_dir, backend=cpp_backend)

    # Truncating a retained rdata.bin to zero bytes must invalidate cache reuse and rebuild the part.
    trunc_target = out / "decode-s0" / "assets" / "rdata.bin"
    trunc_target.write_bytes(b"")
    assert trunc_target.stat().st_size == 0
    assert cli_main(["artifact", "verify", str(out / "decode-s0"), "--json"]) != 0
    before_trunc_renders = len(images)
    build_model.build(spec, qwen4_gguf, out, target="hexagon-v81", context=512, keep_weights=True)
    assert len(images) == before_trunc_renders + 1  # only part 0 rebuilt; part 1 reused
    for prog_name in ("decode", "prefill32"):
        prog_dir = out / f"{prog_name}-s0"
        assert (prog_dir / "assets" / "rdata.bin").stat().st_size > 0
        load_artifact(prog_dir, backend=cpp_backend)
        assert cli_main(["artifact", "verify", str(prog_dir), "--json"]) == 0

    # Independently damaging prefill32-s0 rdata.bin must fail verification and relink it on rebuild.
    decode_weights = out / "decode-s0" / "assets" / "rdata.bin"
    prefill_weights = out / "prefill32-s0" / "assets" / "rdata.bin"
    decode_ino = decode_weights.stat().st_ino
    prefill_weights.unlink()
    prefill_weights.write_bytes(b"damaged")
    assert not prefill_weights.samefile(decode_weights)
    assert cli_main(["artifact", "verify", str(out / "prefill32-s0"), "--json"]) != 0
    assert cli_main(["artifact", "verify", str(out / "decode-s0"), "--json"]) == 0
    before_prefill_renders = len(images)
    build_model.build(spec, qwen4_gguf, out, target="hexagon-v81", context=512, keep_weights=True)
    assert len(images) == before_prefill_renders + 1  # only part 0 re-checked; part 1 reused
    assert decode_weights.stat().st_ino == decode_ino
    assert prefill_weights.samefile(decode_weights)
    load_artifact(out / "prefill32-s0", backend=cpp_backend, verify_rdata_payload=True)
    assert cli_main(["artifact", "verify", str(out / "prefill32-s0"), "--json"]) == 0


@pytest.mark.full_model
def test_build_repairs_cached_provider_files(qwen4_gguf, tmp_path, monkeypatch, projection_parts):  # noqa: F811
    import flagmega.compiler.core.codegen.cpp.build as cpp_build

    monkeypatch.setattr(cpp_build, "build_hexagon_program_library",
                        lambda sources, library, target: library.write_bytes(b"fixture library"))
    spec = hexagon_build.ModelSpec.parse(_model(layers=1, parts=["0"], prefill_sizes=[32], host_output=False))
    build_options = {"target": "hexagon-v81", "keep_weights": True}
    hexagon_build.build(spec, qwen4_gguf, tmp_path, **build_options)

    provider = tmp_path / "decode-s0" / "assets" / "ggml"
    names = ("manifest.txt", "init.bin", "derived.bin")
    expected = {name: (provider / name).read_bytes() for name in names}
    assert expected["init.bin"]
    derived = expected["derived.bin"]
    damaged = {
        "manifest.txt": expected["manifest.txt"].replace(b"kv_layout llama", b"kv_layout paged"),
        "init.bin": b"",
        "derived.bin": bytes([derived[0] ^ 1]) + derived[1:],
    }
    for name, data in damaged.items():
        assert data != expected[name]
        (provider / name).write_bytes(data)
        hexagon_build.build(spec, qwen4_gguf, tmp_path, **build_options)
        assert {name: (provider / name).read_bytes() for name in names} == expected


@pytest.mark.full_model
def test_cli_artifact_build_hexagon_entry_point(qwen4_gguf, tmp_path, monkeypatch, capsys, projection_parts):  # noqa: F811
    """Public CLI `flagmega artifact build-hexagon` drives flagmega.hosting.hexagon_build.build."""
    import flagmega.compiler.core.codegen.cpp.build as cpp_build
    from flagmega.cli import main as cli_main

    monkeypatch.setattr(
        cpp_build,
        "build_hexagon_program_library",
        lambda sources, library, target: library.write_bytes(b"library" * len(sources)),
    )
    recipe = tmp_path / "tiny.json"
    recipe_data = _model(
        importer="ggml_decoder",
        host_embedding=False,
        host_output=False,
        cpu_tensors=[],
        context=512,
        prefill_sizes=[32],
    )
    recipe.write_text(json.dumps(recipe_data), encoding="utf-8")
    out_dir = tmp_path / "cli-out"
    command = [
        "artifact",
        "build-hexagon",
        "--model",
        str(recipe),
        "--target",
        "hexagon-v81",
        "--gguf",
        str(qwen4_gguf),
        "--out",
        str(out_dir),
        "--json",
    ]
    monkeypatch.delenv("FLAGMEGA_HEXAGON_REQUIRE_KERNELS", raising=False)
    assert cli_main(command) == 40
    error = json.loads(capsys.readouterr().out)["error"]
    assert "have no guaranteed Hexagon vector kernel" in error["message"]

    monkeypatch.setenv("FLAGMEGA_HEXAGON_REQUIRE_KERNELS", "0")
    assert cli_main(command) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["command"] == "artifact.build-hexagon"
    assert payload["model"] == "tiny"
    assert payload["target"] == "hexagon-v81"
    assert payload["context"] == 512
    assert payload["subparts"] == 2
    assert Path(payload["library"]).is_file()
    assert Path(payload["parts_file"]).is_file()
