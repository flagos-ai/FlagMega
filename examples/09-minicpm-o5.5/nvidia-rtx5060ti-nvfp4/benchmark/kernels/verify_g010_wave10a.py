#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build and verify the g010 MiniCPM-o shared-only MoE and DSpark wave."""

from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import struct
import subprocess
import sys

from flagmega.compiler.core.passes.core.plan_offload import _load_ranked_profile

EXAMPLE = Path(__file__).resolve().parents[2]
ROOT = EXAMPLE.parents[2]
ASSETS = Path("/mnt/home-nas/resource/ml/flagmega-minicpm-o55-local")
ARTIFACT = ASSETS / "artifacts/minicpm-o55-g010"
DRAFTER = ASSETS / "artifacts/dspark-drafter-nvfp4-g009"
DRAFT_VOCAB = ASSETS / "draft_vocab_64k_v2.pt"
DRAFT_ENV = {
    "FLAGMEGA_DSPARK_DRAFT_VOCAB_SIZE": "65536",
    "FLAGMEGA_DSPARK_DRAFT_VOCAB_PATH": str(DRAFT_VOCAB),
    "FLAGMEGA_DSPARK_TREE_VERIFY": "1",
    "FLAGMEGA_DSPARK_EARLY_EXIT_CONF": "0.008",
    "FLAGMEGA_DFLASH2_ADAPTIVE_WINDOW": "1",
    "FLAGMEGA_DFLASH2_MAX_VERIFY_WIDTH": "10",
    "FLAGMEGA_DFLASH2_DEFER_COMMIT": "1",
    "FLAGMEGA_EXPERT_BANK_MIN_HEADROOM_MIB": "896",
}
CHECKPOINT = ASSETS.parent / "models/MiniCPM-o-5.5-NVFP4"
PROFILE = ASSETS / "minicpm_o55-31x256-g010.prof"
BENCH_ENV = {
    "FLAGMEGA_EXPERT_PROFILE": str(PROFILE),
    "FLAGMEGA_VERIFY_PREFILL_MAX_TOKENS": "19",
    "FLAGMEGA_PREFILL_LOOKAHEAD_THRESHOLD": "4096",
    "FLAGMEGA_PREFILL_MAX_CHUNK_TOKENS": "8192",
    "FLAGMEGA_PREFILL_ADMIT_MAX_TOKENS": "512",
    "FLAGMEGA_PREFILL_FINAL_CLOCK_ADMIT": "0",
    "FLAGMEGA_WORKSPACE_SYNC_WARM_SLOTS": "-1",
}
SKIPPED = (7, 9, 10, 14, 15, 16, 17, 18, 20)
ACTIVE = tuple(layer for layer in range(40) if layer not in SKIPPED)
EXPERTS = 256
CLI = (sys.executable, "-m", "flagmega")
BUILD_ENV = {
    "FLAGMEGA_MINICPM_SHARED_ONLY_MOE_LAYERS": ",".join(map(str, SKIPPED)),
    "FLAGMEGA_DSPARK_TREE_VERIFY": "1",
    "FLAGMEGA_MINICPM_ATTN_Q6K": "0",
    "FLAGMEGA_MINICPM_LINEAR_ATTN_NVFP4": "1",
    "FLAGMEGA_MINICPM_KV_QUANT": "fp8_e4m3",
    "FLAGMEGA_MOE_PREFILL_DOWN_ATOMIC": "s32",
    "FLAGMEGA_FLASH_SPARSE_TOP_PAGES": "32",
    "FLAGMEGA_DECODE_SPARSE_TOP_PAGES": "32",
    "FLAGMEGA_NVFP4_SMALL_M_PER_TENSOR": "0",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run(job, name, *args, overrides=None):
    overrides = overrides or {}
    command = list(map(str, args))
    invocation = shlex.join([*(f"{key}={value}" for key, value in overrides.items()), *command])
    print(invocation, file=sys.stderr, flush=True)
    (job / f"{name}.command").write_text(invocation + "\n")
    with (job / f"{name}.stdout").open("w") as out, (job / f"{name}.stderr").open("w") as err:
        subprocess.run(command, cwd=ROOT, env={**os.environ, **overrides}, stdout=out, stderr=err, check=True)
    return invocation


def verify_profile():
    source = ASSETS / "minicpm_o55-40x256-g009.prof"
    header, record = struct.Struct("<5I"), struct.Struct("<HH")
    raw = source.read_bytes()
    source_slots = 40 * EXPERTS
    require(header.unpack_from(raw) == (1, 40, EXPERTS, source_slots, source_slots),
            "Expected a complete binary v1 40x256 expert profile.")
    remap = {layer: index for index, layer in enumerate(ACTIVE)}
    records_end = header.size + source_slots * record.size
    ranked = [(remap[layer], expert) for layer, expert in record.iter_unpack(raw[header.size:records_end])
              if layer in remap]
    slots = len(ACTIVE) * EXPERTS
    require(len(ranked) == slots and len(set(ranked)) == slots, "Expected one rank for each active expert.")
    inverse = [0] * slots
    rows = [[] for _ in ACTIVE]
    for rank, (layer, expert) in enumerate(ranked):
        require(expert < EXPERTS, f"Expert {expert} is out of range.")
        inverse[layer * EXPERTS + expert] = rank
        rows[layer].append(expert)
    expected = (header.pack(1, len(ACTIVE), EXPERTS, slots, slots)
                + b"".join(record.pack(*pair) for pair in ranked)
                + struct.pack(f"<{slots}I", *inverse))
    require(PROFILE.read_bytes() == expected, "Expected the frozen Wave 10B 31-layer expert profile.")
    require(_load_ranked_profile(PROFILE, len(ACTIVE), EXPERTS, slots, preserve_rank=True)
            == tuple(map(tuple, rows)), "FlagMega's profile loader did not recover the sliced rank order.")


def compile_artifact(job):
    verify_profile()
    archive = ARTIFACT.with_name(f"{ARTIFACT.name}.stale-{job.name}")
    if not archive.exists():
        run(job, "archive-source-verify", *CLI, "artifact", "verify", ARTIFACT, "--json")
        ARTIFACT.rename(archive)
    elif ARTIFACT.exists():
        from tempfile import mkdtemp

        retry = Path(mkdtemp(prefix=f"{ARTIFACT.name}-retry-{job.name}-", dir=ARTIFACT.parent))
        ARTIFACT.rename(retry / ARTIFACT.name)
    (job / "archived-artifact.txt").write_text(f"{archive}\n")
    env = {**BUILD_ENV, "FLAGMEGA_REUSE_EXPERT_BANK_FROM": str(archive)}
    return run(job, "compile", sys.executable, EXAMPLE / "compile.py",
               "--checkpoint", CHECKPOINT, "--output", ARTIFACT,
               "--rdata-cache-dir", os.environ["FLAGMEGA_OPT_RDATA_CACHE_DIR"],
               "--expert-profile", PROFILE, "--weight-budget-mib", 14500,
               "--reuse-expert-bank-from", archive, overrides=env)


SHORT = ("conv", "prose", "struct", "p1024")
LONG = ("p16k", "p64k")
CACHE = ASSETS / "triton-cache-g010-clean"
BENCHMARK = EXAMPLE / "dspark/benchmark_dspark.py"
TOKENIZER = ASSETS.parent / "models/MiniCPM-o-5_5-tokenizer/tokenizer.json"
OPS = "src/flagmega/compiler/ops"
MATMUL = f"{OPS}/matmul/codegen/triton"
FILES = [
    f"{OPS}/fused/fuse_nvfp4_producers.py",
    f"{OPS}/fused/fuse_projection_regions.py",
    f"{OPS}/fused/fuse_quantized_activations.py",
    f"{OPS}/tensor/codegen/platforms/nvidia/sm120.toml",
    f"{OPS}/tensor/codegen/catalog.toml",
    f"{OPS}/tensor/codegen/triton/quantize.py",
    f"{MATMUL}/quantized/select.py",
    f"{MATMUL}/quantized/block_quant_matmul.py",
    f"{MATMUL}/templates/quantized_matmul/platforms/nvidia/sm120/nvfp4_mma.py.jinja",
    f"{MATMUL}/kernels/platforms/nvidia/sm120/nvfp4.py",
    f"{OPS}/fused/tests/test_nvfp4_skinny_and_5d_fusions.py",
    str(Path(__file__).resolve().relative_to(ROOT)),
]

def verify_artifact(job):
    manifest_bytes = (ARTIFACT / "artifact.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    bank = manifest["expert_bank"]
    layout = read_json(ARTIFACT / bank["packing_manifest"])["layout"]
    cold_bytes = bank["roots"]["cold_mapped_base"]["nbytes"]
    require((layout["num_layers"], layout["num_experts"]) == (31, 256) and cold_bytes > 0,
            "Expected 31 routed layers with 256 experts per layer and a nonempty cold image.")
    require(layout.get("source_layers") == list(ACTIVE), "Expert-bank source layer map differs from the active layers.")
    run(job, "artifact-verify", *CLI, "artifact", "verify", ARTIFACT, "--json")
    require(read_json(job / "artifact-verify.stdout")["ok"], "Artifact verification failed.")
    for bucket in ("small_t", "prefill_short", "prefill"):
        run(job, f"verify-{bucket}", *CLI, "verify", ARTIFACT / f"buckets/{bucket}/ir/final.py",
            "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir", "--json")
    return {
        "target": manifest["target"], "stage": "bufferized_tir",
        "artifact_json_sha256": sha256(manifest_bytes).hexdigest(),
        "num_layers": layout["num_layers"], "experts_per_layer": layout["num_experts"],
        "total_experts": layout["num_layers"] * layout["num_experts"], "cold_bytes": cold_bytes,
        "resident_experts_packed": sum(map(len, layout["resident_ids"])),
    }


def verify_tree_programs(job):
    attention, rotary = [], []
    for program in sorted((ARTIFACT / "programs").glob("*.py")):
        source = program.read_text()
        if "TREE_VERIFY_ENABLED=True" in source and "gqa_decode_fp8" in source:
            attention.append(str(program.relative_to(ARTIFACT)))
        if "rotary_depth = _flagmega_rotary_tree_depth(" in source:
            rotary.append(str(program.relative_to(ARTIFACT)))
    evidence = {"attention": attention, "rotary": rotary}
    write_json(job / "tree-programs.json", evidence)
    require(attention and rotary, "The packaged programs must include tree attention and rotary call sites.")
    return {name: len(programs) for name, programs in evidence.items()}


def verify_fusion_programs(job):
    import re
    from collections import Counter

    def execution_functions(artifact):
        script = (artifact / "buckets/small_t/ir/final.script").read_text()
        return dict(re.findall(r'(?ms)^T.ExecutionFunc\("([^"]+)".*?\n(.*?)^}', script))

    archive = Path((job / "archived-artifact.txt").read_text().strip())
    old, new = execution_functions(archive), execution_functions(ARTIFACT)
    require(old.keys() == new.keys() and "main" in new, "Execution function set changed.")
    calls = Counter(re.findall(r"(?m)^  T.Call\('[^']+', @(\w+),", new["main"]))
    counts = {}
    for name, body in new.items():
        invokes = re.findall(r"(?m)^  T.Invoke\(.*", body)
        counts[name] = {"old": old[name].count("T.Invoke("), "new": len(invokes), "calls": calls[name]}
        if name in ("linear_attention", "full_attention"):
            require(sum("sm120_rms_norm_nvfp4" in line for line in invokes) == 1
                    and counts[name]["old"] == len(invokes) + 1, f"Expected one norm fusion in {name}.")
        if name == "shared_moe":
            require(len(invokes) == 4 and counts[name]["old"] == 10 and calls[name] == 9
                    and sum("sm120_rms_norm_nvfp4" in line for line in invokes) == 1,
                    "Expected four shared MoE kernels including the fused norm and gate.")
    require((calls["linear_attention"], calls["full_attention"]) == (30, 10), "Unexpected attention call counts.")
    removed = sum((row["old"] - row["new"]) * max(row["calls"], 1) for row in counts.values())
    markers = {"row_scale": "RowScale=", "gate": "GATE_W="}
    programs = {key: [] for key in markers}
    for program in (ARTIFACT / "programs").glob("*.py"):
        for line in program.read_text().splitlines():
            for key, marker in markers.items():
                if line.lstrip().startswith(marker):
                    programs[key].append(str(program.relative_to(ARTIFACT)))
    evidence = {"per_function": counts, "launches_removed_per_round": removed, "call_sites": programs}
    write_json(job / "fusion-programs.json", evidence)
    require(removed == 94, f"Expected 94 fewer per-round launches, observed {removed}.")
    require(all(programs.values()), "Expected active row-scale and gate bindings in generated programs.")
    return evidence


def verify_packed_expert_sources(job=None):
    from contextlib import ExitStack

    from flagmega.compiler.core.importer.core.checkpoint import DirectoryCheckpoint
    from flagmega.compiler.models.minicpm_o.config import MODEL_PREFIX

    checkpoint = DirectoryCheckpoint(CHECKPOINT)
    roots = read_json(ARTIFACT / "artifact.json")["expert_bank"]["roots"]
    descriptors = (ARTIFACT / roots["layer_desc"]["path"]).read_bytes()
    offsets = (ARTIFACT / roots["expert_offsets"]["path"]).read_bytes()
    descriptor = struct.Struct("<18q")
    offset = struct.Struct("<2q")
    verified = []
    with ExitStack() as stack:
        images = {name: stack.enter_context((ARTIFACT / roots[name]["path"]).open("rb"))
                  for name in ("resident_base", "cold_mapped_base")}
        source_files = {}
        for ordinal, layer in enumerate(ACTIVE):
            fields = descriptor.unpack_from(descriptors, ordinal * descriptor.size)
            resident, cold = offset.unpack_from(offsets, ordinal * EXPERTS * offset.size)
            tier, start = ("resident_base", fields[2] + resident) if resident >= 0 else (
                "cold_mapped_base", fields[4] + cold,
            )
            key = f"{MODEL_PREFIX}layers.{layer}.mlp.experts.0.gate_proj.weight_packed"
            span = checkpoint.tensor_byte_range(key)
            if span.path not in source_files:
                source_files[span.path] = stack.enter_context(span.path.open("rb"))
            source = source_files[span.path]
            source.seek(span.offset)
            images[tier].seek(roots[tier]["byte_offset"] + start + fields[6])
            packed = images[tier].read(span.nbytes)
            expected = source.read(span.nbytes)
            packed_hash = sha256(packed).hexdigest()
            source_hash = sha256(expected).hexdigest()
            require(len(packed) == len(expected) == span.nbytes and packed_hash == source_hash,
                    f"Packed expert-bank layer {ordinal} does not match checkpoint layer {layer}.")
            verified.append({"ordinal": ordinal, "checkpoint_layer": layer, "tensor": key,
                             "bytes": span.nbytes, "packed_sha256": packed_hash, "checkpoint_sha256": source_hash})
    if job is not None:
        write_json(job / "expert-source-sha256.json", verified)
    return len(verified)


def benchmark(job, name, workloads, *, dspark=False, long=False, runs=1, gen_len=128, cache=None,
              counters=False, defer_commit=True, tree=True):
    script = [sys.executable, BENCHMARK]
    if counters:
        script = [sys.executable, Path(__file__).resolve(), "--counter-driver", job / f"{name}-counters.json"]
    output = job / f"{name}.json"
    args = [ARTIFACT, "--device", "cuda:0", "--trust-verified", "--gen-len", gen_len,
            "--runs", runs, "--output", output]
    if runs == 1:
        args.append("--single-run")
    if long:
        args.extend(("--suite", "longctx"))
    for workload in workloads:
        args.extend(("--workload", workload))
    if dspark:
        args.extend(("--dspark-checkpoint", DRAFTER))
        if gen_len == 128 and not counters:
            suite = "long" if long else "short"
            args.extend(("--reference-tokens", job / f"plain-{suite}-reference.json"))
    else:
        args.append("--no-dspark")
        suite = "long" if long else "short"
        args.extend(("--save-reference-tokens", job / f"plain-{suite}-reference.json"))
    if not counters:
        args.append("--strict-first-to-last")
    overrides = BENCH_ENV.copy()
    if dspark:
        overrides.update(DRAFT_ENV)
        overrides["FLAGMEGA_DSPARK_TREE_VERIFY"] = str(int(tree))
        overrides["FLAGMEGA_DFLASH2_DEFER_COMMIT"] = str(int(defer_commit))
    if cache:
        overrides["TRITON_CACHE_DIR"] = str(cache)
    try:
        invocation = run(job, name, *script, *args, overrides=overrides)
    except subprocess.CalledProcessError as error:
        # The driver writes its complete output before exiting on a numerical mismatch.
        if error.returncode != 1 or not output.is_file() or read_json(output)["numerics"] != "fail":
            raise
        invocation = (job / f"{name}.command").read_text().strip()
    document = read_json(output)
    document["invocation"] = invocation
    document["environment_overrides"] = overrides
    if dspark:
        tree_rounds = any(
            row["tree_rounds"] for entry in document["workloads"].values() for row in entry["runs"]
        )
        require(document["adaptive_window"] and tree_rounds == tree,
                f"Adaptive DSpark tree mode differs from requested tree={tree}.")
    return document


def clean_cache():
    from tempfile import mkdtemp

    if CACHE.exists() and any(CACHE.iterdir()):
        cache = Path(mkdtemp(prefix=f"{CACHE.name}-", dir=CACHE.parent))
    else:
        CACHE.mkdir(exist_ok=True)
        cache = CACHE
    return cache


def target_cubin_cache(job, cache):
    import re
    from tempfile import mkdtemp

    # Both artifacts reuse entry names such as flagmega_main_program_3.
    # Keep the clean-cache specializations with their original TTIR provenance.
    target_cache = Path(mkdtemp(prefix="cubin-g010-", dir=job))
    location = re.compile(r'^#loc = loc\("([^"]+)"')
    receipt = {"source_cache": str(cache), "target_cache": str(target_cache), "target_entries": [],
               "drafter_entries": []}
    for cubin in sorted(cache.glob("*/*.cubin")):
        with cubin.with_suffix(".ttir").open() as stream:
            source = next((match[1] for line in stream if (match := location.match(line))), None)
        require(source is not None, f"Missing Triton source provenance for {cubin}.")
        entry = {"cubin": str(cubin.relative_to(cache)), "source": source}
        if Path(source).is_relative_to(DRAFTER):
            receipt["drafter_entries"].append(entry)
            continue
        receipt["target_entries"].append(entry)
        for suffix in (".cubin", ".json", ".ptx", ".sass"):
            file = cubin.with_suffix(suffix)
            if file.is_file():
                link = target_cache / file.relative_to(cache)
                link.parent.mkdir(exist_ok=True)
                link.symlink_to(file)
    write_json(job / "cubin-cache-provenance.json", receipt)
    return target_cache


def audit_spills(job, result, clean_cache_dir):
    cache = target_cubin_cache(job, clean_cache_dir)
    run(job, "cubin-audit", *CLI, "analyze", "cubin", "--artifact", ARTIFACT, "--cache-dir", cache,
        "--skip-rdata-verify", "--json")
    audit = read_json(job / "cubin-audit.stdout")["analysis"]
    programs = audit["subject"]["programs"]
    spills = [f for f in audit["findings"] if f["rule"] == "cubin/register-spill"]
    require(programs > 0, f"No cubins found in {cache}.")
    result["cubin_audit"] = {"programs": programs, "spill_warnings": len(spills),
                             "cache": str(cache), "clean_cache": str(clean_cache_dir)}
    require(not spills, "Register-spill warnings found.")


def counter_driver(output):
    from importlib.util import module_from_spec, spec_from_file_location

    spec = spec_from_file_location("g010_benchmark", BENCHMARK)
    driver = module_from_spec(spec)
    spec.loader.exec_module(driver)
    original = driver.expert_cache_counters
    snapshots = []

    def snapshot(runtime):
        decode = runtime.bucket_runtime(runtime._small_t_bucket_id)
        value = original(runtime)
        snapshots.append({"counters": value, "resident_experts": decode._resident_expert_count,
                          "tail_borrow": decode._tail_borrow is not None})
        return value

    driver.expert_cache_counters = snapshot
    sys.argv = [str(BENCHMARK), *sys.argv[3:]]
    try:
        driver.main()
    finally:
        write_json(output, snapshots)


def counter_results(job, name, document):
    snapshots = read_json(job / f"{name}-counters.json")
    workloads = tuple(document["workloads"])
    require(len(snapshots) == 4 * len(workloads), "Expected warmup and measured decode counter pairs.")
    measured = {}
    for index, workload in enumerate(workloads):
        before, after = snapshots[index * 4 + 2:index * 4 + 4]
        require(before["counters"] is not None and after["counters"] is not None,
                f"No GPU expert-cache counters for {workload}.")
        hits, misses = (b - a for a, b in zip(before["counters"], after["counters"], strict=True))
        require(hits >= 0 and misses >= 0, f"GPU expert-cache counters moved backwards for {workload}.")
        measured[workload] = {"cold_misses": misses, "gpu_cache_hits": hits,
                              "resident_experts": before["resident_experts"], "tail_borrow": before["tail_borrow"]}
    return measured


def static_gates(job):
    gates = {}
    for name, command in (
        ("flagmega-lint", (*CLI, "lint", "--json")),
        ("ruff", ("ruff", "check", "src/flagmega")),
        ("op-stubs", (sys.executable, "scripts/generate_op_stubs.py", "--check")),
        ("docs-links", (sys.executable, "scripts/check_docs_links.py")),
    ):
        try:
            run(job, name, *command)
        except subprocess.CalledProcessError as error:
            gates[name] = {"exit": error.returncode, "ok": False}
        else:
            gates[name] = {"exit": 0, "ok": True}
        if name == "flagmega-lint":
            lint_path = job / f"{name}.stdout"
            if lint_path.stat().st_size:
                lint = read_json(lint_path)
                findings = lint.get("findings", ())
                gates[name].update(ok=gates[name]["ok"] and lint["ok"] and not findings, findings=len(findings))
    return gates


def check_merge_intervals(text):
    import __future__
    import ast
    import re
    from copy import deepcopy

    start = re.search(r"(?m)^def merge_intervals\(", text)
    require(start is not None, "No merge_intervals function in the 256-token completion.")
    lines = text[start.start():].splitlines()
    end = next((index for index, line in enumerate(lines[1:], 1)
                if line.strip() and not line[0].isspace()), len(lines))
    module = ast.parse("\n".join(lines[:end]))
    function, = module.body
    require(isinstance(function, ast.FunctionDef) and not function.decorator_list,
            "Expected a single undecorated merge_intervals function.")
    require(all(not isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef))
                and (not isinstance(node, ast.Name) or not node.id.startswith("__"))
                and (not isinstance(node, ast.Attribute) or node.attr in {"append", "copy", "sort"})
                for node in ast.walk(module)), "Generated function uses unsupported syntax.")
    safe = {"sorted": sorted, "min": min, "max": max, "len": len, "range": range,
            "enumerate": enumerate, "list": list, "tuple": tuple, "int": int, "bool": bool}
    scope = {"__builtins__": safe}
    exec(compile(module, "<merge_intervals>", "exec", flags=__future__.annotations.compiler_flag), scope)
    merge = scope["merge_intervals"]
    cases = {
        "empty": ([], []),
        "overlapping": ([(1, 3), (2, 6)], [(1, 6)]),
        "touching": ([(1, 2), (2, 3)], [(1, 3)]),
        "unsorted": ([(8, 10), (2, 4), (1, 3)], [(1, 4), (8, 10)]),
        "nested": ([(1, 10), (3, 4), (7, 9)], [(1, 10)]),
        "disjoint": ([(1, 2), (4, 5)], [(1, 2), (4, 5)]),
    }
    results = {}
    for name, (intervals, expected) in cases.items():
        original = deepcopy(intervals)
        actual = merge(intervals)
        results[name] = actual == expected and intervals == original
    return results


def decode_previews(job, dspark, quality):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    previews = {
        workload: tokenizer.decode(dspark["workloads"][workload]["runs"][0]["token_ids"])
        for workload in ("conv", "prose", "p64k") if workload in dspark["workloads"]
    }
    struct_text = tokenizer.decode(quality["workloads"]["struct"]["runs"][0]["token_ids"])
    write_json(job / "previews.json", {**previews, "struct": struct_text})
    check = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--check-merge-intervals"],
        input=struct_text, text=True, capture_output=True, check=True, timeout=5,
    )
    return {"previews": previews, "merge_intervals": json.loads(check.stdout)}


def parity(dspark, plain):
    results = {}
    for name, entry in dspark["workloads"].items():
        reference = plain["workloads"][name]["runs"][0]["token_ids"]
        candidates = [entry["warmup"], *entry["runs"]]
        matches = [sum(a == b for a, b in zip(reference, row["token_ids"], strict=True)) for row in candidates]
        results[name] = {"matching_tokens": matches, "total_tokens": len(reference),
                         "deterministic": entry["greedy_deterministic"],
                         "plain_deterministic": plain["workloads"][name]["greedy_deterministic"]}
    return results


def exact_parity(results, workloads):
    return set(results) == set(workloads) and all(
        row["deterministic"] and row["plain_deterministic"] and row["total_tokens"] == 128
        and all(count == 128 for count in row["matching_tokens"])
        for row in results.values()
    )


def metadata(document):
    from importlib.metadata import distribution

    import triton

    triton_path = Path(triton.__file__).resolve()
    checkout_status = subprocess.check_output(
        ["git", "-C", str(triton_path.parent), "status", "--porcelain"], text=True,
    )
    return {
        **document["environment"], "triton": triton.__version__,
        "flagtree_distribution": json.loads(distribution("flagtree").read_text("direct_url.json") or "{}"),
        "flagtree_worktree_dirty": bool(checkout_status),
        "gpu_clock_configuration": subprocess.check_output([
            "nvidia-smi", "-i", document["environment"]["gpu_uuid"],
            "--query-gpu=clocks.applications.graphics,clocks.applications.memory,power.limit",
            "--format=csv,noheader",
        ], text=True, timeout=5).strip(),
        "flagmega": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip(),
        "working_tree": "Waves 10A–10D applied in slot-0",
        "artifact_json_sha256": document["artifact_json_sha256"],
        "prompts_sha256": document["prompts_sha256"],
        "prompt_lengths": {name: row["prompt_len"] for name, row in document["workloads"].items()},
        "checkpoint": str(CHECKPOINT), "artifact": str(ARTIFACT), "drafter": str(DRAFTER),
        "draft_vocab": str(DRAFT_VOCAB), "profile": str(PROFILE),
        "draft_vocab_sha256": sha256(DRAFT_VOCAB.read_bytes()).hexdigest(),
        "profile_sha256": sha256(PROFILE.read_bytes()).hexdigest(),
        "benchmark_environment": document["environment_overrides"],
        "compile_environment": {**BUILD_ENV, "FLAGMEGA_REUSE_EXPERT_BANK_FROM": str(
            ARTIFACT.with_name(f"{ARTIFACT.name}.stale-{Path(os.environ['FLAGMEGA_JOB_DIR']).name}"),
        )},
        "runtime_environment": {key: os.environ[key] for key in (
            "CUDA_VISIBLE_DEVICES", "PYTHONPATH", "PY", "TMPDIR", "TRITON_CACHE_DIR", "FLAGMEGA_OPT_RDATA_CACHE_DIR",
        )},
    }


def rates(document):
    fields = ("decode_tokens_per_s", "rounds", "avg_T", "ms_per_round", "peak_vram_mib", "tree_rounds")
    return {name: [{key: row[key] for key in fields} for row in entry["runs"]]
            for name, entry in document["workloads"].items()}


def baselines(job):
    import re

    root = job.parents[1]
    wave9 = root / "jobs/j1798711535-522e"
    baseline = {}
    for suite in ("short", "long"):
        path = wave9 / f"g009_dspark_{suite}_tree_64k.json"
        if path.exists():
            baseline.update({name: row["decode_tokens_per_s"]
                             for name, row in read_json(path)["workloads"].items()})
    blueprint = root / "loops/g010/expert-blueprint.md"
    basalt = {}
    if blueprint.exists():
        basalt = {name: float(rate) for name, rate in re.findall(
            r"(?m)^\| \d+ \| `(\w+)` \| `([\d.]+)` \|", blueprint.read_text(),
        )}
    return baseline, basalt


def write_report(job, result):
    from statistics import mean, median

    g009, basalt = baselines(job)
    prior = job.parent / "j1798723414-545e"
    wave10c = {}
    for suite in ("short", "long"):
        source = prior / f"dspark-{suite}.json"
        if source.is_file():
            wave10c.update({name: entry["decode_tokens_per_s"]
                            for name, entry in read_json(source)["workloads"].items()})
    modes = result.get("modes", {})
    tree = modes.get("tree=1", {}).get("workloads", {})
    linear = modes.get("linear_w10", {}).get("workloads", {})
    env = result.get("environment", {})
    lines = [
        "# g010 Wave 10D",
        "",
        f"NVIDIA GeForce RTX 5060 Ti 16 GB, GPU 0, nvidia-sm120, driver {env.get('driver', '—')}, "
        f"PyTorch {env.get('torch', '—')}, FlagTree {env.get('flagtree', '—')}, "
        f"FlagMega {env.get('flagmega', '—')} plus Waves 10A–10D.",
        "Batch 1, greedy, 128 generated tokens, 127 timed first-to-last decode intervals. "
        "The g010 and g009 runs use the NVFP4 g009 drafter and the 64K draft vocabulary.",
        "",
        "| Workload | 10D tree=1 (both runs) | 10D linear_w10 (both runs) | 10C tree=1 median | "
        "g009 median | Basalt |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in (*SHORT, *LONG):
        current = [", ".join(f"{r['decode_tokens_per_s']:.2f}" for r in mode.get(name, [])) or "—"
                   for mode in (tree, linear)]
        historical = [f"{mode[name]:.2f}" if name in mode else "—" for mode in (wave10c, g009, basalt)]
        lines.append(f"| {name} | {' | '.join((*current, *historical))} |")
    if modes:
        medians = [f"{mean(b[name] for name in SHORT):.2f}" if set(SHORT) <= b.keys() else "—"
                   for b in (wave10c, g009, basalt)]
        lines.append("| Short mean | " + " | ".join(
            (*(f"{median(modes[k]['runs']):.2f}" if k in modes else "—" for k in ("tree=1", "linear_w10")),
             *medians),
        ) + " |")
    lines += [
        "",
        "Rates are in tokens/s. Basalt 8a71034 is the historical 35B-A3B NVFP4 reference.",
        "[Wave 10C](../j1798723414-545e/report.md) · [g009 short](../j1798711535-522e/g009_dspark_short_tree_64k.json) · "
        "[g009 long](../j1798711535-522e/g009_dspark_long_tree_64k.json) · "
        "[Basalt](../../loops/g010/expert-blueprint.md#L191)",
        "",
    ]
    if fusion := result.get("fusion_programs"):
        shared = fusion["per_function"]["shared_moe"]
        lines.append(f"- Shared MoE kernels per layer {shared['old']} → {shared['new']}. "
                     f"Weighted target launch reduction **{fusion['launches_removed_per_round']} per round** "
                     "from the small_t execution IR. [Launch audit](fusion-programs.json)")
    if audit := result.get("cubin_audit"):
        lines.append(f"- Clean-cache target cubin audit reported **{audit['spill_warnings']} register-spill warnings** "
                     f"across {audit['programs']} programs. [Cubin audit](cubin-audit.stdout)")
    if result.get("kernel_numerics", {}).get("ok"):
        lines.append("- Standalone GPU parity passed for NVFP4 codes, scales, BF16 gates and residual epilogues. "
                     "[Kernel cases](kernel-parity.stdout)")
    for name, data in result.get("parity", {}).items():
        passed = sum(exact_parity({workload: row}, (workload,)) for workload, row in data.items())
        lines.append(f"- {name} exact 128/128 vs Plain and deterministic on {passed}/{len(data)} workloads.")
    if quality := result.get("quality", {}).get("merge_intervals"):
        lines.append(f"- Generated merge_intervals passed **{sum(quality.values())}/6** tests. "
                     "[Output previews](previews.json)")
    gates = result["static_gates"]
    lines.append(f"- Static gates passed **{sum(gate['ok'] for gate in gates.values())}/4**. "
                 f"FlagMega lint findings {gates['flagmega-lint'].get('findings', '—')}.")
    if mode := result.get("selected_mode"):
        lines.append(f"- Selected {mode} for runs.json. Short mean ≥320.0 tokens/s "
                     f"{result['short_mean_target_met']}.")
    lines += [f"- {error}" for error in result["errors"]]
    links = {"Compile": "compile.command", "Artifact verification": "artifact-verify.stdout",
             "Measured runs": "runs.json", "Static gates before build": "static-gates-before.json",
             "Final static gates": "static-gates-after.json"}
    lines += ["", " · ".join(f"[{label}]({file})" for label, file in links.items() if (job / file).is_file())]
    (job / "report.md").write_text("\n".join(lines) + "\n")


def verify_performance(job, result):
    from statistics import mean

    plain_short = benchmark(job, "plain-short", SHORT)
    plain_long = benchmark(job, "plain-long", LONG, long=True)
    cache = clean_cache()
    gate_short = benchmark(job, "gate-short", SHORT, dspark=True, cache=cache)
    gate_long = benchmark(job, "gate-long", LONG, dspark=True, long=True, cache=cache)
    gate_linear = benchmark(job, "gate-linear-short", SHORT, dspark=True, tree=False)
    gates = {
        "tree=1 short": parity(gate_short, plain_short),
        "tree=1 long": parity(gate_long, plain_long),
        "linear_w10 short": parity(gate_linear, plain_short),
    }
    result["numerical_gate"] = gates
    write_json(job / "gate-parity.json", gates)
    result["environment"] = metadata(gate_short)
    audit_spills(job, result, cache)
    for name, workloads in (("tree=1 short", SHORT), ("tree=1 long", LONG), ("linear_w10 short", SHORT)):
        require(exact_parity(gates[name], workloads), f"{name} failed the numerical gate.")

    tree_short = benchmark(job, "dspark-short", SHORT, dspark=True, runs=2)
    linear_short = benchmark(job, "dspark-linear-short", SHORT, dspark=True, runs=2, tree=False)
    tree_long = benchmark(job, "dspark-long", LONG, dspark=True, long=True, runs=2)
    result["parity"] = {
        "tree=1 short": parity(tree_short, plain_short),
        "tree=1 long": parity(tree_long, plain_long),
        "linear_w10 short": parity(linear_short, plain_short),
    }
    write_json(job / "measured-parity.json", result["parity"])
    verified = {}
    for mode, document in (("tree=1", tree_short), ("linear_w10", linear_short)):
        workloads = rates(document)
        means = [mean(row["decode_tokens_per_s"] for row in group)
                 for group in zip(*(workloads[name] for name in SHORT), strict=True)]
        require(len(means) == 2, f"Expected two measured m4 means for {mode}.")
        require(exact_parity(result["parity"][f"{mode} short"], SHORT), f"{mode} short failed measured parity.")
        verified[mode] = {
            "runs": means, "command": document["invocation"], "environment": metadata(document),
            "measurement_boundary": document["measurement_boundary"], "workloads": workloads,
        }
    selected = max(verified, key=lambda mode: mean(verified[mode]["runs"]))
    result["modes"] = {**verified, "tree=1": {**verified["tree=1"],
                                             "workloads": {**verified["tree=1"]["workloads"], **rates(tree_long)}}}
    result.update(
        selected_mode=selected, runs=verified[selected]["runs"], runs_file="runs.json",
        short_mean_target_met=mean(verified[selected]["runs"]) >= 320.0,
    )
    write_json(job / "runs.json", {
        **verified[selected], "mode": selected, "metric": "tokens_per_s", "unit": "tokens/s",
        "target": "nvidia-sm120", "sampling": "greedy", "gen_len": 128, "modes": verified,
    })
    require(exact_parity(result["parity"]["tree=1 long"], LONG), "Tree long context failed measured parity.")
    for name, entry in tree_long["workloads"].items():
        require(all(not any(row["verify_window_counts"][8:]) for row in entry["runs"]),
                f"{name} selected a long-context verify width above eight.")
    result["long_context_targets_met"] = {
        name: tree_long["workloads"][name]["decode_tokens_per_s"] > 220.0 for name in LONG
    }
    quality = benchmark(job, "struct-256", ("struct",), dspark=True, gen_len=256)
    result["quality"] = decode_previews(
        job, {"workloads": {**tree_short["workloads"], **tree_long["workloads"]}}, quality,
    )
    checks = result["quality"]["merge_intervals"]
    require(len(checks) == 6 and all(checks.values()), "Generated merge_intervals failed its six output tests.")
    result["numerics"] = "pass"


def finish(job, result):
    if result["errors"]:
        result["status"] = "failed"
        result["summary"] = "One or more Wave 10D checks failed. See errors and the command logs."
    else:
        result["status"] = "succeeded"
        result["summary"] = "Wave 10D artifact, fusion, parity, quality, spill and static verification passed."
    with (job / "slot-0-final-status.txt").open("w") as output:
        subprocess.run(["git", "status", "--short", "--untracked-files=all"], cwd=ROOT, stdout=output, check=True)
    result["worktree_status_file"] = "slot-0-final-status.txt"
    write_report(job, result)
    write_json(job / "result.json", result)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["status"] == "succeeded" else 1


def verify_fused_kernels():
    import torch
    import triton
    import triton.language as tl

    from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120.nvfp4 import (
        nvfp4_dot_scaled_matmul,
        nvfp4_quantize_activation,
        nvfp4_rms_norm_quantize,
    )
    from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120.router_warp_fma import (
        router_warp_fma,
    )

    @triton.jit
    def unfused_norm(X, Gamma, Out, STRIDE: tl.constexpr, K: tl.constexpr,
                     EPS: tl.constexpr, BIAS: tl.constexpr, FP32_MUL: tl.constexpr):
        row = tl.program_id(0)
        col = tl.arange(0, K)
        x = tl.load(X + row * STRIDE + col).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, 0) / K + EPS)
        gamma = tl.load(Gamma + col) + BIAS
        if FP32_MUL:
            norm = (x * inv * gamma).to(tl.bfloat16)
        else:
            norm = ((x * inv).to(tl.bfloat16) * gamma.to(tl.bfloat16)).to(tl.bfloat16)
        tl.store(Out + row * K + col, norm)

    def quantize(x):
        tokens, k = x.shape
        codes = torch.empty((tokens, k // 2), device=x.device, dtype=torch.uint8)
        scales = torch.empty((tokens, k // 16), device=x.device, dtype=torch.uint8)
        groups = tokens * (k // 16)
        nvfp4_quantize_activation[(triton.cdiv(groups, 64),)](
            x, None, codes, scales, None, groups, 1, 64, 4, False, groups % 64 == 0, num_warps=4,
        )
        return codes, scales

    torch.manual_seed(9010)
    device, bf16 = "cuda:0", torch.bfloat16
    norm_checks, epilogue_checks = [], []
    for k in (512, 1024, 2048, 4096):
        tokens = 33
        x = torch.randn((tokens + 1, k + 16), device=device, dtype=bf16)
        x[0].zero_()
        gamma = torch.randn((k,), device=device)
        gate_weight = torch.randn((k,), device=device, dtype=bf16) * (k ** -0.5)
        norm = torch.empty((tokens, k), device=device, dtype=bf16)
        logits = torch.empty((tokens, 1), device=device, dtype=bf16)
        for wide in (False, True):
            bias = float(wide)
            unfused_norm[(tokens,)](x, gamma, norm, x.stride(0), k, 1e-6, bias, wide, num_warps=4,
                                    enable_fp_fusion=False)
            ref_codes, ref_scales = quantize(norm)
            router_warp_fma[(triton.cdiv(tokens, 8),)](
                norm, gate_weight, logits, tokens, k, 1, 1, k, 4, 256, 2, 8, tl.bfloat16, num_warps=4,
            )
            ref_gate = logits.float().sigmoid().to(bf16)
            for gated in (False, True):
                codes, scales = torch.empty_like(ref_codes), torch.empty_like(ref_scales)
                gate = torch.full((tokens + 1, 3), float("nan"), device=device, dtype=bf16)
                options = {"GATE_W": gate_weight, "GATE_OUT": gate, "GATE_STRIDE": gate.stride(0)} if gated else {}
                kernel = nvfp4_rms_norm_quantize[(tokens + 1,)](
                    x, gamma, codes, scales, tokens, x.stride(0), k, 1e-6, bias, wide,
                    num_warps=4, **options,
                )
                code_diff = (codes.int() - ref_codes.int()).abs().max().item()
                scale_diff = (scales.int() - ref_scales.int()).abs().max().item()
                gate_diff = (gate[:tokens, :1].float() - ref_gate.float()).abs().max().item() if gated else 0.0
                check = dict(k=k, fp32_scale_mul=wide, has_gate=gated, codes_max_abs_diff=code_diff,
                             scales_max_abs_diff=scale_diff, gate_max_abs_diff=gate_diff, spills=kernel.n_spills)
                norm_checks.append(check)
                require(code_diff == scale_diff == kernel.n_spills == 0 and gate_diff <= 1e-3, str(check))
                require(gate[tokens:].isnan().all().item(), "Inactive token gate was written.")

    for tokens, bm, bn, wm, wn in ((7, 16, 32, 1, 4), (19, 32, 64, 2, 2)):
        n, k, bk = 96, 512, 128
        a, a_scales = quantize(torch.randn((tokens, k), device=device, dtype=bf16))
        b, b_scales = quantize(torch.randn((n, k), device=device, dtype=bf16))
        out = torch.empty((tokens, n + 16), device=device, dtype=bf16)
        down = torch.empty_like(out)
        hidden = torch.randn_like(out)
        gate = torch.rand((tokens, 3), device=device, dtype=bf16)
        matmul = nvfp4_dot_scaled_matmul[(triton.cdiv(tokens, bm) * triton.cdiv(n, bn),)]
        args = (tokens, 0.125, n, k, bm, bn, bk, wm, wn, 2, 1, False, False, n % bn == 0,
                out.stride(0), tl.bfloat16)
        matmul(a, a_scales, b, b_scales, down, *args, num_warps=4)
        kernel = matmul(
            a, a_scales, b, b_scales, out, *args, num_warps=4,
            RowScale=gate, row_scale_stride=gate.stride(0), Residual=hidden,
            residual_stride=hidden.stride(0), HAS_RESIDUAL=True,
        )
        ref = (down[:, :n] * gate[:, :1]) + hidden[:, :n]
        diff = (out[:, :n].float() - ref.float()).abs().max().item()
        check = dict(tokens=tokens, max_abs_diff=diff, spills=kernel.n_spills)
        if diff:
            i, j = (out[:, :n] != ref).nonzero(as_tuple=True)
            diagnostic = list(zip(i.tolist()[:8], j.tolist()[:8], down[i, j].tolist()[:8],
                                  gate[i, 0].tolist()[:8], hidden[i, j].tolist()[:8],
                                  out[i, j].tolist()[:8], ref[i, j].tolist()[:8]))
            print(diagnostic, file=sys.stderr)
        epilogue_checks.append(check)
        require(diff == kernel.n_spills == 0 and torch.equal(out[:, :n].view(torch.int16), ref.view(torch.int16)),
                str(check))
    return {"producer_cases": norm_checks, "epilogue_cases": epilogue_checks, "ok": True}


def main():
    import argparse
    import traceback

    if sys.argv[1:] == ["--verify-fused-kernels"]:
        print(json.dumps(verify_fused_kernels(), indent=2))
        return 0
    if sys.argv[1:2] == ["--counter-driver"]:
        counter_driver(Path(sys.argv[2]))
        return 0
    if sys.argv[1:] == ["--check-merge-intervals"]:
        print(json.dumps(check_merge_intervals(sys.stdin.read())))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-build", action="store_true", help="Verify the already compiled g010 artifact.")
    args = parser.parse_args()

    job = Path(os.environ["FLAGMEGA_JOB_DIR"]).resolve()
    job.mkdir(parents=True, exist_ok=True)
    result = {"status": "failed", "requested_artifact": str(ARTIFACT), "numerics": "fail",
              "files": FILES, "errors": []}
    try:
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == "0", "Expected the GPU 0 lease.")
        run(job, "kernel-parity", sys.executable, Path(__file__).resolve(), "--verify-fused-kernels")
        result["kernel_numerics"] = read_json(job / "kernel-parity.stdout")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        result["errors"].append(f"Standalone GPU parity failed. {error}")
    result["static_gates"] = static_gates(job)
    write_json(job / "static-gates-before.json", result["static_gates"])
    if not all(gate["ok"] for gate in result["static_gates"].values()):
        result["errors"].append("One or more pre-build static gates failed.")
    if result["errors"]:
        return finish(job, result)
    try:
        if args.reuse_build:
            if (job / "compile.command").exists():
                result["compile_command"] = (job / "compile.command").read_text().strip()
        else:
            result["compile_command"] = compile_artifact(job)
        result["expert_bank"] = verify_artifact(job)
        result["artifact"] = str(ARTIFACT)
        result["tree_programs"] = verify_tree_programs(job)
        result["fusion_programs"] = verify_fusion_programs(job)
        result["expert_source_layers_verified"] = verify_packed_expert_sources(job)
        require(result["expert_source_layers_verified"] == 31, "Expected 31 verified checkpoint layers.")
        for bucket in ("commit", "commit_step", "draft"):
            run(job, f"drafter-{bucket}-verify", *CLI, "artifact", "verify", DRAFTER / bucket, "--json")
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as error:
        traceback.print_exc()
        result["errors"].append(f"Build or artifact verification failed. {error}")
    else:
        try:
            verify_performance(job, result)
        except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as error:
            traceback.print_exc()
            result["errors"].append(f"GPU benchmark failed. {error}")

    result["static_gates"] = static_gates(job)
    write_json(job / "static-gates-after.json", result["static_gates"])
    if not all(gate["ok"] for gate in result["static_gates"].values()):
        result["errors"].append("One or more final static gates failed.")
    return finish(job, result)


if __name__ == "__main__":
    sys.exit(main())
