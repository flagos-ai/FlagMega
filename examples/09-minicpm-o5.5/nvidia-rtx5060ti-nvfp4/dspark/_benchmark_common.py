# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared prompt validation, host timing, and JSON utilities."""

import json
import os
from pathlib import Path
import subprocess

PROMPTS = Path(__file__).with_name("prompts_dspark.json")
TOKENIZER = Path("/mnt/home-nas/resource/ml/models/MiniCPM-o-5_5-tokenizer/tokenizer.json")
VOCAB_SIZE = 248168
GEN_LEN = 128
EXACT_LENGTHS = {
    **{f"p{length}": length for length in (32, 128, 1024, 2048)},
    **{f"p{size}k": size * 1024 for size in (8, 16, 32, 64, 128, 256)},
}
TIMING_FIELDS = ("ttft_ms", "decode_ms", "prefill_tokens_per_s", "decode_tokens_per_s")


def valid_tokens(tokens, length):
    return (
        isinstance(tokens, list)
        and len(tokens) == length
        and all(type(token) is int and 0 <= token < VOCAB_SIZE for token in tokens)
    )


def read_prompts(path, selected):
    prompts = json.loads(path.read_text())
    if not isinstance(prompts, dict) or not prompts:
        raise ValueError("Expected a JSON object mapping workload names to token ID lists.")
    names = dict.fromkeys(selected or prompts)
    for name in names:
        tokens = prompts.get(name)
        if not isinstance(tokens, list) or not tokens or not valid_tokens(tokens, EXACT_LENGTHS.get(name, len(tokens))):
            raise ValueError(f"Invalid prompt IDs or length for {name!r} in {path}.")
    return {name: prompts[name] for name in names}


def timing_metrics(prompt_len, gen_len, start_ns, first_ns, last_ns):
    ttft_ms = (first_ns - start_ns) / 1_000_000
    decode_ms = (last_ns - first_ns) / 1_000_000
    if ttft_ms <= 0 or decode_ms <= 0:
        raise ValueError("Expected positive request-to-first and first-to-last token intervals.")
    return {
        "ttft_ms": ttft_ms,
        "decode_ms": decode_ms,
        "prefill_tokens_per_s": 1000 * prompt_len / ttft_ms,
        "decode_tokens_per_s": 1000 * (gen_len - 1) / decode_ms,
    }


def default_gpu():
    return (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]


def nvidia_query(device, fields):
    return subprocess.check_output(
        ["nvidia-smi", "-i", device, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    ).strip()


def gpu_environment(device, llama_bin):
    gpu, driver, uuid, memory, pci_bus = nvidia_query(
        device, "name,driver_version,uuid,memory.total,pci.bus_id"
    ).split(", ")
    version = subprocess.check_output(
        [str(llama_bin), "--version"], stderr=subprocess.STDOUT, text=True, timeout=10
    ).strip()
    return {
        "gpu": gpu,
        "driver": driver,
        "gpu_uuid": uuid,
        "gpu_memory_mib": int(memory),
        "pci_bus_id": pci_bus,
        "llamacpp_commit": version.split("commit ", 1)[1].split(")", 1)[0],
        "llamacpp_version": version,
    }


def write_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
