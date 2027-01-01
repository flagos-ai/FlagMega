# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the MiniCPM-o 5.5 prompt fixtures and streaming boundary."""

from pathlib import Path
import unittest
from unittest.mock import patch

from _benchmark_common import EXACT_LENGTHS, PROMPTS, read_prompts
from benchmark_sota_llamacpp_dspark import configure, read_completion, server_command, stream_events


class BenchmarkTests(unittest.TestCase):
    def test_fixed_prompt_lengths(self):
        short = read_prompts(PROMPTS, None)
        long = read_prompts(Path(__file__).with_name("prompts_longctx.json"), None)
        self.assertEqual(set(short), {"conv", "prose", "struct", "p32", "p128", "p1024", "p2048"})
        self.assertEqual(set(long), {"p8k", "p16k", "p32k", "p64k", "p128k", "p256k"})
        prompts = short | long
        for name, length in EXACT_LENGTHS.items():
            self.assertEqual(len(prompts[name]), length)

    def test_timing_uses_127_intervals_and_excludes_terminal_event(self):
        run = read_completion(self.events(), prompt_len=32, gen_len=128, start_ns=0)
        self.assertEqual(run["ttft_ms"], 16)
        self.assertEqual(run["decode_ms"], 127)
        self.assertEqual(run["prefill_tokens_per_s"], 2000)
        self.assertEqual(run["decode_tokens_per_s"], 1000)
        self.assertEqual(len(run["token_ids"]), 128)

    def test_rejects_cached_prompt(self):
        with self.assertRaisesRegex(RuntimeError, "cold prompt"):
            read_completion(self.events(cache_n=1), prompt_len=32, gen_len=128, start_ns=0)

    def test_sse_reads_framed_multiline_events(self):
        lines = [b"event: message\n", b'data: {"tokens":\n', b"data: [1, 2]}\n", b"\n", b"data: [DONE]\n", b"\n"]
        self.assertEqual([event for _, event in stream_events(lines)], [{"tokens": [1, 2]}])

    def test_runtime_context_override_preserves_original_rope_length(self):
        overrides = [
            "qwen35moe.context_length=int:262400",
            "qwen35moe.rope.scaling.original_context_length=int:262144",
        ]
        argv = [
            "benchmark", "--mode", "plain", "--ctx", "262400",
            "--prompts", str(PROMPTS.with_name("prompts_longctx.json")), "--workload", "p256k",
            "--output", "output.json", "--override-kv", overrides[0], "--override-kv", overrides[1],
        ]
        with patch("sys.argv", argv):
            args, prompts = configure()
        command = server_command(args, args.ctx, port=8080)
        self.assertEqual(len(prompts["p256k"]), 262144)
        self.assertEqual(command[command.index("--override-kv") + 1], ",".join(overrides))
        self.assertNotIn("--spec-draft-model", command)

    @staticmethod
    def events(cache_n=0):
        yield 16_000_000, {"tokens": [7]}
        yield 143_000_000, {"tokens": [8] * 127}
        yield 200_000_000, {
            "stop": True, "stop_type": "limit", "tokens_predicted": 128, "tokens_evaluated": 32,
            "timings": {"cache_n": cache_n, "prompt_n": 32 - cache_n},
        }


if __name__ == "__main__":
    unittest.main()
