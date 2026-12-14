# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MetaX model recipe CLI integration."""

from flagmega.errors import IRSchemaError


def add_compile_arguments(parser):
    parser.add_argument("--qwen4-draft-steps", type=int, choices=(0, 2),
                                 help="Select the C550 Qwen4 decode recipe: independent target (0) or speculative round (2)")
    parser.add_argument("--context", type=int, default=512, help="Qwen4 decode context capacity")


def add_subcommand(subparsers, json_option):
    decode = subparsers.add_parser("qwen4-decode", help="Run Qwen4 text-only greedy decode on one MetaX C550")
    decode.add_argument("--model", required=True, help="First original GGUF shard")
    decode.add_argument("--shard2", help="Explicit second original GGUF shard (default: sibling)")
    decode.add_argument("--prompt-ids", type=int, nargs="+", required=True)
    decode.add_argument("--outputs", type=int, default=64, help="Number of outputs including the first after prompt")
    decode.add_argument("--context", type=int, default=512, help="Prepared capacity, a multiple of 256")
    decode.add_argument("--stop-on-eos", action="store_true", help="Stop at tokenizer EOS 248046 instead of fixed-length decode")
    json_option(decode)


def run_subcommand(args, ok):
    if args.command == "qwen4-decode":
        from time import perf_counter_ns
        from flagmega.models.qwen4 import load_qwen4
        if args.outputs < 1 or len(args.prompt_ids) + args.outputs - 1 > args.context:
            raise ValueError("Positive output count and sufficient context capacity are required.")
        t0 = perf_counter_ns()
        with load_qwen4(args.model, shard2=args.shard2, max_context=args.context) as model:
            t1 = perf_counter_ns()
            generated = [model.prefill(args.prompt_ids)]
            stamps = [perf_counter_ns()]
            for _ in range(args.outputs - 1):
                if args.stop_on_eos and generated[-1] == 248046:
                    break
                generated.append(model.decode())
                stamps.append(perf_counter_ns())
            return ok(args.command, target="metax-c550", model="qwen4exp", execution="ordinary-maca-graph",
                       layers=model.layer_count, graph_nodes=model.graph_nodes,
                       resident_weight_bytes=model.resident_weight_bytes, context_capacity=args.context,
                       prompt_ids=args.prompt_ids, output_ids=generated,
                       load_and_prepare_ms=(t1 - t0) / 1e6, prefill_and_first_output_ms=(stamps[0] - t1) / 1e6,
                       delivery_intervals_ns=[b - a for a, b in zip(stamps, stamps[1:])])


def try_import(args, options):
    draft_steps = getattr(args, "qwen4_draft_steps", None)
    if draft_steps is None:
        return None
    if args.model is None or args.mode not in (None, 'decode-1') or args.num_tokens is not None:
        raise IRSchemaError('--qwen4-draft-steps requires direct --model decode; omit --num-tokens.')
    if args.revision not in (None, 'compact-decode') or args.numerical_profile not in (None, 'default'):
        raise IRSchemaError('The C550 Qwen4 decode recipe uses the compact-decode revision and the default numerical profile.')
    from flagmega.importer.metax_qwen4 import import_decode
    return import_decode(args.model, options, draft_steps=draft_steps, context=args.context)
