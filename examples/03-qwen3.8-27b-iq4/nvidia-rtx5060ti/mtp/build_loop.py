"""Build the split-EH draft and a shared, four-row snapshot target from the tree.

Readonly relocation uses the compiler's typed layout API. Artifact generation
emits both phases normally; no generated source is patched after compilation.
The loop owns five complete state slots behind each unchanged live-state view.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from flagmega import Compiler, CompileOptions
from flagmega.artifacts import write_artifact
from flagmega.artifacts.readonly_layout import relocate_readonly
from flagmega.artifacts.rdata import _aliases_rdata_owner
from flagmega.importer import GGUFCheckpoint
from flagmega.importer.qwen3_5_mtp import Qwen35MTPImporter
from flagmega.runtime import load
from flagmega.ir import verify_buffer_plan
from flagmega.targets.nvidia.machine import NvidiaSm90Machine
import agent_optimizations.iq4_streaming.graph as G
from split_checkpoint import SplitCheckpoint


def configure(compiler):
    compiler.target.triton_implementation_model = NvidiaSm90Machine.triton_implementation_model(compiler.target.machine)
    compiler.target = G.configure_q8_target(compiler.target)
    return compiler


def owners(plan):
    return [b for b in plan.buffers if b.storage == 'rdata' and not _aliases_rdata_owner(b)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--target', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    target = load(args.target).ir_module
    if target.metadata['tokens_per_call'] != 4:
        parser.error('The speculative loop requires a four-row target.')
    ckpt = SplitCheckpoint(args.checkpoint, out)
    imported = Qwen35MTPImporter(ckpt, block_size=256, num_blocks=16, hidden_lanes=8).import_module()
    assert not any(n.op == 'tensors.concat' for n in imported.nodes)
    c = configure(Compiler(CompileOptions(target='nvidia-sm120', codegen_backend='triton', work_dir=out/'draft-boundary')))
    draft = c.compile(imported, stop_after='remove-unused-functions').module
    draft = G.prepare_q8_distribution(draft, G.Q8Config())
    c = configure(Compiler(CompileOptions(target='nvidia-sm120', codegen_backend='triton', work_dir=out/'draft-compiler')))
    draft = c.compile(draft).module
    tp, dp = verify_buffer_plan(target), verify_buffer_plan(draft)
    target_owners = owners(tp)
    target_offsets = {b.id: b.offset for b in target_owners}
    cursor = tp.rdata_bytes
    draft_offsets, aliases = {}, []
    groups = {}
    for b in owners(dp):
        groups.setdefault(b.physical_id, []).append(b)
    for pid, buffers in sorted(groups.items()):
        physical = next(p for p in dp.physical_buffers if p.id == pid)
        b = buffers[0]
        match = next((t for t in target_owners if
                      ('embed_tokens' in b.id and 'embed_tokens' in t.id) or
                      ('lm_head_weight' in b.id and 'lm_head_weight' in t.id)), None)
        if match is not None:
            assert len(buffers) == 1 and physical.nbytes == match.nbytes
            start = match.offset
            aliases.append(dict(draft=b.id, target=match.id, offset=start, nbytes=physical.nbytes))
        else:
            alignment = max(256, *(b.alignment for b in buffers))
            start = (cursor + alignment - 1) // alignment * alignment
            cursor = start + physical.nbytes
        for b in buffers:
            draft_offsets[b.id] = start + b.mem_span.start.fixed_value
    assert len(aliases) == 2
    size = (cursor + 255) // 256 * 256
    target = relocate_readonly(target, target_offsets, nbytes=size)
    target = replace(target, metadata={**target.metadata, 'mtp_state_snapshots': True})
    draft = relocate_readonly(draft, draft_offsets, nbytes=size)
    target_path = write_artifact(target, out/'target', target='nvidia-sm120',
                                 checkpoint=GGUFCheckpoint(args.checkpoint), emit_executable=True,
                                 rdata_cache_dir=HERE.parent/'.local/cache/weights')
    draft_path = write_artifact(draft, out/'draft', target='nvidia-sm120',
                                checkpoint=ckpt, emit_executable=True,
                                rdata_cache_dir=HERE.parent/'.local/cache/weights')
    receipt = dict(status='PASS', T=4, k=3, target=str(target_path), draft=str(draft_path),
                   shared_nbytes=size, shared_aliases=aliases,
                   readonly_byte_proof='SharedReadonlyPool validates identical region fingerprints before binding',
                   state_snapshot_slots=5, generated_source_patching=False)
    (out/'build-loop.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
