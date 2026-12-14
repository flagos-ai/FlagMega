# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Emit CPU fingerprints and files for comparing two FlagMega source trees.

Use the same interpreter/dependencies and PYTHONHASHSEED=0 for both runs.
Set PYTHONPATH to the selected checkout's src and root. Do not import Triton
or initialize a GPU: the comparison only needs terminal IR and generated text.
"""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

from flagmega import Compiler, CompileOptions, ir
from flagmega.artifacts import write_artifact
from flagmega.importer import import_qwen3_model
from tests.qwen3.helpers import full_checkpoint


def _add_input():
    builder = ir.IRBuilder(dialect='high_level', stage='imported')
    tensor = ir.tensor_type('bfloat16', (1024,))
    x = builder.var('x', tensor, id='x')
    y = builder.var('y', tensor, id='y')
    z = builder.call('math.add', (x, y), tensor, id='z')
    builder.function('main', (x, y), (z,))
    return builder.build(entry='main')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New directory for emitted files')
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    for target in ('nvidia-sm90', 'amd-gfx1100', 'amd-gfx1201'):
        for case in ('add', 'qwen2l'):
            checkpoint = full_checkpoint(num_hidden_layers=2, seed=1234) if case == 'qwen2l' else None
            module = import_qwen3_model(checkpoint) if checkpoint is not None else _add_input()
            terminal = Compiler(CompileOptions(target=target, codegen_backend='triton')).compile(module).module
            root = write_artifact(terminal, output / target / case, target=target,
                                  checkpoint=checkpoint, emit_executable=True)
            descriptor = json.loads((root / 'artifact.json').read_bytes())['codegen']
            snapshot = root / 'descriptor.snapshot.json'
            snapshot.write_bytes(json.dumps(descriptor, sort_keys=True, separators=(',', ':'),
                                            allow_nan=False).encode('utf-8'))
            sources = [root / row['source'] for row in descriptor.get('program_sources', ())]
            for path in [root/'ir/final.py', root/'ir/final.script', root/descriptor['source'], snapshot, *sorted(sources)]:
                data = path.read_bytes()
                print(target, case, path.relative_to(root), len(data), hashlib.sha256(data).hexdigest())


if __name__ == '__main__':
    main()
