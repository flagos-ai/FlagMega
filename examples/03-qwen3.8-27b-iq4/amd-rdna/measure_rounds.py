"""Matched FlagMega / llama.cpp decode rounds in the layout render_figures.py reads.

For one GPU, runs ``--rounds`` interleaved rounds (FlagMega first in odd rounds,
llama.cpp first in even ones) of Synthetic32 (token 1, 32 steps) and Chinese64
(the README prompt, 64 steps), ``--repeats`` repeats each, and writes

    OUTPUT/fm-{synthetic32,chinese64}-r{N}.json      benchmark.py reports
    OUTPUT/llama-{synthetic32,chinese64}-r{N}/       llama_performance.py outputs

with a log next to each. The llama.cpp goldens of both workloads
(``llama_golden.py``) must exist in ``--golden-dir`` as ``golden-synthetic32``
and ``golden-chinese64``. Run it on an otherwise idle GPU with
``FLAGMEGA_RDNA_RESIDENT_LAUNCH=1`` (see "Launch" in README.md).
"""

import argparse
import subprocess
import sys
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parent
PROMPT = '请用中文解释为什么量化模型的单 token decode 通常受显存带宽限制。'
WORKLOADS = {
    'synthetic32': ['--steps', '32', '--token-id', '1'],
    'chinese64': ['--steps', '64', '--prompt', PROMPT],
}


def run(command, log):
    print('$', ' '.join(map(str, command)), '>', log, flush=True)
    with open(log, 'w') as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--arch', choices=('gfx1201', 'gfx1100'), required=True)
    parser.add_argument('--artifact', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--llama-source', type=Path, required=True)
    parser.add_argument('--llama-build', type=Path, required=True)
    parser.add_argument('--golden-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    for workload in WORKLOADS:
        if not (args.golden_dir / f'golden-{workload}' / 'metadata.json').is_file():
            parser.error(f'missing llama.cpp golden {args.golden_dir / f"golden-{workload}"}')
    args.output.mkdir(parents=True, exist_ok=False)
    repeats = ['--repeats', str(args.repeats)]
    for index in range(1, args.rounds + 1):
        for workload, options in WORKLOADS.items():
            # benchmark.py reads the prompt from the golden; llama_performance.py needs it.
            ours = [sys.executable, EXAMPLE / 'benchmark.py', '--arch', args.arch, '--artifact', args.artifact,
                    '--llama-reference', args.golden_dir / f'golden-{workload}', '--independent-generation',
                    '--golden-token-prefix', '8', *[o for o in options if o not in ('--prompt', PROMPT)], *repeats,
                    '--measurement', 'host-token', '--output', args.output / f'fm-{workload}-r{index}.json']
            theirs = [sys.executable, EXAMPLE / 'llama_performance.py', '--arch', args.arch, '--llama-source',
                      args.llama_source, '--llama-build', args.llama_build, '--checkpoint', args.checkpoint,
                      '--output', args.output / f'llama-{workload}-r{index}', *options, *repeats]
            order = [('fm', ours), ('llama', theirs)]
            for name, command in (order if index % 2 else order[::-1]):
                run(command, args.output / f'{name}-{workload}-r{index}.log')


if __name__ == '__main__':
    main()
