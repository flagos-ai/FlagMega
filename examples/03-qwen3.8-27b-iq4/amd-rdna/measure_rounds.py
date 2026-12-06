"""Matched FlagMega / llama.cpp decode rounds in the layout render_figures.py reads.

For one GPU, runs ``--rounds`` interleaved rounds (FlagMega first in odd rounds,
llama.cpp first in even ones) of Synthetic32 (token 1, 32 steps) and Chinese64
(the README prompt, 64 steps), ``--repeats`` repeats each, and writes

    OUTPUT/fm-{synthetic32,chinese64}-r{N}.json      benchmark.py reports
    OUTPUT/llama-{synthetic32,chinese64}-r{N}/       llama_performance.py outputs

with a log next to each, and ``OUTPUT/environment.json``: the host, the GPU and
the software, and the GPU's performance level as rocm-smi reports it, read when
the rounds start (``--environment-only`` writes just that file). The llama.cpp
goldens of both workloads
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


def environment():
    """What this measurement runs on, as read now (unreadable values stay "unknown")."""
    import importlib.metadata
    import json
    import socket
    from datetime import datetime, timezone

    import torch

    properties = torch.cuda.get_device_properties(0)
    bus = f'{properties.pci_bus_id:02x}'
    record = {'read_at': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'host': socket.gethostname(),
              'gpu': properties.name, 'gpu_arch': properties.gcnArchName.split(':')[0], 'pci_bus': bus,
              'pytorch': torch.__version__, 'hip': torch.version.hip, 'performance_level': 'unknown'}
    for package in ('flagtree', 'triton'):
        try:
            record[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            record[package] = None
    try:
        smi = json.loads(subprocess.run(['rocm-smi', '--showbus', '--showperflevel', '--json'], capture_output=True,
                                        text=True, check=True).stdout)
        for card in smi.values():
            if str(card.get('PCI Bus', '')).lower().endswith(f':{bus}:00.0'):
                record['performance_level'] = card.get('Performance Level', 'unknown')
    except (OSError, subprocess.CalledProcessError, ValueError):
        pass
    return record


def write_environment(directory):
    import json

    path = directory / 'environment.json'
    partial = path.with_suffix('.json.partial')
    partial.write_text(json.dumps(environment(), indent=1) + '\n')
    partial.replace(path)
    print(path.read_text(), flush=True)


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
    parser.add_argument('--environment-only', action='store_true',
                        help='only (re)write OUTPUT/environment.json, e.g. for rounds measured earlier')
    if '--environment-only' in sys.argv:
        only = argparse.ArgumentParser()
        only.add_argument('--environment-only', action='store_true')
        only.add_argument('--output', type=Path, required=True)
        output = only.parse_known_args()[0].output
        output.mkdir(parents=True, exist_ok=True)
        return write_environment(output)
    args = parser.parse_args()
    for workload in WORKLOADS:
        if not (args.golden_dir / f'golden-{workload}' / 'metadata.json').is_file():
            parser.error(f'missing llama.cpp golden {args.golden_dir / f"golden-{workload}"}')
    args.output.mkdir(parents=True, exist_ok=False)
    write_environment(args.output)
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
