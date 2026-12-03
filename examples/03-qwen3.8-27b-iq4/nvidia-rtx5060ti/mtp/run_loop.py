"""Run k=3 greedy speculation against fresh plain greedy from the same build.

One warmup is discarded per prompt, followed by two complete wall-clock runs
over 127 charged tokens. Prefill and the initial pending token are untimed.
The final speculative step can overshoot; its complete cost remains charged.
Stop after either raw run misses its gate. All references are generated here.
"""
import argparse
import json
from pathlib import Path
import statistics
import torch
from loop import Loop, scan
from loop_common import STATE, wait_driver


def plain(loop, prompt, length=132):
    loop.t.reset()
    loop.flag.zero_()

    def forward(token):
        loop.candidates.zero_()
        loop.candidates[:1].fill_(token)
        transaction = loop.t.verify_many(loop.candidates)
        transaction.commit_rows(1)
        transaction.close()
        for value in (loop.tlogits, loop.hrows, *loop.t.owners.values(),
                      loop.t.values['paged_state.kv_caches']):
            scan(value, loop.flag)
        result = int(loop.t.greedy[0].item())
        assert int(loop.flag.item()) == 0, 'Plain greedy finite gate failed'
        return result

    token = None
    for token in prompt['tokens']:
        token = forward(token)
    stream = [token]
    for _ in range(length - 1):
        stream.append(forward(stream[-1]))
    return dict(condition=prompt['condition'], stream=stream, nan=0,
                T=4, committed_rows_per_forward=1, status='PASS')


def components(run):
    steps = run['steps']
    mean = lambda key: statistics.fmean(s[key] for s in steps)
    proposal = mean('proposal_ms')
    accounted = sum(mean(key) for key in ('proposal_ms', 'verify_ms', 'draft_update_ms',
                                         'commit_ms', 'acceptance_check_ms', 'state_check_pack_ms'))
    return dict(verify=mean('verify_ms'), one_draft_forward=proposal/3,
                three_drafts=proposal, direct_kv_update=mean('draft_update_ms'),
                commit=mean('commit_ms'), acceptance_and_finite=mean('acceptance_check_ms'),
                host_and_events=run['step_ms'] - accounted,
                one_draft_boundary='One third of the complete three-draft proposal graph, including setup and finite scans')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prompt', choices=('both', 'reference_raw', 'reference_chat69'), default='both')
    args = parser.parse_args()
    preflight = wait_driver()
    torch.cuda.set_stream(torch.cuda.Stream())
    loop = Loop(args.prepared, args.output)
    prompts = json.loads(Path(__file__).with_name('prompts.json').read_text())
    if args.prompt != 'both':
        prompts = [p for p in prompts if p['condition'] == args.prompt]
    receipt = dict(status='RUNNING', T=4, k=3, charged_tokens=127, delivered_tokens=128,
                   preflight=preflight, warmups=[], runs=[], plain=[],
                   acceptance_arithmetic='Greedy matching prefix; commit accepted+1; charge 127 over complete final step')
    for prompt in prompts:
        reference = plain(loop, prompt)
        receipt['plain'].append(reference)
        loop.save('plain-greedy.json', dict(status='PASS', prompts=receipt['plain'], nan=0))
        receipt['warmups'].append(loop.run(prompt, reference['stream'], 'warmup'))
        for index in (1, 2):
            run = loop.run(prompt, reference['stream'], 'run'+str(index))
            run['components_ms_per_step'] = components(run)
            receipt['runs'].append(run)
            threshold = 49.5 if prompt['condition'] == 'reference_raw' else 45.5
            passed = run['tokens_per_second'] >= threshold
            receipt['status'] = 'RUNNING' if passed else 'FAIL'
            loop.save('loop-raw.json', receipt)
            if not passed and prompt['condition'] == 'reference_raw':
                # Finish the two prescribed raw observations, then stop.
                if index == 1:
                    continue
        if prompt['condition'] == 'reference_raw' and any(
                r['tokens_per_second'] < 49.5 for r in receipt['runs']):
            receipt['status'] = 'STOP_GATE_2'
            loop.save('loop-raw.json', receipt)
            return
    receipt['status'] = 'PASS' if all(
        r['tokens_per_second'] >= (49.5 if r['condition'] == 'reference_raw' else 45.5)
        for r in receipt['runs']) else 'FAIL'
    loop.save('loop-raw.json', receipt)
    loop.save('stream-identity.json', dict(status='PASS', nan=0,
              fresh_plain_same_build=True, runs=[dict(condition=r['condition'], run=r['run'],
              stream_identity=r['stream_identity'], nan=r['nan']) for r in receipt['runs']]))


if __name__ == '__main__':
    main()
