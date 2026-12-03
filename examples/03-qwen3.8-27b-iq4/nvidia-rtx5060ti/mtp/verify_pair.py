"""Byte-check and AB/BA time two normally built, same-resident snapshot artifacts."""
import argparse
import json
from pathlib import Path
import statistics
import torch
from flagmega.runtime import load
from loop_common import STATE, admitted_shared, admission, wait_driver
from transaction import Target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    receipt = dict(preflight=wait_driver(), pairs=[], correctness=[], iterations=25,
                   same_resident=True, status='RUNNING')
    torch.cuda.set_stream(torch.cuda.Stream())
    r = load(args.candidate)
    nbytes = next(p['nbytes'] for p in r.runtime_binding['pools'] if p['storage'] == 'rdata')
    shared = admitted_shared(int(nbytes))
    target = Target(args.candidate, shared, T=4)
    baseline = load(args.baseline)
    baseline.load('cuda:0', shared_rdata=shared)
    baseline.prepare(*target.args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        target.base.copy_(target.values['paged_state.seq_lens'])
        target.values['paged_state.slot_mapping'].copy_(target.base)
        baseline.run_into(*target.args)
    graphs = {'baseline':graph, 'candidate':target.verify_graph}
    target.values['input_ids'].copy_(torch.tensor([1000,2000,3000,4000],dtype=torch.int32,device='cuda'))

    def tensors():
        return {**target.values, **{'snapshots.'+k:v for k,v in target.owners.items()}}

    target.reset(); graph.replay(); torch.cuda.synchronize()
    reference = {k:v.cpu().clone() for k,v in tensors().items()}
    target.reset(); target.verify_graph.replay(); torch.cuda.synchronize()
    for name, value in tensors().items():
        actual = value.cpu()
        different = int((actual.view(torch.uint8) != reference[name].view(torch.uint8)).sum())
        finite = bool(torch.isfinite(actual).all())
        receipt['correctness'].append(dict(tensor=name,different_bytes=different,finite=finite))
        assert different == 0 and finite, name+' differs between compiler paths'
    del reference
    receipt.update(bitwise_identical=True,nan=0)
    for index, order in enumerate((('baseline','candidate'),('candidate','baseline')),1):
        pair = dict(pair=index,order=list(order))
        for name in order:
            target.reset()
            for _ in range(3): graphs[name].replay()
            torch.cuda.synchronize()
            check = admission()
            samples = []
            for _ in range(25):
                begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                begin.record();graphs[name].replay();end.record();end.synchronize()
                samples.append(begin.elapsed_time(end))
            pair[name]=dict(median_ms=statistics.median(samples),samples_ms=samples,admission=check)
            if name == 'candidate' and pair[name]['median_ms'] > 39.6:
                receipt['pairs'].append(pair)
                receipt.update(status='STOP_GATE_1', verify_median_ms=pair[name]['median_ms'])
                args.output.write_text(json.dumps(receipt,indent=2)+'\n')
                return
        pair['saving_ms']=pair['baseline']['median_ms']-pair['candidate']['median_ms']
        receipt['pairs'].append(pair)
        args.output.write_text(json.dumps(receipt,indent=2)+'\n')
    receipt.update(status='PASS', verify_median_ms=max(p['candidate']['median_ms'] for p in receipt['pairs']),
                   saving_survives_both_pairs=all(p['saving_ms']>0 for p in receipt['pairs']))
    args.output.write_text(json.dumps(receipt,indent=2)+'\n')


if __name__ == '__main__':
    main()
