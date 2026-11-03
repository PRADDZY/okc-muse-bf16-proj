"""Diagnostic only: paired RQ weight-only and weight-plus-x streaming cuts."""
import argparse, importlib.util, itertools, json, pathlib, random, re, statistics, sys
import torch
from torch.utils.cpp_extension import load_inline
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import reference
from tools.daytona_full_benchmark import event_time_us

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate', required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('rq_diagnostic', ROOT / args.candidate)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    assert 'H200' in torch.cuda.get_device_name(0)
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device='cuda')
    state = mod.prepare(weights); backend = mod._K['chenwainuo']; st = state['chenwainuo']
    flags = 42999939
    variants = [('match_full', 128, 5, 1, 0, 0, 0, flags),
                ('weight_only', 128, 5, 1, 5, 0, 0, flags),
                ('weight_and_x', 128, 5, 1, 6, 0, 0, flags)]
    src = backend['rqsrc'](variants)
    src = re.sub(r'\brq(?=[<(])', 'rqdiag_kernel', src).replace('rqrun(', 'rqdiag_run(')
    ext = load_inline('rq128_ladder_diag_v1', cpp_sources='int64_t rqdiag_run(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, torch::Tensor, torch::Tensor, int64_t);', cuda_sources=src, functions=['rqdiag_run'], extra_cuda_cflags=backend['rqflags'], verbose=False)
    flush = torch.empty((1024*1024*1024//4,), dtype=torch.float32, device='cuda'); flush.fill_(1); flush=flush.view(-1,1024)
    sink = torch.empty((1024,), dtype=torch.float32, device='cuda')
    names=[v[0] for v in variants]; output={}
    for layer in ('pooler','qkv_gate','unpooler'):
        p=st['rq'].get((layer,128))
        if not p: raise RuntimeError(f'{layer}: incumbent rq route not prepared')
        n=p['n']; k=weights[layer].shape[1]
        data=reference.generate_input(128,layer,seed=20163,dist='normal',device='cuda')
        x=data['x'].clone(); y={name:torch.empty((128,n),device='cuda',dtype=torch.bfloat16) for name in names}
        def call(i):
            status=ext.rqdiag_run(i,p['lay'],x,y[names[i]],p['esc'],p['esc2'],p['cnt'],p['KS'],p['tab'],0,st['rq_e'],st['rq_sink'],0)
            if status: raise RuntimeError(f'{layer}: diagnostic launch {i} failed {status}')
        for i in range(3): call(i)
        torch.cuda.synchronize()
        passed,detail=reference.check_implementation(data,y['match_full'],weights)
        if not passed: raise RuntimeError(f'{layer}: matched full failed: {detail}')
        graphs={}
        for i,name in enumerate(names):
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g): call(i)
            graphs[name]=g
        orders=list(itertools.permutations(names));random.Random(51).shuffle(orders)
        samples={name:[] for name in names}
        for rep in range(120):
            fresh=reference.generate_input(128,layer,seed=20163+rep*97,dist='normal',device='cuda');x.copy_(fresh['x'])
            for name in orders[rep%len(orders)]: samples[name].append(event_time_us(graphs[name],flush,sink))
            ok,detail=reference.check_implementation(fresh,y['match_full'],weights)
            if not ok: raise RuntimeError(f'{layer} replay {rep}: {detail}')
        diff=[b-a for a,b in zip(samples['weight_only'],samples['weight_and_x'])]
        rand=random.Random(917); draws=sorted(statistics.median(rand.choices(diff,k=len(diff))) for _ in range(2000))
        result={'medians_us':{n:statistics.median(samples[n]) for n in names},'paired_x_increment_us':statistics.median(diff),'ci95_us':[draws[49],draws[1949]],'samples_us':samples,'KS':p['KS'],'correctness':True,'replays_checked':120,'diagnostic_only':True}
        print('LADDER '+json.dumps({'layer':layer,**result},sort_keys=True),flush=True);output[layer]=result
    pool=output['pooler']; go=pool['paired_x_increment_us']>=2.5 and pool['ci95_us'][0]>0
    print('LADDER_GATE '+json.dumps({'streaming_gate_passed':go,'full_kernel_profiling':'not measured','final_build_gate':'unresolved pending full-kernel profiling' if go else 'failed streaming threshold','official_delta':0}),flush=True)
if __name__=='__main__': main()
