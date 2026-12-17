"""Benchmark one LoRIF factor record per trajectory, with checkpointing disabled."""
from collections import defaultdict
import gc
import statistics
import time
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
from safetensors.torch import save_file
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM

# The published package entry point eagerly imports the SciPy-dependent LDS
# evaluator. This benchmark uses only the pinned collector/factor submodules.
lorif = ModuleType('lorif')
lorif.__path__ = [str(Path(__file__).resolve().parents[1] / 'assets/lorif/src/lorif')]
sys.modules['lorif'] = lorif

from collect import Rows, Collector
from common import ROOT, finish, get, progress, put, run_path, state

RUN = 'trajectory-b300-pilot'
RANK = 4
OVERLAP = 2048
BANDS = (0, 8192, 16384, 24576, 32768, 40960, float('inf'))


class TrajectoryCollector(Collector):
    def hook(self, name):
        def forward(module, args, output):
            if not torch.is_grad_enabled() or not output.requires_grad:
                return
            p, q = self.projections[name]
            # The hook needs only the projected activation during backward.
            with torch.no_grad():
                xp = args[0].detach().float() @ p

            def backward(delta):
                with torch.no_grad():
                    matrix = (xp.transpose(1, 2) @ (delta.detach().float() @ q))[0]
                    if name in self.gradients:
                        self.gradients[name].add_(matrix)
                    else:
                        self.gradients[name] = matrix
            output.register_hook(backward)
        return forward


def windows(spans, limit):
    stop = spans[-1][1]
    left, covered = 0, 0
    while covered < stop:
        end = min(left + limit, stop)
        intervals = [(max(a, covered, left + 1)-left, min(b,end)-left) for a,b in spans]
        intervals = [(a,b) for a,b in intervals if a<b]
        if intervals:
            yield left,end,intervals
        covered = end
        left = end - OVERLAP


def make_inputs(rows, key, spans, limit):
    ids = rows.table['ids'][key].as_py()
    return [(ids[left:end],bounds) for left,end,bounds in windows(spans,limit)]


def head_loss_and_gradient(model, hidden, ids, intervals, count):
    """Use a small CE graph per chunk and accumulate a single backbone gradient."""
    grad = torch.zeros_like(hidden)
    loss_total = torch.zeros((), device=hidden.device)
    for start,end in intervals:
        for left in range(start,end,256):
            right = min(left+256,end)
            leaf = hidden[0,left-1:right-1].detach().requires_grad_(True)
            loss = F.cross_entropy(model.lm_head(leaf).float(),ids[0,left:right],reduction='sum') / count
            (g,) = torch.autograd.grad(loss,leaf)
            grad[0,left-1:right-1] = g
            loss_total += loss.detach()
    return loss_total,grad


def project(model, collector, inputs):
    count = sum(b-a for _,intervals in inputs for a,b in intervals)
    collector.gradients.clear()
    loss = torch.zeros((), device='cuda')
    for tokens,intervals in inputs:
        ids = torch.tensor(tokens,device='cuda',dtype=torch.long)[None]
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            hidden = model.model(input_ids=ids,use_cache=False).last_hidden_state
            chunk_loss,grad = head_loss_and_gradient(model,hidden,ids,intervals,count)
            hidden.backward(grad)
        loss += chunk_loss
    assert len(collector.gradients) == 252
    return float(loss),count


def probe_head(model):
    h = torch.randn(1,24,model.config.hidden_size,device='cuda',dtype=torch.bfloat16,requires_grad=True)
    ids = torch.arange(24,device='cuda')[None]
    span = [(4,10),(18,23)]
    staged,grad = head_loss_and_gradient(model,h,ids,span,11)
    direct = sum(F.cross_entropy(model.lm_head(h[0,a-1:b-1]).float(),ids[0,a:b],reduction='sum')
                 for a,b in span) / 11
    (truth,) = torch.autograd.grad(direct,h)
    assert torch.equal(grad,truth) and torch.allclose(staged,direct)
    return float(direct.detach())


def test_capacity(rows, key, spans, model, collector, limit):
    state(RUN,'running','capacity_test',cap_tokens=limit)
    torch.cuda.reset_peak_memory_stats()
    failure = None
    try:
        loss,count = project(model,collector,make_inputs(rows,key,spans,limit))
        assert count==sum(b-a for a,b in spans) and np.isfinite(loss)
    except torch.cuda.OutOfMemoryError as error:
        failure = str(error).split('\n')[0]
    peak = torch.cuda.max_memory_allocated()
    collector.gradients.clear()
    gc.collect()
    torch.cuda.empty_cache()
    return dict(cap=limit,oom=failure,allocated_bytes=peak,source_row=key)


def main():
    state(RUN,'running','load_model')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    rows = Rows()
    by_row = defaultdict(list)
    for t in rows.turns:
        by_row[t['row']].append((t['start'],t['end']))
    values = sorted(by_row.items(),key=lambda x:x[1][-1][1])
    assert len(values)==9437
    assert all(all(1<=a<b and b<=c for (a,b),(c,_) in zip(spans,spans[1:])) for _,spans in values)
    picks = []
    for lo,hi in zip(BANDS,BANDS[1:]):
        bucket = [(key,s) for key,s in values if lo<s[-1][1]<=hi]
        for block in np.array_split(np.arange(len(bucket)),3):
            key,spans=bucket[int(block[len(block)//2])]
            picks.append((lo,None if np.isinf(hi) else hi,len(bucket),key,spans))
    dest = run_path(RUN)
    put(dest/'cases.json',[dict(row=key,raw_tokens=s[-1][1],band_lower_exclusive=lo,band_size=n,
                               target_tokens=sum(b-a for a,b in s)) for lo,hi,n,key,s in picks])

    path=ROOT / get(run_path('assets')/'result.json')['model_path']
    model=AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
                                              local_files_only=True,attn_implementation='sdpa').to('cuda')
    model.requires_grad_(False)
    model.enable_input_require_grads()
    model.config.use_cache=False
    model.gradient_checkpointing_disable()
    model.eval()
    assert not model.is_gradient_checkpointing and model.config.attention_dropout==0
    gpu=torch.cuda.get_device_name()
    assert 'B300' in gpu,gpu
    collector=TrajectoryCollector(model)
    assert collector.projection_hashes==get(run_path('pilot')/'result.json')['projection']['projection_sha256_by_module']
    print('PILOT_READY',gpu,torch.__version__,torch.version.cuda,probe_head(model),flush=True)
    caps=[]
    for limit in (40960,32768,24576):
        capacity=test_capacity(rows,*values[-1],model,collector,limit)
        caps.append(capacity)
        print('CAPACITY',capacity,flush=True)
        put(dest/'capacity.json',caps)
        if not capacity['oom']:
            break
    else:
        raise RuntimeError('No-checkpoint capacity test failed at 24K')

    records=[]
    factor_dir=dest/'factors'
    factor_dir.mkdir(exist_ok=True)
    state(RUN,'running','time_stratified_trajectories',cap_tokens=limit)
    for lo,hi,band_n,key,spans in picks:
        collector.gradients.clear()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        then=time.perf_counter()
        inputs=make_inputs(rows,key,spans,limit)
        loss,count = project(model,collector,inputs)
        pairs=collector.factors(RANK)
        tensors={}
        for i,n in enumerate(collector.specs):
            a,b=pairs[n]
            assert torch.isfinite(a.float()).all() and torch.isfinite(b.float()).all(), n
            tensors[f'L{i:03d}.left']=a.contiguous()
            tensors[f'L{i:03d}.right']=b.contiguous()
        torch.cuda.synchronize()
        target=factor_dir/f'row-{key:05d}.safetensors'
        save_file(tensors,str(target.with_suffix('.partial')),
                  metadata={'row':str(key),'rank':str(RANK),'target_tokens':str(count)})
        target.with_suffix('.partial').replace(target)
        seconds=time.perf_counter()-then
        assert count==sum(b-a for a,b in spans) and np.isfinite(loss)
        rec=dict(row=key,band_lower_exclusive=lo,band_upper_inclusive=hi,band_size=band_n,
                 raw_tokens=spans[-1][1],replay_tokens=sum(len(ids) for ids,_ in inputs),
                 windows=len(inputs),target_tokens=count,nll=loss,seconds=seconds,factor_bytes=target.stat().st_size,
                 peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                 peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        records.append(rec)
        print('TIMED',rec,flush=True)
        put(dest/'partial.json',records)
        progress(RUN,len(records),len(picks),'timed_trajectories',cap_tokens=limit)

    groups=defaultdict(list)
    for r in records:
        groups[r['band_lower_exclusive']].append(r)
    by_band=[]
    totals=[0.,0.,0.]
    for lo,rs in groups.items():
        nk=rs[0]['band_size']
        seconds=[r['seconds'] for r in rs]
        for i,s in enumerate([min(seconds),statistics.mean(seconds),max(seconds)]):
            totals[i]+=nk*s
        by_band.append(dict(band_lower_exclusive=lo,band_upper_inclusive=rs[0]['band_upper_inclusive'],
            trajectories=nk,mean_seconds=statistics.mean(seconds),observed_seconds=seconds,
            max_peak_reserved_gib=max(r['peak_reserved_gib'] for r in rs)))
    report=dict(gpu=gpu,torch_version=str(torch.__version__),cuda_version=torch.version.cuda,attention='torch Flash SDPA',
        checkpointing=False,limit=limit,left_context_overlap=OVERLAP,rank=RANK,
        capacity=caps,records=records,by_band=by_band,
        metrics=dict(trajectories_timed=len(picks),published_trajectories=len(values),
          multiwindow_trajectories=sum(len(list(windows(spans,limit)))>1 for _,spans in values),
          estimated_single_b300_hours=totals[1]/3600,
          length_band_observed_min_projection_hours=totals[0]/3600,
          length_band_observed_max_projection_hours=totals[2]/3600,
          estimated_factor_gib=statistics.mean(r['factor_bytes'] for r in records)*len(values)/2**30,
          max_peak_reserved_gib=max(r['peak_reserved_gib'] for r in records)))
    lines=['# B300 trajectory-level LoRIF timing', '',
           f'One B300 with BF16 model weights, batch 1, and no gradient checkpointing. Window cap {limit:,} '
           f'and context overlap {OVERLAP:,}. All assistant target tokens are covered exactly once and each '
           'trajectory has a single token-mean loss and rank-4 factor record.', '',
           '| Raw token band | Corpus trajectories | Mean seconds | Max reserved GiB |',
           '|---|---:|---:|---:|']
    for b in by_band:
        band=f"{b['band_lower_exclusive']:,}–{b['band_upper_inclusive']:,}" if b['band_upper_inclusive'] else '>40,960'
        lines.append(f"| {band} | {b['trajectories']} | {b['mean_seconds']:.2f} | {b['max_peak_reserved_gib']:.1f} |")
    lines.extend(['',f"Length-weighted estimate **{totals[1]/3600:.2f} hours** for 9,437 trajectories on one B300.",
        'Timing includes forward/backward, projection, rank-4 factorization, host transfer and shard writes. '
        'Model loading, queueing, and preemptions are excluded. The observed-min/max extrapolations describe '
        'pilot variability.'])
    (dest/'REPORT.md').write_text('\n'.join(lines)+'\n')
    finish(RUN,report)


if __name__=='__main__':
    main()
