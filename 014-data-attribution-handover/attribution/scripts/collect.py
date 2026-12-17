"""Index assistant-turn losses at a frozen checkpoint using LoRIF factor math."""
from collections import defaultdict
from dataclasses import asdict
import argparse
import fcntl
import json
import os
from pathlib import Path
import time

import numpy as np
import pyarrow as pa
from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM

from lorif.collector import LayerSpec, rademacher_projection, stable_hash32
from lorif.factors import factorize
from common import ROOT, CONFIG as cfg, finish, get, progress, put, run_path, sha, state


class Collector:
    def __init__(self, model):
        self.specs = {}
        self.projections = {}
        self.gradients = {}
        self.projection_hashes = {}
        self.handles = []
        self.check = set()
        self.errors = {}
        import hashlib
        for name, layer in model.named_modules():
            suffix = name.rsplit('.', 1)[-1]
            if suffix not in cfg['projection_factors']:
                continue
            f = cfg['projection_factors'][suffix]
            d1, d2 = layer.in_features // f, layer.out_features // f
            spec = LayerSpec(name, layer.in_features, layer.out_features, d1, d2)
            assert 2048 <= spec.projected_dimension <= 16384
            matrices = [
                rademacher_projection(n, d, seed=cfg['projection_seed'] ^ stable_hash32(f'{name}:{axis}'),
                                      normalization=cfg['projection_normalization'])
                for n, d, axis in [(layer.in_features,d1,'input'),(layer.out_features,d2,'output')]
            ]
            self.projection_hashes[name] = [hashlib.sha256(p.numpy().tobytes()).hexdigest() for p in matrices]
            self.specs[name] = spec
            self.projections[name] = tuple(p.to(layer.weight.device) for p in matrices)
            self.handles.append(layer.register_forward_hook(self.hook(name)))
        assert len(self.specs) == 252, len(self.specs)
        self.groups = defaultdict(list)
        for name, spec in self.specs.items():
            self.groups[spec.projected_shape].append(name)

    def hook(self, name):
        def forward(module, args, output):
            # Reentrant checkpoint does the outer forward without gradients. Only its replay contributes.
            if not torch.is_grad_enabled() or not output.requires_grad:
                return
            x = args[0].detach()
            p, q = self.projections[name]
            xp = x.float() @ p

            def backward(delta):
                with torch.no_grad():
                    dy = delta.detach().float()
                    g = torch.bmm(xp.transpose(1, 2), dy @ q).squeeze(0)
                    if name in self.check:
                        exact = p.T @ (x.squeeze(0).float().T @ dy.squeeze(0)) @ q
                        self.errors[name] = float((g - exact).norm() / exact.norm().clamp_min(1e-12))
                    if name in self.gradients:
                        self.gradients[name].add_(g)
                    else:
                        self.gradients[name] = g
            output.register_hook(backward)
        return forward

    def factors(self, rank):
        output = {}
        with torch.no_grad():
            for shape, names in self.groups.items():
                g = torch.stack([self.gradients[n] for n in names])
                seed = cfg['projection_seed'] ^ stable_hash32(f'factor:{shape}:{rank}')
                generator = torch.Generator(device=g.device).manual_seed(seed)
                value = factorize(g, rank=rank, num_iterations=8, generator=generator)
                left = value.left.to(dtype=torch.bfloat16, device='cpu')
                right = value.right.to(dtype=torch.bfloat16, device='cpu')
                for i, name in enumerate(names):
                    output[name] = (left[i], right[i])
        return output


class Rows:
    def __init__(self):
        self.path = run_path('prepare')
        self.table = pa.ipc.open_file(pa.memory_map(str(self.path / 'rows.arrow'), 'r')).read_all()
        with (self.path / 'turns.jsonl').open() as source:
            self.turns = [json.loads(line) for line in source]
        self.previous = None
        self.cached = None

    def windows(self, turn):
        if self.previous != turn['row']:
            self.cached = self.table['ids'][turn['row']].as_py()
            self.previous = turn['row']
        limit = cfg['sequence_limit']
        for start in range(turn['start'], turn['end'], limit - 1):
            end = min(start + limit - 1, turn['end'])
            left = max(0, end - limit)
            assert left < start < end
            yield self.cached[left:end], start-left


def model_and_attention():
    assets = get(run_path('assets') / 'result.json')
    path = ROOT / assets['model_path']
    from transformers.utils import is_flash_attn_2_available
    implementation = "flash_attention_2" if is_flash_attn_2_available() else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(
        path, device_map={'':'cuda:0'}, torch_dtype=torch.bfloat16,
        local_files_only=True, attn_implementation=implementation)
    model.requires_grad_(False)
    model.enable_input_require_grads()
    model.train()
    model.config.use_cache = False
    assert model.config.attention_dropout == 0
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':True})
    return model, implementation


def loss_for(model, input_ids, start, target_count):
    ids = torch.tensor(input_ids, device='cuda', dtype=torch.long)[None]
    backbone = model.model(input_ids=ids, use_cache=False)
    predictors = backbone.last_hidden_state[0, start-1:-1]
    labels = ids[0, start:]
    assert predictors.shape[0] == labels.numel()
    def ce(h, targets):
        return F.cross_entropy(model.lm_head(h).float(), targets, reduction='sum')
    losses = []
    for h, targets in zip(predictors.split(256), labels.split(256)):
        losses.append(checkpoint(ce, h, targets, use_reentrant=True) if len(labels) > 256 and torch.is_grad_enabled() else ce(h, targets))
    return torch.stack(losses).sum() / target_count


def collect(model, collector, windows, target_count):
    collector.gradients.clear()
    total_loss, tokens = 0., 0
    for ids, start in windows:
        loss = loss_for(model, ids, start, target_count)
        loss.backward()
        total_loss += float(loss.detach())
        tokens += len(ids)
    if set(collector.gradients) != set(collector.specs) or not np.isfinite(total_loss):
        raise ValueError('Incomplete projected gradient or nonfinite target loss')
    return total_loss, tokens


def metadata(collector, implementation):
    prep = get(run_path('prepare') / 'result.json')
    keys = ('model_revision', 'dataset_revision', 'lorif_revision', 'projection_seed',
            'projection_normalization', 'projection_factors', 'sequence_limit', 'storage_dtype')
    return {
        **{k:cfg[k] for k in keys},
        'projection_sha256_by_module':collector.projection_hashes,
        'layers':[asdict(s) for s in collector.specs.values()],
        'representation':'left @ right.T; projected input is rows',
        'loss_reduction':'mean of current assistant target tokens',
        'loss_contract':prep['loss_contract'],
        'turns_ledger_sha256':prep['artifacts']['turns.jsonl']['sha256'],
        'input_tokens_sha256':prep['artifacts']['rows.arrow']['sha256'],
        'attention':implementation,
        'torch_version':str(torch.__version__),
        'projection_compute':'float32',
        'factorization':'LoRIF block power, 8 iterations; BF16 storage',
    }


def probe_overlap(dense, low_rank, tasks):
    # Surrogate gradient-dot ranking under compression, using held-out training turns as queries.
    exact = torch.stack(dense)
    approximate = torch.stack(low_rank)
    split = max(1, len(tasks)//5)
    reference = exact[:split] @ exact[split:].T
    compressed = approximate[:split] @ approximate[split:].T
    rows = []
    for i in range(split):
        mask = torch.tensor([t!=tasks[i] for t in tasks[split:]])
        n = min(10, int(mask.sum()))
        if n < 3:
            continue
        a,b = reference[i,mask], compressed[i,mask]
        for direction in (1,-1):
            truth = set((a*direction).topk(n).indices.tolist())
            guess = set((b*direction).topk(n).indices.tolist())
            rows.append(len(truth & guess)/n)
    return float(np.median(rows)) if rows else 0.0


def pilot(model, collector, rows, impl):
    name = 'pilot'
    dest = run_path(name)
    spec_names = list(collector.specs)
    collector.check = {next(n for n in spec_names if n.endswith('.'+suffix)) for suffix in cfg['projection_factors']}
    short = min(rows.turns, key=lambda t: t['end'])
    # Take a small real slice so the explicit full-weight reference is cheap.
    ids, start = next(rows.windows(short))
    left = max(0, start-128)
    ids = ids[left:start+64]
    start -= left
    input_ids = torch.tensor(ids, device='cuda')[None]
    model.eval()
    with torch.no_grad():
        a = loss_for(model,input_ids[0].tolist(),start,len(ids)-start)
        labels = input_ids.clone()
        labels[:,:start] = -100
        b = model(input_ids=input_ids,labels=labels,use_cache=False).loss
    model.train()
    ce_delta = float((a-b).abs())
    assert ce_delta < .005, ce_delta
    collect(model, collector, [(ids,start)], len(ids)-start)
    errors = dict(collector.errors)
    assert set(errors)==collector.check and max(errors.values())<.001, errors
    collector.check.clear()
    # Deterministic length-stratified sample, randomly mixed to avoid correlated head/tail turns.
    ordered = sorted(rows.turns,key=lambda t:t['end']-t['left'])
    count = min(cfg['pilot_turns'],len(ordered))
    rng = np.random.default_rng(1202)
    edges = np.linspace(0,len(ordered),count+1,dtype=int)
    sample = [ordered[int(rng.integers(a,b))] for a,b in zip(edges[:-1],edges[1:])]
    rng.shuffle(sample)
    ranks = cfg['pilot_candidate_ranks']
    dense = []
    approximations = {r:[] for r in ranks}
    timings, energy = [],defaultdict(list)
    for i, turn in enumerate(sample):
        then = time.monotonic()
        loss, tokens = collect(model, collector, rows.windows(turn), turn['end']-turn['start'])
        base = torch.cat([collector.gradients[n].reshape(-1) for n in spec_names]).cpu()
        seconds_model = time.monotonic()-then
        dense.append(base)
        seconds_factor={}
        for rank in ranks:
            before = time.monotonic()
            fs = collector.factors(rank)
            approx = torch.cat([(fs[n][0].float() @ fs[n][1].float().T).reshape(-1) for n in spec_names])
            approximations[rank].append(approx)
            denom = float(base.square().sum())
            energy[rank].append(1.-float((base-approx).square().sum())/max(denom,1e-20))
            seconds_factor[rank]=time.monotonic()-before
        timings.append({'index':turn['index'],'nll':loss,'tokens':tokens,'forward_backward_seconds':seconds_model,
                        'factor_proxy_seconds':seconds_factor})
        progress(name,i+1,count,'numerical_and_rank_pilot',index=turn['index'])
        print(f'PILOT {i+1}/{count} prefix_tokens={tokens} backward_seconds={seconds_model:.3f}',flush=True)
    scores={r:probe_overlap(dense,approximations[r],[t.get('task') for t in sample]) for r in ranks}
    prefer = cfg['preferred_storage_rank']
    rank = prefer
    if scores[prefer] < .60:
        rank = next((r for r in ranks if r>prefer and scores[r]>=.60),
                    max((r for r in ranks if r>=prefer),key=scores.get))
    secs = sum(t['forward_backward_seconds']+t['factor_proxy_seconds'][rank] for t in timings)
    factor_bytes = sum(2*rank*sum(s.projected_shape) for s in collector.specs.values())*len(rows.turns)
    result = {'metrics':{'pilot_turns':count,'storage_rank':rank,'gradient_dot_top10_overlap':scores[rank],
                        'max_explicit_gradient_relative_error':max(errors.values()),'masked_loss_abs_error':ce_delta,
                        'estimated_factor_GiB':factor_bytes/(2**30),'pilot_examples_per_second_conservative':count/secs},
              'projection':metadata(collector, impl),'factor_bytes':factor_bytes,
              'all_rank_dot_overlap':scores,'median_retained_frobenius_energy':{r:float(np.median(v)) for r,v in energy.items()},
              'proxy_scope':'Out-of-turn within-corpus dot ranking, no audit query or preconditioner yet',
              'explicit_projection_relative_errors':errors,'timings':timings}
    finish(name,result)


def index(model, collector, rows, impl, name, partition, workers):
    dest = run_path(name)
    index_dir = run_path('index') / 'factors'
    index_dir.mkdir(exist_ok=True)
    pilot_result = get(run_path('pilot') / 'result.json')
    meta = metadata(collector, impl)
    assert all(meta[k]==pilot_result['projection'][k] for k in meta), 'Pilot and production contracts differ'
    rank = int(pilot_result['metrics']['storage_rank'])
    spec_names = list(collector.specs)
    size = cfg['shard_size']
    jobs = [(i, start, min(start+size,len(rows.turns))) for i,start in enumerate(range(0,len(rows.turns),size))
            if i % workers == partition]
    total = sum(end-start for _,start,end in jobs)
    processed = 0
    for i,start,end in jobs:
        file = index_dir / f'shard-{i:06d}.safetensors'
        record = index_dir / f'shard-{i:06d}.json'
        with (index_dir / f'shard-{i:06d}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if record.exists():
                r=get(record)
                assert (r['start'],r['end']) == (start,end) and file.stat().st_size==r['bytes']
                processed += end-start
                progress(name,processed,total,'resume_verified_shards')
                continue
            then=time.monotonic()
            keys={n:f'L{idx:03d}' for idx,n in enumerate(spec_names)}
            buffer={}
            finite=True
            tokens=0
            nll=[]
            for j,turn in enumerate(rows.turns[start:end]):
                assert turn['index']==start+j
                loss,length=collect(model,collector,rows.windows(turn),turn['end']-turn['start'])
                values=collector.factors(rank)
                for n,(a,b) in values.items():
                    k=keys[n]
                    for label,tensor in [('left',a),('right',b)]:
                        key=f'{k}.{label}'
                        if key not in buffer:
                            buffer[key]=torch.empty((end-start,*tensor.shape),dtype=tensor.dtype)
                        buffer[key][j].copy_(tensor)
                tokens+=length
                nll.append(loss)
                if (j+1)%16==0:
                    progress(name,processed+j+1,total,'project_gradient',approx_done=True,committed=processed,shard=i)
                    print(f'INDEX part={partition} shard={i} in_shard={j+1}/{end-start} prefix_tokens={tokens}',flush=True)
            for t in buffer.values():
                if not torch.isfinite(t.float()).all():
                    finite=False
                    break
            if not finite:
                raise ValueError(f'Nonfinite factors in shard {i}')
            tmp = file.with_suffix('.partial')
            save_file(buffer,str(tmp),metadata={'start':str(start),'end':str(end),'rank':str(rank),
                                          'turns_ledger_sha256':meta['turns_ledger_sha256']})
            with safe_open(tmp, framework='pt') as reader:
                assert set(reader.keys()) == set(buffer)
                assert reader.metadata()['turns_ledger_sha256'] == meta['turns_ledger_sha256']
                assert all(tuple(reader.get_slice(k).get_shape()) == tuple(tensor.shape)
                           for k,tensor in buffer.items())
            digest=sha(tmp)
            os.replace(tmp,file)
            put(record,dict(index=i,start=start,end=end,rank=rank,bytes=file.stat().st_size,
                            sha256=digest,seconds=time.monotonic()-then,prefix_tokens=tokens,mean_nll=float(np.mean(nll))))
            processed += end-start
            progress(name,processed,total,'committed_shard',committed=processed,shard=i)
    finish(name,{'metrics':{'indexed_turns':processed,'shards':len(jobs)},'contract':meta})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage')
    parser.add_argument('--partition',type=int)
    parser.add_argument('--workers',type=int)
    args=parser.parse_args()
    name=args.stage
    state(name,'running','model_load')
    torch.set_num_threads(4)
    torch.manual_seed(cfg['projection_seed'])
    torch.backends.cuda.matmul.allow_tf32=False
    rows=Rows()
    model,impl=model_and_attention()
    col=Collector(model)
    print('COLLECT_READY',name,impl,len(rows.turns),len(col.specs),flush=True)
    state(name,'running','numerical_and_rank_pilot' if name=='pilot' else 'project_gradient')
    if name=='pilot':
        pilot(model,col,rows,impl)
    else:
        index(model,col,rows,impl,name,args.partition,args.workers)


if __name__=='__main__':
    main()
