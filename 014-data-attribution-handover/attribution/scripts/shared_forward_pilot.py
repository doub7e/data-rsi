"""Measure separate prefix replay and shared forward on matched assistant turns."""
from collections import defaultdict
import gc
import statistics
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from collect import Collector, Rows, collect, model_and_attention
from common import CONFIG, finish, get, progress, put, run_path, state

RUN = sys.argv[1] if len(sys.argv) > 1 else 'shared-forward-pilot'
MIB = 1024**2
BANDS = [(1024,4096),(4096,8192),(8192,16384),(16384,24576),(24576,32768),(32768,40961)]


def groups(rows):
    by_row = defaultdict(list)
    for turn in rows.turns:
        by_row[turn['row']].append(turn)
    candidates = {band: [] for band in BANDS}
    for sequence in by_row.values():
        for begin in range(0, len(sequence)-3, 4):
            sample = sequence[begin:begin+4]
            if any(turn['left'] != 0 for turn in sample):
                continue
            length = sample[-1]['end']
            for band in BANDS:
                if band[0] <= length < band[1]:
                    inflation = 4 * length / sum(t['end'] for t in sample)
                    candidates[band].append((inflation, sample))
                    break
    used = set()
    selected = []
    for band in BANDS:
        eligible = sorted((x for x in candidates[band] if x[1][0]['row'] not in used),
                          key=lambda x: (x[0], x[1][0]['index']))
        # For each band, center on median suffix overhead in the eligible corpus.
        assert eligible, band
        _, sample = eligible[len(eligible)//2]
        used.add(sample[0]['row'])
        selected.append((band, sample))
    return selected


def snapshot(collector):
    assert set(collector.gradients) == set(collector.specs)
    vector = torch.cat([collector.gradients[n].reshape(-1) for n in collector.specs])
    # Include factorization and CPU offload in the timing on both paths.
    collector.factors(4)
    return vector.cpu()


def use_checkpoint(model, enabled):
    if enabled:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':True})
    else:
        model.gradient_checkpointing_disable()


def separate(model, collector, rows, group, checkpointed):
    use_checkpoint(model, checkpointed)
    artifacts = []
    for turn in group:
        loss, _ = collect(model, collector, rows.windows(turn), turn['end']-turn['start'])
        artifacts.append((loss,snapshot(collector)))
    return artifacts


def one_shared_block(model, collector, rows, block):
    last_window, _ = next(rows.windows(block[-1]))
    assert len(last_window) == block[-1]['end']
    ids = torch.tensor(last_window, device='cuda', dtype=torch.long)[None]
    hidden = model.model(input_ids=ids,use_cache=False).last_hidden_state[0]
    artifacts = []

    def ce(h, targets):
        return F.cross_entropy(model.lm_head(h).float(),targets,reduction='sum')

    for i,turn in enumerate(block):
        collector.gradients.clear()
        start,end = turn['start'],turn['end']
        predictors = hidden[start-1:end-1]
        labels = ids[0,start:end]
        losses = []
        for h,targets in zip(predictors.split(256),labels.split(256)):
            losses.append(checkpoint(ce,h,targets,use_reentrant=True) if labels.numel()>256
                          else ce(h,targets))
        loss = torch.stack(losses).sum() / labels.numel()
        loss.backward(retain_graph=i != len(block)-1)
        artifacts.append((float(loss.detach()),snapshot(collector)))
    collector.gradients.clear()
    return artifacts


def shared(model, collector, rows, group, width):
    use_checkpoint(model, False)
    artifacts = []
    # Each call's tensor views and hooks leave scope before the next block loads.
    for offset in range(0, len(group), width):
        artifacts.extend(one_shared_block(model,collector,rows,group[offset:offset+width]))
    return artifacts


def measure(fn, collector):
    collector.gradients.clear()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    output = None
    failure = None
    try:
        output = fn()
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError as error:
        failure = str(error).split('\n')[0]
    seconds = time.perf_counter()-start
    info = {'seconds': seconds, 'peak_allocated_mib': torch.cuda.max_memory_allocated()/MIB,
            'peak_reserved_mib':torch.cuda.max_memory_reserved()/MIB}
    if failure is not None:
        info['oom'] = failure
    return info,output


def differences(ref, alt):
    comparisons = []
    for (loss_a,a),(loss_b,b) in zip(ref,alt,strict=True):
        a, b = a.double(), b.double()
        comparisons.append({'loss_abs_delta':abs(loss_a-loss_b),
              'relative_l2':float((a-b).norm()/a.norm().clamp_min(1e-20)),
              'cosine':float(F.cosine_similarity(a,b,dim=0))})
    return comparisons


def main():
    state(RUN,'running','load_model')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    rows = Rows()
    picked = groups(rows)
    put(run_path(RUN)/'cases.json', [{'band':band,'turns':[
      {k:t[k] for k in ('index','row','start','end','left')} for t in sample]} for band,sample in picked])
    model,impl = model_and_attention()
    collector = Collector(model)
    rank = get(run_path('pilot')/'result.json')['metrics']['storage_rank']
    assert rank==4
    label = torch.cuda.get_device_name()
    print('PILOT_READY',label,impl,flush=True)
    # Prime the baseline kernels using a short real turn.
    warm = picked[0][1][0]
    collect(model,collector,rows.windows(warm),warm['end']-warm['start'])
    snapshot(collector)
    records = []
    for band,sample in picked:
        case = {'band':band,'row':sample[0]['row'],'ends':[t['end'] for t in sample],
                'target_tokens':[t['end']-t['start'] for t in sample]}
        info,reference = measure(lambda:separate(model,collector,rows,sample,True),collector)
        assert reference is not None, info
        case['baseline'] = info
        options = {'shared2':lambda:shared(model,collector,rows,sample,2),
                   'shared4':lambda:shared(model,collector,rows,sample,4)}
        # Isolate the benefit of switching off checkpointing on the shorter cases.
        if band[1] <= 16384:
            options['separate_no_checkpoint'] = lambda:separate(model,collector,rows,sample,False)
        uncheckpointed = None
        if 'separate_no_checkpoint' in options:
            info,uncheckpointed = measure(options.pop('separate_no_checkpoint'),collector)
            if uncheckpointed is not None:
                info['speedup'] = case['baseline']['seconds']/info['seconds']
                info['per_turn_parity'] = differences(reference,uncheckpointed)
            case['separate_no_checkpoint'] = info
        for name,fn in options.items():
            info,output = measure(fn,collector)
            if output is not None:
                info['speedup'] = case['baseline']['seconds']/info['seconds']
                info['per_turn_parity'] = differences(reference,output)
                if uncheckpointed is not None:
                    info['speedup_vs_no_checkpoint'] = case['separate_no_checkpoint']['seconds']/info['seconds']
                    info['parity_vs_no_checkpoint'] = differences(uncheckpointed,output)
                del output
            case[name] = info
            print('CASE',band,name,info,flush=True)
        records.append(case)
        put(run_path(RUN)/'partial.json',records)
        progress(RUN,len(records),len(picked),'paired_groups')
    metrics = {'trajectory_groups':len(records),'turns_compared':sum(len(x['ends']) for x in records)}
    for name in ('shared2','shared4','separate_no_checkpoint'):
        ok = [x[name] for x in records if name in x and 'speedup' in x[name]]
        metrics[f'{name}_oom_groups']=sum(name in x and 'oom' in x[name] for x in records)
        if ok:
            metrics[f'{name}_median_matched_speedup']=statistics.median(x['speedup'] for x in ok)
            metrics[f'{name}_min_projected_cosine']=min(y['cosine'] for x in ok for y in x['per_turn_parity'])
            metrics[f'{name}_max_projected_relative_l2']=max(y['relative_l2'] for x in ok for y in x['per_turn_parity'])
    with (run_path(RUN)/'REPORT.md').open('w') as f:
        f.write('# Shared forward on H200\n\nEach row uses four adjacent turns with unchanged left boundary. Times include same rank-4 factorization and CPU offload. Each case/method is timed once after a short warmup.\n\n')
        f.write('| Longest prefix | Baseline seconds | Shared2 seconds / peak GiB | Shared4 seconds / peak GiB |\n|---:|---:|---:|---:|\n')
        for c in records:
            def show(k):
                x=c[k]
                return 'OOM' if 'oom' in x else f"{x['seconds']:.2f} / {x['peak_allocated_mib']/1024:.1f}"
            f.write(f"| {c['ends'][-1]} | {c['baseline']['seconds']:.2f} | {show('shared2')} | {show('shared4')} |\n")
        f.write('\nProjected gradient checks, baseline contrasts and exact lengths are in result.json.\n')
    finish(RUN, {'metrics':metrics,'cases':records,'gpu':label,'attention':impl,
          'scope':'Frozen checkpoint, six untruncated four-turn groups, no change to production shards',
          'projection_hashes_match_production':collector.projection_hashes==get(run_path('pilot')/'result.json')['projection']['projection_sha256_by_module']})


if __name__=='__main__':
    main()
