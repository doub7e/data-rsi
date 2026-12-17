"""Replay selected assistant turns and score official LoRIF curvature on H200."""
import json
import os

import numpy as np
import pyarrow.parquet as pq
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
from transformers import AutoTokenizer

from attribution_compat import require_cuda_profile, require_attribution_compatibility
from collect import Collector, collect, model_and_attention
from common import CONFIG, ROOT, finish, get, progress, put, run_path, sha, state
from lorif.curvature import fit_curvature
from lorif.factors import Factors

SETUP = get(ROOT / os.environ.get('TBV2_AUDIT_CONFIG', 'configs/tbv2-turn-audit.json'))
RUN = f"{SETUP.get('run_prefix', 'tbv2-turn')}-attribution"
DEST = run_path(RUN)
PROFILE = SETUP['h200_profile']
INDEX = run_path('index')/'factors'
DEVICE = 'cuda:0'
META_FIELDS = ('task', 'trial_name', 'episode', 'run_id')


def index_snapshot():
    shard_manifest = []
    ids = []
    for marker in sorted(INDEX.glob('shard-*.json')):
        row = get(marker)
        path = marker.with_suffix('.safetensors')
        if (row['start'] // CONFIG['shard_size'] != row['index']
                or marker.stem != f"shard-{row['index']:06d}"
                or path.stat().st_size != row['bytes']
                or (ids and row['start'] <= ids[-1])):
            raise ValueError(f'Malformed retained commit {marker}')
        shard_manifest.append({**row,'file':path.name})
        ids.extend(range(row['start'],row['end']))
    expected = get(run_path('index')/'attribution-identity.json')['coverage']['committed_turns']
    if len(ids) != expected:
        raise ValueError(f'Coverage changed: {len(ids)} != {expected}')
    put(DEST/'index-snapshot.json',{'shards':shard_manifest,'examples':len(ids)})
    return shard_manifest,ids


def build_query_gradients(plan, index_identity, layers):
    from llamafactory.data.template import get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments
    from prepare_turns import encode

    recorded = DEST/'query-runtime.json'
    tensor_file = DEST/'query-gradients.safetensors'
    if recorded.exists() and tensor_file.exists():
        runtime = get(recorded)
        if runtime['query_plan_sha256'] == sha(DEST/'query-plan.json'):
            require_attribution_compatibility(index_identity,runtime['identity'])
            if sha(tensor_file) == runtime['gradient_file_sha256']:
                return load_file(tensor_file,device=DEVICE),runtime

    state(RUN,'running','query_gradients')
    identity = require_cuda_profile(PROFILE)
    model,attention = model_and_attention()
    if attention != 'flash_attention_2':
        raise ValueError(f'H200 turn query requires FlashAttention2, found {attention}')
    collector = Collector(model)
    identity.update(model_revision=CONFIG['model_revision'],
                    projection_sha256_by_module=collector.projection_hashes)
    require_attribution_compatibility(index_identity,identity)
    assets = get(run_path('assets')/'result.json')
    tok = AutoTokenizer.from_pretrained(ROOT/assets['model_path'],local_files_only=True)
    tpl = get_template_and_fix_tokenizer(tok,DataArguments(template='qwen3_nothink'))
    source = (ROOT/plan['episodes_path']).resolve()
    source.relative_to(ROOT)
    assert sha(source) == plan['episodes_sha256']
    episodes = {(r['repeat'],r['source']):r for r in get(source)['episodes']}
    query_rows = []
    token_rows = []
    by_layer = {layer['name']:[] for layer in layers}
    cap = CONFIG['sequence_limit']
    for i,q in enumerate(plan['queries']):
        ep = episodes[q['repeat'],q['source']]
        j = q['message_index']
        assert sha(ROOT/ep['source']) == ep['source_sha256']
        assert ep['reward'] == q['verifier_reward'] and ep['conversations'][j]['role']=='assistant'
        mapping = next(a for a in ep['assistant_messages'] if a['message_index']==j)
        if mapping['copied_context'] is True:
            raise ValueError(f"Query {q['id']} is a copied turn")
        prefix = ep['conversations'][:j+1]
        ids,spans,how = encode(tok,tpl,prefix)
        origin,start,end = spans[-1]
        if origin != j or how != 'qwen3_nothink':
            raise ValueError(f"Query {q['id']} could not be rendered with the H200 training template")
        token_rows.append({'id':q['id'],'ids':ids[:end],'target_start':start,'target_end':end})
        windows = []
        for a in range(start,end,cap-1):
            b = min(a+cap-1,end)
            left = max(0,b-cap)
            windows.append((ids[left:b],a-left))
        loss,replayed = collect(model,collector,windows,end-start)
        for layer in layers:
            matrix = collector.gradients[layer['name']].detach().float()
            if not torch.isfinite(matrix).all():
                raise ValueError(f"Nonfinite query gradient for {q['id']} / {layer['name']}")
            by_layer[layer['name']].append(matrix.cpu())
        query_rows.append({**q,'nll':loss,'target_tokens':end-start,'replay_tokens':replayed,
                           'window_count':len(windows),'template':how,
                           'source_sha256':ep['source_sha256'],
                           'step_id':mapping.get('step_id')})
        progress(RUN,i+1,len(plan['queries']),'query_gradients')
        print('QUERY',q['id'],end-start,replayed,loss,flush=True)
    for hook in collector.handles:
        hook.remove()
    del model,collector
    torch.cuda.empty_cache()
    tensors = {name:torch.stack(groups).contiguous() for name,groups in by_layer.items()}
    partial = tensor_file.with_suffix('.partial')
    save_file(tensors,str(partial))
    os.replace(partial,tensor_file)
    runtime = {'identity':identity,'attention':attention,'query_plan_sha256':sha(DEST/'query-plan.json'),
               'gradient_file_sha256':sha(tensor_file),'queries':query_rows}
    put(DEST/'query-tokens.json', {'query_plan_sha256':runtime['query_plan_sha256'], 'queries':token_rows})
    put(recorded,runtime)
    return {k:v.to(DEVICE) for k,v in tensors.items()},runtime


@torch.no_grad()
def stage_factors(shards,layers,total,ledger_sha):
    state(RUN,'running','verified_factor_shard_load')
    factors = {}
    for layer in layers:
        a,b = layer['projected_input_dim'],layer['projected_output_dim']
        factors[layer['name']] = Factors(
            torch.empty((total,a,4),device=DEVICE,dtype=torch.bfloat16),
            torch.empty((total,b,4),device=DEVICE,dtype=torch.bfloat16))
    offset = 0
    for k,row in enumerate(shards):
        path = INDEX/row['file']
        if sha(path) != row['sha256']:
            raise ValueError(f'Bad retained shard checksum at {path}')
        n = row['end']-row['start']
        with safe_open(path,framework='pt') as reader:
            meta = reader.metadata()
            if (meta['turns_ledger_sha256'] != ledger_sha or int(meta['rank']) != 4
                    or [int(meta['start']),int(meta['end'])] != [row['start'],row['end']]):
                raise ValueError(f'Shard identity mismatch at {path}')
            for i,layer in enumerate(layers):
                f = factors[layer['name']]
                a = reader.get_tensor(f'L{i:03d}.left')
                b = reader.get_tensor(f'L{i:03d}.right')
                assert a.dtype == b.dtype == torch.bfloat16
                assert a.shape == f.left[offset:offset+n].shape and b.shape == f.right[offset:offset+n].shape
                f.left[offset:offset+n].copy_(a)
                f.right[offset:offset+n].copy_(b)
        offset += n
        if (k+1)%8==0 or k+1==len(shards):
            progress(RUN,k+1,len(shards),'verified_factor_shard_load',indexed_turns=offset)
            print('SHARD_LOAD',k+1,len(shards),offset,flush=True)
    return factors


@torch.no_grad()
def score(queries, factors, ids, layers, *, run=RUN, index_unit='turn', curvature_options=None):
    stage = f'fit_{index_unit}_curvature_and_score'
    state(run,'running',stage)
    options = SETUP['curvature'] if curvature_options is None else curvature_options
    first = next(iter(queries.values()))
    total = len(ids)
    scores = {k:torch.zeros((first.shape[0],total),device=DEVICE,dtype=torch.float64)
              for k in ('lorif','double_damping','dot')}
    stats = []
    for i,layer in enumerate(layers):
        name = layer['name']
        f = factors.pop(name)

        def batches():
            for lo in range(0,total,4096):
                yield Factors(f.left[lo:lo+4096],f.right[lo:lo+4096])

        curv = fit_curvature(batches,f.shape,num_examples=total,
            rank=options['rank'],oversample=options['oversample'],
            num_power_iterations=options['num_power_iterations'],
            damping_multiplier=options['damping_multiplier'],mode=options['mode'],
            seed=options['seed'],device=DEVICE,dtype=torch.float32)
        q = queries[name].flatten(1)
        qv = q @ curv.right_vectors
        residual = q - qv @ curv.right_vectors.T

        def precondition(multiplier):
            damping = multiplier * curv.damping
            return (residual/(curv.tail_variance+damping)
                    + (qv/(curv.singular_values.square()+damping)) @ curv.right_vectors.T)

        matrix = torch.cat([precondition(1),precondition(2),q])
        for lo,part in enumerate(batches()):
            train = part.to(dtype=torch.float32).dense().flatten(1)
            dots = matrix @ train.T
            end = lo * 4096 + part.batch_size
            for method,arr in zip(scores,dots.chunk(3)):
                scores[method][:,lo*4096:end].add_(arr.double())
        stats.append({'layer':name,'rank':curv.rank,'dimension':q.shape[1],
            'curvature_trace':curv.spectrum_trace,'damping':curv.damping,
            'tail_variance':curv.tail_variance,
            'top_energy_fraction':float(curv.singular_values.square().sum()/curv.spectrum_trace)})
        if (i+1)%4==0 or i+1==len(layers):
            progress(run,i+1,len(layers),stage,indexed_examples=total)
            print('CURVATURE',i+1,len(layers),flush=True)
    if any(not x.isfinite().all() for x in scores.values()):
        raise ValueError('Nonfinite attribution scores')
    return {k:x.cpu().numpy() for k,x in scores.items()},stats


def candidate_examples(scores,ids,queries,*,ledger=None,dest=DEST):
    if ledger is None:
        with (run_path('prepare')/'turns.jsonl').open() as f:
            ledger = {}
            selected_ids = set(ids)
            for line in f:
                row = json.loads(line)
                if row['index'] in selected_ids:
                    ledger[row['index']] = row
                if len(ledger) == len(ids):
                    break
    assert len(ledger) == len(ids)
    rng = np.random.default_rng(SETUP['curvature']['seed'])
    shortlisted = []
    contrasts = {q['id']:scores['lorif'][j] for j,q in enumerate(queries)}
    for name,data in contrasts.items():
        unique = set()
        extreme = set()
        for label,order in [('positive',np.argsort(-data)),('negative',np.argsort(data))]:
            unique.clear()
            for ix in order:
                if (label=='positive' and data[ix]<=0) or (label=='negative' and data[ix]>=0):
                    break
                row = ledger[ids[ix]]
                if row['row'] not in unique:
                    unique.add(row['row'])
                    extreme.add(row['row'])
                    shortlisted.append((name,label,len(unique),row,float(data[ix])))
                if len(unique)==12:
                    break
        tails = [r for query,label,_,r,_ in shortlisted if query==name and label!='random']
        pool = [i for i,tid in enumerate(ids) if ledger[tid]['row'] not in extreme]
        for rank,reference in enumerate(rng.choice(len(tails),size=min(8,len(tails)),replace=False),1):
            target = tails[reference]
            prefix_tokens = max(target['end']-target['left'],1)
            target_tokens = target['end']-target['start']
            def distance(idx):
                row = ledger[ids[idx]]
                return (abs(np.log((row['end']-row['left'])/prefix_tokens))
                        + abs(np.log((row['end']-row['start'])/target_tokens)))
            matches = sorted(pool,key=distance)[:100]
            j = rng.choice(matches)
            row = ledger[ids[j]]
            pool = [k for k in pool if ledger[ids[k]]['row'] != row['row']]
            shortlisted.append((name,'random',rank,row,float(data[j])))

    wanted = {r['row'] for _,_,_,r,_ in shortlisted}
    original = {}
    offset = 0
    for file in get(run_path('assets')/'result.json')['dataset_files']:
        source = pq.ParquetFile(ROOT/file['path'])
        columns = ['conversations',*[k for k in META_FIELDS if k in source.schema_arrow.names]]
        for group in range(source.num_row_groups):
            count = source.metadata.row_group(group).num_rows
            picks = sorted(i for i in wanted if offset <= i < offset+count)
            if picks:
                data = source.read_row_group(group,columns=columns)
                for i in picks:
                    original[i] = data.slice(i-offset,1).to_pylist()[0]
            offset += count
    assert set(original) == wanted

    data_path = dest/'data'/'train.jsonl'
    data_path.parent.mkdir(exist_ok=True)
    partial = data_path.with_suffix('.partial')
    metadata = []
    with partial.open('w') as f:
        for row_idx,(name,tail,rank,row,value) in enumerate(shortlisted):
            info = {'query':name,'score_tail':tail,'rank':rank,'score':value,
                    'turn_index':row['index'],'published_row':row['row'],
                    'task':row.get('task') or original[row['row']].get('task'),
                    'target_message_index':row['message_index'],'board_sample_index':row_idx}
            conv = original[row['row']]['conversations']
            if row['message_index'] is not None:
                assert conv[row['message_index']]['role']=='assistant'
                conv = conv[:row['message_index']+1]
            else:
                info.pop('turn_index')
                info['trajectory_index'] = row['index']
            metadata.append(info)
            f.write(json.dumps({**info,'conversations':conv},ensure_ascii=False)+'\n')
    os.replace(partial,data_path)
    put(dest/'candidate-manifest.json',{'examples':metadata})


def main():
    torch.set_num_threads(4)
    torch.manual_seed(CONFIG['projection_seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    require_cuda_profile(PROFILE)
    plan = get(DEST/'query-plan.json')
    pilot = get(run_path('pilot')/'result.json')['projection']
    index_identity = get(run_path('index')/'attribution-identity.json')['identity']
    layers = pilot['layers']
    shards,ids = index_snapshot()
    queries,runtime = build_query_gradients(plan,index_identity,layers)
    count = len(runtime['queries'])
    gram = torch.zeros((count,count),device=DEVICE,dtype=torch.float64)
    for layer in queries.values():
        flat = layer.reshape(count,-1).double()
        gram.add_(flat @ flat.T)
    norms = gram.diag().clamp_min(0).sqrt()
    den = norms[:,None] * norms[None,:]
    cosines = torch.where(den>0,gram/den,torch.zeros_like(gram))
    put(DEST/'query-geometry.json',{'query_ids':[q['id'] for q in runtime['queries']],
        'projected_l2_norms':norms.tolist(),'projected_cosines':cosines.tolist()})
    factors = stage_factors(shards,layers,len(ids),pilot['turns_ledger_sha256'])
    values,stats = score(queries,factors,ids,layers)
    names = [q['id'] for q in runtime['queries']]
    for contrast in plan.get('contrasts',[]):
        coefficients = np.asarray([contrast['weights'].get(n,0) for n in names[:len(runtime['queries'])]])
        for k,x in values.items():
            values[k] = np.concatenate([x,(coefficients@x[:len(runtime['queries'])])[None]],axis=0)
        names.append(contrast['id'])
    np.savez_compressed(DEST/'scores.npz',turn_index=ids,query_id=names,**values)
    put(DEST/'curvature-summary.json',{'source':'retained individual assistant turns',
        'options':SETUP['curvature'],'exact_turn_examples':len(ids),'layers':stats})
    summaries = {}
    for j,name in enumerate(names):
        a,b,c = (values[k][j] for k in ('lorif','double_damping','dot'))
        overlaps = {}
        for tail,sign in [('positive',1),('negative',-1)]:
            top = lambda x: set(np.argsort(-sign*x)[:20])
            overlaps[tail] = {'damping_top20_overlap':len(top(a)&top(b)),
                              'dot_top20_overlap':len(top(a)&top(c))}
        summaries[name] = {'top20_overlap':overlaps,'positive_count':int((a>0).sum()),
                           'negative_count':int((a<0).sum())}
    candidate_examples(values,ids,[{'id':name} for name in names])
    finish(RUN,{'metrics':{'queries':len(runtime['queries']),'contrasts':len(names)-len(runtime['queries']),
                           'curvature_turns':len(ids),'projected_layers':len(layers)},
                'queries':runtime['queries'],'rank_checks':summaries,
                'score_sign':'positive estimates a reduction of current-target NLL under upweighting',
                'raw_scores':'scores.npz','qualitative_review_status':'pending'})


if __name__ == '__main__':
    main()
