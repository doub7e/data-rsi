"""Recompute the frozen completion audit queries on the full B300 trajectory index."""
import os

# Bootstrap the pinned LoRIF projection, collectors and Flash SDPA kernel
# exactly as in the B300 index.
from trajectory_b300_pilot import TrajectoryCollector, windows, project, probe_head

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

from attribution_compat import require_attribution_compatibility,require_cuda_profile
from common import ROOT,finish,get,progress,put,run_path,sha,state
from lorif.factors import Factors
from tbv2_attribution import candidate_examples,score,SETUP

RUN='tbv2-completion-b300-attribution'
DEST=run_path(RUN)
INDEX=run_path('trajectory-index')/'factors'
CONFIG_PATH=ROOT/'configs/trajectory-index.json'
CFG=get(CONFIG_PATH)
PROFILE=CFG['profile_id']
DEVICE='cuda:0'


def methods():
    result=[]
    for name,stage in [('mean','tbv2-completion-mean-attribution'),
                       ('paired','tbv2-completion-attribution')]:
        source=run_path(stage)
        assert (source/'complete.json').exists()
        plan=get(source/'query-plan.json')
        parsed=get(source/'query-tokens.json')
        digest=sha(source/'query-plan.json')
        assert parsed['query_plan_sha256']==digest
        assert get(source/'query-runtime.json')['identity']['profile_id']=='turn-h200'
        assert [q['id'] for q in parsed['queries']]==[q['id'] for q in plan['queries']]
        result.append({'id':name,'source_run':stage,'source_plan_sha256':digest,'plan':plan,
                       'token_file_sha256':sha(source/'query-tokens.json'),'tokens':parsed['queries']})
    return result


def gradients(sources,manifest):
    cache=DEST/'query-gradients.safetensors'
    proof=DEST/'query-runtime.json'
    identity=require_cuda_profile(PROFILE)
    frozen=[{k:x[k] for k in ('id','source_run','source_plan_sha256','token_file_sha256')} for x in sources]
    if cache.exists() and proof.exists():
        doc=get(proof)
        require_attribution_compatibility(manifest['metadata'],doc['identity'])
        if doc['sources']==frozen and sha(cache)==doc['gradient_file_sha256']:
            return load_file(cache,device=DEVICE),doc['names']
    state(RUN,'running','b300_query_gradients')
    assets=get(run_path('assets')/'result.json')
    model=AutoModelForCausalLM.from_pretrained(ROOT/assets['model_path'],dtype=torch.bfloat16,
        local_files_only=True,attn_implementation='sdpa').to(DEVICE)
    model.requires_grad_(False)
    model.enable_input_require_grads()
    model.config.use_cache=False
    model.gradient_checkpointing_disable()
    model.eval()
    assert not model.is_gradient_checkpointing and model.config.attention_dropout==0
    collector=TrajectoryCollector(model)
    identity.update(model_revision=assets['model_revision'],projection_sha256_by_module=collector.projection_hashes)
    require_attribution_compatibility(manifest['metadata'],identity)
    print('B300_QUERY_READY',identity['gpu_name'],probe_head(model),flush=True)
    total=sum(len(x['tokens']) for x in sources)
    tokens_done=0
    names=[]
    values={layer['name']:[] for layer in manifest['layers']}
    metrics=[]
    for m in sources:
        for q in m['tokens']:
            key=m['id']+'/'+q['id']
            ids=q['ids']
            a,b=q['target_start'],q['target_end']
            assert 0<a<b==len(ids)
            inputs=[(ids[l:r],spans) for l,r,spans in windows([(a,b)],CFG['window_limit'])]
            loss,count=project(model,collector,inputs)
            assert np.isfinite(loss) and count==b-a
            for layer in values:
                g=collector.gradients[layer]
                assert torch.isfinite(g).all()
                values[layer].append(g.detach().float().cpu())
            names.append(key)
            metrics.append({'id':key,'nll':loss,'target_tokens':count,
                            'replay_tokens':sum(len(row) for row,_ in inputs)})
            tokens_done+=1
            progress(RUN,tokens_done,total,'b300_query_gradients')
            print('B300_QUERY',key,loss,count,flush=True)
    for handle in collector.handles:
        handle.remove()
    del model,collector
    tensors={k:torch.stack(v).contiguous() for k,v in values.items()}
    partial=cache.with_suffix('.partial')
    save_file(tensors,str(partial))
    os.replace(partial,cache)
    put(proof,{'identity':identity,'sources':frozen,'names':names,'queries':metrics,
               'gradient_file_sha256':sha(cache)})
    return {k:v.to(DEVICE) for k,v in tensors.items()},names


@torch.no_grad()
def load_factors(manifest, *, run=RUN):
    state(run,'running','b300_verify_and_load_trajectory_shards')
    total=manifest['num_examples']
    config_sha=sha(CONFIG_PATH)
    assert total==CFG['corpus_rows'] and manifest['metadata']['index_config_sha256']==config_sha
    layers=manifest['layers']
    data={}
    for l in layers:
        dims=l['projected_input_dim'],l['projected_output_dim']
        rank=l['factor_rank']
        data[l['name']]=Factors(*(torch.empty((total,d,rank),device=DEVICE,dtype=torch.bfloat16) for d in dims))
    pos=0
    ledger={}
    for i,s in enumerate(manifest['shards']):
        start,end=s['start'],s['end']
        path=INDEX/s['file']
        assert s['index']==i and pos==start<end and s['config_sha256']==config_sha
        assert path.stat().st_size==s['bytes'] and sha(path)==s['sha256']
        with safe_open(path,framework='pt') as f:
            meta=f.metadata()
            assert meta['profile_id']==PROFILE and meta['config_sha256']==config_sha
            assert (int(meta['start']),int(meta['end']))==(start,end)
            for l in layers:
                x=data[l['name']]
                for side in ('left','right'):
                    target=getattr(x,side)[start:end]
                    source=f.get_tensor(l['key']+'.'+side)
                    assert source.shape==target.shape and source.dtype==target.dtype
                    target.copy_(source)
        row=get(path.with_suffix('.json'))
        assert row['sha256']==s['sha256'] and len(row['records'])==end-start
        for j,item in enumerate(row['records'],start):
            assert item['row']==j
            ledger[j]={'index':j,'row':j,'message_index':None,'left':0,'end':item['replay_tokens'],
                       'start':item['replay_tokens']-item['target_tokens']}
        pos=end
        if (i+1)%8==0 or i+1==len(manifest['shards']):
            progress(run,i+1,len(manifest['shards']),'b300_verify_and_load_trajectory_shards',
                     indexed_trajectories=end)
    assert pos==total and set(ledger)==set(range(total))
    return data,ledger


def main():
    torch.set_num_threads(4)
    torch.manual_seed(CFG.get('projection_seed',42))
    torch.backends.cuda.matmul.allow_tf32=False
    require_cuda_profile(PROFILE)
    sources=methods()
    manifest=get(INDEX/'manifest.json')
    queries,names=gradients(sources,manifest)
    factors,ledger=load_factors(manifest)
    ids=list(range(manifest['num_examples']))
    values,stats=score(queries,factors,ids,manifest['layers'],run=RUN,index_unit='trajectory')
    original=names[:]
    review_names=[]
    for m in sources:
        for contrast in m['plan'].get('contrasts',[]):
            name=m['id']+'/'+contrast['id']
            coeff=np.array([contrast['weights'].get(k.split('/',1)[1],0)
                            if k.startswith(m['id']+'/') else 0 for k in original])
            for key,x in values.items():
                values[key]=np.concatenate((x,(coeff@x[:len(original)])[None]),axis=0)
            names.append(name)
            review_names.append(name)
        review_names.extend(m['id']+'/'+q['id'] for q in m['plan']['queries']
                            if q.get('judgment')=='verified_completion')
    np.savez_compressed(DEST/'scores.npz',trajectory_index=ids,query_id=names,**values)
    put(DEST/'curvature-summary.json',{'source':'full B300 individual trajectories',
        'options':SETUP['curvature'],'exact_trajectory_examples':len(ids),'layers':stats})
    subset=[names.index(k) for k in review_names]
    candidate_examples({k:v[subset] for k,v in values.items()},ids,[{'id':k} for k in review_names],
                       ledger=ledger,dest=DEST)
    finish(RUN,{'metrics':{'queries':len(original),'contrasts':len(names)-len(original),
                           'curvature_trajectories':len(ids),'projected_layers':len(manifest['layers'])},
                'source_runs':[x['source_run'] for x in sources],
                'review_queries':review_names,'raw_scores':'scores.npz','qualitative_review_status':'pending'})


if __name__=='__main__':
    main()
