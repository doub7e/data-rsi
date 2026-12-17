"""Decompose the frozen hard-rejection ranking of its three unfiltered highest scoring turns."""
import os
import sys
from pathlib import Path
from common import ROOT, get, put, now, sha, state, progress, finish, run_path

RUN = 'top-readback-sides'
D = run_path(RUN)
SRC = run_path('behavior-scale-all-draws-attribution')
QUERY = 'full__hard_rejection__mean'
TOP = [5776, 1443, 1681]
JOB = 'lorif-rank3-sides-h200-1204-r2'


def register():
    if not (D/'run.json').exists():
        put(D/'run.json', {'schema_version':1,'id':RUN,'created_at':now(),'kind':'analysis','status':'planned',
          'title':'LoRIF · 全库原始前三训练 turn 的正负回复分解',
          'parameters':{'ranking':QUERY,'source':SRC.name,'unfiltered_top':TOP,'frozen_scope':'full',
                        'input_examples':'all eligible actual replies at the five frozen prompts','model_training':False},
          'sources':{'status':f'runs/{RUN}/state.json','progress':f'runs/{RUN}/progress.json','results':f'runs/{RUN}/result.json'},
          'artifacts':[{'label':'逐条回复、分数与原文','path':f'runs/{RUN}/replies.json'},
                       {'label':'任务及正负两边的分解','path':f'runs/{RUN}/sides.json'},
                       {'label':'从分数看到什么','path':f'runs/{RUN}/REPORT.md'}]})
        state(RUN,'planned','freeze_three_original_winners')
    from supervise import call,jobs
    m=get(D/'run.json');m['job']={'provider':'runai','name':JOB,'namespace':'runai-cvlab-shuli'};put(D/'run.json',m)
    argv=get(run_path('behavior-scale-equivalent-attribution')/'attempts/lorif-equivalent-h200-1203.json')['command']
    argv[argv.index('--name')+1]=JOB
    argv[-1]=str(ROOT/'scripts/run_top_readback_sides.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    if JOB not in jobs() and not (D/'complete.json').exists():
        put(D/'attempts'/f'{JOB}.json',{'at':now(),'command':argv})
        print(call(argv,90),flush=True)
        if not (D/'progress.json').exists():state(RUN,'queued','submitted',job=JOB)


def compute():
    import numpy as np
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from attribution_compat import require_cuda_profile
    from common import CONFIG
    from lorif.curvature import fit_curvature
    from lorif.factors import Factors
    import tbv2_attribution as old
    require_cuda_profile('turn-h200')
    torch.set_num_threads(4);torch.manual_seed(CONFIG['projection_seed']);torch.backends.cuda.matmul.allow_tf32=False
    old.RUN,old.DEST=RUN,D
    plan=get(SRC/'query-plan.json');scope=get(SRC/'scope-plan.json');runtime=get(SRC/'query-runtime.json')
    assert runtime['identity']['profile_id']=='turn-h200'
    assert sha(SRC/'query-plan.json')==scope['query_plan_sha256']==runtime['query_plan_sha256']
    assert sha(SRC/'query-tokens.json')==scope['token_file_sha256']==runtime['token_file_sha256']
    groups=plan['families']['hard_rejection']['contexts']
    weights=next(a['weights'] for a in scope['aggregates'] if a['id']==QUERY)
    sides={}
    for ctx,g in groups.items():
        for side in ('positive','negative'):
            for q in g[side]:
                assert q not in sides
                sides[q]=(g['task'],ctx,'failure' if side=='positive' else 'recovery')
    assert set(sides)==set(weights) and sum(x[2]=='failure' for x in sides.values())==26 and len(sides)==71
    tasks=sorted({v[0] for v in sides.values()})
    names=['overall_failure','overall_recovery','queue_failure','queue_recovery']
    names.extend(f'task:{t}:{s}' for t in tasks for s in ('failure','recovery'))
    qs=[(j,q) for j,q in enumerate(plan['queries']) if q['id'] in sides]
    rows=[q for j,q in qs];keys=[q['id'] for q in rows]
    ws=np.zeros((len(names),len(rows)),dtype=np.float64)
    for j,q in enumerate(keys):
        task,ctx,side=sides[q]; mass=abs(weights[q])
        assert (side=='failure')==(weights[q]>0)
        ws[names.index('overall_'+side),j]=mass
        ws[names.index('task:'+task+':'+side),j]=mass*len(tasks)
        if task=='fix_async_worker_queue':ws[names.index('queue_'+side),j]=mass*len(tasks)
    assert np.allclose(ws.sum(1),1)
    layers=get(run_path('pilot')/'result.json')['projection']['layers']
    dims=[l['projected_input_dim']*l['projected_output_dim'] for l in layers]
    vectors=torch.empty((len(rows),sum(dims)),dtype=torch.float32,device='cuda')
    state(RUN,'running','read_frozen_h200_replies')
    for j,(i,q) in enumerate(qs):
        f=SRC/'elementary'/f'q{i:04d}.safetensors';m=get(f.with_suffix('.json'))
        assert m['id']==q['id'] and sha(f)==m['sha256']
        assert m['query_plan_sha256']==scope['query_plan_sha256']
        with safe_open(f,framework='pt') as reader:
            vectors[j].copy_(reader.get_tensor(m['aliases'].get('full','full')))
    with np.load(SRC/'scores.npz') as z:
        ids=z['turn_index'].tolist();arr=z['lorif'][z['query_id'].tolist().index(QUERY)]
        rank=np.argsort(-arr,kind='stable')[:3]
        assert [ids[i] for i in rank]==TOP
        reference=arr[rank]
    shards,retained=old.index_snapshot();assert retained==ids and len(ids)==19968
    factors=old.stage_factors(shards,layers,len(ids),get(run_path('pilot')/'result.json')['projection']['turns_ledger_sha256'])
    ix=torch.tensor([ids.index(t) for t in TOP],device='cuda')
    opt=get(SRC/'curvature-summary.json')['options']
    by_layer=[];saved={};saved_train={};offset=0;w=torch.tensor(ws,device='cuda',dtype=torch.float32)
    state(RUN,'running','refit_full_curvature_score_three_turns')
    for j,(l,size) in enumerate(zip(layers,dims)):
        name=l['name'];f=factors.pop(name)
        def batches():
            for start in range(0,len(ids),4096):
                yield Factors(f.left[start:start+4096],f.right[start:start+4096])
        cur=fit_curvature(batches,f.shape,num_examples=len(ids),rank=opt['rank'],oversample=opt['oversample'],
                          num_power_iterations=opt['num_power_iterations'],damping_multiplier=opt['damping_multiplier'],
                          mode=opt['mode'],seed=opt['seed'],device='cuda:0',dtype=torch.float32)
        q=vectors[:,offset:offset+size];offset+=size
        qv=q@cur.right_vectors
        invq=(q-qv@cur.right_vectors.T)/(cur.tail_variance+cur.damping)+(qv/(cur.singular_values.square()+cur.damping))@cur.right_vectors.T
        train=Factors(f.left[ix].float(),f.right[ix].float()).dense().flatten(1)
        tv=train@cur.right_vectors
        invtrain=(train-tv@cur.right_vectors.T)/(cur.tail_variance+cur.damping)+(tv/(cur.singular_values.square()+cur.damping))@cur.right_vectors.T
        saved_train[name]=invtrain.contiguous().cpu()
        by_layer.append((invq@train.T).cpu().numpy())
        saved[name]=(w@invq).contiguous().cpu()
        if (j+1)%12==0:progress(RUN,j+1,len(layers),'layers_scored')
    layer=np.stack(by_layer);values=layer.sum(0,dtype=np.float64)
    side=ws@values;error=np.max(abs((side[0]-side[1])-reference))
    assert error<5e-4,(error,side[:2],reference)
    tmp=D/'preconditioned.partial.safetensors';save_file(saved,str(tmp));os.replace(tmp,D/'preconditioned.safetensors')
    put(D/'preconditioned.json',{'names':names,'shape':'group rows by flattened projected layer dimension','layer_names':[l['name'] for l in layers],
         'sha256':sha(D/'preconditioned.safetensors'),'source_query':QUERY,'weights':{n:{k:float(v) for k,v in zip(keys,row) if v} for n,row in zip(names,ws)},
         'curvature':opt,'source_plan_sha256':scope['query_plan_sha256'],'source_tokens_sha256':scope['token_file_sha256']})
    save_file(saved_train,str(D/'preconditioned-train.safetensors'))
    put(D/'preconditioned-train.json',{'turn_ids':TOP,'layer_names':[l['name'] for l in layers],'sha256':sha(D/'preconditioned-train.safetensors'),'source_query':QUERY,'curvature':opt})
    np.savez_compressed(D/'layer-scores.npz',scores=layer,reply_ids=keys,turn_ids=TOP,layer_ids=[l['name'] for l in layers])
    reply=[]
    for j,q in enumerate(rows):
        t,c,s=sides[q['id']];src=ROOT/q['source'];assert sha(src)==q['source_sha256'];m=get(src)['message']
        reply.append({'id':q['id'],'task':t,'context':c,'side':s,'signed_weight':weights[q['id']],
          'scores':dict(zip(map(str,TOP),map(float,values[j]))),'source':q['source'],'source_sha256':q['source_sha256'],
          'visible':m.get('content'),'separate_reasoning':m.get('reasoning_content') or m.get('reasoning')})
    put(D/'replies.json',reply)
    table={name:dict(zip(map(str,TOP),map(float,side[j]))) for j,name in enumerate(names)}
    put(D/'sides.json',{'historical':dict(zip(map(str,TOP),map(float,reference))),'scores':table,'max_abs_reconstruction_error':float(error)})
    progress(RUN,len(layers),len(layers),'all_scores_verified')
    finish(RUN,{'metrics':{'unfiltered_top_retained':3,'original_turns':len(ids),'failure_replies':26,'recovery_replies':45,
            'layers':len(layers),'max_abs_reconstruction_error':float(error)},'side_scores':table,'reply_scores':'replies.json'})
if __name__=='__main__':
    register() if sys.argv[1]=='register' else compute()

