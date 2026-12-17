"""Exact same-damping reread of old top three and all five direct-solve winners."""
from common import ROOT,CONFIG,get,put,run_path,progress,finish,state,now,sha
import os,sys,time

N='lorif-exact-heads';D=run_path(N);A=run_path('behavior-scale-all-draws-attribution')
CAL=run_path('lorif-rank-calibration');S=run_path('top-readback-sides')
JOB='lorif-exact-heads-h200-1204'
def register():
    if not (D/'run.json').exists():
        put(D/'run.json',{'schema_version':1,'id':N,'created_at':now(),'title':'LoRIF · 同阻尼精确曲率前五名、分解与开销','kind':'analysis','status':'planned',
        'parameters':{'source':'lorif-rank-calibration/full-rankings.npz','selection':'entire unfiltered exact top-5 union original top-3','damping':'archived rank-128 layer lambda exactly reused'},
        'sources':{k:f'runs/{N}/{f}.json' for k,f in [('results','result'),('status','state'),('progress','progress')]},
        'artifacts':[{'label':'前五的训练原文信息与原排名','path':f'runs/{N}/heads.json'},{'label':'相同阻尼、耗时及全库数值检验','path':f'runs/{N}/numerics.json'},{'label':'前五及分解说明','path':f'runs/{N}/REPORT.md'}]})
        state(N,'planned','use_all_five_exact_winners')
    from supervise import call,jobs
    a=get(run_path('behavior-scale-equivalent-attribution')/'attempts/lorif-equivalent-h200-1203.json')['command']
    a[a.index('--name')+1]=JOB;a[a.index('--memory')+1]='64G';a[-1]=str(ROOT/'scripts/run_exact_heads.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    m=get(D/'run.json');m['job']={'provider':'runai','namespace':'runai-cvlab-shuli','name':JOB};put(D/'run.json',m)
    if JOB not in jobs() and not (D/'complete.json').exists():
        put(D/'attempts'/f'{JOB}.json',{'command':a,'at':now()});print(call(a,90));state(N,'queued','submitted',job=JOB)

def evaluate():
    import numpy as np
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from attribution_compat import require_cuda_profile
    from lorif.curvature import fit_curvature
    from lorif.factors import Factors
    import tbv2_attribution as base
    from lorif_rank_calibration import query_vectors, common_metrics, QUERIES
    require_cuda_profile('turn-h200'); torch.set_num_threads(4);torch.manual_seed(CONFIG['projection_seed']);torch.backends.cuda.matmul.allow_tf32=False
    base.RUN,base.DEST=N,D
    time0=time.perf_counter()
    layers=get(run_path('pilot')/'result.json')['projection']['layers']
    sh,ids=base.index_snapshot(); src=np.load(CAL/'full-rankings.npz')
    assert ids==src['turn_ids'].tolist()
    old=src['128'][0];truth=src['dense'][0];ixold=np.argsort(-old,kind='stable');ixnew=np.argsort(-truth,kind='stable')
    old3=[ids[i] for i in ixold[:3]];new5=[ids[i] for i in ixnew[:5]]
    assert old3==[5776,1443,1681];tops=old3+[i for i in new5 if i not in old3]
    ii=torch.tensor([ids.index(i) for i in tops],device='cuda')
    previous=get(run_path('behavior-scale-rank17-audit')/'evidence.json');source_info={r['turn']:r for r in previous}
    original_rank={ids[i]:j+1 for j,i in enumerate(ixold)};exact_rank={ids[i]:j+1 for j,i in enumerate(ixnew)}
    heads=[{'id':tid,'old_rank':original_rank[tid],'exact_rank':exact_rank[tid],'old_score':float(old[ids.index(tid)]),'exact_score':float(truth[ids.index(tid)]),
            'row':source_info[tid]['published_row'],'message_index':source_info[tid]['message_index'],'task':source_info[tid]['task_title'],
            'before':source_info[tid]['previous_feedback_status'],'after':source_info[tid]['feedback_status'],'target':source_info[tid]['target'],'target_sha256':source_info[tid]['target_sha256']} for tid in sorted(tops,key=exact_rank.get)]
    put(D/'heads.json',heads)
    F=base.stage_factors(sh,layers,len(ids),get(run_path('pilot')/'result.json')['projection']['turns_ledger_sha256'])
    torch.cuda.synchronize();loadsec=time.perf_counter()-time0
    bank_peak=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
    coarse=query_vectors(layers);qplan=get(A/'query-plan.json')
    sides=get(S/'preconditioned.json');allgroups=sides['names']
    frozen=get(A/'scope-plan.json');weight=next(a['weights'] for a in frozen['aggregates'] if a['id']=='full__hard_rejection__mean')
    idxs=[(j,q['id']) for j,q in enumerate(qplan['queries']) if q['id'] in weight];keys=[q for j,q in idxs]
    mat=[]
    for j,q in idxs:
        path=A/'elementary'/f'q{j:04}.safetensors';meta=get(path.with_suffix('.json'));assert meta['sha256']==sha(path)
        with safe_open(path,framework='pt') as fp:mat.append(fp.get_tensor(meta['aliases'].get('full','full')))
    elementary=torch.stack(mat).cuda();del mat
    weights=torch.tensor([[sides['weights'][k].get(q,0) for q in keys] for k in allgroups],device='cuda',dtype=torch.float64)
    opts=get(A/'curvature-summary.json');o=opts['options'];arch={x['layer']:x for x in opts['stats']}
    scores={k:np.zeros((len(QUERIES),len(ids)),np.float64) for k in ['exact','production','truncated_zero_tail']}
    times=[];lam_err=[];tails=[];maxres=0.;sq={};st={};bylayer=[];off=0
    for li,l in enumerate(layers):
        name=l['name'];f=F.pop(name);d=l['projected_input_dim']*l['projected_output_dim']
        torch.cuda.synchronize();start=time.perf_counter()
        G=f.to(dtype=torch.float32).dense().flatten(1);gd=G.double()
        q=coarse[:,off:off+d].contiguous();qd=q.double()
        C=gd.T@gd;trace=float(torch.trace(C));lam=arch[name]['damping']
        formula=trace*.5/d;lam_err.append(abs(formula-lam)/lam);C.diagonal().add_(lam)
        L=torch.linalg.cholesky(C);cw=torch.cholesky_solve(qd.T.contiguous(),L).T.contiguous()
        direct=cw@gd.T;torch.cuda.synchronize();exactsec=time.perf_counter()-start
        scores['exact']+=direct.cpu().numpy();maxres=max(maxres,float((cw@C-qd).norm()/qd.norm()))
        train=G[ii].double();ew=torch.cholesky_solve(elementary[:,off:off+d].double().T.contiguous(),L).T.contiguous()
        tw=torch.cholesky_solve(train.T.contiguous(),L).T.contiguous()
        sq[name]=(weights@ew).float().contiguous().cpu();st[name]=tw.float().contiguous().cpu()
        bylayer.append((ew@train.T).cpu().numpy())
        del gd,C,L,ew,tw
        def batches():
            for j in range(0,len(ids),4096):yield Factors(f.left[j:j+4096],f.right[j:j+4096])
        torch.cuda.synchronize();start=time.perf_counter()
        cur=fit_curvature(batches,f.shape,num_examples=len(ids),rank=128,oversample=o['oversample'],num_power_iterations=o['num_power_iterations'],
              damping_multiplier=o['damping_multiplier'],mode=o['mode'],seed=o['seed'],device='cuda:0',dtype=torch.float32)
        assert abs(cur.damping-lam)/lam<1e-4
        qv=q@cur.right_vectors;res=q-qv@cur.right_vectors.T;spec=(qv/(cur.singular_values.square()+lam))@cur.right_vectors.T
        z=(res/(cur.tail_variance+lam)+spec)@G.T;torch.cuda.synchronize();prodsec=time.perf_counter()-start
        scores['production']+=z.cpu().numpy();scores['truncated_zero_tail']+=((res/lam+spec)@G.T).cpu().numpy()
        times.append({'layer':name,'coordinates':d,'exact_seconds':exactsec,'r128_seconds':prodsec});tails.append(cur.tail_variance/lam)
        off+=d
        if (li+1)%8==0 or li+1==len(layers):progress(N,li+1,len(layers),'same_damping_full_rank_reference')
    responses=np.stack(bylayer).sum(0);means=weights.cpu().numpy()@responses
    assert max(abs(means[0,j]-means[1,j]-truth[ids.index(t)]) for j,t in enumerate(tops))<5e-5
    for fname,ts,metadata in [('preconditioned',sq,{'names':allgroups,'weights':sides['weights']}),('preconditioned-train',st,{'turn_ids':tops})]:
        path=D/(fname+'.safetensors');temp=path.with_suffix('.part');save_file(ts,str(temp));os.replace(temp,path)
        put(path.with_suffix('.json'),{**metadata,'sha256':sha(path),'layer_names':[l['name'] for l in layers],'reference':'full Gram of complete archived rank-4 factors, exact archived layer-specific damping'})
    put(D/'sides.json',{'scores':{k:{str(t):float(means[i,j]) for j,t in enumerate(tops)} for i,k in enumerate(allgroups)},
                       'reply_scores':{k:{str(t):float(responses[i,j]) for j,t in enumerate(tops)} for i,k in enumerate(keys)}})
    metrics={'max_rel_damping_delta':max(lam_err),'max_rel_direct_solve_residual':maxres,'median_tailvar_over_lambda':float(np.median(tails)),
             'exact_4query_252layer_compute_seconds':sum(v['exact_seconds'] for v in times),
             'rank128_4query_252layer_compute_seconds':sum(v['r128_seconds'] for v in times),'verify_load_seconds':loadsec,
             'peak_total_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'loaded_index_allocated_gib':bank_peak/2**30,
             'all_extra_queries_diagnostics_included_total_seconds':time.perf_counter()-time0}
    out={q[0]:{k:common_metrics(v[j],src['dense'][j]) for k,v in scores.items()} for j,q in enumerate(QUERIES)}
    put(D/'numerics.json',{'metrics':metrics,'same_lambda_models':out,'times':times,'peak_note':'Benchmark peak includes additional score vectors and 71 reply diagnostic, allocated tensors (no CUDA allocator reserve).'})
    finish(N,{'metrics':metrics,'exact_first_five':new5,'legacy_first_three':old3,'report':'REPORT.md'})
if __name__=='__main__':
    register() if sys.argv[1]=='register' else evaluate()

