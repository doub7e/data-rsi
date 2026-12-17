"""Compare compressed and dense projected gradients for whole B300 trajectories on blind source panels."""
import json,random,time,sys
from collections import defaultdict
from pathlib import Path
from common import CONFIG,ROOT,get,put,run_path,now,sha,state,progress,finish
from lorif_b300_exact_calibration import QS
NAME='lorif-b300-trajectory-rank'
D=run_path(NAME)
RANKS=[1,4,8,16,32]
JOB='lorif-b300-store-1204'
def prepare():
    if not (D/'run.json').exists():
        put(D/'run.json',{'schema_version':1,'id':NAME,'kind':'analysis','created_at':now(),'status':'planned','title':'B300 完整轨迹 · 存储秩对真实梯度的误差',
            'parameters':{'training_unit':'whole published trajectory','queries':QS,'ranks':RANKS,'model_revision':CONFIG['model_revision'],'blind_panels':[64,64]},
            'sources':{k:f'runs/{NAME}/{v}.json' for k,v in [('status','state'),('progress','progress'),('results','result')]},
            'artifacts':[{'label':'评分前方案','path':f'runs/{NAME}/PROTOCOL.md'},{'label':'盲选完整轨迹','path':f'runs/{NAME}/panel.json'},{'label':'存储秩报告','path':f'runs/{NAME}/REPORT.md'}]})
        (D/'PROTOCOL.md').write_text('从全部9437条原始轨迹均匀无放回抽取两个互斥的64源面板，不使用任何影响分数，也不挑选短轨迹。B300 上重放原全轨迹所有助手目标、40960窗口与2048重叠，固定该轨迹的总监督数归一化。在同一次反传上做真实发布的8次迭代因子压缩和 bfloat16 存储，考察 rank 1/4/8/16/32 相对未压缩投影梯度的误差。使用原9437条存储因子、同一组阻尼、B300自己的4个 query 精确预条件。同时给未预条件点积，和重新求 rank4 与真实历史索引的一致性。门槛：每个面板每个query Spearman≥.95、上下各10至少8个共同、相对L2≤.20。无需全库重新计算高秩索引。\\n')
        state(NAME,'planned','blind_selection')
    if not (D/'panel.json').exists():
        ids=list(range(9437));random.Random(4120604).shuffle(ids)
        put(D/'panel.json',{'first':ids[:64],'second':ids[64:128],'frozen_at':now(),'queries':QS,'ranks':RANKS})
def launch(attempt=0):
    from supervise import jobs,call,PROJECT
    from supervise_behavior_scale import b300_cmd
    n=JOB+(f'-r{attempt}' if attempt else '')
    cmd=b300_cmd(n);cmd[-1]=str(ROOT/'scripts/run_b300_storage_check.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    if n not in jobs() and not (D/'complete.json').exists():
        m=get(D/'run.json');m['job']={'name':n,'namespace':'runai-cvlab-shuli','provider':'runai'};put(D/'run.json',m)
        put(D/'attempts'/f'{n}.json',{'at':now(),'command':cmd});print(call(cmd,90));state(NAME,'queued','submitted',job=n)
def weights(man,identity):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file,save_file
    from completion_b300_attribution import INDEX,load_factors
    from attribution_compat import require_attribution_compatibility
    paths={};positions=[];provenance={}
    for label,src,key in QS:
        s=run_path(src);rt=get(s/'query-runtime.json');require_attribution_compatibility(man['metadata'],rt['identity'])
        f=s/'query-gradients.safetensors';positions.append(rt['names'].index(key))
        if src not in paths:
            cv=get(s/'curvature-summary.json')
            paths[src]=(f,{row['layer']:row['damping'] for row in cv.get('layers',cv.get('stats'))})
            assert sha(f)==rt['gradient_file_sha256'];provenance[src]=[sha(f),sha(s/'curvature-summary.json')]
    signature={'index':sha(INDEX/'manifest.json'),'queries':QS,'sources':provenance}
    token=json.dumps(signature,sort_keys=True);folder=D/'preconditioned';folder.mkdir(exist_ok=True)
    if all((folder/f'{i:03d}.json').exists() for i in range(252)):return folder,token
    factors,ledger=load_factors(man,run=NAME)
    vectors={}
    for j,(_,src,k) in enumerate(QS):
        with safe_open(paths[src][0],framework='pt',device='cpu') as file:
            for l in man['layers']:
                n=l['name'];vectors[j,n]=file.get_slice(n)[positions[j]:positions[j]+1].reshape(-1).contiguous()
    for i,l in enumerate(man['layers']):
        n=l['name'];f=factors.pop(n);out=folder/f'{i:03d}.safetensors';marker=out.with_suffix('.json')
        if marker.exists():
            assert get(marker)['signature']==token and sha(out)==get(marker)['sha256'];continue
        g=f.to(dtype=torch.float32).dense().flatten(1).double()
        q=torch.stack([vectors[j,n] for j in range(len(QS))]).cuda().double()
        lam=paths[QS[0][1]][1][n];assert all(abs(v[1][n]/lam-1)<1e-4 for v in paths.values())
        C=g.T@g;C.diagonal().add_(lam);chol=torch.linalg.cholesky(C)
        w=torch.cholesky_solve(q.T.contiguous(),chol).T.contiguous();res=float((w@C-q).norm()/q.norm());assert res<1e-7
        save_file({'exact':w.cpu().float(),'dot':q.cpu().float()},str(out));put(marker,{'signature':token,'sha256':sha(out),'relative_residual':res,'lambda':lam})
        del g,C,chol,w,q
        if i%8==0:progress(NAME,i+1,252,'exact_weights_on_original_b300_index')
    return folder,token
def compute():
    import numpy as np,torch
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM
    from attribution_compat import require_cuda_profile,require_attribution_compatibility
    from completion_b300_attribution import INDEX
    from trajectory_b300_pilot import Rows,TrajectoryCollector,make_inputs,project
    from lorif.factors import factorize
    from lorif.collector import stable_hash32
    gpu=require_cuda_profile('trajectory-b300');torch.set_num_threads(4);torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False
    man=get(INDEX/'manifest.json');cfg=get(ROOT/'configs/trajectory-index.json')
    state(NAME,'running','reconstruct_original_empirical_preconditioner')
    folder,sig=weights(man,gpu);torch.cuda.empty_cache()
    model=AutoModelForCausalLM.from_pretrained(ROOT/get(run_path('assets')/'result.json')['model_path'],dtype=torch.bfloat16,
        local_files_only=True,attn_implementation='sdpa').to('cuda');model.requires_grad_(False);model.enable_input_require_grads()
    model.eval();model.config.use_cache=False;model.gradient_checkpointing_disable()
    collector=TrajectoryCollector(model);assert cfg['projection_sha256_by_module']==collector.projection_hashes
    gpu.update(model_revision=CONFIG['model_revision'],projection_sha256_by_module=collector.projection_hashes)
    require_attribution_compatibility(man['metadata'],gpu)
    layers={l['name']:i for i,l in enumerate(man['layers'])};W={}
    for shape,names in collector.groups.items():
        mats=[]
        for n in names:
            f=folder/f'{layers[n]:03d}.safetensors';rec=get(f.with_suffix('.json'));assert rec['signature']==sig and sha(f)==rec['sha256']
            w=load_file(str(f));mats.append(torch.cat([w['exact'],w['dot']]))
        W[shape]=torch.stack(mats).cuda()
    rows=Rows();bounds=defaultdict(list)
    for t in rows.turns:bounds[t['row']].append((t['start'],t['end']))
    sel=get(D/'panel.json');ids=sel['first']+sel['second'];dest=D/'rows';dest.mkdir(exist_ok=True)
    for j,idx in enumerate(ids):
        out=dest/f'{idx}.json'
        if out.exists():continue
        inputs=make_inputs(rows,idx,bounds[idx],cfg['window_limit']);loss,count=project(model,collector,inputs)
        sums={str(r):torch.zeros(2*len(QS),device='cuda',dtype=torch.float64) for r in RANKS+['dense']}
        err={str(r):torch.zeros((),device='cuda',dtype=torch.float64) for r in RANKS+['dense']}
        for shape,names in collector.groups.items():
            g=torch.stack([collector.gradients[n] for n in names]);w=W[shape]
            def add(k,a):
                sums[str(k)]+=torch.bmm(w,a.flatten(1).unsqueeze(-1)).squeeze(-1).double().sum(0)
            add('dense',g);err['dense']+=g.square().double().sum()
            for r in RANKS:
                gen=torch.Generator(device='cuda').manual_seed(42^stable_hash32(f'factor:{shape}:{r}'))
                factors=factorize(g,rank=r,num_iterations=8,generator=gen)
                packed=factors.left.bfloat16().float()@factors.right.bfloat16().float().transpose(-1,-2)
                add(r,packed);err[str(r)]+=(packed-g).square().double().sum()
        put(out,{'id':idx,'nll':loss,'supervised':count,'windows':len(inputs),'scores':{k:v.cpu().tolist() for k,v in sums.items()},
                 'energy':{str(r):float(1-err[str(r)]/err['dense']) for r in RANKS},'signature':sig})
        if (j+1)%4==0:progress(NAME,j+1,len(ids),'recompute_whole_trajectory_and_compress')
    from lorif_b300_exact_finish import metrics
    prior=np.load(run_path('lorif-b300-exact-calibration')/'full-rankings.npz',allow_pickle=False)
    assert list(prior['query_id'])==[q[2] for q in QS]
    panels={};energy={}
    for panel in ['first','second']:
        rr=[get(dest/f'{i}.json') for i in sel[panel]];panels[panel]={};energy[panel]={str(r):float(np.median([x['energy'][str(r)] for x in rr])) for r in RANKS}
        for j,(name,_,_) in enumerate(QS):
            block={};panels[panel][name]=block
            for mode,off in [('exact',0),('dot',len(QS))]:
                ref=[x['scores']['dense'][off+j] for x in rr]
                block[mode]={str(r):metrics([x['scores'][str(r)][off+j] for x in rr],ref) for r in RANKS}
            block['historical_rank4_replay']=metrics([x['scores']['4'][j] for x in rr],prior['exact'][j,sel[panel]])
    put(D/'comparison.json',{'panels':panels,'median_retained_energy':energy,'original_per_source_metrics':'rows/','note':'Fixed curvature of original rank4 B300 trajectory index, exact solution on that representation; raw dot separately.'})
    for_degree={}
    for r in RANKS:
        passes=[]
        for j,_,_ in QS:
            good=all((lambda v:v['spearman']>=.95 and v['relative_l2']<=.20 and v['top10_common']>=8 and v['bottom10_common']>=8)(panels[p][j]['exact'][str(r)]) for p in panels)
            passes.append(good)
        for_degree['passing_queries_rank_'+str(r)]=sum(passes)
    progress(NAME,128,128,'verified_two_64_trajectory_panels');finish(NAME,{'metrics':{'real_trajectories':128,'panels':2,'b300_queries':4,**for_degree},'file':'comparison.json'});print(for_degree)
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='submit':prepare();launch(int(sys.argv[2]) if len(sys.argv)>2 else 0)
    else:compute()

