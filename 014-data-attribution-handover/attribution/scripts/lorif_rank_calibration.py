"""Registered numerical calibration: curvature and per-input factorization at fixed projection."""
from pathlib import Path
import hashlib
import json
import os
import sys
from common import CONFIG,ROOT,get,put,now,run_path,state,sha,progress

NAME='lorif-rank-calibration'
D=run_path(NAME)
QUERIES=[
 ('parser','behavior-scale-all-draws-attribution','full__hard_rejection__mean'),
 ('warning','behavior-scale-all-draws-attribution','full__warning_vs_strict__mean'),
 ('heredoc','behavior-scale-format-attribution','action__python_heredoc__mean'),
 ('field','outcome-field-selection-attribution','action__natural__mean')]
CURVATURE_RANKS=[32,128,256,512]
STORAGE_RANKS=[1,4,8,16,32]
JOB='lorif-rank-cal-h200-1204-r2'
def register():
    if not (D/'run.json').exists():
        put(D/'run.json',{'schema_version':1,'id':NAME,'created_at':now(),'kind':'analysis','status':'planned',
          'title':'LoRIF · 全库谱秩与训练梯度压缩秩的独立数值校准',
          'parameters':{'curvature_ranks':CURVATURE_RANKS,'storage_ranks':STORAGE_RANKS,'queries':QUERIES,
              'rank_reference':'FP64 direct regularized solve on all 19968 stored projected rank-4 factors',
              'gradient_reference':'uncompressed projected gradients on 192 score-blind held-in/held-out turns'},
          'sources':{'status':f'runs/{NAME}/state.json','results':f'runs/{NAME}/result.json','progress':f'runs/{NAME}/progress.json'},
          'artifacts':[{'label':'预注册与准据','path':f'runs/{NAME}/PROTOCOL.md'},{'label':'谱秩全库比较','path':f'runs/{NAME}/curvature-metrics.json'},
             {'label':'真实梯度面板压缩比较','path':f'runs/{NAME}/storage-metrics.json'},{'label':'校准结论','path':f'runs/{NAME}/REPORT.md'}]})
        state(NAME,'planned','freeze_independent_samples_and_queries')
        (D/'PROTOCOL.md').write_text('''在原 checkpoint、投影矩阵、H200 训练模板和 252 个矩阵上分别改变两个数值近似。\\n\\n一、存储秩固定为原始 4。重建 19,968 个 turn 的每层投影训练矩阵，FP64 Cholesky 直接解阻尼后的完整经验 Gram 矩阵，保留现有 trace/维数 × 0.5 阻尼。另独立按已发布 LoRIF tail-corrected 流程拟合 rank 32、128、256、512，用固定四个 query 给整个原库评分。核验 128 重放误差与全秩求解残差；报告全排序 Spearman、两端 top 10/20/100 重叠、归一化均方误差及头部变动。这里的全秩只针对已投影且存储秩为 4 的原训练库。\\n\\n二、在原索引覆盖及未覆盖的来源各按固定哈希抽取 96 个不同源训练 turn。排除这轮已解读的 3 个 top 训练源；其余不读取分数、标签、任务词面来选样。重算真实 H200 当前助手监督的全部投影梯度，同一 backward 分别保留 rank 1/4/8/16/32 的 LoRIF block-power BF16 因子与未做矩阵分解的 FP32 参考。固定第一项产生的曲率，不用高秩小面板替换全库曲率。两个面板中的前列重合、Spearman、分数相对误差、梯度能量与同库可重放误差单独报告。它们不是 19,968 个 turn 的新全库高秩排名。\\n\\n操作性充分门槛：每个预定 query 在相应参考下 Spearman ≥0.95、两个方向 top10 重叠 ≥8/10、归一化均方根误差 ≤0.2。一个 query 不满足就逐项记录，不将中位数包装成普遍结论。\\n''')
    from supervise import jobs,call
    cmd=get(run_path('behavior-scale-equivalent-attribution')/'attempts/lorif-equivalent-h200-1203.json')['command']
    cmd[cmd.index('--name')+1]=JOB;cmd[cmd.index('--memory')+1]='64G';cmd[-1]=str(ROOT/'scripts/run_rank_calibration.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    m=get(D/'run.json');m['job']={'provider':'runai','namespace':'runai-cvlab-shuli','name':JOB};put(D/'run.json',m)
    if JOB not in jobs() and not (D/'complete.json').exists():
        put(D/'attempts'/f'{JOB}.json',{'at':now(),'command':cmd});print(call(cmd,90));state(NAME,'queued','submitted',job=JOB)


def freeze_panel():
    rows=[json.loads(line) for line in (run_path('prepare')/'turns.jsonl').open()]
    shard=get(run_path('behavior-scale-all-draws-attribution')/'index-snapshot.json')['shards']
    ids={i for s in shard for i in range(s['start'],s['end'])}
    inside={r['row'] for r in rows if r['index'] in ids}
    excluded={r['row'] for r in rows if r['index'] in (5776,1443,1681,8981,13696,3173,16207,16162,15058)}
    samples=[]
    for panel in ('indexed','other_sources'):
        chosen={}
        for r in rows:
            allowed=(r['index'] in ids) if panel=='indexed' else (r['row'] not in inside)
            if r['row'] in excluded or not allowed:continue
            h=hashlib.sha256(f"v1-1204-turn-{r['index']}".encode()).hexdigest()
            if r['row'] not in chosen or chosen[r['row']][0]>h:chosen[r['row']]=h,r
        order=sorted(chosen,key=lambda r:hashlib.sha256(f'1204-source-{panel}-{r}'.encode()).hexdigest())
        for r in order[:96]:
            t=chosen[r][1];samples.append({'panel':panel,'turn':t['index'],'source':r,'tokens':t['end']-t['start'],'window':t['end']-t['left']})
    assert len(samples)==192 and len({r['source'] for r in samples})==192
    put(D/'selection.json',{'samples':samples,'excluded_sources':sorted(excluded),'queries':QUERIES})

def query_vectors(layers):
    import torch
    from safetensors import safe_open
    vectors=[]
    for label,run,key in QUERIES:
        d=run_path(run);p=get(d/'query-plan.json');s=get(d/'scope-plan.json')
        g=next(r for r in s['aggregates'] if r['id']==key)
        assert s['query_plan_sha256']==sha(d/'query-plan.json')
        nums=[];weights=[]
        for i,q in enumerate(p['queries']):
            a=g['weights'].get(q['id'],0)
            if not a:continue
            path=d/'elementary'/f'q{i:04d}.safetensors';m=get(path.with_suffix('.json'));assert m['id']==q['id'] and m['sha256']==sha(path)
            with safe_open(path,framework='pt') as f:nums.append(f.get_tensor(m['aliases'].get(g['scope'],g['scope'])))
            weights.append(a)
        M=torch.stack(nums).cuda();w=torch.tensor(weights,device='cuda',dtype=torch.float32)
        vectors.append((w@M).cpu());del M
    return torch.stack(vectors).cuda()


def common_metrics(a,b):
    import numpy as np
    from scipy.stats import rankdata
    a,b=np.asarray(a),np.asarray(b)
    ra,rb=rankdata(a),rankdata(b)
    out={'pearson':float(np.corrcoef(a,b)[0,1]),'spearman':float(np.corrcoef(ra,rb)[0,1]),
         'relative_l2':float(np.linalg.norm(a-b)/np.linalg.norm(b)),'max_abs':float(np.max(abs(a-b)))}
    for k in [10,20,100]:
        if k>len(b)//2:continue
        for side,sign in [('top',-1),('bottom',1)]:
            aa=np.argsort(sign*a,kind='stable')[:k];bb=np.argsort(sign*b,kind='stable')[:k]
            out[f'{side}{k}_common']=len(set(aa)&set(bb))
            if k==10:out[side+'_first_reference_rank']=int(1+np.sum(sign*b<sign*b[aa[0]]))
    return out

def compile_scores(scores,ids):
    import numpy as np
    info={}
    for qi,(label,source,key) in enumerate(QUERIES):
        with np.load(run_path(source)/'scores.npz') as z:
            assert z['turn_index'].tolist()==ids
            historical=z['lorif'][z['query_id'].tolist().index(key)]
        err=common_metrics(scores[128][qi],historical)
        if err['relative_l2']>.002:raise ValueError(('historical-128',label,err))
        info[label]={'historical_128':err,'versus_full_rank':{}}
        for rank in CURVATURE_RANKS:
            info[label]['versus_full_rank'][str(rank)]=common_metrics(scores[rank][qi],scores['dense'][qi])
    put(D/'curvature-metrics.json',info)

def curvature():
    import torch,numpy as np
    from safetensors.torch import save_file
    from lorif.curvature import fit_curvature
    from lorif.factors import Factors
    from attribution_compat import require_cuda_profile
    import tbv2_attribution as lib
    require_cuda_profile('turn-h200')
    torch.set_num_threads(4);torch.manual_seed(CONFIG['projection_seed']);torch.backends.cuda.matmul.allow_tf32=False
    layers=get(run_path('pilot')/'result.json')['projection']['layers'];lib.RUN,lib.DEST=NAME,D
    dims=[x['projected_input_dim']*x['projected_output_dim'] for x in layers];offsets=np.cumsum([0]+dims)
    shards,ids=lib.index_snapshot();assert len(ids)==19968
    F=lib.stage_factors(shards,layers,len(ids),get(run_path('pilot')/'result.json')['projection']['turns_ledger_sha256'])
    queries=query_vectors(layers);cfg=get(ROOT/'configs/behavior-scale-all-draws.json')['curvature']
    cd=D/'curvature-layers';cd.mkdir(exist_ok=True);aggregates={k:np.zeros((len(QUERIES),len(ids)),np.float64) for k in CURVATURE_RANKS+['dense']}
    maximum_residual=0.0;step_seconds=[]
    import time
    for i,l in enumerate(layers):
        start=time.monotonic();name=l['name'];f=F.pop(name)
        zpath=cd/f'{i:03d}.npz';vecpath=cd/f'{i:03d}.safetensors'
        if not (zpath.is_file() and vecpath.is_file()):
            x=f.to(dtype=torch.float32).dense().flatten(1);xd=x.double();d=x.shape[1]
            q=queries[:,offsets[i]:offsets[i+1]].contiguous();qd=q.double()
            C=xd.T@xd
            damping=(.5*torch.trace(C)/d).item();C.diagonal().add_(damping)
            L=torch.linalg.cholesky(C);w=torch.cholesky_solve(qd.T.contiguous(),L).T.contiguous()
            residual=float((w@C-qd).norm()/qd.norm())
            if residual>1e-7:raise ValueError(('dense_solve_relative_residual',name,residual))
            result={'dense':(w@xd.T).cpu().numpy(),'relative_residual':np.array(residual)}
            buf={'dense':w.float().cpu()}
            del C,L,xd
            def batches():
                for j in range(0,len(ids),4096):
                    yield Factors(f.left[j:j+4096],f.right[j:j+4096])
            for rank in CURVATURE_RANKS:
                cur=fit_curvature(batches,f.shape,num_examples=len(ids),rank=rank,oversample=cfg['oversample'],
                   num_power_iterations=cfg['num_power_iterations'],damping_multiplier=cfg['damping_multiplier'],
                   mode=cfg['mode'],seed=cfg['seed'],device='cuda:0',dtype=torch.float32)
                qv=q@cur.right_vectors
                invq=(q-qv@cur.right_vectors.T)/(cur.tail_variance+cur.damping)+(qv/(cur.singular_values.square()+cur.damping))@cur.right_vectors.T
                result[str(rank)]=(invq@x.T).cpu().numpy()
                if rank==128:buf['r128']=invq.contiguous().cpu()
                del cur
            temp=vecpath.with_suffix('.part');save_file(buf,str(temp));os.replace(temp,vecpath)
            temp=zpath.with_suffix('.partial.npz');np.savez(temp,**result);os.replace(temp,zpath)
            del x,w,invq
        with np.load(zpath) as z:
            for r in aggregates:aggregates[r]+=z[str(r)]
            maximum_residual=max(maximum_residual,float(z['relative_residual']))
        step_seconds.append(time.monotonic()-start)
        progress(NAME,i+1,len(layers)+192,'full_corpus_curvature',layer=name,median_seconds=float(np.median(step_seconds)))
        if (i+1)%6==0:print('CURVATURE',i+1,len(layers),flush=True)
    np.savez_compressed(D/'full-rankings.npz',turn_ids=ids,query_ids=[s[0] for s in QUERIES],**{str(k):v for k,v in aggregates.items()})
    compile_scores(aggregates,ids)
    put(D/'curvature-complete.json',{'max_relative_solve_residual':maximum_residual,'at':now(),'ids':len(ids)})

def storage():
    import torch,numpy as np
    from safetensors.torch import load_file
    from lorif.collector import stable_hash32
    from lorif.factors import factorize
    from collect import Rows,Collector,collect,model_and_attention
    from attribution_compat import require_cuda_profile,require_attribution_compatibility
    identity=require_cuda_profile('turn-h200');torch.set_num_threads(4)
    torch.manual_seed(CONFIG['projection_seed']);torch.backends.cuda.matmul.allow_tf32=False
    layers=get(run_path('pilot')/'result.json')['projection']['layers']
    rows=Rows();model,attention=model_and_attention();assert attention=='flash_attention_2'
    c=Collector(model);identity.update(model_revision=CONFIG['model_revision'],projection_sha256_by_module=c.projection_hashes)
    require_attribution_compatibility(get(run_path('index')/'attribution-identity.json')['identity'],identity)
    weights={}
    for namegroup,layer_names in c.groups.items():
        dense=[];approx=[]
        for n in layer_names:
            li=next(i for i,l in enumerate(layers) if l['name']==n)
            record=load_file(str(D/'curvature-layers'/f'{li:03d}.safetensors'))
            dense.append(record['dense']);approx.append(record['r128'])
        weights[namegroup]=torch.cat((torch.stack(dense),torch.stack(approx)),dim=1).cuda()
    selected=get(D/'selection.json')['samples'];out=D/'panel-turns';out.mkdir(exist_ok=True)
    for idx,item in enumerate(selected):
        path=out/f'{item["turn"]}.json'
        if not path.is_file():
            t=rows.turns[item['turn']];assert t['row']==item['source'] and t['index']==item['turn']
            loss,seen=collect(model,c,rows.windows(t),t['end']-t['start'])
            width=2*len(QUERIES)
            sums={str(r):torch.zeros(width,device='cuda',dtype=torch.float64) for r in STORAGE_RANKS+['dense']}
            norms={str(r):torch.zeros((),device='cuda',dtype=torch.float64) for r in STORAGE_RANKS+['dense']}
            for shape,names in c.groups.items():
                W=weights[shape];G=torch.stack([c.gradients[n] for n in names]);flat=G.flatten(1)
                def count(k,T):
                    v=torch.bmm(W,T.flatten(1).unsqueeze(-1)).squeeze(-1);sums[k]+=v.double().sum(0)
                count('dense',G);norms['dense']+=G.square().double().sum()
                for r in STORAGE_RANKS:
                    seed=CONFIG['projection_seed']^stable_hash32(f'factor:{shape}:{r}')
                    gen=torch.Generator(device='cuda').manual_seed(seed)
                    F=factorize(G,rank=r,num_iterations=8,generator=gen)
                    packed=F.left.to(torch.bfloat16).float()@F.right.to(torch.bfloat16).float().transpose(-1,-2)
                    count(str(r),packed);norms[str(r)]+=(G-packed).square().double().sum()
            put(path,{'sample':item,'mean_nll':loss,'seen_tokens':seen,
                       'scores':{k:v.cpu().tolist() for k,v in sums.items()},
                       'retained_energy':{str(k):float(1-norms[str(k)]/norms['dense']) for k in STORAGE_RANKS}})
        progress(NAME,len(layers)+idx+1,len(layers)+len(selected),'dense_training_gradient_panel')
        if (idx+1)%8==0:print('CALIBRATION TURN',idx+1,len(selected),flush=True)
    for h in c.handles:h.remove()
    raw=[get(out/f'{s["turn"]}.json') for s in selected]
    Q=len(QUERIES); metrics={};energy={}
    reference=np.load(D/'full-rankings.npz');col={int(t):i for i,t in enumerate(reference['turn_ids'])}
    for panel in ('indexed','other_sources'):
        rr=[x for x in raw if x['sample']['panel']==panel];metrics[panel]={};energy[panel]={}
        for r in STORAGE_RANKS:
            a=[x['retained_energy'][str(r)] for x in rr]
            energy[panel][str(r)]={'median':float(np.median(a)),'p10':float(np.quantile(a,.1))}
        for j,(label,_,_) in enumerate(QUERIES):
            entry={}
            for typename,ji in [('exact_stored_curvature',j),('historical_curvature128',Q+j)]:
                full=np.array([x['scores']['dense'][ji] for x in rr])
                entry[typename]={str(r):common_metrics([x['scores'][str(r)][ji] for x in rr],full) for r in STORAGE_RANKS}
                if panel=='indexed':
                    old=reference['dense' if ji==j else '128'][j][[col[x['sample']['turn']] for x in rr]]
                    new=np.array([x['scores']['4'][ji] for x in rr]);entry[typename]['repeat_rank4_vs_stored']=common_metrics(new,old)
            metrics[panel][label]=entry
    put(D/'storage-metrics.json',{'by_panel':metrics,'retained_energy':energy,'query_order':[q[0] for q in QUERIES],
                                 'n_distinct_sources_per_panel':96,'conditioning':'original complete rank-four bank'})

def main():
    if not (D/'selection.json').exists():freeze_panel()
    if not (D/'curvature-complete.json').is_file():curvature()
    storage()
    from common import finish
    cv=get(D/'curvature-metrics.json');sv=get(D/'storage-metrics.json')['by_panel']
    def passes(x):return x['spearman']>=.95 and x['top10_common']>=8 and x['bottom10_common']>=8 and x['relative_l2']<=.2
    result={'metrics':{'total_full_index_turns':19968,'exact_solve_layers':252,'score_blind_calibration_turns':192,
                       'source_disjoint_panel_turns':96,'curvature128_queries_passing_all_thresholds':sum(passes(v['versus_full_rank']['128']) for v in cv.values()),
                       'storage4_queries_passing_in_both_panels':sum(all(passes(sv[p][q[0]]['historical_curvature128']['4']) for p in sv) for q in QUERIES)},
            'curve_results':'curvature-metrics.json','factor_results':'storage-metrics.json'}
    finish(NAME,result);print(result,flush=True)

if __name__=='__main__':
    register() if sys.argv[1]=='register' else main()

