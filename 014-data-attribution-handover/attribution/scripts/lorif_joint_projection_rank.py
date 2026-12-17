"""Held-out 32+48 source panel: projection width by stored factorization rank, raw Gram reference."""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import time
import sys
from common import CONFIG,ROOT,get,put,run_path,now,sha,state,progress,finish
from lorif_projection_reference import SOURCES,BLOCKS,SEEDS,axes

R='lorif-projection-rank-joint'
D=run_path(R)
WIDTHS=(1,2,4,8)
RANKS=(4,16,32)
JOB='lorif-joint-width-rank-1204'
def register():
    if not (D/'run.json').is_file():
        put(D/'run.json',{'schema_version':1,'id':R,'title':'LoRIF · 库外独立来源上的投影宽度 × 训练因子秩','created_at':now(),'kind':'analysis','status':'planned',
                'parameters':{'blocks':BLOCKS,'seeds':SEEDS,'widths_per_axis':WIDTHS,'stored_training_ranks':[4,16,32,'dense'],'model_revision':CONFIG['model_revision'],
                              'train_selection':'32 calibration + 48 test distinct source rows excluded from retained H200 records and previous heldout 96'},
                'sources':{k:f'runs/{R}/{v}.json' for k,v in [('status','state'),('progress','progress'),('results','result')]},
                'artifacts':[{'label':'事前方案及通过标准','path':f'runs/{R}/PROTOCOL.md'},{'label':'盲选样本','path':f'runs/{R}/plan.json'},
                             {'label':'所有组合的逐 query 指标','path':f'runs/{R}/comparison.json'},{'label':'存储与结果','path':f'runs/{R}/REPORT.md'}]})
        (D/'PROTOCOL.md').write_text('''固定第 0、17、35 个 block 的七类矩阵、三条已存行为 query 与第一个投影实验的输入长度约束。排除现有 H200 索引 976 个源行，以及上一项因子秩校准的全部 192 个源行；在剩余满足长度约束的源行中，以固定种子 2026120407 无放回随机抽 80 个，每个源行随机抽一个真实训练 turn，前 32 个估计曲率，后 48 个只用于排名。看梯度、标签和分数前冻结材料。query 全部使用原行为实验的真实权重与 token。\\n\\n对每个原始 FP32 权重梯度生成嵌套的 1、2、4、8 倍投影（输入和输出各扩大，seed 42 和 314），按真实训练端形状与种子、8 次 block power，将曲率估计样本和待排样本的每层矩阵分别压为 BF16 rank4/16/32 或直接保留稠密 FP32。query 永远不做因子分解。普通点积和固定阻尼的 ridge 分数，均与这 21 个矩阵的原始未投影梯度、相同 32 源估计的精确分数比较。每层 lambda = 0.5 trace(K_raw)/(32²)，所有近似均使用同一个 lambda。\\n\\n每个 seed 和每种评分分别判定：三个 query 的中位 Spearman 至少 .90、每个至少 .80、正向前10重叠的中位数至少 7/10，且报告每一个正负前十和误差；两种 seed 都满足才称双 seed 通过。另外列出所有 query 前10均至少 7/10 的更严格口径。该实验是新的 48 个候选小面板，不能据此声称 19,968 个训练 turn 的全库排名保持。'''.replace('\\n','\n'))
        state(R,'planned','freeze_joint_hardware_numerics_before_compute')
    from supervise import call,jobs
    c=get(run_path('lorif-projection-reference')/'attempts/lorif-proj-exact-1204.json')['command']
    c[c.index('--name')+1]=JOB;c[-3:]=[R,'lorif_joint_projection_rank.py','compute']
    # Keep the validated 112G CPU host buffer request and one H200 allocation.
    m=get(D/'run.json');m['job']={'provider':'runai','namespace':'runai-cvlab-shuli','name':JOB};put(D/'run.json',m)
    if JOB not in jobs() and not (D/'complete.json').exists():
        put(D/'attempts'/f'{JOB}.json',{'at':now(),'command':c})
        print(call(c,90));state(R,'queued','submitted',job=JOB)

def freeze():
    if (D/'plan.json').is_file():return get(D/'plan.json')
    snap=get(run_path('behavior-scale-all-draws-attribution')/'index-snapshot.json')['shards']
    wanted={j for s in snap for j in range(s['start'],s['end'])}
    pool=defaultdict(list);covered=set();total=0
    with (run_path('prepare')/'turns.jsonl').open() as stream:
        for line in stream:
            t=json.loads(line);total+=1
            if t['index'] in wanted:covered.add(t['row'])
            if 24<=t['end']-t['start']<=1536 and t['end']-t['left']<=12288:pool[t['row']].append(t)
    assert len(covered)==976 and len(wanted)==19968
    prior={s['source'] for s in get(run_path('lorif-rank-calibration')/'selection.json')['samples']}
    rng=random.Random(2026120407);keys=sorted(set(pool)-covered-prior);rng.shuffle(keys)
    selected=[rng.choice(pool[row]) for row in keys[:80]]
    assert len({t['row'] for t in selected})==80
    qspec=get(run_path('lorif-projection-reference')/'plan.json')['queries']
    assert [(q['source'],q['id']) for q in qspec]==SOURCES
    data={'at':now(),'everything_score_blind':True,'eligible_distinct_sources':len(keys),'excluded_h200_sources':len(covered),'excluded_previous_calib_sources':len(prior),
        'total_training_turns':total,'sample_seed':2026120407,'calibration':selected[:32],'test':selected[32:],'queries':qspec,
        'depths':BLOCKS,'widths':WIDTHS,'seeds':SEEDS,'storage_ranks':RANKS,'original_plan_sha256':sha(run_path('lorif-projection-reference')/'plan.json')}
    put(D/'plan.json',data);return data

def factorized_batch(g,name,module_groups,rank,torch,orth,hash32):
    n,ni,no=g.shape
    elements=module_groups[(ni,no)];slot=elements.index(name)
    rng=torch.Generator(device=g.device).manual_seed(CONFIG['projection_seed']^hash32(f'factor:{(ni,no)}:{rank}'))
    # Same random initial subspace for this module on every training sample, as in the actual collector.
    r=torch.randn(len(elements),no,rank,generator=rng,device=g.device,dtype=g.dtype)[slot:slot+1]
    r=orth(r,torch.finfo(g.dtype).eps).expand(n,-1,-1).contiguous()
    for _ in range(8):
        left=orth(torch.bmm(g,r),torch.finfo(g.dtype).eps)
        r=orth(torch.bmm(g.transpose(1,2),left),torch.finfo(g.dtype).eps)
    l=torch.bmm(g,r)
    return l.bfloat16().float() @ r.bfloat16().float().transpose(1,2)

def gradients_for_block(block,model,inputs,N,nq,torch,F,checkpoint):
    mods=dict(model.named_modules())
    names=[n for n,m in mods.items() if n.startswith(f'model.layers.{block}.') and n.rsplit('.',1)[-1] in CONFIG['projection_factors']]
    assert len(names)==7
    mats={n:torch.empty((N,mods[n].in_features,mods[n].out_features),dtype=torch.float32,device='cpu') for n in names}
    for x in mats.values():x[:nq].zero_()
    capture={}
    def hook(name):
        def forward(mod,args,output):
            if not torch.is_grad_enabled() or not output.requires_grad:return
            x=args[0].detach()
            def backward(delta):
                with torch.no_grad():
                    g=x[0].float().T@delta[0].float()
                    if name in capture:capture[name].add_(g)
                    else:capture[name]=g
            output.register_hook(backward)
        return forward
    handles=[mods[n].register_forward_hook(hook(n)) for n in names]
    for i,(dest,weight,ids,spans,training) in enumerate(inputs):
        capture.clear();end=spans[-1][1];count=sum(b-a for a,b in spans)
        x=torch.tensor(ids[:end],device='cuda')[None];h=model.model(input_ids=x,use_cache=False).last_hidden_state[0]
        def ce(part,labels):return F.cross_entropy(model.lm_head(part).float(),labels,reduction='sum')
        losses=[]
        for a,b in spans:
            for start in range(a,b,256):
                stop=min(b,start+256);v=h[start-1:stop-1];y=x[0,start:stop]
                losses.append(checkpoint(ce,v,y,use_reentrant=True) if count>256 else ce(v,y))
        loss=torch.stack(losses).sum()/count;loss.backward()
        assert set(capture)==set(names) and torch.isfinite(loss)
        for n in names:
            cpu=capture[n].cpu()
            if training:mats[n][dest].copy_(cpu)
            else:mats[n][dest].add_(cpu,alpha=weight)
        del loss,losses,x,h,v,y,cpu;capture.clear()
        if (i+1)%8==0:progress(R,i+1,len(inputs),f'raw_training_and_query_gradients_block_{block}')
    for handle in handles:handle.remove()
    torch.cuda.empty_cache()
    return names,mods,mats


def collect():
    import numpy as np
    import torch
    from torch.nn import functional as F
    from torch.utils.checkpoint import checkpoint
    from collect import Rows,model_and_attention
    from attribution_compat import require_cuda_profile
    from lorif.collector import stable_hash32,rademacher_projection
    from lorif.factors import _orthonormalize,factorize
    plan=freeze();nq=len(plan['queries']);N=nq+80
    ident=require_cuda_profile('turn-h200');torch.manual_seed(42);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    model,attn=model_and_attention();assert attn=='flash_attention_2';saved=Rows();inputs=[]
    for j,q in enumerate(plan['queries']):
        f=run_path(q['source'])/'query-tokens.json';assert sha(f)==q['token_sha']
        for elm in get(f)['queries']:
            w=q['weights'].get(elm['id'],0)
            if w:inputs.append((j,w,elm['ids'],elm['scopes'][q['scope']],False))
    for j,t in enumerate(plan['calibration']+plan['test'],nq):
        win=list(saved.windows(t));assert len(win)==1 and t['end']-t['start']==len(win[0][0])-win[0][1]
        ids,a=win[0];inputs.append((j,1,ids,[[a,len(ids)]],True))
    hist=get(run_path('pilot')/'result.json')['projection']
    groups={}
    for width in WIDTHS:
        pool=defaultdict(list)
        for layer in hist['layers']:
            pool[(width*layer['projected_input_dim'],width*layer['projected_output_dim'])].append(layer['name'])
        groups[width]=pool
    start=time.perf_counter()
    for block in BLOCKS:
        fp=D/f'gram-{block:02d}.npz';marker=fp.with_suffix('.json')
        if fp.is_file() and marker.is_file() and get(marker)['sha256']==sha(fp):continue
        state(R,'running','collect_real_unprojected_gradients',block=block)
        names,mods,mats=gradients_for_block(block,model,inputs,N,nq,torch,F,checkpoint)
        checks=[];grams={};energy={}
        for j,n in enumerate(names):
            raw=mats.pop(n);flat=raw.flatten(1)
            K=torch.zeros((N,N),device='cuda',dtype=torch.float64)
            for piece in flat.split(131072,dim=1):
                z=piece.contiguous().to('cuda',dtype=torch.float64);K.add_(z@z.T)
            grams[n+'/raw']=K.cpu().numpy();del z,K
            for seed in SEEDS:
                p,q=axes(n,mods[n],seed,8,hist,rademacher_projection,stable_hash32,torch)
                wide=torch.cat([(p.T@batch.cuda()@q).contiguous() for batch in raw.split(2)])
                for width in WIDTHS:
                    a=width*p.shape[1]//8;b=width*q.shape[1]//8
                    g=(wide[:,:a,:b]*(8.0/width)).contiguous()
                    base=f's{seed}-w{width}-';dense=g.flatten(1).double()
                    grams[n+'/'+base+'dense']=(dense@dense.T).cpu().numpy()
                    for rank in RANKS:
                        low=factorized_batch(g[nq:],n,groups[width],rank,torch,_orthonormalize,stable_hash32)
                        if width==1 and seed==42 and rank==4:
                            group=groups[width][(a,b)];slot=group.index(n)
                            rng=torch.Generator(device='cuda').manual_seed(42^stable_hash32(f'factor:{(a,b)}:{rank}'))
                            surrogate=g[nq:nq+1].expand(len(group),-1,-1).contiguous()
                            f=factorize(surrogate,rank=rank,num_iterations=8,generator=rng)
                            expected=f.left[slot].bfloat16().float()@f.right[slot].bfloat16().float().T
                            e=float((expected-low[0]).norm()/expected.norm().clamp_min(1e-20))
                            checks.append({'name':n,'relative_error_single_vs_batched_factorization':e})
                            if e>.015:raise ValueError(('factorization parity',n,e))
                        X=torch.cat([dense[:nq],low.flatten(1).double()])
                        grams[n+'/'+base+str(rank)]=(X@X.T).cpu().numpy()
                        errors=(low-g[nq:]).square().flatten(1).sum(1)
                        energy[n+'/'+base+str(rank)]=(1-errors/g[nq:].square().flatten(1).sum(1).clamp_min(1e-30)).cpu().tolist()
                    del g,dense,X,low
                del wide,p,q
            del raw,flat;torch.cuda.empty_cache()
            progress(R,j+1,len(names),f'joint_grams_block_{block}')
        tmp=fp.with_suffix('.partial.npz');np.savez_compressed(tmp,**grams);os.replace(tmp,fp)
        put(marker,{'block':block,'plan_sha256':sha(D/'plan.json'),'sha256':sha(fp),'checks':checks,'elapsed_job_seconds':time.perf_counter()-start,'identity':ident,'energy':energy})
    analyze()

def analyze():
    import numpy as np
    from scipy.stats import spearmanr
    plan=get(D/'plan.json');nq=len(plan['queries']);n=32;qs=np.arange(nq);cs=np.arange(nq,nq+n);ts=np.arange(nq+n,nq+80)
    scores={};lam={};calibration={}
    for depth in BLOCKS:
        f=D/f'gram-{depth:02d}.npz';mark=get(f.with_suffix('.json'));assert mark['plan_sha256']==sha(D/'plan.json') and mark['sha256']==sha(f)
        with np.load(f) as arr:
            for key in arr.files:
                name,cfg=key.split('/')
                if name not in lam:lam[name]=float(.5*np.trace(arr[name+'/raw'][np.ix_(cs,cs)])/(n*n))
                l=lam[name];K=arr[key];dot=K[np.ix_(qs,ts)]
                ridge=(dot-K[np.ix_(qs,cs)]@np.linalg.solve(K[np.ix_(cs,cs)]+np.eye(n)*n*l,K[np.ix_(cs,ts)]))/l
                for mode,vec in [('dot',dot),('ridge',ridge)]:scores.setdefault((mode,cfg),np.zeros_like(vec))[:]+=vec
        calibration[str(depth)]=mark['checks']
    def stats(raw,est):
        a=np.argsort(-raw,kind='stable');b=np.argsort(-est,kind='stable')
        return {'spearman':float(spearmanr(raw,est).statistic),'pearson':float(np.corrcoef(raw,est)[0,1]),
                'rel_l2':float(np.linalg.norm(raw-est)/np.linalg.norm(raw)),
                'top10':len(set(a[:10])&set(b[:10])),'bottom10':len(set(a[-10:])&set(b[-10:])),
                'estimated_top1_true_rank':int(np.where(a==b[0])[0][0]+1)}
    detail={};summary={};bud={}
    layers=get(run_path('pilot')/'result.json')['projection']['layers']
    for w in WIDTHS:
        for r in [*RANKS,'dense']:
            sz=sum((4*w*w*l['projected_input_dim']*l['projected_output_dim'] if r=='dense' else
                    2*r*w*(l['projected_input_dim']+l['projected_output_dim'])) for l in layers)
            bud[f'w{w}-{r}']={'bytes_per_unit_all_252_matrices':sz,'GiB_at_19968':sz*19968/(2**30)}
    for mode in ['dot','ridge']:
        detail[mode]={};summary[mode]={}
        for seed in SEEDS:
            for width in WIDTHS:
                for rank in [*RANKS,'dense']:
                    key=f's{seed}-w{width}-{rank}';per={}
                    for i,q in enumerate(plan['queries']):
                        raw=scores[(mode,'raw')][i];v=scores[(mode,key)][i]
                        per[q['id']]=stats(raw,v)
                        per[q['id']]['vs_uncompressed_same_width']=stats(scores[(mode,f's{seed}-w{width}-dense')][i],v)
                    detail[mode][key]=per
                    vv=list(per.values());rho=[a['spearman'] for a in vv];top=[a['top10'] for a in vv]
                    summary[mode][key]={'median_spearman':float(np.median(rho)),'min_spearman':min(rho),'median_top10':float(np.median(top)),
                        'min_top10':min(top),'median_bottom10':float(np.median([a['bottom10'] for a in vv])),
                        'median_rel_l2':float(np.median([a['rel_l2'] for a in vv])),
                        'passes':bool(np.median(rho)>=.9 and min(rho)>=.8 and np.median(top)>=7),
                        'passes_all_heads':bool(np.median(rho)>=.9 and min(rho)>=.8 and min(top)>=7)}
    put(D/'comparison.json',{'per_query':detail,'summaries':summary,'same_lambda_by_module':lam,'storage_budget':bud,'parity_checks':calibration})
    np.savez_compressed(D/'paired-scores.npz',**{m+'__'+k:v for (m,k),v in scores.items()})
    report(summary,detail,bud)
    def both(mode,w,r):return all(summary[mode][f's{seed}-w{w}-{r}']['passes'] for seed in SEEDS)
    metrics={'curvature_rows':32,'ranked_source_rows':48,'previously_unseen_distinct_sources':80,'original_modules':21,'queries':nq,'seeds':len(SEEDS),
             'ridge_both_seeds_passing_configs':sum(both('ridge',w,r) for w in WIDTHS for r in [*RANKS,'dense']),
             'dot_both_seeds_passing_configs':sum(both('dot',w,r) for w in WIDTHS for r in [*RANKS,'dense']),
             'current_1x_rank4_ridge_both_seeds_pass':int(both('ridge',1,4)),'8x_rank4_ridge_both_seeds_pass':int(both('ridge',8,4))}
    progress(R,3,3,'joint_grid_evaluated');finish(R,{'metrics':metrics,'report':'REPORT.md','all_query_results':'comparison.json'})


def report(summary,detail,budget):
    import numpy as np
    doc=['# 投影宽度与训练存储秩一起变化的真实梯度比较','',
         '本次使用原 H200 索引没有覆盖过的 80 个不同训练源行，均在同一 H200 数值设置下重新反传。32 个 turn 独立估计经验曲率，另 48 个直接比较训练排序。参考为三个固定 block 共 21 个完整线性权重矩阵、每层相同阻尼的未投影精确 Gram 解。三个行为 query 保持完整梯度。训练侧先投影，再按所列秩压缩为 BF16 因子；曲率样本和待排序样本使用相同压缩方式。','',
         '宽度代表每个输入、输出投影轴相对当前配置的倍数，投影空间维数按平方增长。每格是三 query 的中位 Spearman / 中位正向前10重合数，括号勾选表示同时通过事前中位相关、逐题相关和中位头部重合三项。普通点积和预条件归因独立判定。','']
    for mode in ['ridge','dot']:
        doc+=['## '+('固定原始阻尼的 ridge' if mode=='ridge' else '普通梯度点积'),'',
             '| 每轴宽度 | 训练存储 | seed 42（ρ / 前10） | seed 314（ρ / 前10） | 两 seed 都通过 | 19,968 条若按全部 252 个矩阵存储 |','|---:|---|---|---|---|---:|']
        for w in WIDTHS:
            for r in [*RANKS,'dense']:
                ss=[summary[mode][f's{s}-w{w}-{r}'] for s in SEEDS]
                cells=[f"{x['median_spearman']:.3f} / {x['median_top10']:.0f}"+(' ✓' if x['passes'] else '') for x in ss]
                doc.append(f"| {w}× | {r} | {cells[0]} | {cells[1]} | {'是' if all(x['passes'] for x in ss) else '否'} | {budget[f'w{w}-{r}']['GiB_at_19968']:.1f} GiB |")
        passed=[(budget[f'w{w}-{r}']['GiB_at_19968'],w,r) for w in WIDTHS for r in [*RANKS,'dense'] if
                all(summary[mode][f's{s}-w{w}-{r}']['passes'] for s in SEEDS)]
        if passed:
            size,w,r=min(passed,key=lambda t:t[0]);doc+=['',f'两种 seed 都过线的最低存储组合是每轴 {w}×、训练存储 {r}，假设保存 19,968 个全深度单元需约 {size:.1f} GiB。']
        else:doc+=['','本面板中没有两种 seed 都达到全部预设门槛的组合。']
        doc+=['']
    doc+=['## 应怎样使用这个面板','',
          '每条训练样本的存储字节按 LoRIF 的 252 个 BF16 左、右因子核算；dense 行是假设保存 FP32 投影梯度。表内 GiB 是预算外推，未建立这些配置的全库索引。实际比较同一份 48 个候选、3 个 query、3 个固定深度，不能将小面板百分比直接当作全深度全库前十重合。','',
          '严格口径（所有三个 query 的前10均至少重合7个）以及每个配置相对同宽未压缩矩阵的额外损失见完整 JSON。','',
          '[全部逐题排名指标及阻尼](comparison.json) · [冻结的来源与任务](plan.json) · [事前门槛](PROTOCOL.md)']
    (D/'REPORT.md').write_text('\n'.join(doc)+'\n')

if __name__=='__main__':
    if sys.argv[1]=='register':register()
    elif sys.argv[1]=='analyze':analyze()
    else:collect()

