"""B300-only audit of the archived trajectory score curvature; no model or index refit."""
import sys,os,time
from common import ROOT,now,get,put,run_path,sha,progress,state,finish

R='lorif-b300-exact-calibration'
D=run_path(R)
JOB='lorif-b300-exact-1204'
QS=[('repeat rejection, full','behavior-scale-b300','full__hard_rejection__mean'),
    ('warning, full','behavior-scale-b300','full__warning_vs_strict__mean'),
    ('Python heredoc, action','behavior-scale-b300','action__python_heredoc__mean'),
    ('field selection, action','outcome-field-selection-b300','action__natural__mean')]

def register():
    if not (D/'run.json').exists():
        put(D/'run.json',{'id':R,'schema_version':1,'kind':'analysis','created_at':now(),'status':'planned',
            'title':'LoRIF · B300 9437 条整轨迹的曲率近似与同阻尼精确解',
            'parameters':{'queries':QS,'index_examples':9437,'fixed_damping':'per layer from archived original rank-128 scores','reference':'FP64 full regularized Gram solve of original projected rank-4 trajectory factors','model_or_index_rebuilt':False},
            'sources':{k:f'runs/{R}/{v}.json' for k,v in [('status','state'),('results','result'),('progress','progress')]},
            'artifacts':[{'label':'口径及来源','path':f'runs/{R}/PROTOCOL.md'},{'label':'全库对应排名与两端样本','path':f'runs/{R}/NUMERICS.md'},
                         {'label':'前列源轨迹和任务','path':f'runs/{R}/heads.json'},{'label':'逐项分数误差和实测耗时','path':f'runs/{R}/metrics.json'},
                         {'label':'B300 校准结论','path':f'runs/{R}/REPORT.md'}]})
        (D/'PROTOCOL.md').write_text('''在同一个 B300 上读取完整 9,437 轨迹的 BF16 rank-4 因子，核实索引和 query 的模型、运行时、投影矩阵哈希一致。只载入 B300 独立重算并由哈希校验的四个 query，不移用 H200 query 梯度。前三个采用 behavior-scale 原版配对，不等于 H200 扩大 242 回复的同名 query；第四个是一题两条实际模型回复。\n每一层以原作业已存的 λ，做秩128的原尾部修正和 FP64 完整 Gram 直接求解。核查原分数、求解残差、两个尾部的前10/20/100以及全库相关和相对L2误差。预定门槛为逐query Spearman≥0.95、原始两端top10与精确解均重合≥8、相对L2≤0.20。另读取每个 query 原排序和精确排序的原始头部轨迹标识与任务标题，完整轨迹分数不对应某个特定 turn。计时单独记录校验/载入和两种评分。''')
        state(R,'planned','four_b300_queries_frozen')
        for _,source,k in QS:
            rr=run_path(source);m=get(rr/'query-runtime.json')
            assert m['identity']['profile_id']=='trajectory-b300' and k in m['names']
    from supervise import call,jobs
    from supervise_behavior_scale import b300_cmd
    cmd=b300_cmd(JOB);cmd[-1]=str(ROOT/'scripts/run_b300_exact_calibration.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    m=get(D/'run.json');m['job']={'provider':'runai','name':JOB,'namespace':'runai-cvlab-shuli'};put(D/'run.json',m)
    if JOB not in jobs() and not (D/'complete.json').exists():
        put(D/'attempts'/f'{JOB}.json',{'at':now(),'command':cmd});print(call(cmd,90));state(R,'queued','submitted',job=JOB)

def compute():
    import numpy as np
    import torch
    from safetensors import safe_open
    from attribution_compat import require_attribution_compatibility,require_cuda_profile
    from completion_b300_attribution import INDEX,load_factors
    from lorif_b300_exact_finish import metrics as common_metrics
    from lorif.curvature import fit_curvature
    from lorif.factors import Factors
    torch.set_num_threads(4);torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False
    identity=require_cuda_profile('trajectory-b300')
    t0=time.perf_counter();man=get(INDEX/'manifest.json');assert man['num_examples']==9437
    layers=man['layers'];assert len(layers)==252
    paths={};inds=[];arch={};options=None;refs=[];fingerprints={}
    for label,source,k in QS:
        rr=run_path(source);meta=get(rr/'query-runtime.json')
        require_attribution_compatibility(man['metadata'],meta['identity'])
        loc=rr/'query-gradients.safetensors'
        if source not in paths:
            assert meta['gradient_file_sha256']==sha(loc)
            paths[source]=loc
            cv=get(rr/'curvature-summary.json');rows=cv.get('layers',cv.get('stats'))
            arch[source]={s['layer']:s for s in rows}
            if options is None:options=cv['options']
            else:assert options==cv['options']
            fingerprints[source]={'query_file_sha256':meta['gradient_file_sha256'],'score_file_sha256':sha(rr/'scores.npz'),'curvature_archive_sha256':sha(rr/'curvature-summary.json'),'gpu':meta['identity']['gpu_name']}
        inds.append(meta['names'].index(k))
        with np.load(rr/'scores.npz',allow_pickle=False) as a:
            assert a['trajectory_index'].tolist()==list(range(9437))
            refs.append(a['lorif'][a['query_id'].tolist().index(k)].astype(np.float64))
    ref=np.stack(refs);opt=options
    state(R,'running','verify_stored_b300_index_and_queries');F,ledger=load_factors(man,run=R)
    torch.cuda.synchronize();loadsec=time.perf_counter()-t0
    initial_gib=torch.cuda.memory_allocated()/2**30;torch.cuda.reset_peak_memory_stats()
    vectors={}
    for f,path in paths.items():
        with safe_open(path,framework='pt',device='cpu') as handle:
            for j,(_,source,k) in enumerate(QS):
                if source==f:
                    for layer in layers:
                        n=layer['name'];vectors[j,n]=handle.get_slice(n)[inds[j]:inds[j]+1].reshape(-1).contiguous()
    a=np.zeros_like(ref);b=np.zeros_like(ref);times=[]; signature={'index':sha(INDEX/'manifest.json'),'queries':QS,'sources':fingerprints}
    store=D/'blocks';store.mkdir(exist_ok=True);begin=0
    for p in sorted(store.glob('*.json')):
        v=get(p)
        if v['signature']!=json_signature(signature):raise ValueError('Stale prior block: '+str(p))
        f=p.with_suffix('.npz');assert v['sha256']==sha(f)
        with np.load(f,allow_pickle=False) as part:a=part['rank128'];b=part['exact']
        times=v['times'];begin=v['end']
    for li,layer in enumerate(layers):
        n=layer['name'];f=F.pop(n)
        if li<begin:continue
        lam=arch[QS[0][1]][n]['damping'];assert all(abs(arch[x][n]['damping']-lam)<=max(1e-15,lam*1e-4) for x in paths)
        q=torch.stack([vectors[j,n] for j in range(len(QS))]).float().cuda()
        def batches():
            for i in range(0,9437,4096):yield Factors(f.left[i:i+4096],f.right[i:i+4096])
        torch.cuda.synchronize();start=time.perf_counter()
        G=f.to(dtype=torch.float32).dense().flatten(1);g=G.double();qd=q.double()
        C=g.T@g;lam_from_trace=float(C.diagonal().sum())*opt['damping_multiplier']/C.shape[0]
        C.diagonal().add_(lam);ch=torch.linalg.cholesky(C)
        w=torch.cholesky_solve(qd.T.contiguous(),ch).T.contiguous()
        direct=w@g.T;torch.cuda.synchronize();dt=time.perf_counter()-start
        res=float((w@C-qd).norm()/qd.norm());b+=direct.cpu().numpy()
        del C,ch,g,qd,w,direct
        torch.cuda.synchronize();start=time.perf_counter()
        cur=fit_curvature(batches,f.shape,num_examples=9437,rank=128,oversample=opt['oversample'],num_power_iterations=opt['num_power_iterations'],damping_multiplier=opt['damping_multiplier'],mode=opt['mode'],seed=opt['seed'],device='cuda:0',dtype=torch.float32)
        assert abs(cur.damping-lam)/lam<1.e-4
        qv=q@cur.right_vectors
        inv=(q-qv@cur.right_vectors.T)/(cur.tail_variance+lam)+(qv/(cur.singular_values.square()+lam))@cur.right_vectors.T
        approx=inv@G.T;torch.cuda.synchronize();at=time.perf_counter()-start
        a+=approx.cpu().numpy()
        times.append({'layer':n,'projection_dimension':G.shape[1],'direct_sec':dt,'rank128_sec':at,'solve_relative_residual':res,'lambda_relative_error':abs(lam-lam_from_trace)/lam})
        del G,q,cur,inv,approx
        if (li+1)%28==0 or li+1==len(layers):
            f=store/f'{li+1:03d}.npz';tmp=f.with_suffix('.partial.npz');np.savez(tmp,rank128=a,exact=b);os.replace(tmp,f)
            put(f.with_suffix('.json'),{'signature':json_signature(signature),'sha256':sha(f),'end':li+1,'times':times});progress(R,li+1,len(layers),'regularized_full_gram_by_layer');print('layers',li+1,flush=True)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    np.savez_compressed(D/'full-rankings.npz',rank128=a,exact=b,historical=ref,source_row=np.arange(9437),query_id=np.array([k for _,_,k in QS]))
    metrics={label:{'replay':common_metrics(a[j],ref[j]),'comparison':common_metrics(a[j],b[j])} for j,(label,_,_) in enumerate(QS)}
    for label,z in metrics.items():assert z['replay']['relative_l2']<.002,(label,z['replay'])
    residual=max(v['solve_relative_residual'] for v in times);assert residual<1e-7
    costs={'exact_seconds':sum(t['direct_sec'] for t in times),'rank128_seconds':sum(t['rank128_sec'] for t in times),
          'factor_load_and_source_verification_seconds':loadsec,'elapsed_main_compute_seconds':time.perf_counter()-t0,
          'loaded_bank_gib':initial_gib,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
          'max_relative_linear_solve_residual':residual,'max_relative_damping_vs_trace':max(x['lambda_relative_error'] for x in times)}
    put(D/'metrics.json',{'queries':metrics,'costs':costs,'per_layer':times,'source_fingerprints':fingerprints,'identity':identity})
    extract_heads(a,b,ledger)
    render()

def json_signature(s):
    import json,hashlib
    return hashlib.sha256(json.dumps(s,sort_keys=True,ensure_ascii=True,separators=(',',':')).encode()).hexdigest()

def extract_heads(a,b,ledger):
    import numpy as np,pyarrow.parquet as pq
    report={};need=set()
    for j,(label,source,k) in enumerate(QS):
        ranks={'old':np.argsort(-a[j],kind='stable'),'exact':np.argsort(-b[j],kind='stable')}
        by={t:{int(x):r+1 for r,x in enumerate(ids)} for t,ids in ranks.items()}
        heads={}
        for t,ids in ranks.items():
            heads[t]=[{'row':int(i),'rank128_rank':by['old'][int(i)],'exact_rank':by['exact'][int(i)],'rank128_score':float(a[j,i]),'exact_score':float(b[j,i])} for i in list(ids[:5])]
            need.update(x['row'] for x in heads[t])
        report[label]=heads
    data={};off=0
    for file in get(run_path('assets')/'result.json')['dataset_files']:
        pf=pq.ParquetFile(ROOT/file['path'])
        for j in range(pf.num_row_groups):
            sz=pf.metadata.row_group(j).num_rows;take=[r for r in need if off<=r<off+sz]
            if take:
                col=pf.read_row_group(j,columns=['conversations']).column(0)
                for r in take:
                    ms=col[r-off].as_py();title=ms[0]['content'].rsplit('Task Description:',1)[-1].strip().splitlines()[0]
                    data[r]={'task_title':title[:200],'assistant_turns':sum(m['role']=='assistant' for m in ms),'source_row':r,
                             'scored_assistant_tokens':ledger[r]['end']-ledger[r]['start']}
            off+=sz
    assert need==set(data)
    for heads in report.values():
        for items in heads.values():
            for x in items:x.update(data[x['row']])
    put(D/'heads.json',report)

def render():
    d=get(D/'metrics.json');heads=get(D/'heads.json');nums=d['costs']
    lines=['# B300 完整轨迹排序使用相同阻尼解曲率','',
        '复用 9,437 个既有完整轨迹因子，四个 query 都采用已保存的 B300 自身梯度。沿用原 rank-128 作业记录的逐层 λ。以原投影坐标、已压缩到 rank 4 的存储梯度为固定数据，重新拟合原 tail-corrected rank 128，再与同数据的 FP64 直接解比较。没有训练模型或重新生成索引。','',
        '|B300 query|原排名重放相对 L2|全库 Spearman|相对 L2（精确作分母）|正尾共同数 10/20/100|负尾共同数 10/20/100|','|---|---:|---:|---:|---|---|']
    passes=0
    for label,_,_ in QS:
        r=d['queries'][label];x=r['comparison'];passes+=x['spearman']>=.95 and x['top10_common']>=8 and x['bottom10_common']>=8 and x['relative_l2']<=.2
        overlaps=lambda side:' / '.join(str(x[side+str(k)+'_common']) for k in (10,20,100))
        lines.append('| '+label+f" | {r['replay']['relative_l2']:.5g} | {x['spearman']:.4f} | {x['relative_l2']:.4f} | "+overlaps('top')+' | '+overlaps('bottom')+' |')
    lines+=['','达到三个冻结门槛的 query 共 '+str(passes)+'/4。逐层直接解最大相对残差 '+f"{nums['max_relative_linear_solve_residual']:.3g}"+'。252 层四个 query 的直接解评分 '+f"{nums['exact_seconds']:.1f}"+' 秒，rank-128 评分 '+f"{nums['rank128_seconds']:.1f}"+' 秒。直接解计时含重建一次训练矩阵，rank-128 的输出复用该 FP32 训练矩阵，均含 CPU/GPU 同步且不含排队。','',
       '## 两种排序各自的第一条完整原轨迹','']
    for label,_,_ in QS:
        old=heads[label]['old'][0];ex=heads[label]['exact'][0]
        lines+=['- '+label+f"：原第 1 的源行 {old['row']}（{old['task_title']}），精确解第 {old['exact_rank']}；精确第 1 的源行 {ex['row']}（{ex['task_title']}），原排名第 {ex['rank128_rank']}。"]
    lines+=['','这里的排序单位始终是完整轨迹。parser 查询来自旧版自然配对，并非 H200 后续扩大到 242 个回复的同名查询。前五的每一条及 9,437 条原始数值另存于文件。','',
        '[两种求解各自前五](heads.json) · [逐层数值和时间](metrics.json) · [全部排名数组](full-rankings.npz)']
    (D/'NUMERICS.md').write_text('\n'.join(lines)+'\n');(D/'REPORT.md').write_text('\n'.join(lines)+'\n')
    finish(R,{'metrics':{'full_trajectories':9437,'queries':4,'layers':252,'queries_passing_all_gates':int(passes),**nums},'report':'REPORT.md','per_query':'metrics.json'})
if __name__=='__main__':register() if sys.argv[1]=='register' else compute()

