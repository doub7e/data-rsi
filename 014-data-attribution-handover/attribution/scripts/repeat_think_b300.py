"""Recompute controlled marker-only queries on the native B300 trajectory index."""
import os
import sys
from collections import defaultdict

from common import CONFIG, ROOT, finish, get, now, put, run_path, sha, state

RUN = 'think-repeat-controlled-b300'
DEST = run_path(RUN)
CONTROL = run_path('think-repeat-common-opening-control')
ORIGINAL = run_path('think-repeat-same-prefix-attribution')
JOB = 'lorif-think-controlled-b300-1205'
NAMES = ('A:fresh','B:fresh','B:fresh_even','B:fresh_odd','B:archive_overlap','B:fresh_overlap',
         'A:format:monorepo-changelog-cli--s02--c003')
INDEX = run_path('trajectory-index')/'factors'


def register():
    if (DEST/'run.json').exists():
        return
    assert (CONTROL/'complete.json').is_file()
    protocol={'groups':NAMES,'opening_plan_sha256':sha(CONTROL/'opening-plan.json'),
              'native_query_sha256':sha(ORIGINAL/'query-pack.json'),
              'b300_index_sha256':sha(INDEX/'manifest.json'),
              'mask':'native completion-relative later_tags, with each example given same mask fraction of its full original length',
              'normalization':'Reuse exact A/B coefficients and pair denominators; recompute every new query gradient on B300.',
              'launch_dependency':'H200 raw source decomposition and independent-seed validation first'}
    put(DEST/'protocol.json',protocol)
    put(DEST/'run.json',{'schema_version':1,'id':RUN,'title':'LoRIF · 重复 think 的开头与长度控制 · B300 全轨迹库',
                       'kind':'analysis','status':'planned','created_at':now(),
                       'job':{'provider':'runai','namespace':'runai-cvlab-shuli','name':JOB},
                       'parameters':{'checkpoint':CONFIG['model_revision'],'trajectories':9437,'source':CONTROL.name,'query_groups':NAMES},
                       'sources':{k:f'runs/{RUN}/{v}.json' for k,v in [('status','state'),('progress','progress'),('results','result')]},
                       'artifacts':[{'label':l,'path':f'runs/{RUN}/{f}'} for f,l in [
                           ('protocol.json','冻结的 H200 原样本与 B300 索引'),
                           ('scores.npz','全部 9,437 轨迹分数'),
                           ('retrieval.json','真实轨迹及排名'),
                           ('REPORT.md','开头和长度控制结果'),
                       ]]})
    (DEST/'attempts').mkdir(exist_ok=True)
    state(RUN,'planned','wait_for_h200_replication')


def submit():
    from supervise import call,jobs,PROJECT

    assert (run_path('think-repeat-top-training-regions')/'complete.json').is_file()
    assert (run_path('think-repeat-heldout-attribution')/'complete.json').is_file()
    if JOB in jobs() or (DEST/'complete.json').is_file():
        return
    cfg=get(ROOT/'configs/trajectory-index.json')
    cmd=['runai','submit','-p',PROJECT,'--name',JOB,'--image',cfg['image'],'--image-pull-policy','IfNotPresent',
         '--node-pools','b300','--gpu','1','--cpu','8','--memory','48G','--large-shm','--backoff-limit','0',
         '--run-as-uid','223974','--run-as-gid','11166','--environment','USER=shuli','--environment','LOGNAME=shuli',
         '--existing-pvc','claimname=cvlab-scratch,path=/scratch','--command','--','/bin/bash',
         str(ROOT/'scripts/run_repeat_think_b300.sh').replace('/mnt/cvlab/scratch','/scratch',1)]
    put(DEST/'attempts'/f'{JOB}.json',{'command':cmd,'at':now()})
    print(call(cmd,90))
    state(RUN,'queued','submitted',job=JOB)


def load_rows():
    protocol=get(DEST/'protocol.json')
    assert sha(CONTROL/'opening-plan.json')==protocol['opening_plan_sha256']
    assert sha(ORIGINAL/'query-pack.json')==protocol['native_query_sha256']
    assert sha(INDEX/'manifest.json')==protocol['b300_index_sha256']
    matched=get(CONTROL/'opening-plan.json')
    pack=get(ORIGINAL/'query-pack.json')
    candidates={row['id']:row for row in pack['rows']}
    weights=defaultdict(list)
    terms={}
    for j,k in enumerate(NAMES):
        terms[k]=matched['groups'][k]['terms']
        for key,w in terms[k].items():
            weights[key].append((j,w))
    rows=[]
    for key,options in weights.items():
        src=candidates[key]
        n=len(src['prompt_token_ids'])
        m=len(src['completion_token_ids'])
        spans=tuple((n+a,n+b) for a,b in src['scopes']['later_tags'])
        count=sum(b-a for a,b in spans)
        if not count:
            continue
        assert all(n+2<=a<b<=n+m for a,b in spans)
        rows.append(({'id':key,'ids':src['prompt_token_ids']+src['completion_token_ids'],
                      'target_start':n,'target_end':n+m},
                      {spans:[(j,w*count/m,'later_tags') for j,w in options]}))
    spec={**protocol,'aggregate_ids':list(NAMES),'selected_weights':terms,
          'implementation_sha256':sha(ROOT/'scripts/repeat_think_b300.py')}
    return rows,spec


def raw_records(needed):
    import pyarrow.parquet as pq

    offset=0
    out={}
    for item in get(run_path('assets')/'result.json')['dataset_files']:
        path=ROOT/item['path']
        assert sha(path)==item['sha256']
        pf=pq.ParquetFile(path)
        columns=['conversations']+(['task'] if 'task' in pf.schema_arrow.names else [])
        for group in range(pf.num_row_groups):
            n=pf.metadata.row_group(group).num_rows
            use={i for i in needed if offset<=i<offset+n}
            if use:
                table=pf.read_row_group(group,columns=columns)
                for row in use:
                    out[row]={'row':row,'source':item,**table.slice(row-offset,1).to_pylist()[0]}
            offset+=n
        if set(out)==needed:
            break
    assert set(out)==needed
    return out


def report(ids,result,checks,rows_count):
    import numpy as np
    from same_prefix_attribution import comparison

    def head(k, bottom=False):
        x=result[k]
        order=np.argsort(x if bottom else -x,kind='stable')[:12]
        return [{'row':ids[i],'score':float(x[i]),'rank_from_tail' if bottom else 'rank':j+1}
                for j,i in enumerate(order)]
    rankings={k:{'top':head(i),'bottom':head(i,True)} for i,k in enumerate(NAMES)}
    needed={s['row'] for k in NAMES[:2] for d in rankings[k].values() for s in d}
    raw=raw_records(needed)
    old=get(CONTROL/'head-evidence.json')
    lookup={r['turn']:r['published_row'] for r in old['rows']}
    selected={lookup[k] for k in old['raw_top10']['B:fresh']['later_tags']}
    put(DEST/'retrieval.json',{'rankings':rankings,'sources':raw,
                              'h200_top10_corresponding_trajectory_rows':sorted(selected)})
    combos=[(0,1),(2,3),(4,5)]
    stats=[{'left':NAMES[i],'right':NAMES[j],**comparison(result[i],result[j])} for i,j in combos]
    put(DEST/'score-check.json',{'layers':checks,'rank_comparisons':stats})
    report=['# B300 全轨迹 · 重复 think 的控制后后续标签归因','',
            '原始 H200 的生成回复、后续标签 mask、开头控制与长度匹配权重全部固定。每个 query 梯度在 B300 上重新计算，再用 B300 的经验曲率给完整 9,437 条训练轨迹打分。','',
            '| 比较 | 排名 Spearman | Top20 重合 |','| --- | ---: | ---: |']
    for row in stats:
        report.append(f"| {row['left']} / {row['right']} | {row['spearman']:+.4f} | {row['shared_top_20']} |")
    report.extend(['','## 长度配对主榜','','| 排名 | 原始数据行 | 分数 | 任一 H200 前十训练 turn 所在行 |','| ---: | ---: | ---: | --- |'])
    for row in rankings['B:fresh']['top']:
        report.append(f"| {row['rank']} | {row['row']} | {row['score']:+.6f} | {'是' if row['row'] in selected else '否'} |")
    report.extend(['','[真实轨迹与完整榜头尾](retrieval.json) · [全库分数](scores.npz)'])
    (DEST/'REPORT.md').write_text('\n'.join(report)+'\n')
    finish(RUN,{'metrics':{'full_trajectories':len(ids),'native_replies':rows_count,'controlled_directions':len(NAMES),
                           'h200_source_row_overlap_top12':sum(x['row'] in selected for x in rankings['B:fresh']['top'])},
                'report':'REPORT.md'})


def compute():
    import numpy as np
    import torch
    import behavior_scale_b300 as b
    from same_prefix_attribution import solve
    from attribution_compat import require_cuda_profile

    b.RUN,b.DEST=RUN,DEST
    require_cuda_profile('trajectory-b300')
    torch.set_num_threads(4)
    torch.manual_seed(CONFIG['projection_seed'])
    torch.backends.cuda.matmul.allow_tf32=False
    rows,spec=load_rows()
    manifest=get(INDEX/'manifest.json')
    assert manifest['num_examples']==9437
    layers=manifest['layers']
    dims=[l['projected_input_dim']*l['projected_output_dim'] for l in layers]
    tangent=b.gradients(rows,spec,manifest)
    query=torch.cat([tangent[l['name']].flatten(1) for l in layers],dim=1)[None].double()
    del tangent
    torch.cuda.empty_cache()
    factors,_=b.load_factors(manifest,run=RUN)
    ids=list(range(manifest['num_examples']))
    cv=get(run_path('behavior-scale-b300')/'curvature-summary.json')
    exact,dot,checks=solve(RUN,query,dims,layers,ids,factors,cv)
    tmp=DEST/'scores.partial.npz'
    np.savez_compressed(tmp,exact=exact[0],dot=dot[0],names=NAMES,trajectory_index=ids)
    os.replace(tmp,DEST/'scores.npz')
    report(ids,exact[0],checks,len(rows))


if __name__=='__main__':
    {'register':register,'submit':submit,'compute':compute}[sys.argv[1]]()
