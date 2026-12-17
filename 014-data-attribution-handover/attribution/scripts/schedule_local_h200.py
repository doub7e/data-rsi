"""Score verified local native date spans with the existing full LoRIF index."""
import argparse
from collections import Counter

from common import CONFIG, ROOT, finish, get, now, progress, put, run_path, sha, state
from same_prefix_query import make_plan
from schedule_local_spans import completion_span

RUN = 'schedule-same-prefix-action-h200'
SOURCE = 'schedule-same-prefix-sampling'
BASELINE = 'schedule-same-prefix-h200'
JOB = 'lorif-schedule-action-1205'
SCOPES = ('date_end_expression',)


def register():
    d = run_path(RUN)
    if (d/'run.json').exists():
        return
    original = run_path(SOURCE)
    home = get(original/'run.json')
    m = {'schema_version':1,'id':RUN,'kind':'analysis','status':'planned','created_at':now(),
         'title':'LoRIF · 仅对实际日期结束表达式计算同前缀梯度 · H200',
         'tags':['lorif','same-prefix','native-tokens','h200'],
         'job':{'provider':'runai','name':JOB,'namespace':'runai-cvlab-shuli'},
         'parameters':{'original_sampling':SOURCE,'whole_reply_reference':BASELINE,'model_revision':home['parameters']['model_revision'],
                        'scope':'Unique observed AST producer of the end field. Same rule on both sides; loss averages the exact native token span.'},
         'sources':{k:f'runs/{RUN}/{v}.json' for k,v in [('status','state'),('progress','progress'),('results','result')]},
         'artifacts':[{'label':label,'path':f'runs/{RUN}/{file}'} for label,file in [
            ('逐条原生 token 范围及未对齐原因','span-audit.json'),('冻结的同前缀权重','query-plan.json'),
            ('全库评分','scores.npz'),('原始召回上下文','retrieval.json'),('完整结果','REPORT.md')
         ]]}
    put(d/'run.json',m)
    state(RUN,'planned','exact_end_expression_symmetrically_defined')


def submit():
    from supervise import call,jobs

    d = run_path(RUN)
    assert (d/'run.json').is_file()
    if JOB in jobs() or (d/'complete.json').is_file():
        return
    reference = run_path(BASELINE)
    prior = get(reference/'run.json')['job']['name']
    cmd = get(reference/'attempts'/f'{prior}.json')['command'].copy()
    cmd[cmd.index('--name')+1] = JOB
    cmd[-3:] = [str(ROOT/'scripts/run_schedule_local_h200.sh').replace('/mnt/cvlab/scratch','/scratch',1)]
    put(d/'attempts'/f'{JOB}.json', {'at':now(),'command':cmd})
    print(call(cmd,90),flush=True)
    if get(d/'state.json')['state']=='planned':
        state(RUN,'queued','submitted',job=JOB)


def compute():
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from safetensors.torch import load_file,save_file
    import same_prefix_attribution as all_scores

    d = run_path(RUN)
    source = run_path(SOURCE)
    pack_path = source/'matched-audit-pack.json'
    pack = get(pack_path)
    rows = {r['id']:r for r in get(source/'adjudicated.json')['samples']}
    tok = AutoTokenizer.from_pretrained(ROOT/get(run_path('assets')/'result.json')['model_path'],local_files_only=True)
    state(RUN,'running','verify_native_date_end_token_alignment')
    span_summary = {}
    valid = Counter()
    for r in pack['samples']:
        label = r['behavior']
        if label is None:
            continue
        path = ROOT/r['source']
        assert sha(path)==r['source_sha256']
        native = get(path)['native']
        assert native['completion_token_ids']==r['completion_token_ids'] and native['prompt_token_ids']==r['prompt_token_ids']
        try:
            span = completion_span(tok,r['completion_token_ids'],rows[r['id']]['observed'])
        except ValueError as e:
            span_summary[r['id']]={'error':str(e),'behavior':label,'prefix_id':r['prefix_id']}
            r['behavior']=None
            continue
        r['date_end_span']=span['completion_token_span']
        span_summary[r['id']]={**span,'behavior':label,'prefix_id':r['prefix_id']}
        valid[f"{r['prefix_id']}:{label}"] += 1
    put(d/'span-audit.json',{'source':str(pack_path.relative_to(ROOT)),'source_sha256':sha(pack_path),
                            'spans':span_summary,'valid_by_prefix_and_side':dict(valid)})
    plan = make_plan(pack)
    plan.update(profile='h200',view='date_end_expression',query_pack_sha256=sha(pack_path))
    plan_path=d/'query-plan.json'
    if plan_path.is_file():
        assert get(plan_path)==plan
    else:
        put(plan_path,plan)
    torch.set_num_threads(4)
    torch.manual_seed(CONFIG['projection_seed'])
    torch.backends.cuda.matmul.allow_tf32=False
    layers, identity, attention, vector, collector, index, cv = all_scores.profile(RUN,'h200')
    dims=[l['projected_input_dim']*l['projected_output_dim'] for l in layers]
    names=list(plan['contrasts'])
    acc=torch.zeros((len(names),sum(dims)),device='cuda',dtype=torch.float64)
    state(RUN,'running','native_date_end_expression_gradients')
    cache=d/'elementary'
    cache.mkdir(exist_ok=True,parents=True)
    digest=sha(plan_path)
    for i,row in enumerate(plan['query_samples'],1):
        a,b=row['date_end_span']
        prefix=row['prompt_token_ids']
        ids=prefix+row['completion_token_ids']
        f=cache/f'{i:03d}.safetensors'
        rec=f.with_suffix('.json')
        if f.is_file() and rec.is_file():
            proof=get(rec)
            assert proof['plan_sha256']==digest and proof['sha256']==sha(f) and proof['id']==row['id']
            g=load_file(f)['gradient']
        else:
            g,loss=vector(ids,len(prefix)+a,len(prefix)+b)
            temp=f.with_suffix('.partial')
            save_file({'gradient':g.float().cpu()},str(temp))
            temp.replace(f)
            put(rec,{'id':row['id'],'plan_sha256':digest,'sha256':sha(f),'nll':float(loss)})
        assert torch.isfinite(g).all()
        g=g.cuda()
        for k,name in enumerate(names):
            w=plan['contrasts'][name].get(row['id'],0.0)
            if w:
                acc[k].add_(g,alpha=w)
        progress(RUN,i,len(plan['query_samples']),'native_date_end_expression_gradients',sample_id=row['id'])
    for h in collector.handles:
        h.remove()
    del vector,collector
    torch.cuda.empty_cache()
    ids,factors=index()
    exact,dot,checks=all_scores.solve(RUN,acc[None],dims,layers,ids,factors,cv)
    m,p,n=(names.index(k) for k in ('mean','present','absent'))
    assert np.allclose(exact[:,m],exact[:,p]-exact[:,n],rtol=1.e-6,atol=1.e-8)
    all_scores.SCOPES=SCOPES
    all_scores.retrieve(d,'h200',ids,exact,dot,names)
    partial=d/'scores.partial.npz'
    np.savez_compressed(partial,scope=SCOPES,query=names,source_id=ids,exact=exact,dot=dot)
    partial.replace(d/'scores.npz')
    put(d/'curvature-summary.json',{'stats':checks})
    raw=acc.cpu().numpy()
    metrics={'full_index_turns':len(ids),'labeled_aligned_replies':len(plan['query_samples']),
             'unambiguously_aligned_replies':sum(valid.values()),'paired_prefixes':len(plan['paired_prefixes']),
             'unscoped_labeled_replies':len(span_summary),'maximum_exact_solve_residual':max(x['solve_residual'] for x in checks)}
    details={}
    if {'split_a','split_b'}<=set(names):
        a,b=(names.index(k) for k in ('split_a','split_b'))
        details.update(all_scores.comparison(exact[0,a],exact[0,b]))
        details['gradient_cosine']=all_scores.cosine(raw[a],raw[b])
        metrics.update(split_half_gradient_cosine=details['gradient_cosine'],split_half_score_spearman=details['spearman'],
                       split_half_top20_overlap=details['shared_top_20'])
    with np.load(run_path(BASELINE)/'scores.npz',allow_pickle=False) as base:
        assert base['source_id'].tolist()==ids
        whole=base['exact'][0,base['query'].tolist().index('mean')]
        vs_whole=all_scores.comparison(exact[0,m],whole)
    doc=['# 同一实际回复的日期结束表达式',
         '',
         '只监督模型实际写进可解析命令的日期结束表达式。用 AST 找到最终结束值的来源。对两侧使用同一定位规则，并从原始 completion token 证明字符边界。原前缀和这个表达式之前的生成内容全部留作上下文。',
         '',
         f"在原 {len(span_summary)} 条已判定回复中成功对齐 {sum(valid.values())} 条。两侧和两段前缀仍按各自样本平均后等权合并。",
         '',
         f"两个独立种子组的梯度余弦为 {details.get('gradient_cosine')}，全库排名 Spearman 为 {details.get('spearman')}，前 20 重合 {details.get('shared_top_20')}。",
         '',
         f"和原完整回复排名的 Spearman 为 {vs_whole['spearman']}，前 20 重合 {vs_whole['shared_top_20']}。",
         '',
         '[原始表达式及 token](span-audit.json) · [原始训练头尾](retrieval.json)']
    (d/'REPORT.md').write_text('\n'.join(doc)+'\n')
    finish(RUN,{'metrics':metrics,'seed_split':details,'versus_full':vs_whole,'profile':identity,'attention':attention,
                'score_sha256':sha(d/'scores.npz')})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('register','submit','compute'))
    globals()[p.parse_args().action]()
