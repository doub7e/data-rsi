"""Measure within-training-turn score changes at the fixed independently computed H200 queries."""
from collections import defaultdict
import json
import os
import numpy as np
import torch
from common import ROOT,CONFIG,get,put,run_path,state,progress,finish
from attribution_compat import require_cuda_profile,require_attribution_compatibility
from collect import Rows,Collector,collect,model_and_attention
from transformers import AutoTokenizer
from llamafactory.data.template import get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments
import behavior_wrapper_gpu as shared
import tbv2_attribution as storage
from lorif.factors import Factors
from lorif.curvature import fit_curvature
from async_dispatch_cases import RUN,D,H,prepare

Q=('action__discard_vs_await__mean','action__unrelated_vs_await__mean','action__discard_vs_nowait__mean',
   'action__discard_vs_schedule__mean','full__discard_vs_await__mean')
MODES=('raw','missing','parenthesized')


def main():
    torch.set_num_threads(4);torch.manual_seed(CONFIG['projection_seed']);torch.backends.cuda.matmul.allow_tf32=False
    profile=require_cuda_profile('turn-h200'); source=run_path(H)
    assert (source/'complete.json').is_file()
    if not (D/'selection.json').is_file():raise ValueError('pre-registered selection not ready')
    previous=get(D/'selection.json')
    cases,turns=prepare();assert previous==get(D/'selection.json')
    state(RUN,'running','fixed_training_cases')
    if not cases:
        (D/'REPORT.md').write_text('按预登记规则没有合适的独立训练源行。\n')
        finish(RUN,{'metrics':{'eligible_sources':0}});return
    tok=AutoTokenizer.from_pretrained(ROOT/get(run_path('assets')/'result.json')['model_path'],local_files_only=True)
    tpl=get_template_and_fix_tokenizer(tok,DataArguments(template='qwen3_nothink'))
    model,attn=model_and_attention();assert attn=='flash_attention_2'
    col=Collector(model);profile.update(model_revision=CONFIG['model_revision'],projection_sha256_by_module=col.projection_hashes)
    require_attribution_compatibility(get(run_path('index')/'attribution-identity.json')['identity'],profile)
    layers=get(run_path('pilot')/'result.json')['projection']['layers']
    arr=defaultdict(list);saved=Rows()
    counts=[]
    for i,c in enumerate(cases):
        orig,orig_start=shared.encoded(tok,tpl,c['messages'],c['raw'])
        ws=list(saved.windows(turns[c['turn']]))
        assert len(ws)==1 and ws[0][0]==orig and ws[0][1]==orig_start
        counts.append({'turn':c['turn']})
        for mode in MODES:
            ids,start=shared.encoded(tok,tpl,c['messages'],c[mode]);assert start==orig_start and ids[:start]==orig[:start]
            assert len(ids)<=CONFIG['sequence_limit']
            count=len(ids)-start;loss,_=collect(model,col,[(ids,start)],count); counts[-1][mode]={'nll':float(loss),'tokens':count}
            for name,pair in col.factors(4).items():arr[name].append(pair)
        progress(RUN,i+1,len(cases),'three_variants_per_training_turn')
    for h in col.handles:h.remove()
    del col,model;torch.cuda.empty_cache()
    put(D/'training-runtime.json',{'identity':profile,'cases':counts})
    shared.SOURCE=source;shared.DIRECTIONS=Q
    projected=shared.queries(layers)
    storage.DEST=D;storage.RUN=RUN
    shards,ids=storage.index_snapshot()
    positions={int(v):i for i,v in enumerate(ids)}
    select=torch.tensor([positions[c['turn']] for c in cases],device='cuda')
    factors=storage.stage_factors(shards,layers,len(ids),get(run_path('pilot')/'result.json')['projection']['turns_ledger_sha256'])
    cfg=get(ROOT/'configs/async-dispatch.json')['curvature']
    stored=torch.zeros((len(Q),len(cases)),dtype=torch.float64,device='cuda')
    score=torch.zeros((len(Q),len(cases)*len(MODES)),dtype=torch.float64,device='cuda')
    for i,meta in enumerate(layers):
        name=meta['name'];f=factors.pop(name)
        def batches():
            for start in range(0,len(ids),4096):yield Factors(f.left[start:start+4096],f.right[start:start+4096])
        cur=fit_curvature(batches,f.shape,num_examples=len(ids),rank=cfg['rank'],oversample=cfg['oversample'],
            num_power_iterations=cfg['num_power_iterations'],damping_multiplier=cfg['damping_multiplier'],
            mode=cfg['mode'],seed=cfg['seed'],device='cuda',dtype=torch.float32)
        q=projected[name];qv=q@cur.right_vectors
        white=(q-qv@cur.right_vectors.T)/(cur.tail_variance+cur.damping)+(qv/(cur.singular_values.square()+cur.damping))@cur.right_vectors.T
        a,b=zip(*arr.pop(name))
        x=Factors(torch.stack(a).to('cuda',dtype=torch.float32),torch.stack(b).to('cuda',dtype=torch.float32)).dense().flatten(1)
        orig=Factors(f.left[select].to(dtype=torch.float32),f.right[select].to(dtype=torch.float32)).dense().flatten(1)
        score+=(white@x.T).double();stored+=(white@orig.T).double()
        if i%8==0:progress(RUN,i+1,len(layers),'rescore_under_identical_population_curvature')
    stored=stored.cpu().numpy();score=score.cpu().numpy().reshape(len(Q),len(cases),3)
    old=np.load(source/'scores.npz',allow_pickle=False)
    order={int(k):i for i,k in enumerate(old['turn_index'])};query={k:i for i,k in enumerate(old['query_id'].tolist())}
    results={}
    for j,k in enumerate(Q):
        vals=old['lorif'][query[k]];pop=np.sort(vals);points=[]
        for i,c in enumerate(cases):
            raw,missing,paren=map(float,score[j,i]);datum={'turn':c['turn'],'source_row':c['published_row'],'expression':c['expression'],
                'raw':raw,'missing':missing,'parenthesized':paren,'historical':float(vals[order[c['turn']]]),'original_stored':float(stored[j,i]),
                'delete_delta':missing-raw,'neutral_delta':paren-raw,
                'delete_percentile_points':100*float(np.searchsorted(pop,missing)-np.searchsorted(pop,raw))/len(pop),
                'neutral_percentile_points':100*float(np.searchsorted(pop,paren)-np.searchsorted(pop,raw))/len(pop)}
            points.append(datum)
        results[k]=points
    put(D/'score-changes.json',results)
    primary=results[Q[0]]
    lines=['# 固定训练 turn 删除 await 的定点干预','',
        '同一轮原始前缀和训练模板，重新求原文、去掉 await、保存语法树的括号改写的梯度。曲率从同一份 H200 原始训练索引重新拟合，所有选择都未读取分数。训练命令均未执行。','',
        '|真实测试 query（正端为未投递）|删除后上升|相对括号对照上升|删除中位差|括号中位差|','|---|---:|---:|---:|---:|']
    for k,items in results.items():
        lines.append(f"|{k}|{sum(p['delete_delta']>0 for p in items)}/{len(items)}|{sum(p['missing']>p['parenthesized'] for p in items)}/{len(items)}|{np.median([p['delete_delta'] for p in items]):.3f}|{np.median([p['neutral_delta'] for p in items]):.3f}|")
    lines+=['','[各训练样本分数与原始分数复算](score-changes.json) · [盲选表达式](selection.json)']
    (D/'REPORT.md').write_text('\n'.join(lines)+'\n')
    finish(RUN,{'metrics':{'eligible_sources':len(cases),'deletion_increases_primary':sum(p['delete_delta']>0 for p in primary),
       'deletion_exceeds_neutral_primary':sum(p['missing']>p['parenthesized'] for p in primary),
       'historical_vs_stored_max_error':max(abs(p['historical']-p['original_stored']) for rows in results.values() for p in rows)}})
if __name__=='__main__':main()
