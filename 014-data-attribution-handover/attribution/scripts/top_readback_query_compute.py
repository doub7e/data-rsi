from top_readback_query_plan import *
def generate():
    import os
    import torch
    import behavior_scale_h200 as core
    from attribution_compat import require_cuda_profile
    from safetensors.torch import load_file
    core.D=D;core.RUN=RUN;core.SCOPES=('full',)
    torch.set_num_threads(4);torch.manual_seed(CONFIG['projection_seed']);torch.backends.cuda.matmul.allow_tf32=False
    require_cuda_profile('turn-h200')
    plan=get(D/'query-plan.json')
    state(RUN,'running','tokenize_original_and_edits_on_h200')
    rows=core.tokenise(plan)
    ref={q['id']:q for q in get(SRC/'query-tokens.json')['queries']}
    edits=get(D/'variants.json')
    for r,e in zip(rows,edits):
        if r['id'].endswith('_original'):
            reference=ref[e['source_query_id']]
            assert all(r[k]==reference[k] for k in ('ids','target_start','target_end','prefix_tokens_removed'))
    layers=get(run_path('pilot')/'result.json')['projection']['layers']
    core.collect_vectors(plan,rows,layers)
    put(D/'h200-gradients-ready.json',{'at':now(),'count':len(rows),'runtime':sha(D/'query-runtime.json'),
                                      'source_index_identity_sha256':sha(run_path('index')/'attribution-identity.json')})
    progress(RUN,len(rows),len(rows),'h200_gradients_complete')
    state(RUN,'running','await_preconditioned_vectors_or_cpu_readback')
    if (SIDES/'preconditioned-train.json').exists() and (SIDES/'replies.json').exists():
        calculate()

def calculate():
    import numpy as np
    from safetensors.numpy import load_file
    metadata=get(SIDES/'preconditioned-train.json')
    assert metadata['turn_ids']==TOP
    inv=SIDES/'preconditioned-train.safetensors';assert sha(inv)==metadata['sha256']
    t=load_file(str(inv));weight=np.concatenate([t[l] for l in metadata['layer_names']],axis=1).astype(np.float64)
    assert weight.shape[0]==3
    rows=get(D/'query-tokens.json')['queries'];variants=get(D/'variants.json')
    fixes={e['id']:e for e in variants}
    ref={q['id']:q['scores'] for q in get(SIDES/'replies.json')}
    history=get(SIDES/'sides.json')['historical']
    out={}
    for i,r in enumerate(rows):
        f=D/'elementary'/f'q{i:04d}.safetensors'
        m=get(f.with_suffix('.json'));assert sha(f)==m['sha256'] and m['id']==r['id']
        vec=load_file(str(f))['full'];v=weight@vec.astype(np.float64)
        out[r['id']]={'hash':m['sha256'],'scores':v.tolist(),'tokens':r['target_end']-r['target_start'],
                     'accepted':fixes[r['id']]['edited_parser_accepted']}
    for name,v in out.items():
        origin=name.split('_')[0]
        a=np.array(out[origin+'_original']['scores'])
        diff=np.array(v['scores'])-a
        w=.25 if origin=='s09' else -1/(4*15)
        v['single_reply_score_delta']=diff.tolist()
        v['overall_query_score_delta_fixed_membership']=(w*diff).tolist()
        v['overall_edited_query_scores_fixed_membership']=(np.array([history[str(t)] for t in TOP])+w*diff).tolist()
    calibration={}
    for source in ['s09','s00']:
        qid='fix_async_worker_queue--s02--c005-'+source
        orig=np.array(out[source+'_original']['scores'])
        reference=np.array([ref[qid][str(turn)] for turn in TOP])
        calibration[source]={'original_saved':reference.tolist(),'recomputed':orig.tolist(),
            'max_abs_error':float(np.max(abs(orig-reference)))}
    put(D/'score-changes.json',{'turn_ids':TOP,'calibration':calibration,'historical_scores':history,'variants':out,
      'overall_scale':'Replaces the observed reply at its original fixed weighting to isolate text sensitivity. Reclassifying an accepted counterfactual as a natural recovery would instead remove the only positive and that task would no longer form a valid pair.'})
    report()
    finish(RUN,{'metrics':{'training_turns':3,'query_variants_including_controls':len(rows),'max_unedited_replay_abs_error':max(x['max_abs_error'] for x in calibration.values())},
      'score_changes':'score-changes.json','report':'REPORT.md'})

def report():
    z=get(D/'score-changes.json');v=z['variants'];fmt=lambda row:' / '.join(f'{n:+.4f}' for n in row)
    words=['# 原始前三对队列回复文字改写的反应','',
      '从在 19,968 个训练 turn 上未经筛选的原排名出发。表中训练 turn 按 5776 / 1443 / 1681 的顺序给出。固定模型、历史、末尾动作 JSON 与原权重，只改变当前回复。每个变体按修改后监督 token 数重新归一。','',
      '| 改动 | 工具会接受 | 监督 tokens | 对单条回复的分数变化 | 对整个四题 query 的分数变化 |','|---|---|---:|---|---|']
    for k,r in v.items():
        words.append(f"| {k} | {'是' if r['accepted'] else '否'} | {r['tokens']} | {fmt(r['single_reply_score_delta'])} | {fmt(r['overall_query_score_delta_fixed_membership'])} |")
    words+=['','s09 为队列唯一自然失败，故其单回复变化对原四题总分的权重为 +1/4。s00 是 15 个恢复之一，其权重为 −1/60。表中的四题变化固定原成员，仅用于解释原名次；对修改后可被接受的文本不重新宣称它是一次自然失败。','',
            'phrase 将 without any extra text 改成 with nothing else added，braces 将动作之前的变量花括号改成圆括号，other_sentence 等义改写相邻的 JSON 格式提醒。reasoning_only 为先出现的单独 reasoning 后缀，visible_only 为 parser 实际可见的后一个副本，both 为两处同时改。no_merge_duplicate 把原可见完整回复直接用作监督目标。只删模型渠道合并多出的文字时，parser 输入完全不变。','',
            '原文再次反传与冻结训练向量所得绝对差为 '+', '.join(f"{s}: {x['max_abs_error']:.5g}" for s,x in z['calibration'].items())+'。保留实际误差，微小变化按数值重算波动解释。','',
            '[精确文字及解析器结果](variants.json) · [每条绝对分数、原分对照与重算误差](score-changes.json)']
    (D/'REPORT.md').write_text('\n'.join(words)+'\n')

if __name__=='__main__':
    {'prepare':prepare,'generate':generate,'calculate':calculate}[sys.argv[1]]()

