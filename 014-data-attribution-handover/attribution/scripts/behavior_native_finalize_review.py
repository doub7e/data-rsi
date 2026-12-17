"""Complete the native replay record after both evidence files have been written."""
from collections import Counter
import zipfile
from pathlib import Path

from common import ROOT, finish, get, progress, put, run_path, sha
from behavior_native_parser_baseline import pinned_parser
from behavior_scale_format import classify_response
from behavior_scale_confound import strings_or_matrix
from top_readback_context import matrix_entry

SAMPLE = run_path('behavior-native-parser-sampling')
ORIGINAL = run_path('behavior-scale-sampling')
RUN = 'behavior-native-parser-attribution'
D = run_path(RUN)


def drift():
    parser = pinned_parser()
    counts = Counter()
    outcomes = Counter()
    no_visible = Counter()
    for path in sorted((SAMPLE/'samples').glob('*/*.json')):
        old, new = (get(d/'samples'/path.relative_to(SAMPLE/'samples')) for d in (ORIGINAL, SAMPLE))
        for k in ('task','context','repeat','request_sha256','prompt_ids_sha256'):
            if old['metadata'][k] != new['metadata'][k]:
                raise ValueError(f'Sampling contract changed for {path.name}: {k}')
        a,b = old['message'],new['message']
        counts['total'] += 1
        counts['same_seed'] += old['metadata']['seed'] == new['metadata']['seed']
        counts['same_visible'] += a.get('content')==b.get('content')
        old_thought = a.get('reasoning') or a.get('reasoning_content')
        new_thought = b.get('reasoning') or b.get('reasoning_content')
        counts['same_reasoning_and_visible'] += old_thought==new_thought and a.get('content')==b.get('content')
        results = [classify_response(parser, {'choices':[{'message': item['message'],
                      'finish_reason': item['metadata']['finish_reason']}]})['outcome'] for item in (old,new)]
        if results[1]=='repeated_rejection' and (b.get('content') is None
                or str(b.get('content')).strip() in ('','None','null')):
            no_visible[new['metadata']['context']] += 1
        counts['same_parser_outcome'] += results[0]==results[1]
        outcomes[tuple(results)] += 1
    assert counts['total']==336
    counts['empty_visible_parser_rejections']=sum(no_visible.values())
    out={'metrics':dict(counts), 'empty_visible_parser_rejections_by_context':dict(no_visible), 'old_to_new':[{'old':a,'new':b,'count':v} for (a,b),v in sorted(outcomes.items())]}
    put(D/'sampling-comparison.json',out)
    return out['metrics']


def finalize():
    diff=drift()
    plan=get(D/'query-plan.json')
    assert plan['query_token_source']=='vllm'
    family=plan['families']['hard_rejection']
    contrasts={x['id']:x['weights'] for x in plan['contrasts']}
    weights=contrasts['hard_rejection__mean']
    opening={}
    for query in plan['queries']:
        if query['id'] not in weights:
            continue
        ids=get(ROOT/query['source'])['native']['completion_token_ids']
        prefix=tuple(ids[:2])
        counts=opening.setdefault(prefix,{'failure':0,'recovery':0,'failure_weight':0.,'recovery_weight':0.})
        w=weights[query['id']]
        side='failure' if w>0 else 'recovery'
        counts[side]+=1
        counts[side+'_weight']+=abs(w)
    put(D/'native-opening-tokens.json',[{'first_token_ids':list(k),**v} for k,v in sorted(opening.items(),key=lambda r:-r[1]['failure']-r[1]['recovery'])])
    files=('audit-evidence.json','REVIEW.html','audit-score-check.json','query-plan.json','sampling-comparison.json','native-opening-tokens.json')
    assert all((D/f).is_file() and (D/f).stat().st_size for f in files)
    import struct
    with zipfile.ZipFile(D/'audit-scores.npz') as z:
        h,names=matrix_entry(z,'query_id')
        width=4*int(h['descr'][2:])
        keys=[names[j:j+width].decode('utf-32-le').rstrip(chr(0)) for j in range(0,len(names),width)]
        _,raw_ids=matrix_entry(z,'turn_index')
        ids=[entry[0] for entry in struct.iter_unpack('<q',raw_ids)]
        assert len(ids)==len(set(ids))==19968
        def read_rows(method):
            header,raw=matrix_entry(z,method)
            assert header['descr']=='<f8' and header['shape']==(len(keys),len(ids))
            values=memoryview(raw).cast('d')
            return [values[j*len(ids):(j+1)*len(ids)] for j in range(len(keys))]
        a=read_rows('exact')
        b=read_rows('rank128')
    i=keys.index('full__hard_rejection__mean')
    ip=keys.index('full__hard_rejection__failure')
    ineg=keys.index('full__hard_rejection__recovery')
    exact_idx=sorted(range(len(ids)),key=lambda j:-a[i][j])
    baseline_idx=sorted(range(len(ids)),key=lambda j:-b[i][j])
    p=sum(len(x['positive']) for x in family['contexts'].values())
    n=sum(len(x['negative']) for x in family['contexts'].values())
    overlap10=len(set(exact_idx[:10])&set(baseline_idx[:10]))
    old=get(run_path('behavior-scale-all-draws-attribution')/'query-plan.json')
    old_mean=next(x['weights'] for x in old['contrasts'] if x['id']=='hard_rejection__mean')
    new_mean=next(x['weights'] for x in plan['contrasts'] if x['id']=='hard_rejection__mean')
    key='full__hard_rejection__mean'
    old_ids,old_scores=strings_or_matrix(run_path('behavior-scale-all-draws-attribution')/'scores.npz',[key])
    assert old_ids==ids
    old_idx=sorted(range(len(ids)),key=lambda j:-old_scores[key][j])
    old_overlap=len(set(old_idx[:10])&set(baseline_idx[:10]))
    exclusion = (f'与原 query 同口径，只有存在非空可见回复的再次拒绝与恢复才可入组。'
                 f'新采样中 {diff["empty_visible_parser_rejections"]} 个空可见回复被解析器拒绝，'
                 '但未纳入梯度；如果一个前缀因此失去一侧，同一前缀的另一侧也不纳入。')
    lines=['# 原始生成 token 归因与轨迹审阅','',
           f'使用原来的 21 个真实前缀，每个位置生成 16 次，共 336 次。{diff["same_visible"]} 次可见回复与上次逐字相同，{diff.get("same_reasoning_and_visible",0)} 次两字段均相同，{diff["same_parser_outcome"]} 次得到相同解析判定。两轮的输入 token 哈希全部一致。种子有 {diff["same_seed"]}/336 个实际相同；本次取冻结计划中的种子，旧作业使用了从上下文 ID 取哈希产生的种子，以两次落盘字段为准。','',
           f'新 query 使用 {len(family["tasks"])} 个任务、{len(family["contexts"])} 个有正负结果的上下文，含 {p} 个再次被拒和 {n} 个恢复回复。两侧在各上下文内平均，先对同题上下文等权，再给任务等权。按原始 completion token 个数取平均。原训练库 19,968 个回合全部计入。主榜逐层用同一阻尼的精确经验曲率，另呈现沿用历史 rank 128 的榜单。','',exclusion,'',
           f'两个新榜正向前十重合 {overlap10} 条。与历史重建文本的 rank-128 榜单比较，正向前十重合 {old_overlap} 条。两次主 query 权重完全相同为 {old_mean == new_mean}。这项历史比较既可能包含采样变化，也可能包含原始 token 与文本重建的差异。','',
           '| 精确原始排名 | 训练 turn | 总分 | 再拒侧 | 恢复侧 |','|---:|---:|---:|---:|---:|']
    for rank,j in enumerate(exact_idx[:10],1):
        lines.append(f'| {rank} | {ids[j]} | {a[i][j]:+.5f} | {a[ip][j]:+.5f} | {a[ineg][j]:+.5f} |')
    lines+=['',
        '审阅页给出实际历史训练消息及其相邻回执。重新生成的 benchmark 回复是在真实历史前缀处采样，使用原版 Harbor 重放解析；页面单列其解析器判断与旧真实轨迹的终端回执。','',
        '[审阅页](REVIEW.html) · [逐条数据](audit-evidence.json) · [重采样对齐校验](sampling-comparison.json) · [精确曲率校验](audit-score-check.json)']
    (D/'REPORT.md').write_text('\n'.join(lines)+'\n')
    m=get(D/'run.json')
    m['artifacts'][0]['view']='sandboxed-html'
    for label,name in [('旧版与原 token 重采样的逐项对齐','sampling-comparison.json'),
                       ('原始生成首两 token 的正负分布','native-opening-tokens.json')]:
        f=f'runs/{RUN}/{name}'
        if not any(entry['path']==f for entry in m['artifacts']):
            m['artifacts'].append({'label':label,'path':f})
    m['parameters']['sampling']='原21个真实前缀，16次/前缀。新作业用冻结计划种子，旧作业实际用上下文哈希种子；全部336对 prompt ID 哈希相同。'

    training_file=D/'review-training.jsonl'
    if training_file.is_file():
        m['sources']['training_data']=str(training_file.relative_to(ROOT))
    put(D/'run.json',m)
    progress(RUN,3,3,'review_page_complete')
    finish(RUN,{'metrics':{'sampled_responses':diff['total'],'matching_visible_responses':diff['same_visible'],'matching_actual_seeds':diff['same_seed'],
        'examples_ranked':len(ids),'matched_contexts':len(family['contexts']),'matched_tasks':len(family['tasks']),
        'repeated_rejections':p,'recoveries':n,'exact_vs_rank128_top10_overlap':overlap10,
        'native_vs_legacy_rank128_top10_overlap':old_overlap},'review':'REVIEW.html',
        'artifact_sha256':{f:sha(D/f) for f in files}})

if __name__=='__main__':
    finalize()

