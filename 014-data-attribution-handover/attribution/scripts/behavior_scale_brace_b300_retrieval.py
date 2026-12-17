"""Evaluate exact brace capture for all 9,437 B300 trajectories and unseen sources."""
from collections import Counter
import json
import os
import numpy as np
import pyarrow.parquet as pq
from common import ROOT,get,put,run_path,sha
from behavior_scale_b300_retrieval import h200_source_rows, review_pool
from behavior_scale_brace import parser
from behavior_scale_brace_retrieval import labeler,outcomes

TESTS=('recorded_rejection','exact_full_replay_reject_visible_recovers','strict_brace_capture',
       'strict_capture_among_exact_rejections','strict_capture_vs_known_other_mechanism',
       'strict_capture_after_prior_rejection','prefix_brace_conditional')
PHENOTYPES={k:(k+'_hits',k+'_known') for k in TESTS}


def gather(ledger,dest):
    data=[];files=[];probe=None
    targets=run_path('prepare')/'turns.jsonl'
    expected=get(run_path('prepare')/'result.json')['artifacts']['turns.jsonl']['sha256']
    assert sha(targets)==expected
    classify=labeler(parser())
    evidence=dest/'strict-brace-training-turns.jsonl'
    tmp=evidence.with_suffix('.partial')
    with targets.open() as turn_stream,tmp.open('w') as out:
        for item in get(run_path('assets')/'result.json')['dataset_files']:
            file=ROOT/item['path'];assert sha(file)==item['sha256'];files.append(item)
            for batch in pq.ParquetFile(file).iter_batches(batch_size=16,columns=['conversations']):
                for msgs in batch.column(0).to_pylist():
                    j=len(data)
                    row=ledger[j]
                    assert row['row']==j
                    counts=Counter()
                    tagged=[]
                    for i,message in enumerate(msgs):
                        if message['role']!='assistant':continue
                        turn=json.loads(next(turn_stream))
                        assert (turn['row'],turn['message_index'])==(j,i)
                        r=classify(turn,msgs); phenotype=outcomes(r)
                        counts['assistant_turns']+=1
                        counts['observed_rejections']+=int(r['observed_status']=='parser_rejected')
                        for k in TESTS:
                            counts[k+'_known']+=int(phenotype[k] is not None)
                            counts[k+'_hits']+=int(phenotype[k] is True)
                        if r.get('strict_brace_capture'):
                            out.write(json.dumps(r,ensure_ascii=False)+'\n')
                            tagged.append(r['turn'])
                        if turn['index']==8981:probe=r
                    data.append({'published_row':j,'target_tokens':row['end']-row['start'],
                                 'window_tokens':row['end']-row['left'],'gold_turn_ids':tagged,**counts})
        if next(turn_stream,None) is not None:
            raise ValueError('Published data does not span prepared assistant ledger')
    os.replace(tmp,evidence)
    assert len(data)==len(ledger)==9437 and sum(r['assistant_turns'] for r in data)==205393
    assert probe and probe['strict_brace_capture']
    put(dest/'diagnostic-turn-8981.json',probe)
    tmp=dest/'trajectory-labels.jsonl.partial'
    with tmp.open('w') as out:
        for r in data:out.write(json.dumps(r)+'\n')
    os.replace(tmp,dest/'trajectory-labels.jsonl')
    return data,files



def write_interpretation(dest,report):
    """Expose actual turn locators behind a high-scoring *trajectory*."""
    selected={}
    for label,pool in [('all',report),('unseen',report['heldout_excluding_h200'])]:
        for query,methods in pool['queries'].items():
            ranking=methods['lorif']
            for tail in ('top','bottom'):
                hit=next((v for v in ranking[tail]['items'] if v['gold_turn_ids']),None)
                if hit is not None:
                    selected.setdefault(hit['gold_turn_ids'][0],[]).append(
                        {'pool':label,'aggregate':query,'tail':tail,'published_row':hit['published_row'],
                         'score':hit['score']})
    examples=[]
    with (dest/'strict-brace-training-turns.jsonl').open() as stream:
        for line in stream:
            r=json.loads(line)
            if r['turn'] in selected:
                examples.append({'turn':r['turn'],'published_row':r['published_row'],'message_index':r['message_index'],
                                 'recorded_error':r['recorded_error'],'caught_first':r['proof']['first_selected'],
                                 'minimal_edits':r['proof']['edits'],'target_sha256':r['target_sha256'],
                                 'next_feedback_sha256':r['next_feedback_sha256'],'rank_context':selected[r['turn']]})
    put(dest/'ranked-brace-examples.json',{'rule':'first strict-gold turn of the first gold-positive trajectory within each top/bottom 12','examples':examples})
    def fmt(x):return 'NA' if x is None else f'{x:.3f}'
    lines=['# B300 前置花括号捕获的全轨迹排名','','全部 query 预先冻结，按对应训练轨迹估计曲率。在 8,461 条未用于 H200 索引的轨迹上另外排名。下面各组前后 12 条均按完整轨迹打分，每条轨迹至少一个严格金标 turn 才算一次命中。','',
        '| 范围 | 样本池 | top 命中/已知 | bottom 命中/已知 | 已知背景比例 | AUROC | 轨迹内发生率与分数 Spearman | 条件括号对照 AUROC |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for label,pool in [('全部',report),('未入 H200',report['heldout_excluding_h200'])]:
        bg=pool['background']['strict_brace_capture']
        for name,methods in pool['queries'].items():
            q=methods['lorif']
            top=q['top']['statistics']['strict_brace_capture'];bottom=q['bottom']['statistics']['strict_brace_capture']
            corr=q['associations']['strict_brace_capture']
            conditional=q['associations']['prefix_brace_conditional']
            lines.append(f"| {name.split('__')[0]} | {label} | {top['ever_positive']}/{top['known_trajectories']} | {bottom['ever_positive']}/{bottom['known_trajectories']} | {fmt(bg['ever_rate'])} | {fmt(corr['auc_ever'])} | {fmt(corr['spearman_within_trajectory_rate'])} | {fmt(conditional['auc_ever'])} |")
    lines+=['','全轨迹至少出现一次错误的概率与可观察 turn 数有关。逐轨迹发生率、轨迹长度相关和仅用机会数作为预测量的对照见 trajectory-rank-review.json。精确的相邻工具反馈及字符最小编辑见 ranked-brace-examples.json 与 strict-brace-training-turns.jsonl。']
    (dest/'REPORT.md').write_text('\n'.join(lines)+'\n')

def review(scores,names,ledger,dest):
    rows,files=gather(ledger,dest)
    if any(x.shape!=(len(names),len(rows)) or not np.isfinite(x).all() for x in scores.values()):
        raise ValueError('Incompatible trajectory scores')
    old=h200_source_rows()
    unseen=[i for i in range(len(rows)) if i not in old]
    assert len(unseen)==8461
    all_rows=review_pool(np,scores,names,rows,PHENOTYPES)
    held=review_pool(np,{k:x[:,unseen] for k,x in scores.items()},names,[rows[i] for i in unseen],PHENOTYPES)
    probe={}
    for j,name in enumerate(names):
        probe[name]={}
        for key,x in scores.items():
            v=x[j]
            order=np.argsort(-v,kind='stable')
            i=next(i+1 for i,idx in enumerate(order) if idx==440)
            probe[name][key]={'published_row':440,'rank':i,'score':float(v[440])}
    report={**all_rows,'heldout_excluding_h200':held,'source_dataset_files':files,
            'excluded_h200_source_rows':sorted(old),'trajectory_440_contains_8981':probe,
            'phenotype':'Recorded next-user parser rejection; exact full-text error replay; visible action accepted after outer reasoning wrapper; repair of only leading explanation braces preserves byte-identical final action. Prefix-brace conditional matches accepted controls also containing braces in reasoning.',
            'interpretation':'An entire trajectory is ranked, not an individual turn. Compare per-trajectory rates, ever prevalence, length/opportunity associations and matched-random controls. Held-out rankings exclude all 976 H200 source rows. Full B300 curvature still uses all trajectories.'}
    put(dest/'trajectory-rank-review.json',report)
    write_interpretation(dest,report)
    return report
