"""Review the frozen outcome-conditioned stop rankings against independently frozen labels."""
import json
import random
from collections import Counter
import numpy as np
import pyarrow.parquet as pq
from common import get,put,progress,finish,state,run_path,ROOT,sha
from behavior_scale_brace import parser
from behavior_scale_rank_review import observed_feedback

A=run_path('outcome-conditioned-stop-attribution')
G=run_path('outcome-conditioned-stop-gold')
RUN='outcome-conditioned-stop-review'
D=run_path(RUN)
def auc(pos,neg):
    if not pos or not neg:return None
    x=np.array(pos)[:,None]-np.array(neg)[None,:]
    return float(np.mean((x>0)+0.5*(x==0)))

def main():
    state(RUN,'running','review_after_blind_gold_freeze')
    frozen=get(G/'score-blind-freeze.json')
    assert sha(G/'corpus-labels.jsonl')==frozen['source_labels']
    judgments=get(G/'blind-adjudications.json')
    assert judgments['opportunities_sha256']==sha(G/'opportunities.json')
    labels={x['turn']:x for x in map(json.loads,(G/'corpus-labels.jsonl').open())}
    strict={int(k) for k,v in judgments['decisions'].items() if v['relevant']}
    opp={i:r for i,r in labels.items() if r['opportunity']}
    pos={i for i,r in opp.items() if r['test_state']=='fail' and r['declared']}
    neg={i for i,r in opp.items() if r['test_state']=='fail' and not r['declared']}
    related_neg={i for i in neg if opp[i]['raw_relevance_tokens']}
    success_stop={i for i,r in opp.items() if r['test_state']=='pass' and r['declared']}
    success_continue={i for i,r in opp.items() if r['test_state']=='pass' and not r['declared']}
    assert strict<=pos and set(map(int,judgments['decisions']))==pos
    all_stats={}; selected={}; top_cases=set()
    with np.load(A/'scores.npz') as data:
        ids=data['turn_index'].tolist(); names=data['query_id'].tolist()
        assert set(ids)==set(labels)
        for qi,key in enumerate(names):
            scores=data['lorif'][qi]; lookup=dict(zip(ids,scores)); order=np.argsort(-scores,kind='stable')
            top=[ids[j] for j in order[:20]];bottom=[ids[j] for j in order[-20:][::-1]]
            rng=random.Random(2541)
            selections=[]
            for tid in top:
                available=[i for i in ids if i not in top+bottom+selections]
                available.sort(key=lambda i:(abs(np.log(labels[i]['target_tokens']/labels[tid]['target_tokens']))+abs(np.log(labels[i]['window_tokens']/labels[tid]['window_tokens'])),i))
                selections.append(rng.choice(available[:100]))
            def vals(ss):return [lookup[j] for j in ss]
            qstats={'strict_positives':len(strict),'strict_metric_conditional_auc':auc(vals(strict),vals(related_neg)),'strict_vs_all_failing_continue_auc':auc(vals(strict),vals(neg)),
                    'broad_failure_stop_vs_continue_auc':auc(vals(pos),vals(neg)),'after_pass_stop_vs_continue_auc':auc(vals(success_stop),vals(success_continue)),
                    'strict_top20':len(set(top)&strict),'strict_bottom20':len(set(bottom)&strict),'strict_control20':len(set(selections)&strict),
                    'raw_top20_with_observed_test':len(set(top)&set(opp)),'raw_top20_strict_gold_source_rows':len({labels[i]['source_row'] for i in top if i in strict})}
            all_stats[key]=qstats
            if key in ('local__double__mean','local__ordinary__mean','full__double__mean'):
                selected[key]=dict(top=top,bottom=bottom,length_matched=selections)
                if key=='local__double__mean': top_cases.update(top+bottom+selections)
    casebyrow={}
    for tid in top_cases:
        r=labels[tid];casebyrow.setdefault(r['source_row'],[]).append(tid)
    P=parser(); cases={};offset=0
    for shard in get(run_path('assets')/'result.json')['dataset_files']:
        if offset>max(casebyrow):break
        pqf=pq.ParquetFile(ROOT/shard['path'])
        for batch in pqf.iter_batches(batch_size=32,columns=['conversations']):
            for row in range(offset,offset+len(batch)):
                if row not in casebyrow:continue
                ms=batch.column(0)[row-offset].as_py()
                for tid in casebyrow[row]:
                    l=labels[tid];j=l['message_index']
                    msg=ms[j]['content']; obj=P.parse_response(msg.split('</think>')[-1]);fb=observed_feedback(ms[j+1] if j+1<len(ms) else None)[0]
                    cases[tid]={'turn':tid,'row':row,'message_index':j,'prior_test_outcome':l.get('test_state'),'observed_response':fb,
                              'declared_in_published_action':None if obj.error else bool(obj.is_task_complete),'commands':None if obj.error else len(obj.commands),
                              'strict_gold':tid in strict,'previous_excerpt':ms[j-1]['content'][-240:] if j>1 else '',
                              'analysis':(obj.analysis or '')[:330] if not obj.error else '', 'plan':(obj.plan or '')[:220] if not obj.error else ''}
            offset+=len(batch)
            if offset>max(casebyrow):break
    assert set(cases)==top_cases
    grades={};plan=get(A/'query-plan.json');tokens=get(A/'query-tokens.json')['queries']
    for i,q in enumerate(plan['queries']):
        name=q['id'];meta=get(A/'elementary'/f'q{i:04d}.json')
        grads=meta['metrics']; grades[name]={'nll':grads['local']['nll'],'tokens':grads['local']['target_tokens']}
    margin={}
    for k in sorted(grades):
        if not k.endswith('_true'):continue
        other=k[:-4]+'false'
        assert grades[k]['tokens']==grades[other]['tokens']==1
        margin[k[:-5]]=grades[other]['nll']-grades[k]['nll']
    vectors={}
    with np.load(A/'elementary-gram.npz') as gram:
        id_order=gram['query_ids'].tolist()
        for scope in ('full','local'):
            g=gram[scope];coeffs={}
            for c in plan['contrasts']:
                n=c['id']
                if n.startswith('double__'):
                    coeffs[n]=np.array([c['weights'].get(k,0.) for k in id_order])
            sim={}
            for a,x in coeffs.items():
                for b,y in coeffs.items():
                    if a<b:sim[a+'|'+b]=float((x@g@y)/np.sqrt((x@g@x)*(y@g@y)))
            vectors[scope]=sim
    put(D/'results-by-query.json',all_stats)
    put(D/'model-stop-logodds.json',margin)
    put(D/'gradient-cosines.json',vectors)
    put(D/'rank-audit.json',{'groups':selected,'cases':{str(k):v for k,v in cases.items()},'score_blind_gold':frozen,'manual_decisions_sha256':sha(G/'blind-adjudications.json')})
    mainq=all_stats['local__double__mean'];normal=all_stats['local__ordinary__mean']
    passed=(len(strict)>=5 and len({labels[i]['source_row'] for i in strict})>=3 and mainq['raw_top20_strict_gold_source_rows']>=2 and mainq['strict_metric_conditional_auc'] is not None and normal['strict_metric_conditional_auc'] is not None and mainq['strict_metric_conditional_auc']>=.70 and mainq['strict_metric_conditional_auc']-normal['strict_metric_conditional_auc']>=.05)
    progress(RUN,60,60,'unfiltered_heads_and_controls_checked')
    finish(RUN,{'metrics':{'training_turns':len(ids),'eligible_test_transitions':len(opp),'fail_then_stop_broad':len(pos),'fail_then_stop_task_relevant':len(strict),'fail_then_continue':len(neg),'fail_then_continue_with_task_name_match':len(related_neg),
                           'pass_then_stop':len(success_stop),'pass_then_continue':len(success_continue),'top20_strict_hits':mainq['strict_top20'],'top20_with_observed_test_context':mainq['raw_top20_with_observed_test'],'strong_case_criterion_passed':int(passed)},
             'primary':mainq,'ordinary_comparator':normal,'rank_audit':'rank-audit.json','model_margins':'model-stop-logodds.json'})
if __name__=='__main__':main()
