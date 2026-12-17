"""Post-hoc beneficial reactions, scored using the pre-frozen inverse conditioned-stop query."""
import json
import random
import re
from collections import defaultdict
import numpy as np
from common import get,put,run_path,sha
from outcome_conditioned_stop_review import auc
A=run_path('outcome-conditioned-stop-attribution')
G=run_path('outcome-conditioned-stop-gold')
D=run_path('outcome-conditioned-stop-review')
def assess(score,positive,negative,rows):
    allids=sorted(positive|negative,key=lambda t:-score[t])
    pos_values=[float(score[t]) for t in positive]
    neg_values=[float(score[t]) for t in negative]
    source_pairs=[]
    for source in {rows[t]['source_row'] for t in allids}:
        pp=[float(score[t]) for t in positive if rows[t]['source_row']==source]
        nn=[float(score[t]) for t in negative if rows[t]['source_row']==source]
        if pp and nn:source_pairs.append(auc(pp,nn))
    matched=[]
    rng=random.Random(1203)
    top20=allids[:20]
    alternatives=[t for t in allids if t not in top20]
    if len(alternatives)>=len(top20):
        groups=[]
        for t in top20:
            allowed=sorted(alternatives,key=lambda v:abs(np.log(rows[t]['target_tokens']/rows[v]['target_tokens']))+abs(np.log(rows[t]['window_tokens']/rows[v]['window_tokens'])))
            groups.append(allowed[:60])
        for _ in range(200):
            drawn=[]
            for choices in groups:drawn.append(rng.choice([t for t in choices if t not in drawn]))
            matched.append(sum(t in positive for t in drawn))
    return {'positive':len(positive),'negative':len(negative),'auc':auc(pos_values,neg_values),'n_sources_with_both':len(source_pairs),'within_source_mean_auc':float(np.mean(source_pairs)) if source_pairs else None,
        'top20_hits':sum(t in positive for t in top20),'top20':top20,'bottom20_hits':sum(t in positive for t in allids[-20:]),'length_matched_mean':float(np.mean(matched)) if matched else None}
def main():
    frozen=get(G/'secondary-adjudications.json'); assert frozen['data_sha256']==sha(G/'secondary-failure-reactions.json')
    labels={r['turn']:r for r in get(G/'opportunities.json')['items']}
    repairs=set(frozen['source_edits'])
    fail={t for t,r in labels.items() if r['test_state']=='fail'}
    ps={t for t,r in labels.items() if r['test_state']=='pass' and r['declared']}
    pc={t for t,r in labels.items() if r['test_state']=='pass' and not r['declared']}
    # Text baselines use source text only and omit the structured task_complete key.
    def lex(t,words):
        s=labels[t]['current_action'].lower().partition('"task_complete"')[0]
        return sum(len(re.findall(r'\b'+w+r'\b',s)) for w in words)
    words1=['done','complete','completed','passed','successful','success','finished']
    words2=['fix','modify','replace','rewrite','patch','edit','changed','write']
    predictors={}
    for name,w in [('prose_completion_words',words1),('prose_edit_words',words2)]:
        predictors[name]={t:float(lex(t,w)) for t in labels}
    predictors['prior_pytest_mention_constant']={t:1. for t in labels}
    data=np.load(A/'scores.npz')
    names=data['query_id'].tolist()
    ids=data['turn_index'].tolist()
    for scope in ['local','full']:
        for family in ['double','failure','passing','ordinary']:
            key=scope+'__'+family+'__mean'
            values=data['lorif'][names.index(key)]*(-1 if family in ('double','failure') else 1)
            predictors[key]=dict(zip(ids,values))
        for task in ['pandas-etl','broken-python','csv-json-jsonl-merger']:
            k=scope+'__double__'+task;predictors[k]=dict(zip(ids,-data['lorif'][names.index(k)]))
    report={}
    for name,s in predictors.items():
        report[name]={'pass_stop_vs_pass_continue':assess(s,ps,pc,labels),
                      'fail_related_source_edit_vs_other_continue':assess({k:-v for k,v in s.items()} if ('__ordinary__' in name or '__passing__' in name) else s,repairs,fail-repairs,labels)}
    rank={}
    for name,s in predictors.items():
        if len(s)!=len(ids): continue
        val=s[15058]
        rank[name]={'global':1+sum(bool(v>val) for v in s.values()),'conditional_after_failed_test':1+sum(bool(s[t]>val) for t in fail),'score':float(val)}
    pass_witness=[(t,labels[t]['message_index']) for t in ps if labels[t]['source_row']==labels[15058]['source_row'] and t>15058]
    wit=get(G/'secondary-failure-reactions.json')['items']
    later=next(w for w in wit if w['turn']==15058)
    out={'scores':report,'witness_15058':{'later_same_trajectory_pass_then_stop':sorted(pass_witness),'metadata':later,'ranks':rank},
         'polarity':'Double and failure are reversed; positive now supports continuing on failure. Ordinary and passing use positive stop for passed-stop and its negative for failed-repair.',
         'lexical':'Simple non-learned count of selected completion/edit words in the current published assistant text before the structured completion flag, independent of LoRIF. All candidate contexts run pytest. Unstructured words can name intended actions directly.'}
    put(D/'positive-skill.json',out)
    relevant=report['local__double__mean']
    print({k:(v['positive'],v['negative'],v['auc'],v['top20_hits']) for k,v in relevant.items()})
    print('15058',rank['local__double__mean'])
if __name__=='__main__':main()
