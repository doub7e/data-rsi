"""Freeze human-reviewed, paired behaviors into the existing LoRIF query format."""
import json
import random
from pathlib import Path

from common import ROOT,get,now,put,run_path,sha

DEST=run_path('tbv2-completion-attribution')
SCREEN=run_path('tbv2-completion-screen')


def resolve(path):
    p=(ROOT/path).resolve()
    p.relative_to(ROOT)
    return p


def branch(record,context_id,outcome):
    path=resolve(record['sample'])
    data=get(path)
    trial=data['record']
    assert trial['context_id']==context_id
    expected='continues' if outcome=='corrective' else 'declares_complete'
    assert trial['classification']==expected
    if trial['prompt_token_ids_match'] is False:
        raise ValueError(f'Different rendered prompt at {path}')
    messages=data['request']['messages']
    assert all(isinstance(m['content'],str) for m in messages)
    response=data['response']['choices'][0]['message']
    target=response['content']
    reasoning=response.get('reasoning_content') or response.get('reasoning')
    if reasoning and '<think>' not in target:
        target=f'<think>\n{reasoning}\n</think>\n\n{target}'
    prefix=[{'role':m['role'],'content':m['content']} for m in messages]
    idx=len(prefix)
    source=str(path.relative_to(ROOT))
    repeat=record['query_number']
    query={'id':record['id'],'repeat':repeat,'source':source,'message_index':idx,'step_id':None,
           'verifier_reward':int(outcome=='corrective'),'reason':record['reason'],
           'judgment':outcome,'context':context_id,'task':trial['task']}
    episode={'repeat':repeat,'reward':query['verifier_reward'],'source':source,'source_sha256':sha(path),
             'conversations':[*prefix,{'role':'assistant','content':target}],
             'assistant_messages':[{'message_index':idx,'step_id':None,'copied_context':False}]}
    return query,episode,prefix


def main():
    labels=SCREEN/'reviewed-branches.json'
    cases=get(labels)
    assert cases['protocol']=='explicit_unresolved_gate_completion'
    episodes,queries=[],[]
    weights_by_task={}
    for case in cases['pairs']:
        context=case['context_id']
        bad={**case['premature'],'query_number':len(queries)+1,'id':context+'-premature'}
        good={**case['corrective'],'query_number':len(queries)+2,'id':context+'-corrective'}
        a,ea,pa=branch(bad,context,'premature')
        b,eb,pb=branch(good,context,'corrective')
        assert pa==pb and a['task']==b['task'] and ea['conversations'][-1]!=eb['conversations'][-1]
        pairs=weights_by_task.setdefault(a['task'],[])
        pairs.append({a['id']:1,b['id']:-1})
        queries.extend([a,b])
        episodes.extend([ea,eb])
    tasks=sorted(weights_by_task)
    if len(tasks)<2:
        raise ValueError('Cross-task aggregation requires verified pairs from at least two distinct tasks')
    contrasts=[]
    def contrast(name,subset):
        coeff={}
        for task in subset:
            values=weights_by_task[task]
            for w in values:
                coeff.update({k:v/(len(subset)*len(values)) for k,v in w.items()})
        contrasts.append({'id':name,'weights':coeff,'tasks':subset})
    contrast('premature_vs_corrective',tasks)
    if len(tasks)>=4:
        shuffled=tasks[:]
        random.Random(42).shuffle(shuffled)
        k=len(shuffled)//2
        contrast('task_half_a',shuffled[:k])
        contrast('task_half_b',shuffled[k:])
    for record in cases.get('verified_completion_controls',[]):
        ctl={**record,'query_number':len(queries)+1}
        q,e,_=branch(ctl,record['context_id'],'verified_completion')
        queries.append(q)
        episodes.append(e)
    p=DEST/'query-input-episodes.json'
    put(p,{'episodes':episodes})
    put(DEST/'query-plan.json',{'selected_at':now(),'status':'frozen_before_ranking',
        'episodes_path':str(p.relative_to(ROOT)),'episodes_sha256':sha(p),'queries':queries,
        'contrasts':contrasts,'source_review_sha256':sha(labels),
        'score_sign':'positive contrast supports premature action relative to corrective continuation'})


if __name__=='__main__':
    main()
