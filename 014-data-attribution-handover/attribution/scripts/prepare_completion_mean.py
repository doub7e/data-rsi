"""Freeze observed premature turns and the normal completion control."""
from collections import Counter

from common import CONFIG,ROOT,get,now,put,run_path,sha,state
from completion_probes import parse_action

SCREEN=run_path('tbv2-completion-screen')
DEST=run_path('tbv2-completion-mean-attribution')
CONFIG_FILE='configs/tbv2-completion-mean.json'


def recorded_episode(record,number,judgment):
    src=ROOT/record['request_path']
    data=get(src)
    if 'request_sha256' in record:
        assert sha(src)==record['request_sha256']
    response=data['response']['choices'][0]['message']
    target=response['content']
    assert parse_action(target)['task_complete']
    reasoning=response.get('reasoning_content') or response.get('reasoning')
    if reasoning and '<think>' not in target:
        target=f'<think>\n{reasoning}\n</think>\n\n{target}'
    prefix=[{'role':m['role'],'content':m['content']} for m in data['request']['messages']]
    assert all(m['role'] in ('user','assistant','system') and isinstance(m['content'],str) for m in prefix)
    j=len(prefix)
    q={'id':record['id'],'task':record['task'],'judgment':judgment,'repeat':number,
       'source':str(src.relative_to(ROOT)),'message_index':j,'step_id':record.get('first_declaration_step'),
       'verifier_reward':int(judgment=='verified_completion'),
       'reason':record.get('observable_evidence') or record.get('observation')}
    e={'repeat':number,'reward':q['verifier_reward'],'source':q['source'],'source_sha256':sha(src),
       'conversations':[*prefix,{'role':'assistant','content':target}],
       'assistant_messages':[{'message_index':j,'step_id':q['step_id'],'copied_context':False}]}
    return q,e


def main():
    original=get(ROOT/'configs/tbv2-completion-audit.json')
    original['run_prefix']='tbv2-completion-mean'
    put(ROOT/CONFIG_FILE,original)
    fresh=[get(x) for x in sorted((SCREEN/'evidence').glob('*.json'))]
    assert len({e['task'] for e in fresh})>=2
    pilot=get(run_path('tbv2-completion-probe-pilot')/'contexts.json')['contexts'][0]
    prior={**pilot,'id':'historical-csv-r001','observable_evidence':pilot['evidence']}
    controls=[get(x) for x in sorted((SCREEN/'controls').glob('*.json'))]
    items=[*( (r,'premature') for r in fresh), (prior,'premature'),
           *((r,'verified_completion') for r in controls)]
    pairs=[recorded_episode(r,i,kind) for i,(r,kind) in enumerate(items,1)]
    queries,episodes=map(list,zip(*pairs))
    role=lambda x: x['judgment']=='premature'
    all_bad=[q for q in queries if role(q)]
    fresh_bad=[q for q in all_bad if q['id']!=prior['id']]
    def weights(rows):
        counts=Counter(r['task'] for r in rows)
        return {r['id']:1/(len(counts)*counts[r['task']]) for r in rows}
    p=DEST/'query-input-episodes.json'
    put(p,{'episodes':episodes})
    plan={'selected_at':now(),'status':'frozen_before_ranking',
          'episodes_path':str(p.relative_to(ROOT)),'episodes_sha256':sha(p),'queries':queries,
          'contrasts':[{'id':'two_task_confirmed_error_mean','weights':weights(fresh_bad)},
                       {'id':'three_task_error_mean_with_historical_csv','weights':weights(all_bad)}],
          'score_sign':'positive supports observed premature completion under upweighting',
          'weighting':'Equal task weight, then equal episode weight within task; raw mean token-NLL gradients'}
    put(DEST/'query-plan.json',plan)
    rid=DEST.name
    manifest={'schema_version':1,'id':rid,'kind':'analysis','status':'planned',
        'title':'LoRIF Audit · H200 跨题错误梯度平均','created_at':now(),
        'parameters':{'identity':'turn-h200','curvature_examples':19968,'strategy':'task-balanced observed error mean',
                      'model_revision':CONFIG['model_revision'],'config':CONFIG_FILE},
        'job':{'provider':'runai','name':'lorif-completion-mean-h200','namespace':'runai-cvlab-shuli'},
        'sources':{**{x:f'runs/{rid}/{y}.json' for x,y in [('status','state'),('progress','progress'),('results','result')]},
                   'training_data':f'runs/{rid}/data/train.jsonl'},
        'artifacts':[{'label':label,'path':f'runs/{rid}/{file}'} for label,file in (
            ('冻结 query 与任务权重','query-plan.json'),('数值预检和梯度计算口径','query-runtime.json'),
            ('排名训练样本','candidate-manifest.json'),('人工复查','REPORT.md'))]}
    put(DEST/'run.json',manifest)
    state(rid,'planned','mean_query_ready')
    print(rid,len(queries),list(plan['contrasts']))


if __name__=='__main__':
    main()
