from itertools import product
from top_readback_query_plan import TOP,SRC,SIDES,leading
from common import CONFIG,ROOT,get,put,run_path,sha,state,now
R='top-readback-query-whitespace'
D=run_path(R)
JOB='lorif-rank3-spaces-h200-1204'
def prepare():
    if not (D/'run.json').exists():
        put(D/'run.json',{'id':R,'schema_version':1,'kind':'analysis','status':'planned','created_at':now(),'title':'LoRIF · 同一 s06 回复的三处换行及各 token 损失',
            'parameters':{'training_turns':TOP,'source':'actual queue recovery s06','full_corpus_rank':'raw top three','design':'fixed 2x2x2; no new samples, no model changes'},
            'sources':{k:f'runs/{R}/{v}.json' for k,v in [('results','result'),('progress','progress'),('status','state')]},
            'artifacts':[{'label':'8 格文本及含义','path':f'runs/{R}/variants.json'},{'label':'分段梯度分数与误差','path':f'runs/{R}/scores.json'},{'label':'结果与如何理解','path':f'runs/{R}/REPORT.md'}]})
        state(R,'planned','before_whitespace_scores')
    pl=get(SRC/'query-plan.json')
    q=next(q for q in pl['queries'] if q['id']=='fix_async_worker_queue--s02--c005-s06')
    ep=next(e for e in get(ROOT/pl['episodes_path'])['episodes'] if e['repeat']==q['repeat'])
    raw=ep['conversations'][-1]['content'];lead,action=leading(raw)
    assert lead.startswith('\n\n<think>') and not lead.endswith('\n') and '</think>' not in lead
    reason=lead.removeprefix('\n\n<think>')
    out=[];eps=[];variants=[]
    for a,b,c in product((0,1),repeat=3):
        name=f'{a}{b}{c}'; target=('\n\n' if not a else '')+'<think>'+('\n' if b else '')+reason+('\n'*5 if c else '')+action
        assert target.endswith(action)
        if name=='000':assert target==raw
        spec={'id':name,'source':q['source'],'source_sha256':q['source_sha256'],'context_id':q['context_id'],
              'task':q['task'],'message_index':q['message_index'],'repeat':len(out),'verifier_reward':1,
              'target_char_spans':{k:[[0,len(target)]] for k in ('visible_content','format_local','action_local')}}
        out.append(spec);eps.append({'repeat':spec['repeat'],'source':spec['source'],'source_sha256':spec['source_sha256'],
            'conversations':ep['conversations'][:-1]+[{'role':'assistant','content':target}]})
        variants.append({'id':name,'leading_newlines_before_think':0 if a else 2,'newlines_after_opening_think':b,
                         'newlines_before_action':5*c,'reasoning_bytes_unchanged':True,'action_json_bytes_unchanged':True,
                         'scorer_only':True,'visible_message_and_harbor_outcome_unchanged':True})
    p=D/'episodes.json';put(p,{'episodes':eps});put(D/'variants.json',variants)
    put(D/'query-plan.json',{'episode_count':8,'queries':out,'episodes_path':str(p.relative_to(ROOT)),'episodes_sha256':sha(p),
        'source_query_id':q['id'],'source_query_plan_sha256':sha(SRC/'query-plan.json'),
        'introduced_after':'natural scores and first controlled 2x2 reasoning/closing tag analysis',
        'weight':-1/60,'analysis':'Report each cell and all 12 single toggles, factorial average effects, first1/second1/direct first2/rest with divisor N of the original entire target; same forward for all backward passes; calibrate independent numerical linearity and two known endpoint scores.'})
    state(R,'planned','frozen_before_h200')
    print('frozen eight cells')
if __name__=='__main__':prepare()

