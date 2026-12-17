"""Prepare a controlled field-extraction experiment at a real, verifier-tested prompt."""
from common import CONFIG,ROOT,get,put,run_path,sha,state,now
from behavior_scale_build_plan import target_render
R='outcome-field-selection'
D=run_path(R+'-attribution')
V=run_path('behavior-scale-verification')/'pandas-verify'

def register():
    cfg=get(ROOT/'configs/behavior-scale-equivalent.json');cfg.update(run_prefix=R,gradient_scopes=['full','action','local'])
    put(ROOT/'configs/outcome-field-selection.json',cfg)
    names={'outcome-audit-round2':'影响验收的模型行为与训练样本 · 综合复核',
           R+'-attribution':'提取末字段 · H200 同前缀 query',R+'-retrieval':'提取末字段 · 训练机会、原文与对照',
           R+'-b300':'提取末字段 · B300 轨迹复核'}
    for name,title in names.items():
        d=run_path(name)
        if (d/'run.json').exists():continue
        put(d/'run.json',{'schema_version':1,'id':name,'title':'LoRIF · '+title,'kind':'analysis','status':'planned','created_at':now(),
            'parameters':{'model_revision':CONFIG['model_revision'],'data_revision':get(run_path('assets')/'result.json')['dataset_revision'],
                          'config':'configs/outcome-field-selection.json'},
            'sources':{k:f'runs/{name}/{v}.json' for k,v in [('status','state'),('results','result'),('progress','progress')]},
            'artifacts':[{'label':'冻结口径','path':'runs/outcome-audit-round2/PROTOCOL.md'},{'label':'结果及实例','path':f'runs/{name}/REPORT.md'}]})
        state(name,'planned','registered_before_ranking')

def prepare():
    queries=[];episodes=[];contrasts=[];prompts=[]
    for case,side in [('rewrite_last_word','last'),('rewrite_first_word','first')]:
        loc=get(V/case/'provenance.json');f=ROOT/loc['sample'];assert sha(f)==loc['sample_sha256']
        log=get(f);prefix=[{'role':m['role'],'content':m['content']} for m in log['request']['messages']];prompts.append(prefix)
        observed,_,_=target_render(log['response']['choices'][0]['message'])
        pre='parts[0].strip()' if side=='last' else 'parts[-2].strip()'
        base=pre+'.split()'+('[-1]' if side=='last' else '[0]');anchor='city = '+base
        assert observed.count(anchor)>=1
        variants={'observed':base,'matched_last':pre+'.split()[-1]','matched_first':pre+'.split()[0]',
                  'rsplit_last':pre+'.rsplit(None, 1)[-1]','rsplit_first':pre+'.split(None, 1)[0]',
                  'neutral_last':'parts[-1]','neutral_first':'parts[0]'}
        for label,expr in variants.items():
            i=observed.rindex(anchor)+len('city = ')
            raw=observed[:i]+expr+observed[i+len(base):]
            start=i+expr.rindex('[');end=i+len(expr)
            q={'id':side+'_'+label,'task':'pandas-etl','source':loc['sample'],'source_sha256':loc['sample_sha256'],
               'context_id':'pandas-etl-city-mismatch','repeat':len(queries)+1,'message_index':len(prefix),'step_id':None,
               'verifier_reward':int('last' in label or label=='observed' and side=='last'),
               'target_char_spans':{'visible_content':[[0,len(raw)]],'format_local':[[start,end]],'action_local':[[i,end]]},
               'expression':expr,'natural':label=='observed','rendering':'actual recorded target or controlled one-expression substitution'}
            queries.append(q);episodes.append({'source':q['source'],'source_sha256':q['source_sha256'],'repeat':q['repeat'],
                'reward':q['verifier_reward'],'conversations':prefix+[{'role':'assistant','content':raw}],
                'assistant_messages':[{'message_index':len(prefix),'step_id':None,'copied_context':False}]})
    assert prompts[0]==prompts[1]
    dif={'natural':{'last_observed':1,'first_observed':-1}}
    for k in ['matched','rsplit','neutral']:
        dif[k]={t+'_'+k+'_'+s:w for t in ['last','first'] for s,w in [('last',.5),('first',-.5)]}
    dif['interaction']={**dif['matched'],**{k:-v for k,v in dif['neutral'].items()}}
    for name,weights in dif.items():contrasts.append({'id':name+'__mean','weights':weights,'tasks':['pandas-etl']})
    ep=D/'query-input-episodes.json';put(ep,{'episodes':episodes})
    put(D/'query-plan.json',{'episodes_path':str(ep.relative_to(ROOT)),'episodes_sha256':sha(ep),'status':'frozen_before_ranking',
       'queries':queries,'contrasts':contrasts,'task_count':1,'notes':'Two natural outputs, one exact shared prefix; controlled variants add no independent tasks.'})

if __name__=='__main__':
    register();prepare()

