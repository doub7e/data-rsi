"""Read the original fixed queue prefix; isolate phrase, braces and rendering duplication."""
import difflib
import json
import re
import sys
from common import CONFIG,ROOT,finish,get,now,progress,put,run_path,sha,state
from behavior_scale_format import load_parser

RUN='top-readback-query-check'
D=run_path(RUN)
SRC=run_path('behavior-scale-all-draws-attribution')
SIDES=run_path('top-readback-sides')
TOP=[5776,1443,1681]
JOB='lorif-rank3-querycounter-h200-1204'
PHRASE=('without any extra text','with nothing else added')
BRACES=('{job_id}','(job_id)')
CONTROL=('I need to be more careful about the JSON formatting.','I should pay closer attention to the JSON formatting.')

def leading(text):
    for m in re.finditer(r'\{\s*"analysis"\s*:',text):
        try:obj,n=json.JSONDecoder().raw_decode(text[m.start():])
        except ValueError:continue
        if isinstance(obj,dict) and {'analysis','plan','commands'}.issubset(obj):
            assert not text[m.start()+n:].strip()
            return text[:m.start()],text[m.start():]
    raise ValueError('No terminal action JSON')

def one(s,old,new,indices):
    parts=s.split(old)
    assert len(parts)==3
    return parts[0]+''.join((new if i in indices else old)+parts[i+1] for i in range(2))

def prepare():
    d=D
    if not (d/'run.json').exists():
        put(d/'run.json',{'schema_version':1,'id':RUN,'kind':'analysis','status':'planned','created_at':now(),
            'title':'LoRIF · 全库前三 · 固定队列动作的 query 端文字干预',
            'parameters':{'original_score_query':'full__hard_rejection__mean','fixed_h200_train_turns':TOP,
              'source_model':CONFIG['model_revision'],'experiment_type':'counterfactual model-output text, no weight updates',
              'hypothesis_formation':'after observing actual top 3 and the 16 queue responses, before inspecting edited scores'},
            'sources':{'status':'runs/'+RUN+'/state.json','progress':'runs/'+RUN+'/progress.json','results':'runs/'+RUN+'/result.json'},
            'artifacts':[{'label':'原句、改写和 parser 结果','path':'runs/'+RUN+'/variants.json'},
                         {'label':'单条回复与整个 query 的分数','path':'runs/'+RUN+'/score-changes.json'},
                         {'label':'原文重算误差与排序解释','path':'runs/'+RUN+'/REPORT.md'}]})
        state(RUN,'planned','freeze_text_edits')
    old=get(SRC/'query-plan.json');oq={q['id']:q for q in old['queries']}
    ep={q['repeat']:q for q in get(ROOT/old['episodes_path'])['episodes']}
    parser=load_parser()
    variants=[];episodes=[];queries=[]
    for sample in ['s09','s00']:
        key='fix_async_worker_queue--s02--c005-'+sample;q=oq[key]
        ex=ep[q['repeat']];messages=ex['conversations'];t=messages[-1]['content']
        raw=get(ROOT/q['source'])['message']['content']
        lead,action=leading(t);vlead,act=leading(raw);assert act==action
        # Second occurrence in rendered s09 is the visible tail, the first comes from the separate reasoning suffix.
        cases=[('original',lead,vlead,'Original complete replay.'),
               ('no_merge_duplicate',vlead,vlead,'Use the original visible response as the whole target, remove only the extra merged reasoning suffix.')]
        if sample=='s09':
            for family,(old_text,new_text) in [('phrase',PHRASE),('braces',BRACES),('other_sentence',CONTROL)]:
                assert lead.count(old_text)==2 and vlead.count(old_text)==1
                for name,ix in [('reasoning_only',{0}),('visible_only',{1}),('both',{0,1})]:
                    # Control sentence is length-paired with two repetition changes only.
                    if family=='other_sentence' and name!='both':continue
                    cases.append((family+'_'+name,one(lead,old_text,new_text,ix),
                                  vlead.replace(old_text,new_text) if 1 in ix else vlead,
                                  'Keep complete final JSON and every other character fixed.'))
            pre=one(one(lead,*PHRASE,{0,1}),*BRACES,{0,1})
            cases.append(('phrase_braces_both',pre,vlead.replace(*PHRASE).replace(*BRACES),'Joint alteration of both phrases and both brace fragments.'))
            for name,(a,b) in [('phrase',PHRASE),('braces',BRACES)]:
                cases.append(('no_merge_'+name,vlead.replace(a,b),vlead.replace(a,b),'Remove duplicated reasoning then alter one single visible occurrence.'))
        baseline=parser.parse_response(raw)
        for label,newlead,rawlead,note in cases:
            rid=sample+'_'+label;tar=newlead+action;visible=rawlead+action
            parsed=parser.parse_response(visible)
            ok=(not bool(parsed.error))
            expected=sample=='s00' or ('braces' in label and 'reasoning_only' not in label)
            assert ok==expected,(rid,ok,parsed.error)
            if ok:
                expected_action=parser.parse_response(action)
                assert [vars(c) for c in parsed.commands]==[vars(c) for c in expected_action.commands]
                assert parsed.is_task_complete==expected_action.is_task_complete
            assert tar.endswith(action) and visible.endswith(action)
            spec={'id':rid,'source':q['source'],'source_sha256':q['source_sha256'],'task':q['task'],'repeat':len(queries),
                 'context_id':q['context_id'],'message_index':q['message_index'],'step_id':None,'verifier_reward':int(ok),
                 'target_char_spans':{k:[[0,len(tar)]] for k in ['visible_content','format_local','action_local']}}
            queries.append(spec)
            episodes.append({'source':q['source'],'source_sha256':q['source_sha256'],'repeat':spec['repeat'],
                'conversations':messages[:-1]+[{'role':'assistant','content':tar}]})
            variants.append({'id':rid,'source_query_id':key,'source':q['source'],'source_sha256':q['source_sha256'],
                'original_visible_error':baseline.error,'edited_parser_accepted':ok,'edited_parser_error':parsed.error,'explanation':note,
                'old_scored_leading':lead,'new_scored_leading':newlead,'new_visible_leading':rawlead,'final_action_bytes_identical':True,
                'action_character_count':len(action),'parser_warning':parsed.warning})
    p=d/'episodes.json';put(p,{'episodes':episodes});put(d/'variants.json',variants)
    put(d/'query-plan.json',{'episodes_path':str(p.relative_to(ROOT)),'episodes_sha256':sha(p),'queries':queries,
                             'source_plan_sha256':sha(SRC/'query-plan.json')})
    state(RUN,'planned','frozen_before_variant_scoring')
    print('frozen',len(variants),TOP)

if __name__=='__main__': prepare()
