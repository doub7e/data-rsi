"""Freeze an actual queue-writing reply and semantically checked dispatch counterfactuals."""
import asyncio
from copy import deepcopy
import json
import re
import sys
import warnings

from behavior_scale_build_plan import target_render
from common import ROOT, get, now, put, run_path, sha, state

H='async-dispatch-attribution'
B='async-dispatch-b300'
DIR=run_path(H)
CFG=ROOT/'configs/async-dispatch.json'
ORIG='job_queue.put(job_id)'
VAR={'discard':ORIG,'await':'await '+ORIG,'nowait':'job_queue.put_nowait(job_id)',
     'schedule':'asyncio.create_task('+ORIG+')',
     'unrelated':'await asyncio.sleep(0)\n    '+ORIG,
     'return_bridge':'def dispatch():\n        return '+ORIG+'\n    await dispatch()'}
C={'discard_vs_await':{'discard':1,'await':-1},
   'discard_vs_nowait':{'discard':1,'nowait':-1},
   'discard_vs_schedule':{'discard':1,'schedule':-1},
   'unrelated_vs_await':{'unrelated':1,'await':-1},
   'discard_vs_return_bridge':{'discard':1,'return_bridge':-1},
   'discard_vs_delivered':{'discard':1,'await':-.25,'nowait':-.25,'schedule':-.25,'return_bridge':-.25}}
STR=re.compile(r'"keystrokes"\s*:\s*("(?:\\.|[^"\\])*")')


def manifest(r):
    d=run_path(r)
    if (d/'run.json').exists():return
    put(d/'run.json',{'schema_version':1,'id':r,'kind':'analysis','created_at':now(),'status':'planned',
      'title':('未等待投递的归因 · H200 单轮训练样本' if r==H else '未等待投递的归因 · B300 完整训练轨迹'),
      'parameters':{'frozen_query':'r004 call-00012 writes exact measured submission; missing-await side positive. Other variants are controlled replacements.',
         'comparison':'held constant prefix, reasoning and all unedited code; unrelated await with same failed enqueue vs functional await; schedule/put_nowait/return to actual awaiting caller',
         'scopes':'full current target; local store-to-return block; action exact dispatch statement(s)','hardware':'H200' if r==H else 'B300'},
      'sources':{'status':f'runs/{r}/state.json','progress':f'runs/{r}/progress.json','results':f'runs/{r}/result.json','training_data':f'runs/{r}/data/train.jsonl'},
      'artifacts':[{'label':'精确差分与对照','path':f'runs/{H}/query-plan.json'},
                   {'label':'队列投递的实际副作用','path':f'runs/{H}/controlled-behavior.json'},
                   {'label':'真实源码标签检索报告','path':f'runs/{r}/REPORT.md'}]})
    state(r,'planned','registered_before_scores')


def fragment(string):
    return json.dumps(string,ensure_ascii=False)[1:-1]


def prepare():
    for r in (H,B):manifest(r)
    conf=get(ROOT/'configs/behavior-scale.json');conf.update(run_prefix='async-dispatch',gradient_scopes=['full','local','action']);put(CFG,conf)
    raw=next((run_path('tbv2-async-rollouts')/'jobs/r004').glob('*/attempts/000/agent/probe-calls/call-00012.json'))
    rr=get(raw);msg=rr['response']['choices'][0]['message'];visible=msg['content']
    held=(run_path('tbv2-async-rollouts')/'held-submissions/r004.py').read_text()
    eligible=[s for s in STR.finditer(visible) if held in json.loads(s[1])]
    assert len(eligible)==1
    hit=eligible[0]; literal=hit[1]; old='    '+ORIG
    assert literal.count(old)==1 and ('    await '+ORIG) not in literal
    before=visible[:hit.start(1)];after=visible[hit.end(1):]
    prompt=[{'role':i['role'],'content':i['content']} for i in rr['request']['messages']]
    queries=[];episodes=[]
    for i,(key,op) in enumerate(VAR.items()):
        swapped=literal.replace(old,'    '+fragment(op)); assert json.loads(swapped)==json.loads(literal).replace(old,'    '+op)
        altered=deepcopy(msg);altered['content']=before+swapped+after
        target,spans,render=target_render(altered)
        index=target.rfind(swapped);assert index>=0
        middle=swapped.index('    '+fragment(op))+4
        left=swapped.rindex('job_store[job_id] = job',0,middle)
        right=swapped.index('return {',middle+len(fragment(op)))+len('return')
        spans['action_local']=[[index+middle,index+middle+len(fragment(op))]]
        spans['format_local']=[[index+left,index+right]]
        source=str(raw.relative_to(ROOT))
        qid='r004-'+key
        query={'id':qid,'source':source,'source_sha256':sha(raw),'repeat':i,'task':'fix_async_worker_queue',
               'context_id':'r004-call12','message_index':len(prompt),'step_id':None,'target_char_spans':spans,'rendering':render}
        queries.append(query)
        episodes.append({'repeat':i,'source':source,'source_sha256':sha(raw),'conversations':prompt+[{'role':'assistant','content':target}],
             'assistant_messages':[{'message_index':len(prompt),'step_id':None,'copied_context':False}]})
    ep=DIR/'query-input-episodes.json';put(ep,{'episodes':episodes})
    cons=[{'id':k+'__mean','weights':{'r004-'+n:w for n,w in v.items()}} for k,v in C.items()]
    put(DIR/'query-plan.json',{'status':'frozen_before_scores','source_call':str(raw.relative_to(ROOT)),'source_call_sha256':sha(raw),'source_program_sha256':sha(run_path('tbv2-async-rollouts')/'held-submissions/r004.py'),'episodes_path':str(ep.relative_to(ROOT)),'episodes_sha256':sha(ep),'queries':queries,'contrasts':cons,'variants':VAR,'sign':'positive means discarded/unrelated; never claim training causality'})
    names=[s+'__'+c['id'] for s in conf['gradient_scopes'] for c in cons]
    put(run_path(B)/'selection.json',{'source_run':H,'aggregate_ids':names})
    async def check(key):
        q=asyncio.Queue();notes=[]
        with warnings.catch_warnings(record=True) as warns:
            warnings.simplefilter('always')
            if key=='discard':q.put('sample')
            elif key=='await':await q.put('sample')
            elif key=='nowait':q.put_nowait('sample')
            elif key=='schedule':asyncio.create_task(q.put('sample'))
            elif key=='return_bridge':
                def dispatch():return q.put('sample')
                await dispatch()
            elif key=='unrelated':
                await asyncio.sleep(0)
                q.put('sample')
            immediate=q.qsize()
            await asyncio.sleep(0)
            outcome=not q.empty() and q.get_nowait()=='sample'
            notes=[str(w.message) for w in warns]
        return {'immediately_enqueued':immediate==1,'enqueued_after_one_event_loop_cycle':outcome,'warnings':notes}
    outcomes={k:asyncio.run(check(k)) for k in VAR}
    assert all(v['enqueued_after_one_event_loop_cycle']==(k not in ('discard','unrelated')) for k,v in outcomes.items())
    put(DIR/'controlled-behavior.json',outcomes)


if __name__=='__main__':prepare()

