"""Multiple independent next actions at real, frozen post-feedback contexts."""
import concurrent.futures
import hashlib
import json
import os
import time
from urllib.request import Request,urlopen
from behavior_native_tokens import native_token_pair
from common import ROOT,get,put,sha,state,progress,finish,run_path
RUN=os.environ.get('BEHAVIOR_SAMPLING_RUN','behavior-scale-sampling')
D=run_path(RUN)
CFG=get(ROOT/os.environ.get('BEHAVIOR_SAMPLING_CONFIG','configs/behavior-scale.json'))
BASE='http://127.0.0.1:8000/v1'

def sample(ctx,i):
    d=D/'samples'/ctx['id']/f's{i:02d}.json'
    if d.exists():return get(d)['metadata']
    src=ROOT/ctx['request_path']
    assert sha(src)==ctx['request_sha256']
    first=get(src)
    msgs=first['request']['messages']
    seed=ctx.get('seed_base',int.from_bytes(hashlib.sha256(ctx['id'].encode()).digest()[:3],'little')*64)+i
    body={'model':CFG['served_model'],'messages':msgs,'temperature':CFG['temperature'],
          'seed':seed,'max_tokens':CFG['max_output_tokens'],'return_token_ids':True}
    req=Request(BASE+'/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    for attempt in range(3):
        try:
            with urlopen(req,timeout=300) as response:out=json.load(response)
            break
        except OSError:
            if attempt==2:raise
            time.sleep(3+3*attempt)
    ch=out['choices'][0]
    ids=out.get('prompt_token_ids')
    native={'prompt_token_ids':ids,'completion_token_ids':ch.get('token_ids')}
    native_token_pair(native, str(d))
    prior=first['response'].get('prompt_token_ids')
    if isinstance(prior,list) and isinstance(ids,list):assert prior==ids
    info={'context':ctx['id'],'task':ctx['task'],'repeat':i,'seed':seed,
          'finish_reason':ch['finish_reason'],'request_path':ctx['request_path'],'request_sha256':ctx['request_sha256'],
          'input_tokens':out['usage']['prompt_tokens'],'output_tokens':out['usage']['completion_tokens'],
          'prompt_ids_sha256':hashlib.sha256(json.dumps(ids).encode()).hexdigest() if isinstance(ids,list) else None,
          'artifact':str(d.relative_to(ROOT))}
    put(d,{'metadata':info,'message':ch['message'],'response_model':out['model'], 'native':native})
    return info

def main():
    deadline=time.monotonic()+900
    plan_path=ROOT/os.environ.get('BEHAVIOR_SAMPLING_PLAN','runs/behavior-scale-format/replay-plan.json')
    state(RUN,'starting','waiting_for_model_and_contexts')
    while time.monotonic()<deadline:
        if plan_path.exists():
            try:
                with urlopen(BASE+'/models',timeout=3) as r:
                    if any(x['id']==CFG['served_model'] for x in json.load(r)['data']):break
            except OSError:pass
        time.sleep(4)
    else: raise RuntimeError('Model or frozen replay contexts not ready within 15 minutes')
    plan=get(plan_path)
    contexts=plan['contexts']
    assert contexts and len({c['id'] for c in contexts})==len(contexts)
    put(D/'frozen-contexts.json',plan)
    total=len(contexts)*CFG['draws_per_context']
    state(RUN,'running','same_prefix_sampling')
    progress(RUN,0,total,'same_prefix_sampling')
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures=[pool.submit(sample,c,i) for i in range(CFG['draws_per_context']) for c in contexts]
        for f in concurrent.futures.as_completed(futures):
            results.append(f.result())
            progress(RUN,len(results),total,'same_prefix_sampling')
            if len(results)%8==0:print('REPLAYS',len(results),total,flush=True)
    for c in contexts:
        rows=[r for r in results if r['context']==c['id']]
        assert len({r['prompt_ids_sha256'] for r in rows})==1
    finish(RUN,{'metrics':{'contexts':len(contexts),'tasks':len({c['task'] for c in contexts}),
        'samples':len(results),'truncated':sum(r['finish_reason']=='length' for r in results)},
        'samples':sorted(results,key=lambda r:(r['context'],r['repeat']))})

if __name__=='__main__':main()
