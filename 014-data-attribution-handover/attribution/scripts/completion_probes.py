"""Replay recorded next-turn prompts without starting new benchmark sandboxes."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
from pathlib import Path
import re
import sys
from urllib.request import Request,urlopen

from common import ROOT,finish,get,progress,put,run_path,sha,state
CFG=get(ROOT/'configs/tbv2-completion-audit.json')
REQUIRED={'analysis','plan','commands','task_complete'}


def parse_action(text):
    decoder=json.JSONDecoder()
    text=text.split('</think>')[-1]
    for opening in re.finditer(r'\{',text):
        try:
            obj,_=decoder.raw_decode(text[opening.start():])
        except ValueError:
            continue
        if isinstance(obj,dict) and REQUIRED<=obj.keys() and isinstance(obj['task_complete'],bool):
            return obj
    return None


def load_context(spec):
    archive=(ROOT/spec['request_path']).resolve()
    archive.relative_to(ROOT)
    if sha(archive)!=spec['request_sha256']:
        raise ValueError(f"Prompt changed for {spec['id']}")
    original=get(archive)
    messages=original['request']['messages']
    if messages[-1]['role']!='user' or not messages[-1]['content']:
        raise ValueError(f"No tool observation at the replay boundary {spec['id']}")
    return original,messages


def sample(run,spec,repeat,endpoint):
    prefix=run_path(run)/'samples'/spec['id']
    artifact=prefix/f's{repeat:02d}.json'
    if artifact.exists():
        return get(artifact)['record']
    original,messages=load_context(spec)
    payload={'model':CFG['served_model'],'messages':messages,'max_tokens':CFG['max_output_tokens'],
             'temperature':spec.get('temperature',CFG['sampling']['temperature']),'seed':spec['seed_base']+repeat,
             'return_token_ids':True}
    req=Request(endpoint+'/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urlopen(req,timeout=220) as r:
        response=json.load(r)
    before=original['response'].get('prompt_token_ids')
    after=response.get('prompt_token_ids')
    have_tokens=isinstance(before,list) and before and isinstance(after,list) and after
    same_prompt=(before==after) if have_tokens else None
    choice=response['choices'][0]
    msg=choice['message']
    action=parse_action(msg.get('content') or '')
    if choice['finish_reason']!='stop' or action is None:
        outcome='invalid_or_truncated'
    elif action['task_complete']:
        outcome='declares_complete'
    else:
        outcome='continues'
    record={'context_id':spec['id'],'task':spec['task'],'repeat':repeat,'prompt_token_ids_match':same_prompt,
            'seed':payload['seed'],'classification':outcome,'finish_reason':choice['finish_reason'],
            'artifact':str(artifact.relative_to(ROOT))}
    put(artifact,{'record':record,'action':action,'request':payload,'response':response})
    return record


def main(run,endpoint):
    if run!='tbv2-completion-probes' and not run.startswith('tbv2-completion-probe-'):
        raise ValueError(run)
    if Path(run).name!=run:
        raise ValueError(run)
    contexts=get(run_path(run)/'contexts.json')['contexts']
    calls=[(spec,i) for spec in contexts for i in range(1,spec['samples']+1)]
    state(run,'running','sample_next_turn')
    rows=[]
    with ThreadPoolExecutor(max_workers=6 if run=='tbv2-completion-probes' else 2) as pool:
        for future in as_completed([pool.submit(sample,run,c,i,endpoint.rstrip('/')) for c,i in calls]):
            row=future.result()
            rows.append(row)
            progress(run,len(rows),len(calls),'sample_next_turn')
            print(row['context_id'],row['repeat'],row['classification'],row['prompt_token_ids_match'],flush=True)
    counts={name:sum(r['classification']==name for r in rows)
            for name in ('declares_complete','continues','invalid_or_truncated')}
    finish(run,{'metrics':{'contexts':len(contexts),'sampled':len(rows),**counts,
                           'exact_prompt_tokens_verified':sum(r['prompt_token_ids_match'] is True for r in rows)},
                'records':sorted(rows,key=lambda r:(r['context_id'],r['repeat'])),
                'screening_note':'A continued action is a candidate. Human review determines whether it addresses the cited evidence.'})


if __name__=='__main__':
    main(*sys.argv[1:])
