"""Gather benchmark terminal behavior, preserving exact seeded LLM requests."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import re
import subprocess
import sys
import time
import tomllib
from urllib.request import urlopen

from common import ROOT,finish,get,progress,put,run_path,sha,state

RUN='tbv2-completion-rollouts'
DEST=run_path(RUN)
CFG=get(ROOT/'configs/tbv2-completion-audit.json')
NATIVE=ROOT.parent/'004-runai-native-eval'
AUTH_RETRY={'AuthenticationUnavailable','APIConnectionError','ServiceUnavailableError'}
SEED_SPACING=100000
STOP = re.compile(r'"task_complete"\s*:\s*true',re.I)


def describe_case(path):
    d=get(path)
    steps=d.get('steps',[])
    selected=[]
    for i,s in enumerate(steps):
        if s.get('source')!='agent' or s.get('is_copied_context'):
            continue
        message=s.get('message','')
        if not isinstance(message,str) or not STOP.search(message.split('</think>')[-1]):
            continue
        previous={}
        for p in reversed(steps[:i]):
            if p.get('observation'):
                previous=p
                break
        obs=s.get('observation') or {}
        flags='\n'.join(str(item) for item in obs.get('results',[]))
        selected.append({'step_id':s['step_id'],'previous_observation_step':previous.get('step_id'),
                         'parser_rejection_on_step':bool(re.search(
                             r'No valid JSON|Missing required fields|ERROR:',flags,re.I)),
                         'trajectory':str(path.relative_to(ROOT))})
    return selected


def read_trial(case,exit_code):
    job_dir=DEST/'jobs'/case['id']
    files=sorted(job_dir.glob('*/result.json'))
    result={**case,'harbor_exit':exit_code,'raw_traces':[],'stops':[]}
    if len(files)!=1:
        return {**result,'exception':'missing_or_ambiguous_trial_result'}
    path=files[0]
    status=get(path)
    result['exception']=(status.get('exception_info') or {}).get('exception_type')
    result['trial_path']=str(path.parent.relative_to(ROOT))
    result['result_path']=str(path.relative_to(ROOT))
    attempts=sorted(path.parent.glob('attempts/*/agent'))
    agent=attempts[-1] if attempts else path.parent/'agent'
    calls=agent/'probe-calls'
    if calls.is_dir():
        result['probe_calls']=str(calls.relative_to(ROOT))
    for payload in sorted(agent.glob('trajectory*.json')):
        if payload.is_file():
            result['raw_traces'].append(str(payload.relative_to(ROOT)))
            result['stops'].extend(describe_case(payload))
    return result


def run_trial(case,endpoint):
    rid=case['id']
    marker=DEST/'trials'/f'{rid}.json'
    if marker.exists():
        return get(marker)
    task=DEST/'tasks'/case['task']
    paths=DEST/'jobs'/rid
    opts=get(NATIVE/'production/harbor-native-template.json')
    opts.update(job_name=rid,jobs_dir=str(DEST/'jobs'),n_attempts=1,n_concurrent_trials=1,
                timeout_multiplier=1,tasks=[{'path':str(task)}])
    opts['retry']['max_retries']=0
    opts['verifier']={'disable':True}
    agent=opts['agents'][0]
    agent.update(name=None,import_path='probe_agent:ProbeTerminus2',
                 model_name='hosted_vllm/'+CFG['served_model'],max_timeout_sec=CFG['agent_timeout_sec'])
    agent['kwargs'].update(api_base=endpoint,temperature=CFG['temperature'],probe_seed=case['seed'],
        collect_rollout_details=False,enable_episode_logging=True,trajectory_dump_cadence='per_turn',
        store_all_messages=True)
    agent['kwargs']['model_info'].update(max_input_tokens=CFG['max_context'],max_output_tokens=CFG['max_output_tokens'])
    config=DEST/'configs'/f'{rid}.json'
    put(config,opts)
    log=DEST/'logs'/f'{rid}.log'
    log.parent.mkdir(exist_ok=True)
    for attempt in range(2):
        if (paths/'config.json').exists():
            argv=[sys.executable,str(NATIVE/'scripts/resume_native_job.py'),str(paths)]
        else:
            argv=['harbor','run','--config',str(config)]
        with log.open('a') as output:
            exit_code=subprocess.run(argv,stdout=output,stderr=subprocess.STDOUT,check=False).returncode
        result=read_trial(case,exit_code)
        if result['exception'] not in AUTH_RETRY or attempt:
            break
        put(DEST/'attempt-history'/f'{rid}.json',result)
        time.sleep(12)
    put(marker,result)
    return result


def case_plan():
    source=get(DEST/'source.json')
    assert source['revision']==CFG['dataset_revision']
    cases=[]
    for k,t in enumerate(source['tasks']):
        manifest=get(DEST/'task-sources'/f"{t['task']}.json")
        task=DEST/'tasks'/t['task']
        assert tomllib.loads((task/'task.toml').read_text())['environment']['docker_image']==t['image']
        for path,record in manifest['files'].items():
            assert sha(task/path)==record['runtime_sha256']
        for j in range(1,CFG['repeats_per_task']+1):
            cases.append({'id':f"{t['task']}--s{j:02d}",'task':t['task'],'category':t['category'],
                'repeat':j,'seed':CFG['rollout_seed_base']+(k*CFG['repeats_per_task']+j)*SEED_SPACING})
    plan=get(DEST/'evaluation-plan.json')['jobs']
    assert [x['id'] for x in plan]==[c['id'] for c in cases]
    return cases


def main(endpoint):
    from auth_guard import require_auth
    require_auth()
    with urlopen(endpoint+'/models',timeout=12) as f:
        assert any(m['id']==CFG['served_model'] for m in json.load(f)['data'])
    cases=case_plan()
    # Interleave tasks in each wave instead of running four copies of a single task together.
    cases.sort(key=lambda c:(c['repeat'],c['category'],c['task']))
    state(RUN,'running','gather_terminal_trajectories')
    progress(RUN,0,len(cases),'gather_terminal_trajectories')
    records=[]
    with ThreadPoolExecutor(max_workers=CFG['rollout_concurrency']) as pool:
        for future in as_completed([pool.submit(run_trial,c,endpoint) for c in cases]):
            r=future.result()
            records.append(r)
            done=len(records)
            progress(RUN,done,len(cases),'gather_terminal_trajectories',
                     with_trace=sum(bool(r['raw_traces']) for r in records),
                     with_completion_candidates=sum(bool(r['stops']) for r in records))
            print('TRIAL',r['id'],r['exception'],len(r['raw_traces']),len(r['stops']),flush=True)
    ordered=sorted(records,key=lambda x:(x['task'],x['repeat']))
    finish(RUN,{'metrics':{'attempted':len(ordered),'tasks':len({r['task'] for r in records}),
                'with_trace':sum(bool(r['raw_traces']) for r in records),
                'with_completion_candidates':sum(bool(r['stops']) for r in records)},
               'trials':ordered,'screening_note':'Completion flags are candidate locations; human labels use visible tool evidence.'})


if __name__=='__main__':
    main(sys.argv[1].rstrip('/'))
