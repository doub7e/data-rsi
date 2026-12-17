"""Seeded Terminus-2 evaluation of the released ColdStart checkpoint on the 70 OpenThoughts-TB-dev tasks.

Usage (inside the RunAI CPU worker image):
    audit_eval.py <run-id> plan      # freeze plan.json and evaluation-plan.json
    audit_eval.py <run-id> run       # execute all trials against $AUDIT_API_BASE

Every trial keeps Harbor's raw job tree, the exact request/response of every model call
(with token ids when collect_rollout_details is on) and the verifier result. Missing
verifier rewards are recorded as null (never replaced by a re-roll).
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path  # noqa: E402

TASKS = ROOT.parent / '009-ota-environment-resampling/tasks/native/dev'
NATIVE = ROOT.parent / '004-runai-native-eval'
CFG = get(ROOT / 'configs/audit-eval.json')
INFRA = {'AuthenticationUnavailable', 'APIConnectionError', 'ServiceUnavailableError',
         'LLMRequestTimeoutError', 'InternalServerError', 'NativeSandboxInterrupted',
         'missing_or_ambiguous_trial_result'}
_EP = {'url': None, 'checked': 0.0}


def current_endpoint(force=False):
    """Find the running serve pod for this harness (pods move on preemption) and wait until it answers."""
    import shutil
    prefix = os.environ['AUDIT_SERVE_POD_PREFIX']
    while True:
        if not force and _EP['url'] and time.time() - _EP['checked'] < 60:
            return _EP['url']
        url = None
        try:
            out = subprocess.run(['kubectl', 'get', 'pods', '-n', 'runai-cvlab-shuli', '-o', 'json'],
                                 capture_output=True, text=True, timeout=60).stdout
            for pod in json.loads(out)['items']:
                if pod['metadata']['name'].startswith(prefix) and pod['status'].get('phase') == 'Running' \
                        and pod['status'].get('podIP'):
                    url = f"http://{pod['status']['podIP']}:8000/v1"
            if url:
                with urlopen(url + '/models', timeout=10) as f:
                    if any(m['id'] == CFG['served_model'] for m in json.load(f)['data']):
                        if url != _EP['url']:
                            print('ENDPOINT', url, flush=True)
                        _EP.update(url=url, checked=time.time())
                        return url
        except Exception as e:
            print('ENDPOINT_WAIT', repr(e)[:200], flush=True)
        force = True
        time.sleep(20)


def infra_failure(result):
    if result.get('exception') in INFRA:
        return True
    tdir = result.get('trial_dir')
    if tdir:
        for exc in (ROOT / tdir).glob('attempts/*/exception.txt'):
            text = exc.read_text(errors='replace')[-4000:]
            if any(k in text for k in ('APIConnectionError', 'Connection refused', 'ServiceUnavailable',
                                       'InternalServerError', 'NativeSandboxInterrupted')):
                return True
    return False


def plan(rid):
    dest = run_path(rid)
    tasks = sorted(p.name for p in TASKS.iterdir() if (p / 'native-ready.json').exists())
    assert len(tasks) == 70, len(tasks)
    items = []
    for k, task in enumerate(tasks):
        for r in range(1, CFG['repeats'] + 1):
            items.append({'id': f'{task[:13]}--r{r}', 'task': task, 'repeat': r,
                          'seed': CFG['seed_base'] + (k * CFG['repeats'] + r) * 100000})
    put(dest / 'plan.json', {'created_at': now(), 'harness': rid, 'items': items, 'config': CFG})
    put(dest / 'evaluation-plan.json', {'jobs': [{'id': i['id'], 'label': f"{i['task'][:13]} · r{i['repeat']}",
                                                  'total_trials': 1} for i in items]})
    print('PLANNED', len(items))


def harbor_config(rid, item, endpoint):
    dest = run_path(rid)
    cfg = get(NATIVE / 'production/harbor-native-template.json')
    cfg.update(job_name=item['id'], jobs_dir=str(dest / 'jobs'), n_attempts=1, n_concurrent_trials=1,
               timeout_multiplier=1.0, datasets=[], tasks=[{'path': str(TASKS / item['task'])}])
    cfg['retry']['max_retries'] = 0
    cfg['verifier']['max_timeout_sec'] = CFG['verifier_timeout_sec']
    a = cfg['agents'][0]
    a.update(name=None, import_path='probe_agent_rec:ProbeTerminus2',
             model_name='hosted_vllm/' + CFG['served_model'], max_timeout_sec=CFG['agent_timeout_sec'])
    s = CFG['sampling']
    a['kwargs'].update(api_base=endpoint, temperature=s['temperature'], probe_seed=item['seed'],
                       collect_rollout_details=True, enable_episode_logging=True,
                       trajectory_dump_cadence='per_turn', store_all_messages=True,
                       interleaved_thinking=False)
    a['kwargs']['llm_kwargs'].update(top_p=s['top_p'], top_k=s['top_k'])
    a['kwargs']['model_info'].update(max_input_tokens=CFG['max_input_tokens'],
                                     max_output_tokens=CFG['max_output_tokens'])
    return cfg


def read_result(rid, item, exit_code):
    dest = run_path(rid)
    files = sorted((dest / 'jobs' / item['id']).glob('*/result.json'))
    out = {**item, 'harbor_exit': exit_code}
    if len(files) != 1:
        return {**out, 'exception': 'missing_or_ambiguous_trial_result', 'reward': None}
    raw = get(files[0])
    reward = ((raw.get('verifier_result') or {}).get('rewards') or {}).get('reward')
    valid = isinstance(reward, (int, float)) and math.isfinite(reward)
    out.update(exception=(raw.get('exception_info') or {}).get('exception_type'),
               reward=float(reward) if valid else None,
               finished=bool(raw.get('finished_at')),
               trial_dir=str(files[0].parent.relative_to(ROOT)))
    return out


def archive(rid, item, why):
    dest = run_path(rid)
    jobdir = dest / 'jobs' / item['id']
    if jobdir.exists():
        target = dest / 'recovery' / f"{item['id']}-{time.time_ns()}"
        target.parent.mkdir(parents=True, exist_ok=True)
        jobdir.rename(target)
        put(target.with_suffix('.json'), {'at': now(), 'reason': why, 'policy':
            'infrastructure interruption: same seed rerun from scratch; archived attempt kept'})


def run_trial(rid, item, endpoint=None):
    dest = run_path(rid)
    marker = dest / 'trials' / f"{item['id']}.json"
    if marker.exists():
        return get(marker)
    jobdir = dest / 'jobs' / item['id']
    config = dest / 'configs' / f"{item['id']}.json"
    log = dest / 'logs' / f"{item['id']}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    if jobdir.exists():
        archive(rid, item, 'unfinished job tree found at (re)start')
    history = []
    result = None
    for attempt in range(6):
        endpoint = current_endpoint(force=attempt > 0)
        put(config, harbor_config(rid, item, endpoint))
        argv = ['harbor', 'run', '--config', str(config)]
        with log.open('a') as f:
            f.write(f'\n=== attempt {attempt} {now()} {endpoint} {argv}\n')
            f.flush()
            code = subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, check=False).returncode
        result = read_result(rid, item, code)
        history.append({'attempt': attempt, 'at': now(), 'endpoint': endpoint,
                        'exception': result.get('exception'), 'reward': result.get('reward')})
        if not infra_failure(result):
            break
        if attempt < 5:
            archive(rid, item, f"infrastructure failure: {result.get('exception')}")
        time.sleep(20)
    result['attempts'] = history
    put(marker, result)
    return result


def summarize(rid, records, total):
    rewards = [r['reward'] for r in records]
    scored = [x for x in rewards if x is not None]
    metrics = {
        'trials_done': len(records), 'trials_planned': total,
        'mean_reward_missing_as_zero': round(sum(scored) / len(records), 4) if records else None,
        'full_pass': sum(1 for x in scored if x == 1.0),
        'missing_reward': sum(1 for x in rewards if x is None),
    }
    exc = {}
    for r in records:
        exc[str(r.get('exception'))] = exc.get(str(r.get('exception')), 0) + 1
    metrics['exceptions'] = exc
    return metrics


def run(rid):
    dest = run_path(rid)
    endpoint = current_endpoint(force=True)
    items = get(dest / 'plan.json')['items']
    # interleave tasks so one task's repeats do not run together
    items = sorted(items, key=lambda i: (i['repeat'], i['task']))
    put(dest / 'state.json', {'state': 'running', 'stage': 'rollouts', 'updated_at': now(), 'endpoint': endpoint})
    records = []
    with ThreadPoolExecutor(max_workers=CFG['concurrency']) as pool:
        futures = [pool.submit(run_trial, rid, it, endpoint) for it in items]
        for fut in as_completed(futures):
            try:
                r = fut.result()
            except Exception as e:  # keep going; failure is recorded by marker absence
                print('TRIAL_ERROR', repr(e), flush=True)
                continue
            records.append(r)
            m = summarize(rid, records, len(items))
            put(dest / 'progress.json', {'done': len(records), 'total': len(items), 'stage': 'rollouts',
                                         'updated_at': now(), **{k: v for k, v in m.items() if k != 'exceptions'}})
            print('TRIAL', r['id'], r.get('exception'), r.get('reward'), flush=True)
    records.sort(key=lambda r: (r['task'], r['repeat']))
    m = summarize(rid, records, len(items))
    put(dest / 'result.json', {'metrics': {k: v for k, v in m.items() if k != 'exceptions'},
                               'exceptions': m['exceptions'], 'trials': records,
                               'score_policy': 'missing verifier reward counted as 0 in mean; raw null kept'})
    put(dest / 'complete.json', {'at': now()})
    put(dest / 'state.json', {'state': 'succeeded', 'stage': 'complete', 'updated_at': now(),
                              'finished_at': now()})


if __name__ == '__main__':
    rid, cmd = sys.argv[1], sys.argv[2]
    {'plan': plan, 'run': run}[cmd](rid)
