"""Seeded Terminus-2 trials for one pinned TB-dev-v2 task."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import re
import os
import json
import subprocess
import sys
import tomllib
from urllib.request import urlopen

from common import CONFIG, ROOT, finish, get, progress, put, run_path, sha, state

CFG = get(ROOT / os.environ.get('TBV2_AUDIT_CONFIG', 'configs/tbv2-turn-audit.json'))
PREFIX = CFG.get('run_prefix', 'tbv2-turn')
RUN = f'{PREFIX}-rollouts'
DEST = run_path(RUN)
NATIVE = ROOT.parent / '004-runai-native-eval'


def run_trial(repeat, endpoint):
    name = f'r{repeat:03d}'
    marker = DEST / 'trials' / f'{name}.json'
    if marker.exists():
        return get(marker)
    task = DEST / 'task' / CFG['task']
    job_cfg = get(NATIVE / 'production/harbor-native-template.json')
    job_cfg.update(job_name=name, jobs_dir=str(DEST / 'jobs'), n_attempts=1,
                   n_concurrent_trials=1, timeout_multiplier=1, tasks=[{'path':str(task)}])
    job_cfg['retry']['max_retries'] = 0
    job_cfg['verifier']['max_timeout_sec'] = CFG['verifier_timeout_sec']
    agent = job_cfg['agents'][0]
    agent.update(name=None, import_path='probe_agent:ProbeTerminus2',
                 model_name='hosted_vllm/' + CFG['served_model'], max_timeout_sec=CFG['agent_timeout_sec'])
    agent['kwargs'].update(api_base=endpoint, temperature=CFG['temperature'],
        probe_seed=CFG['rollout_seed_base'] + repeat * 100000, collect_rollout_details=True,
        enable_episode_logging=True, trajectory_dump_cadence='per_turn', store_all_messages=True)
    agent['kwargs']['model_info'].update(max_input_tokens=CFG['max_context'],
        max_output_tokens=CFG['max_output_tokens'])
    conf = DEST / 'configs' / f'{name}.json'
    put(conf, job_cfg)
    job_dir = DEST / 'jobs' / name
    if (job_dir / 'config.json').exists():
        # The project's native resumer retains the abandoned attempt's logs.
        cmd = [sys.executable, str(NATIVE / 'scripts/resume_native_job.py'), str(job_dir)]
    else:
        cmd = ['harbor','run','--config',str(conf)]
    log = DEST / 'logs' / f'{name}.log'
    log.parent.mkdir(exist_ok=True)
    with log.open('a') as out:
        code = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, check=False).returncode
    record = trial_record(repeat,code)
    put(marker, record)
    return record


def trial_record(repeat, code):
    job_dir = DEST/'jobs'/f'r{repeat:03d}'
    raw = sorted(job_dir.glob('*/result.json'))
    record = {'repeat':repeat, 'seed_base':CFG['rollout_seed_base'] + repeat * 100000, 'harbor_exit':code}
    if len(raw) == 1:
        result = get(raw[0])
        verifier = result.get('verifier_result') or {}
        reward = (verifier.get('rewards') or {}).get('reward')
        exception = (result.get('exception_info') or {}).get('exception_type')
        trial = raw[0].parent
        attempts = sorted(p for p in (trial/'attempts').iterdir() if p.is_dir()) if (trial/'attempts').exists() else []
        attempt = attempts[-1] if attempts else trial
        trace = attempt / 'agent' / 'trajectory.json'
        verifier_dir = attempt / 'verifier'
        reports = sorted(verifier_dir.glob('**/ctrf.json'))
        report = get(reports[0]) if reports else {}
        summary = report.get('results', {}).get('summary', {})
        if not summary:
            # A logger may collect pytest stdout but omit CTRF. Require an
            # explicit pytest session summary with actual passing/failing cases.
            stdout = verifier_dir / 'test-stdout.txt'
            if stdout.exists():
                text = stdout.read_text(errors='replace')
                outcomes = re.findall(r'^=+\s*(.+?)\s+in [\d.]+s\s*=+\s*$',text,re.MULTILINE)
                if outcomes:
                    counts = dict((key,int(n)) for n,key in
                                  re.findall(r'(\d+) (passed|failed|error|errors)',outcomes[-1]))
                    summary = {'passed':counts.get('passed',0),'failed':counts.get('failed',0),
                               'errors':counts.get('errors',0)+counts.get('error',0)}
                    summary['tests'] = summary['passed'] + summary['failed']
        completed_tests = summary.get('tests', 0)
        trust = (reward in (0, 1) and exception in (None, 'AgentTimeoutError') and completed_tests == CFG.get('expected_verifier_tests',2)
                 and not summary.get('errors',0)
                 and bool(summary.get('passed', 0) == completed_tests) == bool(reward))
        record.update(reward=reward, confirmed_binary=int(reward) if trust else None,
                      verifier_tests=completed_tests, verifier_summary=summary,
                      exception=exception, trial_path=str(trial.relative_to(ROOT)),
                      result_path=str(raw[0].relative_to(ROOT)),
                      trajectory_path=str(trace.relative_to(ROOT)) if trace.exists() else None,
                      verifier_report=str(reports[0].relative_to(ROOT)) if reports else None)
    else:
        record.update(confirmed_binary=None, exception='missing_or_ambiguous_trial_result')
    return record



def export_verified_episodes(records, output=None):
    from harbor.utils.traces_utils import (
        _extract_single_episode_conversation, _trajectory_has_multimodal_content,
    )

    episodes = []
    for record in records:
        if record['confirmed_binary'] is None:
            continue
        trial = ROOT / record['trial_path']
        agent = trial / 'agent'
        if not (agent / 'trajectory.json').exists():
            candidates = sorted(trial.glob('attempts/*/agent/trajectory.json'))
            if not candidates:
                continue
            agent = candidates[-1].parent
        for path in sorted(agent.glob('trajectory*.json')):
            trace = get(path)
            if _trajectory_has_multimodal_content(trace):
                raise ValueError(f'Unexpected multimodal trajectory {path}')
            steps = trace.get('steps', [])
            generated = [i for i,s in enumerate(steps) if s.get('source') == 'agent'
                         and not s.get('is_copied_context')]
            if not generated:
                continue
            kept = steps[:generated[-1]+1]
            agent_meta = trace['agent']
            meta = {'agent_name':agent_meta.get('name','terminus-2'),
                    'model_name':agent_meta.get('model_name',CFG['served_model']),
                    'model_provider':'hosted_vllm','start_time':kept[0].get('timestamp'),
                    'run_id':RUN,'tool_definitions':agent_meta.get('tool_definitions')}
            row = _extract_single_episode_conversation(kept,len(generated)-1,meta,True,False,False)
            messages = row['conversations']
            assistant_positions = [i for i,m in enumerate(messages) if m['role'] == 'assistant']
            agent_steps = [s for s in kept if s.get('source')=='agent']
            if len(assistant_positions) == len(agent_steps):
                mapping = [{'message_index':i,'step_id':s.get('step_id'),
                            'copied_context':bool(s.get('is_copied_context'))}
                           for i,s in zip(assistant_positions,agent_steps)]
            else:
                mapping = [{'message_index':i,'step_id':None,'copied_context':None}
                           for i in assistant_positions]
            episodes.append({'repeat':record['repeat'],'reward':record['confirmed_binary'],
                'source':str(path.relative_to(ROOT)),'source_sha256':sha(path),
                'assistant_messages':mapping,'conversations':messages})
    put(output or DEST / 'verified-episodes.json', {'episodes':episodes})
    return len(episodes)


def stage_verifier_wheels():
    wheels = DEST/'task'/CFG['task']/'tests'/'wheels'
    wheels.mkdir(exist_ok=True)
    pyver = '3.11'
    packages = ['pytest==8.4.1','pytest-json-ctrf==0.3.5','httpx==0.25.2']
    manifest = DEST/'verifier-wheels.json'
    if not manifest.exists():
        state(RUN,'running','stage_pinned_verifier_dependencies')
        subprocess.run(['uv','run','--with','pip','--no-project','--python',sys.executable,
                        'python','-m','pip','download','--only-binary=:all:','--python-version',pyver,
                        '--dest',str(wheels),*packages],check=True,timeout=240)
        put(manifest,{'python_version':pyver,'packages':packages,
                      'wheel_sha256':{p.name:sha(p) for p in sorted(wheels.glob('*.whl'))}})
    expected = get(manifest)['wheel_sha256']
    assert expected and expected == {p.name:sha(p) for p in sorted(wheels.glob('*.whl'))}

def main(endpoint):
    from auth_guard import require_auth
    require_auth()
    with urlopen(endpoint + '/models', timeout=15) as response:
        assert any(m['id'] == CFG['served_model'] for m in json.load(response)['data'])
    source = get(DEST / 'source.json')
    assert source['revision'] == CFG['dataset_revision']
    for relative, metadata in source['files'].items():
        assert sha(DEST / 'task-source' / CFG['task'] / relative) == metadata['sha256']
        expected = source.get('runtime_overrides', {}).get(relative)
        if relative != 'task.toml':
            assert sha(DEST / 'task' / CFG['task'] / relative) == (expected or metadata['sha256'])
    runtime_task = DEST/'task'/CFG['task']/'task.toml'
    task = tomllib.loads(runtime_task.read_text())
    if CFG.get('native_image'):
        assert task['environment']['docker_image'] == CFG['native_image']
    if 'task.toml' in source.get('runtime_overrides',{}):
        assert sha(runtime_task) == source['runtime_overrides']['task.toml']
    if CFG.get('offline_verifier_wheels'):
        stage_verifier_wheels()
    state(RUN, 'running', 'terminus2_rollouts')
    n = CFG['rollout_repeat_count']
    records = []

    def run_batch(pool, start, stop):
        trials = [pool.submit(run_trial, i, endpoint) for i in range(start,stop+1)]
        for future in as_completed(trials):
            row = future.result()
            records.append(row)
            progress(RUN,len(records),stop,'terminus2_rollouts',
                     verified_passes=sum(r['confirmed_binary'] == 1 for r in records),
                     verified_failures=sum(r['confirmed_binary'] == 0 for r in records))
            print('TRIAL',json.dumps(row),flush=True)

    with ThreadPoolExecutor(max_workers=CFG['rollout_concurrency']) as pool:
        run_batch(pool,1,n)
        confirmed = {r['confirmed_binary'] for r in records}
        if not {0,1}.issubset(confirmed) and (confirmed & {0,1}) and n < CFG['rollout_repeat_limit']:
            first_n = n
            n = CFG['rollout_repeat_limit']
            plan = DEST/'evaluation-plan.json'
            original = get(plan)
            if len(original['jobs']) < n:
                put(DEST/'initial-evaluation-plan.json',original)
                put(plan,{'jobs': original['jobs']+[
                    {'id':f'r{i:03d}','label':f'{CFG["task"]} · seed {i}','total_trials':1}
                    for i in range(first_n+1,n+1)], 'extension':'first batch lacked verified outcomes of both signs'})
            run_batch(pool,first_n+1,n)
    write_result(records)


def write_result(records):
    n = len(records)
    episodes = export_verified_episodes(records)
    finish(RUN, {'task':CFG['task'], 'model_revision':CONFIG['model_revision'],
        'metrics':{'attempted_trials':n,'verified_episodes':episodes,'verified_passes':sum(r['confirmed_binary']==1 for r in records),
                   'verified_failures':sum(r['confirmed_binary']==0 for r in records),
                   'unconfirmed_trials':sum(r['confirmed_binary'] is None for r in records)},
        'records':sorted(records, key=lambda r:r['repeat'])})



def verify_saved_trials():
    """Reconcile actual attempt-level verifier reports without new rollouts."""
    previous = get(DEST/'result.json')
    records = [trial_record(r['repeat'],r['harbor_exit']) for r in previous['records']]
    backup = DEST/'result-before-attempt-reconciliation.json'
    if not backup.exists():
        put(backup,previous)
    write_result(records)
    finish(f'{PREFIX}-verify', {'metrics':{
        'attempts_checked':len(records),
        'verified_passes':sum(r['confirmed_binary']==1 for r in records),
        'verified_failures':sum(r['confirmed_binary']==0 for r in records)}})


if __name__ == '__main__':
    if sys.argv[1] == '--verify-saved':
        verify_saved_trials()
    else:
        main(sys.argv[1].rstrip('/'))
