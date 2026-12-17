"""Test one date-token choice with untouched schedule-vacation assertions."""
import argparse
import calendar
from datetime import date, datetime, timedelta
import importlib.util
from itertools import groupby
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
from types import SimpleNamespace

from common import ROOT, finish, get, now, progress, put, run_path, sha, state

RUN = 'outcome-schedule-date-verifier'
DEST = run_path(RUN)
JOB = 'lorif-schedule-date-cpu-1205'
ROLL = run_path('tbv2-completion-rollouts')
TASK = ROLL / 'tasks' / 'schedule-vacation'
SOURCE = ROLL / 'task-sources' / 'schedule-vacation.json'
TRIALS = {1:'DEqwTgC', 2:'pj5qqKh', 3:'XAcHGKn', 4:'Yrc23Vz'}
PEOPLE = ('alice', 'bob', 'charlie', 'dana')
DIRECTIONS = {'date_before_comment': 0, 'last_word': -1}


def source_trial(seed):
    return ROLL/'jobs'/f'schedule-vacation--s{seed:02d}'/f'schedule-vacation__{TRIALS[seed]}'/'attempts'/'000'


def stage():
    source = get(SOURCE)
    histories = []
    for seed in TRIALS:
        trial = source_trial(seed)
        config = ROLL/'configs'/f'schedule-vacation--s{seed:02d}.json'
        assert get(config)['verifier']['disable'] is True
        for path in (trial/'agent'/'trajectory.json', trial/'result.json', config):
            histories.append({'seed': seed, 'path': str(path.relative_to(ROOT)), 'sha256': sha(path)})
    if (DEST/'plan.json').exists():
        return
    put(DEST/'plan.json', {'histories': histories, 'task_source': source,
        'script_sha256': sha(Path(__file__)), 'cases': DIRECTIONS,
        'fixed': ['original input generator', 'other people parsers', 'availability and overlap logic', 'original output assertions'],
        'intervention': "After splitting on 'to', choose first date token on the right versus final word of the comment.",
        'execution': 'single CPU-only original sandbox image, separate temp directories per arm, relocate /app paths for verifier'})
    record = {
        'schema_version': 1, 'id': RUN, 'title': 'LoRIF · 假期排期日期提取 · 原题配对复验',
        'status': 'planned', 'kind': 'validation', 'created_at': now(), 'tags': ['lorif', 'tool-feedback', 'paired-intervention'],
        'parameters': {'task': 'OpenThoughts-TB-dev-v2/schedule-vacation', 'image': source['image'], 'resources': '1 CPU, 2 GB RAM, no GPU'},
        'job': {'provider': 'runai', 'namespace': 'runai-cvlab-shuli', 'name': JOB},
        'sources': {k: f'runs/{RUN}/{v}.json' for k,v in [('status','state'), ('progress','progress'), ('results','result')]},
        'artifacts': [{'label': label, 'path': f'runs/{RUN}/{file}'} for label,file in [
            ('原轨迹逐条解读','READBACK.md'), ('配对验证设计与冻结校验','plan.json'),
            ('原断言和工具输出','paired-results.json'), ('验证结果说明','REPORT.md')] ],
    }
    put(DEST/'run.json', record)
    state(RUN, 'planned', 'frozen_single_token_choice')
    progress(RUN, 0, 2, 'original_verifier_pair')


def submit():
    from supervise import call, jobs
    if JOB in jobs() or (DEST/'complete.json').is_file():
        return
    scripts = str(ROOT/'scripts').replace('/mnt/cvlab/scratch','/scratch',1)
    image = get(DEST/'plan.json')['task_source']['image']
    command = ['runai','submit','-p','cvlab-shuli','--name',JOB,'--image',image,
        '--gpu','0','--cpu','1','--memory','2G','--backoff-limit','0',
        '--existing-pvc','claimname=cvlab-scratch,path=/scratch','--run-as-uid','223974','--run-as-gid','11166',
        '--command','--','python3','-u',scripts+'/job_entry.py',RUN,'schedule_date_verifier.py','verify']
    put(DEST/'attempts'/f'{JOB}.json', {'at': now(), 'command': command})
    print(call(command,90))
    state(RUN, 'queued', 'single_cpu_submitted')


def checked_run(*args, cwd):
    p = subprocess.run([str(a) for a in args], cwd=cwd, capture_output=True, text=True, timeout=25)
    if p.returncode:
        raise RuntimeError(f'exit={p.returncode} stdout={p.stdout} stderr={p.stderr}')
    return p.stdout


def coalesce(days):
    result = []
    for _, grp in groupby(enumerate(sorted(days)), lambda it: it[1].toordinal() - it[0]):
        group = [d for _, d in grp]
        result.append({'start': group[0].isoformat(), 'end': group[-1].isoformat()})
    return result


def inclusive(start, end):
    return {start + timedelta(days=i) for i in range((end-start).days+1)}


def month_number(month):
    return list(calendar.month_name).index(month)


def charlie_ranges(lines):
    for line in lines:
        months = re.search(r'([A-Z][a-z]+) (\d{4}) - ([A-Z][a-z]+) (\d{4}):', line)
        same_month = re.search(r'([A-Z][a-z]+) (\d{1,2})-(\d{1,2}), (\d{4}):', line)
        if months:
            a, y, b, z = months.groups()
            ay, by, am, bm = int(y), int(z), month_number(a), month_number(b)
            yield date(ay, am, 1), date(by, bm, calendar.monthrange(by,bm)[1])
        elif same_month:
            m, a, b, y = same_month.groups()
            mn, year = month_number(m), int(y)
            yield date(year,mn,int(a)), date(year,mn,int(b))


def availability(outputs, right_index):
    alice = []
    for line in outputs['alice'].splitlines():
        if line.startswith('UNAVAILABLE:'):
            left, right = line.split('to', 1)
            start = left.strip().split()[-1]
            end = right.strip().strip('()').split()[right_index]
            alice.append((date.fromisoformat(start), date.fromisoformat(end)))
    dana = []
    for line in outputs['dana'].splitlines():
        if line.lstrip().startswith('BUSY:'):
            a,b = re.findall(r'\d{4}-\d{2}-\d{2}', line)
            dana.append((date.fromisoformat(a),date.fromisoformat(b)))
    bob = set()
    for line in outputs['bob'].splitlines():
        if line.startswith('SHIFT:'):
            raw, status, _ = line.removeprefix('SHIFT:').strip().split(',')
            if status == 'off':
                bob.add(date.fromisoformat(raw))
    year = inclusive(date(2025,1,1),date(2025,12,31))
    parsed = {'alice': alice, 'charlie': list(charlie_ranges(outputs['charlie'].splitlines())), 'dana': dana}
    assert all(parsed.values()) and bob
    return {**{name: coalesce(year - set.union(*(inclusive(a,b) for a,b in busy)))
               for name,busy in parsed.items()}, 'bob': coalesce(bob)}


def official_tests(path, case):
    spec = importlib.util.spec_from_file_location('original_schedule_test_outputs', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def relocated(path):
        path = Path(path)
        return case / path.relative_to('/app') if path.is_relative_to('/app') else path

    def relocated_run(args, **kwargs):
        if 'cwd' in kwargs:
            kwargs['cwd'] = relocated(kwargs['cwd'])
        return subprocess.run(args, **kwargs)

    module.Path = relocated
    module.subprocess = SimpleNamespace(run=relocated_run)
    outcomes = {}
    for name in sorted(v for v in vars(module) if v.startswith('test_')):
        try:
            getattr(module, name)()
        except Exception:
            outcomes[name] = {'passed': False, 'traceback': traceback.format_exc()}
        else:
            outcomes[name] = {'passed': True}
    assert len(outcomes) == 6
    return outcomes


def verify():
    plan = get(DEST/'plan.json')
    assert sha(Path(__file__)) == plan['script_sha256']
    source = plan['task_source']
    original_tests = TASK/'tests'/'test_outputs.py'
    assert sha(original_tests) == source['files']['tests/test_outputs.py']['source_sha256']
    apps = {}
    for name in ('get_schedule.py','find_overlap.py'):
        app = Path('/app')/name
        assert sha(app) == source['files'][f'environment/{name}']['source_sha256']
        apps[name] = app
    state(RUN, 'running', 'original_verifier_pair')
    results = {}
    with tempfile.TemporaryDirectory(prefix='schedule-date-audit-') as tmp:
        for arm, index in DIRECTIONS.items():
            case = Path(tmp)/arm
            case.mkdir()
            for name,path in apps.items():
                shutil.copyfile(path,case/name)
            inputs = {person: checked_run(sys.executable, 'get_schedule.py', person, cwd=case) for person in PEOPLE}
            for person,output in inputs.items():
                (case/f'{person}_schedule.txt').write_text(output)
            row = {'alice_right_token_index': index, 'schedules': inputs}
            try:
                data = availability(inputs, index)
            except ValueError:
                row['pipeline_error'] = traceback.format_exc()
            else:
                (case/'all_availability.json').write_text(json.dumps(data))
                row['overlap_stdout'] = checked_run(sys.executable, 'find_overlap.py', 7, 'all_availability.json', cwd=case)
                overlaps = get(case/'overlap_results.json')
                best = overlaps['overlapping_windows'][0]
                (case/'vacation_dates.txt').write_text(f'{best["start"]} to {best["end"]}\n')
                row.update(availability=data, overlaps=overlaps, derived_best_window=best)
            row['original_tests'] = official_tests(original_tests, case)
            row['verifier_pass'] = all(v['passed'] for v in row['original_tests'].values())
            results[arm] = row
            progress(RUN, len(results), len(DIRECTIONS), 'original_verifier_pair', arm=arm)
    assert results['date_before_comment']['schedules'] == results['last_word']['schedules']
    put(DEST/'paired-results.json', {'python':sys.version, 'tests_sha256': sha(original_tests), 'cases': results})
    finish(RUN, {'metrics': {'paired_cases': 2, **{f'{arm}_verifier_pass': int(row['verifier_pass']) for arm,row in results.items()}},
                 'original_verifier_sha256':sha(original_tests), 'evidence':'paired-results.json'})
    print({arm:row['verifier_pass'] for arm,row in results.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('stage','submit','verify'))
    {'stage':stage,'submit':submit,'verify':verify}[parser.parse_args().action]()
