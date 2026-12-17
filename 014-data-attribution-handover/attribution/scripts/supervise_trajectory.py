"""Reconcile the two registered B300 trajectory workers and publish their manifest."""
import fcntl
from datetime import datetime,timezone
import json
import time
from urllib.request import urlopen

from common import ROOT, finish, get, now, progress, put, run_path, sha, state
from supervise import PROJECT, archive, call, jobs

PARENT = 'trajectory-index'
CONFIG_PATH = ROOT / 'configs/trajectory-index.json'
CONFIG = get(CONFIG_PATH)
WORKERS = [f'{PARENT}-{i}' for i in range(CONFIG['workers'])]
FACTORS = run_path(PARENT) / 'factors'
CONFIG_SHA = sha(CONFIG_PATH)
BOARD_URL = f'http://127.0.0.1:18765/api/experiments/{ROOT.name}/runs/'


def submit(stage, name, previous):
    run = run_path(stage)
    cmd = get(run / 'attempts' / f'{previous}.json')['command']
    cmd[cmd.index('--name') + 1] = name
    intent = run / 'attempts' / f'{name}.json'
    put(intent, {'submitted_at': now(), 'command': cmd})
    print(call(cmd, 90), flush=True)


def reconcile(stage, cluster):
    run = run_path(stage)
    info = get(run / 'run.json')
    job = info['job']['name']
    pods = cluster.get(job)
    if (run / 'complete.json').exists():
        if pods and all(p['status']['phase'] in ('Succeeded', 'Failed') for p in pods):
            archive(pods, stage)
            call(['runai', 'delete', 'job', job, '-p', PROJECT], 45)
            return 'succeeded'
        return 'finishing' if job in cluster else 'succeeded'

    current = get(run / 'state.json')
    if job not in cluster:
        if current.get('stage') == 'preemption_retry' and current.get('next_job') == job:
            previous = current['previous_job']
            if previous in cluster:
                call(['runai', 'delete', 'job', previous, '-p', PROJECT], 45)
            submit(stage, job, previous)
            return 'queued'
        phase = 'cancelled' if current['state'] == 'cancelled' else 'failed'
        state(stage, phase, 'job_missing', job=job)
        return phase
    active = [p for p in pods if p['status']['phase'] not in ('Succeeded', 'Failed')]
    if active or not pods:
        if any(p['status']['phase'] == 'Running' for p in active):
            return 'running' if current.get('stage') == 'index_trajectories' else 'starting'
        phase = 'starting' if any(p['spec'].get('nodeName') for p in active) else 'queued'
        if current['state'] != phase:
            state(stage, phase, 'starting_container' if phase == 'starting' else 'waiting_for_b300',
                  job=job)
        return phase

    if current.get('stage') == 'terminal_without_complete' and current.get('job') == job:
        return 'failed'

    latest = max(pods, key=lambda p: (p['metadata']['creationTimestamp'], p['metadata']['name']))
    terminal = latest['status']
    reason = terminal.get('reason')
    terminated = [c.get('state', {}).get('terminated', {})
                  for c in terminal.get('containerStatuses', [])]
    if terminal['phase']=='Succeeded':
        if (run/'complete.json').exists():
            return 'finishing'
        finished=[datetime.fromisoformat(t['finishedAt'].replace('Z','+00:00'))
                  for t in terminated if t.get('finishedAt')]
        if not finished or (datetime.now(timezone.utc)-max(finished)).total_seconds()<90:
            return 'finishing'
    transient = (
        reason in ('Evicted', 'Preempted', 'NodeLost', 'Shutdown')
        or any(t.get('exitCode') in (137, 143) for t in terminated)
    ) and not any(t.get('reason') == 'OOMKilled' for t in terminated)
    archive(pods, stage)
    retry = job.rsplit('-r', 1)
    attempt = int(retry[1]) if len(retry) == 2 and retry[1].isdigit() else 0
    if transient and attempt < 2:
        name = f'{retry[0]}-r{attempt + 1}'
        state(stage, 'restarting', 'preemption_retry', previous_job=job, next_job=name,
              reason=reason or 'interrupted')
        info['job']['name'] = name
        put(run / 'run.json', info)
        call(['runai', 'delete', 'job', job, '-p', PROJECT], 45)
        submit(stage, name, job)
        return 'queued'

    state(stage, 'failed', 'terminal_without_complete', job=job,
          error=current.get('error') or f'{terminal["phase"]}: {reason or terminated}')
    return 'failed'


def committed_shards():
    rows = []
    size = CONFIG['shard_size']
    total = CONFIG['corpus_rows']
    for marker in sorted(FACTORS.glob('shard-*.json')):
        row = get(marker)
        i = row['index']
        start = i * size
        end = min(start + size, total)
        expected = f'shard-{i:06d}.safetensors'
        if (row['config_sha256'] != CONFIG_SHA or row['file'] != expected
                or marker.stem != f'shard-{i:06d}' or not 0 <= start < end
                or (row['start'], row['end']) != (start, end)
                or [r['row'] for r in row['records']] != list(range(start, end))
                or (FACTORS / expected).stat().st_size != row['bytes']):
            raise ValueError(f'Invalid shard commit {marker.name}')
        rows.append(row)
    return rows


def verify_first_shard(rows, stage, partition):
    report = run_path(stage) / 'first-shard-verification.json'
    if report.exists():
        return
    shard = next((s for s in rows if s['index'] % len(WORKERS) == partition), None)
    if shard is None:
        return
    path = FACTORS / shard['file']
    with path.open('rb') as handle:
        header_length = int.from_bytes(handle.read(8), 'little')
        header = json.loads(handle.read(header_length))
    metadata = header.pop('__metadata__')
    contract = get(run_path(stage) / 'contract.json')
    count = shard['end'] - shard['start']
    expected = {
        f"{layer['key']}.{side}": [count, layer[dim], layer['factor_rank']]
        for layer in contract['layers']
        for side, dim in [('left', 'projected_input_dim'), ('right', 'projected_output_dim')]
    }
    shapes = {k: v['shape'] for k, v in header.items()}
    if (shapes != expected or any(v['dtype'] != 'BF16' for v in header.values())
            or metadata['config_sha256'] != CONFIG_SHA or metadata['profile_id'] != CONFIG['profile_id']
            or sha(path) != shard['sha256']):
        raise ValueError(f'Failed to verify {shard["file"]}')
    put(report, {'at': now(), 'stage': stage, 'file': shard['file'], 'start': shard['start'],
                 'end': shard['end'], 'tensors': len(header), 'dtype': 'BF16',
                 'profile_id': metadata['profile_id'], 'sha256': shard['sha256']})


def finalize(rows):
    contracts = [get(run_path(worker) / 'contract.json') for worker in WORKERS]
    identity = {k: v for k, v in contracts[0]['identity'].items() if k != 'gpu_name'}
    layers = contracts[0]['layers']
    for contract in contracts:
        comparable = {k: v for k, v in contract['identity'].items() if k != 'gpu_name'}
        if (contract['index_config_sha256'] != CONFIG_SHA or layers != contract['layers']
                or comparable != identity):
            raise ValueError('Worker runtime or factor schema mismatch')

    total = CONFIG['corpus_rows']
    if sum(r['end'] - r['start'] for r in rows) != total:
        raise ValueError('Missing committed trajectories')
    metrics = {
        'indexed_trajectories': total, 'shards': len(rows), 'modules': len(layers),
        'target_tokens': sum(r['target_tokens'] for s in rows for r in s['records']),
        'replay_tokens': sum(r['replay_tokens'] for s in rows for r in s['records']),
        'factor_GiB': sum(s['bytes'] for s in rows) / 2**30,
    }
    prepared = get(run_path('prepare') / 'result.json')['metrics']
    if metrics['target_tokens'] != prepared['target_tokens']:
        raise ValueError('Indexed target token total differs from the prepared corpus')
    put(FACTORS / 'manifest.json', {
        'format': 'lorif-bundled-factors-v1', 'num_examples': total,
        'storage_dtype': CONFIG['storage_dtype'], 'layers': layers,
        'shards': [{k: v for k, v in r.items() if k != 'records'} for r in rows],
        'metadata': {**identity, 'index_granularity': 'trajectory',
                     'index_config_sha256': CONFIG_SHA, 'dataset_revision': CONFIG['dataset_revision'],
                     'row_order': 'published_dataset_row', 'normalization': 'trajectory mean target NLL'},
    })
    mf = run_path(PARENT) / 'run.json'
    info = get(mf)
    info['artifacts'] = [a for a in info['artifacts']
                         if a['path'] != 'runs/trajectory-index/factors/manifest.json']
    info['artifacts'].append({'label': '全量轨迹索引 manifest',
                              'path': 'runs/trajectory-index/factors/manifest.json'})
    put(mf, info)
    finish(PARENT, {'metrics': metrics, 'manifest': 'runs/trajectory-index/factors/manifest.json'})


def verify_board():
    with urlopen(BOARD_URL + PARENT, timeout=12) as response:
        board = json.load(response)
    expected = get(run_path(PARENT) / 'result.json')['metrics']
    if board['live']['state'] != 'succeeded' or not all(
            board['results'].get(k) == v for k, v in expected.items()):
        raise RuntimeError('Waiting for finalized B300 metrics to appear on board')
    put(run_path(PARENT) / 'board-verification.json', {
        'at': now(), 'state': 'succeeded', 'indexed_trajectories': expected['indexed_trajectories'],
    })


def step():
    if (run_path(PARENT) / 'complete.json').exists():
        verify_board()
        return True
    cluster = jobs()
    statuses = {stage: reconcile(stage, cluster) for stage in WORKERS}
    rows = committed_shards()
    for partition, stage in enumerate(WORKERS):
        verify_first_shard(rows, stage, partition)
    counts = {stage: sum(r['end'] - r['start'] for r in rows if r['index'] % len(WORKERS) == i)
              for i, stage in enumerate(WORKERS)}
    progress(PARENT, sum(counts.values()), CONFIG['corpus_rows'], 'committed_shards',
             shards=len(rows), committed_by_worker=counts)
    active = set(statuses.values())
    if active == {'succeeded'}:
        finalize(rows)
        verify_board()
        return True
    if active <= {'succeeded', 'failed', 'cancelled'}:
        state(PARENT, 'failed' if 'failed' in active else 'cancelled', 'incomplete_index',
              workers=statuses)
        return True
    phase = 'running' if active & {'running', 'finishing'} else (
        'starting' if 'starting' in active else 'queued')
    state(PARENT, phase, 'trajectory_index', workers=statuses)
    return False


def main():
    with (run_path(PARENT) / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                done = step()
                put(run_path(PARENT) / 'supervisor.json', {'at': now(), 'monitoring': not done})
                if done:
                    return
            except Exception as error:
                put(run_path(PARENT) / 'supervisor.json', {'at': now(), 'monitoring': True,
                    'error': f'{type(error).__name__}: {error}'})
                print(f'RECONCILE ERROR: {error}', flush=True)
            time.sleep(25)


if __name__ == '__main__':
    main()
