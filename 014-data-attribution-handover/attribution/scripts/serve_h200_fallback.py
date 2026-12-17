"""Jump-host watcher (polling only): move keyturn-scratch-eval vLLM serves from a congested B300 pool to H200.

User decision 2026-12-10: once traj training has ended (12:14:23 UTC), a serve that is still Pending on B300 after one hour
is replaced by an H200 serve. The worker finds its serve by pod-name prefix "<serve job>-" (audit_eval.current_endpoint),
so the replacement is named "<serve job>-h200": the pending B300 job is deleted first, then the H200 job is submitted with
the same image, command and environment. The running controllers are not touched; they keep waiting on the worker and
treat the deleted B300 job as gone. A "-h200" job is deleted once its paired worker job is no longer listed
(serve -> run, serve2 -> fill, rfs<k> -> rf<k>). Every switch is recorded in the arm's run.json.

    python3 scripts/serve_h200_fallback.py        (nohup; log runs/keyturn-scratch-eval/serve-fallback.log)
"""
import datetime as dt
import json
import os
import re
import subprocess
import time

ROOT = '/mnt/cvlab/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit'
CROOT = '/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit'
os.environ['KUBECONFIG'] = '/mnt/cvlab/scratch/cvlab/home/shuli/.codex/secrets/native-runai-kubeconfig.json'
NS = 'runai-cvlab-shuli'
VLLM = 'vllm/vllm-openai@sha256:6ee133356d49ed24cee03dd0cda3d3980279a11c107ce3e752c89e76540f41c9'
START = dt.datetime(2026, 12, 10, 13, 14, 23, tzinfo=dt.timezone.utc)   # traj training end + 1 h
WAIT = dt.timedelta(hours=1)
SERVE = re.compile(r'^lorif-c-se-(?P<arm>.+)-(?P<kind>serve2|serve|rfs\d+)-1210$')
AMEND = ('修订（2026-12-10，用户批准）：B300 池拥堵（gpu401 NotReady，其余无空闲）时，训练结束（12:14 UTC）后仍在 B300 排队超过 1 小时的 '
         'vLLM serve 改在 H200 上运行（job 名 <serve>-h200；镜像、命令、MAX_NUM_SEQS、MODEL_DIR、chatml 模板与 seed 不变）。'
         'GPU 型号只影响数值细节，不改变采样分布。scripts/serve_h200_fallback.py 执行并在 attempts 中记录。')


def now():
    return dt.datetime.now(dt.timezone.utc)


def log(*a):
    print(now().strftime('%FT%TZ'), *a, flush=True)


def sh(*cmd, timeout=120):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def jobs():
    out = sh('runai', 'list', '-p', 'cvlab-shuli').stdout.splitlines()
    return {ln.split()[0]: ln.split()[1] for ln in out if ln.startswith('lorif-c-se-') and len(ln.split()) > 1}


def pod(job):
    r = sh('kubectl', 'get', 'pods', '-n', NS, '-o', 'json')
    for p in json.loads(r.stdout)['items']:
        if p['metadata']['name'].startswith(job + '-0-'):
            return p
    return None


def worker_of(serve):
    return re.sub(r'-serve2-1210$', '-fill-1210', re.sub(r'-serve-1210$', '-run-1210', re.sub(r'-rfs(\d+)-1210$', r'-rf\1-1210', serve)))


def record(arm, entry, finish=None):
    p = f'{ROOT}/runs/keyturn-scratch-eval-{arm}/run.json'
    try:
        d = json.load(open(p))
        if finish:
            for a in d.get('attempts', []):
                if a.get('job') == finish[0] and a.get('status') in (None, 'running'):
                    a.update(status=finish[1], finished_at=now().isoformat(), note=finish[2])
        if entry:
            d.setdefault('attempts', []).append(entry)
        am = d['parameters'].setdefault('protocol_amendments', [])
        if AMEND not in am:
            am.append(AMEND)
        json.dump(d, open(p + '.tmp', 'w'), ensure_ascii=False, indent=1)
        os.replace(p + '.tmp', p)
    except Exception as e:  # noqa: BLE001
        log('WARN record', arm, repr(e)[:200])


def switch(serve, arm, p):
    env = {e['name']: e.get('value', '') for e in p['spec']['containers'][0].get('env', [])}
    r = sh('runai', 'delete', 'job', serve, '-p', 'cvlab-shuli')
    for _ in range(60):
        if jobs().get(serve) in (None, 'Deleted'):
            break
        time.sleep(5)
    new = serve + '-h200'
    cmd = ['runai', 'submit', '-p', 'cvlab-shuli', '--name', new, '--image', VLLM, '--image-pull-policy', 'IfNotPresent',
           '--gpu', '1', '--cpu', '8', '--memory', '48G', '--backoff-limit', '0', '--existing-pvc',
           'claimname=cvlab-scratch,path=/scratch', '--run-as-uid', '223974', '--run-as-gid', '11166',
           '--environment', 'USER=shuli', '--environment', 'LOGNAME=shuli', '--environment', 'MAX_NUM_SEQS=64']
    if env.get('MODEL_DIR'):
        cmd += ['--environment', f'MODEL_DIR={env["MODEL_DIR"]}']
    cmd += ['--node-pools', 'h200', '--large-shm', '--command', '--', '/bin/bash', f'{CROOT}/scripts/serve_audit_eval.sh', 'chatml']
    s = sh(*cmd)
    ok = s.returncode == 0
    log('SWITCH', serve, '->', new, 'deleted' if r.returncode == 0 else 'delete-rc%d' % r.returncode,
        'submitted' if ok else 'SUBMIT_FAILED ' + (s.stdout + s.stderr)[-300:], 'MODEL_DIR=' + env.get('MODEL_DIR', '(base)'))
    record(arm, {'job': new, 'submitted_at': now().isoformat(),
                 'stage': f'vLLM serve {arm}（H200 替代 {serve}：B300 排队超过 1 小时；MODEL_DIR={env.get("MODEL_DIR", "基座")}）'} if ok else None,
           finish=(serve, 'cancelled', 'B300 排队超过 1 小时未调度，按用户决定删除并改用 H200（' + new + '）'))
    return ok


def main():
    log('start; switching from', START.isoformat())
    done = set()
    while True:
        try:
            js = jobs()
            if now() >= START:
                for name, status in js.items():
                    m = SERVE.match(name)
                    if not m or status != 'Pending' or name in done:
                        continue
                    p = pod(name)
                    if not p or p['spec'].get('nodeSelector', {}).get('runai/node-pool', 'b300') == 'h200':
                        continue
                    created = dt.datetime.fromisoformat(p['metadata']['creationTimestamp'].replace('Z', '+00:00'))
                    if now() - created >= WAIT:
                        done.add(name)
                        switch(name, m['arm'], p)
            for name, status in js.items():
                if name.endswith('-h200') and status not in ('Deleted',):
                    base = name[:-5]
                    wk = worker_of(base)
                    if wk not in js or js[wk] == 'Deleted':
                        m = SERVE.match(base)
                        sh('runai', 'delete', 'job', name, '-p', 'cvlab-shuli')
                        log('CLEANUP', name, 'worker', wk, 'gone')
                        if m:
                            record(m['arm'], None, finish=(name, 'succeeded', f'serve deleted after {wk} finished'))
        except Exception as e:  # noqa: BLE001
            log('ERROR', repr(e)[:300])
        time.sleep(120)


if __name__ == '__main__':
    main()
