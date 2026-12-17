"""Track RunAI inference, native rollouts and H200 attribution for the single task."""
import fcntl
from datetime import datetime,timezone
import os
import time

from common import CONFIG, ROOT, finish, get, now, put, run_path, state
from supervise import NS, PROJECT, archive, call, jobs

CONFIG_FILE = os.environ.get('TBV2_AUDIT_CONFIG', 'configs/tbv2-turn-audit.json')
CFG = get(ROOT / CONFIG_FILE)
PREFIX = CFG.get('run_prefix', 'tbv2-turn')
SERVE = f'{PREFIX}-serve'
ROLLOUTS = f'{PREFIX}-rollouts'
VERIFY = f'{PREFIX}-verify'
ATTRIBUTION = f'{PREFIX}-attribution'


def job_name(run):
    return get(run_path(run) / 'run.json')['job']['name']


def submit(run, entry, image, *, gpu, args=()):
    name = job_name(run)
    path = str(ROOT / 'scripts' / entry).replace('/mnt/cvlab/scratch', '/scratch', 1)
    cmd = ['runai','submit','-p',PROJECT,'--name',name,'--image',image,'--gpu',str(gpu),
           '--cpu','8' if gpu else '4','--memory','48G' if gpu else '12G','--backoff-limit','0',
           '--existing-pvc','claimname=cvlab-scratch,path=/scratch',
           '--run-as-uid','223974','--run-as-gid','11166','--environment','USER=shuli',
           '--environment','LOGNAME=shuli']
    if gpu:
        cmd += ['--node-pools','h200','--large-shm']
    cmd += ['--command','--','/bin/bash',path,*args]
    put(run_path(run) / 'attempts' / f'{name}.json', {'at':now(),'command':cmd})
    state(run, 'queued', 'submitted', job=name)
    print(call(cmd,90), flush=True)


def cleanup(run, cluster):
    name = job_name(run)
    if name in cluster:
        archive(cluster[name], run)
        call(['runai','delete','job',name,'-p',PROJECT],45)


def active_pod(run, cluster):
    name = job_name(run)
    pods = cluster.get(name) or []
    if not pods:
        return None
    pod = max(pods,key=lambda p:(p['metadata']['creationTimestamp'],p['metadata']['name']))
    phase = pod['status']['phase']
    if phase in ('Succeeded','Failed'):
        if (run_path(run)/'complete.json').exists():
            return None
        if phase=='Succeeded':
            finished=[x.get('state',{}).get('terminated',{}).get('finishedAt')
                      for x in pod['status'].get('containerStatuses',[])]
            recent=[datetime.fromisoformat(x.replace('Z','+00:00')) for x in finished if x]
            if not recent or (datetime.now(timezone.utc)-max(recent)).total_seconds()<90:
                return None
        archive(pods,run)
        if (run_path(run)/'complete.json').exists():
            return None
        status_path = run_path(run) / 'state.json'
        status = get(status_path)
        state(run, 'failed', 'pod_ended_without_completion', pod=pod['metadata']['name'],
              error=status.get('error') or pod['status'].get('reason') or phase)
        return None
    if phase == 'Pending':
        state(run, 'starting' if pod['spec'].get('nodeName') else 'queued', 'waiting_for_pod',
              pod=pod['metadata']['name'])
        return None
    return pod


def serve_endpoint(cluster):
    pod = active_pod(SERVE,cluster)
    if pod is None:
        return None
    name = pod['metadata']['name']
    code = ("import json,urllib.request; "
            "assert urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3).status==200; "
            "x=json.load(urllib.request.urlopen('http://127.0.0.1:8000/v1/models',timeout=3)); "
            f"assert any(r['id']=={CFG['served_model']!r} for r in x['data'])")
    try:
        call(['kubectl','exec','-n',NS,name,'--','python3','-c',code],12)
    except (RuntimeError, TimeoutError):
        state(SERVE,'starting','waiting_for_model_endpoint',pod=name)
        return None
    endpoint = f"http://{pod['status']['podIP']}:8000/v1"
    put(run_path(SERVE) / 'endpoint.json', {'at':now(),'pod':name,'url':endpoint})
    state(SERVE,'running','serving_rollouts',pod=name)
    return endpoint



def expose_active_verifiers():
    # The first launched batch's reader looks for legacy trial-level logs.
    # Point it to the real attempt-owned files until that worker exits.
    run = run_path(ROLLOUTS)
    aliases = run/'live-verifier-paths.json'
    created = get(aliases)['paths'] if aliases.exists() else []
    for attempt in sorted((run/'jobs').glob('r*/*/attempts/000')):
        trial = attempt.parent.parent
        path = trial/'verifier'
        if not (trial/'result.json').exists() and not path.exists() and not path.is_symlink():
            path.symlink_to('attempts/000/verifier',target_is_directory=True)
            created.append(str(path.relative_to(ROOT)))
    if created:
        put(aliases,{'at':now(),'paths':sorted(set(created))})


def verify_rollout_records(cluster):
    from tbv2_rollouts import trial_record

    run = run_path(VERIFY)
    if (run/'complete.json').exists():
        cleanup(VERIFY,cluster)
        return True
    previous = get(run_path(ROLLOUTS)/'result.json')
    if not (run/'run.json').exists():
        records = [trial_record(r['repeat'],r['harbor_exit']) for r in previous['records']]
        changed = any(new['confirmed_binary'] != old['confirmed_binary']
                      for new,old in zip(records,previous['records']))
        if not changed:
            return True
        put(run/'run.json', {'schema_version':1,'id':VERIFY,'kind':'analysis','status':'planned',
            'title':'LoRIF Audit · 原始 verifier 日志对账','created_at':now(),
            'job':{'name':f'lorif-{PREFIX}-verify-1202','namespace':NS,'provider':'runai'},
            'sources':{'status':f'runs/{VERIFY}/state.json','results':f'runs/{VERIFY}/result.json'},
            'artifacts':[{'label':'逐条官方 verifier 结果','path':f'runs/{ROLLOUTS}/result.json'}]})
        state(VERIFY,'planned','attempt_reconciliation')
    if job_name(VERIFY) not in cluster:
        submit(VERIFY,'run_tbv2_rollouts.sh',CFG['worker_image'],gpu=0,args=('--verify-saved',CONFIG_FILE))
    else:
        active_pod(VERIFY,cluster)
        if get(run/'state.json')['state'] == 'failed':
            raise RuntimeError('Raw verifier reconciliation failed')
    return False


def attribution_step(cluster):
    run = run_path(ATTRIBUTION)
    if (run/'complete.json').exists():
        cleanup(ATTRIBUTION,cluster)
        return True
    if job_name(ATTRIBUTION) in cluster:
        active_pod(ATTRIBUTION,cluster)
        return get(run/'state.json')['state'] == 'failed'
    if (run/'query-plan.json').exists():
        submit(ATTRIBUTION,'run_tbv2_attribution.sh',CONFIG['image'],gpu=1,args=(CONFIG_FILE,))
    return False


def close_after_audit(cluster):
    import json

    rollout = run_path(ROLLOUTS)
    cleanup(ROLLOUTS,cluster)
    cleanup(SERVE,cluster)
    owned = json.loads(call(['kubectl','get','runaijobs','-n',NS,'-l',
                            f'data-rsi-native=lorif-{PREFIX}','-o','json'],20))['items']
    cutoff = rollout/'collection-cutoff.json'
    result = get(cutoff)
    result['owned_sandbox_jobs'] = sorted(set(result.get('owned_sandbox_jobs',[])) |
                                          {j['metadata']['name'] for j in owned})
    put(cutoff,result)
    for job in owned:
        name = job['metadata']['name']
        if not name.startswith('ota-native-'):
            raise ValueError(f'Unexpected native job name {name}')
        call(['runai','delete','job',name,'-p',PROJECT],45)
    state(ROLLOUTS,'cancelled','supplemental_collection_ended_after_audit',
          evidence=result['verified_case_study'])
    if not (run_path(SERVE)/'complete.json').exists():
        finish(SERVE,{'metrics':{'gpus_released':1},'served_model':CFG['served_model'],
                      'reason':'single-task attribution and review complete'})
    return True

def step():
    cluster = jobs()
    attribution_done = attribution_step(cluster)
    if attribution_done and (run_path(ROLLOUTS)/'collection-cutoff.json').exists():
        return close_after_audit(cluster)
    if not (run_path(ROLLOUTS) / 'complete.json').exists():
        endpoint = serve_endpoint(cluster)
        if get(run_path(SERVE) / 'state.json')['state'] == 'failed':
            state(ROLLOUTS,'failed','inference_ended')
            return True
        if job_name(ROLLOUTS) in cluster:
            if PREFIX == 'tbv2-turn':
                expose_active_verifiers()
            active_pod(ROLLOUTS,cluster)
            if get(run_path(ROLLOUTS) / 'state.json')['state'] == 'failed':
                cleanup(SERVE,cluster)
                return True
        elif endpoint and (run_path(ROLLOUTS) / 'source.json').exists():
            submit(ROLLOUTS,'run_tbv2_rollouts.sh',CFG['worker_image'],gpu=0,args=(endpoint,CONFIG_FILE))
        return False

    cleanup(ROLLOUTS,cluster)
    cleanup(SERVE,cluster)
    if not (run_path(SERVE) / 'complete.json').exists():
        finish(SERVE,{'metrics':{'gpus_released':1},'served_model':CFG['served_model']})
    if not verify_rollout_records(cluster):
        return False
    return attribution_done


def main():
    run = run_path(ATTRIBUTION)
    with (run / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                done = step()
                put(run / 'supervisor.json', {'at':now(),'monitoring':not done})
                if done:
                    return
            except Exception as error:
                put(run / 'supervisor.json', {'at':now(),'monitoring':True,
                    'error':f'{type(error).__name__}: {error}'})
                print('RECONCILE',str(error),flush=True)
            time.sleep(20)


if __name__ == '__main__':
    main()
