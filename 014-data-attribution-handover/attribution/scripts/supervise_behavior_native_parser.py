"""Resume the native parser replay, attribution, and local evidence page."""
import fcntl
import sys
import time

from common import ROOT, get, now, put, run_path, state
from supervise import PROJECT, archive, call, jobs

SAMPLE = 'behavior-native-parser-sampling'
AUDIT = 'behavior-native-parser-attribution'
PLAN = {
    'sampling': (SAMPLE, 'lorif-native-parser-sample-1204', 'run_behavior_native_parser_sampling.sh',
                 'behavior-scale-sampling', 'lorif-scaled-replay-1203.json', ('complete.json',)),
    'attribution': (AUDIT, 'lorif-native-parser-score-1204', 'run_behavior_native_parser_attribution.sh',
                    'behavior-scale-all-draws-attribution', 'lorif-all-draws-h200-1203.json',
                    ('audit-score-check.json', 'audit-scores.npz', 'audit-replies.json')),
    'evidence': (AUDIT, 'lorif-native-parser-review-1204', 'run_behavior_native_parser_review.sh',
                 'behavior-scale-comparison', 'lorif-scale-final-figure-cpu-1203.json',
                 ('audit-evidence.json', 'REVIEW.html', 'complete.json')),
}


def submission(tag, attempt):
    stage, base, script, template_stage, template_file, _ = PLAN[tag]
    dest = run_path(stage)
    name = base + (f'-r{attempt}' if attempt else '')
    intent = dest/'attempts'/f'{name}.json'
    code = ROOT/'scripts'/script
    if not code.is_file():
        return 'waiting_for_entrypoint'
    if tag == 'evidence':
        for f in ('behavior_native_export_evidence.py','behavior_native_audit_page.py'):
            if not (ROOT/'scripts'/f).is_file():
                return 'waiting_for_review_scripts'
    cmd = get(run_path(template_stage)/'attempts'/template_file)['command']
    cmd[cmd.index('--name')+1] = name
    cut = cmd.index('--command')
    cmd = cmd[:cut]+['--command','--','/bin/bash',
                     str(code).replace('/mnt/cvlab/scratch','/scratch',1)]
    put(intent, {'at':now(), 'command':cmd, 'stage':tag, 'attempt':attempt})
    manifest = get(dest/'run.json')
    manifest['job'] = {'provider':'runai', 'namespace':'runai-cvlab-shuli', 'name':name}
    put(dest/'run.json',manifest)
    print(call(cmd,90),flush=True)
    return 'submitted'


def reconcile():
    cluster = jobs()
    out = run_path(AUDIT)
    status = {}
    ready = True
    for tag,(stage,base,_,_,_,artifacts) in PLAN.items():
        d = run_path(stage)
        produced = all((d/n).is_file() for n in artifacts)
        related = sorted(n for n in cluster if n==base or n.startswith(base+'-r'))
        if not ready:
            status[tag] = {'state':'waiting_for_previous_stage'}
            continue
        if produced:
            for n in related:
                pods = cluster.get(n,[])
                if pods and all(p['status'].get('phase') in ('Succeeded','Failed') for p in pods):
                    archive(pods,stage)
                    result = call(['runai','delete','job',n,'-p',PROJECT],45)
                    put(d/'attempts'/f'{n}.released.json',{'at':now(),'response':result})
            status[tag] = {'state':'complete'}
            if any(any(p['status'].get('phase') not in ('Succeeded','Failed') for p in cluster.get(n,[])) for n in related):
                ready = False
            continue

        ready = False
        if not related:
            used = sorted((d/'attempts').glob(base+'-r[0-9].json'))
            attempt = max((int(x.stem.rsplit('-r',1)[1]) for x in used), default=0)
            # A terminal attempt remains in the cluster until explicitly classified below.
            status[tag] = {'state':submission(tag,attempt)}
            break
        n = related[-1]
        pods = cluster.get(n,[])
        phases = [p['status'].get('phase','Unknown') for p in pods]
        status[tag] = {'state':'submitted','job':n,'pods':phases}
        if phases and all(s in ('Failed','Succeeded') for s in phases):
            marker = d/'attempts'/f'{n}.terminal-seen.json'
            if not marker.exists():
                put(marker,{'at':now(),'clock':time.time()})
                break
            if time.time()-get(marker)['clock']<45:
                break
            archive(pods,stage)
            reason = [c.get('state',{}).get('terminated',{}) for p in pods for c in p['status'].get('containerStatuses',[])]
            transient = (any(p['status'].get('reason') in ('Evicted','Shutdown','Preempted','NodeLost') for p in pods)
                         or any(r.get('exitCode') in (137,143) and r.get('reason')!='OOMKilled' for r in reason))
            attempt = int(n.rsplit('-r',1)[1]) if '-r' in n[len(base):] else 0
            if transient and attempt<2:
                call(['runai','delete','job',n,'-p',PROJECT],45)
                status[tag]={'state':submission(tag,attempt+1),'retry_after':n}
            else:
                status[tag]['state']='terminal_before_outputs'
                status[tag]['container_status']=[{'exit':r.get('exitCode'),'reason':r.get('reason')} for r in reason]
        break
    put(out/'controller.json',{'checked_at':now(),'stages':status})
    return ready and len(status)==len(PLAN)


if __name__ == '__main__':
    with (run_path(AUDIT)/'controller.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                if reconcile():break
            except Exception as error:
                put(run_path(AUDIT)/'controller-error.json',{'at':now(),'type':type(error).__name__,'error':str(error)})
            time.sleep(15)

