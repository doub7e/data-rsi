"""Schedule collection, replay and H200 attribution as their inputs become ready."""
import fcntl
import time
import sys

from common import ROOT,finish,get,now,progress,put,run_path,state
from supervise import NS,PROJECT,call,jobs
from supervise_tbv2_audit import (
    ATTRIBUTION,CFG,ROLLOUTS,SERVE,CONFIG_FILE,active_pod,attribution_step,
    cleanup,job_name,serve_endpoint,submit,
)

assert CFG['run_prefix']=='tbv2-completion'
SCREEN='tbv2-completion-screen'
PROBES='tbv2-completion-probes'


def is_complete(run):
    return (run_path(run)/'complete.json').exists()


def failed(run):
    return get(run_path(run)/'state.json')['state']=='failed'


def sync_run(run,cluster,endpoint,entry,args,*,input_ready=True):
    if is_complete(run):
        cleanup(run,cluster)
        return True
    if job_name(run) in cluster:
        active_pod(run,cluster)
        return failed(run)
    if endpoint and input_ready and not failed(run):
        submit(run,entry,CFG['worker_image'],gpu=0,args=args)
    return failed(run)



def cleanup_finished_sandboxes(cluster):
    # Ownership follows the finished trial's stored pod label and the
    # namespace's current workload data, preserving active trials.
    roll=run_path(ROLLOUTS)
    history=roll/'sandbox-cleanup'
    for record in sorted((roll/'trials').glob('*.json')):
        r=get(record)
        if not r.get('trial_path'):
            continue
        trial=ROOT/r['trial_path']
        for p in sorted(trial.glob('attempts/*/native-pod.json')):
            labels=get(p)['metadata']['labels']
            name=labels.get('workloadName','')
            if not (labels.get('data-rsi-native')==CFG['sandbox_label'] and name.startswith('ota-native-')):
                continue
            up=cluster.get(name)
            if up is None or not up or any(
                x['metadata']['labels'].get('data-rsi-native')!=CFG['sandbox_label'] for x in up
            ):
                continue
            report=history/f'{name}.json'
            previous=get(report) if report.exists() else {}
            if previous.get('signal_requested'):
                continue
            if not previous:
                result=call(['runai','delete','job',name,'-p',PROJECT],30)
                previous={'at':now(),'job':name,'trial':r['id'],'output':result}
                put(report,previous)
                continue
            eligible=[x for x in up if x['status']['phase']=='Running'
                      and x['spec']['restartPolicy']=='Never'
                      and len(x['spec']['containers'])==1
                      and x['spec']['containers'][0].get('command')==['/usr/local/bin/harbor-sandbox-entrypoint']]
            if len(eligible)==1:
                pod=eligible[0]['metadata']['name']
                call(['kubectl','--request-timeout=8s','-n',NS,'exec',pod,'--',
                      '/bin/bash','-c','kill -TERM 1'],12)
                put(report,{**previous,'pod':pod,'signal_requested':now()})


def reopen_serve():
    path=run_path(SERVE)
    old=job_name(SERVE)
    manifest=get(path/'run.json')
    attempt=int(manifest['job'].get('attempt',0))+1
    name=f'lorif-tbv2-complete-serve-r{attempt}'
    history=path/'attempt-history'/old
    history.mkdir(parents=True,exist_ok=True)
    for filename in ('complete.json','result.json','state.json','endpoint.json','release-request.json'):
        file=path/filename
        if file.exists():
            file.rename(history/filename)
    manifest['job'].update(name=name,attempt=attempt)
    put(path/'run.json',manifest)
    state(SERVE,'planned','resume_for_frozen_probe_contexts')

def step():
    cluster=jobs()
    cleanup_finished_sandboxes(cluster)
    scored=attribution_step(cluster)
    rollout_finished=is_complete(ROLLOUTS) or failed(ROLLOUTS)
    probe_ready=(run_path(PROBES)/'contexts.json').exists()
    pilot_runs=[p.name for p in sorted((ROOT/'runs').glob('tbv2-completion-probe-*'))
                if (p/'run.json').exists()]
    pilot_waiting=any(not (is_complete(run) or failed(run)) for run in pilot_runs)
    probes_waiting=probe_ready and not (is_complete(PROBES) or failed(PROBES))
    need_gpu=not rollout_finished or pilot_waiting or probes_waiting
    endpoint=None
    if need_gpu:
        if is_complete(SERVE):
            reopen_serve()
        if job_name(SERVE) not in cluster:
            submit(SERVE,'serve_tbv2_audit.sh',CFG['serve_image'],gpu=1,
                   args=(str(CFG['max_output_tokens']),))
            return False
        endpoint=serve_endpoint(cluster)
        if failed(SERVE):
            return True

    sync_run(ROLLOUTS,cluster,endpoint,'run_completion_rollouts.sh',(endpoint,),
             input_ready=(run_path(ROLLOUTS)/'source.json').exists())
    for pilot in pilot_runs:
        sync_run(pilot,cluster,endpoint,'run_completion_probes.sh',(pilot,endpoint),
                 input_ready=(run_path(pilot)/'contexts.json').exists())
    if probe_ready:
        sync_run(PROBES,cluster,endpoint,'run_completion_probes.sh',(PROBES,endpoint))
    screen=run_path(SCREEN)
    if is_complete(ROLLOUTS) and not (screen/'collection-ready.json').exists():
        from completion_screen import manual_review_candidates
        candidates=manual_review_candidates()
        put(screen/'collection-ready.json',{'at':now(),'candidate_completion_locations':len(candidates)})
        progress(SCREEN,0,len(candidates),'review_tool_evidence')
        state(SCREEN,'running','review_tool_evidence')
    if not need_gpu and job_name(SERVE) in cluster and not is_complete(SERVE):
        pods=cluster[job_name(SERVE)]
        marker=run_path(SERVE)/'release-request.json'
        if not marker.exists():
            cleanup(SERVE,cluster)
            put(marker,{'at':now(),'reason':'No replay or rollout currently pending'})
            return False
        for pod in pods:
            if pod['status']['phase']=='Running':
                name=pod['metadata']['name']
                code = (
                    "import os,pathlib,signal; "
                    "children=pathlib.Path('/proc/1/task/1/children').read_text().split(); "
                    "p=[int(x) for x in children if "
                    "b'vllm.entrypoints.openai.api_server' in pathlib.Path('/proc/'+x+'/cmdline').read_bytes()]; "
                    "assert len(p)==1; os.kill(p[0],signal.SIGTERM)"
                )
                call(['kubectl','--request-timeout=8s','-n',NS,'exec',name,'--','python3','-c',code],12)
                return False
    if not need_gpu and not is_complete(SERVE):
        finish(SERVE,{'metrics':{'released_gpus':1},'reason':'No replay or rollout currently pending'})
    return scored and rollout_finished and not pilot_waiting and not probes_waiting


def main():
    path=run_path(SCREEN)
    with (path/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                done=step()
                put(path/'supervisor.json',{'at':now(),'monitoring':not done})
                if done:
                    return
            except Exception as error:
                put(path/'supervisor.json',{'at':now(),'monitoring':True,
                    'error':f'{type(error).__name__}: {error}'})
                print('RECONCILE',str(error),file=sys.stderr,flush=True)
            time.sleep(20)


if __name__=='__main__':
    main()
