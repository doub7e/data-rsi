"""Apply the frozen date-end scope to the independent s03 sampling panel."""
import argparse

from common import ROOT, get, now, put, run_path, state
import schedule_local_h200 as worker

worker.RUN = 'schedule-same-prefix-replicate-action-h200'
worker.SOURCE = 'schedule-same-prefix-sampling-replicate'
worker.BASELINE = 'schedule-same-prefix-replicate-h200'
worker.JOB = 'lorif-schedule-repl-action-1205'


def submit():
    from supervise import call,jobs

    d=run_path(worker.RUN)
    baseline=run_path(worker.BASELINE)
    assert (d/'run.json').is_file() and (baseline/'complete.json').is_file()
    if worker.JOB in jobs() or (d/'complete.json').is_file():
        return
    old=get(baseline/'run.json')['job']['name']
    cmd=get(baseline/'attempts'/f'{old}.json')['command'].copy()
    cmd[cmd.index('--name')+1]=worker.JOB
    cmd[-3:]=[str(ROOT/'scripts/run_schedule_local_replicate.sh').replace('/mnt/cvlab/scratch','/scratch',1)]
    put(d/'attempts'/f'{worker.JOB}.json',{'at':now(),'command':cmd})
    print(call(cmd,90),flush=True)
    if get(d/'state.json')['state']=='planned':
        state(worker.RUN,'queued','submitted',job=worker.JOB)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=('register','submit','compute'))
    {'register':worker.register,'submit':submit,'compute':worker.compute}[cli.parse_args().action]()
