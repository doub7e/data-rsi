"""Independent predeclared extension of the same Python failure prefix."""
import sys
from common import ROOT, get, now, put, run_path, state
import same_prefix_pip_replay as base

OLD = base.DIR
base.RUN = RUN = 'same-prefix-pip-sampling-extra'
base.DIR = D = run_path(RUN)
base.J = JOB = 'lorif-same-prefix-pip-1205-more'
PREFIX = 'broken-python-s03-c018'
SEED = 41219000
N = 384


def register():
    if (D/'run.json').is_file():
        assert get(D/'replay-config.json')['draws_per_context'] == N
        return
    assert (OLD/'complete.json').is_file()
    assert get(OLD/'token-calibration.json')['prefixes'][PREFIX]['count']==20626
    base.register(['s03:18'])
    old_cfg = get(OLD/'replay-config.json')
    put(D/'replay-config.json',{**old_cfg,'draws_per_context':N})
    plan = get(D/'replay-plan.json')
    context = plan['contexts'][0]
    assert context['id']==PREFIX
    context['seed_base']=SEED
    context['required_prior_hash']=get(OLD/'token-calibration.json')['prefixes'][PREFIX]['hash']
    put(D/'replay-plan.json',plan)
    m = get(D/'run.json')
    m['title']='LoRIF · 同一 Python 失败前缀 · 两批独立增量采样'
    m['parameters'].update({'prefixes':plan['contexts'],'settings':get(D/'replay-config.json'),
                          'cohorts':'192+192 fixed independent seeds', 'source':OLD.name,
                          'sampling_stop':'fixed 384 draws with identical prefix, regardless of observed labels'})
    put(D/'run.json',m)
    put(D/'protocol.json',m['parameters'])
    state(RUN,'planned','two_independent_seed_batches_frozen')


def submit():
    from supervise import call, jobs

    assert get(D/'replay-config.json')['draws_per_context']==N
    assert (OLD/'complete.json').is_file()
    current = jobs()
    old_pods = current.get('lorif-same-prefix-pip-1205', [])
    if any(pod['status']['phase'] not in ('Succeeded', 'Failed') for pod in old_pods):
        raise RuntimeError('Original replay still active')
    if JOB in current or (D/'complete.json').exists():
        return
    original = OLD/'attempts/lorif-same-prefix-pip-1205.json'
    command = get(original)['command']
    command[command.index('--name')+1] = JOB
    command[-1] = str(ROOT/'scripts/run_same_prefix_pip_more.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    put(D/'attempts'/f'{JOB}.json',{'command':command,'at':now()})
    print(call(command,90))
    state(RUN,'queued','submitted',job=JOB)


def compute():
    original_finish=base.finish
    def checked_finish(run,data):
        assert run==RUN
        prior=get(OLD/'token-calibration.json')['prefixes'][PREFIX]
        current=get(D/'token-calibration.json')['prefixes'][PREFIX]
        assert current==prior, 'Native prompt tokens disagree with completed prior sampling'
        assert data['metrics']['samples']==N
        assert [s['seed'] for s in data['samples']]==list(range(SEED,SEED+N))
        original_finish(run,{**data,'previous_prefix_identical':True,'previous_run':OLD.name})
    base.finish=checked_finish
    base.replay()


if __name__=='__main__':
    {'register':register,'submit':submit,'sample':compute}[sys.argv[1]]()
