"""Confirm two exact-prefix repeated-tag panels with held-out random seeds."""
import sys

from common import ROOT, get, now, put, run_path, sha, state
import repeat_think_sample as base

RUN = 'think-repeat-heldout-sampling'
DEST = run_path(RUN)
JOB = 'lorif-think-heldout-1205'
SOURCE = run_path('think-repeat-same-prefix-sampling')
CONTROL = run_path('think-repeat-common-opening-control')
CONTEXTS = ('bash-log-processor-fix--s02--c003','fix_async_worker_queue--s02--c005')
N = 64


def register():
    if (DEST/'run.json').exists():
        return
    assert (CONTROL/'complete.json').is_file()
    p = get(SOURCE/'replay-plan.json')
    contexts = {row['id']:row for row in p['contexts']}
    chosen = [{**contexts[name],'seed_base':32305000+i*1000} for i,name in enumerate(CONTEXTS)]
    p.update(contexts=chosen, draws_per_context=N,
             selection='Predeclared held-out seed replication on Bash and async queue. Both had at least 12 length-paired controls after requiring identical opening in the original fresh panel.')
    p['prior_control_sha256'] = sha(CONTROL/'protocol.json')
    put(DEST/'replay-plan.json',p)
    existing = get(SOURCE/'run.json')
    existing.update(id=RUN,created_at=now(),status='planned',title='LoRIF · 重复思考标签 · 两个独立种子面板复验')
    existing['job']['name'] = JOB
    existing['sources'] = {k:v.replace(SOURCE.name,RUN) for k,v in existing['sources'].items()}
    existing['artifacts'] = [{**row,'path':row['path'].replace(SOURCE.name,RUN)}
                             for row in existing['artifacts'] if not row['path'].endswith('archive-inventory.json')]
    existing['parameters'].update(config=f'runs/{RUN}/replay-plan.json',draws_per_context=N)
    put(DEST/'run.json',existing)
    state(RUN,'planned','heldout_seed_list_and_two_prefixes_frozen')


def submit():
    from supervise import jobs,call

    assert (DEST/'run.json').is_file()
    if JOB in jobs() or (DEST/'complete.json').is_file():
        return
    argv = get(SOURCE/'attempts/lorif-think-resample-1205.json')['command']
    argv[argv.index('--name')+1] = JOB
    argv[-1] = str(ROOT/'scripts/run_repeat_think_heldout.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    put(DEST/'attempts'/f'{JOB}.json',{'command':argv,'at':now()})
    print(call(argv,90))
    state(RUN,'queued','submitted',job=JOB)


def compute():
    base.RUN,base.DEST = RUN,DEST
    base.compute()


if __name__=='__main__':
    {'register':register,'submit':submit,'compute':compute}[sys.argv[1]]()
