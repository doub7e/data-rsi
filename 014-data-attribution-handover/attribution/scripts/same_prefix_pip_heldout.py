"""Held-out native Python replays and separately defined observed alternatives."""

from collections import Counter
import sys

from common import ROOT, get, now, put, run_path, sha, state
import same_prefix_pip_replay as base
from same_prefix_pip_panel import observed_alternative, RULE

FIRST = base.DIR
MORE = run_path('same-prefix-pip-sampling-extra')
base.RUN = RUN = 'same-prefix-pip-heldout'
base.DIR = DEST = run_path(RUN)
base.J = JOB = 'lorif-same-prefix-pip-heldout-1205'
CHOSEN = (('s01',9), ('s04',12))
DRAWS = 128


def register():
    if (DEST/'run.json').is_file():
        return
    assert (FIRST/'complete.json').is_file() and (MORE/'complete.json').is_file()
    evidence = []
    for seed, number in CHOSEN:
        path = base.prefix_path(seed,number)
        request = get(path)['request']
        history = [m['content'] for m in request['messages'] if m['role']=='user']
        last = history[-1]
        assert any('No module named' in h for h in history)
        assert any('Requirement already satisfied' in h for h in history)
        assert any('pip-26.2.2.dist-info' in h for h in history)
        assert ('Requirement already satisfied' in last if seed=='s01' else 'No module named' in last)
        evidence.append({'seed':seed,'call':number,'request':str(path.relative_to(ROOT)),
                         'sha256':sha(path),'last_observation':last})
    base.register([f'{seed}:{number}' for seed,number in CHOSEN])
    plan = get(DEST/'replay-plan.json')
    for i, context in enumerate(plan['contexts']):
        context['seed_base']=41222000+i*1000
    put(DEST/'replay-plan.json',plan)
    config={**get(FIRST/'replay-config.json'),'draws_per_context':DRAWS}
    put(DEST/'replay-config.json',config)
    put(DEST/'heldout-contexts.json', evidence)
    m = get(DEST/'run.json')
    m['title']='LoRIF · Python 两条独立失败历史的原始重采样'
    m['parameters'].update({'prefixes':plan['contexts'],'settings':config,'cohorts':'64+64 per prefix',
        'selection':'Both archived histories observed missing module and same-interpreter installation no-op. '
                    'Neither source call was used in the reported primary native contrast.',
        'broad_rule':RULE, 'broad_grader_sha256':sha(ROOT/'scripts/same_prefix_pip_panel.py')})
    m['artifacts'] += [{'label':label,'path':f'runs/{RUN}/{name}'} for name,label in [
        ('heldout-contexts.json','冻结的新历史及观察'), ('broad-counts.json','明确其他动作的计数'),
        ('query-pack-broad.json','宽口径保留的全部真实样本')]]
    put(DEST/'protocol.json',m['parameters'])
    put(DEST/'run.json',m)
    state(RUN,'planned','new_original_contexts_and_two_seed_cohorts_frozen')


def submit():
    from supervise import call, jobs
    names = jobs()
    old = ['lorif-same-prefix-pip-1205','lorif-same-prefix-pip-1205-more']
    if any(pod['status']['phase'] not in ('Succeeded','Failed') for name in old for pod in names.get(name,[])):
        raise RuntimeError('Previous sampling still active')
    assert get(DEST/'replay-config.json')['draws_per_context']==DRAWS
    if JOB in names or (DEST/'complete.json').is_file():
        return
    command = get(FIRST/'attempts/lorif-same-prefix-pip-1205.json')['command']
    command[command.index('--name')+1] = JOB
    command[-1] = str(ROOT/'scripts/run_same_prefix_pip_heldout.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    put(DEST/'attempts'/f'{JOB}.json',{'command':command,'at':now()})
    print(call(command,90))
    state(RUN,'queued','submitted',job=JOB)


def compute():
    original_finish=base.finish

    def finish_with_alternatives(run, result):
        assert run==RUN and result['metrics']['samples']==DRAWS*len(CHOSEN)
        assert sha(ROOT/'scripts/same_prefix_pip_panel.py')==get(DEST/'protocol.json')['broad_grader_sha256']
        pack = get(DEST/'query-pack.json')
        classes = {row['id']: row for row in get(DEST/'classification.json')['classifications']}
        all_rows = []
        counts = Counter()
        for sample in pack['samples']:
            strict = classes[sample['id']]
            assert strict['behavior'] == sample['behavior']
            try:
                answer,category = observed_alternative(strict)
            except ValueError:
                answer,category = None,'unclassified_shell_quote'
            counts[(sample['prefix_id'],sample['cohort'],category)] += 1
            all_rows.append({**sample,'behavior':answer,'observed_action':category})
        put(DEST/'query-pack-broad.json',{**pack,'behavior_definition':RULE,'samples':all_rows})
        put(DEST/'broad-counts.json',[{'prefix_id':p,'cohort':c,'label':k,'count':v}
                                   for (p,c,k),v in sorted(counts.items())])
        result['metrics']['broad_absent'] = sum(row['behavior'] is False for row in all_rows)
        original_finish(run,result)

    base.finish=finish_with_alternatives
    base.replay()


if __name__=='__main__':
    {'register':register,'submit':submit,'sample':compute}[sys.argv[1]]()
