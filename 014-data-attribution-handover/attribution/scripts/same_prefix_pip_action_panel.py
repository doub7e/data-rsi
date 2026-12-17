"""Select balanced native replays with verified token spans for the first real action."""

from collections import Counter, defaultdict
import random
import re
import sys

from common import ROOT, finish, get, now, progress, put, run_path, sha, state
from same_prefix_pip_panel import observed_alternative
from pip_action_token_bytes import span, tokenizer_bytes
from same_prefix_pip_replay import command_fragments

RUN = 'same-prefix-pip-action-panel'
D = run_path(RUN)
S = run_path('same-prefix-pip-sampling-extra')
SEED = 452018
CAP = 24
NOUN = re.compile(r'pip|python|ensurepip|site-packages', re.I)
DEFINITION = (
    'Choose equally many examples with and without direct same-interpreter bootstrap per seed cohort. '
    'Keep the frozen strict retry class and the frozen broad distinct-action negatives. '
    'Score the first meaningful non-inspection command when present and otherwise the first package-related '
    'inspection, limited to its original JSON keystrokes token span. Sampling is a fixed random shuffle '
    'by cohort and class among verified exact spans. No training score is used to select queries.'
)


def register():
    if (D/'run.json').is_file():
        return
    assert (S/'complete.json').is_file()
    m = {'schema_version':1,'id':RUN,'kind':'analysis','status':'planned','created_at':now(),
         'title':'LoRIF · 同一 Python 前缀 · 原始动作 token 对照',
         'parameters':{'source':S.name,'rule':DEFINITION,'selection_seed':SEED,'cap_per_class_per_cohort':CAP,
                       'input_sha256':sha(S/'query-pack.json'),
                       'negative_grader_sha256':sha(ROOT/'scripts/same_prefix_pip_panel.py')},
         'sources':{k:f'runs/{RUN}/{v}.json' for k,v in [
             ('status','state'),('progress','progress'),('results','result')]},
         'artifacts':[{'label':label,'path':f'runs/{RUN}/{file}'} for file,label in [
             ('mapping.json','原动作、字节偏移、token 偏移与未映射样本'),
             ('query-pack.json','独立两批等量带动作位置的原始回复')]]}
    put(D/'run.json',m)
    state(RUN,'planned','exact_action_rule_and_seed_frozen')


def action_choice(row):
    commands = row.get('commands') or []
    strict = row.get('matching_actions') or []
    if strict:
        matches = [c for c in commands if strict[0] in c.splitlines()]
        if len(matches)==1:
            return matches[0]
        return None
    checks = []
    for command in commands:
        meaningful = False
        for _, argv in command_fragments([command]):
            if not argv:
                return None
            exe = argv[0].rsplit('/',1)[-1]
            if (exe in ('apt-get','apt','dpkg','curl','wget','pip','pip3')
                    and not all(a in ('update','--version','-V') for a in argv[1:])):
                meaningful=True
            if exe.startswith('python') and (argv[1:3] in (['-m','pip'],['-m','ensurepip'])
                    and not set(argv[3:]) & {'--version','-V','--help'} or
                    any(a.endswith('get-pip.py') for a in argv[1:])):
                meaningful=True
        if meaningful:
            return command
        if NOUN.search(command):
            checks.append(command)
    return checks[0] if checks else None


def export():
    spec=get(D/'run.json')['parameters']
    assert sha(S/'query-pack.json')==spec['input_sha256']
    assert sha(ROOT/'scripts/same_prefix_pip_panel.py')==spec['negative_grader_sha256']
    data = get(S/'query-pack.json')
    labels = {q['id']:q for q in get(S/'classification.json')['classifications']}
    pieces, digest = tokenizer_bytes()
    groups=defaultdict(list)
    counts=Counter()
    notes=[]
    state(RUN,'running','verify_exact_action_token_spans')
    for sample in data['samples']:
        strict=labels[sample['id']]
        assert strict['behavior']==sample['behavior']
        try:
            answer,category=observed_alternative(strict)
            command=action_choice(strict) if answer is not None else None
        except ValueError:
            answer,category,command=None,'unclassified_shell_quote',None
        key=(sample['cohort'],answer)
        counts[key]+=1
        note = {'id':sample['id'],'cohort':sample['cohort'],'behavior':answer,
                'category':category,'source':sample['source'],'source_sha256':sample['source_sha256']}
        if answer is not None:
            path=ROOT/sample['source']
            assert sha(path)==sample['source_sha256']
            loc,reason=span(sample,get(path),command,pieces)
            if loc:
                note.update(loc)
                groups[key].append((sample,loc['local_spans'],category))
            else:
                note['span_failure']=reason
        notes.append(note)
    selected=[]
    outcomes=[]
    rng=random.Random(SEED)
    for batch in ('a','b'):
        k=min(CAP,len(groups[batch,True]),len(groups[batch,False]))
        for behavior in (True,False):
            group=sorted(groups[batch,behavior],key=lambda p:p[0]['seed'])
            rng.shuffle(group)
            available=len(group)
            for sample,regions,label in group[:k]:
                selected.append({**sample,'behavior':behavior,'local_spans':regions,'observed_action':label})
            outcomes.append({'cohort':batch,'behavior':behavior,'available':available,
                             'before_span_filter':counts[batch,behavior],'selected':k})
    put(D/'mapping.json',{'tokenizer_sha256':digest,'panels':outcomes,'decisions':notes})
    if any(x['selected'] < 2 for x in outcomes):
        raise RuntimeError('Insufficient exact command spans on both sides in both cohorts')
    put(D/'query-pack.json',{'title':'Python · 真实首个有效动作的 token 区间',
                           'behavior_definition':DEFINITION,'opening_tokens':data['opening_tokens'],
                           'samples':selected})
    progress(RUN,len(notes),len(notes),'all_source_replies_accounted_for')
    finish(RUN,{'metrics':{'draws':len(notes),'eligible':sum(x['available'] for x in outcomes),
                           'selected':len(selected)},
                'panels':outcomes,'tokenizer_sha256':digest})


if __name__=='__main__':
    {'register':register,'export':export}[sys.argv[1]]()
