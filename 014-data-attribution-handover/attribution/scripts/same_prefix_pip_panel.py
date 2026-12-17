"""Package the sensitivity contrast without changing any native replay."""
from collections import Counter
from pathlib import PurePosixPath
import sys
from common import finish, get, now, progress, put, run_path, sha, state
from same_prefix_pip_replay import PY, READS, command_fragments

RUN = 'same-prefix-pip-alternative-panel'
D = run_path(RUN)
S = run_path('same-prefix-pip-sampling')
RULE = ('Keep all strict positives. Negatives also include completely classifiable read-only, '
        'alternative-interpreter, get-pip, and direct pip actions. Unclear execution stays unknown.')


def register():
    if (D/'run.json').is_file():
        return
    put(D/'run.json', {'schema_version':1,'id':RUN,'kind':'analysis','status':'planned','created_at':now(),
        'title':'LoRIF · 同前缀重试 Python 安装 · 明确替代动作对照',
        'parameters':{'source':S.name,'rule':RULE},
        'sources':{k:f'runs/{RUN}/{v}.json' for k,v in [('status','state'),('progress','progress'),('results','result')]},
        'artifacts':[{'label':f,'path':f'runs/{RUN}/{f}'} for f in ['counts.json','query-pack.json']]})
    state(RUN,'planned','alternative_label_rule_frozen')


def observed_alternative(row):
    if row['behavior'] is not None or row['label'] != 'other_action_or_inspection':
        return row['behavior'],row['label']
    categories = set()
    for command, parsed in command_fragments(row['commands']):
        if not parsed:
            return None,'unclassified_shell'
        actual,*args = parsed
        exe = PurePosixPath(actual).name
        if exe in READS and not set(args) & {'-exec','-execdir','-delete'} or exe=='cd':
            categories.add('inspect')
        elif (exe in ('curl','wget') and any('get-pip.py' in arg for arg in args)
              or actual in PY and args and args[0].endswith('get-pip.py')):
            categories.add('getpip')
        elif (exe in ('apt','apt-get','dpkg') and ('update' in args or any('python3-pip' in a for a in args))
              or actual.startswith('/usr/bin/python') and args[:2] in (['-m','ensurepip'],['-m','pip'])):
            categories.add('other_interpreter')
        elif exe in ('pip','pip3') or actual in PY and args[:2]==['-m','pip']:
            categories.add('direct_pip')
        else:
            return None,'unclassified_shell'
    return (False, '+'.join(sorted(categories))) if categories else (None,'unclassified_shell')


def export():
    assert (D/'run.json').is_file() and (S/'complete.json').is_file()
    source = get(S/'query-pack.json')
    by_id = {row['id']:row for row in get(S/'classification.json')['classifications']}
    out = []
    counts = Counter()
    state(RUN,'running','classify_alternative_valid_actions')
    for sample in source['samples']:
        row = by_id[sample['id']]
        assert row['behavior']==sample['behavior']
        try:
            answer,category = observed_alternative(row)
        except ValueError:
            answer,category = None,'unclassified_shell_quote'
        counts[(sample['prefix_id'],sample['cohort'],category)] += 1
        out.append({**sample, 'behavior':answer, 'observed_action':category})
    put(D/'query-pack.json', {**source, 'title':'Python · 确定不重试的其他动作','behavior_definition':RULE,'samples':out})
    put(D/'counts.json',[{'prefix':p,'cohort':h,'category':k,'count':n} for (p,h,k),n in sorted(counts.items())])
    progress(RUN,len(out),len(out),'all_native_samples_accounted_for')
    finish(RUN,{'metrics':{'samples':len(out),'present':sum(x['behavior'] is True for x in out),
                           'absent':sum(x['behavior'] is False for x in out),
                           'unknown':sum(x['behavior'] is None for x in out)},
                'source_sha256':sha(S/'query-pack.json')})


if __name__=='__main__':
    {'register':register,'export':export}[sys.argv[1]]()
