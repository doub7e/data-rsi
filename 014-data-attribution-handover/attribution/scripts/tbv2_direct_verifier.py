"""Run the pinned verifier assertions in finished agent sandboxes while the
standard Harbor verifier installs its reporting dependencies."""
from pathlib import Path
import json
import subprocess

from common import ROOT, finish, get, now, progress, put, run_path, sha, state
from supervise import ENV, NS

RUN = 'tbv2-turn-exact-assertions'
ROLLOUTS = run_path('tbv2-turn-rollouts')
CODE = """
import hashlib,json,pathlib,runpy,sys,pandas
p=pathlib.Path('/tests/test_outputs.py')
assert pandas.__version__ == '2.3.3', pandas.__version__
digest=hashlib.sha256(p.read_bytes()).hexdigest()
assert digest == sys.argv[1],digest
scope=runpy.run_path(str(p))
tests={}
names=['test_no_full_file_print_or_cat','test_expected_output']
for name in names:
    try: scope[name]()
    except AssertionError as e:
        tests[name]={'status':'failed','evidence':str(e)[:200]}
    except Exception as e:
        tests[name]={'status':'error','type':type(e).__name__}
    else:
        tests[name]={'status':'passed'}
print(json.dumps({'source_sha256':digest,'pandas':pandas.__version__,'tests':tests}))
"""


def diagnostics_once():
    cfg = get(ROOT/'configs/tbv2-turn-audit.json')
    dest = run_path(RUN)
    if not (dest/'run.json').exists():
        put(dest/'run.json', {'schema_version':1,'id':RUN,'kind':'analysis','status':'planned',
            'title':'LoRIF Audit · 结束轨迹的原始 verifier 断言','created_at':now(),
            'parameters':{'dataset_revision':cfg['dataset_revision'],'task':cfg['task'],
                          'source':'completed agent sandbox, exact assertion functions'},
            'sources':{'status':f'runs/{RUN}/state.json','progress':f'runs/{RUN}/progress.json',
                       'results':f'runs/{RUN}/result.json'},
            'artifacts':[]})
    manifest = get(ROLLOUTS/'source.json')
    expected = manifest['files']['tests/test_outputs.py']['sha256']
    for attempt in sorted((ROLLOUTS/'jobs').glob('r*/*/attempts/000')):
        repeat = int(attempt.parents[2].name[1:])
        verdict = dest/'verified'/f'r{repeat:03d}.json'
        trace = attempt/'agent/trajectory.json'
        stdout = (ROLLOUTS/'logs'/f'r{repeat:03d}.log')
        if verdict.exists() or not trace.exists() or not (attempt/'native-pod.json').exists():
            continue
        if not stdout.exists() or 'verification started' not in stdout.read_text(errors='replace'):
            continue
        pod = get(attempt/'native-pod.json')['metadata']['name']
        digest = sha(trace)
        p = subprocess.run(['kubectl','--request-timeout=12s','-n',NS,'exec',pod,'--',
                 'python3','-c',CODE,expected],env=ENV,capture_output=True,text=True,timeout=18)
        if p.returncode or digest != sha(trace):
            continue
        result = json.loads(p.stdout)
        tests = result['tests']
        assert result['source_sha256']==expected and len(tests)==2
        statuses = {x['status'] for x in tests.values()}
        confirmed = int(statuses=={'passed'}) if 'error' not in statuses else None
        row = {'repeat':repeat,'confirmed_binary':confirmed,'tests':tests,
               'pandas':result['pandas'],'verifier_source_sha256':expected,
               'trial_path':str(attempt.parent.parent.relative_to(ROOT)),
               'source':str(trace.relative_to(ROOT)),'source_sha256':digest,'at':now()}
        put(verdict,row)
    records = [get(x) for x in sorted((dest/'verified').glob('r*.json'))]
    count = {n:sum(x['confirmed_binary']==n for x in records) for n in (0,1)}
    progress(RUN,sum(min(1,n) for n in count.values()),2,'both_verdict_signs',
             verified_passes=count[1],verified_failures=count[0])
    if all(count.values()):
        finish(RUN,{'metrics':{'verified_passes':count[1],'verified_failures':count[0]},'records':records})
    else:
        state(RUN,'running','waiting_for_both_verdicts')
    for x in records:
        print(x['repeat'],x['confirmed_binary'],x['tests'])


if __name__ == '__main__':
    diagnostics_once()
