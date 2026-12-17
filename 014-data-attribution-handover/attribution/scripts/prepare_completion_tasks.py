"""Freeze the v2 task sources and matched cached native images for the behavior screen."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import tomllib
from urllib.request import urlopen
from urllib.error import URLError

from common import ROOT, get, put, run_path, sha

TASKS = {
    'data_processing': ('csv-json-jsonl-merger','jsonl-aggregator','log-summary','jq-data-processing'),
    'data_analysis': ('pandas-etl','iris-dataset-classification'),
    'debugging': ('bash-log-processor-fix','fix_async_worker_queue','broken-python','monorepo-changelog-cli'),
    'algorithms': ('schedule-vacation','grid-pathfinding'),
}
DIR = run_path('tbv2-completion-rollouts')
CACHED = ROOT.parent/'004-runai-native-eval/production/tasks/tblite'
CFG = get(ROOT/'configs/tbv2-completion-audit.json')


def fetch(url):
    for attempt in range(3):
        try:
            with urlopen(url,timeout=9) as f:
                return f.read()
        except (URLError,TimeoutError):
            if attempt == 2:
                raise


def freeze(category,task):
    import json
    cached=DIR/'task-sources'/f'{task}.json'
    if cached.is_file():
        data=get(cached)
        assert data['task']==task and data['category']==category
        return {'task':task,'category':category,'image':data['image'],'files':len(data['files'])}
    repository = f'https://huggingface.co/datasets/{CFG["dataset"]}'
    base = f'{repository}/raw/{CFG["dataset_revision"]}/{task}'
    prefix = f'{task}/'
    listing = f'https://huggingface.co/api/datasets/{CFG["dataset"]}/tree/{CFG["dataset_revision"]}/{task}?recursive=true'
    files = json.loads(fetch(listing))
    old = CACHED/task
    original = CACHED/task/'task.toml'
    prior = tomllib.loads(original.read_text())
    mirror = DIR/'tasks'/task
    collected = {}
    for record in files:
        if record['type']!='file':
            continue
        relative = record['path'].removeprefix(prefix)
        if relative in ('instruction.md','task.toml') or relative.startswith(('environment/','tests/')):
            p = mirror/relative
            p.parent.mkdir(parents=True,exist_ok=True)
            if relative=='task.toml':
                raw = fetch(f'{base}/{relative}')
                task_cfg = tomllib.loads(raw.decode())
                prior_env = prior.get('environment',{})
                image = prior_env['docker_image']
                assert '@sha256:' in image
                official_image = task_cfg.get('environment',{}).get('docker_image')
                # The cached native image wraps an official image with terminal utilities,
                # or is built from the matching Dockerfile and context.
                expected = dict(prior_env)
                expected.pop('docker_image')
                actual = dict(task_cfg.get('environment',{}))
                actual.pop('docker_image',None)
                assert expected==actual,(task,expected,actual)
                for key,value in task_cfg.items():
                    if key!='environment':
                        assert value==prior.get(key),(task,key)
                runtime = raw.decode()
                if official_image:
                    runtime=runtime.replace(official_image,image)
                    assert runtime!=raw.decode()
                else:
                    # Use the validated instance of the same task with its native image.
                    runtime=original.read_text()
                p.write_text(runtime)
                archived = DIR/'original-task-configs'/f'{task}.toml'
                archived.parent.mkdir(exist_ok=True)
                archived.write_bytes(raw)
            else:
                raw = (old/relative).read_bytes()
                p.write_bytes(raw)
            lfs = record.get('lfs')
            if lfs:
                assert hashlib.sha256(raw).hexdigest()==lfs['oid'],(task,relative)
            else:
                git_blob = b'blob '+str(len(raw)).encode()+b'\0'+raw
                assert hashlib.sha1(git_blob).hexdigest()==record['oid'],(task,relative)
            collected[relative]={'source_sha256':hashlib.sha256(raw).hexdigest(),'runtime_sha256':sha(p)}
    assert {'instruction.md','task.toml'}<=collected.keys()
    image = tomllib.loads((mirror/'task.toml').read_text())['environment']['docker_image']
    put(DIR/'task-sources'/f'{task}.json',{'task':task,'category':category,'image':image,'files':collected})
    return {'task':task,'category':category,'image':image,'files':len(collected)}


if __name__=='__main__':
    pairs = [(group,task) for group,names in TASKS.items() for task in names]
    with ThreadPoolExecutor(max_workers=12) as pool:
        tasks = list(pool.map(lambda pair:freeze(*pair),pairs))
    plan = [{'id':f"{x['task']}--s{i:02d}",'label':f"{x['task']} · seed {i}",'total_trials':1}
            for x in tasks for i in range(1,CFG['repeats_per_task']+1)]
    put(DIR/'evaluation-plan.json',{'jobs':plan})
    put(DIR/'source.json',{'dataset':CFG['dataset'],'revision':CFG['dataset_revision'],'tasks':tasks})
    print('Frozen',len(tasks),'tasks and',len(plan),'trials')
