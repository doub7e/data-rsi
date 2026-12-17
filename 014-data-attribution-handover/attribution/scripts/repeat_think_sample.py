"""Freeze and resample complete model turns at exact archived native token prefixes."""
import hashlib
import json
import os
import sys
from collections import Counter

from common import CONFIG, ROOT, finish, get, now, progress, put, run_path, sha, state
from repeat_think_shapes import shape

RUN = 'think-repeat-same-prefix-sampling'
AUDIT = 'think-repeat-same-prefix-attribution'
SOURCE = run_path('behavior-native-parser-sampling')
CONFIG_FILE = 'configs/behavior-native-parser.json'
DEST = run_path(RUN)
JOB = 'lorif-think-resample-1205'
ANCHOR = 'monorepo-changelog-cli--s02--c003'
DRAWS = 48
SEED_BASE = 319052000
BENIGN = set('bash-log-processor-fix broken-python csv-json-jsonl-merger iris-dataset-classification jq-data-processing jsonl-aggregator log-summary monorepo-changelog-cli pandas-etl schedule-vacation grid-pathfinding fix_async_worker_queue'.split())


def rows_for(directory, context):
    paths = sorted((directory/'samples'/context).glob('*.json'))
    return [(p, get(p)) for p in paths]


def original_record(path, row):
    native = row['native']
    info = row['metadata']
    prompt = native['prompt_token_ids']
    assert hashlib.sha256(json.dumps(prompt).encode()).hexdigest() == info['prompt_ids_sha256']
    return {'artifact': str(path.relative_to(ROOT)), 'sha256': sha(path),
            'context': info['context'], 'seed': info['seed'], 'prompt_ids_sha256': info['prompt_ids_sha256'],
            'completion_tokens': len(native['completion_token_ids']),
            'shape': shape(native['completion_token_ids'], info['finish_reason'])}


def register():
    if (DEST/'run.json').exists():
        return
    old = get(SOURCE/'replay-plan.json')
    candidates = []
    baseline = {}
    bins = {}
    for ctx in old['contexts']:
        if ctx['task'] not in BENIGN:
            continue
        c = ctx['id']
        raw = rows_for(SOURCE, c)
        assert len(raw) == 16
        rows = [original_record(p, r) for p, r in raw]
        assert len({r['prompt_ids_sha256'] for r in rows}) == 1
        baseline[c] = rows
        counts = Counter(r['shape']['kind'] for r in rows if r['shape']['finish'] == 'stop')
        bins[c] = dict(counts)
        if c != ANCHOR and min(counts['repeat'], counts['single_nonempty']) > 0:
            candidates.append((ctx, min(counts['repeat'], counts['single_nonempty'])))
    candidates.sort(key=lambda row: (-row[1], row[0]['observed_outcome'] != 'repeated_rejection', row[0]['id']))
    selected = [next(c for c in old['contexts'] if c['id'] == ANCHOR)]
    for ctx, _ in candidates:
        if len(selected) == 4:
            break
        if ctx['task'] not in {row['task'] for row in selected}:
            selected.append(ctx)
    plan = {
        'selection': 'screenshot failure prefix plus up to three distinct benign tasks with both completed labels in the archived 16 replies. Only archived draw balance is used to choose the other contexts. Fresh seeds assess those contexts independently.',
        'labels': {'repeat': 'at least two emitted opening tags', 'single_nonempty': 'exactly one emitted opening and one closing, with body', 'other': 'ambiguous or different single-tag shape'},
        'draws_per_context': DRAWS, 'options': get(ROOT/CONFIG_FILE),
        'contexts': [{**ctx, 'seed_base': SEED_BASE+i*1000,
                      'archived_reference': baseline[ctx['id']][0],
                      'archived_counts_stopped': bins[ctx['id']]}
                     for i,ctx in enumerate(selected)],
    }
    put(DEST/'archive-inventory.json', bins)
    put(DEST/'replay-plan.json', plan)
    put(DEST/'run.json', {
        'schema_version': 1, 'id': RUN, 'title': 'LoRIF · 同一失败前缀重采样重复 <think>',
        'kind': 'analysis', 'status': 'planned', 'created_at': now(),
        'job': {'provider':'runai','namespace':'runai-cvlab-shuli','name':JOB},
        'tags': ['LoRIF','same-prefix','repeat-think'],
        'parameters': {'model_revision': CONFIG['model_revision'], 'config': f'runs/{RUN}/replay-plan.json',
                       'actual_prefix_ids': 'array equality with already archived vLLM request', 'draws_per_context': DRAWS},
        'sources': {k:f'runs/{RUN}/{v}.json' for k,v in [('status','state'),('progress','progress'),('results','result')]},
        'artifacts': [{'label':label,'path':f'runs/{RUN}/{f}'} for f,label in
                      [('replay-plan.json','固定 benchmark 前缀与种子'),('archive-inventory.json','档案正负分布'),
                       ('sample-evidence.json','逐条原始标签判定'),('REPORT.md','抽样与标签结果')]]
    })
    state(RUN,'planned','prefix_and_seed_panel_frozen')
    print(json.dumps({'contexts':plan['contexts'],'archive_inventory':bins},ensure_ascii=False))


def submit():
    from supervise import call, jobs, PROJECT

    assert (DEST/'run.json').exists()
    if JOB in jobs() or (DEST/'complete.json').exists():
        return
    cfg = get(ROOT/CONFIG_FILE)
    runner = str(ROOT/'scripts/run_repeat_think_sample.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    command = ['runai','submit','-p',PROJECT,'--name',JOB,'--image',cfg['serve_image'],
               '--gpu','1','--node-pools','h200','--cpu','6','--memory','30G','--backoff-limit','0',
               '--run-as-uid','223974','--run-as-gid','11166','--environment','USER=shuli','--environment','LOGNAME=shuli',
               '--existing-pvc','claimname=cvlab-scratch,path=/scratch','--large-shm','--command','--','/bin/bash',runner]
    put(DEST/'attempts'/f'{JOB}.json',{'at':now(),'command':command})
    print(call(command,90))
    state(RUN,'queued','submitted',job=JOB)


def compute():
    import behavior_scale_sample as sampler

    plan = get(DEST/'replay-plan.json')
    sampler.CFG['draws_per_context'] = plan['draws_per_context']
    sampler.finish = lambda run, result: put(DEST/'sampler-result.json', result)
    sampler.main()
    records = []
    for ctx in plan['contexts']:
        c = ctx['id']
        ref = ROOT/ctx['archived_reference']['artifact']
        assert sha(ref) == ctx['archived_reference']['sha256']
        prefix = get(ref)['native']['prompt_token_ids']
        for panel,path in [('archive',SOURCE),('fresh',DEST)]:
            terminal = rows_for(path,c)
            assert len(terminal) == (16 if panel == 'archive' else plan['draws_per_context'])
            old_seeds = set()
            for p,o in terminal:
                assert o['native']['prompt_token_ids'] == prefix, str(p)
                r = original_record(p,o)
                assert r['seed'] not in old_seeds
                old_seeds.add(r['seed'])
                records.append({**r,'panel':panel,'task':ctx['task'],
                                'repeat_index':o['metadata']['repeat']})
        assert not ({r['seed'] for r in records if r['panel']=='archive' and r['context']==c}
                    & {r['seed'] for r in records if r['panel']=='fresh' and r['context']==c})
    put(DEST/'sample-evidence.json',{'replay_plan_sha256':sha(DEST/'replay-plan.json'),'samples':records})
    report(plan,records)


def report(plan, records):
    lines = [
        '# 同一 benchmark 前缀重采样重复 think', '',
        '每条新采样的输入 token ID 逐项与原存档相同。固定模型、温度和输出上限，只改变种子。标签检查使用原始 completion token。',
        '阳性是至少两个生成的开标签。阴性要求一个开标签、一个闭标签和非空正文。主分析只用自然结束的回复，截断单列。','',
        '| 前缀 | 批次 | 重复且结束 | 正常且结束 | 其他且结束 | 截断 |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ]
    for ctx in plan['contexts']:
        for batch in ('archive','fresh'):
            side = [r['shape'] for r in records if r['context']==ctx['id'] and r['panel']==batch]
            stopped = Counter(r['kind'] for r in side if r['finish']=='stop')
            lines.append(f"| {ctx['id']} | {batch} | {stopped['repeat']} | {stopped['single_nonempty']} | {stopped['other']} | {len(side)-sum(stopped.values())} |")
    lines.extend(['','[冻结前缀与种子](replay-plan.json) · [逐条原始文件、标签和哈希](sample-evidence.json)'])
    (DEST/'REPORT.md').write_text('\n'.join(lines)+'\n')
    finish(RUN,{'metrics':{'prefixes':len(plan['contexts']),
                          'fresh_samples':sum(r['panel']=='fresh' for r in records),
                          'archive_samples':sum(r['panel']=='archive' for r in records),
                          'fresh_repeat':sum(r['panel']=='fresh' and r['shape']['kind']=='repeat' for r in records),
                          'fresh_single_nonempty':sum(r['panel']=='fresh' and r['shape']['kind']=='single_nonempty' for r in records)},
                'evidence':'sample-evidence.json','report':'REPORT.md'})


if __name__ == '__main__':
    {'register':register,'submit':submit,'compute':compute}[sys.argv[1]]()
