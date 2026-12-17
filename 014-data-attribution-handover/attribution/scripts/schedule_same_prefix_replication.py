"""Additional independent seeds for the exact same archived s03 prompt."""
import argparse

from common import CONFIG, now, get, put, run_path, sha, state

ORIGINAL = 'schedule-same-prefix-sampling'
RUN = 'schedule-same-prefix-sampling-replicate'
JOB = 'lorif-schedule-prefix-repl-1205'


def register():
    source, dest = run_path(ORIGINAL), run_path(RUN)
    if (dest/'run.json').exists():
        return
    assert (source/'complete.json').is_file()
    plan = get(source/'replay-plan.json')
    ctx = next(c.copy() for c in plan['contexts'] if c['id']=='s03-c006')
    ctx.update(seed_base=2051205530, seed_cohorts={'first_64':[0,64],'last_64':[64,128]})
    settings = get(source/'sampling-config.json')
    settings['draws_per_context'] = 128
    original = get(source/'result.json')['samples']
    assert not set(range(ctx['seed_base'], ctx['seed_base']+128)).intersection(x['seed'] for x in original)
    plan.update(contexts=[ctx], original_plan_sha256=sha(source/'replay-plan.json'),
                selection='Repeat only s03 because it had the most adjudicable responses. Same original prompt; 128 disjoint seeds, two 64-seed cohorts.')
    put(dest/'replay-plan.json',plan)
    put(dest/'sampling-config.json',settings)
    m = get(source/'run.json')
    m.update(id=RUN, title='LoRIF · 日期注释放进日期字段 · 同一 s03 前缀独立复采',
             created_at=now(), job={**m['job'],'name':JOB})
    m['parameters'].update(replication_reason='Most action-adjudicable of the two original prompts', draws_per_context=128,
                           model_revision=CONFIG['model_revision'])
    m['sources']={k:v.replace(f'runs/{ORIGINAL}/',f'runs/{RUN}/',1) for k,v in m['sources'].items()}
    m['artifacts']=[{**a,'path':a['path'].replace(f'runs/{ORIGINAL}/',f'runs/{RUN}/',1)} for a in m['artifacts']]
    put(dest/'run.json',m)
    state(RUN,'planned','same_s03_prompt_disjoint_seeds_frozen')


def submit():
    from supervise import call,jobs

    source, dest = run_path(ORIGINAL), run_path(RUN)
    assert (dest/'run.json').is_file()
    if JOB in jobs() or (dest/'complete.json').exists():
        return
    attempt = get(source/'attempts/lorif-schedule-prefix-sample-1205.json')
    cmd=attempt['command'].copy()
    cmd[cmd.index('--name')+1] = JOB
    cmd.append(RUN)
    put(dest/'attempts'/f'{JOB}.json',{'at':now(),'command':cmd})
    print(call(cmd,90),flush=True)
    if get(dest/'state.json')['state']=='planned':
        state(RUN,'queued','submitted',job=JOB)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=('register','submit'))
    globals()[cli.parse_args().action]()
