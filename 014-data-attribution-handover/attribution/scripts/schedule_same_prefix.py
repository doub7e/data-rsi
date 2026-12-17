"""Freeze and launch original schedule-vacation failure prefixes for repeated sampling."""
import argparse
import hashlib
import json

from common import CONFIG, ROOT, get, now, put, run_path, sha, state

RUN = 'schedule-same-prefix-sampling'
JOBS = ('lorif-schedule-prefix-sample-1205',)
SOURCE = run_path('tbv2-completion-rollouts') / 'jobs'
VERIFIER = run_path('outcome-schedule-date-verifier')
PREVIOUS = run_path('behavior-native-parser-sampling')
TASK = 'schedule-vacation'
SETTINGS = {'draws_per_context': 64, 'temperature': 0.6, 'max_output_tokens': 4096,
            'served_model': 'lorif-audit-coldstart-8b'}
CONTEXTS = (
    ('s03-c006', 's03', 'schedule-vacation__XAcHGKn', 6, 15085, 2051205030),
    ('s04-c007', 's04', 'schedule-vacation__Yrc23Vz', 7, 15398, 2051205130),
)


def history(path):
    doc = get(path)
    req = doc['request']
    response = doc['response']
    assert req['response_format'] in (None, 'None') and req['reasoning_effort'] in (None, 'None')
    assert req['temperature'] == SETTINGS['temperature']
    return req, response


def register():
    dest = run_path(RUN)
    if (dest / 'run.json').is_file():
        return
    assert get(VERIFIER/'state.json')['state'] == 'succeeded'
    rows = []
    for label, seed, trial, call, expected_tokens, seed_base in CONTEXTS:
        source = SOURCE/f'{TASK}--{seed}'/trial/'attempts/000/agent/probe-calls'/f'call-{call:05d}.json'
        req, rsp = history(source)
        assert req['messages'][-1]['role'] == 'user'
        assert 'ValueError: time data' in req['messages'][-1]['content']
        assert 'semester' in req['messages'][-1]['content']
        assert rsp['usage']['prompt_tokens'] == expected_tokens
        rows.append({'id': label, 'task': TASK, 'trial': trial, 'call_index': call,
                     'request_path': str(source.relative_to(ROOT)), 'request_sha256': sha(source),
                     'messages_sha256': hashlib.sha256(json.dumps(req['messages']).encode()).hexdigest(),
                     'history_input_tokens': expected_tokens, 'prior_seed': req['seed'], 'seed_base': seed_base,
                     'seed_cohorts': {'first_32': [0, 32], 'last_32': [32, 64]},
                     'prior_response': rsp['choices'][0]['message'],
                     'prior_following_observation': get(source.with_name(f'call-{call+1:05d}.json'))['request']['messages'][-1]['content'][-2200:]})
    put(dest/'replay-plan.json', {
        'selection': 'Actual next responses after two archived Alice date parsing failures. Preserve all archived messages unchanged.',
        'historical_prompt_token_ids': 'unavailable; count must equal original vLLM usage and every new draw must return identical native input IDs per context',
        'verifier_evidence': str((VERIFIER/'paired-results.json').relative_to(ROOT)),
        'verifier_sha256': sha(VERIFIER/'paired-results.json'),
        'target_behavior': 'Proposed or implemented extraction uses a word inside the trailing comment as the end date. Action-backed local classification is primary. Analytical prose alone is secondary.',
        'unknown_policy': 'Length caps, parser rejects and untestable responses are retained; an absent target behavior is not inferred from lack of a grade.',
        'contexts': rows,
    })
    put(dest/'sampling-config.json', SETTINGS)
    old = get(PREVIOUS/'run.json')
    put(dest/'run.json', {
        'schema_version': 1, 'id': RUN, 'title': 'LoRIF · 日期注释当作日期 · 固定历史前缀重采样',
        'kind': 'analysis', 'status': 'planned', 'created_at': now(),
        'tags': ['lorif','same-prefix','schedule-vacation'],
        'parameters': {**SETTINGS, 'model_revision': CONFIG['model_revision'],
                       'baseline_sampling': old['job']['name'], 'contexts': [r['id'] for r in rows]},
        'job': {'provider': 'runai', 'namespace': 'runai-cvlab-shuli', 'name': JOBS[0]},
        'sources': {k: f'runs/{RUN}/{v}.json' for k,v in [('status','state'), ('progress','progress'), ('results','result')]},
        'artifacts': [{'label': label, 'path': f'runs/{RUN}/{f}'} for label,f in [
            ('真实历史前缀与冻结种子', 'replay-plan.json'), ('模型和采样配置', 'sampling-config.json'),
            ('模型采样结果及逐条原始回复路径', 'result.json'), ('动作判定与例子', 'REPORT.md'),
        ]],
    })
    state(RUN,'planned','historical_failure_prefixes_and_seeds_frozen')


def submit():
    from supervise import call, jobs

    dest = run_path(RUN)
    assert (dest/'run.json').is_file()
    if JOBS[0] in jobs() or (dest/'complete.json').exists():
        return
    old = get(PREVIOUS/'attempts/lorif-native-parser-sample-1204.json')
    cmd = old['command'].copy()
    cmd[cmd.index('--name')+1] = JOBS[0]
    assert cmd[-1].endswith('run_behavior_native_parser_sampling.sh')
    cmd[-1] = str(ROOT/'scripts/run_schedule_same_prefix.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    attempt = dest/'attempts'/f'{JOBS[0]}.json'
    put(attempt, {'at':now(), 'command':cmd})
    print(call(cmd,90),flush=True)
    if get(dest/'state.json')['state'] == 'planned':
        state(RUN,'queued','submitted',job=JOBS[0])


def sample():
    import behavior_scale_sample as base

    old = base.sample

    def original_prefix(ctx,i):
        doc = old(ctx,i)
        if doc['input_tokens'] != ctx['history_input_tokens']:
            raise ValueError(f"vLLM prompt length drift in {ctx['id']}: {doc['input_tokens']} versus {ctx['history_input_tokens']}")
        return doc

    base.sample = original_prefix
    base.main()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('register','submit','sample'))
    args = parser.parse_args()
    globals()[args.action]()
