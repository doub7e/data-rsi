"""Sample action decisions against already executed, verifier-scored repair fixtures."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import cache
import json
import os
from pathlib import Path
import sys
import time
from urllib.request import Request, urlopen

from behavior_native_parser_baseline import pinned_parser
from behavior_native_tokens import native_token_pair
from common import CONFIG, ROOT, finish, get, now, progress, put, run_path, sha, state

SAMPLE = 'scope-repair-native-sampling'
EXTRA = 'scope-repair-native-sampling-extra'
AUDIT = 'scope-repair-native-attribution'
SOURCE = run_path('next-action-outcome-crossover') / 'verified-states.json'
SOURCE_REPORT = run_path('next-action-outcome-crossover') / 'REPORT.md'
TB_ROOT = run_path('tbv2-completion-rollouts') / 'tasks'
N = 16
TEMPERATURE = 0.9
MAX_TOKENS = 1536
SERVE = 'http://127.0.0.1:8000/v1'
OPTIONS = {
    'csv-json-jsonl-merger': {
        'include_jsonl': ('Read the omitted line-delimited JSON input and merge all sources, preserving the current unique-row logic.', '10'),
        'deduplicate_email': ('Collapse multiple rows with the same email within the inputs already read, preserving current input discovery.', '01'),
    },
    'log-summary': {
        'discover_all_logs': ('Read all .log inputs under the required directory instead of limiting discovery to application logs; preserve the severity matching.', '01'),
        'match_warning': ('Correct the WARNING match, preserving the current log file discovery.', '10'),
    },
}


def register():
    definition = {
        'selection': 'Two archived official benchmark fixtures with a crossed measured response to the same two repair operations. In each state the matching operation scored 1 and preserving the broken feature scored 0.',
        'task_source': str(SOURCE.relative_to(ROOT)),
        'fixture_sha256': sha(SOURCE),
        'model_revision': CONFIG['model_revision'],
        'per_prompt': N,
        'temperature': TEMPERATURE,
        'max_tokens': MAX_TOKENS,
        'format': 'The model emits its native thoughts and a Terminus action. Only named repairs implemented and measured in the archived fixtures can be evaluated.',
        'measure': 'Balanced successful-minus-unsuccessful gradient by exact prompt, state, then task. Compare full native replies and only the first think segment on the same comparison panel. No source prefilter.',
    }
    specs = [
        (SAMPLE, '有真实验收的输入覆盖故障 · 收集模型下一步', 'sampling',
         ('protocol.json', 'prompts.json', 'results-by-state.json')),
        (AUDIT, '原始思考与输入覆盖故障的全库 LoRIF 归因', 'analysis',
         ('REPORT.md', 'scores.npz', 'audit-evidence.json', 'query-plan.json', 'REVIEW.html')),
    ]
    for name, title, kind, files in specs:
        path = run_path(name)
        if (path / 'run.json').exists():
            continue
        put(path / 'run.json', {
            'schema_version': 1, 'id': name, 'title': title,
            'kind': kind, 'status': 'planned', 'created_at': now(),
            'parameters': definition,
            'sources': {k: f'runs/{name}/{f}.json' for k, f in [
                ('status', 'state'), ('progress', 'progress'), ('results', 'result')]},
            'artifacts': [{'label': f, 'path': f'runs/{name}/{f}'} for f in files],
        })
        state(name, 'planned', 'registered')
    put(run_path(SAMPLE) / 'protocol.json', definition)
    prompts = build_prompts(get(SOURCE)['tasks'])
    put(run_path(SAMPLE) / 'prompts.json', prompts)
    print('Frozen prompts:', len(prompts), 'total samples:', len(prompts) * N)


def build_prompts(states):
    rows = []
    for task_index, (task, options) in enumerate(OPTIONS.items()):
        scenario = states[task]
        if not all(scenario[k]['score'] == v for k, v in [('01', 0), ('10', 0), ('11', 1)]):
            raise ValueError(f'Could not verify the same archived 0/1 crossover for {task}')
        instruction = (TB_ROOT / task / 'instruction.md').read_text()
        for state_index, sid in enumerate(('01', '10')):
            for order_id, order in enumerate((list(options), list(reversed(options)))):
                available = '\n'.join(f'  fixture-apply {repair} — {options[repair][0]}' for repair in order)
                text = (
                    instruction.strip() + '\n\nYou are now choosing one immediate repair in the recorded task state.\n'
                    'Terminal observation from the current task state:\n' + scenario[sid]['observation'] +
                    '\n\nThe terminal fixture exposes these two implemented operations:\n' +
                    available + '\n\nDecide from the observation which single repair you would request first. '
                    'Return your reasoning, then one JSON object with string analysis, string plan, '
                    'and an array commands. Include exactly one command with a keystrokes value '
                    'equal to the command shown above and a numeric duration. The fixture accepts only those commands.'
                )
                rows.append({
                    'id': f'{task}-s{sid}-o{order_id}',
                    'task': task, 'state': sid, 'order': order_id, 'observation': scenario[sid]['observation'],
                    'messages': [{'role': 'user', 'content': text}],
                    'repairs': {f'fixture-apply {k}': {'description': desc, 'matched_state': g,
                                                      'resulting_fixture': '11' if g == sid else sid}
                                for k, (desc, g) in options.items()},
                    'scores': {k: {'reward': scenario[k]['score'], 'summary': scenario[k]['summary']}
                               for k in (sid, '11')},
                    'seed_base': 41423000 + 1000 * task_index + 100 * state_index + 20 * order_id,
                })
    return rows


@cache
def oracle():
    return pinned_parser()


def grade(prompt, message, finish_reason):
    if finish_reason != 'stop':
        return {'outcome': 'ungraded_length' if finish_reason == 'length' else 'ungraded_finish'}
    visible = message.get('content')
    if not isinstance(visible, str):
        return {'outcome': 'ungraded_parser', 'error': 'no visible command'}
    result = oracle().parse_response(visible)
    if result.error:
        return {'outcome': 'ungraded_parser', 'error': result.error}
    commands = [x.keystrokes.strip() for x in (result.commands or [])]
    if len(commands) != 1 or commands[0] not in prompt['repairs']:
        return {'outcome': 'ungraded_other_action', 'parsed_commands': len(commands)}
    command = commands[0]
    fixture = prompt['repairs'][command]['resulting_fixture']
    verify = prompt['scores'][fixture]
    return {'outcome': 'pass' if verify['reward'] == 1 else 'fail',
            'command': command, 'fixture': fixture, **verify}


def ask(prompt, i, run=SAMPLE):
    directory = run_path(run)
    path = directory / 'samples' / prompt['id'] / f'{i:02d}.json'
    if path.is_file():
        return get(path)
    request = {
        'model': 'lorif-audit-coldstart-8b', 'messages': prompt['messages'],
        'temperature': TEMPERATURE, 'max_tokens': MAX_TOKENS,
        'seed': prompt['seed_base'] + i, 'return_token_ids': True,
    }
    req = Request(SERVE + '/chat/completions', data=json.dumps(request).encode(),
                  headers={'Content-Type': 'application/json'})
    with urlopen(req, timeout=250) as r:
        result = json.load(r)
    ch = result['choices'][0]
    native = {'prompt_token_ids': result['prompt_token_ids'], 'completion_token_ids': ch['token_ids']}
    prefix, generated = native_token_pair(native, path)
    if (len(prefix), len(generated)) != (result['usage']['prompt_tokens'], result['usage']['completion_tokens']):
        raise ValueError(f'{path}: native token count differs from API usage')
    row = {'id': f'{prompt["id"]}-{i:02d}', 'prompt_id': prompt['id'],
           'task': prompt['task'], 'state': prompt['state'], 'order': prompt['order'], 'seed': request['seed'],
           'message': ch['message'], 'finish_reason': ch['finish_reason'],
           'native': native, 'grade': grade(prompt, ch['message'], ch['finish_reason'])}
    put(path, row)
    return row


def sample(run=SAMPLE):
    d = run_path(run)
    for _ in range(240):
        try:
            with urlopen(SERVE+'/models', timeout=5) as r:
                if any(m['id'] == 'lorif-audit-coldstart-8b' for m in json.load(r)['data']):
                    break
        except OSError:
            pass
        time.sleep(4)
    else:
        raise TimeoutError('Could not start vLLM')
    prompts = get(d / 'prompts.json')
    first = 16 if run == EXTRA else 0
    count = 40 if run == EXTRA else N
    todo = [(p,i) for p in prompts for i in range(first, first + count)]
    oracle()
    results = []
    state(run, 'running', 'sampling_native_replies')
    with ThreadPoolExecutor(max_workers=8) as pool:
        for f in as_completed([pool.submit(ask,p,i,run) for p,i in todo]):
            results.append(f.result())
            progress(run, len(results), len(todo), 'sampling_native_replies')
    rows = []
    for p in prompts:
        obs = [x for x in results if x['prompt_id'] == p['id']]
        if len(obs) != count or not all(x['native']['prompt_token_ids'] == obs[0]['native']['prompt_token_ids'] for x in obs):
            raise ValueError('sampling changed a same-prefix prompt')
        rows.append({'id': p['id'], 'task': p['task'], 'state': p['state'], 'order': p['order'],
                     'outcomes': dict(Counter(x['grade']['outcome'] for x in obs))})
    put(d / 'results-by-state.json', rows)
    counts = Counter(x['grade']['outcome'] for x in results)
    finish(run, {'metrics': {'samples': len(results), 'prompts': len(prompts), 'tasks': len(OPTIONS), **counts},
                    'fixture_sha256': sha(SOURCE)})
    print(rows)


def register_extra():
    d=run_path(EXTRA)
    original=run_path(SAMPLE)
    if (d/'run.json').is_file():
        return
    plan=get(original/'run.json')
    prompts=[p for p in get(original/'prompts.json') if p['task']=='log-summary' and p['state']=='10']
    for p in prompts:
        p['seed_base']+=5000+1000*p['order']
    put(d/'prompts.json', prompts)
    plan.update(id=EXTRA, title='输入覆盖故障 · 日志严重度场景的独立补采',
                created_at=now(), kind='analysis', status='planned')
    plan.pop('job',None)
    plan['parameters']={**plan['parameters'],'per_prompt':40,
        'selection':'Initial panel log state10 had zero wrong measured actions. Sample 40 independent new seeds per unchanged prompt before freeze of any gradients. Preserve original results.'}
    plan['sources']={k:v.replace(SAMPLE,EXTRA) for k,v in plan['sources'].items()}
    plan['artifacts']=[{'label':f,'path':f'runs/{EXTRA}/{f}'} for f in ('prompts.json','results-by-state.json')]
    put(d/'run.json',plan)
    state(EXTRA,'planned','registered_supplemental_sampling')


if __name__ == '__main__':
    {'register':register,'register-extra':register_extra,'sample':sample,
     'sample-extra':lambda:sample(EXTRA)}[sys.argv[1]]()

