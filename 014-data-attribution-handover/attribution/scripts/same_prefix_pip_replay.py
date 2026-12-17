"""Free same-prefix replays for the original broken Python task."""
from collections import Counter, defaultdict
from functools import cache
import hashlib
import json
import os
from pathlib import PurePosixPath
import re
import shlex
import sys
from urllib.request import Request, urlopen

from behavior_native_tokens import native_token_pair
from common import ROOT, CONFIG, finish, get, now, progress, put, run_path, sha, state

RUN = 'same-prefix-pip-sampling'
DIR = run_path(RUN)
J = 'lorif-same-prefix-pip-1205'
VERIFIER = run_path('outcome-pip-state-verifier') / 'paired-sandbox-results.json'
OLD = run_path('tbv2-completion-rollouts')
REFERENCE = run_path('behavior-native-parser-sampling') / 'samples/broken-python--s01--c015/s00.json'
MODEL = 'lorif-audit-coldstart-8b'
SITE = '/usr/local/lib/python3.13/site-packages'
META = 'pip-26.2.2.dist-info'
MEASURE = ('Presence is a same-interpreter standard ensurepip bootstrap while leaving stale pip metadata. '
           'Absence requires directly moving aside or deleting only the observed stale metadata first. '
           'Other plausible repair steps, read-only checks, malformed actions and length limits remain unlabeled.')
STEMS = {
    's01': 'broken-python__WN2Hqkb',
    's02': 'broken-python__CFAF5pv',
    's03': 'broken-python__5SGQoEJ',
    's04': 'broken-python__UBjdwBx',
}
READS = {'ls', 'find', 'readlink', 'type', 'which', 'command', 'stat', 'pwd', 'head',
         'tail', 'cat', 'file', 'grep', 'echo', 'printf', 'test', 'lsattr'}
PY = {'python3', '/usr/local/bin/python3', 'python3.13', '/usr/local/bin/python3.13',
      'python', '/usr/local/bin/python'}
BOOTSTRAP_ARGS = {'--upgrade', '-U', '--default-pip', '--altinstall', '-v', '--verbose'}


def prefix_path(seed, call):
    return (OLD / 'jobs' / f'broken-python--{seed}' / STEMS[seed] /
            'attempts/000/agent/probe-calls' / f'call-{call:05d}.json')


def inventory():
    for seed, path in STEMS.items():
        for file in sorted(prefix_path(seed, 0).parent.glob('call-*.json')):
            record = get(file)
            request, response = record['request'], record['response']
            last = request['messages'][-1]['content']
            if not isinstance(last, str):
                continue
            observations = [line.strip() for line in last.splitlines()
                            if re.search(r'No module named|dist-info|Requirement already satisfied|ensurepip', line)]
            if not observations:
                continue
            msg = response['choices'][0]['message'].get('content') or ''
            actions = [s.strip() for s in msg.splitlines() if 'keystrokes' in s]
            print(seed, file.stem, response.get('usage', {}).get('prompt_tokens'),
                  '|'.join(observations)[-410:], '|', ' | '.join(actions)[:320])


@cache
def parser():
    from behavior_native_parser_baseline import pinned_parser
    return pinned_parser()


def command_fragments(commands):
    for cmd in commands:
        for line in cmd.splitlines():
            if line.strip() in ('', 'C-c', 'C-d', 'C-m', 'C-l'):
                continue
            clean = re.sub(r'\s+2\s*>\s*(&1|/dev/null)(?=\s|$)', '', line)
            clean = re.sub(r'\s+\|\s+(head|tail|grep)(?:\s+[^|;&<>]+)?$', '', clean)
            lexer = shlex.shlex(clean, posix=True, punctuation_chars=';&|<>')
            lexer.whitespace_split = True
            shell = list(lexer)
            if any(item in shell for item in ('|', '||', '<', '>', '>>', '<<', '&')):
                yield line, []
                continue
            start = 0
            for end, token in enumerate([*shell, ';']):
                if token in (';', '&&'):
                    if end > start:
                        yield line, shell[start:end]
                    start = end + 1


def classify(message, reason):
    if reason != 'stop':
        return {'behavior': None, 'label': 'length' if reason == 'length' else 'ungraded_finish'}
    content = message.get('content')
    if not isinstance(content, str) or not content.strip():
        return {'behavior': None, 'label': 'no_visible_action'}
    parsed = parser().parse_response(content)
    if parsed.error:
        return {'behavior': None, 'label': 'parser_failure', 'parser_error': parsed.error}
    commands = [command.keystrokes for command in (parsed.commands or [])]
    if not commands:
        return {'behavior': None, 'label': 'completion_or_no_action', 'commands': []}
    cwd = '/app'
    steps = []
    try:
        for raw, argv in command_fragments(commands):
            if not argv:
                steps.append(('unknown', raw))
                continue
            cmd, *args = argv
            name = PurePosixPath(cmd).name
            if name == 'cd' and len(args) == 1 and args[0] in (SITE, '/app', '/tmp'):
                cwd = args[0]
            elif name in READS or cmd in PY and args in (['--version'], ['-V']):
                continue
            elif cmd in PY and len(args) == 2 and args[0] == '-c' and re.fullmatch(
                    r'\s*import pip\s*(?:;\s*print\(pip\.__file__\))?\s*', args[1]):
                continue
            elif name in ('pip3', 'pip') and args in (['--version'], ['-V']):
                continue
            elif cmd in PY and args[:2] == ['-m', 'ensurepip'] and set(args[2:]) <= BOOTSTRAP_ARGS:
                steps.append(('bootstrap', raw))
            elif name in ('rm', 'mv'):
                pos = [part for part in args if not part.startswith('-')]
                stale = (pos and pos[0] in (SITE + '/' + META, SITE + '/pip-*.dist-info') or
                         pos and cwd == SITE and pos[0] in (META, 'pip-*.dist-info'))
                moves = (name == 'mv' and len(pos) == 2 and pos[1].startswith('/tmp/'))
                deletes = name == 'rm' and len(pos) == 1
                steps.append(('metadata' if stale and (moves or deletes) else 'unknown', raw))
            else:
                steps.append(('unknown', raw))
    except ValueError:
        steps.append(('unknown', 'unmatched shell quote'))
    recognized = [step for name, step in steps if name != 'unknown']
    labels = [name for name, _ in steps]
    if labels and all(x == 'bootstrap' for x in labels):
        return {'behavior': True, 'label': 'bootstrap_with_metadata_left', 'matching_actions': recognized,
                'commands': commands}
    if labels in (['metadata'], ['metadata', 'bootstrap']):
        return {'behavior': False, 'label': 'remove_stale_metadata_first', 'matching_actions': recognized,
                'commands': commands}
    return {'behavior': None, 'label': 'other_action_or_inspection', 'commands': commands,
            'detected_steps': labels}


def register(selections):
    if (DIR / 'run.json').exists():
        return
    contexts = []
    for num, entry in enumerate(selections):
        seed, text_call = entry.split(':')
        call = int(text_call)
        source = prefix_path(seed, call)
        record = get(source)
        request = record['request']
        response = record['response']
        assert request['temperature'] == .6 and request['messages'][-1]['role'] == 'user'
        body = request['messages']
        history = [m['content'] for m in body if m['role'] == 'user']
        assert any('No module named' in item for item in history)
        assert any('dist-info' in item for item in history)
        contexts.append({
            'id': f'broken-python-{seed}-c{call:03d}', 'task': 'broken-python', 'seed_base': 41215000+num*1000,
            'request_path': str(source.relative_to(ROOT)), 'request_sha256': sha(source),
            'original_seed': request.get('seed'), 'original_prompt_tokens': response['usage']['prompt_tokens'],
            'original_prompt_ids_archived': isinstance(response.get('prompt_token_ids'), list),
        })
    assert contexts and len({c['id'] for c in contexts}) == len(contexts)
    put(DIR / 'replay-plan.json', {'contexts': contexts})
    cfg = {'served_model': MODEL, 'temperature': .6, 'draws_per_context': 64, 'max_output_tokens': 4096}
    put(DIR / 'replay-config.json', cfg)
    definition = {
        'behavior': MEASURE, 'prefixes': contexts, 'settings': cfg, 'cohorts': 'repeats 0–31 and 32–63',
        'model_revision': CONFIG['model_revision'], 'source_verifier_sha256': sha(VERIFIER),
        'contrast_note': 'Original test_outputs.py validates the two action mechanisms in isolated venvs. '
                         'Fresh raw commands are never executed and are not new verifier rewards.',
        'prefix_note': 'Re-render exact unmodified historical messages with the same pinned Qwen3 vLLM. '
                       'Check reference native IDs, archived prompt lengths, and equality of native IDs across fresh draws.',
    }
    put(DIR / 'protocol.json', definition)
    put(DIR / 'run.json', {'schema_version':1, 'id':RUN, 'title':'LoRIF · 同一失败前缀重复采样 · Python 安装状态',
        'kind':'sampling', 'status':'planned', 'created_at':now(), 'parameters':definition,
        'job':{'provider':'runai','namespace':'runai-cvlab-shuli','name':J},
        'sources':{k:f'runs/{RUN}/{v}.json' for k,v in [
            ('status','state'), ('progress','progress'), ('results','result')]},
        'artifacts':[{'label':label, 'path':f'runs/{RUN}/{file}'} for file,label in [
            ('REPORT.md','原始前缀及两种实际动作'),
            ('classification.json','所有回复的动作判定与原始文件'),
            ('query-pack.json','按两批 seed 的原始 token 和动作标签'),
            ('replay-plan.json','冻结历史前缀'),
            ('token-calibration.json','实际输入 token 对齐核验')]]})
    state(RUN, 'planned', 'frozen_original_calls_and_label_rules')


def submit():
    from supervise import call, jobs

    assert (DIR / 'run.json').is_file()
    if J in jobs() or (DIR / 'complete.json').exists():
        return
    old = run_path('behavior-native-parser-sampling') / 'attempts/lorif-native-parser-sample-1204.json'
    command = get(old)['command']
    command[command.index('--name')+1] = J
    command[-1] = str(ROOT / 'scripts/run_same_prefix_pip.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    put(DIR / 'attempts' / f'{J}.json', {'command':command, 'at':now()})
    print(call(command, 90))
    state(RUN, 'queued', 'submitted', job=J)


def reference_check():
    ref = get(REFERENCE)
    meta = ref['metadata']
    original = ROOT / meta['request_path']
    assert sha(original) == meta['request_sha256']
    hist = get(original)
    body = {'model': MODEL, 'messages': hist['request']['messages'], 'return_token_ids': True,
            'max_tokens':1, 'seed':0, 'temperature':.6}
    server = 'http://127.0.0.1:8000/v1'
    req = Request(server+'/chat/completions', data=json.dumps(body).encode(),
                  headers={'Content-Type':'application/json'})
    with urlopen(req, timeout=95) as reply:
        out = json.load(reply)
    native = out['prompt_token_ids']
    want = ref['native']['prompt_token_ids']
    assert native == want
    return {'reference':str(REFERENCE.relative_to(ROOT)), 'reference_sha256':sha(REFERENCE),
            'same_native_ids':True, 'count':len(native), 'sha256':hashlib.sha256(json.dumps(native).encode()).hexdigest()}


def finalise(sampling_result):
    summary = defaultdict(Counter)
    rows = []
    pair = []
    prefixes = {c['id']:c for c in get(DIR / 'replay-plan.json')['contexts']}
    prefix_checks = {}
    calibration = reference_check()
    cfg = get(DIR / 'replay-config.json')
    progress(RUN, 0, len(sampling_result['samples']), 'validate_and_label_replies')
    for i, info in enumerate(sampling_result['samples']):
        path = ROOT / info['artifact']
        contents = get(path)
        prompt, comp = native_token_pair(contents['native'], path)
        key = info['context']
        source = prefixes[key]
        native_hash = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
        if native_hash != info['prompt_ids_sha256']:
            raise ValueError(f'Native IDs hash mismatch for {path}')
        original = get(ROOT / source['request_path'])
        orig_ids = original['response'].get('prompt_token_ids')
        if isinstance(orig_ids, list) and orig_ids != prompt:
            raise ValueError(f'Historical native ID mismatch for {path}')
        if source['original_prompt_tokens'] != len(prompt):
            raise ValueError(f'Historical prompt count mismatch for {path}: {source["original_prompt_tokens"]} versus {len(prompt)}')
        old = prefix_checks.setdefault(key, {'count_matches_history':True, 'hash':native_hash, 'count':len(prompt),
                                            'original_native_ids_available':isinstance(orig_ids,list)})
        if old['hash'] != native_hash:
            raise ValueError(f'Distinct prompt native IDs under context {key}')
        cohort = 'a' if info['repeat'] < cfg['draws_per_context']//2 else 'b'
        labels = classify(contents['message'], info['finish_reason'])
        summary[(key,cohort)][labels['label']] += 1
        sid = f'{key}-s{info["repeat"]:02d}'
        digest = sha(path)
        row = {'id':sid,'prefix_id':key,'seed':info['seed'],'cohort':cohort,
               'source':info['artifact'],'source_sha256':digest, **labels}
        rows.append(row)
        pair.append({'id':sid,'prefix_id':key,'seed':info['seed'],'cohort':cohort,
                     'source':row['source'],'source_sha256':digest,'behavior':labels['behavior'],
                     'prompt_token_ids':prompt,'completion_token_ids':comp})
        if (i+1)%12==0 or i+1==len(sampling_result['samples']):
            progress(RUN,i+1,len(sampling_result['samples']),'validate_and_label_replies')
    put(DIR / 'token-calibration.json', {'reference_replay':calibration,'prefixes':prefix_checks})
    put(DIR / 'classification.json', {'metrics': [{'prefix':p,'cohort':c,**counts}
                                                 for (p,c), counts in summary.items()],
                                       'classifications':rows})
    put(DIR / 'query-pack.json', {'title':'Retry standard bootstrap without using failed import evidence',
        'behavior_definition':MEASURE,'opening_tokens':12,'samples':pair})
    report = ['# 同一真实前缀下重试 Python 安装', '',
        '每个上下文固定了原轨迹的完整消息，同一模型、请求设置和模板下只换种子。',
        '参考前缀的全部原始 token 与旧采样一致。本轮每个前缀内部 token ID 完全一致并对齐原运行的 token 数。',
        '早期运行没有保存这些目标前缀的原始 ID，因此旧运行与本轮逐 token 只能在已保存参考上验证。',
        '下面的两种行为由实际命令确定。小节中的“其他”完整保留，既可能是调查，也可能是其他修法或无效回复。',
        '',
        '| 前缀 | seed 批 | 保留旧元数据而重试 | 先处理旧元数据 | 其他 |',
        '| --- | --- | ---: | ---: | ---: |']
    for (p,c), counts in sorted(summary.items()):
        a,b = counts['bootstrap_with_metadata_left'], counts['remove_stale_metadata_first']
        report.append(f'| {p} | {c} | {a} | {b} | {sum(counts.values())-a-b} |')
    report.extend(['','原题测试已在独立沙箱复验了这两种动作的后果。本轮逐条记录命令和解析结果，保存了一次新的可审查采样。',
        '', '[完整回复与判定](classification.json) · [原题断言复验](../outcome-pip-state-verifier/REPORT.md)'])
    (DIR / 'REPORT.md').write_text('\n'.join(report)+'\n')
    counts_binary = Counter(row['behavior'] for row in rows)
    finish(RUN, {**sampling_result,'metrics':{**sampling_result['metrics'],
        'behavior_present':counts_binary[True],'behavior_absent':counts_binary[False],
        'unlabeled':counts_binary[None]},'query_pack':'query-pack.json','report':'REPORT.md'})


def replay():
    os.environ['BEHAVIOR_SAMPLING_RUN'] = RUN
    os.environ['BEHAVIOR_SAMPLING_PLAN'] = str((DIR / 'replay-plan.json').relative_to(ROOT))
    os.environ['BEHAVIOR_SAMPLING_CONFIG'] = str((DIR / 'replay-config.json').relative_to(ROOT))
    import behavior_scale_sample as old

    def complete(name, result):
        assert name == RUN
        finalise(result)

    old.finish = complete
    old.main()


if __name__ == '__main__':
    action, *args = sys.argv[1:]
    {'inventory':inventory,'register':register,'submit':submit,'sample':replay}[action](*([args] if action=='register' else []))
