"""Mine candidate target behaviours: command habits the model shows on TB-dev that only a few training rows support.

    behavior_mine.py   (CPU job) -> runs/behavior-mine/{eval-episodes.jsonl, signatures.json, candidates.json, summary.json}

Eval side: runs/eval-coldstart-{chatml,qwen3parser} (70 tasks x 4 repeats each; final attempt of every trial).
Per episode: the JSON action after the reasoning (json raw_decode from the first '{' after the last '</think>';
fallback: regex over "keystrokes" strings), its commands, durations, task_complete.
Training side: the 9,437 published SFT trajectories, every assistant message, same extraction.

Command signatures (per shell segment split on newlines, '&&', '||', ';', '|'):
  head      first word after env assignments / sudo / timeout N (+ sub-command for pip, python -m, apt, git, npm, ...)
  head+flags head plus its sorted option tokens (<= 5)
  line      the segment with digits -> 0, quoted strings -> S, whitespace collapsed, first 80 chars
  key:*     special keystrokes (C-c, C-d, C-z, bare q / :q / :wq), long waits (duration >= 30 s), heredocs, sleep N
Per signature: eval trials and tasks containing it, training rows containing it, and the within-task association with
reward and AgentTimeoutError (tasks where some repeats show it and some do not; mean over tasks of
[mean outcome with - mean outcome without]).
"""
import collections
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path  # noqa: E402
from loop_sft import rows_table  # noqa: E402

OUT = 'behavior-mine'
HARNESSES = ['chatml', 'qwen3parser']
SUB = {'pip', 'pip3', 'apt', 'apt-get', 'git', 'npm', 'yarn', 'cargo', 'go', 'docker', 'systemctl', 'service',
       'conda', 'uv', 'poetry', 'make', 'kubectl', 'redis-cli', 'psql', 'mysql', 'sqlite3', 'node', 'gcc'}
KEY_RE = re.compile(r'"keystrokes"\s*:\s*"((?:[^"\\]|\\.)*)"')
DUR_RE = re.compile(r'"duration"\s*:\s*([0-9.]+)')
SPLIT = re.compile(r'\n|&&|\|\||;|\|')
DEC = json.JSONDecoder()


def parse_action(text):
    """(commands [(keystrokes, duration)], task_complete or None, parsed_ok)."""
    j = text.rfind('</think>')
    body = text[j + len('</think>'):] if j >= 0 else text
    k = body.find('{')
    if k >= 0:
        try:
            obj, _ = DEC.raw_decode(body[k:])
            cmds = [(c.get('keystrokes', ''), float(c.get('duration', 1.0) or 1.0)) for c in obj.get('commands', [])
                    if isinstance(c, dict) and isinstance(c.get('keystrokes', ''), str)]
            return cmds, obj.get('task_complete'), True
        except (ValueError, AttributeError, TypeError):
            pass
    ks = []
    for m in KEY_RE.finditer(body):
        try:
            ks.append(json.loads('"' + m.group(1) + '"'))
        except ValueError:
            ks.append(m.group(1))
    durs = [float(x) for x in DUR_RE.findall(body)]
    return [(k_, durs[i] if i < len(durs) else 1.0) for i, k_ in enumerate(ks)], None, False


def head_of(seg):
    toks = seg.strip().split()
    while toks and (re.match(r'^[A-Za-z_][A-Za-z0-9_]*=', toks[0]) or toks[0] in ('sudo', 'nohup', 'time', 'exec')):
        toks = toks[1:]
    if toks and toks[0] == 'timeout':
        toks = toks[2:] if len(toks) > 2 else []
    if not toks:
        return None, []
    h = toks[0].split('/')[-1]
    if not re.match(r'^[A-Za-z0-9_.+-]+$', h) or len(h) > 30:
        return None, []
    if h in ('python', 'python3') and len(toks) > 2 and toks[1] == '-m':
        h = f'{h} -m {toks[2]}'
    elif h in SUB and len(toks) > 1 and not toks[1].startswith('-'):
        h = f'{h} {toks[1]}'
    flags = sorted({t.split('=')[0] for t in toks[1:] if t.startswith('-') and len(t) < 25})[:5]
    return h, flags


def norm_line(seg):
    s = re.sub(r"'[^']*'|\"[^\"]*\"", 'S', seg)
    s = re.sub(r'\d+', '0', s)
    return re.sub(r'\s+', ' ', s).strip()[:80]


def clean(ks):
    """Drop heredoc bodies, then replace quoted strings (which may span lines) by S."""
    out, lines, i = [], ks.split('\n'), 0
    while i < len(lines):
        out.append(lines[i])
        m = re.search(r"<<-?\s*['\"]?(\w+)['\"]?", lines[i])
        i += 1
        if m:
            while i < len(lines) and lines[i].strip() != m.group(1):
                i += 1
            i += 1
    return re.sub(r"'[^']*'|\"(?:[^\"\\\\]|\\\\.)*\"", 'S', '\n'.join(out))


def signatures(cmds):
    out = set()
    for ks, dur in cmds:
        if dur >= 30:
            out.add('key:duration>=30')
        stripped = ks.strip()
        if stripped in ('C-c', 'C-d', 'C-z', 'q', ':q', ':wq', ':q!'):
            out.add(f'key:{stripped}')
            continue
        if '\x03' in ks:
            out.add('key:ctrl-c-char')
        if '<<' in ks:
            out.add('key:heredoc')
        for seg in SPLIT.split(clean(ks)):
            if not seg.strip():
                continue
            m = re.match(r'\s*sleep\s+(\d+)', seg)
            if m:
                out.add('key:sleep>=10' if int(m.group(1)) >= 10 else 'key:sleep<10')
            h, flags = head_of(seg)
            if h:
                out.add(f'head:{h}')
                if flags:
                    out.add(f'flags:{h} ' + ' '.join(flags))
            ln = norm_line(seg)
            if len(ln) >= 8:
                out.add(f'line:{ln}')
    return out


def eval_trials():
    trials = []
    for h in HARNESSES:
        res = get(run_path(f'eval-coldstart-{h}') / 'result.json')
        for t in res['trials']:
            att = t['attempts'][-1]['attempt'] if t.get('attempts') else 0
            d = Path(run_path(f'eval-coldstart-{h}').parent.parent) / t['trial_dir'] / 'attempts' / f'{att:03d}' / 'agent'
            eps = sorted(glob.glob(str(d / 'episode-*')), key=lambda p: int(p.rsplit('-', 1)[1]))
            episodes = []
            for e in eps:
                rp = Path(e) / 'response.txt'
                if not rp.exists():
                    continue
                text = rp.read_text(errors='replace')
                cmds, done, ok = parse_action(text)
                episodes.append({'episode': int(e.rsplit('-', 1)[1]), 'chars': len(text), 'parsed': ok,
                                 'task_complete': done, 'commands': cmds})
            trials.append({'harness': h, 'id': t['id'], 'task': t['task'], 'repeat': t['repeat'],
                           'reward': float(t['reward'] or 0.0), 'reward_raw': t['reward'], 'exception': t['exception'],
                           'episodes': episodes})
    return trials


def main():
    trials = eval_trials()
    with open(run_path(OUT) / 'eval-episodes.jsonl', 'w') as f:
        for t in trials:
            f.write(json.dumps(t) + '\n')
    ev_sig = [set().union(*[signatures(e['commands']) for e in t['episodes']]) if t['episodes'] else set() for t in trials]
    rows = rows_table()
    tr_count = collections.Counter()
    tr_turns = collections.Counter()
    for r in rows:
        row_sig = set()
        for m in r['conversations']:
            if m['role'] != 'assistant':
                continue
            cmds, _, _ = parse_action(m['content'])
            s = signatures(cmds)
            tr_turns.update(s)
            row_sig |= s
        tr_count.update(row_sig)
    reward = np.array([t['reward'] for t in trials])
    timeout = np.array([t['exception'] == 'AgentTimeoutError' for t in trials], float)
    by_task = collections.defaultdict(list)
    for i, t in enumerate(trials):
        by_task[(t['harness'], t['task'])].append(i)
    ev_count = collections.Counter()
    for s in ev_sig:
        ev_count.update(s)
    sigs = []
    for s, n in ev_count.items():
        if n < 4:
            continue
        idx = [i for i, x in enumerate(ev_sig) if s in x]
        tasks = {(trials[i]['harness'], trials[i]['task']) for i in idx}
        dr, dt, mixed = [], [], 0
        for k in tasks:
            w = [i for i in by_task[k] if s in ev_sig[i]]
            wo = [i for i in by_task[k] if s not in ev_sig[i]]
            if w and wo:
                mixed += 1
                dr.append(reward[w].mean() - reward[wo].mean())
                dt.append(timeout[w].mean() - timeout[wo].mean())
        sigs.append({'sig': s, 'eval_trials': n, 'eval_tasks': len({k[1] for k in tasks}),
                     'eval_trials_by_harness': dict(collections.Counter(trials[i]['harness'] for i in idx)),
                     'train_rows': tr_count[s], 'train_turns': tr_turns[s],
                     'reward_with': float(reward[idx].mean()), 'timeout_with': float(timeout[idx].mean()),
                     'mixed_tasks': mixed, 'within_task_reward_diff': float(np.mean(dr)) if dr else None,
                     'within_task_timeout_diff': float(np.mean(dt)) if dt else None})
    sigs.sort(key=lambda x: -x['eval_trials'])
    put(run_path(OUT) / 'signatures.json', sigs)
    narrow = [x for x in sigs if x['train_rows'] <= 30 and x['eval_trials'] >= 6 and x['eval_tasks'] >= 3]
    narrow.sort(key=lambda x: -(x['eval_trials'] / (x['train_rows'] + 1)))
    assoc = [x for x in sigs if x['mixed_tasks'] >= 4 and x['train_rows'] <= 200]
    assoc.sort(key=lambda x: (x['within_task_reward_diff'] or 0))
    put(run_path(OUT) / 'candidates.json', {'narrow_support': narrow[:150], 'reward_associated_low_support': assoc[:80]})
    exc = collections.Counter((t['harness'], t['exception']) for t in trials)
    summ = {'at': now(), 'definition': __doc__, 'trials': len(trials),
            'episodes': sum(len(t['episodes']) for t in trials),
            'unparsed_episodes': sum(not e['parsed'] for t in trials for e in t['episodes']),
            'exceptions': {f'{h}:{e}': n for (h, e), n in exc.items()},
            'mean_reward': {h: float(np.mean([t['reward'] for t in trials if t['harness'] == h])) for h in HARNESSES},
            'signatures_eval_ge4': len(sigs), 'narrow_support_candidates': len(narrow),
            'training_rows': len(rows)}
    put(run_path(OUT) / 'summary.json', summ)
    print(json.dumps({k: v for k, v in summ.items() if k != 'definition'}, indent=1))
    for x in narrow[:40]:
        print('NARROW', x['eval_trials'], x['eval_tasks'], x['train_rows'], x['within_task_reward_diff'], x['sig'][:100])


if __name__ == '__main__':
    main()
