"""Decision points for a new target behaviour: the same kind of observation, two possible next actions.

    behavior_decisions.py   (CPU job) -> runs/behavior-decisions/{summary.json, eval-points.jsonl, train-points.jsonl}

A decision point is an assistant turn whose preceding observation matches a trigger.  Eval: episode i's prompt.txt
(the harness message the model answered) and response.txt (runs/eval-coldstart-{chatml,qwen3parser}, final attempt of
each trial); the next observation is episode i+1's prompt.txt.  Training: user message -> next assistant message ->
next user message in the 9,437 published SFT trajectories (the assistant message is the supervised target).

Triggers and branches:
  missing_module    observation has "No module named"; branch install = the action runs pip/pip3/python -m pip/
                    conda/uv/apt-get install, else other
  command_missing   observation has ": command not found"; branch install = apt/apt-get/pip/conda install, else other
  confirm_complete  observation has "Are you sure you want to mark the task as complete"; branch confirm =
                    task_complete true in the reply, else continue
  parse_error       observation has "Previous response had parsing errors"; error type from its ERROR line;
                    branch repeat = the next observation again reports parsing errors, recover = it does not
                    (end = no next observation)
Per trigger: eval points, trials, tasks, branch counts, tasks/trials where both branches occur, and outcome by the
branch taken at the first point of each trial; training points, rows and branch counts.  The training rows whose
supervised target itself drew a parsing error are listed by error type (error_targets).
"""
import collections
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from behavior_mine import parse_action  # noqa: E402
from common import ROOT, now, put, run_path  # noqa: E402
from loop_sft import rows_table  # noqa: E402

OUT = 'behavior-decisions'
HARNESSES = ['chatml', 'qwen3parser']
PARSE = 'Previous response had parsing errors'
INSTALL_PY = re.compile(r'\b(pip3?|uv pip|conda|mamba)\s+install\b|python3?\s+-m\s+pip\s+install|apt(-get)?\s+install\b')
INSTALL_ANY = re.compile(r'\b(apt(-get)?|pip3?|conda|yum|apk|brew)\s+(install|add)\b|python3?\s+-m\s+pip\s+install')


def err_type(obs):
    m = re.search(r'^ERROR: ([^\n|]*)', obs, re.M)
    if not m:
        return 'unknown'
    e = m.group(1)
    for k, pat in [('invalid_escape', r'Invalid \\escape'), ('no_json', r'No valid JSON'), ('missing_fields', r'Missing required'),
                   ('command_not_object', r'must be an object'), ('delimiter', r'Expecting .?,.? delimiter'),
                   ('property_name', r'Expecting property name'), ('control_char', r'control character'),
                   ('extra_data', r'Extra data'), ('unterminated', r'Unterminated')]:
        if re.search(pat, e):
            return k
    return 'other:' + re.sub(r'\d+', 'N', e)[:60]


def classify(obs, reply, next_obs):
    """[(trigger, branch, detail)] for one assistant turn."""
    cmds, done, ok = parse_action(reply)
    ks = '\n'.join(c[0] for c in cmds)
    out = []
    if 'No module named' in obs:
        mods = sorted(set(re.findall(r"No module named '?([\w.]+)", obs)))[:4]
        out.append(('missing_module', 'install' if INSTALL_PY.search(ks) else 'other', ','.join(mods)))
    if ': command not found' in obs:
        tools = sorted(set(re.findall(r'(?:^|\s)([\w.+-]+): command not found', obs)))[:4]
        out.append(('command_missing', 'install' if INSTALL_ANY.search(ks) else 'other', ','.join(tools)))
    if 'Are you sure you want to mark the task as complete' in obs:
        out.append(('confirm_complete', 'confirm' if done is True else 'continue', ''))
    if obs.startswith(PARSE) or f'\n{PARSE}' in obs:
        br = 'end' if next_obs is None else ('repeat' if PARSE in next_obs else 'recover')
        out.append(('parse_error', br, err_type(obs)))
    return out


def eval_points():
    pts = []
    for h in HARNESSES:
        res = json.load(open(run_path(f'eval-coldstart-{h}') / 'result.json'))
        for t in res['trials']:
            att = t['attempts'][-1]['attempt'] if t.get('attempts') else 0
            d = ROOT / t['trial_dir'] / 'attempts' / f'{att:03d}' / 'agent'
            eps = sorted((int(p.rsplit('-', 1)[1]) for p in glob.glob(str(d / 'episode-*'))))
            txt = {}
            for i in eps:
                pp, rp = d / f'episode-{i}' / 'prompt.txt', d / f'episode-{i}' / 'response.txt'
                txt[i] = (pp.read_text(errors='replace') if pp.exists() else None,
                          rp.read_text(errors='replace') if rp.exists() else None)
            for i in eps:
                obs, reply = txt[i]
                if obs is None or reply is None:
                    continue
                nxt = txt.get(i + 1, (None, None))[0]
                for trig, br, det in classify(obs, reply, nxt):
                    pts.append({'harness': h, 'trial': t['id'], 'task': t['task'], 'repeat': t['repeat'], 'episode': i,
                                'trigger': trig, 'branch': br, 'detail': det, 'reward': float(t['reward'] or 0.0),
                                'exception': t['exception'], 'n_episodes': len(eps)})
    return pts


def train_points(rows):
    pts, err_targets = [], collections.defaultdict(list)
    for r_i, r in enumerate(rows):
        conv = r['conversations']
        k = -1
        for j, m in enumerate(conv):
            if m['role'] != 'assistant':
                continue
            k += 1
            obs = conv[j - 1]['content'] if j > 0 and conv[j - 1]['role'] == 'user' else ''
            nxt = conv[j + 1]['content'] if j + 1 < len(conv) and conv[j + 1]['role'] == 'user' else None
            if nxt is not None and PARSE in nxt:
                err_targets[err_type(nxt)].append([r_i, k])
            for trig, br, det in classify(obs, m['content'], nxt):
                pts.append({'row': r_i, 'turn': k, 'trigger': trig, 'branch': br, 'detail': det, 'result': r['result']})
    return pts, err_targets


def summarise(ev, tr):
    out = {}
    for trig in ['missing_module', 'command_missing', 'confirm_complete', 'parse_error']:
        e = [p for p in ev if p['trigger'] == trig]
        t = [p for p in tr if p['trigger'] == trig]
        s = {'eval_points': len(e), 'eval_trials': len({(p['harness'], p['trial']) for p in e}),
             'eval_tasks': len({p['task'] for p in e}), 'eval_branches': dict(collections.Counter(p['branch'] for p in e)),
             'train_points': len(t), 'train_rows': len({p['row'] for p in t}),
             'train_branches': dict(collections.Counter(p['branch'] for p in t))}
        if trig == 'parse_error':
            s['eval_by_type'] = {k: dict(collections.Counter(p['branch'] for p in e if p['detail'] == k))
                                 for k in sorted({p['detail'] for p in e})}
            s['train_by_type'] = {k: dict(collections.Counter(p['branch'] for p in t if p['detail'] == k))
                                  for k in sorted({p['detail'] for p in t})}
        # first point per trial: branch vs outcome, and mixing within task
        first = {}
        for p in e:
            key = (p['harness'], p['trial'])
            if key not in first or p['episode'] < first[key]['episode']:
                first[key] = p
        by_task = collections.defaultdict(list)
        for p in first.values():
            by_task[(p['harness'], p['task'])].append(p)
        brs = sorted({p['branch'] for p in first.values()})
        s['first_point_outcome'] = {b: {'trials': sum(p['branch'] == b for p in first.values()),
                                        'mean_reward': float(np.mean([p['reward'] for p in first.values() if p['branch'] == b] or [np.nan])),
                                        'timeout_rate': float(np.mean([p['exception'] == 'AgentTimeoutError' for p in first.values() if p['branch'] == b] or [np.nan]))}
                                    for b in brs}
        mixed = [k for k, v in by_task.items() if len({p['branch'] for p in v}) > 1]
        s['task_harness_pairs_with_both_branches'] = len(mixed)
        s['trials_with_both_branches'] = sum(len({p['branch'] for p in e if (p['harness'], p['trial']) == k}) > 1 for k in first)
        s['eval_by_task'] = {f'{h}:{task}': dict(collections.Counter(p['branch'] for p in e if p['harness'] == h and p['task'] == task))
                             for h, task in sorted({(p['harness'], p['task']) for p in e})}
        out[trig] = s
    return out


def main():
    ev = eval_points()
    rows = rows_table()
    tr, err_targets = train_points(rows)
    d = run_path(OUT)
    d.mkdir(exist_ok=True)
    for name, pts in [('eval-points.jsonl', ev), ('train-points.jsonl', tr)]:
        with open(d / name, 'w') as f:
            for p in pts:
                f.write(json.dumps(p) + '\n')
    summ = {'at': now(), 'definition': __doc__, 'triggers': summarise(ev, tr),
            'train_error_targets': {k: {'turns': len(v), 'rows': len({r for r, _ in v}), 'examples': v[:20]}
                                    for k, v in sorted(err_targets.items(), key=lambda x: -len(x[1]))},
            'train_rows': len(rows), 'eval_points': len(ev), 'train_points': len(tr)}
    put(d / 'summary.json', summ)
    print(json.dumps({k: v for k, v in summ.items() if k != 'definition'}, indent=1)[:12000])


if __name__ == '__main__':
    main()
