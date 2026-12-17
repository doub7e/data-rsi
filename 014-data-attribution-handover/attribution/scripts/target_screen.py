"""Second target screen after the invalid-escape line: which eval behaviors carry the performance loss?

    target_screen.py   -> runs/target-screen/summary.json

Data: runs/eval-coldstart-{chatml,qwen3parser} (70 tasks x 4 repeats per harness; final attempt of each trial):
result.json, per-trial trial.log (harness messages), turns.jsonl (parsed commands per step), episode response.txt.
Outcome per trial: timeout (AgentTimeoutError), solved (reward >= 1), fail (other).
1. Harness events per trial by outcome: token-cap hits ('Output length exceeded'), context unwinding, parser warnings
   and errors; share of failed trials with >= 1 cap hit.
2. Within task (task x harness pairs with both solved and failed non-timeout trials): per-trial command-category rates
   per turn, reasoning chars, commands per turn, parse errors; mean solved - failed and the number of tasks each way.
3. Consecutive identical non-empty command lists (parsed steps) by outcome.
4. Commands that can stall the terminal (input prompts, REPLs, foreground servers): counts, trials, reward.
5. Reasoning length of saved replies by outcome (capped generations are not saved as response.txt).
"""
import collections
import glob
import json
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, now, put, run_path  # noqa: E402

H = ('chatml', 'qwen3parser')
EVENTS = {'cap_hit': 'Output length exceeded', 'context_unwind': 'Context capacity exceeded', 'newline_warn': 'should end with newline',
          'extra_after_json': 'Extra text detected after JSON', 'invalid_json': 'No valid JSON|Invalid JSON|Expecting'}
CATS = {'heredoc_write': r"<<\s*'?\"?EOF|cat\s*>", 'sed_i': r'\bsed\s+-i', 'py_c': r'python3?\s+-c', 'run_py': r'^\s*python3?\s+\S+\.py',
        'tests': r'pytest|unittest|npm test|make test|cargo test|go test', 'background': r'&\s*\n?$', 'sleep': r'\bsleep\b',
        'pip': r'\bpip3?\s+install', 'apt': r'apt(-get)?\s+install', 'cat_read': r'^\s*(cat|head|tail)\s+[^>|<]*$',
        'ls_find': r'^\s*(ls|find|tree)\b', 'grep': r'\bgrep\b', 'curl': r'\b(curl|wget)\b', 'rm': r'\brm\s+-'}
STALL = {'apt_no_y': r'apt(-get)?\s+install(?!.*\s-y)(?!.*--yes)', 'pip_uninstall_no_y': r'pip3?\s+uninstall(?!.*\s-y)',
         'git_commit_no_m': r'git\s+commit(?!.*\s-m)', 'bare_repl': r'^\s*(python3?|node|irb|psql|mysql)\s*\n?$',
         'read_input': r'^\s*read\b', 'ssh_or_passwd': r'^\s*(ssh|passwd|su)\b', 'tail_f_or_watch': r'tail\s+-f|watch\s',
         'server_foreground': r'(flask run|uvicorn|http\.server|npm start|node\s+\S+\.js|python3?\s+\S*server\S*\.py)(?!.*&)'}


def outcome(t):
    return 'timeout' if t['exception'] == 'AgentTimeoutError' else ('solved' if (t['reward'] or 0) >= 1 else 'fail')


def main():
    out = {'at': now(), 'definition': __doc__, 'events': {}, 'within_task': {}, 'repeats': {}, 'stall': {}, 'saved_reasoning': {}}
    trial_feats = {}
    for h in H:
        res = json.load(open(run_path(f'eval-coldstart-{h}') / 'result.json'))['trials']
        byid = {t['id']: t for t in res}
        ev = collections.defaultdict(lambda: collections.defaultdict(list))
        think = collections.defaultdict(list)
        for t in res:
            att = t['attempts'][-1]['attempt'] if t.get('attempts') else 0
            d = ROOT / t['trial_dir'] / 'attempts' / f'{att:03d}'
            log = (d / 'trial.log').read_text(errors='replace') if (d / 'trial.log').exists() else None
            if log is not None:
                for k, p in EVENTS.items():
                    ev[outcome(t)][k].append(len(re.findall(p, log)))
            for p in glob.glob(str(d / 'agent' / 'episode-*' / 'response.txt')):
                s = open(p, errors='replace').read()
                a, b = s.find('<think>'), s.rfind('</think>')
                if a >= 0 and b > a:
                    think[outcome(t)].append(b - a - 7)
        out['events'][h] = {o: {'trials': len(v['cap_hit']), **{k: {'mean': st.mean(x), 'trials_with': sum(y > 0 for y in x)} for k, x in v.items()}}
                            for o, v in ev.items()}
        failed = [o for o in ('fail', 'timeout')]
        out['events'][h]['failed_trials_with_cap_hit'] = sum(ev[o]['cap_hit'][i] > 0 for o in failed for i in range(len(ev[o]['cap_hit'])))
        out['events'][h]['failed_trials'] = sum(len(ev[o]['cap_hit']) for o in failed)
        out['saved_reasoning'][h] = {o: {'replies': len(v), 'median_chars': st.median(v), 'p90_chars': sorted(v)[int(.9 * len(v))]} for o, v in think.items()}
        steps = collections.defaultdict(list)
        for line in open(run_path(f'eval-coldstart-{h}') / 'turns.jsonl'):
            r = json.loads(line)
            steps[r['trial']].append(r)
        rep = collections.defaultdict(list)
        stall = collections.defaultdict(lambda: [0, set()])
        for tid, rs in steps.items():
            rs.sort(key=lambda r: r['step'])
            t = byid[tid]
            n = k = 0
            for a, b in zip(rs, rs[1:]):
                if b['cmds'] and not a['parse_error'] and not b['parse_error'] and b['step'] != a['step']:
                    n += 1
                    k += b['cmds'] == a['cmds']
            rep[outcome(t)].append((k, n))
            cmds = [c for r in rs for c in (r['cmds'] or []) if isinstance(c, str)]
            for name, p in STALL.items():
                m = sum(bool(re.search(p, c, re.M)) for c in cmds)
                if m:
                    stall[name][0] += m
                    stall[name][1].add(tid)
            if outcome(t) != 'timeout':
                nt = max(len(rs), 1)
                f = {c: sum(bool(re.search(p, x, re.M)) for x in cmds) / nt for c, p in CATS.items()}
                f.update(turns=len(rs), think_chars=st.mean([r['think_chars'] or 0 for r in rs]) if rs else 0,
                         cmds_per_turn=st.mean([r['n_cmds'] or 0 for r in rs]) if rs else 0, parse_err=sum(r['parse_error'] for r in rs) / nt)
                trial_feats[(h, tid)] = (t['task'], outcome(t) == 'solved', f)
        out['repeats'][h] = {o: {'trials': len(v), 'trials_with_repeat': sum(k > 0 for k, n in v),
                                 'mean_repeat_share': st.mean([k / n for k, n in v if n])} for o, v in rep.items()}
        out['stall'][h] = {name: {'commands': c, 'trials': len(ts), 'tasks': len({byid[x]['task'] for x in ts}),
                                  'mean_reward': st.mean([byid[x]['reward'] or 0 for x in ts]),
                                  'timeouts': sum(byid[x]['exception'] == 'AgentTimeoutError' for x in ts)} for name, (c, ts) in stall.items()}
    by_task = collections.defaultdict(lambda: ([], []))
    for (h, tid), (task, ok, f) in trial_feats.items():
        by_task[(h, task)][0 if ok else 1].append(f)
    mixed = [v for v in by_task.values() if v[0] and v[1]]
    out['within_task']['pairs'] = len(mixed)
    for k in next(iter(trial_feats.values()))[2]:
        d = [st.mean(x[k] for x in s) - st.mean(x[k] for x in fl) for s, fl in mixed]
        out['within_task'][k] = {'mean_solved_minus_failed': st.mean(d), 'tasks_solved_higher': sum(x > 0 for x in d),
                                 'tasks_failed_higher': sum(x < 0 for x in d)}
    d = run_path('target-screen')
    d.mkdir(exist_ok=True)
    put(d / 'summary.json', out)
    for h in H:
        e = out['events'][h]
        print(h, 'failed trials with cap hit', e['failed_trials_with_cap_hit'], '/', e['failed_trials'],
              {o: e[o]['cap_hit']['trials_with'] for o in ('solved', 'fail', 'timeout') if o in e})
    print(json.dumps(out['within_task'])[:1500])


if __name__ == '__main__':
    main()
