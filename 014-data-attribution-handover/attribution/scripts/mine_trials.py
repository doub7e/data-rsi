"""Turn-level summary of evaluation trials (reads Harbor job trees; no execution).

    mine_trials.py <eval-run> [more runs...]  -> runs/<eval-run>/turns.jsonl, trials.jsonl
"""
import glob
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, run_path  # noqa: E402

ERR = re.compile(r'ERROR: ([^\n]{0,80})')


def split_reply(text):
    """Return (think_text, json_obj or None, raw_after) for a raw '<think>..</think>{json}' reply."""
    after = text.split('</think>')[-1]
    think = text[:len(text) - len(after)]
    s = after.strip()
    if s.startswith('```'):
        s = s.strip('`')
        s = s[s.find('{'):]
    obj = None
    try:
        obj = json.loads(s[s.find('{'):s.rfind('}') + 1])
    except Exception:
        pass
    return think, obj, after


def obs_text(step):
    o = step.get('observation')
    if not o:
        return ''
    if isinstance(o, dict):
        return '\n'.join(str(r.get('content', '')) for r in o.get('results', []))
    return str(o)


def mine(run):
    dest = run_path(run)
    trials, turns = [], []
    for res in sorted(glob.glob(str(dest / 'jobs/*/*/result.json'))):
        res = Path(res)
        raw = get(res)
        reward = ((raw.get('verifier_result') or {}).get('rewards') or {}).get('reward')
        exc = (raw.get('exception_info') or {}).get('exception_type')
        trajs = sorted(res.parent.glob('attempts/*/agent/trajectory*.json')) or sorted(res.parent.glob('agent/trajectory*.json'))
        tid = res.parent.parent.name
        n_parse = 0
        n_agent = 0
        for tf in trajs:
            t = get(tf)
            for s in t.get('steps', []):
                if s.get('source') != 'agent' or s.get('is_copied_context'):
                    continue
                msg = s.get('message') or ''
                think, obj, after = split_reply(msg)
                ob = obs_text(s)
                perr = 'parsing errors' in ob[:300]
                m = ERR.search(ob[:400])
                cmds = [c.get('keystrokes', '') for c in (obj or {}).get('commands', []) if isinstance(c, dict)] if obj else []
                turns.append({'trial': tid, 'task': raw.get('task_name'), 'step': s.get('step_id'), 'k': n_agent,
                              'reward': reward, 'parse_error': perr, 'error': m.group(1) if m else None,
                              'task_complete': (obj or {}).get('task_complete'), 'n_cmds': len(cmds),
                              'cmds': cmds, 'think_chars': len(think), 'reply_chars': len(msg),
                              'obs_tail': ob[-600:], 'traj_file': str(tf.relative_to(ROOT))})
                n_parse += perr
                n_agent += 1
        trials.append({'trial': tid, 'task': raw.get('task_name'), 'reward': reward, 'exception': exc,
                       'n_turns': n_agent, 'n_parse_errors': n_parse, 'dir': str(res.parent.relative_to(ROOT))})
    with open(dest / 'turns.jsonl', 'w') as f:
        for t in turns:
            f.write(json.dumps(t) + '\n')
    with open(dest / 'trials.jsonl', 'w') as f:
        for t in trials:
            f.write(json.dumps(t) + '\n')
    n = len(trials)
    scored = [t['reward'] or 0 for t in trials]
    print(run, 'trials', n, 'mean', round(sum(scored) / max(n, 1), 4), 'turns', len(turns),
          'parse_err_rate', round(sum(t['parse_error'] for t in turns) / max(len(turns), 1), 4))
    return trials, turns


if __name__ == '__main__':
    for r in sys.argv[1:]:
        mine(r)
