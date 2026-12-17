"""Readable dump of one evaluation trial (agent turns with analysis/plan/commands and observation excerpts).

    show_trial.py <trial-dir> [--full] [--obs N]
"""
import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mine_trials import obs_text, split_reply  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trial')
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--obs', type=int, default=700)
    a = ap.parse_args()
    d = Path(a.trial)
    res = json.load(open(d / 'result.json'))
    print('TASK', res.get('task_name'), 'reward', ((res.get('verifier_result') or {}).get('rewards') or {}).get('reward'),
          'exception', (res.get('exception_info') or {}).get('exception_type'))
    for tf in sorted(glob.glob(str(d / 'attempts/*/agent/trajectory*.json'))):
        t = json.load(open(tf))
        for s in t['steps']:
            if s.get('source') == 'user' and s.get('step_id', 0) <= 1:
                print('USER', (s.get('message') or '')[:3000 if a.full else 1500])
            if s.get('source') != 'agent' or s.get('is_copied_context'):
                continue
            th, obj, after = split_reply(s.get('message') or '')
            print(f"\n### step {s['step_id']}  think_chars={len(th)}")
            if obj is None:
                print('UNPARSED:', after[:800])
            else:
                print('A:', (obj.get('analysis') or '')[:None if a.full else 600])
                print('P:', (obj.get('plan') or '')[:None if a.full else 600])
                for c in obj.get('commands') or []:
                    if isinstance(c, dict):
                        k = c.get('keystrokes', '')
                        print('  $', (k if a.full else k[:400]).rstrip(), f"  [dur={c.get('duration')}]")
                if obj.get('task_complete'):
                    print('  TASK_COMPLETE')
            ob = obs_text(s)
            if len(ob) > a.obs:
                ob = ob[:a.obs // 2] + '\n...\n' + ob[-a.obs // 2:]
            print('OBS:', ob)
    vr = d / 'attempts'
    for f in sorted(glob.glob(str(vr / '*/verifier/*'))):
        if f.endswith(('.txt', '.log', '.json')):
            txt = open(f, errors='replace').read()
            print('\nVERIFIER', f.split('/')[-1], txt[-2500:])


if __name__ == '__main__':
    main()
