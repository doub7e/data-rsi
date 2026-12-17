"""Replay fidelity of runs/keyturn-bon*: did the live sandbox reproduce the recorded prompts before the key turn?

Prompts are compared raw and after normalising the sandbox hostname (root@ota-native-<hex>-0-0) and trailing
whitespace; any remaining difference is printed (first differing line).  Writes runs/<run>/replay-check.json.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, put, run_path  # noqa: E402

HOST = re.compile(r'ota-native-[0-9a-f]+-0-0')


def norm(s):
    s = HOST.sub('HOST', s or '')
    return '\n'.join(l.rstrip() for l in s.rstrip().split('\n'))


def main(rid):
    rows = []
    for idx in sorted(run_path(rid).glob('jobs/*/*/attempts/*/agent/replay-calls/index.jsonl')):
        item = idx.parts[-7] if False else idx.relative_to(run_path(rid) / 'jobs').parts[0]
        for line in idx.read_text().splitlines():
            r = json.loads(line)
            call = json.loads((idx.parent / f"call-{r['call_index']:05d}.json").read_text())
            a, b = norm(call['prompt']), norm(call['recorded_prompt'])
            diff = None
            if a != b:
                la, lb = a.split('\n'), b.split('\n')
                k = next((i for i in range(min(len(la), len(lb))) if la[i] != lb[i]), min(len(la), len(lb)))
                diff = {'line': k, 'live': la[k] if k < len(la) else '<end>', 'recorded': lb[k] if k < len(lb) else '<end>'}
            rows.append({'item': item, 'call': r['call_index'], 'raw_match': r['prompt_matches_recorded'],
                         'norm_match': a == b, 'diff': diff})
    put(run_path(rid) / 'replay-check.json', {'rows': rows, 'calls': len(rows),
                                             'raw_match': sum(r['raw_match'] for r in rows),
                                             'norm_match': sum(r['norm_match'] for r in rows)})
    for r in rows:
        if not r['norm_match']:
            print(r['item'], r['call'], json.dumps(r['diff'])[:400])
    print('calls', len(rows), 'raw_match', sum(r['raw_match'] for r in rows), 'norm_match', sum(r['norm_match'] for r in rows))


if __name__ == '__main__':
    main(sys.argv[1])
