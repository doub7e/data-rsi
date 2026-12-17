"""Replay each invalid-escape minimal pair through the pinned Terminus-2 JSON parser on the text the harness saw.

    escape_harness_check.py   -> runs/escape-attr/harness-check.json

Harness-visible text: the served message content of the model call (chatml: the whole reply including the reasoning;
qwen3parser: the content after the reasoning parser).  pos = that text; neg = the same text with every invalid
escape inside its action JSON strings (scripts/escape_pack.py::escapes from the action's first '{') written with a
doubled backslash.  Parser: runs/behavior-scale-brace-screen/pinned_parser.py (TerminusJSONPlainParser).
harness_pair = pos rejected with an 'Invalid \\escape' error and neg accepted (no error).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'runs/behavior-scale-brace-screen'))
from common import ROOT, now, put, run_path, sha  # noqa: E402
from escape_pack import body_offset, escapes  # noqa: E402
from pinned_parser import TerminusJSONPlainParser  # noqa: E402


def main():
    parser = TerminusJSONPlainParser()
    pairs = json.load(open(run_path('escape-attr') / 'pairs.json'))
    out = []
    for p in pairs:
        call = json.load(open(ROOT / p['call']))
        assert sha(ROOT / p['call']) == p['call_sha256']
        content = call['response']['choices'][0]['message']['content'] or ''
        start = body_offset(content)
        bad = escapes(content, start)[0] if start >= 0 else []
        neg = content
        for b in sorted(bad, reverse=True):
            neg = neg[:b] + '\\' + neg[b:]
        rp, rn = parser.parse_response(content), parser.parse_response(neg)
        out.append({'harness': p['harness'], 'group': p['group'], 'sites_in_visible_text': len(bad),
                    'sites_in_tokens': p['sites'], 'pos_error': rp.error, 'neg_error': rn.error,
                    'harness_pair': bool(rp.error and 'Invalid \\escape' in rp.error and not rn.error and bad)})
    n = sum(x['harness_pair'] for x in out)
    res = {'at': now(), 'definition': __doc__, 'pairs': len(out), 'harness_pairs': n,
           'harness_trials': len({(x['harness'], x['group'].rsplit('-call-', 1)[0]) for x in out if x['harness_pair']}),
           'json_neg_parses_but_not_harness_pair': [x['group'] + '@' + x['harness'] for x, p in zip(out, pairs)
                                                     if p['neg_parses'] and not x['harness_pair']],
           'records': out}
    put(run_path('escape-attr') / 'harness-check.json', res)
    print(json.dumps({k: v for k, v in res.items() if k not in ('records', 'definition')}, indent=1))
    for x in out:
        if not x['harness_pair']:
            print(x['harness'], x['group'], x['sites_in_visible_text'], x['sites_in_tokens'], (x['pos_error'] or '')[:80], '|', (x['neg_error'] or '')[:80])


if __name__ == '__main__':
    main()
