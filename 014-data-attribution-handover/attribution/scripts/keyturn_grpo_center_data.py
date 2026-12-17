"""keyturn-grpo-b-center data: the rows of keyturn-grpo-b (same ids, order, tokens, rewards) with one change, the
advantage. B: (r - mean_g) / (pstdev_g + 1e-4) within each context group. B-center: (r - mean_g) / s, where s is one
pooled within-group standard deviation over all rows, sqrt(sum_g sum_j (r_j - mean_g)^2 / N). The overall RMS of the
advantages is then 1, as in B, so the step size is comparable; only the relative weight of the groups changes (a group
whose scores barely differ no longer gets full-scale advantages).

    keyturn_grpo_center_data.py      writes runs/keyturn-grpo-b-center/data/{train,train.view}.jsonl + summary.json
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import now, put, run_path, sha  # noqa: E402

SRC = run_path('keyturn-grpo-b')
DST = run_path('keyturn-grpo-b-center')


def main():
    rows = [json.loads(l) for l in open(SRC / 'data' / 'train.jsonl')]
    view = [json.loads(l) for l in open(SRC / 'data' / 'train.view.jsonl')]
    assert [r['id'] for r in rows] == [v['id'] for v in view]
    by = defaultdict(list)
    for r in rows:
        by[r['context']].append(r['reward'])
    mean = {c: sum(xs) / len(xs) for c, xs in by.items()}
    for r in rows:                                    # B's stored advantage is the within-group std normalization
        xs = by[r['context']]
        sd = math.sqrt(sum((x - mean[r['context']]) ** 2 for x in xs) / len(xs))
        assert abs(r['advantage'] - (r['reward'] - mean[r['context']]) / (sd + 1e-4)) < 1e-9, r['id']
    pooled = math.sqrt(sum((r['reward'] - mean[r['context']]) ** 2 for r in rows) / len(rows))
    out = []
    for r, v in zip(rows, view):
        a = (r['reward'] - mean[r['context']]) / pooled
        out.append({**r, 'advantage': a, 'advantage_b': r['advantage']})
        v['advantage'] = a
        last = v['messages'][-1]                      # header line of the viewer: '[GRPO 候选 <id>] ... advantage=<.3f> ...'
        old = f"advantage={r['advantage']:.3f}"
        assert last['role'] == 'assistant' and last['content'].count(old) == 1, r['id']
        last['content'] = last['content'].replace(old, f'advantage={a:.3f}')
    rms = math.sqrt(sum(r['advantage'] ** 2 for r in out) / len(out))
    rms_b = math.sqrt(sum(r['advantage'] ** 2 for r in rows) / len(rows))
    assert abs(rms - 1) < 1e-9
    (DST / 'data').mkdir(parents=True, exist_ok=True)
    with open(DST / 'data' / 'train.jsonl', 'w') as f:
        for r in out:
            f.write(json.dumps(r) + '\n')
    with open(DST / 'data' / 'train.view.jsonl', 'w') as f:
        for v in view:
            f.write(json.dumps(v, ensure_ascii=False) + '\n')
    groups = {c: {'n': len(xs), 'score_sd': round(math.sqrt(sum((x - mean[c]) ** 2 for x in xs) / len(xs)), 4),
                  'adv_rms_b': round(math.sqrt(sum(r['advantage'] ** 2 for r in rows if r['context'] == c)
                                               / len(xs)), 3),
                  'adv_rms_center': round(math.sqrt(sum(r['advantage'] ** 2 for r in out if r['context'] == c)
                                                    / len(xs)), 3)} for c, xs in sorted(by.items())}
    put(DST / 'data' / 'summary.json', {
        'at': now(), 'source': str(SRC.relative_to(SRC.parents[1]) / 'data' / 'train.jsonl'),
        'source_sha256': sha(SRC / 'data' / 'train.jsonl'), 'rows': len(out), 'contexts': len(by),
        'advantage': '(reward - group mean) / pooled within-group std', 'pooled_sd': pooled,
        'adv_rms': rms, 'adv_rms_b': rms_b, 'groups': groups})
    print('ROWS', len(out), 'pooled_sd', round(pooled, 4), 'rms', rms, 'rms_b', round(rms_b, 4))
    for c, g in groups.items():
        print(' ', c.ljust(16), g)


if __name__ == '__main__':
    main()
