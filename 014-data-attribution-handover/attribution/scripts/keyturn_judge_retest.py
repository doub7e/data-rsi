"""Test-retest agreement of the Haiku judge: pass p1 vs the re-judged subset p2 (12 per context, other batches).

    python keyturn_judge_retest.py   -> runs/keyturn-judge/retest.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path  # noqa: E402


def kappa(pairs):
    cats = sorted({str(x) for p in pairs for x in p})
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pe = sum((sum(str(a) == c for a, _ in pairs) / n) * (sum(str(b) == c for _, b in pairs) / n) for c in cats)
    return None if pe == 1 else round((po - pe) / (1 - pe), 3)


def spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = sum((a - mx) ** 2 for a in rx) ** .5
    sy = sum((b - my) ** 2 for b in ry) ** .5
    return None if not sx or not sy else round(cov / (sx * sy), 3)


def main():
    lab = get(run_path('keyturn-judge') / 'judge-labels.json')['labels']
    out, allpairs = {}, {'action': [], 'thinking': [], 'items': []}
    for ctx, p2 in lab['p2'].items():
        p1 = lab['p1'][ctx]
        js = sorted(p2, key=int)
        act = [(p1[j]['action'], p2[j]['action']) for j in js]
        thk = [(p1[j]['thinking'], p2[j]['thinking']) for j in js]
        items = [(p1[j]['items'][i], p2[j]['items'][i]) for j in js for i in p2[j]['items']
                 if i in p1[j]['items']]
        b1, b2 = [p1[j]['bon_score'] for j in js], [p2[j]['bon_score'] for j in js]
        out[ctx] = {'n': len(js),
                    'action_agree': f"{sum(a == b for a, b in act)}/{len(act)}", 'action_kappa': kappa(act),
                    'thinking_agree': f"{sum(a == b for a, b in thk)}/{len(thk)}", 'thinking_kappa': kappa(thk),
                    'item_agree': f"{sum(a == b for a, b in items)}/{len(items)}", 'item_kappa': kappa(items),
                    'bon_score_spearman': spearman(b1, b2),
                    'disagreements': [{'j': int(j), 'p1': {k: p1[j][k] for k in ('action', 'thinking', 'bon_score')},
                                       'p2': {k: p2[j][k] for k in ('action', 'thinking', 'bon_score')}}
                                      for j in js if (p1[j]['action'], p1[j]['thinking']) != (p2[j]['action'], p2[j]['thinking'])]}
        allpairs['action'] += act
        allpairs['thinking'] += thk
        allpairs['items'] += items
    overall = {k: {'agree': f"{sum(a == b for a, b in v)}/{len(v)}", 'kappa': kappa(v)} for k, v in allpairs.items()}
    put(run_path('keyturn-judge') / 'retest.json', {'at': now(), 'overall': overall, 'contexts': out})
    print('OVERALL', overall)
    for ctx, r in out.items():
        print(ctx, {k: v for k, v in r.items() if k != 'disagreements'})


if __name__ == '__main__':
    main()
