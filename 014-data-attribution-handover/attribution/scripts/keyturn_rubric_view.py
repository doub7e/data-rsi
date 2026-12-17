"""Print a keyturn-val rubric with per-item pass rates: python scripts/keyturn_rubric_view.py <ctx>:<src> ..."""
import sys, json
sys.path.insert(0, 'scripts')
from common import get, run_path
D = run_path('keyturn-val'); B = run_path('keyturn-val-bon')
res = get(D / 'result.json')
adj = get(B / 'adjudications.json')
out = {}
for f in (B / 'trials').glob('*.json'):
    x = get(f); y = x['reward']
    if y is None and x['id'] in adj: y = adj[x['id']]['reward']
    out[(x['context'], x['candidate'])] = y
def show(ctx, src, full=False):
    r = get(D / 'rubric' / src / f'{ctx}.json')['output']
    c = res['contexts'][ctx]; arm = f'{src}@haiku'
    print(f'##### {ctx} | rubric by {src} | K={c["key_call"]} pass {c["n_pass"]}/{c["n_outcome"]} | AUC {c["arms"].get(arm,{}).get("auc")} | bon16 {c["arms"].get(arm,{}).get("bon",{}).get("16")}')
    print('DIAG:', r['diagnosis'] if full else r['diagnosis'][:700])
    print('REF :', (r.get('reference_values') or '')[:500])
    for it in r['items']:
        s1 = s0 = sn = p1 = p0 = pn = 0
        for j in range(24):
            y = out.get((ctx, j)); fj = D / 'judgments' / f'{src}__haiku' / f'{ctx}__s{j:03d}.json'
            if y is None or not fj.exists(): continue
            sc = get(fj)['items'].get(it['id'], {}).get('score')
            if sc == 1: s1 += 1; p1 += y == 1.0
            elif sc == 0: s0 += 1; p0 += y == 1.0
            else: sn += 1; pn += y == 1.0
        print(f"  {it['id']} {it['kind'][:6]} {'DEC' if it.get('decisive') else '   '} | met {p1}/{s1} pass, not met {p0}/{s0}, n/a {pn}/{sn} | {it['criterion'][:400] if not full else it['criterion']}")
if __name__ == '__main__':
    for a in sys.argv[1:]:
        ctx, src = a.split(':'); show(ctx, src); print()
