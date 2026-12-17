"""keyturn-grpo-eval: does single-step key-turn GRPO raise the pass rate from the key-turn prefixes?

    keyturn_grpo_eval.py plan <arm>       resample plan for an arm (base-heldout | base-train | a | b) in runs/keyturn-grpo-eval/<arm>-samples
    keyturn_grpo_eval.py bonplan <arm>    continuation plan in runs/keyturn-grpo-eval/<arm>-bon (after the samples exist)
    keyturn_grpo_eval.py analyze

Training prefixes: the keyturn-val contexts used for training (runs/keyturn-grpo-a/data/summary.json, used=True), 16 new
samples each (seeds 3950000000 + 1000 i + j); the base arm there is the existing keyturn-val/keyturn-val-bon outcomes.
Held-out prefixes: mlflow (call 2), flood (3), datacenter (2), css-retry (3) of keyturn-probe, 24 samples each with
the same seeds for every arm (3900000000 + 1000 i + j). Each arm is resampled and continued by its own model.
"""
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path  # noqa: E402

RUN = 'keyturn-grpo-eval'
E = run_path(RUN)
VAL = run_path('keyturn-val')
HELDOUT = ['mlflow', 'flood', 'datacenter', 'css-retry']
HELDOUT_TASK = {'mlflow': 'mlflow-register', 'flood': 'flood-monitoring-basic',
                'datacenter': '35e44800-91e3-49cf-92a6-0a714bab', 'css-retry': '7871a8ce-166a-4b02-9268-5ced8412'}
N_TRAIN, N_HELD = 16, 24
SAMPLING = {'temperature': 0.6, 'top_p': 0.95, 'top_k': 20, 'max_tokens': 16384}


def train_contexts():
    s = get(run_path('keyturn-grpo-a') / 'data' / 'summary.json')['contexts']
    val = {c['id']: c for c in get(VAL / 'resample-plan.json')['contexts']}
    return [val[c] for c, v in s.items() if v['used']]


def heldout_contexts():
    probe = {c['id']: c for c in get(run_path('keyturn-probe') / 'resample-plan.json')['contexts']}
    out = []
    for c in HELDOUT:
        p = probe[c]
        out.append({'id': c, 'task': HELDOUT_TASK[c], 'source_call': p['source_call'], 'origin_call': p['origin_call'],
                    'key_call': int(Path(p['origin_call']).stem.split('-')[1])})
    return out


def plan(arm):
    dest = E / f'{arm}-samples'
    assert not (dest / 'resample-plan.json').exists(), 'plan is frozen'
    ctxs = []
    if arm != 'base-heldout':           # base-train: the base model on the training prefixes, same seeds as a/b
        for i, c in enumerate(train_contexts()):
            ctxs.append({'id': c['id'], 'task': c['task'], 'key_call': c['key_call'], 'source_call': c['source_call'],
                         'origin_call': c['origin_call'], 'n': N_TRAIN, 'seed_base': 3950000000 + 1000 * i, 'split': 'train'})
    for i, c in enumerate(heldout_contexts() if arm != 'base-train' else []):
        ctxs.append({**c, 'n': N_HELD, 'seed_base': 3900000000 + 1000 * i, 'split': 'heldout'})
    put(dest / 'resample-plan.json', {'at': now(), 'arm': arm, 'sampling': SAMPLING, 'contexts': ctxs})
    put(dest / 'state.json', {'state': 'planned', 'stage': 'resample', 'updated_at': now()})
    print('PLANNED', arm, sum(c['n'] for c in ctxs), 'samples in', len(ctxs), 'contexts')


def bonplan(arm):
    import keyturn_bon as kb
    src, dest = E / f'{arm}-samples', E / f'{arm}-bon'
    assert not (dest / 'plan.json').exists(), 'plan is frozen'
    items = []
    for ci, c in enumerate(get(src / 'resample-plan.json')['contexts']):
        origin = ROOT / c['origin_call']
        cdir, k = origin.parent, c['key_call']
        kb.check_history(cdir, k)
        prefix = [kb.recorded(cdir / f'call-{i:05d}.json') for i in range(k)]
        key_prompt = get(origin)['request']['messages'][-1]['content']
        for j in range(c['n']):
            s = get(src / 'samples' / c['id'] / f's{j:03d}.json')
            canned = prefix + [{'source': f'runs/{RUN}/{arm}-samples/samples/{c["id"]}/s{j:03d}.json', 'content': s['text'],
                                'finish': s['finish_reason'], 'recorded_prompt': key_prompt}]
            iid = f'{c["id"]}--s{j:03d}'
            spec = dest / 'specs' / f'{iid}.json'
            put(spec, {'item': iid, 'context': c['id'], 'key_call': k, 'candidate': j, 'responses': canned})
            # continuation seed: same for every arm at the same (context, j), so arms differ only by the model
            items.append({'id': iid, 'context': c['id'], 'task': c['task'], 'candidate': j, 'kind': 'cand', 'split': c['split'],
                          'key_call': k, 'n_canned': len(canned), 'seed': 1_700_000_000 + ci * 50_000_000 + j * 1_000_000
                          if c['split'] == 'train' else 1_800_000_000 + HELDOUT.index(c['id']) * 50_000_000 + j * 1_000_000,
                          'spec': str(spec.relative_to(ROOT))})
    items.sort(key=lambda i: (i['candidate'], i['context']))
    put(dest / 'plan.json', {'created_at': now(), 'kind': 'main', 'definition': kb.__doc__ + '\n' + __doc__,
                             'contexts': [c['id'] for c in get(src / 'resample-plan.json')['contexts']],
                             'probe_run': f'{RUN}/{arm}-samples', 'concurrency': 32, 'items': items})
    put(dest / 'evaluation-plan.json', {'jobs': [{'id': i['id'], 'label': i['id'], 'total_trials': 1} for i in items]})
    put(dest / 'state.json', {'state': 'planned', 'stage': 'continuations', 'updated_at': now()})
    print('PLANNED', arm, len(items))


def outcomes_of(bon_dir, adjudicate=True):
    out = {}
    adj = get(bon_dir / 'adjudications.json') if adjudicate and (bon_dir / 'adjudications.json').exists() else {}
    for f in (bon_dir / 'trials').glob('*.json'):
        x = get(f)
        y = x['reward']
        if y is None and x['id'] in adj:
            y = adj[x['id']]['reward']
        out.setdefault(x['context'], {})[x['candidate']] = y
    return out


def finish_of(samples_dir):
    out = collections.defaultdict(dict)
    for f in samples_dir.glob('samples/*/s*.json'):
        x = get(f)
        out[x['context']][int(f.stem[1:])] = x['finish_reason']
    return out


def analyze(adjudicate=True):
    """Base on the training prefixes = base-train (same seeds and hardware as a/b) when it exists; keyturn-val-bon
    (other seeds, H200 serve) is reported as base-val. adjudicate=False drops repeat-null trials (sensitivity)."""
    rng = random.Random(20261209)
    arms = {}
    if (run_path('keyturn-val-bon') / 'trials').exists():
        arms['base-val'] = (outcomes_of(run_path('keyturn-val-bon'), adjudicate), finish_of(VAL))
    for arm in ('base-heldout', 'base-train', 'a', 'b'):
        if (E / f'{arm}-bon' / 'trials').exists():
            arms[arm] = (outcomes_of(E / f'{arm}-bon', adjudicate), finish_of(E / f'{arm}-samples'))
    train_ids = [c['id'] for c in train_contexts()]
    names = ('base', 'base-val', 'a', 'b')
    rows = {}
    for ctx in train_ids + HELDOUT:
        split = 'train' if ctx in train_ids else 'heldout'
        r = {'split': split}
        src = {'base': 'base-train' if split == 'train' else 'base-heldout', 'base-val': 'base-val' if split == 'train' else None,
               'a': 'a', 'b': 'b'}
        for name in names:
            arm = src[name]
            if arm not in arms:
                continue
            ys, fin = arms[arm][0].get(ctx, {}), arms[arm][1].get(ctx, {})
            have = [y for y in ys.values() if y is not None]
            r[name] = {'n': len(have), 'pass': sum(y == 1.0 for y in have), 'null': sum(y is None for y in ys.values()),
                       'rate': round(sum(y == 1.0 for y in have) / len(have), 3) if have else None,
                       'truncated': sum(v == 'length' for v in fin.values()), 'n_samples': len(fin)}
        rows[ctx] = r
    summary = {}
    for split in ('train', 'heldout'):
        cs = [c for c, r in rows.items() if r['split'] == split]
        for name in names:
            rs = [rows[c][name] for c in cs if name in rows[c] and rows[c][name]['rate'] is not None]
            if not rs:
                continue
            summary[f'{split}|{name}'] = {'contexts': len(rs), 'mean_rate': round(sum(x['rate'] for x in rs) / len(rs), 3),
                                          'pooled': [sum(x['pass'] for x in rs), sum(x['n'] for x in rs)],
                                          'truncated': [sum(x['truncated'] for x in rs), sum(x['n_samples'] for x in rs)]}
        for x, y in (('a', 'base'), ('b', 'base'), ('a', 'base-val'), ('b', 'base-val'), ('b', 'a'), ('base', 'base-val')):
            pair = [c for c in cs if x in rows[c] and y in rows[c] and rows[c][x]['rate'] is not None
                    and rows[c][y]['rate'] is not None]
            if pair:
                d = [rows[c][x]['rate'] - rows[c][y]['rate'] for c in pair]
                boot = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(2000))
                summary[f'{split}|{x}-{y}'] = {'contexts': len(pair), 'mean_diff': round(sum(d) / len(d), 3),
                                               'ci95_context_bootstrap': [round(boot[50], 3), round(boot[1949], 3)],
                                               'wins': sum(v > 0 for v in d), 'losses': sum(v < 0 for v in d)}
    # trained|x-base: only the contexts arm x was actually trained on (B has no pandas-etl: no direct scores there)
    for x in ('a', 'b'):
        trained = {json.loads(l)['context'] for l in open(run_path(f'keyturn-grpo-{x}') / 'data' / 'train.jsonl')}
        for y in ('base', 'base-val'):
            pair = [c for c in train_ids if c in trained and x in rows[c] and y in rows[c]
                    and rows[c][x]['rate'] is not None and rows[c][y]['rate'] is not None]
            if pair:
                d = [rows[c][x]['rate'] - rows[c][y]['rate'] for c in pair]
                boot = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(2000))
                summary[f'trained|{x}-{y}'] = {'contexts': len(pair), 'mean_diff': round(sum(d) / len(d), 3),
                                               'ci95_context_bootstrap': [round(boot[50], 3), round(boot[1949], 3)],
                                               'wins': sum(v > 0 for v in d), 'losses': sum(v < 0 for v in d)}
    metrics = {k.replace('|', '_'): (v.get('mean_rate') if 'mean_rate' in v else v.get('mean_diff')) for k, v in summary.items()}
    put(E / ('result.json' if adjudicate else 'result-noadj.json'),
        {'at': now(), 'adjudicated': adjudicate, 'metrics': metrics, 'summary': summary, 'contexts': rows})
    for k, v in summary.items():
        print(k.ljust(24), v)


if __name__ == '__main__':
    cmd, arg = sys.argv[1], sys.argv[2:]
    {'plan': lambda: plan(arg[0]), 'bonplan': lambda: bonplan(arg[0]), 'analyze': analyze,
     'analyze-noadj': lambda: analyze(False)}[cmd]()
