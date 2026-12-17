"""Freeze the exact-token cohorts and comparison weights before any training score."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from common import CONFIG, ROOT, get, now, put, run_path, sha, state

SCOPES = ('full', 'first_two', 'opening', 'after_opening')


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


def side_weights(groups):
    pairs = [(bucket[True], bucket[False]) for bucket in groups.values()
             if bucket[True] and bucket[False]]
    return {r['id']: sign / (len(pairs) * len(side))
            for yes, no in pairs for side, sign in ((yes, 1), (no, -1)) for r in side}


def make_plan(pack):
    rows = pack['samples']
    opening = pack.get('opening_tokens', 12)
    if not 2 < opening <= 128:
        raise ValueError('opening_tokens must be 3 to 128')
    if not rows or len(rows) != len({row['id'] for row in rows}):
        raise ValueError('Need nonempty, unique sampled reply IDs')
    prompts = {}
    totals = defaultdict(Counter)
    valid = defaultdict(lambda: defaultdict(list))
    cohorts = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    trials = set()
    for row in rows:
        prefix, seed, label = row['prefix_id'], row['seed'], row['behavior']
        if type(seed) is not int or type(label) not in (bool, type(None)):
            raise ValueError(f'Invalid seed or label for {row["id"]}')
        if (prefix, seed) in trials:
            raise ValueError(f'Repeated seed {seed} for prefix {prefix}')
        trials.add((prefix, seed))
        prompt = row['prompt_token_ids']
        completion = row.get('completion_token_ids')
        if not prompt or any(type(i) is not int or i < 0 for i in prompt):
            raise ValueError(f'Invalid prompt IDs for {row["id"]}')
        if prompts.setdefault(prefix, prompt) != prompt:
            raise ValueError(f'Exact original prefix differs within {prefix}')
        totals[prefix]['sampled'] += 1
        totals[prefix]['unknown' if label is None else 'present' if label else 'absent'] += 1
        if label is None:
            continue
        if not completion or any(type(i) is not int or i < 0 for i in completion):
            raise ValueError(f'Invalid completion IDs for {row["id"]}')
        if len(prompt) + len(completion) > CONFIG['sequence_limit']:
            totals[prefix]['above_exact_window'] += 1
            continue
        if row.get('source_sha256'):
            path = (ROOT / row['source']).resolve(strict=True)
            path.relative_to(ROOT)
            if sha(path) != row['source_sha256']:
                raise ValueError(f'Sampled source changed: {path}')
        valid[prefix][label].append(row)
        if row.get('cohort'):
            cohorts[str(row['cohort'])][prefix][label].append(row)
    mean = side_weights(valid)
    if not mean:
        raise ValueError('No prefix has both behaviors inside the exact replay window')
    contrasts = {'mean': mean, 'present': {k: w for k, w in mean.items() if w > 0},
                 'absent': {k: -w for k, w in mean.items() if w < 0}}
    paired = sorted(p for p, group in valid.items() if group[True] and group[False])
    common = [p for p in paired if all(len(valid[p][s]) >= 2 for s in (True, False))]
    splits = {}
    method = 'seed-hash split within exact prefix and behavior side'
    if len(cohorts) == 2:
        shared = [p for p in paired if all(len(group[p][s]) >= 2
                                          for group in cohorts.values() for s in (True, False))]
        if shared:
            common = shared
            method = 'preassigned disjoint seed cohorts on their common exact prefixes'
            splits = {fold: {p: cohorts[cohort][p] for p in common}
                      for fold, cohort in zip(('split_a', 'split_b'), sorted(cohorts))}
    if not splits:
        def seed_key(r):
            return digest([r['seed']])
        splits = {fold: {p: {s: sorted(valid[p][s], key=seed_key)[idx::2] for s in (True, False)}
                         for p in common} for idx, fold in enumerate(('split_a', 'split_b'))}
    contrasts.update({k: w for k, groups in splits.items() if (w := side_weights(groups))})
    for idx, prefix in enumerate(paired):
        contrasts[f'prefix_{idx}'] = side_weights({prefix: valid[prefix]})
    return {'behavior_definition': pack['behavior_definition'],
            'selection': 'Labeled replies in exact replay window, equally weighted prefixes and per-side averages.',
            'sign': 'mean NLL gradient for behavior present minus mean NLL gradient for behavior absent',
            'query_samples': [r for r in rows if r['id'] in mean],
            'prefix_sha256': {p: digest(ids) for p, ids in prompts.items()},
            'prefix_counts': totals, 'opening_tokens': opening, 'contrasts': contrasts,
            'paired_prefixes': paired, 'common_split_prefixes': common, 'split_method': method}


def checked_run(name):
    if Path(name).name != name or not name.replace('-', '').isalnum():
        raise ValueError('Expected a run ID')
    return run_path(name)


def register(name, pack_path, hardware, h200_baseline=None):
    dest = checked_run(name)
    if (dest / 'run.json').exists():
        raise FileExistsError(dest / 'run.json')
    path = Path(pack_path).resolve()
    source = str(path.relative_to(ROOT))
    pack = get(path)
    plan = make_plan(pack)
    if hardware == 'b300':
        baseline = checked_run(h200_baseline or '')
        if not (baseline / 'complete.json').is_file():
            raise ValueError('Complete the H200 comparison before the B300 check')
        if get(baseline / 'query-plan.json')['query_pack_sha256'] != sha(path):
            raise ValueError('B300 must reuse precisely the same registered replies as H200')
    plan.update(query_pack=source, query_pack_sha256=sha(path), profile=hardware, h200_baseline=h200_baseline)
    put(dest / 'query-plan.json', plan)
    job = 'lf-' + hardware + '-' + hashlib.sha256(name.encode()).hexdigest()[:12]
    put(dest / 'run.json', {'schema_version': 1, 'id': name, 'kind': 'analysis', 'status': 'planned',
        'title': f'LoRIF · {pack["title"]} · {hardware.upper()}',
        'created_at': now(), 'tags': ['lorif','same-prefix','native-tokens',hardware],
        'parameters': {'behavior': plan['behavior_definition'], 'source': source, 'index_scope': hardware,
                       'prefix_counts': plan['prefix_counts'], 'h200_baseline': h200_baseline},
        'job': {'provider': 'runai','namespace':'runai-cvlab-shuli','name':job},
        'sources': {k:f'runs/{name}/{v}.json' for k,v in [('status','state'),('progress','progress'),('results','result')]},
        'artifacts': [{'label': label, 'path': f'runs/{name}/{file}'} for label,file in [
            ('配对口径和原始 token', 'query-plan.json'), ('全库排名', 'scores.npz'),
            ('原始训练头尾样本', 'retrieval.json'), ('独立采样比较', 'REPORT.md'),
        ]]})
    state(name, 'planned', 'same_prefix_pairs_and_seed_splits_frozen')


def submit(name):
    from supervise import call, jobs

    d = checked_run(name)
    m = get(d/'run.json')
    profile = m['parameters']['index_scope']
    job = m['job']['name']
    if job in jobs() or (d/'complete.json').exists():
        return
    if profile == 'b300':
        from supervise_behavior_scale import b300_cmd
        cmd = b300_cmd(job)
    else:
        cmd = get(run_path('top-readback-rest-training') / 'attempts/lorif-rest-train-h200-1204.json')['command']
        cmd[cmd.index('--name') + 1] = job
    cmd[-1] = str(ROOT/'scripts/run_same_prefix_attribution.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    cmd.extend([name, profile])
    put(d/'attempts'/f'{job}.json', {'at':now(),'command':cmd})
    print(call(cmd,90))
    state(name,'queued','submitted',job=job)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(dest='action', required=True)
    r = sub.add_parser('register')
    r.add_argument('name')
    r.add_argument('query_pack')
    r.add_argument('--hardware', choices=('h200','b300'), default='h200')
    r.add_argument('--h200-baseline')
    s = sub.add_parser('submit')
    s.add_argument('name')
    args = cli.parse_args()
    if args.action == 'register':
        register(args.name, args.query_pack, args.hardware, args.h200_baseline)
    else:
        submit(args.name)
