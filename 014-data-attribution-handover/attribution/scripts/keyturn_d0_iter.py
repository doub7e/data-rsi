"""keyturn-d0-prompt-iter: iterate the direct key-turn scoring prompt (d0, score-direct-v1) on the existing groups of
keyturn-reward-2a, with a pre-registered dev/test split of contexts.

    keyturn_d0_iter.py prepare                  freeze prompts (v1 copy + v2..v4) and split.json; render check vs 2A
    keyturn_d0_iter.py freeze                   round 2: freeze v5, v6, v8 next to the round-1 prompts (split unchanged)
    keyturn_d0_iter.py score <ver> <part> [w]   ver v2..v8; part dev | test
    keyturn_d0_iter.py analyze                  result.json

Each new version is sent exactly like d0 in 2A: as the next user message in a fork of the same localize-v3 session, with
the same replies in the same fixed order (keyturn_reward2a.order), so v1 (the 2A d0 scores) and vN differ only by the
prompt text (and the CLI build). Groups = the 2A d0 groups that were scored (49; the 4 refusal-stopped groups stay out).
Split: the 3 contexts inspected while forming the hypotheses (recover-accur, 43210b08-43ab, 7b5c7cbb-5182) are dev;
the other 12 are shuffled with seed 20261210, 5 to dev, 7 to test.
Rule (pre-registered): v2, v3, v4 are scored on dev; the version with the highest dev mean Pearson is scored on test only
if it beats v1 on dev; it is adopted only if the paired test difference vN - v1 (context bootstrap) has a 95% CI above 0.
Primary metric: within-group Pearson(p_pass, pass) on GRPO-eligible rows, context-equal mean (2A's metrics_for/boot_mean).
Round 2 (simplification, after round 1 found no gain): v5-minimal, v6-relative (key `score`, 50 = a typical reply of the
list) and v8-noanchor go through the same rule on the same split; the test split is then looked at a second time.
"""
import glob
import json
import random
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path, sha  # noqa: E402
import keyturn_prompts as kp  # noqa: E402
import keyturn_reward2a as k2  # noqa: E402

RUN = 'keyturn-d0-prompt-iter'
D = run_path(RUN)
SRC = run_path('keyturn-reward-2a')
SEED = 20261210
VERSIONS = ('v2', 'v3', 'v4', 'v5', 'v6', 'v8')
ROUND2 = ('v5', 'v6', 'v8')
KEY = {'v6': 'score'}                    # output key of the per-reply number (p_pass unless listed)
FORCED_DEV = ('recover-accur', '43210b08-43ab', '7b5c7cbb-5182')
GROUPS = k2.groups()                     # read from keyturn-reward-2a before k2.D is redirected
k2.D = D                                 # k2.prompt / k2.claude now read prompts from and log calls to this run
kp.CLAUDE = sorted(glob.glob('/home/shuli/.vscode-server/extensions/anthropic.claude-code-*-linux-x64/resources/'
                             'native-binary/claude'), key=lambda p: [int(x) for x in p.split('claude-code-')[1].split('-')[0].split('.')])[-1]


def v1_file(g):
    return SRC / 'scores' / 'd0' / f'{g["ctx"]}__{g["stratum"]}.json'


def d0_groups():
    return [g for g in GROUPS if g.get('d0_session') and v1_file(g).exists() and k2.mixed(g)]


def text(ver, g):
    body, labels = k2.replies_md(g)
    head = k2.prompt(f'score-direct-{ver}.md').replace('{K}', str(g['K'])).replace('{N}', str(len(g['replies'])))
    if k2.updated(g):
        for old, new in k2.D0_UPDATED:
            assert head.count(old) == 1, old
            head = head.replace(old, new)
    return head + '\n\n---\n\n# Replies\n\n' + body, labels


def prepare():
    assert not (D / 'split.json').exists(), 'split is frozen'
    (D / 'prompts').mkdir(parents=True, exist_ok=True)
    shutil.copy(SRC / 'prompts' / 'score-direct-v1.md', D / 'prompts' / 'score-direct-v1.md')
    for v in VERSIONS:
        shutil.copy(ROOT / 'prompts' / 'keyturn' / f'score-direct-{v}.md', D / 'prompts' / f'score-direct-{v}.md')
    put(D / 'prompts' / 'sha256.json', {p.name: sha(p) for p in sorted((D / 'prompts').glob('*.md'))})
    gs = d0_groups()
    sent = {}                          # prompt length of each d0 call 2A made (val groups reused phase-1 o0 calls)
    for line in open(SRC / 'logs' / 'calls.jsonl'):
        r = json.loads(line)
        if r.get('tag', '').startswith('d0/') and r.get('prompt_chars'):
            sent[r['tag'][3:]] = r['prompt_chars']
    for g in gs:                       # the v1 text rendered here is what 2A sent (same prompt, replies, order)
        t, labels = text('v1', g)
        assert t == k2.text_for('d0', g)[0], g['id']
        assert {int(j): lab for j, lab in get(v1_file(g))['labels'].items()} == labels, g['id']
        assert g['id'] not in sent or sent[g['id']] == len(t), (g['id'], sent[g['id']], len(t))
    print('RENDER_OK', len(gs), 'groups;', sum(g['id'] in sent for g in gs), 'checked against 2A prompt length')
    ctxs = sorted({g['ctx'] for g in gs})
    rest = [c for c in ctxs if c not in FORCED_DEV]
    assert len(ctxs) == 15 and len(rest) == 12, ctxs
    random.Random(SEED).shuffle(rest)
    split = {'dev': sorted(list(FORCED_DEV) + rest[:5]), 'test': sorted(rest[5:])}
    n = {p: sum(g['ctx'] in cs for g in gs) for p, cs in split.items()}
    put(D / 'split.json', {'at': now(), 'seed': SEED, 'forced_dev': FORCED_DEV, **split, 'groups': n, 'cli': kp.CLAUDE})
    print('SPLIT', split, n)


def freeze():
    sha_f = D / 'prompts' / 'sha256.json'
    shas = get(sha_f)
    for name, h in shas.items():                     # round-1 prompts stay byte-identical
        assert sha(D / 'prompts' / name) == h, name
    for v in ROUND2:
        dst = D / 'prompts' / f'score-direct-{v}.md'
        assert not dst.exists(), dst
        shutil.copy(ROOT / 'prompts' / 'keyturn' / f'score-direct-{v}.md', dst)
        shas[dst.name] = sha(dst)
    for g in d0_groups():                             # every version renders for every group (D0_UPDATED applies)
        for v in ROUND2:
            text(v, g)
    put(sha_f, shas)
    print('FROZEN', {v: shas[f'score-direct-{v}.md'][:12] for v in ROUND2})


def check(obj, labels, ver):
    key = KEY.get(ver, 'p_pass')
    ids = [r.get('id') for r in obj.get('replies', [])]
    assert sorted(ids) == sorted(labels.values()), f'replies {len(ids)} != {len(labels)}'
    assert all(isinstance(r.get(key), (int, float)) for r in obj['replies']), f'{key} missing'


def score(ver, part, workers=6):
    assert ver in VERSIONS and part in ('dev', 'test')
    split = get(D / 'split.json')
    jobs = [g for g in d0_groups() if g['ctx'] in split[part]]

    def one(g):
        out = D / 'scores' / ver / f'{g["ctx"]}__{g["stratum"]}.json'
        if out.exists() or out.with_suffix('.failed.json').exists():
            return
        t, labels = text(ver, g)
        try:
            obj, rec = k2.claude(g['d0_session']['model'], t, f'{ver}/{g["id"]}', resume=g['d0_session']['session_id'])
            check(obj, labels, ver)
        except Exception as e:  # noqa: BLE001
            put(out.with_suffix('.failed.json'), {'at': now(), 'error': str(e)[:500]})
            print('FAIL', ver, g['id'], str(e)[:120], flush=True); return
        put(out, {'at': now(), 'ver': ver, 'session': g['d0_session'], 'labels': labels, 'output': obj, 'call': rec})
        print('DONE', ver, g['id'], rec.get('cost_usd'), flush=True)

    print('JOBS', ver, part, len(jobs), flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, jobs))


def p_pass(f, ver='v1'):
    if not f.exists():
        return None
    x = get(f)
    inv = {lab: int(j) for j, lab in x['labels'].items()}
    return {inv[r['id']]: float(r[KEY.get(ver, 'p_pass')]) for r in x['output']['replies']}


def analyze():
    rng = random.Random(SEED)
    split = get(D / 'split.json')
    rows = {}
    for g in d0_groups():
        part = 'dev' if g['ctx'] in split['dev'] else 'test'
        ys = k2.outcomes(g)
        row = {'ctx': g['ctx'], 'stratum': g['stratum'], 'part': part, 'model': g['d0_session']['model']}
        for ver in ('v1',) + VERSIONS:
            sc = p_pass(v1_file(g)) if ver == 'v1' else p_pass(D / 'scores' / ver / f'{g["ctx"]}__{g["stratum"]}.json', ver)
            if sc is not None:
                row[ver] = k2.metrics_for(sc, g, ys, rng)
            elif ver != 'v1' and (D / 'scores' / ver / f'{g["ctx"]}__{g["stratum"]}.failed.json').exists():
                row.setdefault('failed', {})[ver] = get(D / 'scores' / ver / f'{g["ctx"]}__{g["stratum"]}.failed.json')['error'][:200]
        rows[g['id']] = row
    summary = {}
    for part in ('dev', 'test'):
        rs = [r for r in rows.values() if r['part'] == part]
        for ver in ('v1',) + VERSIONS:
            for m in ('pearson', 'auc_eligible'):
                pc = {}
                for r in rs:
                    if ver in r and r[ver][m] is not None:
                        pc.setdefault(r['ctx'], []).append(r[ver][m])
                b = k2.boot_mean(pc, rng)
                if b:
                    summary[f'{part}|{ver}|{m}'] = b
                if ver == 'v1':
                    continue
                pc = {}                 # paired: only groups scored by both versions
                for r in rs:
                    if ver in r and 'v1' in r and r[ver][m] is not None and r['v1'][m] is not None:
                        pc.setdefault(r['ctx'], []).append(r[ver][m] - r['v1'][m])
                b = k2.boot_mean(pc, rng)
                if b:
                    d = [v for vs in pc.values() for v in vs]
                    b.update(wins=sum(v > 0 for v in d), losses=sum(v < 0 for v in d))
                    summary[f'{part}|{ver}-v1|{m}'] = b
    calls = [json.loads(l) for l in open(D / 'logs' / 'calls.jsonl')] if (D / 'logs' / 'calls.jsonl').exists() else []
    metrics = {k.replace('|', '_'): v['mean'] for k, v in summary.items() if k.endswith('|pearson')}
    metrics['api_cost_usd'] = round(sum(c.get('cost_usd') or 0 for c in calls), 2)
    put(D / 'result.json', {'at': now(), 'split': split, 'weighting': 'context-equal; CI = context bootstrap',
                            'metrics': metrics, 'summary': summary, 'groups': rows})
    for k, v in summary.items():
        print(k.ljust(28), v)
    print('api_cost_usd', metrics['api_cost_usd'])


if __name__ == '__main__':
    cmd, arg = sys.argv[1], sys.argv[2:]
    if cmd == 'prepare':
        prepare()
    elif cmd == 'freeze':
        freeze()
    elif cmd == 'score':
        score(arg[0], arg[1], int(arg[2]) if len(arg) > 2 else 6)
    elif cmd == 'analyze':
        analyze()
