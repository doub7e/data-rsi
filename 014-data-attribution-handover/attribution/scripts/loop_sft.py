"""Continued-SFT causal check of the runaway-reasoning attribution.

    loop_sft.py plan <attr-run> <scope> <K>    -> runs/<RUN>/plan.json   (frozen condition row lists)
    loop_sft.py qplan <contrast.npy> <K>       -> runs/<RUN>/plan.json   (covariate-matched design, see qplan)
    loop_sft.py data                           -> runs/<RUN>/data/<cond>/{train.jsonl, dataset_info.json}
                                                  configs/<RUN>/<cond>.yaml
RUN = $LOOP_SFT_RUN (default loop-sft).

Conditions (same K rows budget, same hyper-parameters):
  top          K training trajectories with the largest loop-vs-act contrast score (B300 trajectory index)
  bottom       K trajectories with the most negative score
  random       K uniformly random trajectories (seed 20261206)
  random_len   K random trajectories matched to `top` on assistant-text length (same decile, seed 20261206)
  top_short    the `top` rows with every <think> longer than 3000 chars cut at the last sentence/line break
               before 3000 chars and closed there; all other text unchanged (tests whether long deliberation
               inside the recalled rows is the active ingredient)
Format: published conversations; adjacent user messages joined with a blank line (same policy as the
earlier 10K reproduction); every assistant message is prefixed with the empty think block the released
checkpoint always emits ('<think>\\n\\n</think>\\n\\n') so the targets match its generation format.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path, sha  # noqa: E402

RUN = os.environ.get('LOOP_SFT_RUN', 'loop-sft')
EMPTY = '<think>\n\n</think>\n\n'
MODEL = 'assets/hub/models--open-thoughts--OpenThinkerAgent-8B-ColdStartSFTForRL/snapshots/5f497cf74a99f67265ef41a4a91698b3e505c660'


def rows_table():
    import glob
    import pyarrow.parquet as pq
    files = sorted(glob.glob(str(ROOT / 'assets/hub/datasets--open-thoughts--OpenThoughts-Agent-SFT-ColdStartForRL-10K/snapshots/*/data/*.parquet')))
    out = []
    for f in files:
        out.extend(pq.read_table(f, columns=['conversations', 'result', 'trial_name']).to_pylist())
    assert len(out) == 9437
    return out


def asst_chars(rows):
    return np.array([sum(len(m['content']) for m in r['conversations'] if m['role'] == 'assistant') for r in rows])


def plan(attr_run, scope, k):
    k = int(k)
    c = np.load(run_path(attr_run) / f'contrast-b300-loop-{scope}.npy')
    rng = np.random.default_rng(20261206)
    top = np.argsort(-c)[:k]
    conds = {'top': top, 'bottom': np.argsort(c)[:k],
             'random': np.sort(rng.choice(len(c), k, replace=False))}
    L = asst_chars(rows_table())
    edges = np.quantile(L, np.linspace(0, 1, 11))
    dec = np.clip(np.searchsorted(edges, L, side='right') - 1, 0, 9)
    taken = set(top.tolist())
    matched = []
    for r in top:
        pool = [i for i in np.where(dec == dec[r])[0] if i not in taken]
        pick = int(rng.choice(pool))
        taken.add(pick)
        matched.append(pick)
    conds['random_len'] = np.array(matched)
    conds['top_short'] = top
    put(run_path(RUN) / 'plan.json', {
        'at': now(), 'source': f'runs/{attr_run}/contrast-b300-loop-{scope}.npy',
        'source_sha256': sha(run_path(attr_run) / f'contrast-b300-loop-{scope}.npy'), 'K': k,
        'conditions': {n: [int(x) for x in v] for n, v in conds.items()},
        'scores': {n: [float(c[x]) for x in v] for n, v in conds.items()},
        'assistant_chars_mean': {n: float(L[v].mean()) for n, v in conds.items()}, 'definition': __doc__})
    print({n: (round(float(c[v].mean()), 4), int(L[v].mean())) for n, v in conds.items()})


def row_covariates():
    """Per-row covariates on the tokens upstream training kept: trained target tokens, mean token loss and truncation
    flag (32K-patched index records; qwen3_nothink rendering, a proxy of the LLaMA-Factory rendering), longest and
    total retained reasoning chars and retained turns (loop-train-labels-32k), TypeError result."""
    import glob
    n = 9437
    tt, nll, patched = np.zeros(n), np.full(n, np.nan), np.zeros(n, bool)
    for f in glob.glob(str(run_path('trajectory-index-32k') / 'factors' / 'shard-*.json')):
        for x in get(f)['records']:
            tt[x['row']], nll[x['row']], patched[x['row']] = x['target_tokens'], x['nll'], x['patched']
    assert np.isfinite(nll).all() and (tt > 0).all()
    z = np.load(run_path('loop-train-labels-32k') / 'turns.npz')
    tm, tot = np.zeros(n), np.zeros(n)
    np.maximum.at(tm, z['row'], z['think_chars'])
    np.add.at(tot, z['row'], z['think_chars'])
    turns = np.bincount(z['row'][z['status'] < 2], minlength=n).astype(float)
    te = np.zeros(n, bool)
    te[get(run_path('loop-train-labels-32k') / 'rows.json')['result_typeerror']['row_ids']] = True
    return {'target_tokens': tt, 'nll': nll, 'think_max': tm, 'think_total': tot, 'think_per_target_token': tot / tt,
            'turns': turns, 'typeerror': te.astype(float)}, patched


BALANCED = ['think_total', 'think_max', 'think_per_target_token', 'target_tokens', 'nll', 'turns', 'typeerror']


def qplan(contrast_file, k):
    """Covariate-matched causal design for one attribution ranking (v2).

    top        K rows with the largest contrast, train seed 42;  top_s2  the same rows, train seed 43
    ctrl_a     K rows outside `top`: greedy 1:1 nearest neighbour (no replacement) on standardised (log target tokens,
               row loss, log longest think, log total think), then swap refinement within each top row's 50 nearest
               unused neighbours that lowers the summed squared standardised mean difference of BALANCED on the raw
               scale (match seed 1), train seed 42;  ctrl_a_s2  the same rows, train seed 43
    ctrl_b     an independent second matched draw excluding top and ctrl_a (match seed 2), train seed 43
    Pre-specified primary: held-out loop rate mean(top, top_s2) - mean(ctrl_a, ctrl_b) > 0 with the paired
    context-bootstrap 95% interval excluding 0.  Secondary: top-ctrl_a (seed 42), top_s2-ctrl_b and
    top_s2-ctrl_a_s2 (seed 43), seed effect ctrl_a-ctrl_a_s2, draw effect ctrl_a_s2-ctrl_b, in-sample contexts,
    action rate, completion tokens, and each arm vs the released model (base).
    v1 (quantile matching on 3 covariates, plus a lower-half matched arm) was superseded before any training: it left
    top with +4% retained reasoning chars and the lower-half arm shared 80 rows with ctrl_a (plan-v1-superseded.json).
    """
    k = int(k)
    src = ROOT / contrast_file
    c = np.load(src)
    n = len(c)
    cov, patched = row_covariates()
    order = np.argsort(-c, kind='stable')
    top = order[:k]
    L = np.stack([np.log(cov['target_tokens']), cov['nll'], np.log1p(cov['think_max']), np.log1p(cov['think_total'])], 1)
    L = L / L[top].std(0)
    R = np.stack([cov[b] for b in BALANCED], 1)
    S = R[top].std(0)

    def loss(v):
        return float((((R[top].mean(0) - R[v].mean(0)) / S) ** 2).sum())

    def match(pool, seed, nbr_k=50, iters=40000):
        rng = np.random.default_rng(seed)
        used = ~pool.copy()
        out = {}
        for t in rng.permutation(top):
            d = ((L - L[t]) ** 2).sum(1)
            d[used] = np.inf
            j = int(np.argmin(d))
            out[int(t)] = j
            used[j] = True
        v = np.array([out[int(t)] for t in top])
        nbr = []
        for t in top:
            d = ((L - L[t]) ** 2).sum(1)
            d[~pool] = np.inf
            nbr.append(np.argsort(d, kind='stable')[:nbr_k])
        cur, inset = loss(v), set(v.tolist())
        for _ in range(iters):
            i = int(rng.integers(k))
            j = int(rng.choice(nbr[i]))
            if j in inset:
                continue
            old = v[i]
            v[i] = j
            new = loss(v)
            if new < cur:
                inset.discard(int(old))
                inset.add(j)
                cur = new
            else:
                v[i] = old
        assert len(set(v.tolist())) == k and pool[v].all()
        return v
    pool = np.ones(n, bool)
    pool[top] = False
    ca = match(pool, 1)
    pool[ca] = False
    cb = match(pool, 2)
    conds = {'top': top, 'top_s2': top, 'ctrl_a': ca, 'ctrl_a_s2': ca, 'ctrl_b': cb}
    seeds = {'top': 42, 'top_s2': 43, 'ctrl_a': 42, 'ctrl_a_s2': 43, 'ctrl_b': 43}
    rank = np.empty(n, int)
    rank[order] = np.arange(1, n + 1)
    labels = get(run_path('loop-train-labels-32k') / 'rows.json')
    lab = {}
    for name in ('loop', 'prose_loop', 'think10k'):
        y = np.zeros(n, bool)
        y[labels[name]['row_ids']] = True
        lab[name] = y

    def describe(v):
        return {'score_mean': float(c[v].mean()), 'rank_median': float(np.median(rank[v])),
                **{f'{b}_mean': float(cov[b][v].mean()) for b in cov}, 'target_tokens_sum': int(cov['target_tokens'][v].sum()),
                'think_total_sum': int(cov['think_total'][v].sum()), 'truncated_rows': int(patched[v].sum()),
                **{f'{k_}_rows': int(y[v].sum()) for k_, y in lab.items()}}
    balance = {name: {b: float((R[top, j].mean() - R[v, j].mean()) / S[j]) for j, b in enumerate(BALANCED)}
               for name, v in (('ctrl_a', ca), ('ctrl_b', cb))}
    put(run_path(RUN) / 'plan.json', {
        'at': now(), 'version': 2, 'source': contrast_file, 'source_sha256': sha(src), 'K': k,
        'conditions': {n_: [int(x) for x in v] for n_, v in conds.items()}, 'seeds': seeds,
        'scores': {n_: [float(c[x]) for x in v] for n_, v in conds.items()},
        'describe': {n_: describe(v) for n_, v in conds.items()} | {'all': describe(np.arange(n))},
        'balance_smd_raw_top_sd': balance, 'overlap_ctrl_a_ctrl_b': len(set(ca.tolist()) & set(cb.tolist())),
        'definition': qplan.__doc__})
    print(json.dumps({n_: describe(v) for n_, v in conds.items() if n_ in ('top', 'ctrl_a', 'ctrl_b')}, indent=0))
    print('balance', json.dumps(balance))


def shorten(content, limit=3000):
    """Cut a <think> longer than `limit` chars at the last sentence/line break before `limit` and close it."""
    j = content.find('</think>')
    if j <= limit:
        return content
    head = content[:limit]
    cut = max(head.rfind('. '), head.rfind('\n'))
    cut = cut + 1 if cut > limit // 2 else limit
    return content[:cut].rstrip() + '</think>' + content[j + len('</think>'):]


def repair_think(content, onset):
    """Cut the reasoning at `onset` (char offset inside the think text) and close it there."""
    j = content.find('</think>')
    assert j > 0 and 0 < onset < j
    return content[:onset].rstrip() + '</think>' + content[j + len('</think>'):]


def conversation(row, repair_turns=None, short=False):
    msgs = []
    k = 0
    edits = []
    for m in row['conversations']:
        assert m['role'] in ('user', 'assistant')
        content = m['content']
        if m['role'] == 'assistant':
            if repair_turns and k in repair_turns:
                new = repair_think(content, repair_turns[k])
                edits.append({'k': k, 'removed_chars': len(content) - len(new)})
                content = new
            if short:
                new = shorten(content)
                if new != content:
                    edits.append({'k': k, 'removed_chars': len(content) - len(new)})
                content = new
            content = EMPTY + content
            k += 1
        if msgs and msgs[-1]['role'] == m['role']:
            assert m['role'] == 'user'
            msgs[-1]['content'] += '\n\n' + content
        else:
            msgs.append({'role': m['role'], 'content': content})
    assert msgs[0]['role'] == 'user' and msgs[-1]['role'] == 'assistant'
    return msgs, edits


def data():
    p = get(run_path(RUN) / 'plan.json')
    rows = rows_table()
    z = np.load(run_path('loop-train-labels') / 'turns.npz')
    # turn index within row -> onset for looping turns
    loop_turn = z['loop'] | z['prose_loop']
    k_in_row = {}
    counter = {}
    for i, r in enumerate(z['row']):
        counter[r] = counter.get(r, -1) + 1
        k_in_row[i] = counter[r]
    onsets = {}
    for i in np.where(loop_turn)[0]:
        if z['onset'][i] > 0:
            onsets.setdefault(int(z['row'][i]), {})[k_in_row[i]] = int(z['onset'][i])
    summary = {}
    for cond, ids in p['conditions'].items():
        d = run_path(RUN) / 'data' / cond
        d.mkdir(parents=True, exist_ok=True)
        edits_all = []
        with open(d / 'train.jsonl', 'w') as f:
            for r in ids:
                rep = onsets.get(r) if cond == 'top_repaired' else None
                msgs, edits = conversation(rows[r], rep, short=(cond == 'top_short'))
                if edits:
                    edits_all.append({'row': r, 'edits': edits})
                f.write(json.dumps({'conversations': msgs, 'row': r}) + '\n')
        put(d / 'dataset_info.json', {f'loop_{cond}': {
            'file_name': 'train.jsonl', 'formatting': 'sharegpt', 'columns': {'messages': 'conversations'},
            'tags': {'role_tag': 'role', 'content_tag': 'content', 'user_tag': 'user',
                     'assistant_tag': 'assistant', 'system_tag': 'system'}}})
        summary[cond] = {'rows': len(ids), 'rows_edited': len(edits_all), 'edits': edits_all,
                         'removed_chars': sum(e['removed_chars'] for x in edits_all for e in x['edits']),
                         'typeerror_rows': sum(rows[r]['result'] == 'TypeError' for r in ids),
                         'train_sha256': sha(d / 'train.jsonl')}
        cfg = ROOT / 'configs' / RUN / f'{cond}.yaml'
        cfg.parent.mkdir(parents=True, exist_ok=True)
        root = '/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit'
        cfg.write_text(f"""# Continued SFT from the released ColdStart checkpoint ({cond}); see scripts/loop_sft.py
model_name_or_path: {root}/{MODEL}
trust_remote_code: false
attn: fa2
enable_liger_kernel: true
stage: sft
do_train: true
finetuning_type: full
deepspeed: /scratch/cvlab/home/shuli/data-rsi/002-openthoughts-qwen3-8b/configs/reproduction-zero3.json
dataset: loop_{cond}
dataset_dir: {root}/runs/{RUN}/data/{cond}
template: qwen3_nothink
train_on_prompt: false
mask_history: false
packing: false
cutoff_len: 32768
preprocessing_num_workers: 4
dataloader_num_workers: 2
overwrite_cache: true
output_dir: {root}/runs/{RUN}/ckpt/{cond}
overwrite_output_dir: true
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
num_train_epochs: 2.0
learning_rate: 2.0e-5
lr_scheduler_type: constant
warmup_ratio: 0.0
optim: adamw_torch_fused
adam_beta1: 0.9
adam_beta2: 0.98
weight_decay: 0.04
max_grad_norm: 1.0
bf16: true
gradient_checkpointing: true
disable_shuffling: false
logging_steps: 1
save_strategy: 'no'
save_only_model: true
report_to: none
ddp_timeout: 1800
seed: {p.get('seeds', {}).get(cond, 42)}
""")
    put(run_path(RUN) / 'data-summary.json', {'at': now(), 'conditions': summary})
    print({c: {k: v for k, v in s.items() if k != 'edits'} for c, s in summary.items()})


if __name__ == '__main__':
    {'plan': plan, 'qplan': qplan, 'data': data}[sys.argv[1]](*sys.argv[2:])
