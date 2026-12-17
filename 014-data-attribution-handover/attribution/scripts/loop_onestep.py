"""One-step continued-SFT test of the runaway-loop attribution (runs/loop-onestep), frozen before any training.

    loop_onestep.py plan      (no GPU)  -> runs/loop-onestep/plan.json
    LOOP_SFT_RUN=loop-onestep scripts/run_loop_sft_data.sh   (CPU job)   -> data/<cond>/train.jsonl, configs/loop-onestep/
    scripts/run_loop_onestep.sh <cond>                       (H200 x2)   -> runs/loop-onestep/ckpt/<cond>

Why: causal test 2 (runs/loop-sft-qnorm, 16 AdamW steps, batch 16, 2 epochs) could not separate the selected rows
from training-path noise: the same ctrl_a rows trained with seed 42 vs 43 differ by 26.8 pp held-out loop rate, and
top - ctrl_a flips sign between seeds.  One optimizer step on all 128 rows as a single batch has no data order, so
the training seed has no effect beyond bf16 non-determinism (checked by top vs top_s2), and the model stays near the
released checkpoint where LoRIF's local prediction applies.
Recipe: identical to runs/loop-sft-qnorm (LLaMA-Factory full SFT, qwen3_nothink + empty think prefix, cutoff 32768,
AdamW b1 0.9 b2 0.98 wd 0.04, lr 2e-5 constant, clip 1.0, ZeRO-3 bf16) except: per-device batch 1 and gradient
accumulation 128 / n_gpu (one global batch = the 128 rows), max_steps 1.  A fresh AdamW's first step is
lr * g / (|g| + eps) ~ lr * sign(g) per coordinate.
Conditions (128 rows each; rows rendered by scripts/loop_sft.py::data):
  top, top_s2   qnorm top-128 (= runs/loop-sft-qnorm top), train seed 42 / 43 (replicate: seed has no role here)
  ctrl_a        runs/loop-sft-qnorm ctrl_a (7-covariate matched control), seed 42
  ctrl_b        runs/loop-sft-qnorm ctrl_b (independent matched draw), seed 42
  random        runs/loop-sft random (uniform, seed 20261206), seed 42
  bottom        qnorm bottom-128 (most negative contrast), seed 42
LoRIF prediction (sum of the qnorm contrast over the arm's rows; positive = upweighting raises log p(loop
continuations) relative to log p(act continuations) on the query prefixes): stored as predicted_contrast_sum.
Outcomes: runs/loop-onestep-eval (held-out loop rate, same 21 x 24 contexts/seeds as runs/loop-sft-eval) and
runs/loop-logprob (teacher-forced query and held-out log-probs; criteria pre-specified there).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path, sha  # noqa: E402

RUN = 'loop-onestep'
SOURCE = 'runs/loop-attr-32k/contrast-b300-loop-qnorm-full.npy'
K = 128


def plan():
    from common import ROOT
    d = run_path(RUN)
    d.mkdir(exist_ok=True)
    f = d / 'plan.json'
    assert not f.exists(), 'plan is frozen'
    c = np.load(ROOT / SOURCE)
    assert c.shape == (9437,)
    q = get(run_path('loop-sft-qnorm') / 'plan.json')
    assert q['source'] == SOURCE
    old = get(run_path('loop-sft') / 'plan.json')
    top = [int(x) for x in np.argsort(-c, kind='stable')[:K]]
    assert top == q['conditions']['top']
    conds = {'top': top, 'top_s2': top, 'ctrl_a': q['conditions']['ctrl_a'], 'ctrl_b': q['conditions']['ctrl_b'],
             'random': old['conditions']['random'], 'bottom': [int(x) for x in np.argsort(c, kind='stable')[:K]]}
    assert all(len(v) == K == len(set(v)) for v in conds.values())
    pred = {k: float(c[v].sum()) for k, v in conds.items()}
    overlap = {f'{a}&{b}': len(set(conds[a]) & set(conds[b])) for a in conds for b in conds if a < b and a != 'top_s2' and b != 'top_s2'}
    put(f, {'at': now(), 'definition': __doc__, 'source': SOURCE, 'source_sha256': sha(ROOT / SOURCE), 'K': K,
            'conditions': conds, 'seeds': {k: (43 if k == 'top_s2' else 42) for k in conds},
            'predicted_contrast_sum': pred, 'predicted_order': sorted(pred, key=lambda k: -pred[k]),
            'overlaps': overlap,
            'recipe_overrides': {'per_device_train_batch_size': 1, 'gradient_accumulation_steps': '128 / n_gpu',
                                 'max_steps': 1}})
    print(pred)
    print(overlap)


if __name__ == '__main__':
    {'plan': plan}[sys.argv[1]](*sys.argv[2:])
