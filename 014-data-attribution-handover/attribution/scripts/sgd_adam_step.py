"""One-step SGD vs one-step Adam from the same batch gradient (runs/sgd-adam-step; B300, vLLM image).

    sgd_adam_step.py measure <arm>[,<arm>...]     -> runs/sgd-adam-step/arms/<arm>.{json,npz}, jobs/<host>.json
    sgd_adam_step.py build <arm> <eta> <outdir>   -> <outdir>: bf16 checkpoint of S_round(eta) (pod-local, for vLLM),
                                                     runs/sgd-adam-step-eval/builds/<arm>.json

Why: the one-step AdamW arms (runs/loop-onestep, loop-onestep2, loop-hzstep) show a large reasoning-length effect
(random 29% vs long matched controls ~80% loop) that the old LoRIF query mispredicts.  Hypothesis: it comes from the
optimizer, not from the data's gradient direction.  The first AdamW step is ~ -lr sign(g), and the bf16 save drops the
update on every weight with |w| >= 0.008 (measured: ~75% of matrix weights unchanged, no norm weight changed).

Batch gradient g of an arm = gradient of the global token-mean CE of its 128 rows (runs/<src>/plan.json) on the
LLaMA-Factory training sequences (row_loader: '<think>\n\n</think>\n\n' supervised before every assistant turn, upstream
32K truncation).  bf16 forward/backward (sdpa, gradient
checkpointing), one backward per row, per-row bf16 grads summed in fp32.
Checks: token-mean loss and ||g|| vs the loss / grad_norm logged by the LLaMA-Factory run of that arm; Adam reproduction
bf16(theta (1 - lr wd) - lr g / (|g| + eps)) vs the saved one-step checkpoint, element by element (fresh AdamW step 1:
lr 2e-5, eps 1e-8, wd 0.04 on non-norm weights; no clipping since ||g|| < 1).
Updates, all from the same g (theta = released bf16 weights; A = -lr g/(|g|+eps) - lr wd theta):
  A_round        bf16(theta + A) - theta            the reproduced deployed Adam step   } main 2x2
  A_exact        A, exact weights                                                       }
  S_round(eta)   bf16(theta - eta g) - theta        what a bf16 save / serve of one SGD step gives
  S_exact(eta)   -eta g, exact weights
  A_LF           the saved LLaMA-Factory checkpoint (what was evaluated; differs from A_round only through the
                 gradient's numerics: FA2 / Liger / ZeRO-3 there, sdpa / chunked head / fp32 row sum here)
Exact weights (install_exact): Linear = bf16(fp32(x W^T) + fp32(x D^T)), RMSNorm = bf16((w + D) * xhat_bf16), i.e. the
deployed arithmetic of weights W + D with one output rounding (D in bf16: relative error 2^-9 of the update); the
embedding update is applied as bf16(W + D) because its output is the weight row itself in a bf16 residual stream.
Checks on the first arm of a job: chk_A_round_via_exact (exact path with the representable update bf16(theta+A)-theta
must reproduce A_round loaded as weights) and central differences of H4 at +-1/10 of the A and S(eta=1) steps vs lin.
Readouts per model on the 504 base held-out samples of runs/loop-sft-eval/base (21 held-out contexts; prompt KV cached):
  H4   mean_ctx mean_sample log sum_{t: completion[t-1]=='.', 5<=t<=close, t<4100} p('</think>' | completion[:t])
       (scripts/loop_hazard_analysis.py; lower = more looping)
  M    mean over samples of mean_t |log p(completion[t]) - log p_base(completion[t])|, t = 5 .. min(close, 4099)
  lin  <grad H4(theta), applied update>: first-order prediction of H4 - H4(base) (grad H4 once per job, full-sequence
       flash forward, fp32 accumulation)
Per update also: norm, <g, update> (first-order change of the arm's own training loss), fraction of weights changed,
cosine with the intended exact update.  Re-running an arm computes only variants missing from its record (eta grid
extension).
"""
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rescore_index  # noqa: F401,E402  (installs the lorif stub before collect imports the collector)
from attribution_compat import require_cuda_profile  # noqa: E402
from collect import Rows  # noqa: E402
from common import ROOT, get, now, put, run_path, state  # noqa: E402
from loop_hazard import close_index  # noqa: E402
from loop_logprob import DOT, ENDTHINK, sequences  # noqa: E402
from trajectory_b300_pilot import make_inputs  # noqa: E402

RUN = 'sgd-adam-step'
EVAL_RUN = 'sgd-adam-step-eval'
LR, EPS, WD = 2e-5, 1e-8, 0.04
ETAS = [0.0625, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16]
WIN = 4 + 4096
ARMS = {'random': 'loop-onestep', 'ctrl_a': 'loop-onestep', 'top': 'loop-onestep', 'bottom': 'loop-onestep',
        'band2': 'loop-onestep2', 'ctrl_band2': 'loop-onestep2',
        'hz_top': 'loop-hzstep', 'hz_ctrl': 'loop-hzstep', 'hz_bot': 'loop-hzstep'}
TOKENIZER_FILES = ['tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt', 'special_tokens_map.json',
                   'added_tokens.json', 'chat_template.jinja', 'generation_config.json']
DELTA = {}          # param name -> bf16 update, read by the hooks while ACTIVE[0]
ACTIVE = [False]


def no_decay(name):
    return 'norm' in name   # input_layernorm, post_attention_layernorm, q_norm, k_norm, model.norm


# ----------------------------------------------------------------------------------------------- model and rows
def load_model():
    from transformers import AutoModelForCausalLM
    import transformers.integrations.sdpa_attention as SA
    # repeat kv heads instead of enable_gqa, so the memory-efficient kernel (needed with an explicit mask when the
    # prompt KV is cached) accepts the inputs; identical maths.
    if hasattr(SA, 'use_gqa_in_sdpa'):
        SA.use_gqa_in_sdpa = lambda *a, **k: False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    path = ROOT / get(run_path('assets') / 'result.json')['model_path']
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True,
                                                 attn_implementation='sdpa').cuda()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    return model, path


EMPTY_THINK = [151667, 271, 151668, 271]   # '<think>\n\n</think>\n\n', supervised at the start of every assistant turn


def row_loader():
    """LLaMA-Factory's training sequence of a row (template qwen3 / qwen3_nothink, cutoff 32768): every kept
    (source, target) pair is source[:s] + (EMPTY_THINK + target)[:t] with the target part supervised, s and t from the
    upstream infer_seqlen truncation (scripts/lf_truncation_plan.py simulate; token-for-token equal to the real
    SupervisedDatasetProcessor on 69 sampled rows, runs/trajectory-index-32k/truncation-verify.json).  The LoRIF index
    rendering omits EMPTY_THINK; there the token after each turn's '<think>' carries a coherent format-mismatch loss
    (mean 2.4 nats vs 0.43), which made the index-rendering batch gradient disagree with the LLaMA-Factory step."""
    import lf_truncation_plan as LT
    rows = Rows()
    spans = defaultdict(list)
    for t in rows.turns:
        spans[t['row']].append((t['start'], t['end']))

    def row_input(r):
        ids = rows.table['ids'][r].as_py()
        pairs = LT.pairs_of(sorted(spans[r]), len(ids))
        seq, tgt = [], []
        for k, s, t in LT.simulate(pairs):
            a, _, b, n = pairs[k]
            seq += ids[a:a + s]
            if t:
                tgt.append((len(seq), len(seq) + t))
                seq += (EMPTY_THINK + ids[b:b + n])[:t]
        assert len(seq) <= LT.CUT and tgt and tgt[0][0] > 0
        return seq, tgt
    return row_input


def arm_rows(arm):
    return get(run_path(ARMS[arm]) / 'plan.json')['conditions'][arm]


def lf_record(arm):
    d = get(run_path(ARMS[arm]) / f'train-{arm}.json')
    h = d['log_history'][0]
    return {'loss': h['loss'], 'grad_norm': h['grad_norm'], 'ckpt': str(run_path(ARMS[arm]) / 'ckpt' / arm)}


def batch_gradient(model, rows, row_input):
    """fp32 sum over rows of bf16 per-row gradients of sum_t CE / N (N = all target tokens of the batch)."""
    inputs = [row_input(r) for r in rows]
    N = sum(b - a for _, sp in inputs for a, b in sp)
    params = dict(model.named_parameters())
    acc = {n: torch.zeros(p.shape, dtype=torch.float32, device='cuda') for n, p in params.items()}
    W = model.lm_head.weight
    model.train()
    loss_sum, t0 = 0.0, time.time()
    for k, (ids, sp) in enumerate(inputs):
        x = torch.tensor(ids, device='cuda', dtype=torch.long)[None]
        pos = torch.cat([torch.arange(a, b) for a, b in sp]).cuda()
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            h = model.model(input_ids=x, use_cache=False).last_hidden_state
            hl = h.detach().requires_grad_(True)
            gh = torch.zeros_like(hl)
            for c in range(0, len(pos), 2048):
                pp = pos[c:c + 2048]
                loss = F.cross_entropy(model.lm_head(hl[0, pp - 1]).float(), x[0, pp], reduction='sum') / N
                gW, ghl = torch.autograd.grad(loss, [W, hl])
                acc['lm_head.weight'] += gW.float()
                gh += ghl
                loss_sum += float(loss)
            h.backward(gh)
        for n, p in params.items():
            if p.grad is not None:
                acc[n] += p.grad.float()
                p.grad = None
        del h, hl, gh
        if k % 16 == 0:
            print('GRAD', k, len(ids), round(time.time() - t0), flush=True)
    model.eval()
    return acc, loss_sum, N


# ----------------------------------------------------------------------------------------------- held-out readouts
def heldout():
    _, h = sequences()
    by = defaultdict(list)
    for s in h:
        comp = s['completion']
        T = min(close_index(comp), WIN - 1)
        win = [t for t in range(5, T + 1) if comp[t - 1] == DOT]
        by[s['id'].split('/')[0]].append({'id': s['id'], 'prompt': s['prompt'], 'comp': comp, 'T': T, 'win': win})
    for c, ss in by.items():
        assert len({tuple(s['prompt']) for s in ss}) == 1, c
    return by


def h4_of(lse, by):
    per = {c: float(np.mean([lse[s['id']] for s in ss if s['win']])) for c, ss in by.items() if any(s['win'] for s in ss)}
    return float(np.mean(list(per.values()))), per


@torch.no_grad()
def readout(model, by, base_tok=None):
    """H4 (and per-sample lse), per-sample token log-probs, M vs base_tok."""
    from transformers import DynamicCache
    model.eval()
    lse, tok, M = {}, {}, {}
    for c, ss in by.items():
        P = len(ss[0]['prompt'])
        cache = DynamicCache()
        model.model(input_ids=torch.tensor(ss[0]['prompt'], device='cuda')[None], past_key_values=cache, use_cache=True)
        for s in ss:
            T, comp = s['T'], s['comp']
            if T < 5:
                continue
            h = model.model(input_ids=torch.tensor(comp[:T], device='cuda')[None], past_key_values=cache,
                            use_cache=True).last_hidden_state[0]
            cache.crop(P)
            tgt = torch.tensor(comp[5:T + 1], device='cuda')
            e, lp = [], []
            for a in range(4, T, 2048):                     # hidden row r predicts completion[r + 1]
                b = min(T, a + 2048)
                ls = torch.log_softmax(model.lm_head(h[a:b]).float(), -1)
                e.append(ls[:, ENDTHINK].double())
                lp.append(ls.gather(1, tgt[a - 4:b - 4, None])[:, 0].double())
            e, lp = torch.cat(e), torch.cat(lp)            # index t - 5
            if s['win']:
                lse[s['id']] = float(torch.logsumexp(e[torch.tensor(s['win'], device='cuda') - 5], 0))
            tok[s['id']] = lp.cpu().numpy()
            if base_tok is not None:
                M[s['id']] = float(np.abs(tok[s['id']] - base_tok[s['id']]).mean())
            del h
        del cache
    H4, per = h4_of(lse, by)
    out = {'H4': H4, 'H4_ctx': per, 'lse': lse}
    if base_tok is not None:
        out['M'] = float(np.mean(list(M.values())))
        out['M_samples'] = M
    return out, tok


def grad_h4(model, by):
    """fp32 gradient of H4 at the current weights (plain forward/backward per sample, flash, checkpointing)."""
    params = dict(model.named_parameters())
    acc = {n: torch.zeros(p.shape, dtype=torch.float32, device='cuda') for n, p in params.items()}
    ctxs = [c for c, ss in by.items() if any(s['win'] for s in ss)]
    model.train()
    val, t0 = 0.0, time.time()
    for i, c in enumerate(ctxs):
        ss = [s for s in by[c] if s['win']]
        w = 1.0 / (len(ctxs) * len(ss))
        for s in ss:
            P = len(s['prompt'])
            x = torch.tensor(s['prompt'] + s['comp'][:s['T']], device='cuda')[None]
            win = torch.tensor(s['win'], device='cuda')
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                h = model.model(input_ids=x, use_cache=False).last_hidden_state[0]
                e = torch.log_softmax(model.lm_head(h[P + win - 1]).float(), -1)[:, ENDTHINK]
                loss = w * torch.logsumexp(e, 0)
                loss.backward()
            val += float(loss)
            for n, p in params.items():
                if p.grad is not None:
                    acc[n] += p.grad.float()
                    p.grad = None
        print('GH4', i, len(ctxs), round(time.time() - t0), flush=True)
    model.eval()
    return acc, val


# ----------------------------------------------------------------------------------------------- exact weights
EMB = 'model.embed_tokens.weight'
MM = {}


def mm32(x, w):
    """x @ w^T for bf16 x, w with fp32 output (products exact, fp32 accumulation, no output rounding)."""
    x2 = x.reshape(-1, x.shape[-1])
    if MM['mode'] == 'mm_out_dtype':
        y = torch.mm(x2, w.t(), out_dtype=torch.float32)
    else:
        y = torch.mm(x2.float(), w.t().float())      # TF32: bf16 values are exact in TF32
    return y.reshape(*x.shape[:-1], w.shape[0])


def install_exact(model):
    """Exact-weight forward: with DELTA active, Linear = bf16(fp32(x W^T) + fp32(x D^T)) and RMSNorm =
    bf16((w + D) * xhat_bf16), i.e. the deployed arithmetic of weights W + D with a single output rounding.  (Adding
    x D^T to an already-rounded bf16 output would silently drop every contribution below half an ulp.)  The embedding
    output is the weight row itself in a bf16 residual stream, so its update is applied as bf16(W + D)."""
    a = torch.randn(256, 512, device='cuda').to(torch.bfloat16)
    b = torch.randn(128, 512, device='cuda').to(torch.bfloat16)
    ref = a.double() @ b.double().t()
    try:
        y = torch.mm(a, b.t(), out_dtype=torch.float32)
        MM['mode'] = 'mm_out_dtype'
    except (TypeError, RuntimeError) as e:
        MM['mm_out_dtype_error'] = repr(e)[:200]
        torch.backends.cuda.matmul.allow_tf32 = True
        y = a.float() @ b.float().t()
        MM['mode'] = 'tf32_exact_inputs'
    MM['probe_max_rel_err'] = float((y.double() - ref).abs().max() / ref.abs().max())
    assert y.dtype == torch.float32 and MM['probe_max_rel_err'] < 1e-5, MM
    covered = {EMB}
    for mname, mod in model.named_modules():
        wname = f'{mname}.weight'
        if isinstance(mod, torch.nn.Linear):
            assert mod.bias is None, mname

            def fwd(x, mod=mod, wname=wname):
                if ACTIVE[0]:
                    return (mm32(x, mod.weight) + mm32(x, DELTA[wname])).to(x.dtype)
                return F.linear(x, mod.weight)
        elif type(mod).__name__.endswith('RMSNorm'):
            def fwd(hidden_states, mod=mod, wname=wname, orig=mod.forward):
                if not ACTIVE[0]:
                    return orig(hidden_states)
                dt = hidden_states.dtype
                hs = hidden_states.float()
                hs = hs * torch.rsqrt(hs.pow(2).mean(-1, keepdim=True) + mod.variance_epsilon)
                return ((mod.weight.float() + DELTA[wname].float()) * hs.to(dt).float()).to(dt)
        else:
            continue
        mod.forward = fwd
        covered.add(wname)
    names = {n for n, _ in model.named_parameters()}
    assert covered == names, (sorted(names - covered)[:5], sorted(covered - names)[:5])
    return dict(MM)


def with_exact(model, by, base_tok, base, deltas):
    """Readout with exact weights base + deltas (deltas: fp32 or bf16 per parameter)."""
    params = dict(model.named_parameters())
    DELTA.clear()
    DELTA.update({n: d.to(torch.bfloat16) for n, d in deltas.items() if n != EMB})
    with torch.no_grad():
        params[EMB].data.copy_((base[EMB].float() + deltas[EMB].float()).to(torch.bfloat16))
    ACTIVE[0] = True
    try:
        return readout(model, by, base_tok)[0]
    finally:
        ACTIVE[0] = False
        DELTA.clear()
        with torch.no_grad():
            params[EMB].data.copy_(base[EMB])


def with_weights(model, by, base_tok, base, new_bf16):
    params = dict(model.named_parameters())
    with torch.no_grad():
        for n, v in new_bf16.items():
            params[n].data.copy_(v)
    try:
        return readout(model, by, base_tok)[0]
    finally:
        with torch.no_grad():
            for n in new_bf16:
                params[n].data.copy_(base[n])


# ----------------------------------------------------------------------------------------------- measure
def adam_exact(n, g, theta32):
    d = -LR * g / (g.abs() + EPS)
    return d if no_decay(n) else d - LR * WD * theta32


def saved_tensors(ckpt):
    from safetensors import safe_open
    idx = get(Path(ckpt) / 'model.safetensors.index.json')['weight_map']
    by_file = defaultdict(list)
    for n, f in idx.items():
        by_file[f].append(n)
    out = {}
    for f, names in by_file.items():
        with safe_open(str(Path(ckpt) / f), 'pt', device='cuda') as fh:
            for n in names:
                out[n] = fh.get_tensor(n)
    return out


def bf(x):
    return x.to(torch.bfloat16).float()


def stats(g, gH, base, applied, intended):
    """Per update (the delta the model actually sees): norm, <g, .> (first-order change of the arm's training loss),
    lin = <grad H4, .>, fraction of weights changed, cosine with the intended exact update."""
    z = lambda: torch.zeros((), dtype=torch.float64, device='cuda')  # noqa: E731
    dd, ee, de, gd, ld, nz = z(), z(), z(), z(), z(), z()
    numel = 0
    for n in base:
        th = base[n].float()
        d, e = applied(n, th), intended(n, th)
        dd += (d.double() * d).sum()
        ee += (e.double() * e).sum()
        de += (d.double() * e).sum()
        gd += (g[n].double() * d).sum()
        ld += (gH[n].double() * d).sum()
        nz += (d != 0).sum()
        numel += th.numel()
        del th, d, e
    dd, ee, de = float(dd), float(ee), float(de)
    return {'norm': dd ** .5, 'norm_intended': ee ** .5, 'cos_vs_intended': de / max((dd * ee) ** .5, 1e-300),
            'train_loss_1st': float(gd), 'lin': float(ld), 'frac_changed': float(nz) / numel}


def variant_names(etas):
    return ['A_LF', 'A_round', 'A_exact'] + [f'S_{k}_{e:g}' for e in etas for k in ['round', 'exact']]


def measure(arms):
    identity = require_cuda_profile('trajectory-b300')
    smoke = bool(os.environ.get('SMOKE'))     # code-path test: 4 rows, 2 contexts, one eta, output under smoke/
    dest = run_path(RUN) / 'smoke' if smoke else run_path(RUN)
    etas = [1] if smoke else ETAS
    (dest / 'arms').mkdir(parents=True, exist_ok=True)
    (dest / 'jobs').mkdir(parents=True, exist_ok=True)
    host = os.uname().nodename
    job = {'host': host, 'gpu': identity['gpu_name'], 'torch': torch.__version__, 'arms': arms, 'started_at': now()}
    if not smoke:
        state(RUN, 'running', 'grad_h4', host=host, arms=arms)
    model, path = load_model()
    job['exact_matmul'] = install_exact(model)
    params = dict(model.named_parameters())
    base = {n: p.detach().clone() for n, p in params.items()}
    by = heldout()
    if smoke:
        by = {c: by[c] for c in list(by)[:2]}
    t0 = time.time()
    R0, base_tok = readout(model, by)
    job['base'] = {'H4': R0['H4'], 'H4_ctx': R0['H4_ctx'], 'seconds_readout': round(time.time() - t0)}
    # the cached-prefix scorer vs the per-sample full forward of runs/loop-hazard (models/base.npz)
    z = np.load(run_path('loop-hazard') / 'models' / 'base.npz')
    ref = {}
    for i, (kind, sid) in enumerate(zip(z['kind'], z['ids'])):
        if str(kind) != 'h':
            continue
        ee, dd = z['e'][z['offsets'][i]:z['offsets'][i + 1]].astype(np.float64), z['dot'][z['offsets'][i]:z['offsets'][i + 1]]
        t = np.arange(5, 5 + len(ee))
        w = dd & (t < WIN)
        if w.any():
            ref[str(sid)] = float(np.log(np.exp(ee[w] - ee[w].max()).sum()) + ee[w].max())
    common_ids = sorted(set(ref) & set(R0['lse']))
    diff = np.array([R0['lse'][k] - ref[k] for k in common_ids])
    job['check_vs_loop_hazard'] = {'samples': len(common_ids), 'of_ref': len(ref), 'of_new': len(R0['lse']),
                                   'mean_abs_diff': float(np.abs(diff).mean()), 'max_abs_diff': float(np.abs(diff).max()),
                                   'H4_ref': h4_of({k: ref[k] for k in common_ids}, by)[0], 'H4_new': R0['H4']}
    print('CHECK_CACHE', job['check_vs_loop_hazard'], flush=True)
    t0 = time.time()
    gH, h4_val = grad_h4(model, by)
    job['grad_h4'] = {'H4_value_gradpath': h4_val, 'norm': float(sum(float((v * v).sum()) for v in gH.values())) ** .5,
                      'seconds': round(time.time() - t0)}
    print('GH4_DONE', job['grad_h4'], flush=True)
    put(dest / 'jobs' / f'{host}.json', job)
    row_input = row_loader()
    first = True
    for arm in arms:
        f = dest / 'arms' / f'{arm}.json'
        old = get(f) if f.exists() else None
        todo = [v for v in variant_names(etas) if old is None or v not in old['variants']]
        if not todo:
            print('SKIP', arm, flush=True)
            continue
        if not smoke:
            state(RUN, 'running', f'arm:{arm}', host=host)
        rows = arm_rows(arm)[:4] if smoke else arm_rows(arm)
        lf = lf_record(arm)
        t0 = time.time()
        g, loss, N = batch_gradient(model, rows, row_input)
        gnorm = float(sum(float((v * v).sum()) for v in g.values())) ** .5
        rec = {'arm': arm, 'host': host, 'source': ARMS[arm], 'rows': len(rows), 'target_tokens': N, 'loss': loss,
               'grad_norm': gnorm, 'lf': lf, 'loss_rel_diff': abs(loss - lf['loss']) / lf['loss'],
               'grad_norm_rel_diff': abs(gnorm - lf['grad_norm']) / lf['grad_norm'],
               'g_dot_gradH4': float(sum(float((g[n].double() * gH[n]).sum()) for n in g)), 'seconds_grad': round(time.time() - t0)}
        if old is not None:
            rec['recomputed_grad_norm_rel_diff_vs_first'] = abs(gnorm - old['grad_norm']) / old['grad_norm']
        print('ARM', arm, {k: rec[k] for k in ['loss', 'grad_norm', 'lf', 'g_dot_gradH4', 'seconds_grad']}, flush=True)
        A = lambda n, th: adam_exact(n, g[n], th)  # noqa: E731
        V, per_sample = ({**old['variants']} if old else {}), {}

        def run(name, st, result):
            V[name] = {**st, 'H4': result['H4'], 'dH4': result['H4'] - R0['H4'], 'H4_ctx': result['H4_ctx'], 'M': result['M']}
            per_sample[name] = result
            print('VAR', arm, name, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in V[name].items() if k != 'H4_ctx'},
                  round(time.time() - t0), flush=True)

        t0 = time.time()
        if 'A_LF' in todo:
            saved = saved_tensors(lf['ckpt'])
            assert set(saved) == set(base), 'saved checkpoint names differ'
            cnt = defaultdict(float)
            for n in base:          # Adam reproduction: bf16(theta + A) vs the LLaMA-Factory checkpoint
                th = base[n].float()
                rep = (th + A(n, th)).to(torch.bfloat16)
                sv = saved[n]
                ch_s, ch_r = sv != base[n], rep != base[n]
                cnt['numel'] += th.numel()
                cnt['saved_changed'] += float(ch_s.sum())
                cnt['repro_changed'] += float(ch_r.sum())
                cnt['union'] += float((ch_s | ch_r).sum())
                cnt['union_equal'] += float(((ch_s | ch_r) & (rep == sv)).sum())
                cnt['saved_changed_sign_ok'] += float((ch_s & (torch.sign(sv.float() - th) == -torch.sign(g[n]))).sum())
                del th, rep
            rec['adam_repro'] = {'frac_saved_changed': cnt['saved_changed'] / cnt['numel'], 'frac_repro_changed': cnt['repro_changed'] / cnt['numel'],
                                 'equal_on_union_of_changed': cnt['union_equal'] / max(cnt['union'], 1),
                                 'saved_changed_sign_matches_minus_g': cnt['saved_changed_sign_ok'] / max(cnt['saved_changed'], 1)}
            print('ADAM_REPRO', arm, rec['adam_repro'], flush=True)
            run('A_LF', stats(g, gH, base, lambda n, th: saved[n].float() - th, A), with_weights(model, by, base_tok, base, saved))
            del saved
            torch.cuda.empty_cache()
        elif old is not None:
            rec['adam_repro'] = old['adam_repro']
        if 'A_round' in todo:
            run('A_round', stats(g, gH, base, lambda n, th: bf(th + A(n, th)) - th, A),
                with_weights(model, by, base_tok, base, {n: (base[n].float() + A(n, base[n].float())).to(torch.bfloat16) for n in base}))
        if 'A_exact' in todo:
            app = lambda n, th: (bf(th + A(n, th)) - th) if n == EMB else bf(A(n, th))  # noqa: E731
            run('A_exact', stats(g, gH, base, app, A),
                with_exact(model, by, base_tok, base, {n: A(n, base[n].float()) for n in base}))
        if first and 'A_exact' in todo:   # checks on the first arm of the job
            first = False
            # (i) the exact path with an exactly representable update reproduces the weights path
            run('chk_A_round_via_exact', stats(g, gH, base, lambda n, th: bf(th + A(n, th)) - th, A),
                with_exact(model, by, base_tok, base, {n: bf(base[n].float() + A(n, base[n].float())) - base[n].float() for n in base}))
            # (ii) central differences of H4 along the Adam and SGD(eta=1) directions at 1/10 of the step vs lin
            for tag, fn in [('A', lambda n, th: A(n, th)), ('S1', lambda n, th: -1.0 * g[n])]:
                for sgn in [1, -1]:
                    app = lambda n, th, fn=fn, sgn=sgn: (bf(th + 0.1 * sgn * fn(n, th)) - th) if n == EMB else bf(0.1 * sgn * fn(n, th))  # noqa: E731
                    run(f'chk_fd_{tag}_{"p" if sgn > 0 else "m"}', stats(g, gH, base, app, fn),
                        with_exact(model, by, base_tok, base, {n: 0.1 * sgn * fn(n, base[n].float()) for n in base}))
        for eta in etas:
            S = lambda n, th, eta=eta: -eta * g[n]  # noqa: E731
            if f'S_round_{eta:g}' in todo:
                run(f'S_round_{eta:g}', stats(g, gH, base, lambda n, th: bf(th + S(n, th)) - th, S),
                    with_weights(model, by, base_tok, base, {n: (base[n].float() - eta * g[n]).to(torch.bfloat16) for n in base}))
            if f'S_exact_{eta:g}' in todo:
                app = lambda n, th, S=S: (bf(th + S(n, th)) - th) if n == EMB else bf(S(n, th))  # noqa: E731
                run(f'S_exact_{eta:g}', stats(g, gH, base, app, S),
                    with_exact(model, by, base_tok, base, {n: -eta * g[n] for n in base}))
        rec.update({'at': now(), 'etas': sorted(set(etas) | set(old['etas'] if old else [])), 'smoke': smoke, 'base_H4': R0['H4'],
                    'variants': V, 'seconds_variants': round(time.time() - t0)})
        ids = sorted(R0['lse'])
        arrays = dict(np.load(dest / 'arms' / f'{arm}.npz')) if (old and (dest / 'arms' / f'{arm}.npz').exists()) else {}
        arrays.update(ids=np.array(ids), base_lse=np.array([R0['lse'][k] for k in ids]))
        arrays.update({f'lse__{v}': np.array([r['lse'][k] for k in ids]) for v, r in per_sample.items()})
        arrays.update({f'M__{v}': np.array([r['M_samples'].get(k, np.nan) for k in ids]) for v, r in per_sample.items()})
        np.savez(dest / 'arms' / f'{arm}.partial.npz', **arrays)
        os.replace(dest / 'arms' / f'{arm}.partial.npz', dest / 'arms' / f'{arm}.npz')
        put(f, rec)
        del g
        torch.cuda.empty_cache()
    job['finished_at'] = now()
    put(dest / 'jobs' / f'{host}.json', job)
    print('JOB_DONE', host, arms, flush=True)


# ----------------------------------------------------------------------------------------------- build (phase 2)
def build(arm, eta, outdir):
    require_cuda_profile('trajectory-b300')
    outdir = Path(outdir)
    dest = run_path(EVAL_RUN) / 'builds'
    dest.mkdir(parents=True, exist_ok=True)
    model, path = load_model()
    row_input = row_loader()
    g, loss, N = batch_gradient(model, arm_rows(arm), row_input)
    gnorm = float(sum(float((v * v).sum()) for v in g.values())) ** .5
    changed, numel = 0, 0
    with torch.no_grad():
        for n, p in model.named_parameters():
            new = (p.float() - eta * g[n]).to(torch.bfloat16)
            changed += int((new != p.data).sum())
            numel += p.numel()
            p.data.copy_(new)
    del g
    torch.cuda.empty_cache()
    model.config.use_cache = True
    if outdir.exists():
        shutil.rmtree(outdir)
    model.save_pretrained(outdir, safe_serialization=True, max_shard_size='5GB')
    for f in TOKENIZER_FILES:
        if (path / f).exists():
            shutil.copy(path / f, outdir / f)
    measured = get(run_path(RUN) / 'arms' / f'{arm}.json')
    rec = {'at': now(), 'arm': arm, 'eta': eta, 'outdir': str(outdir), 'host': os.uname().nodename, 'loss': loss,
           'grad_norm': gnorm, 'target_tokens': N, 'frac_changed': changed / numel,
           'measure_loss': measured['loss'], 'measure_grad_norm': measured['grad_norm'],
           'grad_norm_rel_diff_vs_measure': abs(gnorm - measured['grad_norm']) / measured['grad_norm'],
           'measure_frac_changed': measured['variants'][f'S_round_{eta:g}']['frac_changed']}
    put(dest / f'{arm}.json', rec)
    print('BUILT', rec, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'measure':
        measure(sys.argv[2].split(','))
    elif sys.argv[1] == 'build':
        build(sys.argv[2], float(sys.argv[3]), sys.argv[4])
    else:
        raise SystemExit(__doc__)
