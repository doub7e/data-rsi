"""How much of the first Adam step is fixed by kernel numerics (V2 of runs/sgd-adam-step; B300, vLLM image).

    sgd_adam_v2_numerics.py <arm>   -> runs/sgd-adam-step/v2-diag/numerics-<arm>.json

Found by scripts/sgd_adam_v2_diag.py (top): the DeepSpeed bf16 reduce/accumulate changes the reproduced step on only
~1% of its changed weights and does not move it toward the saved checkpoint (73.8% equal on the union of changed weights
either way), while LLaMA-Factory reproduces itself across seeds (top vs top_s2: 98.0%).  Sign mismatch with the saved
step falls from 42% to 0.1% as the rows' gradients cancel less (rho = |sum_r G_r| / sqrt(sum_r G_r^2)).
Hypothesis: each row's gradient is itself a sum over ~10^4 tokens; bf16-level differences between implementations
(attention kernel, cuBLAS reduced-precision split-K reductions in the weight-gradient GEMMs, fused kernels) decide the
sign wherever the tokens cancel, so two correct bf16 implementations disagree there and neither is "the" step.
Test: the same 128-row batch gradient (sgd_adam_step.batch_gradient arithmetic, fp32 sum of per-row gradients) on
every STRIDE-th weight, under
  flash          SDPA flash attention, bf16 GEMMs with reduced-precision reductions allowed (= the measured g)
  flash_repeat   the same again (run-to-run determinism)
  flash_fullred  allow_bf16_reduced_precision_reduction = False
  efficient      SDPA memory-efficient attention
  cudnn          SDPA cuDNN attention (skipped with the error recorded if unavailable)
  fp32           weights upcast (same values), fp32 activations and GEMMs without TF32, memory-efficient attention:
                 the reference that no bf16 implementation is closer to by construction
each -> predicted Adam weights bf16(theta + A(g)); pairwise agreement (equal on union of changed weights, sign agreement
where both changed), the saved checkpoint and its seed replicate included, by cancellation bin, by |g| / rms(g) bin
within each tensor, and by module type.
"""
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sgd_adam_step as S  # noqa: E402
from attribution_compat import require_cuda_profile  # noqa: E402
from common import get, now, put, run_path  # noqa: E402
from sgd_adam_v2_diag import RHO_EDGES, STRIDE, TWIN, compare, predicted, saved_sample  # noqa: E402

MAG_EDGES = [0, 0.03, 0.1, 0.3, 1, 3, 1e9]
VARIANTS = ['flash', 'flash_repeat', 'flash_fullred', 'efficient', 'cudnn', 'fp32']


def module_type(n):
    if 'embed_tokens' in n:
        return 'embed'
    if n.startswith('lm_head'):
        return 'lm_head'
    if n == 'model.norm.weight':
        return 'final_norm'
    return n.split('.')[-2]          # q_proj ... down_proj, q_norm, k_norm, input_layernorm, post_attention_layernorm


def layer_bin(n):
    p = n.split('.')
    return f'L{int(p[2]) // 9 * 9:02d}-{int(p[2]) // 9 * 9 + 8:02d}' if len(p) > 3 and p[1] == 'layers' else 'other'


def batch_grad_sample(model, inputs, N, idx, names, backend, dtype):
    params = dict(model.named_parameters())
    K = sum(len(idx[n]) for n in names)
    g = torch.zeros(K, dtype=torch.float32, device='cuda')
    sq = torch.zeros(K, dtype=torch.float32, device='cuda')
    W = model.lm_head.weight
    model.train()
    t0 = time.time()
    loss_sum = 0.0
    for k, (ids, sp) in enumerate(inputs):
        x = torch.tensor(ids, device='cuda', dtype=torch.long)[None]
        pos = torch.cat([torch.arange(a, b) for a, b in sp]).cuda()
        gW = torch.zeros(W.shape, dtype=torch.float32, device='cuda')
        with sdpa_kernel(backend):
            h = model.model(input_ids=x, use_cache=False).last_hidden_state
            hl = h.detach().requires_grad_(True)
            gh = torch.zeros_like(hl)
            for c in range(0, len(pos), 2048):
                pp = pos[c:c + 2048]
                loss = F.cross_entropy(model.lm_head(hl[0, pp - 1]).float(), x[0, pp], reduction='sum') / N
                gw, ghl = torch.autograd.grad(loss, [W, hl])
                gW += gw.float()
                gh += ghl
                loss_sum += float(loss)
            h.backward(gh)
        off = 0
        for n in names:
            m = len(idx[n])
            gr = gW if n == 'lm_head.weight' else params[n].grad
            if gr is not None:
                v = gr.reshape(-1)[idx[n]].float()
                g[off:off + m] += v
                sq[off:off + m] += v * v
            off += m
        for p in params.values():
            p.grad = None
        del h, hl, gh, gW
        if k % 32 == 0:
            print('GRAD', dtype, backend, k, len(ids), round(time.time() - t0), flush=True)
    model.eval()
    return g, sq, loss_sum, round(time.time() - t0)


def binned(keys, x, y, base, label_of):
    """sign mismatch of the applied update, x vs y, on elements changed in x, per bin key"""
    sx, sy = torch.sign(x.float() - base.float()), torch.sign(y.float() - base.float())
    ch = x != base
    out = {}
    for b in torch.unique(keys).tolist():
        m = ch & (keys == b)
        n = int(m.sum())
        out[label_of(int(b))] = {'n_changed': n, 'sign_mismatch': float((m & (sx != sy)).sum()) / max(n, 1),
                            'equal_on_union': float(((x == y) & (keys == b) & ((x != base) | (y != base))).sum())
                            / max(float(((keys == b) & ((x != base) | (y != base))).sum()), 1)}
    return out


def main(arm):
    identity = require_cuda_profile('trajectory-b300')
    dest = run_path(S.RUN) / 'v2-diag'
    model, _ = S.load_model()
    params = dict(model.named_parameters())
    names = list(params)
    idx = {n: torch.arange(0, p.numel(), STRIDE, device='cuda') for n, p in params.items()}
    base = torch.cat([params[n].detach().reshape(-1)[idx[n]] for n in names])
    th = base.float()
    decay = torch.cat([torch.full((len(idx[n]),), 0.0 if S.no_decay(n) else 1.0, device='cuda') for n in names])
    types = sorted({module_type(n) for n in names})
    lbins = sorted({layer_bin(n) for n in names})
    tkey = torch.cat([torch.full((len(idx[n]),), types.index(module_type(n)), dtype=torch.long, device='cuda') for n in names])
    lkey = torch.cat([torch.full((len(idx[n]),), lbins.index(layer_bin(n)), dtype=torch.long, device='cuda') for n in names])
    seg = [(n, len(idx[n])) for n in names]
    rows = [json.loads(x)['row'] for x in open(run_path(S.ARMS[arm]) / 'data' / arm / 'train.jsonl')]
    assert sorted(rows) == sorted(S.arm_rows(arm)), arm
    row_input = S.row_loader()
    inputs = [row_input(r) for r in rows]
    N = sum(b - a for _, sp in inputs for a, b in sp)
    rec = {'arm': arm, 'host': os.uname().nodename, 'gpu': identity['gpu_name'], 'torch': torch.__version__,
           'stride': STRIDE, 'sample_size': base.numel(), 'target_tokens': N, 'lf': S.lf_record(arm), 'variants': {}}
    grads, sq_ref = {}, None
    for v in VARIANTS:
        backend = {'efficient': SDPBackend.EFFICIENT_ATTENTION, 'cudnn': SDPBackend.CUDNN_ATTENTION,
                   'fp32': SDPBackend.EFFICIENT_ATTENTION}.get(v, SDPBackend.FLASH_ATTENTION)
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = v != 'flash_fullred'
        if v == 'fp32':
            model.to(torch.float32)
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            g, sq, loss, sec = batch_grad_sample(model, inputs, N, idx, names, backend, v)
        except Exception as e:  # noqa: BLE001  (a kernel this build lacks: recorded, not fatal)
            rec['variants'][v] = {'error': f'{type(e).__name__}: {str(e)[:500]}'}
            print('VARIANT_FAILED', v, rec['variants'][v], flush=True)
            for p in params.values():
                p.grad = None
            torch.cuda.empty_cache()
            continue
        grads[v] = g
        if v == 'flash':
            sq_ref = sq
        rec['variants'][v] = {'loss': loss, 'seconds': sec, 'norm_sample': float(g.double().norm())}
        print('VARIANT', v, rec['variants'][v], flush=True)
        del sq
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    ref = grads['fp32'] if 'fp32' in grads else grads['flash']
    for v, g in grads.items():
        rec['variants'][v]['cos_vs_ref'] = float((g.double() * ref).sum()) / (float(g.double().norm()) * float(ref.double().norm()))
        rec['variants'][v]['cos_vs_flash'] = float((g.double() * grads['flash']).sum()) / (float(g.double().norm()) * float(grads['flash'].double().norm()))
        rec['variants'][v]['norm_ratio_vs_flash'] = float(g.double().norm()) / float(grads['flash'].double().norm())
    rec['reference'] = 'fp32' if 'fp32' in grads else 'flash'
    Wt = {v: predicted(g, th, decay) for v, g in grads.items()}
    Wt['saved'] = saved_sample(rec['lf']['ckpt'], names, idx)
    if arm in TWIN:
        Wt['saved_twin'] = saved_sample(str(Path(rec['lf']['ckpt']).parent / TWIN[arm]), names, idx)
    keys = list(Wt)
    rec['pairs'] = {f'{a}|{b}': compare(Wt[a], Wt[b], base) for i, a in enumerate(keys) for b in keys[i + 1:]}
    # bins: cancellation across rows (flash), |g| / rms(g) within each tensor (reference), module type, layer
    rho = grads['flash'].abs() / sq_ref.sqrt().clamp_min(1e-30)
    rbin = torch.bucketize(rho, torch.tensor(RHO_EDGES[1:-1], device='cuda'))
    rel = torch.empty_like(ref)
    off = 0
    for n, m in seg:
        r = ref[off:off + m]
        rel[off:off + m] = r.abs() / r.pow(2).mean().sqrt().clamp_min(1e-30)
        off += m
    mbin = torch.bucketize(rel, torch.tensor(MAG_EDGES[1:-1], device='cuda'))
    rname = lambda b: f'{RHO_EDGES[b]}-{RHO_EDGES[b + 1]}'  # noqa: E731
    mname = lambda b: f'{MAG_EDGES[b]}-{MAG_EDGES[b + 1]}'  # noqa: E731
    focus = [(a, b) for a, b in [('saved', 'flash'), ('saved', rec['reference']), ('flash', rec['reference']),
                                 ('efficient', 'flash'), ('flash_fullred', 'flash'), ('cudnn', 'flash'),
                                 ('flash_repeat', 'flash'), ('saved', 'saved_twin')] if a in Wt and b in Wt and a != b]
    rec['by_rho'] = {f'{a}|{b}': binned(rbin, Wt[a], Wt[b], base, rname) for a, b in focus}
    rec['by_rel_mag'] = {f'{a}|{b}': binned(mbin, Wt[a], Wt[b], base, mname) for a, b in focus}
    rec['by_module'] = {f'{a}|{b}': binned(tkey, Wt[a], Wt[b], base, lambda b: types[b]) for a, b in focus}
    rec['by_layer'] = {f'{a}|{b}': binned(lkey, Wt[a], Wt[b], base, lambda b: lbins[b]) for a, b in focus}
    rec['at'] = now()
    put(dest / f'numerics-{arm}.json', rec)
    print('NUMERICS', arm, json.dumps({'variants': rec['variants'], 'pairs': rec['pairs']}), flush=True)
    print('JOB_DONE', arm, flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
