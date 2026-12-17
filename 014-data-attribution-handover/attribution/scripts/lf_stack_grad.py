"""Batch gradient of the one-step arms on LLaMA-Factory's own model stack, without DeepSpeed (H200, SFT image).

    lf_stack_grad.py <arm>[,<arm>...] <variant>[,<variant>...]
        -> runs/sgd-adam-step/v2-diag/lfstack/<arm>-<variant>.json (+ .npy: the gradient on every STRIDE-th weight)

Why: scripts/sgd_adam_step.py reproduces the token-mean loss of every arm to 0.1% but not LLaMA-Factory's logged
grad_norm on some arms (ctrl_a: 0.1338 vs 0.1641, hz_top: 0.1669 vs 0.1792; random, top, hz_ctrl within 2%), and its
predicted first Adam step matches the saved checkpoints on only ~73% of changed weights, while two LLaMA-Factory runs
of the same rows with different seeds match each other at 98% and DeepSpeed's bf16 reduce/accumulate moves the step
by only ~1% (runs/sgd-adam-step/v2-diag/<arm>.json).  This job takes DeepSpeed out and swaps the model stack:
  lf          llamafactory.model.load_model with the arm's config (attn fa2, Liger kernels incl. fused linear CE,
              LLaMA-Factory gradient checkpointing; pure_bf16 so the weights stay bf16 as under ZeRO-3), loss from the
              model's own forward with num_items_in_batch = all target tokens of the batch
  lf_noliger  the same with enable_liger_kernel false (fa2, HF loss)
  lf_collate  as lf, but every row goes through LLaMA-Factory's training collator
              (SFTDataCollatorWith4DAttentionMask, built as run_sft builds it: pad_to_multiple_of 32 = the value the runs
              logged, 'Auto-detected optimal pad_to_multiple_of: 32' (= attention heads), with an attention mask), i.e.
              the padded FA2 path the real runs took for rows whose length is not a multiple of 32
  hf_sdpa     plain transformers model, SDPA flash attention, chunked fp32 CE: the arithmetic of
              sgd_adam_step.batch_gradient, on this image's torch / GPU (no flash SDPA kernel on torch 2.8 / H200 here:
              failed in lorif-c-sgdadam-lfstack-1208)
Rows: LLaMA-Factory's own tokenization (runs/sgd-adam-step/lf-tokens/<arm>.npz, = train.jsonl order).  One
forward/backward per row, bf16 per-row gradients summed in fp32.  Recorded: loss, ||g|| (full), norms by module type and
layer bin, per-row loss and gradient norm (with norm weights / without), the gradient on every STRIDE-th weight, and the
predicted Adam step bf16(theta + A(g)) vs the saved checkpoint there (equal on the union of changed weights, sign
agreement where both changed, as in sgd_adam_v2_diag.py).
"""
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path  # noqa: E402

LR, EPS, WD = 2e-5, 1e-8, 0.04
STRIDE = 97
SRC = {'random': 'loop-onestep', 'ctrl_a': 'loop-onestep', 'top': 'loop-onestep', 'bottom': 'loop-onestep',
       'band2': 'loop-onestep2', 'ctrl_band2': 'loop-onestep2', 'hz_top': 'loop-hzstep', 'hz_ctrl': 'loop-hzstep',
       'hz_bot': 'loop-hzstep'}
BF = torch.bfloat16
PAD_MULTIPLE = 32      # runs/loop-onestep/attempts/*.log: 'Auto-detected optimal pad_to_multiple_of: 32'


def no_decay(n):
    return 'norm' in n


def module_type(n):
    if 'embed_tokens' in n:
        return 'embed'
    if n.startswith('lm_head'):
        return 'lm_head'
    if n == 'model.norm.weight':
        return 'final_norm'
    return n.split('.')[-2]


def layer_bin(n):
    p = n.split('.')
    return f'L{int(p[2]) // 9 * 9:02d}-{int(p[2]) // 9 * 9 + 8:02d}' if len(p) > 3 and p[1] == 'layers' else 'other'


def cfg_of(arm):
    import yaml
    return yaml.safe_load(open(ROOT / 'configs' / SRC[arm] / f'{arm}.yaml'))


def load(variant, cfg):
    if variant == 'hf_sdpa':
        from transformers import AutoModelForCausalLM
        import transformers.integrations.sdpa_attention as SA
        if hasattr(SA, 'use_gqa_in_sdpa'):
            SA.use_gqa_in_sdpa = lambda *a, **k: False
        m = AutoModelForCausalLM.from_pretrained(cfg['model_name_or_path'], dtype=BF, local_files_only=True,
                                                 attn_implementation='sdpa')
        m.config.use_cache = False
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        return m.cuda()
    from transformers import HfArgumentParser
    from llamafactory.hparams import FinetuningArguments, ModelArguments
    from llamafactory.model import load_model, load_tokenizer
    c = {k: v for k, v in cfg.items() if k != 'deepspeed'}
    c.update(pure_bf16=True, enable_liger_kernel=(variant in ('lf', 'lf_collate')))
    model_args, finetuning_args = HfArgumentParser([ModelArguments, FinetuningArguments]).parse_dict(c, allow_extra_keys=True)
    model_args.compute_dtype = BF            # as get_train_args sets for bf16 training
    model_args.model_max_length = cfg['cutoff_len']
    tok = load_tokenizer(model_args)
    m = load_model(tok['tokenizer'], model_args, finetuning_args, is_trainable=True).cuda()
    if variant == 'lf_collate':
        import inspect
        from llamafactory.data import SFTDataCollatorWith4DAttentionMask, get_template_and_fix_tokenizer
        from llamafactory.hparams import DataArguments
        from llamafactory.train.sft import workflow
        src = inspect.getsource(workflow.run_sft)
        print('RUN_SFT_COLLATOR', src[src.find('SFTDataCollatorWith4DAttentionMask('):][:700], flush=True)
        data_args = DataArguments(template=cfg['template'], cutoff_len=cfg['cutoff_len'])
        template = get_template_and_fix_tokenizer(tok['tokenizer'], data_args)
        m._lf_collator = SFTDataCollatorWith4DAttentionMask(
            template=template, model=m, pad_to_multiple_of=PAD_MULTIPLE, label_pad_token_id=-100,
            block_diag_attn=model_args.block_diag_attn, attn_implementation=getattr(m.config, '_attn_implementation', None),
            compute_dtype=model_args.compute_dtype, **tok)
    return m


def describe(m):
    return {'class': type(m).__name__, 'forward_module': type(m).forward.__module__,
            'attn_implementation': getattr(m.config, '_attn_implementation', None),
            'norm_class': type(m.model.norm).__name__, 'mlp_class': type(m.model.layers[0].mlp).__name__,
            'gradient_checkpointing': bool(getattr(m, 'is_gradient_checkpointing', False)),
            'param_dtypes': sorted({str(p.dtype) for p in m.parameters()})}


def rows_of(arm):
    z = np.load(run_path('sgd-adam-step') / 'lf-tokens' / f'{arm}.npz')
    o = z['offsets']
    return [(z['input_ids'][o[i]:o[i + 1]].astype(np.int64), z['labels'][o[i]:o[i + 1]].astype(np.int64))
            for i in range(len(o) - 1)], [int(r) for r in z['rows']]


def batch_grad(model, variant, rows, idx, names):
    N = int(sum((lab != -100).sum() for _, lab in rows))
    params = dict(model.named_parameters())
    acc = {n: torch.zeros(p.shape, dtype=torch.float32, device='cuda') for n, p in params.items()}
    W = model.lm_head.weight
    model.train()
    per_row, loss_sum, t0 = [], 0.0, time.time()
    for k, (ids, lab) in enumerate(rows):
        x = torch.from_numpy(ids).cuda()[None]
        y = torch.from_numpy(lab).cuda()[None]
        if variant == 'hf_sdpa':
            from torch.nn.attention import SDPBackend, sdpa_kernel
            pos = torch.nonzero(y[0] != -100).flatten()
            lw = 0.0
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                h = model.model(input_ids=x, use_cache=False).last_hidden_state
                hl = h.detach().requires_grad_(True)
                gh = torch.zeros_like(hl)
                gW = torch.zeros(W.shape, dtype=torch.float32, device='cuda')
                for c in range(0, len(pos), 2048):
                    pp = pos[c:c + 2048]
                    loss = F.cross_entropy(model.lm_head(hl[0, pp - 1]).float(), x[0, pp], reduction='sum') / N
                    gw, ghl = torch.autograd.grad(loss, [W, hl])
                    gW += gw.float()
                    gh += ghl
                    lw += float(loss)
                h.backward(gh)
            W.grad = gW.to(BF)           # one rounding of the row's lm_head gradient, like a single backward
            del h, hl, gh, gW
        elif variant == 'lf_collate':
            batch = model._lf_collator([{'input_ids': ids.tolist(), 'attention_mask': [1] * len(ids), 'labels': lab.tolist()}])
            if k == 0:
                print('COLLATED', {kk: (tuple(v.shape), str(v.dtype)) for kk, v in batch.items() if hasattr(v, 'shape')},
                      'pad', int(batch['input_ids'].shape[1] - len(ids)), flush=True)
            batch = {kk: v.cuda() for kk, v in batch.items() if hasattr(v, 'cuda')}
            out = model(**batch, num_items_in_batch=torch.tensor(N, device='cuda'), use_cache=False)
            out.loss.backward()
            lw = float(out.loss)
            del out
        else:
            out = model(input_ids=x, labels=y, num_items_in_batch=torch.tensor(N, device='cuda'), use_cache=False)
            out.loss.backward()
            lw = float(out.loss)
            del out
        loss_sum += lw
        sq, sq_nn = 0.0, 0.0
        by_type = defaultdict(float)
        for n, p in params.items():
            if p.grad is None:
                continue
            gf = p.grad.float()
            s = float((gf * gf).sum())
            sq += s
            by_type[module_type(n)] += s
            if not no_decay(n):
                sq_nn += s
            acc[n] += gf
            p.grad = None
        per_row.append({'loss': lw, 'grad_norm': sq ** .5, 'padded_by': (-len(ids)) % PAD_MULTIPLE, 'grad_norm_no_norm_weights': sq_nn ** .5,
                        'targets': int((lab != -100).sum()), 'len': len(ids), 'by_type_sq': dict(by_type)})
        if k % 32 == 0:
            print('GRAD', variant, k, len(ids), round(time.time() - t0), flush=True)
    model.eval()
    return acc, loss_sum, N, per_row, round(time.time() - t0)


def norms(acc):
    by_type, by_layer, tot, nn = defaultdict(float), defaultdict(float), 0.0, 0.0
    for n, g in acc.items():
        s = float((g.double() * g).sum())
        tot += s
        by_type[module_type(n)] += s
        by_layer[layer_bin(n)] += s
        if not no_decay(n):
            nn += s
    return {'grad_norm': tot ** .5, 'grad_norm_no_norm_weights': nn ** .5,
            'by_type': {k: v ** .5 for k, v in sorted(by_type.items())}, 'by_layer': {k: v ** .5 for k, v in sorted(by_layer.items())}}


def saved_sample(ckpt, names, idx):
    from safetensors import safe_open
    wm = get(Path(ckpt) / 'model.safetensors.index.json')['weight_map']
    files, parts = defaultdict(list), {}
    for n in names:
        files[wm[n]].append(n)
    for f, ns in files.items():
        with safe_open(str(Path(ckpt) / f), 'pt', device='cuda') as fh:
            for n in ns:
                parts[n] = fh.get_tensor(n).reshape(-1)[idx[n]].clone()
    return torch.cat([parts[n] for n in names])


def compare(x, y, base):
    cx, cy = x != base, y != base
    u, both = cx | cy, cx & cy
    sx, sy = torch.sign(x.float() - base.float()), torch.sign(y.float() - base.float())
    return {'frac_changed_x': float(cx.float().mean()), 'frac_changed_y': float(cy.float().mean()),
            'equal_on_union_of_changed': float(((x == y) & u).sum()) / max(float(u.sum()), 1),
            'sign_agree_both_changed': float(((sx == sy) & both).sum()) / max(float(both.sum()), 1)}


def main(arms, variants):
    dest = run_path('sgd-adam-step') / 'v2-diag' / 'lfstack'
    dest.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    env = {'host': os.uname().nodename, 'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__}
    for variant in variants:
        model = load(variant, cfg_of(arms[0]))
        info = describe(model)
        print('MODEL', variant, info, flush=True)
        params = dict(model.named_parameters())
        names = list(params)
        idx = {n: torch.arange(0, p.numel(), STRIDE, device='cuda') for n, p in params.items()}
        base = torch.cat([params[n].detach().reshape(-1)[idx[n]] for n in names])
        assert base.dtype == BF, base.dtype
        decay = torch.cat([torch.full((len(idx[n]),), 0.0 if no_decay(n) else 1.0, device='cuda') for n in names])
        for arm in arms:
            rows, row_ids = rows_of(arm)
            acc, loss, N, per_row, sec = batch_grad(model, variant, rows, idx, names)
            rec = {'arm': arm, 'variant': variant, **env, 'model': info, 'rows': row_ids, 'target_tokens': N, 'loss': loss,
                   'seconds': sec, 'lf_logged': {k: get(run_path(SRC[arm]) / f'train-{arm}.json')['log_history'][0][k] for k in ['loss', 'grad_norm']},
                   **norms(acc), 'per_row': per_row, 'stride': STRIDE}
            g = torch.cat([acc[n].reshape(-1)[idx[n]] for n in names])
            del acc
            torch.cuda.empty_cache()
            np.save(dest / f'{arm}-{variant}.npy', g.cpu().numpy())
            th = base.float()
            pred = (th - LR * g / (g.abs() + EPS) - decay * (LR * WD) * th).to(BF)
            ck = run_path(SRC[arm]) / 'ckpt' / arm
            rec['vs_saved'] = compare(pred, saved_sample(ck, names, idx), base)
            if arm == 'top':
                rec['vs_saved_twin'] = compare(pred, saved_sample(ck.parent / 'top_s2', names, idx), base)
            rec['at'] = now()
            put(dest / f'{arm}-{variant}.json', rec)
            print('LFSTACK', arm, variant, json.dumps({k: rec[k] for k in ['loss', 'grad_norm', 'grad_norm_no_norm_weights', 'lf_logged',
                                                                     'by_type', 'vs_saved', 'seconds']}), flush=True)
        del model, params
        torch.cuda.empty_cache()
    print('JOB_DONE', arms, variants, flush=True)


if __name__ == '__main__':
    main(sys.argv[1].split(','), sys.argv[2].split(','))
