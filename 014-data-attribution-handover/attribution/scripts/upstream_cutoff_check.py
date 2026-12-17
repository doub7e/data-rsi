"""Check the upstream cutoff_len from the released checkpoint's own training records.

    upstream_cutoff_check.py   -> runs/trajectory-index-32k/upstream-cutoff-check.json

1. achieved_tflops_per_gpu_theoretical (all_results.json) is computed by the fork's workflow.py as
   train_steps_per_second x _compute_model_flops_from_cfg(cfg, per_device_bs x world, data_args.cutoff_len) / (1e12 world);
   world comes from achieved_tflops_per_gpu = total_flos / runtime / (1e12 world). Inverting gives cutoff_len.
2. valid_targets_mean (trainer_state log_history) is the supervised-token count of the logged micro-batch, mean over
   ranks; its average over logs is compared with the per-row supervised tokens the LLaMA-Factory rule keeps at each cutoff.
"""
import json
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, now, put, run_path  # noqa: E402
from lf_truncation_plan import MODEL, load, pairs_of, simulate  # noqa: E402

FORK_MISC = ROOT / 'evidence/llama-factory-d20b866/extras_misc.py'


def main():
    S = ROOT / MODEL
    cfg = SimpleNamespace(**json.load(open(S / 'config.json')))
    res = json.load(open(S / 'all_results.json'))
    st = json.load(open(S / 'trainer_state.json'))
    world = st['total_flos'] / res['train_runtime'] / 1e12 / res['achieved_tflops_per_gpu']
    W = round(world)
    src = FORK_MISC.read_text()
    ns = {}
    exec('from typing import Any\n' + src[src.index('def _compute_model_flops_from_cfg'):src.index('def _compute_model_flops(')], ns)
    f = ns['_compute_model_flops_from_cfg']
    sps = res['train_steps_per_second']
    theo = {c: sps * f(cfg, W, c) / (1e12 * W) for c in (16384, 24576, 32768, 40960, 65536)}
    lo, hi = 1024.0, 262144.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sps * f(cfg, W, int(mid)) / (1e12 * W) < res['achieved_tflops_per_gpu_theoretical'] else (lo, mid)
    vt = [h['valid_targets_mean'] for h in st['log_history'] if 'valid_targets_mean' in h and 'train_loss' not in h]
    _, n, spans = load()
    pred = {}
    for cut, extra in ((24576, 4), (32768, 4), (32768, 0), (40960, 4), (None, 4)):
        tot = 0
        for r in range(len(n)):
            pairs = pairs_of(spans[r], n[r])
            tot += sum(p[3] + extra for p in pairs) if cut is None else sum(t for _, _, t in simulate(pairs, extra=extra, cutoff=cut))
        pred[f'cutoff_{cut}_empty_think_{extra}'] = tot / len(n)
    m, se = statistics.mean(vt), statistics.pstdev(vt) / len(vt) ** 0.5
    out = {'at': now(), 'definition': __doc__, 'fork_source': str(FORK_MISC) + ' (mlfoundations/llama-factory@d20b866)',
           'world_size_implied': world, 'per_device_batch_assumed': 1, 'train_steps_per_second': sps,
           'global_step': st['global_step'], 'steps_if_bs16_7ep': 7 * -(-9437 // 16), 'steps_if_bs96_7ep': 7 * -(-9437 // 96),
           'logged_theoretical_tflops_per_gpu': res['achieved_tflops_per_gpu_theoretical'],
           'theoretical_tflops_per_gpu_by_cutoff': theo, 'cutoff_len_solved': lo,
           'valid_targets_mean': {'logs': len(vt), 'mean': m, 'se': se},
           'predicted_supervised_tokens_per_row': pred,
           'z_vs_prediction': {k: (m - v) / se for k, v in pred.items()}}
    put(run_path('trajectory-index-32k') / 'upstream-cutoff-check.json', out)
    print(json.dumps({k: out[k] for k in ('world_size_implied', 'cutoff_len_solved', 'theoretical_tflops_per_gpu_by_cutoff',
                                          'valid_targets_mean', 'z_vs_prediction', 'global_step', 'steps_if_bs16_7ep',
                                          'steps_if_bs96_7ep')}, indent=1))


if __name__ == '__main__':
    main()
