"""Merge a saved per-epoch LoRA adapter of a key-turn GRPO run into the base model (for vLLM serving).

    merge_epoch_adapter.py check <run> <epoch>        merge adapter-epoch<epoch> in memory and compare every tensor with
                                                      runs/<run>/out/merged (the last epoch must reproduce the final model)
    merge_epoch_adapter.py merge <run> <epoch>        write runs/<run>/out/merged-epoch<epoch> (same layout as out/merged)

Uses keyturn_grpo.save_merged, the code that wrote out/merged (base loaded with sdpa: CPU job).
"""
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
from keyturn_grpo import save_merged  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def merged_model(run, epoch):
    cfg = json.loads((ROOT / 'runs' / run / 'train-config.json').read_text())
    base_dir = ROOT / cfg['model_path']
    # CPU job: keyturn_grpo.load_base would request FlashAttention 2, which needs CUDA; the attention kernel does not
    # touch the weights being merged.
    base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16, local_files_only=True, attn_implementation='sdpa')
    model = PeftModel.from_pretrained(base, ROOT / 'runs' / run / 'out' / f'adapter-epoch{epoch}')
    return model, base_dir


def check(run, epoch):
    model, _ = merged_model(run, epoch)
    sd = model.merge_and_unload().to(dtype=torch.bfloat16).state_dict()
    ref_dir = ROOT / 'runs' / run / 'out' / 'merged'
    worst, n, differ, scale = 0.0, 0, 0, 0.0
    for f in sorted(ref_dir.glob('*.safetensors')):
        with safe_open(f, framework='pt') as g:
            for k in g.keys():
                ref = g.get_tensor(k)
                mine = sd[k] if k in sd else sd['model.' + k] if 'model.' + k in sd else None
                assert mine is not None, k
                assert mine.shape == ref.shape, (k, mine.shape, ref.shape)
                d = (mine.float() - ref.float()).abs().max().item()
                worst, n, differ = max(worst, d), n + 1, differ + (d > 0)
                scale = max(scale, ref.float().abs().max().item())
    print('KEYS compared', n, 'of', len(sd), 'in the merged state dict', flush=True)
    print('CHECK', run, 'epoch', epoch, 'tensors', n, 'differing', differ, 'max_abs_diff', worst, 'max_abs_weight', scale, flush=True)
    assert worst < 1e-2, worst      # identical up to bf16 rounding of the merge (GPU at training time, CPU here)


def merge(run, epoch):
    dest = ROOT / 'runs' / run / 'out' / f'merged-epoch{epoch}'
    assert not dest.exists(), dest
    model, base_dir = merged_model(run, epoch)
    tmp = dest.with_name(dest.name + '.tmp')
    save_merged(model, base_dir, tmp)
    ref = json.loads((ROOT / 'runs' / run / 'out' / 'merged' / 'config.json').read_text())
    mine = json.loads((tmp / 'config.json').read_text())
    diff = {k: (ref.get(k), mine.get(k)) for k in set(ref) | set(mine) if ref.get(k) != mine.get(k)}
    print('CONFIG_DIFF vs out/merged', diff, flush=True)
    assert set(diff) <= {'_attn_implementation_autoset', 'attn_implementation'}, diff
    tmp.rename(dest)
    print('MERGED', dest, sorted(p.name for p in dest.iterdir())[:6], flush=True)


if __name__ == '__main__':
    {'check': check, 'merge': merge}[sys.argv[1]](sys.argv[2], int(sys.argv[3]))
