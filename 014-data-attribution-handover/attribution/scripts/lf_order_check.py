"""Sample order and gradient-reduction numerics of the one-step LLaMA-Factory runs (CPU, SFT image).

    lf_order_check.py   -> runs/sgd-adam-step/v2-diag/lf-order.json, prints the library source it relies on

Why: the Adam reproduction of scripts/sgd_adam_step.py matches the saved one-step checkpoints on only ~73% of changed
weights (sign agreement ~84%).  Candidate cause: DeepSpeed ZeRO-3 with bf16 and no data_types.grad_accum_dtype sums the
64 micro-batch gradients of each rank in bf16 (and reduce-scatters in bf16).  scripts/sgd_adam_v2_diag.py simulates
that pipeline from per-row gradients; this job supplies (a) the library code paths, printed for reading, and (b) the
per-rank sample order of the runs (seed 42 / 43, world size 2, per-device batch 1), produced by the real
accelerate prepare_data_loader with the seedable sampler, the way the HF Trainer of this image builds its loader.
"""
import inspect
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import now, put, run_path  # noqa: E402


def show(title, get, pattern=None, context=3):
    try:
        obj = get()
        src = inspect.getsource(obj)
    except Exception as e:  # a missing attribute in this version is itself the answer
        print(f'===== {title}: unavailable ({type(e).__name__}: {e})')
        return
    print(f'===== {title} ({inspect.getsourcefile(obj)})')
    if pattern is None:
        print(src)
        return
    lines = src.splitlines()
    keep = set()
    for i, ln in enumerate(lines):
        if re.search(pattern, ln):
            keep.update(range(max(0, i - context), min(len(lines), i + context + 1)))
    last = -2
    for i in sorted(keep):
        if i != last + 1:
            print('  ...')
        print(f'{i:5d} {lines[i]}')
        last = i


def main():
    import accelerate
    import deepspeed
    import torch
    import transformers
    from accelerate.data_loader import prepare_data_loader
    from deepspeed.runtime.engine import DeepSpeedEngine
    from deepspeed.runtime.zero import stage3
    from torch.utils.data import DataLoader, RandomSampler
    from transformers import Trainer, TrainingArguments

    print('versions', {'torch': torch.__version__, 'deepspeed': deepspeed.__version__, 'transformers': transformers.__version__,
                       'accelerate': accelerate.__version__})
    show('DeepSpeedEngine.get_data_types', lambda: DeepSpeedEngine.get_data_types)
    show('DeepSpeedEngine.communication_data_type', lambda: DeepSpeedEngine.communication_data_type.fget)
    show('DeepSpeedEngine._configure_zero_optimizer', lambda: DeepSpeedEngine._configure_zero_optimizer,
         r'accumulation_dtype|communication_data_type|get_data_types', 2)
    show('stage3 module', lambda: stage3, r'gradient_accumulation_dtype|grad_partitions_flat_buffer|micro_step_id == 0|'
         r'grad_buffer\.(add_|copy_)|communication_data_type|def __avg_scatter_grads|def partition_grads|'
         r'gradient_predivide_factor|reduce_scatter_coalesced\(|def unscale_and_clip_grads|clip_grad', 3)
    show('Trainer._get_train_sampler', lambda: Trainer._get_train_sampler)
    show('Trainer.get_train_dataloader', lambda: Trainer.get_train_dataloader)
    show('Trainer.training_step', lambda: Trainer.training_step, r'num_items_in_batch|scale_wrt_gas|num_processes|'
         r'gradient_accumulation_steps|backward', 2)
    show('Trainer.compute_loss', lambda: Trainer.compute_loss, r'num_items_in_batch|average_tokens|num_processes', 2)
    show('accelerate prepare_data_loader', lambda: prepare_data_loader, r'seedable|SeedableRandomSampler|data_seed|'
         r'BatchSamplerShard|process_index|num_processes', 2)
    from llamafactory.train.sft.trainer import CustomSeq2SeqTrainer
    show('LF CustomSeq2SeqTrainer._get_train_sampler', lambda: CustomSeq2SeqTrainer._get_train_sampler)
    show('LF CustomSeq2SeqTrainer.compute_loss', lambda: CustomSeq2SeqTrainer.compute_loss)
    show('accelerate SeedableRandomSampler', lambda: accelerate.data_loader.SeedableRandomSampler)
    acfg = TrainingArguments(output_dir='/tmp/x').accelerator_config
    print('default accelerator_config', acfg)

    out = {'at': now(), 'versions': {'torch': torch.__version__, 'deepspeed': deepspeed.__version__,
                                     'transformers': transformers.__version__, 'accelerate': accelerate.__version__},
           'world_size': 2, 'n': 128, 'orders': {}}
    for seed in [42, 43]:
        ranks = []
        for rank in range(2):
            transformers.set_seed(seed)
            data = list(range(128))
            dl = DataLoader(data, batch_size=1, sampler=RandomSampler(data))
            dl = prepare_data_loader(dl, num_processes=2, process_index=rank, split_batches=False, put_on_device=False,
                                     even_batches=True, use_seedable_sampler=bool(acfg.use_seedable_sampler))
            ranks.append([int(b[0]) for b in dl])
        both = sorted(ranks[0] + ranks[1])
        assert both == list(range(128)), 'ranks do not partition the 128 rows'
        g = torch.Generator()
        g.manual_seed(seed)
        perm = torch.randperm(128, generator=g).tolist()
        out['orders'][str(seed)] = {'rank0': ranks[0], 'rank1': ranks[1],
                                    'equals_randperm_interleaved': ranks[0] == perm[0::2] and ranks[1] == perm[1::2]}
        print('ORDER', seed, out['orders'][str(seed)], flush=True)
    dest = run_path('sgd-adam-step') / 'v2-diag'
    dest.mkdir(parents=True, exist_ok=True)
    put(dest / 'lf-order.json', out)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
