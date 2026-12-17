"""LLaMA-Factory's own tokenization of the one-step training rows vs scripts/sgd_adam_step.py row_loader (CPU, SFT image).

    lf_render_check.py   -> runs/sgd-adam-step/lf-tokens/<arm>.npz (input_ids, labels, offsets, rows), lf-render-check.json

For every row of the 9 arms (runs/<src>/data/<arm>/train.jsonl, the files the one-step runs trained on) the real
SupervisedDatasetProcessor with template qwen3_nothink and cutoff_len 32768 (configs/<src>/<arm>.yaml: train_on_prompt
false, mask_history false) encodes the conversation; the result is compared token for token with the simulated
LLaMA-Factory sequence of row_loader (rows.arrow + '<think>\\n\\n</think>\\n\\n' + upstream truncation).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lf_truncation_plan as LT  # noqa: E402
from common import ROOT, now, put, run_path  # noqa: E402

ARMS = {'random': 'loop-onestep', 'ctrl_a': 'loop-onestep', 'top': 'loop-onestep', 'bottom': 'loop-onestep',
        'band2': 'loop-onestep2', 'ctrl_band2': 'loop-onestep2', 'hz_top': 'loop-hzstep', 'hz_ctrl': 'loop-hzstep', 'hz_bot': 'loop-hzstep'}
EMPTY = [151667, 271, 151668, 271]


def simulated(t, n, spans, r):
    ids = t['ids'][r].as_py()
    pairs = LT.pairs_of(spans[r], n[r])
    seq, lab = [], []
    for k, s, tt in LT.simulate(pairs):
        a, _, b, m = pairs[k]
        seq += ids[a:a + s]
        lab += [-100] * s
        up = (EMPTY + ids[b:b + m])[:tt]
        seq += up
        lab += up
    return seq, lab


def main():
    from transformers import AutoTokenizer
    from llamafactory.data.template import get_template_and_fix_tokenizer
    from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
    from llamafactory.hparams import DataArguments
    tok = AutoTokenizer.from_pretrained(ROOT / LT.MODEL, local_files_only=True)
    args = DataArguments(template='qwen3_nothink', cutoff_len=LT.CUT)
    tpl = get_template_and_fix_tokenizer(tok, args)
    proc = SupervisedDatasetProcessor(template=tpl, tokenizer=tok, processor=None, data_args=args)
    t, n, spans = LT.load()
    dest = run_path('sgd-adam-step') / 'lf-tokens'
    dest.mkdir(parents=True, exist_ok=True)
    report = {'at': now(), 'template': 'qwen3_nothink', 'template_class': type(tpl).__name__, 'cutoff_len': LT.CUT, 'arms': {}}
    for arm, src in ARMS.items():
        cfg = (ROOT / 'configs' / src / f'{arm}.yaml').read_text()
        assert 'template: qwen3_nothink' in cfg and 'cutoff_len: 32768' in cfg and 'train_on_prompt: false' in cfg and 'mask_history: false' in cfg, arm
        plan_rows = json.load(open(run_path(src) / 'plan.json'))['conditions'][arm]
        lines = [json.loads(x) for x in open(run_path(src) / 'data' / arm / 'train.jsonl')]
        assert sorted(x['row'] for x in lines) == sorted(plan_rows), arm
        all_ids, all_lab, off, rows, bad = [], [], [0], [], []
        for x in lines:
            msgs = [{'role': m['role'], 'content': m['content']} for m in x['conversations']]
            ids, lab = proc._encode_data_example(prompt=msgs[:-1], response=msgs[-1:], system=None, tools=None,
                                                 images=[], videos=[], audios=[])
            sids, slab = simulated(t, n, spans, x['row'])
            if ids != sids or lab != slab:
                k = next((i for i in range(min(len(ids), len(sids))) if ids[i] != sids[i] or lab[i] != slab[i]), min(len(ids), len(sids)))
                bad.append({'row': x['row'], 'lf_len': len(ids), 'sim_len': len(sids), 'first_diff': k,
                            'lf_sup': sum(v != -100 for v in lab), 'sim_sup': sum(v != -100 for v in slab),
                            'lf_ctx': ids[max(0, k - 3):k + 4], 'sim_ctx': sids[max(0, k - 3):k + 4],
                            'lf_text': tok.decode(ids[max(0, k - 3):k + 4]), 'sim_text': tok.decode(sids[max(0, k - 3):k + 4])})
            all_ids += ids
            all_lab += lab
            off.append(len(all_ids))
            rows.append(x['row'])
        np.savez(dest / f'{arm}.npz', input_ids=np.array(all_ids, np.int32), labels=np.array(all_lab, np.int32),
                 offsets=np.array(off, np.int64), rows=np.array(rows, np.int64))
        sup = int(sum(v != -100 for v in all_lab))
        report['arms'][arm] = {'rows': len(rows), 'mismatched_rows': len(bad), 'supervised_tokens': sup, 'mismatches': bad[:20]}
        print('ARM', arm, len(rows), 'mismatched', len(bad), 'supervised', sup, flush=True)
    put(run_path('sgd-adam-step') / 'lf-render-check.json', report)
    print('DONE', {a: v['mismatched_rows'] for a, v in report['arms'].items()})


if __name__ == '__main__':
    main()
