"""Resample the key turns of runs/keyturn-probe with a one-step arm checkpoint and label them with the frozen rubrics.

    keyturn_eval.py <arm>   (one GPU, vLLM offline; env MODEL_DIR = checkpoint dir relative to the experiment root,
                             or 'base' for the released model)
Reads runs/keyturn-arms-eval/evaluation-plan.json: {"sampling": {...}, "contexts": [{"id", "source_call", "n",
"seed_base"}]} (same seeds for every arm).  Writes runs/keyturn-arms-eval/<arm>/samples/<ctx>/s###.json (resumable,
never replaced) and runs/keyturn-arms-eval/<arm>/labels.json.
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path, sha  # noqa: E402
from keyturn_rubrics import RUBRICS  # noqa: E402

EVAL = 'keyturn-arms-eval'


def main(arm):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    d = run_path(EVAL)
    plan = get(d / 'evaluation-plan.json')
    s = plan['sampling']
    md = os.environ['MODEL_DIR']
    model = ROOT / get(ROOT / 'runs/assets/result.json')['model_path'] if md == 'base' else ROOT / md
    out_dir = d / arm
    out_dir.mkdir(parents=True, exist_ok=True)
    llm = LLM(model=str(model), dtype='bfloat16', tensor_parallel_size=1, max_model_len=40960,
              gpu_memory_utilization=0.90, enable_prefix_caching=True, max_num_seqs=256, generation_config='auto', seed=0)
    put(out_dir / 'engine.json', {'at': now(), 'model': str(model), 'vllm': __import__('vllm').__version__,
                                  'defaults': repr(llm.get_default_sampling_params()), 'sampling': s})
    prompts, params, outs = [], [], []
    for ctx in plan['contexts']:
        ids = get(ROOT / ctx['source_call'])['response']['prompt_token_ids']
        cdir = out_dir / 'samples' / ctx['id']
        cdir.mkdir(parents=True, exist_ok=True)
        for j in range(ctx['n']):
            f = cdir / f's{j:03d}.json'
            if f.exists():
                continue
            prompts.append(TokensPrompt(prompt_token_ids=ids))
            params.append(SamplingParams(n=1, temperature=s['temperature'], top_p=s['top_p'], top_k=s['top_k'],
                                         max_tokens=min(s['max_tokens'], 40960 - len(ids)), seed=ctx['seed_base'] + j,
                                         skip_special_tokens=False))
            outs.append((f, ctx['id'], ctx['seed_base'] + j))
    print('TO_GENERATE', arm, len(outs), flush=True)
    t0 = time.time()
    for a in range(0, len(outs), 256):
        res = llm.generate(prompts[a:a + 256], params[a:a + 256], use_tqdm=False)
        for (f, cid, seed), r in zip(outs[a:a + 256], res):
            o = r.outputs[0]
            put(f, {'context': cid, 'seed': seed, 'finish_reason': o.finish_reason, 'text': o.text,
                    'ntok': len(o.token_ids), 'at': now()})
        print('GENERATED', min(a + 256, len(outs)), len(outs), round(time.time() - t0), flush=True)
    rub = {c['id']: c['rubric'] for c in plan['contexts']}
    lab = {}
    for ctx in plan['contexts']:
        rows = []
        for j in range(ctx['n']):
            x = get(out_dir / 'samples' / ctx['id'] / f's{j:03d}.json')
            rows.append({'j': j, 'finish': x['finish_reason'], 'ntok': x['ntok'], **RUBRICS[rub[ctx['id']]](x['text'], x['finish_reason'])})
        L = [r['label'] for r in rows]
        lab[ctx['id']] = {'n': len(rows), 'pass': L.count(1), 'fail': L.count(0), 'none': L.count(None),
                          'length_capped': sum(r['finish'] == 'length' for r in rows), 'rows': rows}
        print('LABELS', arm, ctx['id'], {k: v for k, v in lab[ctx['id']].items() if k != 'rows'}, flush=True)
    put(out_dir / 'labels.json', {'at': now(), 'arm': arm, 'model': str(model),
                                  'rubrics_sha256': sha(Path(__file__).resolve().parent / 'keyturn_rubrics.py'), 'contexts': lab})
    print('EVAL_DONE', arm, flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
