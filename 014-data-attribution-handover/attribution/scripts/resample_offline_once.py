"""Offline same-prefix resampling (copy of scripts/resample_offline.py that submits every pending sample in ONE
llm.generate call, so vLLM batches continuously and long run-aways do not stall a 256-sample chunk; same plan, seeds,
sampling parameters and output format; existing sample files are kept).  Env CONTEXTS = comma-separated context ids
restricts the job to those contexts (parallel jobs on disjoint contexts write disjoint files).

    resample_offline.py <run>

runs/<run>/resample-plan.json:
  {"sampling": {"temperature", "top_p", "top_k", "max_tokens"},
   "contexts": [{"id", "source_call", "n", "seed_base"}]}
source_call is a probe-call record (request + response with the exact prompt_token_ids served).
Each sample j uses seed = seed_base + j. Writes runs/<run>/samples/<ctx>/s###.json and prompt.json.
Existing sample files are kept (resumable); a sample is never replaced.
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, progress, put, run_path, sha, state  # noqa: E402


def main(run):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    dest = run_path(run)
    plan = get(dest / 'resample-plan.json')
    s = plan['sampling']
    model = ROOT / get(ROOT / 'runs/assets/result.json')['model_path']
    state(run, 'running', 'load_model', updated_at=now(), host=os.uname().nodename)
    llm = LLM(model=str(model), dtype='bfloat16', tensor_parallel_size=1, max_model_len=40960,
              gpu_memory_utilization=0.90, enable_prefix_caching=True, max_num_seqs=256,
              generation_config='auto', seed=0)
    defaults = llm.get_default_sampling_params()
    put(dest / 'engine.json', {'at': now(), 'model': str(model.relative_to(ROOT)),
                               'vllm': __import__('vllm').__version__, 'defaults': repr(defaults),
                               'sampling': s})
    prompts, params, outs = [], [], []
    only = [c for c in os.environ.get('CONTEXTS', '').split(',') if c]
    for ctx in plan['contexts']:
        if only and ctx['id'] not in only:
            continue
        call = get(ROOT / ctx['source_call'])
        ids = call['response']['prompt_token_ids']
        cdir = dest / 'samples' / ctx['id']
        cdir.mkdir(parents=True, exist_ok=True)
        put(cdir / 'prompt.json', {'context': ctx['id'], 'source_call': ctx['source_call'],
                                   'source_sha256': sha(ROOT / ctx['source_call']),
                                   'prompt_token_ids': ids, 'original_seed': call['request'].get('seed')})
        for j in range(ctx['n']):
            out = cdir / f's{j:03d}.json'
            if out.exists():
                continue
            prompts.append(TokensPrompt(prompt_token_ids=ids))
            params.append(SamplingParams(n=1, temperature=s['temperature'], top_p=s['top_p'], top_k=s['top_k'],
                                         max_tokens=min(s['max_tokens'], 40960 - len(ids)), seed=ctx['seed_base'] + j,
                                         skip_special_tokens=False))
            outs.append((out, ctx['id'], ctx['seed_base'] + j, len(ids)))
    total = len(outs)
    print('TO_GENERATE', total, flush=True)
    state(run, 'running', 'generate', updated_at=now(), pending=total)
    t0 = time.time()
    res = llm.generate(prompts, params, use_tqdm=False)
    for (out, cid, seed, plen), r in zip(outs, res):
        o = r.outputs[0]
        put(out, {'context': cid, 'seed': seed, 'finish_reason': o.finish_reason, 'text': o.text,
                  'completion_token_ids': list(o.token_ids), 'prompt_len': plen, 'at': now()})
    progress(run, total, total, 'generate', elapsed_sec=round(time.time() - t0))
    print('GENERATED', total, total, round(time.time() - t0), flush=True)
    state(run, 'running', 'generated', updated_at=now())


if __name__ == '__main__':
    main(sys.argv[1])
