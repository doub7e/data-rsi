"""Hint-elicited positives for the key turns of runs/keyturn-probe (runs/keyturn-hint; exploratory, amendment 2).

Why: at a key turn the released model may almost never take the needed action (mlflow: 6/192 on-policy passes), so an
on-policy contrast has too few positives.  Claude, who wrote the rubric, also writes a short hint naming the needed
action; the key turn is resampled with the hint appended to the last user message; turns the rubric scores 1 are
positives.  Their gradients are taken under the ORIGINAL, hint-free prompt (exactly the served prompt_token_ids), so the
query asks which training rows raise the probability of the corrected turn in the real context.
Query_H = mean(g, hinted positives) - mean(g, on-policy failures of runs/keyturn-probe).
Query_HH = mean(g, hinted positives) - mean(g, hinted failures): both sides carry the hint's influence on style, so the
difference isolates the decision (added before any hinted label was seen).

    keyturn_hint.py sample   (1 GPU, vLLM offline)  -> runs/keyturn-hint/samples/<ctx>/s###.json, prompt.json
    keyturn_hint.py label    (CPU)                  -> runs/keyturn-hint/labels.json
    keyturn_hint.py pack     (CPU)                  -> runs/keyturn-hint/query-pack.json (every scorable hinted turn;
                                                       gradients under the original prompt)
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path, sha  # noqa: E402

RUN = 'keyturn-hint'
N = 192
THINK_END = 151668
HINTS = {
    'mlflow': "Note: mlflow.sklearn.log_model(...) by itself does not register a model. Register it with "
              "registered_model_name='gpt-5' (or mlflow.register_model), and point the client at the running server with "
              "mlflow.set_tracking_uri('http://localhost:8080') before logging. Do not mention this note.",
    'css': "Note: stylechanger.js sets the custom properties as inline styles (box.style.setProperty), one step after "
           "another; inline styles override the stylesheet rule, so each property's final value is the one from the last "
           "step that sets it, and properties no step sets keep their stylesheet value. Do not mention this note.",
    'flood': "Note: interior gaps must be filled by linear interpolation between the nearest available values (for example "
             "pandas .interpolate(method='linear')); do not forward- or backward-fill before interpolating. Use the "
             "first/last available value only for gaps at the very start or end. Do not mention this note.",
    'datacenter': "Note: on a sphere the min-max point is not given by planar geometry on (longitude, latitude). Evaluate "
                  "the maximum haversine distance directly over candidate points covering the whole globe (a grid over "
                  "longitude -180..180 and latitude -90..90, then refine), because the optimum can lie outside the cities' "
                  "bounding box. Do not mention this note.",
}
HINTS['css-retry'] = HINTS['css']


def sample():
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    d = run_path(RUN)
    rp = get(run_path('keyturn-probe') / 'resample-plan.json')
    s = rp['sampling']
    model = ROOT / get(ROOT / 'runs/assets/result.json')['model_path']
    tok = AutoTokenizer.from_pretrained(str(model))
    llm = LLM(model=str(model), dtype='bfloat16', tensor_parallel_size=1, max_model_len=40960,
              gpu_memory_utilization=0.90, enable_prefix_caching=True, max_num_seqs=256, generation_config='auto', seed=0)
    prompts, params, outs = [], [], []
    for i, c in enumerate(rp['contexts']):
        ids = get(ROOT / c['source_call'])['response']['prompt_token_ids']
        assert ids[-5:] == [151645, 198, 151644, 77091, 198]
        hint = tok.encode('\n\n' + HINTS[c['id']], add_special_tokens=False)
        hid = ids[:-5] + hint + ids[-5:]
        cdir = d / 'samples' / c['id']
        cdir.mkdir(parents=True, exist_ok=True)
        put(cdir / 'prompt.json', {'context': c['id'], 'hint': HINTS[c['id']], 'original_prompt_token_ids': ids,
                                   'hinted_prompt_token_ids': hid, 'source_call': c['source_call']})
        for j in range(N):
            f = cdir / f's{j:03d}.json'
            if f.exists():
                continue
            prompts.append(TokensPrompt(prompt_token_ids=hid))
            params.append(SamplingParams(n=1, temperature=s['temperature'], top_p=s['top_p'], top_k=s['top_k'],
                                         max_tokens=min(s['max_tokens'], 40960 - len(hid)), seed=3800000000 + 1000 * i + j,
                                         skip_special_tokens=False))
            outs.append((f, c['id'], 3800000000 + 1000 * i + j))
    print('TO_GENERATE', len(outs), flush=True)
    t0 = time.time()
    # all at once: vLLM schedules continuously, so long run-aways do not stall the others
    res = llm.generate(prompts, params, use_tqdm=False)
    for (f, cid, seed), r in zip(outs, res):
        o = r.outputs[0]
        put(f, {'context': cid, 'seed': seed, 'finish_reason': o.finish_reason, 'text': o.text,
                'completion_token_ids': list(o.token_ids), 'at': now()})
    print('GENERATED', len(outs), round(time.time() - t0), flush=True)


def label():
    from keyturn_rubrics import RUBRICS
    d = run_path(RUN)
    rub = {t['ctx']: t['rubric'] for t in get(run_path('keyturn-probe') / 'keyturn-plan.json')['tasks']}
    out = {}
    for c in rub:
        rows = []
        for j in range(N):
            s = get(d / 'samples' / c / f's{j:03d}.json')
            rows.append({'j': j, 'seed': s['seed'], 'finish': s['finish_reason'], 'ntok': len(s['completion_token_ids']),
                         'mentions_note': 'note' in s['text'].lower() or 'hint' in s['text'].lower(),
                         **RUBRICS[rub[c]](s['text'], s['finish_reason'])})
        L = [r['label'] for r in rows]
        out[c] = {'n': N, 'pass': L.count(1), 'fail': L.count(0), 'none': L.count(None),
                  'length_capped': sum(r['finish'] == 'length' for r in rows), 'rows': rows}
        print(c, {k: v for k, v in out[c].items() if k != 'rows'})
    put(d / 'labels.json', {'at': now(), 'rubrics_sha256': sha(Path(__file__).resolve().parent / 'keyturn_rubrics.py'),
                            'contexts': out})


def pack():
    d = run_path(RUN)
    lab = get(d / 'labels.json')['contexts']
    samples, no_act = [], []
    for c, v in lab.items():
        prompt = get(d / 'samples' / c / 'prompt.json')['original_prompt_token_ids']
        for r in v['rows']:
            if r['label'] is None:
                continue
            s = get(d / 'samples' / c / f"s{r['j']:03d}.json")
            ids = s['completion_token_ids']
            L = len(ids)
            ends = [i for i, x in enumerate(ids) if x == THINK_END]
            scopes = {'pi_turn': [[0, L]], 'nll_turn': [[0, L]]}
            if ends and len(ends) == s['text'].count('</think>') and 0 < ends[-1] + 1 < L:
                scopes.update(pi_act=[[ends[-1] + 1, L]], nll_act=[[ends[-1] + 1, L]])
            else:
                no_act.append(f"{c}__h{r['j']:03d}")
            samples.append({'id': f"{c}__h{r['j']:03d}", 'context': c, 'label': r['label'], 'hinted': True,
                            'prompt_ids': prompt, 'completion_ids': ids, 'scopes': scopes})
    put(d / 'query-pack.json', {'at': now(), 'definition': __doc__, 'labels_sha256': sha(d / 'labels.json'),
                                'act_scope_left_out': no_act, 'samples': samples})
    print('PACK', len(samples), {c: sum(s['context'] == c for s in samples) for c in lab}, 'act left out', len(no_act))


if __name__ == '__main__':
    {'sample': sample, 'label': label, 'pack': pack}[sys.argv[1]]()
