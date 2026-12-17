"""On-policy rollouts from checkpoints along the query trajectories (runs/loop-mcadv/rollout-plan.json), through a vLLM server.

    mcadv_rollouts.py <shard> <n_shards>   (env AUDIT_API_BASE, MODEL_PATH, RESAMPLE_CONCURRENCY)

Shard 0 first writes runs/loop-mcadv/relabel.json: R = 1[label == 'loop'] at the evaluation budget E for all 48 original
resamples of every prefix (completion truncated at E, finish 'length' when truncated), labelled by
scripts/loop_sft_eval.py::label on the decoded token ids; it asserts that decoding reproduces the label of the raw text for
the untruncated originals (>= 95%).
Context (trajectory s, checkpoint t): prompt = s.prompt_ids + s.completion_ids[:t], max_tokens = E - t, rollout r uses seed
seed_base + r; sampling as the original resamples (T 0.6, top_p 0.95, top_k 20).  Each rollout is labelled on
decode(completion[:t]) + rollout text and written to runs/loop-mcadv/rollouts/<ctx>/r###.json (resumable; never replaced);
runs/loop-mcadv/rollouts/<ctx>/summary.json holds the counts and R = [1 if loop else 0 per rollout, in seed order].
No early stopping: every checkpoint gets all N rollouts.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import sys
import time
import urllib.request
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path  # noqa: E402
from loop_sft_eval import label  # noqa: E402

RUN = 'loop-mcadv'
MODEL = 'lorif-audit-coldstart-8b'
LIMIT = 40960


def post(endpoint, body):
    req = urllib.request.Request(endpoint + '/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    err = None
    for _ in range(5):
        try:
            with urllib.request.urlopen(req, timeout=7200) as f:
                return json.load(f)
        except Exception as e:  # transient: retry the same seed
            err = e
            time.sleep(10)
    raise RuntimeError(repr(err))


def relabel(d, plan, tok):
    E = plan['sampling']['budget']
    out, agree = {}, []
    for g in plan['groups']:
        sd = run_path('loop-resample') / 'samples' / g
        R = []
        for j in range(48):
            rec = get(sd / f's{j:03d}.json')
            ids = rec['completion_token_ids']
            fin = rec['finish_reason'] if len(ids) <= E else 'length'
            lab, _ = label({'text': tok.decode(ids[:E], skip_special_tokens=False), 'finish_reason': fin, 'completion_token_ids': ids[:E]})
            R.append(int(lab == 'loop'))
            if len(ids) <= E:
                agree.append(lab == label(rec)[0])
        out[g] = R
    print('LABEL_SELF_CHECK', sum(agree), len(agree), flush=True)
    assert sum(agree) >= 0.95 * len(agree), 'decoded token ids do not reproduce the raw-text labels'
    put(d / 'relabel.json', {'at': now(), 'E': E, 'self_check': [sum(agree), len(agree)], 'groups': out,
                             'loop_rate': {g: sum(v) / len(v) for g, v in out.items()}})


def main(shard, n_shards):
    from transformers import AutoTokenizer
    endpoint = os.environ['AUDIT_API_BASE'].rstrip('/')
    conc = int(os.environ.get('RESAMPLE_CONCURRENCY', '128'))
    d = run_path(RUN)
    plan = get(d / 'rollout-plan.json')
    samples = {s['id']: s for s in get(d / 'query-pack.json')['samples']}
    tok = AutoTokenizer.from_pretrained(os.environ['MODEL_PATH'])
    s_ = plan['sampling']
    if shard == 0 and not (d / 'relabel.json').exists():
        relabel(d, plan, tok)
    mine = [c for c in plan['contexts'] if zlib.crc32(c['sample'].encode()) % n_shards == shard]
    print('SHARD', shard, n_shards, 'contexts', len(mine), flush=True)
    prefix_text, jobs = {}, []
    for c in mine:
        cdir = d / 'rollouts' / c['id']
        cdir.mkdir(parents=True, exist_ok=True)
        s = samples[c['sample']]
        prefix_text[c['id']] = tok.decode(s['completion_ids'][:c['t']], skip_special_tokens=False)
        ids = s['prompt_ids'] + s['completion_ids'][:c['t']]
        for r in range(c['n']):
            out = cdir / f'r{r:03d}.json'
            if not out.exists():
                jobs.append((c, ids, r, out))
    print('PENDING', len(jobs), flush=True)
    t0 = time.time()

    def one(c, ids, r, out):
        body = {'model': MODEL, 'prompt': ids, 'max_tokens': min(s_['budget'] - c['t'], LIMIT - len(ids)),
                'temperature': s_['temperature'], 'top_p': s_['top_p'], 'top_k': s_['top_k'],
                'seed': c['seed_base'] + r, 'return_token_ids': True, 'skip_special_tokens': False}
        res = post(endpoint, body)
        ch = res['choices'][0]
        n_new = len(ch.get('token_ids') or [])
        full = {'text': prefix_text[c['id']] + (ch.get('text') or ''), 'finish_reason': ch.get('finish_reason'),
                'completion_token_ids': [0] * (c['t'] + n_new)}
        lab, n = label(full)
        put(out, {'context': c['id'], 'seed': body['seed'], 'max_tokens': body['max_tokens'], 'finish_reason': ch.get('finish_reason'),
                  'rollout_tokens': n_new, 'label': lab, 'total_tokens': n, 'text': ch.get('text'), 'at': now()})
    n_done = 0
    with ThreadPoolExecutor(max_workers=conc) as pool:
        futs = [pool.submit(one, *j) for j in jobs]
        for f in as_completed(futs):
            f.result()
            n_done += 1
            if n_done % 64 == 0:
                print('DONE', n_done, len(jobs), round(time.time() - t0), flush=True)
    for c in mine:
        cdir = d / 'rollouts' / c['id']
        labs = [get(cdir / f'r{r:03d}.json')['label'] for r in range(c['n'])]
        put(cdir / 'summary.json', {'context': c['id'], 'sample': c['sample'], 't': c['t'], 'counts': {k: labs.count(k) for k in ('loop', 'act', 'other')},
                                    'R': [int(x == 'loop') for x in labs], 'at': now()})
    print('SHARD_DONE', shard, round(time.time() - t0), flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]))
