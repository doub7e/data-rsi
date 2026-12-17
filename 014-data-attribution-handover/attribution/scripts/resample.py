"""Same-prefix resampling through a vLLM OpenAI server (normally started in the same pod).

    resample.py <run>       (env AUDIT_API_BASE=http://127.0.0.1:8000/v1, RESAMPLE_CONCURRENCY=128)

runs/<run>/resample-plan.json:
  {"sampling": {"temperature", "top_p", "top_k", "max_tokens"},
   "contexts": [{"id", "source_call", "n", "seed_base", ...}]}
source_call is a frozen probe-call record holding the exact prompt_token_ids that were served.
Sample j of a context uses seed = seed_base + j and max_tokens = min(max_tokens, 40960 - prompt).
Each sample is written to runs/<run>/samples/<ctx>/s###.json as soon as it finishes; existing files are
kept (resumable after preemption) and never replaced.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, progress, put, run_path, sha, state  # noqa: E402

MODEL = 'lorif-audit-coldstart-8b'
LIMIT = 40960


def one(endpoint, s, ctx, ids, j, out):
    body = {'model': MODEL, 'prompt': ids, 'max_tokens': min(s['max_tokens'], LIMIT - len(ids)),
            'temperature': s['temperature'], 'top_p': s['top_p'], 'top_k': s['top_k'],
            'seed': ctx['seed_base'] + j, 'return_token_ids': True, 'skip_special_tokens': False}
    req = urllib.request.Request(endpoint + '/completions', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    err = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=7200) as f:
                r = json.load(f)
            break
        except Exception as e:  # transient: retry the same seed
            err = e
            time.sleep(10)
    else:
        raise RuntimeError(f'{ctx["id"]} s{j}: {err!r}')
    ch = r['choices'][0]
    put(out, {'context': ctx['id'], 'seed': body['seed'], 'request': {k: v for k, v in body.items() if k != 'prompt'},
              'finish_reason': ch.get('finish_reason'), 'text': ch.get('text'),
              'completion_token_ids': ch.get('token_ids'), 'prompt_len': len(ids),
              'usage': r.get('usage'), 'at': now()})
    return ctx['id']


def main(run):
    endpoint = os.environ['AUDIT_API_BASE'].rstrip('/')
    conc = int(os.environ.get('RESAMPLE_CONCURRENCY', '128'))
    dest = run_path(run)
    plan = get(dest / 'resample-plan.json')
    s = plan['sampling']
    jobs = []
    for ctx in plan['contexts']:
        call = get(ROOT / ctx['source_call'])
        ids = call['response']['prompt_token_ids']
        cdir = dest / 'samples' / ctx['id']
        cdir.mkdir(parents=True, exist_ok=True)
        if not (cdir / 'prompt.json').exists():
            put(cdir / 'prompt.json', {'context': ctx['id'], 'source_call': ctx['source_call'],
                                       'source_sha256': sha(ROOT / ctx['source_call']),
                                       'prompt_token_ids': ids, 'original_seed': call['request'].get('seed')})
        for j in range(ctx['n']):
            out = cdir / f's{j:03d}.json'
            if not out.exists():
                jobs.append((ctx, ids, j, out))
    total = sum(c['n'] for c in plan['contexts'])
    done = total - len(jobs)
    print('PENDING', len(jobs), 'of', total, flush=True)
    state(run, 'running', 'resample', updated_at=now(), pending=len(jobs), host=os.uname().nodename)
    # interleave contexts so every context makes progress before a preemption
    jobs.sort(key=lambda x: (x[2], x[0]['id']))
    failures = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=conc) as pool:
        futs = {pool.submit(one, endpoint, s, c, ids, j, out): (c['id'], j) for c, ids, j, out in jobs}
        for fut in as_completed(futs):
            try:
                fut.result()
                done += 1
            except Exception as e:
                failures.append({'sample': futs[fut], 'error': repr(e)[:300]})
            if done % 16 == 0:
                progress(run, done, total, 'resample', elapsed_sec=round(time.time() - t0), failures=len(failures))
                print('DONE', done, total, round(time.time() - t0), flush=True)
    progress(run, done, total, 'resample', elapsed_sec=round(time.time() - t0), failures=len(failures))
    if failures:
        put(dest / 'resample-failures.json', failures)
        raise SystemExit(f'{len(failures)} samples failed')
    state(run, 'running', 'resampled', updated_at=now())
    print('RESAMPLED', done, total, flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
