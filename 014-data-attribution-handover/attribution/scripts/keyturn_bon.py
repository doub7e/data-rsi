"""Best-of-N check of Claude's key turns, inference only: put key-turn candidates back into the real environment.

For each context of runs/keyturn-probe (one failed r1 trajectory per task, key turn located by Claude) every one of
the 192 on-policy key-turn candidates is continued once in a fresh TB-dev sandbox: scripts/replay_agent.py replays
the recorded responses before the key turn (their commands re-run in the sandbox), then serves the candidate, then
the policy (released ColdStart-8B, chatml harness, configs/audit-eval.json sampling) finishes the episode and the
original verifier scores it.  Each candidate thus gets its own outcome, and Best-of-N for any N and any scorer
(judge rubric, regex rubric, random) is computed offline from the per-candidate outcomes (keyturn_bon_analyze.py).

Controls (run 'keyturn-bon-smoke'): the complete original trajectory is replayed (every recorded response canned) to
check that the sandbox reproduces the recorded observations and reward.

    keyturn_bon.py <run-id> plan smoke|main   (CPU, jump host)  -> plan.json, evaluation-plan.json, specs/
    scripts/run_keyturn_bon.sh <run-id> run    (RunAI CPU worker) -> jobs/, trials/, result.json
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path  # noqa: E402

PROBE = 'keyturn-probe'
CONTEXTS = ['mlflow', 'flood', 'datacenter', 'css-retry']   # css (call 2) left out: 56/64 candidates are length-capped
CONCURRENCY = 20
SEED_BASE = 1_000_000_000


def origin(ctx):
    c = next(c for c in get(run_path(PROBE) / 'resample-plan.json')['contexts'] if c['id'] == ctx)
    path = ROOT / c['origin_call']
    return path.parent, int(path.stem.split('-')[1]), c


def recorded(call_file):
    d = get(call_file)
    ch = d['response']['choices'][0]
    return {'source': str(call_file.relative_to(ROOT)), 'content': ch['message']['content'],
            'finish': ch['finish_reason'], 'recorded_prompt': d['request']['messages'][-1]['content']}


def check_history(calls_dir, k):
    """The history sent at call k must be exactly the recorded prompts and canned responses before it."""
    msgs = get(calls_dir / f'call-{k:05d}.json')['request']['messages']
    hist = []
    for i in range(k):
        r = recorded(calls_dir / f'call-{i:05d}.json')
        hist += [{'role': 'user', 'content': r['recorded_prompt']}, {'role': 'assistant', 'content': r['content']}]
    assert [{'role': m['role'], 'content': m['content']} for m in msgs[:-1]] == hist, f'history mismatch at {calls_dir}'


def plan(rid, kind):
    dest = run_path(rid)
    labels = get(run_path(PROBE) / 'labels.json')['contexts']
    from keyturn_probe import TASKS
    tasks = {t['ctx']: get(run_path('eval-coldstart-chatml') / 'trials' / f"{t['trial']}.json")['task'] for t in TASKS}
    items = []
    for ci, ctx in enumerate(CONTEXTS):
        calls_dir, k, c = origin(ctx)
        check_history(calls_dir, k)
        prefix = [recorded(calls_dir / f'call-{i:05d}.json') for i in range(k)]
        key_prompt = get(calls_dir / f'call-{k:05d}.json')['request']['messages'][-1]['content']
        if kind == 'smoke':
            n_calls = len(list(calls_dir.glob('call-*.json')))
            full = [recorded(calls_dir / f'call-{i:05d}.json') for i in range(n_calls)]
            pick = next(r['j'] for r in labels[ctx]['rows'] if r['label'] == 1)
            todo = [('replay', None, full), ('cand', pick, None)]
        else:
            todo = [('cand', j, None) for j in range(c['n'])]
        for what, j, canned in todo:
            if what == 'cand':
                s = get(run_path(PROBE) / 'samples' / ctx / f's{j:03d}.json')
                canned = prefix + [{'source': f'runs/{PROBE}/samples/{ctx}/s{j:03d}.json', 'content': s['text'],
                                    'finish': s['finish_reason'], 'recorded_prompt': key_prompt}]
                iid = f'{ctx}--s{j:03d}'
                seed = SEED_BASE + ci * 200_000_000 + j * 1_000_000
            else:
                iid = f'{ctx}--full-replay'
                seed = SEED_BASE + ci * 200_000_000 + 199 * 1_000_000
            spec = dest / 'specs' / f'{iid}.json'
            put(spec, {'item': iid, 'context': ctx, 'key_call': k, 'candidate': j, 'responses': canned})
            items.append({'id': iid, 'context': ctx, 'task': tasks[ctx], 'candidate': j, 'kind': what,
                          'key_call': k, 'n_canned': len(canned), 'seed': seed,
                          'spec': str(spec.relative_to(ROOT))})
    # interleave contexts so one task does not occupy the whole pool
    items.sort(key=lambda i: (i['candidate'] or 0, CONTEXTS.index(i['context'])))
    put(dest / 'plan.json', {'created_at': now(), 'kind': kind, 'definition': __doc__, 'contexts': CONTEXTS,
                             'probe_run': PROBE, 'concurrency': CONCURRENCY, 'items': items})
    put(dest / 'evaluation-plan.json', {'jobs': [{'id': i['id'], 'label': i['id'], 'total_trials': 1} for i in items]})
    print('PLANNED', rid, len(items))


def harbor_config(rid, item, endpoint):
    import audit_eval as ae
    cfg = ae.get(ae.NATIVE / 'production/harbor-native-template.json')
    dest = run_path(rid)
    cfg.update(job_name=item['id'], jobs_dir=str(dest / 'jobs'), n_attempts=1, n_concurrent_trials=1,
               timeout_multiplier=1.0, datasets=[], tasks=[{'path': str(ae.TASKS / item['task'])}])
    cfg['retry']['max_retries'] = 0
    cfg['verifier']['max_timeout_sec'] = ae.CFG['verifier_timeout_sec']
    a = cfg['agents'][0]
    a.update(name=None, import_path='replay_agent:ReplayTerminus2',
             model_name='hosted_vllm/' + ae.CFG['served_model'], max_timeout_sec=ae.CFG['agent_timeout_sec'])
    s = ae.CFG['sampling']
    a['kwargs'].update(api_base=endpoint, temperature=s['temperature'], probe_seed=item['seed'],
                       replay_spec=item['spec'], collect_rollout_details=True, enable_episode_logging=True,
                       trajectory_dump_cadence='per_turn', store_all_messages=True, interleaved_thinking=False)
    a['kwargs']['llm_kwargs'].update(top_p=s['top_p'], top_k=s['top_k'])
    a['kwargs']['model_info'].update(max_input_tokens=ae.CFG['max_input_tokens'],
                                     max_output_tokens=ae.CFG['max_output_tokens'])
    return cfg


def summarize(records, total):
    scored = [r['reward'] for r in records if r.get('reward') is not None]
    by = {}
    for r in records:
        b = by.setdefault(r['context'], {'done': 0, 'pass': 0, 'missing': 0})
        b['done'] += 1
        b['pass'] += int(r.get('reward') == 1.0)
        b['missing'] += int(r.get('reward') is None)
    return {'trials_done': len(records), 'trials_planned': total, 'full_pass': sum(x == 1.0 for x in scored),
            'missing_reward': len(records) - len(scored), 'by_context': by}


def run(rid):
    import audit_eval as ae
    ae.harbor_config = harbor_config   # run_trial builds the Harbor config through this module global
    dest = run_path(rid)
    endpoint = ae.current_endpoint(force=True)
    plan = get(dest / 'plan.json')
    items = plan['items']
    put(dest / 'state.json', {'state': 'running', 'stage': 'continuations', 'updated_at': now(), 'endpoint': endpoint})
    records = []
    with ThreadPoolExecutor(max_workers=plan.get('concurrency', CONCURRENCY)) as pool:
        futures = {pool.submit(ae.run_trial, rid, it, endpoint): it for it in items}
        for fut in as_completed(futures):
            it = futures[fut]
            try:
                r = {**it, **fut.result()}
            except Exception as e:  # recorded by marker absence; never replaced
                print('TRIAL_ERROR', it['id'], repr(e), flush=True)
                continue
            records.append(r)
            m = summarize(records, len(items))
            put(dest / 'progress.json', {'done': len(records), 'total': len(items), 'stage': 'continuations',
                                         'updated_at': now(), **{k: v for k, v in m.items() if k != 'by_context'}})
            print('TRIAL', r['id'], r.get('exception'), r.get('reward'), flush=True)
    records.sort(key=lambda r: r['id'])
    put(dest / 'result.json', {'metrics': summarize(records, len(items)), 'trials': records,
                               'score_policy': 'raw verifier reward; missing stays null'})
    put(dest / 'complete.json', {'at': now()})
    put(dest / 'state.json', {'state': 'succeeded', 'stage': 'complete', 'updated_at': now(), 'finished_at': now()})


if __name__ == '__main__':
    rid, cmd = sys.argv[1], sys.argv[2]
    if cmd == 'plan':
        plan(rid, sys.argv[3])
    elif cmd == 'run':
        run(rid)
    else:
        raise SystemExit(f'unknown command {cmd}')
