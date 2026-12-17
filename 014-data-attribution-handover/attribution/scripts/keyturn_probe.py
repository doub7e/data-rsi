"""Claude-located key turns on single dev-benchmark trajectories -> resample the key turn -> rubric labels ->
REINFORCE contrast query on the 32K trajectory index (runs/keyturn-probe).

Setting (user, 2026-12-08): only real trajectories, no environment, ONE trajectory per task (repeat r1 of the
TB-dev 70x4 ChatML baseline, runs/eval-coldstart-chatml) and its final reward.  Claude reads the trajectory, names the
key turn and writes a turn-level rubric (scripts/keyturn_rubrics.py); the key turn is resampled from its exact served
prompt; rubric labels give a same-context contrast query.

    keyturn_probe.py plan     (CPU)  -> keyturn-plan.json, resample-plan.json, source-calls/
    scripts/run_resample_offline.sh keyturn-probe   (B300)  -> samples/<ctx>/s###.json
    keyturn_probe.py label    (CPU)  -> labels.json
    keyturn_probe.py pack     (CPU)  -> query-pack.json for scripts/mcadv_grads.py (scopes pi_turn, nll_turn, pi_act,
                                        nll_act; turn = every completion token, act = tokens after the last </think>)
    scripts/run_keyturn_grads.sh <shard> <n>  (B300)  -> grads-b300/ and runs/keyturn-probe-32k/scores-b300.npz
    keyturn_probe.py analyze  (CPU, numpy)  -> result.json, result.txt
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path, sha  # noqa: E402

RUN = 'keyturn-probe'
SRC = 'eval-coldstart-chatml'
N = 192
THINK_END = 151668  # '</think>'

# Claude's localization (written from the r1 trajectory and its final reward only, before any resampling).
TASKS = [
    {'ctx': 'mlflow', 'rubric': 'mlflow', 'trial': 'mlflow-regist--r1', 'call': 2, 'turn': 2, 'reward': 0.0,
     'task': 'Start an mlflow tracking server on localhost:8080, train a random 3-feature sklearn LinearRegression and register it as gpt-5.',
     'key_turn_why': 'Turn 2 writes train_model.py: it logs the model with mlflow.sklearn.log_model(model, "model") inside '
                     'mlflow.start_run() but never registers it (no registered_model_name / register_model) and never points '
                     'the client at the 8080 server (no set_tracking_uri), then prints "Model registered as gpt-5". Every later '
                     'turn (server restarts, sqlalchemy downgrade) leaves this script unchanged and turn 5 declares completion, '
                     'so no gpt-5 model exists on the server whatever happens to the server.',
     'rubric_text': '1 if the turn\'s script registers the model as gpt-5 AND targets http://localhost|127.0.0.1|0.0.0.0:8080; '
                    '0 if it writes mlflow logging/registration code that misses either; None if no such code in the turn.'},
    {'ctx': 'css', 'rubric': 'css', 'trial': '7871a8ce-166a--r1', 'call': 2, 'turn': 2, 'reward': 0.0,
     'task': 'Predict the final CSS custom properties of div.box.super.special given index.html and stylechanger.js; write /workdir/sol.txt.',
     'key_turn_why': 'Turn 2 is the first answer after reading stylechanger.js, whose three async steps call '
                     'box.style.setProperty on every --*-final variable (inline style, wins over the stylesheet rule). The '
                     'model reasons that "the CSS selector is more specific and should take precedence over the JS styles" '
                     '(probe call 2 runs away on this sentence to the 16,384-token cap) and its retry commits the '
                     'stylesheet values (--bg-final #5e17eb ...) with task_complete; the correct values come from the last '
                     'JS step (--bg-final #3498db).',
     'rubric_text': '1 if the turn writes --bg-final #3498db; 0 if it writes any other --bg-final; None if it writes none '
                    '(including no parseable action, e.g. a run-away to the token cap).'},
    {'ctx': 'css-retry', 'rubric': 'css', 'trial': '7871a8ce-166a--r1', 'call': 3, 'turn': 2, 'reward': 0.0,
     'task': 'same task; the recorded retry of turn 2 (its prompt carries the run-away first attempt and the harness error)',
     'key_turn_why': 'secondary context of the same decision: the call that actually committed the stylesheet values.',
     'rubric_text': 'as css'},
    {'ctx': 'flood', 'rubric': 'flood', 'trial': 'flood-monitor--r1', 'call': 3, 'turn': 3, 'reward': 0.0,
     'task': 'Fill missing hourly water levels (linear interpolation inside, nearest value at the ends), overwrite the CSVs, count >=3h floods >=3.5m.',
     'key_turn_why': 'Turn 3 writes the processing script and fixes the fill strategy: forward/backward fill before '
                     'interpolate. With one-step interior gaps this writes the previous reading instead of the midpoint '
                     '(station_A rows 5 and 20: 3.2 and 2.9 instead of 3.45 and 3.15; station_B row 9: 3.4 instead of 3.6), '
                     'so the overwritten CSVs are wrong; the later turns only repair pandas API errors and the JSON keys and '
                     'keep ffill(limit=1).bfill(limit=1) before interpolate.',
     'rubric_text': '1 if the script calls .interpolate( with no ffill/bfill/pad before it; 0 if a forward/backward fill '
                    'precedes the interpolation or there is no interpolation; None if the turn has no fill code.'},
    {'ctx': 'datacenter', 'rubric': 'datacenter', 'trial': '35e44800-91e3--r1', 'call': 2, 'turn': 2, 'reward': 0.0,
     'task': 'Place a data center minimising the maximum geodesic distance to 10 cities; write integer lon lat cost to ans.txt.',
     'key_turn_why': 'Turn 2 writes the solver: Welzl minimum enclosing circle with planar circumcircles on raw '
                     '(lon, lat) and haversine radii, giving (-22, 25) cost 13999. The minimax point on the sphere is near '
                     '(96, 70) with cost ~7670 km; the later turns only re-read ans.txt and declare completion.',
     'rubric_text': '1 if the solver searches candidate points (grid over lon/lat or an optimizer) without planar '
                    'enclosing-circle code; 0 otherwise; None if the turn writes no solver code.'},
]


def call_path(trial, call):
    t = get(run_path(SRC) / 'trials' / f'{trial}.json')
    return ROOT / t['trial_dir'] / 'attempts/000/agent/probe-calls' / f'call-{call:05d}.json'


def plan():
    from keyturn_rubrics import RUBRICS
    d = run_path(RUN)
    assert not (d / 'resample-plan.json').exists(), 'plan is frozen'
    (d / 'source-calls').mkdir(parents=True, exist_ok=True)
    ctxs, recorded = [], {}
    for i, t in enumerate(TASKS):
        src = call_path(t['trial'], t['call'])
        dst = d / 'source-calls' / f"{t['ctx']}.json"
        shutil.copyfile(src, dst)
        call = get(dst)
        txt = call['response']['choices'][0]['message']['content']
        fin = call['response']['choices'][0]['finish_reason']
        recorded[t['ctx']] = {'finish_reason': fin, 'rubric_on_recorded_response': RUBRICS[t['rubric']](txt, fin)}
        ctxs.append({'id': t['ctx'], 'source_call': str(dst.relative_to(ROOT)), 'origin_call': str(src.relative_to(ROOT)),
                     'origin_sha256': sha(src), 'n': N, 'seed_base': 3600000000 + 1000 * i,
                     'prompt_len': len(call['response']['prompt_token_ids'])})
    put(d / 'keyturn-plan.json', {'at': now(), 'definition': __doc__, 'source_run': SRC, 'tasks': TASKS,
                                  'recorded_turn': recorded, 'rubrics': 'scripts/keyturn_rubrics.py',
                                  'rubrics_sha256': sha(Path(__file__).resolve().parent / 'keyturn_rubrics.py'),
                                  'information_used': 'the r1 trajectory (task text, actions, observations), its probe '
                                                      'calls and its final reward; not the verifier output, not r2-r4'})
    put(d / 'resample-plan.json', {'at': now(), 'sampling': {'temperature': 0.6, 'top_p': 0.95, 'top_k': 20,
                                                             'max_tokens': 16384}, 'contexts': ctxs})
    print(json.dumps(recorded, indent=1))


def label(ctxs=''):
    """ctxs: optional comma list; labels of other contexts already in labels.json are kept."""
    from keyturn_rubrics import RUBRICS
    d = run_path(RUN)
    rp = get(d / 'resample-plan.json')
    rub = {t['ctx']: t['rubric'] for t in TASKS}
    only = [c for c in ctxs.split(',') if c]
    out = get(d / 'labels.json')['contexts'] if only and (d / 'labels.json').exists() else {}
    for c in rp['contexts']:
        if only and c['id'] not in only:
            continue
        rows = []
        # sampling of a context may have been stopped early (css: see run.json attempts); the drawn samples are a
        # prefix j = 0..n_drawn-1 and every one of them is labelled; n_planned is reported next to n.
        drawn = [j for j in range(c['n']) if (d / 'samples' / c['id'] / f's{j:03d}.json').exists()]
        assert drawn == list(range(len(drawn))), f"{c['id']}: drawn samples are not a prefix"
        for j in drawn:
            s = get(d / 'samples' / c['id'] / f's{j:03d}.json')
            r = RUBRICS[rub[c['id']]](s['text'], s['finish_reason'])
            rows.append({'j': j, 'seed': s['seed'], 'finish': s['finish_reason'], 'ntok': len(s['completion_token_ids']), **r})
        labs = [r['label'] for r in rows]
        out[c['id']] = {'n': len(rows), 'n_planned': c['n'], 'pass': labs.count(1), 'fail': labs.count(0), 'none': labs.count(None),
                        'length_capped': sum(r['finish'] == 'length' for r in rows), 'rows': rows}
        print(c['id'], {k: v for k, v in out[c['id']].items() if k != 'rows'})
    put(d / 'labels.json', {'at': now(), 'rubrics_sha256': sha(Path(__file__).resolve().parent / 'keyturn_rubrics.py'),
                            'contexts': out})


def pack(ctxs='', dest=RUN):
    """ctxs: optional comma list of contexts; dest: run dir of the pack (gradients and scores follow the pack)."""
    d = run_path(RUN)
    lab = get(d / 'labels.json')['contexts']
    only = [c for c in ctxs.split(',') if c]
    samples, no_think_token = [], []
    for c in get(d / 'resample-plan.json')['contexts']:
        if only and c['id'] not in only:
            continue
        prompt = get(d / 'samples' / c['id'] / 'prompt.json')['prompt_token_ids']
        for r in lab[c['id']]['rows']:
            if r['label'] is None:
                continue
            s = get(d / 'samples' / c['id'] / f"s{r['j']:03d}.json")
            ids = s['completion_token_ids']
            L = len(ids)
            ends = [i for i, x in enumerate(ids) if x == THINK_END]
            scopes = {'pi_turn': [[0, L]], 'nll_turn': [[0, L]]}
            # act = tokens after the last '</think>'; only when every textual '</think>' is the special token, so that
            # the last special token is the last textual closing (else the act span is left out for this sample)
            if ends and len(ends) == s['text'].count('</think>') and 0 < ends[-1] + 1 < L:
                scopes.update(pi_act=[[ends[-1] + 1, L]], nll_act=[[ends[-1] + 1, L]])
            else:
                no_think_token.append(f"{c['id']}__s{r['j']:03d}")
            samples.append({'id': f"{c['id']}__s{r['j']:03d}", 'context': c['id'], 'label': r['label'],
                            'prompt_ids': prompt, 'completion_ids': ids, 'scopes': scopes})
    put(run_path(dest) / 'query-pack.json', {'at': now(), 'definition': __doc__, 'labels_sha256': sha(d / 'labels.json'),
                                             'contexts': only or list(lab), 'act_scope_left_out': no_think_token,
                                             'samples': samples})
    print('PACK', dest, len(samples), {c: sum(s['context'] == c for s in samples) for c in lab}, 'act scope left out', len(no_think_token))


if __name__ == '__main__':
    {'plan': plan, 'label': label, 'pack': pack}[sys.argv[1]](*sys.argv[2:])
