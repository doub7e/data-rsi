"""Progress of runs/keyturn-arms-eval for the board: generated samples over (arms x contexts x n) of its frozen
evaluation-plan.json, counted from the sample files on disk (CPU; run by Claude whenever the evaluation is checked)."""
import json
import os
import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
d = ROOT / 'runs/keyturn-arms-eval'
plan = json.loads((d / 'evaluation-plan.json').read_text())
per = {}
for a in plan['arms']:
    per[a] = sum(sum(1 for j in range(c['n']) if (d / a / 'samples' / c['id'] / f's{j:03d}.json').exists()) for c in plan['contexts'])
total = len(plan['arms']) * sum(c['n'] for c in plan['contexts'])
labelled = [a for a in plan['arms'] if (d / a / 'labels.json').exists()]
out = {'done': sum(per.values()), 'total': total, 'stage': 'resample + rubric labels', 'per_arm': per, 'arms_labelled': labelled,
       'updated_at': datetime.datetime.now(datetime.timezone.utc).isoformat()}
tmp = d / 'progress.json.tmp'
tmp.write_text(json.dumps(out, indent=1) + '\n')
os.replace(tmp, d / 'progress.json')
print(out)

# board summaries runs/keyturn-arms-eval/jobs/<arm>/result.json (counts of generated samples; once an arm is labelled,
# its rubric labels grouped per context: "1.0" pass, "0.0" fail, "None" unscorable). Not agent trajectories: the
# per-sample texts stay in <arm>/samples/<ctx>/s###.json.
for a in plan['arms']:
    jd = d / 'jobs' / a
    jd.mkdir(parents=True, exist_ok=True)
    tot = sum(c['n'] for c in plan['contexts'])
    evals = {}
    lab = d / a / 'labels.json'
    if lab.exists():
        L = json.loads(lab.read_text())['contexts']
        for c, v in L.items():
            g = {}
            for r in v['rows']:
                g.setdefault(str(float(r['label'])) if r['label'] is not None else 'None', []).append(f"{c}__s{r['j']:03d}")
            evals[c] = {'reward_stats': {'reward': g}}
    res = {'n_total_trials': tot, 'started_at': None,
           'finished_at': json.loads(lab.read_text())['at'] if lab.exists() else None,
           'stats': {'n_completed_trials': per[a], 'n_running_trials': 0, 'n_errored_trials': 0, 'n_cancelled_trials': 0,
                     'n_retries': 0, 'evals': evals}}
    t = jd / 'result.json.tmp'
    t.write_text(json.dumps(res, indent=1) + '\n')
    os.replace(t, jd / 'result.json')
