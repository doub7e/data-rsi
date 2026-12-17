"""Board record for runs/loop-sft from the real trainer outputs (train-<cond>.json) and composition.json."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import now, put, run_path  # noqa: E402

CONDS = ['top', 'bottom', 'random', 'random_len', 'top_short']
d = run_path('loop-sft')
comp = json.load(open(d / 'composition.json'))
(d / 'curves').mkdir(exist_ok=True)
metrics, per = {}, {}
for c in CONDS:
    tr = json.load(open(d / f'train-{c}.json'))
    steps = [h for h in tr['log_history'] if 'loss' in h]
    with open(d / 'curves' / f'{c}.jsonl', 'w') as f:
        for h in steps:
            f.write(json.dumps({'current_steps': h['step'], 'total_steps': tr['global_step'], 'loss': h['loss'],
                                'lr': h['learning_rate'], 'grad_norm': h['grad_norm'], 'epoch': h['epoch']}) + '\n')
    r = tr['train_results']
    metrics[f'{c}_train_loss'] = r['train_loss']
    per[c] = {'global_step': tr['global_step'], 'train_loss': r['train_loss'], 'first_step_loss': steps[0]['loss'],
              'last_step_loss': steps[-1]['loss'], 'train_runtime_s': r['train_runtime'], 'finished_at': tr['at'],
              'target_tokens_within_32768_share': comp['conditions'][c]['target_tokens_within_cutoff_share']}
metrics['optimizer_steps'] = 16
metrics['top_target_tokens_within_32768_percent'] = 100 * comp['conditions']['top']['target_tokens_within_cutoff_share']
put(d / 'result.json', {
    'metrics': metrics, 'conditions': per, 'at': now(),
    'protocol': 'scripts/loop_sft.py (plan/data), configs/loop-sft/<cond>.yaml, scripts/run_loop_sft.sh; 128 rows, 2 epochs, global batch 16',
    'limitations': [
        'cutoff_len 32768 (same as the upstream ColdStart run) drops every turn that starts after token 32,768: '
        'top keeps 64% of its target tokens, and in the 12 decomposed top rows a median 92% of the LoRIF score comes from '
        'those dropped turns, so this run does not train on most of the content the trajectory index credited',
        'top_short: kept-token share reported on the unedited rendering; shortening lets more late turns fit',
        'one training seed per condition; 16 optimizer steps at constant lr 2e-5 from the released checkpoint']})
put(d / 'state.json', {'state': 'succeeded', 'stage': 'complete', 'started_at': '2026-12-06T08:22:11+00:00',
                       'finished_at': max(p['finished_at'] for p in per.values()), 'updated_at': now(),
                       'conditions': {c: 'succeeded' for c in CONDS}})
run = json.load(open(d / 'run.json'))
run['status'] = 'succeeded'
run['sources'].update({'metrics': 'runs/loop-sft/curves/top.jsonl', 'results': 'runs/loop-sft/result.json'})
arts = [a for a in run['artifacts'] if a['path'] not in {'runs/loop-sft/composition.json', 'runs/loop-sft/result.json'}
        and not a['path'].startswith('runs/loop-sft/curves/')]
arts += [{'label': '训练结果与限制', 'path': 'runs/loop-sft/result.json'},
         {'label': '各组实际训练内容（思考长度、32K 截断、归因位置）', 'path': 'runs/loop-sft/composition.json'}]
arts += [{'label': f'训练曲线 {c}', 'path': f'runs/loop-sft/curves/{c}.jsonl'} for c in CONDS]
run['artifacts'] = arts
put(d / 'run.json', run)
print(json.dumps(per, indent=1))
