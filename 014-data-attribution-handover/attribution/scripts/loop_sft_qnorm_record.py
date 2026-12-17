"""Board records for causal test 2 from real outputs.

    loop_sft_qnorm_record.py train   runs/loop-sft-qnorm: train-<cond>.json -> curves, result.json, run.json, state
    loop_sft_qnorm_record.py eval    runs/loop-sft-qnorm-eval: result.json (loop_sft_qnorm_eval.py) -> run.json, state
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path  # noqa: E402

CONDS = ['top', 'top_s2', 'ctrl_a', 'ctrl_a_s2', 'ctrl_b']


def train():
    d = run_path('loop-sft-qnorm')
    plan = get(d / 'plan.json')
    (d / 'curves').mkdir(exist_ok=True)
    metrics, per = {}, {}
    for c in CONDS:
        tr = get(d / f'train-{c}.json')
        steps = [h for h in tr['log_history'] if 'loss' in h]
        with open(d / 'curves' / f'{c}.jsonl', 'w') as f:
            for h in steps:
                f.write(json.dumps({'current_steps': h['step'], 'total_steps': tr['global_step'], 'loss': h['loss'],
                                    'lr': h['learning_rate'], 'grad_norm': h['grad_norm'], 'epoch': h['epoch']}) + '\n')
        r = tr['train_results']
        metrics[f'{c}_train_loss'] = r['train_loss']
        per[c] = {'global_step': tr['global_step'], 'train_loss': r['train_loss'], 'first_step_loss': steps[0]['loss'],
                  'last_step_loss': steps[-1]['loss'], 'train_runtime_s': r['train_runtime'], 'finished_at': tr['at'],
                  'seed': plan['seeds'][c], **plan['describe'][c]}
    metrics['optimizer_steps'] = per['top']['global_step']
    put(d / 'result.json', {
        'metrics': metrics, 'conditions': per, 'balance_smd_raw_top_sd': plan['balance_smd_raw_top_sd'], 'at': now(),
        'protocol': 'scripts/loop_sft.py qplan/data (LOOP_SFT_RUN=loop-sft-qnorm), configs/loop-sft-qnorm/<cond>.yaml, '
                    'scripts/run_loop_sft.sh; 128 rows, 2 epochs, global batch 16, same recipe as runs/loop-sft',
        'limitations': [
            'continued SFT uses cutoff 32768 like upstream; covariates come from the 32K-patched index records '
            '(qwen3_nothink rendering without the 4 empty-think tokens per turn)',
            'two training seeds for top and for ctrl_a, one for ctrl_b; 16 optimizer steps from the released '
            'checkpoint, not a retraining with the rows removed']})
    put(d / 'state.json', {'state': 'succeeded', 'stage': 'complete', 'updated_at': now(),
                           'finished_at': max(p['finished_at'] for p in per.values()),
                           'conditions': {c: 'succeeded' for c in CONDS}})
    run = get(d / 'run.json')
    run['status'] = 'succeeded'
    run['metrics'] = metrics
    run['sources'].update({'metrics': 'runs/loop-sft-qnorm/curves/top.jsonl', 'results': 'runs/loop-sft-qnorm/result.json'})
    run['artifacts'] = [{'label': '条件、匹配与平衡', 'path': 'runs/loop-sft-qnorm/plan.json'},
                        {'label': '数据摘要', 'path': 'runs/loop-sft-qnorm/data-summary.json'},
                        {'label': '格式核对（与第一次因果检验的共享行逐字节一致）', 'path': 'runs/loop-sft-qnorm/format-check.json'},
                        {'label': '训练结果与限制', 'path': 'runs/loop-sft-qnorm/result.json'}]
    run['artifacts'] += [{'label': f'训练曲线 {c}', 'path': f'runs/loop-sft-qnorm/curves/{c}.jsonl'} for c in CONDS]
    put(d / 'run.json', run)
    print(json.dumps(per, indent=1))


def evaluate():
    d = run_path('loop-sft-qnorm-eval')
    res = get(d / 'result.json')
    total = sum(x['n'] for x in get(d / 'top' / 'resample-plan.json')['contexts'])
    for c in CONDS:
        prog = get(d / c / 'progress.json')
        n = len(list((d / c / 'samples').glob('*/s*.json')))
        assert n == total == prog['done'] and prog['failures'] == 0, (c, n, prog)
        st = get(d / c / 'state.json') if (d / c / 'state.json').exists() else {}
        logs = sorted((d / c / 'attempts').glob('*.client.log'))   # <host>-<YYYYmmddTHHMMSSZ>.client.log
        stamp = logs[0].name.split('-')[-1].split('.')[0] if logs else None
        started = (f'{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}T{stamp[9:11]}:{stamp[11:13]}:{stamp[13:15]}+00:00'
                   if stamp else None)
        put(d / c / 'state.json', {**st, 'state': 'succeeded', 'stage': 'complete', 'finished_at': prog['updated_at'],
                                   'updated_at': now(), 'samples': n, 'scored_by': 'scripts/loop_sft_qnorm_eval.py'})
        put(d / 'jobs' / c / 'result.json', {
            'n_total_trials': total, 'started_at': started, 'finished_at': prog['updated_at'],
            'stats': {'n_completed_trials': n, 'n_running_trials': 0, 'n_errored_trials': 0, 'n_cancelled_trials': 0,
                      'n_retries': 0, 'evals': {}},
            'note': 'board counter for runs/loop-sft-qnorm-eval/<cond>/samples; a "trial" is one single-turn resample; '
                    'no task reward, so no passes are reported; labels and rates in runs/loop-sft-qnorm-eval/result.json'})
    run = get(d / 'run.json')
    run['status'] = 'succeeded'
    run['metrics'] = res['metrics']
    run['sources']['results'] = 'runs/loop-sft-qnorm-eval/result.json'
    run['artifacts'] = [{'label': '判定、配对 bootstrap 与预设主检验', 'path': 'runs/loop-sft-qnorm-eval/result.json'},
                        {'label': '结果文本摘要', 'path': 'runs/loop-sft-qnorm-eval/result.txt'},
                        {'label': '采样计划（top）', 'path': 'runs/loop-sft-qnorm-eval/top/resample-plan.json'},
                        {'label': '复用的 base / random / random_len 结果来源', 'path': 'runs/loop-sft-eval/result.json'},
                        {'label': '评分脚本', 'path': 'scripts/loop_sft_qnorm_eval.py'}]
    put(d / 'run.json', run)
    put(d / 'state.json', {'state': 'succeeded', 'stage': 'scored', 'updated_at': now(), 'finished_at': now(),
                           'primary_passed': res['primary']['passed']})
    print(json.dumps(res['primary'], indent=1))


if __name__ == '__main__':
    {'train': train, 'eval': evaluate}[sys.argv[1]]()
