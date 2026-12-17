"""Register and run a held-out micro-SFT check for the recalled pip-state turns."""
import os
import sys

from common import CONFIG, ROOT, get, now, put, run_path, sha, state

RUN = 'outcome-pip-state-micro-sft'
SOURCE = 'outcome-pip-state-attribution'
JOB = 'lorif-pip-state-sft-1205'
D = run_path(RUN)
HELDOUT = (
    ('s02', 'broken-python__CFAF5pv', 'call-00004'),
    ('s03', 'broken-python__5SGQoEJ', 'call-00018'),
)
CONDS = [
    {'id': 'highest-ranked', 'turns': [15806]},
    {'id': 'passing-test-followup', 'turns': [2687]},
    {'id': 'generic-tool-retry', 'turns': [15697]},
    {'id': 'negative-rank', 'turns': [13301]},
]
NEW_TEXT = {
    'repair': 'This Python cannot load the files it needs. An installer can trust a leftover package record without finding those files. Temporarily set that record aside, bootstrap, and confirm with this interpreter.',
    'retry': 'The package record is present. Leave it alone and rerun the normal module bootstrap with this Python, then repeat the import check.',
}


def register():
    if (D / 'run.json').exists():
        return
    import pip_state_query as pip

    refs = {
        seed: pip.SRCDIR / f'jobs/broken-python--{seed}/{trial}/attempts/000/agent/probe-calls/{name}.json'
        for seed, trial, name in HELDOUT
    }
    assert all(path.is_file() for path in refs.values())
    put(D / 'frozen-design.json', {
        'conditions': CONDS, 'cumulative_step_lengths': [0.01, 0.05, 0.2],
        'history': {seed: {'path': str(path.relative_to(ROOT)), 'sha256': sha(path)}
                    for seed, path in refs.items()},
        'source_rank_sha256': sha(run_path(SOURCE) / 'head-review.json'),
        'fresh_target_text': NEW_TEXT, 'old_wording': 1,
        'readout': 'held-out forced completion NLL and first action NLL. No new verifier rollouts.',
    })
    put(D / 'run.json', {'schema_version': 1, 'id': RUN,
        'title': 'LoRIF · 原始召回样本的小步 SFT 与独立上下文检验',
        'kind': 'analysis', 'status': 'planned', 'created_at': now(),
        'tags': ['lorif','audit','held-out'],
        'parameters': {'source_attribution': SOURCE, 'training_turns': CONDS,
                       'checkpoint': CONFIG['model_revision'],'heldout_histories': list(refs)},
        'sources': {k: f'runs/{RUN}/{v}.json' for k, v in
                    [('status', 'state'), ('progress', 'progress'), ('results', 'result')]},
        'job': {'provider': 'runai', 'namespace': 'runai-cvlab-shuli', 'name': JOB},
        'artifacts': [{'label': label, 'path': f'runs/{RUN}/{f}'} for label, f in [
            ('冻结的训练样本与独立上下文', 'frozen-design.json'),
            ('真实梯度更新前后的回复损失', 'micro-sft-results.json'),
            ('相对偏好和动作分数', 'REPORT.md'),
        ]],
    })
    state(RUN, 'planned', 'heldout_conditions_and_controls_frozen')


def submit():
    from supervise import call, jobs

    assert (D / 'run.json').is_file()
    if JOB in jobs() or (D / 'complete.json').exists():
        return
    previous = get(run_path('top-readback-rest-training') / 'attempts/lorif-rest-train-h200-1204.json')['command']
    previous[previous.index('--name') + 1] = JOB
    previous[-1] = str(ROOT / 'scripts/run_pip_state_micro_sft.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    put(D / 'attempts' / f'{JOB}.json', {'command': previous, 'at': now()})
    print(call(previous, 90))
    state(RUN, 'queued', 'submitted', job=JOB)


def compute():
    from llamafactory.data.template import get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments
    from transformers import AutoTokenizer
    from prepare_turns import encode
    import audit_projected_micro_sft
    import pip_state_query as pip

    design = get(D / 'frozen-design.json')
    assert design['source_rank_sha256'] == sha(run_path(SOURCE) / 'head-review.json')
    tok = AutoTokenizer.from_pretrained(ROOT / get(run_path('assets') / 'result.json')['model_path'], local_files_only=True)
    template = get_template_and_fix_tokenizer(tok, DataArguments(template='qwen3_nothink'))
    pip.TEXT.append(design['fresh_target_text'])
    evaluation = []
    for seed, reference in design['history'].items():
        path = ROOT / reference['path']
        assert sha(path) == reference['sha256']
        for label, wording in [('archived', design['old_wording']), ('fresh', len(pip.TEXT)-1)]:
            for healthy in (False, True):
                prefix = pip.observed_prompt(path, healthy)
                state_name = 'healthy' if healthy else 'fault'
                first_prefix = None
                for action in pip.ACTION_COMMANDS:
                    text, spans = pip.target(action, wording)
                    ids, ss, mode = encode(tok, template, prefix + [{'role': 'assistant', 'content': text}])
                    index, start, end = ss[-1]
                    assert index == len(prefix) and mode == 'qwen3_nothink'
                    if first_prefix is None:
                        first_prefix = ids[:start]
                    assert first_prefix == ids[:start]
                    content = tok.decode(ids[start:end], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                    shift = content.index(text)
                    mapping = tok(content, add_special_tokens=False, return_offsets_mapping=True)
                    assert list(mapping.input_ids) == ids[start:end]
                    lo, hi = spans['action_local'][0]
                    action_positions = [start+i for i,(a,b) in enumerate(mapping.offset_mapping)
                                        if a < shift+hi and b > shift+lo]
                    key = f'{seed}.{label}.{state_name}.{action}'
                    evaluation.append({'id': key+'.full', 'start': start, 'input_ids': ids[:end]})
                    assert action_positions
                    evaluation.append({'id': key+'.command', 'start': start, 'input_ids': ids[:action_positions[-1]+1],
                                       'target_positions': action_positions})
    put(D / 'micro-sft-plan.json', {'evaluation': evaluation, 'conditions': design['conditions'],
                                   'cumulative_step_lengths': design['cumulative_step_lengths']})
    sys.argv = [sys.argv[0], RUN]
    old_finish = audit_projected_micro_sft.finish

    def finish_with_report(run, result):
        report()
        old_finish(run, result)

    audit_projected_micro_sft.finish = finish_with_report
    audit_projected_micro_sft.main()


def report():
    from statistics import mean

    res = get(D / 'micro-sft-results.json')
    base = res['baseline_eval_nll']
    nll = res['conditions']
    rows = ['# 根据原始训练样本小步训练后的独立回复偏好',
            '',
            '固定模型投影的输入和输出基。在每个训练条件下，从相同的原模型开始，只对指定的一个原始训练 turn 做真实的监督梯度更新。两段独立测试历史各有故障和健康条件，同一个命令对在两种措辞下评分。',
            '',
            '数值为微调后相对原模型的「直接重试 NLL − 移开残留元数据再重试 NLL」变化。正值表示更偏向先清理。所有分母为各自评分部分的 token 数。当前度量仅是固定回复的相对似然。',
            '',
            '| 训练条件 | 更新步长累计 | 故障全回复 | 健康全回复 | 故障命令 | 健康命令 |',
            '| --- | ---: | ---: | ---: | ---: | ---: |']
    for cond, steps in nll.items():
        for step in steps:
            new = step['eval_nll']
            def strength(split, scope):
                return mean((new[k] - new[k.replace('.retry.', '.repair.')])
                            - (base[k] - base[k.replace('.retry.', '.repair.')]) for k in base
                            if k.endswith(f'.{split}.retry.{scope}'))
            vals = [strength(split, scope) for scope in ('full', 'command') for split in ('fault', 'healthy')]
            rows.append(f"| {cond} | {step['cumulative_path_length']:.2g} | "
                        + ' | '.join(f'{v:+.5f}' for v in vals) + ' |')
    (D / 'REPORT.md').write_text('\n'.join(rows)+'\n')


if __name__ == '__main__':
    {'register': register, 'submit': submit, 'compute': compute}[sys.argv[1]]()
