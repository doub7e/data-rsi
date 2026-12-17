"""Score the original parser-query winners with thought-only counterfactual edits."""
import re
import sys

from common import CONFIG, ROOT, finish, get, now, progress, put, run_path, sha, state

RUN = 'native-parser-top-mechanism'
SOURCE = run_path('behavior-native-parser-attribution')
DEST = run_path(RUN)
JOB = 'lorif-native-top-mech-1204'
SIDES = ('contrast', 'rejection', 'recovery', 'queue_contribution')
EDITS = {
    11288: ('The quotation marks around Bug Patch end the enclosing string early. I can call it Bug Patch without quotation marks and inspect the commit.',
            'The quotes inside the analysis field are already properly escaped. That JSON formatting is valid, so the error must come from the commit lookup.'),
    10860: ('The pattern uses literal slashes in the wrong representation for transport. Writing the fix in simple echo lines avoids an extra level of interpretation.',
            'The JSON parser already gets correctly escaped backslashes. The regex pattern is fine in the command string, so keep the heredoc and retry the same format.'),
    19696: ('The software mistook the Go example for the outer object. Omit the embedded code and describe it in ordinary words inside the response.',
            'Curly braces in the analysis text are valid and did not cause the JSON parsing errors. Retain the curly-brace code example without changing how it is embedded.'),
}


def register():
    if not (DEST / 'run.json').exists():
        rows = sorted((r for r in get(SOURCE / 'audit-evidence.json')['samples'] if r['exact_rank'] in (1, 2, 3)),
                      key=lambda r: r['exact_rank'])
        assert [r['turn'] for r in rows] == list(EDITS)
        for row in rows:
            raw = row['target']
            a, b = re.match(r'<think>(.*?)</think>', raw, re.S).span(1)
            row['versions'] = {'original': raw, 'repeat': raw}
            for name, thought in zip(('paraphrase', 'reverse_reading'), EDITS[row['turn']]):
                row['versions'][name] = raw[:a] + thought + raw[b:]
            assert all(t.split('</think>', 1)[1] == raw.split('</think>', 1)[1] for t in row['versions'].values())
        put(DEST / 'cases.json', {'source_sha256': sha(SOURCE / 'audit-evidence.json'), 'rows': rows})
        put(DEST / 'run.json', {'schema_version': 1, 'id': RUN, 'title': 'LoRIF · 全库前三训练 turn 的推理和动作贡献',
           'kind': 'analysis', 'status': 'planned', 'created_at': now(),
           'parameters': {'query_run': SOURCE.name, 'full_corpus': 19968, 'unfiltered_exact_top': list(EDITS)},
           'job': {'provider': 'runai', 'namespace': 'runai-cvlab-shuli', 'name': JOB},
           'sources': {k: f'runs/{RUN}/{v}.json' for k, v in [('status','state'), ('progress','progress'), ('results','result')]},
           'artifacts': [{'label': label, 'path': f'runs/{RUN}/{name}'} for name, label in
                         [('cases.json','训练前后回执及冻结改写'), ('scores.json','分段及分支得分'), ('REPORT.md','结果')]]})
        state(RUN, 'planned', 'unfiltered_top_and_edits_frozen')


def submit():
    from supervise import call, jobs

    if JOB not in jobs() and not (DEST / 'complete.json').exists():
        command = get(run_path('top-readback-rest-training') / 'attempts/lorif-rest-train-h200-1204.json')['command']
        command[command.index('--name') + 1] = JOB
        command[-1] = str(ROOT / 'scripts/run_native_top_mechanism.sh').replace('/mnt/cvlab/scratch', '/scratch', 1)
        put(DEST / 'attempts' / f'{JOB}.json', {'at': now(), 'command': command})
        print(call(command, 90))
        state(RUN, 'queued', 'submitted', job=JOB)


def invert(torch, np, cases):
    from attribution_compat import require_attribution_compatibility
    from behavior_native_side_scores import read_queries
    import tbv2_attribution as base

    calibration = get(run_path('pilot') / 'result.json')['projection']
    layers = calibration['layers']
    runtime = get(SOURCE / 'query-runtime.json')
    require_attribution_compatibility(get(run_path('index') / 'attribution-identity.json')['identity'], runtime['identity'])
    keys, weights, elementary = read_queries(get(SOURCE / 'query-plan.json'), get(SOURCE / 'scope-plan.json'),
                                             runtime, layers, torch)
    weights.append([w if key.startswith('fix_async_worker_queue') else 0.0 for key, w in zip(keys, weights[0])])
    assert any(weights[-1])
    coefficients = torch.tensor(weights, device='cuda', dtype=torch.float32)
    shards = get(SOURCE / 'index-snapshot.json')['shards']
    ids = [i for chunk in shards for i in range(chunk['start'], chunk['end'])]
    assert len(ids) == 19968
    pick = [ids.index(turn) for turn in EDITS]
    rows = torch.tensor(pick, device='cuda')
    with np.load(SOURCE / 'audit-scores.npz', allow_pickle=False) as archive:
        assert archive['turn_index'].tolist() == ids
        expected = archive['exact'][:, pick]
    expected = np.vstack([expected, [next(p['weighted_contribution'] for p in r['task_scores']
                                          if p['task'] == 'fix_async_worker_queue') for r in cases]])
    damping = {r['layer']: r['damping'] for r in get(SOURCE / 'curvature-summary.json')['stats']}
    base.RUN, base.DEST = RUN, DEST
    factors = base.stage_factors(shards, layers, len(ids), calibration['turns_ledger_sha256'])
    inverse, right = {}, {}
    total = torch.zeros_like(torch.tensor(expected, device='cuda'))
    start = 0
    for layer in layers:
        name = layer['name']
        a, b = layer['projected_input_dim'], layer['projected_output_dim']
        end = start + a * b
        f = factors.pop(name)
        g = f.to(dtype=torch.float32).dense().flatten(1).double()
        gram = g.T @ g
        gram.diagonal().add_(damping[name])
        q = (coefficients @ elementary[:, start:end].contiguous()).double()
        w = torch.cholesky_solve(q.T.contiguous(), torch.linalg.cholesky(gram)).T.contiguous()
        total += w @ g[rows].T
        inverse[name] = w.float().reshape(len(SIDES), a, b)
        right[name] = f.right[rows].float().contiguous()
        del f, g, gram, q, w
        start = end
    replay = total.cpu().numpy()
    assert np.allclose(replay, expected, rtol=2e-5, atol=2e-6), (replay.tolist(), expected.tolist())
    return inverse, right, replay.T.tolist()


def compute():
    import numpy as np
    import torch
    from attribution_compat import require_attribution_compatibility, require_cuda_profile
    from behavior_wrapper_gpu import encoded
    from collect import Collector, Rows, collect, model_and_attention
    from llamafactory.data.template import get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments
    from top_readback_edit_gpu import collect_group, sources, token_groups
    from transformers import AutoTokenizer

    torch.set_num_threads(4)
    torch.manual_seed(CONFIG['projection_seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    gpu = require_cuda_profile('turn-h200')
    frozen = get(DEST / 'cases.json')
    assert frozen['source_sha256'] == sha(SOURCE / 'audit-evidence.json')
    state(RUN, 'running', 'replaying_exact_curvature_on_full_bank')
    inverse, right, archived = invert(torch, np, frozen['rows'])
    torch.cuda.empty_cache()
    model, attention = model_and_attention()
    assert attention == 'flash_attention_2'
    col = Collector(model)
    gpu.update(model_revision=CONFIG['model_revision'], projection_sha256_by_module=col.projection_hashes)
    require_attribution_compatibility(get(run_path('index') / 'attribution-identity.json')['identity'], gpu)
    tok = AutoTokenizer.from_pretrained(ROOT / get(run_path('assets') / 'result.json')['model_path'], local_files_only=True)
    template = get_template_and_fix_tokenizer(tok, DataArguments(template='qwen3_nothink'))
    saved = Rows()
    turns = {t['index']: t for t in saved.turns if t['index'] in EDITS}
    prefixes = sources(turns)

    def dot(matrices, weights):
        values = torch.stack([(w * matrices[name]).sum((-2, -1)) for name, w in weights.items()]).double()
        return dict(zip(SIDES, values.sum(0).tolist()))

    output = []
    for pos, case in enumerate(frozen['rows']):
        turn = case['turn']
        raw = case['target']
        prefix = prefixes[turn]
        assert prefix[-1]['content'] == raw
        ids, start = encoded(tok, template, prefix, raw)
        assert list(saved.windows(turns[turn])) == [(ids, start)]
        fixed = {name: (w @ right[name][pos]) @ right[name][pos].T for name, w in inverse.items()}
        denominator = len(ids) - start
        groups = {name: [j for j in js if j >= start + 2]
                  for name, js in token_groups(tok, raw, ids, start).items()}
        groups['first_two_tokens'] = [start, start + 1]
        assert sorted(j for js in groups.values() for j in js) == list(range(start, len(ids)))
        parts, versions = {}, {}
        for name, js in groups.items():
            if js:
                collect_group(model, col, ids, js, denominator)
                parts[name] = {'tokens': len(js), 'dense': dot(col.gradients, inverse),
                               'frozen_basis': dot(col.gradients, fixed)}
        for name, target in case['versions'].items():
            new_ids, pos_start = encoded(tok, template, prefix, target)
            assert pos_start == start and new_ids[:start] == ids[:start]
            assert len(new_ids) <= CONFIG['sequence_limit']
            n = len(new_ids) - start
            loss, _ = collect(model, col, [(new_ids, start)], n)
            compressed = {k: left.float().cuda() @ r.float().cuda().T for k, (left, r) in col.factors(4).items()}
            modes = {'dense': dot(col.gradients, inverse), 'frozen_basis': dot(col.gradients, fixed),
                     'rank4': dot(compressed, inverse)}
            versions[name] = {'tokens': n, 'nll': loss, **modes, 'fixed_denominator': {
                mode: {side: value * n / denominator for side, value in scores.items()}
                for mode, scores in modes.items()}}
        expected = dict(zip(SIDES, archived[pos]))
        result = {'turn': turn, 'archived': expected, 'parts': parts, 'versions': versions,
                  'rank4_replay_error': {s: versions['original']['rank4'][s] - expected[s] for s in SIDES},
                  'dense_additivity_error': {s: sum(part['dense'][s] for part in parts.values()) -
                                             versions['original']['dense'][s] for s in SIDES}}
        output.append(result)
        put(DEST / 'scores.json', {'rows': output, 'provenance': gpu})
        progress(RUN, pos + 1, len(EDITS), 'scored_training_reply_and_rewrites')
    for h in col.handles:
        h.remove()
    report(output)


def report(rows):
    lines = ['# 原版 parser query 的全库前三训练 turn', '',
             '两种改写只替换想法正文。训练前缀和结束推理标记之后的 JSON 字节完全相同。', '',
             '| 训练 turn | 原分数 | 首两 token | 想法正文 | JSON analysis | JSON plan | 命令 | 其余格式 |',
             '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        scores = [row['archived']['contrast']] + [row['parts'].get(k, {}).get('frozen_basis', {}).get('contrast', 0.)
                  for k in ('first_two_tokens','thought','analysis','plan','keystrokes','format')]
        lines.append(f"| {row['turn']} | " + ' | '.join(f'{s:+.6f}' for s in scores) + ' |')
    lines.extend(['', '改写使用重新计算的 rank-4 因子和固定原始目标的 token 数。', '',
                  '| 训练 turn | 原文重算 | 同一判断换措辞 | 类似措辞但反转判断 |',
                  '| ---: | ---: | ---: | ---: |'])
    for row in rows:
        scores = [row['versions'][k]['fixed_denominator']['rank4']['contrast']
                  for k in ('original', 'paraphrase', 'reverse_reading')]
        lines.append(f"| {row['turn']} | " + ' | '.join(f'{s:+.6f}' for s in scores) + ' |')
    (DEST / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    finish(RUN, {'metrics': {'unfiltered_index_turns': 19968, 'audited_turns': len(rows),
        'max_rank4_replay_error': max(abs(v) for r in rows for v in r['rank4_replay_error'].values()),
        'max_dense_additivity_error': max(abs(v) for r in rows for v in r['dense_additivity_error'].values())},
        'report': 'REPORT.md', 'scores': 'scores.json'})


if __name__ == '__main__':
    {'register': register, 'submit': submit, 'compute': compute}[sys.argv[1]]()
