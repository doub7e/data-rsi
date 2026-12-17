"""Recompute same-prefix contrasts in the numerical profile of either complete index."""
import os
import sys

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from attribution_compat import require_attribution_compatibility, require_cuda_profile
from common import CONFIG, ROOT, finish, get, progress, put, run_path, sha, state
from same_prefix_query import SCOPES, checked_run

MEASURED = SCOPES[:-1]


def profile(run, hardware):
    dest = run_path(run)
    if hardware == 'h200':
        from collect import Collector, model_and_attention
        from behavior_scale_h200 import scoped_gradient
        from tbv2_attribution import index_snapshot, stage_factors
        import tbv2_attribution as base

        calibration = get(run_path('pilot')/'result.json')['projection']
        layers = calibration['layers']
        names = [layer['name'] for layer in layers]
        model, attention = model_and_attention()
        assert attention == 'flash_attention_2'
        collector = Collector(model)
        identity = require_cuda_profile('turn-h200')
        identity.update(model_revision=CONFIG['model_revision'],
                        projection_sha256_by_module=collector.projection_hashes)
        require_attribution_compatibility(get(run_path('index')/'attribution-identity.json')['identity'], identity)

        def vector(ids, start, end):
            return scoped_gradient(model, collector, {'ids': ids}, [(start, end)], names)

        def index():
            base.RUN, base.DEST = run, dest
            shards, ids = index_snapshot()
            assert len(ids) == 19968
            return ids, stage_factors(shards, layers, len(ids), calibration['turns_ledger_sha256'])

        cv = get(run_path('behavior-native-parser-attribution')/'curvature-summary.json')
    else:
        from behavior_scale_b300 import model_collector
        from completion_b300_attribution import INDEX, load_factors
        from trajectory_b300_pilot import project
        require_cuda_profile('trajectory-b300')
        manifest = get(INDEX/'manifest.json')
        assert manifest['num_examples'] == 9437
        layers = manifest['layers']
        names = [layer['name'] for layer in layers]
        model, collector, identity = model_collector(manifest)
        attention = 'sdpa_flash'

        def vector(ids, start, end):
            loss, n = project(model, collector, [(ids[:end], ((start, end),))])
            assert n == end - start
            return torch.cat([collector.gradients[k].reshape(-1) for k in names]).cpu(), loss

        def index():
            factors, ledger = load_factors(manifest, run=run)
            assert sorted(ledger) == list(range(9437))
            return list(range(9437)), factors

        cv = get(run_path('behavior-scale-b300')/'curvature-summary.json')
    return layers, identity, attention, vector, collector, index, cv


def collect(run, plan, layers, vector):
    dest = run_path(run)
    samples = plan['query_samples']
    comparisons = list(plan['contrasts'])
    dims = [l['projected_input_dim'] * l['projected_output_dim'] for l in layers]
    cache = dest / 'elementary'
    cache.mkdir(exist_ok=True)
    signature = sha(dest / 'query-plan.json')
    acc = torch.zeros((len(MEASURED), len(comparisons), sum(dims)), device='cuda', dtype=torch.float64)
    for j, sample in enumerate(samples):
        p, c = sample['prompt_token_ids'], sample['completion_token_ids']
        ids, start = p + c, len(p)
        cache_file = cache / f'{j:04d}.safetensors'
        proof = cache_file.with_suffix('.json')
        if cache_file.is_file() and proof.is_file():
            stamp = get(proof)
            if (stamp['query_plan_sha256'], stamp['sample_id'], stamp['sha256']) != (
                    signature, sample['id'], sha(cache_file)):
                raise ValueError(f'Cached query differs from the frozen sample: {cache_file}')
            values = load_file(cache_file)
        else:
            by_count = {}
            values, losses = {}, {}
            for scope, count in zip(MEASURED, (len(c), min(2, len(c)), min(plan['opening_tokens'], len(c)))):
                if count not in by_count:
                    g, loss = vector(ids, start, start + count)
                    if not torch.isfinite(g).all().item() or g.numel() != sum(dims):
                        raise ValueError(f'Invalid projected query vector: {sample["id"]} {scope}')
                    by_count[count] = (g.detach().float().cpu() * (count / len(c)), float(loss))
                value, loss = by_count[count]
                values[scope] = value.clone()
                losses[scope] = loss
            tmp = cache_file.with_suffix('.partial')
            save_file(values, str(tmp))
            tmp.replace(cache_file)
            put(proof, {'query_plan_sha256': signature, 'sample_id': sample['id'],
                        'sha256': sha(cache_file), 'mean_nll': losses, 'target_tokens': len(c)})
        v = torch.stack([values[scope] for scope in MEASURED]).cuda()
        for i, comparison in enumerate(comparisons):
            weight = plan['contrasts'][comparison].get(sample['id'], 0)
            if weight:
                acc[:, i].add_(v, alpha=weight)
        if (j+1) % 4 == 0 or j+1 == len(samples):
            progress(run, j+1, len(samples), 'native_reply_gradients', sample_id=sample['id'])
            print('NATIVE_GRADIENT', j+1, len(samples), sample['id'], flush=True)
    return torch.cat([acc, (acc[0] - acc[2])[None]], dim=0), dims


def solve(run, queries, dims, layers, ids, factors, curvature):
    q = queries.flatten(0, 1)
    exact = np.zeros((len(q), len(ids)), dtype=np.float64)
    dot = np.zeros_like(exact)
    historic = {row['layer']: row['damping'] for row in curvature.get('stats', curvature.get('layers', []))}
    damp_multiplier = curvature['options']['damping_multiplier']
    offset = 0
    checks = []
    state(run, 'running', 'regularized_full_index_solve')
    for i, (layer, dim) in enumerate(zip(layers, dims)):
        name = layer['name']
        g = factors.pop(name).to(dtype=torch.float32).dense().flatten(1).double()
        gram = g.T @ g
        damping = historic[name]
        check = abs(float(torch.trace(gram))*damp_multiplier / (dim*damping) - 1)
        if not damping > 0 or check > 1e-4:
            raise ValueError(f'{name}: existing Gram damping changed by {check}')
        gram.diagonal().add_(damping)
        block = q[:, offset:offset+dim].contiguous()
        w = torch.cholesky_solve(block.T.contiguous(), torch.linalg.cholesky(gram)).T
        residual = float((w@gram - block).norm()/block.norm().clamp_min(1e-15))
        if residual > 1e-7:
            raise ValueError(f'{name}: inaccurate solve {residual}')
        exact += (w @ g.T).cpu().numpy()
        dot += (block @ g.T).cpu().numpy()
        checks.append({'layer':name, 'damping':damping, 'trace_damping_relative_error':check, 'solve_residual':residual})
        del g, gram, block, w
        offset += dim
        if (i+1) % 8 == 0 or i+1 == len(layers):
            progress(run, i+1, len(layers), 'regularized_full_index_solve', layer=name)
    if not np.isfinite(exact).all() or not np.isfinite(dot).all():
        raise ValueError('Nonfinite all-index scores')
    return exact.reshape(*queries.shape[:2], len(ids)), dot.reshape(*queries.shape[:2], len(ids)), checks


def cosine(a, b):
    den = float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(a@b/den) if den else None


def comparison(a, b):
    if not np.ptp(a) or not np.ptp(b):
        return {'spearman': None, 'shared_top_20': None, 'shared_bottom_20': None}
    oa, ob = np.argsort(a, kind='stable'), np.argsort(b, kind='stable')
    ranks_a, ranks_b = np.empty_like(oa), np.empty_like(ob)
    ranks_a[oa] = ranks_b[ob] = np.arange(len(a))
    return {'spearman': cosine(ranks_a-ranks_a.mean(), ranks_b-ranks_b.mean()),
            'shared_top_20': len(set(oa[-20:]) & set(ob[-20:])),
            'shared_bottom_20': len(set(oa[:20]) & set(ob[:20]))}


def retrieve(dest, hardware, ids, exact, dot, names):
    heads = {}
    needed = set()
    main = names.index('mean')
    for i, scope in enumerate(SCOPES):
        scores = exact[i, main]
        if not np.ptp(scores):
            continue
        order = np.argsort(-scores, kind='stable')
        def records(indexes, sign):
            return [{'source_id': int(ids[j]), 'rank': n, 'score':float(scores[j]),
                     'side':sign, 'dot':float(dot[i, main, j]),
                     'components': {key:float(exact[i, k, j]) for k,key in enumerate(names)}}
                    for n,j in enumerate(indexes, 1)]
        head = records(order[:12], 'positive')
        tail = records(np.argsort(scores, kind='stable')[:12], 'negative')
        needed.update(row['source_id'] for row in head + tail)
        heads[scope] = {'positive':head, 'negative':tail}
    if hardware == 'h200':
        from behavior_native_export_evidence import training_records
        raw = dict(training_records(needed))
    else:
        import pyarrow.parquet as pq
        raw = {}
        offset = 0
        for spec in get(run_path('assets')/'result.json')['dataset_files']:
            file = ROOT/spec['path']
            assert sha(file) == spec['sha256']
            pfile = pq.ParquetFile(file)
            for i in range(pfile.num_row_groups):
                n = pfile.metadata.row_group(i).num_rows
                wanted = [row for row in needed if offset <= row < offset+n]
                if wanted:
                    group = pfile.read_row_group(i, columns=['conversations']).column(0)
                    for row in wanted:
                        raw[row] = {'row':row, 'source':spec, 'conversations':group[row-offset].as_py()}
                offset += n
            if set(raw) == needed:
                break
        assert set(raw) == needed
    put(dest / 'retrieval.json', {'index_scope':hardware,'rankings':heads,'sources':raw})


def analyze(run, plan, queries, exact, dot, names, ids, checks, identity, attention):
    dest = run_path(run)
    main, pos, neg = (names.index(k) for k in ('mean','present','absent'))
    assert np.allclose(exact[:, main], exact[:, pos] - exact[:, neg], rtol=1e-6, atol=1e-8)
    assert np.allclose(exact[0, main], exact[2, main]+exact[3, main], rtol=1e-6, atol=1e-8)
    split = {}
    if {'split_a','split_b'} <= set(names):
        a, b = (names.index(k) for k in ('split_a','split_b'))
        for i,key in enumerate(SCOPES):
            split[key] = {'gradient_cosine':cosine(queries[i,a],queries[i,b]),
                          **comparison(exact[i,a], exact[i,b])}
    norms = {scope:float(np.linalg.norm(queries[i,main])) for i,scope in enumerate(SCOPES)}
    metrics = {'unique_prefixes_scored': len(plan['paired_prefixes']),
               'sampled_replies':sum(v['sampled'] for v in plan['prefix_counts'].values()),
               'labeled_replies_in_query':len(plan['query_samples']), 'training_examples_scored':len(ids),
               'projection_layers':len(checks)}
    if split and split['full']['gradient_cosine'] is not None:
        metrics['split_half_gradient_cosine'] = split['full']['gradient_cosine']
        metrics['split_half_score_spearman'] = split['full']['spearman']
    result = {'metrics':metrics, 'query_gradient_norms':norms,'disjoint_seed_split':split,
              'identity':identity,'attention':attention,'score_file_sha256':sha(dest/'scores.npz'),
              'maximum_exact_residual':max(x['solve_residual'] for x in checks),
              'rank_vs_dot':{scope:comparison(exact[i,main],dot[i,main]) for i,scope in enumerate(SCOPES)}}
    retrieve(dest, plan['profile'], ids, exact, dot, names)
    put(dest/'curvature-summary.json', {'stats':checks})
    title = get(dest/'run.json')['title']
    lines = [f'# {title}', '', plan['behavior_definition'], '',
             f"全库 {len(ids):,} 个训练样本，{len(plan['paired_prefixes'])} 个有两侧行为的前缀，"
             f"共用 {len(plan['query_samples'])} 条回复。先在各前缀内对两侧分别平均，再给每个前缀同等权重。",
             '',
             f"分组方法为 {plan['split_method']}。分成两组后都有正负样本的前缀数是 {len(plan['common_split_prefixes'])}。",
             '',
             '| 前缀 | 总数 | 行为出现 | 行为未出现 | 其他 |',
             '|---|---:|---:|---:|---:|']
    for prefix,v in plan['prefix_counts'].items():
        lines.append(f"| {prefix} | {v['sampled']} | {v.get('present',0)} | {v.get('absent',0)} | {v.get('unknown',0)} |")
    if split:
        lines.extend(['', '| 范围 | 两组梯度 cosine | 全库名次 Spearman | 两组同在前20 | 两组同在后20 |',
                      '|---|---:|---:|---:|---:|'])
        for region, x in split.items():
            lines.append(f"| {region} | {x['gradient_cosine']} | {x['spearman']} | {x['shared_top_20']} | {x['shared_bottom_20']} |")
    lines.extend(['', '逐侧分数和对应原始训练轨迹保存在 [retrieval.json](retrieval.json)。'])
    (dest/'REPORT.md').write_text('\n'.join(lines)+'\n')
    finish(run, result)


def main(run):
    torch.set_num_threads(4)
    torch.manual_seed(CONFIG['projection_seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    dest = checked_run(run)
    plan = get(dest/'query-plan.json')
    assert sha(ROOT/plan['query_pack']) == plan['query_pack_sha256']
    layers, ident, attention, vector, collector, index, cv = profile(run, plan['profile'])
    stamp = dest/'query-runtime.json'
    proof = {'identity':ident,'attention':attention,'query_plan_sha256':sha(dest/'query-plan.json')}
    if stamp.exists() and get(stamp) != proof:
        raise ValueError('Query runtime or frozen inputs differ from the existing cache')
    put(stamp, proof)
    state(run,'running','native_reply_gradients')
    queries,dims = collect(run,plan,layers,vector)
    for h in collector.handles:
        h.remove()
    del vector, collector
    torch.cuda.empty_cache()
    ids,factors = index()
    exact,dot,checks = solve(run,queries,dims,layers,ids,factors,cv)
    names = list(plan['contrasts'])
    partial = dest/'scores.partial.npz'
    np.savez_compressed(partial, scope=SCOPES, query=names, source_id=ids, exact=exact, dot=dot)
    partial.replace(dest/'scores.npz')
    analyze(run, plan, queries.cpu().numpy(), exact, dot, names,ids,checks,ident,attention)


if __name__ == '__main__':
    main(sys.argv[1])
