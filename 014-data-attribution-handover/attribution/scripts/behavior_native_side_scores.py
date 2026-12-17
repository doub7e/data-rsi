"""Score the same native query with both curvature operators and expose its sides."""

import os
import time

from common import CONFIG, get, progress, put, run_path, sha, state

RUN = 'behavior-native-parser-attribution'
DEST = run_path(RUN)
NAMES = (
    'full__hard_rejection__mean',
    'full__hard_rejection__failure',
    'full__hard_rejection__recovery',
)
HEADS_PER_TAIL = 20


def read_queries(plan, scope, runtime, layers, torch):
    from safetensors import safe_open

    if plan.get('query_token_source') != 'vllm':
        raise ValueError('Exact side scores require the original vLLM token replay')
    plan_hash = sha(DEST / 'query-plan.json')
    token_hash = sha(DEST / 'query-tokens.json')
    for document in (scope, runtime):
        if (document['query_plan_sha256'], document['token_file_sha256']) != (plan_hash, token_hash):
            raise ValueError('Query outputs do not match the frozen plan and tokens')

    groups = {entry['id']: entry for entry in scope['aggregates']}
    signed = groups[NAMES[0]]['weights']
    if not signed or groups[NAMES[0]]['scope'] != 'full':
        raise ValueError('Expected the full signed parser query')
    failure = {key: weight for key, weight in signed.items() if weight > 0}
    recovery = {key: -weight for key, weight in signed.items() if weight < 0}
    if (abs(sum(failure.values()) - 1) > 1e-8
            or abs(sum(recovery.values()) - 1) > 1e-8):
        raise ValueError('The original aggregate must give each side total weight one')
    for name, expected in zip(NAMES[1:], (failure, recovery)):
        if name in groups and (groups[name]['scope'] != 'full' or groups[name]['weights'] != expected):
            raise ValueError(f'{name}: side weights differ from the frozen signed query')

    family = plan['families']['hard_rejection']['contexts']
    side_members = (
        {key for context in family.values() for key in context['positive']},
        {key for context in family.values() for key in context['negative']},
    )
    if side_members != (set(failure), set(recovery)):
        raise ValueError('Query weights no longer match the parser-result groups')
    queries = [(i, q['id']) for i, q in enumerate(plan['queries']) if q['id'] in signed]
    if {key for _, key in queries} != set(signed) or len(queries) != len(signed):
        raise ValueError('Duplicate or missing elementary query ID')

    dim = sum(layer['projected_input_dim'] * layer['projected_output_dim'] for layer in layers)
    matrix = torch.empty((len(queries), dim), dtype=torch.float32, device='cuda')
    for j, (i, key) in enumerate(queries):
        path = DEST / 'elementary' / f'q{i:04d}.safetensors'
        meta = get(path.with_suffix('.json'))
        if (meta['id'] != key or meta['query_plan_sha256'] != plan_hash
                or meta['token_file_sha256'] != token_hash or meta['sha256'] != sha(path)):
            raise ValueError(f'Elementary query does not match the archived tokens: {path}')
        with safe_open(path, framework='pt') as f:
            matrix[j].copy_(f.get_tensor(meta['aliases'].get('full', 'full')))

    keys = [key for _, key in queries]
    coefficients = [[weights.get(key, 0.0) for key in keys] for weights in (signed, failure, recovery)]
    return keys, coefficients, matrix


def errors(actual, expected, np):
    residual = actual - expected
    return {
        'max_absolute': float(np.max(np.abs(residual))),
        'relative_l2': float(np.linalg.norm(residual) / max(1e-12, np.linalg.norm(expected))),
    }


def front_and_back(scores, np):
    """Choose the union of raw heads and tails; never remove repeated source rows."""
    top = np.argsort(-scores, kind='stable')[:HEADS_PER_TAIL]
    bottom = np.argsort(scores, kind='stable')[:HEADS_PER_TAIL]
    return set(top) | set(bottom)


def main():
    import numpy as np
    import torch
    from attribution_compat import require_attribution_compatibility, require_cuda_profile
    from lorif.curvature import fit_curvature
    from lorif.factors import Factors
    import tbv2_attribution as base

    gpu = require_cuda_profile('turn-h200')
    torch.set_num_threads(4)
    torch.manual_seed(CONFIG['projection_seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    base.RUN, base.DEST = RUN, DEST

    state(RUN, 'running', 'verify_native_queries_for_curvature_audit')
    started = time.monotonic()
    original_path = DEST / 'scores.npz'
    plan = get(DEST / 'query-plan.json')
    scope = get(DEST / 'scope-plan.json')
    runtime = get(DEST / 'query-runtime.json')
    bank_identity = get(run_path('index') / 'attribution-identity.json')
    require_attribution_compatibility(bank_identity['identity'], runtime['identity'])
    calibration = get(run_path('pilot') / 'result.json')['projection']
    layers = calibration['layers']
    ids = []
    snapshot = get(DEST / 'index-snapshot.json')
    for shard in snapshot['shards']:
        ids.extend(range(shard['start'], shard['end']))
    with np.load(original_path, allow_pickle=False) as original:
        historical_names = original['query_id'].tolist()
        if ids != original['turn_index'].tolist() or len(ids) != 19968:
            raise ValueError('Historical scores do not cover all 19,968 frozen training turns')
        historical = {
            name: {method: original[field][historical_names.index(name)].copy()
                   for method, field in [('rank128', 'lorif'), ('dot', 'dot')]}
            for name in NAMES if name in historical_names
        }
    if NAMES[0] not in historical:
        raise ValueError('Historical score archive is missing the signed main query')
    configuration = get(DEST / 'curvature-summary.json')
    options = configuration['options']
    if options['rank'] != 128:
        raise ValueError('This production check expects the archived rank-128 solver')
    archived = {layer['layer']: layer for layer in configuration['stats']}
    keys, coefficients, elementary = read_queries(plan, scope, runtime, layers, torch)
    factors = base.stage_factors(snapshot['shards'], layers, len(ids), calibration['turns_ledger_sha256'])
    coeff32 = torch.tensor(coefficients, device='cuda', dtype=torch.float32)
    all_scores = {method: np.zeros((len(NAMES), len(ids)), np.float64)
                  for method in ('exact', 'rank128', 'dot')}
    individual = np.zeros((len(keys), len(ids)), np.float64)

    max_residual = 0.0
    max_damping_error = 0.0
    offset = 0
    state(RUN, 'running', 'same_damping_cholesky_and_side_decomposition')
    for i, layer in enumerate(layers):
        name = layer['name']
        dim = layer['projected_input_dim'] * layer['projected_output_dim']
        x = factors.pop(name)
        block_queries = elementary[:, offset:offset + dim].contiguous()
        q = coeff32 @ block_queries
        offset += dim

        def batches():
            for lo in range(0, len(ids), 4096):
                yield Factors(x.left[lo:lo + 4096], x.right[lo:lo + 4096])

        g = x.to(dtype=torch.float32).dense().flatten(1)
        gd = g.double()
        curvature = gd.T @ gd
        damping = float(archived[name]['damping'])
        derived = float(torch.trace(curvature)) * options['damping_multiplier'] / dim
        if not damping > 0:
            raise ValueError(f'{name}: invalid archived damping {damping}')
        max_damping_error = max(max_damping_error, abs(derived / damping - 1))
        if max_damping_error > 1e-4:
            raise ValueError(f'{name}: full Gram does not reproduce archived damping')

        curvature.diagonal().add_(damping)
        cholesky = torch.linalg.cholesky(curvature)
        qq = torch.cat((q, block_queries)).double()
        solution = torch.cholesky_solve(qq.T.contiguous(), cholesky).T.contiguous()
        max_residual = max(max_residual, float((solution @ curvature - qq).norm() / max(1e-12, float(qq.norm()))))
        if max_residual > 1e-7:
            raise ValueError(f'{name}: exact curvature residual exceeded tolerance')

        exact = (solution @ gd.T).cpu().numpy()
        all_scores['exact'] += exact[:len(NAMES)]
        individual += exact[len(NAMES):]
        del curvature, cholesky, qq, solution, gd, exact

        curv = fit_curvature(
            batches, x.shape, num_examples=len(ids), rank=options['rank'],
            oversample=options['oversample'],
            num_power_iterations=options['num_power_iterations'],
            damping_multiplier=options['damping_multiplier'], mode=options['mode'],
            seed=options['seed'], device='cuda:0', dtype=torch.float32,
        )
        if abs(curv.damping / damping - 1) > 1e-4:
            raise ValueError(f'{name}: rank-128 solve does not reproduce archived damping')
        component = q @ curv.right_vectors
        remainder = q - component @ curv.right_vectors.T
        preconditioned = (remainder / (curv.tail_variance + curv.damping)
                          + (component / (curv.singular_values.square() + curv.damping))
                          @ curv.right_vectors.T)
        all_scores['rank128'] += (preconditioned @ g.T).cpu().numpy()
        all_scores['dot'] += (q @ g.T).cpu().numpy()
        del x, g, curv, component, remainder, preconditioned
        if (i + 1) % 8 == 0 or i + 1 == len(layers):
            progress(RUN, i + 1, len(layers), 'same_damping_curvature_audit', layer=name)
            print('NATIVE_AUDIT_LAYER', i + 1, len(layers), name, flush=True)

    verification = {}
    for label, historical_row in historical.items():
        verification[label] = {}
        for method, expected in historical_row.items():
            v = errors(all_scores[method][NAMES.index(label)], expected, np)
            if v['relative_l2'] > 0.002:
                raise ValueError(f'Could not reproduce the historical {method} score of {label}: {v}')
            verification[label][method] = v
    linear = {method: errors(scores[1] - scores[2], scores[0], np)
              for method, scores in all_scores.items()}
    per_reply_check = errors(np.asarray(coefficients) @ individual, all_scores['exact'], np)
    if max([v['relative_l2'] for v in linear.values()] + [per_reply_check['relative_l2']]) > 0.002:
        raise ValueError('Weighted sides or per-reply scores do not reproduce the original aggregate')

    selected = sorted(front_and_back(all_scores['exact'][0], np) | front_and_back(all_scores['rank128'][0], np))
    put(DEST / 'audit-replies.json', {
        'query_id': NAMES[0],
        'reply_ids': keys,
        'signed_weights': dict(zip(keys, coefficients[0])),
        'candidate_turn_ids': [ids[i] for i in selected],
        'score': individual[:, selected].tolist(),
        'shape': 'reply × candidate',
        'selection': 'Union of the unfiltered first and last 20 in exact and rank-128 order',
    })
    path = DEST / 'audit-scores.npz'
    tmp = DEST / 'audit-scores.partial.npz'
    np.savez_compressed(tmp, query_id=NAMES, turn_index=ids, **all_scores)
    os.replace(tmp, path)
    put(DEST / 'audit-score-check.json', {
        'sha256': sha(path),
        'source_scores_sha256': sha(original_path),
        'query_tokens_sha256': runtime['token_file_sha256'],
        'scores': len(ids),
        'replies': len(keys),
        'individual_candidates': len(selected),
        'rank128_and_dot_replay': verification,
        'side_subtraction': linear,
        'per_reply_weighted_reconstruction': per_reply_check,
        'maximum_relative_solve_residual': max_residual,
        'maximum_relative_damping_error': max_damping_error,
        'seconds': time.monotonic() - started,
        'gpu': gpu['gpu_name'],
    })
    print('NATIVE_AUDIT_VERIFIED', len(ids), len(keys), verification, linear, flush=True)


if __name__ == '__main__':
    main()
