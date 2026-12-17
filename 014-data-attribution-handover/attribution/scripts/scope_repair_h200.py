"""Rank every indexed training turn for the native reasoning-and-repair contrasts."""

import json
import math
import os
from collections import defaultdict
from pathlib import Path

from behavior_native_tokens import native_token_pair
from common import CONFIG, ROOT, get, progress, put, run_path, sha, state
from scope_repair_native import AUDIT, EXTRA, SAMPLE

PARTS = ('full', 'first_two', 'thought')
REPORT_PARTS = (*PARTS, 'remainder')


def native_boundary(ids, start_token, end_token, tokenizer, command):
    """Locate textual reasoning on its actual output token span."""
    def decode(x):
        return tokenizer.decode(x, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    close = ids.index(end_token) if end_token in ids else -1
    if close >= 0:
        opening = ids.index(start_token) + 1 if start_token in ids[:close] else 0
        opening = max(2, opening)
        if opening < close and decode(ids[opening:close]).strip():
            return opening, close, 'initial_think_block'
    start = max(2, close+1)
    raw = decode(ids[start:])
    for j, c in enumerate(raw):
        if c != '{':
            continue
        try:
            obj, _ = json.JSONDecoder().raw_decode(raw[j:])
        except (ValueError, RecursionError):
            continue
        commands = obj.get('commands') if isinstance(obj, dict) else None
        if (not isinstance(commands, list) or len(commands) != 1
                or not isinstance(commands[0], dict)
                or str(commands[0].get('keystrokes')).strip() != command):
            continue
        if not raw[:j].strip():
            return None
        stop = start
        while stop < len(ids):
            text = decode(ids[start:stop+1])
            if len(text) > j or not raw.startswith(text):
                break
            stop += 1
        while start < stop and not decode(ids[start:start+1]).strip():
            start += 1
        return (start, stop, 'visible_analysis_before_action') if stop > start else None
    return None


def freeze(tok):
    d = run_path(AUDIT)
    data = run_path(SAMPLE)
    if (d / 'query-plan.json').is_file():
        return get(d / 'query-plan.json')
    prompt_metadata = {r['id']: r for r in get(data / 'prompts.json')}
    start_token = tok.convert_tokens_to_ids('<think>')
    end_token = tok.convert_tokens_to_ids('</think>')
    if start_token == end_token or any(type(i) is not int for i in (start_token, end_token)):
        raise ValueError('The pinned model tokenizer does not have a distinct thinking boundary')
    groups = defaultdict(list)
    balance = defaultdict(lambda: {'pass': 0, 'fail': 0, 'missing_think': 0})
    extra = run_path(EXTRA)
    sampled = sorted((data / 'samples').glob('*/*.json'))
    if (extra/'complete.json').is_file():
        for prompt in get(extra/'prompts.json'):
            original = prompt_metadata[prompt['id']]
            if {k:v for k,v in prompt.items() if k!='seed_base'} != {k:v for k,v in original.items() if k!='seed_base'}:
                raise ValueError('Supplemental sampling changed the prompt')
        sampled.extend(sorted((extra/'samples').glob('*/*.json')))
    for path in sampled:
        row = get(path)
        if row['grade']['outcome'] not in ('pass', 'fail'):
            continue
        label = row['grade']['outcome']
        case = row['prompt_id']
        balance[case][label] += 1
        prompt_ids, completion = native_token_pair(row['native'], path)
        thought = native_boundary(completion, start_token, end_token, tok, row['grade']['command'])
        if thought is None:
            balance[case]['missing_think'] += 1
            continue
        groups[case].append({
            'id': row['id'], 'task': row['task'], 'state': row['state'], 'order': row['order'],
            'prompt_id': case, 'source': str(path.relative_to(ROOT)), 'sha256': sha(path),
            'label': label, 'command': row['grade']['command'], 'thought_slice': list(thought[:2]),
            'reasoning_origin':thought[2],
            'prompt_len': len(prompt_ids), 'completion_len': len(completion),
        })
    usable = {case: rows for case,rows in groups.items() if {x['label'] for x in rows} == {'pass', 'fail'}}
    state_groups = defaultdict(list)
    for case in usable:
        prompt = prompt_metadata[case]
        state_groups[prompt['task'],prompt['state']].append(case)
    state_ids = {r['state'] for r in prompt_metadata.values()}
    all_tasks = {r['task'] for r in prompt_metadata.values()}
    main_tasks = {task for task in all_tasks if all((task,sid) in state_groups for sid in state_ids)}
    if not main_tasks:
        put(d/'insufficient-pairs.json', {'balance': dict(balance), 'usable_prompts': sorted(usable)})
        raise ValueError('Both measured outcomes in both states are needed for at least one task')
    auxiliary_tasks = {task for task,_ in state_groups if task not in main_tasks}
    selected = []
    for case, rows in usable.items():
        task, sid = rows[0]['task'], rows[0]['state']
        panel = 'primary' if task in main_tasks else 'single_state'
        state_count = sum(t == task for t,_ in state_groups)
        task_count = len(main_tasks) if panel == 'primary' else len(auxiliary_tasks)
        for label, sign in [('pass', 1), ('fail', -1)]:
            side = [x for x in rows if x['label']==label]
            weight = sign / (len(side) * len(state_groups[task,sid]) * state_count * task_count)
            selected.extend({**x, 'signed_weight': weight, 'panel': panel} for x in side)
    for panel in {x['panel'] for x in selected}:
        for sign in (1, -1):
            if not math.isclose(sum(abs(x['signed_weight']) for x in selected
                                  if x['panel']==panel and x['signed_weight'] * sign > 0), 1):
                raise ValueError('The two sides must be separately normalized')
    plan = {
        'query_token_source': 'vllm', 'queries': selected, 'prompt_balance': dict(balance),
        'usable_prompts': sorted(usable), 'main_tasks': sorted(main_tasks),
        'single_state_tasks': sorted(auxiliary_tasks), 'prompts_hash': sha(data/'prompts.json'),
        'positive': 'registered repair makes the unchanged original verifier pass',
        'negative': 'registered repair leaves the original verifier failing',
        'state_control': 'Both matched states for each primary task; the passing action flips. Average equal prompt orders, states and tasks. Single-state contrasts are scored separately.',
        'thought_control': 'Use the first nonempty native thinking block or actual visible analysis before the matched action JSON. Mask exact decoded output token boundaries; first two tokens are a separate part.',
        'parts': REPORT_PARTS, 'closing_token': end_token, 'opening_token': start_token,
    }
    put(d/'query-plan.json', plan)
    return plan


def produce_vectors(plan, model, collector, layers, torch):
    import behavior_scale_h200 as source
    from safetensors.torch import load_file, save_file

    d = run_path(AUDIT)
    files = d / 'elementary'
    files.mkdir(exist_ok=True, parents=True)
    names = [g['name'] for g in layers]
    sig = sha(d/'query-plan.json')
    for j, q in enumerate(plan['queries']):
        src = ROOT / q['source']
        if sha(src) != q['sha256']:
            raise ValueError('Raw reply changed after freeze')
        prompt, completion = native_token_pair(get(src)['native'], src)
        a, b = q['thought_slice']
        n = len(prompt)
        total = len(completion)
        ids = prompt + completion
        if len(ids) > CONFIG['sequence_limit'] or (len(prompt), total) != (q['prompt_len'], q['completion_len']):
            raise ValueError('Scoring differs from the complete original token sequence')
        batches = ((n, n+total), (n, n+2), (n+a, n+b))
        path = files / f'{j:04d}.safetensors'
        marker = path.with_suffix('.json')
        if path.is_file() and marker.is_file():
            proof = get(marker)
            if (proof['query_plan_sha'], proof['file_sha']) != (sig, sha(path)):
                raise ValueError(f'Cached scope gradient differs from frozen evidence: {path}')
        else:
            values = {}
            losses = {}
            for key, (lo,hi) in zip(PARTS, batches):
                g, loss = source.scoped_gradient(model, collector, {'ids':ids}, [(lo,hi)], names)
                # Give each segment its fraction of the original full-reply denominator.
                values[key] = g * ((hi-lo)/total)
                losses[key] = loss
            partial = files / f'{j:04d}.partial'
            save_file(values, str(partial))
            os.replace(partial, path)
            put(marker, {'query_plan_sha':sig, 'file_sha':sha(path), 'id':q['id'], 'means':losses})
        if (j+1)%4==0 or j+1==len(plan['queries']):
            progress(AUDIT, j+1, len(plan['queries']), 'native_scoped_gradients')
            print('SCOPED_REPLY', j+1, len(plan['queries']), q['id'], flush=True)
    return torch.stack([torch.stack([load_file(str(f))[k] for k in PARTS])
                        for f in sorted(files.glob('*.safetensors'))]).cuda()


def scores(plan, layers, matrix, torch):
    import numpy as np
    import tbv2_attribution as base

    profile = get(run_path('pilot')/'result.json')['projection']
    main = run_path('behavior-scale-all-draws-attribution')
    cv = get(main/'curvature-summary.json')
    setup = cv['options']
    reference = {layer['layer']: float(layer['damping']) for layer in cv['stats']}
    parent = get(main/'index-snapshot.json')
    base.RUN, base.DEST = AUDIT, run_path(AUDIT)
    shards, ids = base.index_snapshot()
    if len(ids) != 19968 or parent['shards'] != shards:
        raise ValueError('The old and new queries must use exactly the fixed, unfiltered training corpus')
    factors = base.stage_factors(shards, layers, len(ids), profile['turns_ledger_sha256'])
    n = len(plan['queries'])
    result = np.zeros((len(PARTS), n, len(ids)), np.float64)
    offset = 0
    residual = 0.
    state(AUDIT, 'running', 'precise_covariance_full_index')
    for i, layer in enumerate(layers):
        name = layer['name']
        dim = layer['projected_input_dim']*layer['projected_output_dim']
        q = matrix[:,:,offset:offset+dim].transpose(0,1).reshape(len(PARTS)*n,dim).double()
        offset += dim
        g = factors.pop(name).to(dtype=torch.float32).dense().flatten(1).double()
        gram = g.T @ g
        damping = reference[name]
        derived = float(torch.trace(gram))*setup['damping_multiplier']/dim
        if abs(derived/damping-1)>1.e-4:
            raise ValueError(f'{name}: frozen damping changed')
        gram.diagonal().add_(damping)
        lin = torch.linalg.cholesky(gram)
        sol = torch.cholesky_solve(q.T.contiguous(), lin).T
        if i%12==0:
            residual = max(residual, float((sol@gram-q).norm()/max(1.e-12,float(q.norm()))))
        result += (sol@g.T).reshape(len(PARTS),n,len(ids)).cpu().numpy()
        del g,lin,sol,gram,q
        if (i+1)%8==0 or i+1==len(layers):
            print('EXACT_LAYER',i+1,len(layers),name,flush=True)
            progress(AUDIT,i+1,len(layers),'precise_covariance_full_index')
    if not np.isfinite(result).all() or residual>1.e-7:
        raise ValueError(f'Invalid exact score, maximum residual {residual}')
    result = np.concatenate([result, (result[0]-result[1]-result[2])[None]], axis=0)
    d = run_path(AUDIT)
    for panel in sorted({x['panel'] for x in plan['queries']}):
        indices = [i for i,x in enumerate(plan['queries']) if x['panel']==panel]
        queries = [plan['queries'][i] for i in indices]
        values = result[:,indices,:]
        w = np.array([x['signed_weight'] for x in queries])
        export_panel(d,panel,queries,ids,values,w,residual,np)


def export_panel(d, panel, queries, ids, result, w, residual, np):
    positive = np.maximum(w,0)
    negative = np.maximum(-w,0)
    per_turn = result.transpose(0, 2, 1)
    query_matrix = per_turn @ w[:, None]
    heads = {}
    for k,arr in zip(REPORT_PARTS,query_matrix[...,0]):
        seq = np.argsort(-arr,kind='stable')
        heads[k] = [int(ids[i]) for i in seq[:20]]
    selected = {i for k in ('full','thought','remainder') for i in heads[k]}
    locations = {t:i for i,t in enumerate(ids)}
    cases = {}
    for t in sorted(selected):
        pos = locations[t]
        cases[t] = {'full_rank': int(np.count_nonzero(query_matrix[0,:,0]>query_matrix[0,pos,0]))+1,
                    'thought_rank': int(np.count_nonzero(query_matrix[2,:,0]>query_matrix[2,pos,0]))+1,
                    'parts':{k: {'score':float(query_matrix[j,pos,0]), 'pass':float(positive@result[j,:,pos]),
                                 'fail':float(negative@result[j,:,pos])} for j,k in enumerate(REPORT_PARTS)},
                    'reply_scores':{k:result[j,:,pos].tolist() for j,k in enumerate(REPORT_PARTS)}}
    suffix = '' if panel=='primary' else '-single-state'
    np.savez_compressed(d/f'scores{suffix}.partial.npz', scope=REPORT_PARTS,turn_index=ids,
                        signed_score=query_matrix[...,0], side_pass=per_turn @ positive, side_fail=per_turn @ negative)
    os.replace(d/f'scores{suffix}.partial.npz', d/f'scores{suffix}.npz')
    put(d/f'audit-scores{suffix}.json',{'heads':heads,'cases':cases,'maximum_sampled_gram_residual':residual,
                                      'query_ids':[q['id'] for q in queries]})


def main():
    import torch
    from transformers import AutoTokenizer
    from collect import Collector, model_and_attention
    from attribution_compat import require_cuda_profile, require_attribution_compatibility

    torch.set_num_threads(4)
    torch.manual_seed(CONFIG['projection_seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    identity = require_cuda_profile('turn-h200')
    d = run_path(AUDIT)
    path = ROOT / get(run_path('assets')/'result.json')['model_path']
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    plan = freeze(tokenizer)
    state(AUDIT, 'running', 'native_scoped_gradients')
    model, attention = model_and_attention()
    if attention != 'flash_attention_2':
        raise ValueError('Historical H200 training gradients used FlashAttention2')
    collector = Collector(model)
    identity.update(model_revision=CONFIG['model_revision'], projection_sha256_by_module=collector.projection_hashes)
    require_attribution_compatibility(get(run_path('index')/'attribution-identity.json')['identity'], identity)
    layers = get(run_path('pilot')/'result.json')['projection']['layers']
    vectors = produce_vectors(plan, model, collector, layers, torch)
    for handle in collector.handles:
        handle.remove()
    del collector, model
    torch.cuda.empty_cache()
    put(d/'runtime.json',{'identity':identity,'query_plan_sha256':sha(d/'query-plan.json'),'attention':attention})
    scores(plan,layers,vectors,torch)
    from scope_repair_report import main as report
    report()


if __name__ == '__main__':
    main()

