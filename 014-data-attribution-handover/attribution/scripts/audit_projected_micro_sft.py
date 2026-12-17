"""Independently update fixed 2-sided projected weight adapters on real SFT turns."""
import argparse

from common import CONFIG, finish, get, progress, put, run_path, sha, state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F
    from safetensors.torch import save_file
    from attribution_compat import require_attribution_compatibility, require_cuda_profile
    from collect import Collector, Rows, collect, loss_for, model_and_attention

    run = args.run
    dest = run_path(run)
    manifest = dest / 'micro-sft-plan.json'
    plan = get(manifest)
    evaluations = plan['evaluation']
    candidates = plan['conditions']
    lengths = plan['cumulative_step_lengths']
    assert (dest / 'run.json').is_file()
    assert evaluations and len({row['id'] for row in evaluations}) == len(evaluations)
    assert len(candidates) == len({row['id'] for row in candidates}) >= 2
    assert all(c['id'].replace('-', '').replace('_', '').isalnum() for c in candidates)
    assert lengths == sorted(set(lengths)) and 0 < lengths[0] <= lengths[-1] <= 0.5
    for e in evaluations:
        assert 0 < e['start'] < len(e['input_ids']) <= CONFIG['sequence_limit']
        if 'target_positions' in e:
            assert e['target_positions'] == sorted(set(e['target_positions']))
            assert e['target_positions'] and all(e['start'] <= t < len(e['input_ids']) for t in e['target_positions'])
    require_cuda_profile('turn-h200')
    torch.set_num_threads(4)
    torch.manual_seed(CONFIG['projection_seed'])
    torch.backends.cuda.matmul.allow_tf32 = False

    state(run, 'running', 'load_frozen_model_and_real_sft_losses')
    model, attention = model_and_attention()
    assert attention == 'flash_attention_2'
    col = Collector(model)
    gpu = require_cuda_profile('turn-h200')
    gpu.update(model_revision=CONFIG['model_revision'], projection_sha256_by_module=col.projection_hashes)
    require_attribution_compatibility(get(run_path('index') / 'attribution-identity.json')['identity'], gpu)
    rows = Rows()
    all_ids = {turn for condition in candidates for turn in condition['turns']}
    windows = {row['index']: list(rows.windows(row)) for row in rows.turns if row['index'] in all_ids}
    assert all_ids == set(windows)
    assert all(not set(row.get('source_training_turns', ())).intersection(all_ids) for row in evaluations)
    updates = {}
    directions = {}
    # The physical weight delta follows P @ core @ Q.T in the collector's input/output orientation.
    gram = {name: (p.T @ p, q.T @ q) for name, (p, q) in col.projections.items()}

    def patch(name):
        p, q = col.projections[name]
        def forward(module, inputs, result):
            if name in updates:
                u = updates[name]
                delta = ((inputs[0].float() @ p) @ u) @ q.T
                return (result.float() + delta).to(result.dtype)
        return forward

    hooks = [model.get_submodule(name).register_forward_hook(patch(name)) for name in col.specs]

    def eval_target(item):
        ids = item['input_ids']
        start = item['start']
        if 'target_positions' not in item:
            return float(loss_for(model, ids, start, len(ids) - start))
        tensor = torch.tensor(ids, device='cuda')[None]
        pos = torch.tensor(item['target_positions'], device='cuda')
        h = model.model(input_ids=tensor, use_cache=False).last_hidden_state[0]
        return float(F.cross_entropy(model.lm_head(h[pos - 1]).float(), tensor[0, pos]))

    def train_loss(turn):
        samples = windows[turn]
        denom = sum(len(ids) - start for ids, start in samples)
        return sum(float(loss_for(model, ids, start, denom)) for ids, start in samples)

    @torch.no_grad()
    def evaluate():
        model.eval()
        try:
            return ({item['id']: eval_target(item) for item in evaluations},
                    {str(turn): train_loss(turn) for turn in sorted(all_ids)})
        finally:
            model.train()

    def normalized_step(turns, length):
        directions.clear()
        for turn in turns:
            ws = windows[turn]
            denom = sum(len(ids) - start for ids, start in ws)
            collect(model, col, ws, denom)
            for name, g in col.gradients.items():
                if name not in directions:
                    directions[name] = g.detach().clone() / len(turns)
                else:
                    directions[name].add_(g.detach(), alpha=1 / len(turns))
        components = [(g * ((gram[name][0] @ g) @ gram[name][1])).sum()
                      for name, g in directions.items()]
        norm = float(torch.stack(components).sum().clamp_min(0).sqrt())
        assert norm > 0
        for name, g in directions.items():
            if name not in updates:
                updates[name] = g * (-length / norm)
            else:
                updates[name].add_(g, alpha=-length / norm)
        return norm

    progress(run, 0, len(candidates) * len(lengths), 'true_sft_step_then_heldout_readout')
    base_eval, base_train = evaluate()
    report = {'manifest_sha256': sha(manifest), 'identity': gpu,
              'baseline_eval_nll': base_eval, 'baseline_train_nll': base_train, 'conditions': {}}
    done = 0
    for condition in candidates:
        updates.clear()
        previous = 0
        items = []
        condition_id = condition['id']
        report['conditions'][condition_id] = items
        for i, l in enumerate(lengths):
            norm = normalized_step(condition['turns'], l - previous)
            previous = l
            eval_loss, training = evaluate()
            step = {'cumulative_path_length': l, 'next_direction_full_weight_norm': norm,
                    'eval_nll': eval_loss, 'train_nll': training}
            items.append(step)
            if plan.get('save_final_adapters', False) and i + 1 == len(lengths):
                path = dest / 'adapters' / f'{condition_id}.safetensors'
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix('.partial')
                save_file({name: u.cpu().contiguous() for name, u in updates.items()}, str(tmp))
                tmp.replace(path)
                step['adapter'] = {'path': str(path.relative_to(dest)), 'sha256': sha(path)}
            put(dest / 'micro-sft-results.json', report)
            done += 1
            progress(run, done, len(candidates) * len(lengths), 'true_sft_step_then_heldout_readout',
                     condition=condition_id, cumulative_path_length=l)
    for h in (*hooks, *col.handles):
        h.remove()
    finish(run, {'metrics': {'conditions': len(candidates), 'heldout_responses': len(evaluations),
                            'sft_steps_per_condition': len(lengths)},
                 'results': 'micro-sft-results.json'})


if __name__ == '__main__':
    main()
