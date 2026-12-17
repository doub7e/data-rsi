"""Patch the B300 trajectory index to the upstream 32K truncation (LLaMA-Factory rule).

    trajectory_index_32k.py config               -> configs/trajectory-index-32k.json (local, before submitting)
    trajectory_index_32k.py patch <partition>    (B300, profile trajectory-b300) -> runs/trajectory-index-32k/factors/shard-*
    trajectory_index_32k.py finalize             -> runs/trajectory-index-32k/factors/manifest.json

Rows listed as affected in truncation-plan.json are recomputed on the sequence the upstream processor kept
(index rendering of the kept tokens, spliced at the boundary pair; one window of at most 32,728 tokens) with the
same model, projections, head-chunked token-mean loss and seeded rank-4 factorization as runs/trajectory-index.
Every other row is copied unchanged from its base shard.  Before patching, each partition recomputes two
unaffected rows with the base code path and compares them with the stored factors (reproduction-check-<p>.json).
"""
import sys
import time

from trajectory_b300_pilot import (TrajectoryCollector, make_inputs, probe_head, project, np, torch, save_file,
                                   AutoModelForCausalLM)
from safetensors import safe_open
from collect import Rows
from lorif.factors import Factors
from common import ROOT, get, now, progress, put, run_path, sha, state
from attribution_compat import require_cuda_profile

RUN = 'trajectory-index-32k'
BASE = run_path('trajectory-index') / 'factors'
OUT = run_path(RUN) / 'factors'
CFG_PATH = ROOT / 'configs/trajectory-index-32k.json'


def make_config():
    base = get(ROOT / 'configs/trajectory-index.json')
    plan = run_path(RUN) / 'truncation-plan.json'
    put(CFG_PATH, {
        'profile_id': base['profile_id'], 'storage_rank': base['storage_rank'], 'workers': 2,
        'base_index_config_sha256': sha(ROOT / 'configs/trajectory-index.json'),
        'base_manifest_sha256': sha(BASE / 'manifest.json'),
        'truncation_plan_sha256': sha(plan), 'cutoff_len': 32768,
        'rule': 'mlfoundations/llama-factory@d20b866 SupervisedDatasetProcessor, template qwen3 (+4 empty-think tokens '
                'per target when deciding the cut), mask_history false; kept tokens in the index (qwen3_nothink) rendering',
        'worker_source_sha256': base['worker_source_sha256'],
        'normalization': 'one mean over all kept assistant target tokens of the trajectory'})
    print('CONFIG', sha(CFG_PATH))


def load_model(cfg):
    identity = require_cuda_profile(cfg['profile_id'])
    path = ROOT / get(run_path('assets') / 'result.json')['model_path']
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True,
                                                 attn_implementation='sdpa').to('cuda')
    model.requires_grad_(False)
    model.enable_input_require_grads()
    model.config.use_cache = False
    model.gradient_checkpointing_disable()
    model.eval()
    assert not model.is_gradient_checkpointing and model.config.attention_dropout == 0
    collector = TrajectoryCollector(model)
    base_cfg = get(ROOT / 'configs/trajectory-index.json')
    assert collector.projection_hashes == base_cfg['projection_sha256_by_module']
    return model, collector, identity


def read_shard(i, manifest):
    s = manifest['shards'][i]
    path = BASE / s['file']
    assert sha(path) == s['sha256']
    with safe_open(path, framework='pt') as f:
        return {k: f.get_tensor(k) for k in f.keys()}, get(path.with_suffix('.json')), s


def reproduction_check(p, model, collector, rows, spans, manifest, layers, unaffected, out_file):
    """Recompute two unaffected rows exactly as the base index did and compare with the stored factors."""
    lens = {r: spans[r][-1][1] for r in unaffected}
    picks = [min((r for r in unaffected if 8192 <= lens[r] < 16384 and r % 2 == p)),
             min((r for r in unaffected if 24576 <= lens[r] <= 32768 and r % 2 == p))]
    res = []
    size = manifest['shards'][0]['end'] - manifest['shards'][0]['start']
    for r in picks:
        loss, count = project(model, collector, make_inputs(rows, r, spans[r], 40960))
        fac = collector.factors(4)
        tensors, marker, s = read_shard(r // size, manifest)
        assert s['start'] <= r < s['end']
        rec = [x for x in marker['records'] if x['row'] == r][0]
        num = den = dot = nn = 0.0
        rel = []
        for layer in layers:
            new = Factors(fac[layer['name']][0][None].float(), fac[layer['name']][1][None].float()).dense()[0]
            old = Factors(tensors[layer['key'] + '.left'][r - s['start']][None].float(),
                          tensors[layer['key'] + '.right'][r - s['start']][None].float()).dense()[0]
            d = float((new - old).norm())
            o = float(old.norm())
            rel.append(d / o if o else 0.0)
            num += d * d
            den += o * o
            dot += float((new * old).sum())
            nn += float(new.norm()) ** 2
        res.append({'row': r, 'tokens': lens[r], 'nll_new': loss, 'nll_base': rec['nll'],
                    'target_tokens': count, 'target_tokens_base': rec['target_tokens'],
                    'global_rel_err': (num / den) ** 0.5, 'global_cosine': dot / (den * nn) ** 0.5,
                    'layer_rel_err_median': float(np.median(rel)), 'layer_rel_err_max': float(np.max(rel))})
        print('REPRO', res[-1], flush=True)
    put(out_file, {'at': now(), 'partition': p, 'rows': res})
    for x in res:
        assert x['target_tokens'] == x['target_tokens_base']
        assert abs(x['nll_new'] - x['nll_base']) / x['nll_base'] < 1e-3, x
        assert x['global_cosine'] > 0.999 and x['layer_rel_err_median'] < 0.02, x


def patch(partition):
    p = int(partition)
    name = f'{RUN}/patch-{p}'
    cfg = get(CFG_PATH)
    cfg_sha = sha(CFG_PATH)
    plan_file = run_path(RUN) / 'truncation-plan.json'
    assert sha(plan_file) == cfg['truncation_plan_sha256']
    assert sha(BASE / 'manifest.json') == cfg['base_manifest_sha256']
    assert sha(ROOT / 'scripts/trajectory_b300_pilot.py') == cfg['worker_source_sha256']
    verify = get(run_path(RUN) / 'truncation-verify.json')
    assert verify['mismatches'] == 0 and verify['sampled_rows'] >= 60
    plan = get(plan_file)
    affected = {x['row']: x for x in plan['affected']}
    manifest = get(BASE / 'manifest.json')
    layers = manifest['layers']
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    state(name, 'running', 'load_model')
    model, collector, identity = load_model(cfg)
    rows = Rows()
    spans = {}
    for t in rows.turns:
        spans.setdefault(t['row'], []).append((t['start'], t['end']))
    spans = {r: sorted(v) for r, v in spans.items()}
    print('PATCH_READY', p, identity['gpu_name'], probe_head(model), len(affected), flush=True)
    state(name, 'running', 'reproduction_check', gpu=identity['gpu_name'])
    unaffected = [r for r in range(len(spans)) if r not in affected]
    reproduction_check(p, model, collector, rows, spans, manifest, layers, unaffected,
                       run_path(RUN) / f'reproduction-check-{p}.json')
    OUT.mkdir(parents=True, exist_ok=True)
    assigned = [i for i in range(len(manifest['shards'])) if i % cfg['workers'] == p]
    total = sum(1 for i in assigned for r in range(manifest['shards'][i]['start'], manifest['shards'][i]['end'])
                if r in affected)
    done = 0
    state(name, 'running', 'patch_shards', gpu=identity['gpu_name'])
    for i in assigned:
        tensors, marker, s = read_shard(i, manifest)
        payload = OUT / s['file']
        mark = payload.with_suffix('.json')
        todo = [r for r in range(s['start'], s['end']) if r in affected]
        if mark.exists():
            m = get(mark)
            assert m['config_sha256'] == cfg_sha and m['sha256'] == sha(payload)
            done += len(todo)
            continue
        began = time.monotonic()
        records = {x['row']: dict(x, patched=False) for x in marker['records']}
        for r in todo:
            a = affected[r]
            ids = rows.table['ids'][r].as_py()
            new_ids = [t for lo, hi in a['segments'] for t in ids[lo:hi]]
            new_spans = tuple(tuple(x) for x in a['spans'])
            assert len(new_ids) == a['new_tokens'] <= 32768 and new_spans and new_spans[0][0] >= 1
            loss, count = project(model, collector, [(new_ids, new_spans)])
            assert count == a['kept_target_tokens'] and np.isfinite(loss)
            fac = collector.factors(4)
            for layer in layers:
                left, right = fac[layer['name']]
                tensors[layer['key'] + '.left'][r - s['start']].copy_(left)
                tensors[layer['key'] + '.right'][r - s['start']].copy_(right)
            records[r] = {'row': r, 'nll': loss, 'target_tokens': count, 'replay_tokens': len(new_ids), 'windows': 1,
                          'patched': True, 'base_nll': records[r]['nll'], 'base_target_tokens': records[r]['target_tokens'],
                          'pairs': a['pairs'], 'kept_pairs': a['kept_pairs'], 'boundary': a['boundary']}
            done += 1
            progress(name, done, total, 'patch_rows', shard=i, row=r)
            print('ROW', p, i, r, done, total, round(loss, 4), count, flush=True)
        for k, x in tensors.items():
            assert torch.isfinite(x.float()).all(), k
        partial = payload.with_suffix('.partial')
        save_file({k: v.contiguous() for k, v in tensors.items()}, str(partial),
                  metadata={'start': str(s['start']), 'end': str(s['end']), 'profile_id': cfg['profile_id'],
                            'config_sha256': cfg_sha, 'base_sha256': s['sha256']})
        digest = sha(partial)
        partial.replace(payload)
        put(mark, {'index': i, 'start': s['start'], 'end': s['end'], 'file': payload.name, 'bytes': payload.stat().st_size,
                   'sha256': digest, 'seconds': time.monotonic() - began, 'config_sha256': cfg_sha,
                   'base_file': s['file'], 'base_sha256': s['sha256'], 'patched_rows': todo,
                   'records': [records[r] for r in range(s['start'], s['end'])]})
        print('SHARD', p, i, len(todo), flush=True)
    progress(name, done, total, 'patched')
    state(name, 'succeeded', 'patched', finished_at=now(), patched_rows=done, shards=len(assigned))


def finalize():
    cfg_sha = sha(CFG_PATH)
    manifest = get(BASE / 'manifest.json')
    plan = get(run_path(RUN) / 'truncation-plan.json')
    affected = {x['row'] for x in plan['affected']}
    shards, patched = [], 0
    for s in manifest['shards']:
        payload = OUT / s['file']
        m = get(payload.with_suffix('.json'))
        assert m['config_sha256'] == cfg_sha and m['sha256'] == sha(payload) and m['bytes'] == payload.stat().st_size
        assert (m['start'], m['end']) == (s['start'], s['end'])
        assert set(m['patched_rows']) == {r for r in range(s['start'], s['end']) if r in affected}
        patched += len(m['patched_rows'])
        shards.append({**s, 'file': payload.name, 'bytes': m['bytes'], 'sha256': m['sha256'], 'config_sha256': cfg_sha})
    assert patched == len(affected)
    meta = dict(manifest['metadata'], index_config_sha256=cfg_sha, base_index_config_sha256=manifest['metadata']['index_config_sha256'],
                patch={'rows': patched, 'cutoff_len': 32768, 'config': 'configs/trajectory-index-32k.json'})
    put(OUT / 'manifest.json', {**manifest, 'shards': shards, 'metadata': meta})
    print('FINALIZED', len(shards), 'shards', patched, 'patched rows')


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'config':
        make_config()
    elif cmd == 'patch':
        patch(sys.argv[2])
    elif cmd == 'finalize':
        finalize()
