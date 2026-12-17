from pathlib import Path
import os

from huggingface_hub import snapshot_download
from common import ROOT, CONFIG as cfg, finish, get, progress, sha, state


def main():
    state('assets', 'running', 'download')
    progress('assets', 0, 2, 'download')
    cache = ROOT / 'assets' / 'hub'
    args = dict(cache_dir=cache, max_workers=4, token=False)
    model = Path(snapshot_download(
        cfg['model_id'], revision=cfg['model_revision'],
        allow_patterns=['*.safetensors', '*.json', '*.jinja', '*.txt', '*.md', '*.model'], **args))
    index = get(model / 'model.safetensors.index.json')
    shards = sorted(set(index['weight_map'].values()))
    assert len(shards) == 4 and all((model / s).stat().st_size > 1_000_000_000 for s in shards)
    model_cfg = get(model / 'config.json')
    assert model_cfg['architectures'] == ['Qwen3ForCausalLM']
    progress('assets', 1, 2, 'model_ready')
    dataset = Path(snapshot_download(
        cfg['dataset_id'], revision=cfg['dataset_revision'],
        repo_type='dataset', allow_patterns=['data/*.parquet', 'README.md'], **args))
    paths = sorted(dataset.glob('data/*.parquet'))
    assert len(paths) == 2
    finish('assets', {
        'model_path': str(model.relative_to(ROOT)), 'model_revision': model.name,
        'dataset_files': [{'path': str(p.relative_to(ROOT)), 'sha256': sha(p), 'bytes': p.stat().st_size} for p in paths],
        'dataset_revision': dataset.name, 'model_config_sha256': sha(model / 'config.json'),
        'chat_template_sha256': sha(model / 'chat_template.jinja'),
        'metrics': {'weight_shards': len(shards), 'dataset_shards': len(paths)},
    })
    progress('assets', 2, 2, 'complete')


if __name__ == '__main__':
    main()
