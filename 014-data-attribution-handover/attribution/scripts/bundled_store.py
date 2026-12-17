"""LoRIF FactorStore-compatible reads from the experiment's atomic tensor shards."""

from pathlib import Path
from safetensors import safe_open
from torch import device as torch_device
from lorif.store import FactorStore
from lorif.factors import Factors
from common import get
from attribution_compat import require_attribution_compatibility, require_cuda_profile


class BundledFactorStore(FactorStore):
    def __init__(self, root):
        self.root = Path(root)
        self.manifest = get(self.root / 'manifest.json')
        if self.manifest['format'] != 'lorif-bundled-factors-v1':
            raise ValueError('Unsupported bundled index')
        self._layers = {layer['name']:layer for layer in self.manifest['layers']}

    def validate_query(self, query_identity, *, device=0):
        return require_attribution_compatibility(self.manifest['metadata'], query_identity, device)

    def load_shard(self, name, index, *, device='cpu', dtype=None, mmap=True):
        profile = self.manifest.get('metadata', {}).get('profile_id')
        target = torch_device(device)
        if profile and target.type == 'cuda':
            require_cuda_profile(profile, target)
        key = self._layers[name]['key']
        with safe_open(self.root / self.manifest['shards'][index]['file'], framework='pt') as shard:
            factors = Factors(shard.get_tensor(key+'.left'), shard.get_tensor(key+'.right'))
        lo,hi = self.shard_range(index)
        if (factors.shape != self.spec(name).projected_shape
                or factors.rank != self._layers[name]['factor_rank']
                or factors.batch_size != hi-lo):
            raise ValueError(f'Invalid factors for {name} in shard {index}')
        return factors.to(device=device, dtype=dtype) if dtype else factors.to(device)
