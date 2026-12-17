"""Compatibility checks for reuse of a LoRIF index on the requested GPU family."""
import re

from common import ROOT, get

PROFILES = ROOT / 'configs/attribution-compatibility.json'


def gpu_family(name):
    match = re.search(r'\b(B300|H200)\b', name, flags=re.I)
    if not match:
        raise ValueError(f'Unsupported attribution device: {name}')
    return match.group(1).upper()


def require_cuda_profile(profile_id, device=0):
    import torch
    profile = get(PROFILES)[profile_id]
    name = torch.cuda.get_device_name(device)
    found = gpu_family(name)
    if found != profile['gpu_family']:
        raise ValueError(f'{profile_id} requires {profile["gpu_family"]} for attribution; found {found}')
    if str(torch.__version__) != profile['torch_version']:
        raise ValueError(f'{profile_id} requires torch {profile["torch_version"]}; found {torch.__version__}')
    if torch.version.cuda != profile['cuda_version']:
        raise ValueError(f'{profile_id} requires CUDA {profile["cuda_version"]}; found {torch.version.cuda}')
    return {
        'profile_id':profile_id,'gpu_family':found,'torch_version':str(torch.__version__),
        'cuda_version':torch.version.cuda,'gpu_name':name,
    }


def validate_query_identity(index_identity, query_identity):
    """Match actual query runtime and projection metadata to the chosen index."""
    keys=('profile_id','gpu_family','torch_version','cuda_version',
          'model_revision','projection_sha256_by_module')
    mismatch=[k for k in keys if k not in query_identity or k not in index_identity
              or query_identity[k] != index_identity[k]]
    if mismatch:
        raise ValueError(f'Index and query gradient identity mismatch: {", ".join(mismatch)}')


def require_attribution_compatibility(index_identity, query_identity, device=0):
    """Validate the saved query and the GPU that will score it."""
    validate_query_identity(index_identity, query_identity)
    runtime = require_cuda_profile(index_identity['profile_id'], device)
    for key in ('gpu_family', 'torch_version', 'cuda_version'):
        if runtime[key] != index_identity[key]:
            raise ValueError(f'Attribution runtime differs from index for {key}')
    return runtime
