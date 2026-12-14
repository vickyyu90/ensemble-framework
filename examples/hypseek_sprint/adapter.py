"""Historical HypSeek/SPRINT compatibility, isolated from the general framework."""
import numpy as np
import torch
from view_ensemble import Ensemble, EnsembleConfig, ExpertSpec, ViewSpec, PairView
from view_ensemble.checkpoints import sha256, load_checkpoint


def example_config(hidden_dim=256):
    return EnsembleConfig((
        ExpertSpec('hypseek', (ViewSpec('global', 128), ViewSpec('local', 128, 'attention'))),
        ExpertSpec('sprint', (ViewSpec('global', 1024, unit_sphere=True),)),
    ), hidden_dim)


def load_example_checkpoint(path, device='cpu'):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('format') == 'view-ensemble-v1':
        model, metadata = load_checkpoint(path, device)
        if model.config != example_config(model.config.hidden_dim):
            raise ValueError('Checkpoint does not match this example schema')
        return model, metadata
    if (state.get('model_type') != 'elf_binding' or
            state['config']['expert_dims'] != {'hypseek': [258, 128], 'sprint': [1024, 1024]}):
        raise ValueError('Unsupported historical checkpoint')
    model = Ensemble(example_config(state['config']['hidden_dim']))
    replacements = {
        'adapters.hypseek.': 'adapters.hypseek.d128.',
        'adapters.sprint.': 'adapters.sprint.d1024.',
        'pocket_attention.': 'poolers.hypseek.local.',
        'hypseek_merge.': 'mergers.hypseek.',
        'head.': 'heads.screening.',
    }
    weights = {}
    for key, value in state['state_dict'].items():
        new_key = key
        for old, new in replacements.items():
            if key.startswith(old):
                new_key = new + key[len(old):]
                break
        if new_key in weights:
            raise ValueError('Duplicate converted parameter')
        weights[new_key] = value
    model.load_state_dict(weights, strict=True)
    model.eval().to(device)
    metadata = {k: v for k, v in state.items() if k != 'state_dict'}
    metadata['sha256'] = sha256(path)
    return model, metadata


def legacy_views(experts):
    """Convert old [pocket128, sequence128, local_flag, global_flag] tokens."""
    h, s = experts['hypseek'], experts['sprint']
    hp, hl, hm = h['protein'], h['ligand'], h['mask'].bool()
    rows = torch.arange(len(hp), device=hp.device)
    first = hm.long().argmax(-1)
    gm = hm.any(-1) & (hp[rows, first, 257] > 0)
    lm = hm & (hp[..., 256] > 0)
    return {'hypseek': {
        'global': PairView(hp[rows, first, 128:256][:, None], hl[rows, first][:, None], gm[:, None]),
        'local': PairView(hp[..., :128], hl, lm)},
        'sprint': {'global': PairView(s['protein'], s['ligand'], s['mask'].bool())}}


def bank_views(protein, indices, hp, sp, hl, sl, ha, sa, sequence, device='cpu'):
    """Construct views directly, preserving spatial HypSeek and cosine SPRINT geometry."""
    n, k = len(indices), max(1, len(hp[protein]))
    def view(p, l, m):
        return PairView(torch.tensor(np.array(p), dtype=torch.float32, device=device),
                        torch.tensor(np.array(l), dtype=torch.float32, device=device),
                        torch.tensor(np.array(m), dtype=torch.bool, device=device))
    local = np.zeros((n, k, 128), np.float32)
    if len(hp[protein]):
        local[:] = hp[protein]
    return {'hypseek': {
        'global': view(np.broadcast_to(sequence[protein], (n, 1, 128)), hl[indices, None], ha[indices, None]),
        'local': view(local, np.broadcast_to(hl[indices, None], (n, k, 128)),
                      np.broadcast_to(ha[indices, None] & bool(len(hp[protein])), (n, k)))},
        'sprint': {'global': view(np.broadcast_to(sp[protein], (n, 1, 1024)),
                                  sl[indices, None], sa[indices, None])}}
