"""Pickle-free, ID-aligned pair/view caches for arbitrary frozen experts."""
from pathlib import Path
import numpy as np
import torch
from .model import PairView


class PairCache:
    """Each view uses expert/view/{protein,ligand,mask}; missing views are allowed."""
    def __init__(self, path, config, require_labels=False):
        with np.load(path, allow_pickle=False) as archive:
            self.arrays = dict(archive)
        a = self.arrays
        self.ids = a['pair_id']
        if self.ids.ndim != 1 or self.ids.dtype.kind not in 'US' or not len(self.ids):
            raise ValueError('pair_id must contain nonempty string rows')
        if len(set(self.ids)) != len(self.ids):
            raise ValueError('Duplicate pair IDs')
        n = len(self.ids)
        self.labels = a.get('label')
        self.targets = a.get('target', np.full(n, 'all'))
        if self.targets.shape != (n,) or self.targets.dtype.kind not in 'US':
            raise ValueError('target must be a string vector')
        if require_labels and self.labels is None:
            raise ValueError('This operation requires labels')
        if self.labels is not None and (self.labels.shape != (n,) or not np.isin(self.labels, [0, 1]).all()):
            raise ValueError('label must be a binary vector')
        self.groups = np.unique(self.targets, return_inverse=True)[1]
        self.views = {}
        available = np.zeros(n, bool)
        allowed = {'pair_id', 'label', 'target'}
        for expert in config.experts:
            for view in expert.views:
                prefix = f'{expert.name}/{view.name}/'
                keys = [prefix + k for k in ('protein', 'ligand', 'mask')]
                allowed.update(keys)
                if not any(k in a for k in keys):
                    continue
                if not all(k in a for k in keys):
                    raise ValueError(f'Incomplete view {prefix}')
                p, l, mask = [a[k] for k in keys]
                if (p.ndim != 3 or p.shape != l.shape or p.shape[0] != n
                        or p.shape[1] < 1 or p.shape[2] != view.dimension
                        or mask.shape != p.shape[:2] or mask.dtype != np.bool_):
                    raise ValueError(f'Invalid view arrays: {prefix}')
                if view.pooling == 'single' and p.shape[1] != 1:
                    raise ValueError('Single views require one token')
                if not np.isfinite(p[mask]).all() or not np.isfinite(l[mask]).all():
                    raise ValueError('Available embeddings must be finite')
                self.views.setdefault(expert.name, {})[view.name] = (p, l, mask)
                available |= mask.any(1)
        if set(a) - allowed:
            raise ValueError(f'Unknown cache keys: {set(a) - allowed}')
        if not available.all():
            raise ValueError('Every cache row requires at least one available view')

    def __len__(self):
        return len(self.ids)

    def batch(self, indices, device='cpu'):
        return {e: {v: PairView(torch.as_tensor(p[indices], dtype=torch.float32, device=device),
                                torch.as_tensor(l[indices], dtype=torch.float32, device=device),
                                torch.as_tensor(m[indices], dtype=torch.bool, device=device))
                    for v, (p, l, m) in views.items()} for e, views in self.views.items()}


def write_cache(path, pair_id, views, labels=None, targets=None):
    arrays = {'pair_id': np.asarray(pair_id, dtype=str)}
    if labels is not None:
        arrays['label'] = np.asarray(labels)
    if targets is not None:
        arrays['target'] = np.asarray(targets, dtype=str)
    for expert, values in views.items():
        for view, data in values.items():
            for name in ('protein', 'ligand', 'mask'):
                value = getattr(data, name)
                if isinstance(value, torch.Tensor):
                    value = value.detach().cpu().numpy()
                arrays[f'{expert}/{view}/{name}'] = np.asarray(value)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
