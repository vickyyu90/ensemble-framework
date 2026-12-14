"""Native checkpoint IO and a strict importer for the supplied historical example."""
import hashlib
from pathlib import Path
import torch
from .config import EnsembleConfig
from .model import Ensemble


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_checkpoint(path, device='cpu'):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('format') != 'view-ensemble-v1':
        raise ValueError('Expected a native view-ensemble-v1 checkpoint; use the example importer for historical weights')
    model = Ensemble(EnsembleConfig.from_dict(state['config']))
    model.load_state_dict(state['state_dict'], strict=True)
    model.eval().to(device)
    metadata = {k: v for k, v in state.items() if k != 'state_dict'}
    metadata['sha256'] = sha256(path)
    return model, metadata


def save_checkpoint(path, model, **metadata):
    if {'format', 'config', 'state_dict'} & metadata.keys():
        raise ValueError('Metadata contains reserved keys')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(dict(format='view-ensemble-v1', config=model.config.to_dict(),
                    state_dict=model.state_dict(), **metadata), temporary)
    temporary.replace(path)
