"""Evaluate the supplied checkpoint on prepared DUD-E or LIT-PCBA feature banks."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from adapter import bank_views, load_example_checkpoint
from view_ensemble.checkpoints import sha256
from view_ensemble.cli import target_metrics


class ScreeningBank:
    def __init__(self, root, sequence_bank):
        self.root = Path(root)
        self.manifest = json.loads((self.root / 'manifest.json').read_text())
        self.dataset = self.manifest.get('dataset', 'LIT-PCBA')
        if self.dataset not in ('DUD-E', 'LIT-PCBA'):
            raise ValueError('Expected DUD-E or LIT-PCBA manifest')
        with np.load(sequence_bank, allow_pickle=False) as archive:
            self.sequence = dict(archive)
        for name, attr in [('hypseek_proteins', 'hp'), ('sprint_proteins', 'sp')]:
            with np.load(self.root / f'{name}.npz', allow_pickle=False) as archive:
                setattr(self, attr, dict(archive))
        for name, emb, availability in [('hypseek', 'hl', 'ha'), ('sprint', 'sl', 'sa')]:
            with np.load(self.root / f'{name}_ligands.npz', allow_pickle=False) as archive:
                values = archive['embeddings']
                mask = archive['available'] if 'available' in archive else np.ones(len(values), bool)
                if mask.dtype != np.bool_ or mask.shape != (len(values),):
                    raise ValueError('Invalid ligand availability')
                if values.ndim != 2 or values.shape[1] != (128 if name == 'hypseek' else 1024):
                    raise ValueError('Invalid ligand embedding width')
                # Validate in chunks to avoid allocating another full ligand bank.
                for start in range(0, len(values), 8192):
                    if not np.isfinite(values[start:start+8192][mask[start:start+8192]]).all():
                        raise ValueError('Nonfinite available ligand features')
                setattr(self, emb, values)
                setattr(self, availability, mask)
        if len(self.hl) != len(self.sl):
            raise ValueError('Ligand banks must share the same canonical row order and length')
        for info in self.manifest['targets'].values():
            if not info['templates'] or len(set(info['templates'])) != len(info['templates']):
                raise ValueError('Expected unique, nonempty receptor templates')
            for protein in info['templates']:
                if (self.hp[protein].ndim != 2 or self.hp[protein].shape[1] != 128
                        or self.sp[protein].shape != (1024,) or self.sequence[protein].shape != (128,)):
                    raise ValueError('Invalid protein bank dimensions')
                if not all(np.isfinite(x).all() for x in (self.hp[protein], self.sp[protein], self.sequence[protein])):
                    raise ValueError('Nonfinite protein features')

    def assay(self, target):
        with np.load(self.root / 'assays' / f'{target}.npz', allow_pickle=False) as archive:
            a = dict(archive)
        idx, labels = a['ligand_index'], a['label']
        if (idx.ndim != 1 or not len(idx) or not np.issubdtype(idx.dtype, np.integer)
                or (idx < 0).any() or (idx >= len(self.hl)).any()
                or labels.shape != idx.shape or not np.isin(labels, [0, 1]).all()
                or a['compound_id'].shape != idx.shape):
            raise ValueError('Invalid assay IDs, indices, or labels')
        return a

    def views(self, protein, indices, device):
        return bank_views(protein, indices, self.hp, self.sp, self.hl, self.sl,
                          self.ha, self.sa, self.sequence, device)


def evaluate(args):
    model, metadata = load_example_checkpoint(args.checkpoint, args.device)
    bank = ScreeningBank(args.root, args.sequence_bank)
    targets = args.targets or list(bank.manifest['targets'])
    if not set(targets).issubset(bank.manifest['targets']) or len(set(targets)) != len(targets):
        raise ValueError('Unknown or duplicate targets')
    sequence_hash = sha256(args.sequence_bank)
    protocol = metadata.get('training_protocol', {})
    expected_hash = protocol.get('datasets', {}).get(bank.dataset, {}).get('sequence_bank_sha256')
    if expected_hash and sequence_hash != expected_hash:
        raise ValueError('Sequence bank hash differs from the supplied checkpoint training provenance')
    pocket_provenance = Path(args.root) / 'pockets/provenance.json'
    if protocol.get('max_pocket_atoms'):
        if not pocket_provenance.exists():
            raise ValueError('Missing pockets/provenance.json for historical checkpoint')
        if json.loads(pocket_provenance.read_text())['max_atoms'] != protocol['max_pocket_atoms']:
            raise ValueError('Pocket preparation differs from checkpoint: expected max_atoms=511')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    report = {'dataset': bank.dataset, 'checkpoint_sha256': metadata['sha256'],
              'checkpoint_epoch': metadata.get('epoch'), 'sequence_bank_sha256': sequence_hash,
              'checkpoint_training_protocol': protocol,
              'evaluation_scope': 'smoke subset' if args.smoke_rows else ('selected targets' if args.targets else 'full dataset'),
              'independent_zero_shot_estimate': False if bank.dataset in protocol.get('datasets', {}) else None,
              'aggregation': 'Mean receptor logits per ligand; retain original assay rows',
              'failure_policy': 'Retain unscorable rows with a tied bottom score',
              'tie_policy': 'Expected enrichment and BEDROC under random ordering within score ties',
              'targets': {}}
    with torch.inference_mode():
        for target in targets:
            assay = bank.assay(target)
            rows = np.arange(len(assay['label']))
            if args.smoke_rows and len(rows) > args.smoke_rows:
                rows = np.linspace(0, len(rows)-1, args.smoke_rows, dtype=int)
            idx, labels = assay['ligand_index'][rows], assay['label'][rows]
            unique, reverse = np.unique(idx, return_inverse=True)
            scorable = bank.ha[unique] | bank.sa[unique]
            scores = np.zeros(len(unique), dtype=np.float64)
            templates = bank.manifest['targets'][target]['templates']
            for protein in templates:
                for start in range(0, len(unique), args.batch_size):
                    selection = np.arange(start, min(start + args.batch_size, len(unique)))
                    selected = selection[scorable[selection]]
                    if len(selected):
                        value = model(bank.views(protein, unique[selected], args.device))['predictions']['screening']
                        scores[selected] += value.cpu().numpy().astype(np.float64) / len(templates)
            scores[~scorable] = np.finfo(np.float32).min
            raw, available = scores[reverse], scorable[reverse]
            np.savez_compressed(out / f'{target}.npz', ligand_index=idx,
                                compound_id=assay['compound_id'][rows], label=labels,
                                score=raw, scorable=available, source_row=rows)
            metrics = target_metrics(labels, raw, np.full(len(rows), target))['targets'][target]
            metrics['unscorable_rows'] = int((~available).sum())
            metrics['receptor_count'] = len(templates)
            report['targets'][target] = metrics
            (out / 'metrics.partial.json').write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps({'target': target, **metrics}), flush=True)
    valid = [r for r in report['targets'].values() if 'roc_auc' in r]
    names = ('roc_auc', 'average_precision', 'bedroc_80_5', 'ef_0.1pct', 'ef_0.5pct', 'ef_1pct', 'ef_5pct')
    report['macro_mean'] = {k: float(np.mean([r[k] for r in valid])) for k in names} if valid else {}
    report['targets_with_defined_metrics'] = len(valid)
    (out / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'scope': report['evaluation_scope'], 'macro_mean': report['macro_mean']}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', default=str(Path(__file__).parent / 'checkpoints/epoch_001.pt'))
    p.add_argument('--root', required=True)
    p.add_argument('--sequence-bank', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--targets', nargs='+')
    p.add_argument('--smoke-rows', type=int, default=0, help='Evenly spaced subset per target; not a benchmark result')
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=1)
    args = p.parse_args()
    if args.batch_size < 1 or args.threads < 1 or args.smoke_rows < 0:
        p.error('Invalid batch size, thread count, or smoke row count')
    torch.set_num_threads(args.threads)
    evaluate(args)


if __name__ == '__main__':
    main()
