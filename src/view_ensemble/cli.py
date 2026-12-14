"""Train and evaluate configurable ensembles on exported frozen-feature caches."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from .config import EnsembleConfig
from .model import Ensemble
from .data import PairCache
from .checkpoints import load_checkpoint, save_checkpoint
from .losses import screening_loss
from .metrics import screening_metrics


def predict(model, cache, batch_size, device):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(cache.batch(slice(i, i + batch_size), device))[
            'predictions']['screening'].cpu().numpy() for i in range(0, len(cache), batch_size)])


def target_metrics(labels, scores, targets):
    results = {}
    for target in np.unique(targets):
        selected = targets == target
        y = labels[selected]
        results[str(target)] = (screening_metrics(y, scores[selected]) if len(np.unique(y)) == 2
                               else {'n': int(selected.sum()), 'undefined': 'Only one label class'})
    valid = [r for r in results.values() if 'roc_auc' in r]
    names = ('roc_auc', 'average_precision', 'bedroc_80_5', 'ef_0.1pct', 'ef_0.5pct', 'ef_1pct', 'ef_5pct')
    return {'targets': results, 'macro_mean': {k: float(np.mean([r[k] for r in valid])) for k in names}
            if valid else {}, 'targets_with_defined_metrics': len(valid)}


def train(args):
    config = EnsembleConfig.from_dict(json.loads(Path(args.config).read_text()))
    if config.tasks != ('screening',):
        raise ValueError('CLI training supports the screening task; use the Python API for other heads')
    train_set = PairCache(args.train, config, require_labels=True)
    validation = PairCache(args.validation, config, require_labels=True)
    if set(train_set.ids) & set(validation.ids):
        raise ValueError('Training and validation pair IDs overlap')
    prevalence = {}
    for group in np.unique(train_set.groups):
        p = float(train_set.labels[train_set.groups == group].mean())
        if not 0 < p < 1:
            raise ValueError('Each training target needs observed positive and negative examples')
        prevalence[int(group)] = p
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = Ensemble(config).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best, history = -np.inf, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        batches = []
        for group in np.unique(train_set.groups):
            rows = rng.permutation(np.flatnonzero(train_set.groups == group))
            batches.extend((int(group), rows[i:i + args.batch_size]) for i in range(0, len(rows), args.batch_size))
        rng.shuffle(batches)
        total = 0.
        for group, rows in batches:
            scores = model(train_set.batch(rows, args.device))['predictions']['screening']
            labels = torch.as_tensor(train_set.labels[rows], dtype=torch.float32, device=args.device)
            groups = torch.zeros(len(rows), dtype=torch.long, device=args.device)
            loss = screening_loss(scores, labels, groups, prevalence[group], args.ranking_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training objective')
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total += float(loss.detach()) * len(rows)
        scores = predict(model, validation, args.batch_size, args.device)
        report = target_metrics(validation.labels, scores, validation.targets)
        if not report['macro_mean']:
            raise ValueError('Validation needs at least one target with both classes')
        value = report['macro_mean']['roc_auc']
        record = {'epoch': epoch, 'training_loss': total / len(train_set), 'validation': report}
        metadata = dict(epoch=epoch, validation=report, seed=args.seed,
                        objective='Class-balanced BCE + within-target minibatch ranking',
                        ranking_weight=args.ranking_weight, selection='Validation target-macro AUROC')
        save_checkpoint(output / f'epoch_{epoch:03d}.pt', model, **metadata)
        if value > best:
            best = value
            save_checkpoint(output / 'best.pt', model, **metadata)
        history.append(record)
        (output / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
        print(json.dumps(record), flush=True)


def evaluate(args):
    model, metadata = load_checkpoint(args.checkpoint, args.device)
    cache = PairCache(args.cache, model.config, require_labels=args.command == 'evaluate')
    scores = predict(model, cache, args.batch_size, args.device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / 'predictions.npz', pair_id=cache.ids, target=cache.targets, score=scores)
    report = {'checkpoint_sha256': metadata['sha256'], 'checkpoint_epoch': metadata.get('epoch')}
    if cache.labels is not None:
        report.update(target_metrics(cache.labels, scores, cache.targets))
    (output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    training = commands.add_parser('train')
    for name in ('config', 'train', 'validation'):
        training.add_argument('--' + name, required=True)
    training.add_argument('--epochs', type=int, default=5)
    training.add_argument('--lr', type=float, default=1e-4)
    training.add_argument('--seed', type=int, default=42)
    training.add_argument('--ranking-weight', type=float, default=1.)
    for name in ('predict', 'evaluate'):
        p = commands.add_parser(name)
        p.add_argument('--checkpoint', required=True)
        p.add_argument('--cache', required=True)
    for p in (training, *[commands.choices[n] for n in ('predict', 'evaluate')]):
        p.add_argument('--output', required=True)
        p.add_argument('--batch-size', type=int, default=256)
        p.add_argument('--device', default='cpu')
        p.add_argument('--threads', type=int, default=1)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error('batch-size and threads must be positive')
    if args.command == 'train' and (args.epochs < 1 or not np.isfinite(args.lr) or args.lr <= 0
                                   or not np.isfinite(args.ranking_weight) or args.ranking_weight < 0):
        parser.error('Invalid training parameters')
    torch.set_num_threads(args.threads)
    train(args) if args.command == 'train' else evaluate(args)


if __name__ == '__main__':
    main()
