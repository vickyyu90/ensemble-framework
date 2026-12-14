"""Write a small, explicitly synthetic three-expert training demonstration."""
import argparse
import json
from pathlib import Path
import numpy as np
from view_ensemble import EnsembleConfig, ExpertSpec, ViewSpec, PairView
from view_ensemble.data import write_cache


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    config = EnsembleConfig((
        ExpertSpec('structure', (ViewSpec('global', 8), ViewSpec('local', 8, 'attention'))),
        ExpertSpec('sequence', (ViewSpec('global', 12, unit_sphere=True),)),
        ExpertSpec('third_model', (ViewSpec('global', 6),))), hidden_dim=16)
    (out / 'config.json').write_text(json.dumps(config.to_dict(), indent=2) + '\n')
    rng = np.random.default_rng(42)
    for split, n in [('train', 128), ('validation', 32), ('test', 32)]:
        labels = np.tile([0, 1], n // 2)
        views = {}
        for expert in config.experts:
            views[expert.name] = {}
            for spec in expert.views:
                k = 3 if spec.pooling == 'attention' else 1
                protein = rng.normal(size=(n, k, spec.dimension)).astype(np.float32)
                ligand = ((2 * labels[:, None, None] - 1) * protein +
                          rng.normal(size=protein.shape)).astype(np.float32)
                views[expert.name][spec.name] = PairView(protein, ligand, np.ones((n, k), bool))
        write_cache(out / f'{split}.npz', [f'{split}_{i}' for i in range(n)], views, labels,
                    np.repeat(['assay_a', 'assay_b'], n // 2))
    print(f'Synthetic demonstration written to {out}')


if __name__ == '__main__':
    main()
