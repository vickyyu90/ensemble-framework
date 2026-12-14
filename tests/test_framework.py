import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import torch
from view_ensemble import Ensemble, EnsembleConfig, ExpertSpec, ViewSpec, PairView
from view_ensemble.checkpoints import load_checkpoint, save_checkpoint, sha256
from view_ensemble.data import PairCache, write_cache
from view_ensemble.losses import screening_loss, activity_ranking_loss
from view_ensemble.metrics import screening_metrics

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'examples/hypseek_sprint'))
from adapter import load_example_checkpoint, legacy_views


def configuration():
    return EnsembleConfig((ExpertSpec('a', (ViewSpec('sequence', 4), ViewSpec('sites', 6, 'attention'))),
                           ExpertSpec('b', (ViewSpec('global', 3, unit_sphere=True),)),
                           ExpertSpec('c', (ViewSpec('single', 2),))), hidden_dim=8)


def features(n=8):
    return {'a': {'sequence': PairView(torch.randn(n, 1, 4), torch.randn(n, 1, 4), torch.ones(n, 1, dtype=torch.bool)),
                  'sites': PairView(torch.randn(n, 3, 6), torch.randn(n, 3, 6), torch.ones(n, 3, dtype=torch.bool))},
            'b': {'global': PairView(torch.randn(n, 1, 3), torch.randn(n, 1, 3), torch.ones(n, 1, dtype=torch.bool))}}


class FrameworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_general_experts_and_frozen_inputs(self):
        model = Ensemble(configuration())
        x = features()
        x['a']['sequence'].protein.requires_grad_()
        result = model(x)
        result['predictions']['screening'].sum().backward()
        self.assertIsNone(x['a']['sequence'].protein.grad)
        self.assertIsNotNone(model.fusion[0].weight.grad)
        self.assertEqual(result['expert_vectors'].shape, (8, 3, 8))
        self.assertFalse(result['available'][:, 2].any())

    def test_padding_and_all_missing(self):
        model = Ensemble(configuration()).eval()
        x = features()
        local = x['a']['sites']
        local.mask[:, 1:] = False
        a = model(x)['predictions']['screening']
        local.protein[:, 1:] = float('nan')
        local.ligand[:, 1:] = float('nan')
        b = model(x)['predictions']['screening']
        torch.testing.assert_close(a, b)
        for views in x.values():
            for v in views.values():
                v.mask[:] = False
        with self.assertRaises(ValueError):
            model(x)

    def test_single_pocket_still_transforms(self):
        config = EnsembleConfig((ExpertSpec('only', (ViewSpec('local', 4, 'attention'),)),), hidden_dim=8)
        model = Ensemble(config)
        x = {'only': {'local': PairView(torch.randn(2, 1, 4), torch.randn(2, 1, 4), torch.ones(2, 1, dtype=torch.bool))}}
        result = model(x)
        torch.testing.assert_close(result['attention']['only.local'], torch.ones(2, 1))
        result['fused'].sum().backward()
        self.assertGreater(model.adapters['only']['d4'][1].weight.grad.abs().sum().item(), 0)

    def test_checkpoint_roundtrip(self):
        model = Ensemble(configuration()).eval()
        x = features()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pt'
            save_checkpoint(path, model, epoch=1)
            restored, metadata = load_checkpoint(path)
            torch.testing.assert_close(model(x)['fused'], restored(x)['fused'])
            self.assertEqual(metadata['epoch'], 1)

    def test_historical_prediction_parity(self):
        checkpoint = ROOT / 'examples/hypseek_sprint/checkpoints/epoch_001.pt'
        provenance = json.loads((ROOT / 'tests/fixtures/provenance.json').read_text())
        self.assertEqual(sha256(checkpoint), provenance['checkpoint_sha256'])
        model, _ = load_example_checkpoint(checkpoint)
        with np.load(ROOT / 'tests/fixtures/historical_reference.npz', allow_pickle=False) as a:
            x = {e: {k: torch.from_numpy(a[f'{e}_{k}']) for k in ('protein', 'ligand', 'mask')}
                 for e in ('hypseek', 'sprint')}
            result = model(legacy_views(x))
            for output, expected in [(result['predictions']['screening'], 'expected_score'),
                                     (result['fused'], 'expected_fused'),
                                     (result['attention']['hypseek.local'], 'expected_attention')]:
                torch.testing.assert_close(output, torch.from_numpy(a[expected]), atol=1e-6, rtol=1e-6)

    def test_ties_are_order_independent(self):
        a = screening_metrics([1, 1, 0, 0], [0, 0, 0, 0])
        b = screening_metrics([0, 1, 0, 1], [0, 0, 0, 0])
        self.assertEqual(a, b)
        self.assertEqual(a['ef_1pct'], 1.)
        with self.assertRaises(ValueError):
            screening_metrics([.5, 1], [0, 1])

    def test_ranking_gradients_and_single_class(self):
        scores = torch.tensor([0., 0.], requires_grad=True)
        loss = screening_loss(scores, torch.tensor([1., 0.]), torch.zeros(2, dtype=torch.long), .5)
        loss.backward()
        self.assertLess(scores.grad[0].item(), 0)
        self.assertGreater(scores.grad[1].item(), 0)
        self.assertEqual(activity_ranking_loss(scores, torch.ones(2), torch.zeros(2)).item(), 0)

    def test_cache_validation_and_cli_lifecycle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = configuration()
            (root / 'config.json').write_text(json.dumps(config.to_dict()))
            for name in ('train', 'val'):
                write_cache(root / f'{name}.npz', [f'{name}_{i}' for i in range(8)], features(),
                            labels=[0, 1] * 4, targets=['t'] * 8)
            cache = PairCache(root / 'train.npz', config, True)
            self.assertEqual(len(cache), 8)
            command = [sys.executable, '-m', 'view_ensemble.cli']
            subprocess.run(command + ['train', '--config', str(root/'config.json'), '--train', str(root/'train.npz'),
                '--validation', str(root/'val.npz'), '--epochs', '1', '--batch-size', '4', '--output', str(root/'fit')],
                check=True, capture_output=True, text=True)
            subprocess.run(command + ['evaluate', '--checkpoint', str(root/'fit/best.pt'), '--cache', str(root/'val.npz'),
                '--output', str(root/'eval')], check=True, capture_output=True, text=True)
            self.assertTrue((root / 'eval/predictions.npz').is_file())
            write_cache(root / 'bad.npz', ['duplicate'] * 8, features())
            with self.assertRaises(ValueError):
                PairCache(root / 'bad.npz', config)


if __name__ == '__main__':
    unittest.main()
