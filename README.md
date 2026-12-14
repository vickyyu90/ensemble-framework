# View Ensemble

A general learned ensemble framework for frozen expert representations. Experts can
provide one or more views (for example, sequence, structure, or local candidates).
Expert names, embedding dimensions, views, and task heads are configuration choices.
**HypSeek + SPRINT is the worked example, not a requirement of the framework.**

The implementation extracts the geometry-aware fusion architecture used by the
supplied `epoch_001.pt`. It runs independently of the original research repository.

## Method

For each paired view, the model constructs
`[p, l, p*l, abs(p-l), cosine(p,l), log1p(||p||), log1p(||l||)]`.
Views with `unit_sphere=true` first normalize both embeddings and replace the two
radius channels with zero, preserving cosine-based expert geometry.

1. Expert-specific adapters map these interaction features to a common width.
   Same-width views of the same expert share an adapter.
2. A shared residual value encoder transforms every view.
3. Masked attention pools candidate views; single-token views retain the learned
   transformations. Each multi-view expert merges its views and availability flags.
4. A learned fusion network combines expert vectors and availability flags, followed
   by configurable task heads.

Encoders remain frozen: input embeddings are detached by default. Missing experts
and padded candidates are supported; a pair must have at least one available view.
Native scores are not separately added to the prediction. Attention weights describe
candidate pooling, not calibrated explanations or confidence.

The core supports any configured number of experts. Within each view, paired
embeddings must have equal dimensions and occupy compatible coordinates. Different
experts/views may use different widths. For encoders with unequal paired widths,
provide an upstream paired projection. Adding experts changes the architecture and
requires training; existing weights cannot be assigned to arbitrary new encoders.

## Install and test

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

Python 3.10+, PyTorch, NumPy, and scikit-learn are required. CPU inference works;
select a suitable PyTorch CUDA build for GPU use. No expert encoder dependencies
are needed to work with exported embeddings.

## Quick start with three synthetic experts

```bash
python examples/synthetic.py --output data/toy
view-ensemble train --config data/toy/config.json \
  --train data/toy/train.npz --validation data/toy/validation.npz \
  --epochs 2 --output runs/toy
view-ensemble evaluate --checkpoint runs/toy/best.pt \
  --cache data/toy/test.npz --output runs/toy_test
```

This is a software demonstration with artificial data, not a scientific benchmark.
Run commands from this repository root. Output directories must be new.

## HypSeek + SPRINT checkpoint and benchmarks

The original, unmodified weights are included at
[`examples/hypseek_sprint/checkpoints/epoch_001.pt`](examples/hypseek_sprint/checkpoints/epoch_001.pt).
See the [example guide](examples/hypseek_sprint/README.md) for DUD-E and LIT-PCBA
commands and input preparation requirements.

**Checkpoint provenance:** this epoch was trained jointly on DUD-E and LIT-PCBA.
Evaluation on those datasets reproduces training-set behavior; it is not an
independent or zero-shot test. The checkpoint contains only fusion weights, not
HypSeek/SPRINT encoders or benchmark feature banks. The full training metadata and
SHA-256 are in [provenance.json](examples/hypseek_sprint/checkpoints/provenance.json).

The example loader strictly remaps historical parameter names into the general
architecture. Regression fixtures compare its logits, fused vectors, and attention
against the original implementation, including missing-expert cases.

## Your own experts

```python
from view_ensemble import Ensemble, EnsembleConfig, ExpertSpec, ViewSpec, PairView

config = EnsembleConfig(experts=(
    ExpertSpec("structure_model", (
        ViewSpec("global", 128),
        ViewSpec("candidates", 128, pooling="attention"),
    )),
    ExpertSpec("sequence_model", (ViewSpec("global", 512, unit_sphere=True),)),
), hidden_dim=256)
model = Ensemble(config)
# A PairView contains protein and ligand tensors [B, K, D] and a bool mask [B, K].
# For single pooling, K must be 1. Omitted configured experts/views are unavailable.
# output = model({"structure_model": {"global": PairView(p, l, mask)}, ...})
# logits = output["predictions"]["screening"]
```

The Python model supports multiple scalar heads; the CLI implements binary
screening with class-balanced BCE and within-target minibatch pairwise ranking.
It selects checkpoints by validation target-macro AUROC. Optional local candidate
supervision is exposed in `losses.py`. The bundled checkpoint used no alignment
loss. Multi-task schedules and upstream encoder training are outside this package.

### Cache contract

Export one pickle-free NPZ for each train/validation/test split:

| Key | Shape | Meaning |
| --- | --- | --- |
| `pair_id` | `[N]` strings | Unique stable IDs, disjoint across train/validation |
| `target` | `[N]` strings | Assay/group IDs; defaults to one group |
| `label` | `[N]` | Observed binary labels; optional only for prediction |
| `<expert>/<view>/protein` | `[N,K,D]` | Paired protein/entity features |
| `<expert>/<view>/ligand` | `[N,K,D]` | Matching ligand/entity features |
| `<expert>/<view>/mask` | `[N,K]` bool | Available candidates |

Arrays must already be aligned by pair ID. Use
`view_ensemble.data.write_cache` to write them. Padding may contain NaNs; available
features must be finite. Unknown fields and incomplete views are rejected. These
small/medium caches are loaded in memory. The benchmark example instead batches
pairs from shared ligand/protein banks to avoid materializing all candidate pairs.

Evaluate held-out data with `view-ensemble evaluate`; use `predict` for unlabeled
caches. Both write `predictions.npz` and a report. Metrics include target-macro
ROC-AUC, average precision, BEDROC (alpha 80.5), and enrichment at 0.1%, 0.5%, 1%,
and 5%. Ties use expected enrichment under random within-tie ordering. Single-class
targets are marked undefined and excluded from macro metrics. Training uses only
observed activity labels; do not manufacture negatives from unknown interactions.
Split by the biological/chemical entities appropriate to your claim: ID checks
alone do not prevent scaffold, family, assay, or pretrained-data overlap.

## Layout

```text
src/view_ensemble/       General model, config, losses, cache IO, metrics, CLI
examples/synthetic.py   Three-expert end-to-end demonstration
examples/hypseek_sprint/ Model-specific adapter, benchmark evaluator, checkpoint
tests/                  Regression and integration tests
```

## License and attribution

GPL-3.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). The ensemble code is derived
from the author's existing research implementation. Expert models and datasets
retain their own licenses and attribution requirements; their assets are not
redistributed here.
