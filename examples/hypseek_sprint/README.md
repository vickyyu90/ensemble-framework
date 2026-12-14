# Example: HypSeek + SPRINT

This adapter applies the general framework to HypSeek global sequence and local
pocket views (128D), together with a SPRINT global view (1024D). HypSeek retains
spatial coordinates and norms; SPRINT uses unit-sphere geometry. The configuration
is in `config.json`.

## Included checkpoint

`checkpoints/epoch_001.pt` is the original epoch-1 fusion checkpoint, 7,422,477 bytes.
SHA-256: `21670b9266d159e8aef524f90b093c2de4596dcdd9b4b073ede1df2bd5b1eafc`.
Its recorded source run is `elf_binding_joint_fresh/epochs/epoch_001.pt`.

It was trained on all scorable rows of DUD-E (102 targets) and LIT-PCBA (15 targets),
using class-balanced BCE plus within-target ranking. The pocket limit was 511
atoms. No alignment loss was used. Both datasets also served for training-set
monitoring/checkpoint selection. Results on them are **in-sample reproduction**.
Use separately held-out data and a properly trained checkpoint for generalization
claims. `checkpoints/provenance.json` preserves the original metadata.

## Prepare input banks

The example consumes frozen features, not raw SMILES/PDB files. Generate features
with the same pretrained HypSeek and SPRINT encoders and preprocessing used by the
checkpoint. The encoder weights and multi-GB feature banks are external assets.
The expected layout for each dataset is:

```text
dataset/
  manifest.json
  hypseek_proteins.npz
  sprint_proteins.npz
  hypseek_ligands.npz
  sprint_ligands.npz
  assays/<target>.npz
  pockets/provenance.json
hypseek_sequence_proteins.npz
```

- `manifest.json`: `{"dataset":"DUD-E", "targets":{"aa2ar":{"templates":["aa2ar__3eml"]}}}`.
  Use `LIT-PCBA` for the other dataset. Legacy LIT-PCBA manifests without `dataset`
  are accepted. Targets/receptor IDs must match all banks.
- `hypseek_proteins.npz`: one `[K,128]` spatial embedding array per receptor key.
  A receptor with no pockets may have `[0,128]`.
- `hypseek_sequence_proteins.npz`: one `[128]` sequence embedding per receptor key.
- `sprint_proteins.npz`: one `[1024]` array per receptor key.
- Ligand NPZ files: `embeddings` `[L,128]` / `[L,1024]`, and boolean `available` `[L]`.
  Omitted availability means all rows available. **Both banks must use the same
  canonical ligand order**; shape checks cannot establish chemical identity.
- Assay NPZ: integer `ligand_index` `[N]` into those banks, binary `label` `[N]`,
  and `compound_id` `[N]`. Original rows and duplicate chemical records are retained.
- `pockets/provenance.json`: includes `"max_atoms":511` for the supplied checkpoint.

The evaluator checks the sequence bank SHA-256 against the corresponding hash in
the checkpoint. Matching shapes alone do not establish encoder compatibility;
preserve the encoder identity and preprocessing provenance when exporting features.
The existing research workflow generated these banks with
`export_hypseek_protein.py`, the HypSeek pocket exporter, and SPRINT feature exports.
This repository starts at the frozen-feature interface; it does not install or run
those external encoders.

## Run DUD-E

From the repository root, after `pip install -e .`:

```bash
python examples/hypseek_sprint/evaluate.py \
  --root /path/to/dud_e_pockets_511 \
  --sequence-bank /path/to/dud_e/hypseek_sequence_proteins.npz \
  --output runs/dude_epoch001 --device cuda:0
```

## Run LIT-PCBA

```bash
python examples/hypseek_sprint/evaluate.py \
  --root /path/to/litpcba_pockets_511 \
  --sequence-bank /path/to/litpcba/hypseek_sequence_proteins.npz \
  --output runs/litpcba_epoch001 --device cuda:0
```

The bundled checkpoint is the default. Override with `--checkpoint PATH`.
Use `--device cpu --threads 4` without a GPU. Pair inference is batched, but compressed
ligand banks are loaded into RAM: allow roughly 8–12 GB for DUD-E and several GB
for LIT-PCBA. For a quick smoke check, append `--targets aa2ar --smoke-rows 32`
(DUD-E) or `--targets ADRB2 --smoke-rows 32` (LIT-PCBA), using a new output directory.
These subsets are explicitly marked as smoke tests and cannot reproduce full metrics.

The evaluator averages logits across receptor templates, restores original assay
row order, and assigns unscorable rows a tied bottom score. It writes a prediction
NPZ per target, `metrics.partial.json`, and a final `metrics.json`, with checkpoint
identity, training provenance, metric definitions, and evaluation scope. It never
fits parameters or uses test labels to alter predictions.

## Native checkpoint format

The historical parameter conversion lives only in `adapter.py`; the core knows
nothing about HypSeek or SPRINT. Conversion does not retrain or modify predictions:

```bash
python examples/hypseek_sprint/convert_checkpoint.py --output runs/epoch_001_native.pt
```

The resulting checkpoint works with `view_ensemble.checkpoints.load_checkpoint`.
To train a new instance, use `config.json` and the general `view-ensemble train`
command with the pair caches documented in the main README. Supply your own
training/validation split. This CLI uses the same architecture and screening
objective, but its cache training schedule is not a bit-for-bit recreation of the
historical joint, multi-receptor bank training run.
