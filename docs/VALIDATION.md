# Validation

The following checks were run when extracting this repository:

- Eight automated tests passed, covering configurable three-expert fusion,
  frozen inputs, missing experts, masked NaNs, single-candidate transformation,
  checkpoint round trips, original-model regression fixtures, tie handling,
  ranking gradients, cache validation, and CLI training/evaluation.
- An editable package installation succeeded. The documented synthetic example
  completed two training epochs and held-out evaluation through the installed CLI.
- Historical checkpoint conversion loaded all parameters strictly. On eight
  synthetic regression pairs, logits, fused vectors, and pocket attention matched
  the original implementation exactly on CPU.
- Real-data smoke evaluations completed for 32 evenly spaced DUD-E `aa2ar` rows
  and 32 LIT-PCBA `ADRB2` rows (the latter averages eight receptors).
  Predictions matched saved predictions from the original epoch-1 evaluation,
  with maximum absolute differences of 9.54e-7 and 4.77e-7 respectively.

The fixtures record checkpoint/source hashes and smoke comparison results under
`tests/fixtures/`. Smoke outputs are local ignored files under `runs/`.
A subsequent full DUD-E evaluation completed successfully using the new repository
and bundled checkpoint: 102 targets and 1,434,019 rows. Four unscorable rows were
retained at a tied bottom score. Target-macro ROC-AUC was 0.96442810, average
precision 0.70935686, BEDROC (alpha 80.5) 0.78368277, and EF 1% 49.71129328.
Predictions matched the original saved evaluation within 3.82e-6 absolute error.
The local report is `runs/dude_epoch001_34871/metrics.json`.

The full 15-target LIT-PCBA evaluation has not been rerun in this repository.
