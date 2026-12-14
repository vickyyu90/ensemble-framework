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
A full 102-target DUD-E / 15-target LIT-PCBA evaluation was **not rerun** during
this extraction. The smoke tests establish loading and inference compatibility,
not benchmark performance or independent generalization.
