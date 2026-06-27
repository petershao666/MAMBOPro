# Reproducibility protocol

## Scope of this release

Version 0.1.0 publishes the MAMBOPro v4 architecture and a clean experimental
pipeline. It deliberately excludes v1-v3 code, private working notebooks,
cached datasets, checkpoints, and unpublished paper notes.

## Original snapshot versus release pipeline

The aggregate files under `results/` were recovered from the original v4
experiment. The original training notebook used the held-out subject both for
evaluation and for checkpoint selection. This creates model-selection leakage,
so the snapshot is preserved as preliminary evidence rather than presented as
a final publication-quality estimate.

The public `scripts/train_loso.py` pipeline uses:

- one held-out test subject;
- one distinct validation subject for checkpoint selection and early stopping;
- the remaining 18 subjects for training;
- one final test evaluation after training;
- no HMM smoothing.

For a full cross-validation rerun, rotate the test subject from 0 to 19. By
default, the validation subject is `(test_subject + 1) mod 20`. This makes the
split deterministic and ensures that every fold has disjoint train,
validation, and test subjects.

## Dataset

Sleep-EDF Expanded is downloaded by MNE from PhysioNet. This repository does
not redistribute the recordings.

Canonical choices:

| Item | Value |
|---|---|
| Cohort | Sleep Cassette, subjects 0-19 |
| Recording | Night 1 |
| Channel | Fpz-Cz |
| Sampling rate | 100 Hz |
| Epoch duration | 30 seconds |
| Filter | 0.3-35 Hz |
| Labels | W, N1, N2, N3+N4, REM |
| Wake crop | 60 epochs before first and after last sleep epoch |
| Normalization | Per-recording z-score after wake crop |
| Input context | 15 consecutive epochs |
| Target | Center epoch |

Cached subject files are local artifacts and are ignored by Git.

## Optimization

| Item | Value |
|---|---:|
| Optimizer | AdamW |
| Learning rate | 3e-4 |
| Weight decay | 1e-2 |
| Scheduler | Cosine annealing |
| Maximum epochs | 40 |
| Early stopping patience | 15 |
| Batch size | 128 |
| Loss | Focal loss, gamma=1.0 |
| Class weights | Square-root inverse frequency |
| N1 cap | At most 2x the N2 weight |
| Precision | BF16 AMP on supported CUDA hardware |
| Seed | 42 |

## Aggregation

Publication metrics should be calculated from concatenated predictions across
all held-out test subjects:

- pooled accuracy;
- pooled macro-F1;
- pooled Cohen's kappa;
- per-class precision, recall, and F1;
- the pooled confusion matrix.

Per-fold mean and standard deviation should be reported separately. Do not
average fold confusion matrices after normalization.

## Items pending for the manuscript

- Complete all corrected subject-held-out folds.
- Archive exact split and environment manifests.
- Add at least one external dataset.
- Add architecture ablations using the same corrected protocol.
- Release final checkpoints after the results are frozen.
