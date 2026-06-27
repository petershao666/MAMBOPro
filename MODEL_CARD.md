# MAMBOPro v4 model card

## Intended use

MAMBOPro v4 predicts one of five sleep stages for the center epoch of a
15-epoch, single-channel Fpz-Cz EEG context window. It is intended for sleep
staging research and retrospective analysis.

## Not intended for

- clinical diagnosis or unsupervised clinical decision-making;
- zero-latency streaming, because the model uses future context;
- inputs with unverified electrode montages or sampling rates;
- patient populations not represented by the evaluation datasets.

## Inputs and outputs

- Input tensor: `[batch, 15, 3000, 1]`
- Sampling: 100 Hz
- Epoch duration: 30 seconds
- Output tensor: `[batch, 5]`
- Class order: W, N1, N2, N3, REM

## Architecture

Two convolution streams encode short spindle-scale and long delta-scale
patterns. Their features are concatenated, recalibrated with squeeze-and-
excitation, and pooled into six tokens per epoch. Three bidirectional Mamba-2
blocks model the resulting 90-token sequence. The classifier averages the six
tokens associated with the center epoch.

## Evaluation status

The included 84.91% accuracy and 81.27% macro-F1 snapshot comes from the
original v4 experiment and is under protocol correction because the original
checkpoint selection observed the held-out fold. The public training script
uses a separate validation subject. Do not treat the snapshot as a finalized
clinical or publication benchmark.

## Known limitations

N1 remains the least reliable stage. Performance may vary substantially across
subjects, devices, montages, acquisition sites, age groups, and sleep
pathologies. The current release has not established external-dataset
generalization.
