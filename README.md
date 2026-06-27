# MAMBOPro v4

MAMBOPro is a lightweight bidirectional Mamba-2 model for five-class sleep
staging from a single Fpz-Cz EEG channel.

This repository is the clean public release of **v4 only**. Historical MAMBO
versions and competition materials are intentionally excluded.

## Status

This is an early research release containing the v4 architecture,
Sleep-EDF-20 preprocessing, a leakage-safe training entry point, configuration,
and an auditable snapshot of the original experiment.

The original experiment reached the following pooled metrics over 20,346
center-epoch predictions:

| Metric | Value |
|---|---:|
| Accuracy | 84.91% |
| Macro-F1 | 81.27% |
| Cohen's kappa | 0.7917 |

| Stage | Precision | Recall | F1 |
|---|---:|---:|---:|
| W | 91.46% | 86.18% | 88.74% |
| N1 | 52.38% | 66.53% | 58.61% |
| N2 | 90.97% | 83.28% | 86.95% |
| N3 | 83.33% | 90.57% | 86.80% |
| REM | 81.47% | 89.40% | 85.25% |

> **Evaluation note:** the original notebook monitored the held-out fold while
> selecting checkpoints. The numbers above are therefore a preliminary
> experiment snapshot, not the final publication claim. The training entry
> point in this repository reserves a separate subject for validation and
> evaluates the test subject once after checkpoint selection. Corrected
> cross-validation results will replace this snapshot.

## Architecture

```text
15 × 30 s Fpz-Cz EEG epochs
        |
        +-- spindle-scale CNN (k=50, 25, 15)
        |
        +-- delta-scale CNN   (k=400, 100, 50)
        |
      concatenate -> SE block -> mixed max/average pooling
        |
      90 tokens × 128 dimensions
        |
      3 × Pre-LN bidirectional Mamba-2 blocks
        |
      mean of the six center-epoch tokens
        |
      W / N1 / N2 / N3 / REM
```

- Input: `[batch, 15, 3000, 1]`
- Trainable parameters: 2,306,981
- Context: 7.5 minutes
- Backbone: three bidirectional Mamba-2 blocks
- Output: logits for five AASM sleep stages

## Repository layout

```text
configs/             v4 baseline configuration
docs/                protocol and reproducibility notes
figures/             selected v4 analysis figures
results/             original aggregate result snapshot
scripts/             preprocessing, training, evaluation, and checks
src/mambopro/        installable v4 implementation
```

## Installation

Mamba-2 currently requires a CUDA-capable Linux environment. The release was
smoke-tested on an NVIDIA T4 with Python 3.12, CUDA 12.8, and PyTorch 2.11.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel packaging ninja
pip install torch
pip install -r requirements-cuda.txt --no-build-isolation
pip install -e . --no-deps
```

Run a synthetic forward/backward smoke test:

```bash
python scripts/smoke_test.py --device cuda --batch-size 2
```

## Prepare Sleep-EDF-20

The dataset is downloaded through MNE/PhysioNet and is not redistributed by
this repository.

```bash
python scripts/prepare_sleepedf.py --subjects 0 1 2 3 4 5 6 7 8 9 \
  10 11 12 13 14 15 16 17 18 19
```

The canonical preprocessing is:

- Fpz-Cz EEG, 100 Hz
- 0.3-35 Hz band-pass filter
- 30-second epochs
- N3 and N4 merged
- wake cropped to 30 minutes before/after sleep
- per-recording z-score normalization
- 15-epoch sliding context with the center epoch as target

## Train one held-out fold

The release protocol uses disjoint train, validation, and test subjects:

```bash
python scripts/train_loso.py \
  --test-subject 0 \
  --validation-subject 1 \
  --output-dir outputs/fold_00
```

If `--validation-subject` is omitted, the next subject ID is used
deterministically. See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)
before comparing results.

## Results and figures

The machine-readable confusion matrix and metrics are in
[`results/`](results/). Their internal consistency is checked with:

```bash
python scripts/verify_results.py
```

![MAMBOPro v4 confusion matrix](figures/confusion_matrix.png)

## Limitations

- The corrected release pipeline has not yet completed full cross-validation.
- Current results are limited to Sleep-EDF-20.
- Mamba-2 deployment is presently CUDA/Linux-oriented.
- Single-channel EEG cannot use EOG or EMG cues that may disambiguate N1 and
  REM.
- The model uses future context and is therefore intended for offline or
  delayed staging, not zero-latency streaming.

## Citation

The manuscript is in preparation. For now, cite the software metadata in
[`CITATION.cff`](CITATION.cff).

## License

MIT License. Sleep-EDF data remains subject to its original terms.
