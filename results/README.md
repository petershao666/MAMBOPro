# Result snapshot

`original_v4_summary.json` and `confusion_matrix.csv` record the aggregate
outputs from the original MAMBOPro v4 experiment.

These files are included for transparency and artifact tracking. They are not
yet results from the corrected public training pipeline: the source notebook
observed held-out-fold metrics during checkpoint selection. Full results will
be replaced after rerunning all folds with separate validation subjects.

Run `python scripts/verify_results.py` from the repository root to recompute
accuracy, macro-F1, Cohen's kappa, and per-class metrics from the confusion
matrix.
