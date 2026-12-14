# Canonical Results Note

**Date:** 2026-06-29  
**Issue discovered:** The existing `reports/evidence/tables/full_results.csv` mixed **leave-one-condition-out (LOGO)** folds with **repeated KFold** folds, producing inconsistent and overly optimistic MAEs.

## What happened

- The `reports/evidence/predictions/` folder contains prediction CSVs named `_foldN_repeatM.csv`.
- For most models:
  - `repeat0` files hold out one grinding condition → 19 or 20 samples (LOGO).
  - `repeat1–repeat9` files hold out random 31–32 sample splits (10-fold KFold).
- `scripts/regenerate_full_results.py` aggregated **all** repeats, so the reported top result (`RandomForestModel / ae_spec+vib_spec` MAE ≈ 0.009 µm) was contaminated by KFold folds that leak condition-level information.

## Corrected LOGO-only results

A new script `scripts/regenerate_full_results_logo_only.py` filters prediction files by test-set size, keeping only folds with 19 or 20 samples. It outputs `reports/evidence/tables/full_results_logo_only.csv`.

### Top LOGO-only results

| Rank | Model | Config | MAE (µm) | Std | Folds |
|---|---|---|---:|---:|---:|
| 1 | RandomForestModel | `ae_logspec+vib_logspec` | 0.0200 | 0.0356 | 16 |
| 2 | RandomForestModel | `ae_mel+vib_mel` | 0.0201 | 0.0483 | 16 |
| 3 | RandomForestModel | `ae_spec+vib_spec+pp` | 0.0210 | 0.0425 | 16 |
| 4 | RandomForestModel | `ae_spec+vib_spec` | 0.0210 | 0.0425 | 16 |
| 5 | ResNetVibCNN | `vib_spec` | 0.0268 | 0.0443 | 16 |
| 6 | LightGBMModel | `vib_spec` | 0.0277 | 0.0536 | 16 |

These numbers match the seed-2024 RF retraining report and the earlier `findings_summary.md`.

## Decision

- **Canonical results file:** `reports/evidence/tables/full_results_logo_only.csv`
- **Legacy `full_results.csv`:** retained for reference but should not be cited as the primary result.
- All statistical tests, reports, and manuscript tables should use the LOGO-only file.

## Files changed / added

- `scripts/regenerate_full_results_logo_only.py`
- `reports/evidence/tables/full_results_logo_only.csv`
- `reports/evidence/tables/canonical_results_note.md` (this file)
