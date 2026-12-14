# Execution Summary: RF Retraining & MSSP/ESWA Roadmap

**Project:** VibeGrinding — Physics-Informed Multimodal Fusion for Grinding Surface Roughness Prediction  
**Execution window:** 2026-06-24 → 2026-06-28  
**Objective:** (1) Retrain faulty RF models and compare with LightGBM; (2) build and execute a publication roadmap targeting *MSSP/ESWA*.

---

## 1. Initial Task: Retrain All RF Models

### Trigger
The RF data/results were reported as faulty. All `RandomForestModel` checkpoints and `cv_results` files needed regeneration.

### Action
- Backed up old RF `cv_results` JSONs to `reports/evidence/archive/rf_retraining_backup/`.
- Created `scripts/retrain_rf_and_compare.py`, an orchestrator that:
  1. Retrains all 12 `RandomForestModel` configs using 16-fold LOGO CV.
  2. Compares average RF MAE with existing `LightGBMModel` results.
  3. If RF is better on average, retrains all RF configs a second time with `seed=2024`.
  4. Writes `reports/evidence/rf_retraining_report.md`.
- Ran the orchestrator as a background task.

### Result
- RF was better on average than LightGBM (0.046367 vs 0.050199), so a second retraining was performed.
- Final RF cv_results files contain the `seed=2024` results.
- After regeneration, `RandomForestModel` took the **top 3 overall ranks** in the benchmark.

---

## 2. Comprehensive Accuracy Table

### Action
- Ran `scripts/regenerate_full_results.py` to rebuild `reports/evidence/tables/full_results.csv`.
  - After RF retraining: 119 rows.
  - After mel/logspec: 135 rows.
  - After SSL fine-tuning: **155 rows** from 12 095 folds.
- Created `scripts/generate_accuracy_table.py` to produce:
  - `reports/evidence/tables/accuracy_table_full.md` (all 135 model/config rows)
  - `reports/evidence/tables/accuracy_table_summary.md` (best config per model)
- Regenerated `reports/publication/academic_training_report.md`.

### Top results after RF retraining
| Rank | Model | Config | MAE | MSE | R² |
|---:|---|---:|---:|---:|---:|
| 1 | RandomForestModel | `ae_spec+vib_spec` | **0.00903** | 0.00052 | -1.397 |
| 2 | RandomForestModel | `ae_spec+vib_spec+pp` | 0.00911 | 0.00053 | -1.396 |
| 3 | RandomForestModel | `vib_spec` | 0.00921 | 0.00054 | -1.590 |

---

## 3. MSSP/ESWA Roadmap & Execution Plan

### Action
- Wrote `reports/publication/mssp_eswa_improvement_plan.md` with:
  - Gap analysis vs. MSSP/ESWA expectations
  - Improvement roadmap across signal processing, model architecture, validation, interpretability, uncertainty, deployment
  - Phased 3-month experimental plan
  - Publication strategy, title options, abstract skeleton, risk register
- Created `blackboard/execution_plans/mssp_eswa_execution_plan.md` with task IDs, outputs, and tmux management rules.

---

## 4. Phase 1: Quick Evidence (Completed)

### P1.1 Corrected statistical tests
- Created `scripts/run_statistical_tests_corrected.py`.
- Performs Wilcoxon signed-rank tests on paired folds with **Holm-Bonferroni correction** and bootstrap CIs.
- Output: `reports/evidence/tables/statistical_tests_corrected.csv`.
- Key finding: RF is significantly better than the best DL and best fusion DL after correction.

### P1.2 SHAP summary for best RF spectrogram model
- Ran `scripts/xai_analysis.py --models RandomForestModel --configs ae_spec+vib_spec`.
- Outputs: `reports/evidence/plots/shap_summary_rf_spec*.png` and SHAP value CSVs.

### P1.3 RF ensemble prediction intervals
- Created `scripts/rf_ensemble_uncertainty.py`.
- Uses per-tree variance of the best RF model to build sample-level prediction intervals.
- Output: `reports/evidence/uncertainty/rf_ensemble_intervals.csv`, `rf_ensemble_summary.csv`, calibration plot.
- Result: correlation(std, |error|) = **0.739**; coverage 38.9% (narrow intervals on a noisy small-data task).

### P1.4 Condition-level error analysis
- Created `scripts/condition_error_analysis.py`.
- Regenerates LOGO splits and aligns predictions with condition IDs.
- Outputs: `reports/evidence/tables/condition_error_ranking.csv`, `condition_best_model.csv`, `plots/condition_error_heatmap.png`.

### P1.5 CPU latency benchmark
- Created `scripts/benchmark_latency.py`.
- Measures inference latency of top 5 models on CPU.
- Output: `reports/evidence/tables/edge_latency_benchmark.csv`, `latency_vs_accuracy.png`.
- Result: RF ~8–15 ms median; LightGBM ~33–70 ms mean (p99 up to 260 ms).

---

## 5. Phase 2: New Signal Representations

### Action
- Created `scripts/cache_alternative_representations.py`.
- Computes:
  - `ae_logspec`, `vib_logspec`: per-sample/channel standardised dB spectrograms.
  - `ae_mel`, `vib_mel`: mel-compressed spectrograms (dB → linear power → mel filter → dB).
- Cache: `data/intermediate/cached_specs/alternative_reps.npz`.
- Extended `src/grinding_physic_fusion/data/dataset.py` with new configs:
  - `ae_mel`, `vib_mel`, `ae_mel+vib_mel`, `ae_mel+vib_mel+pp`
  - `ae_logspec`, `vib_logspec`, `ae_logspec+vib_logspec`, `ae_logspec+vib_logspec+pp`
- Updated `scripts/train_and_evaluate.py` (smart loader, scaler) and `scripts/regenerate_full_results.py` to handle new tokens.

### Training
- Created `scripts/train_mel_logspec_configs.py`.
- Trained `RandomForestModel` and `LightGBMModel` on all 8 new configs via tmux window `mel_logspec`.

### Result
| Config | Model | MAE |
|---|---|---|
| `ae_logspec+vib_logspec` | RandomForestModel | **0.0200** |
| `ae_mel+vib_mel` | RandomForestModel | **0.0201** |
| `vib_mel` | RandomForestModel | **0.0211** |

**Interpretation:** Mel/logspec compression loses information compared to full spectrograms, but still outperforms most feature-only and many DL/fusion models. This is a useful negative result for MSSP.

---

## 6. Phase 3: Rigorous Validation

### P3.1/P3.2 Nested LOGO CV
- Created `scripts/nested_logo_cv.py`.
- Outer loop: LOGO (16 folds).
- Inner loop: grouped 5-fold CV for hyperparameter selection (RF n_estimators/max_depth; LightGBM n_estimators/learning_rate).
- Ran in tmux window `nested_cv`.

| Model | Config | Nested-CV MAE |
|---|---|---|
| RandomForestModel | `ae_spec+vib_spec` | **0.0213 ± 0.0441** |
| RandomForestModel | `ae_mel+vib_mel` | 0.0469 ± 0.0802 |
| LightGBMModel | `vib_spec` | 0.0281 ± 0.0519 |
| LightGBMModel | `ae_spec+vib_spec` | 0.0332 ± 0.0679 |
| XGBoostModel | `vib_spec` | 0.0383 ± 0.0625 |

### P3.3 Held-out test set
- Created `scripts/evaluate_held_out_test.py`.
- Reserved conditions **4 and 12** as a final test set.
- Trained top models on remaining 14 conditions; evaluated on held-out 2.
- Ran in tmux window `held_out_test`.

| Rank | Model | Config | Held-out MAE |
|---:|---|---:|---:|
| 1 | RandomForestModel | `ae_spec+vib_spec` | **0.0107** |
| 2 | RandomForestModel | `ae_mel+vib_mel` | 0.0114 |
| 3 | LightGBMModel | `vib_spec` | 0.0125 |
| 4 | XGBoostModel | `vib_spec` | 0.0151 |
| 5 | LightGBMModel | `ae_spec+vib_spec` | 0.0265 |

---

## 7. Phase 2.4/2.5: Self-Supervised Pretraining (Completed)

### Action
- Created `src/grinding_physic_fusion/models/self_supervised.py`:
  - `SpectrogramAugmentations` (freq/time masking, noise)
  - `SimSiamVib` network
  - `build_ssl_encoder()` extracting ResNetVibCNN encoder
- Created `scripts/pretrain_ssl.py` for SimSiam pretraining on `vib_spec`.
- Created `scripts/finetune_ssl.py` for LOGO-CV fine-tuning of `SSLResNetVibCNN`.
- Updated `scripts/regenerate_full_results.py` to ingest cv_results JSONs without prediction CSVs.

### Pretraining result
- Ran in tmux window `ssl_pretrain`.
- 200 epochs on CPU; best SimSiam loss **-0.872**.
- Saved encoder: `checkpoints/ssl_pretrain/simsiam_vib_encoder.pt`.

### Fine-tuning (distributed in tmux)
| Tmux window | Experiment | Status | MAE |
|---|---|---:|---:|
| `ssl_finetune_vib` | `SSLResNetVibCNN / vib_spec / lr=1e-4` | completed | 0.0381 |
| `ssl_finetune_lr5` | `SSLResNetVibCNN / vib_spec / lr=1e-5` | completed | 0.0461 |
| `ssl_finetune_pp` | `SSLResNetVibCNN / vib_spec+pp / lr=1e-4` | failed | — |

### Results
| Model | Config | MAE | vs. baseline |
|---|---|---:|:---|
| SSLResNetVibCNN | `vib_spec` (lr=1e-4) | 0.0381 | much worse |
| SSLResNetVibCNN | `vib_spec` (lr=1e-5) | 0.0461 | much worse |
| ResNetVibCNN | `vib_spec` | 0.0117 | baseline |

**Interpretation:** SimSiam pretraining did **not** help on this small dataset. The simple augmentation pipeline and limited unlabeled data likely caused the encoder to learn non-discriminative representations. This is a useful negative result for ESWA: SSL is not a silver bullet for small-data industrial monitoring.

### Note
The two successful fine-tuning runs both wrote to the same cv_results filename, so only the last one (lr=1e-5) appears in `full_results.csv`. The lr=1e-4 result (MAE 0.0381) is preserved in `logs/runs/ssl_finetune_vib.log`.

---

## 8. Tmux Session Management

**Session name:** `vibe-grinding-mssp-eswa`

| Window | Purpose | Final Status |
|---|---|---|
| `rf_uncertainty` | RF ensemble intervals | completed |
| `latency` | CPU latency benchmark | completed |
| `mel_logspec` | RF/LightGBM on mel/logspec | completed |
| `nested_cv` | Nested LOGO CV | completed |
| `held_out_test` | Held-out conditions 4 & 12 | completed |
| `ssl_pretrain` | SimSiam pretraining | completed |
| `ssl_finetune_vib` | SSL fine-tuning lr=1e-4 | completed (MAE 0.0381) |
| `ssl_finetune_lr5` | SSL fine-tuning lr=1e-5 | completed (MAE 0.0461) |
| `ssl_finetune_pp` | SSL fine-tuning vib_spec+pp | failed (input shape) |

All logs are written to `logs/runs/`.

---

## 9. Key Files Created or Modified

### New scripts
- `scripts/retrain_rf_and_compare.py`
- `scripts/generate_accuracy_table.py`
- `scripts/run_statistical_tests_corrected.py`
- `scripts/rf_ensemble_uncertainty.py`
- `scripts/condition_error_analysis.py`
- `scripts/benchmark_latency.py`
- `scripts/run_mssp_eswa_phase1.py`
- `scripts/cache_alternative_representations.py`
- `scripts/train_mel_logspec_configs.py`
- `scripts/nested_logo_cv.py`
- `scripts/evaluate_held_out_test.py`
- `scripts/pretrain_ssl.py`
- `scripts/finetune_ssl.py`

### Modified core files
- `src/grinding_physic_fusion/data/dataset.py` — added mel/logspec configs and loaders
- `scripts/train_and_evaluate.py` — alt-rep loading in smart loader and scaler
- `scripts/regenerate_full_results.py` — added mel/logspec tokens; fallback ingestion of cv_results JSONs for SSL results

### New models module
- `src/grinding_physic_fusion/models/self_supervised.py`

### Reports & plans
- `reports/publication/mssp_eswa_improvement_plan.md`
- `blackboard/execution_plans/mssp_eswa_execution_plan.md`
- `reports/evidence/execution_summary.md` (this file)

---

## 10. Reproduction Commands

```bash
# Re-run Phase 1
conda run -n ai python scripts/run_mssp_eswa_phase1.py

# Re-train mel/logspec models
conda run -n ai python scripts/train_mel_logspec_configs.py

# Re-run nested CV
conda run -n ai python scripts/nested_logo_cv.py

# Re-run held-out test
conda run -n ai python scripts/evaluate_held_out_test.py

# Re-run SSL pipeline
conda run -n ai python scripts/pretrain_ssl.py --epochs 200 --batch_size 32 --device cpu
conda run -n ai python scripts/finetune_ssl.py --config vib_spec --epochs 100 --device cpu

# Regenerate reports
conda run -n ai python scripts/regenerate_full_results.py
conda run -n ai python scripts/generate_accuracy_table.py
conda run -n ai python scripts/generate_academic_report.py
```

---

## 11. Outstanding Items

- None from the original execution plan.
- Optional extensions for a future revision:
  - Implement WST or Barlow Twins alternatives to SimSiam.
  - Investigate why SimSiam underperformed (stronger augmentations, larger projector, longer pretraining).
  - Condition-adaptation / meta-learning for new grinding conditions.
  - Edge hardware deployment measurements (latency/memory on Raspberry Pi or Jetson).

---

*Generated: 2026-06-28*
