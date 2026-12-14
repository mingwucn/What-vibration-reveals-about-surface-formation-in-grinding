# Archived KFold Results — Condition-Level Leakage Demonstration

## What this archive contains

This directory contains the 107 `cv_results_*.json` files produced by the original
10×10 repeated KFold cross-validation campaign (`scripts/retrain_10x10.sh`).

**Queue-generation bug fixed during re-run:** The first LOGO attempt used a
queue file in which underscores inside modality names were incorrectly replaced
by plus signs (`ae_features` became `ae+features`). That produced invalid configs
and many silent skips. The queue was regenerated with a modality-aware parser and
the campaign was restarted from a clean state.

These results are **not discarded** because they remain scientifically meaningful:
they constitute a controlled demonstration of how **group-level leakage** inflates
apparent performance when samples from the same grinding condition are allowed to
appear in both training and test folds.

## Why the old numbers are optimistic

- All 20 samples within a grinding condition share the same three process parameters:
  wheel speed, workpiece speed, and grinding depth.
- Surface roughness is dominated by between-condition variance (~105 % of total
  variance); average within-condition standard deviation is only ~0.0079 µm.
- Ordinary KFold therefore trains on some samples of condition X and tests on other
  samples of condition X. A model can learn the condition mean and predict the held-
  out replicate almost perfectly.

Example: `XGBoostModel / pp`

| Protocol | MAE | Interpretation |
|---|---|---|
| 10×10 KFold (this archive) | **0.0067 ± 0.0008 µm** | Near the irreducible within-condition noise floor |
| Leave-one-condition-out (new benchmark) | **~0.057 µm** | True generalisation to an unseen grinding condition |

## How these files differ from the new benchmark

| Property | This archive | New benchmark |
|---|---|---|
| Split strategy | `RepeatedKFold` | `LOGO` / `GroupKFold` |
| Grouping by `condition_id` | No | Yes |
| Suitable for production claims | No | Yes |
| Scientific use | Leakage demonstration | Unbiased generalisation estimate |

## Files

- `cv_results_<Model>_<config>.json`: per-model-config metrics and fold results.

All paths inside the JSON files are repository-relative and remain valid.

## Re-run launch

The corrected LOGO benchmark is running in tmux session `grind_train_logo_master`
with 8 worker windows, launched by:

```bash
bash scripts/launch_logo_tmux_campaign.sh
```

Attach with:

```bash
tmux attach -t grind_train_logo_master
```

## Monitoring

A watchdog checks the campaign every 4 hours and restarts the session if it dies:

```bash
bash scripts/logo_campaign_watchdog.sh
```

Cron job id: `20a537a6`

## Cross-reference

- Decision record: `blackboard/scientific/decisions/SD-0002.yaml`
- Updated CV contract: `docs/23_CROSS_VALIDATION_REPORTING_CONTRACT.md`
- New grouped results: `reports/evidence/metrics/`
