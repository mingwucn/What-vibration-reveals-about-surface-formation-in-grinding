# Evidence Index and Provenance Ledger

This directory contains experimental evidence artifacts for the PhysicalGrindingFusion study.
All analyses are organized under a machine-verifiable evidence hierarchy.

## Central Traceability Rule

> **Every number appearing in the manuscript must be traceable to one experiment ID, one protocol file, one prediction file, and one summary file.**

Evidence integrity is verified using `scripts/validate_evidence.py` and `tests/test_evidence_integrity.py`.

---

## Evidence Classes

Experimental evidence is strictly classified into three tiers to prevent methodological conflation:

### 1. `PRIMARY`
- **Definition**: Standard 15-condition leave-one-condition-out (LOGO) outer cross-validation.
- **Fitting Budget**: 15 training conditions, 0 validation conditions, 1 held-out test condition per outer fold (16 folds total).
- **Role**: Source of truth for all headline performance claims, primary RF model, modality ablations, frequency diagnostic ablations, and primary interpretability profiles.

### 2. `MATCHED_14`
- **Definition**: 14 training conditions + 1 complete validation condition + 1 held-out test condition (16 folds total).
- **Fitting Budget**: 14 training conditions.
- **Role**: Used exclusively for matched-budget comparisons against neural network baselines that require early stopping on an isolated validation condition.

### 3. `HISTORICAL`
- **Definition**: Archived canonical benchmark results preserved from historical commits (commit `744631057151...`).
- **Fitting Budget**: Historical 14-condition fitting budget.
- **Role**: Preserved for historical provenance, legacy benchmark rankings, and archival auditability. Never mixed with current reproducible reruns without explicit family labeling.

---

## Directory Layout

```
reports/evidence/
├── README.md                          # This explanatory index
├── experiment_registry.csv            # Auto-generated index of all registered experiments
├── experiment_registry.json           # Machine-readable registry in JSON format
├── protocols/                         # Complete protocol specification JSON per experiment
│   ├── rf_logo15_fixed_dbz_protocol.json
│   ├── rf_logo15_nested_dbz_protocol.json
│   └── ...
├── predictions/                       # Full sample-level OOF predictions (1 row per test sample)
│   ├── rf_logo15_fixed_dbz_predictions.csv
│   └── ...
├── metrics/                           # Per-fold evaluation metrics
│   ├── rf_logo15_fixed_dbz_fold_metrics.csv
│   └── ...
├── tables/                            # Summaries, cross-experiment tables, and manifests
│   ├── primary_results_logo15.csv
│   ├── evidence_hierarchy_comparison.csv
│   └── ...
├── xai/                               # Out-of-fold TreeSHAP and explainability attributions
└── uncertainty/                       # Uncertainty quantification and interval diagnostics
```

---

## Verification & Regeneration

1. **Verify Evidence Integrity**:
   ```bash
   python scripts/validate_evidence.py
   pytest tests/test_evidence_integrity.py
   ```

2. **Rebuild Evidence Index**:
   ```bash
   python scripts/build_evidence_index.py
   ```
