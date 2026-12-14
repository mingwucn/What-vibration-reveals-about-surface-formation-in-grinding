# Target snapshot and Condition 7 audit

## Scope

This extension builds on the existing LOGO15 manuscript revision. Computational source: `mingwucn/VibeGrinding@270476cfb3823f74bae18a57ce8df583df099256`. The original extension does not change the computational repository, retrain a model, or certify the full prediction bundle. The later full-bundle arithmetic audit is reported separately below.

The exact 319-row target CSV and its original manifest are now included in `evidence/source/`. Full-byte Git blob and SHA-256 checks were performed. The existing exclusion of C01_S01, all condition/sample identities, and source/evaluation index mappings were checked. The original manifest is preserved rather than regenerated from rounded CSV values.

`rf_logo15_fixed_dbz_condition7_excerpt.csv` contains only the source header and the 20 C7 prediction rows (source lines 1 and 121–140). The excerpt is explicitly labelled in `target_snapshot_manifest.json`. The recorded source blob identifies the complete upstream file; it is not a claim that the excerpt verifies that complete file's content hash.

## Checks performed in this extension

- All 319 target identities checked against the prescribed 16-by-20 design with the single recorded exclusion.
- All 20 C7 fixed-RF predictions joined to the target vector with documented float32/decimal tolerance.
- Stored absolute and signed errors recalculated, and the C7 mean checked against the preserved primary fold metric.
- Every C7 pass is underpredicted; mean prediction is 0.2167015862 um and MAE is 0.1372684124 um.
- Training-target support recomputed separately for all 16 outer folds, excluding the complete test condition.
- Generated CSV, numerical macros, supplementary table and JSON report checked for freshness.
- Sixteen targeted regression tests pass, including incomplete manifests, truncated targets/excerpts, duplicate or reordered IDs, wrong experiment IDs, wrong targets, and non-finite values.
- The new supplementary text, equation and table compile in a two-pass local article smoke harness; both pages were rendered for inspection. No overfull boxes or unresolved references remain in that harness. This is not a full CAS/BibTeX manuscript build.

## Interpretation

The minimum C7 target is 0.33559999 um and the maximum response in the other 15 conditions is 0.25940001 um. For constant-leaf RF predictions bounded by the training-response range, the mean distance of the test responses outside that range supplies a lower bound of 0.094569989 um on C7 MAE. The actual model MAE remains 0.1372684124 um. This range bound is not a physical explanation, a calibrated interval, an error floor for extrapolating models, or an online alarm (it uses test targets).

The exact derivation and all 16 condition summaries are included in `main/supp_target_support.tex` and `evidence/derived/condition_target_support.csv`.

## Reproduction

From the manuscript root:

```bash
python scripts/audit_target_snapshot.py --check
python -m unittest discover -s tests -p test_target_snapshot.py -v
```

Without `--check`, the script regenerates the four derived outputs from the pinned local sources. No network or third-party Python package is required.

The original compact checker remains separate:

```bash
python scripts/build_manuscript_evidence.py --check
```

An earlier independent arithmetic audit checked all 12 experiment sets (3,828 records). The local Python auditor subsequently passed against the pinned computational checkout on 2026-10-21; its [full prediction audit report](full_prediction_audit_report.json) retains the result for all 12 sets, each with 319 samples and 16 conditions. To repeat that local audit:

```bash
python scripts/audit_prediction_bundle.py --code-repo /path/to/VibeGrinding
```

The original extension audits 20 primary predictions, not all 319 predictions or all 12 experiments. The later local Python run extends target-identity and error-arithmetic verification to all 12 × 319 predictions. It does not verify raw-cache identities, checkpoint reproducibility or leakage-free uncertainty. Full submission compilation and reviewer-accessible release verification are separate checks. The historical test records above describe the original extension's 16 targeted tests; the later local verification also passed the full regression suite available in that run.
