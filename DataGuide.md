# Supplementary Data 1-19

See [the table index](TABLES.md) for the original filenames. Read pass keys and digests as text.

1. SupplementaryData1.csv is the 320-row correspondence ledger from EVD-025. The pass key and block identify the ordered recording. The digest is for the vibration recording. The archived mean is in micrometres. The printed columns transcribe examples in the original experimental account. Find nominal settings by archive_block in Table S1 or file 4. The position field refers to the unknown point of stylus measurement. Row order supplies the pairing, and 1-01 has no retained target.
2. SupplementaryData2.csv contains EVD-012 training calibration coefficients and candidate selections. Scope core excludes 7–9 and all retains them. Split block or rpm identifies the withheld run or speed. Ra is roughness in micrometres and V is natural log vector RMS. The beta columns give the slopes on each model quantity. The mean columns are training averages of each predictor and target. Selected flags indicate joint choices.
3. SupplementaryData3.csv contains EVD-023 candidate training losses, equivalent models, ties and zero coefficients by the same fold identifiers. Each loss is normalized by the corresponding training mean absolute deviation. The joint loss is the mean of both normalized losses. These are selection data. Evaluate performance on held-out predictions separately.

4. SupplementaryData4.csv (EVD-030) preserves every field of file 1, in its original order. It adds settings from EVD-005 passes.csv and recording order and start time from EVD-006 clock.csv. The recording position runs from 1 to 20 within a block. The acquisition rank orders the 320 recordings. Times use the archive clock without a timezone conversion and cannot timestamp the stylus measurement. The three binary indicators mark the 260 primary signals, 259 paired positions and 195 targets for positions 6–20 under run and speed holdout. The chronological subset uses only seven later runs. The join checks unique keys, matching blocks, recording digests and archived means. These checks cannot establish correct pairing.

## Grouped comparisons and physical tests

Files 5–13 are unmodified CSVs pinned in research/handoffs/TASK_005_INPUTS.json. That inventory identifies local evidence already reviewed. No data from the separate TASK-005 return enter this package. Use the original column names as join keys. For the forecasts, core excludes 7–9, all includes them, block holds out one run, rpm holds out a speed and forward tests each later run after six earlier runs. earlyClock includes acquisition order and cadence, index omits both. Select base and nested at the same scope, split, learner, seed and clock. The primary ridge seed label is fixed. Gains for errors are control minus candidate. Omission ranges describe scoring sensitivity with predictions held fixed.

| File | Source | What to read |
|---|---|---|
| 5 | EVD-018 selection.csv | Outer membership and each candidate band's grouped inner MAE in nm. The chosen frequency interval is in Hz. |
| 6 | EVD-018 by_block.csv | Individual test-run errors for 15 later targets per run. MAE and signed errors in nm, squared components in nm². |
| 7 | EVD-018 summary.csv | Equal-run reference and augmented errors, paired gains, run IDs, wins and omission ranges. |
| 8 | EVD-026 alignment_bounds.csv | Paired extrema under order changes. Check the map family, overlap, units and whether counts are means per run. |
| 9 | EVD-027 cohort_decomposition.csv | C uses primary training and tests, U uses full training on shared tests, X is the extra test set. Chronology has different eligible tests. |
| 10 | EVD-027 common_run_comparison.csv | Corresponding forecasts scored on shared run IDs and the change in each error component. |
| 11 | EVD-028 spectral_alignment.csv | Raw and training-centred comparisons across 2,001 frequencies. MAEs and RMS magnitudes in dB, squared components in dB². The historical rounding discrepancy is discussed in Note 12. |
| 12 | EVD-029 physical_alignment.csv | Each series is centred by its own run mean. Use the reported unit and its square. Mean cosine excludes undefined alignments. |
| 13 | EVD-024 inspection_runs.csv | Test-run checks, misses and delays by schedule, percentile and budget. Undefined delay does not imply immediate detection. |
| 14 | EVD-015 polar.csv | 1,728 pass-axis-turn-sector rows for 3-01 and 4-01. Nominal angles in degrees, RMS in acquisition units and relative level in dB. Each pass and axis has its own median. Clip only the colour scale at ±12 dB. |
| 15 | EVD-015 angular_controls.csv | Six run medians across the eligible recordings. For each of X, Y and Z, corr uses nominal turns, shift random rotations and detune a 5% higher folding rate. All correlations are dimensionless. |
| 16 | EVD-032 run_scores.csv | Held-run scores for contact and its controls. Ra in nm, V in natural log vector RMS. Each cohort uses the same eligible pairs for both outcomes. Split block holds one run out and rpm holds one workpiece speed out. |
| 17 | EVD-032 summary.csv | Equal-run averages. Gain is reference minus candidate error. Positive values favour the candidate. IDs in both_win_ids improve on both outcomes. Omission ranges remove a scored run while holding fits fixed. |
| 18 | EVD-033 components.csv | Contrast errors for each scenario, split, run, candidate and centring convention. MAE in dB, MSE and its two components in dB². Zero is the training mean in contrast coordinates. Blank cosine indicates an undefined direction. |
| 19 | EVD-033 summary.csv | Equal-run spectral means. For cosine alone use defined_blocks. The original and centred scores reuse the same signals across scenarios and holdouts. |

## Reading the contact model identifiers

Only the nine FE cases listed in file 3 per fold entered the joint selection. File 2 also lists diagnostic variants with flat transmission, reduced or increased density (thin, dense), different damping (lowLoss, highLoss) and full programmed advance. A diagnostic can have lower training loss than the selected case.

In FE_0_200_cut2 the first number gives the stock rule. Codes 0, 1, 2 and 3 denote carry-over, reset, 2% advance and full programmed advance. Code 3 was excluded from joint selection. The second number is the threshold in nm, so 200 means 0.2 µm. The cut2 term uses removed area and all2 includes the recovered portion. Log RMS uses the original acquisition units. For Note 10 the server fitted the additional progression model without elapsed time. Packaging copies the retained values without changing predictions or correspondence.

