# TASK-004 D · What changes across passes?

On core block holdout, most excess joint MSE over progression comes from run means (76.1% for roughness and 98.4% for vibration). The joint prediction also misses much of the within-run vibration amplitude. Its mean centred RMS is 0.00662 against 0.17888 observed in log RMS units. A small pattern term is expected when the prediction barely varies.

| Scope and split | Progression → joint Ra MAE (nm) | Progression → joint V MAE | Progression → joint centred Ra MSE (nm²) | Progression → joint centred V MSE |
|---|---:|---:|---:|---:|
| Core block | 7.696 → 8.738 | 0.288 → 0.366 | 22.867 → 28.723 | 0.03780 → 0.03948 |
| Core rpm | 8.507 → 9.403 | 0.389 → 0.417 | 23.043 → 29.497 | 0.03673 → 0.03922 |
| All block | 63.038 → 47.594 | 0.289 → 0.350 | 27.505 → 40.520 | 0.03624 → 0.03825 |
| All rpm | 57.001 → 46.798 | 0.411 → 0.407 | 38.772 → 35.806 | 0.03574 → 0.03791 |

Across 13 primary block holdouts the joint model wins on both MAEs in four blocks and both centred MSEs in one. Joint roughness centred MSE consists of 12.759 magnitude and 15.964 pattern, against 6.380 and 16.487 for progression. For vibration these components are 0.03773 and 0.00175 against 0.02019 and 0.01761. Joint mean cosine is 0.680 for roughness (13 defined) and 0.226 for vibration (10 defined). The three zero vibration slopes in blocks 10, 12 and 15 lose to progression on centred MSE. Among ten nonzero blocks the mean gain is 0.000144, with four wins. Omitting block 13 reverses the gain to −0.000634. Both MAEs improve on all rpm holdouts in aggregate, yet centred vibration MSE still increases.

## Method and tables

Copy contact.py to a fresh directory. Run `python3 -Bu contact.py ROOT` there with ROOT pointing to the dispatch checkout, assertions enabled. Python 3.11, NumPy and pandas versions are in manifest.json. Only frozen EVD-012 predictions, EVD-022 checks and EVD-023 selection records are used. No missing required inputs, discrepancies or new predictions. Individual retained, reset and advancing candidate trajectories are absent from held.csv. Aggregate errors cannot recover them. Joint means one identical case, distinct from shared mode with separate thresholds.

- physical_trajectory_components.csv has 464 rows for two outcomes and four models across 58 scored blocks including repetitions across scope and split. Each split uses 259 core pairs (exclude 7–9) or 319 all pairs, 19 in block 1 excluding 1-01 and 20 elsewhere. Every model uses the same keys. Fold is the omitted block or speed. Calibration fields always describe the matched joint case. Other tied pairs and exact tie counts exclude the winner.
- Ra is converted from µm to nm for both vectors. V is natural log vector RMS. MAE and RMS use outcome units. MSE components use squared units. Each vector loses its own block mean. Constants become exact zeros. For centred RMS values a and b and cosine c, magnitude is (a−b)² and pattern is 2ab(1−c). A zero vector leaves cosine blank and pattern zero. identity_checks.csv checks this sum, the original centred error and total MSE decomposition to 1e-9 absolute plus relative tolerance. All archived per-block and aggregate score comparisons passed.
- physical_alignment.csv weights blocks equally and averages cosine only where defined. calibration_strata.csv compares identical blocks grouped by the exact zero slope of the specified outcome. Empty groups have undefined means. physical_contrasts.csv gives control minus joint gain, with blank omitted for global totals and individual omissions under frozen predictions. Stratum totals are in calibration_strata.csv. A tie is within 1e-9. joint_outcomes.csv pairs Ra and V gains by block. Simultaneous wins require positive gains above tolerance on both outcomes.

Omissions assess sensitivity only. These results cannot establish specimen continuity or validate the force law. The decomposition concerns squared errors. The 195-target pass-5 forecasts are separate.
