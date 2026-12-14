# H3 · Can a shared contact history predict both outcomes?

**The selected grain-contact model misses both the mean and the trajectory against progression in the primary cohort.** Error in the run mean accounts for most of the excess MSE. The trajectories do carry information relative to a constant prediction. This evidence concerns the specified contact model and its calibration. It cannot exclude a common physical origin for roughness and vibration.

## Primary results

Every block contributes equally. Values below pool errors within each block before averaging over the 13 blocks. The two MAE columns use nm for Ra and natural-log vector RMS for V. Each MSE component uses the square of the corresponding unit.

| Block holdout | Ra MAE | V MAE | Ra mean error² | Ra centred MSE | V mean error² | V centred MSE |
|---|---:|---:|---:|---:|---:|---:|
| Training mean | 9.338 | 0.363 | 76.806 | 51.268 | 0.19644 | 0.04001 |
| Settings | 8.311 | 0.276 | 62.374 | 51.268 | 0.08857 | 0.04001 |
| Progression | 7.696 | 0.288 | 67.613 | 22.867 | 0.09728 | 0.03780 |
| Joint | 8.738 | 0.366 | 86.229 | 28.723 | 0.19916 | 0.03948 |

Compared with progression, excess squared run-mean error accounts for 18.617 of 24.473 nm² of excess roughness MSE (76.1%) and 0.10187 of 0.10355 of excess vibration MSE (98.4%). Each of the four component deficits persists after every single scored-block omission. Holding out whole workpiece speeds gives the same direction. Joint versus progression MAEs are 9.403 versus 8.507 nm and 0.417 versus 0.389. Centred MSEs rise from 23.043 to 29.497 nm² and from 0.03673 to 0.03922.

The reference changes the interpretation. Settings and the training mean are each constant within a block. Their centred errors coincide. Against either, joint improves both centred outcomes in seven blocks under block holdout, with a large Ra gain and a small V gain. Against progression only block 13 improves both centred outcomes in either split. Settings omit progression and target-pass elapsed time together, so this contrast cannot identify the effect of time alone.

Joint improves both raw MAEs against progression and against settings on blocks 2, 5, 12 and 16 under block holdout. The first three run at 40 rpm, the last at 60 rpm. Under speed holdout blocks 5, 12 and 16 retain the paired advantage. Against the training mean, simultaneous wins are 5 and 13 under block holdout and 13 and 16 under speed holdout. These conditions are descriptive and share training data.

## Zero vibration slopes

A zero nonnegative fitted vibration slope makes the joint V prediction identical to the training mean on every held pass. Block holdout selects zero for blocks 10, 12 and 15. All three beat progression on V MAE (average 0.152 versus 0.336), but all three lose on centred V MSE (0.03849 versus 0.03074). For the ten positive-slope blocks, MAE is 0.430 versus 0.273 and centred MSE is 0.03977 versus 0.03991. Thus the aggregate centred V deficit comes from the zero-slope group, while the level discrepancy persists among positive slopes. The 40 rpm fold sets the slope to zero for all four blocks in speed holdout. A simultaneous MAE win there can occur without any predicted V variation. These are selected subsets of runs, with no causal intervention on slopes.

## Sensitivity including blocks 7–9

Across all 16 blocks joint beats progression on block-holdout Ra MAE (47.594 versus 63.038 nm) despite worse centred Ra MSE (40.520 versus 27.505 nm²). V MAE rises from 0.289 to 0.350. Six blocks improve both MAEs. With speeds held out both average MAEs favour joint (46.798 versus 57.001 nm and 0.407 versus 0.411), but only four blocks improve both. Omitting block 7 changes the V MAE gain from +0.00347 to −0.05100. V MSE increases by 0.00723 even before omission. The full-cohort reversal cannot establish the shared prediction criterion.

## Reproduction and tables

Run python -B joint.py MANUSCRIPT_ROOT FRESH_OUTPUT with NumPy and pandas. The script reads only the archived EVD-012 predictions, observations and selected fits. The definitions follow evaluate.py. No contact model is run or fitted. Each comparison uses identical paired pass keys, 259 for core excluding 7–9 and 319 for all. Block 1 has 19 pairs after excluding 1-01, other blocks have 20. Held group is the block ID or the full workpiece rpm. Check values include the original four primary MAEs, correspondence of all outcomes and folds, exact training-mean predictions at zero slope and the MSE identity for every row.

- joint_components.csv contains 464 model, outcome and block combinations with settings, selected case and original fitted slopes for the joint model. These fit identifiers repeat on comparator rows for matching. betaRa retains the archived scale. Ra observations and predictions are converted from µm to nm. V uses the original natural logarithm of XYZ vector RMS. For measured minus predicted errors, mean_sq squares the within-block average signed error and centred_mse averages squared residuals about that average with divisor n. Their sum equals mse.
- joint_wins.csv pairs both outcome gains by reference, block and metric. Gain equals reference minus joint. Both must be strictly positive for both_win. The original criterion concerns raw MAE. MSE and component wins locate sources of error.
- h3_scores.csv gives equal-block values, positive and tied counts, winning block IDs and both-outcome wins repeated across the two outcomes. min_delete and max_delete give the extrema of mean paired gains after removing each scored block once. The adjacent IDs identify the omitted block or blocks. These are sensitivity ranges without refitting, not confidence intervals.
- slope_strata.csv stratifies the same comparisons by exact zero versus positive archived betaV. Counts distinguish held folds and scored blocks.
